//! The vertex stage: its signature, its output registers and what follows the shader.

use super::{
    super::{
        super::{
            LOG_TARGET, VsSamplerKinds,
            ir::{DeclUsage, DxsoProgram, RegKind, Register, ShaderType},
            link::Semantic,
        },
        AirError, Argument, Buffer, FloatCompare, FunctionBuilder, Intrinsic, Output, Stage, Value,
    },
    FILE, Interface, Lanes, Lowering, TEMPS, Usage, Workspace,
    constants::{Buffers, Constants},
    hidden_zero, lanes,
    linkage::{
        COLOR, Element, FIXED, FOG, POINT_SIZE, POSITION, TEXCOORD, elements, fixed_member,
        fixed_varyings,
    },
    sample::{self, Read, Samplers, Tables},
};
use crate::vs_draw::MAX_CLIP_PLANES;

/// Varyings past the fixed ones, more than Metal lets a stage have.
const EXTRAS: usize = 32;
/// Output registers whose lanes several semantics share.
const SHARED: usize = 16;
/// Places for the values the stage returns, in the order of the constants above.
pub const PLACES: usize = FIXED + EXTRAS + SHARED;

/// The kinds an output register of model 3 has, whatever its semantic.
const OUTPUT_KINDS: [RegKind; 4] = [
    RegKind::RastOut,
    RegKind::AttrOut,
    RegKind::TexcoordOut,
    RegKind::Output,
];

/// Brings the number of a vertex, below 2^32 and at most that as a `float`, to one half or less.
const ROUND_SHARE: f32 = 0.5 / 4_294_967_296.0;

/// No place: the register has no declaration.
const UNDECLARED: u8 = u8::MAX;

/// Members of the structs in the fixup and draw buffers.
const FIXUP_X: i32 = 0;
const FIXUP_Y: i32 = 1;
const FIXUP_SCALE: i32 = 3;
const FIXUP_DEPTH_BIAS: i32 = 4;
const DRAW_POINT: i32 = 0;
const DRAW_CLIP: i32 = 3;

/// Where the writes to the output registers go.
pub struct Outputs {
    /// The linkage of model 3; model 2 names its outputs by register.
    linkage: Option<Linkage>,
    /// Whether an instruction wrote the fog factor.
    writes_fog: bool,
}

/// The outputs of a shader of model 3, by declaration.
struct Linkage {
    /// Per kind and index of a register, its place or [`UNDECLARED`].
    places: [u8; OUTPUT_KINDS.len() * FILE],
    /// The semantics outside the fixed members, in a fixed order.
    extras: Extras,
    /// The register and the lane of the fog factor.
    fog: Option<(usize, u8)>,
}

/// A sorted list of semantics.
struct Extras {
    semantics: [Semantic; EXTRAS],
    len: usize,
}

/// Translate a vertex shader for a draw.
///
/// `provided_mask` names the attributes the vertex declaration has; an input
/// without one reads zero.
pub fn lower<'a>(
    workspace: Workspace<'a>,
    program: &'a DxsoProgram,
    provided_mask: u16,
    clip_plane_count: u8,
    kinds: VsSamplerKinds,
) -> Result<(), AirError> {
    if program.shader_type != ShaderType::Vertex {
        return Err(AirError::Unsupported("a pixel shader as vertex stage"));
    }
    if usize::from(clip_plane_count) > MAX_CLIP_PLANES {
        return Err(AirError::Unsupported("more than six clip planes"));
    }
    let usage = Usage::of(program);
    let slots = sample::declared(program)?;

    let builder = &mut *workspace.builder;
    builder.begin(Stage::Vertex);
    // Metal compiles a stage that calls its `select` this way, and every
    // vertex stage does for the depth bias.
    builder.allow_non_finite();
    let inputs = declare_inputs(builder, program, provided_mask)?;
    let float = builder.argument(Argument::Buffer(Buffer::VsFloat));
    let fixup = builder.argument(Argument::Buffer(Buffer::PosFixup));
    let draw = builder.argument(Argument::Buffer(Buffer::VsDraw));
    let mut optional = |kind, buffer| {
        let is_read = usage.reads(kind);
        is_read.then(|| builder.argument(Argument::Buffer(buffer)))
    };
    let buffers = Buffers {
        float,
        int: optional(RegKind::ConstInt, Buffer::VsInt),
        bool: optional(RegKind::ConstBool, Buffer::VsBool),
    };
    let slots = sample::declare(builder, slots, |slot| {
        (sample::color_kind(kinds.kind(slot.into())), Read::Color)
    });
    let has_table = kinds.lod_table && slots.iter().any(Option::is_some);
    let samplers = Samplers {
        slots,
        tables: Tables {
            vertex_lod: has_table.then(|| builder.argument(Argument::Buffer(Buffer::VsLod))),
            ..Tables::default()
        },
    };

    let first_round = (usage.counted_loops > 0).then(|| {
        let number = builder.argument(Argument::VertexNumber);
        let number = builder.call(Intrinsic::FloatFromUint, &[number]);
        hidden_zero(builder, number, ROUND_SHARE)
    });
    let point = member(builder, draw, DRAW_POINT);
    let point = [0, 1, 2].map(|lane| builder.extract(point, lane));
    let linkage = (program.major == 3)
        .then(|| Linkage::new(program))
        .transpose()?;
    let outputs = Outputs {
        linkage,
        writes_fog: false,
    };
    let constants = Constants::new(program, &usage, buffers);
    let interface = Interface::Vertex(outputs);
    let mut lowering = Lowering::new(workspace, program, constants, samplers, interface);
    lowering.inputs = inputs;
    if let Some(first_round) = first_round {
        lowering.first_round = first_round;
    }
    lowering.preset_outputs(program, point[0]);
    lowering.body()?;
    lowering.collect_shared(program);
    lowering.finish_vertex(program, clip_plane_count, [fixup, draw], point);
    Ok(())
}

/// Add an attribute per declared input the vertex declaration provides.
fn declare_inputs(
    builder: &mut FunctionBuilder,
    program: &DxsoProgram,
    provided_mask: u16,
) -> Result<[Option<Lanes>; FILE], AirError> {
    let mut inputs = [None; FILE];
    for Element { reg, .. } in elements(program) {
        if reg.kind != RegKind::Input {
            continue;
        }
        let input = inputs.get_mut(usize::from(reg.index));
        let input = input.ok_or(AirError::Unsupported("an input past v15"))?;
        if input.is_some() {
            continue;
        }
        let location = u8::try_from(reg.index).unwrap_or(u8::MAX);
        let value = if provided_mask & (1 << location) == 0 {
            zero_vector(builder)
        } else {
            builder.argument(Argument::Attribute(location))
        };
        *input = Some([value; 4]);
    }
    Ok(inputs)
}

/// Four zeros.
pub fn zero_vector(builder: &mut FunctionBuilder) -> Value {
    let zero = builder.f32(0.0);
    builder.vector(&[zero; 4])
}

/// The value of a struct's member.
pub fn member(builder: &mut FunctionBuilder, pointer: Value, member: i32) -> Value {
    let first = builder.i64(0);
    let member = builder.i32(member);
    let address = builder.element(pointer, &[first, member]);
    builder.load(address)
}

impl Extras {
    /// The semantics outside the fixed members, each once.
    fn new(program: &DxsoProgram) -> Result<Self, AirError> {
        let mut extras = Self {
            semantics: [Semantic::new(DeclUsage::Position, 0); EXTRAS],
            len: 0,
        };
        for element in elements(program) {
            let semantic = element.semantic;
            if output_register(element.reg).is_none() || fixed_member(semantic).is_some() {
                continue;
            }
            let Err(at) = extras.find(semantic) else {
                continue;
            };
            if extras.len == EXTRAS {
                return Err(AirError::Unsupported("more than 32 extra output semantics"));
            }
            extras.semantics.copy_within(at..extras.len, at + 1);
            extras.semantics[at] = semantic;
            extras.len += 1;
        }
        Ok(extras)
    }

    /// The position of a semantic, or where it belongs.
    fn find(&self, semantic: Semantic) -> Result<usize, usize> {
        let key = |semantic: Semantic| (semantic.usage() as u8, semantic.index());
        self.as_slice()
            .binary_search_by_key(&key(semantic), |&other| key(other))
    }

    fn as_slice(&self) -> &[Semantic] {
        &self.semantics[..self.len]
    }

    /// The place of the member that carries a semantic.
    fn member(&self, semantic: Semantic) -> usize {
        fixed_member(semantic)
            .unwrap_or_else(|| FIXED + self.find(semantic).unwrap_or_else(|at| at))
    }
}

/// The kind and the index of an output register as one number.
fn output_register(reg: Register) -> Option<usize> {
    let kind = OUTPUT_KINDS.iter().position(|&kind| kind == reg.kind)?;
    Some(kind * FILE + usize::from(reg.index))
}

impl Linkage {
    /// Give every declared output register a place.
    ///
    /// A register with one semantic is written straight to the member that
    /// carries it. One that several semantics share, or whose number sits in
    /// another lane than the first, gets a place of its own, and
    /// [`Lowering::collect_shared`] moves the lanes after the last write.
    fn new(program: &DxsoProgram) -> Result<Self, AirError> {
        let mut uses = [0_u8; OUTPUT_KINDS.len() * FILE];
        for element in elements(program) {
            let Some(register) = output_register(element.reg) else {
                continue;
            };
            if usize::from(element.reg.index) >= FILE {
                return Err(AirError::Unsupported("an output past register 15"));
            }
            uses[register] = uses[register].saturating_add(1);
        }
        let extras = Extras::new(program)?;
        let mut linkage = Self {
            places: [UNDECLARED; OUTPUT_KINDS.len() * FILE],
            extras,
            fog: None,
        };
        let mut shared = FIXED + EXTRAS;
        for element in elements(program) {
            let Some(register) = output_register(element.reg) else {
                continue;
            };
            let member = linkage.extras.member(element.semantic);
            if member == FOG {
                linkage.fog = Some((register, 1 << element.first_lane()));
            }
            if linkage.places[register] != UNDECLARED {
                continue;
            }
            let is_moved = element.is_scalar() && element.first_lane() != 0;
            let place = if uses[register] == 1 && !is_moved {
                member
            } else {
                shared += 1;
                shared - 1
            };
            if place >= PLACES {
                return Err(AirError::Unsupported(
                    "more than 16 shared output registers",
                ));
            }
            linkage.places[register] = u8::try_from(place).unwrap_or(UNDECLARED);
        }
        Ok(linkage)
    }

    /// The place of a declared register several semantics share, or `None`.
    fn shared(&self, reg: Register) -> Option<usize> {
        let place = usize::from(self.places[output_register(reg)?]);
        (FIXED + EXTRAS..PLACES).contains(&place).then_some(place)
    }
}

impl Outputs {
    /// The place a write to the lanes `mask` of `reg` goes; `None` if nothing reads it.
    pub fn place(&mut self, reg: Register, mask: u8) -> Result<Option<usize>, AirError> {
        let index = usize::from(reg.index);
        if let Some(linkage) = &self.linkage {
            let register = output_register(reg).ok_or(NOT_WRITABLE)?;
            let place = if index < FILE {
                linkage.places[register]
            } else {
                UNDECLARED
            };
            if place == UNDECLARED {
                mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                    "air: a vertex output without a declaration, its writes are dropped"
                );
                return Ok(None);
            }
            self.writes_fog |= linkage
                .fog
                .is_some_and(|(fog, lane)| fog == register && mask & lane != 0);
            return Ok(Some(place.into()));
        }
        match (reg.kind, index) {
            (RegKind::RastOut, 0) => Ok(Some(POSITION)),
            (RegKind::RastOut, 1) => {
                self.writes_fog = true;
                Ok(Some(FOG))
            }
            (RegKind::RastOut, 2) => Ok(Some(POINT_SIZE)),
            (RegKind::RastOut, _) => {
                mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                    "air: an unknown rasterizer output, its writes are dropped"
                );
                Ok(None)
            }
            (RegKind::AttrOut, 0 | 1) => Ok(Some(COLOR + index)),
            (RegKind::TexcoordOut, 0..FILE) => Ok(Some(TEXCOORD + index)),
            _ => Err(NOT_WRITABLE),
        }
    }
}

const NOT_WRITABLE: AirError = AirError::Unsupported("a register a vertex shader cannot write");

impl Lowering<'_> {
    /// Give the outputs the values D3D9 reads from one the shader never writes.
    ///
    /// The first colour is white, the fog factor leaves the pixel unfogged,
    /// the point has the size of the render state, and the rest is zero.
    fn preset_outputs(&mut self, program: &DxsoProgram, point_size: Value) {
        let one = self.builder.f32(1.0);
        let places = &mut self.registers[TEMPS..];
        places[COLOR] = [one; 4];
        places[FOG] = [one; 4];
        places[POINT_SIZE] = [point_size; 4];
        let Interface::Vertex(outputs) = &self.interface else {
            return;
        };
        let Some(linkage) = &outputs.linkage else {
            return;
        };
        let mut preset = [0_u8; SHARED];
        for element in elements(program) {
            let Some(place) = linkage.shared(element.reg) else {
                continue;
            };
            let value = match fixed_member(element.semantic) {
                Some(COLOR | FOG) => one,
                Some(POINT_SIZE) => point_size,
                _ => self.zero,
            };
            // Of two semantics on one lane the first decides.
            let preset = &mut preset[place - FIXED - EXTRAS];
            for lane in lanes(element.mask & !*preset) {
                places[place][usize::from(lane)] = value;
            }
            *preset |= element.mask;
        }
    }

    /// Copy the lanes of every shared register to the members that carry them.
    fn collect_shared(&mut self, program: &DxsoProgram) {
        let Interface::Vertex(Outputs {
            linkage: Some(linkage),
            ..
        }) = &self.interface
        else {
            return;
        };
        let places = &mut self.registers[TEMPS..];
        for element in elements(program) {
            let Some(place) = linkage.shared(element.reg) else {
                continue;
            };
            let value = places[place];
            let member = &mut places[linkage.extras.member(element.semantic)];
            if element.is_scalar() {
                *member = [value[element.first_lane()]; 4];
                continue;
            }
            for lane in lanes(element.mask) {
                member[usize::from(lane)] = value[usize::from(lane)];
            }
        }
    }

    /// Return the outputs after the fixed work of the vertex stage.
    fn finish_vertex(
        &mut self,
        program: &DxsoProgram,
        clip_plane_count: u8,
        [fixup, draw]: [Value; 2],
        [_, smallest, largest]: [Value; 3],
    ) {
        let (writes_fog, extras) = match &self.interface {
            Interface::Vertex(outputs) => (
                outputs.writes_fog,
                outputs.linkage.as_ref().map(|linkage| &linkage.extras),
            ),
            Interface::Pixel(_) => (false, None),
        };
        let builder = &mut *self.builder;
        let places = &mut self.registers[TEMPS..];
        if program.major < 3 {
            // Model 2 clamps the colours before they are interpolated.
            for lane in places[COLOR..COLOR + 2].as_flattened_mut() {
                *lane = builder.call(Intrinsic::Saturate, &[*lane]);
            }
        }
        if !writes_fog {
            // The fog factor then is the alpha of the second colour.
            places[FOG] = [places[COLOR + 1][3]; 4];
        }

        let position = places[POSITION];
        // The planes are in the space of the position the shader computed.
        let mut distances = [self.zero; MAX_CLIP_PLANES];
        let distances = &mut distances[..usize::from(clip_plane_count)];
        if !distances.is_empty() {
            let position = builder.vector(&position);
            for (plane, distance) in (0..).zip(&mut *distances) {
                let indices = [builder.i64(0), builder.i32(DRAW_CLIP), builder.i64(plane)];
                let plane = builder.element(draw, &indices);
                let plane = builder.load(plane);
                *distance = builder.call(Intrinsic::Dot4, &[position, plane]);
            }
        }

        let [x, y, z, w] = position;
        // Half a pixel to the right and down, where D3D9 has its pixel centres.
        let [x, y] = [(x, FIXUP_X), (y, FIXUP_Y)].map(|(value, axis)| {
            let offset = member(builder, fixup, axis);
            builder.call(Intrinsic::MulAdd, &[offset, w, value])
        });
        // Table fog adds the depth bias itself.
        let fog_z = builder.fdiv(z, w);
        let bias = member(builder, fixup, FIXUP_DEPTH_BIAS);
        let biased = builder.call(Intrinsic::MulAdd, &[bias, w, z]);
        // The bias moves no vertex across the near or the far plane.
        let clamped = builder.call(Intrinsic::Clamp, &[biased, self.zero, w]);
        let is_behind_near = builder.fcmp(FloatCompare::GreaterEqual, z, self.zero);
        let is_before_far = builder.fcmp(FloatCompare::LessEqual, z, w);
        let is_inside = builder.and(is_behind_near, is_before_far);
        let z = builder.select(is_inside, clamped, biased);
        places[POSITION] = [x, y, z, w];

        let size = places[POINT_SIZE][0];
        let size = builder.call(Intrinsic::Clamp, &[size, smallest, largest]);
        let scale = member(builder, fixup, FIXUP_SCALE);
        let size = builder.fmul(size, scale);

        let position = builder.vector(&places[POSITION]);
        builder.output(Output::Position, position);
        for (member, semantic) in fixed_varyings() {
            let value = builder.vector(&places[member]);
            builder.output(Output::Varying(semantic), value);
        }
        builder.output(Output::FogZ, fog_z);
        builder.output(Output::PointSize, size);
        for (member, &semantic) in (FIXED..).zip(extras.map_or(&[][..], Extras::as_slice)) {
            let value = builder.vector(&places[member]);
            builder.output(Output::Varying(semantic), value);
        }
        if !distances.is_empty() {
            let distances = builder.clip_distance_array(distances);
            builder.output(Output::ClipDistances, distances);
        }
        builder.ret();
    }
}
