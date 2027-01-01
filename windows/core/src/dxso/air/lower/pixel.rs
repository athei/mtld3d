//! The pixel stage: its signature, its input registers and what follows the shader.

use super::{
    super::{
        super::{
            VariantFlags, VariantKey,
            ir::{DxsoProgram, RegKind, Register, ShaderType},
            link::{MAX_LINKED_INPUTS, Semantic},
        },
        AirError, Argument, Buffer, FunctionBuilder, Stage, Value,
        linkage::{COLOR, POINT_SIZE, POSITION, POSITION1, TEXCOORD, fixed_member},
        parts::{Lanes, lanes, member, zero_vector},
        pixel_stage::{COLORS, End, Results, Varyings, pull_covered},
        sampling::{self, Samplers, Tables},
    },
    FILE, Interface, Lowering, Source, TEMPS, Usage, Workspace,
    constants::{Buffers, Constants},
    hidden_zero,
    linkage::{Element, elements},
    sample,
    sm1::ModelOne,
};
use crate::dxso::LOG_TARGET;

/// The place of the depth, behind the colours.
pub const DEPTH: usize = COLORS;
/// The place of the first texture register of model 1, behind the depth.
pub const TEXTURES: usize = DEPTH + 1;

/// Brings the position of a pixel, at most the width of a target, to one half or less.
const ROUND_SHARE: f32 = 0.5 / 16384.0;

/// The registers of a pixel shader that no declaration of an input names.
pub struct Inputs {
    /// The texture coordinates, which the models before 3 read by number.
    pub coordinates: [Value; FILE],
    /// The position of the pixel, where the shader declares it.
    position: Option<Value>,
    /// What scales the position to the size the application asked for.
    position_scale: Option<Value>,
    /// One for a front face and minus one for a back face, where the shader declares it.
    face: Option<Value>,
    /// Whether the shader gives the depth of the pixel.
    pub writes_depth: bool,
}

/// The inputs of a shader of model 3 outside the fixed members.
///
/// They are in the order of the variant's bits, and the value of one the
/// vertex shader does not write is `None`.
struct Extras([Option<(Semantic, Option<Value>)>; MAX_LINKED_INPUTS]);

/// Translate a pixel shader for a variant.
///
/// The colour of model 1 is what its first temporary holds at the end.
pub fn lower<'a>(
    workspace: Workspace<'a>,
    program: &'a DxsoProgram,
    variant: VariantKey,
) -> Result<(), AirError> {
    if program.shader_type != ShaderType::Pixel {
        return Err(AirError::Unsupported("a vertex shader as pixel stage"));
    }
    let usage = Usage::of(program);
    if usage.colors >> COLORS != 0 {
        return Err(NOT_WRITABLE);
    }
    let is_model_one = program.major < 2;
    if is_model_one && usage.has_flow {
        return Err(AirError::Unsupported("flow control in ps_1_x"));
    }
    let has = |flag| variant.flags.contains(flag);
    let slots = sample::declared(program)?;
    let mut special = elements(program).filter(|element| element.reg.kind == RegKind::MiscType);
    let declares = special.by_ref().fold(0_u8, |declared, element| {
        declared | 1_u8.checked_shl(element.reg.index.into()).unwrap_or(0)
    });
    let [declares_position, declares_face] = [declares & 1 != 0, declares & 2 != 0];

    let builder = &mut *workspace.builder;
    builder.begin(Stage::Pixel);
    let covered = if variant.flags.contains(VariantFlags::MULTISAMPLED) {
        Covered::of(program)
    } else {
        None
    };
    let members = covered.as_ref().map_or(0, Covered::members);
    let mut varyings = Varyings::declare(builder, variant, members);
    let mut extras = if program.major == 3 {
        Extras::declare(builder, program, variant, covered.as_ref())
    } else {
        Extras([None; MAX_LINKED_INPUTS])
    };
    varyings.place_sprite(builder, variant);
    let end = End::declare(builder, variant);
    let tables = Tables::declare(builder, variant);
    let mut buffer =
        |is_read: bool, buffer| is_read.then(|| builder.argument(Argument::Buffer(buffer)));
    let is_scaled = declares_position && has(VariantFlags::VPOS_SCALE);
    let scale = buffer(is_scaled, Buffer::PsDraw);
    let bump = buffer(is_model_one && program.uses_bump_env(), Buffer::BumpEnv);
    let int = buffer(usage.reads(RegKind::ConstInt), Buffer::PsInt);
    let bool = buffer(usage.reads(RegKind::ConstBool), Buffer::PsBool);
    let slots = sampling::declare(builder, slots, |slot| sampling::bound(variant, slot));
    let is_front = declares_face.then(|| builder.argument(Argument::FrontFacing));
    if covered.is_some() {
        pull_covered(builder, varyings.members.iter_mut().chain(extras.values()));
    }

    let zero = zero_vector(builder);
    let position = varyings.members[POSITION];
    let mut coordinates = [zero; FILE];
    coordinates.copy_from_slice(&varyings.members[TEXCOORD..][..FILE]);
    let face = is_front.map(|is_front| {
        let [front, back] = [1.0, -1.0].map(|value| builder.f32(value));
        builder.select(is_front, front, back)
    });
    let interface = Interface::Pixel(Inputs {
        coordinates,
        position: declares_position.then_some(position),
        position_scale: scale.map(|scale| member(builder, scale, 0)),
        face,
        writes_depth: usage.writes(RegKind::DepthOut),
    });
    let inputs = extras.inputs(program, &varyings, zero)?;
    let buffers = Buffers {
        float: end.float,
        int,
        bool,
        rows: None,
    };
    let constants = Constants::new(builder, program, buffers);
    let samplers = Samplers { slots, tables };
    let mut lowering = Lowering::new(workspace, program, constants, samplers, interface);
    if usage.hides_rounds() {
        let x = lowering.builder.extract(position, 0);
        lowering.first_round = hidden_zero(lowering.builder, x, ROUND_SHARE);
    }
    lowering.inputs = inputs;
    lowering.model_one = is_model_one.then(|| {
        let projected = u16::from(variant.tt_projected_mask) & !variant.cube_sampler_mask;
        ModelOne::new(program.minor, projected, bump)
    });
    lowering.take_slopes(&usage.candidates);
    lowering.body()?;
    if is_model_one {
        // The text of D3D9 has no limit here, but Microsoft's reference
        // rasterizer and WARP both do, ahead of the alpha test and the fog.
        let color = lowering.registers[0];
        lowering.registers[TEMPS] = color.map(|lane| lowering.builder.saturate(lane));
    }
    let depth = usage
        .writes(RegKind::DepthOut)
        .then(|| lowering.registers[TEMPS + DEPTH][0]);
    let results = Results {
        colors: &mut lowering.registers[TEMPS..][..COLORS],
        written: usage.colors,
        depth,
    };
    end.finish(lowering.builder, variant, &varyings, results);
    Ok(())
}

/// Whether the shader reads an input D3D9 keeps to the covered part of a pixel.
///
/// Without one its AIR is the same for a target with several samples per
/// pixel. Model 1 has no `_centroid` and reads its colours at the centre.
#[must_use]
pub fn reads_covered_inputs(program: &DxsoProgram) -> bool {
    let is_extra = |element: Element| fixed_member(element.semantic).is_none();
    program.shader_type == ShaderType::Pixel
        && program.major >= 2
        && Covered::of(program)
            .is_some_and(|covered| covered.members() != 0 || covered.semantics().any(is_extra))
}

/// What a shader reads at a covered place of the pixel.
///
/// D3D9 keeps the colours there from model 2 on, and what is declared with
/// `_centroid`. With one sample that place is the centre.
struct Covered<'a> {
    program: &'a DxsoProgram,
    /// The registers of inputs an instruction names, as [`input_bit`] has them.
    named: u32,
}

/// The bit of an input register: a texture coordinate of model 2, or `v#` behind those.
fn input_bit(reg: Register) -> u32 {
    let first = match reg.kind {
        RegKind::Addr => 0,
        RegKind::Input => FILE,
        _ => return 0,
    };
    let index = usize::from(reg.index);
    if index < FILE {
        1 << (first + index)
    } else {
        0
    }
}

impl<'a> Covered<'a> {
    /// `None` for model 1, which has no such inputs.
    fn of(program: &'a DxsoProgram) -> Option<Self> {
        if program.major < 2 {
            return None;
        }
        let mut named = 0;
        for inst in program.all_instructions() {
            for reg in inst.registers() {
                named |= input_bit(reg);
            }
            let mut relative = inst.srcs.iter().filter(|src| src.rel_addr.is_some());
            if relative.any(|src| src.reg.kind == RegKind::Input) {
                named |= u32::MAX << FILE;
            }
        }
        Some(Self { program, named })
    }

    const fn names(&self, bit: u32) -> bool {
        self.named & bit != 0
    }

    /// The declared inputs of model 3 it reads there.
    ///
    /// A semantic has one value in every register, so one declaration of
    /// several is enough. A register with several semantics has each of them
    /// at its own place.
    fn semantics(&self) -> impl Iterator<Item = Element> + '_ {
        let is_model_3 = self.program.major > 2;
        let inputs = || elements(self.program).filter(|input| input.reg.kind == RegKind::Input);
        inputs().filter(move |input| {
            let mut same = inputs().filter(|other| other.semantic == input.semantic);
            is_model_3 && self.names(input_bit(input.reg)) && same.any(|other| other.is_covered())
        })
    }

    fn has(&self, semantic: Semantic) -> bool {
        self.semantics().any(|input| input.semantic == semantic)
    }

    /// The fixed members among them, one bit each.
    fn members(&self) -> u32 {
        let program = self.program;
        let is_declared = |reg| elements(program).any(|element| element.reg == reg);
        let mut members = 0;
        // Model 2 reads the colours by number, as model 3 does without a declaration.
        for index in 0..2 {
            let reg = Register {
                kind: RegKind::Input,
                index,
            };
            let is_color = program.major == 2 || !is_declared(reg);
            if is_color && self.names(input_bit(reg)) {
                members |= 1 << (COLOR + usize::from(index));
            }
        }
        if program.major == 2 {
            let coordinates = elements(program)
                .filter(|element| element.reg.kind == RegKind::Addr && element.is_centroid);
            let declared = coordinates.fold(0, |all, element| all | input_bit(element.reg));
            members |= (declared & self.named) << TEXCOORD;
        }
        self.semantics()
            .filter_map(|input| fixed_member(input.semantic))
            .filter(|member| (POSITION1..POINT_SIZE).contains(member))
            .fold(members, |all, member| all | 1 << member)
    }
}

impl Extras {
    /// Add the semantics the vertex shader writes.
    fn declare(
        builder: &mut FunctionBuilder,
        program: &DxsoProgram,
        variant: VariantKey,
        covered: Option<&Covered<'_>>,
    ) -> Self {
        let mut extras = Self([None; MAX_LINKED_INPUTS]);
        let mut len = 0;
        for element in elements(program) {
            let semantic = element.semantic;
            let is_extra = element.reg.kind == RegKind::Input && fixed_member(semantic).is_none();
            if !is_extra || extras.find(semantic).is_some() {
                continue;
            }
            let Some(extra) = extras.0.get_mut(len) else {
                mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                    "air: a pixel shader with more extra inputs than link, the rest reads zero"
                );
                return extras;
            };
            let is_linked = variant.linked_input_mask & (1 << len) != 0;
            let is_covered = covered.is_some_and(|covered| covered.has(semantic));
            let value = is_linked.then(|| {
                builder.argument(if is_covered {
                    Argument::PulledVarying(semantic)
                } else {
                    Argument::Varying(semantic)
                })
            });
            *extra = Some((semantic, value));
            len += 1;
        }
        extras
    }

    /// The values of those the vertex shader writes.
    fn values(&mut self) -> impl Iterator<Item = &mut Value> {
        let extras = self.0.iter_mut().flatten();
        extras.filter_map(|(_, value)| value.as_mut())
    }

    /// The entry of a semantic outside the fixed members.
    fn find(&self, semantic: Semantic) -> Option<&(Semantic, Option<Value>)> {
        let mut extras = self.0.iter().flatten();
        extras.find(|(other, _)| *other == semantic)
    }

    /// The vector a semantic reads, zero for one no vertex shader wrote.
    fn read(&self, semantic: Semantic, varyings: &Varyings, zero: Value) -> Value {
        match fixed_member(semantic) {
            Some(POINT_SIZE) => zero,
            Some(member) => varyings.members[member],
            None => self
                .find(semantic)
                .and_then(|extra| extra.1)
                .unwrap_or(zero),
        }
    }

    /// Per input register and lane, the vector it reads.
    ///
    /// Model 2 reads the colours by number. Model 3 reads the semantic a
    /// declaration gives the register. With one semantic that includes the
    /// lanes the declaration leaves out; with several, each lane has the
    /// first semantic that covers it, or else the first of the register. A
    /// register without a declaration is a colour, as in model 2.
    fn inputs(
        &self,
        program: &DxsoProgram,
        varyings: &Varyings,
        zero: Value,
    ) -> Result<[Option<Lanes>; FILE], AirError> {
        let mut inputs = [None; FILE];
        for (input, &color) in inputs.iter_mut().zip(&varyings.members[COLOR..COLOR + 2]) {
            *input = Some([color; 4]);
        }
        if program.major < 3 {
            return Ok(inputs);
        }
        let mut covered = [0_u8; FILE];
        for element in elements(program) {
            if element.reg.kind != RegKind::Input {
                continue;
            }
            let index = usize::from(element.reg.index);
            if index >= FILE {
                return Err(AirError::Unsupported("an input past v15"));
            }
            let vector = self.read(element.semantic, varyings, zero);
            let input = match &mut inputs[index] {
                Some(input) if covered[index] != 0 => input,
                input => input.insert([vector; 4]),
            };
            for lane in lanes(element.mask & !covered[index]) {
                input[usize::from(lane)] = vector;
            }
            covered[index] |= element.mask;
        }
        Ok(inputs)
    }
}

impl Inputs {
    /// Whether the position of a pixel is one more than that of the pixel before it.
    pub const fn counts_pixels(&self) -> bool {
        self.position.is_some() && self.position_scale.is_none()
    }

    /// The value of a register only a pixel shader reads.
    pub fn source(&self, reg: Register, zero: Value) -> Result<Source, AirError> {
        let index = usize::from(reg.index);
        match (reg.kind, index) {
            (RegKind::MiscType, _) => {
                let value = match index {
                    0 => self.position.map(|center| Source::PixelPosition {
                        center,
                        scale: self.position_scale,
                    }),
                    1 => self.face.map(Source::Splat),
                    _ => None,
                };
                if value.is_none() {
                    mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                        "air: vPos or vFace read without a declaration, it reads zero"
                    );
                }
                Ok(value.unwrap_or(Source::Splat(zero)))
            }
            _ => Err(AirError::Unsupported(
                "a register a pixel shader cannot read",
            )),
        }
    }
}

const NOT_WRITABLE: AirError = AirError::Unsupported("a register a pixel shader cannot write");

/// The place of an output register.
pub const fn place(reg: Register, is_model_one: bool) -> Result<usize, AirError> {
    let index = reg.index as usize;
    match reg.kind {
        RegKind::ColorOut if index < COLORS => Ok(index),
        RegKind::DepthOut => Ok(DEPTH),
        RegKind::Addr if is_model_one && index < FILE => Ok(TEXTURES + index),
        _ => Err(NOT_WRITABLE),
    }
}
