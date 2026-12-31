//! The pixel stage: its signature, its input registers and what follows the shader.

use super::{
    super::{
        super::{
            VariantFlags, VariantKey,
            ir::{DxsoProgram, RegKind, Register, ShaderType},
            link::{MAX_LINKED_INPUTS, Semantic},
        },
        AirError, Argument, Buffer, FunctionBuilder, Stage, Value,
        linkage::{COLOR, FIXED, POINT_SIZE, POSITION, TEXCOORD, fixed_member},
        parts::{Lanes, lanes, member, zero_vector},
        pixel_stage::{COLORS, End, Results, Varyings},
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

/// The members of both colours, one bit each.
const BOTH_COLORS: u32 = 0b11 << COLOR;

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
    let mut varyings = Varyings::declare(builder, variant, centroids(program, variant));
    let extras = if program.major == 3 {
        Extras::declare(builder, program, variant)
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
    });
    let inputs = extras.inputs(program, &varyings, zero)?;
    let buffers = Buffers {
        float: end.float,
        int,
        bool,
    };
    let constants = Constants::new(program, &usage, buffers);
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

/// Whether the shader has an input D3D9 keeps to the covered part of a pixel.
///
/// Without one its AIR is the same for a target with several samples per
/// pixel. Model 1 has no `_centroid` and reads its colours at the centre.
#[must_use]
pub fn reads_covered_inputs(program: &DxsoProgram) -> bool {
    program.shader_type == ShaderType::Pixel
        && program.major >= 2
        && (program.reads_color_input() || covered(program).next().is_some())
}

/// The declarations of inputs to keep to the covered part of a pixel.
///
/// Model 2 reads its colours by number, so they are not among them.
fn covered(program: &DxsoProgram) -> impl Iterator<Item = Element> {
    let kind = if program.major == 2 {
        RegKind::Addr
    } else {
        RegKind::Input
    };
    elements(program).filter(move |element| element.reg.kind == kind && element.is_covered())
}

/// The fixed members the shader reads at a covered place of the pixel, one bit each.
///
/// With one sample that place is the centre, and Metal takes longer to find
/// it. Metal interpolates a semantic in one way, so one declaration of several
/// is enough. A register with several semantics has each of them in its own way.
fn centroids(program: &DxsoProgram, variant: VariantKey) -> u32 {
    if variant.multisampled == 0 || program.major < 2 {
        return 0;
    }
    let members = covered(program).filter_map(|element| match element.reg.kind {
        RegKind::Addr => Some(TEXCOORD + usize::from(element.reg.index)),
        _ => fixed_member(element.semantic),
    });
    let members = members.filter(|&member| member < FIXED);
    members.fold(BOTH_COLORS, |all, member| all | 1 << member)
}

impl Extras {
    /// Add the semantics the vertex shader writes.
    fn declare(builder: &mut FunctionBuilder, program: &DxsoProgram, variant: VariantKey) -> Self {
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
            let is_centroid = variant.multisampled != 0
                && covered(program).any(|other| other.semantic == semantic);
            let value = is_linked.then(|| {
                builder.argument(if is_centroid {
                    Argument::CentroidVarying(semantic)
                } else {
                    Argument::Varying(semantic)
                })
            });
            *extra = Some((semantic, value));
            len += 1;
        }
        extras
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
