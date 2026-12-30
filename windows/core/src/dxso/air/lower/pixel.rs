//! The pixel stage: its signature, its input registers and what follows the shader.

use super::{
    super::{
        super::{
            VariantFlags, VariantKey, bound_sampler_type,
            ir::{DxsoProgram, RegKind, Register, ShaderType},
            link::{MAX_LINKED_INPUTS, Semantic},
        },
        AirError, Argument, Buffer, FloatCompare, FunctionBuilder, Intrinsic, Output, Stage,
        TextureKind, Value,
    },
    FILE, Interface, Lanes, Lowering, Source, TEMPS, Usage, Workspace,
    constants::{Buffers, Constants},
    hidden_zero, lanes,
    linkage::{
        COLOR, FIXED, FOG, POINT_SIZE, POSITION, TEXCOORD, elements, fixed_member, fixed_varyings,
    },
    load_row,
    sample::{self, Read, Samplers, Tables},
    sm1::ModelOne,
    vertex::{member, zero_vector},
};
use crate::dxso::LOG_TARGET;

/// Render targets a pixel shader writes.
pub const COLORS: usize = 4;
/// The place of the depth, behind the colours.
pub const DEPTH: usize = COLORS;
/// The place of the first texture register of model 1, behind the depth.
pub const TEXTURES: usize = DEPTH + 1;

/// Brings the position of a pixel, at most the width of a target, to one half or less.
const ROUND_SHARE: f32 = 0.5 / 16384.0;

/// Texture coordinates a point sprite replaces.
const SPRITE_COORDINATES: usize = 8;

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

/// The varyings of the stage.
struct Varyings {
    members: [Value; FIXED],
    fog_z: Value,
    /// The semantics outside the fixed members, in the order of the variant's bits.
    ///
    /// The value is `None` where the vertex shader does not write it.
    extras: [Option<(Semantic, Option<Value>)>; MAX_LINKED_INPUTS],
}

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
    let mut varyings = Varyings::declare(builder, program, variant);
    if has(VariantFlags::POINT_SPRITE) {
        let point = builder.argument(Argument::PointCoord);
        varyings.replace_coordinates(builder, point);
    }
    let mut buffer =
        |is_read: bool, buffer| is_read.then(|| builder.argument(Argument::Buffer(buffer)));
    let float = buffer(true, Buffer::PsFloat);
    let alpha_reference = buffer(!matches!(variant.alpha_func, 0 | 8), Buffer::AlphaRef);
    let has_fog = variant.fog_mode != 0 || variant.fog_table_mode != 0;
    let fog = buffer(has_fog, Buffer::Fog);
    let tables = Tables {
        lod_bias: buffer(has(VariantFlags::LOD_BIAS), Buffer::LodBias),
        subtexel: buffer(variant.point_filter_mask != 0, Buffer::Subtexel),
        vertex_lod: None,
    };
    let is_scaled = declares_position && has(VariantFlags::VPOS_SCALE);
    let scale = buffer(is_scaled, Buffer::PsDraw);
    let bump = buffer(is_model_one && program.uses_bump_env(), Buffer::BumpEnv);
    let int = buffer(usage.reads(RegKind::ConstInt), Buffer::PsInt);
    let bool = buffer(usage.reads(RegKind::ConstBool), Buffer::PsBool);
    let slots = sample::declare(builder, slots, |slot| bound(variant, slot));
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
    let inputs = varyings.inputs(program, zero)?;
    let buffers = Buffers {
        float: float.unwrap_or(zero),
        int,
        bool,
    };
    let constants = Constants::new(program, &usage, buffers);
    let samplers = Samplers { slots, tables };
    let mut lowering = Lowering::new(workspace, program, constants, samplers, interface);
    if usage.counted_loops > 0 {
        let x = lowering.builder.extract(position, 0);
        lowering.first_round = hidden_zero(lowering.builder, x, ROUND_SHARE);
    }
    lowering.inputs = inputs;
    lowering.model_one = is_model_one.then(|| {
        let projected = u16::from(variant.tt_projected_mask) & !variant.cube_sampler_mask;
        ModelOne::new(program.minor, projected, bump)
    });
    lowering.body()?;
    if is_model_one {
        lowering.registers[TEMPS] = lowering.registers[0];
    }
    if let Some(reference) = alpha_reference {
        lowering.test_alpha(variant.alpha_func, reference);
    }
    if let Some(fog) = fog {
        lowering.blend_fog(variant, &varyings, fog);
    }
    lowering.finish_pixel(&usage, variant);
    Ok(())
}

/// The type of a sampler slot's texture and how the shader reads it.
fn bound(variant: VariantKey, slot: u8) -> (TextureKind, Read) {
    let has = |mask: u16| mask & (1 << slot) != 0;
    let is_depth = has(variant.depth_sampler_mask);
    let kind = if is_depth {
        TextureKind::Depth2d
    } else {
        sample::color_kind(bound_sampler_type(variant, slot.into()))
    };
    let read = if has(variant.fetch4_mask) {
        let is_alpha = !is_depth && has(variant.fetch4_alpha_mask);
        Read::Gather {
            component: if is_alpha { 3 } else { 0 },
        }
    } else if is_depth && has(variant.depth_fetch_mask) {
        if has(variant.raw_depth_red_mask) {
            Read::RedDepth
        } else {
            Read::Depth
        }
    } else if is_depth {
        Read::Compare
    } else if matches!(kind, TextureKind::Color2d) && has(variant.point_filter_mask) {
        Read::Point
    } else {
        Read::Color
    };
    (kind, read)
}

impl Varyings {
    /// Add the fixed varyings and the others the vertex shader writes.
    fn declare(builder: &mut FunctionBuilder, program: &DxsoProgram, variant: VariantKey) -> Self {
        let position = builder.argument(Argument::Position);
        let mut members = [position; FIXED];
        let is_flat = variant.flags.contains(VariantFlags::FLAT_SHADE);
        for (member, semantic) in fixed_varyings() {
            let is_color = (COLOR..FOG).contains(&member);
            members[member] = builder.argument(if is_flat && is_color {
                Argument::FlatVarying(semantic)
            } else {
                Argument::Varying(semantic)
            });
        }
        let fog_z = builder.argument(Argument::FogZ);
        let mut varyings = Self {
            members,
            fog_z,
            extras: [None; MAX_LINKED_INPUTS],
        };
        if program.major == 3 {
            varyings.declare_extras(builder, program, variant.linked_input_mask);
        }
        varyings
    }

    fn declare_extras(
        &mut self,
        builder: &mut FunctionBuilder,
        program: &DxsoProgram,
        linked_mask: u8,
    ) {
        let mut len = 0;
        for element in elements(program) {
            let semantic = element.semantic;
            let is_extra = element.reg.kind == RegKind::Input && fixed_member(semantic).is_none();
            if !is_extra || self.extra(semantic).is_some() {
                continue;
            }
            let Some(extra) = self.extras.get_mut(len) else {
                mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                    "air: a pixel shader with more extra inputs than link, the rest reads zero"
                );
                return;
            };
            let is_linked = linked_mask & (1 << len) != 0;
            let value = is_linked.then(|| builder.argument(Argument::Varying(semantic)));
            *extra = Some((semantic, value));
            len += 1;
        }
    }

    /// The entry of a semantic outside the fixed members.
    fn extra(&self, semantic: Semantic) -> Option<&(Semantic, Option<Value>)> {
        let mut extras = self.extras.iter().flatten();
        extras.find(|(other, _)| *other == semantic)
    }

    /// Give a point sprite the position within the point as its texture coordinates.
    fn replace_coordinates(&mut self, builder: &mut FunctionBuilder, point: Value) {
        let zero = builder.f32(0.0);
        let [x, y] = [0, 1].map(|lane| builder.extract(point, lane));
        let coordinate = builder.vector(&[x, y, zero, zero]);
        self.members[TEXCOORD..][..SPRITE_COORDINATES].fill(coordinate);
    }

    /// The vector a semantic reads, zero for one no vertex shader wrote.
    fn read(&self, semantic: Semantic, zero: Value) -> Value {
        match fixed_member(semantic) {
            Some(POINT_SIZE) => zero,
            Some(member) => self.members[member],
            None => self
                .extra(semantic)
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
        zero: Value,
    ) -> Result<[Option<Lanes>; FILE], AirError> {
        let mut inputs = [None; FILE];
        for (input, &color) in inputs.iter_mut().zip(&self.members[COLOR..COLOR + 2]) {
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
            let vector = self.read(element.semantic, zero);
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

impl Lowering<'_> {
    /// Discard the pixels whose alpha fails the comparison with the reference.
    fn test_alpha(&mut self, function: u8, reference: Value) {
        let passes = match function {
            1 => {
                self.builder.discard();
                return;
            }
            2 => FloatCompare::Less,
            3 => FloatCompare::Equal,
            4 => FloatCompare::LessEqual,
            5 => FloatCompare::Greater,
            6 => FloatCompare::NotEqual,
            7 => FloatCompare::GreaterEqual,
            _ => {
                mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                    "air: unknown alpha function {function}, every pixel passes"
                );
                return;
            }
        };
        let [.., alpha] = self.registers[TEMPS];
        let reference = self.builder.load(reference);
        let passes = self.builder.fcmp(passes, alpha, reference);
        let fails = self.builder.not(passes);
        self.discard_where(fails);
    }

    /// Blend the first colour with the fog colour; the alpha stays.
    fn blend_fog(&mut self, variant: VariantKey, varyings: &Varyings, fog: Value) {
        let factor = if variant.fog_table_mode == 0 {
            let factor = self.builder.extract(varyings.members[FOG], 0);
            self.builder.call(Intrinsic::Saturate, &[factor])
        } else {
            self.table_fog(variant, varyings, fog)
        };
        let fog_color = load_row(self.builder, fog, 0);
        for lane in 0..3_u8 {
            let fog_color = self.builder.extract(fog_color, lane);
            let color = &mut self.registers[TEMPS][usize::from(lane)];
            *color = self
                .builder
                .call(Intrinsic::Mix, &[fog_color, *color, factor]);
        }
    }

    /// The fog factor of the pixel's own depth.
    fn table_fog(&mut self, variant: VariantKey, varyings: &Varyings, fog: Value) -> Value {
        let builder = &mut *self.builder;
        let parameters = load_row(builder, fog, 1);
        let [start, end, density, bias] =
            [0, 1, 2, 3].map(|lane| builder.extract(parameters, lane));
        let one = builder.f32(1.0);
        let depth = if variant.flags.contains(VariantFlags::FOG_SOURCE_W) {
            let w = builder.extract(varyings.members[POSITION], 3);
            builder.fdiv(one, w)
        } else {
            // Hardware fogs the depth with its bias.
            builder.fadd(varyings.fog_z, bias)
        };
        let exponent = match variant.fog_table_mode {
            1 => {
                let density = builder.fneg(density);
                builder.fmul(density, depth)
            }
            2 => {
                let depth = builder.fmul(density, depth);
                let negative = builder.fneg(depth);
                builder.fmul(negative, depth)
            }
            _ => {
                let range = builder.fsub(end, start);
                let distance = builder.fsub(end, depth);
                let factor = builder.fdiv(distance, range);
                let factor = builder.call(Intrinsic::Saturate, &[factor]);
                // Without a range, fog is a step at its end.
                let is_before = builder.fcmp(FloatCompare::Less, depth, end);
                let step = builder.select(is_before, one, self.zero);
                let is_step = builder.fcmp(FloatCompare::Equal, range, self.zero);
                return builder.select(is_step, step, factor);
            }
        };
        let factor = builder.call(Intrinsic::PreciseExp, &[exponent]);
        builder.call(Intrinsic::Saturate, &[factor])
    }

    /// Return the colours the pass has targets for, the depth and the sample mask.
    fn finish_pixel(&mut self, usage: &Usage, variant: VariantKey) {
        let has = |flag| variant.flags.contains(flag);
        let exported = (usage.colors & variant.color_out_mask) | 1;
        let encoded = if has(VariantFlags::SRGB_WRITE) {
            exported & !(variant.color_out_mask >> 4)
        } else {
            0
        };
        for target in 0..4_u8 {
            if exported & (1 << target) == 0 {
                continue;
            }
            let mut color = self.registers[TEMPS + usize::from(target)];
            if encoded & (1 << target) != 0 {
                self.builder.allow_non_finite();
                for lane in &mut color[..3] {
                    *lane = encode_srgb(self.builder, *lane);
                }
            }
            let color = self.builder.vector(&color);
            self.builder.output(Output::Color(target), color);
        }
        if usage.writes(RegKind::DepthOut) && !has(VariantFlags::NO_DEPTH_ATTACHMENT) {
            let [depth, ..] = self.registers[TEMPS + DEPTH];
            self.builder.output(Output::Depth, depth);
        }
        if has(VariantFlags::SAMPLE_MASK) {
            let mask = self.builder.i32(variant.sample_mask.into());
            self.builder.output(Output::SampleMask, mask);
        }
        self.builder.ret();
    }
}

/// The sRGB encoding of a linear value.
fn encode_srgb(builder: &mut FunctionBuilder, value: Value) -> Value {
    let [slope, zero, exponent, scale, offset, end] =
        [12.92, 0.0, 1.0 / 2.4, 1.055, -0.055, 0.003_130_8].map(|number| builder.f32(number));
    let line = builder.fmul(value, slope);
    let positive = builder.call(Intrinsic::Max, &[value, zero]);
    let power = builder.call(Intrinsic::Pow, &[positive, exponent]);
    let curve = builder.call(Intrinsic::MulAdd, &[power, scale, offset]);
    let is_dark = builder.fcmp(FloatCompare::LessEqual, value, end);
    builder.select(is_dark, line, curve)
}
