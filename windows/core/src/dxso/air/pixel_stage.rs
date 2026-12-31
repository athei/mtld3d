//! The parts of a pixel stage its variant decides: the varyings and what follows the colour.

use mtld3d_types::{
    D3DCMP_ALWAYS, D3DCMP_EQUAL, D3DCMP_GREATER, D3DCMP_GREATEREQUAL, D3DCMP_LESS,
    D3DCMP_LESSEQUAL, D3DCMP_NEVER, D3DCMP_NOTEQUAL, D3DFOG_EXP, D3DFOG_EXP2,
};

use super::{
    super::{VariantFlags, VariantKey, link::MAX_LINKED_INPUTS},
    Argument, Buffer, FloatCompare, FunctionBuilder, IntCompare, Intrinsic, Output, Ty, Value,
    linkage::{COLOR, FIXED, FOG, POSITION, TEXCOORD, fixed_varyings},
    parts::{Lanes, discard_where, load_row},
    sampling::Tables,
};
use crate::dxso::LOG_TARGET;

/// Render targets a pixel stage writes.
pub const COLORS: usize = 4;

/// The most varyings a stage can interpolate itself.
const MAX_PULLED: usize = FIXED + MAX_LINKED_INPUTS;

/// Texture coordinates a point sprite replaces.
const SPRITE_COORDINATES: usize = 8;

/// The varyings every pixel stage has.
pub struct Varyings {
    pub members: [Value; FIXED],
    fog_z: Value,
}

/// What the end of the stage reads besides the colours.
pub struct End {
    /// The rows of the constant file, or of the fixed-function constants.
    pub float: Value,
    alpha_reference: Option<Value>,
    fog: Option<Value>,
}

/// What the stage computed.
pub struct Results<'a> {
    /// The colour of each target.
    pub colors: &'a mut [Lanes],
    /// The targets with a colour, one bit each; the first always counts.
    pub written: u8,
    /// The depth, where the stage replaces it.
    pub depth: Option<Value>,
}

impl Varyings {
    /// Add the position and the fixed varyings.
    ///
    /// The members in `covered`, one bit each, are addresses until
    /// [`pull_covered`] has interpolated them. The others are the values of the
    /// centre, which the triangle can miss with multisampling.
    pub fn declare(builder: &mut FunctionBuilder, variant: VariantKey, covered: u32) -> Self {
        let position = builder.argument(Argument::Position);
        let mut members = [position; FIXED];
        let is_flat = variant.flags.contains(VariantFlags::FLAT_SHADE);
        for (member, semantic) in fixed_varyings() {
            let is_color = (COLOR..FOG).contains(&member);
            members[member] = builder.argument(if is_flat && is_color {
                Argument::FlatVarying(semantic)
            } else if covered & (1 << member) != 0 {
                Argument::PulledVarying(semantic)
            } else {
                Argument::Varying(semantic)
            });
        }
        let fog_z = builder.argument(Argument::FogZ);
        Self { members, fog_z }
    }

    /// Give a point sprite the position within the point as its texture coordinates.
    pub fn place_sprite(&mut self, builder: &mut FunctionBuilder, variant: VariantKey) {
        if !variant.flags.contains(VariantFlags::POINT_SPRITE) {
            return;
        }
        let point = builder.argument(Argument::PointCoord);
        let zero = builder.f32(0.0);
        let [x, y] = [0, 1].map(|lane| builder.extract(point, lane));
        let coordinate = builder.vector(&[x, y, zero, zero]);
        self.members[TEXCOORD..][..SPRITE_COORDINATES].fill(coordinate);
    }
}

/// Interpolate the varyings among `inputs` that are addresses, and put the values there.
///
/// A value is that of a place the triangle covers and never leaves the range
/// of its corners. If it covers every sample, that place is the centre, as
/// `air.centroid` has it too. Metal takes much longer for the other places,
/// so only the pixels of an edge ask for one. An input Metal itself has at the
/// centroid would have another slope behind a discard than ahead of it.
///
/// The arguments of the function end here.
pub fn pull_covered<'a>(
    builder: &mut FunctionBuilder,
    inputs: impl Iterator<Item = &'a mut Value>,
) {
    let mut pulled = [const { None }; MAX_PULLED];
    for (place, input) in pulled
        .iter_mut()
        .zip(inputs.filter(|input| builder.ty(**input) == Ty::Interpolant))
    {
        *place = Some(input);
    }
    if pulled[0].is_none() {
        return;
    }
    let samples = builder.argument(Argument::CoveredSamples);
    let addresses = pulled.each_ref().map(|input| input.as_deref().copied());
    let interpolate = |builder: &mut FunctionBuilder, intrinsic| {
        addresses.map(|address| address.map(|address| builder.call(intrinsic, &[address])))
    };
    let centers = interpolate(builder, Intrinsic::InterpolateCenter);
    let [zero, all] = [0, -1].map(|value| builder.i32(value));
    let count = builder.call(Intrinsic::SampleCount, &[zero]);
    let past = builder.shift_left(all, count);
    let whole = builder.xor(past, all);
    let is_edge = builder.icmp(IntCompare::NotEqual, samples, whole);
    let entry = builder.current_block();
    let [edge, rest] = [entry; 2].map(|dominator| builder.block(dominator));
    builder.br_if(is_edge, edge, rest);
    builder.start_block(edge);
    let covered = interpolate(builder, Intrinsic::InterpolateCentroid);
    builder.br(rest);
    builder.start_block(rest);
    let values = pulled.into_iter().zip(centers.into_iter().zip(covered));
    for (input, values) in values {
        if let (Some(input), (Some(center), Some(covered))) = (input, values) {
            *input = builder.phi(Ty::V4F32, 2);
            builder.set_source(*input, 0, center, entry);
            builder.set_source(*input, 1, covered, edge);
        }
    }
}

impl Tables {
    /// Add the tables the samples of a pixel stage read.
    pub fn declare(builder: &mut FunctionBuilder, variant: VariantKey) -> Self {
        let mut table =
            |is_read: bool, buffer| is_read.then(|| builder.argument(Argument::Buffer(buffer)));
        let has_bias = variant.flags.contains(VariantFlags::LOD_BIAS);
        Self {
            lod_bias: table(has_bias, Buffer::LodBias),
            subtexel: table(variant.point_filter_mask != 0, Buffer::Subtexel),
            vertex_lod: None,
        }
    }
}

impl End {
    /// Add the constants, then the buffers the variant reads.
    pub fn declare(builder: &mut FunctionBuilder, variant: VariantKey) -> Self {
        let float = builder.argument(Argument::Buffer(Buffer::PsFloat));
        let mut buffer =
            |is_read: bool, buffer| is_read.then(|| builder.argument(Argument::Buffer(buffer)));
        // The variant has zero for a test every pixel passes.
        let has_test = !matches!(u32::from(variant.alpha_func), 0 | D3DCMP_ALWAYS);
        let has_fog =
            variant.flags.contains(VariantFlags::VERTEX_FOG) || variant.fog_table_mode != 0;
        Self {
            float,
            alpha_reference: buffer(has_test, Buffer::AlphaRef),
            fog: buffer(has_fog, Buffer::Fog),
        }
    }

    /// Test the alpha, blend the fog and return the results.
    ///
    /// The colours of the targets the pass has, the depth and the sample mask
    /// end the function.
    pub fn finish(
        &self,
        builder: &mut FunctionBuilder,
        variant: VariantKey,
        varyings: &Varyings,
        results: Results<'_>,
    ) {
        let has = |flag| variant.flags.contains(flag);
        let Results {
            colors,
            written,
            depth,
        } = results;
        if let Some(reference) = self.alpha_reference {
            test_alpha(builder, variant.alpha_func, colors[0][3], reference);
        }
        if let Some(fog) = self.fog {
            blend_fog(builder, variant, varyings, fog, &mut colors[0]);
        }
        let exported = (written & variant.color_out_mask) | 1;
        let encoded = if has(VariantFlags::SRGB_WRITE) {
            exported & !(variant.color_out_mask >> 4)
        } else {
            0
        };
        for (target, color) in (0_u8..).zip(colors) {
            if exported & (1 << target) == 0 {
                continue;
            }
            if encoded & (1 << target) != 0 {
                builder.allow_non_finite();
                for lane in &mut color[..3] {
                    *lane = encode_srgb(builder, *lane);
                }
            }
            let color = builder.vector(color);
            builder.output(Output::Color(target), color);
        }
        if let Some(depth) = depth
            && !has(VariantFlags::NO_DEPTH_ATTACHMENT)
        {
            builder.output(Output::Depth, depth);
        }
        if has(VariantFlags::SAMPLE_MASK) {
            let mask = builder.i32(variant.sample_mask.into());
            builder.output(Output::SampleMask, mask);
        }
        builder.ret();
    }
}

/// Discard the pixels whose alpha fails the comparison with the reference.
fn test_alpha(builder: &mut FunctionBuilder, function: u8, alpha: Value, reference: Value) {
    let passes = match u32::from(function) {
        D3DCMP_NEVER => {
            builder.discard();
            return;
        }
        D3DCMP_LESS => FloatCompare::Less,
        D3DCMP_EQUAL => FloatCompare::Equal,
        D3DCMP_LESSEQUAL => FloatCompare::LessEqual,
        D3DCMP_GREATER => FloatCompare::Greater,
        D3DCMP_NOTEQUAL => FloatCompare::NotEqual,
        D3DCMP_GREATEREQUAL => FloatCompare::GreaterEqual,
        _ => {
            mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                "air: unknown alpha function {function}, every pixel passes"
            );
            return;
        }
    };
    let reference = builder.load(reference);
    let passes = builder.fcmp(passes, alpha, reference);
    let fails = builder.not(passes);
    discard_where(builder, fails);
}

/// Blend a colour with the fog colour; the alpha stays.
fn blend_fog(
    builder: &mut FunctionBuilder,
    variant: VariantKey,
    varyings: &Varyings,
    fog: Value,
    color: &mut Lanes,
) {
    let factor = if variant.fog_table_mode == 0 {
        let factor = builder.extract(varyings.members[FOG], 0);
        builder.call(Intrinsic::Saturate, &[factor])
    } else {
        table_fog(builder, variant, varyings, fog)
    };
    let fog_color = load_row(builder, fog, 0);
    for (lane, color) in (0_u8..3).zip(color) {
        let fog_color = builder.extract(fog_color, lane);
        *color = builder.call(Intrinsic::Mix, &[fog_color, *color, factor]);
    }
}

/// The fog factor of the pixel's own depth.
fn table_fog(
    builder: &mut FunctionBuilder,
    variant: VariantKey,
    varyings: &Varyings,
    fog: Value,
) -> Value {
    let parameters = load_row(builder, fog, 1);
    let [start, end, density, bias] = [0, 1, 2, 3].map(|lane| builder.extract(parameters, lane));
    let [zero, one] = [0.0, 1.0].map(|value| builder.f32(value));
    let depth = if variant.flags.contains(VariantFlags::FOG_SOURCE_W) {
        let w = builder.extract(varyings.members[POSITION], 3);
        builder.fdiv(one, w)
    } else {
        // Hardware fogs the depth with its bias.
        builder.fadd(varyings.fog_z, bias)
    };
    let exponent = match u32::from(variant.fog_table_mode) {
        D3DFOG_EXP => {
            let density = builder.fneg(density);
            builder.fmul(density, depth)
        }
        D3DFOG_EXP2 => {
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
            let step = builder.select(is_before, one, zero);
            let is_step = builder.fcmp(FloatCompare::Equal, range, zero);
            return builder.select(is_step, step, factor);
        }
    };
    let factor = builder.call(Intrinsic::PreciseExp, &[exponent]);
    builder.call(Intrinsic::Saturate, &[factor])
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
