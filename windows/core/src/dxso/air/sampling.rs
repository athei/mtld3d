//! Samples of a bound texture.
//!
//! The texture bound to a slot decides how a sample reads it: a pixel stage
//! gets it from the variant, a vertex shader from the kinds of its samplers.

use super::{
    super::{VariantKey, bound_sampler_type, ir::TextureType},
    AirError, Argument, FloatCompare, FunctionBuilder, Intrinsic, Lod, TextureKind, Value,
    parts::{Lanes, lanes, load_row},
};

/// Sampler slots of a stage.
pub const SLOTS: usize = 16;

/// The lanes of a gathered texel in the order Fetch4 returns them.
const FETCH4_ORDER: [u8; 4] = [2, 0, 1, 3];

/// The order of the lanes of a register.
const IN_ORDER: [u8; 4] = [0, 1, 2, 3];

/// The samplers of a stage and the tables their samples read.
pub struct Samplers {
    pub slots: [Option<Slot>; SLOTS],
    pub tables: Tables,
}

/// Buffers with a row per sampler slot, for the variants that have them.
#[derive(Default)]
pub struct Tables {
    /// Pixel: bias, gradient scale, bias of an explicit level, finest level.
    pub lod_bias: Option<Value>,
    /// Vertex: bias of an explicit level, finest level.
    pub vertex_lod: Option<Value>,
    /// Pixel: what moves a point sample onto the sub-texel grid of D3D9.
    pub subtexel: Option<Value>,
}

/// A sampler the stage reads.
// Copy: a few words, read out of the slot array while the builder is borrowed.
#[derive(Clone, Copy)]
pub struct Slot {
    texture: Value,
    sampler: Value,
    /// Whether the coordinate has three lanes, for a cube or a volume.
    pub is_deep: bool,
    pub read: Read,
}

/// How a slot is read.
// Copy: a two-byte tag, part of `Slot`.
#[derive(Clone, Copy)]
pub enum Read {
    /// A filtered colour.
    Color,
    /// A colour of a 2D texture without filtering.
    Point,
    /// The result of a comparison with the third lane of the coordinate.
    Compare,
    /// The stored depth, in every lane.
    Depth,
    /// The stored depth in the first lane, then 0, 0 and 1.
    RedDepth,
    /// One component of four texels.
    Gather { component: u8 },
}

/// A texel before the swizzle of the sampler operand.
pub enum Texel {
    Vector(Value),
    Gathered(Value),
    Splat(Value),
    Red(Value),
}

/// Add the texture and sampler arguments of `slots`, in order.
pub fn declare(
    builder: &mut FunctionBuilder,
    slots: u16,
    bound: impl Fn(u8) -> (TextureKind, Read),
) -> [Option<Slot>; SLOTS] {
    let mut result = [None; SLOTS];
    for (index, slot) in (0_u8..).zip(&mut result) {
        if slots & (1 << index) != 0 {
            let (kind, read) = bound(index);
            *slot = Some(Slot {
                texture: builder.argument(Argument::Texture(kind, index)),
                sampler: builder.argument(Argument::Sampler(index)),
                is_deep: matches!(kind, TextureKind::Cube | TextureKind::Volume),
                read,
            });
        }
    }
    result
}

/// The argument type for a bound colour texture.
pub const fn color_kind(bound: TextureType) -> TextureKind {
    match bound {
        TextureType::TextureCube => TextureKind::Cube,
        TextureType::Texture3D => TextureKind::Volume,
        TextureType::Texture2D | TextureType::Unknown => TextureKind::Color2d,
    }
}

/// The type of a slot's texture and how a pixel stage reads it.
pub fn bound(variant: VariantKey, slot: u8) -> (TextureKind, Read) {
    let has = |mask: u16| mask & (1 << slot) != 0;
    let is_depth = has(variant.depth_sampler_mask);
    let kind = if is_depth {
        TextureKind::Depth2d
    } else {
        color_kind(bound_sampler_type(variant, slot.into()))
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

/// A coordinate divided by its last lane, or zero where that is zero.
///
/// The last lane itself stays.
pub fn project(builder: &mut FunctionBuilder, mut coordinate: Lanes) -> Lanes {
    let [.., divisor] = coordinate;
    let zero = builder.f32(0.0);
    let is_zero = builder.fcmp(FloatCompare::Equal, divisor, zero);
    for lane in &mut coordinate[..3] {
        let quotient = builder.fdiv(*lane, divisor);
        *lane = builder.select(is_zero, zero, quotient);
    }
    coordinate
}

/// `base` plus the first two lanes of `offset` times the bump matrix of a stage.
///
/// `table` has two rows per stage: the matrix, then the scale and the offset
/// of the luminance.
pub fn bump(
    builder: &mut FunctionBuilder,
    table: Value,
    stage: u16,
    base: [Value; 2],
    [x, y, ..]: Lanes,
) -> [Value; 2] {
    let matrix = load_row(builder, table, stage * 2);
    let mut result = base;
    for (at, value) in (0_u8..).zip(&mut result) {
        for (factor, lane) in [(x, at), (y, at + 2)] {
            let weight = builder.extract(matrix, lane);
            *value = builder.call(Intrinsic::MulAdd, &[weight, factor, *value]);
        }
    }
    result
}

/// What the luminance of a bump texel multiplies a colour by.
pub fn luminance(
    builder: &mut FunctionBuilder,
    table: Value,
    stage: u16,
    luminance: Value,
) -> Value {
    let row = load_row(builder, table, stage * 2 + 1);
    let [scale, offset] = [0, 1].map(|lane| builder.extract(row, lane));
    builder.call(Intrinsic::MulAdd, &[luminance, scale, offset])
}

impl Samplers {
    /// The sampler of a slot, if the stage has one there.
    pub fn slot(&self, index: u16) -> Option<Slot> {
        self.slots.get(usize::from(index)).copied().flatten()
    }

    /// Sample a slot at a coordinate with the level Metal finds.
    pub fn look_up(
        &self,
        builder: &mut FunctionBuilder,
        index: u16,
        coordinate: &Lanes,
        mask: u8,
    ) -> Result<Lanes, AirError> {
        let slot = self
            .slot(index)
            .ok_or(AirError::Unsupported("a sampler without a declaration"))?;
        let texel = if let Read::Gather { component } = slot.read {
            gather(builder, slot, coordinate, component)?
        } else {
            let bias_row = self.bias_row(builder, index);
            let lod = implicit_level(builder, slot, bias_row, None);
            self.read_texel(builder, slot, index, coordinate, &lod)
        };
        Ok(texel.lanes(builder, IN_ORDER, mask))
    }

    /// The row of a slot in the table of the pixel stage.
    pub fn bias_row(&self, builder: &mut FunctionBuilder, index: u16) -> Option<Value> {
        let table = self.tables.lod_bias?;
        Some(load_row(builder, table, index))
    }

    /// Sample a slot that is not gathered at a level of detail.
    pub fn read_texel(
        &self,
        builder: &mut FunctionBuilder,
        slot: Slot,
        index: u16,
        coordinate: &Lanes,
        lod: &Lod,
    ) -> Texel {
        let Slot {
            texture, sampler, ..
        } = slot;
        let [mut x, mut y, z, _] = *coordinate;
        if let (Read::Point, Some(table)) = (slot.read, self.tables.subtexel) {
            let row = load_row(builder, table, index);
            let offset = [0, 1].map(|lane| builder.extract(row, lane));
            x = builder.fadd(x, offset[0]);
            y = builder.fadd(y, offset[1]);
        }
        let at = if slot.is_deep {
            builder.vector(&[x, y, z])
        } else {
            builder.vector(&[x, y])
        };
        match slot.read {
            Read::Compare => {
                // A depth texture of D3D9 is a normalized integer, so the
                // reference it is compared with lies in its range.
                let reference = builder.call(Intrinsic::Saturate, &[z]);
                Texel::Splat(builder.sample_depth(texture, sampler, at, Some(reference), lod))
            }
            Read::Depth => Texel::Splat(builder.sample_depth(texture, sampler, at, None, lod)),
            Read::RedDepth => Texel::Red(builder.sample_depth(texture, sampler, at, None, lod)),
            Read::Color | Read::Point | Read::Gather { .. } => {
                Texel::Vector(builder.sample(texture, sampler, at, lod))
            }
        }
    }
}

/// Fetch4: one component of the texel at the coordinate and its right and lower neighbours.
///
/// It ignores every control of the level of detail. The gather reads the
/// four texels around a point, so half a texel moves it to the footprint.
pub fn gather(
    builder: &mut FunctionBuilder,
    slot: Slot,
    coordinate: &Lanes,
    component: u8,
) -> Result<Texel, AirError> {
    if slot.is_deep {
        return Err(AirError::Unsupported("fetch4 on a cube or a volume"));
    }
    let half = builder.f32(0.5);
    let size = builder.texture_size(slot.texture);
    let [x, y, ..] = *coordinate;
    let mut moved = [x, y];
    for (moved, size) in moved.iter_mut().zip(size) {
        let size = builder.call(Intrinsic::FloatFromUint, &[size]);
        let offset = builder.fdiv(half, size);
        *moved = builder.fadd(*moved, offset);
    }
    let moved = builder.vector(&moved);
    let texels = builder.gather(slot.texture, slot.sampler, moved, component);
    Ok(Texel::Gathered(texels))
}

/// The finest level of a stage, that of a coordinate with the same value in every pixel.
pub fn finest_level(builder: &mut FunctionBuilder, bias_row: Option<Value>) -> Lod {
    let zero = builder.f32(0.0);
    Lod::Level(bias_row.map_or(zero, |row| {
        let finest = builder.extract(row, 3);
        builder.call(Intrinsic::Max, &[finest, zero])
    }))
}

/// The level of a sample that names none, with the bias it names.
pub fn implicit_level(
    builder: &mut FunctionBuilder,
    slot: Slot,
    bias_row: Option<Value>,
    named: Option<Value>,
) -> Lod {
    if matches!(slot.read, Read::Compare | Read::Depth | Read::RedDepth) {
        // Depth has no implicit level: next to a discarded fragment the
        // derivatives it would come from are undefined.
        return finest_level(builder, bias_row);
    }
    let bias = bias_row.map(|row| builder.extract(row, 0));
    match (named, bias) {
        (Some(named), Some(bias)) => Lod::Bias(builder.fadd(named, bias)),
        (Some(bias), None) | (None, Some(bias)) => Lod::Bias(bias),
        (None, None) => Lod::Implicit,
    }
}

impl Texel {
    /// The lanes `mask` names after a swizzle; the others are zero.
    pub fn lanes(&self, builder: &mut FunctionBuilder, swizzle: [u8; 4], mask: u8) -> Lanes {
        let mut result = [builder.f32(0.0); 4];
        for lane in lanes(mask) {
            let lane = usize::from(lane);
            result[lane] = self.lane(builder, swizzle[lane]);
        }
        result
    }

    fn lane(&self, builder: &mut FunctionBuilder, lane: u8) -> Value {
        match *self {
            Self::Vector(vector) => builder.extract(vector, lane),
            Self::Gathered(vector) => builder.extract(vector, FETCH4_ORDER[usize::from(lane)]),
            Self::Splat(depth) => depth,
            Self::Red(depth) => match lane {
                0 => depth,
                3 => builder.f32(1.0),
                _ => builder.f32(0.0),
            },
        }
    }
}
