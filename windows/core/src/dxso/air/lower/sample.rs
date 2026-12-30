//! The sample opcodes.
//!
//! The texture bound to a slot decides how a sample reads it, not the
//! dimension the shader declares: a pixel shader gets it from the variant, a
//! vertex shader from the kinds of its samplers.

use super::{
    super::{
        super::{
            ir::{
                Declaration, DxsoProgram, InstrFlags, Instruction, RegKind, ShaderType, Swizzle,
                TextureType,
            },
            opcode::Opcode,
        },
        AirError, Argument, FunctionBuilder, Intrinsic, Lod, TextureKind, Value,
    },
    FILE, Lanes, Lowering, lanes, load_row, operand, sm1,
};

const NOT_DECLARED: AirError = AirError::Unsupported("a sampler without a declaration");

/// The lanes of a gathered texel in the order Fetch4 returns them.
const FETCH4_ORDER: [u8; 4] = [2, 0, 1, 3];

/// The samplers of a stage and the tables their samples read.
pub struct Samplers {
    pub slots: [Option<Slot>; FILE],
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

/// A sampler the shader declares.
// Copy: a few words, read out of the slot array while the builder is borrowed.
#[derive(Clone, Copy)]
pub struct Slot {
    texture: Value,
    sampler: Value,
    /// Whether the coordinate has three lanes, for a cube or a volume.
    is_deep: bool,
    read: Read,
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
enum Texel {
    Vector(Value),
    Gathered(Value),
    Splat(Value),
    Red(Value),
}

/// The slots the shader declares, one bit each.
///
/// A pixel shader of model 1 declares none: it samples the stage of a destination.
pub fn declared(program: &DxsoProgram) -> Result<u16, AirError> {
    let declared = program.declarations.iter().filter_map(|decl| match decl {
        Declaration::Sampler { reg, .. } => Some(reg.index),
        Declaration::Semantic { .. } => None,
    });
    let instructions = if program.shader_type == ShaderType::Pixel && program.major < 2 {
        program.instructions.as_slice()
    } else {
        &[]
    };
    let sampled = instructions
        .iter()
        .filter(|inst| sm1::samples(inst.opcode))
        .filter_map(|inst| inst.dst.map(|dst| dst.reg.index));
    let mut slots = 0;
    for slot in declared.chain(sampled) {
        if usize::from(slot) >= FILE {
            return Err(AirError::Unsupported("a sampler past s15"));
        }
        slots |= 1 << slot;
    }
    Ok(slots)
}

/// Add the texture and sampler arguments of `slots`, in order.
pub fn declare(
    builder: &mut FunctionBuilder,
    slots: u16,
    bound: impl Fn(u8) -> (TextureKind, Read),
) -> [Option<Slot>; FILE] {
    let mut result = [None; FILE];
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

impl Lowering<'_> {
    /// `texld`, `texldp`, `texldb`, `texldl` and `texldd`.
    pub fn sample(&mut self, inst: &Instruction, mask: u8) -> Result<Lanes, AirError> {
        let name = operand(inst, 1)?;
        let index = name.reg.index;
        let slot = self
            .slot(index)
            .filter(|_| name.reg.kind == RegKind::Sampler)
            .ok_or(NOT_DECLARED)?;
        let mut coordinate = self.read(inst, 0, 0b1111)?;
        if inst.flags.contains(InstrFlags::TEX_PROJECTED) {
            let [.., divisor] = coordinate;
            coordinate = coordinate.map(|lane| self.builder.fdiv(lane, divisor));
        }
        let texel = if let Read::Gather { component } = slot.read {
            self.gather(slot, &coordinate, component)?
        } else {
            let lod = self.level_of_detail(inst, slot, &coordinate)?;
            self.read_texel(slot, index, &coordinate, &lod)
        };
        Ok(self.texel_lanes(&texel, name.swizzle, mask))
    }

    /// Sample a slot at a coordinate with the level Metal finds.
    pub fn look_up(&mut self, index: u16, coordinate: &Lanes, mask: u8) -> Result<Lanes, AirError> {
        let slot = self.slot(index).ok_or(NOT_DECLARED)?;
        let texel = if let Read::Gather { component } = slot.read {
            self.gather(slot, coordinate, component)?
        } else {
            let bias_row = self.bias_row(index);
            let lod = self.implicit_level(slot, bias_row, None);
            self.read_texel(slot, index, coordinate, &lod)
        };
        Ok(self.texel_lanes(&texel, Swizzle::IDENTITY, mask))
    }

    fn slot(&self, index: u16) -> Option<Slot> {
        let slot = self.samplers.slots.get(usize::from(index));
        slot.copied().flatten()
    }

    fn texel_lanes(&mut self, texel: &Texel, Swizzle(swizzle): Swizzle, mask: u8) -> Lanes {
        let mut result = [self.zero; 4];
        for lane in lanes(mask) {
            let lane = usize::from(lane);
            result[lane] = self.texel_lane(texel, swizzle[lane]);
        }
        result
    }

    fn texel_lane(&mut self, texel: &Texel, lane: u8) -> Value {
        match *texel {
            Texel::Vector(vector) => self.builder.extract(vector, lane),
            Texel::Gathered(vector) => {
                let lane = FETCH4_ORDER[usize::from(lane)];
                self.builder.extract(vector, lane)
            }
            Texel::Splat(depth) => depth,
            Texel::Red(depth) => match lane {
                0 => depth,
                3 => self.builder.f32(1.0),
                _ => self.zero,
            },
        }
    }

    /// Fetch4: one component of the texel at the coordinate and its right and lower neighbours.
    ///
    /// It ignores every control of the level of detail. The gather reads the
    /// four texels around a point, so half a texel moves it to the footprint.
    fn gather(&mut self, slot: Slot, coordinate: &Lanes, component: u8) -> Result<Texel, AirError> {
        if slot.is_deep {
            return Err(AirError::Unsupported("fetch4 on a cube or a volume"));
        }
        let half = self.builder.f32(0.5);
        let size = self.builder.texture_size(slot.texture);
        let mut moved = [self.zero; 2];
        for ((moved, size), &lane) in moved.iter_mut().zip(size).zip(coordinate) {
            let size = self.builder.call(Intrinsic::FloatFromUint, &[size]);
            let offset = self.builder.fdiv(half, size);
            *moved = self.builder.fadd(lane, offset);
        }
        let moved = self.builder.vector(&moved);
        let texels = self
            .builder
            .gather(slot.texture, slot.sampler, moved, component);
        Ok(Texel::Gathered(texels))
    }

    /// The level a sample names, with the bias and the finest level of its stage.
    ///
    /// Metal applies neither to an explicit level, and its samplers have no
    /// bias at all.
    fn level_of_detail(
        &mut self,
        inst: &Instruction,
        slot: Slot,
        coordinate: &Lanes,
    ) -> Result<Lod, AirError> {
        let index = operand(inst, 1)?.reg.index;
        let tables = &self.samplers.tables;
        let bias = tables.lod_bias.map(|table| (table, [2, 3]));
        let vertex = tables.vertex_lod.map(|table| (table, [0, 1]));
        let level_table = bias.or(vertex);
        let bias_row = self.bias_row(index);
        let [.., last] = *coordinate;
        match inst.opcode {
            Opcode::TexLdL => {
                let Some((table, [bias, finest])) = level_table else {
                    return Ok(Lod::Level(last));
                };
                let row = load_row(self.builder, table, index);
                let [bias, finest] = [bias, finest].map(|lane| self.builder.extract(row, lane));
                let level = self.builder.fadd(last, bias);
                Ok(Lod::Level(
                    self.builder.call(Intrinsic::Max, &[level, finest]),
                ))
            }
            Opcode::TexLdD => {
                let len = if slot.is_deep { 3 } else { 2 };
                let mut slopes = [self.zero; 2];
                for (at, slope) in (2..).zip(&mut slopes) {
                    let mut lanes = self.read(inst, at, (1 << len) - 1)?;
                    if let Some(row) = bias_row {
                        // Scaling both gradients by a power of two shifts the
                        // level by its logarithm.
                        let scale = self.builder.extract(row, 1);
                        lanes = lanes.map(|lane| self.builder.fmul(lane, scale));
                    }
                    *slope = self.builder.vector(&lanes[..len]);
                }
                let [x, y] = slopes;
                Ok(Lod::Gradient(x, y))
            }
            _ => {
                let named = inst.flags.contains(InstrFlags::TEX_BIASED).then_some(last);
                Ok(self.implicit_level(slot, bias_row, named))
            }
        }
    }

    /// The row of a slot in the table of the pixel stage.
    fn bias_row(&mut self, index: u16) -> Option<Value> {
        let table = self.samplers.tables.lod_bias?;
        Some(load_row(self.builder, table, index))
    }

    /// The level of a sample that names none, with the bias it names.
    fn implicit_level(&mut self, slot: Slot, bias_row: Option<Value>, named: Option<Value>) -> Lod {
        if matches!(slot.read, Read::Compare | Read::Depth | Read::RedDepth) {
            // Depth has no implicit level: next to a discarded fragment the
            // derivatives it would come from are undefined.
            return Lod::Level(bias_row.map_or(self.zero, |row| {
                let finest = self.builder.extract(row, 3);
                self.builder.call(Intrinsic::Max, &[finest, self.zero])
            }));
        }
        let bias = bias_row.map(|row| self.builder.extract(row, 0));
        match (named, bias) {
            (Some(named), Some(bias)) => Lod::Bias(self.builder.fadd(named, bias)),
            (Some(bias), None) | (None, Some(bias)) => Lod::Bias(bias),
            (None, None) => Lod::Implicit,
        }
    }

    fn read_texel(&mut self, slot: Slot, index: u16, coordinate: &Lanes, lod: &Lod) -> Texel {
        let Slot {
            texture, sampler, ..
        } = slot;
        let [mut x, mut y, z, _] = *coordinate;
        if let (Read::Point, Some(table)) = (slot.read, self.samplers.tables.subtexel) {
            let row = load_row(self.builder, table, index);
            let offset = [0, 1].map(|lane| self.builder.extract(row, lane));
            x = self.builder.fadd(x, offset[0]);
            y = self.builder.fadd(y, offset[1]);
        }
        let at = if slot.is_deep {
            self.builder.vector(&[x, y, z])
        } else {
            self.builder.vector(&[x, y])
        };
        match slot.read {
            Read::Compare => {
                // A depth texture of D3D9 is a normalized integer, so the
                // reference it is compared with lies in its range.
                let reference = self.builder.call(Intrinsic::Saturate, &[z]);
                Texel::Splat(
                    self.builder
                        .sample_depth(texture, sampler, at, Some(reference), lod),
                )
            }
            Read::Depth => Texel::Splat(self.builder.sample_depth(texture, sampler, at, None, lod)),
            Read::RedDepth => {
                Texel::Red(self.builder.sample_depth(texture, sampler, at, None, lod))
            }
            Read::Color | Read::Point | Read::Gather { .. } => {
                Texel::Vector(self.builder.sample(texture, sampler, at, lod))
            }
        }
    }
}
