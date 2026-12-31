//! The sample opcodes.

use super::{
    super::{
        super::{
            ir::{Declaration, DxsoProgram, InstrFlags, Instruction, RegKind, ShaderType},
            opcode::Opcode,
        },
        AirError, Intrinsic, Lod,
        parts::{Lanes, load_row},
        sampling::{self, Read, Slot},
    },
    FILE, Lowering, operand, sm1,
};

const NOT_DECLARED: AirError = AirError::Unsupported("a sampler without a declaration");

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

impl Lowering<'_> {
    /// `texld`, `texldp`, `texldb`, `texldl` and `texldd`.
    pub fn sample(&mut self, inst: &Instruction, mask: u8) -> Result<Lanes, AirError> {
        let name = operand(inst, 1)?;
        let index = name.reg.index;
        let slot = self
            .samplers
            .slot(index)
            .filter(|_| name.reg.kind == RegKind::Sampler)
            .ok_or(NOT_DECLARED)?;
        let mut coordinate = self.read(inst, 0, 0b1111)?;
        if inst.flags.contains(InstrFlags::TEX_PROJECTED) {
            let [.., divisor] = coordinate;
            coordinate = coordinate.map(|lane| self.builder.fdiv(lane, divisor));
        }
        let texel = if let Read::Gather { component } = slot.read {
            sampling::gather(self.builder, slot, &coordinate, component)?
        } else {
            let lod = self.level_of_detail(inst, slot, &coordinate)?;
            self.samplers
                .read_texel(self.builder, slot, index, &coordinate, &lod)
        };
        Ok(texel.lanes(self.builder, name.swizzle.0, mask))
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
        let bias_row = self.samplers.bias_row(self.builder, index);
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
            // In a branch, Metal takes the slope from a neighbour that did not
            // compute the coordinate. A bias does not change a slope of zero.
            _ if !self.varies(slot, coordinate) => {
                Ok(sampling::finest_level(self.builder, bias_row))
            }
            _ => {
                let named = inst.flags.contains(InstrFlags::TEX_BIASED).then_some(last);
                let lod = sampling::implicit_level(self.builder, slot, bias_row, named);
                Ok(match (lod, self.slopes_of(inst)) {
                    // Metal gives a cube or a volume another level for the
                    // gradients than for the coordinate they come from.
                    (Lod::Implicit, Some(slopes)) if !slot.is_deep => {
                        let [x, y] = slopes.map(|[x, y, ..]| self.builder.vector(&[x, y]));
                        Lod::Gradient(x, y)
                    }
                    (lod, _) => lod,
                })
            }
        }
    }

    /// Whether the lanes of a coordinate that its texture has may differ from pixel to pixel.
    fn varies(&self, slot: Slot, coordinate: &Lanes) -> bool {
        let len = if slot.is_deep { 3 } else { 2 };
        coordinate[..len]
            .iter()
            .any(|&lane| self.builder.varies(lane))
    }
}
