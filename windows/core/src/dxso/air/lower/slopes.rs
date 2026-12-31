//! Derivatives of the inputs of a pixel shader, taken at the start of the function.
//!
//! A derivative compares the pixels of a quad. D3D9 permits one of an input
//! in every branch, also as the level of a sample, without a word on its value
//! where only some of the four pixels run. WARP takes that of the whole quad,
//! which the project follows. Metal leaves it undefined there, so the
//! derivatives such code needs are taken where all of the quad runs.
//!
//! The lowering knows only at the instruction whether its condition varies.
//! The records for every input that may need them are made before the first
//! instruction, and nothing else shares them, so those that no instruction
//! uses leave no trace in the function.
//!
//! Some derivatives in such code stay where the instruction is, and are as
//! undefined as in the MSL emitter's shaders. Metal takes another level for
//! gradients than for the coordinate of a cube or a volume, and for ones
//! scaled by a bias than for the bias, so these samples stay implicit. So do
//! those of a coordinate divided by another lane than the last, and of one
//! that is computed or copied first. To sample at the start instead would
//! give them the level of the whole quad, but the branch would no longer save
//! the sample.

use super::{
    super::{
        super::{
            ir::{InstrFlags, Instruction, RegKind, SrcModifier, SrcOperand},
            opcode::Opcode,
        },
        FunctionBuilder, Intrinsic, Value,
        parts::{Lanes, lanes},
    },
    FILE, Interface, Lowering, Source,
};

/// The first entry of the colours of model 2, behind its texture coordinates.
const COLORS_OF_MODEL_2: u16 = 8;

/// The inputs whose derivatives an instruction inside a block takes, one bit each.
// Default: no input before the first instruction.
#[derive(Default)]
pub struct Candidates {
    plain: u16,
    /// Those of the coordinate divided by its last lane.
    projected: u16,
    /// Whether an instruction inside a block takes the derivatives of anything.
    is_needed: bool,
}

/// Per input, its derivatives along both axes of the target.
pub struct Slopes {
    plain: [Option<[Lanes; 2]>; FILE],
    projected: [Option<[Lanes; 2]>; FILE],
}

/// An input an instruction takes the derivatives of.
struct Derived {
    /// The entry of the input, or `None` for the position of the pixel.
    entry: Option<u16>,
    is_projected: bool,
    is_negated: bool,
}

/// The input whose derivatives `inst` takes; `None` for one that takes none or of something else.
///
/// A sample with a bias keeps it and has no use for gradients, so it is not
/// among them, which saves making them.
fn derived(inst: &Instruction, major: u8) -> Option<Derived> {
    let is_sample = inst.opcode == Opcode::TexLd;
    if !is_sample && !matches!(inst.opcode, Opcode::Dsx | Opcode::Dsy) {
        return None;
    }
    if major < 2 || inst.flags.contains(InstrFlags::TEX_BIASED) {
        return None;
    }
    let SrcOperand {
        reg,
        swizzle,
        modifier: modifier @ (SrcModifier::None | SrcModifier::Neg),
        rel_addr: None,
    } = inst.srcs.first()?
    else {
        return None;
    };
    let entry = match (reg.kind, major) {
        (RegKind::Input, 2) => Some(COLORS_OF_MODEL_2.checked_add(reg.index)?),
        (RegKind::Input, _) => Some(reg.index),
        (RegKind::Addr, 2) if reg.index < COLORS_OF_MODEL_2 => Some(reg.index),
        (RegKind::MiscType, 3) if reg.index == 0 => None,
        _ => return None,
    };
    let is_projected = is_sample && inst.flags.contains(InstrFlags::TEX_PROJECTED);
    let is_known = entry.map_or(!is_projected, |entry| usize::from(entry) < FILE);
    let has_divisor = !is_projected || swizzle.0[3] == 3;
    (is_known && has_divisor).then_some(Derived {
        entry,
        is_projected,
        is_negated: *modifier == SrcModifier::Neg,
    })
}

impl Candidates {
    /// Add what an instruction inside a block needs.
    pub fn add(&mut self, inst: &Instruction, major: u8) {
        self.is_needed = true;
        if let Some(input) = derived(inst, major)
            && let Some(entry) = input.entry
        {
            let inputs = if input.is_projected {
                &mut self.projected
            } else {
                &mut self.plain
            };
            *inputs |= 1 << entry;
        }
    }
}

impl Slopes {
    pub const NONE: Self = Self {
        plain: [None; FILE],
        projected: [None; FILE],
    };
}

/// Both derivatives of the lanes of `vectors`, each divided by the last one if asked.
fn slopes(builder: &mut FunctionBuilder, vectors: &[Value; 4], is_projected: bool) -> [Lanes; 2] {
    let divisor = is_projected.then_some((vectors[3], 3));
    [Intrinsic::Dfdx, Intrinsic::Dfdy].map(|axis| {
        let mut lane = 0;
        vectors.map(|vector| {
            let slope = builder.slope(axis, (vector, lane), divisor);
            lane += 1;
            slope
        })
    })
}

impl Lowering<'_> {
    /// Take the derivatives of the inputs that may need them, ahead of the shader.
    ///
    /// Those of a value that is the same in every pixel are zero, which the
    /// builder knows as well from here on.
    pub fn take_slopes(&mut self, candidates: &Candidates) {
        if !candidates.is_needed {
            return;
        }
        self.builder.track_variation();
        for entry in 0..FILE {
            let [plain, projected] =
                [candidates.plain, candidates.projected].map(|inputs| inputs & (1 << entry) != 0);
            if !plain && !projected {
                continue;
            }
            let Some(vectors) = self.input_vectors(entry) else {
                continue;
            };
            let builder = &mut *self.builder;
            self.slopes.plain[entry] = plain.then(|| slopes(builder, &vectors, false));
            self.slopes.projected[entry] = projected.then(|| slopes(builder, &vectors, true));
        }
    }

    /// Per lane of an entry, the vector that has it.
    fn input_vectors(&self, entry: usize) -> Option<Lanes> {
        let colors = usize::from(COLORS_OF_MODEL_2);
        if self.program.major > 2 {
            return self.inputs[entry];
        }
        if entry >= colors {
            return self.inputs[entry - colors];
        }
        match self.texture_register(entry) {
            Ok(Source::Vector(vector)) => Some([vector; 4]),
            _ => None,
        }
    }

    /// The derivatives `inst` needs from the start of the function, in the lanes of its operand.
    ///
    /// `None` where all pixels of a quad reach the instruction, or where its
    /// operand is not an input.
    pub fn slopes_of(&mut self, inst: &Instruction) -> Option<[Lanes; 2]> {
        if !self.flow.is_divergent() {
            return None;
        }
        let input = derived(inst, self.program.major)?;
        let slopes = match input.entry {
            Some(entry) if input.is_projected => self.slopes.projected[usize::from(entry)]?,
            Some(entry) => self.slopes.plain[usize::from(entry)]?,
            None => self.position_slopes(inst)?,
        };
        let swizzle = inst.srcs.first()?.swizzle.0;
        // The sign of a projected coordinate cancels out.
        let is_negated = input.is_negated && !input.is_projected;
        Some(slopes.map(|lanes| {
            swizzle.map(|lane| {
                let slope = lanes[usize::from(lane)];
                if is_negated {
                    self.builder.fneg(slope)
                } else {
                    slope
                }
            })
        }))
    }

    /// The derivatives of the position of the pixel, whose first two lanes count pixels.
    ///
    /// `None` in a scaled target, where they do not grow evenly, and for an
    /// instruction that uses the depth behind them, whose slope the triangle has.
    fn position_slopes(&mut self, inst: &Instruction) -> Option<[Lanes; 2]> {
        let Interface::Pixel(inputs) = &self.interface else {
            return None;
        };
        let used = match inst.opcode {
            Opcode::TexLd => 0b0011,
            _ => inst.dst?.write_mask.0,
        };
        let swizzle = inst.srcs.first()?.swizzle.0;
        let uses_depth = lanes(used).any(|lane| swizzle[usize::from(lane)] > 1);
        if uses_depth || !inputs.counts_pixels() {
            return None;
        }
        let [zero, one] = [0.0, 1.0].map(|value| self.builder.f32(value));
        Some([[one, zero, zero, zero], [zero, one, zero, zero]])
    }
}
