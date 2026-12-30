//! Derivatives of the inputs of a pixel shader, taken at the start of the function.
//!
//! A derivative compares the pixels of a quad. D3D9 permits one of an input
//! in every branch, also as the level of a sample, and it is that of the
//! whole quad. Metal leaves it undefined where only some of the four run. The
//! derivatives such code needs are therefore taken where all of them do.
//!
//! The lowering knows only at the instruction whether its condition varies.
//! The records for every input that may need them are made before the first
//! instruction, and nothing else shares them, so those that no instruction
//! uses leave no trace in the function.

use super::{
    super::{
        super::{
            ir::{InstrFlags, Instruction, RegKind, SrcModifier, SrcOperand},
            opcode::Opcode,
        },
        FunctionBuilder, Intrinsic, Value,
        parts::Lanes,
    },
    FILE, Lowering, Source,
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
}

/// Per input, its derivatives along both axes of the target.
pub struct Slopes {
    plain: [Option<[Lanes; 2]>; FILE],
    projected: [Option<[Lanes; 2]>; FILE],
}

/// An input an instruction takes the derivatives of.
struct Derived {
    entry: u16,
    is_projected: bool,
}

/// The input whose derivatives `inst` takes; `None` for one that takes none or of something else.
///
/// A sample with a bias is not among them. Metal takes another level for
/// gradients scaled by the bias than for the bias itself.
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
        modifier: SrcModifier::None,
        rel_addr: None,
    } = inst.srcs.first()?
    else {
        return None;
    };
    let entry = match (reg.kind, major) {
        (RegKind::Input, 2) => COLORS_OF_MODEL_2.checked_add(reg.index)?,
        (RegKind::Input, _) => reg.index,
        (RegKind::Addr, 2) if reg.index < COLORS_OF_MODEL_2 => reg.index,
        _ => return None,
    };
    let is_projected = is_sample && inst.flags.contains(InstrFlags::TEX_PROJECTED);
    let is_known = usize::from(entry) < FILE && (!is_projected || swizzle.0[3] == 3);
    is_known.then_some(Derived {
        entry,
        is_projected,
    })
}

impl Candidates {
    /// Add what an instruction inside a block needs.
    pub fn add(&mut self, inst: &Instruction, major: u8) {
        if let Some(input) = derived(inst, major) {
            let inputs = if input.is_projected {
                &mut self.projected
            } else {
                &mut self.plain
            };
            *inputs |= 1 << input.entry;
        }
    }

    const fn is_empty(&self) -> bool {
        self.plain | self.projected == 0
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
    pub fn take_slopes(&mut self, candidates: &Candidates) {
        if candidates.is_empty() {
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
    pub fn slopes_of(&self, inst: &Instruction) -> Option<[Lanes; 2]> {
        if !self.flow.is_divergent() {
            return None;
        }
        let input = derived(inst, self.program.major)?;
        let inputs = if input.is_projected {
            &self.slopes.projected
        } else {
            &self.slopes.plain
        };
        let slopes = inputs[usize::from(input.entry)].as_ref()?;
        let swizzle = inst.srcs.first()?.swizzle.0;
        Some(slopes.map(|lanes| swizzle.map(|lane| lanes[usize::from(lane)])))
    }
}
