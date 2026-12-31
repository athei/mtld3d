//! Where the devices of Microsoft and the interpreter part.
//!
//! Windows has two devices that draw a shader without a GPU: WARP, which
//! answers as the hardware device, and the reference rasterizer. The rule for
//! what a test expects is:
//!
//! - The text of D3D9 decides.
//! - Where it is silent, the two devices decide if they agree.
//! - Where they differ, the value is open.
//!
//! [`TABLE`] has every case that does not follow from the rule alone. The
//! draws on Windows hold a value against the interpreter only where both
//! devices give the same one, so a habit of one device needs no more than its
//! line here, unless the two can meet by chance.
//!
//! What AIR computes otherwise than the MSL emitter is in
//! `tests/differences.rs`.

use super::{
    super::scene::Inputs,
    arithmetic::{LARGE, Rules},
    number::{Number, Row, Truth},
};
use crate::dxso::{
    DxsoProgram, RegKind,
    ir::{InstrFlags, Instruction, SrcOperand, Swizzle},
    opcode::Opcode,
};

/// The counts D3D9 permits a loop.
const COUNTS: std::ops::RangeInclusive<i32> = 0..=255;

/// A difference between a device and the interpreter.
pub struct Exception {
    pub name: &'static str,
    /// What the text says and what the devices do.
    pub why: &'static str,
    pub reach: Reach,
}

/// What the draws on the devices leave out for an exception.
pub enum Reach {
    /// The results of the instructions it holds for.
    Instruction(fn(&Instruction, Rules) -> bool),
    /// Some of the numbers an instruction computes, by its operands and its result.
    Numbers(fn(Opcode, &[Row], Row) -> Row),
    /// The whole shader.
    Shader(fn(&DxsoProgram, &Inputs) -> bool),
    /// Nothing: the devices differ from each other, or do not draw it here.
    Nothing,
}

impl Exception {
    const fn new(name: &'static str, reach: Reach, why: &'static str) -> Self {
        Self { name, why, reach }
    }
}

/// Every exception: first those of both devices, then those of one.
pub const TABLE: [Exception; 32] = [
    Exception::new(
        "reflection-without-length",
        Reach::Instruction(|instruction, _| {
            matches!(
                instruction.opcode,
                Opcode::TexM3x3Spec | Opcode::TexM3x3VSpec
            )
        }),
        "The text divides the reflected vector by N * N. Both devices leave that out, which a \
         cube texture does not show. The text is kept.",
    ),
    Exception::new(
        "slope-in-a-call-by-predicate",
        Reach::Shader(calls_a_slope_by_predicate),
        "`callnz` with a predicate runs the subroutine for the pixels where it holds. Both \
         devices write a last `dsx` or `dsy` of it to the whole quad if one pixel calls. The \
         text is kept.",
    ),
    Exception::new(
        "unwritten-lanes",
        Reach::Nothing,
        "A lane of a colour or of a varying the shader does not write is undefined. The devices \
         keep what the target had, the project writes zero. The outputs start open there.",
    ),
    Exception::new(
        "constant-outside-the-file",
        Reach::Nothing,
        "The value of a constant a relative index finds outside the file is undefined. Both \
         devices give zero, the project the row of its buffer or the last one of the file. The \
         interpreter leaves it open there.",
    ),
    Exception::new(
        "alpha-of-a-disabled-stage",
        Reach::Nothing,
        "D3DTOP_DISABLE as ALPHAOP next to an active COLOROP is undefined. Both devices give one, \
         the project the alpha of the stage before. The fixed-function pipeline is not drawn here.",
    ),
    Exception::new(
        "largest-number",
        Reach::Numbers(open_large_numbers),
        "The text has the largest number for `rcp` and `rsq` of zero and the smallest for `log`, \
         and is silent about a power that is too large. The devices give 3.4e38 or infinity, the \
         project 1e19, whose square is finite.",
    ),
    Exception::new(
        "zero-to-the-power-of-zero",
        Reach::Numbers(open_power_of_zero),
        "The text has `exp(y * log(x))`, which leaves zero times the smallest number. The project \
         gives one, the devices differ.",
    ),
    Exception::new(
        "zero-times-infinity",
        Reach::Nothing,
        "D3D9 hardware gives zero, both devices no number. The interpreter leaves it open unless \
         a test asks for zero.",
    ),
    Exception::new(
        "loop-count",
        Reach::Shader(has_other_counts),
        "A count is a number from 0 to 255. WARP counts a negative one down for hours.",
    ),
    Exception::new(
        "relative-input",
        Reach::Shader(has_relative_input),
        "`vs_3_0` may read `v[aL]`. WARP refuses the shader or crashes.",
    ),
    Exception::new(
        "code-behind-a-break",
        Reach::Shader(has_code_behind_a_break),
        "Code in the same block behind `break` never runs. WARP crashes over it.",
    ),
    Exception::new(
        "predicate-nothing-writes",
        Reach::Shader(reads_an_unwritten_predicate),
        "The predicate has no value before `setp`, the project reads false. WARP crashes over a \
         shader without a `setp`.",
    ),
    Exception::new(
        "luminance-in-model-1",
        Reach::Instruction(|instruction, _| {
            matches!(instruction.opcode, Opcode::TexBem | Opcode::TexBemL)
        }),
        "`texbeml` multiplies the texel by scale and offset. The reference rasterizer limits the \
         factor and keeps the alpha, WARP reads the offset alone. WARP leaves the bump matrix out \
         of `texbem` too.",
    ),
    Exception::new(
        "swizzle-of-lit-and-dst",
        Reach::Instruction(|instruction, _| {
            matches!(instruction.opcode, Opcode::Lit | Opcode::Dst)
                && instruction.srcs.iter().any(is_swizzled)
        }),
        "WARP reads the operands of `lit` and `dst` without their swizzle, and gives numbers \
         other than zero for an unlit `lit`.",
    ),
    Exception::new(
        "last-lane-of-a-coordinate",
        Reach::Instruction(|instruction, rules| {
            let shaped = InstrFlags::TEX_BIASED | InstrFlags::TEX_PROJECTED;
            rules.major > 1
                && (instruction.opcode == Opcode::TexLdL || instruction.flags.intersects(shaped))
                && instruction.srcs[0].swizzle.0[3] != 3
        }),
        "WARP takes the level of `texldl`, the bias of `texldb` and the divisor of `texldp` from \
         the last lane ahead of the swizzle.",
    ),
    Exception::new(
        "swizzle-of-a-vertex-sampler",
        Reach::Instruction(|instruction, _| {
            instruction.opcode == Opcode::TexLdL && is_swizzled(&instruction.srcs[1])
        }),
        "The reference rasterizer reads another texture where the sampler of a vertex `texldl` \
         has a swizzle.",
    ),
    Exception::new(
        "size-of-a-predicate",
        Reach::Nothing,
        "The reference rasterizer reads another register for an operand of `setp` with an \
         absolute value.",
    ),
    Exception::new(
        "divisor-under-a-predicate",
        Reach::Nothing,
        "The reference rasterizer does not divide in a predicated `texldp`.",
    ),
    Exception::new(
        "slope-in-a-block",
        Reach::Nothing,
        "The reference rasterizer gives zero for `dsx` and `dsy` in a branch or a subroutine.",
    ),
    Exception::new(
        "texkill-under-a-predicate",
        Reach::Nothing,
        "WARP draws every pixel of a predicated `texkill`.",
    ),
    Exception::new(
        "texreg2rgb",
        Reach::Nothing,
        "The reference rasterizer reads other texels.",
    ),
    Exception::new(
        "alpha-of-texcoord",
        Reach::Nothing,
        "`texcoord` up to ps_1_3 gives an alpha of one. WARP gives the last lane, limited.",
    ),
    Exception::new(
        "divided-coordinate-of-ps-1-4",
        Reach::Nothing,
        "WARP and the reference rasterizer each have shaders with `_dz`, `_dw` or `bem` in which \
         they alone read another texel.",
    ),
    Exception::new(
        "cnd-in-a-pair",
        Reach::Nothing,
        "WARP takes other operands for `cnd` in the second half of a pair.",
    ),
    Exception::new(
        "last-color-without-a-number",
        Reach::Nothing,
        "NaN as the colour of ps_1_x is zero on WARP and NaN on the reference rasterizer.",
    ),
    Exception::new(
        "largest-instead-of-infinite",
        Reach::Nothing,
        "The reference rasterizer gives 3.4e38 for some infinite results.",
    ),
    Exception::new(
        "last-stage-into-temp",
        Reach::Nothing,
        "The devices differ about a last fixed-function stage that writes D3DTA_TEMP.",
    ),
    Exception::new(
        "bump-as-last-stage",
        Reach::Nothing,
        "The devices differ about a bump stage without a stage behind it.",
    ),
    Exception::new(
        "color-of-a-covered-place",
        Reach::Nothing,
        "With several samples a pixel shader takes a colour at a covered place from ps_2_0 on. \
         WARP takes the colours of ps_2_x at the centre, as both devices do for ps_1_x.",
    ),
    Exception::new(
        "fixed-function-color-of-a-covered-place",
        Reach::Nothing,
        "WARP takes the colours of a fixed-function pixel at the centre, also outside of 0 to 1. \
         The reference rasterizer limits them.",
    ),
    Exception::new(
        "negative-color-plus-specular",
        Reach::Nothing,
        "The devices differ about a signed texel below zero ahead of the specular sum.",
    ),
    Exception::new(
        "denormal-numbers",
        Reach::Nothing,
        "WARP flushes them to zero, the reference rasterizer keeps them.",
    ),
];

/// Whether an exception leaves the result of an instruction open.
pub fn opens(instruction: &Instruction, rules: Rules) -> bool {
    TABLE.iter().any(|exception| {
        matches!(exception.reach, Reach::Instruction(holds) if holds(instruction, rules))
    })
}

/// The result of an opcode with the numbers open that an exception names.
pub fn numbers(opcode: Opcode, sources: &[Row], result: Row) -> Row {
    TABLE
        .iter()
        .fold(result, |result, exception| match exception.reach {
            Reach::Numbers(open) => open(opcode, sources, result),
            _ => result,
        })
}

/// The exception for which the devices do not draw a shader.
pub fn of_shader(program: &DxsoProgram, inputs: &Inputs) -> Option<&'static Exception> {
    TABLE
        .iter()
        .find(|exception| matches!(exception.reach, Reach::Shader(holds) if holds(program, inputs)))
}

fn is_swizzled(operand: &SrcOperand) -> bool {
    operand.swizzle != Swizzle::IDENTITY
}

/// Open every lane that is, or may be, the number the project puts for the largest one.
fn open_large_numbers(_: Opcode, _: &[Row], result: Row) -> Row {
    result.map(|lane| {
        if lane.value.is_finite() && lane.value.abs() >= LARGE {
            Number::UNKNOWN
        } else {
            lane
        }
    })
}

fn open_power_of_zero(opcode: Opcode, sources: &[Row], result: Row) -> Row {
    let may_be =
        |[base, exponent]: [Number; 2]| base.is_zero().and(exponent.is_zero()) != Truth::No;
    match opcode {
        Opcode::Pow if may_be([sources[0][0], sources[1][0]]) => [Number::UNKNOWN; 4],
        Opcode::Lit if may_be([sources[0][1], sources[0][3]]) => {
            let [x, y, _, w] = result;
            [x, y, Number::UNKNOWN, w]
        }
        _ => result,
    }
}

/// Every instruction of a shader, those of its subroutines too.
fn instructions(program: &DxsoProgram) -> impl Iterator<Item = &Instruction> {
    let bodies = std::iter::once(&program.instructions).chain(program.subroutines.values());
    bodies.flatten()
}

fn calls_a_slope_by_predicate(program: &DxsoProgram, _: &Inputs) -> bool {
    let is_call = |instruction: &Instruction| {
        instruction.opcode == Opcode::CallNz && instruction.srcs[1].reg.kind == RegKind::Predicate
    };
    let mut bodies = program.subroutines.values().flatten();
    instructions(program).any(is_call)
        && bodies.any(|instruction| matches!(instruction.opcode, Opcode::Dsx | Opcode::Dsy))
}

fn has_code_behind_a_break(program: &DxsoProgram, _: &Inputs) -> bool {
    let ends = |instruction: &Instruction| {
        matches!(
            instruction.opcode,
            Opcode::Else | Opcode::EndIf | Opcode::EndLoop | Opcode::EndRep
        )
    };
    let mut bodies = std::iter::once(&program.instructions).chain(program.subroutines.values());
    bodies.any(|body| {
        let mut pairs = body.iter().zip(body.iter().skip(1));
        pairs.any(|(first, next)| first.opcode == Opcode::Break && !ends(next))
    })
}

fn reads_an_unwritten_predicate(program: &DxsoProgram, _: &Inputs) -> bool {
    let is_predicate = |operand: &SrcOperand| operand.reg.kind == RegKind::Predicate;
    let reads = |instruction: &Instruction| {
        instruction.predicate.is_some() || instruction.srcs.iter().any(is_predicate)
    };
    instructions(program).any(reads)
        && !instructions(program).any(|instruction| instruction.opcode == Opcode::SetP)
}

fn has_relative_input(program: &DxsoProgram, _: &Inputs) -> bool {
    instructions(program)
        .flat_map(|instruction| &instruction.srcs)
        .any(|operand| operand.reg.kind == RegKind::Input && operand.rel_addr.is_some())
}

fn has_other_counts(program: &DxsoProgram, inputs: &Inputs) -> bool {
    let count = |operand: &SrcOperand| {
        let index = operand.reg.index;
        let mut defined = program.def_int_constants.iter();
        let defined = defined.find(|constant| constant.reg.index == index);
        defined.map_or_else(
            || inputs.ints[usize::from(index)][0],
            |constant| constant.value[0],
        )
    };
    instructions(program)
        .filter(|instruction| matches!(instruction.opcode, Opcode::Loop | Opcode::Rep))
        .filter_map(|instruction| instruction.srcs.last())
        .any(|operand| !COUNTS.contains(&count(operand)))
}

#[cfg(test)]
mod tests;
