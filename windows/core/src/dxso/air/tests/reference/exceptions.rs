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

use std::collections::BTreeSet;

use super::{
    super::scene::Inputs,
    arithmetic::LARGE,
    number::{Number, Row, Truth},
};
use crate::dxso::{
    Declaration, DxsoProgram, RegKind, ShaderType,
    ir::{DstOperand, InstrFlags, Instruction, Register, SrcOperand, Swizzle},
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
    Instruction(fn(&Instruction) -> bool),
    /// Some of the numbers an instruction computes, by its operands and its result.
    Numbers(fn(Opcode, &[Row], Row) -> Row),
    /// The whole shader.
    Shader(fn(&DxsoProgram, &Inputs) -> bool),
    /// The whole shader on WARP, which crashes over it. The reference rasterizer draws it alone.
    Crash(fn(&DxsoProgram) -> bool),
    /// An instruction WARP computes against the text and the reference rasterizer by it.
    ///
    /// The other is right alone in a test that is written for the instruction.
    /// A random shader can meet habits of both, so there both have to agree.
    Habit(fn(&Instruction) -> bool),
    /// Nothing: the devices differ from each other, or do not draw it here.
    Nothing,
}

impl Exception {
    const fn new(name: &'static str, reach: Reach, why: &'static str) -> Self {
        Self { name, why, reach }
    }
}

/// Every exception: first those of both devices, then those of one.
pub const TABLE: [Exception; 56] = [
    Exception::new(
        "reflection-without-length",
        Reach::Nothing,
        "The text divides the reflected vector by N * N. Both devices leave that out, which a \
         volume texture shows, and a cube texture in the level where N changes from pixel to \
         pixel. The text is kept, and the interpreter leaves open what the two sample apart.",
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
        "D3DTOP_DISABLE as ALPHAOP next to an active COLOROP is undefined. The project keeps the \
         alpha of the stage before, as WARP does behind the first stage. Both devices give one in \
         the first stage, and the reference rasterizer in every stage.",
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
        "coordinate-divided-by-zero",
        Reach::Nothing,
        "`_dz` and `_dw` of ps_1_4 give one for a divisor of zero. Both devices give the largest \
         number of the coordinate. The text is kept, and no shader drawn here has such a divisor.",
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
        Reach::Crash(crashes_over_a_relative_input),
        "`vs_3_0` may read `v[aL]`, which WARP refuses or crashes over. It crashes in ps_3_0 too \
         if a register between the declared ones has no declaration.",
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
        Reach::Instruction(|instruction| instruction.opcode == Opcode::TexBemL),
        "`texbeml` multiplies the texel by scale and offset. The reference rasterizer limits the \
         factor and keeps the alpha, WARP reads the offset alone.",
    ),
    Exception::new(
        "matrix-of-texbem",
        Reach::Habit(|instruction| instruction.opcode == Opcode::TexBem),
        "WARP leaves the bump matrix out of `texbem`.",
    ),
    Exception::new(
        "swizzle-of-lit-and-dst",
        Reach::Habit(|instruction| {
            instruction.opcode == Opcode::Lit
                || instruction.opcode == Opcode::Dst && instruction.srcs.iter().any(is_swizzled)
        }),
        "WARP reads the operands of `lit` and `dst` without their swizzle, and gives numbers \
         other than zero for an unlit `lit`.",
    ),
    Exception::new(
        "last-lane-of-a-coordinate",
        Reach::Habit(|instruction| {
            let shaped = InstrFlags::TEX_BIASED | InstrFlags::TEX_PROJECTED;
            (instruction.opcode == Opcode::TexLdL || instruction.flags.intersects(shaped))
                && has_other_last_lane(instruction)
                && !is_swizzled(&instruction.srcs[1])
        }),
        "WARP takes the level of `texldl`, the bias of `texldb` and the divisor of `texldp` from \
         the last lane ahead of the swizzle.",
    ),
    Exception::new(
        "swizzle-of-a-vertex-sampler",
        Reach::Instruction(|instruction| {
            instruction.opcode == Opcode::TexLdL
                && is_swizzled(&instruction.srcs[1])
                && has_other_last_lane(instruction)
        }),
        "The reference rasterizer reads another texture where the sampler of a vertex `texldl` \
         has a swizzle. With another last lane of the coordinate WARP is wrong too.",
    ),
    Exception::new(
        "size-under-a-predicate",
        Reach::Nothing,
        "The reference rasterizer reads another register for an operand with an absolute value, \
         in `setp` and in an instruction under a predicate.",
    ),
    Exception::new(
        "length-of-zero",
        Reach::Nothing,
        "The reference rasterizer gives no number for `nrm` of a vector without a length.",
    ),
    Exception::new(
        "operands-of-bem",
        Reach::Instruction(|instruction| {
            let is_written = |to: &DstOperand| to.reg == instruction.srcs[1].reg;
            instruction.opcode == Opcode::Bem
                && is_swizzled(&instruction.srcs[0])
                && instruction.dst.as_ref().is_some_and(is_written)
        }),
        "`bem` reads its operands before it writes. WARP reads the first without its swizzle. The \
         reference rasterizer writes the first lane before it reads the second operand again. \
         With both at once the two can take the same texel by chance.",
    ),
    Exception::new(
        "divisor-under-a-predicate",
        Reach::Nothing,
        "The reference rasterizer does not divide in a predicated `texldp`.",
    ),
    Exception::new(
        "slope-in-a-block",
        Reach::Nothing,
        "Only some pixels of a quad can run a branch or a subroutine. D3D9 permits `dsx`, `dsy` \
         and a sample of an input there, as it calls only the slope of a computed value \
         ambiguous, but it does not say which slope an input has. The reference rasterizer gives \
         zero for `dsx` and `dsy`, and a sample reads the finest level where the neighbours did \
         not run. WARP reads the level of the whole quad, as the project does; \
         `lower/tests/branches.rs` holds the two against each other.",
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
        "WARP and the reference rasterizer each have shaders with `_dz` or `_dw` in which they \
         alone read another texel.",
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
        "WARP returns what a last fixed-function stage writes to D3DTA_TEMP. The reference \
         rasterizer returns the stage before it.",
    ),
    Exception::new(
        "bump-as-last-stage",
        Reach::Nothing,
        "WARP gives zero for a bump stage without a textured stage behind it.",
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
    Exception::new(
        "fog-of-a-biased-depth",
        Reach::Nothing,
        "The fog of a table reads the depth of the pixel. The devices take it without \
         D3DRS_DEPTHBIAS, the project with it.",
    ),
    Exception::new(
        "changed-name-of-a-missing-texture",
        Reach::Nothing,
        "A colour that names a missing texture ends the stages. With D3DTA_COMPLEMENT or \
         D3DTA_ALPHAREPLICATE on the name it does so on WARP and here, and not on the \
         reference rasterizer.",
    ),
    Exception::new(
        "bump-without-a-texture",
        Reach::Nothing,
        "The reference rasterizer ends the stages at a bump stage without a texture. On \
         WARP the stage moves the next coordinate. The project has it move nothing, and the \
         bump stage behind it is the first of its row.",
    ),
    Exception::new(
        "alpha-of-a-missing-texture",
        Reach::Nothing,
        "An ALPHAOP that reads a missing texture finds zero on WARP and one on the \
         reference rasterizer.",
    ),
    Exception::new(
        "texture-alpha-without-a-texture",
        Reach::Nothing,
        "D3DTOP_BLENDTEXTUREALPHA and its premultiplied form read an alpha of one for a \
         missing texture on the reference rasterizer, and zero on WARP.",
    ),
    Exception::new(
        "alpha-test-of-eight-bits",
        Reach::Nothing,
        "The reference rasterizer rounds alpha to 8 bits ahead of the alpha test.",
    ),
    Exception::new(
        "alpha-of-an-unwritten-temp",
        Reach::Nothing,
        "D3DTA_TEMP is zero before a stage writes it. With D3DTA_ALPHAREPLICATE WARP reads \
         one.",
    ),
    Exception::new(
        "fog-of-w",
        Reach::Nothing,
        "Behind a vertex shader WARP takes `z` for the fog of a table where D3D9 takes `w`.",
    ),
    Exception::new(
        "fog-without-a-source",
        Reach::Nothing,
        "Without a fog mode the factor is the alpha of the specular colour. For a vertex \
         without one both devices give zero, which paints the draw in the fog colour. The \
         project draws it without fog.",
    ),
    Exception::new(
        "fog-of-a-lit-vertex",
        Reach::Nothing,
        "Without a fog mode the factor is the alpha of the specular colour. Under lighting WARP \
         and the project take that of the vertex, the reference rasterizer that of the lit \
         colour.",
    ),
    Exception::new(
        "normal-of-a-blended-vertex",
        Reach::Nothing,
        "D3D9 takes a normal through the transposed inverse of each matrix it is blended by, \
         and so do both devices. The renderer takes it through the upper block of the matrix, \
         which is the same for a rotation. The inverses cost 7 to 20 % of the GPU time of a \
         draw with four bones. The devices draw bones that only turn and move.",
    ),
    Exception::new(
        "view-of-an-indexed-normal",
        Reach::Nothing,
        "WARP multiplies the view by the world and not the world by the view for the normal \
         of an indexed vertex, which shows with a view that turns, scales or skews.",
    ),
    Exception::new(
        "strength-inside-a-cone",
        Reach::Nothing,
        "A spot light has its whole strength inside theta. WARP goes on with the slope \
         between phi and theta, which gives more than one, and without a limit if the two \
         are equal.",
    ),
    Exception::new(
        "transform-of-one-lane",
        Reach::Nothing,
        "D3DTTFF_COUNT1 leaves the coordinate as it is on WARP and here. The reference \
         rasterizer transforms it and keeps the first lane.",
    ),
    Exception::new(
        "missing-coordinate",
        Reach::Nothing,
        "A coordinate set the vertex lacks is zero here. With a texture matrix WARP pads it \
         to (0, 1, 0, 0), the reference rasterizer does not.",
    ),
    Exception::new(
        "third-lane-of-two",
        Reach::Nothing,
        "A projected set of two lanes has its divisor in the last lane. WARP leaves a \
         number in the third.",
    ),
    Exception::new(
        "missing-color-in-a-pixel-shader",
        Reach::Nothing,
        "A pixel shader reads the diffuse colour a vertex lacks as one on WARP and here and \
         as zero on the reference rasterizer. The specular one is one on WARP and zero on \
         the other and here.",
    ),
    Exception::new(
        "coordinate-of-a-pixel-shader",
        Reach::Nothing,
        "The reference rasterizer hands a pixel shader the sets of the vertex without \
         D3DTSS_TEXCOORDINDEX and the texture matrix. WARP alone judges them.",
    ),
    Exception::new(
        "highlight-above-one",
        Reach::Nothing,
        "A normal longer than one can give a large highlight. The reference rasterizer \
         drops it from some size on.",
    ),
    Exception::new(
        "matrix-outside-the-palette",
        Reach::Nothing,
        "WARP has nine matrices for an indexed vertex, D3D9 names up to 256, and the \
         project has room for more than WARP.",
    ),
];

/// Whether an exception leaves the result of an instruction open.
pub fn opens(instruction: &Instruction) -> bool {
    TABLE
        .iter()
        .any(|exception| matches!(exception.reach, Reach::Instruction(holds) if holds(instruction)))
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

/// Whether only the reference rasterizer can draw a shader.
pub fn crashes_warp(program: &DxsoProgram) -> bool {
    let mut reaches = TABLE.iter().map(|exception| &exception.reach);
    reaches.any(|reach| matches!(reach, Reach::Crash(holds) if holds(program)))
}

/// Whether WARP computes an instruction of a shader against the text.
pub fn misleads_warp(program: &DxsoProgram) -> bool {
    let mut reaches = TABLE.iter().map(|exception| &exception.reach);
    reaches.any(|reach| {
        let Reach::Habit(holds) = reach else {
            return false;
        };
        instructions(program).any(holds)
    })
}

/// Whether the last lane of the coordinate of a sample is another one of its register.
fn has_other_last_lane(instruction: &Instruction) -> bool {
    instruction.srcs[0].swizzle.0[3] != 3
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

fn crashes_over_a_relative_input(program: &DxsoProgram) -> bool {
    let mut operands = instructions(program).flat_map(|instruction| &instruction.srcs);
    let is_input = |reg: &Register| reg.kind == RegKind::Input;
    let declared: BTreeSet<_> = program
        .declarations
        .iter()
        .filter_map(|declaration| match declaration {
            Declaration::Semantic { reg, .. } if is_input(reg) => Some(usize::from(reg.index)),
            _ => None,
        })
        .collect();
    let has_gap = declared.iter().enumerate().any(|(at, &index)| at != index);
    (program.shader_type == ShaderType::Vertex || has_gap)
        && operands.any(|operand| is_input(&operand.reg) && operand.rel_addr.is_some())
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
