//! The operations of a texture stage and their arguments.

use mtld3d_types::{
    D3DTA_ALPHAREPLICATE, D3DTA_COMPLEMENT, D3DTA_CONSTANT, D3DTA_CURRENT, D3DTA_DIFFUSE,
    D3DTA_SELECTMASK, D3DTA_SPECULAR, D3DTA_TEMP, D3DTA_TEXTURE, D3DTA_TFACTOR, D3DTOP_ADD,
    D3DTOP_ADDSIGNED, D3DTOP_ADDSIGNED2X, D3DTOP_ADDSMOOTH, D3DTOP_BLENDCURRENTALPHA,
    D3DTOP_BLENDDIFFUSEALPHA, D3DTOP_BLENDFACTORALPHA, D3DTOP_BLENDTEXTUREALPHA,
    D3DTOP_BLENDTEXTUREALPHAPM, D3DTOP_DISABLE, D3DTOP_DOTPRODUCT3, D3DTOP_LERP, D3DTOP_MODULATE,
    D3DTOP_MODULATE2X, D3DTOP_MODULATE4X, D3DTOP_MODULATEALPHA_ADDCOLOR,
    D3DTOP_MODULATECOLOR_ADDALPHA, D3DTOP_MODULATEINVALPHA_ADDCOLOR,
    D3DTOP_MODULATEINVCOLOR_ADDALPHA, D3DTOP_MULTIPLYADD, D3DTOP_SELECTARG1, D3DTOP_SUBTRACT,
};

use super::{
    super::{
        super::{FfStage, FfStageResult, LOG_TARGET},
        Intrinsic, Value,
        parts::{Lanes, XYZ, lanes, load_row},
    },
    pixel::Pixel,
    vector::{Vector, dot, split, xyz},
};

/// The bits of an argument byte that are the argument; the key keeps others of ARG0 above them.
const ARGUMENT: u8 = 0b0011_1111;

/// The last lane of a register, as a mask and as an index.
const ALPHA: u8 = 0b1000;
const W: usize = 3;

/// The operation of one channel with its arguments, the third factor first.
// Copy: four bytes, read once per lane.
#[derive(Clone, Copy)]
struct Operation {
    op: u32,
    arguments: [u8; 3],
}

impl Operation {
    /// Whether the result can be below zero or above one.
    ///
    /// Selections, products and blends stay in that range with their
    /// operands. Of those only a texel can leave it: the constants are packed
    /// colours, every stage limits its result, and the vertex stage limits
    /// both colours, which the pixel stage reads at a place inside the
    /// triangle. A `vs_3_0` does not limit them. The assumption is that no
    /// application pairs it with texture stages: D3D9 allows that only where
    /// the processor runs the vertex shader.
    fn needs_limit(self) -> bool {
        let [third, first, second] = self
            .arguments
            .map(|argument| u32::from(argument) & D3DTA_SELECTMASK == D3DTA_TEXTURE);
        match self.op {
            D3DTOP_SELECTARG1 => first,
            D3DTOP_MODULATE
            | D3DTOP_BLENDDIFFUSEALPHA
            | D3DTOP_BLENDFACTORALPHA
            | D3DTOP_BLENDCURRENTALPHA => first || second,
            D3DTOP_LERP => first || second || third,
            // The others add, subtract, scale or blend by the texel.
            _ => true,
        }
    }
}

/// The values an operation reads for one lane.
struct Operands {
    third: Value,
    first: Value,
    second: Value,
    /// The last lane of the first argument.
    alpha: Value,
    /// What a blend takes of the first argument.
    weight: Value,
    /// Whether the result can be below zero or above one.
    needs_limit: bool,
}

impl Pixel<'_> {
    /// Write the result of a stage into its register.
    ///
    /// Both channels read the registers from before the stage.
    pub fn combine(&mut self, index: u16, stage: FfStage) {
        let color = Operation {
            op: stage.color_op.into(),
            arguments: [
                stage.color_arg0(),
                stage.color_arg1,
                stage.color_arg2 & ARGUMENT,
            ],
        };
        let mut result = self.operation(index, color, XYZ);
        let own = match stage.result() {
            FfStageResult::Current => self.registers.current,
            FfStageResult::Temp => self.registers.temp,
        };
        let alpha = Operation {
            op: stage.alpha_op.into(),
            arguments: [
                stage.alpha_arg0(),
                stage.alpha_arg1,
                stage.alpha_arg2 & ARGUMENT,
            ],
        };
        if alpha.op == D3DTOP_DISABLE {
            // A dot product of the colours has written every lane.
            if color.op != D3DTOP_DOTPRODUCT3 {
                result[W] = own[W];
            }
        } else {
            result[W] = self.operation(index, alpha, ALPHA)[W];
        }
        match stage.result() {
            FfStageResult::Current => self.registers.current = result,
            FfStageResult::Temp => self.registers.temp = result,
        }
    }

    /// The lanes `mask` names of an operation's result.
    fn operation(&mut self, index: u16, operation: Operation, mask: u8) -> Lanes {
        let Operation { op, arguments } = operation;
        let is_dot = op == D3DTOP_DOTPRODUCT3;
        let read = if is_dot { XYZ } else { mask };
        let [third, first, second] =
            arguments.map(|argument| self.argument(index, argument, read | ALPHA));
        if is_dot {
            return [self.signed_dot(xyz(first), xyz(second)); 4];
        }
        let weight = self.weight(op);
        let needs_limit = operation.needs_limit();
        let mut result = first;
        for lane in lanes(mask).map(usize::from) {
            let operands = Operands {
                third: third[lane],
                first: first[lane],
                second: second[lane],
                alpha: first[W],
                weight,
                needs_limit,
            };
            result[lane] = self.lane(op, &operands);
        }
        result
    }

    /// What a blend takes of its first argument; the other operations read none.
    fn weight(&mut self, op: u32) -> Value {
        match op {
            D3DTOP_BLENDTEXTUREALPHA | D3DTOP_BLENDTEXTUREALPHAPM => self.registers.texel[W],
            D3DTOP_BLENDFACTORALPHA => {
                let factor = load_row(self.builder, self.float, 0);
                self.builder.extract(factor, 3)
            }
            D3DTOP_BLENDCURRENTALPHA => self.registers.current[W],
            _ => self.registers.colors[0][W],
        }
    }

    /// One lane of an operation's result, limited to the range from zero to one.
    ///
    /// D3D9's text names no limit, but Microsoft's reference rasterizer and
    /// WARP both have one behind every stage.
    fn lane(&mut self, op: u32, operands: &Operands) -> Value {
        let &Operands {
            third,
            first,
            second,
            alpha,
            weight,
            needs_limit,
        } = operands;
        let builder = &mut *self.builder;
        let [half, one, two, four] = [0.5, 1.0, 2.0, 4.0].map(|value| builder.f32(value));
        let result = match op {
            D3DTOP_SELECTARG1 => first,
            D3DTOP_MODULATE => builder.fmul(first, second),
            D3DTOP_BLENDDIFFUSEALPHA
            | D3DTOP_BLENDTEXTUREALPHA
            | D3DTOP_BLENDFACTORALPHA
            | D3DTOP_BLENDCURRENTALPHA => builder.call(Intrinsic::Mix, &[second, first, weight]),
            D3DTOP_LERP => builder.call(Intrinsic::Mix, &[second, first, third]),
            D3DTOP_MODULATE2X | D3DTOP_MODULATE4X => {
                let scale = if op == D3DTOP_MODULATE2X { two } else { four };
                let product = builder.fmul(first, second);
                builder.fmul(product, scale)
            }
            D3DTOP_ADD => builder.fadd(first, second),
            D3DTOP_ADDSIGNED | D3DTOP_ADDSIGNED2X => {
                let sum = builder.fadd(first, second);
                let sum = builder.fsub(sum, half);
                if op == D3DTOP_ADDSIGNED2X {
                    builder.fmul(sum, two)
                } else {
                    sum
                }
            }
            D3DTOP_SUBTRACT => builder.fsub(first, second),
            D3DTOP_ADDSMOOTH => {
                let rest = builder.fsub(one, first);
                builder.call(Intrinsic::MulAdd, &[second, rest, first])
            }
            D3DTOP_BLENDTEXTUREALPHAPM => {
                let rest = builder.fsub(one, weight);
                builder.call(Intrinsic::MulAdd, &[second, rest, first])
            }
            D3DTOP_MODULATEALPHA_ADDCOLOR => {
                builder.call(Intrinsic::MulAdd, &[alpha, second, first])
            }
            D3DTOP_MODULATECOLOR_ADDALPHA => {
                builder.call(Intrinsic::MulAdd, &[first, second, alpha])
            }
            D3DTOP_MODULATEINVALPHA_ADDCOLOR => {
                let rest = builder.fsub(one, alpha);
                builder.call(Intrinsic::MulAdd, &[rest, second, first])
            }
            D3DTOP_MODULATEINVCOLOR_ADDALPHA => {
                let rest = builder.fsub(one, first);
                builder.call(Intrinsic::MulAdd, &[rest, second, alpha])
            }
            D3DTOP_MULTIPLYADD => builder.call(Intrinsic::MulAdd, &[first, second, third]),
            _ => {
                mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                    "air: unknown texture operation {op}, the stage selects its first argument"
                );
                first
            }
        };
        if needs_limit {
            builder.saturate(result)
        } else {
            result
        }
    }

    /// The dot product of two colours that stand for directions, in the range of a colour.
    fn signed_dot(&mut self, first: Vector, second: Vector) -> Value {
        let [half, four] = [0.5, 4.0].map(|value| self.builder.f32(value));
        let [first, second] =
            [first, second].map(|color| color.map(|lane| self.builder.fsub(lane, half)));
        let product = dot(self.builder, &first, &second);
        let product = self.builder.fmul(product, four);
        self.builder.call(Intrinsic::Saturate, &[product])
    }

    /// The lanes `mask` names of an argument after its modifiers.
    fn argument(&mut self, index: u16, argument: u8, mask: u8) -> Lanes {
        let argument = u32::from(argument);
        let mut value = match argument & D3DTA_SELECTMASK {
            D3DTA_DIFFUSE => self.registers.colors[0],
            D3DTA_CURRENT => self.registers.current,
            D3DTA_TEXTURE => self.registers.texel,
            D3DTA_TFACTOR => self.constant(0),
            D3DTA_SPECULAR => self.registers.colors[1],
            D3DTA_TEMP => self.registers.temp,
            D3DTA_CONSTANT => self.constant(index + 1),
            other => {
                mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                    "air: unknown texture argument {other}, the stage reads white"
                );
                [self.builder.f32(1.0); 4]
            }
        };
        if argument & D3DTA_ALPHAREPLICATE != 0 {
            value = [value[W]; 4];
        }
        if argument & D3DTA_COMPLEMENT != 0 {
            let one = self.builder.f32(1.0);
            for lane in lanes(mask).map(usize::from) {
                value[lane] = self.builder.fsub(one, value[lane]);
            }
        }
        value
    }

    fn constant(&mut self, row: u16) -> Lanes {
        let row = load_row(self.builder, self.float, row);
        split(self.builder, row)
    }
}
