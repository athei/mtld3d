//! The opcodes that compute.
//!
//! An opcode gets the lanes its destination keeps and reads only what they
//! need. A lane outside the mask holds no meaning in the result.

use super::{
    super::{
        super::{
            ir::{Instruction, Register, SrcOperand},
            opcode::Opcode,
        },
        AirError, FloatCompare, FunctionBuilder, IntCompare, Intrinsic, Options, Value,
    },
    Interface, Lanes, Lowering, XYZ, lanes, matrix_rows, operand,
};

/// The first two and all lanes.
const XY: u8 = 0b0011;
const XYZW: u8 = 0b1111;

/// What `rcp` and `rsq` give for zero.
///
/// D3D9 multiplies zero by it and gets zero, so it is finite. It is above the
/// root of the reciprocal of every normal number, and its square is finite.
const RECIPROCAL_OF_ZERO: f32 = 1e19;

/// The largest result `exp`, `pow` and `lit` keep, the number below `f32::MAX`.
///
/// A comparison is compiled as if no value were infinite, and then nothing is
/// above `f32::MAX`. A compiler may leave out a test against that number.
const LARGEST: f32 = f32::MAX.next_down();

/// What `exp`, `pow` and `lit` give for a result above [`LARGEST`].
///
/// A later product with zero has to be zero, so it is finite. It is far below
/// the largest number, or the next factor above one would make it infinite.
const OVERFLOW: f32 = 1e19;

/// The exponent range of `lit`.
const LIT_POWER: f32 = 127.9961;

/// The number of bits below the exponent of a `float`.
const FRACTION_WIDTH: i32 = 23;
/// What the exponent of one is stored as.
const EXPONENT_BIAS: i32 = 127;

impl Lowering<'_> {
    /// The result of an opcode in the lanes of `mask`.
    pub fn arithmetic(&mut self, inst: &Instruction, mask: u8) -> Result<Lanes, AirError> {
        match inst.opcode {
            Opcode::Mov => self.read(inst, 0, mask),
            Opcode::Add => self.per_lane(inst, mask, |l, [a, b]| l.builder.fadd(a, b)),
            Opcode::Sub => self.per_lane(inst, mask, |l, [a, b]| l.builder.fsub(a, b)),
            Opcode::Mul => self.per_lane(inst, mask, |l, [a, b]| {
                let [a, b] = l.factors(a, b);
                l.builder.fmul(a, b)
            }),
            Opcode::Mad => self.per_lane(inst, mask, |l, [a, b, c]| {
                let [a, b] = l.factors(a, b);
                l.multiply_add(a, b, c)
            }),
            Opcode::Min => self.per_lane(inst, mask, |l, values: [Value; 2]| {
                l.builder.call(Intrinsic::Min, &values)
            }),
            Opcode::Max => self.per_lane(inst, mask, |l, values: [Value; 2]| {
                l.builder.call(Intrinsic::Max, &values)
            }),
            Opcode::Lrp => self.per_lane(inst, mask, |l, [weight, a, b]| {
                let mixed = l.builder.call(Intrinsic::Mix, &[b, a, weight]);
                if !l.options.contains(Options::ZERO_PRODUCTS) {
                    return mixed;
                }
                let is_zero = l.builder.fcmp(FloatCompare::Equal, weight, l.zero);
                l.builder.select(is_zero, b, mixed)
            }),
            Opcode::Frc => self.map(inst, mask, Intrinsic::Fract),
            Opcode::Abs => self.map(inst, mask, Intrinsic::Abs),
            Opcode::Sgn => self.map(inst, mask, Intrinsic::Sign),
            Opcode::Dsx | Opcode::Dsy if matches!(self.interface, Interface::Vertex(_)) => {
                Err(AirError::Unsupported("a derivative in a vertex shader"))
            }
            Opcode::Dsx | Opcode::Dsy => {
                let (axis, intrinsic) = if inst.opcode == Opcode::Dsx {
                    (0, Intrinsic::Dfdx)
                } else {
                    (1, Intrinsic::Dfdy)
                };
                self.slopes_of(inst).map_or_else(
                    || self.map(inst, mask, intrinsic),
                    |slopes| Ok(slopes[axis]),
                )
            }
            Opcode::Slt => self.per_lane(inst, mask, |l, [a, b]| {
                let is_less = l.builder.fcmp(FloatCompare::UnorderedLess, a, b);
                l.truth(is_less)
            }),
            Opcode::Sge => self.per_lane(inst, mask, |l, [a, b]| {
                let is_not_less = l.builder.fcmp(FloatCompare::GreaterEqual, a, b);
                l.truth(is_not_less)
            }),
            Opcode::Cmp => {
                self.builder.allow_non_finite();
                self.per_lane(inst, mask, |l, [condition, a, b]| {
                    let condition = l
                        .builder
                        .fcmp(FloatCompare::GreaterEqual, condition, l.zero);
                    l.builder.select(condition, a, b)
                })
            }
            Opcode::Cnd => self.conditional(inst, mask),
            Opcode::Rcp => self.scalar(inst, |builder, x| {
                let one = builder.f32(1.0);
                let size = builder.call(Intrinsic::Abs, &[x]);
                let reciprocal = builder.fdiv(one, x);
                unless_tiny(builder, size, RECIPROCAL_OF_ZERO, reciprocal)
            }),
            Opcode::Rsq => self.scalar(inst, |builder, x| {
                let size = builder.call(Intrinsic::Abs, &[x]);
                let root = builder.call(Intrinsic::ReciprocalSqrt, &[size]);
                unless_tiny(builder, size, RECIPROCAL_OF_ZERO, root)
            }),
            Opcode::LogP if self.program.major < 2 => self.split_logarithm(inst, mask),
            Opcode::Log | Opcode::LogP => self.scalar(inst, |builder, x| {
                let size = builder.call(Intrinsic::Abs, &[x]);
                logarithm(builder, size)
            }),
            Opcode::ExpP if self.program.major < 2 => self.split_power(inst, mask),
            Opcode::Exp | Opcode::ExpP => {
                let [.., x] = self.read(inst, 0, 0b1000)?;
                let power = self.builder.call(Intrinsic::Exp2, &[x]);
                Ok([self.unless_infinite(power); 4])
            }
            Opcode::Pow => self.power(inst),
            Opcode::SinCos => {
                let [angle, ..] = self.read(inst, 0, 1)?;
                let cos = self.builder.call(Intrinsic::Cos, &[angle]);
                let sin = self.builder.call(Intrinsic::Sin, &[angle]);
                Ok([cos, sin, self.zero, self.zero])
            }
            Opcode::Dp3 => self.dot_product(inst, XYZ).map(|dot| [dot; 4]),
            Opcode::Dp4 => self.dot_product(inst, XYZW).map(|dot| [dot; 4]),
            Opcode::Dp2Add => {
                let dot = self.dot_product(inst, XY)?;
                let [addend, ..] = self.read(inst, 2, 1)?;
                Ok([self.builder.fadd(dot, addend); 4])
            }
            Opcode::M4x4 | Opcode::M4x3 => self.transform(inst, mask, XYZW),
            Opcode::M3x4 | Opcode::M3x3 | Opcode::M3x2 => self.transform(inst, mask, XYZ),
            Opcode::Nrm => self.normalize(inst, mask),
            Opcode::Crs => self.cross(inst, mask),
            Opcode::Lit => self.lit(inst, mask),
            Opcode::Dst => {
                let a = self.read(inst, 0, mask & 0b0110)?;
                let b = self.read(inst, 1, mask & 0b1010)?;
                let one = self.builder.f32(1.0);
                let [x, y] = self.factors(a[1], b[1]);
                Ok([one, self.builder.fmul(x, y), a[2], b[3]])
            }
            _ => Err(AirError::Unsupported("an opcode of another shader model")),
        }
    }

    /// Compute each lane from the same lane of `N` operands.
    fn per_lane<const N: usize>(
        &mut self,
        inst: &Instruction,
        mask: u8,
        compute: impl Fn(&mut Self, [Value; N]) -> Value,
    ) -> Result<Lanes, AirError> {
        let mut operands = [[self.zero; 4]; N];
        for (at, operand) in operands.iter_mut().enumerate() {
            *operand = self.read(inst, at, mask)?;
        }
        let mut result = [self.zero; 4];
        for lane in lanes(mask) {
            let lane = usize::from(lane);
            result[lane] = compute(self, operands.map(|operand| operand[lane]));
        }
        Ok(result)
    }

    /// Call an intrinsic with each lane of the operand.
    fn map(
        &mut self,
        inst: &Instruction,
        mask: u8,
        intrinsic: Intrinsic,
    ) -> Result<Lanes, AirError> {
        self.per_lane(inst, mask, |l, [x]| l.builder.call(intrinsic, &[x]))
    }

    /// Compute every lane from the last one the operand's swizzle selects.
    fn scalar(
        &mut self,
        inst: &Instruction,
        compute: impl Fn(&mut FunctionBuilder, Value) -> Value,
    ) -> Result<Lanes, AirError> {
        let [.., x] = self.read(inst, 0, 0b1000)?;
        Ok([compute(self.builder, x); 4])
    }

    /// `a * b + c`.
    ///
    /// A pixel shader leaves it to Metal whether the product is rounded before
    /// the sum. Metal then also reorders the sum with the ones around it, as it
    /// does for a `mul` and an `add`. What comes out depends on the whole
    /// shader. So the operation stays fused where another shader has to compute
    /// the same bits, for a pass that tests for equal depth: in a vertex shader
    /// and in a pixel shader that writes the depth.
    fn multiply_add(&mut self, a: Value, b: Value, c: Value) -> Value {
        let is_free = matches!(&self.interface, Interface::Pixel(inputs) if !inputs.writes_depth);
        let operation = if is_free {
            Intrinsic::MulAdd
        } else {
            Intrinsic::Fma
        };
        self.builder.call(operation, &[a, b, c])
    }

    /// The factors of a product, each zero where the other one is, if the option asks for it.
    ///
    /// D3D9 defines zero times anything as zero, where IEEE arithmetic gives
    /// NaN for an infinite factor or one that is not a number. The test is
    /// left out where the factor is a finite number anyway.
    fn factors(&mut self, a: Value, b: Value) -> [Value; 2] {
        if !self.options.contains(Options::ZERO_PRODUCTS) || a == b {
            return [a, b];
        }
        [self.unless_zero(b, a), self.unless_zero(a, b)]
    }

    /// `value`, or zero where `other` is zero.
    fn unless_zero(&mut self, other: Value, value: Value) -> Value {
        if self.builder.is_known_finite(value) {
            return value;
        }
        let is_zero = self.builder.fcmp(FloatCompare::Equal, other, self.zero);
        self.builder.select(is_zero, self.zero, value)
    }

    /// The power `value`, or [`OVERFLOW`] where it is infinite.
    fn unless_infinite(&mut self, value: Value) -> Value {
        if self.options.contains(Options::INFINITE_POWERS) {
            return value;
        }
        let [largest, overflow] = [LARGEST, OVERFLOW].map(|number| self.builder.f32(number));
        let is_infinite = self.builder.fcmp(FloatCompare::Greater, value, largest);
        self.builder.select(is_infinite, overflow, value)
    }

    /// The dot product of the first two operands over the first lanes, `XY` to `XYZW`.
    fn dot_product(&mut self, inst: &Instruction, size: u8) -> Result<Value, AirError> {
        let a = self.read(inst, 0, size)?;
        let b = self.read(inst, 1, size)?;
        Ok(self.dot(a, b, size))
    }

    pub fn dot(&mut self, mut a: Lanes, mut b: Lanes, size: u8) -> Value {
        for lane in lanes(size) {
            let lane = usize::from(lane);
            [a[lane], b[lane]] = self.factors(a[lane], b[lane]);
        }
        let (intrinsic, len) = match size {
            XY => (Intrinsic::Dot2, 2),
            XYZ => (Intrinsic::Dot3, 3),
            _ => (Intrinsic::Dot4, 4),
        };
        let a = self.builder.vector(&a[..len]);
        let b = self.builder.vector(&b[..len]);
        self.builder.call(intrinsic, &[a, b])
    }

    /// The matrix opcodes: a dot product per row, zero in the lanes past the rows.
    fn transform(&mut self, inst: &Instruction, mask: u8, size: u8) -> Result<Lanes, AirError> {
        let vector = self.read(inst, 0, size)?;
        let matrix = operand(inst, 1)?;
        let mut result = [self.zero; 4];
        for (row, result) in (0..matrix_rows(inst.opcode)).zip(&mut result) {
            if mask & (1 << row) == 0 {
                continue;
            }
            let row = SrcOperand {
                reg: Register {
                    kind: matrix.reg.kind,
                    index: matrix.reg.index + row,
                },
                ..*matrix
            };
            let row = self.read_operand(&row, size)?;
            *result = self.dot(vector, row, size);
        }
        Ok(result)
    }

    /// `expp` of model 1: the power of the whole part, the fraction, the full power and one.
    fn split_power(&mut self, inst: &Instruction, mask: u8) -> Result<Lanes, AirError> {
        let one = self.builder.f32(1.0);
        let mut result = [self.zero, self.zero, self.zero, one];
        let [.., x] = self.read(inst, 0, 0b1000)?;
        if mask & 0b0011 != 0 {
            let whole = self.builder.call(Intrinsic::Floor, &[x]);
            let power = power_of_whole(self.builder, whole);
            result[0] = self.unless_infinite(power);
            result[1] = self.builder.fsub(x, whole);
        }
        if mask & 0b0100 != 0 {
            let power = self.builder.call(Intrinsic::Exp2, &[x]);
            result[2] = self.unless_infinite(power);
        }
        Ok(result)
    }

    /// `logp` of model 1: the exponent, the mantissa from one to two, the logarithm and one.
    ///
    /// Only Microsoft's rasterizers show the four results. Of zero the
    /// exponent is the logarithm's and the mantissa one, of an infinite number
    /// they are 128 and one, which its bits spell.
    fn split_logarithm(&mut self, inst: &Instruction, mask: u8) -> Result<Lanes, AirError> {
        let one = self.builder.f32(1.0);
        let mut result = [self.zero, self.zero, self.zero, one];
        let [.., x] = self.read(inst, 0, 0b1000)?;
        if mask & 0b0011 != 0 {
            [result[0], result[1]] = exponent_and_mantissa(self.builder, x);
        }
        if mask & 0b0100 != 0 {
            let size = self.builder.call(Intrinsic::Abs, &[x]);
            result[2] = logarithm(self.builder, size);
        }
        Ok(result)
    }

    /// `cnd`: up to `ps_1_3` one lane decides for all, in `ps_1_4` each for itself.
    ///
    /// The second instruction of a pair compares like any other, with the
    /// number its first operand had before the pair.
    fn conditional(&mut self, inst: &Instruction, mask: u8) -> Result<Lanes, AirError> {
        if (self.program.major, self.program.minor) == (1, 4) {
            self.builder.allow_non_finite();
            return self.per_lane(inst, mask, |l, [condition, a, b]| {
                let half = l.builder.f32(0.5);
                let condition = l.builder.fcmp(FloatCompare::Greater, condition, half);
                l.builder.select(condition, a, b)
            });
        }
        let [condition, ..] = self.read(inst, 0, 1)?;
        let a = self.read(inst, 1, mask)?;
        let b = self.read(inst, 2, mask)?;
        let half = self.builder.f32(0.5);
        let condition = self.builder.fcmp(FloatCompare::Greater, condition, half);
        self.builder.allow_non_finite();
        let mut result = [self.zero; 4];
        for lane in lanes(mask) {
            let lane = usize::from(lane);
            result[lane] = self.builder.select(condition, a[lane], b[lane]);
        }
        Ok(result)
    }

    /// `nrm`: every lane by the length of the first three, or unchanged for length zero.
    fn normalize(&mut self, inst: &Instruction, mask: u8) -> Result<Lanes, AirError> {
        let source = self.read(inst, 0, mask | XYZ)?;
        let vector = self.builder.vector(&source[..3]);
        let square = self.builder.call(Intrinsic::Dot3, &[vector, vector]);
        let is_zero = self.builder.fcmp(FloatCompare::Equal, square, self.zero);
        let scale = self.builder.call(Intrinsic::ReciprocalSqrt, &[square]);
        let mut result = [self.zero; 4];
        for lane in lanes(mask) {
            let at = usize::from(lane);
            let [value, scale] = self.factors(source[at], scale);
            let mut scaled = self.builder.fmul(value, scale);
            if lane == 3 {
                // The last lane is no part of the length and can exceed it.
                let [low, high] = [-LARGEST, LARGEST].map(|bound| self.builder.f32(bound));
                scaled = self.builder.call(Intrinsic::Clamp, &[scaled, low, high]);
            }
            result[at] = self.builder.select(is_zero, source[at], scaled);
        }
        Ok(result)
    }

    /// `pow`: the size of the base to the power of the exponent, one for an exponent of zero.
    ///
    /// Metal's `pow` tests for that exponent in the draw. Where its compiler
    /// knows that the exponent is negative zero it leaves out the test, and a
    /// base of zero gives NaN. The select makes that zero positive and costs
    /// nothing in the native code.
    fn power(&mut self, inst: &Instruction) -> Result<Lanes, AirError> {
        let [base, ..] = self.read(inst, 0, 1)?;
        let [exponent, ..] = self.read(inst, 1, 1)?;
        let base = self.builder.call(Intrinsic::Abs, &[base]);
        let is_zero = self.builder.fcmp(FloatCompare::Equal, exponent, self.zero);
        let exponent = self.builder.select(is_zero, self.zero, exponent);
        let power = self.builder.call(Intrinsic::Pow, &[base, exponent]);
        Ok([self.unless_infinite(power); 4])
    }

    fn cross(&mut self, inst: &Instruction, mask: u8) -> Result<Lanes, AirError> {
        let a = self.read(inst, 0, XYZ)?;
        let b = self.read(inst, 1, XYZ)?;
        let mut result = [self.zero; 4];
        for lane in lanes(mask & XYZ) {
            let lane = usize::from(lane);
            let [next, last] = [(lane + 1) % 3, (lane + 2) % 3];
            let negative = self.builder.fneg(b[next]);
            let [x, y] = self.factors(a[last], negative);
            let product = self.builder.fmul(x, y);
            let [x, y] = self.factors(a[next], b[last]);
            result[lane] = self.builder.call(Intrinsic::MulAdd, &[x, y, product]);
        }
        Ok(result)
    }

    /// `lit`: the diffuse and specular factor of a light.
    ///
    /// The specular factor is zero for a base of zero, whatever the power.
    fn lit(&mut self, inst: &Instruction, mask: u8) -> Result<Lanes, AirError> {
        let one = self.builder.f32(1.0);
        let mut result = [one, self.zero, self.zero, one];
        let [diffuse, base, _, power] = self.read(inst, 0, 0b1011)?;
        if mask & 0b0010 != 0 {
            result[1] = self.builder.call(Intrinsic::Max, &[diffuse, self.zero]);
        }
        if mask & 0b0100 != 0 {
            let [low, high] = [-LIT_POWER, LIT_POWER].map(|bound| self.builder.f32(bound));
            let power = self.builder.call(Intrinsic::Clamp, &[power, low, high]);
            let specular = self.builder.call(Intrinsic::Pow, &[base, power]);
            let specular = self.unless_infinite(specular);
            let [is_lit, is_specular] = [diffuse, base]
                .map(|value| self.builder.fcmp(FloatCompare::Greater, value, self.zero));
            let both = self.builder.and(is_lit, is_specular);
            result[2] = self.builder.select(both, specular, self.zero);
        }
        Ok(result)
    }
}

/// Two to the power of a whole number, put together from its bits.
///
/// It is exact on every GPU, where `exp2` can be a last bit off, and an
/// address register that takes the power is then a row off. A power below the
/// normal numbers is zero and one above every number is infinite.
fn power_of_whole(builder: &mut FunctionBuilder, whole: Value) -> Value {
    let [zero_power, infinite_power] = [-127.0, 128.0].map(|value| builder.f32(value));
    let exponent = builder.call(Intrinsic::Clamp, &[whole, zero_power, infinite_power]);
    let exponent = builder.call(Intrinsic::IntFromFloat, &[exponent]);
    let [bias, width] = [EXPONENT_BIAS, FRACTION_WIDTH].map(|value| builder.i32(value));
    let stored = builder.add(exponent, bias);
    let power = builder.shift_left(stored, width);
    builder.bitcast(power)
}

/// The exponent of a number and its mantissa from one to two, out of its bits.
///
/// They are exact on every GPU, where `log2` and `exp2` of a power of two can
/// be a last bit off and then end up on the other side of it. A denormal
/// number counts as zero, as in [`unless_tiny`].
fn exponent_and_mantissa(builder: &mut FunctionBuilder, x: Value) -> [Value; 2] {
    /// The bits below the exponent.
    const FRACTION: i32 = (1 << FRACTION_WIDTH) - 1;
    let bits = builder.bitcast(x);
    let [all_but_sign, width, minus_bias, none] =
        [i32::MAX, FRACTION_WIDTH, -EXPONENT_BIAS, 0].map(|value| builder.i32(value));
    let size = builder.and(bits, all_but_sign);
    let stored = builder.shift_right(size, width);
    let exponent = builder.add(stored, minus_bias);
    let exponent = builder.call(Intrinsic::FloatFromInt, &[exponent]);

    let [fraction, exponent_of_one] =
        [FRACTION, EXPONENT_BIAS << FRACTION_WIDTH].map(|value| builder.i32(value));
    let mantissa = builder.and(bits, fraction);
    let mantissa = builder.or(mantissa, exponent_of_one);
    let mantissa = builder.bitcast(mantissa);

    let is_tiny = builder.icmp(IntCompare::Equal, stored, none);
    let [lowest, one] = [-RECIPROCAL_OF_ZERO, 1.0].map(|value| builder.f32(value));
    [(lowest, exponent), (one, mantissa)]
        .map(|(of_tiny, value)| builder.select(is_tiny, of_tiny, value))
}

/// The logarithm of a size to the base two, and a large negative number for zero.
fn logarithm(builder: &mut FunctionBuilder, size: Value) -> Value {
    let log = builder.call(Intrinsic::Log2, &[size]);
    unless_tiny(builder, size, -RECIPROCAL_OF_ZERO, log)
}

/// `value`, or `replacement` where `size` is zero or denormal.
fn unless_tiny(
    builder: &mut FunctionBuilder,
    size: Value,
    replacement: f32,
    value: Value,
) -> Value {
    let smallest = builder.f32(f32::MIN_POSITIVE);
    let is_tiny = builder.fcmp(FloatCompare::Less, size, smallest);
    let replacement = builder.f32(replacement);
    builder.select(is_tiny, replacement, value)
}
