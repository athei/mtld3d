//! What the opcodes compute, lane by lane.
//!
//! The formulas are the ones of the shader assembly reference of D3D9. Where
//! it leaves a result to the hardware, the comment at the place says what the
//! project chose and why.

use super::{
    exceptions,
    number::{Number, Row, Truth, ZERO_ROW, dot_by, xyz},
};
use crate::dxso::{CmpFunc, opcode::Opcode};

/// What `rcp` and `rsq` give for zero, and what a power that is too large gives.
///
/// D3D9 names the largest number for the first and leaves the second open.
/// The project takes a number whose square is still finite, so that the
/// products games make of it stay numbers.
pub const LARGE: f64 = 9_999_999_980_506_447_872.0;

/// The largest exponent of `lit`: D3D9 has 8 bits before and 8 behind the point.
const LARGEST_POWER: f64 = 127.9961;

/// The model of the shader and the rules its draw asks for.
// Copy: three bytes, handed to every operation.
#[derive(Clone, Copy)]
pub struct Rules {
    pub major: u8,
    pub minor: u8,
    pub options: Options,
}

bitflags::bitflags! {
    /// Rules of D3D9 a draw follows only when it is asked to.
    // Copy: one byte, handed to every operation.
    #[derive(Clone, Copy)]
    pub struct Options: u8 {
        /// Zero times infinity is zero, as on D3D9 hardware.
        const KEEPS_ZERO = 1 << 0;
        /// Every sample of an input has its level in a branch the neighbours skip.
        ///
        /// D3D9 permits it. The emitter leaves the level of a cube, of a
        /// volume, with a bias or with a divisor other than the last lane to
        /// Metal, which does not define it there.
        const EVERY_LEVEL = 1 << 1;
        /// `nrm` multiplies the last lane by the largest number where the length is zero.
        ///
        /// So says the reference of D3D9. Drivers may keep the lane instead,
        /// which is what the interpreter expects without this.
        const LARGEST_LENGTH = 1 << 2;
        /// What `exceptions` names is open, for draws of the devices of Microsoft.
        const EXCEPTIONS = 1 << 3;
    }
}

/// The result of an opcode that computes in the lanes of one pixel or vertex.
///
/// `None` for an opcode that is none of these. The operands are complete:
/// swizzled and modified, with the rows of a matrix one after the other.
pub fn compute(opcode: Opcode, sources: &[Row], rules: Rules) -> Option<Row> {
    let result = by_the_text(opcode, sources, rules)?;
    Some(if rules.options.contains(Options::EXCEPTIONS) {
        exceptions::numbers(opcode, sources, result)
    } else {
        result
    })
}

fn by_the_text(opcode: Opcode, sources: &[Row], rules: Rules) -> Option<Row> {
    let keeps_zero = rules.options.contains(Options::KEEPS_ZERO);
    let row = |index: usize| sources[index];
    let each = |function: &dyn Fn([Number; 3]) -> Number| -> Row {
        std::array::from_fn(|lane| {
            function(
                [0, 1, 2].map(|index| sources.get(index).map_or(Number::ZERO, |row| row[lane])),
            )
        })
    };
    // D3D9 wants a replicate swizzle on a scalar operand, which gives every
    // lane the same value; without one the project reads the last lane.
    let scalar = |function: &dyn Fn(Number) -> Number| [function(row(0)[3]); 4];
    let times = |a: Number, b: Number| a.times(b, keeps_zero);
    let dot3 = |a: Row, b: Row| dot_by(xyz(a), xyz(b), keeps_zero);
    let matrix = |columns: usize, rows: usize| -> Row {
        std::array::from_fn(|lane| {
            if lane >= rows {
                // The lanes past the rows are outside every valid mask.
                Number::ZERO
            } else if columns == 4 {
                dot_by(row(0), row(1 + lane), keeps_zero)
            } else {
                dot3(row(0), row(1 + lane))
            }
        })
    };
    Some(match opcode {
        Opcode::Mov => row(0),
        Opcode::Add => each(&|[a, b, _]| a + b),
        Opcode::Sub => each(&|[a, b, _]| a - b),
        Opcode::Mul => each(&|[a, b, _]| times(a, b)),
        Opcode::Mad => each(&|[a, b, c]| times(a, b) + c),
        Opcode::Lrp => each(&|[factor, a, b]| times(factor, a - b) + b),
        Opcode::Min => each(&|[a, b, _]| a.min(b)),
        Opcode::Max => each(&|[a, b, _]| a.max(b)),
        Opcode::Slt => each(&|[a, b, _]| a.less(b).number()),
        Opcode::Sge => each(&|[a, b, _]| b.less_equal(a).number()),
        Opcode::Cmp => each(&|[a, b, c]| Number::ZERO.less_equal(a).choose(b, c)),
        // Up to ps_1_3 the operand is the alpha of r0 for every lane, in a pair
        // too. ps_1_4 tests each lane.
        Opcode::Cnd if rules.minor < 4 => {
            let is_first = Number::exact(0.5).less(row(0)[3]);
            each(&|[_, a, b]| is_first.choose(a, b))
        }
        Opcode::Cnd => each(&|[a, b, c]| Number::exact(0.5).less(a).choose(b, c)),
        Opcode::Frc => each(&|[a, ..]| a.fract()),
        Opcode::Abs => each(&|[a, ..]| a.abs()),
        Opcode::Sgn => each(&|[a, ..]| {
            let negative = a.less(Number::ZERO).choose(-Number::ONE, Number::ZERO);
            Number::ZERO.less(a).choose(Number::ONE, negative)
        }),
        Opcode::Dp3 => [dot3(row(0), row(1)); 4],
        Opcode::Dp4 => [dot_by(row(0), row(1), keeps_zero); 4],
        Opcode::Dp2Add => {
            let [[a, b, ..], [c, d, ..]] = [row(0), row(1)];
            [times(a, c) + times(b, d) + row(2)[0]; 4]
        }
        Opcode::M4x4 => matrix(4, 4),
        Opcode::M4x3 => matrix(4, 3),
        Opcode::M3x4 => matrix(3, 4),
        Opcode::M3x3 => matrix(3, 3),
        Opcode::M3x2 => matrix(3, 2),
        Opcode::Crs => {
            let [a, b] = [row(0), row(1)];
            let lane = |i: usize, j: usize| times(a[i], b[j]) - times(a[j], b[i]);
            [lane(1, 2), lane(2, 0), lane(0, 1), Number::ZERO]
        }
        Opcode::Rcp => scalar(&reciprocal),
        Opcode::Rsq => scalar(&|value| reciprocal(value.abs().sqrt())),
        Opcode::ExpP if rules.major < 2 => {
            let value = row(0)[3];
            let whole = value.floor().map_or(Number::UNKNOWN, Number::exact);
            [
                power_of_whole(whole),
                value.fract(),
                power_of_two(value).partial(),
                Number::ONE,
            ]
        }
        Opcode::LogP if rules.major < 2 => parts_of_logarithm(row(0)[3]),
        Opcode::Exp => scalar(&power_of_two),
        Opcode::Log => scalar(&logarithm),
        // The text allows an error of 2^-10. Both devices of Microsoft cut the
        // mantissa to fifteen bits, and the project computes all of them.
        Opcode::ExpP => scalar(&|value| power_of_two(value).partial()),
        Opcode::LogP => scalar(&|value| logarithm(value).partial()),
        Opcode::Pow => [power(row(0)[0], row(1)[0]); 4],
        Opcode::SinCos => {
            // D3D9 defines the result for angles within half a turn.
            let [sin, cos] = row(0)[0].sin_cos();
            // Model 2 leaves the third lane undefined, model 3 leaves it alone;
            // no valid mask has it in either.
            let third = if rules.major < 3 {
                Number::UNKNOWN
            } else {
                Number::ZERO
            };
            [cos, sin, third, Number::ZERO]
        }
        Opcode::Nrm => normalize(row(0), rules.options.contains(Options::LARGEST_LENGTH)),
        Opcode::Lit => light(row(0)),
        Opcode::Dst => {
            let [[_, y, z, _], [_, height, _, w]] = [row(0), row(1)];
            [Number::ONE, times(y, height), z, w]
        }
        _ => return None,
    })
}

/// The comparison of `setp`, `ifc` and `breakc`.
///
/// Next to a NaN only "not equal" holds by IEEE. D3D9 does not say, so the
/// interpreter leaves every comparison with one open.
pub fn compare(function: CmpFunc, a: Number, b: Number) -> Truth {
    match function {
        CmpFunc::Gt => b.less(a),
        CmpFunc::Eq => a.equal(b),
        CmpFunc::Ge => b.less_equal(a),
        CmpFunc::Lt => a.less(b),
        CmpFunc::Ne => a.equal(b).not(),
        CmpFunc::Le => a.less_equal(b),
    }
}

/// Where `value` is zero `at_zero`, elsewhere `otherwise`.
fn unless_zero(value: Number, at_zero: f64, otherwise: Number) -> Number {
    value.is_zero().choose(Number::exact(at_zero), otherwise)
}

fn reciprocal(value: Number) -> Number {
    unless_zero(value, LARGE, Number::ONE / value)
}

/// The logarithm of the absolute value; of zero, the negative of [`LARGE`].
fn logarithm(value: Number) -> Number {
    unless_zero(value, -LARGE, value.abs().log2())
}

/// `logp` of `vs_1_1`: the exponent, the mantissa, the logarithm and one.
///
/// The text of today has the logarithm in every lane and no word on the
/// version, though `expp` has its parts there. WARP and the reference
/// rasterizer both draw the parts.
fn parts_of_logarithm(value: Number) -> Row {
    let size = value.abs();
    let whole = logarithm(value).partial();
    let [exponent, mantissa] = if size.is_zero() == Truth::Yes {
        [whole, Number::ONE]
    } else if size.value.is_infinite() {
        [Number::exact(128.0), Number::ONE]
    } else {
        let exponent = size.exponent().map_or(Number::UNKNOWN, Number::exact);
        [exponent, size / exponent.exp2()]
    };
    [exponent, mantissa, whole, Number::ONE]
}

/// Two to the power of a number, [`LARGE`] past the largest number.
fn power_of_two(value: Number) -> Number {
    let is_large = Number::exact(128.0).less_equal(value);
    is_large.choose(Number::exact(LARGE), value.exp2())
}

/// As [`power_of_two`] of a whole number, which gives an exact power.
///
/// One below the normal numbers is flushed to zero or not.
fn power_of_whole(whole: Number) -> Number {
    let power = whole.value.exp2();
    if !whole.is_known() || whole.value >= 128.0 {
        power_of_two(whole)
    } else if power < f32::MIN_POSITIVE.into() {
        Number::within(0.0, power)
    } else {
        Number::exact(power)
    }
}

/// The absolute value of `base` to the power of `exponent`.
///
/// It is `exp(exponent * log(base))`, so a base of zero takes its logarithm
/// from [`logarithm`]. The product with an exponent of zero, of either sign, is
/// zero then, and the power one.
fn power(base: Number, exponent: Number) -> Number {
    if base.is_zero() == Truth::Yes {
        let not_above = exponent
            .less(Number::ZERO)
            .choose(Number::exact(LARGE), Number::ONE);
        return Number::ZERO.less(exponent).choose(Number::ZERO, not_above);
    }
    power_of_two(exponent * logarithm(base))
}

/// Every lane divided by the length of the first three.
///
/// Without a length the first three lanes stay zero, and the last one stays
/// too or gets [`Options::LARGEST_LENGTH`].
fn normalize(vector: Row, takes_largest: bool) -> Row {
    let square = dot_by(xyz(vector), xyz(vector), false);
    if square.is_zero() == Truth::Yes {
        let [x, y, z, w] = vector;
        return [x, y, z, if takes_largest { enlarged(w) } else { w }];
    }
    let length = square.sqrt();
    vector.map(|lane| lane / length)
}

/// A number times the largest one, which is infinite for a number above one.
fn enlarged(value: Number) -> Number {
    let largest = f64::from(f32::MAX);
    let is_infinite = Number::ONE.less(value.abs()) == Truth::Yes;
    if is_infinite {
        Number::exact(f64::INFINITY.copysign(value.value))
    } else {
        value * Number::exact(largest)
    }
}

/// The factors of a diffuse and a specular light.
fn light([diffuse, specular, _, exponent]: Row) -> Row {
    let is_lit = Number::ZERO.less(diffuse);
    let is_specular = is_lit.and(Number::ZERO.less(specular));
    let exponent = exponent.clamp(-LARGEST_POWER, LARGEST_POWER);
    [
        Number::ONE,
        is_lit.choose(diffuse, Number::ZERO),
        is_specular.choose(power(specular, exponent), Number::ZERO),
        Number::ONE,
    ]
}

/// The operands of a matrix product: the vector and the rows.
pub const fn matrix_rows(opcode: Opcode) -> usize {
    match opcode {
        Opcode::M4x4 | Opcode::M3x4 => 4,
        Opcode::M4x3 | Opcode::M3x3 => 3,
        Opcode::M3x2 => 2,
        _ => 0,
    }
}

/// A result limited to zero to one where the instruction asks for it.
pub fn saturated(row: Row, is_saturated: bool) -> Row {
    if is_saturated {
        row.map(Number::saturate)
    } else {
        row
    }
}

/// The row of an integer constant or of the loop counter as an operand.
pub fn integers(values: [i32; 4]) -> Row {
    let mut row = ZERO_ROW;
    for (lane, value) in row.iter_mut().zip(values) {
        *lane = Number::exact(value.into());
    }
    row
}

#[cfg(test)]
mod tests;
