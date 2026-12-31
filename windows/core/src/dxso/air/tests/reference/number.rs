//! Numbers that know how far a GPU may be off.
//!
//! A [`Number`] is a value in double precision with a bound on what the same
//! formula can give in single precision, in any order of its sums and with or
//! without fused operations. A comparison the bound leaves open is
//! [`Truth::Open`], and a choice on it covers both results. A number without
//! a bound is never held against a shader.
//!
//! Infinity is a value of its own that moves, choices and comparisons pass
//! on. What it gives in a sum or a product is left open, as D3D9 does.

use std::ops::{Add, Div, Mul, Neg, Sub};

mod tests;

/// The relative error of one operation.
const ROUNDING: f64 = 1.0 / 8_388_608.0;
/// The relative error of a power, an exponential and a reciprocal root.
const TRANSCENDENTAL: f64 = 8.0 * ROUNDING;
/// The absolute error of a sine and of a cosine within half a turn.
const ANGULAR: f64 = 1.0 / 8192.0;
/// The absolute error of a logarithm, which is all of it next to one.
const LOGARITHMIC: f64 = 1.0 / 1_048_576.0;
/// The largest number a GPU flushes to zero.
const DENORMAL: f64 = 1.2e-38;
/// A result with a relative bound above this says little.
const WEAK: f64 = 0.01;

/// A value and how far the result of a GPU may be from it.
// Copy: two floats, operands of every computation.
#[derive(Clone, Copy, Debug)]
pub struct Number {
    pub value: f64,
    /// Infinite where the result is not known.
    pub error: f64,
}

/// The result of a comparison.
// Copy: one byte, read out of the predicate register by lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Truth {
    Yes,
    No,
    /// Rounding decides, or D3D9 does not say.
    Open,
}

/// Four lanes of a register.
pub type Row = [Number; 4];
/// A point, a direction or the first lanes of a colour.
pub type Vector = [Number; 3];

/// The value of a register nothing wrote.
pub const ZERO_ROW: Row = [Number::ZERO; 4];

impl From<f32> for Number {
    fn from(value: f32) -> Self {
        if value.is_nan() {
            return Self::UNKNOWN;
        }
        if value.is_subnormal() {
            // It is flushed to zero or not.
            return Self::new(0.0, value.abs().into());
        }
        Self::exact(value.into())
    }
}

impl From<bool> for Truth {
    fn from(value: bool) -> Self {
        if value { Self::Yes } else { Self::No }
    }
}

impl Number {
    pub const ZERO: Self = Self::exact(0.0);
    pub const ONE: Self = Self::exact(1.0);
    pub const UNKNOWN: Self = Self::new(0.0, f64::INFINITY);

    pub const fn new(value: f64, error: f64) -> Self {
        Self { value, error }
    }

    pub const fn exact(value: f64) -> Self {
        Self::new(value, 0.0)
    }

    /// A result with an absolute error, unknown outside the range of a `f32`.
    fn result(value: f64, error: f64) -> Self {
        let is_exact_zero = value.abs() + error <= 0.0;
        let error = error + if is_exact_zero { 0.0 } else { DENORMAL };
        let largest = value.abs() + error;
        if largest.is_nan() || largest > f32::MAX.into() {
            return Self::UNKNOWN;
        }
        Self::new(value, error)
    }

    /// A result `spread` from its value at most, with a relative error of its own.
    ///
    /// The error is one of the largest number in the range. One of the value
    /// alone leaves the ends of a wide range out.
    fn rounded(value: f64, spread: f64, relative: f64) -> Self {
        let largest = value.abs() + spread;
        Self::result(value, largest.mul_add(relative, spread))
    }

    pub const fn is_known(self) -> bool {
        self.error.is_finite()
    }

    /// Whether a computation has a defined result with this operand.
    const fn is_finite(self) -> bool {
        self.is_known() && self.value.is_finite()
    }

    /// Whether the bound is small enough that a wrong result is likely to lie outside it.
    pub const fn is_tight(self) -> bool {
        self.is_known()
            && (self.value.is_infinite() || self.error <= WEAK * self.value.abs().max(1.0))
    }

    pub const fn low(self) -> f64 {
        self.value - self.error
    }

    pub const fn high(self) -> f64 {
        self.value + self.error
    }

    /// The largest absolute value in the range.
    const fn largest(self) -> f64 {
        self.value.abs() + self.error
    }

    /// The number as a device may give it that keeps fifteen bits of its mantissa.
    pub fn partial(self) -> Self {
        if self.value.is_finite() {
            self.widened(self.value.abs() / 32768.0)
        } else {
            self
        }
    }

    /// The same number with `error` more to either side.
    pub const fn widened(self, error: f64) -> Self {
        Self::new(self.value, self.error + error)
    }

    /// Any number from `low` to `high`.
    ///
    /// Next to a much larger end, half the distance can round to a range
    /// without the smaller one.
    pub fn within(low: f64, high: f64) -> Self {
        let value = f64::midpoint(low, high);
        let error = (high - value).max(value - low);
        let range = Self::new(value, error);
        if range.low() > low || range.high() < high {
            Self::new(value, error.next_up())
        } else {
            range
        }
    }

    /// A function that never falls, with a relative error of its own.
    fn rising(self, relative: f64, function: impl Fn(f64) -> f64) -> Self {
        if !self.is_finite() {
            return Self::UNKNOWN;
        }
        let value = function(self.value);
        let spread = (function(self.high()) - value).max(value - function(self.low()));
        Self::rounded(value, spread, relative)
    }

    pub fn sqrt(self) -> Self {
        self.rising(TRANSCENDENTAL, |value| value.max(0.0).sqrt())
    }

    pub const fn abs(self) -> Self {
        Self::new(self.value.abs(), self.error)
    }

    /// Two to the power of the number.
    pub fn exp2(self) -> Self {
        self.rising(
            (self.largest() + 1.0).mul_add(ROUNDING, TRANSCENDENTAL),
            f64::exp2,
        )
    }

    /// `e` to the power of the number.
    pub fn exp(self) -> Self {
        // The exponent is multiplied by a constant first.
        self.rising((self.largest() + 1.0) * TRANSCENDENTAL, f64::exp)
    }

    /// The logarithm to base two of a number above zero.
    pub fn log2(self) -> Self {
        if !self.is_finite() || self.low() <= DENORMAL {
            return Self::UNKNOWN;
        }
        self.rising(TRANSCENDENTAL, f64::log2).widened(LOGARITHMIC)
    }

    /// A number that is not negative to a power that is not negative.
    pub fn pow(self, power: Self) -> Self {
        if !self.is_finite() || !power.is_finite() || power.low() < 0.0 {
            return Self::UNKNOWN;
        }
        let base = [self.low(), self.value, self.high()].map(|base| base.max(0.0));
        let corners = base.map(|base| [power.low(), power.high()].map(|power| base.powf(power)));
        let value = self.value.max(0.0).powf(power.value);
        let corners = corners.as_flattened().iter();
        let spread = corners.fold(0.0, |spread, corner| (corner - value).abs().max(spread));
        let above_zero = base.into_iter().filter(|&base| base > 0.0);
        let logarithm = above_zero.fold(0.0, |most: f64, base| most.max(base.log2().abs()));
        // The power multiplies the error of the logarithm, which it is computed from.
        let relative = power.high().mul_add(
            LOGARITHMIC,
            power.high().mul_add(logarithm, 1.0) * TRANSCENDENTAL,
        );
        Self::rounded(value, spread, relative)
    }

    /// The sine and the cosine of an angle within half a turn.
    pub fn sin_cos(self) -> [Self; 2] {
        if !self.is_finite() || self.value.abs() + self.error > 3.15 {
            return [Self::UNKNOWN; 2];
        }
        [self.value.sin(), self.value.cos()].map(|value| Self::result(value, self.error + ANGULAR))
    }

    pub fn clamp(self, low: f64, high: f64) -> Self {
        if !self.is_known() {
            return Self::UNKNOWN;
        }
        if self.value.is_infinite() {
            return Self::exact(self.value.clamp(low, high));
        }
        let [low, high] = [self.low(), self.high()].map(|end| end.clamp(low, high));
        Self::within(low, high)
    }

    /// Limited to the range from zero to one.
    pub fn saturate(self) -> Self {
        self.clamp(0.0, 1.0)
    }

    pub fn min(self, other: Self) -> Self {
        self.less(other).choose(self, other)
    }

    pub fn max(self, other: Self) -> Self {
        self.less(other).choose(other, self)
    }

    /// The part above the whole number below.
    pub fn fract(self) -> Self {
        self.floor().map_or_else(
            || {
                if self.is_finite() {
                    // On one side of a whole number it is zero, on the other one.
                    Self::within(0.0, 1.0)
                } else {
                    Self::UNKNOWN
                }
            },
            |whole| {
                Self::result(
                    self.value - whole,
                    self.largest().mul_add(ROUNDING, self.error),
                )
            },
        )
    }

    pub fn less(self, other: Self) -> Truth {
        if !self.is_known() || !other.is_known() {
            Truth::Open
        } else if self.high() < other.low() {
            Truth::Yes
        } else if self.low() >= other.high() {
            Truth::No
        } else {
            Truth::Open
        }
    }

    pub fn less_equal(self, other: Self) -> Truth {
        other.less(self).not()
    }

    pub fn equal(self, other: Self) -> Truth {
        let is_exact = self.error + other.error <= 0.0;
        let is_same = self.value.total_cmp(&other.value).is_eq()
            || self.value.abs() + other.value.abs() <= 0.0;
        if is_exact && is_same {
            Truth::Yes
        } else if self.less(other) == Truth::Yes || other.less(self) == Truth::Yes {
            Truth::No
        } else {
            Truth::Open
        }
    }

    pub fn is_zero(self) -> Truth {
        self.equal(Self::ZERO)
    }

    /// The whole number below, unless rounding decides which one it is.
    pub fn floor(self) -> Option<f64> {
        let [low, high] = [self.low(), self.high()].map(f64::floor);
        (self.is_finite() && low.total_cmp(&high).is_eq()).then_some(low)
    }

    /// The exponent of a number above zero, unless rounding decides which one it is.
    ///
    /// Open below the smallest normal number, which a device may take for zero.
    pub fn exponent(self) -> Option<f64> {
        let [low, high] = [self.low(), self.high()].map(|end| end.log2().floor());
        let is_normal = self.is_finite() && self.low() >= f32::MIN_POSITIVE.into();
        (is_normal && low.total_cmp(&high).is_eq()).then_some(low)
    }

    /// Whether a result of the GPU is within the bound.
    pub fn allows(self, result: f32) -> bool {
        if !self.is_known() {
            return true;
        }
        if self.value.is_infinite() {
            return f64::from(result).total_cmp(&self.value).is_eq();
        }
        (f64::from(result) - self.value).abs() <= self.error.mul_add(2.0, 1e-7)
    }

    /// A product under the rules of a shader.
    ///
    /// D3D9 hardware gives zero for zero times anything, which a shader can
    /// ask for; without that, zero times infinity is left open.
    pub fn times(self, other: Self, keeps_zero: bool) -> Self {
        let is_zero = |number: Self| number.is_zero() == Truth::Yes;
        if is_zero(self) && (keeps_zero || other.is_finite())
            || is_zero(other) && (keeps_zero || self.is_finite())
        {
            return Self::ZERO;
        }
        if !self.is_finite() || !other.is_finite() {
            return Self::UNKNOWN;
        }
        let value = self.value * other.value;
        let own = self
            .value
            .abs()
            .mul_add(other.error, self.error * other.error);
        let spread = other.value.abs().mul_add(self.error, own);
        Self::rounded(value, spread, ROUNDING)
    }
}

impl Truth {
    pub const fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::No, _) | (_, Self::No) => Self::No,
            (Self::Yes, Self::Yes) => Self::Yes,
            _ => Self::Open,
        }
    }

    pub const fn or(self, other: Self) -> Self {
        self.not().and(other.not()).not()
    }

    pub const fn not(self) -> Self {
        match self {
            Self::Yes => Self::No,
            Self::No => Self::Yes,
            Self::Open => Self::Open,
        }
    }

    /// One of two numbers, or a number whose bound covers both.
    pub fn choose(self, yes: Number, no: Number) -> Number {
        match self {
            Self::Yes => yes,
            Self::No => no,
            Self::Open if yes.is_finite() && no.is_finite() => {
                Number::within(yes.low().min(no.low()), yes.high().max(no.high()))
            }
            Self::Open => Number::UNKNOWN,
        }
    }

    /// One for true, zero for false.
    pub fn number(self) -> Number {
        self.choose(Number::ONE, Number::ZERO)
    }
}

impl Add for Number {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        if self.is_zero() == Truth::Yes && other.is_finite() {
            return other;
        }
        if other.is_zero() == Truth::Yes && self.is_finite() {
            return self;
        }
        if !self.is_finite() || !other.is_finite() {
            return Self::UNKNOWN;
        }
        // A sum in another order has parts as large as the operands.
        let size = self.largest() + other.largest();
        let error = size.mul_add(ROUNDING, self.error + other.error);
        Self::result(self.value + other.value, error)
    }
}

impl Neg for Number {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.value, self.error)
    }
}

impl Sub for Number {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + -other
    }
}

/// A product in which zero times infinity is left open.
impl Mul for Number {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        self.times(other, false)
    }
}

impl Div for Number {
    type Output = Self;

    fn div(self, other: Self) -> Self {
        let smallest = other.value.abs() - other.error;
        // The reciprocal of a number near the largest is flushed to zero.
        if !self.is_finite() || !other.is_finite() || smallest <= DENORMAL || other.largest() > 8e37
        {
            return Self::UNKNOWN;
        }
        let value = self.value / other.value;
        let spread = value.abs().mul_add(other.error, self.error) / smallest;
        Self::rounded(value, spread, 3.0 * ROUNDING)
    }
}

pub fn row(values: [f32; 4]) -> Row {
    values.map(Number::from)
}

pub fn vector(values: [f32; 3]) -> Vector {
    values.map(Number::from)
}

pub const fn xyz([x, y, z, _]: Row) -> Vector {
    [x, y, z]
}

/// The sum of the products of two vectors under the rules of a shader.
pub fn dot_by<const N: usize>(a: [Number; N], b: [Number; N], keeps_zero: bool) -> Number {
    let products = a.into_iter().zip(b).map(|(a, b)| a.times(b, keeps_zero));
    products.fold(Number::ZERO, |sum, product| sum + product)
}

pub fn dot<const N: usize>(a: [Number; N], b: [Number; N]) -> Number {
    dot_by(a, b, false)
}

/// The lanes of two vectors combined one by one.
pub fn each<const N: usize>(
    a: [Number; N],
    b: [Number; N],
    combine: impl Fn(Number, Number) -> Number,
) -> [Number; N] {
    std::array::from_fn(|lane| combine(a[lane], b[lane]))
}

pub fn scale<const N: usize>(vector: [Number; N], factor: Number) -> [Number; N] {
    vector.map(|lane| lane * factor)
}

pub fn length(vector: Vector) -> Number {
    dot(vector, vector).sqrt()
}

/// A vector of length one; a vector without a length stays zero.
pub fn normalize(vector: Vector) -> Vector {
    if dot(vector, vector).is_zero() == Truth::Yes {
        return vector;
    }
    let size = length(vector);
    vector.map(|lane| lane / size)
}
