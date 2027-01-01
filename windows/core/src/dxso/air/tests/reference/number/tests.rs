//! That a bound holds every number the operands allow, up to the ends of a wide range.

use super::{Number, Truth};

/// Operands of the chains, none of them a round number.
const OPERANDS: [f32; 5] = [0.55, 0.83, 1.1, 1.65, 2.2];

fn assert_holds(name: &str, range: Number, number: f64) {
    assert!(
        range.low() <= number && number <= range.high(),
        "{name}: {number:?} is outside {:?} to {:?}",
        range.low(),
        range.high()
    );
}

/// Half of 1e19 + 1.18 is half of 1e19, so the range began at zero.
#[test]
fn a_range_holds_a_small_end_next_to_a_large_one() {
    for small in [-1.18, 1.18, -1e-30, 1e-30, 0.1, -0.3] {
        for large in [2.1, 7.7, 1e19, 3e38] {
            for (low, high) in [(small, large), (-large, small)] {
                let range = Number::within(low, high);
                assert_holds("the low end", range, low);
                assert_holds("the high end", range, high);
            }
        }
    }
}

/// Ends that need no rounding stay, so a fraction is known not to be negative.
#[test]
fn an_exact_range_is_not_widened() {
    let range = Number::within(0.0, 1.0);
    assert_eq!(range.less(Number::ZERO), Truth::No);
    assert_eq!(Number::ONE.less(range), Truth::No);
}

/// A comparison with a choice between a small negative and a large number stays open.
#[test]
fn a_choice_with_a_large_number_can_be_negative() {
    let chosen = Truth::Open.choose(Number::exact(-1.18), Number::exact(1e19));
    assert_eq!(chosen.less(Number::ZERO), Truth::Open);
    assert_eq!(Number::ZERO.less_equal(chosen), Truth::Open);
    let limited = chosen.clamp(-2.0, 1e19);
    assert_eq!(limited.less(Number::ZERO), Truth::Open);
}

/// The error of an operation is one of the largest result, not of the middle one.
///
/// Every result is one a GPU can give for operands in the range, off by the
/// rounding of a `f32` upwards.
#[test]
fn the_far_end_of_a_wide_range_has_its_own_rounding() {
    let rounding = 1.0 + f64::from(f32::EPSILON) / 2.0;
    let [low, high] = [1.0, 1025.0];
    let wide = Number::within(low, high);
    let two = Number::exact(2.0);
    assert_holds("a product", wide * two, high * 2.0 * rounding);
    assert_holds("a sum", wide + two, (high + 2.0) * rounding);
    assert_holds("a quotient", Number::ONE / wide, rounding / low);
    assert_holds("a root", wide.sqrt(), high.sqrt() * rounding);
    assert_holds("a power", wide.pow(two), high * high * rounding);
    let exponent = Number::within(-20.0, 20.0);
    assert_holds("exp2", exponent.exp2(), 20_f64.exp2() * rounding);
    assert_holds("exp", exponent.exp(), 20_f64.exp() * rounding);
}

/// A divisor that may be near the largest number leaves the quotient open.
///
/// Its reciprocal is one a GPU may flush to zero, and the quotient is zero then.
#[test]
fn a_divisor_with_a_flushed_reciprocal_leaves_the_quotient_open() {
    let quotient = |low, high| Number::exact(1e38) / Number::within(low, high);
    assert_holds("a flushed quotient", quotient(7.2e37, 8.6e37), 0.0);
    assert!(quotient(7.2e37, 7.8e37).is_known());
}

/// The bound of a chain holds what the same chain gives in single precision.
#[test]
fn a_bound_holds_the_result_in_single_precision() {
    for x in OPERANDS {
        for y in OPERANDS {
            let [p, q] = [x, y].map(Number::from);
            let product = x * y;
            let chains = [
                ("x * y + x", p * q + p, x.mul_add(y, x)),
                ("x * y + x, rounded twice", p * q + p, product + x),
                ("x / y - y", p / q - q, x / y - y),
                ("the root of x * y", (p * q).sqrt(), (x * y).sqrt()),
                ("exp2(x) * y", p.exp2() * q, x.exp2() * y),
                ("log2(x) + y", p.log2() + q, x.log2() + y),
                ("the fraction of x * y", (p * q).fract(), (x * y).fract()),
            ];
            for (name, bound, result) in chains {
                assert_holds(name, bound, result.into());
            }
        }
    }
}
