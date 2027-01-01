use super::*;
use crate::dxso::{
    DeclUsage,
    air::{
        Emitter,
        signature::Buffer,
        tests::{
            image::bytes,
            metal::Bound,
            values::{return_values, shade},
        },
    },
    link::Semantic,
};

/// A pixel function with two unknown `float`s.
fn builder() -> (FunctionBuilder, Value, Value) {
    let mut builder = FunctionBuilder::new();
    let (x, y) = begin(&mut builder);
    (builder, x, y)
}

fn begin(builder: &mut FunctionBuilder) -> (Value, Value) {
    builder.begin(Stage::Pixel);
    let input = builder.argument(Argument::Varying(Semantic::new(DeclUsage::Texcoord, 0)));
    (builder.extract(input, 0), builder.extract(input, 1))
}

#[test]
fn neutral_operands_fold() {
    let (mut builder, x, y) = builder();
    let zero = builder.f32(0.0);
    let negative_zero = builder.f32(-0.0);
    let one = builder.f32(1.0);
    let minus_one = builder.f32(-1.0);
    let negative = builder.fneg(x);

    assert_eq!(builder.fmul(x, one), x);
    assert_eq!(builder.fmul(one, x), x);
    assert_eq!(builder.fmul(x, zero), zero);
    assert_eq!(builder.fmul(negative_zero, x), zero);
    assert_eq!(builder.fmul(x, minus_one), negative);
    assert_eq!(builder.fadd(x, zero), x);
    assert_eq!(builder.fadd(negative_zero, x), x);
    assert_eq!(builder.fsub(x, zero), x);
    assert_eq!(builder.fsub(zero, x), negative);
    assert_eq!(builder.fsub(x, x), zero);
    assert_eq!(builder.fdiv(x, one), x);
    assert_eq!(builder.fdiv(zero, x), zero);
    assert_eq!(builder.fneg(negative), x);
    let difference = builder.fsub(y, x);
    assert_eq!(builder.fadd(y, negative), difference);
    assert_eq!(builder.fadd(negative, y), difference);
    let sum = builder.fadd(y, x);
    assert_eq!(builder.fsub(y, negative), sum);
}

#[test]
fn operands_that_can_trade_places_are_one_operation() {
    let (mut builder, x, y) = builder();
    let ints = builder.argument(Argument::Buffer(Buffer::PsInt));
    let ints = builder.load(ints);
    let [i, j] = [0, 1].map(|lane| builder.extract(ints, lane));
    let [half, five] = [builder.f32(0.5), builder.i32(5)];
    for apply in [FunctionBuilder::fadd, FunctionBuilder::fmul] {
        assert_eq!(apply(&mut builder, x, y), apply(&mut builder, y, x));
        let scaled = apply(&mut builder, half, x);
        assert_eq!(scaled, apply(&mut builder, x, half));
        assert_eq!(builder.insts[scaled.0 as usize].args[1], half.0);
    }
    for apply in [
        FunctionBuilder::add,
        FunctionBuilder::and,
        FunctionBuilder::or,
        FunctionBuilder::xor,
        |builder: &mut FunctionBuilder, a, b| builder.icmp(IntCompare::Equal, a, b),
        |builder: &mut FunctionBuilder, a, b| builder.icmp(IntCompare::NotEqual, a, b),
    ] {
        assert_eq!(apply(&mut builder, i, j), apply(&mut builder, j, i));
        assert_eq!(apply(&mut builder, i, five), apply(&mut builder, five, i));
    }
    for apply in [
        FunctionBuilder::fsub,
        FunctionBuilder::fdiv,
        |builder: &mut FunctionBuilder, a, b| builder.fcmp(FloatCompare::Less, a, b),
        |builder: &mut FunctionBuilder, a, b| builder.call(Intrinsic::Max, &[a, b]),
    ] {
        assert_ne!(apply(&mut builder, x, y), apply(&mut builder, y, x));
    }
    let below = builder.icmp(IntCompare::Below, i, j);
    assert_ne!(builder.icmp(IntCompare::Below, j, i), below);
    let above = builder.icmp(IntCompare::Below, five, i);
    assert_eq!(builder.insts[above.0 as usize].args[..2], [five.0, i.0]);
    let shift = builder.shift_right(i, j);
    assert_ne!(builder.shift_right(j, i), shift);
    let left = builder.shift_left(i, j);
    assert_ne!(left, shift);
    assert_ne!(builder.shift_left(j, i), left);
}

#[test]
fn constant_operands_fold() {
    let (mut builder, ..) = builder();
    let two = builder.f32(2.0);
    let three = builder.f32(3.0);
    let results = [
        builder.fadd(two, three),
        builder.fsub(two, three),
        builder.fmul(two, three),
        builder.fdiv(three, two),
        builder.fneg(two),
        builder.call(Intrinsic::Max, &[two, three]),
        builder.call(Intrinsic::Saturate, &[three]),
        builder.call(Intrinsic::MulAdd, &[two, three, two]),
        builder.call(Intrinsic::Fma, &[two, three, three]),
    ]
    .map(|value| builder.float(value).expect("a constant"));
    assert_eq!(results, [5.0, -1.0, 6.0, 1.5, -2.0, 3.0, 1.0, 8.0, 9.0]);
}

#[test]
fn infinities_and_nans_fold_to_their_ieee_values() {
    let (mut builder, x, _) = builder();
    let zero = builder.f32(0.0);
    let one = builder.f32(1.0);
    let nan = builder.f32(f32::NAN);
    let infinity = builder.fdiv(one, zero);
    assert_eq!(builder.float(infinity), Some(f32::INFINITY));
    let invalid = builder.fsub(infinity, infinity);
    assert!(builder.float(invalid).expect("a constant").is_nan());
    let invalid = builder.fdiv(zero, zero);
    assert!(builder.float(invalid).expect("a constant").is_nan());
    assert_eq!(builder.call(Intrinsic::Saturate, &[nan]), zero);
    let sum = builder.fadd(nan, x);
    assert_eq!(builder.insts[sum.0 as usize].op, Op::FloatBinary);

    let yes = builder.bool(true);
    let no = builder.bool(false);
    for (compare, expected) in [
        (FloatCompare::Equal, no),
        (FloatCompare::GreaterEqual, no),
        (FloatCompare::UnorderedLess, yes),
        (FloatCompare::NotEqual, yes),
    ] {
        assert_eq!(builder.fcmp(compare, nan, one), expected, "{compare:?}");
    }
    assert_eq!(builder.fcmp(FloatCompare::Less, zero, one), yes);
    assert_eq!(builder.fcmp(FloatCompare::GreaterEqual, zero, one), no);
    assert_eq!(builder.fcmp(FloatCompare::LessEqual, one, one), yes);
}

/// D3D9 defines zero times anything as zero, whatever the other factor is.
#[test]
fn a_constant_zero_factor_gives_zero() {
    let (mut builder, x, _) = builder();
    let two = builder.f32(2.0);
    for zero in [0.0, -0.0, f32::from_bits(1)] {
        let zero = builder.f32(zero);
        let others = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 3.0].map(|b| builder.f32(b));
        for other in others.into_iter().chain([x]) {
            for (a, b) in [(zero, other), (other, zero)] {
                let product = builder.fmul(a, b);
                assert_eq!(builder.float(product), Some(0.0));
                for intrinsic in [Intrinsic::Fma, Intrinsic::MulAdd] {
                    assert_eq!(builder.call(intrinsic, &[a, b, two]), two);
                }
            }
        }
    }
}

/// Operands whose results differ between a rule and its exceptions.
const SPECIALS: [f32; 11] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    1e-40,
    -1e-40,
    2.5,
    -0.3,
];

/// An operation on two `float`s, with a `float` result.
struct Operation {
    name: &'static str,
    apply: fn(&mut FunctionBuilder, Value, Value) -> Value,
    /// Whether it multiplies, so that D3D9's rule for a zero factor holds.
    multiplies: bool,
}

const fn operation(
    name: &'static str,
    apply: fn(&mut FunctionBuilder, Value, Value) -> Value,
    multiplies: bool,
) -> Operation {
    Operation {
        name,
        apply,
        multiplies,
    }
}

/// A sum with a constant that is not neutral.
fn fused(builder: &mut FunctionBuilder, intrinsic: Intrinsic, a: Value, b: Value) -> Value {
    let addend = builder.f32(2.5);
    builder.call(intrinsic, &[a, b, addend])
}

const OPERATIONS: [Operation; 12] = [
    operation("add", FunctionBuilder::fadd, false),
    operation("sub", FunctionBuilder::fsub, false),
    operation("mul", FunctionBuilder::fmul, true),
    operation("div", FunctionBuilder::fdiv, false),
    operation("fma", |b, x, y| fused(b, Intrinsic::Fma, x, y), true),
    operation("mad", |b, x, y| fused(b, Intrinsic::MulAdd, x, y), true),
    operation("max", |b, x, y| b.call(Intrinsic::Max, &[x, y]), false),
    operation("min", |b, x, y| b.call(Intrinsic::Min, &[x, y]), false),
    operation("neg", |b, x, _| b.fneg(x), false),
    operation("abs", |b, x, _| b.call(Intrinsic::Abs, &[x]), false),
    operation("floor", |b, x, _| b.call(Intrinsic::Floor, &[x]), false),
    operation(
        "saturate",
        |b, x, _| b.call(Intrinsic::Saturate, &[x]),
        false,
    ),
];

/// The special number the lane of the pixel's position counts to, unknown to the compiler.
fn special(builder: &mut FunctionBuilder, rows: Value, position: Value, lane: u8) -> Value {
    let center = builder.extract(position, lane);
    let row = builder.call(Intrinsic::IntFromFloat, &[center]);
    let row = builder.sign_extend(row);
    let address = builder.element(rows, &[row]);
    let row = builder.load(address);
    builder.extract(row, 0)
}

/// Draw a pixel per pair of [`SPECIALS`]; `build` gets the pair, the column's number first.
fn for_each_pair(
    build: impl Fn(&mut FunctionBuilder, Value, Value) -> Vec<Value>,
) -> Vec<[f32; 16]> {
    let mut emitter = Emitter::new();
    let builder = emitter.begin(Stage::Pixel);
    let position = builder.argument(Argument::Position);
    let rows = builder.argument(Argument::Buffer(Buffer::PsFloat));
    let [x, y] = [0, 1].map(|lane| special(builder, rows, position, lane));
    let values = build(builder, x, y);
    return_values(builder, &values);
    let pixel = emitter.finish().expect("pixel module").bytes().to_vec();
    let rows: Vec<_> = SPECIALS.iter().flat_map(|&value| [value; 4]).collect();
    let rows = Bound {
        slot: 15,
        bytes: bytes(&rows),
        offset: 0,
    };
    shade(&pixel, SPECIALS.len(), vec![rows])
}

/// Whether two results are one to a shader: it flushes denormals and has one NaN and one zero.
fn agree(a: f32, b: f32) -> bool {
    let [a, b] = [a, b].map(flushed);
    let is_same = a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    is_same || (a - b).abs() <= b.abs().min(1.0) * 1e-6
}

fn flushed(value: f32) -> f32 {
    if value.is_subnormal() { 0.0 } else { value }
}

/// What the GPU computes for each pair, or zero for a product D3D9 defines as zero.
fn unfolded() -> Vec<[f32; 16]> {
    let mut results = for_each_pair(|builder, x, y| {
        let apply = |operation: &Operation| (operation.apply)(builder, x, y);
        OPERATIONS.iter().map(apply).collect()
    });
    for (at, results) in results.iter_mut().enumerate() {
        let pair = [at % SPECIALS.len(), at / SPECIALS.len()].map(|at| flushed(SPECIALS[at]));
        if pair.contains(&0.0) {
            for (operation, result) in OPERATIONS.iter().zip(results) {
                match operation.name {
                    _ if !operation.multiplies => {}
                    "mul" => *result = 0.0,
                    _ => *result = 2.5,
                }
            }
        }
    }
    results
}

#[test]
fn a_fold_of_constants_gives_what_the_gpu_computes() {
    let expected = unfolded();
    let (mut builder, ..) = builder();
    let mut wrong = Vec::new();
    for (y, row) in SPECIALS.iter().zip(expected.chunks(SPECIALS.len())) {
        for (x, results) in SPECIALS.iter().zip(row) {
            for (operation, &expected) in OPERATIONS.iter().zip(results) {
                let [a, b] = [*x, *y].map(|value| builder.f32(value));
                let folded = (operation.apply)(&mut builder, a, b);
                let folded = builder.float(folded).expect("a constant");
                if !agree(folded, expected) {
                    wrong.push(format!(
                        "{} {x} {y}: {folded}, not {expected}",
                        operation.name
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The constants an operation can fold with when its other operand is unknown.
const NEUTRAL: [f32; 5] = [0.0, -0.0, 1.0, -1.0, 1e-40];

/// Compares every fold with one constant where the result is a number.
///
/// The float flags promise that it is one, and the folds rely on it.
#[test]
fn a_fold_with_one_constant_gives_what_the_gpu_computes() {
    let expected = unfolded();
    let mut wrong = Vec::new();
    for (at, operation) in OPERATIONS[..6].iter().enumerate() {
        for is_first in [true, false] {
            let folded = for_each_pair(|builder, x, y| {
                let unknown = if is_first { y } else { x };
                let apply = |&constant: &f32| {
                    let constant = builder.f32(constant);
                    let (a, b) = if is_first {
                        (constant, unknown)
                    } else {
                        (unknown, constant)
                    };
                    (operation.apply)(builder, a, b)
                };
                NEUTRAL.iter().map(apply).collect()
            });
            for (pixel, expected) in expected.iter().enumerate() {
                let [x, y] = [pixel % SPECIALS.len(), pixel / SPECIALS.len()];
                let constant = SPECIALS[if is_first { x } else { y }].to_bits();
                let constant = NEUTRAL.iter().position(|value| value.to_bits() == constant);
                let Some(constant) = constant else {
                    continue;
                };
                let result = folded[pixel][constant];
                let expected = expected[at];
                if !expected.is_nan() && !agree(result, expected) {
                    let [x, y] = [x, y].map(|at| SPECIALS[at]);
                    let name = operation.name;
                    wrong.push(format!(
                        "{name} {x} {y}, first {is_first}: {result}, not {expected}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Every comparison, ordered first.
const COMPARES: [FloatCompare; 10] = [
    FloatCompare::Equal,
    FloatCompare::Greater,
    FloatCompare::GreaterEqual,
    FloatCompare::Less,
    FloatCompare::LessEqual,
    FloatCompare::UnorderedGreater,
    FloatCompare::UnorderedGreaterEqual,
    FloatCompare::UnorderedLess,
    FloatCompare::UnorderedLessEqual,
    FloatCompare::NotEqual,
];

#[test]
fn a_comparison_of_constants_folds_to_what_the_gpu_decides() {
    let results = for_each_pair(|builder, x, y| {
        let [one, zero] = [1.0, 0.0].map(|value| builder.f32(value));
        let decide = |&compare: &FloatCompare| {
            let holds = builder.fcmp(compare, x, y);
            builder.select(holds, one, zero)
        };
        COMPARES.iter().map(decide).collect()
    });
    let expected = results;
    let (mut builder, ..) = builder();
    let mut wrong = Vec::new();
    for (y, row) in SPECIALS.iter().zip(expected.chunks(SPECIALS.len())) {
        for (x, results) in SPECIALS.iter().zip(row) {
            for (compare, &expected) in COMPARES.iter().zip(results) {
                let [a, b] = [*x, *y].map(|value| builder.f32(value));
                let folded = builder.fcmp(*compare, a, b);
                let folded = builder.bits(folded).expect("a constant") != 0;
                if folded != (expected != 0.0) {
                    wrong.push(format!("{compare:?} {x} {y}: {folded}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `value`, its negative, its absolute value and the negative of that.
fn forms_of(builder: &mut FunctionBuilder, value: Value) -> [Value; 4] {
    let size = builder.call(Intrinsic::Abs, &[value]);
    [value, builder.fneg(value), size, builder.fneg(size)]
}

#[test]
fn a_form_of_a_form_is_one_of_four() {
    let (mut builder, x, _) = builder();
    let forms = forms_of(&mut builder, x);
    let [_, negative, size, negative_size] = forms;
    for form in forms {
        assert_eq!(builder.call(Intrinsic::Abs, &[form]), size);
    }
    let zero = builder.f32(0.0);
    let minus_one = builder.f32(-1.0);
    assert_eq!(builder.fsub(zero, x), negative);
    assert_eq!(builder.fmul(size, minus_one), negative_size);
}

/// No comparison of two forms is left, and what is there instead has their result.
#[test]
fn forms_of_one_value_are_never_compared_with_each_other() {
    let (mut builder, x, y) = builder();
    let forms = forms_of(&mut builder, x);
    let others = forms_of(&mut builder, y);
    let pairs = (0..16).map(|at| [at / 4, at % 4]).filter(|[a, b]| a != b);
    for [a, b] in pairs {
        for intrinsic in [Intrinsic::Max, Intrinsic::Min] {
            let result = builder.call(intrinsic, &[forms[a], forms[b]]);
            assert!(forms.contains(&result), "{a} {b}");
            let result = builder.call(intrinsic, &[forms[a], others[b]]);
            assert!(!forms.contains(&result) && !others.contains(&result));
        }
        for compare in COMPARES {
            let result = builder.fcmp(compare, forms[a], forms[b]);
            let inst = &builder.insts()[result.0 as usize];
            let is_with_zero = inst.args[0] == x.0 && builder.bits(Value(inst.args[1])) == Some(0);
            assert!(
                inst.op == Op::Constant || is_with_zero,
                "{compare:?} {a} {b}"
            );
        }
    }
}

/// Where the value is no number, only it and its negative have the exact result.
#[test]
fn a_comparison_of_forms_has_the_result_of_the_forms() {
    let mut wrong = Vec::new();
    let pairs = (0..16).map(|at| [at / 4, at % 4]).filter(|[a, b]| a != b);
    for [a, b] in pairs {
        let results = for_each_pair(|builder, x, _| {
            let forms = forms_of(builder, x);
            let [one, zero] = [1.0, 0.0].map(|value| builder.f32(value));
            let operands = [forms[a], forms[b]];
            let extremes = [Intrinsic::Max, Intrinsic::Min];
            let extremes = extremes.map(|intrinsic| builder.call(intrinsic, &operands));
            let compares = COMPARES.map(|compare| {
                let holds = builder.fcmp(compare, operands[0], operands[1]);
                builder.select(holds, one, zero)
            });
            extremes.into_iter().chain(compares).collect()
        });
        for (&x, results) in SPECIALS.iter().zip(&results) {
            if x.is_nan() && a.max(b) > 1 {
                continue;
            }
            let x = flushed(x);
            let forms = [x, -x, x.abs(), -x.abs()];
            let [first, second] = [forms[a], forms[b]];
            let compares =
                COMPARES.map(|compare| f32::from(u8::from(compare.holds(first, second))));
            let extremes = [first.max(second), first.min(second)];
            let expected = extremes.into_iter().chain(compares);
            for (at, (expected, &result)) in expected.zip(results).enumerate() {
                if !agree(result, expected) {
                    let what = at.checked_sub(2).map(|at| COMPARES[at]);
                    wrong.push(format!(
                        "{what:?} of {first} {second}: {result}, not {expected}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} {wrong:#?}", wrong.len());
}

/// Every choice between two forms by the sign of a third is one of the four.
#[test]
fn a_form_chosen_by_the_sign_is_a_form() {
    const FORMS: [fn(f32) -> f32; 4] = [|x| x, |x| -x, f32::abs, |x| -x.abs()];
    let (mut builder, x, y) = builder();
    let forms = forms_of(&mut builder, x);
    let zero = builder.f32(0.0);
    for at in 0..64 {
        let [a, b, tested] = [at / 16, at / 4 % 4, at % 4];
        for compare in COMPARES {
            for is_swapped in [false, true] {
                let order = |value, zero| {
                    if is_swapped {
                        [zero, value]
                    } else {
                        [value, zero]
                    }
                };
                let [left, right] = order(forms[tested], zero);
                let condition = builder.fcmp(compare, left, right);
                let result = builder.select(condition, forms[a], forms[b]);
                let form = forms.iter().position(|&form| form == result);
                let form = form.unwrap_or_else(|| panic!("{compare:?} {a} {b} {tested}"));
                for value in [2.0, -2.0] {
                    let [left, right] = [FORMS[tested](value), 0.0];
                    let [left, right] = if is_swapped {
                        [right, left]
                    } else {
                        [left, right]
                    };
                    let chosen = if compare.holds(left, right) { a } else { b };
                    let results = [form, chosen].map(|form| FORMS[form](value).to_bits());
                    assert_eq!(results[0], results[1], "{compare:?} {a} {b} {tested}");
                }
            }
        }
    }
    let by_other = builder.fcmp(FloatCompare::Less, y, zero);
    let chosen = builder.select(by_other, forms[1], x);
    assert!(!forms.contains(&chosen));
    assert!(!builder.is_form(by_other, forms[1], x));
}

/// A sum or a difference of two forms is never compared with zero, the forms' value is.
///
/// A sum of twice the same form is no comparison of two.
#[test]
fn a_sum_of_forms_compares_as_its_number() {
    let (mut builder, x, y) = builder();
    let forms = forms_of(&mut builder, x);
    let zero = builder.f32(0.0);
    let pairs = (0..16).map(|at| [at / 4, at % 4]).filter(|[a, b]| a != b);
    for [a, b] in pairs {
        for apply in [FunctionBuilder::fadd, FunctionBuilder::fsub] {
            let sum = apply(&mut builder, forms[a], forms[b]);
            let base = builder.signed(sum).base;
            let [first, second, ..] = builder.insts()[base.0 as usize].args;
            if first == second {
                continue;
            }
            for form in forms_of(&mut builder, sum) {
                for compare in COMPARES {
                    for [left, right] in [[form, zero], [zero, form]] {
                        let result = builder.fcmp(compare, left, right);
                        let inst = &builder.insts()[result.0 as usize];
                        let is_known = inst.op == Op::Constant;
                        assert!(is_known || inst.args[0] == x.0, "{compare:?} {a} {b}");
                    }
                }
            }
        }
    }
    let sum = builder.fsub(x, y);
    let result = builder.fcmp(FloatCompare::Less, sum, zero);
    assert_eq!(
        builder.insts()[result.0 as usize].args[..2],
        [sum.0, zero.0]
    );
}

/// Metal has no comparison that tells only whether a value is a number.
#[test]
fn a_comparison_with_zero_is_one_metal_has() {
    for wanted in 0..=FloatCompare::OUTCOMES {
        let holds = |value: f32| wanted & FloatCompare::outcome(value, 0.0) != 0;
        let number = FloatCompare::with_zero(holds);
        let is_known = matches!(number, 0 | FloatCompare::OUTCOMES);
        let is_plain = COMPARES
            .iter()
            .any(|&compare| u16::from(compare as u8) == number);
        assert!(is_known || is_plain, "{wanted} gives {number}");
        for value in [0.0, 1.0, -1.0] {
            let outcome = FloatCompare::outcome(value, 0.0);
            assert_eq!(number & outcome, wanted & outcome, "{wanted} of {value}");
        }
    }
}

#[test]
fn a_fused_product_with_a_neutral_operand_folds() {
    let (mut builder, x, y) = builder();
    let zero = builder.f32(0.0);
    let one = builder.f32(1.0);
    let product = builder.fmul(x, y);
    let sum = builder.fadd(x, y);
    for intrinsic in [Intrinsic::Fma, Intrinsic::MulAdd] {
        assert_eq!(builder.call(intrinsic, &[x, y, zero]), product);
        assert_eq!(builder.call(intrinsic, &[x, one, y]), sum);
        assert_eq!(builder.call(intrinsic, &[zero, x, y]), y);
    }
}

#[test]
fn integers_and_conditions_fold() {
    let (mut builder, x, y) = builder();
    let bits = builder.argument(Argument::Buffer(Buffer::PsBool));
    let bits = builder.load(bits);
    let zero = builder.i32(0);
    let five = builder.i32(5);
    let minus_one = builder.i32(-1);
    let four = builder.i32(4);
    assert_eq!(builder.add(bits, zero), bits);
    assert_eq!(builder.add(five, minus_one), four);
    assert_eq!(builder.and(bits, zero), zero);
    assert_eq!(builder.and(minus_one, bits), bits);
    assert_eq!(builder.or(bits, zero), bits);
    assert_eq!(builder.or(bits, minus_one), minus_one);
    assert_eq!(builder.or(minus_one, bits), minus_one);
    assert_eq!(builder.xor(bits, zero), bits);
    let big = builder.i32(0x0FFF_FFFF);
    assert_eq!(builder.shift_right(minus_one, four), big);
    let one = builder.i32(1);
    assert_eq!(builder.and(five, four), four);
    assert_eq!(builder.or(four, one), five);
    assert_eq!(builder.xor(five, four), one);
    assert_eq!(builder.shift_right(bits, zero), bits);
    let sixteen = builder.i32(16);
    assert_eq!(builder.shift_left(one, four), sixteen);
    assert_eq!(builder.shift_left(bits, zero), bits);
    let row = builder.i64(5);
    assert_eq!(builder.sign_extend(five), row);
    let row = builder.sign_extend(minus_one);
    assert_eq!(builder.insts[row.0 as usize].op, Op::SignExtend);

    let yes = builder.bool(true);
    let no = builder.bool(false);
    assert_eq!(builder.icmp(IntCompare::Equal, five, four), no);
    assert_eq!(builder.icmp(IntCompare::NotEqual, five, four), yes);
    assert_eq!(builder.icmp(IntCompare::Below, four, five), yes);
    assert_eq!(builder.icmp(IntCompare::Below, five, five), no);
    assert_eq!(builder.icmp(IntCompare::Below, minus_one, five), no);
    assert_eq!(builder.not(yes), no);
    let below = builder.fcmp(FloatCompare::Less, x, y);
    let not_below = builder.fcmp(FloatCompare::UnorderedGreaterEqual, x, y);
    assert_eq!(builder.not(below), not_below);
    assert_eq!(builder.not(not_below), below);
    let is_five = builder.icmp(IntCompare::Equal, bits, five);
    let is_not_five = builder.not(is_five);
    assert_ne!(is_not_five, is_five);
    assert_eq!(builder.not(is_not_five), is_five);
    let differ = builder.xor(below, is_five);
    let agree = builder.not(differ);
    assert!(![below, is_five, differ].contains(&agree));
    assert_eq!(builder.not(agree), differ);
    assert_eq!(builder.select(yes, x, y), x);
    assert_eq!(builder.select(no, x, y), y);
    assert_eq!(builder.select(below, x, x), x);
}

/// A constant keeps every bit, also of a denormal number and of a NaN.
#[test]
fn the_bits_of_a_constant_fold() {
    let (mut builder, ..) = builder();
    for bits in [0, 0x3F80_0000, 1, 0x007F_FFFF, 0x7F80_0000, 0x7FC0_1234] {
        let float = builder.f32(f32::from_bits(bits));
        let int = builder.i32(bits.cast_signed());
        assert_eq!(builder.bitcast(float), int, "{bits:#x}");
        assert_eq!(builder.bitcast(int), float, "{bits:#x}");
    }
}

#[test]
fn equal_readings_of_bits_are_one_record() {
    let (mut builder, x, y) = builder();
    let bits = builder.bitcast(x);
    assert_eq!(builder.ty(bits), Ty::I32);
    assert_eq!(builder.bitcast(x), bits);
    assert_ne!(builder.bitcast(y), bits);
    let one = builder.i32(1);
    let next = builder.add(bits, one);
    let float = builder.bitcast(next);
    assert_eq!(builder.ty(float), Ty::F32);
    assert_eq!(builder.bitcast(next), float);
}

#[test]
fn vectors_and_lanes_cancel() {
    let (mut builder, x, y) = builder();
    let vector = builder.vector(&[y, x]);
    assert_eq!(builder.extract(vector, 0), y);
    let input = builder.argument(Argument::Varying(Semantic::new(DeclUsage::Texcoord, 1)));
    let parts = [0, 1, 2, 3].map(|lane| builder.extract(input, lane));
    assert_eq!(builder.vector(&parts), input);
    assert_ne!(builder.vector(&parts[..3]), input);
    let swapped = [1, 0, 2, 3].map(|lane: usize| parts[lane]);
    assert_ne!(builder.vector(&swapped), input);

    let zero = builder.f32(0.0);
    let half = builder.f32(0.5);
    let constant = builder.vector(&[zero, half, zero]);
    assert_eq!(builder.insts[constant.0 as usize].op, Op::ConstantVector);
    assert_eq!(builder.extract(constant, 1), half);
    let zeros = builder.vector(&[zero, zero, zero]);
    assert_eq!(builder.insts[zeros.0 as usize].op, Op::Zero);
    assert_eq!(builder.extract(zeros, 2), zero);
}

#[test]
fn equal_operations_and_reads_are_one_record() {
    let (mut builder, x, y) = builder();
    let buffer = builder.argument(Argument::Buffer(Buffer::PsFloat));
    let mut read = |row| {
        let row = builder.i64(row);
        let address = builder.element(buffer, &[row]);
        builder.load(address)
    };
    let first = read(7);
    assert_eq!(read(7), first);
    assert_ne!(read(8), first);
    assert_ne!(read(0), first);
    let product = builder.fmul(x, y);
    assert_eq!(builder.fmul(x, y), product);
    assert_ne!(builder.fadd(x, y), product);
    let root = builder.call(Intrinsic::ReciprocalSqrt, &[x]);
    assert_eq!(builder.call(Intrinsic::ReciprocalSqrt, &[x]), root);
    assert_ne!(builder.call(Intrinsic::Log2, &[x]), root);
}

#[test]
fn a_value_is_shared_only_where_its_block_dominates() {
    let (mut builder, x, y) = builder();
    let outside = builder.fadd(x, y);
    let condition = builder.fcmp(FloatCompare::Less, x, y);
    let entry = builder.current_block();
    let then = builder.block(entry);
    let after = builder.block(entry);
    builder.br_if(condition, then, after);

    builder.start_block(then);
    assert_eq!(builder.fadd(x, y), outside);
    let inside = builder.fmul(x, y);
    assert_eq!(builder.fmul(x, y), inside);
    let constant = builder.f32(9.0);
    builder.br(after);

    builder.start_block(after);
    assert_eq!(builder.fadd(x, y), outside);
    assert_ne!(builder.fmul(x, y), inside);
    assert_eq!(builder.f32(9.0), constant);
}

#[test]
fn the_table_finds_every_record_after_it_grows() {
    let (mut builder, ..) = builder();
    let count = 3 * u16::try_from(FIRST_SLOTS).expect("slots");
    let values: Vec<_> = (1..=count)
        .map(|value| builder.f32(f32::from(value)))
        .collect();
    for (value, expected) in (1..=count).zip(values) {
        assert_eq!(builder.f32(f32::from(value)), expected);
    }
}

#[test]
fn a_function_reuses_the_buffers_of_the_last() {
    let (mut builder, x, _) = builder();
    let fill = |builder: &mut FunctionBuilder, x| {
        let mut value = x;
        for step in 1..3000_u16 {
            let step = builder.f32(f32::from(step));
            value = builder.fmul(value, step);
        }
        let color = builder.vector(&[value; 4]);
        builder.output(Output::Color(0), color);
        builder.ret();
    };
    let room = |builder: &FunctionBuilder| {
        [
            builder.insts.capacity(),
            builder.constants.capacity(),
            builder.shared.slots.len(),
            builder.arguments.capacity(),
            builder.outputs.capacity(),
        ]
    };
    fill(&mut builder, x);
    let before = (room(&builder), builder.insts.clone());
    let (x, _) = begin(&mut builder);
    fill(&mut builder, x);
    assert_eq!((room(&builder), builder.insts.clone()), before);
}

#[test]
fn marking_follows_a_loop_back() {
    let (mut builder, x, y) = builder();
    let entry = builder.current_block();
    let body = builder.block(entry);
    let after = builder.block(body);
    builder.br(body);
    builder.start_block(body);
    let sum = builder.phi(Ty::F32, 2);
    let done = builder.fcmp(FloatCompare::Greater, sum, y);
    // Only the phi names the next sum, which it does from an earlier position.
    let step = builder.fmul(x, y);
    let next = builder.fadd(sum, step);
    let unused = builder.fsub(next, y);
    builder.set_source(sum, 0, x, entry);
    builder.set_source(sum, 1, next, body);
    builder.br_if(done, after, body);
    builder.start_block(after);
    let color = builder.vector(&[sum, sum, sum, sum]);
    builder.output(Output::Color(0), color);
    builder.ret();
    let mut numbers = Vec::new();
    builder.mark(&mut numbers, &mut Vec::new());
    let is_marked = |value: Value| numbers[value.0 as usize] != 0;
    assert!(is_marked(step) && is_marked(next) && is_marked(done));
    assert!(!is_marked(unused));
}

/// Every phi of a loop leads to the next one, and only through a later value.
///
/// A pass over the function per phi would not end within the time a test has.
#[test]
fn marking_a_chain_of_phis_takes_one_pass() {
    const LINKS: usize = 100_000;
    let (mut builder, x, y) = builder();
    let entry = builder.current_block();
    let body = builder.block(entry);
    let after = builder.block(body);
    builder.br(body);
    builder.start_block(body);
    let phis: Vec<_> = (0..LINKS).map(|_| builder.phi(Ty::F32, 2)).collect();
    for (at, &phi) in phis.iter().enumerate() {
        let next = phis.get(at + 1).copied().unwrap_or(y);
        let next = builder.fneg(next);
        builder.set_source(phi, 0, x, entry);
        builder.set_source(phi, 1, next, body);
    }
    let done = builder.fcmp(FloatCompare::Greater, x, y);
    builder.br_if(done, after, body);
    builder.start_block(after);
    let color = builder.vector(&[phis[0]; 4]);
    builder.output(Output::Color(0), color);
    builder.ret();
    let mut numbers = Vec::new();
    let mut later = Vec::new();
    builder.mark(&mut numbers, &mut later);
    assert!(phis.iter().all(|phi| numbers[phi.0 as usize] != 0));
    assert_eq!(later.len(), 0);
}

/// Build a loop with a `break` and tell whether marking makes it run once.
///
/// `body` gets the builder, `x`, a phi that is `y` and later `x`, and the
/// number of the round. It returns what the loop leaves with at its `break` and
/// at its end. `is_read` says whether the output is that or `x`. A path around
/// the loop leaves with `y`.
fn runs_once(
    is_read: bool,
    body: impl FnOnce(&mut FunctionBuilder, Value, Value, Value) -> [Value; 2],
) -> bool {
    let (mut builder, x, y) = builder();
    let before = builder.current_block();
    let [start, exit] = [builder.block(before), builder.block(before)];
    let [zero, one, count] = [0, 1, 3].map(|number| builder.i32(number));
    let has_rounds = builder.fcmp(FloatCompare::Less, x, y);
    builder.br_if(has_rounds, start, exit);
    builder.start_block(start);
    let carried = builder.phi(Ty::F32, 2);
    let round = builder.phi(Ty::I32, 2);
    builder.set_source(carried, 0, y, before);
    builder.set_source(round, 0, zero, before);
    let [broken, ended] = body(&mut builder, x, carried, round);
    let leaves = builder.fcmp(FloatCompare::Greater, x, y);
    let from = builder.current_block();
    let last = builder.block(from);
    builder.br_if(leaves, exit, last);
    builder.start_block(last);
    let next = builder.add(round, one);
    builder.set_source(carried, 1, x, last);
    builder.set_source(round, 1, next, last);
    let has_more = builder.icmp(IntCompare::NotEqual, next, count);
    builder.br_back(has_more, start, exit);
    builder.start_block(exit);
    let result = builder.phi(Ty::F32, 3);
    builder.set_source(result, 0, y, before);
    builder.set_source(result, 1, broken, from);
    builder.set_source(result, 2, ended, last);
    let color = builder.vector(&[if is_read { result } else { x }; 4]);
    builder.output(Output::Color(0), color);
    builder.ret();
    let mut numbers = Vec::new();
    builder.mark(&mut numbers, &mut Vec::new());
    assert!(numbers.iter().all(|&number| number <= 1));
    let phis = [carried, round].map(|phi| builder.listed(&builder.insts[phi.0 as usize]).len());
    let is_loop = builder.insts.iter().any(Inst::goes_back);
    assert_eq!(phis, if is_loop { [4, 4] } else { [2, 2] });
    !is_loop
}

/// The rounds stay if the code behind the loop can tell which one was the last.
#[test]
fn a_loop_runs_once_if_no_round_matters() {
    let double = |builder: &mut FunctionBuilder, x| builder.fadd(x, x);
    let carry = |builder: &mut FunctionBuilder, x, carried| {
        let sum = builder.fadd(carried, x);
        builder.fmul(sum, x)
    };
    assert!(runs_once(true, |_, x, _, _| [x, x]));
    assert!(runs_once(true, |builder, x, _, _| [double(builder, x); 2]));
    assert!(runs_once(false, |builder, x, carried, _| {
        [carry(builder, x, carried), x]
    }));

    assert!(!runs_once(true, |builder, x, carried, _| {
        [carry(builder, x, carried); 2]
    }));
    assert!(!runs_once(true, |builder, x, _, round| {
        let first = builder.i32(0);
        let is_first = builder.icmp(IntCompare::Equal, round, first);
        let double = double(builder, x);
        [builder.select(is_first, x, double); 2]
    }));
    assert!(!runs_once(true, |builder, x, _, _| {
        [x, double(builder, x)]
    }));
    assert!(!runs_once(false, |builder, x, _, _| {
        builder.discard();
        [x, x]
    }));
}

/// A side of a condition in the loop counts as a difference between rounds.
#[test]
fn a_loop_with_a_merged_value_stays() {
    assert!(!runs_once(true, |builder, x, _, _| {
        let zero = builder.f32(0.0);
        let double = builder.fadd(x, x);
        let from = builder.current_block();
        let [side, merge] = [builder.block(from), builder.block(from)];
        let condition = builder.fcmp(FloatCompare::Greater, x, zero);
        builder.br_if(condition, side, merge);
        builder.start_block(side);
        builder.br(merge);
        builder.start_block(merge);
        let phi = builder.phi(Ty::F32, 2);
        builder.set_source(phi, 0, x, from);
        builder.set_source(phi, 1, double, side);
        [phi; 2]
    }));
}

/// Three rounds of `body`, which gets the sum so far and returns the next one.
fn repeat(
    builder: &mut FunctionBuilder,
    first: Value,
    body: impl FnOnce(&mut FunctionBuilder, Value) -> Value,
) -> Value {
    let before = builder.current_block();
    let [start, exit] = [builder.block(before), builder.block(before)];
    let [zero, one, count] = [0, 1, 3].map(|number| builder.i32(number));
    builder.br(start);
    builder.start_block(start);
    let sum = builder.phi(Ty::F32, 2);
    let round = builder.phi(Ty::I32, 2);
    let next_sum = body(builder, sum);
    let next = builder.add(round, one);
    let last = builder.current_block();
    builder.set_source(sum, 0, first, before);
    builder.set_source(sum, 1, next_sum, last);
    builder.set_source(round, 0, zero, before);
    builder.set_source(round, 1, next, last);
    let has_more = builder.icmp(IntCompare::NotEqual, next, count);
    builder.br_back(has_more, start, exit);
    builder.start_block(exit);
    next_sum
}

/// The loops that stay in a function that returns `color`.
fn loops(mut builder: FunctionBuilder, color: Value) -> usize {
    let color = builder.vector(&[color; 4]);
    builder.output(Output::Color(0), color);
    builder.ret();
    builder.mark(&mut Vec::new(), &mut Vec::new());
    builder.insts.iter().filter(|inst| inst.goes_back()).count()
}

/// The outer loop hands the sum of the inner one to its next round.
///
/// Nothing behind the inner loop reads it, so that loop alone cannot tell.
#[test]
fn a_loop_in_a_loop_that_stays_is_left_alone() {
    for (is_read, count) in [(true, 2), (false, 0)] {
        let (mut builder, x, y) = builder();
        let mut before_the_round = x;
        repeat(&mut builder, y, |builder, sum| {
            before_the_round = sum;
            repeat(builder, sum, |builder, sum| builder.fadd(sum, x))
        });
        let result = if is_read { before_the_round } else { x };
        assert_eq!(loops(builder, result), count);
    }
}

/// A loop that stays says nothing about the one before it.
#[test]
fn only_the_loop_without_a_result_runs_once() {
    for reads_first in [true, false] {
        let (mut builder, x, y) = builder();
        let first = repeat(&mut builder, y, |builder, sum| builder.fadd(sum, x));
        let second = repeat(&mut builder, x, |builder, sum| builder.fadd(sum, y));
        let result = if reads_first { first } else { second };
        assert_eq!(loops(builder, result), 1);
    }
}

/// A value varies if anything it is made from does, and a phi until told otherwise.
#[test]
fn what_varies_between_pixels_is_tracked() {
    let (mut builder, x, _) = builder();
    let ints = builder.argument(Argument::Buffer(Buffer::PsInt));
    let ints = builder.load(ints);
    let count = builder.extract(ints, 0);
    assert!(builder.varies(count), "nothing is tracked yet");

    builder.track_variation();
    assert!(builder.varies(x));
    assert!(!builder.varies(count));
    let other = builder.extract(ints, 1);
    let [count, other] = [count, other].map(|int| builder.call(Intrinsic::FloatFromInt, &[int]));
    let condition = builder.fcmp(FloatCompare::Less, count, other);
    assert!(!builder.varies(condition));
    let sum = builder.fadd(count, x);
    assert!(builder.varies(sum));

    let phi = builder.phi(Ty::F32, 2);
    let before = builder.fadd(phi, count);
    assert!(builder.varies(before));
    builder.set_uniform(phi);
    let after = builder.fadd(phi, other);
    assert!(!builder.varies(after));

    begin(&mut builder);
    let zero = builder.f32(0.0);
    assert!(builder.varies(zero), "the next function starts without it");
}

/// A value that cannot leave the range from zero to one is not limited again.
#[test]
fn a_saturated_value_stays_as_it_is() {
    let (mut builder, x, y) = builder();
    let limited = [x, y].map(|value| builder.saturate(value));
    assert_ne!(limited, [x, y]);
    let half = builder.f32(0.5);
    let two = builder.f32(2.0);
    let below = builder.f32(-0.5);
    let condition = builder.fcmp(FloatCompare::Less, x, y);
    let product = builder.fmul(limited[0], limited[1]);
    let chosen = builder.select(condition, product, half);
    for value in [limited[0], half, product, chosen] {
        assert_eq!(builder.saturate(value), value);
    }
    let sum = builder.fadd(limited[0], limited[1]);
    let twice = builder.fmul(limited[0], two);
    let other = builder.select(condition, limited[0], x);
    for value in [sum, twice, other, two, below] {
        assert_ne!(builder.saturate(value), value);
    }
}

/// The slope of a number that is the same for every pixel is zero, without Metal.
#[test]
fn a_constant_has_no_slope() {
    let (mut builder, _, _) = builder();
    let number = builder.f32(0.25);
    let vector = builder.vector(&[number; 2]);
    let zero = builder.f32(0.0);
    for axis in [Intrinsic::Dfdx, Intrinsic::Dfdy] {
        assert_eq!(builder.call(axis, &[number]), zero);
        assert_eq!(builder.slope(axis, (vector, 1), None), zero);
    }
}

/// The records of a slope are its own, so an unused one leaves no trace.
#[test]
fn a_slope_shares_no_record() {
    let (mut builder, x, y) = builder();
    let input = builder.argument(Argument::Varying(Semantic::new(DeclUsage::Texcoord, 0)));
    let slope = builder.slope(Intrinsic::Dfdx, (input, 0), Some((input, 1)));
    let quotient = builder.fdiv(x, y);
    let shared = builder.call(Intrinsic::Dfdx, &[quotient]);
    assert_ne!(slope, shared);

    let vector = builder.vector(&[x, y]);
    for (lane, value) in [(0, x), (1, y)] {
        let slope = builder.slope(Intrinsic::Dfdy, (vector, lane), None);
        let operand = builder.insts()[slope.0 as usize].args[0];
        assert_eq!(
            operand, value.0,
            "a lane the shader made is not taken out again"
        );
    }
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a named block never started")]
fn a_branch_to_a_block_that_never_starts_is_an_error() {
    let (mut builder, ..) = builder();
    let entry = builder.current_block();
    let block = builder.block(entry);
    builder.br(block);
    assert_ne!(builder.block_position(block.0), 0);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a phi source is not set")]
fn a_phi_without_a_source_is_an_error() {
    let (mut builder, x, _) = builder();
    let entry = builder.current_block();
    let end = builder.block(entry);
    builder.br(end);
    builder.start_block(end);
    let phi = builder.phi(Ty::F32, 2);
    builder.set_source(phi, 0, x, entry);
    let color = builder.vector(&[phi; 4]);
    builder.output(Output::Color(0), color);
    builder.ret();
    builder.mark(&mut Vec::new(), &mut Vec::new());
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a discard has no value")]
fn a_discard_as_a_value_is_an_error() {
    let (mut builder, ..) = builder();
    builder.call(Intrinsic::Discard, &[]);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "no vector has these parts")]
fn a_vector_of_five_parts_is_an_error() {
    let (mut builder, x, _) = builder();
    builder.vector(&[x; 5]);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "no vector has these parts")]
fn a_vector_of_two_conditions_is_an_error() {
    let (mut builder, x, y) = builder();
    let below = builder.fcmp(FloatCompare::Less, x, y);
    builder.vector(&[below; 2]);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "constants are encoded as signed")]
fn an_index_past_the_signed_range_is_an_error() {
    let (mut builder, ..) = builder();
    builder.i64(1 << 31);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a function has one length of clip distances")]
fn clip_distances_of_two_lengths_are_an_error() {
    let (mut builder, x, y) = builder();
    builder.clip_distance_array(&[x, y]);
    builder.clip_distance_array(&[x]);
}

#[test]
fn a_value_is_known_finite_only_where_every_input_gives_a_number() {
    let (mut builder, x, y) = builder();
    let constants = [1.0, f32::INFINITY, f32::NAN].map(|value| builder.f32(value));
    let [one, infinity, nan] = constants;
    let saturated = builder.call(Intrinsic::Saturate, &[x]);
    let sign = builder.call(Intrinsic::Sign, &[x]);
    let negative = builder.fneg(saturated);
    let condition = builder.fcmp(FloatCompare::Less, x, y);
    let finite = builder.select(condition, one, negative);
    for value in [one, saturated, negative, finite] {
        assert!(builder.is_known_finite(value));
    }
    let either = builder.select(condition, one, x);
    let other = builder.select(condition, y, one);
    let root = builder.call(Intrinsic::ReciprocalSqrt, &[saturated]);
    let negative = builder.fneg(x);
    let product = builder.fmul(saturated, saturated);
    for value in [
        infinity, nan, x, sign, either, other, root, negative, product,
    ] {
        assert!(!builder.is_known_finite(value));
    }
}
