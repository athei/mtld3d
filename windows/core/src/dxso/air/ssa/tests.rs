use super::*;
use crate::dxso::{DeclUsage, air::signature::Buffer, link::Semantic};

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
    let sum = builder.fadd(y, x);
    assert_eq!(builder.fsub(y, negative), sum);
}

#[test]
fn constant_operands_fold() {
    let (mut builder, ..) = builder();
    let two = builder.f32(2.0);
    let three = builder.f32(3.0);
    let mut results = vec![
        builder.fadd(two, three),
        builder.fsub(two, three),
        builder.fmul(two, three),
        builder.fdiv(three, two),
        builder.fneg(two),
        builder.call(Intrinsic::Max, &[two, three]),
        builder.call(Intrinsic::Saturate, &[three]),
        builder.call(Intrinsic::MulAdd, &[two, three, two]),
    ];
    let sum = results.pop().expect("a result");
    assert_eq!(
        builder.float(sum),
        None,
        "a fused result is the target's choice"
    );
    let results: Vec<_> = results
        .into_iter()
        .map(|value| builder.float(value).expect("a constant"))
        .collect();
    assert_eq!(results, [5.0, -1.0, 6.0, 1.5, -2.0, 3.0, 1.0]);
}

#[test]
fn a_division_by_zero_and_a_nan_fold_to_their_ieee_values() {
    let (mut builder, x, _) = builder();
    let zero = builder.f32(0.0);
    let one = builder.f32(1.0);
    let nan = builder.f32(f32::NAN);
    let infinity = builder.fdiv(one, zero);
    assert_eq!(builder.float(infinity), Some(f32::INFINITY));
    let invalid = builder.fmul(infinity, zero);
    assert!(builder.float(invalid).expect("a constant").is_nan());
    let sum = builder.fadd(nan, x);
    assert_eq!(builder.insts[sum.0 as usize].op, Op::FloatBinary);

    let yes = builder.bool(true);
    let no = builder.bool(false);
    for (compare, expected) in [
        (FloatCompare::Equal, no),
        (FloatCompare::NotEqual, no),
        (FloatCompare::GreaterEqual, no),
        (FloatCompare::UnorderedLess, yes),
        (FloatCompare::UnorderedNotEqual, yes),
    ] {
        assert_eq!(builder.fcmp(compare, nan, one), expected, "{compare:?}");
    }
    assert_eq!(builder.fcmp(FloatCompare::Less, zero, one), yes);
    assert_eq!(builder.fcmp(FloatCompare::GreaterEqual, zero, one), no);
    assert_eq!(builder.fcmp(FloatCompare::LessEqual, one, one), yes);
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
    assert_eq!(builder.shift_right(bits, zero), bits);
    let row = builder.i64(5);
    assert_eq!(builder.sign_extend(five), row);

    let yes = builder.bool(true);
    let no = builder.bool(false);
    assert_eq!(builder.icmp(IntCompare::Equal, five, four), no);
    assert_eq!(builder.icmp(IntCompare::NotEqual, five, four), yes);
    assert_eq!(builder.not(yes), no);
    let below = builder.fcmp(FloatCompare::Less, x, y);
    let not_below = builder.fcmp(FloatCompare::UnorderedGreaterEqual, x, y);
    assert_eq!(builder.not(below), not_below);
    assert_eq!(builder.not(not_below), below);
    assert_eq!(builder.select(yes, x, y), x);
    assert_eq!(builder.select(no, x, y), y);
    assert_eq!(builder.select(below, x, x), x);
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
    builder.mark(&mut numbers);
    let is_marked = |value: Value| numbers[value.0 as usize] != 0;
    assert!(is_marked(step) && is_marked(next) && is_marked(done));
    assert!(!is_marked(unused));
}
