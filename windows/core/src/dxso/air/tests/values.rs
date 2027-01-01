//! Draws with emitted stages and compares the numbers they compute.
//!
//! Every expected number follows from the definition of the operation. The
//! operands come from buffers, so nothing folds.

use super::{
    super::*,
    image::{CLEAR, Image, VERTEX_BYTES, bytes},
    metal::{self, Bound, Draw, Source, Targets},
    modules::{self, fixed_pixel_arguments, fixed_varyings},
};
use crate::dxso::{DeclUsage, link::Semantic};

/// Colour targets of a stage that returns [`MAX_RESULTS`] numbers.
const COLORS: u8 = 4;
/// Numbers one pixel can return.
pub const MAX_RESULTS: usize = 16;
/// Bytes in front of the first row a shader sees, for a negative row.
const LEAD: usize = 256;

/// The operands of the cases.
struct Operands {
    /// 2.5, -1.5, 0.25 and 8.
    x: Value,
    y: Value,
    z: Value,
    w: Value,
    /// -1.3.
    v: Value,
    /// -20, 6 and -1.
    i: Value,
    j: Value,
    k: Value,
    /// The rows of the float constants; row -1 starts with 77.
    rows: Value,
    /// The position in whole pixels, 0 and 0 where the results are read.
    right: Value,
    down: Value,
    /// The 2D, cube, volume and depth textures.
    textures: [Value; 4],
    sampler: Value,
}

/// A value and what it has to be.
struct Case {
    what: &'static str,
    build: fn(&mut FunctionBuilder, &Operands) -> Value,
    expected: f32,
}

const fn case(
    what: &'static str,
    build: fn(&mut FunctionBuilder, &Operands) -> Value,
    expected: f32,
) -> Case {
    Case {
        what,
        build,
        expected,
    }
}

const ARITHMETIC: &[Case] = &[
    case("x + y", |b, o| b.fadd(o.x, o.y), 1.0),
    case("x - y", |b, o| b.fsub(o.x, o.y), 4.0),
    case("x * y", |b, o| b.fmul(o.x, o.y), -3.75),
    case("x / y", |b, o| b.fdiv(o.x, o.y), -1.666_666_6),
    case("-x", |b, o| b.fneg(o.x), -2.5),
    case(
        "i + j",
        |b, o| {
            let sum = b.add(o.i, o.j);
            int(b, sum)
        },
        -14.0,
    ),
    case(
        "i & j",
        |b, o| {
            let bits = b.and(o.i, o.j);
            int(b, bits)
        },
        4.0,
    ),
    case(
        "i | j",
        |b, o| {
            let bits = b.or(o.i, o.j);
            int(b, bits)
        },
        -18.0,
    ),
    case(
        "i ^ j",
        |b, o| {
            let bits = b.xor(o.i, o.j);
            int(b, bits)
        },
        -22.0,
    ),
    case(
        "i >> 28",
        |b, o| {
            let by = b.i32(28);
            let bits = b.shift_right(o.i, by);
            int(b, bits)
        },
        15.0,
    ),
    case("float(i)", |b, o| int(b, o.i), -20.0),
    case(
        "float(uint(i))",
        |b, o| b.call(Intrinsic::FloatFromUint, &[o.i]),
        4_294_967_276.0,
    ),
    case(
        "int(y)",
        |b, o| {
            let whole = b.call(Intrinsic::IntFromFloat, &[o.y]);
            int(b, whole)
        },
        -1.0,
    ),
    case(
        "the bits of x",
        |b, o| {
            let bits = b.bitcast(o.x);
            int(b, bits)
        },
        1_075_838_976.0,
    ),
    case(
        "the float with the bits 0x3F800000 + (j << 20)",
        |b, o| {
            let [by, one] = [20, 0x3F80_0000].map(|value| b.i32(value));
            let fraction = b.shift_left(o.j, by);
            let bits = b.add(one, fraction);
            b.bitcast(bits)
        },
        1.75,
    ),
    case(
        "rows[k]",
        |b, o| {
            let row = b.sign_extend(o.k);
            first_of_row(b, o, row)
        },
        77.0,
    ),
    case(
        "rows[-1]",
        |b, o| {
            let row = b.i32(-1);
            let row = b.sign_extend(row);
            first_of_row(b, o, row)
        },
        77.0,
    ),
    case(
        "a constant vector keeps its order",
        |b, o| {
            let constant = [1.0, 2.0, 3.0, 4.0].map(|lane| b.f32(lane));
            let constant = b.vector(&constant);
            let row = b.vector(&[o.x, o.y, o.z, o.w]);
            b.call(Intrinsic::Dot4, &[constant, row])
        },
        32.25,
    ),
];

const CONDITIONS: &[Case] = &[
    case("y < x ? z : w", |b, o| choose(b, o, true), 0.25),
    case("x < y ? z : w", |b, o| choose(b, o, false), 8.0),
    case(
        "y < x ? i : j",
        |b, o| {
            let yes = b.fcmp(FloatCompare::Less, o.y, o.x);
            let chosen = b.select(yes, o.i, o.j);
            int(b, chosen)
        },
        -20.0,
    ),
    case(
        "x < y ? i : j",
        |b, o| {
            let no = b.fcmp(FloatCompare::Less, o.x, o.y);
            let chosen = b.select(no, o.i, o.j);
            int(b, chosen)
        },
        6.0,
    ),
    case("i1 and", |b, o| conditions(b, o, FunctionBuilder::and), 8.0),
    case("i1 or", |b, o| conditions(b, o, FunctionBuilder::or), 14.0),
    case("i1 xor", |b, o| conditions(b, o, FunctionBuilder::xor), 6.0),
    case(
        "not",
        |b, o| {
            let [no, yes] = unknown(b, o);
            let values = [b.not(no), b.not(yes)];
            truth(b, &values)
        },
        1.0,
    ),
    case(
        "any of three",
        |b, o| {
            let [no, yes] = unknown(b, o);
            let values = [[no, no, no], [no, no, yes], [yes, no, no]];
            let values = values.map(|parts| {
                let vector = b.vector(&parts);
                b.call(Intrinsic::Any3, &[vector])
            });
            truth(b, &values)
        },
        6.0,
    ),
    case(
        "any of four",
        |b, o| {
            let [no, yes] = unknown(b, o);
            let values = [[no, no, no, no], [no, no, no, yes], [yes, no, no, no]];
            let values = values.map(|parts| {
                let vector = b.vector(&parts);
                b.call(Intrinsic::Any4, &[vector])
            });
            truth(b, &values)
        },
        6.0,
    ),
    case("a taken branch", |b, o| branch(b, o, true), 3.0),
    case("the other branch", |b, o| branch(b, o, false), 5.0),
    case(
        "x -> x * 2.5 + z, four times from 1",
        |b, o| {
            let first = b.f32(1.0);
            let [zero, one, four] = [0, 1, 4].map(|value| b.i32(value));
            let entry = b.current_block();
            let body = b.block(entry);
            let after = b.block(body);
            b.br(body);
            b.start_block(body);
            let value = b.phi(Ty::F32, 2);
            let round = b.phi(Ty::I32, 2);
            let next = b.call(Intrinsic::Fma, &[value, o.x, o.z]);
            let next_round = b.add(round, one);
            b.set_source(value, 0, first, entry);
            b.set_source(value, 1, next, body);
            b.set_source(round, 0, zero, entry);
            b.set_source(round, 1, next_round, body);
            let done = b.icmp(IntCompare::Equal, next_round, four);
            b.br_if(done, after, body);
            b.start_block(after);
            next
        },
        45.406_25,
    ),
];

const CALLS: &[Case] = &[
    case(
        "saturate x",
        |b, o| b.call(Intrinsic::Saturate, &[o.x]),
        1.0,
    ),
    case(
        "saturate y",
        |b, o| b.call(Intrinsic::Saturate, &[o.y]),
        0.0,
    ),
    case(
        "saturate z",
        |b, o| b.call(Intrinsic::Saturate, &[o.z]),
        0.25,
    ),
    case("abs", |b, o| b.call(Intrinsic::Abs, &[o.y]), 1.5),
    case("sqrt", |b, o| b.call(Intrinsic::Sqrt, &[o.w]), 2.828_427),
    case(
        "rsqrt",
        |b, o| b.call(Intrinsic::ReciprocalSqrt, &[o.w]),
        0.353_553_4,
    ),
    case("exp2", |b, o| b.call(Intrinsic::Exp2, &[o.x]), 5.656_854),
    case(
        "exp",
        |b, o| b.call(Intrinsic::PreciseExp, &[o.x]),
        12.182_494,
    ),
    case("fract", |b, o| b.call(Intrinsic::Fract, &[o.v]), 0.7),
    case("log2", |b, o| b.call(Intrinsic::Log2, &[o.w]), 3.0),
    case("round x", |b, o| b.call(Intrinsic::Round, &[o.x]), 3.0),
    case("round y", |b, o| b.call(Intrinsic::Round, &[o.y]), -2.0),
    case(
        "rint of a half",
        |b, o| b.call(Intrinsic::RoundEven, &[o.x]),
        2.0,
    ),
    case(
        "rint of a negative half",
        |b, o| b.call(Intrinsic::RoundEven, &[o.y]),
        -2.0,
    ),
    case("floor x", |b, o| b.call(Intrinsic::Floor, &[o.x]), 2.0),
    case("floor v", |b, o| b.call(Intrinsic::Floor, &[o.v]), -2.0),
    case("sin", |b, o| b.call(Intrinsic::Sin, &[o.x]), 0.598_472_1),
    case("cos", |b, o| b.call(Intrinsic::Cos, &[o.x]), -0.801_143_6),
    case("sign", |b, o| b.call(Intrinsic::Sign, &[o.y]), -1.0),
    case("max", |b, o| b.call(Intrinsic::Max, &[o.x, o.y]), 2.5),
    case("min", |b, o| b.call(Intrinsic::Min, &[o.x, o.y]), -1.5),
    case(
        "pow",
        |b, o| b.call(Intrinsic::Pow, &[o.x, o.y]),
        0.252_982_2,
    ),
    case("fma", |b, o| b.call(Intrinsic::Fma, &[o.x, o.y, o.z]), -3.5),
    case(
        "fmuladd",
        |b, o| b.call(Intrinsic::MulAdd, &[o.x, o.y, o.z]),
        -3.5,
    ),
    case("mix", |b, o| b.call(Intrinsic::Mix, &[o.x, o.y, o.z]), 1.5),
    case(
        "clamp to the upper bound",
        |b, o| b.call(Intrinsic::Clamp, &[o.w, o.y, o.x]),
        2.5,
    ),
    case(
        "clamp to the lower bound",
        |b, o| b.call(Intrinsic::Clamp, &[o.y, o.z, o.x]),
        0.25,
    ),
    case(
        "dot of two",
        |b, o| {
            let vectors = [[o.x, o.y], [o.z, o.w]].map(|parts| b.vector(&parts));
            b.call(Intrinsic::Dot2, &vectors)
        },
        -11.375,
    ),
    case(
        "dot of three",
        |b, o| {
            let vectors = [[o.x, o.y, o.z], [o.w, o.z, o.y]].map(|parts| b.vector(&parts));
            b.call(Intrinsic::Dot3, &vectors)
        },
        19.25,
    ),
    case(
        "dot of four",
        |b, o| {
            let vectors =
                [[o.x, o.y, o.z, o.w], [o.y, o.z, o.w, o.x]].map(|parts| b.vector(&parts));
            b.call(Intrinsic::Dot4, &vectors)
        },
        17.875,
    ),
    case(
        "clamp i to the lower bound",
        |b, o| {
            let [low, high] = [-7, 5].map(|bound| b.i32(bound));
            let clamped = b.call(Intrinsic::ClampInt, &[o.i, low, high]);
            int(b, clamped)
        },
        -7.0,
    ),
    case(
        "clamp j to the upper bound",
        |b, o| {
            let [low, high] = [-7, 5].map(|bound| b.i32(bound));
            let clamped = b.call(Intrinsic::ClampInt, &[o.j, low, high]);
            int(b, clamped)
        },
        5.0,
    ),
    case(
        "dfdx",
        |b, o| {
            let plane = plane(b, o);
            b.call(Intrinsic::Dfdx, &[plane])
        },
        3.0,
    ),
    case(
        "dfdy",
        |b, o| {
            let plane = plane(b, o);
            b.call(Intrinsic::Dfdy, &[plane])
        },
        5.0,
    ),
];

/// Reads of the colour textures, whose texels name their position and level.
///
/// The coordinates name texel (5, 2) of level 0 and move two texels per
/// pixel, so the derivatives give level 1.
const TEXTURES: &[Case] = &[
    case("2D", |b, o| flat(b, o, &Lod::Implicit), 1712.0),
    case(
        "2D bias",
        |b, o| with(b, 1.0, |b, bias| flat(b, o, &Lod::Bias(bias))),
        2701.0,
    ),
    case(
        "2D level",
        |b, o| with(b, 0.0, |b, level| flat(b, o, &Lod::Level(level))),
        725.0,
    ),
    case(
        "2D gradient",
        |b, o| {
            let slopes = [[0.5, 0.0], [0.0, 0.25]].map(|slope| constants(b, &slope));
            flat(b, o, &Lod::Gradient(slopes[0], slopes[1]))
        },
        2701.0,
    ),
    case("cube", |b, o| cube(b, o, &Lod::Implicit), 1401.0),
    case(
        "cube bias",
        |b, o| with(b, 1.0, |b, bias| cube(b, o, &Lod::Bias(bias))),
        2400.0,
    ),
    case(
        "cube level",
        |b, o| with(b, 0.0, |b, level| cube(b, o, &Lod::Level(level))),
        412.0,
    ),
    case(
        "cube gradient",
        |b, o| {
            let slopes = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]].map(|slope| constants(b, &slope));
            cube(b, o, &Lod::Gradient(slopes[0], slopes[1]))
        },
        2400.0,
    ),
    case("volume", |b, o| volume(b, o, &Lod::Implicit), 1012.0),
    case(
        "volume bias",
        |b, o| with(b, 1.0, |b, bias| volume(b, o, &Lod::Bias(bias))),
        2001.0,
    ),
    case(
        "volume level",
        |b, o| with(b, 0.0, |b, level| volume(b, o, &Lod::Level(level))),
        125.0,
    ),
    case(
        "volume gradient",
        |b, o| {
            let slopes = [[0.5, 0.0, 0.0], [0.0, 0.25, 0.0]].map(|slope| constants(b, &slope));
            volume(b, o, &Lod::Gradient(slopes[0], slopes[1]))
        },
        2001.0,
    ),
    case(
        "gather the first component",
        |b, o| gather(b, o, 0, 0),
        5665.0,
    ),
    case(
        "gather the second component",
        |b, o| gather(b, o, 0, 1),
        2233.0,
    ),
    case("gather depth", |b, o| gather(b, o, 3, 0), 183.820_31),
    case(
        "sizes",
        |b, o| {
            let [width, height] = b.texture_size(o.textures[0]);
            let [depth_width, depth_height] = b.texture_size(o.textures[3]);
            let sizes = [width, height, depth_width, depth_height].map(|size| int(b, size));
            digits(b, &sizes)
        },
        4848.0,
    ),
];

const DEPTHS: &[Case] = &[
    case("depth", |b, o| depth(b, o, None, &Lod::Implicit), 0.328_125),
    case(
        "depth bias",
        |b, o| with(b, 1.0, |b, bias| depth(b, o, None, &Lod::Bias(bias))),
        0.507_812_5,
    ),
    case(
        "depth level",
        |b, o| with(b, 0.0, |b, level| depth(b, o, None, &Lod::Level(level))),
        0.164_062_5,
    ),
    case(
        "depth gradient",
        |b, o| {
            let slopes = [[0.5, 0.0], [0.0, 0.25]].map(|slope| constants(b, &slope));
            depth(b, o, None, &Lod::Gradient(slopes[0], slopes[1]))
        },
        0.507_812_5,
    ),
    case(
        "0.25 < depth",
        |b, o| depth(b, o, Some(0.25), &Lod::Implicit),
        1.0,
    ),
    case(
        "0.4 < depth",
        |b, o| depth(b, o, Some(0.4), &Lod::Implicit),
        0.0,
    ),
    case(
        "0.4 < depth bias",
        |b, o| with(b, 1.0, |b, bias| depth(b, o, Some(0.4), &Lod::Bias(bias))),
        1.0,
    ),
    case(
        "0.25 < depth level",
        |b, o| {
            with(b, 0.0, |b, level| {
                depth(b, o, Some(0.25), &Lod::Level(level))
            })
        },
        0.0,
    ),
    case(
        "0.4 < depth gradient",
        |b, o| {
            let slopes = [[0.5, 0.0], [0.0, 0.25]].map(|slope| constants(b, &slope));
            depth(b, o, Some(0.4), &Lod::Gradient(slopes[0], slopes[1]))
        },
        1.0,
    ),
];

fn int(b: &mut FunctionBuilder, value: Value) -> Value {
    b.call(Intrinsic::FloatFromInt, &[value])
}

fn first_of_row(b: &mut FunctionBuilder, o: &Operands, row: Value) -> Value {
    let address = b.element(o.rows, &[row]);
    let row = b.load(address);
    b.extract(row, 0)
}

fn choose(b: &mut FunctionBuilder, o: &Operands, first: bool) -> Value {
    let (low, high) = if first { (o.y, o.x) } else { (o.x, o.y) };
    let condition = b.fcmp(FloatCompare::Less, low, high);
    b.select(condition, o.z, o.w)
}

fn branch(b: &mut FunctionBuilder, o: &Operands, first: bool) -> Value {
    let (low, high) = if first { (o.y, o.x) } else { (o.x, o.y) };
    let condition = b.fcmp(FloatCompare::Less, low, high);
    let [three, five] = [3.0, 5.0].map(|value| b.f32(value));
    let entry = b.current_block();
    let [then, otherwise, after] = [(); 3].map(|()| b.block(entry));
    b.br_if(condition, then, otherwise);
    b.start_block(then);
    b.br(after);
    b.start_block(otherwise);
    b.br(after);
    b.start_block(after);
    let value = b.phi(Ty::F32, 2);
    b.set_source(value, 0, three, then);
    b.set_source(value, 1, five, otherwise);
    value
}

/// An `i1` that is false and one that is true, neither known when the shader compiles.
fn unknown(b: &mut FunctionBuilder, o: &Operands) -> [Value; 2] {
    [
        b.icmp(IntCompare::Equal, o.i, o.j),
        b.icmp(IntCompare::NotEqual, o.i, o.j),
    ]
}

/// The truth table of an operation on two `i1`s: bit `2 * a + b` is its result.
fn conditions(
    b: &mut FunctionBuilder,
    o: &Operands,
    apply: fn(&mut FunctionBuilder, Value, Value) -> Value,
) -> Value {
    let [no, yes] = unknown(b, o);
    let values =
        [(no, no), (no, yes), (yes, no), (yes, yes)].map(|(first, second)| apply(b, first, second));
    truth(b, &values)
}

/// The number whose bit `n` is condition `n`.
fn truth(b: &mut FunctionBuilder, conditions: &[Value]) -> Value {
    let zero = b.f32(0.0);
    let mut weight = 1.0;
    let mut sum = zero;
    for &condition in conditions {
        let bit = b.f32(weight);
        let bit = b.select(condition, bit, zero);
        sum = b.fadd(sum, bit);
        weight *= 2.0;
    }
    sum
}

/// The number whose decimal digit `n` is value `n`.
fn digits(b: &mut FunctionBuilder, values: &[Value]) -> Value {
    let mut weight = 1.0;
    let mut sum = b.f32(0.0);
    for &value in values {
        let factor = b.f32(weight);
        let digit = b.fmul(value, factor);
        sum = b.fadd(sum, digit);
        weight *= 10.0;
    }
    sum
}

/// `3 * right + 5 * down`.
fn plane(b: &mut FunctionBuilder, o: &Operands) -> Value {
    let [three, five] = [3.0, 5.0].map(|value| b.f32(value));
    let right = b.fmul(o.right, three);
    let down = b.fmul(o.down, five);
    b.fadd(right, down)
}

fn with(
    b: &mut FunctionBuilder,
    value: f32,
    sample: impl Fn(&mut FunctionBuilder, Value) -> Value,
) -> Value {
    let value = b.f32(value);
    sample(b, value)
}

fn constants(b: &mut FunctionBuilder, values: &[f32]) -> Value {
    let values: Vec<_> = values.iter().map(|&value| b.f32(value)).collect();
    b.vector(&values)
}

/// `start` at the pixel that is read, plus `slope` per pixel.
fn moving(b: &mut FunctionBuilder, along: Value, start: f32, slope: f32) -> Value {
    let [start, slope] = [start, slope].map(|value| b.f32(value));
    let step = b.fmul(along, slope);
    b.fadd(start, step)
}

/// The four lanes of a texel as digits.
fn texel(b: &mut FunctionBuilder, texel: Value) -> Value {
    let lanes = [0, 1, 2, 3].map(|lane| b.extract(texel, lane));
    digits(b, &lanes)
}

fn flat_coordinate(b: &mut FunctionBuilder, o: &Operands) -> [Value; 2] {
    [
        moving(b, o.right, 5.5 / 8.0, 0.25),
        moving(b, o.down, 2.5 / 4.0, 0.5),
    ]
}

fn flat(b: &mut FunctionBuilder, o: &Operands, lod: &Lod) -> Value {
    let coordinate = flat_coordinate(b, o);
    let coordinate = b.vector(&coordinate);
    let result = b.sample(o.textures[0], o.sampler, coordinate, lod);
    texel(b, result)
}

/// Face 4 looks along `z`; the coordinate stays on it and names texel (2, 1).
fn cube(b: &mut FunctionBuilder, o: &Operands, lod: &Lod) -> Value {
    let one = b.f32(1.0);
    let coordinate = [
        moving(b, o.right, 0.4, -1.0),
        moving(b, o.down, 0.3, -1.0),
        one,
    ];
    let coordinate = b.vector(&coordinate);
    let result = b.sample(o.textures[1], o.sampler, coordinate, lod);
    texel(b, result)
}

fn volume(b: &mut FunctionBuilder, o: &Operands, lod: &Lod) -> Value {
    let [u, v] = flat_coordinate(b, o);
    let slice = b.f32(0.75);
    let coordinate = b.vector(&[u, v, slice]);
    let result = b.sample(o.textures[2], o.sampler, coordinate, lod);
    texel(b, result)
}

fn depth(b: &mut FunctionBuilder, o: &Operands, reference: Option<f32>, lod: &Lod) -> Value {
    let coordinate = flat_coordinate(b, o);
    let coordinate = b.vector(&coordinate);
    let reference = reference.map(|value| b.f32(value));
    b.sample_depth(o.textures[3], o.sampler, coordinate, reference, lod)
}

/// Gather the texels (5, 3), (6, 3), (6, 2) and (5, 2), in that order.
fn gather(b: &mut FunctionBuilder, o: &Operands, texture: usize, component: u8) -> Value {
    let coordinate = constants(b, &[5.9 / 8.0, 2.9 / 4.0]);
    let result = b.gather(o.textures[texture], o.sampler, coordinate, component);
    texel(b, result)
}

/// The buffers [`Operands`] come from.
fn operand_buffers() -> Vec<Bound> {
    let mut floats = vec![0.0; LEAD / 4];
    floats[LEAD / 4 - 4] = 77.0;
    floats.extend([2.5, -1.5, 0.25, 8.0, -1.3, 0.0, 0.0, 0.0]);
    let ints = [-20_i32, 6, -1, 0].iter().flat_map(|int| int.to_le_bytes());
    vec![
        Bound {
            slot: 15,
            bytes: bytes(&floats),
            offset: LEAD,
        },
        Bound {
            slot: 11,
            bytes: ints.collect(),
            offset: 0,
        },
    ]
}

fn operands(b: &mut FunctionBuilder) -> Operands {
    let position = b.argument(Argument::Position);
    let rows = b.argument(Argument::Buffer(Buffer::PsFloat));
    let ints = b.argument(Argument::Buffer(Buffer::PsInt));
    let kinds = [
        TextureKind::Color2d,
        TextureKind::Cube,
        TextureKind::Volume,
        TextureKind::Depth2d,
    ];
    let mut slot = 0;
    let textures = kinds.map(|kind| {
        slot += 1;
        b.argument(Argument::Texture(kind, slot - 1))
    });
    let sampler = b.argument(Argument::Sampler(0));
    let first = b.load(rows);
    let row = b.i64(1);
    let second = b.element(rows, &[row]);
    let second = b.load(second);
    let ints = b.load(ints);
    let half = b.f32(0.5);
    let [right, down] = [0, 1].map(|lane| {
        let center = b.extract(position, lane);
        b.fsub(center, half)
    });
    Operands {
        x: b.extract(first, 0),
        y: b.extract(first, 1),
        z: b.extract(first, 2),
        w: b.extract(first, 3),
        v: b.extract(second, 0),
        i: b.extract(ints, 0),
        j: b.extract(ints, 1),
        k: b.extract(ints, 2),
        rows,
        right,
        down,
        textures,
        sampler,
    }
}

/// Return up to [`MAX_RESULTS`] numbers from a pixel stage and end it.
pub fn return_values(b: &mut FunctionBuilder, values: &[Value]) {
    let zero = b.f32(0.0);
    for slot in 0..COLORS {
        let first = usize::from(slot) * 4;
        let lanes = [0, 1, 2, 3].map(|lane| values.get(first + lane).copied().unwrap_or(zero));
        let color = b.vector(&lanes);
        b.output(Output::Color(slot), color);
    }
    b.ret();
}

/// Three vertices around the whole target, as attribute 0.
fn triangle() -> Vec<f32> {
    let mut vertices = vec![0.0; 3 * VERTEX_BYTES / 4];
    for (vertex, [x, y]) in
        vertices
            .chunks_mut(VERTEX_BYTES / 4)
            .zip([[-1.0, -1.0], [-1.0, 3.0], [3.0, -1.0]])
    {
        vertex[..4].copy_from_slice(&[x, y, 0.0, 1.0]);
    }
    vertices
}

/// Draw both stages and return the numbers of every pixel.
fn draw(vertex: &[u8], pixel: &[u8], attributes: u32, call: &Draw) -> Vec<[f32; MAX_RESULTS]> {
    let targets = Targets {
        attributes,
        colors: COLORS.into(),
    };
    let targets = metal::draw(&Source::Air(vertex), &Source::Air(pixel), &targets, call);
    let pixels = (0..call.size * call.size).map(|at| {
        let mut results = [0.0; MAX_RESULTS];
        for (lanes, target) in results.chunks_mut(4).zip(&targets) {
            lanes.copy_from_slice(&target[at]);
        }
        results
    });
    pixels.collect()
}

/// The numbers a pixel stage that ends with [`return_values`] gives each pixel, row by row.
pub fn shade(pixel: &[u8], size: usize, buffers: Vec<Bound>) -> Vec<[f32; MAX_RESULTS]> {
    let vertices = Bound {
        slot: 0,
        bytes: bytes(&triangle()),
        offset: 0,
    };
    let call = Draw {
        size,
        vertex: vec![vertices],
        pixel: buffers,
        textures: Image::ALL.to_vec(),
        points: false,
        tile: None,
    };
    draw(&modules::vertex(&mut Emitter::new()), pixel, 1, &call)
}

/// Compute `cases` in as few draws as they fit in and compare the first pixel.
fn check(cases: &[Case]) {
    let mut emitter = Emitter::new();
    for cases in cases.chunks(MAX_RESULTS) {
        let b = emitter.begin(Stage::Pixel);
        let o = operands(b);
        let values: Vec<_> = cases.iter().map(|case| (case.build)(b, &o)).collect();
        return_values(b, &values);
        let pixel = emitter.finish().expect("pixel module").bytes().to_vec();
        let pixels = shade(&pixel, 2, operand_buffers());
        for (case, result) in cases.iter().zip(pixels[0]) {
            let Case { what, expected, .. } = case;
            assert!(
                is_close(result, *expected),
                "{what}: {result}, not {expected}"
            );
        }
    }
}

/// Whether two numbers agree to about four digits, the precision of fast math.
fn is_close(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits()
        || a.is_finite() && b.is_finite() && (a - b).abs() <= b.abs().max(1e-3) * 1e-4
}

#[test]
fn arithmetic_computes_its_definition() {
    check(ARITHMETIC);
}

#[test]
fn conditions_choose_and_branch() {
    check(CONDITIONS);
}

#[test]
fn intrinsics_compute_their_definition() {
    check(CALLS);
}

#[test]
fn textures_are_read_at_the_level_asked_for() {
    check(TEXTURES);
    check(DEPTHS);
}

/// Bits of the outcomes a comparison holds for.
const LESS: u8 = 1;
const EQUAL: u8 = 2;
const GREATER: u8 = 4;

#[test]
fn comparisons_hold_for_their_outcomes() {
    let compares = [
        (FloatCompare::Equal, EQUAL),
        (FloatCompare::Greater, GREATER),
        (FloatCompare::GreaterEqual, GREATER | EQUAL),
        (FloatCompare::Less, LESS),
        (FloatCompare::LessEqual, LESS | EQUAL),
        (FloatCompare::UnorderedGreater, GREATER),
        (FloatCompare::UnorderedGreaterEqual, GREATER | EQUAL),
        (FloatCompare::UnorderedLess, LESS),
        (FloatCompare::UnorderedLessEqual, LESS | EQUAL),
        (FloatCompare::NotEqual, LESS | GREATER),
    ];
    let mut emitter = Emitter::new();
    let b = emitter.begin(Stage::Pixel);
    let o = operands(b);
    let pairs = [(o.y, o.x), (o.x, o.x), (o.x, o.y)];
    let mut values: Vec<_> = compares
        .iter()
        .map(|&(compare, _)| {
            let results = pairs.map(|(first, second)| b.fcmp(compare, first, second));
            truth(b, &results)
        })
        .collect();
    for compare in [IntCompare::Equal, IntCompare::NotEqual, IntCompare::Below] {
        let results = [(o.i, o.j), (o.j, o.i), (o.i, o.i)]
            .map(|(first, second)| b.icmp(compare, first, second));
        values.push(truth(b, &results));
    }
    return_values(b, &values);
    let pixel = emitter.finish().expect("pixel module").bytes().to_vec();
    let pixels = shade(&pixel, 1, operand_buffers());
    let expected = compares.map(|(_, outcomes)| f32::from(outcomes));
    assert_eq!(pixels[0][..10], expected);
    // The first number is negative, which without a sign is above the second.
    assert_eq!(pixels[0][10..13], [4.0, 3.0, 2.0]);
}

#[test]
fn a_discarded_fragment_leaves_the_target_alone() {
    let mut emitter = Emitter::new();
    let b = emitter.begin(Stage::Pixel);
    let o = operands(b);
    let one = b.f32(1.0);
    let left = b.fcmp(FloatCompare::Less, o.right, one);
    let entry = b.current_block();
    let kill = b.block(entry);
    let end = b.block(entry);
    b.br_if(left, kill, end);
    b.start_block(kill);
    b.discard();
    b.br(end);
    b.start_block(end);
    return_values(b, &[o.x]);
    let pixel = emitter.finish().expect("pixel module").bytes().to_vec();
    let pixels = shade(&pixel, 2, operand_buffers());
    let first: Vec<_> = pixels.iter().map(|results| results[0]).collect();
    assert_eq!(first, [CLEAR, 2.5, CLEAR, 2.5]);
}

/// A buffer whose `float` number `n` is `slot * 100 + n`.
fn numbered(slot: u8, len: u8) -> Bound {
    let floats: Vec<_> = (0..len)
        .map(|at| f32::from(slot).mul_add(100.0, f32::from(at)))
        .collect();
    Bound {
        slot: slot.into(),
        bytes: bytes(&floats),
        offset: 0,
    }
}

/// A buffer of one `int4` row and one of a word.
fn whole_numbers(row_slot: usize, word_slot: usize) -> [Bound; 2] {
    let row = [31_i32, 32, 33, 34].map(i32::to_le_bytes);
    [
        Bound {
            slot: row_slot,
            bytes: row.concat(),
            offset: 0,
        },
        Bound {
            slot: word_slot,
            bytes: 41_u32.to_le_bytes().to_vec(),
            offset: 0,
        },
    ]
}

/// The last lane of the vector at `address`.
fn last_lane(b: &mut FunctionBuilder, address: Value, lane: u8) -> Value {
    let vector = b.load(address);
    b.extract(vector, lane)
}

#[test]
fn the_buffers_of_a_pixel_stage_are_at_their_slots() {
    let mut emitter = Emitter::new();
    let b = emitter.begin(Stage::Pixel);
    let row = b.i64(1);
    let mut values = Vec::new();
    for buffer in [
        Buffer::PsFloat,
        Buffer::Fog,
        Buffer::BumpEnv,
        Buffer::LodBias,
    ] {
        let rows = b.argument(Argument::Buffer(buffer));
        let address = b.element(rows, &[row]);
        values.push(last_lane(b, address, 2));
    }
    let texels = b.argument(Argument::Buffer(Buffer::Subtexel));
    let address = b.element(texels, &[row]);
    values.push(last_lane(b, address, 1));
    let reference = b.argument(Argument::Buffer(Buffer::AlphaRef));
    values.push(b.load(reference));
    let draw = b.argument(Argument::Buffer(Buffer::PsDraw));
    let [zero, member] = [b.i64(0), b.i32(0)];
    let address = b.element(draw, &[zero, member]);
    values.push(last_lane(b, address, 1));
    let ints = b.argument(Argument::Buffer(Buffer::PsInt));
    let lane = last_lane(b, ints, 3);
    values.push(int(b, lane));
    let bits = b.argument(Argument::Buffer(Buffer::PsBool));
    let bits = b.load(bits);
    values.push(int(b, bits));
    return_values(b, &values);
    let pixel = emitter.finish().expect("pixel module").bytes().to_vec();

    let mut buffers: Vec<_> = [15, 14, 13, 12, 9, 8, 7]
        .map(|slot| numbered(slot, 8))
        .into();
    buffers.extend(whole_numbers(11, 10));
    let pixels = shade(&pixel, 1, buffers);
    assert_eq!(
        pixels[0][..9],
        [
            1506.0, 1306.0, 1206.0, 906.0, 703.0, 1400.0, 801.0, 34.0, 41.0
        ]
    );
}

/// A pixel stage that returns four of the fixed varyings.
fn read_varyings(emitter: &mut Emitter, first: usize) -> Vec<u8> {
    let b = emitter.begin(Stage::Pixel);
    b.argument(Argument::Position);
    let varyings: Vec<_> = fixed_varyings()
        .map(|semantic| b.argument(Argument::Varying(semantic)))
        .collect();
    b.argument(Argument::FogZ);
    for (slot, &varying) in (0..COLORS).zip(&varyings[first..]) {
        b.output(Output::Color(slot), varying);
    }
    b.ret();
    emitter.finish().expect("pixel module").bytes().to_vec()
}

/// Draw one pixel with a vertex stage and read its varyings from `first` on.
fn shade_vertex(vertex: &[u8], first: usize) -> [f32; MAX_RESULTS] {
    let pixel = read_varyings(&mut Emitter::new(), first);
    let mut vertices = triangle();
    for (at, value) in vertices.iter_mut().enumerate() {
        let at = u8::try_from(at % (VERTEX_BYTES / 4)).expect("a lane");
        if at >= 4 {
            *value = at.into();
        }
    }
    let mut buffers = vec![Bound {
        slot: 0,
        bytes: bytes(&vertices),
        offset: 0,
    }];
    buffers.extend([(30, 8), (28, 5), (27, 48), (25, 4)].map(|(slot, len)| numbered(slot, len)));
    buffers.extend(whole_numbers(29, 26));
    buffers.push(Bound {
        slot: 24,
        bytes: 42_u32.to_le_bytes().to_vec(),
        offset: 0,
    });
    let call = Draw {
        size: 1,
        vertex: buffers,
        pixel: Vec::new(),
        textures: Image::ALL.to_vec(),
        points: false,
        tile: None,
    };
    let pixels = draw(vertex, &pixel, 0xFFFF, &call);
    pixels[0]
}

#[test]
fn a_vertex_stage_reads_its_attributes_and_buffers() {
    let mut emitter = Emitter::new();
    let b = emitter.begin(Stage::Vertex);
    let attributes: Vec<_> = (0..16)
        .map(|location| b.argument(Argument::Attribute(location)))
        .collect();
    let [rows, fixup, draw, ints, bits, lods, count] = [
        Buffer::VsFloat,
        Buffer::PosFixup,
        Buffer::VsDraw,
        Buffer::VsInt,
        Buffer::VsBool,
        Buffer::VsLod,
        Buffer::VsRows,
    ]
    .map(|buffer| b.argument(Argument::Buffer(buffer)));
    let [zero, one, two] = [0, 1, 2].map(|row| b.i64(row));
    let members = [0, 1, 2, 3, 4].map(|member| b.i32(member));
    let mut values = Vec::new();
    let address = b.element(rows, &[one]);
    values.push(last_lane(b, address, 1));
    let address = b.element(fixup, &[zero, members[4]]);
    values.push(b.load(address));
    for indices in [
        &[zero, members[0]][..],
        &[zero, members[1]],
        &[zero, members[2], two],
        &[zero, members[3], one],
    ] {
        let address = b.element(draw, indices);
        values.push(last_lane(b, address, 3));
    }
    let lane = last_lane(b, ints, 2);
    values.push(int(b, lane));
    let bits = b.load(bits);
    values.push(int(b, bits));
    let address = b.element(lods, &[one]);
    values.push(last_lane(b, address, 0));
    values.push(b.extract(attributes[3], 1));
    values.push(b.extract(attributes[15], 3));
    let count = b.load(count);
    values.push(int(b, count));

    b.output(Output::Position, attributes[0]);
    for (at, semantic) in fixed_varyings().enumerate() {
        let lanes = values.get(at * 4..at * 4 + 4);
        let value = lanes.map_or(attributes[1], |lanes| b.vector(lanes));
        b.output(Output::Varying(semantic), value);
    }
    b.output(Output::FogZ, values[11]);
    b.ret();
    let vertex = emitter.finish().expect("vertex module").bytes().to_vec();
    let results = shade_vertex(&vertex, 0);
    let expected = [
        3005.0, 2804.0, 2703.0, 2707.0, 2719.0, 2731.0, 33.0, 41.0, 2502.0, 13.0, 63.0, 42.0, 4.0,
        5.0, 6.0, 7.0,
    ];
    let are_close = results.iter().zip(expected).all(|(&a, b)| is_close(a, b));
    assert!(are_close, "{results:?}");
}

#[test]
fn every_varying_reaches_the_argument_of_its_name() {
    let mut emitter = Emitter::new();
    let b = emitter.begin(Stage::Vertex);
    let position = b.argument(Argument::Attribute(0));
    b.output(Output::Position, position);
    let mut number = 0.0;
    for semantic in fixed_varyings() {
        let lanes = [0.0, 0.25, 0.5, 0.75].map(|lane| b.f32(number + lane));
        let value = b.vector(&lanes);
        b.output(Output::Varying(semantic), value);
        number += 1.0;
    }
    let depth = b.f32(0.0);
    b.output(Output::FogZ, depth);
    b.ret();
    let vertex = emitter.finish().expect("vertex module").bytes().to_vec();
    let mut number = 0.0;
    for first in (0..20).step_by(4) {
        let results = shade_vertex(&vertex, first);
        for result in results {
            assert!(is_close(result, number), "{result}, not {number}");
            number += 0.25;
        }
    }
}

#[test]
fn a_flat_varying_comes_from_the_first_vertex() {
    let weight = Semantic::new(DeclUsage::BlendWeight, 15);
    let normal = Semantic::new(DeclUsage::Normal, 0);
    let mut emitter = Emitter::new();
    let b = emitter.begin(Stage::Vertex);
    let position = b.argument(Argument::Attribute(0));
    modules::fixed_vertex_outputs(b, position);
    for semantic in [weight, normal] {
        b.output(Output::Varying(semantic), position);
    }
    b.ret();
    let vertex = emitter.finish().expect("vertex module").bytes().to_vec();

    let b = emitter.begin(Stage::Pixel);
    let color = fixed_pixel_arguments(b);
    let weight = b.argument(Argument::FlatVarying(weight));
    let normal = b.argument(Argument::Varying(normal));
    for (slot, value) in (0..COLORS).zip([color, weight, normal, color]) {
        b.output(Output::Color(slot), value);
    }
    b.ret();
    let pixel = emitter.finish().expect("pixel module").bytes().to_vec();
    let vertices = Bound {
        slot: 0,
        bytes: bytes(&triangle()),
        offset: 0,
    };
    let call = Draw {
        size: 1,
        vertex: vec![vertices],
        pixel: Vec::new(),
        textures: Image::ALL.to_vec(),
        points: false,
        tile: None,
    };
    let pixels = draw(&vertex, &pixel, 1, &call);
    // The only pixel is at the centre of the target.
    assert_eq!(pixels[0][4..8], [-1.0, -1.0, 0.0, 1.0]);
    assert_eq!(pixels[0][8..12], [0.0, 0.0, 0.0, 1.0]);
}
