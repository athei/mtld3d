//! Arithmetic of points, directions and colours of three lanes.

use super::super::{FloatCompare, FunctionBuilder, Intrinsic, Value, parts::Lanes};

/// Three lanes of a register.
pub type Vector = [Value; 3];

/// The first three lanes of a register.
pub const fn xyz([x, y, z, _]: Lanes) -> Vector {
    [x, y, z]
}

/// The lanes of a `float4`.
pub fn split(builder: &mut FunctionBuilder, vector: Value) -> Lanes {
    [0, 1, 2, 3].map(|lane| builder.extract(vector, lane))
}

pub fn dot(builder: &mut FunctionBuilder, a: &Vector, b: &Vector) -> Value {
    let vectors = [a, b].map(|vector| builder.vector(vector));
    builder.call(Intrinsic::Dot3, &vectors)
}

pub fn negate(builder: &mut FunctionBuilder, vector: Vector) -> Vector {
    vector.map(|lane| builder.fneg(lane))
}

/// The length of a vector.
pub fn length(builder: &mut FunctionBuilder, vector: &Vector) -> Value {
    let square = dot(builder, vector, vector);
    builder.call(Intrinsic::Sqrt, &[square])
}

/// A vector by its length; zero for a vector without one.
pub fn normalize(builder: &mut FunctionBuilder, vector: Vector) -> Vector {
    let square = dot(builder, &vector, &vector);
    let zero = builder.f32(0.0);
    let is_zero = builder.fcmp(FloatCompare::Equal, square, zero);
    let scale = builder.call(Intrinsic::ReciprocalSqrt, &[square]);
    let scale = builder.select(is_zero, zero, scale);
    vector.map(|lane| builder.fmul(lane, scale))
}

/// Add `factor * vector` to the lanes of `sum`.
pub fn accumulate(
    builder: &mut FunctionBuilder,
    sum: &mut [Value],
    factor: Value,
    vector: &[Value],
) {
    for (sum, &lane) in sum.iter_mut().zip(vector) {
        *sum = builder.call(Intrinsic::MulAdd, &[factor, lane, *sum]);
    }
}
