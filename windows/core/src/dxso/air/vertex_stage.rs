//! What every vertex stage does after its outputs are computed.
//!
//! D3D9 has its pixel centres half a pixel off those of Metal, a depth bias
//! that moves the vertex, user clip planes and a clamp for the point size.
//! The position comes out the same in every stage that computes the same clip
//! position, which passes that draw a mesh twice depend on.

use super::{
    super::link::Semantic,
    Argument, Buffer, FloatCompare, FunctionBuilder, Intrinsic, Output, Value,
    linkage::{FIXED, POINT_SIZE, POSITION, fixed_varyings},
    parts::{Lanes, member, member_row},
};
use crate::vs_draw::MAX_CLIP_PLANES;

/// Members of the structs in the fixup and draw buffers.
const FIXUP_X: i32 = 0;
const FIXUP_Y: i32 = 1;
const FIXUP_CLAMP: i32 = 2;
const FIXUP_SCALE: i32 = 3;
const FIXUP_DEPTH_BIAS: i32 = 4;
const DRAW_POINT: i32 = 0;
const DRAW_POINT_SCALE: i32 = 1;
const DRAW_INVERSE_VIEW: i32 = 2;
const DRAW_CLIP: i32 = 3;

/// The buffers every vertex stage reads.
pub struct End {
    /// The rows of the constant file, or of the fixed-function constants.
    pub float: Value,
    fixup: Value,
    draw: Value,
}

/// What the stage computed.
pub struct Results<'a> {
    /// The fixed members in the order of [`super::linkage`], then the extras.
    pub places: &'a mut [Lanes],
    /// The semantics outside the fixed members.
    pub extras: &'a [Semantic],
    /// The position in the space the clip planes are given in.
    pub clip_position: Lanes,
    pub clip_plane_count: u8,
    /// Whether the position already has the pixel centres of Metal.
    ///
    /// Only a vertex in screen space does, whose depth D3D9 does not clip
    /// where no depth test reads it.
    pub is_pretransformed: bool,
}

impl End {
    pub fn declare(builder: &mut FunctionBuilder) -> Self {
        let [float, fixup, draw] = [Buffer::VsFloat, Buffer::PosFixup, Buffer::VsDraw]
            .map(|buffer| builder.argument(Argument::Buffer(buffer)));
        Self { float, fixup, draw }
    }

    /// The point size of the render state, then the smallest and the largest size.
    pub fn point(&self, builder: &mut FunctionBuilder) -> [Value; 3] {
        let point = member(builder, self.draw, DRAW_POINT);
        [0, 1, 2].map(|lane| builder.extract(point, lane))
    }

    /// The constant, linear and quadratic factor of the point size's attenuation.
    pub fn point_scale(&self, builder: &mut FunctionBuilder) -> [Value; 3] {
        let factors = member(builder, self.draw, DRAW_POINT_SCALE);
        [0, 1, 2].map(|lane| builder.extract(factors, lane))
    }

    /// The height of the viewport in the pixels of the application.
    pub fn viewport_height(&self, builder: &mut FunctionBuilder) -> Value {
        // The vertical half pixel is minus one by the height of the target.
        let minus_one = builder.f32(-1.0);
        let offset = member(builder, self.fixup, FIXUP_Y);
        let height = builder.fdiv(minus_one, offset);
        let scale = member(builder, self.fixup, FIXUP_SCALE);
        builder.fdiv(height, scale)
    }

    /// A position of eye space in world space.
    pub fn world_position(&self, builder: &mut FunctionBuilder, eye: &Lanes) -> Lanes {
        let eye = builder.vector(eye);
        [0, 1, 2, 3].map(|row| {
            let row = member_row(builder, self.draw, DRAW_INVERSE_VIEW, row);
            builder.call(Intrinsic::Dot4, &[eye, row])
        })
    }

    /// Return the results after the fixed work.
    pub fn finish(&self, builder: &mut FunctionBuilder, results: Results<'_>) {
        let Results {
            places,
            extras,
            clip_position,
            clip_plane_count,
            is_pretransformed,
        } = results;
        let zero = builder.f32(0.0);
        let mut distances = [zero; MAX_CLIP_PLANES];
        let distances = &mut distances[..usize::from(clip_plane_count)];
        if !distances.is_empty() {
            let position = builder.vector(&clip_position);
            for (plane, distance) in (0..).zip(&mut *distances) {
                let plane = member_row(builder, self.draw, DRAW_CLIP, plane);
                *distance = builder.call(Intrinsic::Dot4, &[position, plane]);
            }
        }

        let [mut x, mut y, z, w] = places[POSITION];
        if !is_pretransformed {
            // Half a pixel to the right and down, where D3D9 has its pixel centres.
            [x, y] = [(x, FIXUP_X), (y, FIXUP_Y)].map(|(value, axis)| {
                let offset = member(builder, self.fixup, axis);
                builder.call(Intrinsic::MulAdd, &[offset, w, value])
            });
        }
        // Table fog adds the depth bias itself.
        let fog_z = builder.fdiv(z, w);
        let bias = member(builder, self.fixup, FIXUP_DEPTH_BIAS);
        let biased = builder.call(Intrinsic::MulAdd, &[bias, w, z]);
        // The bias moves no vertex across the near or the far plane.
        let clamped = builder.call(Intrinsic::Clamp, &[biased, zero, w]);
        let is_behind_near = builder.fcmp(FloatCompare::GreaterEqual, z, zero);
        let is_before_far = builder.fcmp(FloatCompare::LessEqual, z, w);
        let is_inside = builder.and(is_behind_near, is_before_far);
        let mut z = builder.select(is_inside, clamped, biased);
        if is_pretransformed {
            let clamp = member(builder, self.fixup, FIXUP_CLAMP);
            let is_clamped = builder.fcmp(FloatCompare::NotEqual, clamp, zero);
            let clamped = builder.call(Intrinsic::Clamp, &[z, zero, w]);
            z = builder.select(is_clamped, clamped, z);
        }
        places[POSITION] = [x, y, z, w];

        let [_, smallest, largest] = self.point(builder);
        let size = places[POINT_SIZE][0];
        let size = builder.call(Intrinsic::Clamp, &[size, smallest, largest]);
        let scale = member(builder, self.fixup, FIXUP_SCALE);
        let size = builder.fmul(size, scale);

        let position = builder.vector(&places[POSITION]);
        builder.output(Output::Position, position);
        for (member, semantic) in fixed_varyings() {
            let value = builder.vector(&places[member]);
            builder.output(Output::Varying(semantic), value);
        }
        builder.output(Output::FogZ, fog_z);
        builder.output(Output::PointSize, size);
        for (value, &semantic) in places[FIXED..].iter().zip(extras) {
            let value = builder.vector(value);
            builder.output(Output::Varying(semantic), value);
        }
        if !distances.is_empty() {
            let distances = builder.clip_distance_array(distances);
            builder.output(Output::ClipDistances, distances);
        }
        builder.ret();
    }
}
