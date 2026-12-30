//! What depends on how far the vertex is from the eye: its fog and the size of a point.

use mtld3d_types::{D3DFOG_EXP, D3DFOG_EXP2, D3DFOG_LINEAR, D3DFOG_NONE};

use super::{
    super::{
        super::ff::{FfVsFlags, SUPPLIED_FOG},
        AirError, FloatCompare, Intrinsic, Value,
        parts::Lanes,
    },
    vector::{length, split, xyz},
    vertex::Vertex,
};

/// The row with the start, the end and the density of the fog.
const FOG_ROW: u16 = 8;

/// [`SUPPLIED_FOG`] beside the `D3DFOG_*` modes, in their type.
const SUPPLIED: u32 = SUPPLIED_FOG as u32;

/// Turns an exponent of e into one of two, with the sign of the fog equations.
const BASE: f32 = -std::f32::consts::LOG2_E;

impl Vertex<'_> {
    /// The fog varying: the factor, or ones without fog.
    pub fn fog(&mut self, eye: &Lanes) -> Result<Lanes, AirError> {
        let zero = self.builder.f32(0.0);
        let mode = u32::from(self.key.fog_mode);
        let factor = match (mode, self.attributes.colors[1]) {
            (D3DFOG_EXP | D3DFOG_EXP2 | D3DFOG_LINEAR, _) => self.fog_factor(mode, eye),
            (SUPPLIED, Some(specular)) => self.builder.extract(specular, 3),
            (D3DFOG_NONE | SUPPLIED, _) => return Ok([self.builder.f32(1.0); 4]),
            _ => return Err(AirError::Unsupported("an unknown fog mode")),
        };
        Ok([factor, zero, zero, zero])
    }

    fn fog_factor(&mut self, mode: u32, eye: &Lanes) -> Value {
        let distance = if self.key.flags.contains(FfVsFlags::RANGE_FOG) {
            length(self.builder, &xyz(*eye))
        } else {
            self.builder.call(Intrinsic::Abs, &[eye[2]])
        };
        let row = self.row(FOG_ROW);
        let [start, end, density, _] = split(self.builder, row);
        let builder = &mut *self.builder;
        let [zero, base] = [0.0, BASE].map(|value| builder.f32(value));
        if mode == D3DFOG_LINEAR {
            let range = builder.fsub(end, start);
            let left = builder.fsub(end, distance);
            let factor = builder.fdiv(left, range);
            let factor = builder.call(Intrinsic::Saturate, &[factor]);
            // Fog without a range covers every vertex.
            let is_flat = builder.fcmp(FloatCompare::Equal, range, zero);
            return builder.select(is_flat, zero, factor);
        }
        let mut exponent = builder.fmul(density, distance);
        if mode == D3DFOG_EXP2 {
            exponent = builder.fmul(exponent, exponent);
        }
        let exponent = builder.fmul(base, exponent);
        let factor = builder.call(Intrinsic::Exp2, &[exponent]);
        builder.call(Intrinsic::Saturate, &[factor])
    }

    /// The size of a point before its limits, smaller with distance where the key scales it.
    pub fn point_size(&mut self, eye: &Lanes) -> Value {
        let [mut size, _, _] = self.end.point(self.builder);
        if let Some(own) = self.attributes.point_size {
            size = self.builder.extract(own, 0);
        }
        if !self.key.point_scale() {
            return size;
        }
        let height = self.end.viewport_height(self.builder);
        let [constant, linear, quadratic] = self.end.point_scale(self.builder);
        let distance = length(self.builder, &xyz(*eye));
        let builder = &mut *self.builder;
        let sum = builder.call(Intrinsic::MulAdd, &[quadratic, distance, linear]);
        let sum = builder.call(Intrinsic::MulAdd, &[sum, distance, constant]);
        let zero = builder.f32(0.0);
        let sum = builder.call(Intrinsic::Max, &[sum, zero]);
        let scale = builder.call(Intrinsic::ReciprocalSqrt, &[sum]);
        let scale = builder.fmul(height, scale);
        builder.fmul(size, scale)
    }
}
