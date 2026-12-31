//! Position and normal of the vertex.
//!
//! The clip position takes the operations of the MSL stage in their order,
//! with the matrix into eye space and the projection apart: passes that draw a
//! mesh with either stage meet at the same depth.

use super::{
    super::{
        super::ff::{FF_VS_PALETTE_BASE_ROW, MAX_VERTEX_BLEND_MATRIX_INDEX},
        FloatCompare, Intrinsic, Value,
        parts::Lanes,
    },
    vector::{Vector, accumulate, dot, normalize, split, xyz},
    vertex::Vertex,
};

/// Rows of the matrix into eye space, then of the projection.
const EYE_ROWS: u16 = 0;
const PROJECTION_ROWS: u16 = 4;
/// The size and the origin of the viewport, for a vertex in screen space.
const VIEWPORT_ROW: u16 = 0;

/// The smallest reciprocal of `w` a vertex in screen space counts with.
const SMALLEST_RHW: f32 = 1e-30;

/// The pairs of columns whose 2x2 determinants the inverse is made of.
const PAIRS: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];

impl Vertex<'_> {
    /// The clip position of a vertex in screen space, on the pixel centres of Metal.
    pub fn screen_position(&mut self) -> Lanes {
        let [x, y, z, rhw] = split(self.builder, self.attributes.position);
        let viewport = self.row(VIEWPORT_ROW);
        let [width, height, left, top] = split(self.builder, viewport);
        let builder = &mut *self.builder;
        let [one, minus_one, two, smallest] =
            [1.0, -1.0, 2.0, SMALLEST_RHW].map(|value| builder.f32(value));
        let rhw = builder.call(Intrinsic::Max, &[rhw, smallest]);
        let w = builder.fdiv(one, rhw);

        let x = builder.fsub(x, left);
        let x = builder.fdiv(x, width);
        let x = builder.call(Intrinsic::MulAdd, &[x, two, minus_one]);
        let half = builder.fdiv(one, width);
        let x = builder.fadd(half, x);

        let y = builder.fsub(top, y);
        let y = builder.fdiv(y, height);
        let y = builder.call(Intrinsic::MulAdd, &[y, two, one]);
        let half = builder.fdiv(one, height);
        let y = builder.fsub(y, half);
        let [x, y, z] = [x, y, z].map(|value| builder.fmul(value, w));
        [x, y, z, w]
    }

    /// The position in eye space, blended over the matrices of the vertex.
    pub fn eye_position(&mut self) -> Lanes {
        let one = self.builder.f32(1.0);
        let [x, y, z, _] = split(self.builder, self.attributes.position);
        let position = self.builder.vector(&[x, y, z, one]);
        if self.key.vertex_blend_count == 0 {
            return self.transform(position, EYE_ROWS);
        }
        let mut sum = [self.builder.f32(0.0); 4];
        for bone in 0..self.key.vertex_blend_count {
            let weight = self.weight(bone);
            let palette = self.palette(bone);
            let part = [0, 1, 2, 3].map(|row| {
                let row = self.palette_row(palette, row);
                self.builder.call(Intrinsic::Dot4, &[position, row])
            });
            accumulate(self.builder, &mut sum, weight, &part);
        }
        sum
    }

    /// The clip position of a position in eye space.
    pub fn clip_position(&mut self, eye: &Lanes) -> Lanes {
        let eye = self.builder.vector(eye);
        self.transform(eye, PROJECTION_ROWS)
    }

    /// The product of a position with the matrix whose columns start at row `first`.
    fn transform(&mut self, position: Value, first: u16) -> Lanes {
        [0, 1, 2, 3].map(|row| {
            let row = self.row(first + row);
            self.builder.call(Intrinsic::Dot4, &[position, row])
        })
    }

    /// The weight of a matrix; the last one takes what the others leave.
    fn weight(&mut self, bone: u8) -> Value {
        let one = self.builder.f32(1.0);
        // Only a vertex with one matrix can lack the weights.
        let Some(weights) = self.attributes.weights else {
            return one;
        };
        if bone + 1 < self.key.vertex_blend_count {
            return self.builder.extract(weights, bone);
        }
        let mut sum = self.builder.f32(0.0);
        for lane in 0..bone {
            let weight = self.builder.extract(weights, lane);
            sum = self.builder.fadd(sum, weight);
        }
        self.builder.fsub(one, sum)
    }

    /// The offset of a matrix in the palette, in rows.
    fn palette(&mut self, bone: u8) -> Value {
        let builder = &mut *self.builder;
        let Some(indices) = self
            .attributes
            .indices
            .filter(|_| self.key.vertex_blend_indexed())
        else {
            return builder.i64(u32::from(bone) * 4);
        };
        let index = builder.extract(indices, bone);
        let index = builder.call(Intrinsic::RoundEven, &[index]);
        let [zero, last, four] = [0, MAX_VERTEX_BLEND_MATRIX_INDEX, 4].map(|value| {
            let value = u16::try_from(value).expect("a matrix index is small");
            builder.f32(value.into())
        });
        let index = builder.call(Intrinsic::Clamp, &[index, zero, last]);
        let offset = builder.fmul(index, four);
        let offset = builder.call(Intrinsic::IntFromFloat, &[offset]);
        builder.sign_extend(offset)
    }

    /// Row `row` of the matrix at an offset in the palette.
    fn palette_row(&mut self, palette: Value, row: u16) -> Value {
        let first = self.builder.i64((FF_VS_PALETTE_BASE_ROW + row).into());
        let address = self.builder.element(self.end.float, &[first]);
        let address = self.builder.element(address, &[palette]);
        self.builder.load(address)
    }

    /// The normal in eye space; zero for a vertex without one.
    ///
    /// It keeps the length the matrix gives it unless the key normalizes it.
    pub fn normal(&mut self) -> Vector {
        if let Some(normal) = self.normal {
            return normal;
        }
        let Some(normal) = self.attributes.normal else {
            return [self.builder.f32(0.0); 3];
        };
        let normal = xyz(split(self.builder, normal));
        let normal = if self.key.vertex_blend_count == 0 {
            self.inverse_normal(&normal)
        } else {
            self.blended_normal(&normal)
        };
        let normal = if self.key.normalize_normals() {
            normalize(self.builder, normal)
        } else {
            normal
        };
        self.normal = Some(normal);
        normal
    }

    /// The normal through the upper 3x3 blocks of the matrices of the vertex.
    ///
    /// D3D9 takes the inverse transpose of each, which is the same for a
    /// rotation and costs GPU time in every blended vertex.
    fn blended_normal(&mut self, normal: &Vector) -> Vector {
        let mut sum = [self.builder.f32(0.0); 3];
        for bone in 0..self.key.vertex_blend_count {
            let weight = self.weight(bone);
            let palette = self.palette(bone);
            let part = [0, 1, 2].map(|row| {
                let row = self.palette_row(palette, row);
                let row = xyz(split(self.builder, row));
                dot(self.builder, normal, &row)
            });
            accumulate(self.builder, &mut sum, weight, &part);
        }
        sum
    }

    /// The normal through the upper 3x3 block of the inverse of the matrix into eye space.
    ///
    /// The whole matrix is inverted, since one with a projective column has
    /// another block than the inverse of its own. Only a determinant of zero
    /// leaves the normal as it is: D3D9 inverts every other matrix, however
    /// small or flat it is. The GPU takes one below 1.2e-38 as zero too, which
    /// is a uniform scale of about 2e-13, so the reciprocal of any other is
    /// in range. Close above that the inverse loses digits.
    fn inverse_normal(&mut self, normal: &Vector) -> Vector {
        let rows = [0, 1, 2, 3].map(|row| {
            let row = self.row(EYE_ROWS + row);
            split(self.builder, row)
        });
        let [upper, lower] = [0, 2].map(|first| self.minors(&rows[first], &rows[first + 1]));
        let determinant = {
            let [s01, s02, s03, s12, s13, s23] = upper;
            let [t01, t02, t03, t12, t13, t23] = lower;
            let first = self.alternating(&[s01, s02, s03], &[t23, t13, t12]);
            let second = self.alternating(&[s12, s13, s23], &[t03, t02, t01]);
            self.builder.fadd(first, second)
        };
        let [zero, one] = [0.0, 1.0].map(|value| self.builder.f32(value));
        let reciprocal = self.builder.fdiv(one, determinant);
        let has_inverse = self.builder.fcmp(FloatCompare::NotEqual, determinant, zero);

        // A row of the inverse comes from the minors of two others and the row next to them.
        let sources = [
            (&rows[1], &lower, false),
            (&rows[0], &lower, true),
            (&rows[3], &upper, false),
        ];
        let mut lane = 0;
        sources.map(|(row, minors, is_negative)| {
            let own = normal[lane];
            lane += 1;
            let cofactors = self.cofactors(row, minors);
            let mut inverse = dot(self.builder, &cofactors, normal);
            if is_negative {
                inverse = self.builder.fneg(inverse);
            }
            let inverse = self.builder.fmul(inverse, reciprocal);
            self.builder.select(has_inverse, inverse, own)
        })
    }

    /// The 2x2 determinants of two rows, in the order of [`PAIRS`].
    fn minors(&mut self, a: &Lanes, b: &Lanes) -> [Value; PAIRS.len()] {
        PAIRS.map(|[first, second]| {
            let product = self.builder.fmul(a[second], b[first]);
            let product = self.builder.fneg(product);
            self.builder
                .call(Intrinsic::MulAdd, &[a[first], b[second], product])
        })
    }

    /// `a0 * b0 - a1 * b1 + a2 * b2`.
    fn alternating(&mut self, a: &Vector, b: &Vector) -> Value {
        let negative = self.builder.fneg(b[1]);
        dot(self.builder, a, &[b[0], negative, b[2]])
    }

    /// The first three cofactors of the row that `row` and the `minors` of the others leave out.
    fn cofactors(&mut self, row: &Lanes, minors: &[Value; PAIRS.len()]) -> Vector {
        let [x, y, z, w] = *row;
        let [m01, m02, m03, m12, m13, m23] = *minors;
        let first = self.alternating(&[y, z, w], &[m23, m13, m12]);
        let second = self.alternating(&[x, z, w], &[m23, m03, m02]);
        let third = self.alternating(&[x, y, w], &[m13, m03, m01]);
        [first, self.builder.fneg(second), third]
    }
}
