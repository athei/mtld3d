//! The texture coordinate each stage gets.

use mtld3d_types::{
    D3DTSS_TCI_CAMERASPACENORMAL, D3DTSS_TCI_CAMERASPACEPOSITION,
    D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR, D3DTSS_TCI_SPHEREMAP,
};

use super::{
    super::{
        super::ff::{tt_count, tt_projected},
        Intrinsic, Value,
        parts::Lanes,
    },
    vector::{Vector, accumulate, dot, length, negate, normalize, xyz},
    vertex::Vertex,
};

/// The first row of the texture matrices, of four rows each.
const MATRIX_ROWS: u16 = 63;

/// The smallest divisor of a sphere map, far below what a reflection off the view axis has.
const SMALLEST_SPHERE: f32 = 1e-15;

impl Vertex<'_> {
    /// The coordinate of a stage: a set of the vertex or a generated one, transformed.
    pub fn coordinate(&mut self, stage: usize, eye: &Lanes) -> Lanes {
        let zero = self.builder.f32(0.0);
        // The key holds the high word of the state.
        let ([x, y, z], size) = match u32::from(self.key.tci_mode(stage)) << 16 {
            D3DTSS_TCI_CAMERASPACENORMAL => (self.normal(), 3),
            D3DTSS_TCI_CAMERASPACEPOSITION => (xyz(*eye), 3),
            D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR => (self.reflection(eye), 3),
            D3DTSS_TCI_SPHEREMAP => {
                let [x, y] = self.sphere(eye);
                ([x, y, zero], 2)
            }
            _ => {
                let (raw, size) = self.set(stage);
                return self.matrix_product(stage, raw, size);
            }
        };
        let raw = [x, y, z, zero];
        self.matrix_product(stage, raw, size)
    }

    /// The coordinate of a stage of a vertex in screen space: its set, for a division by one.
    pub fn screen_coordinate(&mut self, stage: usize) -> Lanes {
        let (mut raw, size) = self.set(stage);
        if matches!(size, 1..=3) {
            raw[3] = self.builder.f32(1.0);
        }
        raw
    }

    /// The set a stage reads and the lanes the vertex has of it; the others are zero.
    fn set(&mut self, stage: usize) -> (Lanes, u8) {
        let mut result = [self.builder.f32(0.0); 4];
        let set = usize::from(self.key.tci_set(stage));
        let value = self.attributes.coordinates.get(set).copied().flatten();
        let Some(value) = value else {
            return (result, 0);
        };
        let size = self.key.tex_coord_dims[set].min(4);
        for (lane, result) in (0..size).zip(&mut result) {
            *result = self.builder.extract(value, lane);
        }
        (result, size)
    }

    /// A coordinate of `size` lanes after the texture matrix of a stage.
    ///
    /// The matrix has a one for the first lane the coordinate lacks, and the
    /// key names the lanes that are left. A projected coordinate has its
    /// divisor, the last lane that counts, in the last lane.
    fn matrix_product(&mut self, stage: usize, mut raw: Lanes, size: u8) -> Lanes {
        let flags = self.key.tt_flags[stage];
        let count = tt_count(flags);
        if size == 0 {
            return raw;
        }
        if count == 0 {
            if tt_projected(flags) {
                raw[3] = raw[usize::from(size) - 1];
            }
            return raw;
        }
        if let Some(lane) = raw.get_mut(usize::from(size)) {
            *lane = self.builder.f32(1.0);
        }
        let raw = self.builder.vector(&raw);
        let first = MATRIX_ROWS + u16::try_from(stage * 4).expect("a stage is below eight");
        let mut result = [self.builder.f32(0.0); 4];
        for (row, result) in (first..).zip(&mut result[..usize::from(count.min(4))]) {
            let row = self.row(row);
            *result = self.builder.call(Intrinsic::Dot4, &[raw, row]);
        }
        if tt_projected(flags) {
            result[3] = result[usize::from(count.min(4)) - 1];
        }
        result
    }

    /// The direction from the eye to the vertex, reflected at its normal.
    ///
    /// Without a local viewer the eye looks along z at every vertex.
    fn reflection(&mut self, eye: &Lanes) -> Vector {
        let direction = if self.key.far_reflection() {
            [0.0, 0.0, 1.0].map(|lane| self.builder.f32(lane))
        } else {
            normalize(self.builder, xyz(*eye))
        };
        let normal = self.normal();
        let two = self.builder.f32(2.0);
        let along = dot(self.builder, &normal, &direction);
        let twice = self.builder.fmul(along, two);
        let mut result = direction;
        let back = negate(self.builder, normal);
        accumulate(self.builder, &mut result, twice, &back);
        result
    }

    /// Where a sphere map shows the reflection; one along the view axis has the centre.
    fn sphere(&mut self, eye: &Lanes) -> [Value; 2] {
        let [x, y, z] = self.reflection(eye);
        let [half, one, two, smallest] =
            [0.5, 1.0, 2.0, SMALLEST_SPHERE].map(|value| self.builder.f32(value));
        let z = self.builder.fsub(z, one);
        let size = length(self.builder, &[x, y, z]);
        let size = self.builder.fmul(size, two);
        let size = self.builder.call(Intrinsic::Max, &[size, smallest]);
        [x, y].map(|lane| {
            let part = self.builder.fdiv(lane, size);
            self.builder.fadd(part, half)
        })
    }
}
