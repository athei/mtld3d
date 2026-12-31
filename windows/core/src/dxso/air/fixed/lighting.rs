//! The colours of a lit vertex.

use mtld3d_types::{D3DMCS_COLOR1, D3DMCS_COLOR2};

use super::{
    super::{FloatCompare, Intrinsic, Value, parts::Lanes},
    vector::{Vector, accumulate, dot, negate, normalize, split, xyz},
    vertex::Vertex,
};

/// Rows of the constants that hold the material and the ambient light.
const AMBIENT_ROW: u16 = 9;
const DIFFUSE_ROW: u16 = 10;
const MATERIAL_AMBIENT_ROW: u16 = 11;
const SPECULAR_ROW: u16 = 12;
const EMISSIVE_ROW: u16 = 13;
const POWER_ROW: u16 = 14;

/// The first row of the lights and the rows each one has.
const LIGHT_ROWS: u16 = 15;
const LIGHT_SIZE: u16 = 6;

/// Rows of a light.
const LIGHT_POSITION: u16 = 0;
/// The direction, then the falloff of the cone.
const LIGHT_DIRECTION: u16 = 1;
/// The diffuse colour, then an alpha of the specular one that nothing reads.
const LIGHT_DIFFUSE: u16 = 2;
/// The ambient colour, then the offset of the cone.
const LIGHT_AMBIENT: u16 = 3;
/// The factors of the attenuation, then the range.
const LIGHT_ATTENUATION: u16 = 4;
/// The specular colour, then the scale of the cone.
const LIGHT_SPECULAR: u16 = 5;

/// The smallest attenuation, for a light whose own is zero.
const DARKEST: f32 = 1e-30;

/// The longest range of a light in D3D9, the largest number with a finite square.
const LONGEST_RANGE: f32 = 1.844_674_3e19;

/// The most that arrives of a highlight.
///
/// Eight of them add up to a finite number for light colours up to four, and
/// then a material or a light without a colour stays black.
const BRIGHTEST: f32 = 1e37;

/// What the lights add up to, before the colours of the material.
struct Light {
    ambient: Vector,
    diffuse: Vector,
    specular: Vector,
}

/// What the light of the vertex depends on besides the light.
struct Surface {
    position: Vector,
    /// `None` for a vertex without a normal, which only ambient light reaches.
    normal: Option<Vector>,
    /// The direction to the viewer and the power of the highlight, where there are any.
    highlight: Option<(Vector, Value)>,
}

impl Vertex<'_> {
    /// The diffuse and the specular colour, each with the alpha of its material.
    pub fn colors(&mut self, eye: &Lanes) -> [Lanes; 2] {
        let mut colors = self.vertex_colors();
        if !self.key.lighting_enabled() {
            return colors;
        }
        let light = self.light(eye);
        let [diffuse, ambient, emissive] = [
            (self.key.diffuse_source, DIFFUSE_ROW),
            (self.key.ambient_source, MATERIAL_AMBIENT_ROW),
            (self.key.emissive_source, EMISSIVE_ROW),
        ]
        .map(|(source, row)| self.material(source, row));
        let lit = [0, 1, 2].map(|lane| {
            let builder = &mut *self.builder;
            let ambient = [ambient[lane], light.ambient[lane], emissive[lane]];
            let sum = builder.call(Intrinsic::MulAdd, &ambient);
            let diffuse = [diffuse[lane], light.diffuse[lane], sum];
            builder.call(Intrinsic::MulAdd, &diffuse)
        });
        let [red, green, blue] = lit;
        colors[0] = self.saturate([red, green, blue, diffuse[3]]);
        if self.key.specular_enable() {
            let mut specular = self.material(self.key.specular_source, SPECULAR_ROW);
            for (lane, light) in specular.iter_mut().zip(light.specular) {
                *lane = self.builder.fmul(*lane, light);
            }
            colors[1] = self.saturate(specular);
        }
        colors
    }

    fn saturate(&mut self, color: Lanes) -> Lanes {
        color.map(|lane| self.builder.call(Intrinsic::Saturate, &[lane]))
    }

    /// A colour of the material, or the vertex colour that stands for it.
    fn material(&mut self, source: u8, row: u16) -> Lanes {
        let [diffuse, specular] = self.attributes.colors;
        let color = match u32::from(source) {
            D3DMCS_COLOR1 => diffuse,
            D3DMCS_COLOR2 => specular,
            _ => None,
        };
        let color = color.unwrap_or_else(|| self.row(row));
        split(self.builder, color)
    }

    /// Add up the active lights.
    fn light(&mut self, eye: &Lanes) -> Light {
        let zero = self.builder.f32(0.0);
        let mut light = Light {
            ambient: self.vector_row(AMBIENT_ROW),
            diffuse: [zero; 3],
            specular: [zero; 3],
        };
        let mut active = self.key.light_active_mask;
        if active == 0 {
            return light;
        }
        let surface = self.surface(eye);
        while active != 0 {
            self.add_light(active.trailing_zeros(), &surface, &mut light);
            active &= active - 1;
        }
        light
    }

    fn surface(&mut self, eye: &Lanes) -> Surface {
        let position = xyz(*eye);
        let normal = self.key.has_normal().then(|| self.normal());
        let has_highlight = normal.is_some() && self.key.specular_enable();
        let highlight = has_highlight.then(|| {
            let viewer = if self.key.local_viewer() {
                let toward = negate(self.builder, position);
                normalize(self.builder, toward)
            } else {
                [0.0, 0.0, -1.0].map(|lane| self.builder.f32(lane))
            };
            let power = self.row(POWER_ROW);
            (viewer, self.builder.extract(power, 0))
        });
        Surface {
            position,
            normal,
            highlight,
        }
    }

    fn add_light(&mut self, slot: u32, surface: &Surface, light: &mut Light) {
        let slot = u16::try_from(slot).expect("a mask of eight bits has eight lights");
        let first = LIGHT_ROWS + slot * LIGHT_SIZE;
        let zero = self.builder.f32(0.0);
        let (toward, attenuation) = if self.key.light_directional_mask & (1 << slot) != 0 {
            let direction = self.vector_row(first + LIGHT_DIRECTION);
            let toward = negate(self.builder, direction);
            (toward, self.builder.f32(1.0))
        } else {
            let is_spot = self.key.light_spot_mask & (1 << slot) != 0;
            self.placed_light(first, is_spot, &surface.position)
        };
        let ambient = self.vector_row(first + LIGHT_AMBIENT);
        accumulate(self.builder, &mut light.ambient, attenuation, &ambient);
        let Some(normal) = &surface.normal else {
            return;
        };

        let slope = dot(self.builder, normal, &toward);
        let builder = &mut *self.builder;
        let diffuse_part = builder.call(Intrinsic::Max, &[slope, zero]);
        let diffuse_part = builder.fmul(attenuation, diffuse_part);
        let diffuse = self.vector_row(first + LIGHT_DIFFUSE);
        accumulate(self.builder, &mut light.diffuse, diffuse_part, &diffuse);
        let Some((viewer, power)) = surface.highlight else {
            return;
        };

        let mut half = toward;
        for (half, viewer) in half.iter_mut().zip(viewer) {
            *half = self.builder.fadd(*half, viewer);
        }
        let half = normalize(self.builder, half);
        let angle = dot(self.builder, normal, &half);
        let builder = &mut *self.builder;
        let highlight = builder.call(Intrinsic::Pow, &[angle, power]);
        // A light out of range has none of an endless highlight either.
        let largest = builder.f32(f32::MAX);
        let highlight = builder.call(Intrinsic::Min, &[highlight, largest]);
        let [is_lit, is_seen] =
            [slope, angle].map(|value| builder.fcmp(FloatCompare::Greater, value, zero));
        let has_highlight = builder.and(is_lit, is_seen);
        let highlight = builder.select(has_highlight, highlight, zero);
        let highlight = builder.fmul(attenuation, highlight);
        let brightest = builder.f32(BRIGHTEST);
        let highlight = builder.call(Intrinsic::Min, &[highlight, brightest]);
        let specular = self.vector_row(first + LIGHT_SPECULAR);
        accumulate(self.builder, &mut light.specular, highlight, &specular);
    }

    /// The direction to a point or spot light and what of its light arrives.
    fn placed_light(&mut self, first: u16, is_spot: bool, position: &Vector) -> (Vector, Value) {
        let mut toward = self.vector_row(first + LIGHT_POSITION);
        for (toward, &position) in toward.iter_mut().zip(position) {
            *toward = self.builder.fsub(*toward, position);
        }
        let square = dot(self.builder, &toward, &toward);
        let toward = normalize(self.builder, toward);

        let row = self.row(first + LIGHT_ATTENUATION);
        let [constant, linear, quadratic, range] = split(self.builder, row);
        let builder = &mut *self.builder;
        let [zero, one, darkest] = [0.0, 1.0, DARKEST].map(|value| builder.f32(value));
        let distance = builder.call(Intrinsic::Sqrt, &[square]);
        let sum = builder.call(Intrinsic::MulAdd, &[linear, distance, constant]);
        let sum = builder.call(Intrinsic::MulAdd, &[quadratic, square, sum]);
        let sum = builder.call(Intrinsic::Max, &[sum, darkest]);
        let attenuation = builder.fdiv(one, sum);
        // The root can be a last bit above the distance, which would put out a
        // light at the end of its range.
        let longest = builder.f32(LONGEST_RANGE);
        let range = builder.call(Intrinsic::Min, &[range, longest]);
        // The sign stays, as nothing is within a negative range.
        let size = builder.call(Intrinsic::Abs, &[range]);
        let square_range = builder.fmul(range, size);
        let is_near = builder.fcmp(FloatCompare::LessEqual, square, square_range);
        let attenuation = builder.select(is_near, attenuation, zero);
        if !is_spot {
            return (toward, attenuation);
        }
        let cone = self.cone(first, &toward);
        (toward, self.builder.fmul(attenuation, cone))
    }

    /// The part of a spot light that reaches a vertex by its angle to the axis.
    fn cone(&mut self, first: u16, toward: &Vector) -> Value {
        let row = self.row(first + LIGHT_DIRECTION);
        let [x, y, z, falloff] = split(self.builder, row);
        let [offset, scale] = [LIGHT_AMBIENT, LIGHT_SPECULAR].map(|row| {
            let row = self.row(first + row);
            self.builder.extract(row, 3)
        });
        let away = dot(self.builder, toward, &[x, y, z]);
        let builder = &mut *self.builder;
        let angle = builder.fneg(away);
        let part = builder.call(Intrinsic::MulAdd, &[angle, scale, offset]);
        let part = builder.call(Intrinsic::Saturate, &[part]);
        builder.call(Intrinsic::Pow, &[part, falloff])
    }
}
