//! What a sample of the test textures gives.
//!
//! The sampler of the scene repeats, takes the nearest texel and the nearest
//! level. A coordinate close to the edge of a texel and a level close to the
//! middle between two are not judged, as D3D9 leaves both to the hardware.

use super::{
    super::metal::Image,
    number::{Number, Row, Truth},
};

/// The part of a texel next to its edge in which the choice is open.
const EDGE: f64 = 1.0 / 64.0;
/// The part of a level around the middle between two in which an explicit choice is open.
const NAMED_MIDDLE: f64 = 1.0 / 64.0;
/// The same for a level the hardware makes of derivatives.
const DERIVED_MIDDLE: f64 = 0.05;
/// What the hardware may add to or take from the level of a cube.
///
/// D3D9 does not say how the gradients of a direction come onto the face.
const CUBE_SPREAD: f64 = 0.25;
/// The largest coordinate whose texel is safe from the precision of the sampler.
const FAR: f64 = 512.0;
/// Levels of every test texture.
const LEVELS: usize = 3;

/// The change of four lanes to the right and downwards.
pub type Gradient = [Row; 2];

/// How a sample chooses its level.
pub enum Level {
    /// By the derivatives of the coordinate and a bias.
    Implicit(Gradient, Number),
    Explicit(Number),
    /// By gradients the shader names.
    Gradient(Gradient),
}

/// How the shader sees what a sample returns.
// Copy: two bytes, part of the bindings of a draw.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Reading {
    Color,
    /// The result of the comparison of a depth texture with the third lane.
    Compare,
    /// The stored depth in every lane.
    Depth,
    /// The stored depth in the first lane, one in the last.
    RedDepth,
    /// One lane of four texels, Fetch4.
    Four {
        lane: usize,
    },
}

/// A sampler slot with its texture and the sampler states a shader applies.
pub struct Slot {
    pub image: Image,
    pub reading: Reading,
    /// What moves the coordinate of a point sample.
    pub offset: [f32; 2],
    /// Added to an implicit level.
    pub bias: f32,
    /// Two to the power of the bias, for the gradients a shader names.
    pub gradient_scale: f32,
    /// Added to an explicit level.
    pub level_bias: f32,
    /// The finest level an explicit level may choose.
    pub finest: f32,
    /// Whether a sample up to `ps_1_3` divides its coordinate by the last lane.
    pub is_projected: bool,
}

/// The texel under a coordinate of a side with `size` texels, which repeats.
fn texel(coordinate: Number, size: usize) -> Option<usize> {
    if coordinate.value.abs() > FAR {
        return None;
    }
    let size = i16::try_from(size).expect("a small texture");
    let place = coordinate * Number::exact(size.into());
    let whole = place.widened(EDGE).floor()?;
    let turns = (whole / f64::from(size)).floor();
    let at = turns.mul_add(-f64::from(size), whole);
    (0..usize::from(size.unsigned_abs())).find(|&index| float(index).total_cmp(&at).is_eq())
}

fn float(value: usize) -> f64 {
    f64::from(u16::try_from(value).expect("a small number"))
}

/// The nearest level, unless the spread around the number leaves two.
fn nearest_level(level: Number, spread: f64) -> Option<usize> {
    if !level.is_known() {
        return None;
    }
    let last = float(LEVELS - 1);
    let shifted = (level + Number::exact(0.5)).widened(spread);
    let nearest = |value: f64| value.floor().clamp(0.0, last);
    let [low, high] = [shifted.value - shifted.error, shifted.value + shifted.error].map(nearest);
    (0..LEVELS).find(|&index| {
        float(index).total_cmp(&low).is_eq() && float(index).total_cmp(&high).is_eq()
    })
}

/// The level where a step of one pixel is a step of one texel.
///
/// D3D9 describes the longer of the two gradients in texels and lets hardware
/// take a better measure. Some take the long axis of the ellipse the two span,
/// which is at most the root of the sum of their squares. Without any change
/// the level is far below the finest.
fn derived_level(gradient: &Gradient, sizes: [usize; 3], scale: f64) -> Number {
    let [x, y] = [0, 1].map(|axis| {
        let lanes = gradient[axis].iter().zip(sizes).map(|(&change, size)| {
            let texels = change * Number::exact(float(size) * scale);
            texels * texels
        });
        lanes.fold(Number::ZERO, |sum, square| sum + square)
    });
    let [low, high] = [x.max(y), x + y];
    if !low.is_known() || !high.is_known() {
        return Number::UNKNOWN;
    }
    let [low, high] = [low.value - low.error, high.value + high.error]
        .map(|square| square.max(f64::MIN_POSITIVE).log2() / 2.0);
    Number::within(low, high)
}

/// The face a direction points at, the two axes on it and the one it lies on.
///
/// The axes are signed: `(lane, sign)`.
fn face(direction: Row) -> Option<(usize, [(usize, f64); 3])> {
    let [x, y, z, _] = direction.map(Number::abs);
    let is_longest = |a: Number, b: Number, c: Number| {
        let is_longer = |other: Number| (other * Number::exact(1.02)).less(a) == Truth::Yes;
        is_longer(b) && is_longer(c)
    };
    let is_negative = |lane: usize| match direction[lane].less(Number::ZERO) {
        Truth::Yes => Some(true),
        Truth::No => Some(false),
        Truth::Open => None,
    };
    // The faces are +x, -x, +y, -y, +z and -z.
    Some(if is_longest(x, y, z) {
        if is_negative(0)? {
            (1, [(2, 1.0), (1, -1.0), (0, -1.0)])
        } else {
            (0, [(2, -1.0), (1, -1.0), (0, 1.0)])
        }
    } else if is_longest(y, x, z) {
        if is_negative(1)? {
            (3, [(0, 1.0), (2, -1.0), (1, -1.0)])
        } else {
            (2, [(0, 1.0), (2, 1.0), (1, 1.0)])
        }
    } else if is_longest(z, x, y) {
        if is_negative(2)? {
            (5, [(0, -1.0), (1, -1.0), (2, -1.0)])
        } else {
            (4, [(0, 1.0), (1, -1.0), (2, 1.0)])
        }
    } else {
        return None;
    })
}

/// Whether the neighbours in the quad surely point at the same face.
///
/// Hardware differs in what it takes as the gradient across an edge.
fn is_whole_quad_on(own: usize, direction: &Row, [x, y]: &Gradient) -> bool {
    let steps = [-1.0, 0.0, 1.0].map(Number::exact);
    let pairs = steps
        .iter()
        .flat_map(|a| steps.iter().map(move |b| (*a, *b)));
    pairs.into_iter().all(|(a, b)| {
        let neighbour = std::array::from_fn(|lane| direction[lane] + x[lane] * a + y[lane] * b);
        face(neighbour).is_some_and(|(face, _)| face == own)
    })
}

/// The size of a level of a texture.
fn sizes(image: Image, level: usize) -> [usize; 3] {
    let top = match image {
        Image::Flat | Image::Depth | Image::Varied => [8, 4, 1],
        Image::Cube => [4, 4, 1],
        Image::Volume => [8, 4, 2],
    };
    top.map(|side| (side >> level).max(1))
}

impl Slot {
    pub fn sample(&self, coordinate: Row, level: &Level) -> Row {
        let mut coordinate = coordinate;
        if let Reading::Four { lane } = self.reading {
            return self.four(coordinate, lane);
        }
        for (lane, offset) in coordinate.iter_mut().zip(self.offset) {
            *lane = *lane + offset.into();
        }
        let found = if self.image == Image::Cube {
            self.cube(coordinate, level)
        } else {
            self.nearest(coordinate, level)
        };
        let Some(texel) = found else {
            return [Number::UNKNOWN; 4];
        };
        let first = texel[0];
        match self.reading {
            Reading::Color | Reading::Four { .. } => texel,
            Reading::Compare => {
                // A depth texture holds zero to one, and the reference is
                // limited to that range. The sampler passes a smaller one.
                let reference = coordinate[2].saturate();
                [reference.less(first).number(); 4]
            }
            Reading::Depth => [first; 4],
            Reading::RedDepth => [first, Number::ZERO, Number::ZERO, Number::ONE],
        }
    }

    /// The level of a sample whose coordinate changes by the gradient.
    fn level(&self, level: &Level, derived: impl Fn(&Gradient, f64) -> Number) -> Option<usize> {
        // A depth texture has no filtering between levels: the sample reads
        // the finest one the sampler allows.
        let is_depth = self.image == Image::Depth;
        match level {
            Level::Implicit(..) if is_depth => {
                nearest_level(Number::from(self.finest.max(0.0)), NAMED_MIDDLE)
            }
            Level::Implicit(gradient, bias) => {
                let bias = *bias + self.bias.into();
                let level = derived(gradient, 1.0);
                nearest_level(level + bias, DERIVED_MIDDLE)
            }
            Level::Explicit(level) => {
                // The lowest bias stands for the finest level alone.
                let level = *level + self.level_bias.max(-1e6).into();
                nearest_level(level.max(self.finest.max(-1e6).into()), NAMED_MIDDLE)
            }
            Level::Gradient(gradient) => nearest_level(
                derived(gradient, self.gradient_scale.into()),
                DERIVED_MIDDLE,
            ),
        }
    }

    /// The texel of a 2D or a volume texture.
    fn nearest(&self, coordinate: Row, level: &Level) -> Option<Row> {
        let top = sizes(self.image, 0);
        let used = if self.image == Image::Volume {
            top
        } else {
            [top[0], top[1], 0]
        };
        let level = self.level(level, |gradient, scale| {
            derived_level(gradient, used, scale)
        })?;
        let [width, height, depth] = sizes(self.image, level);
        let x = texel(coordinate[0], width)?;
        let y = texel(coordinate[1], height)?;
        let z = if self.image == Image::Volume {
            texel(coordinate[2], depth)?
        } else {
            0
        };
        Some(self.stored([x, y, z], level))
    }

    /// The texel of a cube.
    fn cube(&self, direction: Row, level: &Level) -> Option<Row> {
        let (face, axes) = face(direction)?;
        let along = |row: &Row| axes.map(|(lane, sign)| row[lane] * Number::exact(sign));
        let half = Number::exact(0.5);
        let [s, t, major] = along(&direction);
        let place = |lane: Number| (lane / major + Number::ONE) * half;
        // The face shows whatever the level is.
        let mut open = [Number::UNKNOWN; 4];
        open[2] = Number::exact(float(face));
        let is_open = match level {
            Level::Implicit(gradient, _) => !is_whole_quad_on(face, &direction, gradient),
            Level::Explicit(_) => false,
            // D3D9 does not say how a named gradient becomes one on the face.
            Level::Gradient(gradient) => {
                let mut changes = gradient.as_flattened().iter();
                changes.any(|change| change.is_zero() != Truth::Yes)
            }
        };
        if is_open {
            return Some(open);
        }
        let level = self.level(level, |gradient, scale| {
            // The change of the place on the face: the derivative there, or the
            // step to the neighbour on either side.
            let on_face = [0, 1].map(|axis| {
                let [ds, dt, dmajor] = along(&gradient[axis]);
                let change = |lane: Number, change: Number| {
                    let own = lane / major;
                    let ahead = (lane + change) / (major + dmajor) - own;
                    let behind = own - (lane - change) / (major - dmajor);
                    let slope = (change - own * dmajor) / major;
                    Truth::Open.choose(slope, Truth::Open.choose(ahead, behind)) * half
                };
                [change(s, ds), change(t, dt), Number::ZERO, Number::ZERO]
            });
            derived_level(&on_face, [4, 4, 0], scale).widened(CUBE_SPREAD)
        });
        let Some(level) = level else {
            return Some(open);
        };
        let [width, height, _] = sizes(self.image, level);
        // A place on the edge of the face belongs to it.
        let inside = |place: Number| place.clamp(1e-3, 1.0 - 1e-3);
        let [x, y] = [
            texel(inside(place(s)), width)?,
            texel(inside(place(t)), height)?,
        ];
        Some(self.stored([x, y, face], level))
    }

    fn stored(&self, [x, y, z]: [usize; 3], level: usize) -> Row {
        let numbers = |numbers: [usize; 4]| numbers.map(|value| Number::exact(float(value)));
        match self.image {
            Image::Flat => numbers([x, y, 7, level]),
            Image::Cube | Image::Volume => numbers([x, y, z, level]),
            Image::Varied => super::number::row(Image::varied_texel([x, y], level)),
            Image::Depth => [Number::exact(float(x + 8 * y + 32 * level) / 128.0); 4],
        }
    }

    /// One lane of the texel at the coordinate and of its right and lower neighbours.
    ///
    /// The lanes are the right, the lower, the lower right and the own texel
    /// of the top level. No control of the level matters, as the state that
    /// asks for it is the one of the bias.
    fn four(&self, coordinate: Row, lane: usize) -> Row {
        let [width, height, _] = sizes(self.image, 0);
        let place = texel(coordinate[0], width).zip(texel(coordinate[1], height));
        let Some((x, y)) = place else {
            return [Number::UNKNOWN; 4];
        };
        [[1, 0], [0, 1], [1, 1], [0, 0]].map(|[right, down]| {
            self.stored([(x + right) % width, (y + down) % height, 0], 0)[lane]
        })
    }
}
