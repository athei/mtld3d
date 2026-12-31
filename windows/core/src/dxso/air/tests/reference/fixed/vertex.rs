//! What the fixed-function vertex pipeline of D3D9 returns for a vertex.
//!
//! The state is the one an application sets, in the terms of its calls. The
//! rules come from the D3D9 documentation, and where it is silent from what
//! hardware does. Three rules are the renderer's own, since D3D9 leaves them
//! open: a coordinate set the vertex lacks is zero, a vertex in screen space
//! passes the set of a stage through whatever its coordinate index asks for,
//! and fog without a source does not change the colour.

use mtld3d_types::{
    D3DFOG_LINEAR, D3DFOG_NONE, D3DLIGHT_DIRECTIONAL, D3DLIGHT_SPOT, D3DMCS_COLOR1, D3DMCS_COLOR2,
    D3DTSS_TCI_CAMERASPACENORMAL, D3DTSS_TCI_CAMERASPACEPOSITION,
    D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR, D3DTSS_TCI_SPHEREMAP, D3DTTFF_PROJECTED,
};

use super::super::{
    epilogue::fog_at,
    number::{Number, Row, Truth, Vector, dot, each, length, normalize, row, scale, vector, xyz},
};

/// Texture stages, and coordinate sets of a vertex.
pub const STAGES: usize = 8;
/// Lights that shine at once.
pub const LIGHTS: usize = 8;
/// World matrices the renderer has room for.
pub const BONES: usize = 40;
/// User clip planes.
pub const PLANES: usize = 6;

/// The elements of the two vertex colours.
const COLORS: [Elements; 2] = [Elements::DIFFUSE, Elements::SPECULAR];

/// The most the renderer counts of a highlight that arrives.
const BRIGHTEST: f64 = 1e37;

/// The longest range of a light, the square root of the largest `float`.
const LONGEST_RANGE: f64 = 1.844_674_352_395_373e19;

/// A matrix as D3D9 has it: rows a row vector is multiplied with.
pub type Matrix = [[f32; 4]; 4];

pub const IDENTITY: Matrix = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

bitflags::bitflags! {
    /// The elements a vertex has at most one of.
    // Clone, Copy: one byte, as `bitflags` asks for in the constants.
    #[derive(Clone, Copy, Debug)]
    pub struct Elements: u8 {
        const NORMAL = 1 << 0;
        const DIFFUSE = 1 << 1;
        const SPECULAR = 1 << 2;
        const POINT_SIZE = 1 << 3;
        const INDICES = 1 << 4;
    }
}

/// The elements of a vertex declaration.
#[derive(Debug)]
pub struct Layout {
    /// Whether the position is in screen space, with the reciprocal of `w`.
    pub is_screen: bool,
    pub elements: Elements,
    /// Components of the blend weights.
    pub weights: u8,
    /// Components of each coordinate set, which the vertex has from the first on.
    pub sets: Vec<u8>,
}

/// The elements of one vertex; the ones its layout lacks have no meaning.
pub struct Vertex {
    pub position: [f32; 4],
    pub normal: [f32; 3],
    pub colors: [[f32; 4]; 2],
    pub sets: [[f32; 4]; STAGES],
    pub weights: [f32; 4],
    pub indices: [u8; 4],
    pub point_size: f32,
}

#[derive(Debug)]
pub struct Light {
    /// `D3DLIGHT_POINT`, `D3DLIGHT_SPOT` or `D3DLIGHT_DIRECTIONAL`.
    pub kind: u32,
    pub diffuse: [f32; 4],
    pub specular: [f32; 4],
    pub ambient: [f32; 4],
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub range: f32,
    pub falloff: f32,
    pub attenuation: [f32; 3],
    pub theta: f32,
    pub phi: f32,
}

#[derive(Debug)]
pub struct Material {
    pub diffuse: [f32; 4],
    pub ambient: [f32; 4],
    pub specular: [f32; 4],
    pub emissive: [f32; 4],
    pub power: f32,
}

/// `D3DRS_*MATERIALSOURCE` of each colour of the material.
#[derive(Debug)]
pub struct Sources {
    pub diffuse: u32,
    pub ambient: u32,
    pub specular: u32,
    pub emissive: u32,
}

bitflags::bitflags! {
    /// The lighting states that are on or off.
    #[derive(Debug)]
    pub struct LightingFlags: u8 {
        /// `D3DRS_SPECULARENABLE`.
        const SPECULAR = 1 << 0;
    }
}

/// The lighting states, where `D3DRS_LIGHTING` is on.
#[derive(Debug)]
pub struct Lighting {
    /// `D3DRS_AMBIENT`.
    pub ambient: u32,
    pub material: Material,
    /// The sources in force with `D3DRS_COLORVERTEX`.
    pub sources: Option<Sources>,
    pub flags: LightingFlags,
    pub lights: Vec<Light>,
}

/// Fog as the vertex sees it.
#[derive(Debug)]
pub struct Fog {
    /// `D3DRS_FOGVERTEXMODE`.
    pub mode: u32,
    pub is_ranged: bool,
    pub start: f32,
    pub end: f32,
    pub density: f32,
}

/// `D3DTSS_TEXCOORDINDEX`, `D3DTSS_TEXTURETRANSFORMFLAGS` and the matrix of a stage.
#[derive(Debug)]
pub struct Coordinate {
    pub index: u32,
    pub flags: u32,
    pub matrix: Matrix,
}

/// The sizes of a point and how they change with the distance.
#[derive(Debug)]
pub struct Point {
    pub size: f32,
    pub smallest: f32,
    pub largest: f32,
    /// `D3DRS_POINTSCALE_A` to `_C`, where `D3DRS_POINTSCALEENABLE` is on.
    pub scale: Option<[f32; 3]>,
}

#[derive(Debug)]
pub struct State {
    pub world: Vec<Matrix>,
    pub view: Matrix,
    pub projection: Matrix,
    /// Left, top, width and height.
    pub viewport: [f32; 4],
    /// Matrices of a blended vertex; `None` without `D3DRS_VERTEXBLEND`.
    pub blend: Option<u8>,
    pub flags: Flags,
    pub lighting: Option<Lighting>,
    pub fog: Option<Fog>,
    pub coordinates: [Coordinate; STAGES],
    pub point: Point,
    pub planes: Vec<[f32; 4]>,
    pub depth_bias: f32,
}

bitflags::bitflags! {
    /// The states of the transform that are on or off.
    #[derive(Debug)]
    pub struct Flags: u8 {
        /// The vertex names its matrices.
        const INDEXED = 1 << 0;
        /// `D3DRS_NORMALIZENORMALS`.
        const NORMALIZES = 1 << 1;
        /// `D3DRS_LOCALVIEWER`.
        const LOCAL_VIEWER = 1 << 2;
    }
}

/// What the pipeline returns for a vertex.
pub struct Output {
    /// The place in the viewport, from its left upper corner, in pixels.
    pub place: [Number; 2],
    /// The depth before and after the bias.
    pub depth: [Number; 2],
    /// `w` of the clip position.
    pub w: Number,
    pub colors: [Row; 2],
    pub coordinates: [Row; STAGES],
    /// The part of the colour that fog leaves; `None` without vertex fog.
    pub fog: Option<Number>,
    pub point_size: Number,
    /// Whether every clip plane keeps the vertex.
    pub is_kept: Truth,
    /// How far the vertex is on the kept side of each clip plane.
    pub sides: Vec<Number>,
}

/// A `D3DCOLOR` as red, green, blue and alpha.
pub fn color(value: u32) -> Row {
    let [blue, green, red, alpha] = value.to_le_bytes();
    [red, green, blue, alpha].map(|lane| Number::from(f32::from(lane)) / Number::exact(255.0))
}

fn transform<const N: usize>(vector: [Number; N], matrix: &Matrix) -> Row {
    std::array::from_fn(|column| {
        dot(
            vector,
            std::array::from_fn(|line| matrix[line][column].into()),
        )
    })
}

/// The position and the normal of a vertex before the projection.
struct Placed {
    world: Row,
    eye: Row,
    normal: Vector,
}

/// Run the pipeline.
pub fn run(state: &State, layout: &Layout, vertex: &Vertex) -> Output {
    if layout.is_screen {
        return screen(state, layout, vertex);
    }
    let placed = place(state, layout, vertex);
    let clip = transform(placed.eye, &state.projection);
    let [x, y, z, w] = clip;
    let half = Number::exact(0.5);
    let [_, _, width, height] = state.viewport.map(Number::from);
    let is_in_front = Number::ZERO.less(w) == Truth::Yes;
    let ratio = |lane: Number| {
        if is_in_front {
            lane / w
        } else {
            Number::UNKNOWN
        }
    };
    // The pixel centres of D3D9 are at whole numbers.
    let place = [
        (ratio(x) * half + half) * width + half,
        (half - ratio(y) * half) * height + half,
    ];
    let depth = ratio(z);
    let distance = length(xyz(placed.eye));
    let sides = state
        .planes
        .iter()
        .map(|plane| dot(placed.world, row(*plane)));
    let sides: Vec<_> = sides.collect();
    let kept = sides.iter().map(|side| {
        // The renderer goes back to world space through the inverse of the view.
        let side = side.widened(side.error.mul_add(63.0, 1e-4));
        side.less(Number::ZERO).not()
    });
    Output {
        place,
        depth: [depth, biased(depth, state.depth_bias)],
        w,
        colors: colors(state, layout, vertex, &placed),
        coordinates: std::array::from_fn(|stage| coordinate(state, stage, layout, vertex, &placed)),
        fog: state.fog.as_ref().and_then(|fog| {
            if fog.mode == D3DFOG_NONE {
                return supplied_fog(layout, vertex);
            }
            let distance = if fog.is_ranged {
                distance
            } else {
                placed.eye[2].abs()
            };
            Some(fog_factor(fog, distance))
        }),
        point_size: point_size(state, layout, vertex, distance),
        is_kept: kept.fold(Truth::Yes, Truth::and),
        sides,
    }
}

/// A vertex in screen space skips the transforms, the lights and the clip planes.
fn screen(state: &State, layout: &Layout, vertex: &Vertex) -> Output {
    let [x, y, z, reciprocal] = row(vertex.position);
    let [left, top, _, _] = state.viewport.map(Number::from);
    let half = Number::exact(0.5);
    let w = Number::ONE / reciprocal;
    // The depth is multiplied by `w`, and the rasterizer divides it again.
    let depth = z * w / w;
    let coordinates = std::array::from_fn(|stage| {
        let set = usize::from(state.coordinates[stage].index.to_le_bytes()[0]).min(STAGES - 1);
        let mut value = set_of(layout, vertex, set, Number::ZERO);
        if layout.sets.get(set).is_some_and(|&size| size < 4) {
            value[3] = Number::ONE;
        }
        value
    });
    Output {
        place: [x - left + half, y - top + half],
        depth: [depth, biased(depth, state.depth_bias)],
        w,
        colors: vertex_colors(layout, vertex),
        coordinates,
        fog: state
            .fog
            .as_ref()
            .and_then(|_| supplied_fog(layout, vertex)),
        point_size: point_size(state, layout, vertex, Number::ZERO),
        is_kept: Truth::Yes,
        sides: Vec::new(),
    }
}

/// A depth with its bias, which moves it across neither end of the range.
fn biased(depth: Number, bias: f32) -> Number {
    let moved = depth + bias.into();
    let is_inside = depth.less(Number::ZERO).not();
    let is_inside = is_inside.and(Number::ONE.less(depth).not());
    is_inside.choose(moved.saturate(), moved)
}

fn place(state: &State, layout: &Layout, vertex: &Vertex) -> Placed {
    let [x, y, z, _] = row(vertex.position);
    let position = [x, y, z, Number::ONE];
    let normal = vector(vertex.normal);
    let mut result = Placed {
        world: [Number::ZERO; 4],
        eye: [Number::ZERO; 4],
        normal: [Number::ZERO; 3],
    };
    match state.blend {
        None => {
            result.world = transform(position, &state.world[0]);
            result.eye = transform(result.world, &state.view);
            if layout.elements.contains(Elements::NORMAL) {
                result.normal = inverse_normal(&state.world[0], &state.view, normal);
            }
        }
        Some(count) => {
            let count = usize::from(count);
            let mut last = Number::ONE;
            for bone in 0..count {
                let weight = if bone + 1 < count {
                    vertex.weights[bone].into()
                } else {
                    last
                };
                last = last - weight;
                let matrix = if state.flags.contains(Flags::INDEXED) {
                    usize::from(vertex.indices[bone])
                } else {
                    bone
                };
                let world = &state.world[matrix];
                let part = transform(position, world);
                result.world = each(result.world, scale(part, weight), |a, b| a + b);
                let part = transform(part, &state.view);
                result.eye = each(result.eye, scale(part, weight), |a, b| a + b);
                if layout.elements.contains(Elements::NORMAL) {
                    let part = scale(blended_normal(world, &state.view, normal), weight);
                    result.normal = each(result.normal, part, |a, b| a + b);
                }
            }
        }
    }
    if state.flags.contains(Flags::NORMALIZES) {
        result.normal = normalize(result.normal);
    }
    result
}

/// The part of a bone in the normal of a blended vertex, before its weight.
///
/// The renderer keeps to the upper block of the matrix, where D3D9 has its
/// transposed inverse. The table of exceptions has a line for it.
fn blended_normal(world: &Matrix, view: &Matrix, normal: Vector) -> Vector {
    xyz(transform(transform(normal, world), view))
}

/// The normal through the transposed inverse of the matrix into eye space.
///
/// A matrix without an inverse leaves the normal as it is.
pub fn inverse_normal(world: &Matrix, view: &Matrix, normal: Vector) -> Vector {
    let whole: [Row; 4] = std::array::from_fn(|line| transform(row(world[line]), view));
    let determinant = dot(
        whole[0],
        std::array::from_fn(|column| cofactor(&whole, 0, column)),
    );
    // The inverse has the cofactors of a line in a column, and its transpose has them in a line.
    let inverse = std::array::from_fn(|column| {
        let cofactors = std::array::from_fn(|line| cofactor(&whole, line, column));
        dot(normal, cofactors) / determinant
    });
    // Both of Microsoft's devices invert however small the determinant is. Where
    // rounding decides whether it is zero, so does the precision of the device.
    match determinant.is_zero() {
        Truth::Yes => normal,
        Truth::No => inverse,
        Truth::Open => [Number::UNKNOWN; 3],
    }
}

/// The determinant without a line and a column, with its sign.
fn cofactor(matrix: &[Row; 4], line: usize, column: usize) -> Number {
    let others = |without: usize| {
        let mut rest = (0..4).filter(move |&at| at != without);
        std::array::from_fn::<_, 3, _>(|_| rest.next().unwrap_or(0))
    };
    let lines = others(line);
    let [a, b, c] = others(column);
    let at = |line: usize, column: usize| matrix[lines[line]][column];
    let minor =
        |first: usize, second: usize| at(1, first) * at(2, second) - at(1, second) * at(2, first);
    let value = at(0, a) * minor(b, c) - at(0, b) * minor(a, c) + at(0, c) * minor(a, b);
    if (line + column).is_multiple_of(2) {
        value
    } else {
        -value
    }
}

/// The colours of the vertex: white and black where it has none.
fn raw_colors(layout: &Layout, vertex: &Vertex) -> [Row; 2] {
    let default = [Number::ONE, Number::ZERO];
    std::array::from_fn(|index| {
        if layout.elements.contains(COLORS[index]) {
            row(vertex.colors[index])
        } else {
            [default[index]; 4]
        }
    })
}

/// The colours of a vertex without lighting, in the range of an interpolated colour.
fn vertex_colors(layout: &Layout, vertex: &Vertex) -> [Row; 2] {
    raw_colors(layout, vertex).map(|color| color.map(Number::saturate))
}

fn colors(state: &State, layout: &Layout, vertex: &Vertex, placed: &Placed) -> [Row; 2] {
    let Some(lighting) = &state.lighting else {
        return vertex_colors(layout, vertex);
    };
    let material = &lighting.material;
    let pick = |source: fn(&Sources) -> u32, own: [f32; 4]| {
        let source = lighting.sources.as_ref().map(source);
        let given = raw_colors(layout, vertex);
        match source {
            Some(D3DMCS_COLOR1) if layout.elements.contains(Elements::DIFFUSE) => given[0],
            Some(D3DMCS_COLOR2) if layout.elements.contains(Elements::SPECULAR) => given[1],
            _ => row(own),
        }
    };
    let diffuse = pick(|sources| sources.diffuse, material.diffuse);
    let ambient = pick(|sources| sources.ambient, material.ambient);
    let specular = pick(|sources| sources.specular, material.specular);
    let emissive = pick(|sources| sources.emissive, material.emissive);

    let mut sum = Sum {
        ambient: xyz(color(lighting.ambient)),
        diffuse: [Number::ZERO; 3],
        specular: [Number::ZERO; 3],
        endless: std::array::from_fn(|_| Endless::None),
    };
    for light in &lighting.lights {
        shine(state, layout, lighting, placed, light, &mut sum);
    }
    let lit: Vector = std::array::from_fn(|lane| {
        ambient[lane] * sum.ambient[lane] + diffuse[lane] * sum.diffuse[lane] + emissive[lane]
    });
    let [red, green, blue] = lit;
    let mut result = vertex_colors(layout, vertex);
    result[0] = [red, green, blue, diffuse[3]].map(Number::saturate);
    if lighting.flags.contains(LightingFlags::SPECULAR) {
        let lit = |lane: usize| sum.endless[lane].reflect(specular[lane], sum.specular[lane]);
        // As the diffuse one, the colour has the alpha of the material.
        result[1] = [lit(0), lit(1), lit(2), specular[3].saturate()];
    }
    result
}

/// The light that reaches a vertex.
struct Sum {
    ambient: Vector,
    diffuse: Vector,
    /// The highlights that are not endless.
    specular: Vector,
    endless: [Endless; 3],
}

/// The highlights of a lane that are too large for the renderer to add up.
///
/// One of them outweighs every ordinary number, so while they agree in their
/// sign the sum has it too, which decides the limited colour.
enum Endless {
    None,
    /// All have one sign and count for at least this much.
    Agree {
        is_positive: bool,
        least: f64,
    },
    /// Two of them have opposite signs.
    Disagree,
}

impl Endless {
    /// Add a highlight of at least `least` in a light colour.
    fn add(&mut self, color: f32, least: f64) {
        // No light of a colour is no light, however bright the others are.
        if color == 0.0 {
            return;
        }
        let own = color > 0.0;
        let size = f64::from(color).abs() * least;
        *self = match *self {
            Self::None => Self::Agree {
                is_positive: own,
                least: size,
            },
            Self::Agree { is_positive, least } if is_positive == own => Self::Agree {
                is_positive,
                least: least.max(size),
            },
            _ => Self::Disagree,
        };
    }

    /// The limited product of the sum with a material colour; `rest` is the ordinary part.
    fn reflect(&self, material: Number, rest: Number) -> Number {
        let (is_positive, least) = match *self {
            Self::None => return (material * rest).saturate(),
            Self::Disagree => return Number::UNKNOWN,
            Self::Agree { is_positive, least } => (is_positive, least),
        };
        if material.is_zero() == Truth::Yes {
            return Number::ZERO;
        }
        let size = material.low().abs().min(material.high().abs());
        let left = least - rest.value.abs() - rest.error;
        let is_decided = material.is_zero() == Truth::No && left * size > 1e6;
        if !rest.is_known() || !is_decided {
            return Number::UNKNOWN;
        }
        Truth::from((material.value > 0.0) == is_positive).number()
    }
}

fn shine(
    state: &State,
    layout: &Layout,
    lighting: &Lighting,
    placed: &Placed,
    light: &Light,
    sum: &mut Sum,
) {
    let axis = {
        let [x, y, z] = vector(light.direction);
        normalize(xyz(transform([x, y, z, Number::ZERO], &state.view)))
    };
    let eye = xyz(placed.eye);
    let (toward, strength) = if light.kind == D3DLIGHT_DIRECTIONAL {
        (axis.map(|lane| -lane), Number::ONE)
    } else {
        let [x, y, z] = vector(light.position);
        let position = xyz(transform([x, y, z, Number::ONE], &state.view));
        let offset = each(position, eye, |a, b| a - b);
        let toward = normalize(offset);
        let distance = length(offset);
        let powers = [Number::ONE, distance, dot(offset, offset)];
        let mut strength = Number::ONE / dot(powers, vector(light.attenuation));
        if light.kind == D3DLIGHT_SPOT {
            strength = cone(light, -dot(toward, axis)) * strength;
        }
        let range = Number::from(light.range).min(Number::exact(LONGEST_RANGE));
        let is_near = range.less(distance).not();
        (toward, is_near.choose(strength, Number::ZERO))
    };
    add(&mut sum.ambient, light.ambient, strength);
    if !layout.elements.contains(Elements::NORMAL) {
        return;
    }
    let slope = dot(toward, placed.normal);
    // A normal longer than one makes the light stronger.
    add(
        &mut sum.diffuse,
        light.diffuse,
        slope.max(Number::ZERO) * strength,
    );
    if !lighting.flags.contains(LightingFlags::SPECULAR) {
        return;
    }
    let viewer = sight(state, placed).map(|lane| -lane);
    let half = normalize(each(toward, viewer, |a, b| a + b));
    let angle = dot(placed.normal, half);
    let is_seen = Number::ZERO.less(slope).and(Number::ZERO.less(angle));
    if is_seen == Truth::No || strength.is_zero() == Truth::Yes {
        return;
    }
    let arriving = angle.pow(lighting.material.power.into()) * strength;
    if arriving.is_known() && arriving.high() <= BRIGHTEST {
        let arriving = is_seen.choose(arriving, Number::ZERO);
        add(&mut sum.specular, light.specular, arriving);
        return;
    }
    // What the renderer counts at least, by the lowest numbers rounding allows.
    let power = f64::from(lighting.material.power);
    let lowest = angle.low().max(0.0).powf(power).min(f32::MAX.into());
    let least = (lowest * strength.low()).min(BRIGHTEST) * 0.9;
    let is_endless = is_seen == Truth::Yes && strength.is_known() && least > 1e20;
    for (lane, color) in light.specular.into_iter().take(3).enumerate() {
        if is_endless {
            sum.endless[lane].add(color, least);
        } else {
            sum.specular[lane] = Number::UNKNOWN;
        }
    }
}

fn add<const N: usize>(sum: &mut [Number; N], color: [f32; 4], strength: Number) {
    for (sum, lane) in sum.iter_mut().zip(color) {
        *sum = *sum + Number::from(lane) * strength;
    }
}

/// What a spot light sends in a direction by the cosine of its angle to the axis.
fn cone(light: &Light, angle: Number) -> Number {
    let [inner, outer] = [light.theta, light.phi].map(|angle| {
        let value = (f64::from(angle) / 2.0).cos();
        // The renderer takes the cosine from a short polynomial.
        Number::new(value, 2e-6)
    });
    let part = (angle - outer) / (inner - outer);
    // A falloff of zero is a cone of one strength.
    let falloff = Number::exact(f64::from(light.falloff).max(1e-6));
    let outside = outer.less(angle).not();
    let inside = inner.less(angle);
    let between = part.saturate().pow(falloff);
    outside.choose(Number::ZERO, inside.choose(Number::ONE, between))
}

/// The direction in which the viewer sees a vertex.
///
/// Without `D3DRS_LOCALVIEWER` the viewer is infinitely far away. The text
/// names the highlights alone, and both devices reflect by it too.
fn sight(state: &State, placed: &Placed) -> Vector {
    if state.flags.contains(Flags::LOCAL_VIEWER) {
        normalize(xyz(placed.eye))
    } else {
        vector([0.0, 0.0, 1.0])
    }
}

/// A coordinate set of the vertex, whose missing lanes are zero but the first of them.
fn set_of(layout: &Layout, vertex: &Vertex, set: usize, first_missing: Number) -> Row {
    let Some(&size) = layout.sets.get(set) else {
        return [Number::ZERO; 4];
    };
    std::array::from_fn(|lane| match lane.cmp(&size.into()) {
        std::cmp::Ordering::Less => vertex.sets[set][lane].into(),
        std::cmp::Ordering::Equal => first_missing,
        std::cmp::Ordering::Greater => Number::ZERO,
    })
}

/// The coordinate of a stage: picked or generated, then through the texture matrix.
fn coordinate(
    state: &State,
    index: usize,
    layout: &Layout,
    vertex: &Vertex,
    placed: &Placed,
) -> Row {
    let own = &state.coordinates[index];
    let count = own.flags & !D3DTTFF_PROJECTED;
    let is_transformed = (2..=4).contains(&count);
    let first_missing = if is_transformed {
        Number::ONE
    } else {
        Number::ZERO
    };
    let reflected = || {
        let toward = sight(state, placed);
        let twice = dot(placed.normal, toward) * Number::exact(2.0);
        each(toward, scale(placed.normal, twice), |a, b| a - b)
    };
    let set = usize::from(own.index.to_le_bytes()[0]).min(STAGES - 1);
    let generated = match own.index & 0xFFFF_0000 {
        D3DTSS_TCI_CAMERASPACENORMAL => Some(placed.normal),
        D3DTSS_TCI_CAMERASPACEPOSITION => Some(xyz(placed.eye)),
        D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR => Some(reflected()),
        D3DTSS_TCI_SPHEREMAP => {
            let [x, y, z] = reflected();
            let half = Number::exact(0.5);
            let size = length([x, y, z - Number::ONE]) * Number::exact(2.0);
            // Straight ahead the formula has no number. Both devices give the middle of the
            // map to a vertex without a normal, and differ about one with such a normal.
            let is_middle = !layout.elements.contains(Elements::NORMAL)
                && !state.flags.contains(Flags::LOCAL_VIEWER);
            let place = |lane: Number| if is_middle { half } else { lane / size + half };
            return project(own, [place(x), place(y), first_missing, Number::ZERO], 2);
        }
        _ => None,
    };
    let (source, size) = match generated {
        Some([x, y, z]) => ([x, y, z, first_missing], 3),
        None if set >= layout.sets.len() => return [Number::ZERO; 4],
        None => (
            set_of(layout, vertex, set, first_missing),
            layout.sets[set].into(),
        ),
    };
    project(own, source, size)
}

/// A coordinate with its lanes through the texture matrix, and the divisor of a projected one.
fn project(stage: &Coordinate, source: Row, size: usize) -> Row {
    let count = stage.flags & !D3DTTFF_PROJECTED;
    let is_transformed = (2..=4).contains(&count);
    let is_projected = stage.flags & D3DTTFF_PROJECTED != 0;
    if !is_transformed {
        let mut result = source;
        if is_projected {
            result[3] = source[size - 1];
        }
        return result;
    }
    let count = usize::try_from(count).expect("at most four");
    let mut result = transform(source, &stage.matrix);
    let divisor = result[count - 1];
    result[count..].fill(Number::ZERO);
    if is_projected {
        result[3] = divisor;
    }
    result
}

/// The part of the colour that fog of a distance leaves.
fn fog_factor(fog: &Fog, distance: Number) -> Number {
    if fog.mode == D3DFOG_LINEAR && fog.start.total_cmp(&fog.end).is_eq() {
        // Fog that starts where it ends covers every vertex.
        return Number::ZERO;
    }
    fog_at(fog.mode, fog.range(), distance)
}

impl Fog {
    /// The start, the end and the density.
    pub fn range(&self) -> [Number; 3] {
        [self.start, self.end, self.density].map(Number::from)
    }
}

/// Without a mode the application supplies the factor in the alpha of the specular colour.
fn supplied_fog(layout: &Layout, vertex: &Vertex) -> Option<Number> {
    let has_factor = layout.elements.contains(Elements::SPECULAR);
    has_factor.then(|| vertex.colors[1][3].into())
}

/// The size of a point in pixels.
fn point_size(state: &State, layout: &Layout, vertex: &Vertex, distance: Number) -> Number {
    let point = &state.point;
    let size = Number::from(if layout.elements.contains(Elements::POINT_SIZE) {
        vertex.point_size
    } else {
        point.size
    });
    let factors = point.scale.filter(|_| !layout.is_screen);
    let scaled = factors.map_or(size, |factors| {
        let powers = [Number::ONE, distance, distance * distance];
        let height = Number::from(state.viewport[3]);
        size * height / dot(vector(factors), powers).sqrt()
    });
    scaled.clamp(point.smallest.into(), point.largest.into())
}
