//! Holds what a device drew for a fixed-function state against the interpreter.

use super::{
    super::{
        super::{
            image::VERTEX_BYTES,
            scene::{COLUMNS, POINT_FIELD, POINTS, is_apart},
        },
        Judgement, Place, interpolated, is_clear,
        number::{Number, Truth, length},
    },
    pixel::{self, Pixel},
    vertex::{self, IDENTITY, Layout, STAGES, Vertex, inverse_normal},
};

/// Width and height of the pixels one vertex has.
pub const TILE: usize = COLUMNS;
/// Tiles across and down a target.
pub const TILES: usize = POINT_FIELD / TILE;
/// Vertices of a draw.
pub const VERTICES: usize = POINTS;

pub fn of_vertex(output: &str, vertex: usize) -> Place {
    Place {
        output: output.to_owned(),
        spot: format!("vertex {vertex}"),
    }
}

fn of_pixel(output: &str, pixel: usize) -> Place {
    Place {
        output: output.to_owned(),
        spot: format!("pixel {pixel}"),
    }
}

/// Judge whether something is drawn.
fn judge_drawn(judgement: &mut Judgement, place: Place, expected: Truth, is_drawn: bool) {
    match expected {
        Truth::Open => judgement.open += 1,
        _ if (expected == Truth::Yes) == is_drawn => judgement.judged += 1,
        _ => judgement.fail(place, &format!("drawn {is_drawn}")),
    }
}

/// Whether a clip plane passes so close to a vertex that it may cut through its pixel.
fn is_cut(state: &vertex::State, expected: &vertex::Output) -> bool {
    let [_, _, width, height] = state.viewport;
    let pixels = [
        width * state.projection[0][0],
        height * state.projection[1][1],
    ];
    let pixel = expected.w * Number::from(3.0 / pixels[0].min(pixels[1]));
    state
        .planes
        .iter()
        .zip(&expected.sides)
        .any(|(plane, side)| {
            let [x, y, z, _] = plane.map(Number::from);
            let slope = length(inverse_normal(&IDENTITY, &state.view, [x, y, z]));
            side.abs().less(slope * pixel) != Truth::No
        })
}

/// Judge whether a vertex passes the clip planes.
pub fn judge_clip(
    judgement: &mut Judgement,
    state: &vertex::State,
    expected: &vertex::Output,
    tile: usize,
    is_drawn: bool,
) {
    let [_, _, width, height] = state.viewport;
    // Only a point whose centre is safely in the viewport is certain to be drawn.
    let is_inside = [(expected.place[0], width), (expected.place[1], height)]
        .iter()
        .all(|&(place, size)| {
            let margin = Number::from(size * 0.01);
            margin.less(place) == Truth::Yes
                && place.less(Number::from(size) - margin) == Truth::Yes
        });
    if is_inside && Number::ZERO.less(expected.w) == Truth::Yes && !is_cut(state, expected) {
        judge_drawn(
            judgement,
            of_vertex("clip", tile),
            expected.is_kept,
            is_drawn,
        );
    }
}

/// Judge the varyings of a vertex, which `shown` gives by their names if it is drawn.
pub fn judge_vertex(
    judgement: &mut Judgement,
    expected: &vertex::Output,
    tile: usize,
    shown: impl Fn(&str) -> Option<[f32; 4]>,
) {
    let Some([depth, w, ..]) = shown("position") else {
        return;
    };
    let result = |name: &str| shown(name).expect("a drawn point");
    let coordinates = expected.coordinates.iter().enumerate();
    let coordinates = coordinates.map(|(stage, row)| (format!("texcoord{stage}"), row));
    let colors = expected.colors.iter().enumerate();
    let colors = colors.map(|(index, row)| (format!("color{index}"), row));
    for (name, row) in coordinates.chain(colors) {
        judgement.row(&|| of_vertex(&name, tile), *row, result(&name));
    }
    let mut number = |what: &str, expected, result| {
        judgement.number(|| of_vertex(what, tile), expected, result);
    };
    number("fog", expected.fog.unwrap_or(Number::ONE), result("fog")[0]);
    number("fog depth", expected.depth[0], result("fog_z")[0]);
    let is_in_range =
        |depth: Number| Number::ZERO.less(depth).and(depth.less(Number::ONE)) == Truth::Yes;
    if is_in_range(expected.depth[1]) {
        number("depth", expected.depth[1], depth);
    }
    number("w", Number::ONE / expected.w, w);
}

/// What the vertices hand to a pixel, in single precision.
pub struct Given {
    pub colors: [[f32; 4]; 2],
    pub coordinates: [[f32; 4]; STAGES],
    pub fog: f32,
    pub depth: f32,
    pub w: f32,
}

impl Given {
    pub fn attributes(&self) -> Vec<f32> {
        let mut rows = [[0.0; 4]; VERTEX_BYTES / 16];
        rows[0] = [0.0, 0.0, self.depth * self.w, self.w];
        rows[1..=STAGES].copy_from_slice(&self.coordinates);
        rows[9..11].copy_from_slice(&self.colors);
        rows[11] = [self.fog; 4];
        rows.as_flattened().to_vec()
    }

    /// The numbers after the interpolation, which divides by `w` and multiplies again.
    pub fn pixel(&self, sprite: Option<[Number; 2]>) -> Pixel {
        let coordinates = sprite.map_or_else(
            || self.coordinates.map(interpolated),
            |[x, y]| [[x, y, Number::ZERO, Number::ZERO]; STAGES],
        );
        let [fog, depth, w, _] = interpolated([self.fog, self.depth, self.w, 0.0]);
        Pixel {
            colors: self.colors.map(interpolated),
            coordinates,
            fog,
            depth,
            w,
        }
    }
}

/// Judge a pixel by what a device has shown of it.
pub fn judge_pixel(
    judgement: &mut Judgement,
    state: &pixel::State,
    number: usize,
    pixel: &Pixel,
    shown: [f32; 4],
) {
    let (is_kept, color) = pixel::run(state, pixel);
    if shown.into_iter().all(is_apart) {
        judgement.apart += shown.len();
        return;
    }
    let is_drawn = !is_clear(shown);
    judge_drawn(judgement, of_pixel("test", number), is_kept, is_drawn);
    if is_drawn {
        judgement.row(&|| of_pixel("color", number), color, shown);
    }
}

/// The attributes of a vertex as the input assembler delivers them.
pub fn attributes(layout: &Layout, vertex: &Vertex) -> Vec<f32> {
    // A lane the vertex has not is zero, and one in the last place.
    let padded = |value: [f32; 4], size: u8| {
        let mut result = [0.0, 0.0, 0.0, 1.0];
        result[..size.into()].copy_from_slice(&value[..size.into()]);
        result
    };
    let [x, y, z] = vertex.normal;
    let mut rows = [[1e6; 4]; VERTEX_BYTES / 16];
    rows[0] = vertex.position;
    rows[1] = [x, y, z, 1.0];
    rows[2..4].copy_from_slice(&vertex.colors);
    for (set, &size) in layout.sets.iter().enumerate() {
        rows[4 + set] = padded(vertex.sets[set], size);
    }
    rows[12] = padded(vertex.weights, layout.weights);
    rows[13] = vertex.indices.map(f32::from);
    rows[14] = [vertex.point_size, 0.0, 0.0, 1.0];
    rows.as_flattened().to_vec()
}

/// The first pixel of a tile that shows what `is_wanted`.
pub fn find_pixel(tile: usize, is_wanted: impl Fn(usize) -> bool) -> Option<usize> {
    let corner = tile / TILES * TILE * TILES * TILE + tile % TILES * TILE;
    let mut places = (0..TILE).flat_map(|line| (0..TILE).map(move |column| [column, line]));
    places.find_map(|[column, line]| {
        let at = corner + line * TILES * TILE + column;
        is_wanted(at).then_some(at)
    })
}
