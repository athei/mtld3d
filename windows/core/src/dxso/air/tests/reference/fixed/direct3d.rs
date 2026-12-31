//! Draws the fixed-function pipeline on the two devices of Microsoft.
//!
//! The states are the calls the renderer gets on macOS, but for what the
//! devices differ about: [`drawable_pixel`] replaces that, so that two habits
//! do not meet by chance. The table of exceptions has a line for each. A
//! vertex is a point in a viewport of its own, [`TILE`] pixels wide.

use mtld3d_types::{
    D3DDECL_END, D3DDECLMETHOD_DEFAULT, D3DDECLTYPE_D3DCOLOR, D3DDECLTYPE_FLOAT1,
    D3DDECLTYPE_FLOAT3, D3DDECLTYPE_FLOAT4, D3DDECLTYPE_UBYTE4, D3DFOG_LINEAR,
    D3DRS_CLIPPLANEENABLE, D3DRS_FOGCOLOR, D3DRS_FOGENABLE, D3DRS_FOGEND, D3DRS_FOGSTART,
    D3DRS_FOGTABLEMODE, D3DRS_POINTSIZE, D3DRS_POINTSIZE_MAX, D3DRS_POINTSIZE_MIN,
    D3DRS_POINTSPRITEENABLE, D3DTA_ALPHAREPLICATE, D3DTA_CURRENT, D3DTA_SELECTMASK, D3DTA_TEMP,
    D3DTA_TEXTURE, D3DTOP_BLENDTEXTUREALPHA, D3DTOP_BLENDTEXTUREALPHAPM, D3DTOP_DISABLE,
    D3DTOP_MODULATE, D3DTOP_SELECTARG1, D3DTSS_COLOROP, D3DTSS_TCI_CAMERASPACEPOSITION,
    D3DTSS_TCI_SPHEREMAP, D3DTTFF_PROJECTED, D3DVERTEXELEMENT9,
};

use super::{
    super::{
        super::{
            image::{Image, VERTEX_BYTES, number},
            program::{MOV, Program, Reg, a, c, oc, od, ot, raster, v},
            scene::{APART, COLORS, Devices, Draw, Inputs, PIXEL_SIZE, eight_bits, is_apart},
        },
        Judgement, is_clear,
        number::{Number, Truth},
    },
    calls::{self, Call},
    draws::{
        Given, TILE, TILES, VERTICES, attributes, find_pixel, judge_clip, judge_pixel,
        judge_vertex, of_vertex,
    },
    pixel::{self, Flags, Operation, Stage, StageFlags, Texture},
    vertex::{self, Elements, Layout, Matrix, STAGES, Vertex},
};
use crate::dxso::{DeclUsage, air::Emitter};

/// Floats of a vertex.
const FLOATS: usize = VERTEX_BYTES / 4;
/// The rows of a vertex: its position, the coordinates, the colours and the fog.
const ROWS: u32 = 12;
/// The size of a point that shows its vertex.
const SIZE: f32 = 8.0;
/// World matrices a vertex can name on both devices, by `MaxVertexBlendMatrixIndex`.
const MATRICES: u8 = 9;
/// How far the place of a point may be off, in pixels.
const PLACING: f64 = 0.01;
/// The `w` at which nothing is left of a colour in the fog that shows it.
const FARTHEST: f32 = 100.0;

/// How far the colours of the devices are apart, as the reference rasterizer has 8 bits of them.
const COLOR_STEP: f32 = 0.6 / 255.0;
/// How far the coordinates of a point of [`SIZE`] pixels are apart, which has 16 places a pixel.
const PLACE_STEP: f32 = 1.2 / (16.0 * SIZE);
/// The clip coordinates of a pixel, whose centre D3D9 has at its first corner.
fn place([column, line]: [f32; 2]) -> [f32; 2] {
    let half = number(PIXEL_SIZE) / 2.0;
    [column / half - 1.0, 1.0 - line / half]
}

/// A vertex shader that hands the rows of its vertex to the pixel.
fn feeding() -> Program {
    let start = Program::vertex(2).declare(DeclUsage::Position, 0, v(0).all());
    let start = (1..ROWS).fold(start, |program, row| {
        program.declare(DeclUsage::Texcoord, row - 1, v(row).all())
    });
    let outputs = std::iter::once(raster(0)).chain((0..8).map(ot));
    let outputs = outputs.chain([od(0), od(1), raster(1)]);
    // The fog is the one lane of its register, so the source names one too.
    let source = |row| {
        if row + 1 == ROWS {
            v(row).lane(0)
        } else {
            v(row).read()
        }
    };
    (0..).zip(outputs).fold(start, |program, (row, to)| {
        program.op(MOV, to.all(), &[source(row)])
    })
}

fn element(row: u32, kind: u8, usage: DeclUsage, index: u8) -> D3DVERTEXELEMENT9 {
    D3DVERTEXELEMENT9 {
        stream: 0,
        offset: u16::try_from(row * 16).expect("a small vertex"),
        type_: kind,
        method: D3DDECLMETHOD_DEFAULT,
        usage: usage as u8,
        usage_index: index,
    }
}

/// An operation that keeps what the stage before returned.
const fn kept() -> Operation {
    Operation {
        op: D3DTOP_SELECTARG1,
        arguments: [D3DTA_CURRENT; 3],
    }
}

/// Whether a stage without a texture needs one, as the devices differ about what it reads.
fn needs_texture(stage: &Stage) -> bool {
    let names = |argument: u32| argument & D3DTA_SELECTMASK == D3DTA_TEXTURE;
    let blends = [D3DTOP_BLENDTEXTUREALPHA, D3DTOP_BLENDTEXTUREALPHAPM];
    stage.is_bump()
        || stage.color.read().chain(stage.alpha.read()).any(names)
        || [stage.color.op, stage.alpha.op]
            .iter()
            .any(|op| blends.contains(op))
}

/// A state of the pixel stage without what D3D9 does not have and what the devices differ about.
///
/// A depth texture and Fetch4 are no part of D3D9, so a stage with one has the
/// texture it is made from. The targets hold floats, which D3D9 writes without
/// the sRGB encoding.
pub fn drawable_pixel(mut state: pixel::State) -> pixel::State {
    state.flags -= Flags::SRGB;
    if let Some(fog) = &mut state.fog
        && !fog.reads_w
        && let Some((_, bias)) = &mut fog.table
    {
        // The renderer counts the bias, the devices do not.
        *bias = 0.0;
    }
    let mut last = None;
    let mut is_moved = false;
    for index in 0..STAGES {
        let next = state.stages.get(index + 1);
        let is_last = next.is_none_or(|next| next.color.op == D3DTOP_DISABLE);
        let own = &mut state.stages[index];
        if own.color.op == D3DTOP_DISABLE {
            break;
        }
        if own.is_bump() && is_last {
            own.color = kept();
        }
        if own.alpha.op == D3DTOP_DISABLE {
            own.alpha = kept();
        }
        let arguments = own.color.arguments.iter_mut();
        for argument in arguments.chain(&mut own.alpha.arguments) {
            if *argument & D3DTA_SELECTMASK == D3DTA_TEMP {
                *argument &= !D3DTA_ALPHAREPLICATE;
            }
        }
        if own.texture.is_none() {
            // Both devices end the stages at such a colour.
            if !is_moved && own.color.read().any(|argument| argument == D3DTA_TEXTURE) {
                break;
            }
            if is_moved || needs_texture(own) {
                own.texture = Some(Texture::Flat);
            }
        }
        own.texture = own.texture.map(|texture| match texture {
            Texture::Shadow | Texture::Depth { .. } | Texture::Four { .. } => Texture::Flat,
            other => other,
        });
        is_moved = own.is_bump();
        if !is_moved {
            last = Some(index);
        }
    }
    if let Some(last) = last {
        state.stages[last].flags -= StageFlags::TEMPORARY;
    }
    state
}

/// Judge the pixel stage of the devices for some pixels.
///
/// A point sprite is as large as the target, and has the first of the pixels.
pub fn judge_pixels(
    _: &mut Emitter,
    state: &pixel::State,
    is_sprite: bool,
    pixels: &[Given],
) -> Judgement {
    let at = |index: usize| [index % PIXEL_SIZE, index / PIXEL_SIZE].map(number);
    let size = number(PIXEL_SIZE);
    let places = if is_sprite {
        // The corner of the first pixel, half a pixel ahead of its centre, is that of the point.
        vec![place([size / 2.0 - 0.5; 2])]
    } else {
        (0..VERTICES).map(|index| place(at(index))).collect()
    };
    let mut vertices = Vec::new();
    for (place, given) in places.into_iter().zip(pixels) {
        let mut vertex = given.attributes();
        for (lane, place) in vertex.iter_mut().zip(place) {
            *lane = place * given.w;
        }
        vertices.extend(vertex);
    }
    let sets = (1..ROWS).zip(0..);
    let sets = sets.map(|(row, set)| element(row, D3DDECLTYPE_FLOAT4, DeclUsage::Texcoord, set));
    let mut elements = vec![element(0, D3DDECLTYPE_FLOAT4, DeclUsage::Position, 0)];
    elements.extend(sets);
    elements.push(D3DDECL_END);
    let mut calls = calls::of_pixel(state);
    if is_sprite {
        calls.extend([
            Call::Render(D3DRS_POINTSPRITEENABLE, 1),
            Call::Render(D3DRS_POINTSIZE_MAX, size.to_bits()),
            Call::Render(D3DRS_POINTSIZE, size.to_bits()),
        ]);
    }
    let texture = |slot: usize| state.stages.get(slot).and_then(|stage| stage.texture);
    let draw = Draw {
        vertex: Some(&feeding().tokens()),
        pixel: None,
        elements: &elements,
        vertices: &vertices,
        stride: FLOATS,
        is_points: true,
        tile: None,
        targets: 1,
        images: std::array::from_fn(|slot| texture(slot).map(Texture::image)),
        inputs: &Inputs::new(1),
        calls: &[&calls],
        has_depth: true,
    };
    let devices = Devices::new();
    devices.accept(&draw);
    let targets = devices.draw(&draw);
    let mut judgement = Judgement::default();
    for (index, shown) in targets[0].iter().enumerate() {
        let sprite = is_sprite
            .then(|| at(index).map(|place| Number::new(f64::from((place + 0.5) / size), 1e-5)));
        let given = if is_sprite {
            &pixels[0]
        } else {
            &pixels[index]
        };
        judge_pixel(&mut judgement, state, index, &given.pixel(sprite), *shown);
    }
    judgement
}

/// A state of the vertex stage for the devices, where every vertex has the viewport of a tile.
///
/// WARP brightens a spot light inside its inner cone, so there is none. It also
/// swaps the view and the world for the normal of an indexed vertex, where the
/// view only moves. The renderer does not invert the matrices of a blended
/// normal, so they only turn and move. A set the vertex lacks gives way to one
/// it has.
pub fn drawable_vertex(mut state: vertex::State, layout: &Layout) -> vertex::State {
    let side = number(TILE);
    state.viewport = [0.0, 0.0, side, side];
    if state.flags.contains(vertex::Flags::INDEXED) {
        let place = state.view[3];
        state.view = vertex::IDENTITY;
        state.view[3] = place;
    }
    if state.blend.is_some() {
        state.view = rigid(state.view);
        for world in &mut state.world {
            *world = rigid(*world);
        }
    }
    for light in state
        .lighting
        .iter_mut()
        .flat_map(|lighting| &mut lighting.lights)
    {
        light.theta = 0.0;
    }
    for coordinate in &mut state.coordinates {
        let set = usize::from(coordinate.index.to_le_bytes()[0]);
        if set >= layout.sets.len() && coordinate.index & 0xFFFF_0000 == 0 {
            coordinate.index |= D3DTSS_TCI_CAMERASPACEPOSITION;
        }
    }
    state
}

/// The matrix with a turn in its upper block, made from the first two lines.
fn rigid(matrix: Matrix) -> Matrix {
    let along = |a: [f32; 3], b: [f32; 3]| a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]));
    let unit = |line: [f32; 3]| {
        let length = along(line, line).sqrt();
        (length > 1e-3).then(|| line.map(|lane| lane / length))
    };
    let line = |index: usize| std::array::from_fn(|lane| matrix[index][lane]);
    let turn = unit(line(0)).and_then(|first| {
        let second: [f32; 3] = line(1);
        let shared = along(first, second);
        let second = unit(std::array::from_fn(|lane| {
            shared.mul_add(-first[lane], second[lane])
        }))?;
        let third = [(1, 2), (2, 0), (0, 1)]
            .map(|(a, b)| first[a].mul_add(second[b], -(first[b] * second[a])));
        Some([first, second, third])
    });
    let mut result = vertex::IDENTITY;
    for (to, from) in result.iter_mut().zip(turn.into_iter().flatten()) {
        to[..3].copy_from_slice(&from);
    }
    result[3] = matrix[3];
    result
}

/// A vertex as both devices take it, and its colours as a `D3DCOLOR`.
///
/// The reference rasterizer loses its device over a colour of floats, and WARP
/// has room for a few matrices only.
fn drawable(vertex: &Vertex) -> (Vertex, [u32; 2]) {
    let packed = vertex.colors.map(|[red, green, blue, alpha]| {
        let place = |lane: f32, shift: u32| u32::from(eight_bits(lane)) << shift;
        place(alpha, 24) | place(red, 16) | place(green, 8) | place(blue, 0)
    });
    let colors = packed.map(|color| {
        let [blue, green, red, alpha] = color.to_le_bytes();
        [red, green, blue, alpha].map(|level| f32::from(level) / 255.0)
    });
    let indices = vertex.indices.map(|index| index % MATRICES);
    let vertex = Vertex {
        colors,
        indices,
        ..*vertex
    };
    (vertex, packed)
}

/// The elements of a vertex, in the rows [`attributes`] gives it.
fn elements(layout: &Layout) -> Vec<D3DVERTEXELEMENT9> {
    let floats = |count: u8| D3DDECLTYPE_FLOAT1 + count - 1;
    let mut elements = vec![if layout.is_screen {
        element(0, D3DDECLTYPE_FLOAT4, DeclUsage::PositionT, 0)
    } else {
        element(0, D3DDECLTYPE_FLOAT3, DeclUsage::Position, 0)
    }];
    if layout.weights > 0 {
        elements.push(element(
            12,
            floats(layout.weights),
            DeclUsage::BlendWeight,
            0,
        ));
    }
    let single = [
        (
            Elements::INDICES,
            13,
            D3DDECLTYPE_UBYTE4,
            DeclUsage::BlendIndices,
            0,
        ),
        (
            Elements::NORMAL,
            1,
            D3DDECLTYPE_FLOAT3,
            DeclUsage::Normal,
            0,
        ),
        (
            Elements::POINT_SIZE,
            14,
            D3DDECLTYPE_FLOAT1,
            DeclUsage::PSize,
            0,
        ),
        (
            Elements::DIFFUSE,
            2,
            D3DDECLTYPE_D3DCOLOR,
            DeclUsage::Color,
            0,
        ),
        (
            Elements::SPECULAR,
            3,
            D3DDECLTYPE_D3DCOLOR,
            DeclUsage::Color,
            1,
        ),
    ];
    for (own, row, kind, usage, index) in single {
        if layout.elements.contains(own) {
            elements.push(element(row, kind, usage, index));
        }
    }
    for ((set, row), &size) in (0..).zip(4..).zip(&layout.sets) {
        elements.push(element(row, floats(size), DeclUsage::Texcoord, set));
    }
    elements.push(D3DDECL_END);
    elements
}

/// A pixel shader that writes one, then some of its inputs, each to a target.
fn showing(inputs: &[Reg]) -> Program {
    let start = Program::pixel(2).define(0, [1.0; 4]);
    let start = inputs.iter().fold(start, |program, input| {
        program.declare(DeclUsage::Position, 0, input.all())
    });
    let start = start.op(MOV, oc(0).all(), &[c(0).read()]);
    (1..).zip(inputs).fold(start, |program, (target, input)| {
        program.op(MOV, oc(target).all(), &[input.read()])
    })
}

/// Vertices in a state, which the devices draw with several pixel shaders.
struct Scene<'a> {
    devices: Devices,
    calls: Vec<Call>,
    elements: &'a [D3DVERTEXELEMENT9],
    vertices: &'a [f32],
}

impl Scene<'_> {
    /// The targets that show some inputs behind the first, which is one where a point is.
    fn draw(&self, inputs: &[Reg], more: &[&[Call]]) -> Vec<Vec<[f32; 4]>> {
        self.draw_within(inputs, more, 0.0)
    }

    /// As [`Self::draw`], where the devices may be some distance apart.
    fn draw_within(&self, inputs: &[Reg], more: &[&[Call]], distance: f32) -> Vec<Vec<[f32; 4]>> {
        let own = [self.calls.as_slice()];
        let calls: Vec<_> = own.iter().chain(more).copied().collect();
        let draw = Draw {
            vertex: None,
            pixel: Some(&showing(inputs).tokens()),
            elements: self.elements,
            vertices: self.vertices,
            stride: FLOATS,
            is_points: true,
            tile: Some(TILE),
            targets: 0xF >> (COLORS - 1 - inputs.len()),
            // A stage without a texture ends the stages, and those behind it have no coordinate.
            images: std::array::from_fn(|slot| (slot < STAGES).then_some(Image::Varied)),
            inputs: &Inputs::new(1),
            calls: &calls,
            has_depth: false,
        };
        self.devices.accept(&draw);
        self.devices.draw_within(&draw, distance)
    }
}

/// What the devices are held against: the numbers of a vertex, open where a device goes astray.
///
/// The table of exceptions has a line for each case.
fn settled(state: &vertex::State, layout: &Layout, mut expected: vertex::Output) -> vertex::Output {
    for (row, coordinate) in expected.coordinates.iter_mut().zip(&state.coordinates) {
        let source = if layout.is_screen {
            0
        } else {
            coordinate.index & 0xFFFF_0000
        };
        let set = usize::from(coordinate.index.to_le_bytes()[0]);
        if source == 0 && set >= layout.sets.len() {
            *row = [Number::UNKNOWN; 4];
            continue;
        }
        let size = match source {
            0 => layout.sets[set],
            D3DTSS_TCI_SPHEREMAP => 2,
            _ => 3,
        };
        let count = coordinate.flags & !D3DTTFF_PROJECTED;
        let is_flat = count == 2 || count < 2 && size == 2;
        if is_flat && coordinate.flags & D3DTTFF_PROJECTED != 0 {
            // The divisor is behind the two lanes, and what is between has no use.
            row[2] = Number::UNKNOWN;
        }
    }
    if state.fog.is_some() && expected.fog.is_none() {
        expected.fog = Some(Number::UNKNOWN);
    }
    for lane in &mut expected.colors[1] {
        *lane = if lane.less(Number::ONE) == Truth::Yes {
            lane.widened(f64::from(COLOR_STEP))
        } else {
            Number::UNKNOWN
        };
    }
    expected
}

/// Judge the vertex stage of the devices for some vertices.
pub fn judge_vertices(
    _: &mut Emitter,
    state: &vertex::State,
    layout: &Layout,
    vertices: &[Vertex],
) -> Judgement {
    let floats = |state, value: f32| Call::Render(state, value.to_bits());
    let mut data = Vec::new();
    let (vertices, colors): (Vec<_>, Vec<_>) = vertices.iter().map(drawable).unzip();
    for (tile, (vertex, colors)) in vertices.iter().zip(colors).enumerate() {
        let mut floats = attributes(layout, vertex);
        if layout.is_screen {
            // Such a position is one in the target, whatever the viewport.
            for (lane, at) in floats.iter_mut().zip([tile % TILES, tile / TILES]) {
                *lane += number(at * TILE);
            }
        }
        for (row, color) in (2..).zip(colors) {
            floats[row * 4] = f32::from_bits(color);
        }
        floats[13 * 4] = f32::from_ne_bytes(vertex.indices);
        data.extend(floats);
    }
    let mut calls = calls::of_vertex(state);
    calls.extend((0..8).map(|stage| Call::Stage(stage, D3DTSS_COLOROP, D3DTOP_MODULATE)));
    let scene = Scene {
        devices: Devices::with_targets(TILE * TILES),
        calls,
        elements: &elements(layout),
        vertices: &data,
    };
    let sized = |size: f32, planes: u32| {
        let [least, most] = [D3DRS_POINTSIZE_MIN, D3DRS_POINTSIZE_MAX];
        [
            floats(least, size),
            floats(most, size),
            Call::Render(D3DRS_CLIPPLANEENABLE, planes),
        ]
    };
    // The fog covers the target the points are found in, so only its own draws have it.
    let clear = [Call::Render(D3DRS_FOGENABLE, 0)];
    // D3D9 leaves it to a capability whether a plane clips a point of more than a pixel.
    let clipped = scene.draw(&[], &[&clear, &sized(1.0, (1 << state.planes.len()) - 1)]);
    let sized = sized(SIZE, 0);
    let sprite = [Call::Render(D3DRS_POINTSPRITEENABLE, 1)];
    let mut shown = Vec::new();
    let names = ["color0", "color1"].map(str::to_owned).into_iter();
    let names: Vec<_> = names
        .chain((0..8).map(|index| format!("texcoord{index}")))
        .collect();
    let registers: Vec<_> = [v(0), v(1)].into_iter().chain((0..8).map(a)).collect();
    let (colors, coordinates) = registers.split_at(2);
    let rows = std::iter::once((colors, COLOR_STEP));
    // The reference rasterizer hands a pixel shader the sets of the vertex as they are.
    let rows = rows.chain(
        coordinates
            .chunks(COLORS - 1)
            .map(|row| (row, f32::INFINITY)),
    );
    for (registers, distance) in rows {
        let targets = scene.draw_within(registers, &[&clear, &sized], distance);
        shown.extend(targets.into_iter().skip(1).take(registers.len()));
    }
    let places = scene.draw_within(&[a(0)], &[&clear, &sized, &sprite], PLACE_STEP);
    let whole = scene.draw_within(&[a(0)], &[&clear, &sprite], PLACE_STEP);
    let dark = [Call::Render(D3DRS_FOGCOLOR, 0)];
    let fogs = scene.draw(&[], &[&sized, &dark]);
    // With a perspective projection the fog of a pixel goes by its `w`, else by its depth.
    let is_flat = state.projection[2][3].total_cmp(&0.0).is_eq();
    let end = if is_flat { 1.0 } else { FARTHEST };
    let by_depth = [
        Call::Render(D3DRS_FOGENABLE, 1),
        Call::Render(D3DRS_FOGTABLEMODE, D3DFOG_LINEAR),
        floats(D3DRS_FOGSTART, 0.0),
        floats(D3DRS_FOGEND, end),
    ];
    let depths = scene.draw(&[], &[&sized, &dark, &by_depth]);

    let mut judgement = Judgement::default();
    for (tile, vertex) in vertices.iter().enumerate() {
        let expected = settled(state, layout, vertex::run(state, layout, vertex));
        let is_sure = |pixel: [f32; 4]| !pixel.into_iter().any(is_apart);
        let at = find_pixel(tile, |at| {
            !is_clear(places[0][at]) && is_sure(places[0][at])
        });
        if at.is_none() && find_pixel(tile, |at| !is_clear(places[0][at])).is_some() {
            judgement.apart += 1;
            continue;
        }
        let is_kept = |at: usize| !is_clear(clipped[0][at]);
        judge_clip(
            &mut judgement,
            state,
            &expected,
            tile,
            find_pixel(tile, is_kept).is_some(),
        );
        judge_vertex(&mut judgement, &expected, tile, |name| {
            let at = at?;
            let number = names.iter().position(|other| other == name);
            Some(number.map_or([APART; 4], |number| shown[number][at]))
        });
        let Some(at) = at else {
            continue;
        };
        let mut number = |what: &str, expected, result| {
            judgement.number(|| of_vertex(what, tile), expected, result);
        };
        let fog = expected.fog.map_or(Number::ONE, Number::saturate);
        number("fog", fog, fogs[0][at][0]);
        if !layout.is_screen {
            let depth = if is_flat {
                expected.depth[0]
            } else {
                expected.w
            };
            let left = Number::ONE - depth / end.into();
            number("depth", left.saturate(), depths[0][at][0]);
        }
        let spots = &places[1];
        let corner = [at % (TILE * TILES) % TILE, at / (TILE * TILES) % TILE].map(self::number);
        for (axis, name) in ["x", "y"].into_iter().enumerate() {
            let spot = spots[at][axis];
            // The edges of a point are where its coordinate ends.
            if !is_apart(spot) && (spot - 0.5).abs() < 0.49 {
                let result = SIZE.mul_add(0.5 - spot, corner[axis] + 0.5);
                number(name, expected.place[axis].widened(PLACING), result);
            }
        }
        // The next point can cover a pixel of this one, and WARP bends a few points.
        // Then the steps to the right and down differ.
        let line = TILE * TILES;
        let step = |at: usize| whole[1][at + 1][0] - whole[1][at][0];
        let next = find_pixel(tile, |at| {
            let is_drawn = |at: usize| whole[0][at][0].total_cmp(&1.0).is_eq();
            at % TILE + 1 < TILE
                && at / line % TILE + 1 < TILE
                && [at, at + 1, at + line].into_iter().all(is_drawn)
                && (whole[1][at + line][1] - whole[1][at][1] - step(at)).abs() < 1e-4
        });
        if let Some(at) = next {
            let size = expected.point_size;
            let size = size.widened(size.value.abs().mul_add(2e-3, 0.01));
            number("point size", size, 1.0 / step(at));
        }
    }
    judgement
}
