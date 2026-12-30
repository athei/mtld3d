//! Draws the fixed-function AIR stages from D3D9 state and holds them against the interpreter.
//!
//! The state goes through the renderer's own [`FfState`], which makes the
//! key and the constant rows, so a wrong key fails as a wrong shader does.
//! Every vertex is a point in a viewport of its own, [`TILE`] pixels wide.

use std::{fmt::Write, mem::MaybeUninit};

use mtld3d_types::{
    D3DCOLORVALUE, D3DLIGHT9, D3DMATERIAL9, D3DMATRIX, D3DRS_ALPHAFUNC, D3DRS_ALPHAREF,
    D3DRS_ALPHATESTENABLE, D3DRS_AMBIENT, D3DRS_AMBIENTMATERIALSOURCE, D3DRS_CLIPPING,
    D3DRS_CLIPPLANEENABLE, D3DRS_COLORVERTEX, D3DRS_DEPTHBIAS, D3DRS_DIFFUSEMATERIALSOURCE,
    D3DRS_EMISSIVEMATERIALSOURCE, D3DRS_FOGCOLOR, D3DRS_FOGDENSITY, D3DRS_FOGENABLE, D3DRS_FOGEND,
    D3DRS_FOGSTART, D3DRS_FOGTABLEMODE, D3DRS_FOGVERTEXMODE, D3DRS_INDEXEDVERTEXBLENDENABLE,
    D3DRS_LIGHTING, D3DRS_LOCALVIEWER, D3DRS_NORMALIZENORMALS, D3DRS_POINTSCALE_A,
    D3DRS_POINTSCALE_B, D3DRS_POINTSCALE_C, D3DRS_POINTSCALEENABLE, D3DRS_POINTSIZE_MAX,
    D3DRS_POINTSIZE_MIN, D3DRS_RANGEFOGENABLE, D3DRS_SPECULARENABLE, D3DRS_SPECULARMATERIALSOURCE,
    D3DRS_SRGBWRITEENABLE, D3DRS_TEXTUREFACTOR, D3DRS_VERTEXBLEND, D3DTA_CURRENT, D3DTA_TEMP,
    D3DTS_PROJECTION, D3DTS_TEXTURE0, D3DTS_VIEW, D3DTS_WORLD, D3DTSS_ALPHAARG0, D3DTSS_ALPHAARG1,
    D3DTSS_ALPHAARG2, D3DTSS_ALPHAOP, D3DTSS_BUMPENVLOFFSET, D3DTSS_BUMPENVLSCALE,
    D3DTSS_BUMPENVMAT00, D3DTSS_BUMPENVMAT01, D3DTSS_BUMPENVMAT10, D3DTSS_BUMPENVMAT11,
    D3DTSS_COLORARG0, D3DTSS_COLORARG1, D3DTSS_COLORARG2, D3DTSS_COLOROP, D3DTSS_CONSTANT,
    D3DTSS_RESULTARG, D3DTSS_TEXCOORDINDEX, D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_PROJECTED,
    D3DVBF_0WEIGHTS, D3DVECTOR, RENDER_STATE_COUNT, render_state_defaults,
};

use super::{
    super::{
        super::{
            metal::{self, Draw, Image, Source, Targets, VERTEX_BYTES},
            scene::{
                COLORS, COLUMNS, Inputs, POINT_FIELD, POINTS, PixelShader, Varyings, VertexShader,
                floats, showing_pixel_stage,
            },
        },
        Judgement, Place, interpolated, is_clear,
        number::{Number, Truth},
    },
    pixel::{self, Pixel, StageFlags, Texture},
    vertex::{self, Elements, Flags, Layout, LightingFlags, Matrix, STAGES, Vertex},
};
use crate::{
    convert::{FfVsLayout, FfVsLayoutFlags},
    dxso::{
        FfPsKey, FfVsKey, MAX_LINKED_INPUTS, PS_ENTRY, ProgramReads, VS_ENTRY, VariantFlags,
        VariantKey, air::Emitter,
    },
    ff_state::{FfState, build_fog_color_bytes},
    scratch::ScratchArena,
    vs_draw::VsDrawState,
};

/// Width and height of the pixels one vertex has.
const TILE: usize = COLUMNS;
/// Tiles across and down a target.
const TILES: usize = POINT_FIELD / TILE;
/// Vertices of a draw.
pub const VERTICES: usize = POINTS;
/// The factor between the pixels of the application and those of the target.
const RENDER_SCALE: f32 = 1.25;

fn of_vertex(output: &str, vertex: usize) -> Place {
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

/// The size of the points that show their places.
const PLACED: f32 = 8.0;
/// How far the place of a point may be off, in pixels of its tile.
///
/// The rasterizer has 256 steps per pixel. The half pixel between the centres
/// of D3D9 and Metal is 0.005 or more here, so a wider bound would hide it.
const PLACING: f64 = 0.0019;

/// Judge whether something is drawn.
fn judge_drawn(judgement: &mut Judgement, place: Place, expected: Truth, is_drawn: bool) {
    match expected {
        Truth::Open => judgement.open += 1,
        _ if (expected == Truth::Yes) == is_drawn => judgement.judged += 1,
        _ => judgement.fail(place, &format!("drawn {is_drawn}")),
    }
}

/// A pixel stage that shows the size of the point.
fn measuring_stage(varyings: &Varyings) -> String {
    let mut source = varyings.read();
    let _ = writeln!(
        source,
        "fragment float4 {PS_ENTRY}(Varyings in [[stage_in]], float2 spot [[point_coord]]) {{\n    \
         return float4(1.0 / dfdx(spot.x));\n}}"
    );
    source
}

/// A pixel stage that shows the place of a point of [`PLACED`] pixels, and whether it is exact.
///
/// It goes from the first edge of the point, half its size before the place.
/// The rasterizer moves the other edge by a sixteenth of a pixel at times, so
/// the coordinate gets its scale from its derivative. It stops at the edges,
/// and with it the place it shows.
fn placing_stage(varyings: &Varyings) -> String {
    let mut source = varyings.read();
    let _ = writeln!(
        source,
        "fragment float4 {PS_ENTRY}(Varyings in [[stage_in]], float2 spot [[point_coord]]) {{\n    \
         float2 scale = float2(dfdx(spot.x), dfdy(spot.y));\n    \
         float2 place = in.position.xy - spot / scale + {:?};\n    \
         return float4(place, all(abs(spot - 0.5) < 0.49), 0.0);\n}}",
        PLACED * RENDER_SCALE / 2.0
    );
    source
}

/// A vertex stage that copies the varyings of a pixel from the vertex buffer.
fn feeding_stage(varyings: &Varyings) -> String {
    let mut source = varyings.returned();
    let _ = writeln!(
        source,
        "vertex Varyings {VS_ENTRY}(constant float4 *in [[buffer(0)]], uint id [[vertex_id]]) {{\n    \
         in += id * 16;\n    Varyings out = {{}};\n    out.position = in[0];\n    \
         out.fog_z = in[0].z / in[0].w;\n    out.point_size = {TILE}.0;"
    );
    for index in 0..STAGES {
        let _ = writeln!(source, "    out.texcoord{index} = in[{}];", 1 + index);
    }
    source.push_str("    out.color0 = in[9];\n    out.color1 = in[10];\n    out.fog = in[11];\n");
    source.push_str("    return out;\n}\n");
    source
}

fn fill(
    inputs: &mut Inputs,
    first: usize,
    rows: u16,
    write: impl FnOnce(&mut [MaybeUninit<[f32; 4]>]),
) {
    let mut section = vec![MaybeUninit::new([0.0; 4]); rows.into()];
    write(&mut section);
    for (index, row) in section.into_iter().enumerate() {
        // SAFETY: every row was initialized above, before the section was written.
        inputs.set(first + index, unsafe { row.assume_init() });
    }
}

const fn color_value([r, g, b, a]: [f32; 4]) -> D3DCOLORVALUE {
    D3DCOLORVALUE { r, g, b, a }
}

const fn vector_value([x, y, z]: [f32; 3]) -> D3DVECTOR {
    D3DVECTOR { x, y, z }
}

fn matrix(rows: &Matrix) -> D3DMATRIX {
    let mut result = D3DMATRIX::IDENTITY;
    result.m.copy_from_slice(rows.as_flattened());
    result
}

type RenderStates = [u32; RENDER_STATE_COUNT];

fn set(states: &mut RenderStates, state: u32, value: u32) {
    states[usize::try_from(state).expect("a render state")] = value;
}

fn set_float(states: &mut RenderStates, state: u32, value: f32) {
    set(states, state, value.to_bits());
}

fn layout_of(layout: &Layout) -> FfVsLayout {
    let mut flags = FfVsLayoutFlags::empty();
    for (flag, is_set) in [
        (FfVsLayoutFlags::HAS_RHW, layout.is_screen),
        (
            FfVsLayoutFlags::HAS_NORMAL,
            layout.elements.contains(Elements::NORMAL),
        ),
        (
            FfVsLayoutFlags::HAS_COLOR0,
            layout.elements.contains(Elements::DIFFUSE),
        ),
        (
            FfVsLayoutFlags::HAS_COLOR1,
            layout.elements.contains(Elements::SPECULAR),
        ),
        (
            FfVsLayoutFlags::HAS_PSIZE,
            layout.elements.contains(Elements::POINT_SIZE),
        ),
        (
            FfVsLayoutFlags::DECLARED_INDICES,
            layout.elements.contains(Elements::INDICES),
        ),
    ] {
        flags.set(flag, is_set);
    }
    let mut dims = [0; STAGES];
    dims[..layout.sets.len()].copy_from_slice(&layout.sets);
    FfVsLayout {
        flags,
        tex_coord_count: u8::try_from(layout.sets.len()).expect("at most eight sets"),
        tex_coord_dims: dims,
        declared_weights_count: layout.weights,
    }
}

/// The key the renderer makes of a vertex state, and the buffers it binds.
pub fn vertex_call(state: &vertex::State, layout: &Layout) -> (FfVsKey, Inputs) {
    let mut ff = FfState::new();
    let mut states = render_state_defaults();
    for (index, world) in (D3DTS_WORLD..).zip(&state.world) {
        ff.set_transform(index, &matrix(world));
    }
    ff.set_transform(D3DTS_VIEW, &matrix(&state.view));
    ff.set_transform(D3DTS_PROJECTION, &matrix(&state.projection));
    for ((stage, transform), coordinate) in (0..).zip(D3DTS_TEXTURE0..).zip(&state.coordinates) {
        ff.set_transform(transform, &matrix(&coordinate.matrix));
        ff.set_texture_stage_state(stage, D3DTSS_TEXCOORDINDEX as usize, coordinate.index);
        ff.set_texture_stage_state(
            stage,
            D3DTSS_TEXTURETRANSFORMFLAGS as usize,
            coordinate.flags,
        );
    }
    let blend = state.blend.map_or(0, |count| match count {
        1 => D3DVBF_0WEIGHTS,
        count => u32::from(count) - 1,
    });
    set(&mut states, D3DRS_VERTEXBLEND, blend);
    set(
        &mut states,
        D3DRS_INDEXEDVERTEXBLENDENABLE,
        state.flags.contains(Flags::INDEXED).into(),
    );
    set(
        &mut states,
        D3DRS_NORMALIZENORMALS,
        state.flags.contains(Flags::NORMALIZES).into(),
    );
    set(&mut states, D3DRS_LIGHTING, state.lighting.is_some().into());
    if let Some(lighting) = &state.lighting {
        set_lighting(&mut ff, &mut states, lighting);
    }
    set(&mut states, D3DRS_FOGENABLE, state.fog.is_some().into());
    if let Some(fog) = &state.fog {
        set(&mut states, D3DRS_FOGVERTEXMODE, fog.mode);
        set(&mut states, D3DRS_RANGEFOGENABLE, fog.is_ranged.into());
        set_fog(&mut states, fog);
    }
    let point = &state.point;
    set_float(&mut states, D3DRS_POINTSIZE_MIN, point.smallest);
    set_float(&mut states, D3DRS_POINTSIZE_MAX, point.largest);
    set(
        &mut states,
        D3DRS_POINTSCALEENABLE,
        point.scale.is_some().into(),
    );
    let [a, b, c] = point.scale.unwrap_or([1.0, 0.0, 0.0]);
    set_float(&mut states, D3DRS_POINTSCALE_A, a);
    set_float(&mut states, D3DRS_POINTSCALE_B, b);
    set_float(&mut states, D3DRS_POINTSCALE_C, c);
    set(&mut states, D3DRS_CLIPPING, 1);
    set(
        &mut states,
        D3DRS_CLIPPLANEENABLE,
        (1 << state.planes.len()) - 1,
    );

    let key = ff.build_vs_key(&states, layout_of(layout), 0, [0; MAX_LINKED_INPUTS]);
    let mut inputs = Inputs::new(1);
    let [left, top, width, height] = state.viewport;
    // Rows no section writes hold numbers that show up where a stage reads them.
    for index in 0..256 {
        inputs.set(index, [1234.5, -987.25, 4321.0, -55.5]);
    }
    if layout.is_screen {
        fill(&mut inputs, 0, 1, |rows| {
            FfState::fill_xyzrhw_row((left, top, width, height), rows);
        });
    } else {
        fill(&mut inputs, 0, 4, |rows| ff.fill_wv_section(rows));
        fill(&mut inputs, 4, 4, |rows| ff.fill_proj_section(rows));
        fill(&mut inputs, 8, 1, |rows| {
            FfState::fill_fog_section(&states, key.fog_mode, rows);
        });
        fill(&mut inputs, 9, 1, |rows| {
            FfState::fill_ambient_section(&states, rows);
        });
        fill(
            &mut inputs,
            10,
            FfState::material_section_rows(&key),
            |rows| ff.fill_material_section(&key, rows),
        );
        fill(
            &mut inputs,
            15,
            FfState::lights_section_rows(&key),
            |rows| ff.fill_lights_section(&key, rows),
        );
        fill(&mut inputs, 63, ff.tt_section_rows(), |rows| {
            ff.fill_tt_section(rows);
        });
        fill(&mut inputs, 95, ff.palette_section_rows(&key), |rows| {
            ff.fill_palette_section(&key, rows);
        });
    }
    let bytes = VsDrawState::new().build_bytes(
        &states,
        point.size.to_bits(),
        &matrix(&state.view),
        &state.planes,
    );
    let rows: Vec<[f32; 4]> = rows_of(&bytes);
    inputs.point = rows[0];
    inputs.point_scale = rows[1];
    inputs.inverse_view.copy_from_slice(&rows[2..6]);
    inputs.clip.copy_from_slice(&rows[6..12]);
    let [width, height] = [width, height].map(|side| side * RENDER_SCALE);
    inputs.fixup = [
        1.0 / width,
        -1.0 / height,
        0.0,
        RENDER_SCALE,
        state.depth_bias,
    ];
    (key, inputs)
}

fn rows_of(bytes: &[u8]) -> Vec<[f32; 4]> {
    let (floats, _) = bytes.as_chunks::<4>();
    let floats: Vec<_> = floats
        .iter()
        .map(|lane| f32::from_le_bytes(*lane))
        .collect();
    floats.as_chunks().0.to_vec()
}

fn set_fog(states: &mut RenderStates, fog: &vertex::Fog) {
    set_float(states, D3DRS_FOGSTART, fog.start);
    set_float(states, D3DRS_FOGEND, fog.end);
    set_float(states, D3DRS_FOGDENSITY, fog.density);
}

fn set_lighting(ff: &mut FfState, states: &mut RenderStates, lighting: &vertex::Lighting) {
    let material = &lighting.material;
    ff.set_material(&D3DMATERIAL9 {
        diffuse: color_value(material.diffuse),
        ambient: color_value(material.ambient),
        specular: color_value(material.specular),
        emissive: color_value(material.emissive),
        power: material.power,
    });
    // Lights with a gap between their numbers, which the renderer closes.
    for (index, light) in lighting.lights.iter().enumerate() {
        let index = u32::try_from(index * 3 + 1).expect("at most eight lights");
        let [attenuation0, attenuation1, attenuation2] = light.attenuation;
        let light = D3DLIGHT9 {
            type_: light.kind,
            diffuse: color_value(light.diffuse),
            specular: color_value(light.specular),
            ambient: color_value(light.ambient),
            position: vector_value(light.position),
            direction: vector_value(light.direction),
            range: light.range,
            falloff: light.falloff,
            attenuation0,
            attenuation1,
            attenuation2,
            theta: light.theta,
            phi: light.phi,
        };
        ff.set_light_at(index, &light);
        ff.set_light_enabled_at(index, true);
    }
    set(states, D3DRS_AMBIENT, lighting.ambient);
    set(
        states,
        D3DRS_SPECULARENABLE,
        lighting.flags.contains(LightingFlags::SPECULAR).into(),
    );
    set(
        states,
        D3DRS_LOCALVIEWER,
        lighting.flags.contains(LightingFlags::LOCAL_VIEWER).into(),
    );
    set(states, D3DRS_COLORVERTEX, lighting.sources.is_some().into());
    if let Some(sources) = &lighting.sources {
        set(states, D3DRS_DIFFUSEMATERIALSOURCE, sources.diffuse);
        set(states, D3DRS_AMBIENTMATERIALSOURCE, sources.ambient);
        set(states, D3DRS_SPECULARMATERIALSOURCE, sources.specular);
        set(states, D3DRS_EMISSIVEMATERIALSOURCE, sources.emissive);
    }
}

/// The attributes of a vertex as the input assembler delivers them.
fn attributes(layout: &Layout, vertex: &Vertex) -> Vec<f32> {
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
fn find_pixel(tile: usize, is_wanted: impl Fn(usize) -> bool) -> Option<usize> {
    let corner = tile / TILES * TILE * TILES * TILE + tile % TILES * TILE;
    let mut places = (0..TILE).flat_map(|line| (0..TILE).map(move |column| [column, line]));
    places.find_map(|[column, line]| {
        let at = corner + line * TILES * TILE + column;
        is_wanted(at).then_some(at)
    })
}

/// The first drawn pixel of a tile.
fn drawn_pixel(target: &[[f32; 4]], tile: usize) -> Option<usize> {
    find_pixel(tile, |at| !is_clear(target[at]))
}

/// Judge the AIR vertex stage of a state for some vertices.
///
/// `None` without a Metal device.
pub fn judge_vertices(
    emitter: &mut Emitter,
    state: &vertex::State,
    layout: &Layout,
    vertices: &[Vertex],
) -> Option<Judgement> {
    let (key, mut inputs) = vertex_call(state, layout);
    let air = emitter.fixed_vertex(&key).expect("the state has a stage");
    inputs.attributes = vertices
        .iter()
        .flat_map(|vertex| attributes(layout, vertex))
        .collect();
    let shader = VertexShader::Fixed(&key);
    let varyings = shader.varyings();
    let draw = |pixel: &str, colors, inputs: &Inputs| {
        let targets = Targets {
            attributes: shader.attributes(),
            colors,
        };
        let call = Draw {
            size: TILE * TILES,
            vertex: inputs.vertex_buffers(),
            pixel: Vec::new(),
            textures: Vec::new(),
            points: true,
            tile: Some(TILE),
        };
        metal::draw(
            &Source::Air(air.bytes()),
            &Source::Msl(pixel),
            &targets,
            &call,
        )
    };
    let sizes = draw(&measuring_stage(&varyings), 1, &inputs)?;
    inputs.point[1..3].fill(PLACED);
    let places = draw(&placing_stage(&varyings), 1, &inputs)?;
    // A point wide enough to cover its tile from any place in it.
    inputs.point[1..3].fill(64.0);
    let shown = draw(&showing_pixel_stage(&varyings), COLORS, &inputs)?;
    let names: Vec<_> = varyings.shown().collect();
    let mut judgement = Judgement::default();
    for (tile, vertex) in vertices.iter().enumerate() {
        let expected = vertex::run(state, layout, vertex);
        judge_vertex(&mut judgement, state, &expected, tile, |name| {
            let number = names.iter().position(|other| *other == name);
            let number = number.expect("a varying");
            let at = drawn_pixel(&shown[0], tile)?;
            Some(shown[number % COLORS][at + number / COLORS])
        });
        if let Some(at) = drawn_pixel(&sizes[0], tile) {
            let size = expected.point_size * RENDER_SCALE.into();
            let size = size.widened(size.value.abs().mul_add(2e-3, 0.07));
            judgement.number(|| of_vertex("point size", tile), size, sizes[0][at][0]);
        }
        let places = &places[0];
        if let Some(at) = find_pixel(tile, |at| !is_clear(places[at]) && places[at][2] > 0.0) {
            judge_place(&mut judgement, state, &expected, tile, places[at]);
        }
    }
    Some(judgement)
}

/// Judge the varyings of a vertex, which `shown` gives by their names if it is drawn.
fn judge_vertex(
    judgement: &mut Judgement,
    state: &vertex::State,
    expected: &vertex::Output,
    tile: usize,
    shown: impl Fn(&str) -> Option<[f32; 4]>,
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
    let position = shown("position");
    if is_inside && Number::ZERO.less(expected.w) == Truth::Yes {
        let place = of_vertex("clip", tile);
        judge_drawn(judgement, place, expected.is_kept, position.is_some());
    }
    let Some([depth, w, ..]) = position else {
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

/// Judge the place of a point.
fn judge_place(
    judgement: &mut Judgement,
    state: &vertex::State,
    expected: &vertex::Output,
    tile: usize,
    [x, y, ..]: [f32; 4],
) {
    let [_, _, width, height] = state.viewport;
    let axes = [
        ("x", x, tile % TILES, width),
        ("y", y, tile / TILES, height),
    ];
    for ((name, result, number, extent), place) in axes.into_iter().zip(expected.place) {
        let corner = u16::try_from(number * TILE).expect("a small target");
        // The offset of half a pixel is one of the target, not of the application.
        let moved = place + Number::exact(0.5 / f64::from(RENDER_SCALE) - 0.5);
        // Within the tile, as the bound has to be less than that offset.
        let place = moved / extent.into() * Number::exact(8.0);
        judgement.number(
            || of_vertex(name, tile),
            place.widened(PLACING),
            result - f32::from(corner),
        );
    }
}

/// The keys the renderer makes of a pixel state, and the buffers it binds.
pub fn pixel_call(state: &pixel::State) -> (FfPsKey, VariantKey, Inputs) {
    let mut ff = FfState::new();
    let mut states = render_state_defaults();
    let mut bound = 0;
    for (stage, value) in state.stages.iter().enumerate() {
        let mut set = |ty: u32, value: u32| {
            ff.set_texture_stage_state(stage, ty as usize, value);
        };
        let [color0, color1, color2] = value.color.arguments;
        let [alpha0, alpha1, alpha2] = value.alpha.arguments;
        for (ty, value) in [
            (D3DTSS_COLOROP, value.color.op),
            (D3DTSS_COLORARG0, color0),
            (D3DTSS_COLORARG1, color1),
            (D3DTSS_COLORARG2, color2),
            (D3DTSS_ALPHAOP, value.alpha.op),
            (D3DTSS_ALPHAARG0, alpha0),
            (D3DTSS_ALPHAARG1, alpha1),
            (D3DTSS_ALPHAARG2, alpha2),
            (
                D3DTSS_RESULTARG,
                if value.flags.contains(StageFlags::TEMPORARY) {
                    D3DTA_TEMP
                } else {
                    D3DTA_CURRENT
                },
            ),
            (D3DTSS_CONSTANT, value.constant),
            (
                D3DTSS_TEXTURETRANSFORMFLAGS,
                if value.flags.contains(StageFlags::PROJECTED) {
                    D3DTTFF_PROJECTED
                } else {
                    0
                },
            ),
            (D3DTSS_BUMPENVMAT00, value.bump[0].to_bits()),
            (D3DTSS_BUMPENVMAT01, value.bump[1].to_bits()),
            (D3DTSS_BUMPENVMAT10, value.bump[2].to_bits()),
            (D3DTSS_BUMPENVMAT11, value.bump[3].to_bits()),
            (D3DTSS_BUMPENVLSCALE, value.luminance[0].to_bits()),
            (D3DTSS_BUMPENVLOFFSET, value.luminance[1].to_bits()),
        ] {
            set(ty, value);
        }
        bound |= u8::from(value.texture.is_some()) << stage;
    }
    set(&mut states, D3DRS_TEXTUREFACTOR, state.factor);
    set(
        &mut states,
        D3DRS_SPECULARENABLE,
        state.flags.contains(pixel::Flags::ADDS_SPECULAR).into(),
    );
    set(
        &mut states,
        D3DRS_SRGBWRITEENABLE,
        state.flags.contains(pixel::Flags::SRGB).into(),
    );
    if let Some((function, reference)) = state.alpha_test {
        set(&mut states, D3DRS_ALPHATESTENABLE, 1);
        set(&mut states, D3DRS_ALPHAFUNC, function);
        set(&mut states, D3DRS_ALPHAREF, reference.into());
    }
    if let Some(fog) = &state.fog {
        set(&mut states, D3DRS_FOGENABLE, 1);
        set(&mut states, D3DRS_FOGCOLOR, fog.color);
        // The vertex stage has made the factor of any mode here.
        set(&mut states, D3DRS_FOGVERTEXMODE, 1);
        if let Some((table, bias)) = &fog.table {
            set(&mut states, D3DRS_FOGTABLEMODE, table.mode);
            set_fog(&mut states, table);
            set_float(&mut states, D3DRS_DEPTHBIAS, *bias);
        }
        let mut projection = D3DMATRIX::IDENTITY;
        projection.m[11] = if fog.reads_w { 1.0 } else { 0.0 };
        ff.set_transform(D3DTS_PROJECTION, &projection);
    }
    let key = ff.build_ps_key(&states, bound).canonical();
    let mut variant = ff.variant_key(&states, false, true);
    for (slot, stage) in state.stages.iter().enumerate() {
        let bit = 1 << slot;
        match stage.texture {
            None | Some(Texture::Flat) => {}
            Some(Texture::Cube) => variant.cube_sampler_mask |= bit,
            Some(Texture::Volume) => variant.volume_sampler_mask |= bit,
            Some(Texture::Shadow) => variant.depth_sampler_mask |= bit,
            Some(Texture::Depth { is_red }) => {
                variant.depth_sampler_mask |= bit;
                variant.depth_fetch_mask |= bit;
                variant.raw_depth_red_mask |= bit * u16::from(is_red);
            }
            Some(Texture::Four { is_alpha }) => {
                variant.fetch4_mask |= bit;
                variant.fetch4_alpha_mask |= bit * u16::from(is_alpha);
            }
        }
    }
    let variant = ProgramReads::fixed_function(key.sampled_stage_mask()).narrow_ps_variant(variant);
    let mut inputs = Inputs::new(1);
    let mut scratch = ScratchArena::default();
    let rows = ff.build_ps_stage_constants(&states, 9, &mut scratch);
    // SAFETY: the arena holds the nine rows it was asked for.
    let rows = rows_of(unsafe { std::slice::from_raw_parts(rows, 9 * 16) });
    for (index, row) in rows.into_iter().enumerate() {
        inputs.set(index, row);
    }
    for (row, value) in inputs
        .bump
        .iter_mut()
        .zip(rows_of(&ff.build_bump_env_bytes()))
    {
        *row = value;
    }
    let (fog, _) = build_fog_color_bytes(&states, variant);
    inputs.fog.copy_from_slice(&rows_of(&fog));
    inputs.alpha_reference = ff.alpha_ref(&states);
    (key, variant, inputs)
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
    fn attributes(&self) -> Vec<f32> {
        let mut rows = [[0.0; 4]; VERTEX_BYTES / 16];
        rows[0] = [0.0, 0.0, self.depth * self.w, self.w];
        rows[1..=STAGES].copy_from_slice(&self.coordinates);
        rows[9..11].copy_from_slice(&self.colors);
        rows[11] = [self.fog; 4];
        rows.as_flattened().to_vec()
    }

    /// The numbers after the interpolation, which divides by `w` and multiplies again.
    fn pixel(&self, sprite: Option<[Number; 2]>) -> Pixel {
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

/// Judge the AIR pixel stage of a state for some pixels.
///
/// As a point sprite every stage has the place within the point as its
/// coordinate. `None` without a Metal device.
pub fn judge_pixels(
    emitter: &mut Emitter,
    state: &pixel::State,
    is_sprite: bool,
    pixels: &[Given],
) -> Option<Judgement> {
    let (key, mut variant, inputs) = pixel_call(state);
    variant.flags.set(VariantFlags::POINT_SPRITE, is_sprite);
    let air = emitter
        .fixed_pixel(&key, variant)
        .expect("the state has a stage");
    let vertices: Vec<_> = pixels.iter().flat_map(Given::attributes).collect();
    let image = |stage: &pixel::Stage| stage.texture.map_or(Image::Varied, Texture::image);
    let call = Draw {
        size: TILE * TILES,
        vertex: vec![floats(0, &vertices)],
        pixel: inputs.pixel_buffers(),
        textures: state.stages.iter().map(image).collect(),
        points: true,
        tile: Some(TILE),
    };
    let targets = Targets {
        attributes: 0,
        colors: 1,
    };
    let feeding = feeding_stage(&PixelShader::Fixed(&key).varyings(variant));
    let result = metal::draw(
        &Source::Msl(&feeding),
        &Source::Air(air.bytes()),
        &targets,
        &call,
    )?;
    let mut judgement = Judgement::default();
    for (tile, given) in pixels.iter().enumerate() {
        // Another pixel of the point for every vertex.
        let [column, line] = [tile * 3 % TILE, tile * 5 / 8 % TILE];
        let at = (tile / TILES * TILE + line) * TILES * TILE + tile % TILES * TILE + column;
        let sprite = is_sprite.then(|| {
            [column, line].map(|place| {
                let place = f64::from(u16::try_from(place).expect("a small tile"));
                Number::new((place + 0.5) / 8.0, 1e-5)
            })
        });
        let (is_kept, color) = pixel::run(state, &given.pixel(sprite));
        let shown = result[0][at];
        let is_drawn = !is_clear(shown);
        judge_drawn(&mut judgement, of_pixel("test", tile), is_kept, is_drawn);
        if is_drawn {
            judgement.row(&|| of_pixel("color", tile), color, shown);
        }
    }
    Some(judgement)
}
