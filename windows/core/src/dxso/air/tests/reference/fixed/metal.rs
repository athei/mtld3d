//! Draws the fixed-function AIR stages from D3D9 state on the GPU of a Mac.
//!
//! The state goes through the renderer's own [`FfState`], which makes the
//! key and the constant rows, so a wrong key fails as a wrong shader does.
//! Every vertex is a point in a viewport of its own, [`TILE`] pixels wide.

use std::{fmt::Write, mem::MaybeUninit};

use mtld3d_types::{RENDER_STATE_COUNT, render_state_defaults};

use super::{
    super::{
        super::{
            image::Image,
            metal::{self, Draw, Source, Targets},
            scene::{
                COLORS, Inputs, PixelShader, Varyings, VertexShader, floats, showing_pixel_stage,
            },
        },
        Judgement, is_clear,
        number::Number,
    },
    calls::{self, Call, matrix},
    draws::{
        Given, TILE, TILES, attributes, find_pixel, judge_clip, judge_pixel, judge_vertex,
        of_vertex,
    },
    pixel::{self, Texture},
    vertex::{self, Elements, Layout, STAGES, Vertex},
};
use crate::{
    convert::{FfVsLayout, FfVsLayoutFlags},
    dxso::{
        FfPsKey, FfVsKey, MAX_LINKED_INPUTS, PS_ENTRY, ProgramReads, VS_ENTRY, VariantFlags,
        VariantKey,
        air::{Emitter, limits_colors},
    },
    ff_state::{FfState, build_fog_color_bytes},
    scratch::ScratchArena,
    vs_draw::VsDrawState,
};

/// The factor between the pixels of the application and those of the target.
const RENDER_SCALE: f32 = 1.25;

/// The size of the points that show their places.
const PLACED: f32 = 8.0;
/// How far the place of a point may be off, in pixels of its tile.
///
/// The rasterizer has 256 steps per pixel. The half pixel between the centres
/// of D3D9 and Metal is 0.005 or more here, so a wider bound would hide it.
const PLACING: f64 = 0.0019;

/// The state of the renderer after some calls, with the clip planes.
fn taken(calls: &[Call]) -> (FfState, [u32; RENDER_STATE_COUNT], Vec<[f32; 4]>) {
    let mut ff = FfState::new();
    let mut states = render_state_defaults();
    let mut planes = Vec::new();
    for call in calls {
        match *call {
            Call::Render(state, value) => {
                states[usize::try_from(state).expect("a render state")] = value;
            }
            Call::Stage(stage, kind, value) => {
                let stage = usize::try_from(stage).expect("a stage");
                ff.set_texture_stage_state(stage, kind as usize, value);
            }
            Call::Transform(index, ref matrix) => {
                ff.set_transform(index, matrix);
            }
            Call::Plane(index, plane) => {
                assert_eq!(
                    usize::try_from(index),
                    Ok(planes.len()),
                    "the planes in order"
                );
                planes.push(plane);
            }
            Call::Material(ref material) => ff.set_material(material),
            Call::Light(index, ref light) => {
                ff.set_light_at(index, light);
                ff.set_light_enabled_at(index, true);
            }
        }
    }
    (ff, states, planes)
}

/// The key the renderer makes of a vertex state, and the buffers it binds.
fn vertex_call(state: &vertex::State, layout: &Layout) -> (FfVsKey, Inputs) {
    let (ff, states, planes) = taken(&calls::of_vertex(state));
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
        state.point.size.to_bits(),
        &matrix(&state.view),
        &planes,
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

/// The keys the renderer makes of a pixel state, and the buffers it binds.
fn pixel_call(state: &pixel::State) -> (FfPsKey, VariantKey, Inputs) {
    let (ff, states, _) = taken(&calls::of_pixel(state));
    let bound = state.stages.iter().rev().fold(0, |bound, stage| {
        bound << 1 | u8::from(stage.texture.is_some())
    });
    let key = ff.build_ps_key(&states, bound).canonical();
    let mut variant = ff.variant_key(&states, false, true);
    for (slot, stage) in state.stages.iter().enumerate() {
        let bit = 1 << slot;
        match stage.texture {
            None | Some(Texture::Flat | Texture::Signed) => {}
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
    let reads = ProgramReads::fixed_function(key.sampled_stage_mask(), limits_colors(&key));
    let variant = reads.narrow_ps_variant(variant);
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

fn rows_of(bytes: &[u8]) -> Vec<[f32; 4]> {
    let (floats, _) = bytes.as_chunks::<4>();
    let floats: Vec<_> = floats
        .iter()
        .map(|lane| f32::from_le_bytes(*lane))
        .collect();
    floats.as_chunks().0.to_vec()
}

/// Judge the AIR vertex stage of a state for some vertices.
pub fn judge_vertices(
    emitter: &mut Emitter,
    state: &vertex::State,
    layout: &Layout,
    vertices: &[Vertex],
) -> Judgement {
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
    let sizes = draw(&measuring_stage(&varyings), 1, &inputs);
    inputs.point[1..3].fill(PLACED);
    let places = draw(&placing_stage(&varyings), 1, &inputs);
    // A point wide enough to cover its tile from any place in it.
    inputs.point[1..3].fill(64.0);
    let shown = draw(&showing_pixel_stage(&varyings), COLORS, &inputs);
    let names: Vec<_> = varyings.shown().collect();
    let mut judgement = Judgement::default();
    for (tile, vertex) in vertices.iter().enumerate() {
        let expected = vertex::run(state, layout, vertex);
        let at = drawn_pixel(&shown[0], tile);
        judge_clip(&mut judgement, state, &expected, tile, at.is_some());
        judge_vertex(&mut judgement, &expected, tile, |name| {
            let number = names.iter().position(|other| *other == name);
            let number = number.expect("a varying");
            let at = at?;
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
    judgement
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

/// The part of a state of the pixel stage the renderer draws, which is all of it.
pub const fn drawable_pixel(state: pixel::State) -> pixel::State {
    state
}

/// The part of a state of the vertex stage the renderer draws, which is all of it.
pub const fn drawable_vertex(state: vertex::State, _: &Layout) -> vertex::State {
    state
}

/// Judge the AIR pixel stage of a state for some pixels.
///
/// As a point sprite every stage has the place within the point as its
/// coordinate.
pub fn judge_pixels(
    emitter: &mut Emitter,
    state: &pixel::State,
    is_sprite: bool,
    pixels: &[Given],
) -> Judgement {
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
    );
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
        judge_pixel(
            &mut judgement,
            state,
            tile,
            &given.pixel(sprite),
            result[0][at],
        );
    }
    judgement
}

/// The first drawn pixel of a tile.
fn drawn_pixel(target: &[[f32; 4]], tile: usize) -> Option<usize> {
    find_pixel(tile, |at| !is_clear(target[at]))
}
