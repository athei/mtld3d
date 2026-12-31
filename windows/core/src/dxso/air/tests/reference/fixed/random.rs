//! Random fixed-function states an application can set, held against the interpreter.
//!
//! The quick tests draw the same few states of each stage every time. The
//! tests named `many_random_fixed`, which are ignored, draw many more from
//! other seeds, each a part of them. In the directory `windows`:
//!
//! ```text
//! cargo nextest run -p mtld3d-core --target aarch64-apple-darwin \
//!     --run-ignored only --no-fail-fast -j 4 many_random_fixed
//! ```
//!
//! Those named `fresh_random_fixed` draw as many from the seeds of the day.
//!
//! A failure prints the line that draws its seed alone. Put it into
//! `a_single_fixed_seed` and run that test.
//!
//! Most numbers are ordinary; now and then one is an edge: a light at the
//! vertex, a matrix without an inverse, fog without a range, a zero vector.

use std::ops::Range;

use mtld3d_types::{
    D3DLIGHT_DIRECTIONAL, D3DLIGHT_POINT, D3DLIGHT_SPOT, D3DTA_ALPHAREPLICATE, D3DTA_COMPLEMENT,
    D3DTA_CURRENT, D3DTA_DIFFUSE, D3DTA_TEXTURE, D3DTOP_ADDSMOOTH, D3DTOP_BLENDCURRENTALPHA,
    D3DTOP_BUMPENVMAP, D3DTOP_BUMPENVMAPLUMINANCE, D3DTOP_DISABLE, D3DTOP_DOTPRODUCT3, D3DTOP_LERP,
    D3DTOP_MODULATEALPHA_ADDCOLOR, D3DTOP_SELECTARG1, D3DTTFF_PROJECTED,
};

use super::{
    super::{
        super::scene::{IS_MICROSOFT, Random},
        Judgement, note,
        number::{Number, Truth},
        random::{part, part_of_today},
    },
    draws::{Given, VERTICES},
    pixel::{self, Operation, PixelFog, Stage, StageFlags, Texture},
    stages::{drawable_pixel, drawable_vertex, judge_pixels, judge_vertices},
    vertex::{
        self, BONES, Coordinate, Elements, Flags, Fog, IDENTITY, LIGHTS, Layout, Light, Lighting,
        LightingFlags, Material, Matrix, PLANES, Point, STAGES, Sources, Vertex,
    },
};
use crate::dxso::air::Emitter;

/// States of each stage in the quick run.
const QUICK: Range<u64> = 0..60;

/// Whether something that happens once in `times` happens.
fn once_in(random: &mut Random, times: usize) -> bool {
    random.below(times) == 0
}

fn numbers<const N: usize>(random: &mut Random, low: f32, high: f32) -> [f32; N] {
    std::array::from_fn(|_| random.between(low, high))
}

fn whole(random: &mut Random, end: usize) -> u32 {
    u32::try_from(random.below(end)).expect("a small number")
}

fn any_color(random: &mut Random) -> u32 {
    u32::try_from(random.below(65536) << 16 | random.below(65536)).expect("32 bits")
}

/// A colour of a light or a material, a bright or a negative one now and then.
fn float_color(random: &mut Random) -> [f32; 4] {
    match random.below(12) {
        0 => [0.0; 4],
        1 => numbers(random, -1.0, 4.0),
        _ => numbers(random, 0.0, 1.0),
    }
}

/// A turn, a stretch and a move: a matrix with `(0, 0, 0, 1)` in its last column.
fn affine(random: &mut Random, offset: f32, is_view: bool) -> Matrix {
    let mut matrix = IDENTITY;
    for line in &mut matrix[..3] {
        line[..3].copy_from_slice(&numbers::<3>(random, -1.0, 1.0));
    }
    matrix[3][..3].copy_from_slice(&numbers::<3>(random, -offset, offset));
    // The renderer takes the planes back to world space through the inverse of the view.
    if !is_view && once_in(random, 16) {
        // Flat along one axis, so there is no inverse.
        matrix[random.below(3)] = [0.0; 4];
    }
    matrix
}

fn elements(random: &mut Random) -> Elements {
    let mut elements = Elements::empty();
    elements.set(Elements::NORMAL, !once_in(random, 5));
    elements.set(Elements::DIFFUSE, !once_in(random, 3));
    elements.set(Elements::SPECULAR, !once_in(random, 3));
    elements.set(Elements::POINT_SIZE, once_in(random, 4));
    elements.set(Elements::INDICES, once_in(random, 2));
    elements
}

fn layout(random: &mut Random) -> Layout {
    Layout {
        is_screen: once_in(random, 6),
        elements: elements(random),
        weights: u8::try_from(random.below(5)).expect("at most four"),
        sets: (0..random.below(STAGES + 1))
            .map(|_| u8::try_from(1 + random.below(4)).expect("at most four"))
            .collect(),
    }
}

fn light(random: &mut Random) -> Light {
    let phi = random.between(0.1, 3.1);
    let is_sharp = once_in(random, 6);
    Light {
        kind: [D3DLIGHT_POINT, D3DLIGHT_SPOT, D3DLIGHT_DIRECTIONAL][random.below(3)],
        diffuse: float_color(random),
        specular: float_color(random),
        ambient: float_color(random),
        position: numbers(random, -4.0, 4.0),
        direction: numbers(random, -1.0, 1.0),
        range: if once_in(random, 4) {
            random.between(0.0, 6.0)
        } else {
            1000.0
        },
        falloff: [0.0, 1.0, random.between(0.1, 4.0)][random.below(3)],
        attenuation: match random.below(4) {
            0 => [1.0, 0.0, 0.0],
            1 => [0.0, 1.0, 0.0],
            2 => [0.0, 0.0, 0.5],
            _ => numbers(random, 0.0, 1.0),
        },
        theta: if is_sharp {
            phi
        } else {
            phi * random.between(0.0, 0.9)
        },
        phi,
    }
}

fn lighting(random: &mut Random) -> Lighting {
    Lighting {
        ambient: any_color(random),
        material: Material {
            diffuse: float_color(random),
            ambient: float_color(random),
            specular: float_color(random),
            emissive: float_color(random),
            power: [0.0, 1.0, random.between(0.0, 40.0)][random.below(3)],
        },
        sources: (!once_in(random, 4)).then(|| Sources {
            diffuse: whole(random, 3),
            ambient: whole(random, 3),
            specular: whole(random, 3),
            emissive: whole(random, 3),
        }),
        flags: if once_in(random, 3) {
            LightingFlags::empty()
        } else {
            LightingFlags::SPECULAR
        },
        lights: (0..random.below(LIGHTS + 1))
            .map(|_| light(random))
            .collect(),
    }
}

fn fog(random: &mut Random, start: f32, end: f32) -> Fog {
    let start = random.between(start, end);
    Fog {
        mode: whole(random, 4),
        is_ranged: once_in(random, 2),
        start,
        end: if once_in(random, 8) {
            start
        } else {
            random.between(start, end) + 0.1
        },
        density: random.between(0.0, 1.5) / end,
    }
}

fn vertex_state(random: &mut Random, layout: &Layout) -> vertex::State {
    let is_indexed = layout.elements.contains(Elements::INDICES) && once_in(random, 2);
    let blend = match random.below(5) {
        0 if is_indexed => Some(1),
        count @ 2..5 if layout.weights + 1 >= u8::try_from(count).expect("at most four") => {
            u8::try_from(count).ok()
        }
        _ => None,
    };
    let mut view = affine(random, 1.0, true);
    view[3][2] = random.between(5.0, 9.0);
    let [near, far] = [random.between(0.5, 2.0), random.between(14.0, 60.0)];
    let depth = far / (far - near);
    let [x, y] = numbers(random, 0.5, 2.0);
    let projection = if once_in(random, 4) {
        [
            [x / 6.0, 0.0, 0.0, 0.0],
            [0.0, y / 6.0, 0.0, 0.0],
            [0.0, 0.0, 1.0 / (far - near), 0.0],
            [0.0, 0.0, -near / (far - near), 1.0],
        ]
    } else {
        let [slant, shift] = numbers(random, -0.1, 0.1);
        [
            [x, 0.0, 0.0, 0.0],
            [0.0, y, 0.0, 0.0],
            [slant, shift, depth, 1.0],
            [0.0, 0.0, -near * depth, 0.0],
        ]
    };
    vertex::State {
        world: (0..BONES).map(|_| affine(random, 1.0, false)).collect(),
        view,
        projection,
        viewport: [[0.0, 0.0, 640.0, 480.0], [32.0, 16.0, 800.0, 600.0]][random.below(2)],
        blend,
        flags: {
            let mut flags = Flags::empty();
            flags.set(Flags::INDEXED, is_indexed);
            flags.set(Flags::NORMALIZES, once_in(random, 2));
            flags.set(Flags::LOCAL_VIEWER, once_in(random, 2));
            flags
        },
        lighting: (!once_in(random, 4)).then(|| lighting(random)),
        fog: once_in(random, 2).then(|| fog(random, 1.0, 20.0)),
        coordinates: std::array::from_fn(|_| Coordinate {
            index: whole(random, 5) << 16 | whole(random, STAGES),
            flags: whole(random, 5)
                | if once_in(random, 3) {
                    D3DTTFF_PROJECTED
                } else {
                    0
                },
            matrix: std::array::from_fn(|_| numbers(random, -2.0, 2.0)),
        }),
        point: Point {
            size: random.between(0.0, 40.0),
            smallest: random.between(1.0, 4.0),
            largest: random.between(4.0, 60.0),
            scale: once_in(random, 2).then(|| {
                let mut factors = numbers(random, 0.0, 1.0);
                factors[2] *= 0.2;
                factors
            }),
        },
        planes: (0..random.below(PLANES + 1) * random.below(2))
            .map(|_| {
                let [x, y, z] = numbers(random, -1.0, 1.0);
                [x, y, z, random.between(-0.5, 3.0)]
            })
            .collect(),
        depth_bias: if once_in(random, 3) {
            random.between(-0.05, 0.05)
        } else {
            0.0
        },
    }
}

fn vertex(random: &mut Random, state: &vertex::State, layout: &Layout) -> Vertex {
    let position = if layout.is_screen {
        let [left, top, width, height] = state.viewport;
        [
            f32::mul_add(width, random.between(0.05, 0.95), left),
            f32::mul_add(height, random.between(0.05, 0.95), top),
            random.between(0.0, 1.0),
            random.between(0.1, 2.0),
        ]
    } else {
        let [x, y, z] = numbers(random, -1.5, 1.5);
        // The last lane of a position is not read.
        [x, y, z, 7.0]
    };
    let normal = if once_in(random, 12) {
        [0.0; 3]
    } else {
        numbers(random, -1.0, 1.0)
    };
    Vertex {
        position,
        normal,
        colors: std::array::from_fn(|_| {
            if once_in(random, 4) {
                numbers(random, -0.5, 1.5)
            } else {
                numbers(random, 0.0, 1.0)
            }
        }),
        sets: std::array::from_fn(|_| numbers(random, -2.0, 2.0)),
        weights: numbers(random, -0.2, 0.6),
        indices: std::array::from_fn(|_| {
            u8::try_from(random.below(BONES)).expect("a small number")
        }),
        point_size: random.between(0.0, 40.0),
    }
}

/// An argument that names any register, a texture where there is one.
fn argument(random: &mut Random, has_texture: bool) -> u32 {
    let mut register = whole(random, 7);
    if register == D3DTA_TEXTURE && !has_texture && !once_in(random, 4) {
        register = [D3DTA_CURRENT, D3DTA_DIFFUSE][random.below(2)];
    }
    let flag = |is_set: bool, bit: u32| if is_set { bit } else { 0 };
    register
        | flag(once_in(random, 4), D3DTA_COMPLEMENT)
        | flag(once_in(random, 6), D3DTA_ALPHAREPLICATE)
}

fn operation(random: &mut Random, is_color: bool, has_texture: bool) -> Operation {
    let mut ops: Vec<u32> = (D3DTOP_SELECTARG1..=D3DTOP_BLENDCURRENTALPHA).collect();
    ops.extend([D3DTOP_DOTPRODUCT3 + 1, D3DTOP_LERP, D3DTOP_ADDSMOOTH]);
    if is_color {
        ops.extend(D3DTOP_MODULATEALPHA_ADDCOLOR..D3DTOP_BUMPENVMAP);
        ops.push(D3DTOP_DOTPRODUCT3);
    } else {
        ops.push(D3DTOP_DISABLE);
    }
    Operation {
        op: ops[random.below(ops.len())],
        arguments: std::array::from_fn(|_| argument(random, has_texture)),
    }
}

fn stage(random: &mut Random, is_sprite: bool) -> Stage {
    const PLAIN: [Texture; 6] = [
        Texture::Flat,
        Texture::Shadow,
        Texture::Depth { is_red: false },
        Texture::Depth { is_red: true },
        Texture::Four { is_alpha: false },
        Texture::Four { is_alpha: true },
    ];
    let texture = (!once_in(random, 4)).then(|| match random.below(12) {
        at @ 0..6 => PLAIN[at],
        6 if !is_sprite => Texture::Volume,
        7 | 8 if !is_sprite => Texture::Cube,
        9 | 10 => Texture::Signed,
        _ => Texture::Flat,
    });
    let mut color = operation(random, true, texture.is_some());
    // The coordinate of a sprite changes from pixel to pixel, so a moved one has another level.
    if !is_sprite && once_in(random, 4) {
        color.op = [D3DTOP_BUMPENVMAP, D3DTOP_BUMPENVMAPLUMINANCE][random.below(2)];
    }
    Stage {
        color,
        alpha: operation(random, false, texture.is_some()),
        flags: {
            let mut flags = StageFlags::empty();
            flags.set(StageFlags::TEMPORARY, once_in(random, 5));
            flags.set(StageFlags::PROJECTED, !is_sprite && once_in(random, 3));
            flags
        },
        constant: any_color(random),
        texture,
        bump: numbers(random, -1.0, 1.0),
        luminance: numbers(random, -0.5, 1.5),
    }
}

fn pixel_state(random: &mut Random, is_sprite: bool) -> pixel::State {
    let mut stages = std::array::from_fn(|_| stage(random, is_sprite));
    let used = [1, 1, 2, 2, 3, 4, 6, 8][random.below(8)];
    for stage in &mut stages[used..] {
        stage.color.op = D3DTOP_DISABLE;
    }
    pixel::State {
        stages,
        factor: any_color(random),
        flags: {
            let mut flags = pixel::Flags::empty();
            flags.set(pixel::Flags::ADDS_SPECULAR, once_in(random, 3));
            flags.set(pixel::Flags::SRGB, once_in(random, 6));
            flags
        },
        alpha_test: once_in(random, 3).then(|| {
            let reference = u8::try_from(random.below(256)).expect("8 bits");
            (1 + whole(random, 8), reference)
        }),
        fog: once_in(random, 2).then(|| PixelFog {
            color: any_color(random),
            table: once_in(random, 2).then(|| {
                let mut fog = fog(random, 0.0, 1.5);
                fog.mode = 1 + whole(random, 3);
                (fog, random.between(-0.1, 0.1))
            }),
            reads_w: once_in(random, 2),
        }),
    }
}

fn given(random: &mut Random) -> Given {
    Given {
        colors: std::array::from_fn(|_| numbers(random, 0.0, 1.0)),
        coordinates: std::array::from_fn(|_| {
            let [x, y, z] = numbers(random, -2.0, 2.0);
            [x, y, z, random.between(0.5, 2.0)]
        }),
        fog: random.between(-0.5, 1.5),
        depth: random.between(0.05, 0.95),
        w: random.between(0.5, 2.0),
    }
}

/// Which half of the pipeline a seed is for.
#[derive(Debug)]
enum Half {
    Vertex,
    Pixel,
}

impl Half {
    /// Judge the draw of a seed; the text is its state.
    fn judge(&self, seed: u64) -> (Judgement, String) {
        let random = &mut Random::new(seed);
        let emitter = &mut Emitter::new();
        match self {
            Self::Vertex => {
                let layout = layout(random);
                let mut state = drawable_vertex(vertex_state(random, &layout), &layout);
                let vertices: Vec<_> = (0..VERTICES)
                    .map(|_| vertex(random, &state, &layout))
                    .collect();
                let judgement = judge_vertices(emitter, &state, &layout, &vertices);
                state.world.truncate(1);
                (judgement, format!("{layout:?}\n{state:?}"))
            }
            Self::Pixel => {
                let is_sprite = once_in(random, 6);
                let state = drawable_pixel(pixel_state(random, is_sprite));
                let pixels: Vec<_> = (0..VERTICES).map(|_| given(random)).collect();
                let judgement = judge_pixels(emitter, &state, is_sprite, &pixels);
                (judgement, format!("sprite {is_sprite} {state:?}"))
            }
        }
    }
}

/// Fail if a state of these seeds draws what D3D9 does not define, or if they leave much open.
///
/// A state whose alpha is the reference of its alpha test leaves every pixel
/// open. That is one in thousands, so one in a hundred may.
fn check(half: &Half, seeds: Range<u64>) {
    const SHOWN: usize = 3;
    /// Of a hundred numbers of all draws, those the devices have to agree on.
    const LEAST: usize = 80;
    let mut failing = Vec::new();
    let mut shown = Vec::new();
    let mut silent = Vec::new();
    let mut compared = [0; 2];
    let most = seeds.clone().count() / 100;
    for seed in seeds {
        let (judgement, state) = half.judge(seed);
        let Judgement { judged, apart, .. } = judgement;
        note(&format!("seed {seed} of fixed {half:?}"), judged, apart);
        compared = [compared[0] + judged, compared[1] + apart];
        if judgement.failures.is_empty() {
            // The devices leave a number open where they differ, so there a draw
            // counts with one for every second vertex or pixel.
            let is_enough = if IS_MICROSOFT {
                judged * 2 >= VERTICES
            } else {
                judgement.says_enough()
            };
            if !is_enough {
                silent.push(seed);
            }
            continue;
        }
        failing.push(seed);
        if failing.len() <= SHOWN {
            shown.push(format!(
                "{:#?}\n{state}\nrun it alone: check(&Half::{half:?}, {seed}..{});",
                judgement.texts(),
                seed + 1
            ));
        }
    }
    let shown = shown.join("\n\n");
    assert!(
        failing.is_empty(),
        "the seeds {failing:?} of {half:?} differ\n{shown}"
    );
    assert!(
        silent.len() <= most,
        "the seeds {silent:?} of {half:?} leave most open"
    );
    let [judged, apart] = compared;
    assert!(
        judged * 100 >= (judged + apart) * LEAST,
        "the devices leave too much of {half:?} apart: {judged} judged, {apart} apart"
    );
}

#[test]
fn random_fixed_vertex_states() {
    check(&Half::Vertex, QUICK);
}

#[test]
fn random_fixed_pixel_states() {
    check(&Half::Pixel, QUICK);
}

/// A normal goes through the inverse of a matrix however small its determinant is.
///
/// It stays as it is where the determinant is zero. Random matrices are
/// neither small nor nearly flat.
#[test]
fn a_small_matrix_turns_its_normal() {
    let layout = Layout {
        is_screen: false,
        elements: Elements::NORMAL,
        weights: 0,
        sets: Vec::new(),
    };
    let turn = [[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]];
    for scales in [
        [1e-2; 3],
        [9e-5; 3],
        [1e-6; 3],
        [1e-8; 3],
        [1e-11; 3],
        [1.0, 1.0, 1e-3],
        [1.0, 1.0, 1e-6],
        [1.0, 1e-6, 1e-6],
        [1.0, 1.0, 0.0],
    ] {
        let random = &mut Random::new(0);
        let mut state = vertex_state(random, &layout);
        let mut world = IDENTITY;
        for ((to, from), scale) in world.iter_mut().zip(turn).zip(scales) {
            to[..3].copy_from_slice(&from.map(|lane: f32| lane * scale));
        }
        state.world = vec![world];
        state.view = IDENTITY;
        state.view[3][2] = 6.0;
        state.blend = None;
        state.flags = Flags::NORMALIZES;
        let mut lighting = lighting(random);
        lighting.sources = None;
        lighting.ambient = 0;
        lighting.flags = LightingFlags::empty();
        lighting.material.diffuse = [1.0; 4];
        lighting.material.emissive = [0.0; 4];
        // A light along each axis, for a lane of the colour each.
        lighting.lights = (0..3)
            .map(|axis| {
                let along =
                    |value: f32| std::array::from_fn(|at| if at == axis { value } else { 0.0 });
                let [x, y, z] = along(1.0);
                Light {
                    kind: D3DLIGHT_DIRECTIONAL,
                    direction: along(-1.0),
                    diffuse: [x, y, z, 0.0],
                    ambient: [0.0; 4],
                    ..light(random)
                }
            })
            .collect();
        state.lighting = Some(lighting);
        let vertices: Vec<_> = [[0.6, 0.5, 0.4], [-0.1, 0.2, 0.9], [0.7, -0.3, 0.2]]
            .map(|normal| Vertex {
                normal,
                position: [0.1, 0.2, 0.3, 1.0],
                ..vertex(random, &state, &layout)
            })
            .into();
        let judgement = judge_vertices(&mut Emitter::new(), &state, &layout, &vertices);
        judgement.assert(&format!("a world scaled by {scales:?}"));
    }
}

/// The second of two bump stages moves nothing, unless the first has no texture.
///
/// Random states rarely have two in a row of which the first has none.
#[test]
fn a_row_of_bump_stages_starts_at_one_with_a_texture() {
    let bumps = [D3DTOP_BUMPENVMAP, D3DTOP_BUMPENVMAPLUMINANCE];
    let textures = [None, Some(Texture::Signed)];
    for (index, first) in bumps.into_iter().enumerate() {
        for texture in textures {
            let random = &mut Random::new(u64::from(first) + 1);
            let mut state = pixel_state(random, false);
            state.alpha_test = None;
            state.fog = None;
            for (own, (op, texture)) in state.stages.iter_mut().zip([
                (first, texture),
                (bumps[1 - index], Some(Texture::Signed)),
                (D3DTOP_SELECTARG1, Some(Texture::Flat)),
                (D3DTOP_DISABLE, None),
            ]) {
                own.color = Operation {
                    op,
                    arguments: [D3DTA_CURRENT, D3DTA_TEXTURE, D3DTA_CURRENT],
                };
                if own.color.op != D3DTOP_SELECTARG1 {
                    own.color.arguments[1] = D3DTA_CURRENT;
                }
                own.texture = texture;
                own.flags = StageFlags::empty();
            }
            let state = drawable_pixel(state);
            let pixels: Vec<_> = (0..VERTICES).map(|_| given(random)).collect();
            let judgement = judge_pixels(&mut Emitter::new(), &state, false, &pixels);
            judgement.assert(&format!("{first} with {texture:?}"));
        }
    }
}

/// The larger of two highlights of opposite signs decides the colour, however large both are.
///
/// A normal of length four gives cosines of 4 and 8 / sqrt(5), whose 40th
/// powers are about 1.2e24 and 1.4e22. Random states rarely have such a pair.
#[test]
fn two_large_highlights_keep_their_order() {
    let layout = Layout {
        is_screen: false,
        elements: Elements::NORMAL,
        weights: 0,
        sets: Vec::new(),
    };
    let random = &mut Random::new(0);
    let mut state = vertex_state(random, &layout);
    state.world = vec![IDENTITY];
    state.view = IDENTITY;
    state.view[3][2] = 6.0;
    state.flags = Flags::empty();
    let mut lighting = lighting(random);
    lighting.sources = None;
    lighting.flags = LightingFlags::SPECULAR;
    lighting.material.specular = [1.0; 4];
    lighting.material.power = 40.0;
    lighting.lights = [([0.0, 0.0, 1.0], 0.5), ([0.0, 0.8, 0.6], -1.0)]
        .map(|(direction, specular)| Light {
            kind: D3DLIGHT_DIRECTIONAL,
            direction,
            specular: [specular; 4],
            ..light(random)
        })
        .into();
    state.lighting = Some(lighting);
    let mut vertex = vertex(random, &state, &layout);
    vertex.normal = [0.0, 0.0, -4.0];
    let [_, specular] = vertex::run(&state, &layout, &vertex).colors;
    let is_white = |lane: &Number| Number::exact(0.99).less(*lane) == Truth::Yes;
    assert!(specular.iter().all(is_white), "{specular:?}");
    let judgement = judge_vertices(&mut Emitter::new(), &state, &layout, &[vertex]);
    judgement.assert("two large highlights");
}

#[test]
#[ignore = "one of many, for a change to the emitter"]
fn many_random_fixed_vertex_states_1() {
    check(&Half::Vertex, part(0));
}

#[test]
#[ignore = "one of many, for a change to the emitter"]
fn many_random_fixed_vertex_states_2() {
    check(&Half::Vertex, part(1));
}

#[test]
#[ignore = "one of many, for a change to the emitter"]
fn many_random_fixed_vertex_states_3() {
    check(&Half::Vertex, part(2));
}

#[test]
#[ignore = "one of many, for a change to the emitter"]
fn many_random_fixed_vertex_states_4() {
    check(&Half::Vertex, part(3));
}

#[test]
#[ignore = "one of many, for a change to the emitter"]
fn many_random_fixed_pixel_states() {
    check(&Half::Pixel, part(0).start..part(3).end);
}

#[test]
#[ignore = "one of many, with the seeds of the day"]
fn fresh_random_fixed_vertex_states_1() {
    check(&Half::Vertex, part_of_today(0));
}

#[test]
#[ignore = "one of many, with the seeds of the day"]
fn fresh_random_fixed_vertex_states_2() {
    check(&Half::Vertex, part_of_today(1));
}

#[test]
#[ignore = "one of many, with the seeds of the day"]
fn fresh_random_fixed_vertex_states_3() {
    check(&Half::Vertex, part_of_today(2));
}

#[test]
#[ignore = "one of many, with the seeds of the day"]
fn fresh_random_fixed_vertex_states_4() {
    check(&Half::Vertex, part_of_today(3));
}

#[test]
#[ignore = "one of many, with the seeds of the day"]
fn fresh_random_fixed_pixel_states() {
    check(&Half::Pixel, part_of_today(0).start..part_of_today(3).end);
}

#[test]
#[ignore = "for the line a failure prints"]
fn a_single_fixed_seed() {
    check(&Half::Vertex, 0..1);
}
