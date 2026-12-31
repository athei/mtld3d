//! The samples of the texture stages, bump environments and the end of the pixel stage.

use mtld3d_types::{
    D3DTA_CONSTANT, D3DTA_CURRENT, D3DTA_DIFFUSE, D3DTA_SPECULAR, D3DTA_TEXTURE, D3DTOP_BUMPENVMAP,
    D3DTOP_BUMPENVMAPLUMINANCE, D3DTOP_MODULATE, D3DTOP_SELECTARG1,
};

use super::{
    super::super::tests::{
        program::{ADD, MOV, MUL, Program, TEXLD, a, oc, r, s, v},
        reference,
    },
    stages::{inputs, select, stage, textured},
    *,
};
use crate::dxso::{DeclUsage, TextureType};

const PLAIN: VariantKey = VariantKey::DEFAULT;

/// The colour of a cascade; the coordinate of stage 0 is `coordinate`.
fn sampled(name: &str, key: &FfPsKey, variant: VariantKey, coordinate: [f32; 4]) -> [f32; 4] {
    let mut inputs = inputs();
    inputs.set_coordinate(0, coordinate);
    color(name, key, variant, &inputs)
}

/// Each type of texture takes the lanes it has dimensions, after a division where one is asked.
#[test]
fn each_texture_type_is_sampled_and_projected() {
    let flat = |x, y| Image::varied_texel([x, y], 0);
    let volume = VariantKey {
        volume_sampler_mask: 1,
        ..PLAIN
    };
    let depth = VariantKey {
        depth_sampler_mask: 1,
        depth_fetch_mask: 1,
        ..PLAIN
    };
    let mut key = cascade([textured(select(D3DTA_TEXTURE))]);
    for (name, variant, projected, coordinate, expected) in [
        ("flat", PLAIN, 0, [0.6875, 0.375, 0.0, 2.0], flat(5, 1)),
        ("projected", PLAIN, 1, [0.6875, 0.75, 9.0, 2.0], flat(2, 1)),
        (
            "divided by zero",
            PLAIN,
            1,
            [0.6875, 0.75, 9.0, 0.0],
            flat(0, 0),
        ),
        (
            "other stage",
            PLAIN,
            2,
            [0.6875, 0.375, 0.0, 2.0],
            flat(5, 1),
        ),
        (
            "volume",
            volume,
            0,
            [0.1875, 0.125, 0.75, 2.0],
            [1.0, 0.0, 1.0, 0.0],
        ),
        (
            "projected volume",
            volume,
            1,
            [0.4375, 0.25, 1.5, 2.0],
            [1.0, 0.0, 1.0, 0.0],
        ),
        (
            "depth",
            depth,
            1,
            [0.6875, 0.75, 1.5, 2.0],
            [10.0 / 128.0; 4],
        ),
    ] {
        key.tt_projected_mask = projected;
        let color = sampled(name, &key, variant, coordinate);
        assert_close(name, color, expected);
    }
}

/// A cube has no projection, so a negative divisor turns no direction; it does in the twin.
#[test]
fn a_projected_cube_keeps_its_direction() {
    let cube = VariantKey {
        cube_sampler_mask: 1,
        ..PLAIN
    };
    let mut key = cascade([textured(select(D3DTA_TEXTURE))]);
    key.tt_projected_mask = 1;
    let mut inputs = inputs();
    inputs.set_coordinate(0, [1.0, 0.25, 0.25, -1.0]);
    let result =
        scene::compare_fixed_pixel(&mut Emitter::new(), &key, cube, &inputs).expect("a stage");
    let comparison = result;
    // The third lane of a texel is its face, and face 0 looks along x.
    let [.., face, _] = center(&comparison.air);
    assert_eq!(face.to_bits(), 0.0_f32.to_bits());
}

/// Each stage divides by the type of its own texture.
#[test]
fn a_projected_cube_behind_a_flat_texture_keeps_its_direction() {
    let cube = VariantKey {
        cube_sampler_mask: 2,
        ..PLAIN
    };
    let mut key = cascade([
        textured(select(D3DTA_TEXTURE)),
        textured(select(D3DTA_TEXTURE)),
    ]);
    key.tt_projected_mask = 2;
    let mut inputs = inputs();
    inputs.set_coordinate(1, [1.0, 0.25, 0.25, -1.0]);
    let result =
        scene::compare_fixed_pixel(&mut Emitter::new(), &key, cube, &inputs).expect("a stage");
    let comparison = result;
    let [.., face, _] = center(&comparison.air);
    assert_eq!(face.to_bits(), 0.0_f32.to_bits());
}

/// A bump stage moves the coordinate of the next one by its texel times the matrix.
///
/// It writes no register. The displacement comes after the projection.
#[test]
fn a_bump_stage_moves_the_next_sample() {
    let mut inputs = inputs();
    let [first, second, ..] = Image::varied_texel([2, 1], 0);
    let matrix = [0.5, 0.25, -0.125, 0.75];
    inputs.bump[0] = matrix;
    // u' = u + m00 r + m10 g and v' = v + m01 r + m11 g.
    let moved = [
        products([(matrix[0], first), (matrix[2], second)]),
        products([(matrix[1], first), (matrix[3], second)]),
    ];
    // Stage 1 reads the centre of the texel at (3, 2) after the displacement.
    let target = [3.5 / 8.0, 2.5 / 4.0];
    for (divisor, projected) in [(1.0, 0), (2.0, 2)] {
        inputs.set_coordinate(
            1,
            [
                (target[0] - moved[0]) * divisor,
                (target[1] - moved[1]) * divisor,
                0.0,
                divisor,
            ],
        );
        let arguments = [D3DTA_TEXTURE, D3DTA_CURRENT, D3DTA_CURRENT];
        let bump = textured(stage(
            D3DTOP_BUMPENVMAP,
            arguments,
            D3DTOP_SELECTARG1,
            arguments,
        ));
        let mut key = cascade([bump, textured(select(D3DTA_TEXTURE))]);
        key.tt_projected_mask = projected;
        let name = format!("bump by {divisor}");
        let moved = color(&name, &key, PLAIN, &inputs);
        assert_close(&name, moved, Image::varied_texel([3, 2], 0));

        // The stage after the next one samples where its coordinate says.
        let arguments = [D3DTA_TEXTURE, D3DTA_CURRENT, D3DTA_CURRENT];
        let modulate = stage(D3DTOP_MODULATE, arguments, D3DTOP_MODULATE, arguments);
        let mut key = cascade([bump, textured(select(D3DTA_TEXTURE)), textured(modulate)]);
        key.tt_projected_mask = projected;
        inputs.set_coordinate(2, [6.5 / 8.0, 0.5 / 4.0, 0.0, 1.0]);
        let product = color("third", &key, PLAIN, &inputs);
        let [moved, own] = [[3, 2], [6, 0]].map(|place| Image::varied_texel(place, 0));
        assert_close(
            "third",
            product,
            std::array::from_fn(|lane| moved[lane] * own[lane]),
        );

        let mut key = cascade([bump, select(D3DTA_CURRENT)]);
        key.tt_projected_mask = projected;
        inputs.set_color(0, [0.25, 0.5, 0.75, 0.125]);
        let kept = color("current", &key, PLAIN, &inputs);
        assert_close("current", kept, [0.25, 0.5, 0.75, 0.125]);
    }
}

/// The stage behind two bump stages samples at its own coordinate, unscaled.
///
/// The third of a row displaces again, and so does one behind a bump stage
/// without a texture.
#[test]
fn a_displaced_bump_stage_changes_nothing() {
    let mut inputs = inputs();
    inputs.bump = [[0.5; 4]; 16];
    let own = Image::varied_texel([6, 0], 0);
    let arguments = [D3DTA_TEXTURE, D3DTA_CURRENT, D3DTA_CURRENT];
    let last = textured(select(D3DTA_TEXTURE));
    for op in [D3DTOP_BUMPENVMAP, D3DTOP_BUMPENVMAPLUMINANCE] {
        let bump = textured(stage(op, arguments, D3DTOP_SELECTARG1, arguments));
        let current = [D3DTA_CURRENT; 3];
        let empty = stage(D3DTOP_BUMPENVMAP, current, D3DTOP_SELECTARG1, current);
        for (name, key, is_own) in [
            ("two", cascade([bump, bump, last]), true),
            ("three", cascade([bump, bump, bump, last]), false),
            ("four", cascade([bump, bump, bump, bump, last]), true),
            ("no texture", cascade([empty, bump, last]), false),
        ] {
            for set in 2..5 {
                inputs.set_coordinate(set, [6.5 / 8.0, 0.5 / 4.0, 0.0, 1.0]);
            }
            let behind = color(name, &key, PLAIN, &inputs);
            let differs = behind.iter().zip(own).any(|(a, b)| (a - b).abs() > 0.01);
            assert_eq!(differs, !is_own, "{name}: {behind:?} against {own:?}");
        }
    }
}

/// The luminance of a bump stage, limited to 0 to 1, scales the colours of the next sample.
///
/// Its alpha stays.
#[test]
fn a_bump_stage_scales_the_next_sample() {
    let mut inputs = inputs();
    inputs.bump[0] = [0.0; 4];
    inputs.set_coordinate(1, [3.5 / 8.0, 2.5 / 4.0, 0.0, 1.0]);
    let third = Image::varied_texel([2, 1], 0)[2];
    let [red, green, blue, alpha] = Image::varied_texel([3, 2], 0);
    let scaled = |factor: f32| [red * factor, green * factor, blue * factor, alpha];
    let arguments = [D3DTA_TEXTURE, D3DTA_CURRENT, D3DTA_CURRENT];
    let op = D3DTOP_BUMPENVMAPLUMINANCE;
    let bump = textured(stage(op, arguments, D3DTOP_SELECTARG1, arguments));
    let key = cascade([bump, textured(select(D3DTA_TEXTURE))]);
    for (scale, offset) in [(0.5, 0.125), (0.0, 0.25), (4.0, 1.0), (-1.0, -1.0)] {
        inputs.bump[1] = [scale, offset, 0.0, 0.0];
        let factor = products([(third, scale), (1.0, offset)]).clamp(0.0, 1.0);
        let name = format!("luminance {scale} {offset}");
        let color = color(&name, &key, PLAIN, &inputs);
        assert_close(&name, color, scaled(factor));
    }
    // A stage without a texture has no luminance of its own, and the offset is left.
    let arguments = [D3DTA_CURRENT; 3];
    let bump = stage(op, arguments, D3DTOP_SELECTARG1, arguments);
    let key = cascade([bump, textured(select(D3DTA_TEXTURE))]);
    inputs.bump[1] = [0.5, 0.25, 0.0, 0.0];
    let color = color("no texture", &key, PLAIN, &inputs);
    assert_close("no texture", color, scaled(0.25));
}

/// The specular colour comes before the fog, which leaves the alpha.
#[test]
fn a_highlight_is_added_before_the_fog() {
    let mut inputs = inputs();
    inputs.set_fog(0.25);
    inputs.fog[0] = [1.0, 0.0, 0.5, 9.0];
    let mut key = cascade([select(D3DTA_DIFFUSE)]);
    key.specular_add = true;
    let fogged = VariantKey {
        flags: VariantFlags::VERTEX_FOG,
        ..PLAIN
    };
    // 0.1875 + 0.75, 0.375 + 0.25 and 0.625 + 0.5, which is limited.
    let sum = [0.9375, 0.625, 1.0, 0.25];
    let blend = [
        products([(0.25, 0.9375), (0.75, 1.0)]),
        0.25 * 0.625,
        products([(0.25, 1.0), (0.75, 0.5)]),
        0.25,
    ];
    for (name, variant, expected) in [("sum", PLAIN, sum), ("fogged sum", fogged, blend)] {
        let color = color(name, &key, variant, &inputs);
        assert_close(name, color, expected);
    }
}

/// Fog of a table takes the depth of the pixel, here halfway through a range of one half.
#[test]
fn a_fog_table_divides_by_its_range() {
    let mut inputs = inputs();
    // The feeding stage takes the depth from this attribute.
    inputs.set_attribute(1, [0.5; 4]);
    inputs.fog = [[1.0, 0.0, 0.5, 9.0], [0.25, 0.75, 9.0, 0.0]];
    let key = cascade([select(D3DTA_SPECULAR)]);
    let table = VariantKey {
        fog_table_mode: 3,
        ..PLAIN
    };
    let color = color("table", &key, table, &inputs);
    // The specular colour is (0.75, 0.25, 0.5, 0.5).
    assert_close("table", color, [0.875, 0.125, 0.5, 0.5]);
}

/// The encoding of a target is a line for dark colours and a curve above 0.0031308.
#[test]
fn an_encoded_color_changes_from_the_line_to_the_curve() {
    let mut inputs = inputs();
    let [dark, bright] = [0.003, 0.004_f32];
    inputs.set_color(0, [dark, bright, 0.5, 0.25]);
    let key = cascade([select(D3DTA_DIFFUSE)]);
    let encoded = VariantKey {
        flags: VariantFlags::SRGB_WRITE,
        ..PLAIN
    };
    let color = color("encoded", &key, encoded, &inputs);
    let curve = |value: f32| products([(1.055, value.powf(1.0 / 2.4)), (1.0, -0.055)]);
    let expected = [dark * 12.92, curve(bright), curve(0.5), 0.25];
    assert_close("encoded", color, expected);
}

/// The alpha test takes the alpha of the cascade, and a discarded pixel stays as it was.
#[test]
fn the_alpha_test_compares_the_last_alpha() {
    let mut inputs = inputs();
    inputs.alpha_reference = 0.125;
    let arguments = [D3DTA_CONSTANT, D3DTA_DIFFUSE, D3DTA_CURRENT];
    let key = cascade([stage(
        D3DTOP_MODULATE,
        arguments,
        D3DTOP_SELECTARG1,
        arguments,
    )]);
    // The alpha of the constant is the reference: equal, less or equal, greater or equal.
    for func in 1..=7_u8 {
        let variant = VariantKey {
            alpha_func: func,
            ..PLAIN
        };
        let mut emitter = Emitter::new();
        let result = scene::compare_fixed_pixel(&mut emitter, &key, variant, &inputs);
        let comparison = result.expect("a stage");
        let is_drawn = center(&comparison.air)[3].to_bits() == 0.125_f32.to_bits();
        assert_eq!(is_drawn, matches!(func, 3 | 4 | 7), "function {func}");
        let agreement = comparison.agreement();
        assert_eq!(agreement.different, 0, "function {func}");
    }
}

/// A flat colour is the one of the first vertex, in both triangles that cover the target.
#[test]
fn a_flat_color_comes_from_the_first_vertex() {
    let inputs = Inputs::new(3);
    let key = cascade([select(D3DTA_DIFFUSE)]);
    let flat = VariantKey {
        flags: VariantFlags::FLAT_SHADE,
        ..PLAIN
    };
    let comparison = scene::compare_fixed_pixel(&mut Emitter::new(), &key, flat, &inputs);
    let comparison = comparison.expect("a stage");
    // The stage in front adds 1.25 to the fourth row of a vertex for the colour.
    let of = |vertex: usize| {
        let first = vertex * 64 + 16;
        std::array::from_fn(|lane| inputs.attributes[first + lane] + 1.25)
    };
    let mut found = [false; 2];
    for &pixel in &comparison.air[0] {
        let is_first = pixel.iter().zip(of(0)).all(|(&a, b)| is_close(a, b));
        let vertex = usize::from(!is_first);
        assert_close("flat", pixel, of(vertex * 3));
        found[vertex] = true;
    }
    assert_eq!(found, [true; 2]);
}

/// A `ps_2_0` shader with the arithmetic of the cascade in the next test.
fn equal_shader() -> Program {
    let slots = [0, 1];
    let start = (0..2).fold(Program::pixel(2), |program, index| {
        program
            .declare(DeclUsage::Position, 0, v(index).all())
            .declare(DeclUsage::Position, 0, a(index).all())
    });
    let start = slots.into_iter().fold(start, |program, slot| {
        program.sampler(slot, TextureType::Texture2D).op(
            TEXLD,
            r(slot).all(),
            &[a(slot).read(), s(slot).read()],
        )
    });
    let color = r(2).write(0b0111);
    start
        .op(MUL, r(2).all().saturate(), &[r(1).read(), r(0).read()])
        .op(MUL, color.saturate(), &[r(1).read(), v(0).read()])
        .op(ADD, color.saturate(), &[r(2).read(), v(1).read()])
        .op(MOV, oc(0).all(), &[r(2).read()])
}

/// Every option of the variant with a textured cascade, against the twin and an equal shader.
#[test]
fn each_option_of_the_variant_agrees() {
    let mut key = cascade([
        textured(select(D3DTA_TEXTURE)),
        textured(stage(
            D3DTOP_MODULATE,
            [D3DTA_TEXTURE, D3DTA_DIFFUSE, D3DTA_CURRENT],
            D3DTOP_MODULATE,
            [D3DTA_TEXTURE, D3DTA_CURRENT, D3DTA_CURRENT],
        )),
    ]);
    key.specular_add = true;
    let flag = |flags| VariantKey { flags, ..PLAIN };
    let table = |fog_table_mode, flags| VariantKey {
        fog_table_mode,
        flags,
        ..PLAIN
    };
    let variants = [
        flag(VariantFlags::FLAT_SHADE),
        flag(VariantFlags::SRGB_WRITE),
        flag(VariantFlags::POINT_SPRITE),
        flag(VariantFlags::LOD_BIAS),
        VariantKey {
            sample_mask: 0b101,
            ..flag(VariantFlags::SAMPLE_MASK)
        },
        table(1, VariantFlags::empty()),
        table(2, VariantFlags::FOG_SOURCE_W),
        table(3, VariantFlags::empty()),
        table(3, VariantFlags::FOG_SOURCE_W),
        VariantKey {
            depth_sampler_mask: 0b11,
            depth_fetch_mask: 0b01,
            raw_depth_red_mask: 0b01,
            ..PLAIN
        },
        VariantKey {
            fetch4_mask: 0b11,
            fetch4_alpha_mask: 0b10,
            ..PLAIN
        },
        VariantKey {
            cube_sampler_mask: 0b01,
            point_filter_mask: 0b10,
            ..PLAIN
        },
    ];
    let equal = equal_shader().parse();
    for variant in variants {
        for seed in 1..=2 {
            let name = format!("{variant:?}, seed {seed}");
            let inputs = Inputs::new(seed);
            let pixels = pixels(&name, &key, variant, &inputs);
            reference::assert_pixels(&name, &equal, variant, &inputs, &pixels);
        }
    }
}
