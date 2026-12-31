//! The samples of the texture stages, bump environments and the end of the pixel stage.

use mtld3d_types::{
    D3DTA_COMPLEMENT, D3DTA_CONSTANT, D3DTA_CURRENT, D3DTA_DIFFUSE, D3DTA_SPECULAR, D3DTA_TEMP,
    D3DTA_TEXTURE, D3DTA_TFACTOR, D3DTOP_BLENDCURRENTALPHA, D3DTOP_BLENDDIFFUSEALPHA,
    D3DTOP_BUMPENVMAP, D3DTOP_BUMPENVMAPLUMINANCE, D3DTOP_DISABLE, D3DTOP_LERP, D3DTOP_MODULATE,
    D3DTOP_SELECTARG1,
};

use super::{
    stages::{byte, inputs, select, stage, textured},
    *,
};
use crate::dxso::air::{limits_colors, tests::scene::PixelShader};

const PLAIN: VariantKey = VariantKey::DEFAULT;
const SEVERAL_SAMPLES: VariantKey = VariantKey {
    multisampled: 1,
    ..PLAIN
};

/// The colour of a cascade; the coordinate of stage 0 is `coordinate`.
fn sampled(
    name: &str,
    key: &FfPsKey,
    variant: VariantKey,
    coordinate: [f32; 4],
) -> Option<[f32; 4]> {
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
        let Some(color) = sampled(name, &key, variant, coordinate) else {
            return;
        };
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
    let Some(comparison) = result else {
        return;
    };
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
    let Some(comparison) = result else {
        return;
    };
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
        let Some(moved) = color(&name, &key, PLAIN, &inputs) else {
            return;
        };
        assert_close(&name, moved, Image::varied_texel([3, 2], 0));

        // The stage after the next one samples where its coordinate says.
        let arguments = [D3DTA_TEXTURE, D3DTA_CURRENT, D3DTA_CURRENT];
        let modulate = stage(D3DTOP_MODULATE, arguments, D3DTOP_MODULATE, arguments);
        let mut key = cascade([bump, textured(select(D3DTA_TEXTURE)), textured(modulate)]);
        key.tt_projected_mask = projected;
        inputs.set_coordinate(2, [6.5 / 8.0, 0.5 / 4.0, 0.0, 1.0]);
        let Some(product) = color("third", &key, PLAIN, &inputs) else {
            return;
        };
        let [moved, own] = [[3, 2], [6, 0]].map(|place| Image::varied_texel(place, 0));
        assert_close(
            "third",
            product,
            std::array::from_fn(|lane| moved[lane] * own[lane]),
        );

        let mut key = cascade([bump, select(D3DTA_CURRENT)]);
        key.tt_projected_mask = projected;
        inputs.set_color(0, [0.25, 0.5, 0.75, 0.125]);
        let Some(kept) = color("current", &key, PLAIN, &inputs) else {
            return;
        };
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
            let Some(behind) = color(name, &key, PLAIN, &inputs) else {
                return;
            };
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
        let Some(color) = color(&name, &key, PLAIN, &inputs) else {
            return;
        };
        assert_close(&name, color, scaled(factor));
    }
    // A stage without a texture has no luminance of its own, and the offset is left.
    let arguments = [D3DTA_CURRENT; 3];
    let bump = stage(op, arguments, D3DTOP_SELECTARG1, arguments);
    let key = cascade([bump, textured(select(D3DTA_TEXTURE))]);
    inputs.bump[1] = [0.5, 0.25, 0.0, 0.0];
    let Some(color) = color("no texture", &key, PLAIN, &inputs) else {
        return;
    };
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
        fog_mode: 1,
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
        let Some(color) = color(name, &key, variant, &inputs) else {
            return;
        };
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
    let Some(color) = color("table", &key, table, &inputs) else {
        return;
    };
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
    let Some(color) = color("encoded", &key, encoded, &inputs) else {
        return;
    };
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
        let Some(comparison) = result.expect("a stage") else {
            return;
        };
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
    let Some(comparison) = comparison.expect("a stage") else {
        return;
    };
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

/// Whether every lane a cascade draws of [`scene::draw_primaries`] is in the range of a colour.
///
/// `None` without a Metal device.
fn is_in_range(key: &FfPsKey, variant: VariantKey) -> Option<bool> {
    let mut inputs = inputs();
    inputs.set(0, [0.0, 1.0, 0.0, 1.0]);
    inputs.set(1, [1.0, 0.0, 1.0, 0.0]);
    inputs.set(2, [1.0, 0.0, 1.0, 0.0]);
    let shader = PixelShader::Fixed(key);
    let pixels = scene::draw_primaries(&mut Emitter::new(), &shader, variant, &inputs);
    let pixels = pixels.expect("a stage")?;
    let mut lanes = pixels.iter().flat_map(|pixel| &pixel.samples).flatten();
    Some(lanes.all(|lane| (-1e-6..=1.0 + 1e-6).contains(lane)))
}

/// The bytes of a cascade's module.
fn module(key: &FfPsKey, variant: VariantKey) -> Vec<u8> {
    let mut emitter = Emitter::new();
    let module = emitter.fixed_pixel(key, variant).expect("a stage");
    module.bytes().to_vec()
}

/// The result of a stage stays in the range of a colour where a triangle misses the centre.
///
/// The pixel stage reads its colours at the centre, so with several samples
/// per pixel they leave the range of the three corners. Without the variant's
/// `multisampled` the same draw shows that.
#[test]
fn a_stage_limits_what_it_makes_of_a_color_outside_the_triangle() {
    let same = |op, arguments| stage(op, arguments, op, arguments);
    let constants = [D3DTA_TFACTOR, D3DTA_CONSTANT, D3DTA_CURRENT];
    let mut keeps_alpha = select(D3DTA_TFACTOR);
    keeps_alpha.alpha_op = byte(D3DTOP_DISABLE);
    let by_current = same(D3DTOP_BLENDCURRENTALPHA, constants);
    let mut to_temp = select(D3DTA_TFACTOR);
    to_temp.set_result(FfStageResult::Temp);
    for (name, stages) in [
        ("diffuse", vec![select(D3DTA_DIFFUSE)]),
        ("specular", vec![select(D3DTA_SPECULAR)]),
        ("current", vec![select(D3DTA_CURRENT)]),
        ("no stage", vec![]),
        ("kept alpha", vec![keeps_alpha]),
        ("complement", vec![select(D3DTA_DIFFUSE | D3DTA_COMPLEMENT)]),
        (
            "product",
            vec![same(D3DTOP_MODULATE, [D3DTA_TFACTOR, D3DTA_SPECULAR, 0])],
        ),
        (
            "blend by the diffuse alpha",
            vec![same(D3DTOP_BLENDDIFFUSEALPHA, constants)],
        ),
        ("blend by the current alpha", vec![by_current]),
        ("blend by a kept alpha", vec![keeps_alpha, by_current]),
        (
            "current behind a temporary result",
            vec![
                to_temp,
                same(
                    D3DTOP_BLENDCURRENTALPHA,
                    [D3DTA_TEMP, D3DTA_CONSTANT, D3DTA_CURRENT],
                ),
            ],
        ),
        (
            "interpolation",
            vec![same(
                D3DTOP_LERP,
                [D3DTA_TFACTOR, D3DTA_CONSTANT, D3DTA_DIFFUSE],
            )],
        ),
        (
            "second stage",
            vec![select(D3DTA_TFACTOR), select(D3DTA_DIFFUSE)],
        ),
        (
            "behind a bump environment",
            vec![
                select(D3DTA_TFACTOR),
                textured(stage(
                    D3DTOP_BUMPENVMAP,
                    constants,
                    D3DTOP_DISABLE,
                    constants,
                )),
                textured(stage(
                    D3DTOP_SELECTARG1,
                    [D3DTA_TEXTURE, D3DTA_CURRENT, D3DTA_CURRENT],
                    D3DTOP_SELECTARG1,
                    [D3DTA_DIFFUSE, D3DTA_CURRENT, D3DTA_CURRENT],
                )),
            ],
        ),
    ] {
        let mut key = cascade([]);
        key.stages[..stages.len()].copy_from_slice(&stages);
        assert!(limits_colors(&key.canonical()), "{name}");
        let Some(is_limited) = is_in_range(&key, SEVERAL_SAMPLES) else {
            return;
        };
        assert!(is_limited, "{name}");
        assert_eq!(
            is_in_range(&key, PLAIN),
            Some(false),
            "{name} at one sample"
        );
    }
}

/// `limits_colors` holds for every key whose module a multisampled target changes.
///
/// It also holds where a later stage ignores the limited result, since that
/// limit is left out of the module.
#[test]
fn a_key_is_known_to_depend_on_the_samples_of_the_target() {
    let arguments = [
        [D3DTA_DIFFUSE, D3DTA_TFACTOR, D3DTA_TEMP],
        [D3DTA_TFACTOR, D3DTA_CONSTANT, D3DTA_SPECULAR],
        [D3DTA_CURRENT, D3DTA_TFACTOR, D3DTA_TFACTOR],
        [D3DTA_TEXTURE, D3DTA_DIFFUSE, D3DTA_CURRENT],
        [D3DTA_TFACTOR, D3DTA_CONSTANT, D3DTA_CONSTANT],
    ];
    let (mut same, mut changed) = (0, 0);
    for (op, arguments) in (2..=26).flat_map(|op| arguments.map(|arguments| (op, arguments))) {
        for alpha_op in [D3DTOP_DISABLE, D3DTOP_SELECTARG1, op] {
            let own = textured(stage(op, arguments, alpha_op, arguments));
            let mut to_temp = own;
            to_temp.set_result(FfStageResult::Temp);
            for first in [own, to_temp, select(D3DTA_TFACTOR)] {
                let key = cascade([first, own]).canonical();
                if module(&key, PLAIN) == module(&key, SEVERAL_SAMPLES) {
                    same += usize::from(!limits_colors(&key));
                } else {
                    changed += 1;
                    assert!(
                        limits_colors(&key),
                        "operation {op}, alpha {alpha_op}, arguments {arguments:?}"
                    );
                }
            }
        }
    }
    assert!(same > 100 && changed > 100, "{same} and {changed}");
}

/// A flat colour is that of a corner.
#[test]
fn a_flat_color_needs_no_limit() {
    let key = cascade([select(D3DTA_DIFFUSE)]);
    let flat = |variant| VariantKey {
        flags: VariantFlags::FLAT_SHADE,
        ..variant
    };
    assert_eq!(
        module(&key, flat(PLAIN)),
        module(&key, flat(SEVERAL_SAMPLES))
    );
}

/// Every option of the variant with a textured cascade, against the twin.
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
    for variant in variants {
        for seed in 1..=2 {
            let name = format!("{variant:?}, seed {seed}");
            if color(&name, &key, variant, &Inputs::new(seed)).is_none() {
                return;
            }
        }
    }
}
