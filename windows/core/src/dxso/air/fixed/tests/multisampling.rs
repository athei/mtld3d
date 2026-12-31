//! The colours of the pixel stage with several samples per pixel.

use mtld3d_types::{
    D3DTA_COMPLEMENT, D3DTA_CONSTANT, D3DTA_CURRENT, D3DTA_DIFFUSE, D3DTA_SPECULAR, D3DTA_TEMP,
    D3DTA_TEXTURE, D3DTA_TFACTOR, D3DTOP_BLENDCURRENTALPHA, D3DTOP_BLENDDIFFUSEALPHA,
    D3DTOP_BUMPENVMAP, D3DTOP_DISABLE, D3DTOP_LERP, D3DTOP_MODULATE, D3DTOP_SELECTARG1,
};

use super::{
    stages::{byte, inputs, select, stage, textured},
    *,
};
use crate::dxso::air::{limits_colors, tests::scene::PixelShader};

const PLAIN: VariantKey = VariantKey::DEFAULT;
const SEVERAL_SAMPLES: VariantKey = VariantKey {
    flags: VariantFlags::MULTISAMPLED,
    ..PLAIN
};

/// Whether every lane a cascade draws of [`scene::draw_primaries`] is in the range of a colour.
fn is_in_range(key: &FfPsKey, variant: VariantKey) -> bool {
    let mut inputs = inputs();
    inputs.set(0, [0.0, 1.0, 0.0, 1.0]);
    inputs.set(1, [1.0, 0.0, 1.0, 0.0]);
    inputs.set(2, [1.0, 0.0, 1.0, 0.0]);
    let shader = PixelShader::Fixed(key);
    let pixels = scene::draw_primaries(&mut Emitter::new(), &shader, variant, &inputs);
    let pixels = pixels.expect("a stage");
    let mut lanes = pixels.iter().flat_map(|pixel| &pixel.samples).flatten();
    lanes.all(|lane| (-1e-6..=1.0 + 1e-6).contains(lane))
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
        assert!(is_in_range(&key, SEVERAL_SAMPLES), "{name}");
        assert!(!is_in_range(&key, PLAIN), "{name} at one sample");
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
