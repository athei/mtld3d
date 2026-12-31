//! Where a pixel shader reads its inputs with multisampling.
//!
//! A triangle can cover some of the samples of a pixel and miss its centre.
//! Interpolated to the centre, an input then leaves the range of the three
//! corners. D3D9 keeps the colours from `ps_2_0` on and every input declared
//! with `_centroid` to the covered part. The variant says whether the target
//! has several samples.

use super::{
    program::{ADD, Reg, a},
    *,
};
use crate::dxso::{
    ProgramReads,
    air::tests::{
        metal::SAMPLES,
        scene::{Pixel, PixelShader},
    },
    emit::emit_ps_programmable,
};

/// Where a lane of an input is read.
// Copy: a one-byte tag named once per lane.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Center,
    Covered,
}

const CENTER: [Place; 3] = [Place::Center; 3];
const COVERED: [Place; 3] = [Place::Covered; 3];

/// Fail unless the first three lanes are read at `places`.
///
/// `result` is what the shader makes of a lane of its input, and grows with it.
fn check(name: &str, pixels: &[Pixel], places: [Place; 3], result: impl Fn(f32) -> f32) {
    const MARGIN: f32 = 1e-3;
    let mut missed = 0;
    for Pixel { center, samples } in pixels {
        let is_whole = samples.len() == SAMPLES;
        for (lane, (&center, place)) in center.iter().zip(places).enumerate() {
            let is_missed = center < -0.02;
            missed += usize::from(is_missed);
            for sample in samples {
                let value = sample[lane];
                let is_right = if place == Place::Center || is_whole {
                    (value - result(center)).abs() < MARGIN
                } else {
                    (result(0.0) - MARGIN..=result(1.0) + MARGIN).contains(&value)
                };
                assert!(
                    is_right,
                    "{name}: {value} in lane {lane}, which is {center} at the centre"
                );
            }
        }
    }
    assert!(missed > 5, "{name}: {missed} lanes outside the triangle");
}

/// What `program` draws into a target with several samples, with the key such a draw has.
fn pixels(program: &DxsoProgram) -> Option<Vec<Pixel>> {
    let variant = ProgramReads::of(program).narrow_ps_variant(SEVERAL_SAMPLES);
    let (shader, inputs) = (PixelShader::Program(program), Inputs::new(1));
    scene::draw_primaries(&mut Emitter::new(), &shader, variant, &inputs).expect("AIR")
}

/// Copies an input into the only target.
fn copy(program: Program, input: Reg) -> Program {
    program.op(program::MOV, oc(0).all(), &[input.read()])
}

/// Shaders that return an input, with the places they read its lanes at.
fn cases() -> Vec<(&'static str, Program, [Place; 3])> {
    use DeclUsage::{Color, Normal, Texcoord};
    let model_2 = || Program::pixel(2);
    let model_3 = || Program::pixel(3);
    let declared = |usage, index, register| copy(model_3().declare(usage, index, register), v(0));
    let numbered = |register, input| copy(model_2().declare(Texcoord, 0, register), input);
    vec![
        ("ps_2_0 v0", numbered(v(0).all(), v(0)), COVERED),
        ("ps_2_0 v1", numbered(v(1).all(), v(1)), COVERED),
        ("ps_2_0 t0", numbered(a(0).all(), a(0)), CENTER),
        (
            "ps_2_0 t0_centroid",
            numbered(a(0).all().centroid(), a(0)),
            COVERED,
        ),
        (
            "ps_2_0 t1 beside t0_centroid",
            copy(
                model_2()
                    .declare(Texcoord, 0, a(0).all().centroid())
                    .declare(Texcoord, 0, a(1).all()),
                a(1),
            ),
            CENTER,
        ),
        ("color", declared(Color, 0, v(0).all()), COVERED),
        ("third color", declared(Color, 2, v(0).all()), COVERED),
        ("no declaration", copy(model_3(), v(0)), COVERED),
        ("texcoord", declared(Texcoord, 3, v(0).all()), CENTER),
        (
            "texcoord_centroid",
            declared(Texcoord, 3, v(0).all().centroid()),
            COVERED,
        ),
        ("normal", declared(Normal, 0, v(0).all()), CENTER),
        (
            "normal_centroid",
            declared(Normal, 0, v(0).all().centroid()),
            COVERED,
        ),
        (
            "packed register",
            copy(
                model_3()
                    .declare(Texcoord, 0, v(0).write(0b0011).centroid())
                    .declare(Texcoord, 1, v(0).write(0b1100)),
                v(0),
            ),
            [Place::Covered, Place::Covered, Place::Center],
        ),
        (
            "semantic of two registers",
            copy(
                model_3().declare(Texcoord, 0, v(0).all()).declare(
                    Texcoord,
                    0,
                    v(1).all().centroid(),
                ),
                v(0),
            ),
            COVERED,
        ),
        (
            "extra semantic of two registers",
            copy(
                model_3()
                    .declare(Normal, 0, v(0).all())
                    .declare(Normal, 0, v(1).all().centroid()),
                v(0),
            ),
            COVERED,
        ),
    ]
}

/// The variant for a vertex stage that writes every extra input, with one sample per pixel.
const LINKED: VariantKey = VariantKey {
    linked_input_mask: 0b1111,
    ..VariantKey::DEFAULT
};
const SEVERAL_SAMPLES: VariantKey = VariantKey {
    multisampled: 1,
    ..LINKED
};

#[test]
fn an_input_is_read_where_its_declaration_says() {
    for (name, program, places) in cases() {
        let Some(pixels) = pixels(&program.parse()) else {
            return;
        };
        check(name, &pixels, places, |lane| lane);
    }
}

/// Model 1 knows no `_centroid`, and neither of Microsoft's rasterizers limits its colours.
///
/// Its last colour is limited, so the shader adds a quarter to see what is below zero.
#[test]
fn model_1_reads_its_colors_at_the_center() {
    for (minor, index) in [(1, 0), (1, 1), (4, 0), (4, 1)] {
        let program = Program::pixel_1(minor).define(0, [0.25; 4]);
        let program = program.op(ADD, r(0).all(), &[v(index).read(), c(0).read()]);
        let Some(pixels) = pixels(&program.parse()) else {
            return;
        };
        let name = format!("ps_1_{minor} v{index}");
        check(&name, &pixels, CENTER, |lane| (lane + 0.25).clamp(0.0, 1.0));
    }
}

/// With one sample per pixel the covered part is the centre, to the last bit.
#[test]
fn one_sample_is_the_center() {
    for (name, program, _) in cases() {
        for seed in 1..4 {
            let result = scene::compare_pixel(
                &mut Emitter::new(),
                &program.parse(),
                SEVERAL_SAMPLES,
                &Inputs::new(seed),
            );
            let Some(comparison) = result.expect("AIR") else {
                return;
            };
            let result = comparison.agreement();
            assert!(result.drawn > 0, "{name}: nothing drawn");
            assert_eq!(
                (result.close, result.different, result.not_finite),
                (0, 0, 0),
                "{name}: {:?}",
                result.examples
            );
        }
    }
}

/// Only a shader with an input to keep to the covered part has a variant for several samples.
///
/// The draws above have the key narrowed here.
#[test]
fn a_shader_keys_the_samples_only_where_its_module_depends_on_them() {
    let model_1 = copy_of_model_1();
    let constant = Program::pixel(3).op(program::MOV, oc(0).all(), &[c(0).read()]);
    let others = [("ps_1_4", model_1, CENTER), ("constant", constant, CENTER)];
    let mut emitter = Emitter::new();
    for (name, program, places) in cases().into_iter().chain(others) {
        let program = program.parse();
        // A declaration counts whether or not an instruction reads the register.
        let is_covered = places.contains(&Place::Covered) || name.ends_with("t0_centroid");
        let narrowed = ProgramReads::of(&program).narrow_ps_variant(SEVERAL_SAMPLES);
        assert_eq!(narrowed.multisampled, u8::from(is_covered), "{name}");
        let [one, several] = [LINKED, narrowed].map(|variant| {
            let module = emitter.pixel(&program, variant).expect("AIR");
            module.bytes().to_vec()
        });
        assert_eq!(one != several, is_covered, "{name}");
        let [one, several] = [LINKED, SEVERAL_SAMPLES]
            .map(|variant| emit_ps_programmable(&program, variant).expect("MSL"));
        assert_eq!(one, several, "{name}: the MSL depends on the samples");
    }
}

fn copy_of_model_1() -> Program {
    Program::pixel_1(4).op(program::MOV, r(0).all(), &[v(0).read()])
}
