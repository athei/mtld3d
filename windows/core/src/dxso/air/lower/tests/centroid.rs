//! Where a pixel shader reads its inputs with multisampling.
//!
//! A triangle can cover some of the samples of a pixel and miss its centre.
//! Interpolated to the centre, an input then leaves the range of the three
//! corners. D3D9 keeps the colours from `ps_2_0` on and every input declared
//! with `_centroid` to the covered part. The variant says whether the target
//! has several samples.

use super::{
    program::{
        ADD, AL, DSX, DSY, ENDIF, ENDLOOP, IFC, LESS, LOOP, MOV, Reg, TEXLD, TEXLDD, a, int, s,
    },
    *,
};
use crate::dxso::{
    ProgramReads, TextureType, VariantFlags,
    air::tests::{
        disassembly::Module,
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
    program.op(MOV, oc(0).all(), &[input.read()])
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

/// The pixels of an edge get the place Metal finds, and so do the slopes and the levels.
///
/// A pixel whose samples are all covered has its centre covered too, and
/// `air.centroid` is the centre there. In a block only some pixels of a quad
/// run the instruction, so its twin takes the slopes in front of it.
#[test]
fn the_covered_place_is_the_centroid() {
    let declared = || {
        let program = Program::pixel(3).declare(DeclUsage::Color, 0, v(0).all());
        let program = program.declare(DeclUsage::Texcoord, 3, v(1).all().centroid());
        program.sampler(0, TextureType::Texture2D)
    };
    let slope = |program: Program, to: Reg| program.op(DSX, to.all(), &[v(1).read()]);
    let level =
        |program: Program, to: Reg| program.op(TEXLD, to.all(), &[v(1).read(), s(0).read()]);
    let gradient = |program: Program| {
        let program = slope(program, r(1)).op(DSY, r(2).all(), &[v(1).read()]);
        let sources = [v(1), s(0), r(1), r(2)].map(Reg::read);
        program.op(TEXLDD, r(0).all(), &sources)
    };
    let inside = |program: Program| {
        let program = program.op(MOV, oc(0).all(), &[v(0).read()]);
        program.bare(IFC | LESS, &[v(0).lane(0), v(0).lane(1)])
    };
    let after = |program: Program| {
        let program = inside(program).op(MOV, oc(0).all(), &[r(0).read()]);
        program.bare(ENDIF, &[])
    };
    let sum = declared().op(ADD, oc(0).all(), &[v(0).read(), v(1).read()]);
    let cases = [
        ("values", sum.clone(), sum),
        ("slopes", slope(declared(), oc(0)), slope(declared(), oc(0))),
        ("levels", level(declared(), oc(0)), level(declared(), oc(0))),
        (
            "slopes in a block",
            slope(inside(declared()), oc(0)).bare(ENDIF, &[]),
            after(slope(declared(), r(0))),
        ),
        (
            "levels in a block",
            level(inside(declared()), oc(0)).bare(ENDIF, &[]),
            after(gradient(declared())),
        ),
    ];
    for (name, program, twin) in cases {
        let programs = [&program.parse(), &twin.parse()];
        for count in [2, 4, 8] {
            let key = (SEVERAL_SAMPLES, count);
            let covered = ["color0", "texcoord3"];
            let drawn = scene::draw_centroids(&mut Emitter::new(), programs, &covered, key);
            let Some([air, twin]) = drawn.expect("AIR") else {
                continue;
            };
            let bits = |sample: &[f32; 4]| sample.map(f32::to_bits);
            let differs = |(a, b): &(&[f32; 4], &[f32; 4])| bits(a) != bits(b);
            let different: Vec<_> = air.iter().zip(&twin).filter(differs).collect();
            let shown = different.first();
            let sum = different.len();
            assert_eq!(sum, 0, "{name} with {count} samples: {shown:?}");
            let is_edge = |pixel: &&[[f32; 4]]| {
                let first = bits(&pixel[0]);
                pixel.iter().any(|sample| bits(sample) != first)
            };
            let edges = air.chunks(count).filter(is_edge);
            assert!(edges.count() > 50, "{name}: too few edges");
        }
    }
}

/// One branch serves every input, and the places of an edge are behind it.
///
/// It draws the same without, but slower.
#[test]
fn only_an_edge_asks_for_the_covered_place() {
    const CENTER: &str = "@air.interpolate_center_perspective.v4f32";
    const CENTROID: &str = "@air.interpolate_centroid_perspective.v4f32";
    let program = Program::pixel(2).op(ADD, oc(0).all(), &[v(0).read(), v(1).read()]);
    let mut emitter = Emitter::new();
    let module = emitter.pixel(&program.parse(), SEVERAL_SAMPLES);
    let module = Module::new(module.expect("AIR").bytes());
    let expected = [
        ("%24 = ", CENTER),
        ("%25 = ", CENTER),
        ("%26 = ", "@air.get_num_samples.i32(0)"),
        ("%27 = ", "shl -1, %26"),
        ("%28 = ", "xor %27, -1"),
        ("%29 = ", "icmp ne %23, %28"),
        ("br %29", "1, 2"),
        ("%30 = ", CENTROID),
        ("%31 = ", CENTROID),
        ("br 2", ""),
        ("%32 = ", "phi <4 x float> [ %24, 0 ], [ %30, 1 ]"),
        ("%33 = ", "phi <4 x float> [ %25, 0 ], [ %31, 1 ]"),
    ];
    let body = module.body();
    for (line, (start, part)) in body.iter().zip(expected) {
        assert!(line.starts_with(start) && line.contains(part), "{line}");
    }
    let calls = body.iter().filter(|line| line.contains("@air.interpolate"));
    assert_eq!(calls.count(), 4);
}

/// Only a shader with an input to keep to the covered part has a variant for several samples.
///
/// The draws above have the key narrowed here.
#[test]
fn a_shader_keys_the_samples_only_where_its_module_depends_on_them() {
    let model_1 = copy_of_model_1();
    let constant = Program::pixel(3).op(MOV, oc(0).all(), &[c(0).read()]);
    // Neither is a varying of its own.
    let named = |usage| {
        let program = Program::pixel(3).declare(usage, 0, v(0).all().centroid());
        copy(program, v(0))
    };
    let unread = Program::pixel(3)
        .declare(DeclUsage::Texcoord, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 1, v(1).all().centroid());
    let relative = Program::pixel(3)
        .declare(DeclUsage::Texcoord, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 1, v(1).all().centroid())
        .bare(LOOP, &[AL.read(), int(0).read()])
        .op(MOV, oc(0).all(), &[v(0).relative(AL, 0)])
        .bare(ENDLOOP, &[]);
    let others = [
        ("ps_1_4", model_1, CENTER),
        ("constant", constant, CENTER),
        ("position", named(DeclUsage::Position), CENTER),
        ("point size", named(DeclUsage::PSize), CENTER),
        ("fog", named(DeclUsage::Fog), COVERED),
        (
            "beside one no instruction reads",
            copy(unread, v(0)),
            CENTER,
        ),
        ("relative", relative, COVERED),
    ];
    let mut emitter = Emitter::new();
    for (name, program, places) in cases().into_iter().chain(others) {
        let program = program.parse();
        let is_covered = places.contains(&Place::Covered);
        let narrowed = ProgramReads::of(&program).narrow_ps_variant(SEVERAL_SAMPLES);
        assert_eq!(narrowed.multisampled, u8::from(is_covered), "{name}");
        let [one, several, open] = [LINKED, narrowed, SEVERAL_SAMPLES].map(|variant| {
            let module = emitter.pixel(&program, variant).expect("AIR");
            module.bytes().to_vec()
        });
        assert_eq!(one != several, is_covered, "{name}");
        assert_eq!(
            several, open,
            "{name}: the key drops a bit the module needs"
        );
        let [flat, flat_several] = [LINKED, SEVERAL_SAMPLES].map(|variant| VariantKey {
            flags: VariantFlags::FLAT_SHADE,
            ..variant
        });
        let is_keyed = ProgramReads::of(&program)
            .narrow_ps_variant(flat_several)
            .multisampled
            != 0;
        let [one, several] = [flat, flat_several].map(|variant| {
            let module = emitter.pixel(&program, variant).expect("AIR");
            module.bytes().to_vec()
        });
        assert_eq!(one != several, is_keyed, "{name} with flat colours");
        let reads_a_flat_color = ["ps_2_0 v0", "ps_2_0 v1", "color", "no declaration"];
        let is_covered = is_covered && !reads_a_flat_color.contains(&name);
        assert_eq!(is_keyed, is_covered, "{name} with flat colours");
        if name == "relative" {
            // The MSL emitter refuses it.
            continue;
        }
        let [one, several] = [LINKED, SEVERAL_SAMPLES]
            .map(|variant| emit_ps_programmable(&program, variant).expect("MSL"));
        assert_eq!(one, several, "{name}: the MSL depends on the samples");
    }
}

fn copy_of_model_1() -> Program {
    Program::pixel_1(4).op(MOV, r(0).all(), &[v(0).read()])
}
