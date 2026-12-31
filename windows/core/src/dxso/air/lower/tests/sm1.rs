//! Arithmetic, constants, modifiers and pairs of shader model 1.
//!
//! The expected numbers are what D3D9 defines, not what the twin draws.

use super::{
    program::{
        ADD, CMP, CND, DP3, DST, Dst, EXPP, LIT, LOGP, LRP, M4X4, MAD, MOV, MUL, NOP, PAIRED,
        PHASE, SUB, TEXCOORD, a, od, ot, r, raster,
    },
    *,
};
use crate::dxso::air::tests::{
    disassembly::Module,
    image::{CLEAR, attribute_floats},
    scene::POINTS,
};

const RGB: u32 = 0b0111;
const ALPHA: u32 = 0b1000;
/// The source modifiers of `ps_1_x` by number.
const BIAS: u32 = 2;
const BIAS_NEGATED: u32 = 3;
const SIGNED: u32 = 4;
const SIGNED_NEGATED: u32 = 5;
const INVERTED: u32 = 6;
const TWICE: u32 = 7;
const TWICE_NEGATED: u32 = 8;
const BY_Z: u32 = 9;
const BY_W: u32 = 10;
/// The destination shifts by the bits of their token.
const SHIFTS: [(u32, f32); 7] = [
    (0, 1.0),
    (1, 2.0),
    (2, 4.0),
    (3, 8.0),
    (15, 0.5),
    (14, 0.25),
    (13, 0.125),
];

/// Constants within the range `ps_1_x` has.
const ROWS: [[f32; 4]; 4] = [
    [0.25, 0.75, 1.0, -0.5],
    [0.5, -0.25, 0.125, 1.0],
    [-1.0, 0.625, 0.375, 0.25],
    [0.875, 0.0, -0.75, 0.5],
];

fn rows() -> Inputs {
    let mut inputs = Inputs::new(1);
    for (index, row) in ROWS.into_iter().enumerate() {
        inputs.set(index, row);
    }
    inputs
}

/// The first pixel, equal in both shaders.
fn drawn(name: &str, program: &Program, inputs: &Inputs) -> [f32; 4] {
    draw_model_one(name, program, VariantKey::default(), inputs, true)[0][0]
}

/// The first pixel of the AIR shader, for results the twin does not have.
fn drawn_by_air(name: &str, program: &Program, inputs: &Inputs) -> [f32; 4] {
    draw_model_one(name, program, VariantKey::default(), inputs, false)[0][0]
}

#[test]
fn the_colour_is_the_first_temporary() {
    let program =
        Program::pixel_1(1)
            .op(MOV, r(1).all(), &[c(1).read()])
            .op(MOV, r(0).all(), &[c(0).read()]);
    let color = drawn("r0", &program, &rows());
    assert_close("r0", color, ROWS[0]);
}

/// Alpha test and fog see `r0` too.
#[test]
fn the_variant_works_on_the_first_temporary() {
    let mut inputs = rows();
    inputs.alpha_reference = 0.5;
    inputs.fog = [[0.5; 4], [0.0, 1.0, 0.0, 0.0]];
    for (alpha, is_drawn) in [(0.25, false), (0.75, true)] {
        inputs.set(0, [1.0, 0.0, 0.25, alpha]);
        let program = Program::pixel_1(1).op(MOV, r(0).all(), &[c(0).read()]);
        let variant = VariantKey {
            alpha_func: 5,
            fog_table_mode: 3,
            ..VariantKey::default()
        };
        let mut emitter = Emitter::new();
        let comparison = scene::compare_pixel(&mut emitter, &program.parse(), variant, &inputs);
        let comparison = comparison.expect("AIR");
        assert_eq!(comparison.agreement().different, 0, "alpha {alpha}");
        let pixel = comparison.air[0][0];
        assert_eq!(
            pixel[3].to_bits() != CLEAR.to_bits(),
            is_drawn,
            "alpha {alpha}"
        );
    }
}

/// The colour of `ps_1_x` is from 0 to 1 ahead of the alpha test and the fog.
///
/// `ps_2_0` has no limit, and neither have the registers of `ps_1_x` before
/// the end. The text of D3D9 does not say so, Microsoft's rasterizers do.
/// For a NaN they differ: WARP draws 0, the reference rasterizer the NaN.
#[test]
fn the_last_colour_of_pixel_model_1_is_limited() {
    let mut inputs = rows();
    inputs.set(0, [1.0, -1.0, 0.75, 1.0]);
    inputs.set(1, [0.25; 4]);
    inputs.alpha_reference = 1.0;
    inputs.fog = [[0.0; 4], [0.0, 1.0, 0.0, 0.0]];
    let sum = |program: Program, to: Dst| program.op(ADD, to, &[c(0).read(), c(0).read()]);
    let draw = |program: &Program, variant| {
        let program = program.parse();
        let comparison = scene::compare_pixel(&mut Emitter::new(), &program, variant, &inputs);
        let comparison = comparison.expect("AIR");
        assert_eq!(comparison.agreement().different, 0);
        comparison.air[0].clone()
    };
    let plain = VariantKey::default();
    for minor in 1..=4 {
        let twice = sum(Program::pixel_1(minor), r(0).all());
        let pixels = draw(&twice, plain);
        assert_close("the last colour", pixels[0], [1.0, 0.0, 1.0, 1.0]);

        let quarter = twice
            .clone()
            .op(MUL, r(0).all(), &[r(0).read(), c(1).read()]);
        let pixels = draw(&quarter, plain);
        assert_close("a colour in between", pixels[0], [0.5, 0.0, 0.375, 0.5]);

        // The alpha is 2 before the limit and equal to the reference behind it.
        let tested = VariantKey {
            alpha_func: 3,
            ..plain
        };
        let pixels = draw(&twice, tested);
        assert_close("alpha test", pixels[0], [1.0, 0.0, 1.0, 1.0]);

        let fogged = VariantKey {
            fog_table_mode: 3,
            ..plain
        };
        let pixels = draw(&twice, fogged);
        assert!(
            pixels.iter().all(|pixel| pixel[0] <= 1.0),
            "black fog adds nothing"
        );
        assert!(
            pixels.iter().any(|pixel| pixel[0] < 0.99),
            "the fog is there"
        );
    }
    let mut huge = rows();
    huge.set_coordinate(0, [3e38, 3e38, -3e38, 3e38]);
    let coordinate = Program::pixel_1(4).op(TEXCOORD, r(1).write(RGB), &[a(0).read()]);
    let infinite = coordinate.op(ADD, r(1).all(), &[r(1).read(), r(1).read()]);
    let difference = infinite
        .clone()
        .op(SUB, r(0).all(), &[r(1).lane(0), r(1).lane(0)]);
    let infinite = infinite.op(MOV, r(0).write(RGB), &[r(1).read()]);
    for (name, program, expected) in [
        ("infinite", infinite, [1.0, 1.0, 0.0]),
        ("not a number", difference, [0.0; 3]),
    ] {
        let program = program.parse();
        let pixels = agree(name, &program, plain, &huge);
        assert_eq!(pixels[0][0][..3], expected, "{name}");
    }

    let twice = sum(Program::pixel(2), r(0).all()).op(MOV, oc(0).all(), &[r(0).read()]);
    let pixels = draw(&twice, plain);
    assert_close("ps_2_0", pixels[0], [2.0, -2.0, 1.5, 2.0]);
}

/// `ps_1_x` has constants from -1 to 1, whether set or defined.
#[test]
fn pixel_constants_are_clamped() {
    let mut inputs = rows();
    inputs.set(0, [3.0, -2.0, 0.5, -1.0]);
    for minor in 1..=4 {
        for (name, program) in [
            ("set", Program::pixel_1(minor)),
            (
                "defined",
                Program::pixel_1(minor).define(0, [3.0, -2.0, 0.5, -1.0]),
            ),
        ] {
            let program = program.op(MOV, r(0).all(), &[c(0).read()]);
            let color = drawn(name, &program, &inputs);
            assert_close(name, color, [1.0, -1.0, 0.5, -1.0]);
        }
    }
    let program = Program::pixel(2).op(MOV, oc(0).all(), &[c(0).read()]);
    let color = drawn("ps_2_0", &program, &inputs);
    assert_close("ps_2_0", color, [3.0, -2.0, 0.5, -1.0]);
}

/// A shift multiplies first and `_sat` limits the product.
#[test]
fn destinations_shift_and_then_saturate() {
    let inputs = rows();
    for (bits, factor) in SHIFTS {
        let name = format!("shift {bits}");
        let program = Program::pixel_1(4).op(MOV, r(0).all().shift(bits), &[c(0).read()]);
        let color = drawn(&name, &program, &inputs);
        assert_close(&name, color, ROWS[0].map(|lane| lane * factor));
        let dst = r(0).all().shift(bits).saturate();
        let program = Program::pixel_1(4).op(MOV, dst, &[c(0).read()]);
        let color = drawn(&name, &program, &inputs);
        let expected = ROWS[0].map(|lane| (lane * factor).clamp(0.0, 1.0));
        assert_close(&name, color, expected);
    }
}

/// The negation comes last.
#[test]
fn sources_have_their_modifiers() {
    let cases: [(u32, [f32; 4]); 9] = [
        (0, [0.25, 0.75, 1.0, -0.5]),
        (1, [-0.25, -0.75, -1.0, 0.5]),
        (BIAS, [-0.25, 0.25, 0.5, -1.0]),
        (BIAS_NEGATED, [0.25, -0.25, -0.5, 1.0]),
        (SIGNED, [-0.5, 0.5, 1.0, -2.0]),
        (SIGNED_NEGATED, [0.5, -0.5, -1.0, 2.0]),
        (INVERTED, [0.75, 0.25, 0.0, 1.5]),
        (TWICE, [0.5, 1.5, 2.0, -1.0]),
        (TWICE_NEGATED, [-0.5, -1.5, -2.0, 1.0]),
    ];
    for (number, expected) in cases {
        let name = format!("modifier {number}");
        let program = Program::pixel_1(4).op(MOV, r(1).all(), &[c(0).read()]).op(
            MOV,
            r(0).all(),
            &[r(1).read().modifier(number)],
        );
        let color = drawn(&name, &program, &rows());
        assert_close(&name, color, expected);
    }
}

/// Shaders of a coordinate divided by a lane, `x` and `y` of (1, -3, 2, 4) divided, and a refusal.
///
/// D3D9 wants coordinates ahead of arithmetic, and has `_dz` for `texld` of a
/// temporary alone.
fn divided_coordinates() -> [(Program, [f32; 2], Option<&'static str>); 3] {
    let divided = |program: Program, modifier, swizzle| {
        let source = a(0).swizzle(swizzle).modifier(modifier);
        program.op(TEXCOORD, r(0).write(0b0011), &[source])
    };
    let start = || Program::pixel_1(4);
    let after = || start().op(MOV, r(0).all(), &[c(1).read()]);
    let ahead = divided(start(), BY_W, [0, 1, 3, 3]);
    [
        (
            divided(after(), BY_Z, [0, 1, 2, 2]),
            [0.5, -1.5],
            Some("_dz(=_db) modifier"),
        ),
        (
            divided(after(), BY_W, [0, 1, 3, 3]),
            [0.25, -0.75],
            Some("cannot be after arithmetic"),
        ),
        (
            ahead.op(MOV, r(0).write(0b1100), &[c(1).read()]),
            [0.25, -0.75],
            None,
        ),
    ]
}

/// `_dz` and `_dw` divide by a lane.
#[test]
fn a_coordinate_divides_by_its_third_or_last_lane() {
    let mut inputs = rows();
    inputs.set_coordinate(0, [1.0, -3.0, 2.0, 4.0]);
    for (program, expected, refusal) in divided_coordinates() {
        refused(refusal, || {
            let color = drawn("divided", &program, &inputs);
            let [x, y] = expected;
            assert_close("divided", color, [x, y, 0.125, 1.0]);
        });
    }
}

/// The text has one for a quotient by zero, and Microsoft's devices a large number.
#[test]
fn a_coordinate_divided_by_zero_is_one() {
    let mut inputs = rows();
    inputs.set_coordinate(0, [2.0, -3.0, 0.0, 0.0]);
    for (program, ..) in divided_coordinates() {
        let color = drawn_by_air("by zero", &program, &inputs);
        assert_close("by zero", color, [1.0, 1.0, 0.125, 1.0]);
    }
}

/// Up to `ps_1_3` the alpha of `r0` decides for all lanes, and one half is not above one half.
#[test]
fn cnd_tests_one_lane_before_ps_1_4() {
    for minor in 1..=3 {
        for (condition, expected) in [(0.75, ROWS[1]), (0.5, ROWS[2]), (0.25, ROWS[2])] {
            let mut inputs = rows();
            inputs.set(3, [1.0, 0.0, 1.0, condition]);
            let name = format!("ps_1_{minor}, {condition}");
            let program = Program::pixel_1(minor)
                .op(MOV, r(0).all(), &[c(3).read()])
                .op(CND, r(0).all(), &[r(0).lane(3), c(1).read(), c(2).read()]);
            let color = drawn(&name, &program, &inputs);
            assert_close(&name, color, expected);
        }
    }
}

#[test]
fn cnd_tests_every_lane_in_ps_1_4() {
    let mut inputs = rows();
    inputs.set(3, [0.75, 0.5, 0.25, 1.0]);
    let program = Program::pixel_1(4).op(MOV, r(1).all(), &[c(2).read()]).op(
        CND,
        r(0).all(),
        &[c(3).read(), c(1).read(), r(1).read()],
    );
    let color = drawn("ps_1_4", &program, &inputs);
    assert_close("ps_1_4", color, [0.5, 0.625, 0.375, 1.0]);
}

/// A choice that is no finite number arrives where the lane takes it, and only there.
#[test]
fn cnd_can_choose_an_infinite_number() {
    let mut inputs = rows();
    inputs.set(3, [0.75, 0.5, 0.25, 1.0]);
    inputs.set_coordinate(0, [3e38; 4]);
    let program = Program::pixel_1(4)
        .op(TEXCOORD, r(1).write(RGB), &[a(0).read()])
        .op(ADD, r(1).all(), &[r(1).lane(0), r(1).lane(0)])
        .op(CND, r(0).all(), &[c(3).read(), r(1).read(), c(2).read()]);
    let mut emitter = Emitter::new();
    let metallib = emitter.pixel(&program.parse(), VariantKey::default());
    let module = Module::new(metallib.expect("a stage").bytes());
    let attributes = module.function_attributes(&module.functions()[0]);
    assert!(
        attributes.contains(r#""no-infs-fp-math"="false""#),
        "{attributes}"
    );
    let variant = VariantKey::default();
    let targets = agree("infinite", &program.parse(), variant, &inputs);
    assert_eq!(targets[0][0], [1.0, 0.625, 0.375, 1.0]);
}

/// A paired `cnd` compares what its operand held before the pair, whichever lanes it writes.
///
/// The MSL twin differs on purpose where the `cnd` writes a colour: it takes
/// the first choice without a comparison.
#[test]
fn a_paired_cnd_compares_like_any_other() {
    let choice = [r(0).lane(3), c(1).read(), c(2).read()];
    // The alpha the first half writes would choose the other way.
    for (condition, written, color, alpha) in [
        (1.0, -0.5, [0.5, -0.25, 0.125, -0.5], 1.0),
        (0.0, 1.0, [-1.0, 0.625, 0.375, 1.0], 0.25),
    ] {
        let mut inputs = rows();
        inputs.set(3, [condition; 4]);
        inputs.set(0, [0.25, 0.75, 1.0, written]);
        for minor in 1..=3 {
            let start = || Program::pixel_1(minor).op(MOV, r(0).all(), &[c(3).read()]);
            let color_second = start().op(MOV, r(0).write(ALPHA), &[c(0).read()]).op(
                CND | PAIRED,
                r(0).write(RGB),
                &choice,
            );
            let name = format!("ps_1_{minor}, colour by {condition}");
            let result = drawn_by_air(&name, &color_second, &inputs);
            assert_close(&name, result, color);
            let alpha_second = start().op(MOV, r(0).write(RGB), &[c(0).read()]).op(
                CND | PAIRED,
                r(0).write(ALPHA),
                &choice,
            );
            let name = format!("ps_1_{minor}, alpha by {condition}");
            let result = drawn(&name, &alpha_second, &inputs);
            assert_close(&name, result, [0.25, 0.75, 1.0, alpha]);
        }
    }
}

/// Twice the first texture coordinate less one half, in `r1`, from the coordinate as a colour.
fn doubled_coordinate(minor: u32) -> Program {
    Program::pixel_1(minor)
        .define(0, [1.0, 0.0, 0.0, 0.0])
        .define(3, [0.5, 0.5, 0.5, 0.0])
        .op(TEXCOORD, a(0).all(), &[])
        .op(MOV, r(0).all(), &[a(0).read()])
        .op(SUB, r(0).all(), &[r(0).read(), c(3).read()])
        .op(ADD, r(1).all(), &[c(0).read(), c(0).read()])
        .op(DP3, r(1).all(), &[r(0).read(), r(1).read()])
}

/// A `cnd` paired with the write of the alpha it tests, across the range of a coordinate.
///
/// The colour depends on the alpha before the pair, which is one everywhere,
/// so the first choice wins although the alpha the pair writes does not.
/// A `cnd` of the alpha has nothing to miss: it changes at three quarters.
#[test]
fn a_paired_cnd_ignores_the_alpha_of_its_pair() {
    let choice = [r(0).lane(3), c(1).read(), c(2).read()];
    for minor in 1..=3 {
        let of_color = doubled_coordinate(minor)
            .op(MOV, r(0).write(ALPHA), &[r(1).lane(3)])
            .op(CND | PAIRED, r(0).write(RGB), &choice);
        let of_alpha = doubled_coordinate(minor)
            .op(MOV, r(0).all(), &[r(1).read()])
            .op(MOV, r(0).write(RGB), &[r(1).lane(3)])
            .op(CND | PAIRED, r(0).write(ALPHA), &choice)
            .op(MOV, r(0).write(RGB), &[r(0).lane(3)]);
        for (coordinate, alpha) in [
            (0.0, 1.0),
            (0.49, 1.0),
            (0.51, 1.0),
            (0.74, 1.0),
            (0.76, 0.0),
        ] {
            let mut inputs = Inputs::new(1);
            inputs.set(1, [0.0, 1.0, 0.0, 0.0]);
            inputs.set(2, [1.0, 0.0, 1.0, 1.0]);
            inputs.set_coordinate(0, [coordinate, 0.875, 0.25, 0.0]);
            let name = format!("ps_1_{minor}, {coordinate}");
            let color = drawn_by_air(&name, &of_color, &inputs);
            let first_half = 2.0 * (coordinate - 0.5);
            assert_close(&name, color, [0.0, 1.0, 0.0, first_half]);
            let color = drawn(&name, &of_alpha, &inputs);
            assert_close(&name, color, [alpha; 4]);
        }
    }
}

#[test]
fn cmp_takes_the_first_choice_from_zero_on() {
    let mut inputs = rows();
    inputs.set(3, [0.5, 0.0, -0.25, -0.0]);
    for minor in 2..=4 {
        let program = Program::pixel_1(minor)
            .op(MOV, r(1).all(), &[c(2).read()])
            .op(CMP, r(0).all(), &[c(3).read(), c(1).read(), r(1).read()]);
        let color = drawn("cmp", &program, &inputs);
        assert_close("cmp", color, [0.5, -0.25, 0.375, 1.0]);
    }
}

/// Both instructions of a pair read what the registers held before the pair.
#[test]
fn a_pair_reads_before_it_writes() {
    let start = |minor| {
        Program::pixel_1(minor)
            .op(MOV, r(0).all(), &[c(0).read()])
            .op(MOV, r(1).all(), &[c(1).read()])
    };
    for minor in 1..=4 {
        let colour_first = |second| {
            start(minor)
                .op(ADD, r(0).write(RGB), &[r(0).read(), r(1).read()])
                .op(second, r(0).write(ALPHA), &[r(0).lane(2)])
        };
        let color = drawn_by_air("alpha second", &colour_first(MOV | PAIRED), &rows());
        assert_close("alpha second", color, [0.75, 0.5, 1.125, 1.0]);
        let color = drawn("no pair", &colour_first(MOV), &rows());
        assert_close("no pair", color, [0.75, 0.5, 1.125, 1.125]);
        let alpha_first = start(minor).op(MOV, r(0).write(ALPHA), &[r(1).read()]).op(
            MUL | PAIRED,
            r(0).write(RGB),
            &[r(0).lane(3), r(1).read()],
        );
        let color = drawn_by_air("colour second", &alpha_first, &rows());
        assert_close("colour second", color, [-0.25, 0.125, -0.0625, 1.0]);
    }
}

/// The write of the first instruction stays where the second writes another register.
#[test]
fn a_pair_can_write_two_registers() {
    let program = Program::pixel_1(1)
        .op(MOV, r(0).all(), &[c(0).read()])
        .op(MOV, r(1).all(), &[c(1).read()])
        .op(MOV, r(1).write(RGB), &[c(2).read()])
        .op(MOV | PAIRED, r(0).write(ALPHA), &[r(1).read()])
        .op(ADD, r(0).write(RGB), &[r(0).read(), r(1).read()]);
    let color = drawn("two registers", &program, &rows());
    assert_close("two registers", color, [-0.75, 1.375, 1.375, 1.0]);
}

/// The second half of a pair reads the coordinate of a texture register the first half writes.
///
/// No assembler accepts that pair, and the MSL twin runs its halves in turn.
#[test]
fn a_pair_reads_the_coordinate_its_first_half_replaces() {
    let mut inputs = rows();
    inputs.set_coordinate(0, [0.5, 0.25, 0.75, 0.125]);
    let program = Program::pixel_1(1).op(MOV, a(0).all(), &[c(1).read()]).op(
        MOV | PAIRED,
        r(0).all(),
        &[a(0).read()],
    );
    refused("Read of uninitialized", || {
        let color = drawn_by_air("coordinate", &program, &inputs);
        assert_close("coordinate", color, [0.5, 0.25, 0.75, 0.125]);
    });
}

/// `nop` does nothing in any version.
#[test]
fn nop_leaves_the_registers() {
    for minor in 0..=4 {
        let program = Program::pixel_1(minor)
            .bare(NOP, &[])
            .op(MOV, r(0).all(), &[c(0).read()])
            .bare(NOP, &[])
            .op(ADD, r(0).write(RGB), &[r(0).read(), c(1).read()])
            .bare(NOP, &[]);
        refused((minor == 0).then_some("no longer supported"), || {
            let color = drawn("nop", &program, &rows());
            assert_close("nop", color, [0.75, 0.5, 1.125, -0.5]);
        });
    }
}

/// A texture register keeps the lanes of its coordinate a write leaves out.
#[test]
fn a_texture_register_is_a_register() {
    let mut inputs = rows();
    inputs.set_coordinate(0, [0.5, 0.25, 0.75, 0.125]);
    let start = |mask| {
        Program::pixel_1(1)
            .op(MOV, a(0).write(mask), &[c(1).read()])
            .op(MOV, r(0).all(), &[a(0).read()])
    };
    for (mask, expected) in [
        (0b1111, ROWS[1]),
        (RGB, [0.5, -0.25, 0.125, 0.125]),
        (ALPHA, [0.5, 0.25, 0.75, 1.0]),
    ] {
        refused((mask != 0b1111).then_some("Read of uninitialized"), || {
            let color = drawn("tN", &start(mask), &inputs);
            assert_close("tN", color, expected);
        });
    }
}

#[test]
fn the_arithmetic_is_that_of_the_later_models() {
    // D3D9 lets an instruction read two constants.
    let [x, y, z] = [c(0).read(), c(1).read(), r(1).read()];
    let cases: [(&str, u32, &[Src], [f32; 4]); 6] = [
        ("add", ADD, &[x, y], [0.75, 0.5, 1.125, 0.5]),
        ("sub", SUB, &[x, y], [-0.25, 1.0, 0.875, -1.5]),
        ("mul", MUL, &[x, y], [0.125, -0.1875, 0.125, -0.5]),
        ("mad", MAD, &[x, y, z], [-0.875, 0.4375, 0.5, -0.25]),
        ("lrp", LRP, &[x, y, z], [-0.625, -0.031_25, 0.125, -0.125]),
        ("dp3", DP3, &[x, y], [0.0625; 4]),
    ];
    for (name, opcode, sources, expected) in cases {
        let program =
            Program::pixel_1(4)
                .op(MOV, r(1).all(), &[c(2).read()])
                .op(opcode, r(0).all(), sources);
        let color = drawn(name, &program, &rows());
        assert_close(name, color, expected);
    }
}

/// `phase` separates two parts of a shader and changes no register.
#[test]
fn phase_keeps_the_registers() {
    let program = Program::pixel_1(4)
        .op(MOV, r(0).all(), &[c(0).read()])
        .op(MOV, r(1).all(), &[c(1).read()])
        .bare(PHASE, &[])
        .op(ADD, r(0).all(), &[r(0).read(), r(1).read()]);
    refused("Read of uninitialized", || {
        let color = drawn("phase", &program, &rows());
        assert_close("phase", color, [0.75, 0.5, 1.125, 0.5]);
    });
    let program = Program::pixel_1(4)
        .op(MOV, r(0).all(), &[c(0).read()])
        .op(MOV, r(1).all(), &[c(1).read()])
        .bare(PHASE, &[])
        .op(ADD, r(0).write(RGB), &[r(0).read(), r(1).read()])
        .op(MOV, r(0).write(ALPHA), &[c(1).read()]);
    let color = drawn("phase without the alpha", &program, &rows());
    assert_close("phase without the alpha", color, [0.75, 0.5, 1.125, 1.0]);
}

/// The colours of the vertex shader are inputs by number.
#[test]
fn the_inputs_are_the_two_colours() {
    let mut inputs = rows();
    inputs.set_coordinate(1, [-0.5, -0.25, -0.75, -0.125]);
    inputs.set_coordinate(2, [-0.875, -0.625, -1.0, 0.0]);
    let program = Program::pixel_1(1).op(SUB, r(0).all(), &[v(0).read(), v(1).read()]);
    let color = drawn("v0 - v1", &program, &inputs);
    assert_close("v0 - v1", color, [0.375, 0.375, 0.25, -0.125]);
}

/// A `vs_1_1` prologue that places its vertices.
fn vertex() -> Program {
    Program::vertex(1)
        .declare(DeclUsage::Position, 0, v(0).all())
        .op(MOV, raster(0).all(), &[v(0).read()])
}

/// The number of a varying in the order the stage between shows them.
const FIRST_COORDINATE: usize = 2;
const FIRST_COLOR: usize = 18;
const FOG: usize = 20;

/// A varying of the first point, equal in both shaders.
fn returned(name: &str, program: &Program, number: usize, inputs: &Inputs) -> [f32; 4] {
    varying(&agree_vertex(name, &program.parse(), PLAIN, inputs), number)
}

/// A varying of the first point.
fn varying(targets: &Pixels, number: usize) -> [f32; 4] {
    let is_drawn = |pixel: &&[f32; 4]| pixel[0].to_bits() != CLEAR.to_bits();
    let mut column = targets[number % 4].iter().skip(number / 4).step_by(8);
    *column.find(is_drawn).expect("a point")
}

/// `mov` to the address register rounds down.
#[test]
fn an_address_is_rounded_down() {
    let mut inputs = rows();
    for (row, number) in (0..64_u16).map(|row| (usize::from(row), f32::from(row))) {
        inputs.set(row, [number; 4]);
    }
    for (index, row) in [
        (1.75, 21.0),
        (1.5, 21.0),
        (-0.25, 19.0),
        (-1.5, 18.0),
        (3.0, 23.0),
    ] {
        inputs.set(0, [index; 4]);
        let program = vertex().op(MOV, a(0).write(1), &[c(0).read()]).op(
            MOV,
            ot(0).all(),
            &[c(20).relative_in_model_1()],
        );
        let result = returned("a0", &program, FIRST_COORDINATE, &inputs);
        assert_close(&format!("a0 = {index}"), result, [row; 4]);
    }
}

#[test]
fn vertex_opcodes_have_their_model_1_results() {
    let mut inputs = rows();
    inputs.set(4, [2.5, -1.25, 8.0, 200.0]);
    inputs.set(5, [0.5, 0.25, 4.0, 3.0]);
    inputs.set(6, [2.0, 3.0, 0.5, -1.0]);
    let cases: [(&str, u32, &[Src], [f32; 4]); 8] = [
        ("expp", EXPP, &[c(4).lane(0)], [4.0, 0.5, 5.656_854, 1.0]),
        (
            "expp negative",
            EXPP,
            &[c(4).lane(1)],
            [0.25, 0.75, 0.420_448_2, 1.0],
        ),
        ("logp", LOGP, &[c(4).lane(2)], [3.0, 1.0, 3.0, 1.0]),
        (
            "logp negative",
            LOGP,
            &[c(4).lane(1)],
            [0.0, 1.25, 0.321_928_1, 1.0],
        ),
        ("lit", LIT, &[c(5).read()], [1.0, 0.5, 0.015_625, 1.0]),
        (
            "dst",
            DST,
            &[c(5).read(), c(6).read()],
            [1.0, 0.75, 4.0, -1.0],
        ),
        ("not clamped", MOV, &[c(4).read()], [2.5, -1.25, 8.0, 200.0]),
        (
            "m4x4",
            M4X4,
            &[c(6).read(), c(0).read()],
            [3.75, -0.6875, -0.1875, 0.875],
        ),
    ];
    for (name, opcode, sources, expected) in cases {
        let program = vertex().op_on_copies(4, opcode, ot(0).all(), sources);
        let result = returned(name, &program, FIRST_COORDINATE, &inputs);
        assert_close(name, result, expected);
    }
}

/// The exponent and the mantissa of `logp` are exact, also next to a power of two.
#[test]
fn logp_splits_every_number() {
    let mut inputs = rows();
    let program = vertex().op(LOGP, ot(0).all(), &[c(4).lane(0)]);
    let powers = [-126, -100, -13, -1, 0, 1, 3, 13, 23, 100, 127];
    let near = powers.into_iter().flat_map(|exponent: i32| {
        let power = 2.0_f32.powi(exponent);
        let below = power.next_down().max(f32::MIN_POSITIVE);
        [below, power, power.next_up(), power * 1.75]
    });
    for number in near.chain([10.0, 0.3, -10.0, f32::MAX]) {
        inputs.set(4, [number, 9.0, 9.0, 9.0]);
        let name = format!("{number:e}");
        let result = returned(&name, &program, FIRST_COORDINATE, &inputs);
        let size = f64::from(number.abs());
        let bits = number.abs().to_bits();
        let exponent = i16::try_from(bits >> 23).expect("eight bits") - 127;
        let mantissa = f32::from_bits(bits & 0x007F_FFFF | 1.0_f32.to_bits());
        assert_eq!(result[..2], [f32::from(exponent), mantissa], "{name}");
        assert!((f64::from(result[2]) - size.log2()).abs() < 1e-4, "{name}");
        assert_eq!(result[3].to_bits(), 1.0_f32.to_bits(), "{name}");
    }
    // The twin compares an infinite number as a finite one, so only AIR is looked at.
    // Any infinite varying reaches the pixel as the largest finite number.
    for (number, expected) in [
        (0.0, [-1e19, 1.0, -1e19, 1.0]),
        (f32::INFINITY, [128.0, 1.0, f32::MAX, 1.0]),
        (f32::NEG_INFINITY, [128.0, 1.0, f32::MAX, 1.0]),
    ] {
        inputs.set(4, [number; 4]);
        let mut emitter = Emitter::new();
        let comparison = scene::compare_vertex(&mut emitter, &program.parse(), PLAIN, &inputs);
        let comparison = comparison.expect("AIR");
        let result = varying(&comparison.air, FIRST_COORDINATE);
        assert_close(&format!("{number}"), result, expected);
    }
}

/// The instructions of the AIR stage of a vertex shader.
fn body(program: &Program) -> Vec<String> {
    let (attributes, planes, kinds) = PLAIN;
    let mut emitter = Emitter::new();
    let stage = emitter.vertex(&program.parse(), attributes, planes, kinds);
    Module::new(stage.expect("AIR").bytes()).body()
}

/// The exponent and the mantissa come from the bits alone.
///
/// The precision of `log2` and `exp2` is the GPU's: one where they are exact
/// draws the right numbers either way.
#[test]
fn the_parts_of_logp_need_no_logarithm() {
    for (mask, has_logarithm) in [
        (0b0001, false),
        (0b0010, false),
        (0b0011, false),
        (0b0100, true),
    ] {
        let body = body(&vertex().op(LOGP, ot(0).write(mask), &[c(4).lane(0)]));
        let calls = |name| body.iter().any(|line| line.contains(name));
        assert_eq!(calls("log2"), has_logarithm, "mask {mask:#b}: {body:#?}");
        assert!(!calls("exp2"), "mask {mask:#b}: {body:#?}");
    }
}

/// Later models have the logarithm in every lane.
#[test]
fn logp_of_model_2_has_one_result() {
    let mut inputs = rows();
    inputs.set(4, [10.0; 4]);
    let program = Program::vertex(2)
        .declare(DeclUsage::Position, 0, v(0).all())
        .op(MOV, raster(0).all(), &[v(0).read()])
        .op(LOGP, ot(0).all(), &[c(4).lane(0)]);
    let result = returned("vs_2_0", &program, FIRST_COORDINATE, &inputs);
    assert_close("vs_2_0", result, [std::f32::consts::LOG2_10; 4]);
}

/// From `vs_2_0` on `expp` gives the power alone.
#[test]
fn expp_of_model_2_has_one_result() {
    let mut inputs = rows();
    inputs.set(4, [2.5; 4]);
    let program = Program::vertex(2)
        .declare(DeclUsage::Position, 0, v(0).all())
        .op(MOV, raster(0).all(), &[v(0).read()])
        .op(EXPP, ot(0).all(), &[c(4).lane(0)]);
    let result = returned("vs_2_0", &program, FIRST_COORDINATE, &inputs);
    assert_close("vs_2_0", result, [5.656_854; 4]);
}

/// A power above every number is finite, as with `exp` of the later models.
#[test]
fn expp_overflows_to_a_finite_number() {
    let mut inputs = rows();
    inputs.set(4, [200.25; 4]);
    let program = vertex().op(EXPP, ot(0).all(), &[c(4).lane(0)]);
    let mut emitter = Emitter::new();
    let comparison = scene::compare_vertex(&mut emitter, &program.parse(), PLAIN, &inputs);
    let comparison = comparison.expect("AIR");
    let result = varying(&comparison.air, FIRST_COORDINATE);
    assert_close("expp", result, [1e19, 0.25, 1e19, 1.0]);
}

/// The first two lanes do not depend on the precision of `exp2`, which is the GPU's.
#[test]
fn the_parts_of_expp_need_no_exp2() {
    for (mask, has_power) in [
        (0b0001, false),
        (0b0010, false),
        (0b0011, false),
        (0b0100, true),
    ] {
        let body = body(&vertex().op(EXPP, ot(0).write(mask), &[c(4).lane(0)]));
        let is_called = body.iter().any(|line| line.contains("exp2"));
        assert_eq!(is_called, has_power, "mask {mask:#b}: {body:#?}");
    }
}

/// A shader with a number of its own in `v1` for every vertex, and its inputs.
fn vertex_with_numbers(numbers: impl Iterator<Item = f32>) -> (Program, Inputs) {
    let mut inputs = Inputs::points(1);
    let size = inputs.attributes.len() / POINTS;
    let vertices = inputs.attributes.chunks_mut(size);
    for (vertex, number) in vertices.zip(numbers) {
        vertex[attribute_floats(1)] = number;
    }
    let program = Program::vertex(1)
        .declare(DeclUsage::Position, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 0, v(1).all())
        .op(MOV, raster(0).all(), &[v(0).read()]);
    (program, inputs)
}

/// All powers have the bits of their number.
#[test]
fn the_power_of_the_whole_part_is_exact() {
    let exponents = || -126_i16..=127;
    let numbers = exponents().map(|exponent| f32::from(exponent) + 0.25);
    let (program, inputs) = vertex_with_numbers(numbers);
    let program = program.op(EXPP, ot(0).all(), &[v(1).lane(0)]);
    let drawn = scene::coordinates(&program.parse(), &inputs, 1).swap_remove(0);
    for (exponent, result) in exponents().zip(drawn) {
        let expected = [2.0_f32.powi(exponent.into()), 0.25];
        assert_eq!(result[..2], expected, "2^{exponent}");
    }
}

/// Below the normal numbers the power is zero.
///
/// The products show a denormal number on a device that keeps them. An Apple
/// GPU takes it for zero.
#[test]
fn a_tiny_power_of_the_whole_part_is_zero() {
    const EXPONENTS: [f32; 6] = [-127.0, -130.0, -149.0, -150.0, -200.0, -1e19];
    let (program, mut inputs) = vertex_with_numbers(EXPONENTS.into_iter());
    inputs.set(4, [2.0_f32.powi(127); 4]);
    let program = program
        .op(EXPP, r(0).write(1), &[v(1).lane(0)])
        .op(MUL, r(0).all(), &[r(0).lane(0), c(4).read()])
        .op(MUL, ot(0).all(), &[r(0).read(), c(4).read()]);
    let drawn = scene::coordinates(&program.parse(), &inputs, 1).swap_remove(0);
    for (exponent, result) in EXPONENTS.into_iter().zip(drawn) {
        assert_close(&format!("2^{exponent}"), result, [0.0; 4]);
    }
}

/// An address register rounds down, so a power a last bit too small would be a row off.
#[test]
fn the_power_of_the_whole_part_is_an_address() {
    const CASES: [(f32, f32); 8] = [
        (-200.0, 20.0),
        (-1.0, 20.0),
        (0.0, 21.0),
        (1.0, 22.0),
        (2.5, 24.0),
        (3.0, 28.0),
        (4.75, 36.0),
        (5.0, 52.0),
    ];
    let (program, mut inputs) =
        vertex_with_numbers(CASES.into_iter().map(|(exponent, _)| exponent));
    for (row, number) in (0..64_u16).map(|row| (usize::from(row), f32::from(row))) {
        inputs.set(row, [number; 4]);
    }
    let program = program
        .op(EXPP, r(0).write(1), &[v(1).lane(0)])
        .op(MOV, a(0).write(1), &[r(0).lane(0)])
        .op(MOV, ot(0).all(), &[c(20).relative_in_model_1()]);
    let drawn = scene::coordinates(&program.parse(), &inputs, 1).swap_remove(0);
    for ((exponent, row), result) in CASES.into_iter().zip(drawn) {
        assert_close(&format!("2^{exponent}"), result, [row; 4]);
    }
}

#[test]
fn expp_computes_the_lanes_of_its_mask() {
    let mut inputs = rows();
    inputs.set(4, [2.5; 4]);
    let expected = [4.0, 0.5, 5.656_854, 1.0];
    for lane in 0..4 {
        let program = vertex()
            .op(MOV, r(0).all(), &[c(0).read()])
            .op(EXPP, r(0).write(1 << lane), &[c(4).lane(0)])
            .op(MOV, ot(0).all(), &[r(0).read()]);
        let result = returned("expp", &program, FIRST_COORDINATE, &inputs);
        let mut row = ROWS[0];
        row[lane] = expected[lane];
        assert_close(&format!("expp lane {lane}"), result, row);
    }
}

/// The colours are limited to zero and one; without a write the first is white.
#[test]
fn vertex_outputs_have_limits_and_defaults() {
    let mut inputs = rows();
    inputs.set(4, [3.0, -1.0, 0.5, 2.0]);
    let limited = [1.0, 0.0, 0.5, 1.0];
    inputs.set(5, [0.375; 4]);
    for (name, number, expected) in [
        ("oD0 unwritten", FIRST_COLOR, [1.0; 4]),
        ("oD1 unwritten", FIRST_COLOR + 1, [0.0; 4]),
    ] {
        let result = returned(name, &vertex(), number, &inputs);
        assert_close(name, result, expected);
    }
    for (fog, refusal) in [
        (raster(1).write(1), Some("must have full write mask")),
        (raster(1).all(), None),
    ] {
        let program = vertex()
            .op(MOV, od(0).all(), &[c(4).read()])
            .op(MOV, fog, &[c(5).lane(0)])
            .op(MOV, ot(0).write(0b0011), &[c(4).read()]);
        refused(refusal, || {
            let result = returned("oD0", &program, FIRST_COLOR, &inputs);
            assert_close("oD0", result, limited);
            let [x, y, ..] = returned("oT0", &program, FIRST_COORDINATE, &inputs);
            assert!(is_close(x, 3.0) && is_close(y, -1.0), "oT0 {x}, {y}");
            let [factor, ..] = returned("oFog", &program, FOG, &inputs);
            assert!(is_close(factor, 0.375), "oFog {factor}");
        });
    }
}
