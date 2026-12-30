//! Every opcode that computes, its operands and its destination.

use super::{
    program::{
        ABS, ADD, CMP, CND, CRS, DP2ADD, DP3, DP4, DST, DSX, DSY, Dst, EXP, EXPP, FRC, LIT, LOG,
        LOGP, LRP, M3X2, M3X3, M3X4, M4X3, M4X4, MAD, MAX, MIN, MOV, MUL, NOP, NRM, POW, RCP, RSQ,
        SGE, SGN, SINCOS, SLT, SUB, VPOS, a, int, o, r,
    },
    *,
};

/// The first five constants of the tests with fixed operands.
const ROWS: [[f32; 4]; 5] = [
    [1.5, -2.0, 0.25, 3.0],
    [-0.5, 4.0, 2.0, -1.25],
    [0.75, -1.0, 5.0, 0.5],
    [2.0, 0.5, -1.0, 1.0],
    [-1.0, 1.0, 3.0, 0.25],
];

const XY: u32 = 0b0011;
const XYZ: u32 = 0b0111;
const ALL: u32 = 0b1111;

/// An opcode, the lanes it writes and its operands.
struct Case {
    name: &'static str,
    opcode: u32,
    mask: u32,
    sources: &'static [Src],
    /// The result, with zero in the lanes the mask leaves out.
    expected: [f32; 4],
}

const fn case(
    name: &'static str,
    opcode: u32,
    mask: u32,
    sources: &'static [Src],
    expected: [f32; 4],
) -> Case {
    Case {
        name,
        opcode,
        mask,
        sources,
        expected,
    }
}

const A: Src = c(0).read();
const B: Src = c(1).read();
const C: Src = c(2).read();

/// The opcodes with the results D3D9 defines for the constants of [`ROWS`].
const CASES: [Case; 37] = [
    case("mov", MOV, ALL, &[A], ROWS[0]),
    case("add", ADD, ALL, &[A, B], [1.0, 2.0, 2.25, 1.75]),
    case("sub", SUB, ALL, &[A, B], [2.0, -6.0, -1.75, 4.25]),
    case("mul", MUL, ALL, &[A, B], [-0.75, -8.0, 0.5, -3.75]),
    case("mad", MAD, ALL, &[A, B, C], [0.0, -9.0, 5.5, -3.25]),
    case("min", MIN, ALL, &[A, B], [-0.5, -2.0, 0.25, -1.25]),
    case("max", MAX, ALL, &[A, B], [1.5, 4.0, 2.0, 3.0]),
    case("slt", SLT, ALL, &[A, B], [0.0, 1.0, 1.0, 0.0]),
    case("slt equal", SLT, ALL, &[A, A], [0.0; 4]),
    case("sge", SGE, ALL, &[A, B], [1.0, 0.0, 0.0, 1.0]),
    case("sge equal", SGE, ALL, &[A, A], [1.0; 4]),
    case("lrp", LRP, ALL, &[A, B, C], [-1.125, -11.0, 4.25, -4.75]),
    case("frc", FRC, ALL, &[C], [0.75, 0.0, 0.0, 0.5]),
    case("abs", ABS, ALL, &[A], [1.5, 2.0, 0.25, 3.0]),
    case("sgn", SGN, ALL, &[A], [1.0, -1.0, 1.0, 1.0]),
    case("cmp", CMP, ALL, &[A, B, C], [-0.5, -1.0, 2.0, -1.25]),
    case("rcp", RCP, ALL, &[c(0).lane(3)], [0.333_333_34; 4]),
    case("rcp negative", RCP, ALL, &[c(0).lane(1)], [-0.5; 4]),
    case("rsq", RSQ, ALL, &[c(0).lane(3)], [0.577_350_3; 4]),
    case("rsq negative", RSQ, ALL, &[c(2).lane(1)], [1.0; 4]),
    case("exp", EXP, ALL, &[c(0).lane(3)], [8.0; 4]),
    case("expp", EXPP, ALL, &[c(0).lane(1)], [0.25; 4]),
    case("log", LOG, ALL, &[c(0).lane(3)], [1.584_962_5; 4]),
    case("logp negative", LOGP, ALL, &[c(0).lane(1)], [1.0; 4]),
    case("pow", POW, ALL, &[c(0).lane(0), c(1).lane(1)], [5.0625; 4]),
    case(
        "pow negative",
        POW,
        ALL,
        &[c(0).lane(1), c(0).lane(3)],
        [8.0; 4],
    ),
    case(
        "sincos",
        SINCOS,
        XY,
        &[c(0).lane(0)],
        [0.070_737_2, 0.997_495, 0.0, 0.0],
    ),
    case("dp3", DP3, ALL, &[A, B], [-8.25; 4]),
    case("dp4", DP4, ALL, &[A, B], [-12.0; 4]),
    case("dp2add", DP2ADD, ALL, &[A, B, c(2).lane(2)], [-3.75; 4]),
    case("m4x4", M4X4, ALL, &[A, B], [-12.0, 5.875, 4.75, -2.0]),
    case("m4x3", M4X3, XYZ, &[A, B], [-12.0, 5.875, 4.75, 0.0]),
    case("m3x4", M3X4, ALL, &[A, B], [-8.25, 4.375, 1.75, -2.75]),
    case("m3x3", M3X3, XYZ, &[A, B], [-8.25, 4.375, 1.75, 0.0]),
    case("m3x2", M3X2, XY, &[A, B], [-8.25, 4.375, 0.0, 0.0]),
    case(
        "nrm",
        NRM,
        ALL,
        &[A],
        [0.597_022_3, -0.796_029_7, 0.099_503_72, 1.194_044_6],
    ),
    case("crs", CRS, XYZ, &[A, B], [-5.0, -3.125, 5.0, 0.0]),
];

/// The two opcodes that treat the lanes apart, with the lanes that matter in place.
const LANE_CASES: [Case; 5] = [
    case(
        "lit",
        LIT,
        ALL,
        &[c(2).swizzle([0, 2, 1, 3])],
        [1.0, 0.75, 2.236_068, 1.0],
    ),
    case("lit unlit", LIT, ALL, &[B], [1.0, 0.0, 0.0, 1.0]),
    case("lit without a base", LIT, ALL, &[C], [1.0, 0.75, 0.0, 1.0]),
    case("dst", DST, ALL, &[A, B], [1.0, -8.0, 0.25, -1.25]),
    case("cnd", CND, ALL, &[c(0).lane(0), B, C], ROWS[1]),
];

fn inputs_with_rows() -> Inputs {
    let mut inputs = Inputs::new(1);
    for (index, row) in ROWS.into_iter().enumerate() {
        inputs.set(index, row);
    }
    inputs
}

/// The first pixel of target 0 of a pixel shader.
fn shade(name: &str, program: &Program, inputs: &Inputs) -> Option<[f32; 4]> {
    Some(agree(name, &program.parse(), VariantKey::default(), inputs)?[0][0])
}

#[test]
fn opcodes_compute_what_d3d9_defines() {
    let inputs = inputs_with_rows();
    for case in CASES.iter().chain(&LANE_CASES) {
        let program = Program::pixel(3)
            .op(case.opcode, r(0).write(case.mask), case.sources)
            .op(MOV, oc(0).all(), &[r(0).read()]);
        let Some(result) = shade(case.name, &program, &inputs) else {
            return;
        };
        assert_close(case.name, result, case.expected);
    }
}

#[test]
fn opcodes_agree_with_their_twins_in_both_stages() {
    let sources = [
        v(0).swizzle([1, 3, 0, 2]).negated(),
        v(1).swizzle([2, 0, 3, 1]),
        v(2).swizzle([3, 2, 1, 0]),
    ];
    let matrix = [v(0).swizzle([2, 0, 3, 1]), c(9).read(), v(2).read()];
    let vertex = Program::vertex(3)
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .declare(DeclUsage::Position, 0, v(3).all())
        .declare(DeclUsage::Texcoord, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 1, v(1).all())
        .declare(DeclUsage::Texcoord, 2, v(2).all())
        .op(MOV, o(0).all(), &[v(3).read()]);
    for case in CASES.iter().chain(&LANE_CASES) {
        let is_matrix = matches!(case.opcode, M4X4 | M4X3 | M3X4 | M3X3 | M3X2);
        let sources = if is_matrix { &matrix } else { &sources };
        let sources = &sources[..case.sources.len()];
        for mask in [case.mask, case.mask & 0b0101, case.mask & 0b1010] {
            let pixel = pixel_with_inputs()
                .op(case.opcode, r(0).write(mask), sources)
                .op(MOV, oc(0).all(), &[r(0).read()]);
            let vertex = vertex
                .clone()
                .op(case.opcode, r(0).write(mask), sources)
                .op(MOV, o(1).all(), &[r(0).read()]);
            let inputs = Inputs::new(u64::from(mask) + 2);
            let variant = VariantKey::default();
            if agree(case.name, &pixel.parse(), variant, &inputs).is_none() {
                return;
            }
            agree_vertex(case.name, &vertex.parse(), PLAIN, &inputs);
        }
    }
}

#[test]
fn derivatives_follow_the_axes_of_the_target() {
    let program = Program::pixel(3)
        .declare_raster(VPOS)
        .op(
            MUL,
            r(0).all(),
            &[VPOS.swizzle([0, 1, 0, 1]), c(0).swizzle([0, 0, 1, 1])],
        )
        .op(DSX, oc(0).all(), &[r(0).read()])
        .op(DSY, oc(1).all(), &[r(0).read()]);
    let variant = VariantKey {
        color_out_mask: 0b11,
        ..VariantKey::default()
    };
    let Some(targets) = agree(
        "derivatives",
        &program.parse(),
        variant,
        &inputs_with_rows(),
    ) else {
        return;
    };
    assert_close("dsx", targets[0][0], [1.5, 0.0, -2.0, 0.0]);
    assert_close("dsy", targets[1][0], [0.0, 1.5, 0.0, -2.0]);
}

/// The results the zero rule of D3D9 needs: finite for every finite operand.
#[test]
fn scalar_opcodes_are_finite_for_every_finite_operand() {
    const HUGE: f32 = 1e4;
    let special = |name: &str, program: &Program, row: [f32; 4]| {
        let mut inputs = Inputs::new(1);
        inputs.set(0, row);
        let comparison = scene::compare_pixel(
            &mut Emitter::new(),
            &program.parse(),
            VariantKey::default(),
            &inputs,
        );
        let comparison = comparison.unwrap_or_else(|error| panic!("{name}: {error:?}"));
        comparison.map(|comparison| comparison.air[0][0])
    };
    let of = |opcode, sources: &[Src]| {
        Program::pixel(3)
            .op(opcode, r(0).all(), sources)
            .op(MOV, oc(0).all(), &[r(0).read()])
    };
    let x = c(0).lane(0);
    let y = c(0).lane(1);
    for (name, program, row, expected) in [
        ("rcp", of(RCP, &[x]), [0.0; 4], 1e19),
        ("rcp denormal", of(RCP, &[x]), [1e-40; 4], 1e19),
        ("rsq", of(RSQ, &[x]), [0.0; 4], 1e19),
        ("rsq negative zero", of(RSQ, &[x]), [-0.0; 4], 1e19),
        ("log", of(LOG, &[x]), [0.0; 4], -1e19),
        ("logp", of(LOGP, &[x]), [0.0; 4], -1e19),
        ("exp small", of(EXP, &[x]), [-HUGE; 4], 0.0),
        ("pow zero", of(POW, &[x, y]), [0.0, 2.0, 0.0, 0.0], 0.0),
        ("nrm", of(NRM, &[x]), [0.0; 4], 0.0),
    ] {
        let Some(result) = special(name, &program, row) else {
            return;
        };
        assert_close(name, result, [expected; 4]);
    }
    for (name, program, row) in [
        ("exp", of(EXP, &[x]), [HUGE; 4]),
        ("expp", of(EXPP, &[x]), [HUGE; 4]),
        ("pow", of(POW, &[x, y]), [HUGE; 4]),
        ("pow of zero", of(POW, &[x, y]), [0.0, -1.0, 0.0, 0.0]),
        (
            "nrm of a large last lane",
            of(NRM, &[c(0).read()]),
            [1e-18, 0.0, 0.0, 3e38],
        ),
    ] {
        let Some(result) = special(name, &program, row) else {
            return;
        };
        let is_finite = result.iter().all(|lane| lane.is_finite());
        assert!(is_finite, "{name}: {result:?}");
        assert!(result[3] > 1e38, "{name}: {result:?}");
    }
}

/// Constants the shader defines fold to what the GPU computes from a buffer.
#[test]
fn defined_constants_give_the_same_results() {
    let inputs = inputs_with_rows();
    for case in CASES.iter().chain(&LANE_CASES) {
        let mut program = Program::pixel(3);
        for (index, row) in (0..).zip(ROWS) {
            program = program.define(index, row);
        }
        let program = program
            .op(case.opcode, r(0).write(case.mask), case.sources)
            .op(MOV, oc(0).all(), &[r(0).read()]);
        let Some(result) = shade(case.name, &program, &inputs) else {
            return;
        };
        assert_close(case.name, result, case.expected);
    }
}

#[test]
fn source_modifiers_change_the_operand() {
    let [x, y, z, w] = ROWS[0];
    let row = ROWS[0];
    let expected = [
        row.map(|value| -value),
        row.map(|value| value - 0.5),
        row.map(|value| 0.5 - value),
        row.map(|value| 2.0f32.mul_add(value, -1.0)),
        row.map(|value| 2.0f32.mul_add(-value, 1.0)),
        row.map(|value| 1.0 - value),
        row.map(|value| 2.0 * value),
        row.map(|value| -2.0 * value),
        [x / z, y / z, 1.0, w / z],
        [x / w, y / w, z / w, 1.0],
        row.map(f32::abs),
        row.map(|value| -value.abs()),
    ];
    for (number, expected) in (1..).zip(expected) {
        let program = Program::pixel(3).op(MOV, oc(0).all(), &[c(0).read().modifier(number)]);
        let name = format!("modifier {number}");
        let Some(result) = shade(&name, &program, &inputs_with_rows()) else {
            return;
        };
        assert_close(&name, result, expected);
    }
}

#[test]
fn destination_modifiers_change_the_result() {
    let saturated = [1.0, 0.0, 0.25, 1.0];
    let scaled = |factor: f32| ROWS[0].map(|value| value * factor);
    let to = oc(0).all();
    for (name, dst, expected) in [
        ("saturate", to.saturate(), saturated),
        ("x2", to.shift(1), scaled(2.0)),
        ("x4", to.shift(2), scaled(4.0)),
        ("d2", to.shift(15), scaled(0.5)),
        ("d8", to.shift(13), scaled(0.125)),
        (
            "d8 saturate",
            to.shift(13).saturate(),
            [0.1875, 0.0, 0.031_25, 0.375],
        ),
    ] {
        let program = Program::pixel(3).op(MOV, dst, &[A]);
        let comparison = scene::compare_pixel(
            &mut Emitter::new(),
            &program.parse(),
            VariantKey::default(),
            &inputs_with_rows(),
        );
        let Some(comparison) = comparison.expect("AIR") else {
            return;
        };
        assert_close(name, comparison.air[0][0], expected);
    }
}

/// The result of an instruction does not see its own writes.
#[test]
fn an_instruction_reads_its_operands_before_it_writes() {
    let whole: Dst = r(0).all();
    let program = Program::pixel(3)
        .op(MOV, whole, &[A])
        .op(MOV, whole, &[r(0).swizzle([3, 2, 1, 0])])
        .op(M4X4, whole, &[r(0).swizzle([3, 2, 1, 0]), B])
        .bare(NOP, &[])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    let Some(result) = shade("overlap", &program, &inputs_with_rows()) else {
        return;
    };
    assert_close("overlap", result, [-12.0, 5.875, 4.75, -2.0]);
}

/// Registers of the other files as operands of a computation.
#[test]
fn integers_and_address_lanes_read_as_floats() {
    let mut inputs = inputs_with_rows();
    inputs.ints[3] = [-7, 2, 100, 0];
    let program = Program::pixel(3)
        .define_int(4, [9, -9, 1, 2])
        .op(MOV, oc(0).all(), &[int(3).read()])
        .op(ADD, oc(1).all(), &[int(4).read(), int(3).swizzle([1; 4])]);
    let variant = VariantKey {
        color_out_mask: 0b11,
        ..VariantKey::default()
    };
    let comparison = scene::compare_pixel(&mut Emitter::new(), &program.parse(), variant, &inputs);
    let Some(comparison) = comparison.expect("AIR") else {
        return;
    };
    assert_close("int", comparison.air[0][0], [-7.0, 2.0, 100.0, 0.0]);
    assert_close("defi", comparison.air[1][0], [11.0, -7.0, 3.0, 4.0]);

    let program = Program::vertex(3)
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .declare(DeclUsage::Position, 0, v(0).all())
        .op(MOV, o(0).all(), &[v(0).read()])
        .op(program::MOVA, a(0).all(), &[A])
        .op(MOV, o(1).all(), &[a(0).read()]);
    agree_vertex("a0", &program.parse(), PLAIN, &inputs);
}
