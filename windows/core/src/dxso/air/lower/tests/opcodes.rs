//! Every opcode that computes, its operands and its destination.

use super::{
    program::{
        ABS, ADD, CMP, CRS, DP2ADD, DP3, DP4, DST, DSX, DSY, Dst, EXP, EXPP, FRC, LIT, LOG, LOGP,
        LRP, M3X2, M3X3, M3X4, M4X3, M4X4, MAD, MAX, MIN, MOV, MUL, NOP, NRM, POW, RCP, RSQ, SGE,
        SGN, SINCOS, SLT, SUB, VPOS, a, int, o, r,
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

/// The source modifier that takes the absolute value.
const ABSOLUTE: u32 = 11;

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

impl Case {
    /// What D3D9 says to a use of the opcode in a stage of model 3 that has none like it.
    const fn refusal(&self, is_vertex: bool) -> Option<&'static str> {
        match (self.opcode, is_vertex) {
            (SUB, false) => Some("not supported by version"),
            (SUB | CMP | DP2ADD, true) | (SLT | SGE | SGN | EXPP | LOGP | LIT | DST, false) => {
                Some("Unrecognized instruction")
            }
            (SGN, true) if self.sources.len() == 1 => Some("Invalid parameter count"),
            _ => None,
        }
    }

    /// What D3D9 says to a mask other than that of the case.
    const fn refusal_of_mask(&self, mask: u32) -> Option<&'static str> {
        match self.opcode {
            M4X4 | M4X3 | M3X4 | M3X3 | M3X2 | NRM if mask != self.mask => Some("writemask"),
            _ => None,
        }
    }
}

/// Draw an opcode behind the start of a shader in every stage of model 3 that has it.
fn compute(case: &Case, inputs: &Inputs, start: impl Fn(Program) -> Program) {
    let compute = |stage| {
        let to = r(0).write(case.mask);
        start(stage).op_on_copies(4, case.opcode, to, case.sources)
    };
    refused(case.refusal(false), || {
        let program = compute(Program::pixel(3)).op(MOV, oc(0).all(), &[r(0).read()]);
        assert_close(case.name, shade(case.name, &program, inputs), case.expected);
    });
    refused(case.refusal(true), || {
        let stage = vertex_with_position().declare(DeclUsage::Texcoord, 0, o(1).all());
        let program = compute(stage).op(MOV, o(1).all(), &[r(0).read()]);
        let result = returned(case.name, &program, inputs);
        assert_close(case.name, result, case.expected);
    });
}

const A: Src = c(0).read();
const B: Src = c(1).read();
const C: Src = c(2).read();
/// The registers D3D9 wants next to the operand of `sgn` for the steps in between.
const STEPS: [Src; 2] = [r(8).read(), r(9).read()];

/// The opcodes with the results D3D9 defines for the constants of [`ROWS`].
const CASES: [Case; 38] = [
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
    case(
        "sgn with room for its steps",
        SGN,
        ALL,
        &[A, STEPS[0], STEPS[1]],
        [1.0, -1.0, 1.0, 1.0],
    ),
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

/// The opcodes that treat the lanes apart, with the lanes that matter in place.
const LANE_CASES: [Case; 4] = [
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
];

fn inputs_with_rows() -> Inputs {
    let mut inputs = Inputs::new(1);
    for (index, row) in ROWS.into_iter().enumerate() {
        inputs.set(index, row);
    }
    inputs
}

/// The first pixel of target 0 of a pixel shader.
fn shade(name: &str, program: &Program, inputs: &Inputs) -> [f32; 4] {
    agree(name, &program.parse(), VariantKey::default(), inputs)[0][0]
}

#[test]
fn opcodes_compute_what_d3d9_defines() {
    let inputs = inputs_with_rows();
    for case in CASES.iter().chain(&LANE_CASES) {
        compute(case, &inputs, |program| program);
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
    // The opcodes of one lane read the same one in all four. Of a power that is
    // too large the twin makes infinity.
    let single = [v(0).lane(1).negated(), v(1).lane(2).modifier(ABSOLUTE)];
    let sum = [sources[0], sources[1], v(2).lane(3)];
    let plain = [v(0).read().negated(), v(1).read()];
    let steps = [sources[0], STEPS[0], STEPS[1]];
    for case in CASES.iter().chain(&LANE_CASES) {
        let used = match case.opcode {
            M4X4 | M4X3 | M3X4 | M3X3 | M3X2 => &matrix[..],
            RCP | RSQ | EXP | EXPP | LOG | LOGP | POW | SINCOS => &single,
            DP2ADD => &sum,
            SGN => &steps,
            _ => &sources,
        };
        let forms = if case.opcode == CRS {
            vec![(used, Some("Swizzle not permitted")), (&plain, None)]
        } else {
            vec![(used, None)]
        };
        let masks = [case.mask, case.mask & 0b0101, case.mask & 0b1010];
        for ((used, refusal), mask) in forms
            .into_iter()
            .flat_map(|form| masks.map(|mask| (form, mask)))
        {
            let sources = &used[..case.sources.len()];
            let refusal = refusal.or_else(|| case.refusal_of_mask(mask));
            let inputs = Inputs::new(u64::from(mask) + 2);
            refused(case.refusal(false).or(refusal), || {
                let pixel = pixel_with_inputs()
                    .op_on_copies(4, case.opcode, r(0).write(mask), sources)
                    .op(MOV, oc(0).all(), &[r(0).read()]);
                agree(case.name, &pixel.parse(), VariantKey::default(), &inputs);
            });
            refused(case.refusal(true).or(refusal), || {
                let vertex = vertex
                    .clone()
                    .op_on_copies(4, case.opcode, r(0).write(mask), sources)
                    .op(MOV, o(1).all(), &[r(0).read()]);
                agree_vertex(case.name, &vertex.parse(), PLAIN, &inputs);
            });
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
    let targets = agree(
        "derivatives",
        &program.parse(),
        variant,
        &inputs_with_rows(),
    );
    assert_close("dsx", targets[0][0], [1.5, 0.0, -2.0, 0.0]);
    assert_close("dsy", targets[1][0], [0.0, 1.5, 0.0, -2.0]);
}

/// Next to a NaN `slt` holds and `sge` does not, as in the MSL twin.
#[test]
fn a_nan_is_less_and_not_greater_or_equal() {
    let mut inputs = Inputs::new(1);
    inputs.set(0, [f32::NAN, 1.0, f32::NAN, 1.0]);
    inputs.set(1, [1.0, f32::NAN, f32::NAN, 1.0]);
    for case in [
        case("slt", SLT, ALL, &[A, B], [1.0, 1.0, 1.0, 0.0]),
        case("sge", SGE, ALL, &[A, B], [0.0, 0.0, 0.0, 1.0]),
    ] {
        compute(&case, &inputs, |program| program);
    }
}

/// `exp`, `expp`, `pow` and `lit` of a power that is too large.
///
/// The operands are in a buffer, so only the GPU knows that they overflow,
/// and the test for it is compiled as if nothing were infinite. A later
/// product shows whether Metal kept it: infinity times zero is NaN.
#[test]
fn an_overflow_is_a_number_that_later_products_keep_finite() {
    const LARGE: f32 = 1e19;
    let power = c(0).lane(0);
    let base = c(0).lane(1);
    let lit = c(0).swizzle([2, 1, 0, 0]);
    let opcodes: [(&str, u32, &[Src], u32); 4] = [
        ("exp", EXP, &[power], 0),
        ("expp", EXPP, &[power], 0),
        ("pow", POW, &[base, power], 0),
        ("lit", LIT, &[lit], 2),
    ];
    for ((name, opcode, sources, lane), exponent) in opcodes
        .into_iter()
        .flat_map(|opcode| [128.0, 200.0, 1e19, f32::INFINITY].map(|power| (opcode, power)))
    {
        let mut inputs = Inputs::new(1);
        inputs.set(0, [exponent, 4.0, 1.0, 0.0]);
        inputs.set(1, [0.0, 4.0, 1.0, 0.0]);
        let program = Program::pixel(3)
            .define(8, [4.0; 4])
            .op(opcode, r(0).all(), sources)
            .op(MUL, r(1).all(), &[r(0).lane(lane), c(1).lane(1)])
            .op(MUL, r(2).all(), &[r(0).lane(lane), c(8).read()])
            .op(MOV, oc(0).write(0b0001), &[r(0).lane(lane)])
            .op(MUL, oc(0).write(0b0010), &[r(0).lane(lane), c(1).lane(0)])
            .op(MUL, oc(0).write(0b0100), &[r(1).read(), c(1).lane(0)])
            .op(MUL, oc(0).write(0b1000), &[r(2).read(), c(1).lane(0)]);
        let comparison = scene::compare_pixel(
            &mut Emitter::new(),
            &program.parse(),
            VariantKey::default(),
            &inputs,
        );
        let comparison = comparison.expect("AIR");
        let name = format!("{name} of {exponent}");
        assert_close(&name, comparison.air[0][0], [LARGE, 0.0, 0.0, 0.0]);
    }
}

/// The option for the comparison with the MSL emitter leaves infinity.
#[test]
fn an_overflow_stays_infinite_on_request() {
    let mut inputs = Inputs::new(1);
    inputs.set(0, [200.0, 4.0, 1.0, 0.0]);
    let program = Program::pixel(3)
        .op(EXP, r(0).all(), &[c(0).lane(0)])
        .op(MOV, oc(0).all(), &[r(0).read()])
        .parse();
    let mut emitter = Emitter::new();
    emitter.set_infinite_powers(true);
    let pixels = scene::draw_pixel(&mut emitter, &program, VariantKey::default(), &inputs);
    let pixels = pixels.expect("AIR");
    assert_eq!(pixels[0][0].map(f32::is_infinite), [true; 4]);
}

/// The results the zero rule of D3D9 needs: finite for every finite operand.
#[test]
fn scalar_opcodes_are_finite_for_every_finite_operand() {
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
        comparison.air[0][0]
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
        ("rcp small", of(RCP, &[x]), [1e-35; 4], 1e35),
        ("rsq", of(RSQ, &[x]), [0.0; 4], 1e19),
        ("rsq negative zero", of(RSQ, &[x]), [-0.0; 4], 1e19),
        ("log", of(LOG, &[x]), [0.0; 4], -1e19),
        ("logp", of(LOGP, &[x]), [0.0; 4], -1e19),
        ("exp small", of(EXP, &[x]), [-1e4; 4], 0.0),
        ("pow zero", of(POW, &[x, y]), [0.0, 2.0, 0.0, 0.0], 0.0),
        ("nrm", of(NRM, &[x]), [0.0; 4], 0.0),
        ("exp large", of(EXP, &[x]), [127.0; 4], 2.0_f32.powi(127)),
        ("pow of zero", of(POW, &[x, y]), [0.0, -1.0, 0.0, 0.0], 1e19),
        ("zero to zero", of(POW, &[x, y]), [0.0; 4], 1.0),
    ] {
        let result = special(name, &program, row);
        assert_close(name, result, [expected; 4]);
    }
    // The last lane is no part of the length and can exceed it.
    let row = [1e-18, 0.0, 0.0, 3e38];
    let result = special("nrm", &of(NRM, &[c(0).read()]), row);
    assert!(result[3].is_finite() && result[3] > 1e38, "{result:?}");
    // A vector of length zero stays as it is, the last lane included.
    let row = [0.0, 0.0, 0.0, 5.0];
    let result = special("nrm", &of(NRM, &[c(0).read()]), row);
    assert_close("nrm of zero", result, row);
    // The exponent is at most just below 128.
    let row = [1.0, 1.1, 0.0, 200.0];
    let result = special("lit", &of(LIT, &[c(0).read()]), row);
    let expected = 1.1_f32.powf(127.9961);
    let is_limited = (result[2] / expected - 1.0).abs() < 1e-3;
    assert!(is_limited, "lit: {result:?}, not {expected}");
}

/// Constants the shader defines fold to what the GPU computes from a buffer.
#[test]
fn defined_constants_give_the_same_results() {
    let inputs = inputs_with_rows();
    for case in CASES.iter().chain(&LANE_CASES) {
        compute(case, &inputs, |program| {
            let rows = (0..).zip(ROWS);
            rows.fold(program, |program, (index, row)| program.define(index, row))
        });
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
        // The others are for model 1.
        let is_of_model_3 = matches!(number, 1 | 11 | 12);
        refused((!is_of_model_3).then_some("Invalid src mod"), || {
            let result = shade(&name, &program, &inputs_with_rows());
            assert_close(&name, result, expected);
        });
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
        let program = Program::pixel(3).op(MOV, dst, &[A]).parse();
        let is_shifted = name != "saturate";
        refused(is_shifted.then_some("shifts not permitted"), || {
            let variant = VariantKey::default();
            let inputs = inputs_with_rows();
            let comparison = scene::compare_pixel(&mut Emitter::new(), &program, variant, &inputs);
            let comparison = comparison.expect("AIR");
            assert_close(name, comparison.air[0][0], expected);
        });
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
    refused("Dest register cannot be the same", || {
        let result = shade("overlap", &program, &inputs_with_rows());
        assert_close("overlap", result, [-12.0, 5.875, 4.75, -2.0]);
    });
    let reversed = r(0).swizzle([3, 2, 1, 0]);
    let program = Program::pixel(3)
        .op(MOV, whole, &[A])
        .op(MAD, whole, &[reversed, r(0).read(), reversed])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    let result = shade("reversed", &program, &inputs_with_rows());
    assert_close("reversed", result, [7.5, -0.25, -2.5, 6.0]);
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
    let program = program.parse();
    refused("i4.y", || {
        let comparison = scene::compare_pixel(&mut Emitter::new(), &program, variant, &inputs);
        let comparison = comparison.expect("AIR");
        assert_close("int", comparison.air[0][0], [-7.0, 2.0, 100.0, 0.0]);
        assert_close("defi", comparison.air[1][0], [11.0, -7.0, 3.0, 4.0]);
    });

    let program = Program::vertex(3)
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .declare(DeclUsage::Position, 0, v(0).all())
        .op(MOV, o(0).all(), &[v(0).read()])
        .op(program::MOVA, a(0).all(), &[A])
        .op(MOV, o(1).all(), &[a(0).read()]);
    refused("Invalid reg type", || {
        agree_vertex("a0", &program.parse(), PLAIN, &inputs);
    });
}

/// Any base to the power of zero is one, zero itself too, however the shader makes the exponent.
#[test]
fn a_power_of_zero_is_one() {
    /// What computes the exponent, from zeros in `c0` and `c6` and ones in `c1`.
    type Exponent = fn(Program) -> Program;
    let exponents: [(&str, Src, Exponent); 12] = [
        ("a constant", c(6).lane(0), |p| p),
        ("the negative of a constant", c(6).lane(0).negated(), |p| p),
        ("-|x| of a constant", c(6).lane(0).modifier(12), |p| p),
        ("a uniform", c(0).lane(0), |p| p),
        ("the negative of a uniform", c(0).lane(0).negated(), |p| p),
        ("slt", r(0).lane(0), |p| {
            p.op(SLT, r(0).all(), &[c(1).read(), c(0).read()])
        }),
        ("the negative of slt", r(0).lane(0).negated(), |p| {
            p.op(SLT, r(0).all(), &[c(1).read(), c(0).read()])
        }),
        (
            "the negative of what is never less",
            r(0).lane(0).negated(),
            |p| p.op(SLT, r(0).all(), &[c(1).read(), c(1).read()]),
        ),
        ("a denormal constant", c(7).lane(0), |p| p),
        ("a choice", r(0).lane(0), |p| {
            p.op(
                CMP,
                r(0).all(),
                &[c(1).read(), c(6).read().negated(), c(1).read()],
            )
        }),
        ("a product with a constant", r(0).lane(0), |p| {
            p.op(MUL, r(0).all(), &[c(1).read(), c(6).read().negated()])
        }),
        ("a saturated number", r(0).lane(0), |p| {
            p.op(MOV, r(0).all().saturate(), &[c(1).read().negated()])
        }),
    ];
    let mut inputs = Inputs::new(1);
    inputs.set(0, [0.0; 4]);
    inputs.set(1, [1.0; 4]);
    let bases = [0.0, -0.0, 2.0, -3.0];
    inputs.set(2, bases);
    let mut wrong = Vec::new();
    for (name, exponent, make) in exponents {
        let start = Program::pixel(3)
            .define(6, [0.0; 4])
            .define(7, [1e-40; 4])
            .define(8, bases);
        let start = make(start);
        let program = [c(2), c(8)]
            .into_iter()
            .zip(0..)
            .fold(start, |program, (base, target)| {
                (0..4).fold(program, |program, lane| {
                    let dst = oc(target).write(1 << lane);
                    program.op(POW, dst, &[base.lane(lane), exponent])
                })
            });
        let mut emitter = Emitter::new();
        let result = scene::compare_pixel(&mut emitter, &program.parse(), two_colors(), &inputs);
        let comparison = result.expect("AIR");
        for (base, target) in [("a uniform", 0), ("a constant", 1)] {
            let result = comparison.air[target][0];
            if result.map(f32::to_bits) != [1.0_f32; 4].map(f32::to_bits) {
                let twin = comparison.msl[target][0];
                wrong.push(format!("{base} to {name}: {result:?}, MSL {twin:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
