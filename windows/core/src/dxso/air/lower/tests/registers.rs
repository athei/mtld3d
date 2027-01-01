//! The predicate, the relative constants, the outputs and what a register holds before a write.

use std::panic::{AssertUnwindSafe, catch_unwind};

use mtld3d_types::{MAX_SOFTWARE_VERTEX_SHADER_CONST, MAX_VERTEX_SHADER_CONST};

use super::{
    program::{
        ADD, CMP, DP4, Dst, GREATER, MAD, MOV, MOVA, MUL, NOT, P0, SETP, TEXKILL, VFACE, VPOS, a,
        boolean, int, o, od, ot, r, raster,
    },
    *,
};
use crate::dxso::air::tests::{disassembly::Module, image::CLEAR, scene::VertexShader};

/// The comparisons of `setp` as the bytecode numbers them.
const COMPARISONS: [(u32, [f32; 4]); 6] = [
    (1, [0.0, 0.0, 1.0, 0.0]),
    (2, [0.0, 1.0, 0.0, 0.0]),
    (3, [0.0, 1.0, 1.0, 0.0]),
    (4, [1.0, 0.0, 0.0, 0.0]),
    (5, [1.0, 0.0, 1.0, 1.0]),
    (6, [1.0, 1.0, 0.0, 0.0]),
];

#[test]
fn setp_compares_and_only_not_equal_holds_for_nan() {
    let mut inputs = Inputs::new(1);
    inputs.set(0, [1.0, 2.0, 3.0, f32::NAN]);
    inputs.set(1, [2.0, 2.0, 2.0, 2.0]);
    inputs.set(2, [1.0; 4]);
    inputs.set(3, [0.0; 4]);
    for (number, expected) in COMPARISONS {
        let name = format!("setp {number}");
        let program = Program::pixel(3)
            .op_on_copies(
                4,
                SETP | (number << 16),
                P0.all(),
                &[c(0).read(), c(1).read()],
            )
            .op(MOV, r(0).all(), &[c(3).read()])
            .op_if(P0.read(), MOV, r(0).all(), &[c(2).read()])
            .op(MOV, oc(0).all(), &[r(0).read()]);
        let targets = agree(&name, &program.parse(), VariantKey::default(), &inputs);
        assert_close(&name, targets[0][0], expected);
    }
}

#[test]
fn a_predicate_selects_lanes_through_its_swizzle() {
    let mut inputs = Inputs::new(1);
    inputs.set(0, [1.0, 1.0, 3.0, 2.0]);
    inputs.set(1, [2.0; 4]);
    inputs.set(2, [10.0, 20.0, 30.0, 40.0]);
    inputs.set(3, [-1.0, -2.0, -3.0, -4.0]);
    let start = Program::pixel(3)
        .op_on_copies(4, SETP | (4 << 16), P0.all(), &[c(0).read(), c(1).read()])
        .op(MOV, r(0).all(), &[c(3).read()])
        .op(MOV, r(1).all(), &[c(3).read()]);
    for (name, swizzle, expected, refusal) in [
        (
            "reversed",
            [3, 2, 1, 0],
            [-1.0, -2.0, 30.0, 40.0],
            Some("must use one of the following swizzles"),
        ),
        ("the second", [1; 4], [10.0, 20.0, 30.0, 40.0], None),
        ("the third", [2; 4], [-1.0, -2.0, -3.0, -4.0], None),
    ] {
        let program = start
            .clone()
            .op_if(P0.swizzle(swizzle), MOV, r(0).all(), &[c(2).read()])
            .op_if(
                P0.lane(2).modifier(13),
                MOV,
                r(1).write(0b0110),
                &[c(2).read()],
            )
            .op(MOV, oc(0).all(), &[r(0).read()])
            .op(MOV, oc(1).all(), &[r(1).read()]);
        refused(refusal, || {
            let targets = agree(name, &program.parse(), two_colors(), &inputs);
            assert_close(name, targets[0][0], expected);
            assert_close("not", targets[1][0], [-1.0, 20.0, 30.0, -4.0]);
        });
    }
}

/// A `setp` under a predicate and one on some lanes keep the other lanes.
#[test]
fn setp_keeps_the_lanes_it_does_not_write() {
    let mut inputs = Inputs::new(1);
    inputs.set(0, [1.0, 2.0, 3.0, 1.0]);
    inputs.set(1, [2.0; 4]);
    inputs.set(2, [0.0; 4]);
    let less = SETP | (4 << 16);
    let start = Program::pixel(3).op_on_copies(4, less, P0.all(), &[c(0).read(), c(1).read()]);
    let predicated = start.clone().op_if(
        P0.read(),
        less,
        P0.write(0b1000),
        &[r(5).read(), r(4).read()],
    );
    for (program, last, refusal) in [
        (start, 2.0, None),
        (
            predicated,
            0.0,
            Some("setp instruction cannot be predicated"),
        ),
    ] {
        let program = program
            .op(less, P0.write(0b0010), &[r(4).lane(0), r(5).read()])
            .op(MOV, r(0).all(), &[c(2).read()])
            .op_if(P0.read(), MOV, r(0).all(), &[c(1).read()])
            .op(MOV, oc(0).all(), &[r(0).read()]);
        refused(refusal, || {
            let targets = agree("setp", &program.parse(), VariantKey::default(), &inputs);
            assert_close("setp", targets[0][0], [2.0, 2.0, 0.0, last]);
        });
    }
}

#[test]
fn relative_constants_read_the_definitions_of_the_shader() {
    let start = vertex_with_position()
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .declare(DeclUsage::Texcoord, 1, o(2).all());
    for (name, program) in [
        ("without definitions", start.clone()),
        (
            "with definitions",
            start
                .define(10, [1.0, 2.0, 3.0, 4.0])
                .define(12, [5.0, 6.0, 7.0, 8.0])
                .define(9, [9.0, 10.0, 11.0, 12.0]),
        ),
    ] {
        let rows = [c(10).relative(a(0), 2), c(9).relative(a(0), 1)];
        let copied = |program: Program| {
            let program = program.op(MOV, r(1).all(), &[rows[0]]);
            program.op(MOV, r(2).all(), &[rows[1]])
        };
        for (round, is_copied, refusal) in [
            (MOV, false, Some("Only the mova instruction")),
            (MOVA, false, Some("Different relative addressing")),
            (MOVA, true, None),
        ] {
            let program = program
                .clone()
                .op(round, a(0).write(0b0110), &[v(1).read()])
                .op(MOV, o(1).all(), &[c(11).relative(a(0), 1)]);
            let (program, [first, last]) = if is_copied {
                (copied(program), [r(1).read(), r(2).read()])
            } else {
                (program, rows)
            };
            let program = program.op(MAD, o(2).all(), &[first, v(2).read(), last.negated()]);
            for seed in 1..4 {
                refused(refusal, || {
                    agree_vertex(name, &program.parse(), PLAIN, &Inputs::new(seed));
                });
            }
        }
    }
}

/// An index outside the file finds zero, also where the shader defines the first or last row.
#[test]
fn a_relative_index_outside_the_file_finds_zero() {
    let program = |last| {
        vertex_with_position()
            .define(last, [0.25, 0.5, 0.75, 1.0])
            .declare(DeclUsage::Texcoord, 0, o(1).all())
            .declare(DeclUsage::Texcoord, 1, o(2).all())
            .op(MUL, r(0).all(), &[v(1).read(), c(0).lane(0)])
            .op(MOVA, a(0).all(), &[r(0).read()])
            .op(MOV, o(1).all(), &[c(20).relative(a(0), 0)])
            .op(MOV, o(2).all(), &[c(20).relative(a(0), 3)])
    };
    for scale in [500.0, 1e6, -1e6] {
        let mut inputs = Inputs::new(3);
        inputs.set(0, [scale; 4]);
        for last in [30, 255] {
            let name = format!("times {scale}, c{last} defined");
            agree_vertex(&name, &program(last).parse(), PLAIN, &inputs);
        }
    }
}

/// The ends of the file and of the numbers an address register holds, one by one.
#[test]
fn every_relative_index_finds_its_row_or_zero() {
    const SMALLEST: f32 = -2_147_483_648.0;
    const LARGEST: f32 = 2_147_483_520.0;
    let mut inputs = numbered_rows();
    for (index, row, defined) in [
        (SMALLEST, 0.0, 0.0),
        (-1000.0, 0.0, 0.0),
        (-201.0, 0.0, 0.0),
        (-200.0, 0.0, 7.0),
        (-199.0, 1.0, 1.0),
        (54.0, 254.0, 254.0),
        (55.0, 255.0, 8.0),
        (56.0, 0.0, 0.0),
        (900.0, 0.0, 0.0),
        // The sum of 2147483720 is past the largest number with a sign.
        (LARGEST, 0.0, 0.0),
    ] {
        // `c20` names the index, and one program has no definition at all.
        inputs.set(20, [index; 4]);
        let start = vertex_with_position().declare(DeclUsage::Texcoord, 0, o(1).all());
        let ends = start.clone().define(0, [7.0; 4]).define(255, [8.0; 4]);
        for (kind, start, expected) in [("plain", start, row), ("defined", ends, defined)] {
            let program = start.op(MOVA, a(0).all(), &[c(20).lane(0)]).op(
                MOV,
                o(1).all(),
                &[c(200).relative(a(0), 0)],
            );
            let name = format!("{kind} c[200 + {index}]");
            let [first, ..] = returned(&name, &program, &inputs);
            assert!(is_close(first, expected), "{name}: {first}, not {expected}");
        }
    }
}

/// A hardware device takes a base outside its file, and the sum is the register.
#[test]
fn a_base_outside_the_file_finds_the_row_of_the_sum() {
    let mut inputs = numbered_rows();
    for (base, index, expected) in [
        (1648, -1640.0, 8.0),
        (1648, -1393.0, 255.0),
        (1648, -1392.0, 0.0),
        (1648, -1649.0, 0.0),
        (1648, 0.0, 0.0),
        (1648, 400.0, 0.0),
        (256, -1.0, 255.0),
        (256, 0.0, 0.0),
    ] {
        inputs.set(20, [index; 4]);
        let start = vertex_with_position()
            .declare(DeclUsage::Texcoord, 0, o(1).all())
            .op(MOVA, a(0).all(), &[c(20).lane(0)]);
        let program = start.op(MOV, o(1).all(), &[c(base).relative(a(0), 0)]);
        let name = format!("c[{base} + {index}]");
        let [first, ..] = returned(&name, &program, &inputs);
        assert!(is_close(first, expected), "{name}: {first}, not {expected}");
    }
    // The rows of a matrix go on from the sum, from the last row out of the file.
    for (row, lane) in (252..256).zip(0..4) {
        let mut unit = [0.0; 4];
        unit[lane] = 2.0;
        inputs.set(row, unit);
    }
    inputs.set_attribute(1, [1.0, 2.0, 3.0, 4.0]);
    for (index, expected) in [
        (-1396.0, [2.0, 4.0, 6.0, 8.0]),
        (-1394.0, [6.0, 8.0, 0.0, 0.0]),
    ] {
        inputs.set(20, [index; 4]);
        let operands = [v(1).read(), c(1648).relative(a(0), 0)];
        let program = vertex_with_position()
            .declare(DeclUsage::Texcoord, 0, o(1).all())
            .op(MOVA, a(0).all(), &[c(20).lane(0)])
            .op(program::M4X4, o(1).all(), &operands);
        let name = format!("a matrix at c[1648 + {index}]");
        assert_close(&name, returned(&name, &program, &inputs), expected);
    }
}

/// A draw binds the rows up to the last that is not zero, and at least one.
///
/// The devices on Windows have no such number.
#[cfg(target_os = "macos")]
#[test]
fn a_relative_index_past_the_rows_bound_finds_zero() {
    let mut inputs = numbered_rows();
    inputs.set(0, [3.0, 0.5, 0.25, 1.0]);
    for (rows, index, expected) in [
        (1, 0_u16, 3.0),
        (1, 1, 0.0),
        (94, 93, 93.0),
        (94, 94, 0.0),
        (94, 255, 0.0),
    ] {
        inputs.rows = rows;
        // The index is an attribute, so the shader names no row of its own.
        inputs.set_attribute(1, [f32::from(index), 0.0, 0.0, 0.0]);
        let program = vertex_with_position()
            .declare(DeclUsage::Texcoord, 0, o(1).all())
            .op(MOVA, a(0).all(), &[v(1).lane(0)])
            .op(MOV, o(1).all(), &[c(0).relative(a(0), 0)]);
        let name = format!("row {index} of {rows}");
        let [first, ..] = returned(&name, &program, &inputs);
        assert!(is_close(first, expected), "{name}: {first}, not {expected}");
    }
}

/// Rows whose first lane is their own number.
fn numbered_rows() -> Inputs {
    let mut inputs = Inputs::new(1);
    for (row, number) in (0..1024_u16).map(|row| (usize::from(row), f32::from(row))) {
        inputs.set(row, [number, 0.5, 0.25, 1.0]);
    }
    inputs
}

/// `mov` of the row 400 past `c100`, which only the larger file has.
fn far_read(start: Program) -> Program {
    start
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .define(20, [400.0, 0.0, 0.0, 0.0])
        .op(MOVA, a(0).all(), &[c(20).lane(0)])
        .op(MOV, o(1).all(), &[c(100).relative(a(0), 0)])
}

/// Only a software device takes a shader that names a register past `c255`.
///
/// Its file has more rows, and the draw says how many of them hold anything.
#[test]
fn a_relative_index_reaches_the_rows_of_a_larger_file() {
    const LARGER: u32 = 2048;
    let mut inputs = numbered_rows();
    let named = |index: u32| vertex_with_position().op(MOV, r(0).all(), &[c(index).read()]);
    let defined = |index: u32| vertex_with_position().define(index, [1.0; 4]);
    let matrix = |index: u32| {
        let operands = [v(1).read(), c(index).read()];
        vertex_with_position().op(program::M4X4, r(0).all(), &operands)
    };
    for (name, start, rows, row) in [
        ("c255", named(255), MAX_VERTEX_SHADER_CONST, 0.0),
        ("c256", named(256), LARGER, 500.0),
        ("def c255", defined(255), MAX_VERTEX_SHADER_CONST, 0.0),
        ("def c256", defined(256), LARGER, 500.0),
        (
            "a matrix up to c255",
            matrix(252),
            MAX_VERTEX_SHADER_CONST,
            0.0,
        ),
        ("a matrix up to c256", matrix(253), LARGER, 500.0),
    ] {
        inputs.rows = rows;
        let [first, ..] = returned(name, &far_read(start), &inputs);
        assert!(is_close(first, row), "{name}: row {first}, not {row}");
    }
}

/// Go on behind a part of a test that fails, and add its name to `failed`.
fn attempt(failed: &mut Vec<String>, name: &str, part: impl FnOnce()) {
    if catch_unwind(AssertUnwindSafe(part)).is_err() {
        failed.push(name.to_owned());
    }
}

/// From `c2048` on the bytecode names constants by three more register types.
#[test]
fn every_row_of_the_software_file_has_a_register() {
    const ROWS: [u16; 7] = [2047, 2048, 4095, 4096, 6143, 6144, 8191];
    let mut inputs = numbered_rows();
    inputs.rows = MAX_SOFTWARE_VERTEX_SHADER_CONST;
    for row in ROWS {
        inputs.set(row.into(), [f32::from(row), 0.5, 0.25, 1.0]);
    }
    inputs.set(0, [400.0; 4]);
    let start = vertex_with_position().declare(DeclUsage::Texcoord, 0, o(1).all());
    let mut failed = Vec::new();
    // With the index of 400 the sum has another type than the named constant.
    let named = ROWS.map(|row| (row.into(), false, f32::from(row)));
    let indexed = [(2048 - 400, true, 2048.0), (6144 - 400, true, 6144.0)];
    let defined = start.clone().define(4096, [-7.0, 0.5, 0.25, 1.0]);
    let definition = [(4096, false, -7.0), (4096 - 400, true, -7.0)];
    let reads = named.into_iter().chain(indexed).map(|read| (&start, read));
    for (program, (index, is_indexed, expected)) in
        reads.chain(definition.into_iter().map(|read| (&defined, read)))
    {
        let source = if is_indexed {
            c(index).relative(a(0), 0)
        } else {
            c(index).read()
        };
        let program =
            program
                .clone()
                .op(MOVA, a(0).all(), &[c(0).lane(0)])
                .op(MOV, o(1).all(), &[source]);
        let name = format!("c{index}, indexed: {is_indexed}");
        attempt(&mut failed, &name, || {
            let result = returned(&name, &program, &inputs);
            assert_close(&name, result, [expected, 0.5, 0.25, 1.0]);
        });
    }

    // The four rows of a matrix lie in two types.
    for (row, lane) in (2046..2050).zip(0..4) {
        let mut unit = [0.0; 4];
        unit[lane] = 2.0;
        inputs.set(row, unit);
    }
    inputs.set_attribute(1, [1.0, 2.0, 3.0, 4.0]);
    let operands = [v(1).read(), c(2046).read()];
    let program = start.op(program::M4X4, o(1).all(), &operands);
    attempt(&mut failed, "a matrix", || {
        let result = returned("a matrix", &program, &inputs);
        assert_close("a matrix", result, [2.0, 4.0, 6.0, 8.0]);
    });
    assert!(failed.is_empty(), "{failed:#?}");
}

#[test]
fn mova_writes_only_the_lanes_its_predicate_selects() {
    let mut inputs = numbered_rows();
    inputs.set(0, [1.0, 3.0, 1.0, 3.0]);
    inputs.set(1, [2.0; 4]);
    inputs.set(2, [40.0; 4]);
    inputs.set(3, [70.0; 4]);
    let program = vertex_with_position()
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .op_on_copies(4, SETP | (4 << 16), P0.all(), &[c(0).read(), c(1).read()])
        .op(MOVA, a(0).all(), &[c(2).read()])
        .op_if(P0.read(), MOVA, a(0).all(), &[c(3).read()]);
    let direct = program
        .clone()
        .op(MOV, o(1).write(0b0001), &[c(100).relative(a(0), 0)])
        .op(MOV, o(1).write(0b0010), &[a(0).read()])
        .op(MOV, o(1).write(0b1100), &[a(0).read()]);
    refused("Invalid reg type", || {
        let result = returned("mova", &direct, &inputs);
        assert_close("mova", result, [170.0, 40.0, 70.0, 40.0]);
    });
    // Row n starts with n, and D3D9 reads the register as an index alone.
    let rows = (0..4).fold(program, |program, lane| {
        let row = c(100).relative(a(0), lane).swizzled([0; 4]);
        program.op(MOV, o(1).write(1 << lane), &[row])
    });
    let result = returned("mova by rows", &rows, &inputs);
    assert_close("mova by rows", result, [170.0, 140.0, 170.0, 140.0]);
}

/// A constant the shader defines needs no buffer, and a draw may bind none.
#[test]
fn a_defined_integer_or_boolean_binds_no_buffer() {
    let start = Program::pixel(3)
        .define(4, [1.0; 4])
        .define_int(4, [9, -9, 1, 2])
        .define_bool(4, true);
    let arguments = |source: Src| {
        let program = start.clone().op(MOV, oc(0).all(), &[source]).parse();
        let mut emitter = Emitter::new();
        let module = emitter.pixel(&program, VariantKey::default());
        let module = Module::new(module.expect("AIR").bytes());
        module.signature("air.fragment").len()
    };
    let without = arguments(c(4).read());
    assert_eq!(arguments(int(4).read()), without, "a defined integer");
    assert_eq!(arguments(boolean(4).read()), without, "a defined boolean");
    assert_eq!(arguments(int(5).read()), without + 1, "an integer");
    assert_eq!(arguments(boolean(5).read()), without + 1, "a boolean");
}

#[test]
fn matrix_rows_follow_a_relative_register() {
    let program = vertex_with_position()
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .define(14, [2.0, 3.0, 4.0, 5.0])
        .op(MOVA, a(0).all(), &[v(1).read()])
        .op(
            program::M4X4,
            o(1).all(),
            &[v(2).read(), c(12).relative(a(0), 3)],
        );
    agree_vertex("matrix", &program.parse(), PLAIN, &Inputs::new(5));
}

#[test]
fn a_register_nothing_wrote_reads_zero() {
    let inputs = Inputs::new(1);
    let program = Program::pixel(3)
        .op(MOV, r(0).write(0b0010), &[c(0).read()])
        .op(ADD, r(1).write(0b1000), &[r(3).read(), c(0).lane(1)])
        .op(MOV, oc(0).all(), &[r(0).read()])
        .op(MOV, oc(1).write(0b0111), &[r(1).lane(3)]);
    let mut set = inputs;
    set.set(0, [3.0, 5.0, 7.0, 9.0]);
    let targets = agree("unwritten", &program.parse(), two_colors(), &set);
    assert_close("temporary", targets[0][0], [0.0, 5.0, 0.0, 0.0]);
    assert_close("colour", targets[1][0], [5.0, 5.0, 5.0, 0.0]);

    let program = Program::pixel(3).op_if(P0.read(), MOV, oc(0).all(), &[c(0).read()]);
    let targets = agree("p0", &program.parse(), VariantKey::default(), &set);
    assert_close("p0", targets[0][0], [0.0; 4]);
}

/// The MSL emitter has no such shader: its two definitions do not compile.
#[test]
fn the_last_definition_of_a_constant_counts() {
    let start = vertex_with_position()
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .declare(DeclUsage::Texcoord, 1, o(2).all());
    let finish = |program: Program| {
        program
            .op(MOVA, a(0).all(), &[v(1).read()])
            .op(MOV, o(1).all(), &[c(12).read()])
            .op(MOV, o(2).all(), &[c(12).relative(a(0), 0)])
            .parse()
    };
    let once = finish(start.clone().define(12, [5.0, 6.0, 7.0, 8.0]));
    let twice = finish(start.define(12, [1.0; 4]).define(12, [5.0, 6.0, 7.0, 8.0]));
    let inputs = Inputs::new(2);
    let result = agree_vertex("defined once", &once, PLAIN, &inputs);
    let shader = VertexShader::Program(&twice, PLAIN);
    let pixels = scene::draw_vertex(&mut Emitter::new(), &shader, &inputs);
    let pixels = pixels.expect("AIR");
    reference::assert_vertices("defined twice", &twice, PLAIN, &inputs, &pixels);
    assert!(pixels == result, "the first definition shows");
}

/// The boolean constants as operands; only their truth reaches the shader.
#[test]
fn boolean_constants_read_their_bit() {
    let mut inputs = Inputs::new(1);
    inputs.bools = 0b0100_1000;
    let program = Program::pixel(3)
        .define_bool(4, true)
        .op(MOV, oc(0).write(0b0001), &[boolean(3).read()])
        .op(MOV, oc(0).write(0b0010), &[boolean(4).read()])
        .op(MOV, oc(0).write(0b0100), &[boolean(5).read()])
        .op(MOV, oc(0).write(0b1000), &[boolean(6).read()]);
    refused("Invalid reg type", || {
        let mut emitter = Emitter::new();
        let variant = VariantKey::default();
        let comparison = scene::compare_pixel(&mut emitter, &program.parse(), variant, &inputs);
        let comparison = comparison.expect("AIR");
        assert_close("bN", comparison.air[0][0], [1.0, 1.0, 0.0, 1.0]);
    });
}

#[test]
fn texkill_ends_a_pixel_with_a_negative_lane() {
    for mask in [0b0001, 0b0110, 0b0111, 0b1111, 0b1010] {
        let program = pixel_with_inputs()
            .op(MOV, r(0).all(), &[v(0).read()])
            .op(TEXKILL, r(0).write(mask), &[])
            .op(ADD, oc(0).all(), &[r(0).read(), v(1).read()])
            .parse();
        let mut is_mixed = false;
        for seed in 1..6 {
            let inputs = Inputs::new(seed);
            let variant = VariantKey::default();
            let comparison = scene::compare_pixel(&mut Emitter::new(), &program, variant, &inputs);
            let comparison = comparison.expect("AIR");
            let result = comparison.agreement();
            assert_eq!(result.different, 0, "mask {mask}: {:?}", result.examples);
            let name = format!("texkill of mask {mask}");
            reference::assert_pixels(&name, &program, variant, &inputs, &comparison.air);
            is_mixed |= (1..256).contains(&result.drawn);
        }
        assert!(is_mixed, "mask {mask}: all or no pixels end in every draw");
    }
}

/// A predicate takes each lane it does not hold for out of the test.
///
/// The MSL twin ignores the predicate, so the attributes say which pixels end.
#[test]
fn a_predicate_applies_to_the_lanes_of_texkill() {
    let start = pixel_with_inputs();
    let mut inputs = Inputs::new(323);
    inputs.set(0, [0.0; 4]);
    let draw = |program: Program| {
        let program = program.parse();
        let mut emitter = Emitter::new();
        let comparison = scene::compare_pixel(&mut emitter, &program, two_colors(), &inputs);
        comparison.expect("AIR").air
    };
    let shown = |program: Program| {
        program
            .op(MOV, oc(0).all(), &[v(0).read()])
            .op(MOV, oc(1).all(), &[v(1).read()])
    };
    let attributes = draw(shown(start.clone()));
    let tested = start.op(SETP | GREATER, P0.all(), &[v(1).read(), c(0).read()]);
    for (mask, swizzle, is_inverted) in [
        (0b0001, [0, 1, 2, 3], false),
        (0b0001, [2, 2, 2, 2], true),
        (0b1010, [3, 2, 1, 0], false),
        (0b0111, [1, 2, 0, 3], true),
        (0b1111, [0, 0, 1, 1], false),
        (0b1111, [0, 1, 2, 3], true),
    ] {
        let predicate = P0.swizzle(swizzle);
        let predicate = if is_inverted {
            predicate.modifier(NOT)
        } else {
            predicate
        };
        let killing = tested
            .clone()
            .op_if(predicate, TEXKILL, v(0).write(mask), &[]);
        let pixels = draw(shown(killing));
        let mut ended = 0;
        for (at, pixel) in pixels[0].iter().enumerate() {
            let [value, gate] = [attributes[0][at], attributes[1][at]];
            let ends = (0..4).filter(|lane| mask & 1 << lane != 0).any(|lane| {
                let holds = gate[swizzle[lane] as usize] > 0.0;
                holds != is_inverted && value[lane] < 0.0
            });
            let is_drawn = pixel[0].to_bits() != CLEAR.to_bits();
            assert_eq!(is_drawn, !ends, "mask {mask:b}, {swizzle:?}, pixel {at}");
            ended += usize::from(ends);
        }
        assert!(
            (1..256).contains(&ended),
            "mask {mask:b}: {ended} pixels end"
        );
    }
}

#[test]
fn texkill_keeps_a_pixel_at_zero() {
    let program = Program::pixel(3)
        .op(MOV, r(0).all(), &[c(0).read()])
        .op(TEXKILL, r(0).all(), &[])
        .op(MOV, oc(0).all(), &[c(1).read()]);
    let mut inputs = Inputs::new(1);
    inputs.set(0, [0.0, -0.0, 1.0, 0.0]);
    agree("zero", &program.parse(), VariantKey::default(), &inputs);
}

#[test]
fn the_position_and_the_face_of_a_pixel() {
    let inputs = Inputs::new(1);
    let start = Program::pixel(3).declare_raster(VPOS).declare_raster(VFACE);
    let direct =
        start
            .clone()
            .op(MOV, oc(0).all(), &[VPOS.read()])
            .op(MOV, oc(1).all(), &[VFACE.read()]);
    // D3D9 has two lanes of the position, and the face as a condition alone.
    let by_condition = start
        .define(0, [1.0; 4])
        .define(1, [-1.0; 4])
        .op(MOV, r(0).all(), &[c(0).read()])
        .op(MOV, r(1).all(), &[c(1).read()])
        .op(MOV, oc(0).all(), &[VPOS.swizzle([0, 1, 1, 1])])
        .op(CMP, r(2).all(), &[VFACE.read(), r(0).read(), r(1).read()])
        .op(MOV, oc(1).all(), &[r(2).read()]);
    for (program, refusal) in [
        (direct, Some("vPos does not have .z or .w")),
        (by_condition, None),
    ] {
        refused(refusal, || {
            let targets = agree("vPos", &program.parse(), two_colors(), &inputs);
            let [x, y, ..] = targets[0][16 * 3 + 5];
            assert!(is_close(x, 5.0) && is_close(y, 3.0), "vPos {x}, {y}");
            for face in [1.0, -1.0] {
                let mut pixels = targets[1].iter();
                assert!(pixels.any(|pixel| is_close(pixel[0], face)), "no {face}");
            }
        });
    }

    let program = Program::pixel(3).op(MOV, oc(0).all(), &[int(1).read()]);
    let mut inputs = inputs;
    inputs.ints[1] = [1, 2, 3, 4];
    refused("Invalid reg type", || {
        agree("i1", &program.parse(), VariantKey::default(), &inputs);
    });
}

/// A write to some lanes of an output keeps what D3D9 presets in the others.
#[test]
fn outputs_of_model_2_in_every_register() {
    let start = Program::vertex(2)
        .declare(DeclUsage::Position, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 0, v(1).all())
        .op(MOV, raster(0).all(), &[v(0).read()]);
    let source = [v(1).swizzle([2, 0, 3, 1])];
    let registers: [(&str, Dst); 12] = [
        ("nothing", r(0).all()),
        ("fog", raster(1).all()),
        ("fog x", raster(1).write(1)),
        ("point size", raster(2).write(1)),
        ("unknown raster output", raster(3).all()),
        ("oD0", od(0).all()),
        ("oD0.yw", od(0).write(0b1010)),
        ("oD1", od(1).all()),
        ("oD1.xyz", od(1).write(0b0111)),
        ("oT0", ot(0).all()),
        ("oT7.xz", ot(7).write(0b0101)),
        ("oT3 saturated", ot(3).all().saturate()),
    ];
    for (name, dst) in registers {
        let program = start.clone().op(MOV, dst, &source);
        // Model 3 alone limits a result of a vertex shader.
        let refusal = (name == "oT3 saturated").then_some("Reserved bit(s)");
        for seed in 1..3 {
            refused(refusal, || {
                agree_vertex(name, &program.parse(), PLAIN, &Inputs::new(seed));
            });
        }
    }
}

#[test]
fn clip_planes_see_the_position_before_its_fixup() {
    let program = Program::vertex(2)
        .declare(DeclUsage::Position, 0, v(0).all())
        .op(DP4, r(0).write(0b0001), &[v(0).read(), c(0).read()])
        .op(MOV, raster(0).all(), &[v(0).read()])
        .parse();
    let inputs = Inputs::new(7);
    let mut drawn = Vec::new();
    for count in 0..=6 {
        let key = (u16::MAX, count, VsSamplerKinds::default());
        let comparison = scene::compare_vertex(&mut Emitter::new(), &program, key, &inputs);
        let comparison = comparison.expect("AIR");
        let result = comparison.agreement();
        assert_eq!(result.different, 0, "{count} planes: {:?}", result.examples);
        let name = format!("{count} planes");
        reference::assert_vertices(&name, &program, key, &inputs, &comparison.air);
        drawn.push(result.drawn);
    }
    assert!(drawn[1] < drawn[0], "a plane clips nothing: {drawn:?}");
    assert!(drawn.is_sorted_by(|a, b| a >= b), "{drawn:?}");
}

#[test]
fn an_attribute_the_draw_does_not_provide_reads_zero() {
    let program = vertex_with_position()
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .declare(DeclUsage::Texcoord, 1, o(2).all())
        .op(MOV, o(1).all(), &[v(1).read()])
        .op_on_copies(4, ADD, o(2).all(), &[v(2).read(), v(3).read()]);
    for provided in [0b1111, 0b0001, 0b0011, 0b1101] {
        let key = (provided, 0, VsSamplerKinds::default());
        let name = format!("attributes {provided:b}");
        agree_vertex(&name, &program.parse(), key, &Inputs::new(2));
    }
}

/// An input register no declaration names reads zero in every lane, whatever the draw provides.
///
/// The mask of a draw has no bit for it, and one from a damaged file changes nothing.
#[test]
fn an_undeclared_input_reads_zero() {
    let row = [0.25, -0.5, 0.75, 2.0];
    let mut inputs = Inputs::new(2);
    inputs.set(0, row);
    let mut emitter = Emitter::new();
    for major in 1..=3 {
        let start = Program::vertex(major).declare(DeclUsage::Position, 0, v(0).all());
        let (start, position, coordinate) = if major == 3 {
            let start = start.declare(DeclUsage::Position, 0, o(0).all()).declare(
                DeclUsage::Texcoord,
                0,
                o(1).all(),
            );
            (start, o(0), o(1))
        } else {
            (start, raster(0), ot(0))
        };
        for index in [1, 15] {
            let program = start
                .clone()
                .op(MOV, position.all(), &[v(0).read()])
                .op(ADD, coordinate.all(), &[c(0).read(), v(index).read()])
                .parse();
            let kinds = VsSamplerKinds::default();
            let name = format!("vs_{major}, v{index}");
            let mut bytes = |mask| {
                let metallib = emitter.vertex(&program, mask, 0, kinds);
                metallib.expect("AIR").bytes().to_vec()
            };
            assert_eq!(bytes(1), bytes(u16::MAX), "{name}");
            refused("components", || {
                let targets = agree_vertex(&name, &program, (1, 0, kinds), &inputs);
                assert_close(&name, first_coordinate(&targets), row);
            });
        }
    }
}
