//! Conditions, loops and calls: the values behind them, and that a draw takes every path.
//!
//! The pixel shaders of [`run`] return `r0` and `v0`. The tests compute what
//! D3D9 gives for every pixel from its `v0`.

use super::{
    program::{
        ADD, AL, BIASED, BREAK, BREAKC, BREAKP, CALL, CALLNZ, DSX, ELSE, ENDIF, ENDLOOP, ENDREP,
        EQUAL, GREATER, GREATER_EQUAL, IF, IFC, LABEL, LESS, LESS_EQUAL, LOOP, MAD, MOV, MOVA, NOT,
        NOT_EQUAL, ODEPTH, P0, REP, RET, Reg, SETP, TEXKILL, TEXLD, TEXLDD, TEXLDL, a, boolean,
        int, label, o, ot, r, raster, s,
    },
    *,
};
use crate::dxso::{
    TextureType, VariantFlags,
    air::{
        Intrinsic, Ty,
        ssa::Op,
        tests::{disassembly::Module, metal::CLEAR},
    },
};

/// The constants of the tests: `c0` zero, `c1` one, `c2` whole numbers and `c3` smaller ones.
///
/// With this seed some pixels have each combination of signs in `v0.xyz`.
fn inputs() -> Inputs {
    let mut inputs = Inputs::new(323);
    inputs.set(0, [0.0; 4]);
    inputs.set(1, [1.0; 4]);
    inputs.set(2, [10.0, 20.0, 30.0, 40.0]);
    inputs.set(3, [0.5, 0.25, -0.5, -0.25]);
    for (row, number) in (0..16_u8).map(|row| (usize::from(row), f32::from(row))) {
        inputs.set(16 + row, [number, 2.0 * number, -number, 1.0]);
    }
    inputs
}

/// Pixels that differ in `v0`, with zero in `r0` and `r1`.
fn start() -> Program {
    pixel_with_inputs()
}

/// The program with `r0` and `v0` as its colours.
fn shown(program: &Program) -> DxsoProgram {
    program
        .clone()
        .op(MOV, oc(0).all(), &[r(0).read()])
        .op(MOV, oc(1).all(), &[v(0).read()])
        .parse()
}

/// Draw a shader and its twin, and hold the first against D3D9.
fn draw(name: &str, program: &Program, inputs: &Inputs) -> scene::Comparison {
    let comparison = draw_open(name, program, inputs);
    reference::assert_pixels(name, &shown(program), two_colors(), inputs, &comparison.air);
    comparison
}

/// As [`draw`], for a shader D3D9 refuses or leaves open.
fn draw_open(name: &str, program: &Program, inputs: &Inputs) -> scene::Comparison {
    let program = shown(program);
    let result = scene::compare_pixel(&mut Emitter::new(), &program, two_colors(), inputs);
    result.unwrap_or_else(|error| panic!("{name}: {error:?}"))
}

/// Compare every pixel with what `expected` gives for its `v0`.
///
/// `expected` also names the path the pixel takes. The result has the bit of
/// every path some pixel took.
fn check(name: &str, pixels: &Pixels, expected: impl Fn([f32; 4]) -> (u32, [f32; 4])) -> u32 {
    let mut paths = 0;
    for (&result, &input) in pixels[0].iter().zip(&pixels[1]) {
        if input[0].to_bits() == CLEAR.to_bits() {
            continue;
        }
        let (path, value) = expected(input);
        assert_close(&format!("{name}, v0 = {input:?}"), result, value);
        paths |= 1 << path;
    }
    paths
}

/// Draw a shader and its twin and check both against D3D9; fail unless the draw takes `paths`.
fn run(
    name: &str,
    program: &Program,
    inputs: &Inputs,
    paths: u32,
    expected: impl Fn([f32; 4]) -> (u32, [f32; 4]),
) {
    let comparison = draw(name, program, inputs);
    assert_agreement(&comparison, name);
    let taken = check(name, &comparison.air, expected);
    assert_eq!(taken, paths, "{name}: the paths of the pixels");
}

/// `if` with a condition and `r0` as `c2` or `c3`.
fn choice(program: Program, opcode: u32, sources: &[Src]) -> Program {
    program
        .bare(opcode, sources)
        .op(MOV, r(0).all(), &[c(2).read()])
        .bare(ELSE, &[])
        .op(MOV, r(0).all(), &[c(3).read()])
        .bare(ENDIF, &[])
}

const TAKEN: [f32; 4] = [10.0, 20.0, 30.0, 40.0];
const SKIPPED: [f32; 4] = [0.5, 0.25, -0.5, -0.25];

/// The path and the value of [`choice`].
const fn chosen(holds: bool) -> (u32, [f32; 4]) {
    if holds { (1, TAKEN) } else { (0, SKIPPED) }
}

#[test]
fn boolean_constants_choose_a_side() {
    let mut inputs = inputs();
    inputs.bools = 0b1010;
    for (index, modifier, holds) in [
        (1, 0, true),
        (2, 0, false),
        (3, NOT, false),
        (0, NOT, true),
        (15, 0, false),
    ] {
        let condition = boolean(index).read().modifier(modifier);
        let program = choice(start(), IF, &[condition]);
        let name = format!("if b{index}, modifier {modifier}");
        run(&name, &program, &inputs, 1 << u32::from(holds), |_| {
            chosen(holds)
        });
    }
}

#[test]
fn a_comparison_chooses_a_side_per_pixel() {
    type Holds = fn(f32, f32) -> bool;
    let comparisons: [(u32, Holds); 4] = [
        (GREATER, |a, b| a > b),
        (GREATER_EQUAL, |a, b| a >= b),
        (LESS, |a, b| a < b),
        (LESS_EQUAL, |a, b| a <= b),
    ];
    for (compare, holds) in comparisons {
        let program = choice(start(), IFC | compare, &[v(0).lane(1), v(0).lane(2)]);
        run("ifc", &program, &inputs(), 0b11, |input| {
            chosen(holds(input[1], input[2]))
        });
    }
}

/// Equal operands, and a NaN, for which only `ne` holds.
#[test]
fn a_comparison_of_constants_chooses_one_side() {
    let mut inputs = inputs();
    inputs.set(4, [1.0, 2.0, f32::NAN, 1.0]);
    for (compare, on_equal, on_nan) in [
        (GREATER, false, false),
        (EQUAL, true, false),
        (GREATER_EQUAL, true, false),
        (LESS, false, false),
        (NOT_EQUAL, false, true),
        (LESS_EQUAL, true, false),
    ] {
        for (lane, holds) in [(3, on_equal), (2, on_nan)] {
            let program = choice(start(), IFC | compare, &[c(4).lane(0), c(4).lane(lane)]);
            let name = format!("ifc {} against lane {lane}", compare >> 16);
            // D3D9 does not say how a comparison with NaN ends.
            let draw = if lane == 2 { draw_open } else { draw };
            let comparison = draw(&name, &program, &inputs);
            assert_agreement(&comparison, &name);
            let taken = check(&name, &comparison.air, |_| chosen(holds));
            assert_eq!(taken, 1 << u32::from(holds), "{name}");
        }
    }
}

#[test]
fn a_predicate_chooses_a_side() {
    for (lane, modifier) in [(0, 0), (3, 0), (2, NOT)] {
        let program = start().op(SETP | GREATER, P0.all(), &[v(0).read(), c(0).read()]);
        let program = choice(program, IF, &[P0.lane(lane).modifier(modifier)]);
        let at = usize::try_from(lane).expect("a lane");
        run("if p0", &program, &inputs(), 0b11, |input| {
            chosen((input[at] > 0.0) == (modifier == 0))
        });
    }
}

/// Phis of a shader, which counts what the merges cost.
fn phis(program: &Program) -> usize {
    let mut emitter = Emitter::new();
    let result = emitter.pixel(&program.parse(), VariantKey::default());
    assert!(result.is_ok());
    let insts = emitter.builder.insts().iter();
    insts.filter(|inst| inst.op == Op::Phi).count()
}

#[test]
fn a_side_without_a_write_keeps_the_value() {
    let negative = [v(0).lane(0), c(0).lane(0)];
    let program = start()
        .op(MOV, r(0).all(), &[c(2).read()])
        .bare(IFC | LESS, &negative)
        .op(MOV, r(0).write(0b0001), &[c(3).read()])
        .op(MOV, r(0).write(0b0100), &[c(2).lane(3)])
        .bare(ELSE, &[])
        .op(MOV, r(0).write(0b0010), &[c(3).read()])
        .op(MOV, r(0).write(0b0100), &[c(2).lane(3)])
        .bare(ENDIF, &[]);
    run("lanes", &program, &inputs(), 0b11, |[x, ..]| {
        if x < 0.0 {
            (0, [0.5, 20.0, 40.0, 40.0])
        } else {
            (1, [10.0, 0.25, 40.0, 40.0])
        }
    });
    let program = program.op(MOV, oc(0).all(), &[r(0).read()]);
    assert_eq!(phis(&program), 2, "x and y differ, z and w do not");

    let program = start()
        .op(MOV, r(0).all(), &[c(2).read()])
        .bare(IFC | LESS, &negative)
        .op(ADD, r(0).all(), &[r(0).read(), c(1).read()])
        .bare(ENDIF, &[]);
    run("no else", &program, &inputs(), 0b11, |[x, ..]| {
        if x < 0.0 {
            (0, [11.0, 21.0, 31.0, 41.0])
        } else {
            (1, TAKEN)
        }
    });
}

/// `else` starts from the values before the `if`, also behind nested blocks.
#[test]
fn nested_sides_start_from_the_values_before_them() {
    let is_negative = |lane| [v(0).lane(lane), c(0).lane(0)];
    let add =
        |program: Program, lane: u32| program.op(ADD, r(0).all(), &[r(0).read(), c(2).lane(lane)]);
    let program = add(start(), 0).bare(IFC | LESS, &is_negative(0));
    let program = add(program, 1).bare(IFC | LESS, &is_negative(1));
    let program = add(program, 2).bare(ELSE, &[]);
    let program = add(program, 3).bare(ENDIF, &[]).bare(ELSE, &[]);
    let program = program.bare(IFC | LESS, &is_negative(2));
    let program = add(program, 3).bare(ENDIF, &[]).bare(ENDIF, &[]);
    run("nested", &program, &inputs(), 0b1111, |[x, y, z, _]| {
        let (path, value) = match (x < 0.0, y < 0.0, z < 0.0) {
            (true, true, _) => (0, 60.0),
            (true, false, _) => (1, 70.0),
            (false, _, true) => (2, 50.0),
            (false, _, false) => (3, 10.0),
        };
        (path, [value; 4])
    });
}

/// Colour, depth and predicate written on one side only.
#[test]
fn outputs_and_the_predicate_merge_like_registers() {
    let negative = [v(0).lane(0), c(0).lane(0)];
    let program = start()
        .op(MOV, oc(0).all(), &[c(2).read()])
        .op(MOV, ODEPTH.write(1), &[c(3).lane(0)])
        .bare(IFC | LESS, &negative)
        .op(MOV, oc(0).write(0b0011), &[c(3).read()])
        .op(MOV, ODEPTH.write(1), &[c(3).lane(1)])
        .op(SETP | LESS, P0.write(0b0011), &[c(0).read(), c(1).read()])
        .bare(ENDIF, &[])
        .op_if(P0.read(), MOV, oc(1).all(), &[c(1).read()])
        .op(MOV, oc(1).write(0b1000), &[v(0).lane(0)]);
    let pixels = agree("outputs", &program.parse(), two_colors(), &inputs());
    let mut sides = [0; 2];
    let [colors, others] = [&pixels[0], &pixels[1]];
    let depths = pixels.last().expect("the depth");
    for ((&color, &other), &depth) in colors.iter().zip(others).zip(depths) {
        if other[3].to_bits() == CLEAR.to_bits() {
            continue;
        }
        let is_negative = other[3] < 0.0;
        sides[usize::from(is_negative)] += 1;
        let (expected, seen, z) = if is_negative {
            ([0.5, 0.25, 30.0, 40.0], [1.0, 1.0, 0.0], 0.25)
        } else {
            (TAKEN, [0.0; 3], 0.5)
        };
        assert_close("colour", color, expected);
        assert_close("predicate", other, [seen[0], seen[1], seen[2], other[3]]);
        assert_close("depth", [depth[0]; 4], [z; 4]);
    }
    assert!(sides.iter().all(|&count| count > 0), "{sides:?}");
}

#[test]
fn a_known_condition_costs_no_block() {
    let blocks = |program: &Program| {
        let mut emitter = Emitter::new();
        assert!(emitter.pixel(&program.parse(), two_colors()).is_ok());
        emitter.builder.block_count()
    };
    let start = start()
        .define(4, [1.0, 2.0, 0.0, 0.0])
        .define_bool(4, true)
        .define_bool(5, false)
        .define_int(4, [0, 0, 0, 0]);
    for (opcode, sources, holds) in [
        (IF, vec![boolean(4).read()], true),
        (IF, vec![boolean(5).read()], false),
        (IF, vec![boolean(5).read().modifier(NOT)], true),
        (IFC | LESS, vec![c(4).lane(0), c(4).lane(1)], true),
        (IFC | GREATER, vec![c(4).lane(0), c(4).lane(1)], false),
    ] {
        let program = choice(start.clone(), opcode, &sources);
        assert_eq!(blocks(&program), 1);
        run("known", &program, &inputs(), 1 << u32::from(holds), |_| {
            chosen(holds)
        });
    }
    let never = start
        .bare(REP, &[int(4).read()])
        .op(ADD, r(0).all(), &[r(0).read(), c(1).read()])
        .bare(BREAK, &[])
        .bare(ENDREP, &[]);
    assert_eq!(blocks(&never), 1);
    run("never", &never, &inputs(), 1, |_| (0, [0.0; 4]));
}

/// `r0` counts the rounds of a loop.
fn counting(program: Program, opcode: u32, constant: Reg) -> Program {
    let add = |program: Program| program.op(ADD, r(0).all(), &[r(0).read(), c(1).read()]);
    if opcode == LOOP {
        add(program.bare(LOOP, &[AL.read(), constant.read()])).bare(ENDLOOP, &[])
    } else {
        add(program.bare(REP, &[constant.read()])).bare(ENDREP, &[])
    }
}

/// D3D9 allows counts from 0 to 255; the twin does not limit a larger one.
#[test]
fn a_loop_runs_as_often_as_its_constant_says_up_to_255() {
    for opcode in [REP, LOOP] {
        for count in [i32::MIN, -3, 0, 1, 2, 7, 254, 255, 256, 1000] {
            let mut inputs = inputs();
            inputs.ints[3] = [count, 0, 1, 0];
            let expected = f32::from(u8::try_from(count.clamp(0, 255)).expect("a byte"));
            let given = counting(start(), opcode, int(3));
            let defined = counting(start().define_int(3, [count, 0, 1, 0]), opcode, int(3));
            for program in [given, defined] {
                let name = format!("{count} rounds");
                let comparison = draw(&name, &program, &inputs);
                if count <= 255 {
                    assert_agreement(&comparison, &name);
                }
                let taken = check(&name, &comparison.air, |_| (0, [expected; 4]));
                assert_eq!(taken, 1, "{name}");
            }
        }
    }
}

/// The bound holds for each loop, so nested ones multiply.
#[test]
fn the_bound_of_a_loop_is_its_own() {
    let mut inputs = inputs();
    inputs.ints[3] = [300, 0, 0, 0];
    inputs.ints[4] = [2, 0, 0, 0];
    let program = counting(start().bare(REP, &[int(4).read()]), REP, int(3)).bare(ENDREP, &[]);
    let comparison = draw("nested", &program, &inputs);
    let taken = check("nested", &comparison.air, |_| (0, [510.0; 4]));
    assert_eq!(taken, 1);
}

/// `aL` as an operand and as an index, with positive, zero and negative steps.
#[test]
fn the_loop_counter_starts_and_steps_as_its_constant_says() {
    for (count, first, step) in [(4, 0, 1), (3, 2, 2), (5, 9, -2), (3, 4, 0), (6, -3, 1)] {
        let mut inputs = inputs();
        inputs.ints[3] = [count, first, step, 99];
        let program = start()
            .bare(LOOP, &[AL.read(), int(3).read()])
            .op(ADD, r(0).write(0b0001), &[r(0).read(), AL.read()])
            .op(
                ADD,
                r(0).write(0b0010),
                &[r(0).read(), c(19).relative(AL, 0)],
            )
            .op(MOV, r(0).write(0b0100), &[AL.read()])
            .bare(ENDLOOP, &[]);
        let mut counters =
            (0..count).map(|round| f32::from(i16::try_from(first + round * step).expect("small")));
        let sum: f32 = counters.clone().sum();
        // Row 16 + n holds 2 n in its second lane.
        let rows: f32 = counters.clone().map(|counter| 2.0 * (counter + 3.0)).sum();
        let last = counters.next_back().expect("a round");
        let name = format!("loop {count} {first} {step}");
        run(&name, &program, &inputs, 1, |_| (0, [sum, rows, last, 0.0]));
    }
}

/// The sum of `c[aL]` and its last row beside definitions, in constants alone.
#[test]
fn a_loop_sums_relative_constants_beside_definitions() {
    let mut inputs = inputs();
    inputs.ints[3] = [4, -1, 2, 0];
    for definitions in 0..4_u8 {
        let program = (0..definitions).fold(start(), |program, at| {
            program.define(4 + u32::from(at), [f32::from(at), -0.5, 1.0, 0.0])
        });
        let program = program
            .bare(LOOP, &[AL.read(), int(3).read()])
            .op(
                ADD,
                r(0).write(0b0011),
                &[c(20).relative(AL, 0), r(0).swizzle([3, 1, 3, 3])],
            )
            .bare(ENDLOOP, &[]);
        // The rows are 19, 21, 23 and 25, which start with 3, 5, 7, 9 and their doubles.
        let name = format!("{definitions} definitions");
        run(&name, &program, &inputs, 1, |_| (0, [9.0, 48.0, 0.0, 0.0]));
    }
}

/// `mad` and `add` of `aL` and `c[aL]` in rounds the draw counts, with nothing of the pixel.
///
/// The MSL twin is no judge here: Metal draws the wrong sums for it.
#[test]
fn a_loop_of_constants_alone_gives_what_its_rounds_say() {
    let mut inputs = inputs();
    for (count, first, step) in [(3, 2, 2), (2, 2, 2), (3, -2, 1), (4, 1, -1)] {
        inputs.ints[3] = [count, first, step, 0];
        for definitions in [&[][..], &[25], &[1, 23, 25], &[24, 28, 30]] {
            let define = |program: Program, &at: &u32| program.define(at, [0.5, 0.25, -1.0, 3.0]);
            let program = definitions.iter().fold(start(), define);
            let row = c(24).relative(AL, 0);
            let program = program
                .bare(LOOP, &[AL.read(), int(3).read()])
                .op(MAD, r(0).all(), &[AL.read(), AL.read(), row])
                .bare(ENDLOOP, &[]);
            let name = format!("{count} rounds from {first} by {step} beside {definitions:?}");
            let comparison = draw(&name, &program, &inputs);
            let last = first + (count - 1) * step;
            let is_defined = definitions.contains(&u32::try_from(24 + last).expect("a row"));
            let number = f32::from(i8::try_from(last).expect("small"));
            let row = if is_defined {
                [0.5, 0.25, -1.0, 3.0]
            } else {
                [number + 8.0, 2.0 * (number + 8.0), -number - 8.0, 1.0]
            };
            let expected = row.map(|lane| number.mul_add(number, lane));
            assert_eq!(check(&name, &comparison.air, |_| (0, expected)), 1);
        }
    }
}

/// Metal's compiler crashes on this shader if its rounds count from a plain zero.
#[test]
fn metal_compiles_a_loop_of_constants_alone() {
    let mut inputs = inputs();
    inputs.set(6, [3.0, 1.0, 2.0, 0.0]);
    inputs.ints[5] = [2, 0, 0, 0];
    inputs.ints[14] = [2, 0, 0, 0];
    let program = start()
        .define(22, [1.25, -0.5, 1.75, 0.75])
        .define(26, [-1.5, 0.25, -0.75, 0.5])
        .define_int(1, [2, 1, -1, 0])
        .define_bool(3, true)
        .bare(IF, &[boolean(4).read()])
        .bare(LOOP, &[AL.read(), int(5).read()])
        .op(MOV, r(3).write(0b0100), &[c(2).read()])
        .op(
            SETP | GREATER,
            P0.write(0b1010),
            &[r(1).swizzle([2, 1, 3, 0]), r(1).read()],
        )
        .op(MOV, r(1).write(0b1011), &[c(6).read()])
        .bare(ENDLOOP, &[])
        .op(MOV, r(2).all(), &[r(3).swizzle([1, 1, 2, 2])])
        .bare(IF, &[P0.lane(3)])
        .bare(REP, &[int(14).read()])
        .bare(IF, &[P0.lane(3)])
        .bare(BREAKC | LESS_EQUAL, &[r(2).lane(3), r(1).lane(2)])
        .op(MOV, r(3).all(), &[r(1).read()])
        .bare(ELSE, &[])
        .op(SETP | LESS, P0.all(), &[c(5).read(), r(3).read()])
        .bare(BREAK, &[])
        .bare(ENDIF, &[])
        .bare(ENDREP, &[])
        .bare(ENDIF, &[])
        .bare(ENDIF, &[])
        .op_if(P0.read(), MOV, r(3).all(), &[c(1).read()])
        .op(MOV, oc(0).all(), &[r(2).read()])
        .op(MOV, oc(1).all(), &[r(3).read()])
        .parse();
    let variant = VariantKey {
        color_out_mask: 0b1111,
        ..VariantKey::default()
    };
    for (bools, first, second) in [
        (0, [0.0; 4], [0.0; 4]),
        (0b1_0000, [0.0, 0.0, 30.0, 30.0], [3.0, 1.0, 0.0, 1.0]),
    ] {
        inputs.bools = bools;
        let result = scene::compare_pixel(&mut Emitter::new(), &program, variant, &inputs);
        let comparison = result.expect("AIR");
        let [colors, others] = [&comparison.air[0], &comparison.air[1]];
        let drawn = colors.iter().zip(others);
        let mut drawn = drawn.filter(|(color, _)| color[0].to_bits() != CLEAR.to_bits());
        let (&color, &other) = drawn.next().expect("a pixel");
        assert_close("oC0", color, first);
        assert_close("oC1", other, second);
    }
}

/// Only a loop whose rounds the draw counts asks for the number of the vertex, and once.
#[test]
fn a_loop_the_draw_counts_starts_from_a_computed_zero() {
    // The conversions to an integer, and the loops that count from a constant.
    let starts = |emitter: &Emitter| {
        let insts = emitter.builder.insts();
        let conversion = u16::from(Intrinsic::IntFromFloat as u8);
        let conversions = insts
            .iter()
            .filter(|inst| inst.op == Op::Call && inst.aux == conversion);
        let phis = insts
            .iter()
            .filter(|inst| inst.op == Op::Phi && inst.ty == Ty::I32);
        let first = |inst| emitter.builder.listed(inst)[0] as usize;
        let known = phis.filter(|&inst| insts[first(inst)].is_constant());
        (conversions.count(), known.count())
    };
    let rounds = |program: Program, constant| {
        program
            .bare(REP, &[int(constant).read()])
            .op(ADD, r(0).all(), &[r(0).read(), c(1).read()])
            .bare(ENDREP, &[])
    };
    let vertex = || {
        Program::vertex(3)
            .declare(DeclUsage::Position, 0, o(0).all())
            .declare(DeclUsage::Position, 0, v(0).all())
            .define_int(4, [3, 0, 0, 0])
    };
    let defined = |start: Program| rounds(start, 4);
    let counted = |start: Program| rounds(rounds(defined(start), 3), 3);
    let pixel = || start().define_int(4, [3, 0, 0, 0]);
    let mut emitter = Emitter::new();
    for (vertex, pixel, count, known) in [
        (vertex(), pixel(), 0, 0),
        (defined(vertex()), defined(pixel()), 0, 1),
        (counted(vertex()), counted(pixel()), 1, 1),
    ] {
        let vertex = vertex.op(ADD, o(0).all(), &[r(0).read(), v(0).read()]);
        let (mask, planes, kinds) = PLAIN;
        let module = emitter.vertex(&vertex.parse(), mask, planes, kinds);
        let module = Module::new(module.expect("AIR").bytes());
        let signature = module.signature("air.vertex");
        let numbers = signature.iter().filter(|node| node.contains("vertex_id"));
        assert_eq!(numbers.count(), count);
        assert_eq!(starts(&emitter), (count, known));

        let pixel = pixel.op(MOV, oc(0).all(), &[r(0).read()]);
        let result = emitter.pixel(&pixel.parse(), VariantKey::default());
        assert!(result.is_ok());
        assert_eq!(starts(&emitter), (count, known));
    }
}

/// A `break` that varies, in a loop where no round changes what the shader returns.
///
/// Metal drops the loop, and then draws some pixels with another `r3`. That
/// takes the `texkill` and the condition in the subroutine.
#[test]
fn a_loop_without_a_result_leaves_the_values_before_it_alone() {
    let start = || {
        Program::pixel(2)
            .sampler(1, TextureType::Texture3D)
            .sampler(3, TextureType::Texture2D)
            .define_int(4, [2, 1, 1, 0])
            .op(MOV, r(0).all(), &[a(1).read()])
            .op(MOV, r(3).all(), &[a(3).read()])
            .op(MOV, r(4).all(), &[a(2).read()])
            .op(MOV, r(5).all(), &[a(2).read()])
            .op(
                SETP | GREATER_EQUAL,
                P0.all(),
                &[a(0).read(), c(27).lane(3)],
            )
            .op(TEXKILL, r(3).all(), &[])
            .bare(CALLNZ, &[label(1).read(), P0.lane(0)])
            .op(SETP | LESS_EQUAL, P0.all(), &[c(12).read(), v(0).read()])
    };
    let finish = |program: Program, result: Reg| {
        program
            .op(MOV, oc(0).all(), &[result.lane(0)])
            .bare(RET, &[])
            .bare(LABEL, &[label(1).read()])
            .op(TEXLD | BIASED, r(3).all(), &[a(3).read(), s(3).read()])
            .bare(IFC | GREATER, &[a(0).lane(0).negated(), r(4).lane(0)])
            .op(
                TEXLDD,
                r(3).all(),
                &[a(2).lane(0), s(1).read(), a(3).lane(0), a(2).lane(0)],
            )
            .bare(ENDIF, &[])
            .bare(RET, &[])
            .parse()
    };
    // The count, what a round writes, and the register the shader returns.
    let repeat = |count: Reg, op: u32, target: Reg, result: Reg| {
        let program = start()
            .bare(REP, &[count.read()])
            .op(
                op,
                target.all(),
                &[r(3).read(), r(5).read()][..if op == ADD { 2 } else { 1 }],
            )
            .bare(BREAKP, &[P0.lane(0)])
            .bare(ENDREP, &[]);
        finish(program, result)
    };
    let mut inputs = Inputs::new(2);
    inputs.set(12, [0.501_403_8, 0.036_132_813, 0.125_793_46, 2.0]);
    inputs.set(27, [0.0, -0.0, 1.0, -1.0]);
    inputs.ints[5] = [2, 0, 0, 0];
    let variant = VariantKey {
        depth_sampler_mask: 1 << 3,
        flags: VariantFlags::POINT_SPRITE,
        ..VariantKey::default()
    };
    let draw = |program: &DxsoProgram| {
        let result = scene::compare_pixel(&mut Emitter::new(), program, variant, &inputs);
        result.expect("AIR").air
    };
    let expected = draw(&finish(start(), r(3)));
    for (name, program) in [
        ("a copy", repeat(int(4), MOV, r(0), r(0))),
        ("a sum nobody reads", repeat(int(4), ADD, r(5), r(3))),
        ("an uploaded count", repeat(int(5), ADD, r(5), r(3))),
    ] {
        assert!(draw(&program) == expected, "{name}");
    }
}

/// Three rounds that move the address register by constants it selects.
///
/// `count` is the counter of a round, a relative or a plain register.
fn chasing(program: Program, count: Src) -> Program {
    program
        .op(
            SETP | LESS_EQUAL,
            P0.all(),
            &[count, c(25).relative(a(0), 0)],
        )
        .op_if(
            P0.swizzle([3, 1, 0, 1]),
            MOVA,
            a(0).write(0b0110),
            &[c(24).relative(a(0), 2)],
        )
        .op(MOVA, a(0).write(0b1001), &[c(24).relative(a(0), 3)])
}

/// Metal unrolls such a loop, and then reads other constants.
#[test]
fn a_loop_that_moves_the_address_gives_what_its_rounds_give() {
    let start = || {
        let program = Program::vertex(2)
            .declare(DeclUsage::Position, 0, v(0).all())
            .declare(DeclUsage::Texcoord, 0, v(3).all())
            .define_int(12, [3, -1, 1, 0]);
        [(50, -1.0), (51, 0.0), (52, 1.0)]
            .into_iter()
            .fold(program, |program, (index, value)| {
                program.define(index, [value; 4])
            })
            .op(MOV, r(1).all(), &[v(3).read()])
            .op(MOV, r(2).all(), &[c(50).read()])
    };
    let finish = |program: Program| {
        program
            .op_if(P0.read(), MOV, r(1).all(), &[c(1).read()])
            .op(MOV, raster(0).all(), &[v(0).read()])
            .op(MOV, ot(3).all(), &[r(1).read()])
            .op(MOV, ot(4).all(), &[a(0).read()])
            .parse()
    };
    let rounds = (50..53).fold(start(), |program, count| chasing(program, c(count).read()));
    let counted = start().bare(LOOP, &[AL.read(), int(12).read()]);
    let counted = chasing(counted, AL.read()).bare(ENDLOOP, &[]);
    let repeated = chasing(start().bare(REP, &[int(12).read()]), r(2).read())
        .op(ADD, r(2).all(), &[r(2).read(), c(52).read()])
        .bare(ENDREP, &[]);
    let [rounds, counted, repeated] = [rounds, counted, repeated].map(finish);
    for seed in 1..9_u8 {
        let mut inputs = Inputs::new(seed.into());
        for index in 16..40_u8 {
            let number = f32::from(index + seed);
            let row = [
                number % 3.0 - 1.0,
                1.75 - number % 4.0,
                (number % 5.0).mul_add(0.5, -1.0),
                0.6 - number % 2.0,
            ];
            inputs.set(index.into(), row);
        }
        let drawn = [&rounds, &counted, &repeated].map(|program| {
            let result = scene::compare_vertex(&mut Emitter::new(), program, PLAIN, &inputs);
            result.expect("AIR").air
        });
        let [rounds, counted, repeated] = drawn;
        assert!(rounds == counted, "loop, seed {seed}");
        assert!(rounds == repeated, "rep, seed {seed}");
    }
}

/// The input times its factor stays below one for the last pixel and the last vertex.
#[test]
fn the_computed_zero_is_zero_for_every_input() {
    let rounds = |program: Program| program.bare(REP, &[int(3).read()]).bare(ENDREP, &[]);
    let vertex = rounds(Program::vertex(3)).parse();
    let pixel = rounds(start()).parse();
    let factor = |emitter: &Emitter| {
        let insts = emitter.builder.insts();
        let conversion = u16::from(Intrinsic::IntFromFloat as u8);
        let mut calls = insts.iter();
        let call = calls.find(|inst| inst.op == Op::Call && inst.aux == conversion);
        let share = &insts[call.expect("a conversion").args[0] as usize];
        let mut factors = share.values().iter().map(|&at| &insts[at as usize]);
        let factor = factors.find(|inst| inst.op == Op::Constant);
        f32::from_bits(factor.expect("a factor").args[0])
    };
    let mut emitter = Emitter::new();
    let (mask, planes, kinds) = PLAIN;
    assert!(emitter.vertex(&vertex, mask, planes, kinds).is_ok());
    assert!(factor(&emitter) * 4_294_967_296.0 < 1.0);
    assert!(emitter.pixel(&pixel, VariantKey::default()).is_ok());
    assert!(factor(&emitter) * 16384.0 < 1.0);
}

/// `c[aL]` on one side of a condition, as the last thing a round does or before more of it.
#[test]
fn a_side_in_a_loop_reads_by_the_counter() {
    let mut inputs = inputs();
    inputs.ints[3] = [3, 0, 2, 0];
    let program = start()
        .define(18, [0.5, 0.25, 0.125, 0.0])
        .bare(LOOP, &[AL.read(), int(3).read()])
        .bare(IFC | LESS, &[v(0).lane(0), c(0).lane(0)])
        .op(ADD, r(0).all(), &[r(0).read(), c(16).relative(AL, 0)])
        .bare(ELSE, &[])
        .op(ADD, r(0).all(), &[r(0).read(), c(17).relative(AL, 0)])
        .bare(ENDIF, &[])
        .bare(ENDLOOP, &[]);
    // The rows 16, 18 and 20 against 17, 19 and 21.
    run("sides", &program, &inputs, 0b11, |[x, ..]| {
        if x < 0.0 {
            (0, [4.5, 8.25, -3.875, 2.0])
        } else {
            (1, [9.0, 18.0, -9.0, 3.0])
        }
    });
}

/// The operand of a loop can name the lanes of its constant in another order.
#[test]
fn a_loop_takes_the_lanes_its_operand_names() {
    let mut inputs = inputs();
    inputs.ints[3] = [7, 2, 5, 3];
    let program = start()
        .bare(LOOP, &[AL.read(), int(3).swizzle([1, 2, 3, 0])])
        .op(ADD, r(0).write(1), &[r(0).read(), c(1).read()])
        .op(ADD, r(0).write(2), &[r(0).read(), AL.read()])
        .bare(ENDLOOP, &[]);
    let comparison = draw_open("lanes", &program, &inputs);
    let taken = check("lanes", &comparison.air, |_| (0, [2.0, 13.0, 0.0, 0.0]));
    assert_eq!(taken, 1);
}

/// A condition that is no flag holds for every number but zero.
#[test]
fn a_number_as_condition_holds_unless_it_is_zero() {
    let negative = |lane| [c(3).lane(lane)];
    let not = |source: Src| [source.modifier(NOT)];
    for (sources, holds) in [
        (negative(2), true),
        (negative(0), true),
        ([c(0).lane(0)], false),
        (not(c(3).lane(2)), false),
        (not(c(0).lane(0)), true),
    ] {
        let program = choice(start(), IF, &sources);
        let comparison = draw_open("number", &program, &inputs());
        let taken = check("number", &comparison.air, |_| chosen(holds));
        assert_eq!(taken, 1 << u32::from(holds));
    }
}

/// Two subroutines whose labels are 32 apart both write lanes the loop carries.
#[test]
fn a_loop_carries_the_lanes_of_labels_far_apart() {
    let mut inputs = inputs();
    inputs.ints[3] = [3, 0, 0, 0];
    let program = start()
        .bare(REP, &[int(3).read()])
        .bare(CALL, &[label(1).read()])
        .bare(CALL, &[label(33).read()])
        .bare(ENDREP, &[])
        .op(MOV, oc(0).all(), &[r(0).read()])
        .op(MOV, oc(1).all(), &[v(0).read()])
        .bare(RET, &[]);
    let program = [1, 33].into_iter().fold(program, |program, at| {
        program
            .bare(LABEL, &[label(at).read()])
            .op(ADD, r(0).write(1 + at / 33), &[r(0).read(), c(1).read()])
            .bare(RET, &[])
    });
    let pixels = agree("labels", &program.parse(), two_colors(), &inputs);
    let taken = check("labels", &pixels, |_| (0, [3.0, 3.0, 0.0, 0.0]));
    assert_eq!(taken, 1);
}

/// `a0` is zero until something writes it, also where only one side does.
#[test]
fn an_address_nothing_wrote_is_zero() {
    let shader = Program::vertex(2)
        .declare(DeclUsage::Position, 0, v(0).all())
        .op(MOV, raster(0).all(), &[v(0).read()])
        .bare(IF, &[boolean(0).read()])
        .op(MOVA, a(0).all(), &[c(2).read()])
        .bare(ENDIF, &[])
        .op(MOV, ot(0).all(), &[c(18).relative(a(0), 0)]);
    let mut inputs = inputs();
    inputs.bools = 0;
    let targets = agree_vertex("a0", &shader.parse(), PLAIN, &inputs);
    let drawn = targets[2].iter().step_by(8);
    let mut drawn = drawn.filter(|color| color[0].to_bits() != CLEAR.to_bits());
    assert_close("a0", *drawn.next().expect("a point"), [2.0, 4.0, -2.0, 1.0]);
}

/// A loop that walks over definitions reads them and the buffer between them.
///
/// The rows are 19, 21, 23 and 25. The buffer has 10 and 14 in the second lane
/// of the two that no definition replaces.
#[test]
fn a_loop_reads_definitions_by_its_counter() {
    let mut inputs = inputs();
    inputs.ints[3] = [4, -1, 2, 0];
    let program = start()
        .define(19, [40.0, 100.0, 0.0, 0.0])
        .define(25, [50.0, 200.0, 0.0, 0.0])
        .bare(LOOP, &[AL.read(), int(3).read()])
        .op(
            ADD,
            r(0).write(0b0011),
            &[c(20).relative(AL, 0), r(0).swizzle([3, 1, 3, 3])],
        )
        .bare(ENDLOOP, &[]);
    run("definitions", &program, &inputs, 1, |_| {
        (0, [50.0, 324.0, 0.0, 0.0])
    });
}

/// A read finds the innermost `loop`, not a `rep`, and the outer one again behind it.
#[test]
fn nested_loops_have_counters_of_their_own() {
    let mut inputs = inputs();
    inputs.ints[3] = [3, 1, 1, 0];
    inputs.ints[4] = [2, 10, 5, 0];
    inputs.ints[5] = [2, 0, 0, 0];
    let add = |program: Program, lanes: u32| {
        program.op(ADD, r(0).write(lanes), &[r(0).read(), AL.read()])
    };
    let program = add(start().bare(LOOP, &[AL.read(), int(3).read()]), 0b0001)
        .bare(LOOP, &[AL.read(), int(4).read()]);
    let program = add(program, 0b0010)
        .bare(ENDLOOP, &[])
        .bare(REP, &[int(5).read()]);
    let program = add(program, 0b0100).bare(ENDREP, &[]);
    let program = add(program, 0b1000).bare(ENDLOOP, &[]);
    // The outer counter is 1, 2, 3 and the inner one 10, 15 in each round.
    run("counters", &program, &inputs, 1, |_| {
        (0, [6.0, 75.0, 12.0, 6.0])
    });
}

/// `v[aL]`, which the MSL emitter refuses, against the inputs by name.
#[test]
fn the_loop_counter_selects_an_input() {
    let relative = start()
        .bare(LOOP, &[AL.read(), int(3).read()])
        .op(ADD, r(0).all(), &[r(0).read(), v(1).relative(AL, 0)])
        .bare(ENDLOOP, &[])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    let named = start().op(ADD, r(0).all(), &[v(1).read(), v(2).read()]).op(
        ADD,
        oc(0).all(),
        &[r(0).read(), v(3).read()],
    );
    let mut inputs = inputs();
    // The rounds read v1 to v3, then v4 to v6, which nothing declares.
    inputs.ints[3] = [6, 0, 1, 0];
    let shaders = [relative.parse(), named.parse()];
    let [relative, named] = &shaders;
    let variant = VariantKey::default();
    let result =
        scene::compare_pixel_with(&mut Emitter::new(), [relative, named], variant, &inputs);
    let comparison = result.expect("AIR");
    assert_agreement(&comparison, "v[aL]");
    reference::assert_pixels("v[aL]", relative, variant, &inputs, &comparison.air);
}

/// `v[aL]` skips no register behind one without a declaration, which reads zero.
#[test]
fn the_loop_counter_selects_an_input_behind_a_gap() {
    let start = [1, 2, 5, 7].into_iter().fold(Program::pixel(3), |p, at| {
        p.declare(DeclUsage::Texcoord, at, v(at).all())
    });
    let mut inputs = inputs();
    let mut emitter = Emitter::new();
    for at in 1..9 {
        // One round, which reads the register `at`.
        inputs.ints[3] = [1, at, 1, 0];
        let relative = start
            .clone()
            .bare(LOOP, &[AL.read(), int(3).read()])
            .op(MOV, r(0).all(), &[v(0).relative(AL, 0)])
            .bare(ENDLOOP, &[])
            .op(MOV, oc(0).all(), &[r(0).read()]);
        let source = match u32::try_from(at) {
            Ok(at @ (1 | 2 | 5 | 7)) => v(at).read(),
            _ => c(0).read(),
        };
        let named = start.clone().op(MOV, oc(0).all(), &[source]);
        let shaders = [relative.parse(), named.parse()];
        let [relative, named] = &shaders;
        let variant = VariantKey::default();
        let result = scene::compare_pixel_with(&mut emitter, [relative, named], variant, &inputs);
        assert_agreement(&result.expect("AIR"), &format!("v{at}"));
    }
}

/// Only the number of the round cannot overflow: `aL`, its step and `a0` come from the draw.
///
/// The sums of the GPU wrap, so no draw shows a wrong promise; the module does.
#[test]
fn a_sum_that_can_overflow_does_not_promise_otherwise() {
    let additions = |module: &[u8]| {
        let body = Module::new(module).body();
        let mut counts = [0; 2];
        for line in body.iter().filter(|line| line.contains(" add ")) {
            counts[usize::from(line.contains("nsw"))] += 1;
        }
        counts
    };
    let mut emitter = Emitter::new();
    let looped = start()
        .bare(LOOP, &[AL.read(), int(3).read()])
        .op(ADD, r(0).all(), &[r(0).read(), c(20).relative(AL, 0)])
        .op(ADD, r(0).all(), &[r(0).read(), v(1).relative(AL, 0)])
        .bare(ENDLOOP, &[])
        .op(MOV, oc(0).all(), &[r(0).read()])
        .parse();
    let module = emitter.pixel(&looped, VariantKey::default()).expect("AIR");
    assert_eq!(additions(module.bytes()), [3, 1]);

    let vertex = Program::vertex(3)
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Position, 0, v(0).all())
        .op(MOVA, a(0).all(), &[v(0).read()])
        .op(ADD, r(0).all(), &[v(0).relative(a(0), 1), v(0).read()])
        .op(ADD, o(0).all(), &[r(0).read(), c(16).relative(a(0), 0)])
        .parse();
    let (mask, planes, kinds) = PLAIN;
    let module = emitter.vertex(&vertex, mask, planes, kinds).expect("AIR");
    assert_eq!(additions(module.bytes()), [1, 0]);
}

/// Adds instructions to a shader.
type Step<'a> = &'a dyn Fn(Program) -> Program;

/// The rounds of a loop that a pixel leaves when `v0.x` is not larger than the round.
fn rounds(x: f32, count: u32) -> u32 {
    let mut round = 0;
    while round < count && f32::from(u8::try_from(round).expect("small")) < 2.0 * x {
        round += 1;
    }
    round
}

/// A `break` in the first, a middle and no round, before or behind the work of the round.
#[test]
fn a_break_keeps_the_values_of_its_round() {
    let mut inputs = inputs();
    inputs.ints[3] = [3, 0, 0, 0];
    // r1.x counts the rounds and r1.y is twice v0.x.
    let prologue = || {
        start()
            .op(ADD, r(1).write(0b0010), &[v(0).lane(0), v(0).lane(0)])
            .bare(REP, &[int(3).read()])
    };
    let work = |program: Program| program.op(ADD, r(0).write(1), &[r(0).read(), c(1).read()]);
    let next = |program: Program| program.op(ADD, r(1).write(1), &[r(1).read(), c(1).read()]);
    let behind = |program: Program| program.op(ADD, r(0).write(2), &[r(0).read(), c(1).read()]);
    let leaves = [r(1).lane(0), r(1).lane(1)];
    let direct = |program: Program| program.bare(BREAKC | GREATER_EQUAL, &leaves);
    let predicate = |program: Program| {
        program
            .op(SETP | LESS, P0.all(), &leaves)
            .bare(BREAKP, &[P0.lane(2).modifier(NOT)])
    };
    let in_if = |program: Program| {
        program
            .bare(IFC | GREATER_EQUAL, &leaves)
            .op(ADD, r(0).write(4), &[r(0).read(), c(1).read()])
            .bare(BREAK, &[])
            .op(MOV, r(0).all(), &[c(2).read()])
            .bare(ENDIF, &[])
    };
    let in_else = |program: Program| {
        program
            .bare(IFC | LESS, &leaves)
            .op(ADD, r(0).write(8), &[r(0).read(), c(1).read()])
            .bare(ELSE, &[])
            .op(ADD, r(0).write(4), &[r(0).read(), c(1).read()])
            .bare(BREAK, &[])
            .bare(ENDIF, &[])
    };
    let forms: [(&str, Step<'_>, [f32; 2]); 4] = [
        ("breakc", &direct, [0.0, 0.0]),
        ("breakp", &predicate, [0.0, 0.0]),
        ("break in an if", &in_if, [1.0, 0.0]),
        ("break in an else", &in_else, [1.0, 1.0]),
    ];
    for (name, leave, [on_break, per_round]) in forms {
        let program = next(behind(leave(work(prologue())))).bare(ENDREP, &[]);
        run(name, &program, &inputs, 0b1111, |[x, ..]| {
            let path = rounds(x, 3);
            let full = f32::from(u8::try_from(path).expect("small"));
            let left = f32::from(u8::from(path < 3));
            (path, [full + left, full, left * on_break, full * per_round])
        });
    }
}

/// A `break` no condition guards ends the first round, and two sides can both leave.
#[test]
fn code_behind_a_break_does_not_run() {
    let mut inputs = inputs();
    inputs.ints[3] = [5, 0, 0, 0];
    let add = |program: Program, row| program.op(ADD, r(0).all(), &[r(0).read(), c(row).read()]);
    let negative = [v(0).lane(0), c(0).lane(0)];
    let program = add(start().bare(REP, &[int(3).read()]), 2).bare(BREAK, &[]);
    let program = add(program, 1)
        .bare(IFC | LESS, &negative)
        .bare(ELSE, &[])
        .bare(ENDIF, &[])
        .bare(REP, &[int(3).read()])
        .bare(BREAK, &[]);
    let program = add(program.bare(ENDREP, &[]), 1).bare(ENDREP, &[]);
    run("break", &program, &inputs, 1, |_| (0, TAKEN));

    let program = start()
        .bare(REP, &[int(3).read()])
        .bare(IFC | LESS, &negative);
    let program = add(program, 2).bare(BREAK, &[]).bare(ELSE, &[]);
    let program = add(program, 3).bare(BREAK, &[]).bare(ENDIF, &[]);
    let program = add(program, 1).bare(ENDREP, &[]);
    run("both leave", &program, &inputs, 0b11, |[x, ..]| {
        chosen(x < 0.0)
    });
}

/// A `break` ends the inner loop, and the outer one goes on.
#[test]
fn a_break_ends_the_innermost_loop() {
    let mut inputs = inputs();
    inputs.ints[3] = [4, 0, 0, 0];
    let program = start()
        .bare(REP, &[int(3).read()])
        .op(MOV, r(1).all(), &[c(0).read()])
        .bare(REP, &[int(3).read()])
        .bare(BREAKC | GREATER_EQUAL, &[r(1).lane(0), v(0).lane(0)])
        .op(ADD, r(1).all(), &[r(1).read(), c(1).read()])
        .op(ADD, r(0).write(1), &[r(0).read(), c(1).read()])
        .bare(ENDREP, &[])
        .op(ADD, r(0).write(2), &[r(0).read(), c(1).read()])
        .bare(ENDREP, &[]);
    run("inner", &program, &inputs, 0b111, |[x, ..]| {
        let path = rounds(0.5 * x, 4);
        let inner = f32::from(u8::try_from(path).expect("small"));
        (path, [4.0 * inner, 4.0, 0.0, 0.0])
    });
}

/// Lanes a loop writes under a predicate, in nested blocks and in a subroutine.
#[test]
fn a_loop_carries_every_lane_its_body_can_write() {
    let mut inputs = inputs();
    inputs.ints[3] = [3, 0, 0, 0];
    let program = start()
        .op(SETP | LESS, P0.all(), &[v(0).lane(0), c(0).read()])
        .bare(REP, &[int(3).read()])
        .op_if(P0.read(), ADD, r(0).write(1), &[r(0).read(), c(1).read()])
        .bare(IFC | LESS, &[v(0).lane(1), c(0).read()])
        .op(ADD, r(0).write(2), &[r(0).read(), c(1).read()])
        .bare(ENDIF, &[])
        .bare(CALL, &[label(3).read()])
        .bare(ENDREP, &[])
        .bare(CALLNZ, &[label(3).read(), P0.lane(0)])
        .op(MOV, oc(0).all(), &[r(0).read()])
        .op(MOV, oc(1).all(), &[v(0).read()])
        .bare(RET, &[])
        .bare(LABEL, &[label(4).read()])
        .op(ADD, r(0).write(8), &[r(0).read(), c(3).lane(0)])
        .bare(RET, &[])
        .bare(LABEL, &[label(3).read()])
        .op(ADD, r(0).write(4), &[r(0).read(), c(1).read()])
        .bare(CALL, &[label(4).read()])
        .bare(RET, &[]);
    let pixels = agree("carried", &program.parse(), two_colors(), &inputs);
    let paths = check("carried", &pixels, |[x, y, ..]| {
        let [on_x, on_y] = [x < 0.0, y < 0.0].map(|holds| f32::from(u8::from(holds)));
        let calls = 3.0 + on_x;
        let path = 2 * u32::from(x < 0.0) + u32::from(y < 0.0);
        (path, [3.0 * on_x, 3.0 * on_y, calls, 0.5 * calls])
    });
    assert_eq!(paths, 0b1111);
}

/// `texkill` in a branch and in a loop ends the pixels that reach it, no others.
#[test]
fn texkill_ends_only_the_pixels_that_reach_it() {
    let mut inputs = inputs();
    inputs.ints[3] = [3, 0, 0, 0];
    let negative = [v(0).lane(0), c(0).lane(0)];
    let program = start()
        .bare(IFC | LESS, &negative)
        .op(MOV, r(1).all(), &[v(0).lane(1)])
        .op(TEXKILL, r(1).all(), &[])
        .bare(ENDIF, &[]);
    let looped = start()
        .bare(REP, &[int(3).read()])
        .bare(IFC | GREATER_EQUAL, &negative)
        .bare(BREAK, &[])
        .bare(ENDIF, &[])
        .op(TEXKILL, v(0).write(2), &[])
        .bare(ENDREP, &[]);
    for (name, program) in [("if", program), ("rep", looped)] {
        let all = draw(name, &start(), &inputs);
        let some = draw(name, &program, &inputs);
        assert_agreement(&some, name);
        let mut seen = [0; 3];
        for (&result, &input) in some.air[1].iter().zip(&all.air[1]) {
            if input[0].to_bits() == CLEAR.to_bits() {
                continue;
            }
            let is_killed = input[0] < 0.0 && input[1] < 0.0;
            let path = if input[0] < 0.0 {
                usize::from(is_killed)
            } else {
                2
            };
            seen[path] += 1;
            assert_eq!(result[0].to_bits() == CLEAR.to_bits(), is_killed, "{name}");
        }
        assert!(seen.iter().all(|&count| count > 0), "{name}: {seen:?}");
    }
}

/// Samples and derivatives in branches and loops, also behind a `texkill`.
///
/// The coordinates are copies in registers. An input itself has the
/// derivatives of the whole quad, which the twin does not take.
#[test]
fn samples_in_a_branch_give_what_the_twin_samples() {
    let mut inputs = inputs();
    inputs.bools = 1;
    inputs.ints[3] = [3, 0, 0, 0];
    let scene = start()
        .sampler(0, TextureType::Texture2D)
        .op(MOV, r(3).all(), &[v(1).read()])
        .op(MOV, r(4).all(), &[v(2).read()]);
    let negative = [v(0).lane(0), c(0).lane(0)];
    let given = [boolean(0).read()];
    for (name, opcode, sources) in [("if b0", IF, &given[..]), ("ifc", IFC | LESS, &negative)] {
        for sample in [TEXLD, TEXLDL] {
            for kills in [false, true] {
                let mut program = scene.clone().bare(opcode, sources);
                if kills {
                    program = program.op(TEXKILL, v(1).write(1), &[]);
                }
                let program = program
                    .op(sample, r(0).all(), &[r(3).read(), s(0).read()])
                    .op(DSX, r(1).all(), &[r(0).read()])
                    .op(ADD, r(0).all(), &[r(0).read(), r(1).read()])
                    .bare(ELSE, &[])
                    .op(sample, r(0).all(), &[r(4).read(), s(0).read()])
                    .bare(ENDIF, &[])
                    .bare(REP, &[int(3).read()])
                    .op(ADD, r(1).all(), &[r(0).read(), v(1).read()])
                    .op(sample, r(2).all(), &[r(1).read(), s(0).read()])
                    .op(ADD, r(0).all(), &[r(0).read(), r(2).read()])
                    .bare(ENDREP, &[]);
                let name = format!("{name}, {sample}, texkill {kills}");
                let comparison = draw(&name, &program, &inputs);
                assert_agreement(&comparison, &name);
            }
        }
    }
}

/// A vertex shader's outputs and `a0`, written on one side and in a loop.
#[test]
fn vertex_outputs_and_the_address_merge() {
    let shader = Program::vertex(3)
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .declare(DeclUsage::Texcoord, 1, o(2).all())
        .declare(DeclUsage::Position, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 0, v(1).all())
        .op(MOV, o(0).all(), &[v(0).read()])
        .op(MOV, o(2).all(), &[c(2).read()])
        .op(MOVA, a(0).all(), &[c(1).read()])
        .bare(IFC | LESS, &[v(1).lane(0), c(0).lane(0)])
        .op(MOVA, a(0).write(1), &[c(17).lane(1)])
        .op(MOV, o(2).write(2), &[c(3).read()])
        .bare(ELSE, &[])
        .bare(REP, &[int(3).read()])
        .bare(BREAKC | LESS, &[v(1).lane(1), c(0).lane(0)])
        .op(ADD, r(0).all(), &[r(0).read(), c(18).relative(a(0), 0)])
        .op(MOVA, a(0).write(1), &[r(0).lane(3)])
        .bare(ENDREP, &[])
        .op(MOV, o(2).write(1), &[r(0).lane(3)])
        .bare(ENDIF, &[])
        .op(MOV, o(2).write(0b1100), &[v(1).swizzle([0, 0, 0, 1])])
        .op(MOV, o(1).all(), &[c(16).relative(a(0), 0)]);
    let mut inputs = inputs();
    inputs.ints[3] = [3, 0, 0, 0];
    let targets = agree_vertex("merge", &shader.parse(), PLAIN, &inputs);
    let mut seen = [0; 3];
    // The first column of a point shows both coordinates, behind the position and the fog depth.
    for pixel in (0..targets[0].len()).step_by(8) {
        if targets[0][pixel][0].to_bits() == CLEAR.to_bits() {
            continue;
        }
        let [address, output] = [2, 3].map(|target| targets[target][pixel]);
        let [_, _, x, y] = output;
        // Row 16 + n starts with n. c17.y is 2, and the rounds leave a0 at their number.
        let (path, row, [first, second]) = if x < 0.0 {
            (0, 2.0, [10.0, 0.25])
        } else if y < 0.0 {
            (1, 1.0, [0.0, 20.0])
        } else {
            (2, 3.0, [3.0, 20.0])
        };
        seen[path] += 1;
        assert_close("a0", address, [row, 2.0 * row, -row, 1.0]);
        assert_close("output", output, [first, second, x, y]);
    }
    assert!(seen.iter().all(|&count| count > 0), "{seen:?}");
}

/// Fog written on a side no draw takes still makes the shader one that writes fog.
#[test]
fn a_skipped_fog_write_counts_as_one() {
    let shader = |holds| {
        Program::vertex(3)
            .define_bool(4, holds)
            .declare(DeclUsage::Position, 0, o(0).all())
            .declare(DeclUsage::Fog, 0, o(1).write(1))
            .declare(DeclUsage::Color, 1, o(2).all())
            .declare(DeclUsage::Position, 0, v(0).all())
            .op(MOV, o(0).all(), &[v(0).read()])
            .op(MOV, o(2).all(), &[c(3).read()])
            .bare(CALLNZ, &[label(0).read(), boolean(4).read()])
            .bare(RET, &[])
            .bare(LABEL, &[label(0).read()])
            .op(MOV, o(1).write(1), &[c(1).read()])
            .bare(RET, &[])
    };
    for holds in [false, true] {
        let program = shader(holds).parse();
        agree_vertex("fog", &program, PLAIN, &inputs());
    }
}
