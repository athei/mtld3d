//! Outputs of `vs_3_0` written with a relative index, `o[aL + N]`.
//!
//! D3D9 allows the loop counter as the index of an output, and no other
//! register. Every shader here first writes its outputs by name, since the
//! devices of Microsoft leave a lane without a write undefined.

use super::{
    program::{
        ADD, AL, BREAKC, CALLNZ, DP4, Dst, ELSE, ENDIF, ENDLOOP, GREATER, IFC, LABEL, LESS, LOOP,
        MOV, MOVA, NOT, P0, RET, SETP, SLT, a, boolean, int, label, o,
    },
    *,
};

/// Texture coordinates the shaders return, in `o1` and the registers behind it.
const COUNT: u32 = 4;

/// The constants: `c0` zero, `c1` one, `c4` to `c7` the first values, and numbered rows from `c16`.
///
/// Row `16 + n` starts with `n`.
fn inputs(seed: u64) -> Inputs {
    let mut inputs = Inputs::points(seed);
    inputs.set(0, [0.0; 4]);
    inputs.set(1, [1.0; 4]);
    for row in 0..4_u8 {
        inputs.set(4 + usize::from(row), [-1.0 - f32::from(row); 4]);
    }
    for (row, number) in (0..16_u8).map(|row| (usize::from(row), f32::from(row))) {
        inputs.set(16 + row, [number, 0.5 * number, -number, 2.0]);
    }
    inputs
}

/// Write `c4` to `c7` to the outputs from `o1` on.
fn named(program: Program) -> Program {
    (0..COUNT).fold(program, |program, index| {
        program.op(MOV, o(1 + index).all(), &[c(4 + index).read()])
    })
}

/// A shader whose outputs from `o1` on are texture coordinates with their first values.
fn start() -> Program {
    let program = (0..COUNT).fold(vertex_with_position(), |program, index| {
        program.declare(DeclUsage::Texcoord, index, o(1 + index).all())
    });
    named(program)
}

/// `o1` plus the loop counter.
const fn counted(mask: u32) -> Dst {
    o(1).write(mask).counted()
}

/// The program with a loop over `i3` around `body`.
fn looped(program: Program, body: impl FnOnce(Program) -> Program) -> Program {
    body(program.bare(LOOP, &[AL.read(), int(3).read()])).bare(ENDLOOP, &[])
}

/// The rows from `c16` on go to the outputs the counter names, and the others keep theirs.
#[test]
fn a_loop_writes_the_outputs_its_counter_names() {
    let copied = |program| {
        looped(program, |program| {
            program.op(MOV, counted(0xF), &[c(16).counted()])
        })
    };
    for (count, first, step, rows) in [
        (4, 0, 1, [Some(0), Some(1), Some(2), Some(3)]),
        (2, 1, 2, [None, Some(1), None, Some(3)]),
        (3, 3, -1, [None, Some(1), Some(2), Some(3)]),
        (3, 2, 0, [None, None, Some(2), None]),
        (0, 0, 1, [None; 4]),
    ] {
        let mut inputs = inputs(1);
        let constant = [count, first, step, 0];
        inputs.ints[3] = constant;
        for (kind, program) in [
            ("given", copied(start())),
            ("defined", copied(start().define_int(3, constant))),
        ] {
            let name = format!("{kind} {constant:?}");
            let program = program.parse();
            agree_vertex(&name, &program, PLAIN, &inputs);
            let shown = scene::coordinates(&program, &inputs, rows.len());
            for (index, (row, vertices)) in (0..4_u8).zip(rows.iter().zip(&shown)) {
                let expected = row.map_or([-1.0 - f32::from(index); 4], |row: u8| {
                    let number = f32::from(row);
                    [number, 0.5 * number, -number, 2.0]
                });
                for &vertex in vertices {
                    assert_close(&format!("{name}, texcoord{index}"), vertex, expected);
                }
            }
        }
    }
}

/// The rounds and the side a vertex runs decide which outputs it writes.
#[test]
fn a_vertex_writes_as_many_outputs_as_it_runs_rounds() {
    let program = looped(start(), |program| {
        program
            .bare(BREAKC | GREATER, &[v(1).lane(0), c(1).lane(0)])
            .op(ADD, counted(0xF), &[c(16).counted(), v(2).read()])
            .bare(IFC | LESS, &[v(1).lane(1), c(0).lane(0)])
            .bare(BREAKC | LESS, &[v(1).lane(2), c(0).lane(0)])
            .bare(ELSE, &[])
            .op(MOV, counted(0b0110), &[v(3).read()])
            .bare(ENDIF, &[])
    });
    for seed in 1..4 {
        let mut inputs = inputs(seed);
        inputs.ints[3] = [4, 0, 1, 0];
        agree_vertex("rounds", &program.parse(), PLAIN, &inputs);
    }
}

/// The limit, the mask and the predicate act as on an output with a name.
#[test]
fn a_mask_a_limit_and_a_predicate_apply_to_an_indexed_output() {
    let program = start().op(SETP | LESS, P0.all(), &[v(1).read(), c(0).read()]);
    let program = looped(program, |program| {
        program
            .op(ADD, counted(0b0011).saturate(), &[v(2).read(), v(2).read()])
            .op_if(P0.read(), MOV, counted(0b1010), &[c(16).counted()])
            .op_if(
                P0.lane(2).modifier(NOT),
                MOV,
                counted(0b0100),
                &[v(3).read()],
            )
    });
    for seed in 1..4 {
        let mut inputs = inputs(seed);
        inputs.ints[3] = [3, 0, 1, 0];
        agree_vertex("lanes", &program.parse(), PLAIN, &inputs);
    }
}

/// Each lane reaches the semantic its register declares for it, a fog factor and a size too.
#[test]
fn an_indexed_output_keeps_the_semantics_of_its_register() {
    let start = vertex_with_position()
        .declare(DeclUsage::Texcoord, 0, o(1).write(0b0011))
        .declare(DeclUsage::Texcoord, 1, o(1).write(0b1100))
        .declare(DeclUsage::Normal, 0, o(2).write(0b0111))
        .declare(DeclUsage::Fog, 0, o(2).write(0b1000))
        .declare(DeclUsage::Color, 0, o(3).all())
        .declare(DeclUsage::Tangent, 11, o(4).all());
    let program = looped(named(start), |program| {
        program.op(ADD, counted(0xF), &[c(16).counted(), v(2).read()])
    });
    for count in [1, 2, 4] {
        let mut inputs = inputs(2);
        inputs.ints[3] = [count, 0, 1, 0];
        let name = format!("{count} rounds");
        agree_vertex(&name, &program.parse(), PLAIN, &inputs);
    }
}

/// A fog factor only an index names is that of the shader, not the alpha of the second colour.
#[test]
fn a_loop_writes_the_fog_factor() {
    let program = vertex_with_position()
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .declare(DeclUsage::Fog, 0, o(2).write(0b0001))
        .op(MOV, o(1).all(), &[c(4).read()]);
    let program = looped(program, |program| {
        program.op(MOV, counted(0b0001), &[c(18).counted()])
    });
    for count in [1, 2] {
        let mut inputs = inputs(1);
        inputs.ints[3] = [count, 0, 1, 0];
        let name = format!("{count} rounds");
        agree_vertex(&name, &program.parse(), PLAIN, &inputs);
    }
}

/// A subroutine writes by the counter of the loop that calls it.
#[test]
fn a_subroutine_in_a_loop_writes_an_indexed_output() {
    let program = looped(start(), |program| {
        program.bare(CALLNZ, &[label(1).read(), boolean(2).read()])
    });
    let program = program
        .bare(RET, &[])
        .bare(LABEL, &[label(1).read()])
        .op(MOV, counted(0xF), &[c(16).counted()])
        .bare(RET, &[])
        .parse();
    for bools in [0, 0b100] {
        let mut inputs = inputs(1);
        inputs.ints[3] = [3, 0, 1, 0];
        inputs.bools = bools;
        agree_vertex(&format!("b2 of {bools:b}"), &program, PLAIN, &inputs);
    }
}

/// The write to an output past the declared ones changes none of them.
#[test]
fn an_index_outside_the_outputs_writes_nothing() {
    let program = looped(start(), |program| {
        program.op(MOV, counted(0xF), &[c(16).counted()])
    });
    for (name, constant) in [
        ("past the declared ones", [6, 2, 1, 0]),
        ("past the file", [3, 3, 20, 0]),
        ("far past the file", [3, 255, 127, 0]),
        ("below the first", [3, 2, -4, 0]),
    ] {
        let mut inputs = inputs(1);
        inputs.ints[3] = constant;
        agree_vertex(name, &program.parse(), PLAIN, &inputs);
    }
}

/// The position is an output with a number as well. Without the write no vertex is in the view.
#[test]
fn an_index_can_name_the_position() {
    let program = start().op(MOV, o(0).all(), &[c(4).read()]);
    let program = looped(program, |program| {
        program.op(MOV, o(0).all().counted(), &[v(0).read()])
    });
    let mut inputs = inputs(1);
    inputs.ints[3] = [1, 0, 1, 0];
    agree_vertex("position", &program.parse(), PLAIN, &inputs);
}

/// `o[a0]`, which D3D9 has not, picks an output per vertex as `c[a0]` picks a constant.
#[test]
fn the_address_register_selects_an_output() {
    // The signs of two lanes make a whole number from 0 to 3.
    let program = start()
        .define(8, [1.0, 2.0, 0.0, 0.0])
        .define(9, [2.0, 1.0, 0.0, 0.0])
        .op(SLT, r(0).all(), &[v(1).read(), c(0).read()])
        .op(DP4, r(1).write(0b0001), &[r(0).read(), c(8).read()])
        .op(DP4, r(1).write(0b0010), &[r(0).read(), c(9).read()])
        .op(MOVA, a(0).write(0b0011), &[r(1).read()])
        .op(MOV, o(1).all().relative(a(0), 0), &[v(2).read()])
        .op(MOV, o(1).write(0b0101).relative(a(0), 1), &[v(3).read()]);
    refused("o# register requires aL register", || {
        for seed in 1..4 {
            agree_vertex("o[a0]", &program.parse(), PLAIN, &inputs(seed));
        }
    });
}
