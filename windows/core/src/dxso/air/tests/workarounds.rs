//! Shaders that meet a fault of Metal, which the lowering avoids.
//!
//! [`rows`] is the table. Every row is a shader an application can create,
//! with its inputs and the numbers D3D9 gives for them.
//!
//! - `the_lowering_avoids_every_fault` draws the rows and is part of the gate.
//! - `metal_has_its_faults` in [`faults`] asks Metal for the same computation without the
//!   workaround and prints `VERDICT <row>: fixed` or `VERDICT <row>: FAULT`,
//!   and at the end `VERDICTS <count>`, so a reader sees whether one is
//!   missing. It depends on macOS and the GPU, so it is ignored and never fails
//!   for a fault. `make test-unit-faults` runs it.
//!
//! A workaround whose row says `fixed` on every supported macOS can go. The
//! `FB` numbers are the reports to Apple.

use std::panic::{AssertUnwindSafe, catch_unwind};

use super::{
    super::{Emitter, VariantKey},
    image::{CLEAR, Image},
    program::{
        ABS, ADD, AL, BIASED, BREAK, BREAKC, BREAKP, CMP, DSX, Dst, ELSE, ENDIF, ENDLOOP, ENDREP,
        EQUAL, EXP, GREATER, IF, IFC, LESS, LESS_EQUAL, LOOP, MAX, MIN, MOV, MOVA, NOT_EQUAL, P0,
        POW, Program, REP, Reg, SETP, SGE, SLT, Src, TEXKILL, TEXLD, TEXLDD, a, boolean, c, int,
        oc, ot, r, raster, s, v,
    },
    reference::note,
    scene::{self, Inputs, is_apart, is_close},
};
use crate::dxso::{DeclUsage, TextureType, VariantFlags};

#[cfg(target_os = "macos")]
mod faults;

/// Four lanes of a register.
type Lanes = [f32; 4];

/// How often each case is drawn, as some faults come and go between draws.
const DRAWS: usize = 4;

/// Along each side of the target of a pixel shader, in pixels.
const SIDE: usize = 16;

/// A shader and what D3D9 gives for it.
pub struct Row {
    pub name: &'static str,
    pub shader: Shader,
    pub cases: Vec<Case>,
}

pub enum Shader {
    /// Returns its results in `oT0`, `oT1` and so on; every vertex is a point of its own.
    Vertex(Program),
    /// Returns its results in `oC0`, `oC1` and so on.
    Pixel(Program, VariantKey),
}

/// The inputs of a draw and its results.
pub struct Case {
    pub inputs: Inputs,
    /// Per result the value of every vertex or pixel, row by row.
    ///
    /// A lane that is not a number is one D3D9 leaves open.
    pub expected: Vec<Vec<Lanes>>,
}

/// Every fault the lowering avoids.
#[must_use]
pub fn rows() -> Vec<Row> {
    vec![
        extreme("max", MAX, f32::max),
        extreme("min", MIN, f32::min),
        attribute_size(),
        texel_size("abs-texel", |program| {
            program.op(ABS, SIZE.all(), &[VALUE.read()])
        }),
        texel_size("cmp-texel", |program| {
            let value = VALUE.read();
            program.op(CMP, SIZE.all(), &[value, value, value.negated()])
        }),
        texel_difference(),
        slt_and_sge(),
        joined_size(),
        switch_in_loop(),
        crashing_loop(),
        table_walk("table-walk-loop", true),
        table_walk("table-walk-rep", false),
        unused_loop("unused-loop", 4),
        unused_loop("unused-loop-uploaded", 5),
        power_of_zero(),
        slope_of_a_constant("slope-uploaded", |program| (program, c(6))),
        slope_of_a_constant("slope-unwritten", |program| (program, v(5))),
        slope_of_a_constant("slope-copied", copied),
        slope_of_a_constant("slope-computed", computed),
        sample_at_a_constant("sample-uploaded", TEXLD, |program| (program, c(6))),
        sample_at_a_constant("sample-uploaded-bias", TEXLD | BIASED, |program| {
            (program, c(6))
        }),
        sample_at_a_constant("sample-copied", TEXLD, copied),
        sample_at_a_constant("sample-copied-bias", TEXLD | BIASED, copied),
        sample_at_a_constant("sample-computed", TEXLD, computed),
        sample_at_a_constant("sample-other-lanes", TEXLD, beside_an_input),
    ]
}

/// The value under test and its absolute value.
const VALUE: Reg = r(1);
const SIZE: Reg = r(2);
/// What a comparison chooses if it holds and if not.
const YES: Reg = r(3);
const NO: Reg = r(4);

/// A vertex shader that has its position and four texture coordinates in `v0` to `v4`.
fn vertex(program: Program) -> Program {
    let program = program.declare(DeclUsage::Position, 0, v(0).all());
    (1..5)
        .fold(program, |program, index| {
            program.declare(DeclUsage::Texcoord, index, v(index).all())
        })
        .op(MOV, raster(0).all(), &[v(0).read()])
}

/// The case of a vertex shader whose results follow from the attributes of each vertex.
fn per_vertex<const COUNT: usize>(
    inputs: Inputs,
    results: impl Fn(&[Lanes]) -> [Lanes; COUNT],
) -> Case {
    let vertices: Vec<_> = inputs.vertices().map(results).collect();
    let expected = (0..COUNT).map(|at| vertices.iter().map(|vertex| vertex[at]).collect());
    Case {
        expected: expected.collect(),
        inputs,
    }
}

/// `results` for every pixel.
fn everywhere(inputs: Inputs, results: &[Lanes]) -> Case {
    Case {
        inputs,
        expected: results.iter().map(|&all| vec![all; SIDE * SIDE]).collect(),
    }
}

/// `yes` in the lanes where `holds`, `no` elsewhere.
fn pick(holds: impl Fn(f32) -> bool, value: Lanes, [yes, no]: [Lanes; 2]) -> Lanes {
    [0, 1, 2, 3].map(|lane| {
        if holds(value[lane]) {
            yes[lane]
        } else {
            no[lane]
        }
    })
}

/// Return [`YES`] in the lanes where a comparison holds and [`NO`] elsewhere.
fn choose(program: Program, compare: u32, operands: &[Src; 2], target: Reg) -> Program {
    let result = r(5);
    program
        .op(MOV, result.all(), &[NO.read()])
        .op(SETP | compare, P0.all(), operands)
        .op_if(P0.read(), MOV, result.all(), &[YES.read()])
        .op(MOV, target.all(), &[result.read()])
}

/// `max` or `min` of an attribute and its negative; the wrong lanes change between draws.
///
/// FB26183702 reports the comparison of such a pair.
fn extreme(name: &'static str, opcode: u32, choose: fn(f32, f32) -> f32) -> Row {
    let negative = VALUE.swizzle([1, 1, 2, 3]).negated();
    let program = vertex(Program::vertex(1))
        .op(MOV, VALUE.all(), &[v(1).read()])
        .op(MOV, NO.all(), &[v(4).swizzle([3, 0, 2, 3])])
        .op(opcode, r(5).all(), &[VALUE.read(), negative])
        .op(MOV, ot(0).all(), &[r(5).read()])
        .op(MOV, ot(1).all(), &[NO.read()]);
    let results = |vertex: &[Lanes]| {
        let [x, y, z, w] = vertex[1];
        [
            [choose(x, -y), choose(y, -y), choose(z, -z), choose(w, -w)],
            [3, 0, 2, 3].map(|lane| vertex[4][lane]),
        ]
    };
    Row {
        name,
        shader: Shader::Vertex(program),
        cases: vec![per_vertex(Inputs::points(1), results)],
    }
}

/// An attribute compared with its absolute value; FB26183702.
fn attribute_size() -> Row {
    let program = vertex(Program::vertex_2_x())
        .op(MOV, VALUE.all(), &[v(1).read()])
        .op(MOV, YES.all(), &[v(2).read()])
        .op(MOV, NO.all(), &[v(3).read()])
        .op(ABS, SIZE.all(), &[VALUE.read()]);
    let operands = [SIZE.read(), VALUE.read()];
    let program = choose(program, GREATER, &operands, ot(0));
    let program = choose(program, EQUAL, &operands, ot(1));
    let results = |vertex: &[Lanes]| {
        let choices = [vertex[2], vertex[3]];
        [
            pick(|x| x.abs() > x, vertex[1], choices),
            pick(|x| x.abs().eq(&x), vertex[1], choices),
        ]
    };
    Row {
        name: "abs-attribute",
        shader: Shader::Vertex(program),
        cases: vec![per_vertex(Inputs::points(1), results)],
    }
}

/// `ps_2_x` with a texel in [`VALUE`] and a zero in `c9`.
fn texel() -> Program {
    let program = Program::pixel_2_x()
        .define(9, [0.0; 4])
        .sampler(0, TextureType::Texture2D);
    (0..3)
        .fold(program, |program, index| {
            program.declare(DeclUsage::Position, 0, a(index).all())
        })
        .op(TEXLD, VALUE.all(), &[a(0).read(), s(0).read()])
        .op(MOV, YES.all(), &[a(1).read()])
        .op(MOV, NO.all(), &[a(2).read()])
}

/// The cases of a shader that starts with [`texel`]: four texels, each on the whole target.
///
/// `results` computes from the texel and both choices.
fn per_texel<const COUNT: usize>(
    results: impl Fn(Lanes, [Lanes; 2]) -> [Lanes; COUNT],
) -> Vec<Case> {
    let texels = [
        ([0_u8, 0], [0, 0]),
        ([3, 1], [3, 1]),
        ([5, 2], [5, 2]),
        ([6, 3], [6, 3]),
    ];
    let cases = texels.map(|([x, y], place)| {
        let choices = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]];
        let mut inputs = Inputs::new(3);
        inputs.image = Image::Signed;
        let coordinate = [
            (f32::from(x) + 0.5) / 8.0,
            (f32::from(y) + 0.5) / 4.0,
            0.0,
            1.0,
        ];
        inputs.set_coordinate(0, coordinate);
        inputs.set_coordinate(1, choices[0]);
        inputs.set_coordinate(2, choices[1]);
        let results = results(Image::signed_texel(place, 0), choices);
        everywhere(inputs, &results)
    });
    cases.into()
}

/// Targets for `count` results of a pixel shader.
fn targets(count: u32) -> VariantKey {
    VariantKey {
        color_out_mask: (1 << count) - 1,
        ..VariantKey::default()
    }
}

/// A texel compared with its absolute value, which `make` writes to [`SIZE`]; FB26183702.
fn texel_size(name: &'static str, make: fn(Program) -> Program) -> Row {
    let operands = [VALUE.read(), SIZE.read()];
    let program = choose(make(texel()), EQUAL, &operands, oc(0));
    let program = choose(program, NOT_EQUAL, &operands, oc(1));
    let cases = per_texel(|x, choices| {
        [
            pick(|x| x.eq(&x.abs()), x, choices),
            pick(|x| x.ne(&x.abs()), x, choices),
        ]
    });
    Row {
        name,
        shader: Shader::Pixel(program, targets(2)),
        cases,
    }
}

/// The difference and the sum of a texel and its absolute value, compared with zero.
///
/// FB26183702 reports the comparison of the two themselves.
fn texel_difference() -> Row {
    let [difference, sum] = [r(6), r(7)];
    let program = texel()
        .op(ABS, SIZE.all(), &[VALUE.read()])
        .op(
            ADD,
            difference.all(),
            &[VALUE.read(), SIZE.read().negated()],
        )
        .op(ADD, sum.all(), &[VALUE.read(), SIZE.read()]);
    let zero = c(9).read();
    let program = choose(program, EQUAL, &[difference.read(), zero], oc(0));
    let program = choose(program, GREATER, &[sum.read(), zero], oc(1));
    let cases = per_texel(|x, choices| {
        [
            pick(|x| x - x.abs() == 0.0, x, choices),
            pick(|x| x + x.abs() > 0.0, x, choices),
        ]
    });
    Row {
        name: "difference",
        shader: Shader::Pixel(program, targets(2)),
        cases,
    }
}

/// `slt` and `sge` of an attribute and its negative, as in FB26183702.
fn slt_and_sge() -> Row {
    let operands = [VALUE.read(), VALUE.read().negated()];
    let program = vertex(Program::vertex(1))
        .op(MOV, VALUE.all(), &[v(1).read()])
        .op(SLT, r(5).all(), &operands)
        .op(SGE, r(6).all(), &operands)
        .op(MOV, ot(0).all(), &[r(5).read()])
        .op(MOV, ot(1).all(), &[r(6).read()]);
    let results = |vertex: &[Lanes]| {
        let choices = [[1.0; 4], [0.0; 4]];
        [
            pick(|x| x < -x, vertex[1], choices),
            pick(|x| x >= -x, vertex[1], choices),
        ]
    };
    Row {
        name: "slt-sge",
        shader: Shader::Vertex(program),
        cases: vec![per_vertex(Inputs::points(1), results)],
    }
}

/// An attribute compared with its absolute value, which an `if` per lane makes; FB26183702.
fn joined_size() -> Row {
    let program = vertex(Program::vertex_2_x())
        .define(9, [0.0; 4])
        .op(MOV, VALUE.all(), &[v(1).read()])
        .op(MOV, YES.all(), &[v(2).read()])
        .op(MOV, NO.all(), &[v(3).read()])
        .op(MOV, SIZE.all(), &[VALUE.read()]);
    let program = (0..4).fold(program, |program, lane| {
        program
            .bare(IFC | LESS, &[VALUE.lane(lane), c(9).lane(0)])
            .op(MOV, SIZE.write(1 << lane), &[VALUE.read().negated()])
            .bare(ENDIF, &[])
    });
    let program = choose(program, EQUAL, &[VALUE.read(), SIZE.read()], ot(0));
    let results = |vertex: &[Lanes]| [pick(|x| x.eq(&x.abs()), vertex[1], [vertex[2], vertex[3]])];
    Row {
        name: "if-size",
        shader: Shader::Vertex(program),
        cases: vec![per_vertex(Inputs::points(1), results)],
    }
}

/// `c[aL]` in rounds the draw counts, where some of the rows are definitions.
///
/// Only the last round counts. As a `switch` between the definitions and the
/// uploaded rows, which Apple's front end makes out of three comparisons,
/// Metal takes a definition for every row. The lowering selects instead.
/// FB26189459.
fn switch_in_loop() -> Row {
    const DEFINED: [i8; 3] = [1, 3, 5];
    const DEFINITION: Lanes = [0.5, 0.25, -1.0, 3.0];
    let program = DEFINED.iter().fold(Program::vertex(2), |program, &row| {
        program.define(row.unsigned_abs().into(), DEFINITION)
    });
    let program = vertex(program)
        .op(MOV, r(0).all(), &[v(1).read()])
        .bare(LOOP, &[AL.read(), int(3).read()])
        .op(MOV, r(0).all(), &[c(0).counted()])
        .bare(ENDLOOP, &[])
        .op(MOV, ot(0).all(), &[r(0).read()]);
    let cases = [(2, 2, 2), (3, 0, 1), (5, 2, 1), (3, 8, -1), (4, 0, 1)].map(
        |(count, first, step): (i8, i8, i8)| {
            let mut inputs = Inputs::points(1);
            let row = |row: i8| {
                let row = f32::from(row);
                [row + 8.0, 2.0 * row, -row, 1.0]
            };
            for index in 0..10_i8 {
                inputs.set(index.unsigned_abs().into(), row(index));
            }
            inputs.ints[3] = [count, first, step, 0].map(i32::from);
            let last = first + (count - 1) * step;
            let row = if DEFINED.contains(&last) {
                DEFINITION
            } else {
                row(last)
            };
            per_vertex(inputs, |_| [row])
        },
    );
    Row {
        name: "switch-in-loop",
        shader: Shader::Vertex(program),
        cases: cases.into(),
    }
}

/// Two loops of rounds the draw counts, behind a condition on a constant.
///
/// Metal's compiler crashes on them; FB26189482.
fn crashing_loop() -> Row {
    let program = Program::pixel_2_x()
        .op(MOV, r(1).all(), &[c(7).read()])
        .op(MOV, r(2).all(), &[c(8).read()])
        .op(MOV, r(3).all(), &[c(9).read()])
        .op(
            SETP | GREATER,
            P0.all(),
            &[r(1).swizzle([2, 1, 3, 0]), r(1).read()],
        )
        .bare(IF, &[boolean(4).read()])
        .bare(REP, &[int(5).read()])
        .op(MOV, r(3).write(0b0100), &[c(2).read()])
        .op(
            SETP | GREATER,
            P0.write(0b1010),
            &[r(1).swizzle([2, 1, 3, 0]), r(1).read()],
        )
        .op(MOV, r(1).write(0b1011), &[c(6).read()])
        .bare(ENDREP, &[])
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
        .op(MOV, oc(1).all(), &[r(3).read()]);
    let case = |bools, results: [Lanes; 2]| {
        let mut inputs = Inputs::new(1);
        for (index, row) in [
            (1, [10.0, 20.0, 30.0, 40.0]),
            (2, [0.0, 0.0, 5.0, 0.0]),
            (5, [9.0; 4]),
            (6, [3.0, 1.0, 0.0, 2.0]),
            (7, [4.0, 3.0, 2.0, 1.0]),
            (8, [11.0, 12.0, 13.0, 14.0]),
            (9, [15.0, 16.0, 17.0, 18.0]),
        ] {
            inputs.set(index, row);
        }
        inputs.ints[5] = [2, 0, 0, 0];
        inputs.ints[14] = [2, 0, 0, 0];
        inputs.bools = bools;
        everywhere(inputs, &results)
    };
    // The predicate is (2 > 4, 3 > 3, 1 > 2, 4 > 1), and its last lane 3 > 2 in the second round.
    let skipped = [[11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 40.0]];
    let taken = [[16.0, 16.0, 5.0, 5.0], [3.0, 1.0, 2.0, 40.0]];
    Row {
        name: "compiler-crash",
        shader: Shader::Pixel(program, targets(2)),
        cases: vec![case(0, skipped), case(1 << 4, taken)],
    }
}

/// Three rounds that move the address register by constants and compare the count with others.
///
/// Written out they are right, as a loop they are not; FB26189472.
fn table_walk(name: &'static str, is_loop: bool) -> Row {
    /// The first row of the table; the address register is within it.
    const TABLE: u8 = 4;
    /// The first of four rows that hold their number, which shows the address register.
    const NUMBERS: u8 = 30;
    const ZERO: Reg = c(20);
    const ONE: Reg = c(21);
    let [count, moved] = [r(2), r(3)];
    let [table, numbers] = [TABLE, NUMBERS].map(|row| c(row.into()));
    let program = vertex(Program::vertex_2_x())
        .define(20, [0.0; 4])
        .define(21, [1.0; 4])
        .define_int(12, [3, 0, i32::from(is_loop), 0])
        .op(MOV, r(1).all(), &[v(1).read()])
        .op(MOV, count.all(), &[ZERO.read()])
        .op(MOVA, a(0).all(), &[ZERO.read()]);
    let (program, end) = if is_loop {
        let program = program.bare(LOOP, &[AL.read(), int(12).read()]);
        (program, ENDLOOP)
    } else {
        (program.bare(REP, &[int(12).read()]), ENDREP)
    };
    // Lanes y and z of the predicate choose what goes to the same lanes of a0.
    let [limits, chosen, next] = [0, 2, 3].map(|lane| table.relative(a(0), lane));
    let program = program
        .op(SETP | LESS_EQUAL, P0.all(), &[count.read(), limits])
        .op(MOV, moved.all(), &[ZERO.read()])
        .op_if(P0.read(), MOV, moved.write(0b0110), &[chosen])
        .op(MOVA, a(0).write(0b0110), &[moved.read()])
        .op(MOVA, a(0).write(0b1001), &[next])
        .op(ADD, count.all(), &[count.read(), ONE.read()])
        .bare(end, &[])
        .op_if(P0.read(), MOV, r(1).all(), &[ONE.read()])
        .op(MOV, ot(0).all(), &[r(1).read()]);
    let program = (0..4).fold(program, |program, lane| {
        let number = numbers.relative(a(0), lane);
        program.op(MOV, r(4).write(1 << lane), &[number])
    });
    let program = program.op(MOV, ot(1).all(), &[r(4).read()]);
    let cases = (0..8_u8).map(|seed| {
        let table = [0, 1, 2, 3_u8]
            .map(|row| [0, 1, 2, 3].map(|lane: u8| (seed * 11 + row * 23 + lane * 7 + 5) % 13 % 4));
        let mut inputs = Inputs::points(1);
        for (row, lanes) in (usize::from(TABLE)..).zip(table) {
            inputs.set(row, lanes.map(f32::from));
        }
        for number in 0..4_u8 {
            inputs.set((NUMBERS + number).into(), [number.into(); 4]);
        }
        let mut address = [0_u8; 4];
        let mut holds = [false; 4];
        for round in 0..3 {
            let row = |lane: usize| table[usize::from(address[lane])];
            let (limits, chosen, next) = (row(0), row(2), row(3));
            holds = limits.map(|limit| round <= limit);
            let lane = |lane: usize| if holds[lane] { chosen[lane] } else { 0 };
            address = [next[0], lane(1), lane(2), next[3]];
        }
        per_vertex(inputs, |vertex| {
            let lanes = [0, 1, 2, 3].map(|lane| if holds[lane] { 1.0 } else { vertex[1][lane] });
            [lanes, address.map(f32::from)]
        })
    });
    Row {
        name,
        shader: Shader::Vertex(program),
        cases: cases.collect(),
    }
}

/// A texel behind which a loop without a result breaks where the draw decides.
///
/// Metal drops the loop, and then reads every row of the texture at the first.
/// `count` is `i4`, which the shader defines, or the uploaded `i5`. FB26189477.
fn unused_loop(name: &'static str, count: u32) -> Row {
    let program = Program::pixel_2_x()
        .define(9, [0.0; 4])
        .define_int(4, [2, 0, 0, 0])
        .sampler(0, TextureType::Texture2D)
        .declare(DeclUsage::Position, 0, a(0).all())
        .declare(DeclUsage::Position, 0, v(0).all())
        .op(MOV, r(0).all(), &[a(0).read()])
        .op(MOV, r(2).all(), &[c(9).read()])
        .op(SETP | GREATER, P0.all(), &[v(0).read(), c(9).read()])
        .op(TEXKILL, r(0).all(), &[])
        .op(TEXLD, r(1).all(), &[r(0).read(), s(0).read()])
        .bare(IFC | LESS, &[r(0).lane(0), c(9).lane(0)])
        .op(
            TEXLDD,
            r(1).all(),
            &[r(0).read(), s(0).read(), r(0).read(), r(0).read()],
        )
        .bare(ENDIF, &[])
        .bare(REP, &[int(count).read()])
        .op(ADD, r(2).all(), &[r(2).read(), r(0).read()])
        .bare(BREAKP, &[P0.lane(0)])
        .bare(ENDREP, &[])
        .op(MOV, oc(0).all(), &[r(1).read()]);
    let variant = VariantKey {
        flags: VariantFlags::POINT_SPRITE,
        ..VariantKey::default()
    };
    let cases = [0.25, -0.25].map(|color| {
        let mut inputs = Inputs::new(2);
        inputs.set_color(0, [color; 4]);
        inputs.ints[5] = [2, 0, 0, 0];
        // The sprite covers the target, two pixels to a texel along x and four along y.
        let texels = (0..SIDE * SIDE).map(|at| [at % SIDE / 2, at / SIDE / 4]);
        let texels = texels.map(|place| Image::varied_texel(place, 0)).collect();
        Case {
            inputs,
            expected: vec![texels],
        }
    });
    Row {
        name,
        shader: Shader::Pixel(program, variant),
        cases: cases.into(),
    }
}

/// Zero to the power of the negative of a zero the compiler knows, which is one.
fn power_of_zero() -> Row {
    let exponent = c(6).lane(0).negated();
    let program = Program::pixel_2_x()
        .define(6, [0.0; 4])
        .op(MOV, r(0).all(), &[c(2).read()]);
    let program = (0..4).fold(program, |program, lane| {
        program.op(POW, r(1).write(1 << lane), &[r(0).lane(lane), exponent])
    });
    let mut inputs = Inputs::new(1);
    inputs.set(2, [0.0, -0.0, 2.0, -3.0]);
    Row {
        name: "pow",
        shader: Shader::Pixel(program.op(MOV, oc(0).all(), &[r(1).read()]), targets(1)),
        cases: vec![everywhere(inputs, &[[1.0; 4]])],
    }
}

/// What needs the slope of a constant, in a branch that splits quads and ends some of their pixels.
///
/// `take` writes `r2`, which is `inside` in the pixels that are left. Metal
/// loads a constant for the pixels in the branch only, and takes the number
/// of a neighbour from what else is in its register. No output of the vertex
/// stage is behind `v5`, so it is a constant zero. The first `texkill` ends no
/// pixel, but without it Metal gets the slope of `v5` right.
fn constant_slope(
    name: &'static str,
    inside: Lanes,
    take: impl Fn(Program, Dst) -> Program,
) -> Row {
    const OUTSIDE: Lanes = [1.0; 4];
    let [place, distance, taken, result] = [r(0), r(1), r(2), r(3)];
    let program = Program::pixel(3)
        .define(7, [-0.25; 4])
        .declare(DeclUsage::Texcoord, 0, v(0).all())
        .declare(DeclUsage::Normal, 0, v(5).all())
        .sampler(0, TextureType::Texture2D)
        .op(MOV, place.all(), &[v(0).read()])
        .op(ADD, distance.all(), &[place.lane(0), c(7).read()])
        .op(EXP, result.all(), &[v(5).lane(0)])
        .bare(IFC | LESS, &[place.lane(0), place.lane(1)])
        .op(TEXKILL, v(0).all(), &[])
        .op(TEXKILL, distance.all(), &[]);
    let program = take(program, taken.all())
        .op(MOV, result.all(), &[taken.read()])
        .bare(ENDIF, &[])
        .op(MOV, oc(0).all(), &[result.read()]);
    let variant = VariantKey {
        flags: VariantFlags::POINT_SPRITE,
        ..VariantKey::default()
    };
    let pixels = (0..SIDE * SIDE).map(|at| match [at % SIDE, at / SIDE] {
        [x, y] if x >= y => OUTSIDE,
        [x, _] if x < SIDE / 4 => [f32::NAN; 4],
        _ => inside,
    });
    let mut inputs = Inputs::new(1);
    inputs.image = Image::Flat;
    inputs.set(6, [2.5 / 8.0, 2.5 / 4.0, 0.0, 1.0]);
    inputs.set(8, [0.0; 4]);
    Row {
        name,
        shader: Shader::Pixel(program, variant),
        cases: vec![Case {
            inputs,
            expected: vec![pixels.collect()],
        }],
    }
}

/// The rows D3D9 has no such shader for.
///
/// In code only some pixels run it takes the slope of an input or a constant,
/// but not of a temporary register.
const SLOPES_OF_TEMPORARIES: [&str; 6] = [
    "slope-copied",
    "slope-computed",
    "sample-copied",
    "sample-copied-bias",
    "sample-computed",
    "sample-other-lanes",
];

/// Writes what is the same in every pixel and names the register that has it.
type Constant = fn(Program) -> (Program, Reg);

/// The register with what a shader made of its constants.
const MADE: Reg = r(4);

/// The uploaded constant in another register.
fn copied(program: Program) -> (Program, Reg) {
    (program.op(MOV, MADE.all(), &[c(6).read()]), MADE)
}

/// The uploaded constant as the sum of two, the second of which is zero.
fn computed(program: Program) -> (Program, Reg) {
    let sum = [c(6).read(), c(8).read()];
    (program.op(ADD, MADE.all(), &sum), MADE)
}

/// The uploaded constant in the lanes of a 2D coordinate, and an input in the others.
fn beside_an_input(program: Program) -> (Program, Reg) {
    let (program, made) = copied(program);
    let program = program.op(MOV, made.write(0b1100), &[v(0).swizzle([0, 1, 0, 1])]);
    (program, made)
}

/// `dsx` of what is the same in every pixel is zero.
fn slope_of_a_constant(name: &'static str, constant: Constant) -> Row {
    constant_slope(name, [0.0; 4], |program, to| {
        let (program, constant) = constant(program);
        program.op(DSX, to, &[constant.read()])
    })
}

/// A sample at a constant is of the finest level, whatever its bias.
fn sample_at_a_constant(name: &'static str, opcode: u32, constant: Constant) -> Row {
    constant_slope(name, [2.0, 2.0, 7.0, 0.0], |program, to| {
        let (program, constant) = constant(program);
        program.op(opcode, to, &[constant.read(), s(0).read()])
    })
}

/// What the lowering draws for a case, in the order of [`Case::expected`].
fn drawn(shader: &Shader, case: &Case) -> Vec<Vec<Lanes>> {
    match shader {
        Shader::Vertex(program) => {
            scene::coordinates(&program.parse(), &case.inputs, case.expected.len())
        }
        Shader::Pixel(program, variant) => {
            let mut emitter = Emitter::new();
            let program = program.parse();
            let result = scene::compare_pixel(&mut emitter, &program, *variant, &case.inputs);
            result.expect("AIR").air
        }
    }
}

/// Draw a case and name the first result that is not the expected one.
fn check(shader: &Shader, case: &Case) -> Result<(), String> {
    let results = drawn(shader, case);
    let compared = results.iter().take(case.expected.len());
    let lanes = compared.flatten().flatten();
    let (apart, judged): (Vec<f32>, Vec<f32>) = lanes.partition(|&&lane| is_apart(lane));
    note("a workaround", judged.len(), apart.len());
    for (number, (drawn, expected)) in results.iter().zip(&case.expected).enumerate() {
        for (place, (drawn, expected)) in drawn.iter().zip(expected).enumerate() {
            let is_right = drawn.iter().zip(expected).all(|(&drawn, &expected)| {
                expected.is_nan() || drawn != CLEAR && is_close(drawn, expected)
            });
            if !is_right {
                return Err(format!(
                    "result {number} of {place}: {drawn:?}, not {expected:?}"
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn the_lowering_avoids_every_fault() {
    let mut wrong = Vec::new();
    for row in rows() {
        let is_refused = SLOPES_OF_TEMPORARIES.contains(&row.name);
        let refusal = is_refused.then_some("instructions with r# as source cannot be used inside");
        for (number, case) in row.cases.iter().enumerate() {
            let result = (0..DRAWS).try_for_each(|_| {
                let check = || {
                    let mut result = Ok(());
                    scene::refused(refusal, || result = check(&row.shader, case));
                    result
                };
                catch_unwind(AssertUnwindSafe(check))
                    .unwrap_or_else(|_| Err("no pipeline or no draw".to_owned()))
            });
            if let Err(what) = result {
                wrong.push(format!("{} {number}, {what}", row.name));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
