//! Derivatives of inputs in code only some pixels of a quad run.
//!
//! D3D9 permits them there and does not say what they are. The project takes
//! those of the whole quad, as WARP does for a sample. The tests compute them
//! from the coordinate of all four pixels, and draw the same instruction where
//! every pixel runs it. The MSL twin takes them where Metal leaves them
//! undefined, so it is no reference here.
//!
//! A sample with gradients can have another level than an implicit one, see
//! [`with_gradients`], so [`check`] compares only two of a kind.

use super::{
    program::{
        ADD, BIASED, BREAKC, CALL, DSX, DSY, Dst, ELSE, ENDIF, ENDREP, GREATER, IF, IFC, LABEL,
        LESS, MOV, MUL, P0, PROJECTED, RCP, REP, RET, SETP, TEXKILL, TEXLD, TEXLDD, VPOS, a,
        boolean, int, label, r, s,
    },
    *,
};
use crate::dxso::{
    TextureType, VariantFlags,
    air::tests::{disassembly::Module, image::Image},
};

mod inner;
mod position;

/// Pixels of a row of the target, and of a quad.
const WIDTH: usize = 16;
const QUAD: usize = 2;
/// Width and height of the texture at the top level, and its levels.
const SIZE: [f32; 2] = [8.0, 4.0];
const LEVELS: u8 = 3;
/// How far a coordinate stays from the next texel.
const MARGIN: f32 = 0.05;
/// How far a level stays from the next one.
///
/// The hardware estimates the length of a slope, and was up to 0.41 of a
/// level away from the exact one in 30000 samples outside a block.
const LEVEL_MARGIN: f32 = 0.45;

/// The differences of a coordinate between the pixels of a quad, per row and per column.
type Quad = [[[f32; 4]; 2]; 2];

/// Three outputs: the result, the coordinate, and one where the pixel ran the instruction.
fn targets() -> VariantKey {
    VariantKey {
        color_out_mask: 0b111,
        ..VariantKey::default()
    }
}

/// The constants of the tests: `c0` zero, `c1` one, `b0` true, `b1` false, `i3` three rounds.
fn inputs(seed: u64) -> Inputs {
    let mut inputs = Inputs::new(seed);
    inputs.set(0, [0.0; 4]);
    inputs.set(1, [1.0; 4]);
    inputs.bools = 1;
    inputs.ints[3] = [3, 0, 0, 0];
    inputs
}

/// The code around an instruction under test.
type Around = fn(Program, &dyn Fn(Program) -> Program) -> Program;

/// `v0.x < v0.y`, which differs between the pixels of some quads.
const VARYING: [Src; 2] = [v(0).lane(0), v(0).lane(1)];

/// `c0.x < c1.x`, which holds.
const CONSTANTS: [Src; 2] = [c(0).lane(0), c(1).lane(0)];
/// The same of constants [`with_defined`] defines.
const DEFINED: [Src; 2] = [c(30).lane(0), c(31).lane(0)];

fn with_defined(program: Program) -> Program {
    program.define(30, [0.0; 4]).define(31, [1.0; 4])
}

/// Code that only some pixels of a quad run.
const UNEVEN: [(&str, Around); 11] = [
    ("if", |p, body| {
        body(p.bare(IFC | LESS, &VARYING)).bare(ENDIF, &[])
    }),
    ("else", |p, body| {
        body(p.bare(IFC | LESS, &VARYING).bare(ELSE, &[])).bare(ENDIF, &[])
    }),
    ("a predicate", |p, body| {
        let p = p.op(SETP | GREATER, P0.all(), &[v(0).read(), v(2).read()]);
        body(p.bare(IF, &[P0.lane(0)])).bare(ENDIF, &[])
    }),
    ("a uniform side in a varying one", |p, body| {
        let p = p.bare(IFC | LESS, &VARYING).bare(IF, &[boolean(0).read()]);
        body(p).bare(ENDIF, &[]).bare(ENDIF, &[])
    }),
    ("the round behind a break", |p, body| {
        body(p.bare(REP, &[int(3).read()]))
            .bare(BREAKC | LESS, &VARYING)
            .bare(ENDREP, &[])
    }),
    ("behind a break", |p, body| {
        body(p.bare(REP, &[int(3).read()]).bare(BREAKC | LESS, &VARYING)).bare(ENDREP, &[])
    }),
    ("a value of a varying side", |p, body| {
        let p = p
            .op(MOV, r(5).all(), &[c(0).read()])
            .bare(IFC | LESS, &VARYING)
            .op(MOV, r(5).all(), &[c(1).read()])
            .bare(ENDIF, &[]);
        body(p.bare(IFC | GREATER, &[r(5).lane(0), c(0).lane(0)])).bare(ENDIF, &[])
    }),
    ("a varying value of a uniform side", |p, body| {
        let p = p
            .op(MOV, r(5).all(), &[c(0).read()])
            .bare(IF, &[boolean(0).read()])
            .op(MOV, r(5).all(), &[v(0).read()])
            .bare(ENDIF, &[]);
        body(p.bare(IFC | GREATER, &[r(5).lane(0), c(0).lane(0)])).bare(ENDIF, &[])
    }),
    ("behind an uneven break of constants", |p, body| {
        let p = with_defined(p).bare(REP, &[int(3).read()]);
        let p = p.bare(IFC | LESS, &VARYING);
        let p = p.bare(BREAKC | LESS, &DEFINED).bare(ENDIF, &[]);
        body(p).bare(ENDREP, &[])
    }),
    ("behind a nested break of constants", |p, body| {
        let p = p.bare(REP, &[int(3).read()]).bare(IFC | LESS, &VARYING);
        let p = p.bare(IF, &[boolean(0).read()]).bare(ENDIF, &[]);
        let p = p.bare(IF, &[boolean(0).read()]);
        let p = p.bare(BREAKC | LESS, &CONSTANTS);
        let p = p.bare(ENDIF, &[]).bare(ENDIF, &[]);
        body(p).bare(ENDREP, &[])
    }),
    ("a loop in a varying side", |p, body| {
        let p = p.bare(IFC | LESS, &VARYING).bare(REP, &[int(3).read()]);
        body(p).bare(ENDREP, &[]).bare(ENDIF, &[])
    }),
];

/// Code all pixels run or none.
const EVEN: [(&str, Around); 9] = [
    ("no block", |p, body| body(p)),
    ("a boolean", |p, body| {
        body(p.bare(IF, &[boolean(0).read()])).bare(ENDIF, &[])
    }),
    ("constants", |p, body| {
        body(p.bare(IFC | LESS, &[c(0).lane(0), c(1).lane(0)])).bare(ENDIF, &[])
    }),
    ("a predicate of constants", |p, body| {
        let p = p.op(SETP | LESS, P0.all(), &[c(0).read(), c(1).read()]);
        body(p.bare(IF, &[P0.lane(0)])).bare(ENDIF, &[])
    }),
    ("a value of a uniform side", |p, body| {
        let p = p
            .op(MOV, r(5).all(), &[c(0).read()])
            .bare(IF, &[boolean(0).read()])
            .op(ADD, r(5).all(), &[c(1).read(), c(1).read()])
            .bare(ENDIF, &[]);
        body(p.bare(IFC | GREATER, &[r(5).lane(0), c(0).lane(0)])).bare(ENDIF, &[])
    }),
    ("a loop", |p, body| {
        body(p.bare(REP, &[int(3).read()])).bare(ENDREP, &[])
    }),
    ("a loop that constants end", |p, body| {
        body(p.bare(REP, &[int(3).read()]))
            .bare(BREAKC | LESS, &CONSTANTS)
            .bare(ENDREP, &[])
    }),
    ("a loop that constants end in a uniform side", |p, body| {
        let p = body(p.bare(REP, &[int(3).read()])).bare(IF, &[boolean(0).read()]);
        p.bare(BREAKC | LESS, &CONSTANTS)
            .bare(ENDIF, &[])
            .bare(ENDREP, &[])
    }),
    (
        "a loop that constants end behind a varying side",
        |p, body| {
            let p = body(p.bare(REP, &[int(3).read()]))
                .bare(IFC | LESS, &VARYING)
                .bare(ENDIF, &[]);
            p.bare(BREAKC | LESS, &CONSTANTS).bare(ENDREP, &[])
        },
    ),
];

/// An instruction in the code of `around`, with its result and who ran it.
///
/// The `texkill` ends no pixel. It keeps Metal's compiler from moving the
/// instruction to where every pixel runs.
fn shader(start: Program, around: Around, opcode: u32, operand: Src) -> Program {
    let sources = [operand, s(0).read()];
    let count = if opcode & 0xFFFF == TEXLD { 2 } else { 1 };
    let start = start
        .op(MOV, r(0).all(), &[c(0).read()])
        .op(MOV, r(3).all(), &[c(0).read()]);
    around(start, &|program| {
        program
            .op(MOV, r(1).all(), &[c(1).read()])
            .op(TEXKILL, r(1).all(), &[])
            .op(opcode, r(0).all(), &sources[..count])
            .op(MOV, r(3).all(), &[c(1).read()])
    })
    .op(MOV, oc(0).all(), &[r(0).read()])
    .op(MOV, oc(2).all(), &[r(3).read()])
}

/// The instruction where every pixel runs it, with its coordinate in a target.
///
/// A shader under test does not show the coordinate: Metal's compiler gives an
/// input that is read outside the block to every pixel, and then a derivative
/// inside comes out right by chance.
///
/// The level of a sample is implicit here, as in code all pixels run.
fn everywhere(start: Program, opcode: u32, operand: Src) -> Program {
    let program = shader(start, |program, body| body(program), opcode, operand);
    quotient(program, opcode, operand).op(MOV, oc(1).all(), &[r(4).read()])
}

/// The coordinate of an instruction in `r4`, divided if the instruction divides it.
fn quotient(program: Program, opcode: u32, operand: Src) -> Program {
    let program = program.op(MOV, r(4).all(), &[operand]);
    if opcode & PROJECTED == 0 {
        return program;
    }
    program
        .op(RCP, r(5).all(), &[r(4).lane(3)])
        .op(MUL, r(4).all(), &[r(4).read(), r(5).read()])
}

/// As [`everywhere`], for a sample with the derivatives of its coordinate as gradients.
///
/// That is what code only some pixels run gets. The implicit level may be up to
/// about half a level coarser than the one from gradients, since a GPU may take
/// another length of the slope for it.
fn with_gradients(start: Program, opcode: u32, operand: Src) -> Program {
    let program = quotient(start, opcode, operand);
    let sources = [r(4), s(0), r(5), r(6)].map(program::Reg::read);
    program
        .op(DSX, r(5).all(), &[r(4).read()])
        .op(DSY, r(6).all(), &[r(4).read()])
        .op(TEXLDD, r(0).all(), &sources)
        .op(MOV, oc(0).all(), &[r(0).read()])
        .op(MOV, oc(1).all(), &[r(4).read()])
}

/// The differences of the coordinate in the quad at a corner.
fn differences(coordinates: &[[f32; 4]], [x, y]: [usize; 2]) -> Quad {
    let at = |column: usize, row: usize| coordinates[(y + row) * WIDTH + x + column];
    let minus = |a: [f32; 4], b: [f32; 4]| [0, 1, 2, 3].map(|lane| a[lane] - b[lane]);
    [
        [0, 1].map(|row| minus(at(1, row), at(0, row))),
        [0, 1].map(|column| minus(at(column, 1), at(column, 0))),
    ]
}

/// The level of a quad, whichever row and column of it are compared.
///
/// `None` where they do not agree, or are too close to another level to tell.
fn level([rows, columns]: &Quad) -> Option<u8> {
    let last = f32::from(LEVELS - 1);
    let length = |slope: &[f32; 4]| (slope[0] * SIZE[0]).hypot(slope[1] * SIZE[1]);
    let exact = |[row, column]: [usize; 2]| length(&rows[row]).max(length(&columns[column])).log2();
    let choices = [[0, 0], [0, 1], [1, 0], [1, 1]].map(exact);
    (0..LEVELS).find(|&level| {
        let level = f32::from(level);
        choices.iter().all(|&exact| {
            let is_above = level == 0.0 || exact > level - 0.5 + LEVEL_MARGIN;
            is_above && (level >= last || exact < level + 0.5 - LEVEL_MARGIN)
        })
    })
}

/// The texel of a level at a coordinate; `None` close to the edge of one.
fn texel(coordinate: [f32; 4], level: u8) -> Option<[f32; 4]> {
    let mut at = [0; 2];
    for ((at, coordinate), size) in at.iter_mut().zip(coordinate).zip(SIZE) {
        let size = (size / f32::from(1_u8 << level)).max(1.0);
        let place = coordinate.rem_euclid(1.0) * size;
        if (place - place.round()).abs() < MARGIN {
            return None;
        }
        *at = (0..8_u8).rfind(|&texel| f32::from(texel) < place)?.into();
    }
    Some(Image::varied_texel(at, level.into()))
}

/// What an instruction gives for a pixel by D3D9: one of the results listed.
///
/// `None` where rounding decides.
type Expected = fn(coordinate: [f32; 4], quad: &Quad) -> Option<[[f32; 4]; 2]>;

const SAMPLE: Expected = |coordinate, quad| Some([texel(coordinate, level(quad)?)?; 2]);

fn draw(name: &str, program: &DxsoProgram, inputs: &Inputs) -> Pixels {
    let result = scene::compare_pixel(&mut Emitter::new(), program, targets(), inputs);
    let comparison = result.unwrap_or_else(|error| panic!("{name}: {error:?}"));
    comparison.air
}

/// Draw `program` with several inputs and check every pixel that ran the instruction.
///
/// It has the result of `whole`, where all pixels run it, and the expected
/// one where that is known. Fail unless enough of the pixels share a quad with
/// one that did not run it.
///
/// Both name derivatives or neither does. The assertion finds a mix on a GPU
/// where the two kinds of level agree too.
fn check(name: &str, [program, whole]: [&Program; 2], expected: Expected, needs_split: bool) {
    let [takes_slopes, whole_takes_slopes] =
        [program, whole].map(|program| gradients(program, targets()) > 0);
    assert_eq!(takes_slopes, whole_takes_slopes, "{name}: two of a kind");
    let [program, whole] = [program, whole].map(Program::parse);
    let mut split = 0;
    let mut known = 0;
    for seed in 1..13 {
        let inputs = inputs(seed);
        let [pixels, whole] = [&program, &whole].map(|program| draw(name, program, &inputs));
        let ran = |at: usize| pixels[2][at][0] > 0.5;
        for at in (0..WIDTH * WIDTH).filter(|&at| ran(at)) {
            let corner = [at % WIDTH, at / WIDTH].map(|place| place / QUAD * QUAD);
            let result = pixels[0][at];
            let is_close = |allowed: &[f32; 4]| {
                let mut lanes = result.iter().zip(allowed);
                lanes.all(|(a, b)| (a - b).abs() <= 1e-3 * b.abs().max(1.0))
            };
            assert!(
                is_close(&whole[0][at]),
                "{name}, seed {seed}, pixel {at}: {result:?}, {:?} outside a block",
                whole[0][at]
            );
            let first = corner[1] * WIDTH + corner[0];
            let is_whole = [0, 1, WIDTH, WIDTH + 1]
                .iter()
                .all(|step| ran(first + step));
            split += usize::from(!is_whole);
            // The triangles meet in the quads of one diagonal.
            let diagonal = corner[0] + corner[1];
            if diagonal == WIDTH - QUAD {
                continue;
            }
            let quad = differences(&whole[1], corner);
            if let Some(allowed) = expected(whole[1][at], &quad) {
                assert!(
                    allowed.iter().any(is_close),
                    "{name}, seed {seed}, pixel {at}: {result:?}, not one of {allowed:?}"
                );
                known += 1;
            }
        }
    }
    assert!(known > 100, "{name}: {known} known pixels");
    assert!(
        split > 50 || !needs_split,
        "{name}: {split} of a split quad"
    );
}

/// The reference for an instruction in code that splits quads.
fn whole_of_uneven(start: Program, opcode: u32, operand: Src) -> Program {
    if opcode & 0xFFFF == TEXLD {
        with_gradients(start, opcode, operand)
    } else {
        everywhere(start, opcode, operand)
    }
}

/// Check an instruction with each code around it that splits quads.
fn check_uneven(opcode: u32, operand: Src, expected: Expected) {
    let whole = whole_of_uneven(start(), opcode, operand);
    for (name, around) in UNEVEN {
        let program = shader(start(), around, opcode, operand);
        let needs_split = name != "the round behind a break";
        check(name, [&program, &whole], expected, needs_split);
    }
}

fn start() -> Program {
    pixel_with_inputs().sampler(0, TextureType::Texture2D)
}

#[test]
fn a_sample_has_the_level_of_the_whole_quad() {
    check_uneven(TEXLD, v(1).read(), SAMPLE);
    check_uneven(TEXLD, v(3).swizzle([1, 0, 2, 3]), SAMPLE);
}

#[test]
fn a_projected_sample_has_the_level_of_its_quotient() {
    check_uneven(TEXLD | PROJECTED, v(1).read(), SAMPLE);
}

#[test]
fn dsx_is_that_of_the_whole_quad() {
    check_uneven(DSX, v(1).read(), |_, [rows, _]| Some(*rows));
}

#[test]
fn dsy_is_that_of_the_whole_quad() {
    check_uneven(DSY, v(1).read(), |_, [_, columns]| Some(*columns));
}

#[test]
fn those_of_a_negated_input_are_negated() {
    let input = v(1).read().negated();
    check_uneven(DSX, input, |_, [rows, _]| Some(*rows));
    check_uneven(DSY, input, |_, [_, columns]| Some(*columns));
}

/// The place of a pixel grows by one along its axis.
#[test]
fn those_of_the_position_are_constant() {
    let start = || start().declare_raster(VPOS);
    let place = VPOS.swizzle([0, 1, 1, 0]);
    for (name, around) in UNEVEN {
        for (opcode, slope) in [(DSX, [1.0, 0.0, 0.0, 1.0]), (DSY, [0.0, 1.0, 1.0, 0.0])] {
            for (operand, sign) in [(place, 1.0), (place.negated(), -1.0)] {
                let program = shader(start(), around, opcode, operand).parse();
                let pixels = draw(name, &program, &inputs(1));
                let mut ran = 0;
                for (result, flag) in pixels[0].iter().zip(&pixels[2]) {
                    if flag[0] > 0.5 {
                        assert_eq!(*result, slope.map(|slope| slope * sign), "{name}");
                        ran += 1;
                    }
                }
                assert!(ran > 20, "{name}: {ran} pixels");
            }
        }
    }
}

/// How many derivatives Metal takes for an instruction with the place of the pixel in a block.
fn of_the_place(opcode: u32, target: Dst, operand: Src) -> usize {
    let program = start()
        .declare_raster(VPOS)
        .op(MOV, r(0).all(), &[c(0).read()]);
    let sources = [operand, s(0).read()];
    let count = if opcode == TEXLD { 2 } else { 1 };
    let program = program
        .bare(IFC | LESS, &VARYING)
        .op(opcode, target, &sources[..count])
        .bare(ENDIF, &[])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    gradients(&program, targets())
}

/// The lanes behind the place hold the depth, which has the slope of the triangle.
#[test]
fn the_depth_behind_the_place_is_no_constant() {
    let cases = [
        ("the place", DSX, r(0).write(0b0011), VPOS.read(), 0),
        ("the depth", DSX, r(0).write(0b0100), VPOS.read(), 1),
        ("the depth in x", DSY, r(0).write(0b0001), VPOS.lane(2), 1),
        ("the last lane", DSY, r(0).write(0b0001), VPOS.lane(3), 1),
        ("a texel at the place", TEXLD, r(0).all(), VPOS.read(), 1),
        ("a texel at the depth", TEXLD, r(0).all(), VPOS.lane(2), 0),
    ];
    for (name, opcode, target, operand, expected) in cases {
        let count = of_the_place(opcode, target, operand);
        assert_eq!(count, expected, "{name}");
    }
}

/// Model 2 names the coordinates `t0` to `t7` and the colours `v0` and `v1`.
#[test]
fn the_inputs_of_model_2_have_theirs() {
    let start = || {
        let program = Program::pixel(2).sampler(0, TextureType::Texture2D);
        (0..4).fold(program, |program, index| {
            program.declare(DeclUsage::Position, 0, a(index).all())
        })
    };
    let around: Around =
        |p, body| body(p.bare(IFC | LESS, &[a(0).lane(0), a(0).lane(1)])).bare(ENDIF, &[]);
    let cases: [(&str, u32, Src, Expected); 3] = [
        ("texld of t1", TEXLD, a(1).read(), SAMPLE),
        ("dsx of t2", DSX, a(2).read(), |_, [rows, _]| Some(*rows)),
        ("dsx of v1", DSX, v(1).read(), |_, [rows, _]| Some(*rows)),
    ];
    for (name, opcode, operand, expected) in cases {
        let program = shader(start(), around, opcode, operand);
        let whole = whole_of_uneven(start(), opcode, operand);
        check(name, [&program, &whole], expected, true);
    }
}

/// A subroutine counts by the condition around its call.
#[test]
fn a_call_in_a_block_takes_the_condition_with_it() {
    let program = |condition: &[Src]| {
        let main = start()
            .op(MOV, r(0).all(), &[c(0).read()])
            .op(MOV, r(3).all(), &[c(0).read()])
            .bare(IFC | LESS, condition)
            .bare(CALL, &[label(0).read()])
            .bare(ENDIF, &[])
            .op(MOV, oc(0).all(), &[r(0).read()])
            .op(MOV, oc(2).all(), &[r(3).read()])
            .bare(RET, &[]);
        main.bare(LABEL, &[label(0).read()])
            .op(MOV, r(1).all(), &[c(1).read()])
            .op(TEXKILL, r(1).all(), &[])
            .op(TEXLD, r(0).all(), &[v(1).read(), s(0).read()])
            .op(MOV, r(3).all(), &[c(1).read()])
            .bare(RET, &[])
    };
    let whole = with_gradients(start(), TEXLD, v(1).read());
    check("a call", [&program(&VARYING), &whole], SAMPLE, true);
    let of_all = program(&CONSTANTS);
    assert_eq!(gradients(&of_all, targets()), 0, "a call for all pixels");
    let whole = everywhere(start(), TEXLD, v(1).read());
    check("a call for all pixels", [&of_all, &whole], SAMPLE, false);
}

/// A subroutine can leave the loop that calls it, for some pixels only.
///
/// An inner loop may have called it before, where it leaves only that one. Or
/// the `break` compares constants, and only some pixels make the call.
#[test]
fn a_break_in_a_subroutine_splits_the_loop() {
    let program = |calls_before: bool, is_even: bool| {
        let main = with_defined(start())
            .op(MOV, r(0).all(), &[c(0).read()])
            .op(MOV, r(3).all(), &[c(0).read()])
            .bare(REP, &[int(3).read()]);
        let main = if calls_before {
            main.bare(REP, &[int(3).read()])
                .bare(CALL, &[label(0).read()])
                .bare(ENDREP, &[])
        } else {
            main
        };
        let main = if is_even {
            main.bare(IFC | LESS, &VARYING)
                .bare(CALL, &[label(0).read()])
                .bare(ENDIF, &[])
        } else {
            main.bare(CALL, &[label(0).read()])
        };
        main.op(MOV, r(1).all(), &[c(1).read()])
            .op(TEXKILL, r(1).all(), &[])
            .op(TEXLD, r(0).all(), &[v(1).read(), s(0).read()])
            .op(MOV, r(3).all(), &[c(1).read()])
            .bare(ENDREP, &[])
            .op(MOV, oc(0).all(), &[r(0).read()])
            .op(MOV, oc(2).all(), &[r(3).read()])
            .bare(RET, &[])
            .bare(LABEL, &[label(0).read()])
            .bare(BREAKC | LESS, if is_even { &DEFINED } else { &VARYING })
            .bare(RET, &[])
    };
    let whole = with_gradients(start(), TEXLD, v(1).read());
    for (calls_before, is_even) in [(false, false), (true, false), (false, true)] {
        let name = format!("a break in a subroutine, {calls_before} {is_even}");
        let program = program(calls_before, is_even);
        check(&name, [&program, &whole], SAMPLE, true);
        assert!(gradients(&program, targets()) > 0, "{name}");
    }
}

/// The derivatives and the samples with gradients in the function of a shader.
fn gradients(program: &Program, variant: VariantKey) -> usize {
    let mut emitter = Emitter::new();
    let module = emitter.pixel(&program.parse(), variant).expect("AIR");
    let body = Module::new(module.bytes()).body();
    let is_one = |line: &&String| line.contains("air.dfd") || line.contains("_grad");
    body.iter().filter(is_one).count()
}

/// Where every pixel of a quad runs the sample, its level is implicit as before.
#[test]
fn a_uniform_condition_changes_nothing() {
    for opcode in [TEXLD, TEXLD | PROJECTED] {
        for (name, around) in EVEN {
            let program = shader(start(), around, opcode, v(1).read());
            assert_eq!(gradients(&program, targets()), 0, "{name}");
        }
        for (name, around) in UNEVEN {
            let program = shader(start(), around, opcode, v(1).read());
            assert!(gradients(&program, targets()) > 0, "{name}");
        }
    }
}

/// A coordinate whose last lane alone varies names the finest level only for a flat texture.
///
/// A cube and a volume read that lane, so their level stays implicit.
#[test]
fn a_coordinate_that_varies_in_its_last_lane_keeps_its_level() {
    let program = start()
        .op(MOV, r(2).all(), &[c(1).read()])
        .op(MOV, r(2).write(0b0100), &[v(1).read()])
        .op(MOV, r(0).all(), &[c(0).read()])
        .bare(IFC | LESS, &VARYING)
        .op(TEXLD, r(0).all(), &[r(2).read(), s(0).read()])
        .bare(ENDIF, &[])
        .op(MOV, oc(0).all(), &[r(0).read()])
        .parse();
    let flat = VariantKey::default();
    let cube = VariantKey {
        cube_sampler_mask: 1,
        ..flat
    };
    let volume = VariantKey {
        volume_sampler_mask: 1,
        ..flat
    };
    for (name, variant, is_finest) in [
        ("flat", flat, true),
        ("cube", cube, false),
        ("volume", volume, false),
    ] {
        let mut emitter = Emitter::new();
        let module = emitter.pixel(&program, variant).expect("AIR");
        let body = Module::new(module.bytes()).body();
        let mut lines = body.iter();
        let sample = lines.find(|line| line.contains("air.sample"));
        let sample = sample.expect("a sample");
        let has_level = sample.contains(", true, 0.0, 0.0, 0)");
        assert_eq!(has_level, is_finest, "{name}: {sample}");
    }
}

/// Metal's gradients give another level than a bias, a cube or a volume has.
#[test]
fn what_gradients_do_not_express_stays_implicit() {
    let around = UNEVEN[0].1;
    let plain = targets();
    let cube = VariantKey {
        cube_sampler_mask: 1,
        ..plain
    };
    let volume = VariantKey {
        volume_sampler_mask: 1,
        ..plain
    };
    let biased = VariantKey {
        flags: VariantFlags::LOD_BIAS,
        ..plain
    };
    let input = v(1).read();
    let shifted = v(1).swizzle([0, 1, 2, 2]);
    let cases: [(&str, u32, Src, VariantKey); 7] = [
        ("texldb", TEXLD | BIASED, input, plain),
        ("another divisor", TEXLD | PROJECTED, shifted, plain),
        ("a cube", TEXLD, input, cube),
        ("a volume", TEXLD, input, volume),
        ("a bias of the stage", TEXLD, input, biased),
        ("a temporary", TEXLD, r(4).read(), plain),
        ("an absolute value", TEXLD, input.modifier(11), plain),
    ];
    for (name, opcode, operand, variant) in cases {
        let program = shader(start(), around, opcode, operand);
        assert_eq!(gradients(&program, variant), 0, "{name}");
    }
}
