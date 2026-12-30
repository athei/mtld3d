//! Derivatives of inputs in code only some pixels of a quad run.
//!
//! D3D9 permits them there, and they are those of the whole quad. The tests
//! compute them from the coordinate of all four pixels, and draw the same
//! instruction where every pixel runs it. The MSL twin takes them where Metal
//! leaves them undefined, so it is no reference here.

use super::{
    program::{
        ADD, BIASED, BREAKC, CALL, DSX, DSY, ELSE, ENDIF, ENDREP, GREATER, IF, IFC, LABEL, LESS,
        MOV, MUL, P0, PROJECTED, RCP, REP, RET, SETP, TEXKILL, TEXLD, a, boolean, int, label, r, s,
    },
    *,
};
use crate::dxso::{
    TextureType, VariantFlags,
    air::tests::{disassembly::Module, metal::Image},
};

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

/// Code that only some pixels of a quad run.
const UNEVEN: [(&str, Around); 8] = [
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
    ("a loop in a varying side", |p, body| {
        let p = p.bare(IFC | LESS, &VARYING).bare(REP, &[int(3).read()]);
        body(p).bare(ENDREP, &[]).bare(ENDIF, &[])
    }),
];

/// Code all pixels run or none.
const EVEN: [(&str, Around); 7] = [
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
            .bare(BREAKC | LESS, &[c(0).lane(0), c(1).lane(0)])
            .bare(ENDREP, &[])
    }),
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
fn everywhere(start: Program, opcode: u32, operand: Src) -> Program {
    let program = shader(start, |program, body| body(program), opcode, operand);
    if opcode & PROJECTED == 0 {
        return program.op(MOV, oc(1).all(), &[operand]);
    }
    program
        .op(MOV, r(4).all(), &[operand])
        .op(RCP, r(5).all(), &[r(4).lane(3)])
        .op(MUL, oc(1).all(), &[r(4).read(), r(5).read()])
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

fn draw(name: &str, program: &DxsoProgram, inputs: &Inputs) -> Option<Pixels> {
    let result = scene::compare_pixel(&mut Emitter::new(), program, targets(), inputs);
    let comparison = result.unwrap_or_else(|error| panic!("{name}: {error:?}"))?;
    Some(comparison.air)
}

/// Draw `program` with several inputs and check every pixel that ran the instruction.
///
/// It has the result of `whole`, where all pixels run it, and the expected
/// one where that is known. Fail unless enough of the pixels share a quad with
/// one that did not run it.
fn check(name: &str, [program, whole]: [&Program; 2], expected: Expected, needs_split: bool) {
    let [program, whole] = [program, whole].map(Program::parse);
    let mut split = 0;
    let mut known = 0;
    for seed in 1..13 {
        let inputs = inputs(seed);
        let draws = [&program, &whole].map(|program| draw(name, program, &inputs));
        let [Some(pixels), Some(whole)] = draws else {
            return;
        };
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

/// Check an instruction with each code around it that splits quads.
fn check_uneven(opcode: u32, operand: Src, expected: Expected) {
    let whole = everywhere(start(), opcode, operand);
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

/// Model 2 names the coordinates `t0` to `t7` and the colours `v0` and `v1`.
#[test]
fn the_inputs_of_model_2_have_theirs() {
    let start = || {
        let program = Program::pixel(2).sampler(0, TextureType::Texture2D);
        (0..4).fold(program, |program, index| {
            program.declare(DeclUsage::Texcoord, 0, a(index).all())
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
        let whole = everywhere(start(), opcode, operand);
        check(name, [&program, &whole], expected, true);
    }
}

/// A subroutine counts by the condition around its call.
#[test]
fn a_call_in_a_block_takes_the_condition_with_it() {
    let program = |condition: &[Src], shown: Src| {
        let main = start()
            .op(MOV, r(0).all(), &[c(0).read()])
            .op(MOV, r(3).all(), &[c(0).read()])
            .bare(IFC | LESS, condition)
            .bare(CALL, &[label(0).read()])
            .bare(ENDIF, &[])
            .op(MOV, oc(0).all(), &[r(0).read()])
            .op(MOV, oc(1).all(), &[shown])
            .op(MOV, oc(2).all(), &[r(3).read()])
            .bare(RET, &[]);
        main.bare(LABEL, &[label(0).read()])
            .op(MOV, r(1).all(), &[c(1).read()])
            .op(TEXKILL, r(1).all(), &[])
            .op(TEXLD, r(0).all(), &[v(1).read(), s(0).read()])
            .op(MOV, r(3).all(), &[c(1).read()])
            .bare(RET, &[])
    };
    let whole = program(&[c(0).lane(0), c(1).lane(0)], v(1).read());
    let program = program(&VARYING, c(1).read());
    check("a call", [&program, &whole], SAMPLE, true);
    assert_eq!(gradients(&whole, targets()), 0, "a call for all pixels");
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
        ("a modified input", TEXLD, input.negated(), plain),
    ];
    for (name, opcode, operand, variant) in cases {
        let program = shader(start(), around, opcode, operand);
        assert_eq!(gradients(&program, variant), 0, "{name}");
    }
}
