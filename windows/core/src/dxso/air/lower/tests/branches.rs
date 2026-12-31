//! Samples of an input in code only some pixels of a quad run, for every device.
//!
//! D3D9 permits them there and does not say which level they have. WARP and the
//! project take that of the whole quad. In some draws the coordinate changes so
//! much from pixel to pixel that no pixel reads the finest level then, which is
//! what the reference rasterizer reads without the neighbours. In others it is
//! large and hardly changes, so a neighbour without it gives a coarse level in
//! place of the finest. The reference rasterizer still measures the inputs the
//! interpreter gets, but draws none of these shaders, see `slope-in-a-block` in
//! the table.

use std::ops::RangeInclusive;

use super::{
    program::{
        BREAKC, CALLNZ, ELSE, ENDIF, ENDREP, FRC, GREATER, IFC, LABEL, LESS, MOV, MUL, P0, REP,
        RET, SETP, TEXKILL, TEXLD, a, boolean, int, label, r, s,
    },
    *,
};
use crate::dxso::{
    TextureType,
    air::tests::image::{Image, VERTEX_BYTES},
};

/// Pixels of a row of the target, and of a quad.
const WIDTH: usize = 16;
const QUAD: usize = 2;

/// What a pixel returns that did not run the sample. No texel is negative.
const SKIPPED: [f32; 4] = [-1.0; 4];

/// Holds for pixels scattered over the target, by an input the test does not set.
const SCATTERED: [Src; 2] = [r(6).lane(0), c(20).lane(0)];
/// The same with other pixels.
const OTHERS: [Src; 2] = [r(6).lane(1), c(20).lane(1)];

/// The coordinate at each vertex, the corners of the target in the order of the scene.
const CORNERS: [[f32; 2]; 6] = [
    [-1.0, -1.0],
    [-1.0, 1.0],
    [1.0, 1.0],
    [-1.0, -1.0],
    [1.0, -1.0],
    [1.0, 1.0],
];

/// A coordinate over the target, and the levels a pixel can read with it.
struct Coordinate {
    /// How much of [`CORNERS`] it has.
    scale: f32,
    middle: [f32; 2],
    levels: RangeInclusive<usize>,
}

/// They hold outside the quads where the two triangles of the scene meet.
const COORDINATES: [Coordinate; 3] = [
    Coordinate {
        scale: 6.0,
        middle: [0.0; 2],
        levels: 1..=2,
    },
    Coordinate {
        scale: 16.0,
        middle: [0.0; 2],
        levels: 2..=2,
    },
    Coordinate {
        scale: 0.05,
        middle: [37.3125, 5.375],
        levels: 0..=0,
    },
];

/// The code around a sample, which is its second argument.
type Around = fn(Program, &dyn Fn(Program) -> Program) -> Program;

const AROUND: [(&str, Around); 5] = [
    ("if", |p, sample| {
        sample(p.bare(IFC | LESS, &SCATTERED)).bare(ENDIF, &[])
    }),
    ("else", |p, sample| {
        let p = p.bare(IFC | LESS, &SCATTERED).bare(ELSE, &[]);
        sample(p).bare(ENDIF, &[])
    }),
    ("nested if", |p, sample| {
        let p = p.bare(IFC | LESS, &SCATTERED).bare(IFC | LESS, &OTHERS);
        sample(p).bare(ENDIF, &[]).bare(ENDIF, &[])
    }),
    ("behind a break", |p, sample| {
        let p = p.bare(REP, &[int(3).read()]);
        sample(p.bare(BREAKC | LESS, &SCATTERED)).bare(ENDREP, &[])
    }),
    ("in the second round", |p, sample| {
        let p = p.bare(REP, &[int(3).read()]);
        let p = p.bare(IFC | GREATER, &[r(5).lane(0), c(20).lane(3)]);
        let p = sample(p).bare(ENDIF, &[]);
        p.op(MOV, r(5).all(), &[c(20).read()])
            .bare(BREAKC | LESS, &SCATTERED)
            .bare(ENDREP, &[])
    }),
];

/// `callnz` in an `if`, or with a predicate that splits the quads itself.
const CALLS: [(&str, Around); 2] = [
    ("callnz in an if", |p, _| {
        p.bare(IFC | LESS, &SCATTERED)
            .bare(CALLNZ, &[label(0).read(), boolean(0).read()])
            .bare(ENDIF, &[])
    }),
    ("callnz by a predicate", |p, _| {
        p.op(SETP | LESS, P0.all(), &SCATTERED)
            .bare(CALLNZ, &[label(0).read(), P0.lane(0)])
    }),
];

/// Everything ahead of the sample, for a model with branches.
fn start(model: u32) -> Program {
    let (program, input) = if model == 3 {
        (pixel_with_inputs(), v(0))
    } else {
        let program = (0..2).fold(Program::pixel_2_x(), |program, index| {
            program.declare(DeclUsage::Position, 0, a(index).all())
        });
        (program, a(0))
    };
    program
        .sampler(0, TextureType::Texture2D)
        .define(20, [0.5, 0.7, 5.3, 0.0])
        .define(21, SKIPPED)
        .op(MUL, r(6).all(), &[input.read(), c(20).lane(2)])
        .op(FRC, r(6).all(), &[r(6).read()])
        .op(MOV, r(5).all(), &[c(20).lane(3)])
        .op(MOV, r(0).all(), &[c(21).read()])
}

/// The sample, behind a `texkill` that ends no pixel.
///
/// It keeps Metal's compiler from moving the sample to where every pixel runs.
fn sample(program: Program, model: u32) -> Program {
    let coordinate = if model == 3 { v(1) } else { a(1) };
    program
        .op(MOV, r(1).all(), &[c(20).read()])
        .op(TEXKILL, r(1).all(), &[])
        .op(TEXLD, r(0).all(), &[coordinate.read(), s(0).read()])
}

/// The level a texel is from.
fn level(texel: [f32; 4]) -> Option<usize> {
    let [width, height, _] = Image::Varied.size();
    (0..Image::LEVELS).find(|&level| {
        let [width, height] = [width, height].map(|side| (side >> level).max(1));
        let mut places = (0..width * height).map(|at| [at % width, at / width]);
        places.any(|place| {
            let mut lanes = texel.iter().zip(Image::varied_texel(place, level));
            lanes.all(|(&a, b)| is_close(a, b))
        })
    })
}

/// Draw a shader with this coordinate and hold it against the interpreter.
fn check(name: &str, program: &DxsoProgram, coordinate: &Coordinate) {
    /// What the scene adds to every coordinate.
    const ADDED: f32 = 0.25;
    let Coordinate {
        scale,
        middle,
        levels,
    } = coordinate;
    let mut split = 0;
    for seed in 1..4 {
        let mut inputs = Inputs::new(seed);
        inputs.bools = 1;
        inputs.ints[3] = [2, 0, 0, 0];
        let vertices = inputs.attributes.chunks_mut(VERTEX_BYTES / 4);
        for (vertex, corner) in vertices.zip(CORNERS) {
            for ((lane, side), middle) in vertex[16..18].iter_mut().zip(corner).zip(middle) {
                *lane = side.mul_add(*scale, middle - ADDED);
            }
        }
        let variant = VariantKey::default();
        let pixels = scene::draw_pixel_in_hardware(&mut Emitter::new(), program, variant, &inputs);
        let pixels = pixels.unwrap_or_else(|error| panic!("{name}: {error:?}"));
        reference::assert_pixels(name, program, variant, &inputs, &pixels);
        let ran = |at: usize| pixels[0][at][0].to_bits() != SKIPPED[0].to_bits();
        for at in (0..WIDTH * WIDTH).filter(|&at| ran(at)) {
            let [x, y] = [at % WIDTH, at / WIDTH].map(|place| place / QUAD * QUAD);
            let texel = pixels[0][at];
            if x + y == WIDTH - QUAD || texel.into_iter().any(scene::is_apart) {
                continue;
            }
            let read = level(texel);
            assert!(
                read.is_some_and(|read| levels.contains(&read)),
                "{name}, seed {seed}, pixel {at}: level {read:?} of {texel:?}, not {levels:?}"
            );
            let first = y * WIDTH + x;
            let is_whole = [0, 1, WIDTH, WIDTH + 1]
                .iter()
                .all(|step| ran(first + step));
            split += usize::from(!is_whole);
        }
    }
    println!("{name}: {split} samples in a split quad");
    assert!(split > 200, "{name}: {split} samples in a split quad");
}

#[test]
fn a_sample_in_a_branch_has_the_level_of_the_whole_quad() {
    for model in [2, 3] {
        for (name, around) in AROUND {
            let program = around(start(model), &|program| sample(program, model));
            let program = program.op(MOV, oc(0).all(), &[r(0).read()]).parse();
            for coordinate in &COORDINATES {
                check(&format!("{name}, model {model}"), &program, coordinate);
            }
        }
    }
}

#[test]
fn a_sample_in_a_subroutine_has_the_level_of_the_whole_quad() {
    for model in [2, 3] {
        for (name, around) in CALLS {
            let program = around(start(model), &|program| program)
                .op(MOV, oc(0).all(), &[r(0).read()])
                .bare(RET, &[])
                .bare(LABEL, &[label(0).read()]);
            let program = sample(program, model).bare(RET, &[]).parse();
            for coordinate in &COORDINATES {
                check(&format!("{name}, model {model}"), &program, coordinate);
            }
        }
    }
}
