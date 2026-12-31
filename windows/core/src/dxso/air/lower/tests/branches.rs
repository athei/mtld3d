//! Samples of an input in code only some pixels of a quad run, for every device.
//!
//! D3D9 permits them there and does not say which level they have. WARP and the
//! project take that of the whole quad. The coordinate changes by so much from
//! pixel to pixel that no pixel reads the finest level of the texture then,
//! which is what the reference rasterizer reads without the neighbours. It
//! draws no part of these tests, see `slope-in-a-block` in the table.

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

/// Draw a shader with a coordinate of this scale and hold it against the interpreter.
///
/// The change from pixel to pixel is so large that every sample outside the
/// quads where the two triangles meet reads the level `finest` or a coarser one.
fn check(name: &str, program: &DxsoProgram, (scale, finest): (f32, usize)) {
    let mut split = 0;
    for seed in 1..4 {
        let mut inputs = Inputs::new(seed);
        inputs.bools = 1;
        inputs.ints[3] = [2, 0, 0, 0];
        let vertices = inputs.attributes.chunks_mut(VERTEX_BYTES / 4);
        for (vertex, corner) in vertices.zip(CORNERS) {
            vertex[16..18].copy_from_slice(&corner.map(|side| side * scale));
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
                read >= Some(finest),
                "{name}, seed {seed}, pixel {at}: level {read:?} of {texel:?}, not {finest}"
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

/// Scales of a coordinate, each with the finest level a pixel can read with it.
const SCALES: [(f32, usize); 2] = [(6.0, 1), (16.0, 2)];

#[test]
fn a_sample_in_a_branch_has_the_level_of_the_whole_quad() {
    for model in [2, 3] {
        for (name, around) in AROUND {
            let program = around(start(model), &|program| sample(program, model));
            let program = program.op(MOV, oc(0).all(), &[r(0).read()]).parse();
            for scale in SCALES {
                check(&format!("{name}, model {model}"), &program, scale);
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
            for scale in SCALES {
                check(&format!("{name}, model {model}"), &program, scale);
            }
        }
    }
}
