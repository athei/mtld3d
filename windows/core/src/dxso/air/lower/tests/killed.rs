//! What a pixel draws whose neighbours in the quad a `texkill` ended.
//!
//! D3D9 goes on with an ended pixel for its neighbours, which need it for
//! their slopes and for the levels of their samples. So the pixels that stay
//! draw the same as without the `texkill`.

use super::{
    program::{ADD, DSX, DSY, FRC, MOV, MUL, Reg, TEXKILL, TEXLD, VPOS, a, r, s},
    *,
};
use crate::dxso::{
    TextureType,
    air::tests::{image::CLEAR, scene::is_apart},
};

/// Pixels of a row of the target, and of a quad.
const WIDTH: usize = 16;
const QUAD: usize = 2;

/// Which pixels stay.
// Copy: a one-byte tag, named once per draw.
#[derive(Clone, Copy, Debug)]
enum Kept {
    /// Every one, by the same instructions without the `texkill`.
    All,
    Columns,
    Checkerboard,
    /// By the digits of an input, which model 2 needs for lack of `vPos`.
    Scattered,
}

/// Ends the pixels that do not stay, with `input` to scatter them by.
fn end(program: Program, kept: Kept, input: Reg) -> Program {
    let (sum, digits) = (r(6), r(7));
    let program = match kept {
        Kept::Columns => program.op(MUL, sum.all(), &[VPOS.lane(0), c(20).lane(0)]),
        Kept::Checkerboard => program
            .op(ADD, sum.all(), &[VPOS.lane(0), VPOS.lane(1)])
            .op(MUL, sum.all(), &[sum.read(), c(20).lane(0)]),
        Kept::All | Kept::Scattered => program.op(MUL, sum.all(), &[input.lane(0), c(20).lane(2)]),
    };
    let program = program.op(FRC, digits.all(), &[sum.read()]).op(
        ADD,
        digits.all(),
        &[digits.read(), c(20).lane(1).negated()],
    );
    if matches!(kept, Kept::All) {
        return program;
    }
    program.op(TEXKILL, digits.all(), &[])
}

/// Adds an `end` somewhere in a shader.
type End<'a> = &'a dyn Fn(Program) -> Program;

/// A shader with the place of its `texkill`.
type Body = fn(Program, End<'_>) -> Program;

const MODEL_3: [(&str, Body); 9] = [
    ("dsx of an input", |p, end| {
        end(p).op(DSX, r(0).all(), &[v(1).read()])
    }),
    ("dsy of an input", |p, end| {
        end(p).op(DSY, r(0).all(), &[v(1).read()])
    }),
    ("dsx of a computed value", |p, end| {
        let p = end(p).op(MUL, r(1).all(), &[v(1).read(), v(1).read()]);
        p.op(DSX, r(0).all(), &[r(1).read()])
    }),
    ("dsy of a computed value", |p, end| {
        let p = end(p).op(MUL, r(1).all(), &[v(1).read(), v(1).read()]);
        p.op(DSY, r(0).all(), &[r(1).read()])
    }),
    ("dsx of a value from ahead", |p, end| {
        let p = end(p.op(MUL, r(1).all(), &[v(1).read(), v(1).read()]));
        p.op(DSX, r(0).all(), &[r(1).read()])
    }),
    ("a sample at an input", |p, end| {
        end(p).op(TEXLD, r(0).all(), &[v(1).read(), s(0).read()])
    }),
    ("a sample at a computed coordinate", |p, end| {
        let p = end(p).op(MUL, r(1).all(), &[v(1).read(), v(1).read()]);
        p.op(TEXLD, r(0).all(), &[r(1).read(), s(0).read()])
    }),
    ("a sample at a texel", |p, end| {
        let p = end(p).op(TEXLD, r(1).all(), &[v(1).read(), s(0).read()]);
        let p = p.op(MUL, r(1).all(), &[r(1).read(), c(21).read()]);
        p.op(TEXLD, r(0).all(), &[r(1).read(), s(0).read()])
    }),
    ("the slope of a texel", |p, end| {
        let p = end(p).op(TEXLD, r(1).all(), &[v(1).read(), s(0).read()]);
        p.op(DSX, r(0).all(), &[r(1).read()])
    }),
];

const MODEL_2: [(&str, Body); 3] = [
    ("a sample behind another one", |p, end| {
        let p = end(p.op(TEXLD, r(1).all(), &[a(1).read(), s(0).read()]));
        let p = p.op(TEXLD, r(0).all(), &[a(2).read(), s(0).read()]);
        p.op(ADD, r(0).all(), &[r(0).read(), r(1).read()])
    }),
    ("a sample at a texel from ahead", |p, end| {
        let p = end(p.op(TEXLD, r(1).all(), &[a(1).read(), s(0).read()]));
        let p = p.op(MUL, r(1).all(), &[r(1).read(), c(21).read()]);
        p.op(TEXLD, r(0).all(), &[r(1).read(), s(0).read()])
    }),
    ("a sample at an input", |p, end| {
        end(p).op(TEXLD, r(0).all(), &[a(1).read(), s(0).read()])
    }),
];

/// Two texture coordinates, a colour and a sampler for each model.
fn start(model: u32) -> Program {
    let program = if model == 3 {
        pixel_with_inputs().declare_raster(VPOS)
    } else {
        (0..4).fold(Program::pixel(2), |program, index| {
            program.declare(DeclUsage::Position, 0, a(index).all())
        })
    };
    program
        .sampler(0, TextureType::Texture2D)
        .define(20, [0.5, 0.25, 5.3, 0.0])
        .define(21, [0.4, 0.3, 0.2, 1.0])
}

fn check(name: &str, model: u32, body: Body, kept: Kept) {
    let input = if model == 3 { v(0) } else { a(0) };
    let programs = [Kept::All, kept].map(|kept| {
        let program = body(start(model), &|program| end(program, kept, input));
        program.op(MOV, oc(0).all(), &[r(0).read()]).parse()
    });
    let mut emitter = Emitter::new();
    let [mut split, mut compared, mut apart] = [0; 3];
    for seed in 1..5 {
        let inputs = Inputs::new(seed);
        let [whole, pixels] = programs.each_ref().map(|program| {
            let drawn = scene::draw_pixel(&mut emitter, program, VariantKey::default(), &inputs);
            drawn.expect("AIR").swap_remove(0)
        });
        let stays = |at: usize| pixels[at][0].to_bits() != CLEAR.to_bits();
        for at in (0..WIDTH * WIDTH).filter(|&at| stays(at)) {
            let first = at / WIDTH / QUAD * QUAD * WIDTH + at % WIDTH / QUAD * QUAD;
            let quad = [0, 1, WIDTH, WIDTH + 1].map(|step| first + step);
            split += usize::from(!quad.into_iter().all(stays));
            for (drawn, expected) in pixels[at].into_iter().zip(whole[at]) {
                if is_apart(expected) {
                    continue;
                }
                compared += 1;
                if is_apart(drawn) {
                    apart += 1;
                    continue;
                }
                assert!(
                    is_close(drawn, expected),
                    "{name}, {kept:?}, seed {seed}, pixel {at}: {drawn}, {expected} without texkill"
                );
            }
        }
    }
    println!("{name}, model {model}, {kept:?}: {split} pixels, {compared} lanes, {apart} apart");
    assert!(split > 100, "{name}: {split} pixels beside an ended one");
    assert!(compared > 1000, "{name}: {compared} lanes to compare");
    assert!(apart * 100 <= compared, "{name}: {apart} lanes apart");
}

#[test]
fn a_neighbour_that_texkill_ended_still_counts() {
    for (name, body) in MODEL_3 {
        for kept in [Kept::Columns, Kept::Checkerboard, Kept::Scattered] {
            check(name, 3, body, kept);
        }
    }
    for (name, body) in MODEL_2 {
        check(name, 2, body, Kept::Scattered);
    }
}
