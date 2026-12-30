//! What the shrinker keeps, on shaders that fail by their text alone.

use super::{
    super::{
        super::program::{
            ADD, DCL, DEFI, ENDREP, MAX, MOV, MUL, Program, REP, a, c, int, oc, r, raster, v,
        },
        generator::{self, Profile},
    },
    shrink, validity,
};
use crate::dxso::DeclUsage;

/// A failing vertex shader keeps the declaration of its position.
#[test]
fn a_declaration_stays() {
    let program = Program::vertex(2)
        .declare(DeclUsage::Position, 0, v(0).all())
        .op(MOV, r(0).all(), &[c(0).read()])
        .op(MAX, r(0).all(), &[r(0).read(), c(1).read()])
        .op(MOV, raster(0).all(), &[v(0).read()]);
    let small = shrink(program, |program| program.instructions().contains(&MOV));
    assert_eq!(small.instructions(), [DCL, MOV]);
}

/// A register is written before what is left reads it.
#[test]
fn nothing_is_read_that_was_not_written() {
    let program = Program::pixel(2)
        .op(MOV, r(0).all(), &[c(0).read()])
        .op(MUL, r(1).all(), &[c(0).read(), c(1).read()])
        .op(MAX, r(0).all(), &[r(1).read(), c(1).read()])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    let small = shrink(program, |program| program.instructions().contains(&MAX));
    assert_eq!(small.instructions(), [MUL, MAX, MOV]);
}

/// Without the input it adds a loop is one Metal's compiler gets wrong.
#[test]
fn a_loop_keeps_the_input_it_adds() {
    let rounds = r(generator::ROUNDS);
    let program = Program::pixel_2_x()
        .declare(DeclUsage::Position, 0, a(0).all())
        .define_int(0, [2, 0, 0, 0])
        .op(MOV, r(0).all(), &[c(0).read()])
        .op(MOV, rounds.all(), &[c(0).read()])
        .bare(REP, &[int(0).read()])
        .op(ADD, rounds.all(), &[rounds.read(), a(0).read()])
        .op(MAX, r(0).all(), &[r(0).read(), c(1).read()])
        .bare(ENDREP, &[])
        .op(ADD, r(0).all(), &[r(0).read(), rounds.read()])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    let small = shrink(program, |program| {
        let instructions = program.instructions();
        [REP, DEFI]
            .iter()
            .all(|opcode| instructions.contains(opcode))
    });
    assert_eq!(
        small.instructions(),
        [DCL, DEFI, MOV, MOV, REP, ADD, ENDREP, ADD, MOV]
    );
}

/// The rules hold for every shader the generator writes, so shrinking starts from a valid one.
#[test]
fn the_random_shaders_are_valid() {
    for profile in Profile::ALL {
        for seed in 0..200 {
            let program = if profile.is_vertex() {
                generator::vertex(profile, seed).program
            } else {
                generator::pixel(profile, seed).program
            };
            assert!(validity::is_valid(&program.parse()), "{profile:?} {seed}");
        }
    }
}
