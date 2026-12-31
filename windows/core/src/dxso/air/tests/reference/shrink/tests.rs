//! What the shrinker keeps, on shaders that fail by their text alone.

use std::cell::Cell;

use super::{
    super::{
        super::program::{DCL, MAX, MOV, MUL, Program, c, oc, r, raster, v},
        generator::{self, Profile},
    },
    shrink, validity,
};
use crate::dxso::DeclUsage;

/// More tries than any shader here takes.
const ENOUGH: usize = 100;

/// A failing vertex shader keeps the declaration of its position.
#[test]
fn a_declaration_stays() {
    let program = Program::vertex(2)
        .declare(DeclUsage::Position, 0, v(0).all())
        .op(MOV, r(0).all(), &[c(0).read()])
        .op(MAX, r(0).all(), &[r(0).read(), c(1).read()])
        .op(MOV, raster(0).all(), &[v(0).read()]);
    let small = shrink(program, ENOUGH, |program| {
        program.instructions().contains(&MOV)
    });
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
    let small = shrink(program, ENOUGH, |program| {
        program.instructions().contains(&MAX)
    });
    assert_eq!(small.instructions(), [MUL, MAX, MOV]);
}

/// A shader whose failure takes long to see is not drawn without end.
#[test]
fn the_tries_have_a_limit() {
    const MOST: usize = 3;
    let start = Program::pixel(2).op(MOV, oc(0).all(), &[c(0).read()]);
    let program = (0..10).fold(start, |program, _| {
        program.op(MUL, r(0).all(), &[c(0).read(), c(1).read()])
    });
    let tries = Cell::new(0);
    let small = shrink(program, MOST, |_| {
        tries.set(tries.get() + 1);
        true
    });
    assert_eq!(tries.get(), MOST);
    assert_eq!(small.instructions().len(), 11 - MOST);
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
