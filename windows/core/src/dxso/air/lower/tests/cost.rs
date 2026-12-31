//! What the emitter spends on a shader, and that it grows with the length alone.
//!
//! The first test counts what a shader adds to the function and to the
//! metallib, which is the same on every machine. It cannot see a pass that
//! looks at everything again for every instruction, so the second takes the
//! time of a long shader, as a multiple of what the MSL emitter needs for it.
//! How fast the emitter is in a release build is not for a test to say.

use std::time::{Duration, Instant};

use super::{
    program::{
        ADD, BREAKC, CALL, DP4, ELSE, ENDIF, ENDREP, GREATER, IFC, LABEL, LESS, MAD, MUL, NRM, REP,
        RET, TEXLD, int, label, r, s,
    },
    *,
};
use crate::dxso::{TextureType, emit_ps_programmable};

/// A shader that repeats a few instructions.
struct Shape {
    name: &'static str,
    round: fn(Program) -> Program,
    /// The most a hundred rounds may add, as [`Shape::cost`] counts it.
    ///
    /// About a tenth above what they add. A change that makes the code better
    /// and longer may raise it.
    limit: [usize; 2],
}

const SHAPES: [Shape; 5] = [
    Shape {
        name: "arithmetic",
        round: |program| {
            program
                .op(MAD, r(0).all(), &[r(0).read(), v(1).read(), c(0).read()])
                .op(MUL, r(1).all(), &[r(1).read(), r(0).swizzle([1, 2, 3, 0])])
                .op(DP4, r(2).write(1), &[r(1).read(), c(1).read()])
                .op(NRM, r(3).write(0b0111), &[r(1).read()])
                .op(ADD, r(0).all(), &[r(3).swizzle([0, 1, 2, 2]), r(2).lane(0)])
        },
        limit: [2550, 15_000],
    },
    Shape {
        name: "textures",
        round: |program| {
            program
                .op(TEXLD, r(1).all(), &[r(0).read(), s(0).read()])
                .op(ADD, r(0).all(), &[r(0).read(), r(1).read()])
        },
        limit: [2200, 6600],
    },
    Shape {
        name: "branches",
        round: |program| {
            program
                .bare(IFC | GREATER, &[r(0).lane(0), c(0).lane(0)])
                .op(ADD, r(0).all(), &[r(0).read(), c(1).read()])
                .bare(ELSE, &[])
                .op(MUL, r(1).all(), &[r(1).read(), r(0).read()])
                .bare(ENDIF, &[])
        },
        limit: [6700, 14_000],
    },
    Shape {
        name: "loops",
        round: |program| {
            program
                .bare(REP, &[int(0).read()])
                .op(MAD, r(0).all(), &[r(0).read(), r(1).read(), c(0).read()])
                .bare(BREAKC | LESS, &[r(0).lane(1), c(1).lane(0)])
                .bare(ENDREP, &[])
        },
        limit: [8150, 20_700],
    },
    Shape {
        name: "calls",
        round: |program| program.bare(CALL, &[label(0).read()]),
        limit: [440, 4600],
    },
];

impl Shape {
    /// The shader with `rounds` rounds, whose result needs every one of them.
    fn shader(&self, rounds: usize) -> DxsoProgram {
        let start = (0..4).fold(pixel_with_inputs(), |program, at| {
            program.op(ADD, r(at).all(), &[v(at).read(), c(2).read()])
        });
        let start = start.sampler(0, TextureType::Texture2D);
        let program = (0..rounds).fold(start, |program, _| (self.round)(program));
        program
            .op(ADD, oc(0).all(), &[r(0).read(), r(1).read()])
            .bare(RET, &[])
            .bare(LABEL, &[label(0).read()])
            .op(MAD, r(0).all(), &[r(0).read(), c(1).read(), r(1).read()])
            .bare(RET, &[])
            .parse()
    }

    /// The records of the function with the operands they list, and the bytes of the metallib.
    fn cost(&self, rounds: usize) -> [usize; 2] {
        let mut emitter = Emitter::new();
        let metallib = emitter.pixel(&self.shader(rounds), VariantKey::default());
        let bytes = metallib.expect(self.name).bytes().len();
        [emitter.builder.size(), bytes]
    }
}

/// A hundred rounds more cost the same at every length, and no more than their limit.
///
/// A shader without a round costs the start and end of a function and the tables of a module.
#[test]
fn a_shader_costs_what_its_length_says() {
    for shape in &SHAPES {
        let name = shape.name;
        let [size, bytes] = shape.cost(0);
        assert!(size <= 130 && bytes <= 6300, "{name}: {size} {bytes}");
        let costs = [100, 200, 1000, 1100].map(|rounds| shape.cost(rounds));
        let added = |from: usize| [0, 1].map(|at| costs[from + 1][at] - costs[from][at]);
        let [early, late] = [added(0), added(2)];
        let is_within = |added: [usize; 2]| {
            added
                .iter()
                .zip(shape.limit)
                .all(|(&cost, limit)| cost <= limit)
        };
        assert!(
            is_within(early) && is_within(late),
            "{name}: {early:?} {late:?}"
        );
        assert_eq!(early[0], late[0], "{name}");
    }
}

/// The times of AIR and of `repeats` times MSL for a shader, or `None` for AIR within the limit.
///
/// The limit is two and a half times what the MSL takes. Both take turns, and
/// the shortest time of each counts. A busy machine can stretch every one of a
/// few turns, so there are more until AIR is within the limit, which a pass
/// that is too slow never is. No turn starts after a minute, however few there
/// were: the test runner stops the test after three and drops the times.
/// `repeats` makes both take about as long: a shorter one would fit between two
/// interruptions where the other never does.
fn times_beyond_limit(repeats: usize, program: &DxsoProgram) -> Option<[Duration; 2]> {
    const FEWEST: usize = 5;
    const MOST: usize = 20;
    const LONGEST: Duration = Duration::from_secs(60);
    let variant = VariantKey::default();
    let mut emitter = Emitter::new();
    let mut shortest = [Duration::MAX; 2];
    let first = Instant::now();
    for turn in 1..=MOST {
        let start = Instant::now();
        assert!(emitter.pixel(program, variant).is_ok());
        let middle = Instant::now();
        for _ in 0..repeats {
            assert!(emit_ps_programmable(program, variant).is_ok());
        }
        let times = [middle - start, middle.elapsed()];
        shortest = [0, 1].map(|at| shortest[at].min(times[at]));
        let is_last = first.elapsed() >= LONGEST;
        if (turn >= FEWEST || is_last) && shortest[0] * 2 < shortest[1] * 5 {
            return None;
        }
        if is_last {
            break;
        }
    }
    Some(shortest)
}

/// No pass over a long shader looks at all of it again for every instruction.
///
/// Without optimization AIR takes three to seven times as long as MSL here. A
/// pass that starts from the first record at every loop makes that forty.
#[test]
fn a_long_shader_takes_no_more_than_a_multiple_of_its_msl() {
    const ROUNDS: usize = 3000;
    const REPEATS: usize = 8;
    for shape in &SHAPES {
        let beyond = times_beyond_limit(REPEATS, &shape.shader(ROUNDS));
        assert_eq!(beyond, None, "{}: AIR and {REPEATS} times MSL", shape.name);
    }
}
