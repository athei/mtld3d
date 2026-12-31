//! Runs random shaders through the interpreter and through AIR on the GPU.
//!
//! The quick tests draw the same few shaders of each profile every time. The
//! tests named `many_random`, which are ignored, draw many more from other
//! seeds, those of the fixed-function states too. Run them after a change to
//! the emitter, in the directory `windows`:
//!
//! ```text
//! cargo nextest run -p mtld3d-core --target aarch64-apple-darwin \
//!     --run-ignored only --no-fail-fast -j 4 many_random
//! ```
//!
//! Each draws a part of the seeds, as the runner ends a test after three
//! minutes. They share one GPU, so more of them at once are not faster.
//!
//! The tests named `fresh_random` draw as many from the seeds of the day they
//! run on. `make test-unit-random` runs them, and so does CI every week. A
//! seed that fails there can have failed before the last change too.
//!
//! A failure prints the line that draws its seed alone. Put it into
//! `a_single_seed` and run that test.

use std::{
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    time::{SystemTime, UNIX_EPOCH},
};

use rustc_hash::FxHashMap;

use super::{
    super::{
        program::Program,
        scene::{self, IS_MICROSOFT, Probe, VertexShader},
    },
    Call, Failure, Fed, Judgement, Options,
    exceptions::crashes_warp,
    generator::{self, Profile},
    listing::list,
    note,
    shrink::shrink,
};
use crate::dxso::{
    DxsoProgram, VariantFlags,
    air::{AirError, Emitter},
};

/// Shaders per profile in the quick run.
const QUICK: Range<u64> = 0..60;
/// Seeds of one test of the long run.
const PART: u64 = 250;
/// Tests of the long run per profile.
const PARTS: u64 = 4;
/// Smaller shaders tried for one that fails.
const TRIES: usize = 150;

/// The seeds of the long run that its test with this number draws.
pub const fn part(number: u64) -> Range<u64> {
    let first = 1_000 + number * PART;
    first..first + PART
}

/// As [`part`], from the seeds of today, which no other day has.
///
/// The other seed of a shader that leaves most open is one of a later day, as
/// 1,000,000 seeds are those of 1,000 days.
pub fn part_of_today(number: u64) -> Range<u64> {
    const DAY: u64 = 24 * 60 * 60;
    let time = SystemTime::now().duration_since(UNIX_EPOCH);
    let day = time.expect("a clock past 1970").as_secs() / DAY;
    part(day * PARTS + number)
}

/// A generated shader with its draw.
enum Drawing {
    Vertex(generator::VertexShader),
    Pixel(generator::PixelShader),
}

impl Drawing {
    fn new(profile: Profile, seed: u64) -> Self {
        if profile.is_vertex() {
            let mut shader = generator::vertex(profile, seed);
            shader.key = scene::drawable_key(shader.key);
            Self::Vertex(shader)
        } else {
            let mut shader = generator::pixel(profile, seed);
            shader.variant = scene::drawable_variant(shader.variant);
            Self::Pixel(shader)
        }
    }

    const fn program(&self) -> &Program {
        match self {
            Self::Vertex(shader) => &shader.program,
            Self::Pixel(shader) => &shader.program,
        }
    }

    /// Draw a program under the state of this one and judge it.
    fn judge(&self, program: &Program, probes: &mut Probes) -> Result<Judgement, AirError> {
        let program = &program.parse();
        let call = |inputs, options| Call {
            program,
            inputs,
            options,
        };
        match self {
            Self::Vertex(shader) => {
                let drawn = VertexShader::Program(program, shader.key);
                let pixels = scene::draw_vertex(&mut Emitter::new(), &drawn, &shader.inputs)?;
                Ok(by_either_length(|options| {
                    call(&shader.inputs, options).judge_vertices(shader.key, &pixels)
                }))
            }
            Self::Pixel(shader) => {
                let (variant, inputs) = (shader.variant, &shader.inputs);
                let pixels = scene::draw_pixel(&mut Emitter::new(), program, variant, inputs)?;
                let fed = Fed::Triangle(probes.of(program, shader));
                Ok(by_either_length(|options| {
                    call(inputs, options).judge_fed_pixels(variant, &fed, &pixels)
                }))
            }
        }
    }
}

/// Judge a draw by the first of the two results of `nrm` without a length that it fits.
///
/// Both are right, see [`Options::LARGEST_LENGTH`], but a shader has to stay with one.
fn by_either_length(judge: impl Fn(Options) -> Judgement) -> Judgement {
    let kept = judge(Options::empty());
    if kept.failures.is_empty() {
        return kept;
    }
    let enlarged = judge(Options::LARGEST_LENGTH);
    if enlarged.failures.is_empty() {
        enlarged
    } else {
        kept
    }
}

/// What the rasterizer gives the pixels, by all it depends on.
#[derive(Default)]
struct Probes(FxHashMap<(u64, u8, VariantFlags), Probe>);

impl Probes {
    fn of(&mut self, program: &DxsoProgram, shader: &generator::PixelShader) -> &Probe {
        let variant = shader.variant;
        let flags = variant.flags & (VariantFlags::FLAT_SHADE | VariantFlags::POINT_SPRITE);
        let key = (shader.set, variant.linked_input_mask, flags);
        self.0
            .entry(key)
            .or_insert_with(|| Probe::of(program, variant, &shader.inputs))
    }
}

/// What to print about a seed that fails before its shader is made smaller.
fn describe(profile: Profile, seed: u64, drawing: &Drawing, judgement: &Judgement) -> String {
    let count = judgement.failures.len();
    let Failure { text: first, .. } = &judgement.failures[0];
    format!(
        "seed {seed}, {count} outputs differ, the first: {first}\n\
         run it alone: check(Profile::{profile:?}, {seed}..{});\n{}",
        seed + 1,
        list(&drawing.program().parse()),
    )
}

/// The shader of a seed without what the failure does not need.
///
/// The smaller shader fails for the same reason: the output that differed
/// first still does, and none does that was right before.
fn describe_smaller(drawing: &Drawing, judgement: &Judgement) -> String {
    let Failure { output, .. } = &judgement.failures[0];
    let differed = |output: &str| {
        let mut failures = judgement.failures.iter();
        failures.any(|failure| failure.output == output)
    };
    let same_failure = |program: &Program| {
        // A device can refuse the smaller shader, which ends the draw.
        let judge = AssertUnwindSafe(|| drawing.judge(program, &mut Probes::default()));
        let judgement = catch_unwind(judge).ok()?.ok()?;
        let failures = judgement.failures;
        if failures.iter().all(|failure| differed(&failure.output)) {
            let mut failures = failures.into_iter();
            failures.find(|failure| failure.output == *output)
        } else {
            None
        }
    };
    let small = shrink(drawing.program().clone(), TRIES, |program| {
        same_failure(program).is_some()
    });
    let small_failure = same_failure(&small).map_or_else(String::new, |failure| failure.text);
    format!(
        "a smaller shader differs in it too: {small_failure}\n{}",
        list(&small.parse()),
    )
}

/// A shader of a seed with its number, and how it compares.
///
/// A shader can leave almost all pixels open, as with an alpha test of a number
/// nobody knows, and the devices of Windows do not draw every one. Then the seed
/// has another one, whose number is so much larger that no other seed has it.
fn draw(profile: Profile, seed: u64, probes: &mut Probes) -> (u64, Drawing, Judgement) {
    const NEXT: u64 = 1_000_000;
    const MOST: u64 = 8;
    let mut numbers = (0..MOST).map(|attempt| seed + attempt * NEXT);
    loop {
        let Some(number) = numbers.next() else {
            panic!("seed {seed} of {profile:?} has only shaders that leave most open");
        };
        let drawing = Drawing::new(profile, number);
        // One device alone does not say whether a difference is a habit of its own.
        if IS_MICROSOFT && crashes_warp(&drawing.program().parse()) {
            continue;
        }
        let judge = AssertUnwindSafe(|| drawing.judge(drawing.program(), probes));
        let line = format!("check(Profile::{profile:?}, {number}..{});", number + 1);
        let judgement = catch_unwind(judge).unwrap_or_else(|payload| {
            eprintln!("run it alone: {line}");
            resume_unwind(payload)
        });
        let judgement = judgement.unwrap_or_else(|error| panic!("{line} {error:?}"));
        let is_judged = judgement.judged > 0 && judgement.says_enough();
        if is_judged || !judgement.failures.is_empty() {
            return (number, drawing, judgement);
        }
    }
}

/// Fail if a shader of these seeds draws what D3D9 does not define.
///
/// The first seeds that fail are printed at once, before the shader of the
/// first is made smaller, which can take long. Gives the opcodes of every
/// shader it drew.
fn check(profile: Profile, seeds: Range<u64>) -> Vec<Vec<u32>> {
    const SHOWN: usize = 3;
    let mut probes = Probes::default();
    let mut failing = Vec::new();
    let mut first = None;
    let mut drawn = Vec::new();
    let mut compared = [0; 2];
    for seed in seeds {
        let (number, drawing, judgement) = draw(profile, seed, &mut probes);
        drawn.push(drawing.program().instructions());
        let Judgement { judged, apart, .. } = judgement;
        note(&format!("seed {number} of {profile:?}"), judged, apart);
        compared = [compared[0] + judged, compared[1] + apart];
        if judgement.failures.is_empty() {
            continue;
        }
        failing.push(number);
        if failing.len() <= SHOWN {
            eprintln!("{}\n", describe(profile, number, &drawing, &judgement));
        }
        first.get_or_insert((drawing, judgement));
    }
    if let Some((drawing, judgement)) = first {
        eprintln!("the seeds {failing:?} of {profile:?} differ");
        let smaller = describe_smaller(&drawing, &judgement);
        panic!("seed {} of {profile:?}: {smaller}", failing[0]);
    }
    // Of a vertex shader the devices show neither the position nor the depth of
    // the fog, and the scene has a place for every lane of both.
    let least = if profile.is_vertex() { 10 } else { 70 };
    let [judged, apart] = compared;
    assert!(
        judged * 100 >= (judged + apart) * least,
        "the devices leave too much of {profile:?} apart: {judged} judged, {apart} apart"
    );
    drawn
}

/// Draw the quick seeds, which leave no opcode of the profile to the long run.
fn check_quick(profile: Profile) {
    const LEAST: usize = 6;
    let drawn = check(profile, QUICK);
    let shaders = |opcode| {
        let shaders = drawn.iter();
        shaders.filter(|shader| shader.contains(&opcode)).count()
    };
    let opcodes = profile.opcodes().into_iter();
    let counts = opcodes.map(|opcode| (opcode, shaders(opcode)));
    let rare: Vec<_> = counts.filter(|&(_, count)| count < LEAST).collect();
    assert!(rare.is_empty(), "{profile:?} has few of {rare:?}");
}

#[test]
fn random_shaders_of_vs_1_1() {
    check_quick(Profile::Vs1);
}

#[test]
fn random_shaders_of_ps_1_1() {
    check_quick(Profile::Ps11);
}

#[test]
fn random_shaders_of_ps_1_2() {
    check_quick(Profile::Ps12);
}

#[test]
fn random_shaders_of_ps_1_3() {
    check_quick(Profile::Ps13);
}

#[test]
fn random_shaders_of_ps_1_4() {
    check_quick(Profile::Ps14);
}

#[test]
fn random_shaders_of_vs_2_0() {
    check_quick(Profile::Vs2);
}

#[test]
fn random_shaders_of_vs_3_0() {
    check_quick(Profile::Vs3);
}

#[test]
fn random_shaders_of_ps_2_0() {
    check_quick(Profile::Ps2);
}

#[test]
fn random_shaders_of_ps_2_x() {
    check_quick(Profile::Ps2X);
}

#[test]
fn random_shaders_of_ps_3_0() {
    check_quick(Profile::Ps3);
}

/// A sample of an input in a branch whose texel shows the level of the whole quad.
///
/// The devices of Windows do not draw this seed, so there the test draws the
/// shader that takes its place and shows nothing about the level.
/// `lower/tests/branches.rs` holds the level against WARP.
#[test]
fn a_random_sample_in_a_branch() {
    check(Profile::Ps3, 86..87);
}

/// The tests of the long run: four parts of the seeds of each profile.
macro_rules! long_run {
    ($($name:ident: $profile:ident;)+) => {$(
        mod $name {
            use super::{Profile, check, part, part_of_today};

            #[test]
            #[ignore = "one of many, for a change to the emitter"]
            fn many_random_1() {
                check(Profile::$profile, part(0));
            }

            #[test]
            #[ignore = "one of many, for a change to the emitter"]
            fn many_random_2() {
                check(Profile::$profile, part(1));
            }

            #[test]
            #[ignore = "one of many, for a change to the emitter"]
            fn many_random_3() {
                check(Profile::$profile, part(2));
            }

            #[test]
            #[ignore = "one of many, for a change to the emitter"]
            fn many_random_4() {
                check(Profile::$profile, part(3));
            }

            #[test]
            #[ignore = "one of many, with the seeds of the day"]
            fn fresh_random_1() {
                check(Profile::$profile, part_of_today(0));
            }

            #[test]
            #[ignore = "one of many, with the seeds of the day"]
            fn fresh_random_2() {
                check(Profile::$profile, part_of_today(1));
            }

            #[test]
            #[ignore = "one of many, with the seeds of the day"]
            fn fresh_random_3() {
                check(Profile::$profile, part_of_today(2));
            }

            #[test]
            #[ignore = "one of many, with the seeds of the day"]
            fn fresh_random_4() {
                check(Profile::$profile, part_of_today(3));
            }
        }
    )+};
}

long_run! {
    vs_1_1: Vs1;
    ps_1_1: Ps11;
    ps_1_2: Ps12;
    ps_1_3: Ps13;
    ps_1_4: Ps14;
    vs_2_0: Vs2;
    vs_3_0: Vs3;
    ps_2_0: Ps2;
    ps_2_x: Ps2X;
    ps_3_0: Ps3;
}

#[test]
#[ignore = "for the line a failure prints"]
fn a_single_seed() {
    check(Profile::Ps3, 0..1);
}
