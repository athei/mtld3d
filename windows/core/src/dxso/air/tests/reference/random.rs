//! Runs random shaders through the interpreter and through AIR on the GPU.
//!
//! The quick tests draw the same few shaders of each profile every time.
//! `many_random_vertex_shaders` and `many_random_pixel_shaders`, which are
//! ignored, draw many more from other seeds. Run them after a change to the
//! emitter:
//!
//! ```text
//! cargo nextest run -p mtld3d-core --run-ignored only many_random
//! ```
//!
//! A failure prints the line that draws its seed alone. Put it into
//! `a_single_seed` and run that test.

use std::ops::Range;

use rustc_hash::FxHashMap;

use super::{
    super::{
        program::Program,
        scene::{self, PixelShader, Probe, VertexShader},
    },
    Call, Failure, Fed, Judgement, Options,
    generator::{self, Profile},
    listing::list,
    shrink::shrink,
};
use crate::dxso::{
    DxsoProgram, VariantFlags,
    air::{AirError, Emitter},
};

/// Shaders per profile in the quick run.
const QUICK: Range<u64> = 0..60;
/// Shaders per profile in the long run.
const MANY: Range<u64> = 1_000..2_000;

/// A generated shader with its draw.
enum Drawing {
    Vertex(generator::VertexShader),
    Pixel(generator::PixelShader),
}

impl Drawing {
    fn new(profile: Profile, seed: u64) -> Self {
        if profile.is_vertex() {
            Self::Vertex(generator::vertex(profile, seed))
        } else {
            Self::Pixel(generator::pixel(profile, seed))
        }
    }

    const fn program(&self) -> &Program {
        match self {
            Self::Vertex(shader) => &shader.program,
            Self::Pixel(shader) => &shader.program,
        }
    }

    /// Draw a program under the state of this one and judge it.
    ///
    /// `None` without a Metal device.
    fn judge(&self, program: &Program, probes: &mut Probes) -> Result<Option<Judgement>, AirError> {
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
                Ok(pixels.map(|pixels| {
                    by_either_length(|options| {
                        call(&shader.inputs, options).judge_vertices(shader.key, &pixels)
                    })
                }))
            }
            Self::Pixel(shader) => {
                let (variant, inputs) = (shader.variant, &shader.inputs);
                let pixels = scene::draw_pixel(&mut Emitter::new(), program, variant, inputs)?;
                Ok(pixels.map(|pixels| {
                    let probe = probes.of(program, shader);
                    by_either_length(|options| {
                        let fed = Fed::Triangle(probe);
                        call(inputs, options).judge_fed_pixels(variant, &fed, &pixels)
                    })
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
        self.0.entry(key).or_insert_with(|| {
            let varyings = PixelShader::Program(program).varyings(variant);
            let is_point = flags.contains(VariantFlags::POINT_SPRITE);
            Probe::of(&varyings, is_point, &shader.inputs).expect("the device that drew")
        })
    }
}

/// What to print about a seed that fails: its shader without what the failure does not need.
///
/// The smaller shader fails for the same reason: the output that differed
/// first still does, and none does that was right before.
fn describe(profile: Profile, seed: u64, drawing: &Drawing, judgement: &Judgement) -> String {
    let count = judgement.failures.len();
    let Failure {
        output,
        text: first,
    } = &judgement.failures[0];
    let differed = |output: &str| {
        let mut failures = judgement.failures.iter();
        failures.any(|failure| failure.output == output)
    };
    let same_failure = |program: &Program| {
        let judgement = drawing.judge(program, &mut Probes::default()).ok()??;
        let failures = judgement.failures;
        if failures.iter().all(|failure| differed(&failure.output)) {
            let mut failures = failures.into_iter();
            failures.find(|failure| failure.output == *output)
        } else {
            None
        }
    };
    let small = shrink(drawing.program().clone(), |program| {
        same_failure(program).is_some()
    });
    let small_failure = same_failure(&small).map_or_else(String::new, |failure| failure.text);
    format!(
        "seed {seed}, {count} outputs differ, the first: {first}\n{}\n\
         a smaller shader differs in it too: {small_failure}\n{}\n\
         run it alone: check(Profile::{profile:?}, {seed}..{});",
        list(&drawing.program().parse()),
        list(&small.parse()),
        seed + 1,
    )
}

/// A shader of a seed with its number, and how it compares. `None` without a Metal device.
///
/// A shader can leave almost all pixels open, as with an alpha test of a number
/// nobody knows. Then the seed has another one, whose number is so much larger
/// that no other seed has it.
fn draw(profile: Profile, seed: u64, probes: &mut Probes) -> Option<(u64, Drawing, Judgement)> {
    const NEXT: u64 = 1_000_000;
    const MOST: u64 = 4;
    let mut numbers = (0..MOST).map(|attempt| seed + attempt * NEXT);
    loop {
        let Some(number) = numbers.next() else {
            panic!("seed {seed} of {profile:?} has only shaders that leave most open");
        };
        let drawing = Drawing::new(profile, number);
        let judgement = drawing.judge(drawing.program(), probes);
        let judgement = judgement.unwrap_or_else(|error| {
            let next = number + 1;
            panic!("check(Profile::{profile:?}, {number}..{next}): {error:?}")
        })?;
        if !judgement.failures.is_empty() || judgement.says_enough() {
            return Some((number, drawing, judgement));
        }
    }
}

/// Fail if a shader of these seeds draws what D3D9 does not define.
fn check(profile: Profile, seeds: Range<u64>) {
    const SHOWN: usize = 3;
    let mut probes = Probes::default();
    let mut failing = Vec::new();
    let mut shown = Vec::new();
    for seed in seeds {
        let Some((number, drawing, judgement)) = draw(profile, seed, &mut probes) else {
            return;
        };
        if !judgement.failures.is_empty() {
            failing.push(number);
            if shown.len() < SHOWN {
                shown.push(describe(profile, number, &drawing, &judgement));
            }
        }
    }
    let shown = shown.join("\n\n");
    assert!(
        failing.is_empty(),
        "the seeds {failing:?} of {profile:?} differ\n{shown}"
    );
}

#[test]
fn random_shaders_of_vs_1_1() {
    check(Profile::Vs1, QUICK);
}

#[test]
fn random_shaders_of_ps_1_1() {
    check(Profile::Ps11, QUICK);
}

#[test]
fn random_shaders_of_ps_1_2() {
    check(Profile::Ps12, QUICK);
}

#[test]
fn random_shaders_of_ps_1_3() {
    check(Profile::Ps13, QUICK);
}

#[test]
fn random_shaders_of_ps_1_4() {
    check(Profile::Ps14, QUICK);
}

#[test]
fn random_shaders_of_vs_2_0() {
    check(Profile::Vs2, QUICK);
}

#[test]
fn random_shaders_of_vs_3_0() {
    check(Profile::Vs3, QUICK);
}

#[test]
fn random_shaders_of_ps_2_0() {
    check(Profile::Ps2, QUICK);
}

#[test]
fn random_shaders_of_ps_2_x() {
    check(Profile::Ps2X, QUICK);
}

#[test]
fn random_shaders_of_ps_3_0() {
    check(Profile::Ps3, QUICK);
}

/// The quick seeds leave no opcode of a profile to the long run.
#[test]
fn many_quick_shaders_have_each_opcode() {
    const LEAST: usize = 6;
    for profile in Profile::ALL {
        let written: Vec<_> = QUICK
            .map(|seed| Drawing::new(profile, seed).program().instructions())
            .collect();
        let shaders = |opcode| {
            let shaders = written.iter();
            shaders.filter(|shader| shader.contains(&opcode)).count()
        };
        let opcodes = profile.opcodes().into_iter();
        let counts = opcodes.map(|opcode| (opcode, shaders(opcode)));
        let rare: Vec<_> = counts.filter(|&(_, count)| count < LEAST).collect();
        assert!(rare.is_empty(), "{profile:?} has few of {rare:?}");
    }
}

#[test]
#[ignore = "takes minutes, for a change to the emitter"]
fn many_random_vertex_shaders() {
    for profile in Profile::ALL
        .into_iter()
        .filter(|profile| profile.is_vertex())
    {
        check(profile, MANY);
    }
}

#[test]
#[ignore = "takes minutes, for a change to the emitter"]
fn many_random_pixel_shaders() {
    for profile in Profile::ALL
        .into_iter()
        .filter(|profile| !profile.is_vertex())
    {
        check(profile, MANY);
    }
}

#[test]
#[ignore = "for the line a failure prints"]
fn a_single_seed() {
    check(Profile::Ps3, 0..1);
}
