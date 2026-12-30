//! How long the GPU takes for each shader against its MSL twin.
//!
//! A pixel shader covers a large target in many layers that are added up, so
//! no layer hides another; depth always passes. A vertex shader runs for
//! many triangles whose corners are one point, which the GPU drops after the
//! shader, with a pixel stage that reads every varying. The number of layers
//! or copies is set per shader so that one draw of the twin takes about
//! [`TARGET`]. A time comes from the GPU's own timestamps around a command
//! buffer that holds nothing else.
//!
//! The same machine code can be some percent slower in another place in
//! memory. Every shader is therefore measured with [`SETS`] sets of
//! pipelines, each built in another order. A shader's time is the mean over
//! the sets of the median over the rounds of a set.
//!
//! The twin is in every set twice, and the ratio of the two is the noise. One
//! more pipeline with a stage that computes nothing gives the fixed cost of
//! the same draw. Where that is most of the time, the ratio says little about
//! the shader, so a second table holds only the other shaders. The column
//! `above fixed` is the ratio of the totals with the fixed cost taken off
//! both. The GPU does part of the fixed work beside the shader, so it is an
//! estimate that overstates a difference.

use mtld3d_core::dxso::air::Emitter;

use super::{
    corpus::{Corpus, Shader, Specialization},
    metal::{self, Draw, Format, Layout, Source},
    scene::{self, COLORS, Inputs},
    stats::{self, median, percentile},
};

/// Rounds of a set when the command line names no number.
const ROUNDS: usize = 3;
/// Times the pipelines of a shader are built, so that each is once at every place.
const SETS: usize = VARIANTS.len();
/// Rounds of a set in the second measurement of the shaders that are listed.
const LISTED_ROUNDS: usize = 9;
/// Shaders in the listing.
const LISTED: usize = 10;
/// Seconds that one draw of the twin should take.
const TARGET: f64 = 1.5e-3;
/// Width of the targets of a pixel shader.
const PIXEL_SIZE: usize = 1024;
/// Width of the targets of a vertex shader, which draws no pixel.
const VERTEX_SIZE: usize = 32;
/// Triangles of a copy.
const TRIANGLES: usize = 1024;
/// Most layers or copies of a draw.
const MOST: usize = 1 << 14;
/// Largest part of the twin's time the fixed cost may have in the second table.
const FIXED_SHARE: f64 = 0.5;

/// The pipelines of one shader, in the order they are built.
const VARIANTS: [&str; 5] = ["MSL", "MSL again", "AIR", "AIR zero products", "fixed cost"];
const FIXED: usize = 4;

/// What one shader took, per variant.
struct Times {
    key: u64,
    /// Milliseconds of one draw.
    each: [f64; VARIANTS.len()],
}

impl Times {
    /// How long `variant` took against the twin.
    fn ratio(&self, variant: usize) -> f64 {
        self.each[variant] / self.each[0]
    }
}

pub fn run(corpus: &Corpus, rounds: Option<usize>) -> bool {
    let rounds = rounds.unwrap_or(ROUNDS);
    println!(
        "   GPU time, {SETS} sets of {rounds} rounds, one draw of the twin takes about {:.1} ms",
        TARGET * 1e3
    );
    let mut emitters = [Emitter::new(), Emitter::new()];
    emitters[1].set_zero_products(true);
    let mut is_sound = true;
    for (stage, shaders) in corpus.stages() {
        let mut times = Vec::new();
        for shader in shaders {
            match measure(shader, rounds, &mut emitters) {
                Ok(found) => times.push(found),
                Err(error) => {
                    is_sound = false;
                    println!("   FAILED {stage} {:016x}: {error}", shader.key);
                }
            }
        }
        if times.is_empty() {
            continue;
        }
        let all: Vec<_> = times.iter().collect();
        report(stage, "all", &all);
        let dominated: Vec<_> = times
            .iter()
            .filter(|times| times.ratio(FIXED) <= FIXED_SHARE)
            .collect();
        report(stage, "fixed cost at most half", &dominated);
        let mut slowest = all;
        slowest.sort_by(|a, b| b.ratio(2).total_cmp(&a.ratio(2)));
        println!(
            "   {stage} largest AIR / MSL, measured again with {LISTED_ROUNDS} rounds a set: before, \
             after, zero products, MSL again, fixed cost"
        );
        for before in slowest.iter().take(LISTED) {
            let shader = shaders.iter().find(|shader| shader.key == before.key);
            let after = shader.map(|shader| measure(shader, LISTED_ROUNDS, &mut emitters));
            if let Some(Ok(after)) = after {
                println!(
                    "      {:016x}: {:.3}  {:.3}  {:.3}  {:.3}  {:.3}",
                    before.key,
                    before.ratio(2),
                    after.ratio(2),
                    after.ratio(3),
                    after.ratio(1),
                    after.ratio(FIXED),
                );
            }
        }
    }
    is_sound
}

/// Print the ratios of a set of shaders to the twin.
fn report(stage: &str, name: &str, times: &[&Times]) {
    println!("   {stage}, {name}: {} shaders", times.len());
    if times.is_empty() {
        return;
    }
    println!(
        "   {:<5}{:<20}{:>10}{:>14}{:>13}{:>8}{:>8}{:>8}{:>8}",
        "stage", "", "total ms", "total / MSL", "above fixed", "p10", "median", "p90", "p99"
    );
    let total = |variant: usize| times.iter().map(|times| times.each[variant]).sum::<f64>();
    for (variant, name) in VARIANTS.iter().enumerate() {
        let ratios: Vec<f64> = times.iter().map(|times| times.ratio(variant)).collect();
        println!(
            "   {stage:<5}{name:<20}{:>10.2}{:>14.4}{:>13.4}{:>8.3}{:>8.3}{:>8.3}{:>8.3}",
            total(variant),
            total(variant) / total(0),
            (total(variant) - total(FIXED)) / (total(0) - total(FIXED)),
            percentile(&ratios, 0.1),
            percentile(&ratios, 0.5),
            percentile(&ratios, 0.9),
            percentile(&ratios, 0.99),
        );
    }
}

fn measure(shader: &Shader, rounds: usize, emitters: &mut [Emitter; 2]) -> Result<Times, String> {
    let [plain, strict] = emitters.each_mut().map(|emitter| {
        let air = shader.air(emitter).map(|air| air.bytes().to_vec());
        air.map(Source::Air).map_err(|error| format!("{error:?}"))
    });
    let (plain, strict) = (plain?, strict?);
    let twin = shader.msl();
    let inputs = Inputs::new(1, 1.0, 1.0);
    let msl = Source::Msl(twin.clone());
    let [partner, fixed] = if shader.is_vertex() {
        [
            scene::showing_pixel_stage(&twin),
            scene::plain_vertex_stage(&twin),
        ]
    } else {
        [
            scene::feeding_vertex_stage(&twin, PIXEL_SIZE),
            scene::plain_pixel_stage(shader.colors()),
        ]
    }
    .map(Source::Msl);
    let (call, layout) = match &shader.specialization {
        Specialization::Vertex { kinds, .. } => (
            inputs.vertex_call(*kinds, VERTEX_SIZE, TRIANGLES),
            Layout {
                attributes: 0xFFFF,
                colors: COLORS,
                format: Format::Layers,
            },
        ),
        Specialization::Pixel(variant) => (
            inputs.pixel_call(*variant, PIXEL_SIZE),
            Layout {
                attributes: 0,
                colors: shader.colors(),
                format: Format::Layers,
            },
        ),
    };
    let stages = [&msl, &msl, &plain, &strict, &fixed];
    let mut each = [0.0; VARIANTS.len()];
    let mut instances = None;
    for set in 0..SETS {
        let place = |variant: usize| (variant + set) % VARIANTS.len();
        let mut pairs = [[&msl, &msl]; VARIANTS.len()];
        for (variant, stage) in stages.into_iter().enumerate() {
            pairs[place(variant)] = if shader.is_vertex() {
                [stage, &partner]
            } else {
                [&partner, stage]
            };
        }
        let draw = metal::pipelines(&pairs, layout)?(&call);
        let instances = *instances.get_or_insert_with(|| calibrate(&draw));
        let mut samples = [const { Vec::new() }; VARIANTS.len()];
        for round in 0..rounds {
            for variant in stats::order(round, VARIANTS.len()) {
                samples[variant].push(draw(place(variant), instances).seconds * 1e3);
            }
        }
        for (time, samples) in each.iter_mut().zip(&samples) {
            *time += median(samples) / stats::count(SETS);
        }
    }
    Ok(Times {
        key: shader.key,
        each,
    })
}

/// The number of layers or copies with which the twin takes about [`TARGET`].
///
/// The GPU may run slowly after a pause, so a number has to hold twice.
fn calibrate(draw: &Draw) -> usize {
    let mut instances = 1;
    let mut held = 0;
    while held < 2 && instances < MOST {
        let seconds = (0..3).map(|_| draw(0, instances).seconds);
        let seconds = seconds.fold(f64::INFINITY, f64::min);
        if seconds >= TARGET * 0.8 {
            held += 1;
            continue;
        }
        held = 0;
        let grown = (3..=8)
            .rev()
            .find(|&factor| stats::count(factor) * seconds <= TARGET);
        instances = (instances * grown.unwrap_or(2)).min(MOST);
    }
    instances
}
