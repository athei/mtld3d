//! How long the two emitters take for the same parsed shaders.
//!
//! One thread, one emitter per form that has written every shader before. A
//! round is one pass over all shaders for each variant. The order changes so
//! that every variant follows every other one equally often, as a pass finds
//! the caches in the state the one before it left them in. What a shader
//! returned is dropped outside the time. MSL and AIR both run twice, and the
//! difference between the two runs of one variant is the noise.
//!
//! The total is the median over the rounds of a whole pass. The median and
//! the 90th percentile are over shaders, each with the mean of the middle
//! half of its rounds.
//!
//! Writing the metallib of a function already lowered is a pass of its own.
//! It covers the search for the needed records, the bitcode, the container
//! and its hash. The time of the lowering is what is left of the whole. The
//! records are fresh in the cache in that pass, so its share is a lower bound.

use std::{hint::black_box, time::Instant};

use mtld3d_core::dxso::air::Emitter;

use super::{
    corpus::{Corpus, Shader},
    stats::{Summary, count, median, middle_mean, order, percentile},
};

/// Rounds when the command line names no number.
const ROUNDS: usize = 420;

/// One timed pass over the shaders.
// Copy: a one-byte tag, read out of the order of the passes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Msl,
    Air {
        zero_products: bool,
    },
    /// Only the metallib of a function lowered outside the time.
    Encoding {
        zero_products: bool,
    },
}

const PASSES: [(&str, Pass); 7] = [
    ("MSL", Pass::Msl),
    ("MSL again", Pass::Msl),
    (
        "AIR",
        Pass::Air {
            zero_products: false,
        },
    ),
    (
        "AIR again",
        Pass::Air {
            zero_products: false,
        },
    ),
    (
        "AIR zero products",
        Pass::Air {
            zero_products: true,
        },
    ),
    (
        "  encoding of AIR",
        Pass::Encoding {
            zero_products: false,
        },
    ),
    (
        "  encoding of zero products",
        Pass::Encoding {
            zero_products: true,
        },
    ),
];

/// The emitters, one per form of the products.
struct Emitters([Emitter; 2]);

impl Emitters {
    fn new() -> Self {
        let mut strict = Emitter::new();
        strict.set_zero_products(true);
        Self([Emitter::new(), strict])
    }

    /// Microseconds that `pass` takes for `shader`.
    fn time(&mut self, pass: Pass, shader: &Shader) -> f64 {
        let (start, end) = match pass {
            Pass::Msl => {
                let start = Instant::now();
                let source = black_box(black_box(shader).msl());
                let end = Instant::now();
                drop(source);
                (start, end)
            }
            Pass::Air { zero_products } => {
                let emitter = &mut self.0[usize::from(zero_products)];
                let start = Instant::now();
                let hash = black_box(shader)
                    .air(emitter)
                    .map(|air| black_box(air).hash());
                let end = Instant::now();
                assert!(hash.is_ok(), "the shader had AIR before");
                (start, end)
            }
            Pass::Encoding { zero_products } => {
                let emitter = &mut self.0[usize::from(zero_products)];
                let whole = shader.air(emitter).map(|air| air.hash());
                let start = Instant::now();
                let again = emitter.finish().map(|air| black_box(air).hash());
                let end = Instant::now();
                assert!(whole == again, "the same function has the same metallib");
                (start, end)
            }
        };
        (end - start).as_secs_f64() * 1e6
    }
}

pub fn run(corpus: &Corpus, rounds: Option<usize>) {
    let rounds = rounds.unwrap_or(ROUNDS);
    let mut emitters = Emitters::new();
    for (_, pass) in PASSES {
        for shader in &corpus.shaders {
            emitters.time(pass, shader);
        }
    }
    let mut samples = PASSES.map(|_| {
        let shaders = corpus.shaders.iter();
        shaders
            .map(|_| Vec::with_capacity(rounds))
            .collect::<Vec<_>>()
    });
    for round in 0..rounds {
        for at in order(round, PASSES.len()) {
            for (shader, samples) in corpus.shaders.iter().zip(&mut samples[at]) {
                samples.push(emitters.time(PASSES[at].1, shader));
            }
        }
    }
    println!(
        "   emission, {rounds} rounds, one thread; reading the clock twice takes {:.3} us, which \
         every number includes",
        clock_cost()
    );
    println!(
        "   {:<5}{:<30}{:>10}{:>11}{:>9}{:>10}{:>16}",
        "stage", "", "total ms", "median us", "p90 us", "/ MSL", "rounds p10-p90"
    );
    let pixels = corpus.stages()[0].1.len();
    for (stage, range) in [("ps", 0..pixels), ("vs", pixels..corpus.shaders.len())] {
        if range.is_empty() {
            continue;
        }
        let mut reference = None;
        for ((name, _), samples) in PASSES.iter().zip(&mut samples) {
            let shaders = &mut samples[range.clone()];
            let totals: Vec<f64> = (0..rounds)
                .map(|round| shaders.iter().map(|samples| samples[round]).sum())
                .collect();
            let total = median(&totals);
            let reference = *reference.get_or_insert(total);
            let each: Vec<f64> = shaders
                .iter_mut()
                .map(|samples| middle_mean(samples))
                .collect();
            let summary = Summary::new(&each);
            println!(
                "   {stage:<5}{name:<30}{:>10.4}{:>11.3}{:>9.3}{:>10.3}{:>7.2}-{:.2}",
                total / 1e3,
                summary.median,
                summary.p90,
                total / reference,
                percentile(&totals, 0.1) / total,
                percentile(&totals, 0.9) / total,
            );
        }
    }
}

/// Microseconds between two readings of the clock.
fn clock_cost() -> f64 {
    const READINGS: usize = 100_000;
    let start = Instant::now();
    for _ in 0..READINGS {
        black_box(Instant::now());
    }
    start.elapsed().as_secs_f64() * 1e6 / count(READINGS)
}
