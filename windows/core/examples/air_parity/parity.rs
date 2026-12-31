//! Whether each shader draws what its MSL twin draws, and with how much machine code.
//!
//! Both are drawn into float targets with the same inputs, under several
//! seeds, and every number of every target and of the depth is compared. A
//! shader whose seeds draw nothing gets inputs of other sizes until one does.
//!
//! An `exp`, `pow` or `lit` that overflows gives a finite number here and
//! infinity in the twin, on purpose. Every shader is therefore drawn a third
//! time with infinite powers, and a difference that is gone then is counted
//! as that and not as a difference.
//!
//! The code size is the `__text` of the stage in a Metal binary archive of a
//! pipeline with the formats a game uses.

use std::{path::Path, process, sync::atomic::AtomicBool};

use mtld3d_core::{dxso::air::Emitter, startup_work};

use super::{
    corpus::{Corpus, Recipe, Shader},
    metal::{self, ALL_ATTRIBUTES, Format, Layout, Source},
    native,
    scene::{self, Agreement, COLORS, Inputs},
    stats::{percentile, ratio},
};

/// Draws of every shader when the command line names no number.
const SEEDS: usize = 3;
/// Further draws of a shader that has drawn nothing yet.
const RETRIES: usize = 24;
/// Width of the targets of a pixel shader.
const PIXEL_SIZE: usize = 16;
/// Shaders in every listing.
const LISTED: usize = 10;

/// What came out for one shader.
struct Checked {
    agreement: Agreement,
    /// Machine code of the AIR shader and of its twin.
    code: [Vec<u8>; 2],
}

/// The classes a shader is counted in by the numbers it drew.
const CLASSES: [&str; 6] = [
    "bit equal",
    "close",
    "only a finite overflow",
    "twin not finite",
    "DIFFERENT",
    "drew nothing",
];

impl Checked {
    /// The index of the shader's class in [`CLASSES`].
    const fn class(&self) -> usize {
        let agreement = &self.agreement;
        if agreement.different > 0 {
            4
        } else if agreement.not_finite > 0 {
            3
        } else if agreement.bounded > 0 {
            2
        } else if agreement.close > 0 {
            1
        } else if agreement.drawn > 0 {
            0
        } else {
            5
        }
    }
}

pub fn run(corpus: &Corpus, seeds: Option<usize>, zero_products: bool, work: &Path) -> bool {
    let seeds = seeds.unwrap_or(SEEDS);
    println!(
        "   pixels and machine code, {seeds} seeds, AIR with zero products {}",
        if zero_products { "on" } else { "off" }
    );
    let checked = startup_work::map(&corpus.shaders, &AtomicBool::new(false), |shader| {
        check(shader, seeds, zero_products, work)
    });
    let mut is_sound = true;
    let mut pixels = Vec::new();
    for ((_, checked), shader) in checked.into_iter().zip(&corpus.shaders) {
        match checked {
            Ok(checked) => pixels.push((shader, checked)),
            Err(error) => {
                is_sound = false;
                println!("   FAILED {} {:016x}: {error}", shader.stage(), shader.key);
            }
        }
    }
    for stage in ["ps", "vs"] {
        let shaders: Vec<_> = pixels
            .iter()
            .filter(|(shader, _)| shader.stage() == stage)
            .collect();
        if !shaders.is_empty() {
            report_pixels(stage, &shaders);
            report_code(stage, &shaders);
        }
    }
    is_sound
}

fn check(
    shader: &Shader,
    seeds: usize,
    zero_products: bool,
    work: &Path,
) -> Result<Checked, String> {
    let mut emitter = Emitter::new();
    emitter.set_zero_products(zero_products);
    let air = shader.air(&mut emitter).map(|air| air.bytes().to_vec());
    let air = Source::Air(air.map_err(|error| format!("{error:?}"))?);
    emitter.set_infinite_powers(true);
    let infinite = shader.air(&mut emitter).map(|air| air.bytes().to_vec());
    let infinite = Source::Air(infinite.map_err(|error| format!("{error:?}"))?);
    let twin = shader.twin();
    let is_vertex = shader.is_vertex();
    let partner = Source::Msl(if is_vertex {
        scene::showing_pixel_stage(&twin)
    } else {
        scene::feeding_vertex_stage(&twin, PIXEL_SIZE)
    });
    let msl = Source::Msl(twin);
    let pair = |stage| {
        if is_vertex {
            [stage, &partner]
        } else {
            [&partner, stage]
        }
    };
    let layout = Layout {
        attributes: if is_vertex { ALL_ATTRIBUTES } else { 0 },
        colors: COLORS,
        format: Format::Numbers,
    };
    let bind = metal::pipelines(&[pair(&air), pair(&msl), pair(&infinite)], layout)?;
    let mut agreement = Agreement::default();
    for seed in 1..=seeds + RETRIES {
        let mut inputs = if seed <= seeds {
            Inputs::new(widen(seed), 1.0, 1.0)
        } else if agreement.drawn > 0 {
            break;
        } else {
            let constants = [512.0, 0.1, 1.0, 30.0][seed % 4];
            Inputs::new(widen(seed), constants, [600.0, 1.0][seed % 2])
        };
        match shader.recipe {
            Recipe::FixedVertex(_) => inputs.fit_vertex_format(),
            Recipe::FixedPixel { .. } => inputs.fit_texture_stages(),
            _ => {}
        }
        let (kinds, variant) = shader.draw();
        let draw = bind(&if is_vertex {
            inputs.point_call(kinds)
        } else {
            inputs.pixel_call(variant, PIXEL_SIZE)
        });
        let [air, msl, infinite] = [0, 1, 2].map(|pipeline| draw(pipeline, 1).pixels);
        if is_vertex {
            agreement.add_positions(&air[0], &msl[0]);
        }
        agreement.add(&air, &msl, &infinite);
    }
    Ok(Checked {
        agreement,
        code: machine_code(shader, [&air, &Source::Msl(shader.msl())], work)?,
    })
}

/// The machine code of a shader's forms in a pipeline with the formats a game uses.
pub fn machine_code<const N: usize>(
    shader: &Shader,
    forms: [&Source; N],
    work: &Path,
) -> Result<[Vec<u8>; N], String> {
    let is_vertex = shader.is_vertex();
    let layout = Layout {
        attributes: if is_vertex { ALL_ATTRIBUTES } else { 0 },
        colors: shader.colors(),
        format: Format::Game,
    };
    let scratch = work.join(format!("{}-{:016x}.archive", process::id(), shader.key));
    let partner = Source::Msl(if is_vertex {
        scene::plain_pixel_stage(1)
    } else {
        scene::feeding_vertex_stage(&shader.msl(), PIXEL_SIZE)
    });
    let mut codes = [const { Vec::new() }; N];
    for (code, stage) in codes.iter_mut().zip(forms) {
        let [vertex, pixel] = if is_vertex {
            [stage, &partner]
        } else {
            [&partner, stage]
        };
        *code = native::code(&metal::archive(vertex, pixel, layout, &scratch)?, is_vertex)?;
    }
    Ok(codes)
}

fn widen(seed: usize) -> u64 {
    u64::try_from(seed).expect("a small number")
}

fn report_pixels(stage: &str, shaders: &[&(&Shader, Checked)]) {
    let counts = CLASSES.iter().enumerate().map(|(class, name)| {
        let members = shaders
            .iter()
            .filter(|(_, checked)| checked.class() == class);
        format!("{name} {}", members.count())
    });
    let counts = counts.collect::<Vec<_>>().join(", ");
    println!("   {stage} pixels of {} shaders: {counts}", shaders.len());
    let sum = |number: fn(&Agreement) -> usize| -> usize {
        shaders
            .iter()
            .map(|(_, checked)| number(&checked.agreement))
            .sum()
    };
    println!(
        "   {stage} numbers: equal {}, close {}, only a finite overflow {}, twin not finite {}, \
         different {}",
        sum(|agreement| agreement.equal),
        sum(|agreement| agreement.close),
        sum(|agreement| agreement.bounded),
        sum(|agreement| agreement.not_finite),
        sum(|agreement| agreement.different),
    );
    if stage == "vs" {
        let moved = shaders
            .iter()
            .filter(|(_, checked)| checked.agreement.positions > 0);
        println!(
            "   vs positions: {} shaders with another bit in depth or w",
            moved.count()
        );
    }
    let mut different: Vec<_> = shaders
        .iter()
        .filter(|(_, checked)| checked.agreement.different > 0)
        .collect();
    different.sort_by_key(|(_, checked)| std::cmp::Reverse(checked.agreement.different));
    for (shader, checked) in different.iter().take(LISTED) {
        let agreement = &checked.agreement;
        let [air, msl] = agreement.example.unwrap_or_default();
        println!(
            "      {:016x}: {} numbers differ, first {air} and {msl} in the twin",
            shader.key, agreement.different
        );
    }
}

fn report_code(stage: &str, shaders: &[&(&Shader, Checked)]) {
    let [mut identical, mut same_size, mut smaller, mut larger] = [0_usize; 4];
    let mut ratios = Vec::new();
    let mut sizes = [0; 2];
    for (shader, checked) in shaders {
        let [air, msl] = &checked.code;
        *match air.len().cmp(&msl.len()) {
            std::cmp::Ordering::Equal if air == msl => &mut identical,
            std::cmp::Ordering::Equal => &mut same_size,
            std::cmp::Ordering::Less => &mut smaller,
            std::cmp::Ordering::Greater => &mut larger,
        } += 1;
        sizes[0] += air.len();
        sizes[1] += msl.len();
        ratios.push((
            ratio(air.len(), msl.len()),
            shader.key,
            air.len(),
            msl.len(),
        ));
    }
    println!(
        "   {stage} machine code: identical {identical}, same size {same_size}, smaller {smaller}, \
         larger {larger}"
    );
    ratios.sort_by(|a, b| b.0.total_cmp(&a.0));
    let each: Vec<f64> = ratios.iter().map(|(ratio, ..)| *ratio).collect();
    println!(
        "   {stage} code bytes: AIR {}, MSL {}, ratio {:.4}; per shader p10 {:.3}, median {:.3}, \
         p90 {:.3}",
        sizes[0],
        sizes[1],
        ratio(sizes[0], sizes[1]),
        percentile(&each, 0.1),
        percentile(&each, 0.5),
        percentile(&each, 0.9),
    );
    for (ratio, key, air, msl) in ratios.iter().take(LISTED).filter(|entry| entry.0 > 1.0) {
        println!("      {key:016x}: {ratio:.3}, {air} bytes against {msl}");
    }
}
