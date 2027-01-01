//! Compare the AIR emitter with the MSL emitter over shader caches, on the host.
//!
//! Usage: `air_parity <mode> --work DIR [--sample N] [--rounds N] [--zero-products]
//! <source>...`
//!
//! A source is an `mtld3d_shaders.bin`, a directory of `.dxso` files, `fixed`
//! for the synthetic fixed-function keys or `random:N` for N random
//! fixed-function keys of each stage.
//!
//! - `parity`: the pixels of each shader against its MSL twin, and the size
//!   of the machine code. `--rounds` is the number of seeds, `--zero-products`
//!   turns that option of the emitter on.
//! - `emit`: how long the two emitters take, without and with zero products.
//! - `build`: how long Metal takes for a library and a pipeline with nothing
//!   cached, for MSL, for Apple's AIR of that MSL and for ours. It copies
//!   itself into application bundles under the work directory, since Metal
//!   keeps its cache per bundle identifier.
//! - `gpu`: how long the GPU takes for each shader against its MSL twin.
//!
//! A shader the AIR emitter refuses is left out for every form, so all totals
//! of a cache cover the same shaders. `--sample` measures that many of them,
//! spread evenly over the cache. `build` and `gpu` take a sample unless
//! `--sample all` is given, and every output says which it was. Each mode
//! runs a variant twice, or a round again, to show its noise.
//!
//! Nothing is written outside the work directory, which keeps what Apple's
//! compiler made for the next run, and Metal's own caches. Those of `parity`
//! and `gpu` are in `mtld3d.air-parity-run.<pid>` in the user's cache directory
//! and go when the run ends. Ctrl+C, which ends both its processes, can leave
//! them. Time only a
//! `production` build, on a quiet machine:
//! `cargo build --profile production -p mtld3d-core --features
//! mtld3d-core/disk-cache --target aarch64-apple-darwin --example air_parity`.
//! The exit code is a failure when a shader failed or `build` was not cold;
//! pixels that differ are in the report and do not change it.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
};

// A file directly under `examples/` would be built as an example of its own.
#[macro_use]
#[path = "../src/dxso/test_device.rs"]
mod test_device;

#[path = "air_parity/build.rs"]
mod build;
#[path = "air_parity/corpus.rs"]
mod corpus;
#[path = "../src/dxso/air/tests/differences.rs"]
mod differences;
#[path = "air_parity/emit.rs"]
mod emit;
#[path = "emit_corpus/fixed.rs"]
mod fixed;
#[path = "air_parity/gpu.rs"]
mod gpu;
#[path = "air_parity/metal.rs"]
mod metal;
#[path = "air_parity/native.rs"]
mod native;
#[path = "air_parity/own_caches.rs"]
mod own_caches;
#[path = "air_parity/parity.rs"]
mod parity;
#[path = "air_parity/random.rs"]
mod random;
#[path = "air_parity/scene.rs"]
mod scene;
#[path = "air_parity/stats.rs"]
mod stats;
#[path = "air_parity/worker.rs"]
mod worker;

use corpus::Corpus;

/// The allocator of the renderer, which decides part of what the MSL emitter costs.
///
/// Process-wide by nature: a program has one global allocator.
#[global_allocator]
static ALLOCATOR: snmalloc_rs::SnMalloc = snmalloc_rs::SnMalloc;

/// Shaders per cache that `build` measures when the command line names no number.
const BUILD_SAMPLE: usize = 240;
/// As [`BUILD_SAMPLE`], for `gpu`.
const GPU_SAMPLE: usize = 300;

enum Mode {
    Parity,
    Emit,
    Build,
    Gpu,
}

/// The command line.
struct Args {
    mode: Mode,
    work: PathBuf,
    /// How many shaders to measure; `None` for all.
    sample: Option<usize>,
    rounds: Option<usize>,
    zero_products: bool,
    sources: Vec<PathBuf>,
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1).peekable();
    let result = if args.peek().is_some_and(|mode| mode == worker::MODE) {
        worker::serve().map(|()| true)
    } else {
        match parse(args) {
            // Only these make archives, and `build` starts workers with caches of their own.
            Ok(args) if matches!(args.mode, Mode::Parity | Mode::Gpu) => {
                own_caches::run(|| run(&args))
            }
            Ok(args) => run(&args),
            Err(error) => {
                eprintln!("{error}");
                eprintln!(
                    "usage: air_parity <parity|emit|build|gpu> --work DIR [--sample N|all] \
                     [--rounds N] [--zero-products] <source>..."
                );
                return ExitCode::from(2);
            }
        }
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let (mode, mut sample) = match args.next().as_deref() {
        Some("parity") => (Mode::Parity, None),
        Some("emit") => (Mode::Emit, None),
        Some("build") => (Mode::Build, Some(BUILD_SAMPLE)),
        Some("gpu") => (Mode::Gpu, Some(GPU_SAMPLE)),
        mode => return Err(format!("no mode {}", mode.unwrap_or("given"))),
    };
    let (mut work, mut rounds, mut zero_products) = (None, None, false);
    let mut sources = Vec::new();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        let number = |value: &str| {
            let number = value.parse().ok().filter(|&number| number > 0);
            number.ok_or_else(|| format!("{value} is no positive number"))
        };
        match arg.as_str() {
            "--work" => work = Some(PathBuf::from(value()?)),
            "--sample" => {
                let value = value()?;
                sample = if value == "all" {
                    None
                } else {
                    Some(number(&value)?)
                };
            }
            "--rounds" => rounds = Some(number(&value()?)?),
            "--zero-products" => zero_products = true,
            flag if flag.starts_with("--") => return Err(format!("no option {flag}")),
            _ => sources.push(arg.into()),
        }
    }
    if zero_products && !matches!(mode, Mode::Parity) {
        return Err("--zero-products is for parity; the other modes measure both".to_owned());
    }
    if sources.is_empty() {
        return Err("no source given".to_owned());
    }
    Ok(Args {
        mode,
        work: work.ok_or("--work is missing")?,
        sample,
        rounds,
        zero_products,
        sources,
    })
}

fn run(args: &Args) -> Result<bool, String> {
    let at_work = |error| format!("{}: {error}", args.work.display());
    fs::create_dir_all(&args.work).map_err(at_work)?;
    let work = fs::canonicalize(&args.work).map_err(at_work)?;
    println!(
        "air_parity: layer {} image {} assertions {}",
        mtld3d_shared::identity::BUILD,
        mtld3d_shared::identity::image_id().unwrap_or_else(|| "unknown".to_owned()),
        if cfg!(debug_assertions) {
            "ON, times are not to be used"
        } else {
            "off"
        }
    );
    println!("load averages before: {}", load());
    let mut is_sound = true;
    for path in &args.sources {
        let mut corpus = Corpus::load(path)?;
        if corpus.shaders.is_empty() {
            continue;
        }
        is_sound &= measure(args, &mut corpus, &work)?;
    }
    println!("\nload averages after: {}", load());
    Ok(is_sound)
}

fn measure(args: &Args, corpus: &mut Corpus, work: &Path) -> Result<bool, String> {
    if matches!(args.mode, Mode::Build) {
        return build::run(corpus, args.sample, args.rounds, work);
    }
    corpus.sample(args.sample);
    Ok(match args.mode {
        Mode::Parity => parity::run(corpus, args.rounds, args.zero_products, work),
        Mode::Gpu => gpu::run(corpus, args.rounds, work),
        Mode::Emit | Mode::Build => {
            emit::run(corpus, args.rounds);
            true
        }
    })
}

/// How busy the machine was over the last 1, 5 and 15 minutes.
fn load() -> String {
    Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .map_or_else(
            |error| error.to_string(),
            |output| String::from_utf8_lossy(&output.stdout).trim().to_owned(),
        )
}
