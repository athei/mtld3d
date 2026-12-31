//! How long Metal takes for the first library and pipeline of each shader.
//!
//! Four forms of every shader: the MSL source, the AIR Apple's compiler makes
//! of that source ahead of time, and ours without and with zero products.
//! Apple's AIR is built twice, and the difference between the two is the
//! noise. Each of the five has a [`Worker`] of its own, and one worker works
//! at a time on one thread. The workers take turns shader by shader, in an
//! order in which each follows every other one equally often, so the forms of
//! one shader are built within milliseconds of each other. Every round starts
//! new workers with new identifiers and so with empty caches. A shader's time
//! is the median over the rounds.
//!
//! After the last round one more set of workers takes the identifiers of the
//! first round. Rounds that take the same time and a repetition that takes
//! almost none show that the rounds were cold.
//!
//! The other stage of every pipeline is built before the clock starts. A
//! shader is left out when one of its forms has the content of an earlier
//! shader's, as Metal would find that one in its cache.

use std::{
    fs,
    hash::Hasher,
    io,
    path::{Path, PathBuf},
    process::{self, Command},
    sync::atomic::AtomicBool,
    time::Instant,
};

use mtld3d_core::{dxso::air::Emitter, startup_work};
use rustc_hash::FxHashSet;
use xxhash_rust::xxh3::Xxh3;

use super::{
    corpus::{Corpus, Shader},
    scene,
    stats::{Summary, median, order, percentile},
    worker::{self, Built, Request, Worker},
};

/// Rounds when the command line names no number.
const ROUNDS: usize = 3;
/// What the runtime compiles MSL with, for Apple's compiler.
const FLAGS: [&str; 6] = [
    "-std=macos-metal2.4",
    "-mmacosx-version-min=26.0",
    "-fpreserve-invariance",
    "-ffast-math",
    "-O2",
    "-w",
];
const FORMS: [&str; 5] = [
    "MSL source",
    "Apple's AIR",
    "AIR",
    "AIR zero products",
    "Apple's AIR again",
];
/// The form the others are compared with.
const REFERENCE: usize = 1;
/// The largest part of a cold round that the repetition may take.
const WARM_SHARE: f64 = 0.25;
/// The largest part by which the cold rounds may differ.
const ROUND_SPREAD: f64 = 0.1;

/// The files of one shader.
struct Job {
    key: u64,
    is_vertex: bool,
    colors: usize,
    /// In the order of [`FORMS`].
    forms: [PathBuf; FORMS.len()],
    partner: PathBuf,
}

impl Job {
    fn request(&self, form: usize) -> Request<'_> {
        Request {
            stage: &self.forms[form],
            partner: &self.partner,
            is_vertex: self.is_vertex,
            colors: self.colors,
        }
    }
}

/// The times of one pass over the jobs, per form.
type Pass = [Vec<Built>; FORMS.len()];

pub fn run(
    corpus: &mut Corpus,
    sample: Option<usize>,
    rounds: Option<usize>,
    work: &Path,
) -> Result<bool, String> {
    let rounds = rounds.unwrap_or(ROUNDS).max(2);
    drop_repeated(corpus);
    let grown = corpus.sample(sample);
    let folder = work.join(format!("run-{}", process::id()));
    let text = |error: io::Error| error.to_string();
    fs::create_dir_all(&folder).map_err(text)?;
    let started = Instant::now();
    let jobs = prepare(&corpus.shaders, &folder, &work.join("apple"))?;
    println!(
        "   {} shaders prepared in {:.0} s, outside every time below",
        jobs.len(),
        started.elapsed().as_secs_f64()
    );
    let identifiers: Vec<_> = (0..rounds)
        .map(|round| {
            let run = format!("mtld3d.air-parity.{}.{}", process::id(), corpus.name);
            std::array::from_fn(|form| format!("{run}.{round}.{form}"))
        })
        .collect();
    let started = Instant::now();
    let mut passes = Vec::new();
    for (round, identifiers) in identifiers.iter().enumerate() {
        for identifier in identifiers {
            if worker::cache_folder(identifier).map_err(text)?.exists() {
                return Err(format!("{identifier} already has a cache"));
            }
        }
        passes.push(build_all(&jobs, identifiers, round, &folder)?);
    }
    let took = started.elapsed().as_secs_f64();
    let again = build_all(&jobs, &identifiers[0], 0, &folder)?;
    for identifier in identifiers.iter().flatten() {
        worker::remove(&folder, identifier).map_err(text)?;
    }
    fs::remove_dir_all(&folder).map_err(text)?;
    println!(
        "   library and pipeline, {rounds} cold rounds in {took:.0} s, one thread; all shaders \
         would take {:.0} s",
        took * grown
    );
    report_times(&jobs, &passes);
    Ok(report_coldness(&jobs, &passes, &again))
}

/// Leave out shaders one of whose forms another shader before them has.
fn drop_repeated(corpus: &mut Corpus) {
    let mut emitters = [Emitter::new(), Emitter::new()];
    emitters[1].set_zero_products(true);
    let mut sources = FxHashSet::default();
    let mut libraries = [FxHashSet::default(), FxHashSet::default()];
    let (mut same_source, mut same_air) = (0, 0);
    corpus.shaders.retain(|shader| {
        if !sources.insert(hash(shader.msl().as_bytes())) {
            same_source += 1;
            return false;
        }
        let mut is_new = true;
        for (seen, emitter) in libraries.iter_mut().zip(&mut emitters) {
            let air = shader.air(emitter).expect("the shader had AIR before");
            is_new &= seen.insert(air.hash());
        }
        same_air += usize::from(!is_new);
        is_new
    });
    println!(
        "   left out: {same_source} shaders with the MSL of an earlier one, {same_air} more with \
         its AIR; {} are left",
        corpus.shaders.len()
    );
}

fn hash(bytes: &[u8]) -> u64 {
    let mut hash = Xxh3::new();
    hash.write(bytes);
    hash.finish()
}

/// Write the forms of every shader, and leave out what Apple's compiler makes equal.
fn prepare(shaders: &[Shader], folder: &Path, apple: &Path) -> Result<Vec<Job>, String> {
    let text = |error: io::Error| error.to_string();
    fs::create_dir_all(apple).map_err(text)?;
    let version = Command::new("xcrun")
        .args(["metal", "--version"])
        .output()
        .map_err(text)?;
    let compiler = hash(&version.stdout) ^ hash(FLAGS.join(" ").as_bytes());
    let jobs = startup_work::map(shaders, &AtomicBool::new(false), |shader| {
        let name = |extension: &str| folder.join(format!("{:016x}.{extension}", shader.key));
        let twin = shader.msl();
        let partner = if shader.is_vertex() {
            scene::plain_pixel_stage(1)
        } else {
            scene::feeding_vertex_stage(&twin, 1)
        };
        let apple_air = compile(&twin, compiler, apple)?;
        let forms = [
            name("metal"),
            apple_air.clone(),
            name("air.metallib"),
            name("zero.metallib"),
            apple_air,
        ];
        fs::write(&forms[0], &twin).map_err(text)?;
        for (path, zero_products) in forms[2..4].iter().zip([false, true]) {
            let mut emitter = Emitter::new();
            emitter.set_zero_products(zero_products);
            let air = shader
                .air(&mut emitter)
                .map_err(|error| format!("{error:?}"))?;
            fs::write(path, air.bytes()).map_err(text)?;
        }
        Ok::<_, String>(Job {
            key: shader.key,
            is_vertex: shader.is_vertex(),
            colors: shader.colors(),
            forms,
            partner: compile(&partner, compiler, apple)?,
        })
    });
    let mut seen = FxHashSet::default();
    let mut kept = Vec::new();
    for (_, job) in jobs {
        let job = job?;
        let library = fs::read(&job.forms[REFERENCE]).map_err(text)?;
        if seen.insert(content_tag(&library)?) {
            kept.push(job);
        }
    }
    if kept.len() < shaders.len() {
        println!(
            "   {} more left out because Apple's AIR of an earlier one is the same",
            shaders.len() - kept.len()
        );
    }
    Ok(kept)
}

/// The metallib Apple's compiler makes of a source, from an earlier run if there is one.
fn compile(source: &str, compiler: u64, folder: &Path) -> Result<PathBuf, String> {
    let name = format!("{:016x}", hash(source.as_bytes()) ^ compiler);
    let path = folder.join(format!("{name}.metallib"));
    if path.exists() {
        return Ok(path);
    }
    // Two shaders with one partner may compile it at the same time.
    let unique = format!("{name}-{:?}", std::thread::current().id());
    let input = folder.join(format!("{unique}.metal"));
    let output = folder.join(format!("{unique}.metallib"));
    let text = |error: io::Error| error.to_string();
    fs::write(&input, source).map_err(text)?;
    let result = Command::new("xcrun")
        .arg("metal")
        .args(FLAGS)
        .arg(&input)
        .arg("-o")
        .arg(&output)
        .output()
        .map_err(text)?;
    if !result.status.success() {
        let message = String::from_utf8_lossy(&result.stderr);
        return Err(format!("xcrun metal {}: {message}", input.display()));
    }
    fs::remove_file(&input).map_err(text)?;
    fs::rename(&output, &path).map_err(text)?;
    Ok(path)
}

/// The hash a metallib gives for its function, by which Metal finds it in the cache.
fn content_tag(library: &[u8]) -> Result<[u8; 32], String> {
    const TAG: &[u8] = b"HASH\x20\x00";
    library
        .windows(TAG.len())
        .position(|window| window == TAG)
        .and_then(|at| library.get(at + TAG.len()..at + TAG.len() + 32))
        .and_then(|hash| hash.try_into().ok())
        .ok_or_else(|| "a metallib has no HASH tag".to_owned())
}

/// Build every form of every job once, with a worker per identifier.
///
/// Each round gives a shader another order of the forms.
fn build_all(
    jobs: &[Job],
    identifiers: &[String; FORMS.len()],
    round: usize,
    folder: &Path,
) -> Result<Pass, String> {
    let text = |error: io::Error| error.to_string();
    let mut workers = Vec::new();
    for identifier in identifiers {
        workers.push(Worker::start(folder, identifier).map_err(text)?);
    }
    for job in jobs {
        for worker in &mut workers {
            worker.meet(&job.request(REFERENCE))?;
        }
    }
    let mut pass = Pass::default();
    for (number, job) in jobs.iter().enumerate() {
        for form in order(number + round * (FORMS.len() + 2), FORMS.len()) {
            let built = workers[form].build(&job.request(form));
            pass[form].push(
                built.map_err(|error| format!("{:016x}, {}: {error}", job.key, FORMS[form]))?,
            );
        }
    }
    for worker in workers {
        worker.stop().map_err(text)?;
    }
    Ok(pass)
}

fn whole(built: &Built) -> f64 {
    built.library + built.pipeline
}

fn report_times(jobs: &[Job], passes: &[Pass]) {
    println!(
        "   {:<5}{:<20}{:>10}{:>12}{:>11}{:>9}{:>15}   each round",
        "stage", "", "total ms", "library ms", "median ms", "p90 ms", "/ Apple's AIR"
    );
    for (stage, is_vertex) in [("ps", false), ("vs", true)] {
        let members: Vec<_> = (0..jobs.len())
            .filter(|&at| jobs[at].is_vertex == is_vertex)
            .collect();
        if members.is_empty() {
            continue;
        }
        let over_rounds = |form: usize, time: fn(&Built) -> f64| -> Vec<f64> {
            let shader = |&at: &usize| {
                let rounds: Vec<_> = passes.iter().map(|pass| time(&pass[form][at])).collect();
                median(&rounds)
            };
            members.iter().map(shader).collect()
        };
        let round_total = |pass: &Pass, form: usize| -> f64 {
            members.iter().map(|&at| whole(&pass[form][at])).sum()
        };
        let reference = Summary::new(&over_rounds(REFERENCE, whole)).total;
        for (form, name) in FORMS.iter().enumerate() {
            let summary = Summary::new(&over_rounds(form, whole));
            let library: f64 = over_rounds(form, |built| built.library).iter().sum();
            let rounds = passes.iter().map(|pass| {
                let ratio = round_total(pass, form) / round_total(pass, REFERENCE);
                format!("{ratio:.3}")
            });
            println!(
                "   {stage:<5}{name:<20}{:>10.1}{library:>12.1}{:>11.2}{:>9.2}{:>15.3}   {}",
                summary.total,
                summary.median,
                summary.p90,
                summary.total / reference,
                rounds.collect::<Vec<_>>().join(" ")
            );
        }
    }
}

/// Print the total of every pass and whether they show empty caches.
fn report_coldness(jobs: &[Job], passes: &[Pass], again: &Pass) -> bool {
    println!(
        "   coldness, total ms of {} shaders: a new identifier every round, then the first again",
        jobs.len()
    );
    let mut is_cold = true;
    for (form, name) in FORMS.iter().enumerate() {
        let total = |pass: &Pass| pass[form].iter().map(whole).sum::<f64>();
        let rounds: Vec<f64> = passes.iter().map(total).collect();
        let (low, high) = (percentile(&rounds, 0.0), percentile(&rounds, 1.0));
        let hits = (0..jobs.len())
            .filter(|&at| {
                let times: Vec<_> = passes.iter().map(|pass| whole(&pass[form][at])).collect();
                percentile(&times, 0.0) < WARM_SHARE * median(&times)
            })
            .count();
        let unmoved = (0..jobs.len())
            .filter(|&at| {
                let times: Vec<_> = passes.iter().map(|pass| whole(&pass[form][at])).collect();
                median(&times) < 2.0 * whole(&again[form][at])
            })
            .count();
        let warm = total(again) / rounds[0];
        let is_sound =
            warm < WARM_SHARE && high / low < 1.0 + ROUND_SPREAD && hits == 0 && unmoved == 0;
        is_cold &= is_sound;
        let listed: Vec<_> = rounds.iter().map(|total| format!("{total:.1}")).collect();
        println!(
            "   {name:<20}{}  then {:.1} ({:.1} % of the first): {}; {hits} shaders with a round \
             below a quarter of their median, {unmoved} less than twice their repetition",
            listed.join("  "),
            total(again),
            warm * 100.0,
            if is_sound { "cold" } else { "NOT SHOWN COLD" }
        );
    }
    if !is_cold {
        println!(
            "   the times above are not to be used: a form was warm, or the machine was not quiet"
        );
    }
    is_cold
}
