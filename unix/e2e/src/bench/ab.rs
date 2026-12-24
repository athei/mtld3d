//! Run the benchmarks against the two legs, interleaved, and check every run as it lands.
//!
//! A round of a leg is one process of the candidate's test binary running
//! every selected benchmark it carries, with libtest's `--ignored` on one
//! thread, under the leg's Wine loader and prefix (`make bench-ab` gives both
//! legs one of each and each leg's processes its own layer directory as
//! `WINEDLLPATH`, [`LegSpec::dlls`]) and with `log.dir` pointed
//! at `<out>/<leg>/<round>`, where each benchmark writes its
//! `bench-<name>.metrics` and names itself in it (`meta test`). Round `r`
//! runs the base first when `r` is even and the candidate first when it is
//! odd. Before round 0 both legs run one unmeasured round, the base first,
//! into `<out>/<leg>/warmup` (see [`schedule`]). The benchmarks run in
//! libtest's order, by test path, the same in both legs and every round,
//! so what one leaves in the process for the
//! next (the process-wide pipeline cache, the page-box pool, the address
//! space its memory rows sample) is the same on both sides of each pair;
//! each still creates its own device, whose first perf window opens with
//! it, and warms up and aligns its span as it does alone. After the last
//! round, each benchmark whose metrics declare `shape` lines
//! runs once more in either leg with the pass trace on, into
//! `<out>/<leg>/shape/<test>`; that run is never timed (the trace costs
//! frame time), and its layer log is the pass shape `compare` diffs between
//! the legs. It is stopped once the log holds enough steady submissions
//! (`shape::Watch`), so it writes no metrics: its build is checked from the
//! log's identity lines instead, against the leg's stamp and the images the
//! leg's timed rounds loaded. A benchmark without `shape` lines gets no
//! shape run, with a note: its frame is not meant to be steady. A
//! benchmark that fails or writes no metrics file, a process whose files
//! report a layer stamp other than its leg's, or a pair of rounds whose
//! images do not follow the legs' layer directories ([`check_routing`]),
//! ends the whole A/B run at once, naming the benchmark: every number after
//! it would be measured against the wrong build or none.
//!
//! The host emitter benchmark, when the run has one, runs the first
//! benchmark processes, in rounds of its own before the end-to-end
//! benchmarks (only the short Wine process that lists them comes before),
//! so that no benchmark's Wine process is still exiting while it times host
//! code, and without a shape run. It is host code, so each leg runs its own
//! tree's `emit_corpus`, built with that leg's profile, with `--metrics`
//! pointed at the same round directory, and the run is checked the same
//! way.

use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    process::{Command, ExitCode, Stdio},
    thread,
    time::{Duration, Instant, SystemTime},
};

use super::{
    Leg, SAME_IMAGE_FILE, SHAPE_DIR, WARMUP_DIR, WINE_FILE,
    compare::Options,
    confirm, machine,
    metrics::{self, Class, MetricsFile},
    shape::{self, Identity, SHAPE_RUST_LOG},
};
use crate::{
    attribute::{self, BinaryOutcome, Launcher as _, ListError, Report, TestResult, Verdict},
    binary::{BinaryLauncher, binary_name, stderr_tail},
    run::{ExitKind, Loader},
    select::{selected, test_id},
};

/// Where a leg's layer directory holds the `d3d9.dll` a benchmark binary of each arch loads.
///
/// The arch is the binary's own, as its metrics name it (`meta arch`). The
/// i686 binary loads the i686 build from `i386-windows`; the `x86_64` binary
/// runs as an ARM64EC process and loads the ARM64X build from
/// `aarch64-windows`, Wine's directory for both halves.
pub const LAYER_D3D9: [(&str, &str); 2] = [
    ("i686", "i386-windows/d3d9.dll"),
    ("x86_64", "aarch64-windows/d3d9.dll"),
];

/// Where a leg's layer directory holds `mtld3d.so`.
pub const LAYER_UNIX: &str = "aarch64-unix/mtld3d.so";

/// How progress lines and errors name the host emitter benchmark, and the filter that selects it.
pub const HOST_ID: &str = "host::emit_corpus";

/// The metric a progress line shows, when the benchmark reports it.
const PROGRESS_METRIC: &str = "frame.p50";

/// The name under a run directory where a benchmark finds the staged shader caches.
const CORPUS_LINK: &str = "corpus";

/// The file in a round directory that keeps what the host benchmark printed.
const HOST_LOG: &str = "host-emit.log";

/// How long to sleep between two looks at a running host benchmark.
const HOST_POLL: Duration = Duration::from_millis(50);

/// How many of its last lines a failed host benchmark's error quotes.
const HOST_TAIL_LINES: usize = 15;

/// The image value of a binary whose log line names none, as the metrics files write it.
const UNKNOWN_IMAGE: &str = "unknown";

/// The meta key in which a benchmark names the libtest path of the test that wrote the file.
const TEST_META: &str = "test";

/// One leg: the Wine that runs it, its prefix, and the layer stamp its runs must report.
#[derive(Debug)]
pub struct LegSpec {
    /// The Wine loader the leg's processes start through.
    pub wine: PathBuf,
    /// The prefix the leg's processes run in.
    pub prefix: PathBuf,
    /// The `meta layer` value every metrics file of the leg must carry.
    pub stamp: String,
    /// Replace the shared `--config` for this leg when supplied, including an empty value.
    pub config: Option<String>,
    /// The directory the leg's layer loads from, given to its processes as `WINEDLLPATH`.
    ///
    /// It holds the layer the way the Wine's own `mtld3d` tree does
    /// ([`LAYER_D3D9`], [`LAYER_UNIX`]). With it both legs can run in one
    /// Wine tree and one prefix, so one wineserver, whose own `mtld3d` tree
    /// then holds no layer: a process that misses its directory finds no
    /// `d3d9.dll`. `None` loads whatever the Wine tree holds.
    pub dlls: Option<PathBuf>,
}

/// A parsed `bench-ab` invocation.
#[derive(Debug)]
pub struct AbConfig {
    pub base: LegSpec,
    pub cand: LegSpec,
    /// The candidate's test binaries; their `#[ignore]`d tests are the benchmarks.
    pub exes: Vec<PathBuf>,
    /// Patterns selecting the benchmarks by test id; none selects every one.
    pub benches: Vec<String>,
    /// Rounds per benchmark, each one run of either leg.
    pub runs: u32,
    /// The A/B directory the runs write into.
    pub out: PathBuf,
    /// The default `MTLD3D_CONFIG`, used when a leg has no override, before its `log.dir`.
    pub config: String,
    /// How long a run may go without a line before it counts as hung.
    pub timeout: Duration,
    /// Maximum wait for three quiet machine samples before each timed process; zero disables it.
    pub wait_idle: Duration,
    pub options: Options,
    /// Where the report is written besides stdout.
    pub report: Option<PathBuf>,
    /// The host emitter benchmark, when both trees have one.
    pub host: Option<HostBench>,
    /// The staged shader caches, linked into every end-to-end run's directory as `corpus`.
    pub corpus_dir: Option<PathBuf>,
    /// The first run's A/B directory when this is its confirmation run ([`confirm`]).
    ///
    /// The benchmarks to run are the ones that first run named; `benches`
    /// is ignored, and the host emitter runs only when it is one of them.
    pub confirm: Option<PathBuf>,
}

/// The host emitter benchmark: each leg's own `emit_corpus`, and the caches both read.
#[derive(Debug)]
pub struct HostBench {
    /// The base tree's `emit_corpus`.
    pub base: PathBuf,
    /// The candidate tree's `emit_corpus`.
    pub cand: PathBuf,
    /// Shader caches both legs time besides the synthetic corpora.
    pub corpora: Vec<PathBuf>,
}

/// The images a run loaded: the `d3d9.dll` and the `mtld3d.so`, as the metrics files name them.
#[derive(Debug, PartialEq, Eq)]
pub struct Images {
    pub layer: String,
    pub unix: String,
}

/// One run of the A/B schedule.
#[derive(Debug, PartialEq, Eq)]
pub enum Step {
    /// The unmeasured round in `leg` of the benchmarks of test binary `group`, as a judged one.
    Warmup { group: usize, leg: Leg },
    /// Round `round` in `leg` of the benchmarks of test binary `group`, one process for all.
    Round { group: usize, round: u32, leg: Leg },
    /// The untimed run of benchmark `bench` in `leg` under the pass trace.
    Shape { bench: usize, leg: Leg },
    /// Round `round` of the host emitter benchmark in `leg`.
    Host { round: u32, leg: Leg },
}

/// One benchmark to run: the binary that carries it and its libtest path.
#[derive(Debug)]
pub struct Bench {
    pub exe: PathBuf,
    pub name: String,
    /// `<binary>::<name>`, how progress lines name it.
    pub id: String,
}

/// Run the A/B comparison `config` describes, then judge it.
///
/// # Errors
///
/// Returns a message when the output directory already holds a run, no
/// benchmark is selected, or a run fails or cannot be trusted; the caller
/// exits with code 2.
pub fn run(config: &AbConfig) -> Result<ExitCode, String> {
    let out = std::path::absolute(&config.out)
        .map_err(|e| format!("could not resolve {}: {e}", config.out.display()))?;
    for leg in [Leg::Base, Leg::Cand] {
        let dir = out.join(leg.dir());
        if dir.exists() {
            return Err(format!(
                "{} already holds a run; an A/B run starts from a directory of its own",
                dir.display()
            ));
        }
    }
    let wine = check_wine(&config.base, &config.cand)?;
    let layers = match (&config.base.dlls, &config.cand.dlls) {
        (Some(base), Some(cand)) => Some((LayerFiles::read(base)?, LayerFiles::read(cand)?)),
        _ => None,
    };
    fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let wine_file = out.join(WINE_FILE);
    fs::write(&wine_file, format!("{wine}\n"))
        .map_err(|e| format!("{}: {e}", wine_file.display()))?;
    println!("bench-ab: both legs run {wine}");
    let first_filters = config
        .confirm
        .as_deref()
        .map(confirm::read_filters)
        .transpose()?;
    let filters = first_filters.as_deref().unwrap_or(&config.benches);
    let host = config.host.as_ref().filter(|_| {
        first_filters
            .as_ref()
            .is_none_or(|filters| filters.iter().any(|filter| names_host(filter)))
    });
    if let Some(first) = &config.confirm {
        println!(
            "bench-ab: confirmation run of {} for the regressed rows of {}",
            filters.join(", "),
            first.display()
        );
    }
    let benches = select_benches(config, filters, host.is_some())?;
    if config.options.allow_same_image {
        // Recorded in the directory so that a later `bench-compare` of it
        // allows what this run allowed.
        let marker = out.join(SAME_IMAGE_FILE);
        fs::write(
            &marker,
            "both legs build one commit from a clean tree; they may load one d3d9.dll image\n",
        )
        .map_err(|e| format!("{}: {e}", marker.display()))?;
    }
    let groups = group_by_binary(&benches);
    println!(
        "bench-ab: {} benchmarks in {} process{} a leg a round{}, one unmeasured round and then \
         {} rounds, both legs each round, into {}",
        benches.len(),
        groups.len(),
        if groups.len() == 1 { "" } else { "es" },
        if host.is_some() {
            ", and the host emitter benchmark"
        } else {
            ""
        },
        config.runs,
        out.display()
    );
    // Whether each benchmark's metrics declare its frame in `shape` lines,
    // which is what earns it a shape run after the rounds, and what its
    // rounds wrote that the shape runs are checked against.
    let mut declares_shape = vec![false; benches.len()];
    let mut timed: Vec<Timed> = benches.iter().map(|_| Timed::default()).collect();
    // The Wine installs the legs boot from, whose processes the machine
    // samples count as the run's own.
    let mut wines: Vec<PathBuf> = [&config.base.wine, &config.cand.wine]
        .into_iter()
        .filter_map(|wine| Some(wine.parent()?.parent()?.to_path_buf()))
        .collect();
    wines.dedup();
    for step in schedule(groups.len(), benches.len(), host.is_some(), config.runs) {
        let leg = match &step {
            Step::Warmup { leg, .. }
            | Step::Round { leg, .. }
            | Step::Shape { leg, .. }
            | Step::Host { leg, .. } => leg,
        };
        let spec = match leg {
            Leg::Base => &config.base,
            Leg::Cand => &config.cand,
        };
        match step {
            Step::Warmup { group, leg } => {
                let dir = out.join(leg.dir()).join(WARMUP_DIR);
                for (at, path, file) in
                    run_group(config, spec, &benches, &groups[group], &dir, &wines)?
                {
                    println!(
                        "bench-ab: {} unmeasured round {}: {}",
                        benches[at].id,
                        leg.dir(),
                        progress(&path, &file)
                    );
                }
            }
            Step::Round { group, round, leg } => {
                let dir = out.join(leg.dir()).join(round.to_string());
                for (at, path, file) in
                    run_group(config, spec, &benches, &groups[group], &dir, &wines)?
                {
                    declares_shape[at] |= !file.shape.is_empty();
                    timed[at].note(&leg, &path, &file);
                    if let (Some((base_files, cand_files)), Some(base), Some(cand)) = (
                        &layers,
                        timed[at].images(&Leg::Base),
                        timed[at].images(&Leg::Cand),
                    ) {
                        let arch = file.meta.get("arch").map_or("unknown", String::as_str);
                        check_routing(arch, base_files, cand_files, base, cand)
                            .map_err(|reason| format!("{}: {reason}", benches[at].id))?;
                    }
                    println!(
                        "bench-ab: {} round {}/{} {}: {}",
                        benches[at].id,
                        round + 1,
                        config.runs,
                        leg.dir(),
                        progress(&path, &file)
                    );
                }
            }
            Step::Shape { bench: at, leg } => {
                let bench = &benches[at];
                if !declares_shape[at] {
                    if leg == Leg::Base {
                        println!(
                            "bench-ab: {}: its metrics declare no shape lines, so it gets no \
                             shape run",
                            bench.id
                        );
                    }
                    continue;
                }
                let dir = out
                    .join(leg.dir())
                    .join(SHAPE_DIR)
                    .join(shape::run_dir_name(&bench.name));
                let (log, kind) = run_shape(config, spec, bench, &dir, &timed[at].benches)?;
                let identity = shape::identity(&log)?;
                check_shape_build(&log, &identity, spec, timed[at].images(&leg))?;
                println!(
                    "bench-ab: {} shape run {}: pass trace in {}{}",
                    bench.id,
                    leg.dir(),
                    dir.display(),
                    if kind == ExitKind::Stopped {
                        ", stopped once it held the steady submissions"
                    } else {
                        ""
                    }
                );
            }
            Step::Host { round, leg } => {
                // The schedule has host steps only when the run has the benchmark.
                let Some(host) = host else {
                    continue;
                };
                let exe = match leg {
                    Leg::Base => &host.base,
                    Leg::Cand => &host.cand,
                };
                let dir = out.join(leg.dir()).join(round.to_string());
                machine::keep_when_ready(&dir, "host", &wines, config.wait_idle)?;
                for (path, file) in &run_host(exe, &host.corpora, &dir, config.timeout)? {
                    check_stamp(path, file, spec)?;
                    println!(
                        "bench-ab: {HOST_ID} round {}/{} {}: {}",
                        round + 1,
                        config.runs,
                        leg.dir(),
                        progress(path, file)
                    );
                }
            }
        }
    }
    confirm::judge(
        &out,
        config.confirm.as_deref(),
        &config.options,
        config.report.as_deref(),
        Some(&confirm::own_report(&out)),
    )
}

/// The order of the runs, the leg that goes first alternating from round to round.
///
/// The host emitter benchmark, when there is one (`host`), runs its rounds
/// first, both legs back to back, the base first on even rounds, as the
/// run's first benchmark processes: it times host code, and before any
/// end-to-end benchmark's process has run none is still exiting (its
/// session tearing down, the kill of a stopped shape run) on the cores it
/// measures; only the short `--list` of the benchmarks runs under Wine
/// before it. Then every round runs each
/// of the `groups` test binaries' processes in both legs the same way, and
/// after the last round each of the `benches` gets its shape runs, the
/// base's first.
///
/// Before round 0 each group runs once in both legs, the base first, as an
/// unmeasured round. The run's first end-to-end benchmark process reads
/// faster than the same leg's later ones (3 to 5 % on `texture_streaming`'s
/// frame and API times), and only the short `--list` process, under the
/// candidate leg, has run the binary before it; without that round both fall
/// on the base's round 0 and bias every pair's first ratio.
#[must_use]
pub fn schedule(groups: usize, benches: usize, host: bool, runs: u32) -> Vec<Step> {
    let legs = |round: u32| {
        if round.is_multiple_of(2) {
            [Leg::Base, Leg::Cand]
        } else {
            [Leg::Cand, Leg::Base]
        }
    };
    let mut order = Vec::new();
    if host {
        for round in 0..runs {
            for leg in legs(round) {
                order.push(Step::Host { round, leg });
            }
        }
    }
    for group in 0..groups {
        for leg in [Leg::Base, Leg::Cand] {
            order.push(Step::Warmup { group, leg });
        }
    }
    for round in 0..runs {
        for group in 0..groups {
            for leg in legs(round) {
                order.push(Step::Round { group, round, leg });
            }
        }
    }
    for bench in 0..benches {
        for leg in [Leg::Base, Leg::Cand] {
            order.push(Step::Shape { bench, leg });
        }
    }
    order
}

/// The benchmarks grouped by the test binary that carries them, in the order they were found.
///
/// Each group is one process a leg a round; its members are indices into `benches`.
#[must_use]
pub fn group_by_binary(benches: &[Bench]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (at, bench) in benches.iter().enumerate() {
        match groups
            .iter_mut()
            .find(|group| benches[group[0]].exe == bench.exe)
        {
            Some(group) => group.push(at),
            None => groups.push(vec![at]),
        }
    }
    groups
}

/// Check that both legs run one Wine, and name it.
///
/// The legs differ only in the layer, or the comparison measures Wine too:
/// the loaders have to report the same `--version` and the wineservers
/// beside them have to be the same file, byte for byte, since two builds of
/// one Wine version can still differ. The name says whether the legs also
/// share the Wine tree and the prefix, and so one wineserver process: a
/// wineserver per leg holds an offset of its own through every round of a
/// run.
///
/// # Errors
///
/// Returns a message when a loader cannot be run or the two differ.
pub fn check_wine(base: &LegSpec, cand: &LegSpec) -> Result<String, String> {
    let base_version = wine_version(&base.wine)?;
    let cand_version = wine_version(&cand.wine)?;
    if base_version != cand_version {
        return Err(format!(
            "the legs run different Wines: base {base_version} ({}), cand {cand_version} ({})",
            base.wine.display(),
            cand.wine.display()
        ));
    }
    let server = |spec: &LegSpec| {
        let path = spec.wine.with_file_name("wineserver");
        fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))
    };
    if server(base)? != server(cand)? {
        return Err(format!(
            "the legs run different wineservers beside {} and {}, though both report \
             {base_version}",
            base.wine.display(),
            cand.wine.display()
        ));
    }
    let shared = if base.wine == cand.wine && base.prefix == cand.prefix {
        "one Wine tree and one prefix, so one wineserver"
    } else {
        "a wineserver per prefix, the same binary"
    };
    Ok(format!("{base_version}, {shared}"))
}

/// The binaries a leg's layer directory holds, read once before the run.
#[derive(Debug)]
pub struct LayerFiles {
    /// The directory, for messages.
    dir: PathBuf,
    /// Each `d3d9.dll` of [`LAYER_D3D9`] the directory holds, by its path there.
    d3d9: Vec<(&'static str, Vec<u8>)>,
    /// The `mtld3d.so` of [`LAYER_UNIX`].
    unix: Vec<u8>,
}

impl LayerFiles {
    /// Read the layer directory `dir`.
    ///
    /// # Errors
    ///
    /// Returns a message when it holds no `d3d9.dll` of [`LAYER_D3D9`] or no
    /// `mtld3d.so`, or a file cannot be read.
    pub fn read(dir: &Path) -> Result<Self, String> {
        let mut d3d9 = Vec::new();
        for (_, file) in LAYER_D3D9 {
            let path = dir.join(file);
            match fs::read(&path) {
                Ok(bytes) => d3d9.push((file, bytes)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("{}: {e}", path.display())),
            }
        }
        if d3d9.is_empty() {
            return Err(format!(
                "{} holds no layer: none of {} is there",
                dir.display(),
                LAYER_D3D9.map(|(_, file)| file).join(", ")
            ));
        }
        let unix_path = dir.join(LAYER_UNIX);
        let unix = fs::read(&unix_path).map_err(|e| format!("{}: {e}", unix_path.display()))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            d3d9,
            unix,
        })
    }

    /// The `d3d9.dll` a benchmark binary of `arch` loads from this directory.
    fn d3d9_for(&self, arch: &str) -> Result<&[u8], String> {
        let (_, file) = LAYER_D3D9
            .into_iter()
            .find(|(binary_arch, _)| *binary_arch == arch)
            .ok_or_else(|| format!("no layer directory holds the d3d9.dll of the {arch} binary"))?;
        self.d3d9
            .iter()
            .find(|(held, _)| *held == file)
            .map(|(_, bytes)| bytes.as_slice())
            .ok_or_else(|| {
                format!(
                    "{} holds no {file}, which the {arch} benchmark binary loads",
                    self.dir.display()
                )
            })
    }
}

/// Check that each leg loaded the layer its own directory holds.
///
/// `arch` is the benchmark binary's (`meta arch`), which decides the
/// `d3d9.dll` its processes load ([`LAYER_D3D9`]); the build of the other
/// arch does not count. An image ID is derived from the linked file's
/// contents, so two legs whose directories hold the same file report one
/// image and two whose files differ report two. A pair that breaks this
/// loaded a layer from another place than its directory, such as the other
/// leg's.
///
/// # Errors
///
/// Returns a message naming the binary whose images disagree with its files,
/// or when a directory holds no `d3d9.dll` for `arch`.
pub fn check_routing(
    arch: &str,
    base_files: &LayerFiles,
    cand_files: &LayerFiles,
    base: &Images,
    cand: &Images,
) -> Result<(), String> {
    let pairs = [
        (
            "d3d9.dll",
            base_files.d3d9_for(arch)? == cand_files.d3d9_for(arch)?,
            &base.layer,
            &cand.layer,
        ),
        (
            "mtld3d.so",
            base_files.unix == cand_files.unix,
            &base.unix,
            &cand.unix,
        ),
    ];
    for (binary, files_alike, base_image, cand_image) in pairs {
        let images_alike = base_image == cand_image;
        if files_alike != images_alike {
            return Err(format!(
                "the legs' directories hold {} {binary}, but the legs loaded {} ({base_image} / \
                 {cand_image}); a leg loaded its layer from somewhere else than its directory",
                if files_alike { "one" } else { "two different" },
                if images_alike {
                    "one image"
                } else {
                    "two images"
                },
            ));
        }
    }
    Ok(())
}

/// What `wine --version` prints, which the loader answers without a prefix or a server.
fn wine_version(wine: &Path) -> Result<String, String> {
    let output = Command::new(wine)
        .arg("--version")
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("{} --version: {e}", wine.display()))?;
    let version = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if !output.status.success() || version.is_empty() {
        return Err(format!(
            "{} --version ended with {} and printed {version:?}",
            wine.display(),
            output.status
        ));
    }
    Ok(version)
}

/// The benchmarks `patterns` select, listed out of each binary under the candidate leg.
///
/// A pattern that selects nothing is noted and skipped, since a benchmark
/// set may name benchmarks a checkout does not carry yet; a test two
/// patterns select runs once. `host` says whether the run has the host
/// emitter benchmark.
fn select_benches(
    config: &AbConfig,
    patterns: &[String],
    host: bool,
) -> Result<Vec<Bench>, String> {
    let mut found: Vec<Bench> = Vec::new();
    for exe in &config.exes {
        let binary = binary_name(exe);
        let mut launcher = leg_launcher(&config.cand, exe, None, config.timeout, "info")?;
        for name in launcher.list().map_err(ListError::message)? {
            let id = test_id(&binary, &name);
            if selected(&id, patterns) {
                found.push(Bench {
                    exe: exe.clone(),
                    name,
                    id,
                });
            }
        }
    }
    let ids: Vec<&str> = found.iter().map(|bench| bench.id.as_str()).collect();
    for note in check_selection(patterns, &ids, host)? {
        println!("{note}");
    }
    Ok(found)
}

/// Check a selection: the end-to-end benchmarks `ids` the `patterns` found, with or without `host`.
///
/// Returns the notes to print: one per filter that matches nothing, once
/// however often it repeats, leaving out a filter that names the host
/// emitter benchmark when the run has it. A selection without end-to-end
/// benchmarks runs only when some filter names the host emitter and the
/// run has it: the host rounds alone.
///
/// # Errors
///
/// Returns a message when the selection holds nothing to compare.
pub fn check_selection(
    patterns: &[String],
    ids: &[&str],
    host: bool,
) -> Result<Vec<String>, String> {
    let for_host = |pattern: &str| host && names_host(pattern);
    let mut notes = Vec::new();
    let mut seen = BTreeSet::new();
    for pattern in patterns {
        if !seen.insert(pattern.as_str()) || for_host(pattern) {
            continue;
        }
        if !ids.iter().any(|id| id.contains(pattern.as_str())) {
            notes.push(format!(
                "bench-ab: no benchmark matches {pattern:?}; skipped"
            ));
        }
    }
    if ids.is_empty() && !patterns.iter().any(|pattern| for_host(pattern)) {
        return Err("no benchmark selected: nothing to compare".to_owned());
    }
    Ok(notes)
}

/// Whether the filter `pattern` selects the host emitter benchmark, as filters select test paths.
///
/// A filter selects a benchmark whose id contains it, and the host
/// emitter's id is [`HOST_ID`], so `host`, `emit` and `emit_corpus` select
/// it and `emissive` does not.
#[must_use]
pub fn names_host(pattern: &str) -> bool {
    !pattern.is_empty() && HOST_ID.contains(pattern)
}

/// The FEX option, and its value, that fixes each thread's L1 block lookup table at 1M entries.
///
/// By default FEX starts the table at 8k entries and resizes it once a
/// second by the thread's L1 misses: doubled, up to 1M entries, above 250 a
/// second and halved below 50. A resize drops entries, and refilling them
/// faults the table's pages again. Whether a measured window holds such a
/// step follows where the linker placed the layer's code, so the benchmarks
/// measure the table at the size a busy thread ends at. A process that FEX
/// does not translate ignores it.
const FEX_FIXED_L1_TABLE: (&str, &str) = ("FEX_DYNAMICL1CACHE", "0");

/// A benchmark launcher with an explicit log filter and FEX's L1 table fixed.
///
/// Timed runs need INFO identity and perf records even if the caller disabled
/// logging. Shape runs supply their trace filter instead. The unix side takes
/// the PE side's filter, so one variable covers both. Every process of both
/// legs runs with [`FEX_FIXED_L1_TABLE`], whatever the caller's environment
/// holds.
fn leg_launcher(
    spec: &LegSpec,
    exe: &Path,
    log_dir: Option<&Path>,
    timeout: Duration,
    log_filter: &str,
) -> Result<BinaryLauncher, String> {
    let launcher = BinaryLauncher::new(
        Loader::Wine(spec.wine.clone()),
        exe,
        log_dir,
        timeout,
        Box::new(|_| {}),
    )?
    .ignored_only(true)
    .with_env("WINEPREFIX", &spec.prefix.to_string_lossy())
    .with_env("RUST_LOG", log_filter)
    .with_env(FEX_FIXED_L1_TABLE.0, FEX_FIXED_L1_TABLE.1);
    Ok(match &spec.dlls {
        Some(dlls) => launcher.with_env("WINEDLLPATH", &dlls.to_string_lossy()),
        None => launcher,
    })
}

/// The `MTLD3D_CONFIG` of a run: the leg override or shared config, then its `log.dir`.
///
/// The layer reads the path on the PE side, where the unix root is drive
/// `Z:`. It comes last so that it wins over any `log.dir` in the base.
#[must_use]
pub fn run_config(shared: &str, leg: &LegSpec, dir: &Path) -> String {
    let base = leg.config.as_deref().unwrap_or(shared);
    let log_dir = format!("log.dir=Z:{}", dir.display());
    if base.is_empty() {
        log_dir
    } else {
        format!("{base};{log_dir}")
    }
}

/// Run the round of one group under `spec` into `dir` once the machine is quiet.
///
/// `members` are the group's indices into `benches`. Returns every metrics
/// file the process wrote, each with the index in `benches` of the
/// benchmark that wrote it, once its stamp is checked against the leg's.
///
/// # Errors
///
/// Returns a message when the machine does not quiet down in time, the
/// round fails ([`run_round`]), or a file names another layer.
fn run_group(
    config: &AbConfig,
    spec: &LegSpec,
    benches: &[Bench],
    members: &[usize],
    dir: &Path,
    wines: &[PathBuf],
) -> Result<Vec<(usize, PathBuf, MetricsFile)>, String> {
    let group: Vec<&Bench> = members.iter().map(|&at| &benches[at]).collect();
    machine::keep_when_ready(dir, &binary_name(&group[0].exe), wines, config.wait_idle)?;
    run_round(config, spec, &group, dir)?
        .into_iter()
        .map(|(member, path, file)| {
            check_stamp(&path, &file, spec)?;
            Ok((members[member], path, file))
        })
        .collect()
}

/// Run one round of `benches`, all carried by one test binary, in one process under `spec`.
///
/// Returns every metrics file the process wrote into `dir`, each with the
/// index in `benches` of the benchmark that names itself in it.
///
/// # Errors
///
/// Returns a message naming the benchmarks that did not pass, or one that
/// passed and wrote no metrics, or a file that names no selected benchmark;
/// and one when the driver reported a GPU hang.
fn run_round(
    config: &AbConfig,
    spec: &LegSpec,
    benches: &[&Bench],
    dir: &Path,
) -> Result<Vec<(usize, PathBuf, MetricsFile)>, String> {
    let Some(first) = benches.first() else {
        return Ok(Vec::new());
    };
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if let Some(corpus) = &config.corpus_dir {
        link_corpus(corpus, dir)?;
    }
    let before = metrics_files(dir)?;
    let mut launcher = leg_launcher(spec, &first.exe, Some(dir), config.timeout, "info")?
        .with_env("MTLD3D_CONFIG", &run_config(&config.config, spec, dir));
    let names: Vec<String> = benches.iter().map(|bench| bench.name.clone()).collect();
    let mut outcome = Outcome::default();
    let run = attribute::run_binary(&mut launcher, Some(names), 1, true, &mut outcome)?;
    if matches!(
        run.outcome,
        BinaryOutcome::GpuHang | BinaryOutcome::Deadlocked
    ) {
        return Err(format!(
            "the round under {}: the GPU hung; no number after it can be trusted{}",
            dir.display(),
            outcome.notes()
        ));
    }
    if run.outcome == BinaryOutcome::Unreaped {
        return Err(format!(
            "the round under {}: a process did not exit after it was killed{}",
            dir.display(),
            outcome.notes()
        ));
    }
    check_measurement_logs(dir)?;
    check_verdicts(benches, &outcome.results, run.failed, dir)
        .map_err(|reason| format!("{reason}{}", outcome.notes()))?;
    let written = new_files(dir, &before)?
        .into_iter()
        .map(|path| metrics::read(&path).map(|file| (path, file)))
        .collect::<Result<Vec<_>, String>>()?;
    assign(benches, written, dir)
}

/// Reject explicitly invalid measurements, including messages flushed at shutdown.
///
/// External frame timings can still exist when calibration failed, so inspect the
/// completed process logs before accepting any metrics. Failed-process logs and
/// cold-start child logs remain in the same round directory.
fn check_measurement_logs(dir: &Path) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| format!("{}: {e}", dir.display()))?.path();
        if !matches!(
            path.extension().and_then(|ext| ext.to_str()),
            Some("log" | "layer-log")
        ) {
            continue;
        }
        let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        check_measurement_log(&path, &text)?;
    }
    Ok(())
}

fn check_measurement_log(path: &Path, text: &str) -> Result<(), String> {
    if let Some((line, message)) = text
        .lines()
        .enumerate()
        .find(|(_, line)| line.contains("perf-invalid:"))
    {
        return Err(format!(
            "{}:{}: invalid benchmark measurement: {}",
            path.display(),
            line + 1,
            message.trim()
        ));
    }
    Ok(())
}

/// Check that every one of `benches` passed in a round process that reported `results`.
///
/// # Errors
///
/// Returns a message naming each benchmark that did not pass, with what
/// became of it, when any did not or the process failed.
pub fn check_verdicts(
    benches: &[&Bench],
    results: &[TestResult],
    failed: bool,
    dir: &Path,
) -> Result<(), String> {
    let mut not_passed = Vec::new();
    for bench in benches {
        match results.iter().find(|result| result.name == bench.name) {
            Some(result) if result.verdict == Verdict::Passed => {}
            Some(result) => not_passed.push(format!("{}: {:?}", bench.id, result.verdict)),
            None => not_passed.push(format!("{}: no result", bench.id)),
        }
    }
    if not_passed.is_empty() && !failed {
        return Ok(());
    }
    Err(format!(
        "the round under {} did not pass: {}",
        dir.display(),
        if not_passed.is_empty() {
            "the process failed after every benchmark passed".to_owned()
        } else {
            not_passed.join("; ")
        }
    ))
}

/// The benchmark of `benches` that wrote each file of `written`, by the test its `meta test` names.
///
/// # Errors
///
/// Returns a message for a file that names no test or one not in the
/// round, and for a benchmark that wrote no file.
pub fn assign(
    benches: &[&Bench],
    written: Vec<(PathBuf, MetricsFile)>,
    dir: &Path,
) -> Result<Vec<(usize, PathBuf, MetricsFile)>, String> {
    let mut assigned = Vec::with_capacity(written.len());
    for (path, file) in written {
        let test = file.meta.get(TEST_META).ok_or_else(|| {
            format!(
                "{}: no meta {TEST_META} line names the benchmark that wrote it",
                path.display()
            )
        })?;
        let at = benches
            .iter()
            .position(|bench| bench.name == *test)
            .ok_or_else(|| {
                format!(
                    "{}: written by {test}, which the round under {} did not run",
                    path.display(),
                    dir.display()
                )
            })?;
        assigned.push((at, path, file));
    }
    if let Some(bench) = benches
        .iter()
        .enumerate()
        .find(|(at, _)| !assigned.iter().any(|(owner, _, _)| owner == at))
        .map(|(_, bench)| bench)
    {
        return Err(format!(
            "{} passed but wrote no bench-<name>.metrics into {}",
            bench.id,
            dir.display()
        ));
    }
    Ok(assigned)
}

/// Run `bench`'s shape run under `spec` into `dir`, stopped once its log holds the steady frame.
///
/// The process runs under [`SHAPE_RUST_LOG`] and is ended as soon as
/// [`shape::Watch`] has [`shape::STOP_AFTER`] submissions after the
/// benchmark's measured frames start; one that ends first ends on its own.
/// `benches`, the benchmarks the test's timed rounds wrote, go into
/// [`shape::BENCHES_FILE`] beside the log. Returns the layer log the run
/// wrote and how the process ended.
///
/// # Errors
///
/// Returns a message when the directory cannot be written, the process
/// cannot be run, the driver reported a GPU hang, or the process ended on
/// its own with anything but success.
fn run_shape(
    config: &AbConfig,
    spec: &LegSpec,
    bench: &Bench,
    dir: &Path,
    benches: &BTreeSet<String>,
) -> Result<(PathBuf, ExitKind), String> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if let Some(corpus) = &config.corpus_dir {
        link_corpus(corpus, dir)?;
    }
    let names = dir.join(shape::BENCHES_FILE);
    let text = benches.iter().fold(String::new(), |mut text, name| {
        let _ = writeln!(text, "{name}");
        text
    });
    fs::write(&names, text).map_err(|e| format!("{}: {e}", names.display()))?;
    let mut launcher = leg_launcher(spec, &bench.exe, Some(dir), config.timeout, SHAPE_RUST_LOG)?
        .with_env("MTLD3D_CONFIG", &run_config(&config.config, spec, dir));
    let mut watch = shape::Watch::default();
    let end = launcher.run_until(&bench.name, &mut |log, stdout| watch.look(log, stdout))?;
    let what = format!("the shape run of {} under {}", bench.id, dir.display());
    if let Some(hang) = &end.gpu_hang {
        return Err(format!(
            "{what}: {}; no number after it can be trusted",
            hang.describe()
        ));
    }
    if !matches!(end.kind, ExitKind::Stopped | ExitKind::Code(0)) {
        return Err(format!(
            "{what} ended with {}:\n{}",
            end.kind.describe(),
            stderr_tail(&end.stderr)
        ));
    }
    let stem = bench
        .exe
        .file_stem()
        .map_or_default(|stem| stem.to_string_lossy().into_owned());
    let log = dir.join(mtld3d_shared::log_paths::log_file_name(&stem, end.pid));
    Ok((log, end.kind))
}

/// Link the staged caches at `corpus` into the run directory `dir` as `corpus`, once.
///
/// A benchmark reads real caches from `corpus` under its log directory, as
/// `make bench` stages them. Both legs' runs link the one staged copy, which
/// the benchmark only copies from, so no leg sees a cache the other did not.
///
/// # Errors
///
/// Returns a message when the link cannot be made, or `dir` already holds a
/// `corpus` that is not a link to `corpus`.
pub fn link_corpus(corpus: &Path, dir: &Path) -> Result<(), String> {
    let link = dir.join(CORPUS_LINK);
    match fs::read_link(&link) {
        Ok(target) if target == corpus => Ok(()),
        Ok(target) => Err(format!(
            "{} links to {}, not to the staged caches in {}",
            link.display(),
            target.display(),
            corpus.display()
        )),
        Err(_) if link.symlink_metadata().is_ok() => Err(format!(
            "{} exists and is not a link to the staged caches",
            link.display()
        )),
        Err(_) => std::os::unix::fs::symlink(corpus, &link)
            .map_err(|e| format!("{}: {e}", link.display())),
    }
}

/// The arguments of one host benchmark run writing into `dir`.
#[must_use]
pub fn host_args(dir: &Path, corpora: &[PathBuf]) -> Vec<OsString> {
    let mut args = vec![OsString::from("--metrics"), dir.as_os_str().to_owned()];
    args.extend(corpora.iter().map(|corpus| corpus.as_os_str().to_owned()));
    args
}

/// Run the host benchmark `exe` once into `dir`, and read the metrics files it wrote there.
///
/// What it prints goes to [`HOST_LOG`] in `dir`. It fails the run when it
/// exits unsuccessfully, runs longer than `timeout`, or writes no metrics.
///
/// # Errors
///
/// Returns a message naming the executable and quoting the end of its output.
pub fn run_host(
    exe: &Path,
    corpora: &[PathBuf],
    dir: &Path,
    timeout: Duration,
) -> Result<Vec<(PathBuf, MetricsFile)>, String> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let before = metrics_files(dir)?;
    let log_path = dir.join(HOST_LOG);
    let log = fs::File::create(&log_path).map_err(|e| format!("{}: {e}", log_path.display()))?;
    let log_err = log
        .try_clone()
        .map_err(|e| format!("{}: {e}", log_path.display()))?;
    let what = format!("{HOST_ID} ({}) into {}", exe.display(), dir.display());
    let mut child = Command::new(exe)
        .args(host_args(dir, corpora))
        .stdin(Stdio::null())
        .stdout(log)
        .stderr(log_err)
        .spawn()
        .map_err(|e| format!("{what}: {e}"))?;
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().map_err(|e| format!("{what}: {e}"))? {
            break status;
        }
        if started.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "{what} ran longer than {timeout:?}{}",
                tail(&log_path)
            ));
        }
        thread::sleep(HOST_POLL);
    };
    if !status.success() {
        return Err(format!("{what} ended with {status}{}", tail(&log_path)));
    }
    let written = new_files(dir, &before)?;
    if written.is_empty() {
        return Err(format!(
            "{what} succeeded but wrote no bench-<name>.metrics{}",
            tail(&log_path)
        ));
    }
    written
        .into_iter()
        .map(|path| metrics::read(&path).map(|file| (path, file)))
        .collect()
}

/// The last lines of the file at `path`, each on a line of its own, for an error message.
fn tail(path: &Path) -> String {
    let text = fs::read_to_string(path).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(HOST_TAIL_LINES);
    lines[start..].iter().fold(
        format!("; the end of {}:", path.display()),
        |mut out, line| {
            let _ = write!(out, "\n{line}");
            out
        },
    )
}

/// The metrics files in `dir` that are new or changed since `before` was taken.
fn new_files(
    dir: &Path,
    before: &BTreeMap<PathBuf, (SystemTime, u64)>,
) -> Result<Vec<PathBuf>, String> {
    Ok(metrics_files(dir)?
        .into_iter()
        .filter(|(path, stamp)| before.get(path) != Some(stamp))
        .map(|(path, _)| path)
        .collect())
}

/// Every metrics file in `dir`, with its modification time and length.
fn metrics_files(dir: &Path) -> Result<BTreeMap<PathBuf, (SystemTime, u64)>, String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut files = BTreeMap::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
        if entry
            .file_name()
            .to_str()
            .and_then(metrics::bench_of)
            .is_none()
        {
            continue;
        }
        let meta = entry
            .metadata()
            .map_err(|e| format!("{}: {e}", entry.path().display()))?;
        let modified = meta
            .modified()
            .map_err(|e| format!("{}: {e}", entry.path().display()))?;
        files.insert(entry.path(), (modified, meta.len()));
    }
    Ok(files)
}

/// Check that a run's metrics file names the layer its leg installed.
///
/// # Errors
///
/// Returns a message when `meta layer` is missing or is another stamp.
pub fn check_stamp(path: &Path, file: &MetricsFile, spec: &LegSpec) -> Result<(), String> {
    check_layer(
        path,
        file.meta.get("layer").map(String::as_str),
        spec,
        "no meta layer line",
    )
}

/// Check that a shape run's log names the build its leg installed and its timed rounds loaded.
///
/// The stamp is held to the leg's as [`check_stamp`] holds a metrics
/// file's, and the `d3d9.dll` and `mtld3d.so` images to the ones the leg's
/// timed rounds reported, when it has any: a shape run of another build than
/// the numbers it sits beside would compare that build's passes.
///
/// # Errors
///
/// Returns a message when the log names no build, another stamp, or other
/// images than the timed rounds.
pub fn check_shape_build(
    log: &Path,
    identity: &Identity,
    spec: &LegSpec,
    timed: Option<&Images>,
) -> Result<(), String> {
    check_layer(
        log,
        identity.layer.as_deref(),
        spec,
        "no d3d9.dll load line names the layer's build",
    )?;
    let Some(timed) = timed else {
        return Ok(());
    };
    let ran = Images {
        layer: identity
            .layer_image
            .clone()
            .unwrap_or_else(|| UNKNOWN_IMAGE.to_owned()),
        unix: identity
            .unix_image
            .clone()
            .unwrap_or_else(|| UNKNOWN_IMAGE.to_owned()),
    };
    if ran == *timed {
        return Ok(());
    }
    Err(format!(
        "{}: the shape run loaded d3d9.dll {} and mtld3d.so {}, the leg's timed rounds {} and \
         {}; the shape would be another build's",
        log.display(),
        ran.layer,
        ran.unix,
        timed.layer,
        timed.unix
    ))
}

/// Hold `layer`, the stamp a run names, to its leg's; `missing` says what is absent without one.
fn check_layer(
    path: &Path,
    layer: Option<&str>,
    spec: &LegSpec,
    missing: &str,
) -> Result<(), String> {
    let cause = spec.dlls.as_ref().map_or_else(
        || "the prefix or the Wine tree is not the one the leg was built into".to_owned(),
        |dlls| {
            format!(
                "the leg's layer directory {} holds another build",
                dlls.display()
            )
        },
    );
    match layer {
        Some(layer) if layer == spec.stamp => Ok(()),
        Some(layer) => Err(format!(
            "{}: the run loaded layer {layer}, the leg installed {}; {cause}, or the build is \
             stale",
            path.display(),
            spec.stamp
        )),
        None => Err(format!("{}: {missing}", path.display())),
    }
}

/// The progress text of one metrics file: its benchmark and its median frame time.
///
/// A file without a frame time (the host benchmark's) shows its first
/// time metric instead.
fn progress(path: &Path, file: &MetricsFile) -> String {
    let bench = path
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(metrics::bench_of)
        .unwrap_or_default();
    let shown = file.metrics.get_key_value(PROGRESS_METRIC).or_else(|| {
        file.metrics
            .iter()
            .find(|(_, metric)| metric.class == Class::Time)
    });
    shown.map_or_else(
        || format!("{bench}: no {PROGRESS_METRIC}"),
        |(name, metric)| {
            format!(
                "{bench}: {name} {:.3} {}",
                metric.value,
                metric.unit.as_str()
            )
        },
    )
}

/// What a benchmark's timed rounds reported that its shape runs are checked against.
#[derive(Default)]
struct Timed {
    /// The benchmarks its metrics files are named after.
    benches: BTreeSet<String>,
    /// The images the base leg's rounds loaded.
    base: Option<Images>,
    /// The images the candidate leg's rounds loaded.
    cand: Option<Images>,
}

impl Timed {
    /// Take note of one file a round of `leg` wrote: its benchmark and the images it loaded.
    fn note(&mut self, leg: &Leg, path: &Path, file: &MetricsFile) {
        if let Some(bench) = path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(metrics::bench_of)
        {
            self.benches.insert(bench.to_owned());
        }
        let image = |key: &str| {
            file.meta
                .get(key)
                .cloned()
                .unwrap_or_else(|| UNKNOWN_IMAGE.to_owned())
        };
        let images = Images {
            layer: image("layer_image"),
            unix: image("layer_unix_image"),
        };
        match leg {
            Leg::Base => self.base = Some(images),
            Leg::Cand => self.cand = Some(images),
        }
    }

    /// The images `leg`'s rounds loaded, `None` before its first round.
    const fn images(&self, leg: &Leg) -> Option<&Images> {
        match leg {
            Leg::Base => self.base.as_ref(),
            Leg::Cand => self.cand.as_ref(),
        }
    }
}

/// What one benchmark process reported.
#[derive(Default)]
struct Outcome {
    results: Vec<TestResult>,
    notes: Vec<String>,
}

impl Outcome {
    /// The runner's notes about the process, one per line, for an error message.
    fn notes(&self) -> String {
        self.notes.iter().fold(String::new(), |mut out, note| {
            let _ = write!(out, "\n{note}");
            out
        })
    }
}

impl Report for Outcome {
    fn result(&mut self, result: TestResult) {
        self.results.push(result);
    }

    fn note(&mut self, note: &str) {
        self.notes.push(note.to_owned());
    }
}

#[cfg(test)]
mod tests;
