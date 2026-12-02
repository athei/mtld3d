//! A/B benchmarking of two builds of the layer: run them interleaved, then judge the numbers.
//!
//! `bench-ab` runs the `#[ignore]`d benchmarks of the candidate's test binary
//! against two builds of the layer, the base and the candidate, each loaded
//! from a layer directory of its own (`make bench-ab` runs both in one Wine
//! tree and prefix). The binary links `d3d9` by name and
//! depends on nothing of the layer's, so the one binary drives both legs and
//! the workload is the same on either side. A round of a leg is one fresh
//! process running every selected benchmark in libtest's order, the same
//! order in both legs, and the legs alternate which goes first from round
//! to round, so a machine that drifts (thermals, a background job) moves
//! both legs alike instead of charging the drift to one of them.
//!
//! When both trees carry it, the host emitter benchmark runs in rounds of
//! its own before the others, each leg its own tree's `emit_corpus`, since
//! it is host code the candidate's binary cannot stand in for; its files
//! say `meta kind host`, and `compare` checks them apart from the layer's.
//!
//! A finished A/B directory holds `<leg>/<round>/bench-<name>.metrics`, the
//! leg `base` or `cand` and the round `0..N`. `bench-compare` reads that
//! directory back and pairs the two legs round by round, and `bench-ab` ends
//! by doing the same. The unmeasured round both legs run before round 0
//! writes into `<leg>/warmup/`, which no comparison reads. A run of one
//! clean commit against itself also leaves a `same-image-allowed` file
//! there (see `compare::check_builds`), so a later `bench-compare` judges
//! it the way `bench-ab` did, and a `wine.txt` naming
//! the one Wine both legs ran, which the report quotes. After its timed
//! rounds every benchmark whose metrics declare `shape` lines also runs once
//! per leg with the layer's pass trace on, into `<leg>/shape/<test>/`; that
//! run is not timed, and its log is what the pass-shape comparison reads
//! (see `shape`).
//!
//! `bench-shape` is the odd one out: it checks a benchmark's declared frame
//! against a frame a game dumped with Ctrl+Shift+P, by hand, to calibrate
//! a scene (see `dump`). It runs nothing and judges no build.
//!
//! A regressed row counts only when a confirmation run of its benchmark, set
//! up afresh, regresses it too (see `confirm`); `bench-compare` of a
//! directory that holds one judges both.
//!
//! Exit code 0 when nothing regressed, 1 when something did (a pass shape
//! that changed included), and 2 when the run or the analysis could not be
//! trusted: a failed benchmark, a build that is not the one the leg
//! expected, a malformed metrics file, rounds that do not pair up.

use std::process::ExitCode;

mod ab;
mod args;
mod compare;
mod confirm;
mod dump;
mod machine;
mod metrics;
mod shape;
mod stats;

/// The subcommand that runs an A/B comparison.
pub const AB: &str = "bench-ab";

/// The subcommand that judges a finished A/B directory.
pub const COMPARE: &str = "bench-compare";

/// The subcommand that checks a benchmark's frame against a game's dumped frame.
pub const SHAPE: &str = "bench-shape";

/// The directory of a leg that holds its untimed pass-trace runs, beside its rounds.
const SHAPE_DIR: &str = "shape";

/// The directory of a leg that holds its unmeasured round, beside its judged rounds.
const WARMUP_DIR: &str = "warmup";

/// The file in an A/B directory that allows both legs one `d3d9.dll` image.
const SAME_IMAGE_FILE: &str = "same-image-allowed";

/// The file in an A/B directory that names the one Wine both legs ran.
const WINE_FILE: &str = "wine.txt";

/// One of the two builds an A/B run compares, and the directory its runs write into.
#[derive(Debug, PartialEq, Eq)]
pub enum Leg {
    /// The reference build, `BASE` in the Makefile.
    Base,
    /// The build under test, the current checkout.
    Cand,
}

impl Leg {
    /// The leg's directory name under the A/B directory.
    #[must_use]
    pub const fn dir(&self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Cand => "cand",
        }
    }
}

/// Run `bench-ab` with the arguments after the subcommand's name.
///
/// # Errors
///
/// Returns a message when the arguments are wrong or the run cannot be
/// trusted; the caller exits with code 2.
pub fn ab_main(args: impl Iterator<Item = String>) -> Result<ExitCode, String> {
    let config = args::parse_ab(args)?;
    ab::run(&config)
}

/// Run `bench-compare` with the arguments after the subcommand's name.
///
/// # Errors
///
/// Returns a message when the arguments are wrong or the directory cannot
/// be judged; the caller exits with code 2.
pub fn compare_main(args: impl Iterator<Item = String>) -> Result<ExitCode, String> {
    let config = args::parse_compare(args)?;
    let confirmation = config.dir.join(confirm::CONFIRM_DIR);
    if confirmation.is_dir() {
        // A run whose regressions a confirmation run settled is judged the same way again,
        // into the report asked for alone: the confirmation run's own report stays as it ran.
        return confirm::judge(
            &confirmation,
            Some(&config.dir),
            &config.options,
            config.report.as_deref(),
            None,
        );
    }
    compare::judge_dir(&config.dir, &config.options, config.report.as_deref())
}

/// Run `bench-shape` with the arguments after the subcommand's name.
///
/// # Errors
///
/// Returns a message when the arguments are wrong or either file cannot be
/// read or parsed; the caller exits with code 2.
pub fn shape_main(args: impl Iterator<Item = String>) -> Result<ExitCode, String> {
    let config = args::parse_shape(args)?;
    dump::check(&config.game_log, &config.metrics)
}
