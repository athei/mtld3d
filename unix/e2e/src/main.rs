//! End-to-end test runner for mtld3d: run and account for the suite's test binaries.
//!
//! The binaries are PE executables started through the Wine loader `--wine`
//! names, or macOS executables of the native build started directly
//! (`--native`). Each binary the Makefile hands in runs once, all of its tests on the
//! number of threads `--jobs` names. Explicit selections are batched to fit
//! Windows command lines; failures, crashes, hangs and missing results can
//! cost further processes (see `attribute`). Every path and knob is an
//! argument; the environment is inherited whole, so the caller owns
//! `MTLD3D_CONFIG` and the Wine variables.
//!
//! Exit code 0 when every selected test passed, 1 when any failed or was
//! left unrun by a failure, 2 when the runner itself could not do its job,
//! and 3 when a GPU hang stopped the leg without a verdict. A known failure
//! (`--known-failures`, see `known`) that fails as expected leaves the code
//! alone; one that passes is a failure.
//!
//! Two subcommands, named as the first argument, compare two builds of the
//! layer on the suite's benchmarks instead (see `bench`): `bench-ab` runs
//! them against both builds and judges the result, `bench-compare` judges a
//! directory `bench-ab` left behind. A third, `bench-shape`, checks one
//! benchmark's frame against a frame a game dumped.

mod attribute;
mod bench;
mod binary;
mod cli;
mod known;
mod libtest;
mod report;
mod run;
mod select;

use std::{collections::BTreeSet, path::Path, process::ExitCode};

use crate::{
    attribute::{BinaryOutcome, Launcher as _, Report as _, TestResult, Verdict},
    binary::{BinaryLauncher, binary_name},
    cli::Config,
    known::KnownFailures,
    report::{BinaryReport, KnownReport, Tally},
    select::{selected, skipped, test_id},
};

/// A leg stopped after the driver reported a GPU hang, with no test verdict.
const GPU_HANG_EXIT: u8 = 3;

fn main() -> ExitCode {
    match real_main() {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("e2e: {msg}");
            ExitCode::from(2)
        }
    }
}

fn real_main() -> Result<ExitCode, String> {
    let mut args = std::env::args().skip(1).peekable();
    match args.peek().map(String::as_str) {
        Some(bench::AB) => return bench::ab_main(args.skip(1)),
        Some(bench::COMPARE) => return bench::compare_main(args.skip(1)),
        Some(bench::SHAPE) => return bench::shape_main(args.skip(1)),
        _ => {}
    }
    let config = cli::parse_args(args)?;
    let known = config
        .known_failures
        .as_deref()
        .map(KnownFailures::load)
        .transpose()?;
    if let Some(known) = &known {
        let mut lists = Vec::new();
        for exe in &config.exes {
            lists.push((binary_name(exe), new_launcher(&config, exe)?.list()?));
        }
        check_known_listed(known, &lists)?;
    }
    let chosen = |id: &str| selected(id, &config.filter) && !skipped(id, &config.skip);
    let mut tally = Tally::default();
    let mut stopped_at: Option<String> = None;
    let mut gpu_hang_at: Option<String> = None;
    for exe in &config.exes {
        let name = binary_name(exe);
        if gpu_hang_at.is_some() {
            println!("SKIP {name}:: (not run after a GPU hang)");
            continue;
        }
        if stopped_at.is_some() {
            println!("SKIP {name}:: (not run after a failure)");
            continue;
        }
        let known_names = known
            .as_ref()
            .map_or_else(Vec::new, |known| known.names_in(&name));
        let mut launcher = new_launcher(&config, exe)?
            .ignored_only(config.ignored)
            .excluding(known_names.clone());
        let selection = if config.filter.is_empty() && config.skip.is_empty() {
            None
        } else {
            let names: Vec<String> = launcher
                .list()?
                .into_iter()
                .filter(|test| chosen(&test_id(&name, test)))
                .collect();
            Some(names)
        };
        let mut end = MainEnd::Ran;
        if selection.as_ref().is_none_or(|names| !names.is_empty()) {
            let run = attribute::run_binary(
                &mut launcher,
                selection,
                config.jobs,
                config.fail_fast,
                &mut BinaryReport {
                    binary: &name,
                    tally: &mut tally,
                },
            )?;
            tally.processes += run.processes;
            if run.outcome == BinaryOutcome::GpuHang {
                gpu_hang_at = Some(name.clone());
                end = MainEnd::GpuHang;
            } else if run.failed && config.fail_fast {
                stopped_at = Some(name.clone());
                end = MainEnd::FailFast;
            }
        }
        let Some(known) = known.as_ref() else {
            continue;
        };
        let mut report = KnownReport {
            binary: &name,
            known,
            tally: &mut tally,
        };
        match known_round(
            known_names,
            &name,
            &config.filter,
            &config.skip,
            config.ignored,
            &end,
        ) {
            KnownRound::Nothing => {}
            KnownRound::NotRun(names) => {
                for test in names {
                    report.result(TestResult {
                        name: test,
                        verdict: Verdict::NotRun,
                    });
                }
            }
            KnownRound::Run(names) => {
                let failed_before = report.tally.failed;
                let run = attribute::run_binary(
                    &mut new_launcher(&config, exe)?,
                    Some(names),
                    1,
                    false,
                    &mut report,
                )?;
                tally.processes += run.processes;
                if run.outcome == BinaryOutcome::GpuHang {
                    gpu_hang_at = Some(name);
                } else if tally.failed > failed_before && config.fail_fast {
                    stopped_at = Some(name);
                }
            }
        }
    }
    if let Some(name) = gpu_hang_at {
        tally.print_summary();
        println!("e2e: GPU HANG in {name}; the leg was cut short and has no verdict");
        return Ok(ExitCode::from(GPU_HANG_EXIT));
    }
    if tally.total() == 0 {
        if config.filter.is_empty() && config.skip.is_empty() {
            return Err("no binary ran any test".to_owned());
        }
        println!("no test matches the filter; nothing to run");
    }
    tally.print_summary();
    if let Some(name) = stopped_at {
        println!("stopped after the first failure (in {name}); --no-fail-fast runs everything");
    }
    Ok(if tally.is_red() {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    })
}

/// What becomes of the known failures of one binary after its main run.
#[derive(Debug, PartialEq, Eq)]
enum KnownRound {
    /// None of them is part of the selection: nothing to run or count.
    Nothing,
    /// The selected ones run apart, each expected to fail.
    Run(Vec<String>),
    /// A failure under fail-fast stopped the leg, so the selected ones are counted as not run.
    NotRun(Vec<String>),
}

/// How a binary's main run ended, for its known failures.
enum MainEnd {
    /// It ran to its end, or failed without stopping the leg.
    Ran,
    /// A failure under fail-fast stopped the leg.
    FailFast,
    /// The driver reported a GPU hang: the leg stops with no verdict.
    GpuHang,
}

/// Fail unless every known failure is a test one of the binaries lists.
///
/// `lists` holds each binary's name and its whole `--list`, before any
/// filter: an entry stays valid while its test exists, whatever this run
/// selects.
///
/// # Errors
///
/// Returns the message of [`KnownFailures::check_listed`].
fn check_known_listed(
    known: &KnownFailures,
    lists: &[(String, Vec<String>)],
) -> Result<(), String> {
    let listed: BTreeSet<String> = lists
        .iter()
        .flat_map(|(binary, tests)| tests.iter().map(move |test| test_id(binary, test)))
        .collect();
    known.check_listed(&listed)
}

/// What becomes of `names`, the known failures of `binary`, after its main run.
///
/// The ones `filter` and `skip` select run apart once the main run `end`ed.
/// After a fail-fast stop they are counted as not run instead, so the total
/// still equals the selection. After a GPU hang nothing more is counted: the
/// leg has no verdict, and the main run's own rest is not counted either. A
/// run of the `#[ignore]` tests (`ignored`) selects none of them.
fn known_round(
    names: Vec<String>,
    binary: &str,
    filter: &[String],
    skip: &[String],
    ignored: bool,
    end: &MainEnd,
) -> KnownRound {
    if ignored || matches!(end, MainEnd::GpuHang) {
        return KnownRound::Nothing;
    }
    let chosen: Vec<String> = names
        .into_iter()
        .filter(|test| {
            let id = test_id(binary, test);
            selected(&id, filter) && !skipped(&id, skip)
        })
        .collect();
    if chosen.is_empty() {
        KnownRound::Nothing
    } else if matches!(end, MainEnd::FailFast) {
        KnownRound::NotRun(chosen)
    } else {
        KnownRound::Run(chosen)
    }
}

/// A launcher of `exe` with the run's loader, log directory and watchdog.
///
/// # Errors
///
/// Returns a message if the executable path cannot be made absolute.
fn new_launcher(config: &Config, exe: &Path) -> Result<BinaryLauncher, String> {
    BinaryLauncher::new(
        config.loader.clone(),
        exe,
        config.log_dir.as_deref(),
        config.timeout,
        Box::new(|_| {}),
    )
}

// The crate root would look for `src/tests.rs`; the tests of `main.rs` live
// in `main/tests.rs`, as every other module's in `<stem>/tests.rs`.
#[cfg(test)]
#[path = "main/tests.rs"]
mod tests;
