//! Wine d3d9 conformance runner for mtld3d.
//!
//! Runs Wine's upstream `d3d9_test.exe` (handed in as `--exe`, alongside the
//! loader as `--wine`, and on the unscaled i686 leg `d3d8_test.exe` as `--exe8`)
//! against our installed builtin `d3d9.dll` (and `d3d8.dll`), one subtest at
//! a time, and either diffs the result against the checked-in `baseline.txt` or
//! re-records it. See the `CONFORMANCE.md` alongside this crate for the triage
//! prose.
//!
//! One invocation covers one architecture's test binary, so the caller decides
//! what to run and where it lives; nothing here resolves a Wine path.
//!
//! This is intentionally NOT a pass/fail gate of zero failures — many subtests
//! fail by design given our documented stub/limitation list. It is a
//! tracked-score tool that exits non-zero only on a *regression* vs the
//! baseline.
//!
//! Exit codes: 0 for a leg that holds its baseline, 1 for a regression, a
//! stale baseline or a Metal-validation error, 2 for a usage or spawn error,
//! for a subtest process killed at its budget that did not end, and for a gating
//! run refused before its first subtest because its tests come from another
//! Wine version than the baseline's header, and
//! [`run::GPU_HANG_EXIT`] for a leg cut short by a GPU hang, which has no
//! verdict at all.

mod classify;
mod cli;
mod diff;
mod isolate;
mod merge;
mod model;
mod run;
mod scan;
mod triage;

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    path::{Path, PathBuf},
    process::ExitCode,
};

use crate::model::{Baseline, Leg, Subtest, SubtestResult};

fn main() -> ExitCode {
    match real_main() {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("conformance: {msg}");
            ExitCode::from(2)
        }
    }
}

fn real_main() -> Result<ExitCode, String> {
    let config = cli::parse_args(std::env::args().skip(1))?;
    let gating = config.is_gating_run();
    let wine_version = run::wine_version(&config.wine);
    // The raw dir is read once, here, and handed to every spawn as a path:
    // the test process is told the same directory as a Windows path, which
    // needs it absolute, and the spawn itself reads no environment.
    let raw_dir = match std::env::var_os("MTLD3D_CONFORMANCE_RAW_DIR") {
        Some(dir) => Some(
            std::path::absolute(&dir)
                .map_err(|e| format!("MTLD3D_CONFORMANCE_RAW_DIR {}: {e}", dir.display()))?,
        ),
        None => None,
    };
    // The prefix is this process's own: the spawn sets none, so a subtest
    // inherits it and its wineserver is the one that would owe that subtest a
    // reply. Without the binary to match a running server against, a timeout
    // keeps the process sample alone.
    let wineserver = config
        .wineserver
        .zip(wine_prefix())
        .map(|(exe, prefix)| run::Wineserver { exe, prefix });
    let launch = run::Launch {
        wine: config.wine,
        exe: config.exe,
        exe8: config.exe8,
        shader_language: config.shader_language,
        log: config.log,
        raw_dir,
        timeout: run::timeout_from_env(),
        wineserver,
    };
    let leg = Leg {
        arch: config.arch,
        variant: config.variant,
    };
    let language = launch
        .shader_language
        .as_ref()
        .map_or_default(|language| format!(", shader.language={language}"));
    println!(
        "Wine: {wine_version} ({leg}{language}), tests from {}",
        config
            .tests_wine_version
            .as_deref()
            .unwrap_or("an unknown Wine version")
    );

    // `--only` narrows the subtest set; absent = every one the leg runs: the
    // `d3d8-*` ones on the unscaled i686 leg alone, and only with a
    // `d3d8_test.exe` to run them.
    if let Some(only) = config.only
        && !leg.runs(only)
    {
        return Err(format!(
            "{only} runs on the unscaled i686 leg alone, not on {leg}"
        ));
    }
    let subtests: Vec<Subtest> = config.only.map_or_else(
        || {
            Subtest::ALL
                .into_iter()
                .filter(|&s| leg.runs(s) && (!s.is_d3d8() || launch.exe8.is_some()))
                .collect()
        },
        |s| vec![s],
    );

    // `--repeat N>1` is characterization, not a gate: run each selected subtest N
    // times and print a flap report, then exit 0 regardless of what fluttered.
    if config.repeat > 1 {
        let hung = isolate::run_flap(&launch, leg, &subtests, config.repeat)?;
        return Ok(hung.map_or(ExitCode::SUCCESS, |subtest| gpu_hang_verdict(leg, subtest)));
    }

    // Assets (baseline.txt) live in the crate directory by default; --assets
    // overrides for out-of-tree use.
    let assets = config
        .assets
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    let baseline_path = assets.join("baseline.txt");

    // A gating run reads its baseline before it runs anything, and stops on
    // tests of another Wine version than the one the baseline was recorded
    // against, whose sites it could not compare.
    let gate_baseline = if gating && baseline_path.is_file() {
        let baseline = load_optional(&baseline_path)?;
        let note = diff::gate_tests_version(
            &baseline,
            config.tests_wine_version.as_deref(),
            config.tests_release.as_deref(),
        )?;
        if let Some(note) = note {
            println!("{note}");
        }
        Some(baseline)
    } else {
        None
    };

    let mut current: BTreeMap<(Leg, Subtest), SubtestResult> = BTreeMap::new();
    let mut validation_errors = 0;
    for &subtest in &subtests {
        let run = run::run_subtest(&launch, leg, subtest, None)?;
        if run.gpu_hang {
            return Ok(gpu_hang_verdict(leg, subtest));
        }
        validation_errors += run.validation_errors;
        current.insert((leg, subtest), run.result);
    }

    if config.update {
        // Re-baselining must never be blocked by an unparseable prior (a
        // legacy-format or corrupt file): the prior is consulted only to
        // report which sites are new or gone.
        let prior = load_optional(&baseline_path).unwrap_or_else(|e| {
            eprintln!("warning: ignoring unparseable prior baseline ({e}); new/dropped reporting incomplete");
            Baseline::default()
        });
        if config.tests_wine_version.is_none() {
            println!(
                "conformance: the tests' Wine version is unknown, so the baseline keeps its \
                 header ({})",
                prior.wine_version
            );
        }
        let (next, summary) = merge::merge(&prior, leg, &current, config.tests_wine_version);
        std::fs::write(&baseline_path, next.to_text())
            .map_err(|e| format!("writing {}: {e}", baseline_path.display()))?;
        println!(
            "wrote baseline ({}): {} carried, {} new, {} dropped",
            next.wine_version,
            summary.carried,
            summary.new_sites.len(),
            summary.dropped_sites.len()
        );
        // Point the human at the exact CONFORMANCE.md edits the re-baseline
        // requires; `make test` (the triage sync test) stays red until done.
        // Loaded tolerantly: the doc may be mid-edit during a re-baseline.
        let classes = triage::load(&assets).unwrap_or_default();
        for site in &summary.new_sites {
            println!("  new: {site} - add to its CONFORMANCE.md cluster with a rationale");
        }
        for site in &summary.skipped_sites {
            println!("  skipped: {site} - kept prior count; assertion not run");
        }
        for site in &summary.dropped_sites {
            let cluster = classes
                .get(site)
                .map_or_else(|| "not documented".to_owned(), |doc| doc.cluster.clone());
            println!("  dropped: {site} - remove its CONFORMANCE.md entry ({cluster})");
        }
        return Ok(ExitCode::SUCCESS);
    }

    let Some(baseline) = gate_baseline else {
        println!("no baseline.txt - current results (run 'make conformance-baseline' to record):");
        print!("{}", render_current(&current));
        return Ok(ExitCode::SUCCESS);
    };
    let classes = triage::load(&assets)?;
    let report = diff::diff(&baseline, &classes, &current);
    print!("{}", report.text);
    for leg in diff::unrecorded_legs(&baseline, &current) {
        println!(
            "conformance: baseline.txt has no [{leg}/...] entries: this leg was never recorded \
             on the Wine it runs under, so every site it fails reads as new; `make \
             conformance-baseline` on that Wine records them"
        );
    }
    Ok(verdict(&report, validation_errors))
}

/// The Wine prefix the subtests run in: `WINEPREFIX`, else Wine's default.
///
/// `$HOME/.wine` is where Wine goes without the variable, which is the same
/// fallback the Makefile's prefix target uses, and `None` is a machine that
/// names neither.
fn wine_prefix() -> Option<PathBuf> {
    std::env::var_os("WINEPREFIX")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".wine")))
}

/// The exit for a leg a GPU hang cut short: no diff, no baseline write.
///
/// A `--update-baseline` run must never record what a hung GPU read, and a
/// diff of a truncated leg would report every later site as gone. The leg
/// has to run again on a GPU that works; on a hosted runner that is a fresh
/// machine, since the hang outlives the process there.
fn gpu_hang_verdict(leg: Leg, subtest: Subtest) -> ExitCode {
    println!("conformance: GPU HANG in {leg}/{subtest}; the leg was cut short and has no verdict");
    ExitCode::from(run::GPU_HANG_EXIT)
}

/// Turn a run's diff report and its Metal-validation error count into an exit code.
///
/// Three independent verdicts, each fatal on its own: a regression vs the
/// baseline, a baseline that overstates reality, and any Metal API-validation
/// error message the leg logged. The validation gate is orthogonal to the
/// per-site counts: a leg that starts misusing Metal while every count holds
/// still has to fail.
fn verdict(report: &diff::Report, validation_errors: usize) -> ExitCode {
    let validation_failed = run::validation_gate_failed(validation_errors);
    if validation_failed {
        println!(
            "conformance: METAL VALIDATION - {validation_errors} error message(s) logged; every \
             metal-validation: line above, with the detail indented under it, is API misuse to fix"
        );
    }
    if report.regressed {
        println!("conformance: REGRESSIONS detected");
    } else if report.stale {
        println!(
            "conformance: STALE BASELINE - some sites read below their pins; run `make conformance-baseline` and re-triage"
        );
    } else if !validation_failed {
        println!("conformance: no regressions vs baseline");
    }
    if validation_failed || report.regressed || report.stale {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

/// Load a baseline if the file exists, else an empty one.
fn load_optional(path: &Path) -> Result<Baseline, String> {
    if path.is_file() {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading {}: {e}", path.display()))?;
        Baseline::from_text(&text)
    } else {
        Ok(Baseline::default())
    }
}

/// Render fresh results as a plain per-subtest summary (no baseline to diff).
fn render_current(current: &BTreeMap<(Leg, Subtest), SubtestResult>) -> String {
    let mut out = String::new();
    for leg in Leg::ALL {
        for subtest in Subtest::ALL {
            let Some(cur) = current.get(&(leg, subtest)) else {
                continue;
            };
            let failed: u32 = cur.sites.values().sum();
            let _ = writeln!(
                out,
                "{leg}/{subtest}  failed={failed} crash={}",
                u8::from(cur.crash)
            );
            for (site, count) in &cur.sites {
                let _ = writeln!(out, "  {site}  {count}");
            }
        }
    }
    out
}
