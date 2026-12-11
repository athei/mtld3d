//! Repeat-mode flap characterization (`--repeat N`).
//!
//! Wine's `d3d9_test.exe` cannot run a single test *function* — `START_TEST`
//! registers only the subtest/file name, so `argv[1]` selects `device`/`visual`/…
//! and runs the whole subtest. To characterize a *non-deterministic* site (one
//! the gate flips on a clean binary) the only stock lever is to run the whole
//! subtest repeatedly and watch which sites move. This module runs each selected
//! subtest N times and prints a per-site flap report: a site that
//! fired in every run at the same count is deterministic; one that fired in only
//! some runs, or at a varying count, is flaky. The output is the evidence for
//! tagging a site `flaky` in `CONFORMANCE.md` (see [`crate::triage`]). This is
//! measurement, not a gate — it never sets a non-zero exit code, with one
//! exception: a GPU hang ends the measurement, since every run after it would
//! read off a GPU that runs nothing, and the caller exits for it.

use std::{collections::BTreeMap, fmt::Write as _};

use crate::{
    model::{Leg, Site, Subtest},
    run::{self, Launch},
};

/// Per-site flap statistics over N runs of one `(arch, subtest)`.
#[derive(Default)]
struct SiteFlap {
    /// Runs in which the site failed at least once (count > 0).
    fired_runs: u32,
    /// Observed non-zero hit count → number of runs that showed exactly it.
    counts: BTreeMap<u32, u32>,
}

impl SiteFlap {
    /// A site is stable iff it fired in *every* run at a single, constant count.
    fn is_stable(&self, runs: u32) -> bool {
        self.fired_runs == runs && self.counts.len() == 1
    }

    /// Render the observed count distribution as `value×runs` parts.
    ///
    /// Folds in the implicit zeros (runs where the site did not fire at all).
    fn distribution(&self, runs: u32) -> String {
        let mut parts: Vec<String> = Vec::new();
        let zeros = runs - self.fired_runs;
        if zeros > 0 {
            parts.push(format!("0×{zeros}"));
        }
        for (&count, &n) in &self.counts {
            parts.push(format!("{count}×{n}"));
        }
        parts.join(", ")
    }
}

/// What was observed across N runs of one `(arch, subtest)`.
#[derive(Default)]
struct Aggregate {
    runs: u32,
    /// Runs that crashed/aborted/timed out (the per-subtest crash bit).
    crash_runs: u32,
    /// The run the GPU hung under, which ended the measurement.
    ///
    /// Counted in `crash_runs` too; the runs after it never happened.
    hung_run: Option<u32>,
    /// Failing (gating) sites and their flap stats.
    sites: BTreeMap<Site, SiteFlap>,
    /// Total occurrences of Wine's own `flaky`-macro-marked failures (non-gating) across all runs.
    ///
    /// Reported for visibility next to our gating sites.
    flaky_marked: BTreeMap<Site, u32>,
}

/// Run every selected subtest of one test binary `repeat` times and print a flap report.
///
/// Returns the subtest a GPU hang stopped the measurement under, if one did.
///
/// # Errors
///
/// Propagates a spawn/wait error from [`run::run_subtest`] (a missing
/// `d3d9_test.exe`, `wine` failing to launch, or a subtest process killed at
/// its budget that did not end after the kill).
pub fn run_flap(
    launch: &Launch,
    leg: Leg,
    subtests: &[Subtest],
    repeat: u32,
) -> Result<Option<Subtest>, String> {
    println!(
        "flap characterization: {repeat} run(s) per combo (counts shown as value×runs; \
         a site is FLAPS unless it fired in every run at one constant count)\n"
    );
    for &subtest in subtests {
        let agg = characterize(launch, leg, subtest, repeat)?;
        print!("{}", render(leg, subtest, &agg));
        if agg.hung_run.is_some() {
            return Ok(Some(subtest));
        }
    }
    Ok(None)
}

/// Run one subtest `repeat` times, folding each run into an [`Aggregate`].
///
/// Stops at the run the GPU hangs under. Each run is numbered, so a kept raw
/// output is one file per run rather than the last run overwriting the others.
fn characterize(
    launch: &Launch,
    leg: Leg,
    subtest: Subtest,
    repeat: u32,
) -> Result<Aggregate, String> {
    let mut agg = Aggregate::default();
    for i in 1..=repeat {
        // Liveness to stderr — a full subtest can take many seconds.
        eprintln!("  [{leg}/{subtest}] run {i}/{repeat}…");
        let run = run::run_subtest(launch, leg, subtest, Some(i))?;
        let result = run.result;
        agg.runs += 1;
        if result.crash {
            agg.crash_runs += 1;
        }
        if run.gpu_hang {
            agg.hung_run = Some(i);
            break;
        }
        for (site, &count) in &result.sites {
            let flap = agg.sites.entry(site.clone()).or_default();
            flap.fired_runs += 1;
            *flap.counts.entry(count).or_insert(0) += 1;
        }
        for (site, &c) in &result.flaky_marked {
            *agg.flaky_marked.entry(site.clone()).or_insert(0) += c;
        }
    }
    Ok(agg)
}

/// Render one combo's flap report.
///
/// The header, then flapping sites individually (most-unstable info first),
/// then a compact summary of the stable sites, then any upstream
/// `flaky`-marked sites.
fn render(leg: Leg, subtest: Subtest, agg: &Aggregate) -> String {
    let runs = agg.runs;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{leg}/{subtest}  N={runs}  crash {}/{runs}",
        agg.crash_runs
    );
    if let Some(run) = agg.hung_run {
        let _ = writeln!(
            out,
            "  GPU hang in run {run}; the measurement ends here and the runs after it never ran"
        );
    }

    let mut stable: Vec<&Site> = Vec::new();
    for (site, flap) in &agg.sites {
        if flap.is_stable(runs) {
            stable.push(site);
        } else {
            let _ = writeln!(
                out,
                "  {site}  fired {}/{runs}  counts {{{}}}  <- FLAPS",
                flap.fired_runs,
                flap.distribution(runs)
            );
        }
    }

    if !stable.is_empty() {
        let locs: Vec<String> = stable.iter().map(ToString::to_string).collect();
        let _ = writeln!(
            out,
            "  {} stable site(s) (fired {runs}/{runs} at a constant count): {}",
            stable.len(),
            locs.join(", ")
        );
    }

    if !agg.flaky_marked.is_empty() {
        let parts: Vec<String> = agg
            .flaky_marked
            .iter()
            .map(|(site, n)| format!("{site}×{n}"))
            .collect();
        let _ = writeln!(
            out,
            "  upstream flaky-marked (non-gating): {}",
            parts.join(", ")
        );
    }

    out.push('\n');
    out
}

#[cfg(test)]
mod tests;
