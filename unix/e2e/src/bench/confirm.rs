//! The confirmation run: a row regresses only when a second, fresh run regresses it too.
//!
//! What a leg sets up once per run and keeps through all its rounds, such as
//! its own copy of the layer's files or a wineserver of its own, can move a
//! row by an offset that holds in every pair of that run and changes from run
//! to run. The pairs of one run cannot tell that offset from a change: their
//! spread reads near zero, and the row fails. A second run draws that state
//! afresh, so a real change regresses the row again and an offset does not.
//!
//! When the first run (the A/B directory `<out>`) fails by regressed rows
//! alone, [`judge`] names the benchmarks that hold them in [`CONFIRM_FILE`],
//! and `make bench-ab` sets the Wine tree up again and runs only those into
//! [`CONFIRM_DIR`] under `<out>`. Judging that run, [`settle`] keeps the first
//! run's regressed rows the confirmation run regresses too, by benchmark,
//! metric and direction, and drops the others. An exact count that changed, a
//! metric that vanished and a pass shape that changed are no offsets: they
//! fail the first run as they are, with no confirmation run. An improved row
//! needs none either.

use std::{
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

use super::{
    Leg,
    ab::HOST_ID,
    compare::{self, Comparison, Options, Row, Verdict},
    metrics,
    shape::ShapeReport,
};

/// The directory under the first run's A/B directory that holds the confirmation run.
pub const CONFIRM_DIR: &str = "confirm";

/// The file in a first run's A/B directory naming, one per line, the benchmarks to confirm.
///
/// Each line is a filter as `--bench` takes it: a benchmark's libtest path,
/// or the host emitter's id. A run that needs no confirmation leaves none.
pub const CONFIRM_FILE: &str = "confirm-benches.txt";

/// The name of the report each A/B directory keeps of its own judgement.
const REPORT_FILE: &str = "report.txt";

/// The meta key in which a benchmark names the libtest path of the test that wrote the file.
const TEST_META: &str = "test";

/// The meta key and value of the host emitter benchmark's files.
const HOST_KIND: (&str, &str) = ("kind", "host");

/// How a comparison's summary line starts, which a settlement leaves off the confirmation run's.
const SUMMARY_PREFIX: &str = "bench-compare: ";

/// One of the first run's regressed rows, with what the confirmation run made of it.
#[derive(Debug)]
pub struct Settled {
    pub bench: String,
    pub metric: String,
    /// The first run's change column.
    pub first: String,
    /// The confirmation run's change column and verdict, or that it has no such row.
    pub confirmation: String,
}

/// What a confirmation run made of the first run's regressed rows.
#[derive(Debug, Default)]
pub struct Settlement {
    /// Regressed in both runs: these fail.
    pub confirmed: Vec<Settled>,
    /// Regressed in the first run only.
    pub dropped: Vec<Settled>,
    /// Either run failed by an exact count, a vanished metric or a shape, which no run settles.
    pub other_failure: bool,
    /// The confirmation run's own summary, its verdict on its own rows, without the tool's name.
    pub summary: String,
}

impl Settlement {
    /// Whether the A/B run fails after its confirmation.
    #[must_use]
    pub const fn failed(&self) -> bool {
        !self.confirmed.is_empty() || self.other_failure
    }

    /// The report section that settles the first run's regressed rows, ending in the verdict.
    #[must_use]
    pub fn render(&self, confirm_dir: &Path) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "\n== confirmation run: {}", confirm_dir.display());
        let _ = writeln!(
            out,
            "confirmation run on its own: {}; only the first run's regressed rows are settled",
            self.summary
        );
        for (label, rows) in [
            ("confirmed", &self.confirmed),
            (
                "dropped, not regressed in the confirmation run",
                &self.dropped,
            ),
        ] {
            for row in rows {
                let _ = writeln!(
                    out,
                    "{label}: {} {}: first run {}; confirmation run {}",
                    row.bench, row.metric, row.first, row.confirmation
                );
            }
        }
        let _ = writeln!(
            out,
            "\nbench-ab: {}: {} regressed rows confirmed, {} dropped as unconfirmed{}",
            if self.failed() { "FAIL" } else { "PASS" },
            self.confirmed.len(),
            self.dropped.len(),
            if self.other_failure {
                "; a run failed on an exact count, a metric or a shape, which no run settles"
            } else {
                ""
            }
        );
        out
    }
}

/// Whether a failed comparison is one a confirmation run decides: every failing verdict regressed.
#[must_use]
pub fn needs_confirmation(comparison: &Comparison) -> bool {
    let failing = || {
        comparison
            .benches
            .iter()
            .flat_map(|bench| bench.rows.iter())
            .filter(|row| row.verdict.fails())
    };
    failing().next().is_some()
        && failing().all(|row| row.verdict == Verdict::Regression)
        && !comparison.shapes.iter().any(ShapeReport::fails)
}

/// Settle the `first` run's regressed rows against the `confirmation` run of their benchmarks.
///
/// A row is confirmed when the confirmation run has the same benchmark and
/// metric with a regressed verdict, which is the same direction: an
/// improvement there, a neutral verdict, or no such row drops it. A failure
/// that is no regression fails the settlement from either run, the first
/// included: `bench-compare` may judge it with other options than `bench-ab`.
#[must_use]
pub fn settle(first: &Comparison, confirmation: &Comparison) -> Settlement {
    let summary = confirmation.summary();
    let mut settlement = Settlement {
        summary: summary
            .strip_prefix(SUMMARY_PREFIX)
            .unwrap_or(&summary)
            .to_owned(),
        other_failure: fails_unregressed(first) || fails_unregressed(confirmation),
        ..Settlement::default()
    };
    for (bench, row) in regressed(first) {
        let again = confirmation
            .benches
            .iter()
            .find(|report| report.bench == bench)
            .and_then(|report| report.rows.iter().find(|other| other.metric == row.metric));
        let settled = Settled {
            bench: bench.to_owned(),
            metric: row.metric.clone(),
            first: row.change.clone(),
            confirmation: again.map_or_else(
                || "has no such row".to_owned(),
                |other| format!("{} ({})", other.change, other.verdict.label()),
            ),
        };
        if again.is_some_and(|other| other.verdict == Verdict::Regression) {
            settlement.confirmed.push(settled);
        } else {
            settlement.dropped.push(settled);
        }
    }
    settlement
}

/// The `--bench` filters of the benchmarks that hold `comparison`'s regressed rows.
///
/// Each benchmark's metrics file in the base leg's round 0 of `dir` names
/// its libtest path; a host emitter file names none, and its filter is the
/// host emitter's id.
///
/// # Errors
///
/// Returns a message when such a file cannot be read or names no test.
pub fn filters(dir: &Path, comparison: &Comparison) -> Result<Vec<String>, String> {
    let mut filters: Vec<String> = Vec::new();
    for (bench, _) in regressed(comparison) {
        let path = dir
            .join(Leg::Base.dir())
            .join("0")
            .join(format!("bench-{bench}.metrics"));
        let file = metrics::read(&path)?;
        let filter = if file.meta.get(HOST_KIND.0).map(String::as_str) == Some(HOST_KIND.1) {
            HOST_ID.to_owned()
        } else {
            file.meta
                .get(TEST_META)
                .cloned()
                .ok_or_else(|| format!("{}: no meta {TEST_META} line", path.display()))?
        };
        if !filters.contains(&filter) {
            filters.push(filter);
        }
    }
    Ok(filters)
}

/// The filters a first run in `dir` left in [`CONFIRM_FILE`].
///
/// # Errors
///
/// Returns a message when the file is missing, unreadable or empty: the run
/// in `dir` needs no confirmation.
pub fn read_filters(dir: &Path) -> Result<Vec<String>, String> {
    let path = dir.join(CONFIRM_FILE);
    let text = fs::read_to_string(&path).map_err(|e| {
        format!(
            "{}: {e}; the run in {} names nothing to confirm",
            path.display(),
            dir.display()
        )
    })?;
    let filters: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect();
    if filters.is_empty() {
        return Err(format!("{} names no benchmark", path.display()));
    }
    Ok(filters)
}

/// Where a confirmation run's own report goes, beside the run.
#[must_use]
pub fn own_report(out: &Path) -> PathBuf {
    out.join(REPORT_FILE)
}

/// Judge the A/B run in `out`, a first run or, with `first`, the confirmation run of `first`.
///
/// A first run is judged as `bench-compare` judges it. When it fails by
/// regressed rows alone, it also gets its [`CONFIRM_FILE`], and the report
/// says a confirmation run decides. A confirmation run's own report is
/// written to `own`, when given: `bench-ab` keeps it in the run's directory
/// ([`own_report`]), and `bench-compare`, judging the directories again,
/// writes none. The report at `report` is then the first run's, with the line
/// that a confirmation run decides, followed by the settlement, and the exit
/// code is the settlement's.
///
/// # Errors
///
/// Returns a message when either run cannot be judged or a file cannot be written.
pub fn judge(
    out: &Path,
    first: Option<&Path>,
    options: &Options,
    report: Option<&Path>,
    own: Option<&Path>,
) -> Result<ExitCode, String> {
    let Some(first) = first else {
        let comparison = compare::evaluate(out, options)?;
        let mut text = comparison.render();
        if needs_confirmation(&comparison) {
            let filters = filters(out, &comparison)?;
            let path = out.join(CONFIRM_FILE);
            fs::write(&path, format!("{}\n", filters.join("\n")))
                .map_err(|e| format!("{}: {e}", path.display()))?;
            text.push_str(&decides(&comparison, &filters));
        }
        print!("{text}");
        if let Some(path) = report {
            compare::write_report(path, &text)?;
        }
        return Ok(compare::exit_code(comparison.failed()));
    };
    let confirmation = compare::evaluate(out, options)?;
    let confirmation_text = confirmation.render();
    print!("{confirmation_text}");
    if let Some(path) = own {
        compare::write_report(path, &confirmation_text)?;
    }
    let first_comparison = compare::evaluate(first, options)?;
    let settlement = settle(&first_comparison, &confirmation);
    let section = settlement.render(out);
    print!("{section}");
    if let Some(path) = report {
        // Judged again with other options, such as an ACCEPT that settles every failing row,
        // the first run may need no confirmation run any more.
        let mut text = first_comparison.render();
        if needs_confirmation(&first_comparison) {
            text.push_str(&decides(
                &first_comparison,
                &filters(first, &first_comparison)?,
            ));
        }
        compare::write_report(path, &format!("{text}{section}"))?;
    }
    Ok(compare::exit_code(settlement.failed()))
}

/// The line after a first run's report that says a confirmation run of `filters` decides.
fn decides(comparison: &Comparison, filters: &[String]) -> String {
    format!(
        "bench-ab: {} regressed rows; a confirmation run of {} decides which of them count\n",
        regressed(comparison).len(),
        filters.join(", ")
    )
}

/// Whether `comparison` fails by anything but a regressed row: an exact count, a metric or a shape.
fn fails_unregressed(comparison: &Comparison) -> bool {
    comparison
        .benches
        .iter()
        .flat_map(|bench| bench.rows.iter())
        .any(|row| row.verdict.fails() && row.verdict != Verdict::Regression)
        || comparison.shapes.iter().any(ShapeReport::fails)
}

/// Every regressed row of `comparison`, with the benchmark it belongs to.
fn regressed(comparison: &Comparison) -> Vec<(&str, &Row)> {
    comparison
        .benches
        .iter()
        .flat_map(|bench| {
            bench
                .rows
                .iter()
                .filter(|row| row.verdict == Verdict::Regression)
                .map(|row| (bench.bench.as_str(), row))
        })
        .collect()
}

#[cfg(test)]
mod tests;
