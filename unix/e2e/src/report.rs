//! The run's report: one line per test as it lands, and a tally that never undercounts.

use crate::attribute::{Report, TestResult, Verdict};

/// The tally across every binary.
#[derive(Default)]
pub struct Tally {
    pub passed: u32,
    pub failed: u32,
    pub ignored: u32,
    /// Known failures that failed as expected (see `known`).
    pub known: u32,
    pub not_run: u32,
    pub processes: u32,
    /// `(id, report)` of every failed test, for the list at the end.
    pub failures: Vec<(String, String)>,
}

/// The tally of one binary, printing each line under the binary's name.
pub struct BinaryReport<'a> {
    pub binary: &'a str,
    pub tally: &'a mut Tally,
}

impl Report for BinaryReport<'_> {
    fn result(&mut self, result: TestResult) {
        self.tally
            .record(&crate::select::test_id(self.binary, &result.name), result);
    }

    fn note(&mut self, note: &str) {
        print_note(self.binary, note);
    }
}

/// The tally of a binary's known failures, each run apart and expected to fail.
pub struct KnownReport<'a> {
    pub binary: &'a str,
    pub known: &'a crate::known::KnownFailures,
    pub tally: &'a mut Tally,
}

impl Report for KnownReport<'_> {
    fn result(&mut self, result: TestResult) {
        let id = crate::select::test_id(self.binary, &result.name);
        match self.known.issue_of(&id) {
            Some(issue) => self.tally.record_known(&id, issue, result.verdict),
            // Only listed tests run in this round, so every id has its entry.
            None => self.tally.record(&id, result),
        }
    }

    fn note(&mut self, note: &str) {
        print_note(self.binary, note);
    }
}

impl Tally {
    /// Count `result` under `id` and print its line.
    pub fn record(&mut self, id: &str, result: TestResult) {
        match result.verdict {
            Verdict::Passed => {
                self.passed += 1;
                println!("PASS {id}");
            }
            Verdict::Ignored => {
                self.ignored += 1;
                println!("SKIP {id} (ignored)");
            }
            Verdict::NotRun => {
                self.not_run += 1;
                println!("SKIP {id} (not run after a failure)");
            }
            Verdict::Failed(report) => self.fail(id, report),
        }
    }

    /// Count the verdict of `id`, a known failure of `issue`, and print its line.
    ///
    /// A failure is what the entry says will happen, so it counts as known
    /// and leaves the run green. A pass means the entry no longer holds, and
    /// fails the run until the line is removed.
    pub fn record_known(&mut self, id: &str, issue: u32, verdict: Verdict) {
        match verdict {
            Verdict::Failed(report) => {
                self.known += 1;
                println!("XFAIL {id} (known failure #{issue})");
                for line in report.lines() {
                    println!("     {line}");
                }
            }
            Verdict::Passed => self.fail(
                id,
                format!(
                    "a known failure of #{issue} passed: if #{issue} is fixed, remove its line \
                     from the known failures"
                ),
            ),
            Verdict::Ignored => {
                self.ignored += 1;
                println!("SKIP {id} (ignored; known failure #{issue})");
            }
            Verdict::NotRun => {
                self.not_run += 1;
                println!("SKIP {id} (not run after a failure; known failure #{issue})");
            }
        }
    }

    /// Every test counted, whatever became of it.
    #[must_use]
    pub const fn total(&self) -> u32 {
        self.passed + self.failed + self.ignored + self.known + self.not_run
    }

    /// Whether the run is red: a failure, or tests left unrun by one.
    #[must_use]
    pub const fn is_red(&self) -> bool {
        self.failed > 0 || self.not_run > 0
    }

    /// The summary line.
    #[must_use]
    pub fn summary_line(&self) -> String {
        format!(
            "Summary: {} tests: {} passed, {} failed, {} ignored, {} known failures, {} not run; \
             {} processes",
            self.total(),
            self.passed,
            self.failed,
            self.ignored,
            self.known,
            self.not_run,
            self.processes
        )
    }

    /// The summary lines, and the failed ids again where they are easy to find.
    pub fn print_summary(&self) {
        println!();
        println!("{}", self.summary_line());
        if !self.failures.is_empty() {
            println!("FAILED:");
            for (id, _) in &self.failures {
                println!("    {id}");
            }
        }
    }

    /// Count `id` failed with `report`, and print its lines.
    fn fail(&mut self, id: &str, report: String) {
        self.failed += 1;
        println!("FAIL {id}");
        for line in report.lines() {
            println!("     {line}");
        }
        self.failures.push((id.to_owned(), report));
    }
}

/// Print `note` about a process of `binary`, its first line after the binary's name.
fn print_note(binary: &str, note: &str) {
    let mut lines = note.lines();
    println!("NOTE {binary}: {}", lines.next().unwrap_or_default());
    for line in lines {
        println!("     {line}");
    }
}

#[cfg(test)]
mod tests;
