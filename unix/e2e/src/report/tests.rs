//! Unit tests for the tally and its summary line.

use super::Tally;
use crate::attribute::{TestResult, Verdict};

fn result(verdict: Verdict) -> TestResult {
    TestResult {
        name: "t".to_owned(),
        verdict,
    }
}

#[test]
fn the_summary_counts_known_failures_apart_from_ignored_tests() {
    let mut tally = Tally::default();
    tally.record("e2e::a", result(Verdict::Passed));
    tally.record("e2e::b", result(Verdict::Ignored));
    tally.record_known("e2e::c", 1307, Verdict::Failed("panicked".to_owned()));
    tally.processes = 2;
    assert_eq!(
        tally.summary_line(),
        "Summary: 3 tests: 1 passed, 0 failed, 1 ignored, 1 known failures, 0 not run; 2 processes"
    );
    assert!(
        !tally.is_red(),
        "a known failure that fails leaves the run green"
    );
}

#[test]
fn a_known_failure_that_passes_fails_the_run_naming_its_issue() {
    let mut tally = Tally::default();
    tally.record_known("e2e::c", 1307, Verdict::Passed);
    assert!(tally.is_red());
    assert_eq!((tally.failed, tally.known), (1, 0));
    let (id, report) = &tally.failures[0];
    assert_eq!(id, "e2e::c");
    assert!(report.contains("#1307"), "{report}");
    assert!(
        tally
            .summary_line()
            .contains("1 failed, 0 ignored, 0 known failures"),
        "{}",
        tally.summary_line()
    );
}
