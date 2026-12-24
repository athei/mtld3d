//! Unit tests for the runner's handling of known failures across binaries.

use super::{CutShort, KnownRound, MainEnd, check_known_listed, known_round};
use crate::{attribute::BinaryOutcome, known::KnownFailures};

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

#[test]
fn the_stale_check_reads_every_binarys_whole_list() {
    let known = KnownFailures::parse("e2e::panic_report::a #1307\nother::b #2\n").unwrap();
    // Each id is listed by one of the two binaries; no filter is involved.
    let lists = [
        ("e2e".to_owned(), strings(&["smoke::x", "panic_report::a"])),
        ("other".to_owned(), strings(&["b"])),
    ];
    assert!(check_known_listed(&known, &lists).is_ok());
    // A binary that no longer lists its entry fails the run, naming it.
    let lists = [
        ("e2e".to_owned(), strings(&["smoke::x", "panic_report::a"])),
        ("other".to_owned(), strings(&["c"])),
    ];
    let err = check_known_listed(&known, &lists).unwrap_err();
    assert!(err.contains("other::b #2"), "{err}");
    assert!(!err.contains("e2e::panic_report::a"), "{err}");
    // A test of one binary does not satisfy an entry naming another.
    let lists = [("e2e".to_owned(), strings(&["panic_report::a", "b"]))];
    assert!(check_known_listed(&known, &lists).is_err());
}

#[test]
fn the_selected_known_failures_run_apart() {
    let names = strings(&["panic_report::a", "device::b"]);
    assert_eq!(
        known_round(names.clone(), "e2e", &[], &[], false, &MainEnd::Ran),
        KnownRound::Run(names)
    );
}

#[test]
fn the_filter_and_the_skip_apply_to_known_failures() {
    let names = || strings(&["panic_report::a", "device::b"]);
    let filter = strings(&["device::"]);
    assert_eq!(
        known_round(names(), "e2e", &filter, &[], false, &MainEnd::Ran),
        KnownRound::Run(strings(&["device::b"]))
    );
    let skip = strings(&["e2e::panic_report"]);
    assert_eq!(
        known_round(names(), "e2e", &[], &skip, false, &MainEnd::Ran),
        KnownRound::Run(strings(&["device::b"]))
    );
    let other = strings(&["smoke::"]);
    assert_eq!(
        known_round(names(), "e2e", &other, &[], false, &MainEnd::Ran),
        KnownRound::Nothing
    );
    assert_eq!(
        known_round(Vec::new(), "e2e", &[], &[], false, &MainEnd::Ran),
        KnownRound::Nothing
    );
}

#[test]
fn an_ignored_run_selects_no_known_failure() {
    let names = strings(&["panic_report::a"]);
    for end in [MainEnd::Ran, MainEnd::FailFast, MainEnd::CutShort] {
        assert_eq!(
            known_round(names.clone(), "e2e", &[], &[], true, &end),
            KnownRound::Nothing
        );
    }
}

#[test]
fn a_fail_fast_stop_counts_the_selected_known_failures_as_not_run() {
    // The total still equals the selection: the main run's rest is not run,
    // and so are the known failures the selection holds.
    let names = strings(&["panic_report::a", "device::b"]);
    let filter = strings(&["device::"]);
    assert_eq!(
        known_round(names, "e2e", &filter, &[], false, &MainEnd::FailFast),
        KnownRound::NotRun(strings(&["device::b"]))
    );
}

#[test]
fn a_gpu_hang_counts_no_known_failure() {
    // A hung leg has no verdict and its total is no selection count: the
    // main run's rest is not counted, and the known failures are not either.
    let names = strings(&["panic_report::a", "device::b"]);
    assert_eq!(
        known_round(names, "e2e", &[], &[], false, &MainEnd::CutShort),
        KnownRound::Nothing
    );
}

#[test]
fn a_deadlock_after_a_failure_is_not_repeated() {
    let deadlock = CutShort::of(&BinaryOutcome::Deadlocked).expect("it cuts the leg short");
    let (line, code) = deadlock.verdict("e2e", false);
    assert_eq!(
        line,
        "e2e: GPU HANG in e2e; CI repeats the leg once, because Apple's paravirtual GPU driver \
         deadlocked (athei/mtld3d#1484)"
    );
    assert_eq!(code, 3);
    let (line, code) = deadlock.verdict("e2e", true);
    assert!(!line.contains("GPU HANG"), "{line}");
    assert!(line.contains("tests had failed before"), "{line}");
    assert_eq!(code, 1);
}

#[test]
fn a_leg_cut_short_ends_with_the_line_and_code_of_its_cause() {
    // .github/actions/leg-report: `^(e2e|conformance): GPU HANG in `, which
    // the unreaped line does not match.
    assert_eq!(CutShort::of(&BinaryOutcome::Complete), None);
    let hang = CutShort::of(&BinaryOutcome::GpuHang).expect("a hang cuts the leg short");
    assert_eq!(
        hang.verdict("e2e", true),
        (
            "e2e: GPU HANG in e2e; the leg was cut short and has no verdict".to_owned(),
            3
        )
    );
    let unreaped = CutShort::of(&BinaryOutcome::Unreaped).expect("so does an unreaped process");
    assert_eq!(
        unreaped.verdict("e2e", true),
        (
            "e2e: UNREAPED in e2e; a test process did not exit, and the leg failed".to_owned(),
            2
        )
    );
}
