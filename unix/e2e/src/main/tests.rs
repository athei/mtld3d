//! Unit tests for the runner's handling of known failures across binaries.

use super::{KnownRound, check_known_listed, known_round};
use crate::known::KnownFailures;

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
        known_round(names.clone(), "e2e", &[], &[], false, false),
        KnownRound::Run(names)
    );
}

#[test]
fn the_filter_and_the_skip_apply_to_known_failures() {
    let names = || strings(&["panic_report::a", "device::b"]);
    assert_eq!(
        known_round(names(), "e2e", &strings(&["device::"]), &[], false, false),
        KnownRound::Run(strings(&["device::b"]))
    );
    assert_eq!(
        known_round(
            names(),
            "e2e",
            &[],
            &strings(&["e2e::panic_report"]),
            false,
            false
        ),
        KnownRound::Run(strings(&["device::b"]))
    );
    assert_eq!(
        known_round(names(), "e2e", &strings(&["smoke::"]), &[], false, false),
        KnownRound::Nothing
    );
    assert_eq!(
        known_round(Vec::new(), "e2e", &[], &[], false, false),
        KnownRound::Nothing
    );
}

#[test]
fn an_ignored_run_selects_no_known_failure() {
    let names = strings(&["panic_report::a"]);
    assert_eq!(
        known_round(names.clone(), "e2e", &[], &[], true, false),
        KnownRound::Nothing
    );
    assert_eq!(
        known_round(names, "e2e", &[], &[], true, true),
        KnownRound::Nothing
    );
}

#[test]
fn a_stopped_main_run_counts_the_selected_known_failures_as_not_run() {
    // A failure under fail-fast or a GPU hang stops the leg; the known
    // failures the selection holds are still counted, as not run.
    let names = strings(&["panic_report::a", "device::b"]);
    assert_eq!(
        known_round(names, "e2e", &strings(&["device::"]), &[], false, true),
        KnownRound::NotRun(strings(&["device::b"]))
    );
}
