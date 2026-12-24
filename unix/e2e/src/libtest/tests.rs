//! Unit tests for the libtest output reader.
//!
//! The lines are what a test binary prints under Wine: the threaded and the
//! single-threaded forms of a result, a start line a dying process leaves
//! behind, a test's own output landing inside a line and behind an outcome,
//! the summary counts, and the panic report that names the failing test.

use super::{
    Event, Outcome, Parser, Summary, failure_report, is_slow_warning, listed_tests, panic_report,
    panicked_test, panicked_tests,
};

fn finished(name: &str, outcome: Outcome) -> Event {
    Event::Finished {
        name: name.to_owned(),
        outcome,
    }
}

fn one(events: Vec<Event>) -> Option<Event> {
    assert!(events.len() <= 1, "{events:?}");
    events.into_iter().next()
}

#[test]
fn a_whole_result_line_finishes_a_test() {
    let mut parser = Parser::default();
    assert_eq!(
        one(parser.line("test textures::lock_a8r8g8b8 ... ok")),
        Some(finished("textures::lock_a8r8g8b8", Outcome::Ok))
    );
    assert_eq!(
        one(parser.line("test device::reset ... FAILED")),
        Some(finished("device::reset", Outcome::Failed))
    );
    assert_eq!(
        one(parser.line("test msaa::resolve ... ignored, no 4x")),
        Some(finished("msaa::resolve", Outcome::Ignored))
    );
    assert_eq!(one(parser.line("running 3 tests")), None);
    assert_eq!(one(parser.line("")), None);
}

#[test]
fn only_the_warning_about_a_slow_test_is_one() {
    let warning = "test device::reset has been running for over 60 seconds";
    assert!(is_slow_warning(warning));
    assert_eq!(one(Parser::default().line(warning)), None);
    assert!(!is_slow_warning("test device::reset ... ok"));
    assert!(!is_slow_warning("running 3 tests"));
}

#[test]
fn a_start_line_is_closed_by_the_next_bare_outcome() {
    let mut parser = Parser::default();
    assert_eq!(
        one(parser.line("test draw::quad ... ")),
        Some(Event::Started("draw::quad".to_owned()))
    );
    assert_eq!(
        one(parser.line("ok")),
        Some(finished("draw::quad", Outcome::Ok))
    );
    assert_eq!(one(parser.line("ok")), None, "nothing pending any more");
}

#[test]
fn a_print_inside_a_start_line_still_starts_the_test() {
    let mut parser = Parser::default();
    assert_eq!(
        one(parser.line("test draw::quad ... device created")),
        Some(Event::Started("draw::quad".to_owned()))
    );
    assert_eq!(
        one(parser.line("FAILED")),
        Some(finished("draw::quad", Outcome::Failed))
    );
}

#[test]
fn the_summary_counts_are_read() {
    let mut parser = Parser::default();
    let line = "test result: FAILED. 3 passed; 1 failed; 2 ignored; 0 measured; 5 filtered out; finished in 0.23s";
    assert_eq!(
        one(parser.line(line)),
        Some(Event::Summary(Summary {
            passed: 3,
            failed: 1,
            ignored: 2,
            filtered_out: 5,
        }))
    );
}

#[test]
fn the_panic_report_names_the_test_thread() {
    let stderr = "0024:fixme:d3d9:something\n\
        thread 'device::reset_bad_dims' panicked at tests/e2e/device.rs:70:5:\n\
        assertion `left == right` failed\n\
        \x20 left: 0\n\
        \x20right: 1\n\
        note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace\n\
        wine: something else\n\
        thread 'device::concurrent_retargets' (12) panicked at tests/e2e/device.rs:1830:21:\n\
        attribution probe\n";
    assert_eq!(
        panicked_test("thread 'device::reset_bad_dims' panicked at x.rs:1:1:"),
        Some("device::reset_bad_dims")
    );
    assert_eq!(
        panicked_test("thread 'device::reset_bad_dims' (756) panicked at x.rs:1:1:"),
        Some("device::reset_bad_dims"),
        "the thread id the hook prints between name and verb"
    );
    assert_eq!(
        panicked_test("thread '<unnamed>' (13) panicked at x.rs:1:1:"),
        Some("<unnamed>"),
        "a worker with no name names no test, and nothing here invents one"
    );
    assert_eq!(panicked_test("thread 'main' panicked at x.rs:1:1:"), None);
    assert_eq!(panicked_test("thread 'x' something else"), None);
    assert_eq!(
        panicked_tests(stderr),
        ["device::reset_bad_dims", "device::concurrent_retargets"],
        "a worker's report, thread id and all, names the test the worker is named after"
    );
    let report = panic_report(stderr, "device::reset_bad_dims").unwrap();
    assert!(report.starts_with("thread 'device::reset_bad_dims' panicked"));
    assert!(report.ends_with("right: 1"), "{report}");
    assert_eq!(panic_report(stderr, "other"), None);
}

#[test]
fn the_failures_section_is_read_per_test() {
    let stdout = "test a ... FAILED\ntest b ... FAILED\n\nfailures:\n\n\
        ---- a stdout ----\nfirst message\nsecond line\n\n\
        ---- b stdout ----\nother\n\n\nfailures:\n    a\n    b\n";
    assert_eq!(
        failure_report(stdout, "a").as_deref(),
        Some("first message\nsecond line")
    );
    assert_eq!(failure_report(stdout, "b").as_deref(), Some("other"));
    assert_eq!(failure_report(stdout, "c"), None);
}

#[test]
fn the_list_output_yields_the_names() {
    assert_eq!(
        listed_tests("a::b: test\nc: test\n\n2 tests, 0 benchmarks\n"),
        ["a::b", "c"]
    );
}

/// A print landing between an outcome and its newline still yields the result.
///
/// libtest writes the outcome word and the newline after it separately, so
/// with more than one test thread a print from another test lands between
/// them and the two share a line. Reading that line as a start would lose
/// the result the process did report.
#[test]
fn a_print_behind_an_outcome_does_not_lose_the_result() {
    let mut parser = Parser::default();
    assert_eq!(
        parser.line("test clip_planes::state_block ... ok[e2e] running textures::lock"),
        [finished("clip_planes::state_block", Outcome::Ok)]
    );
    assert_eq!(
        one(parser.line("")),
        None,
        "the newline libtest wrote after the print is a line of its own"
    );
    assert_eq!(
        parser.line("test device::reset ... FAILED[e2e] running msaa::resolve"),
        [finished("device::reset", Outcome::Failed)]
    );
    assert_eq!(
        parser.line("test draw::quad ... "),
        [Event::Started("draw::quad".to_owned())]
    );
    assert_eq!(
        parser.line("ok[e2e] running draw::tri"),
        [finished("draw::quad", Outcome::Ok)],
        "a bare outcome carries a print behind it too"
    );
}

/// A word that only opens with an outcome is not one.
#[test]
fn a_print_that_opens_like_an_outcome_is_not_read_as_one() {
    let mut parser = Parser::default();
    assert_eq!(
        parser.line("test draw::quad ... okay, device created"),
        [Event::Started("draw::quad".to_owned())]
    );
}
