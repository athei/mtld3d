//! Unit tests for the known-failures file.

use std::collections::BTreeSet;

use super::KnownFailures;

#[test]
fn comments_and_blank_lines_are_skipped() {
    let known = KnownFailures::parse(
        "# The tests that fail against the native build.\n\
         \n\
         e2e::panic_report::a_panic #1307\n\
         \x20  \n\
         # e2e::commented::out #1\n\
         e2e::other::test #42\n",
    )
    .unwrap();
    assert_eq!(known.issue_of("e2e::panic_report::a_panic"), Some(1307));
    assert_eq!(known.issue_of("e2e::other::test"), Some(42));
    assert_eq!(known.issue_of("e2e::commented::out"), None);
    assert_eq!(
        known.names_in("e2e"),
        ["panic_report::a_panic", "other::test"]
    );
}

#[test]
fn a_file_of_comments_alone_lists_nothing_and_passes_the_stale_check() {
    let known = KnownFailures::parse(
        "# The tests that fail against the native build.\n\
         #\n\
         # One line per test.\n",
    )
    .unwrap();
    assert_eq!(known.names_in("e2e"), [] as [String; 0]);
    assert_eq!(known.issue_of("e2e::smoke::x"), None);
    assert!(known.check_listed(&BTreeSet::new()).is_ok());
    let empty = KnownFailures::parse("").unwrap();
    assert_eq!(empty.names_in("e2e"), [] as [String; 0]);
}

#[test]
fn a_malformed_id_is_refused() {
    for text in [
        "e2e::a e2e::b #1307\n",
        "e2e:: a #1307\n",
        "e2e::a\t#1307\n",
    ] {
        let parsed = KnownFailures::parse(text);
        assert!(parsed.is_err(), "{text:?} parsed");
    }
    let err = KnownFailures::parse("e2e::a e2e::b #1\n").err().unwrap();
    assert!(err.contains("line 1"), "{err}");
}

#[test]
fn a_missing_or_bad_issue_is_refused() {
    let err = |text: &str| KnownFailures::parse(text).err().unwrap();
    assert!(err("e2e::a\n").contains("names no issue"));
    assert!(err("e2e::a 1307\n").contains("names no issue"));
    assert!(err("e2e::a #\n").contains("no issue number"));
    assert!(err("e2e::a #12x\n").contains("no issue number"));
    assert!(err("e2e::a #0\n").contains("no issue number"));
    assert!(err("e2e::a #+12\n").contains("no issue number"));
    assert!(err("e2e::a #012\n").contains("no issue number"));
    assert!(err("e2e::a #12 #13\n").contains("no issue number"));
    assert!(err("# header\ne2e::ok #1\ne2e::b\n").contains("line 3"));
}

#[test]
fn a_duplicate_id_is_refused() {
    let err = KnownFailures::parse("e2e::a #1\ne2e::b #2\ne2e::a #3\n")
        .err()
        .unwrap();
    assert!(
        err.contains("line 3") && err.contains("listed twice"),
        "{err}"
    );
}

#[test]
fn a_stale_entry_fails_against_the_list() {
    let known = KnownFailures::parse("e2e::kept #1\ne2e::gone #2\ne2e::also_gone #3\n").unwrap();
    let listed: BTreeSet<String> = ["e2e::kept", "e2e::other"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let err = known.check_listed(&listed).unwrap_err();
    assert!(
        err.contains("e2e::gone #2") && err.contains("e2e::also_gone #3"),
        "{err}"
    );
    assert!(!err.contains("e2e::kept"), "{err}");
    let all: BTreeSet<String> = ["e2e::kept", "e2e::gone", "e2e::also_gone"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    assert!(known.check_listed(&all).is_ok());
}

#[test]
fn ids_match_exactly_not_by_substring() {
    let known = KnownFailures::parse("e2e::device::reset #7\n").unwrap();
    assert_eq!(known.issue_of("e2e::device::reset"), Some(7));
    assert_eq!(known.issue_of("e2e::device::reset_bad_dims_rejected"), None);
    assert_eq!(known.issue_of("e2e::device::rese"), None);
    let listed: BTreeSet<String> = ["e2e::device::reset_bad_dims_rejected".to_owned()].into();
    assert!(known.check_listed(&listed).is_err());
    assert_eq!(known.names_in("e2e"), ["device::reset"]);
    assert_eq!(known.names_in("e2"), [] as [String; 0]);
    assert_eq!(known.names_in("exit_code"), [] as [String; 0]);
}
