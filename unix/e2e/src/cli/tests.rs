//! Unit tests for the runner's argument parser.

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use super::parse_args;
use crate::run::Loader;

fn args(tokens: &[&str]) -> std::vec::IntoIter<String> {
    tokens
        .iter()
        .map(|t| (*t).to_owned())
        .collect::<Vec<_>>()
        .into_iter()
}

#[test]
fn defaults_fill_in_behind_the_mandatory_pair() {
    let config = parse_args(args(&["--wine", "/w", "--", "/a.exe", "/b.exe"])).unwrap();
    assert_eq!(config.loader, Loader::Wine(PathBuf::from("/w")));
    assert_eq!(config.jobs, 1);
    assert_eq!(config.timeout, Duration::from_mins(2));
    assert!(config.fail_fast);
    assert_eq!(config.filter, [] as [String; 0]);
    assert_eq!(config.skip, [] as [String; 0]);
    assert!(config.log_dir.is_none());
    assert!(!config.ignored);
    assert!(!config.system_stacks);
    assert!(config.known_failures.is_none());
    assert_eq!(config.exes.len(), 2);
}

#[test]
fn every_flag_is_read() {
    let config = parse_args(args(&[
        "--wine",
        "/w",
        "--jobs",
        "4",
        "--timeout",
        "240",
        "--no-fail-fast",
        "--filter",
        "msaa:: stencil",
        "--skip",
        "msaa::resolve window_lifecycle::",
        "--log-dir",
        "/l",
        "--ignored",
        "--known-failures",
        "/k.txt",
        "--system-stacks",
        "--",
        "/a.exe",
    ]))
    .unwrap();
    assert_eq!(config.known_failures.as_deref(), Some(Path::new("/k.txt")));
    assert_eq!(config.jobs, 4);
    assert_eq!(config.timeout, Duration::from_mins(4));
    assert!(!config.fail_fast);
    assert_eq!(config.filter, ["msaa::", "stencil"]);
    assert_eq!(config.skip, ["msaa::resolve", "window_lifecycle::"]);
    assert_eq!(config.log_dir.as_deref(), Some(Path::new("/l")));
    assert!(config.ignored);
    assert!(config.system_stacks);
}

#[test]
fn missing_and_malformed_inputs_name_themselves() {
    let err = |tokens: &[&str]| parse_args(args(tokens)).unwrap_err();
    assert!(err(&["--", "/a.exe"]).contains("--wine"));
    assert!(err(&["--wine", "/w"]).contains("no test binary"));
    assert!(err(&["--wine", "/w", "--jobs", "0", "--", "/a"]).contains("--jobs"));
    assert!(err(&["--wine", "/w", "--timeout", "x", "--", "/a"]).contains("--timeout"));
    assert!(err(&["--wine", "/w", "--log-dir"]).contains("--log-dir"));
    assert!(err(&["--wine", "/w", "--skip"]).contains("--skip"));
    assert!(err(&["--native", "--known-failures"]).contains("--known-failures"));
    assert!(err(&["--wine", "/w", "--bogus", "--", "/a"]).contains("--bogus"));
    assert!(err(&["--wine", "/w", "--native", "--", "/a"]).contains("exclude each other"));
    assert!(err(&["--", "/a"]).contains("--native"));
}

#[test]
fn native_binaries_are_started_directly() {
    let config = parse_args(args(&["--native", "--jobs", "2", "--", "/e2e"])).unwrap();
    assert_eq!(config.loader, Loader::Direct);
    assert_eq!(config.jobs, 2);
    assert_eq!(config.exes, [PathBuf::from("/e2e")]);
}
