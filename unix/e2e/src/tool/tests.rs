//! Unit tests for the bounded helper tools.

use std::{
    process::Command,
    time::{Duration, Instant},
};

use super::output;

fn shell(script: &str) -> Command {
    let mut command = Command::new("/bin/sh");
    command.args(["-c", script]);
    command
}

#[test]
fn a_tool_that_ends_gives_both_its_streams() {
    let captured = output(
        shell("echo out; echo err >&2"),
        Instant::now() + Duration::from_secs(5),
    )
    .expect("run sh");
    assert!(captured.complete);
    assert_eq!(captured.text, "out\nerr\n");
}

#[test]
fn a_tool_past_its_deadline_is_stopped_and_keeps_what_it_printed() {
    let started = Instant::now();
    let captured = output(
        shell("echo early; exec sleep 30"),
        started + Duration::from_millis(500),
    )
    .expect("run sh");
    assert!(!captured.complete);
    assert_eq!(captured.text, "early\n");
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[test]
fn a_tool_that_cannot_run_says_why() {
    let later = Instant::now() + Duration::from_secs(5);
    let missing = output(Command::new("/nonexistent/tool"), later)
        .err()
        .expect("no such tool");
    assert!(missing.contains("could not be started"), "{missing}");
    let late = output(shell("echo never"), Instant::now())
        .err()
        .expect("no time left");
    assert!(late.contains("not started"), "{late}");
}
