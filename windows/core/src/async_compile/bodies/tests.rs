//! Unit tests for the shader body table.
//!
//! The handles are plain integers; the threads stand for compile workers and
//! the encoder claiming one body at once.

use std::{sync::Barrier, thread};

use super::*;

fn body(text: &str) -> (BodyId, usize) {
    (BodyId::of_msl(text), text.len())
}

/// Claim `text` and expect to build it.
fn build<'a>(table: &'a BodyTable<u32>, text: &str) -> BuildGuard<'a, u32> {
    let (id, len) = body(text);
    match table.claim(id, len) {
        Claim::Build(guard) => guard,
        _ => panic!("{text:?} is new to the table"),
    }
}

/// What a claim of `text` answers, with the guard of a build dropped as a failure.
fn answer(table: &BodyTable<u32>, text: &str) -> &'static str {
    let (id, len) = body(text);
    match table.claim(id, len) {
        Claim::Ready(_) => "ready",
        Claim::Failed => "failed",
        Claim::Build(_) => "build",
        Claim::Collision => "collision",
    }
}

fn ready(table: &BodyTable<u32>, text: &str) -> Option<u32> {
    let (id, len) = body(text);
    match table.claim(id, len) {
        Claim::Ready(handles) => Some(handles),
        _ => None,
    }
}

#[test]
fn a_built_body_answers_its_handles_to_every_later_claim() {
    let table = BodyTable::new();
    build(&table, "a").finish(Some(7));
    assert_eq!(ready(&table, "a"), Some(7));
    assert_eq!(ready(&table, "a"), Some(7), "a hit builds nothing");
    assert_eq!(table.ready_count(), 1);
    assert_eq!(answer(&table, "b"), "build", "another body is new");
}

#[test]
fn a_finished_build_releases_the_thread_waiting_on_its_body() {
    let table = BodyTable::new();
    let guard = build(&table, "a");
    let claimed = Barrier::new(2);
    let waited = thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            claimed.wait();
            ready(&table, "a")
        });
        claimed.wait();
        guard.finish(Some(3));
        waiter.join().expect("the waiter returns")
    });
    assert_eq!(waited, Some(3));
}

#[test]
fn a_dropped_guard_fails_the_body_and_releases_its_waiter() {
    let table = BodyTable::new();
    let guard = build(&table, "a");
    let claimed = Barrier::new(2);
    let waited = thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            claimed.wait();
            answer(&table, "a")
        });
        claimed.wait();
        drop(guard);
        waiter.join().expect("the waiter returns")
    });
    assert_eq!(waited, "failed");
    assert_eq!(
        answer(&table, "a"),
        "failed",
        "a failure is not built again"
    );
    assert_eq!(table.ready_count(), 0);
}

#[test]
fn a_failed_build_is_recorded_as_failed() {
    let table = BodyTable::new();
    build(&table, "a").finish(None);
    assert_eq!(answer(&table, "a"), "failed");
    assert!(table.drain_ready().is_empty(), "a failure owns no handles");
}

#[test]
fn forgetting_failures_lets_a_failed_body_build_again_and_keeps_the_built_ones() {
    let table = BodyTable::new();
    build(&table, "a").finish(None);
    build(&table, "b").finish(Some(2));
    table.forget_failures();
    assert_eq!(ready(&table, "b"), Some(2));
    build(&table, "a").finish(Some(1));
    assert_eq!(ready(&table, "a"), Some(1));
    assert_eq!(table.ready_count(), 2);
}

#[test]
fn draining_hands_back_every_owned_handle_once_and_empties_the_table() {
    let table = BodyTable::new();
    build(&table, "a").finish(Some(1));
    build(&table, "b").finish(Some(2));
    build(&table, "c").finish(None);
    table.keep_unshared(3);
    let (id, len) = body("d");
    table.adopt_ready(id, len, 4);
    assert_eq!(table.ready_count(), 4);
    let mut drained = table.drain_ready();
    drained.sort_unstable();
    assert_eq!(drained, [1, 2, 3, 4]);
    assert!(
        table.drain_ready().is_empty(),
        "nothing is handed back twice"
    );
    assert_eq!(table.ready_count(), 0);
    for text in ["a", "b", "c", "d"] {
        assert_eq!(answer(&table, text), "build", "{text:?} left the table");
    }
}

#[test]
fn a_text_of_another_length_under_a_held_id_is_a_collision_built_apart() {
    let table = BodyTable::new();
    let (id, len) = body("a");
    build(&table, "a").finish(Some(1));
    assert!(matches!(table.claim(id, len + 1), Claim::Collision));
    table.keep_unshared(2);
    assert_eq!(ready(&table, "a"), Some(1), "the first text keeps the id");
    assert_eq!(table.ready_count(), 2);
    let mut drained = table.drain_ready();
    drained.sort_unstable();
    assert_eq!(drained, [1, 2], "the table owns the collision's build too");
}

#[test]
fn adopting_a_held_id_keeps_both_builds_and_answers_the_first() {
    let table = BodyTable::new();
    let (id, len) = body("a");
    table.adopt_ready(id, len, 1);
    table.adopt_ready(id, len, 2);
    assert_eq!(ready(&table, "a"), Some(1));
    let mut drained = table.drain_ready();
    drained.sort_unstable();
    assert_eq!(drained, [1, 2]);
}

#[test]
fn two_threads_claiming_one_new_body_build_it_once() {
    let table = BodyTable::new();
    let start = Barrier::new(2);
    let claim = || {
        start.wait();
        let (id, len) = body("a");
        match table.claim(id, len) {
            Claim::Build(guard) => {
                guard.finish(Some(9));
                "build"
            }
            Claim::Ready(9) => "ready",
            _ => "other",
        }
    };
    let mut answers = thread::scope(|scope| {
        let first = scope.spawn(claim);
        let second = scope.spawn(claim);
        [first, second].map(|thread| thread.join().expect("both claims return"))
    });
    answers.sort_unstable();
    assert_eq!(answers, ["build", "ready"]);
    assert_eq!(table.ready_count(), 1);
}
