//! The test a thread is running, named on stderr for the e2e runner.
//!
//! libtest writes a test's name before it runs only when there is one test
//! thread; on more it writes nothing until the test finishes, so a process
//! that dies with several tests in flight leaves no account of which they
//! were and the runner has to run every test left to find out. A test that
//! reaches `d3d9.dll` names itself here instead, and the runner reads the
//! names it has no outcome line for as the set that was in flight.
//!
//! The name goes to stderr because libtest's report goes to stdout, and a
//! result line there is three writes: the name, the outcome word, and the
//! newline. A print from a test thread that lands between the last two
//! joins the result and the announcement into one line, which is a result
//! the runner has to work to read back.
//!
//! The name is the thread's, because libtest runs every test on a thread
//! named after it, at any thread count. The main thread is skipped: libtest
//! runs a test there only when it cannot spawn a thread, and then the name
//! would be nobody's. Once per thread, since a test may build more than one
//! interface and libtest gives each test a thread of its own.
//!
//! A thread the test spawns itself carries no name of its own, so a device
//! it creates would name nobody and a panic on it would read
//! `thread '<unnamed>'`, which names no test either: the runner would have
//! to run every test that was in flight again to find the culprit. Every
//! worker of the suite is therefore spawned through [`spawn_scoped`], which
//! gives it the spawning thread's name. That name is the test's libtest
//! path on a thread libtest created, and on a worker it is the name that
//! worker was given, so a worker of a worker is named after the test too.
//! Each worker then announces once, the same name as its test, and the
//! runner reads a name it has seen before as the one test.
//!
//! [`tests_run_one_at_a_time`] tells a test whether any other test can be in
//! flight beside it, for a test whose precondition another test can take
//! away, such as a parked box of the process-wide page-box pool.

use std::{
    cell::Cell,
    thread::{self, Builder, Scope, ScopedJoinHandle},
};

/// The stderr marker; what follows it is the test's libtest path.
const RUNNING: &str = "[e2e] running ";

thread_local! {
    /// Whether this thread has already named its test.
    static NAMED: Cell<bool> = const { Cell::new(false) };
}

/// Name the test this thread runs on stderr, once per thread.
pub fn announce() {
    if NAMED.with(|named| named.replace(true)) {
        return;
    }
    let Some(name) = test_of_this_thread() else {
        return;
    };
    eprintln!("{RUNNING}{name}");
}

/// The libtest path of the test this thread runs, read from the thread's name.
///
/// libtest names a test's thread after the test, and [`spawn_scoped`] gives
/// a worker its spawner's name, so on any thread of a test this is the path
/// `--exact` takes to run that test again in a child process. A test that
/// moves to another module takes its path along, where a literal would go
/// stale and select nothing.
///
/// # Panics
///
/// Panics on the main thread or a thread with no name, which run no test of
/// their own.
#[must_use]
pub fn current_test_path() -> String {
    test_of_this_thread().expect("a test runs on a thread named after it")
}

/// Spawn a scoped thread named after the current one.
///
/// The name is what a panic report and an announcement carry, so a worker
/// spawned here fails and names itself as the test it works for rather
/// than as `<unnamed>`. A thread with no name (the main thread of a binary
/// that runs its tests there) spawns an unnamed worker, since there is no
/// test to name.
///
/// # Panics
///
/// Panics when the thread cannot be spawned, which no test can recover
/// from.
pub fn spawn_scoped<'scope, 'env, F, T>(
    scope: &'scope Scope<'scope, 'env>,
    f: F,
) -> ScopedJoinHandle<'scope, T>
where
    F: FnOnce() -> T + Send + 'scope,
    T: Send + 'scope,
{
    let current = thread::current();
    current
        .name()
        .map_or_else(Builder::new, |name| Builder::new().name(name.to_owned()))
        .spawn_scoped(scope, f)
        .expect("a test's worker thread can be spawned")
}

/// Whether this process runs its tests one at a time, as `--test-threads=1` asks libtest.
///
/// The e2e runner starts every test process with `--test-threads=<JOBS>`,
/// and its one-thread recovery rounds with `1`. On one thread libtest
/// starts a test only once the test before it has returned and its thread
/// has been joined, so whatever that test did, the teardown of its devices
/// included, is over; a test's workers are scoped ([`spawn_scoped`]) and
/// end with it. A process started without the flag answers false, the
/// answer that asks the least of a test.
#[must_use]
pub fn tests_run_one_at_a_time() -> bool {
    let mut args = std::env::args();
    while let Some(arg) = args.next() {
        let count = match arg.strip_prefix("--test-threads") {
            Some("") => args.next(),
            Some(value) => value.strip_prefix('=').map(str::to_owned),
            None => continue,
        };
        return count.as_deref() == Some("1");
    }
    false
}

/// The test this thread runs: its name, unless it is the main thread or has none.
///
/// libtest runs a test on the main thread only when it cannot spawn one, and
/// then the name is nobody's.
fn test_of_this_thread() -> Option<String> {
    thread::current()
        .name()
        .filter(|name| *name != "main")
        .map(str::to_owned)
}
