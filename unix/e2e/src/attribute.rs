//! Run one binary's tests to completion and attribute what its processes report.
//!
//! An unfiltered binary runs in one process at first. Explicit selections
//! are split to fit each process's command line. A process that ends with
//! tests unaccounted for (the harness's panic hook ends it at the first
//! failed assertion, a crash takes it down, the watchdog kills a hang)
//! costs one result and one more process: the test the end is attributed
//! to is marked failed, and the rest run again from a fresh process. When
//! several tests were in flight and nothing names the culprit, the in-flight
//! set runs once more on one thread, where libtest prints each test's name
//! before running it. Every round strictly shrinks what is left, so the loop
//! ends.
//!
//! What was in flight is not libtest's to say once more than one test runs
//! at a time: it names a test only when the test finishes. So a test names
//! itself when it starts (see [`announced`]), and a process that ends with
//! several unaccounted for is narrowed to the tests that had named
//! themselves and not finished. Those run one at a time, where a start line
//! names the culprit; the rest wait for a process of their own at the width
//! the caller asked for, since nothing so far says they were involved. The
//! announcements are on stderr, where they cannot land inside a result
//! line libtest is writing to stdout.
//!
//! A process that ends cleanly is still checked against libtest's own
//! account. Its `test result:` line counts the results it printed, and a
//! tally short of that count means a result never reached the runner
//! whatever the reason. The tests with no outcome are then named, out of
//! the selection or out of `--list`, and run again in a fresh process, so
//! the run reports on every test it was asked for rather than on a smaller
//! suite.
//!
//! The layer keeps an account of its own. Its log file, not the process's
//! stderr, is where its crash report goes, so a note about a process that
//! ended unaccounted for quotes both, and the runner moves that log out of
//! the layer's retention (the newest ten logs of each executable name, which
//! the runs that follow soon exceed) so the account is still there when
//! someone reads the note.
//! A driver GPU-hang report in either account ends the leg before attribution
//! can launch another process, and both accounts are kept immediately.
//! A process that did not exit after it was killed ends the leg too: the
//! results it printed are reported, the tests running in it fail, and no
//! other process starts. When the binary cannot list itself after a process
//! ended with tests unaccounted for, the tests running in that process fail
//! the same way, since no fresh process can run them again.
//!
//! One kind of test ends its process on purpose: it declares its name and
//! the code it is about to exit with on stdout (see [`declared_exit`]), and
//! the exit code is then the whole assertion, since libtest never gets to
//! report a result. A binary that carries such a test carries nothing else.

use std::{
    collections::{BTreeSet, VecDeque},
    mem,
    path::PathBuf,
};

use crate::{
    binary::{LayerLog, stderr_tail},
    libtest::{self, Event, Outcome, Summary},
    run::ExitKind,
};

/// The stdout marker of a test that ends the process it runs in.
///
/// What follows it is the test's name, then [`ENDS_PROCESS_CODE`] and the
/// exit code. libtest leaves its own `test <name> ... ` line open while a
/// test runs, so the marker can land in the middle of a line and is searched
/// for rather than matched at the start.
const ENDS_PROCESS: &str = "[e2e] test ";
/// What separates the test's name from its exit code in the marker.
const ENDS_PROCESS_CODE: &str = " ends this process with exit code ";

/// The stderr marker of a test that has started; what follows it is its name.
///
/// Printed by the test binary's shared harness on the thread libtest named
/// after the test, and on stderr so that it can never land inside the
/// result line libtest is writing to stdout. Searched for rather than
/// matched at the start, since Wine's own chatter shares the stream.
const RUNNING: &str = "[e2e] running ";

/// How a process of the binary ended, with everything it printed.
pub struct ProcessEnd {
    pub pid: u32,
    pub kind: ExitKind,
    pub stdout: String,
    pub stderr: String,
    /// The GPU hang that took the process, if one did.
    pub gpu_hang: Option<GpuHang>,
}

/// How a GPU hang showed itself.
#[derive(Debug, PartialEq, Eq)]
pub enum GpuHang {
    /// The process or its layer log holds the driver's report of it.
    Reported,
    /// The record of the silent process shows the paravirtual driver's deadlock (see `stall`).
    Deadlocked,
}

impl GpuHang {
    /// The hang of a process that ended as `kind`, from its output and its record.
    ///
    /// A process that ended cleanly after its record was not in a deadlock,
    /// whatever its threads were doing at that moment.
    #[must_use]
    pub fn of(kind: ExitKind, reported: bool, deadlocked: bool) -> Option<Self> {
        if reported {
            Some(Self::Reported)
        } else if deadlocked && kind != ExitKind::Code(0) {
            Some(Self::Deadlocked)
        } else {
            None
        }
    }

    /// The reason in a note, without a full stop.
    #[must_use]
    pub const fn describe(&self) -> &'static str {
        match self {
            Self::Reported => "the driver reported a GPU hang",
            Self::Deadlocked => "Apple's paravirtual GPU driver deadlocked (athei/mtld3d#1484)",
        }
    }
}

/// Runs the processes of one test binary.
pub trait Launcher {
    /// Number of leading names that fit one process's command line.
    ///
    /// # Errors
    ///
    /// Returns a message if even the first name cannot fit.
    fn batch_len(&self, names: &[String], _threads: u32) -> Result<usize, String> {
        Ok(names.len())
    }

    /// Run `names` (`None` = every test) on `threads` test threads, streaming stdout events.
    ///
    /// # Errors
    ///
    /// Returns a message when the process cannot be spawned.
    fn run(
        &mut self,
        names: Option<&[String]>,
        threads: u32,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<ProcessEnd, String>;

    /// Every test the binary carries, in libtest's order.
    ///
    /// # Errors
    ///
    /// Returns why the binary did not list itself.
    fn list(&mut self) -> Result<Vec<String>, ListError>;

    /// Keep the whole stderr of the process `pid`, and name the file it went to.
    ///
    /// A report shows only [`stderr_tail`], and a failure that starts
    /// outside the test binary prints what it was long before that tail:
    /// the file is where that first line survives.
    ///
    /// # Errors
    ///
    /// Returns the reason when the file cannot be written.
    fn keep_stderr(&self, pid: u32, stderr: &str) -> Result<PathBuf, String>;

    /// Keep the captured streams and exit status of an abnormal completed process.
    ///
    /// # Errors
    ///
    /// Returns the reason when the diagnostic file cannot be written.
    fn keep_process(&self, end: &ProcessEnd) -> Result<PathBuf, String>;

    /// Keep the layer's own log of the process `pid`, and read its account of the end.
    ///
    /// The layer writes every line, its crash report included, into this
    /// file and never to the pipes the runner reads, so a process the layer
    /// ended says nothing on stderr and the file is the only account of it.
    /// The layer also removes all but the newest ten logs of an executable
    /// name as later processes of it create theirs, so the file is moved to
    /// a name that retention never matches, beside the kept stderr.
    ///
    /// # Errors
    ///
    /// Returns the reason when the file cannot be read, which for a process
    /// that logged nothing is that it was never created.
    fn keep_layer_log(&self, pid: u32) -> Result<LayerLog, String>;
}

/// Why a binary did not list its tests.
#[derive(Debug)]
pub enum ListError {
    /// The `--list` process did not exit after it was killed, so no other may start.
    Unreaped(String),
    /// Anything else, with the reason.
    Failed(String),
}

impl ListError {
    /// The reason, whichever it is.
    #[must_use]
    pub fn message(self) -> String {
        match self {
            Self::Unreaped(message) | Self::Failed(message) => message,
        }
    }
}

/// What became of one test.
#[derive(Debug, PartialEq, Eq)]
pub enum Verdict {
    Passed,
    /// With the report: the panic message, libtest's failure block, or how the process ended.
    Failed(String),
    Ignored,
    /// Left unrun after an earlier failure stopped the run.
    NotRun,
}

/// One test's result, by its libtest path.
#[derive(Debug, PartialEq, Eq)]
pub struct TestResult {
    pub name: String,
    pub verdict: Verdict,
}

/// Why a binary's measurement ended.
#[derive(Debug, PartialEq, Eq)]
pub enum BinaryOutcome {
    Complete,
    /// The driver reported a GPU hang, so the leg has no verdict.
    GpuHang,
    /// The paravirtual GPU driver deadlocked, so the last process has no verdict.
    Deadlocked,
    /// A process did not exit after it was killed, so no other may start.
    Unreaped,
}

/// What running a binary cost and whether anything in it failed.
pub struct BinaryRun {
    pub processes: u32,
    pub failed: bool,
    pub outcome: BinaryOutcome,
}

/// Where the results and the notes about a binary's processes go.
pub trait Report {
    /// One test's verdict.
    fn result(&mut self, result: TestResult);
    /// Something about a process worth a line in the run's output.
    ///
    /// How a process ended when that was not clean, and what the runner did
    /// about it.
    fn note(&mut self, note: &str);
}

/// Where the layer's own log of a dead process is kept and what it says about the end.
pub fn kept_layer_log(kept: Result<LayerLog, String>) -> String {
    match kept {
        Ok(LayerLog {
            path,
            tail,
            not_kept: None,
        }) => format!("the layer's own log is kept as {}:\n{tail}", path.display()),
        Ok(LayerLog {
            path,
            tail,
            not_kept: Some(why),
        }) => format!(
            "the layer's own log is still {}, which its retention will remove ({why}):\n{tail}",
            path.display()
        ),
        Err(why) => format!("the layer wrote no log of it ({why})"),
    }
}

/// Where a dead process's whole stderr went, or why it could not be kept.
pub fn kept_stderr(kept: Result<PathBuf, String>) -> String {
    match kept {
        Ok(path) => format!("its full stderr is in {}", path.display()),
        Err(why) => format!("its full stderr could not be kept ({why})"),
    }
}

/// One process's worth of results and the state the attribution needs.
struct Round {
    finished: Vec<(String, Outcome)>,
    started: Option<String>,
    summary: Option<Summary>,
}

/// Run `selection` (`None` = the whole binary) on `threads`, handing every result to `report`.
///
/// With `fail_fast`, the first failure ends the binary's run and the tests
/// that were left are reported [`Verdict::NotRun`].
///
/// # Errors
///
/// Returns a message when a process cannot be spawned.
pub fn run_binary(
    launcher: &mut dyn Launcher,
    selection: Option<Vec<String>>,
    threads: u32,
    fail_fast: bool,
    report: &mut dyn Report,
) -> Result<BinaryRun, String> {
    let jobs = threads;
    let mut remaining = selection;
    let mut threads = threads;
    let mut deferred: VecDeque<(Vec<String>, u32)> = VecDeque::new();
    let mut done: BTreeSet<String> = BTreeSet::new();
    let mut run = BinaryRun {
        processes: 0,
        failed: false,
        outcome: BinaryOutcome::Complete,
    };
    // The inner loop finishes one batch's recovery rounds. Deferred batches
    // retain their thread width, including serial attribution; tests excluded
    // from a narrowed round keep the caller's width.
    'binary: loop {
        loop {
            if remaining.as_ref().is_some_and(Vec::is_empty) {
                break;
            }
            if let Some(names) = &mut remaining {
                let count = launcher.batch_len(names, threads)?;
                if count == 0 || count > names.len() {
                    return Err("the launcher returned an invalid test batch size".to_owned());
                }
                if count < names.len() {
                    deferred.push_front((names.split_off(count), threads));
                }
            }
            run.processes += 1;
            let mut round = Round {
                finished: Vec::new(),
                started: None,
                summary: None,
            };
            let end = launcher.run(remaining.as_deref(), threads, &mut |event| match event {
                Event::Started(name) => round.started = Some(name),
                Event::Finished { name, outcome } => {
                    round.started = None;
                    round.finished.push((name, outcome));
                }
                Event::Summary(summary) => round.summary = Some(summary),
            })?;
            let unreaped = matches!(end.kind, ExitKind::Unreaped(_));
            // A deadlocked process often cannot be reaped, and its results
            // count no more for that.
            let hang = end.gpu_hang.as_ref();
            if let Some(hang) = hang.filter(|hang| !unreaped || **hang == GpuHang::Deadlocked) {
                let kept = kept_stderr(launcher.keep_stderr(end.pid, &end.stderr));
                report.note(&format!(
                    "{}; the leg stopped at this process, which has no verdict\n{}{kept}; its \
                     last lines:\n{}\n{}",
                    hang.describe(),
                    uncounted_failures(&round.finished, &end.stderr),
                    stderr_tail(&end.stderr),
                    kept_layer_log(launcher.keep_layer_log(end.pid))
                ));
                run.outcome = match hang {
                    GpuHang::Reported => BinaryOutcome::GpuHang,
                    GpuHang::Deadlocked => BinaryOutcome::Deadlocked,
                };
                return Ok(run);
            }
            let ran_something = !round.finished.is_empty();
            let reported = u32::try_from(round.finished.len()).unwrap_or(u32::MAX);
            let before = done.len();
            // An unreaped process has no exit code to judge a declared exit by.
            let declared = declared_exit(&end.stdout).filter(|_| !unreaped);
            let ends_itself = declared.is_some();
            if let Some((name, code)) = declared {
                let verdict = if end.kind == ExitKind::Code(code) {
                    Verdict::Passed
                } else {
                    run.failed = true;
                    Verdict::Failed(format!(
                        "the test ends this process with exit code {code}; it ended with {}",
                        end.kind.describe()
                    ))
                };
                done.insert(name.clone());
                report.result(TestResult { name, verdict });
            }
            for (name, outcome) in round.finished {
                let verdict = match outcome {
                    Outcome::Ok => Verdict::Passed,
                    Outcome::Ignored => Verdict::Ignored,
                    Outcome::Failed => {
                        run.failed = true;
                        Verdict::Failed(
                            libtest::failure_report(&end.stdout, &name)
                                .unwrap_or_else(|| "libtest reported FAILED".to_owned()),
                        )
                    }
                };
                done.insert(name.clone());
                report.result(TestResult { name, verdict });
            }

            if unreaped {
                run.failed = true;
                let running =
                    running_tests(&end, remaining.as_deref(), round.started.as_deref(), &done);
                let kept = note_end(launcher, &end, None, &running, report);
                fail_tests(&end, running, &kept, report);
                run.outcome = if end.gpu_hang.is_some() {
                    BinaryOutcome::GpuHang
                } else {
                    BinaryOutcome::Unreaped
                };
                return Ok(run);
            }

            let clean = ends_itself || (end.kind == ExitKind::Code(0) && round.summary.is_some());
            let counted = round.summary.as_ref().map_or(0, Summary::counted);
            // libtest's own tally, when it got that far, says whether anything
            // was still in flight without a `--list`.
            let tallied = round.summary.is_some() && counted == reported;
            // A test that ends its own process is its whole account; libtest
            // never reaches its summary line, so there is nothing to check.
            let accounted = ends_itself || tallied;
            let complete = remaining
                .as_ref()
                .is_none_or(|names| names.iter().all(|name| done.contains(name)));
            if clean && accounted && complete {
                break;
            }
            if clean {
                // A clean end that does not add up: libtest printed results
                // the runner never read, or ran to completion without a test
                // it was given. Either way the names with no outcome are what
                // the run still owes, and only naming them costs a `--list`.
                let narrowed = remaining.is_some();
                let asked = match remaining.take() {
                    Some(names) => names,
                    None => match listed_or_stop(
                        launcher,
                        &mut run,
                        &end,
                        round.started.as_deref(),
                        &done,
                        report,
                    ) {
                        Some((names, _)) => names,
                        None => return Ok(run),
                    },
                };
                let owed: Vec<String> = asked
                    .into_iter()
                    .filter(|name| !done.contains(name))
                    .collect();
                if owed.is_empty() {
                    break;
                }
                if accounted {
                    // libtest ran to the end without these: they are not tests it knows.
                    run.failed = true;
                    for name in owed {
                        done.insert(name.clone());
                        report.result(TestResult {
                            name,
                            verdict: Verdict::Failed(
                                "the binary ran to completion without running this test".to_owned(),
                            ),
                        });
                    }
                    break;
                }
                report.note(&format!(
                    "libtest counted {counted} results and the runner read {reported}; \
                     no outcome for: {}",
                    owed.join(", ")
                ));
                if narrowed && done.len() == before {
                    // This round was already the one that ran nothing but
                    // these, and it reported none of them: another would end
                    // the same way.
                    run.failed = true;
                    for name in owed {
                        done.insert(name.clone());
                        report.result(TestResult {
                            name,
                            verdict: Verdict::Failed(
                                "libtest counted a result for this test that never reached the runner"
                                    .to_owned(),
                            ),
                        });
                    }
                    break;
                }
                report.note(&format!(
                    "running the {} tests with no outcome in a fresh process",
                    owed.len()
                ));
                remaining = Some(owed);
                continue;
            }
            let reason = end.kind.describe();
            if tallied && complete {
                let kept = match launcher.keep_process(&end) {
                    Ok(path) => format!(
                        "its captured output and exit status are in {}",
                        path.display()
                    ),
                    Err(why) => {
                        format!("its captured output and exit status could not be kept ({why})")
                    }
                };
                report.note(&format!(
                    "the process ended with {reason} after reporting every test; nothing to run again; {kept}"
                ));
                break;
            }

            // The process ended with tests unaccounted for: which were in flight?
            // Where the process's stderr went, once its end has been noted.
            let mut noted = None;
            let listed = match remaining.take() {
                Some(names) => names,
                None => match listed_or_stop(
                    launcher,
                    &mut run,
                    &end,
                    round.started.as_deref(),
                    &done,
                    report,
                ) {
                    Some((names, kept)) => {
                        noted = Some(kept);
                        names
                    }
                    None => return Ok(run),
                },
            };
            let mut in_flight: Vec<String> = listed
                .into_iter()
                .filter(|name| !done.contains(name))
                .collect();
            if in_flight.is_empty() {
                break;
            }
            // The tests that had named themselves and never reported a result:
            // exactly what was running on the threads when the process ended.
            let mut running: Vec<String> = announced(&end.stderr)
                .into_iter()
                .filter(|name| in_flight.contains(name))
                .collect();
            let kept = if let Some(kept) = noted {
                report.note(&format!("{} of its tests unaccounted for", in_flight.len()));
                kept
            } else {
                note_end(launcher, &end, Some(in_flight.len()), &running, report)
            };
            let named = libtest::panicked_tests(&end.stderr)
                .into_iter()
                .find(|name| in_flight.contains(name));
            if named.is_none() && threads == 1 && !ran_something && round.started.is_none() {
                // One thread, nothing ran, nothing names a test: the binary itself
                // is broken, and running it again would only say so again.
                run.failed = true;
                let detail = format!(
                    "the process ended ({reason}) before running any test; {kept}\n{}",
                    stderr_tail(&end.stderr)
                );
                for name in in_flight.into_iter().chain(
                    mem::take(&mut deferred)
                        .into_iter()
                        .flat_map(|(names, _)| names),
                ) {
                    done.insert(name.clone());
                    report.result(TestResult {
                        name,
                        verdict: Verdict::Failed(detail.clone()),
                    });
                }
                break;
            }
            let victim = named.clone().or_else(|| {
                (threads == 1 || in_flight.len() == 1).then(|| {
                    round
                        .started
                        .filter(|name| in_flight.contains(name))
                        .unwrap_or_else(|| in_flight[0].clone())
                })
            });
            if let Some(name) = victim {
                let detail = named
                    .as_ref()
                    .and_then(|_| libtest::panic_report(&end.stderr, &name))
                    .unwrap_or_else(|| {
                        format!(
                            "the process ended ({reason}) while this test ran; {kept}\n{}",
                            stderr_tail(&end.stderr)
                        )
                    });
                in_flight.retain(|other| *other != name);
                done.insert(name.clone());
                run.failed = true;
                report.result(TestResult {
                    name,
                    verdict: Verdict::Failed(detail),
                });
            } else {
                // Several tests were in flight and nothing names one: run them one
                // at a time, where the start line does. The tests that named
                // themselves are that set, so only they run that way; the rest
                // are nothing to do with this end and wait for a process of
                // their own at the caller's width.
                threads = 1;
                if !running.is_empty() {
                    deferred.push_front((
                        in_flight
                            .iter()
                            .filter(|name| !running.contains(name))
                            .cloned()
                            .collect(),
                        jobs,
                    ));
                    in_flight = mem::take(&mut running);
                }
                report
                    .note("nothing names the test it ended in; running those again one at a time");
            }
            if fail_fast && run.failed {
                for name in in_flight.into_iter().chain(
                    mem::take(&mut deferred)
                        .into_iter()
                        .flat_map(|(names, _)| names),
                ) {
                    report.result(TestResult {
                        name,
                        verdict: Verdict::NotRun,
                    });
                }
                break;
            }
            if !in_flight.is_empty() {
                report.note(&format!(
                    "running the {} tests left in a fresh process",
                    in_flight.len()
                ));
            }
            remaining = Some(in_flight);
        }
        if fail_fast && run.failed {
            for name in mem::take(&mut deferred)
                .into_iter()
                .flat_map(|(names, _)| names)
            {
                report.result(TestResult {
                    name,
                    verdict: Verdict::NotRun,
                });
            }
        }
        let Some((names, width)) = deferred.pop_front() else {
            break 'binary;
        };
        report.note(&format!(
            "running the {} tests set aside for another process",
            names.len()
        ));
        remaining = Some(names);
        threads = width;
    }
    Ok(run)
}

/// The binary's list with where the stderr of `end` went, or `None` when there is no list.
///
/// `None` leaves `run` failed. The list is asked for after the process `end`,
/// whose account is noted first: a `--list` can hang for the whole watchdog
/// timeout and a job cancelled meanwhile must already hold it. Without a list
/// nothing runs again, so the tests running in `end` fail, and a binary with
/// none to name fails as a whole.
fn listed_or_stop(
    launcher: &mut dyn Launcher,
    run: &mut BinaryRun,
    end: &ProcessEnd,
    started: Option<&str>,
    done: &BTreeSet<String>,
    report: &mut dyn Report,
) -> Option<(Vec<String>, String)> {
    let running = running_tests(end, None, started, done);
    let kept = note_end(launcher, end, None, &running, report);
    let error = match launcher.list() {
        Ok(names) => return Some((names, kept)),
        Err(error) => error,
    };
    run.failed = true;
    if matches!(error, ListError::Unreaped(_)) {
        run.outcome = BinaryOutcome::Unreaped;
    }
    let none_running = running.is_empty();
    fail_tests(end, running, &kept, report);
    let message = error.message();
    report.note(&format!("the binary's tests left are not run: {message}"));
    if none_running {
        report.result(TestResult {
            name: "(tests left unrun)".to_owned(),
            verdict: Verdict::Failed(message),
        });
    }
    None
}

/// The tests running in the process `end` when it ended.
///
/// Those are the tests without a result in `done` that had named themselves,
/// that libtest had `started`, or that a panic report names. A panicking
/// thread is a test's when its name is in `selection` (`None` = the whole
/// binary, where a libtest path has a `::`).
fn running_tests(
    end: &ProcessEnd,
    selection: Option<&[String]>,
    started: Option<&str>,
    done: &BTreeSet<String>,
) -> Vec<String> {
    let mut running = announced(&end.stderr);
    let panicked = libtest::panicked_tests(&end.stderr)
        .into_iter()
        .filter(|name| selection.map_or_else(|| name.contains("::"), |names| names.contains(name)));
    for name in started.map(str::to_owned).into_iter().chain(panicked) {
        if !running.contains(&name) {
            running.push(name);
        }
    }
    running.retain(|name| !done.contains(name));
    running
}

/// The line that names the tests that failed in a process whose results do not count.
///
/// Empty when none did. A failed assertion ends the process before libtest
/// reports the test, so the panic reports on `stderr` name some of them.
fn uncounted_failures(finished: &[(String, Outcome)], stderr: &str) -> String {
    let reported = finished
        .iter()
        .filter(|(_, outcome)| *outcome == Outcome::Failed)
        .map(|(name, _)| name.clone());
    let panicked = libtest::panicked_tests(stderr)
        .into_iter()
        .filter(|name| name.contains("::") && finished.iter().all(|(other, _)| other != name));
    let names: Vec<String> = reported.chain(panicked).collect();
    if names.is_empty() {
        String::new()
    } else {
        format!("failed in it and not counted: {}\n", names.join(", "))
    }
}

/// Note how the process `end` ended and keep its stderr and layer log.
///
/// Returns what says where its stderr went.
fn note_end(
    launcher: &dyn Launcher,
    end: &ProcessEnd,
    unaccounted: Option<usize>,
    running: &[String],
    report: &mut dyn Report,
) -> String {
    let hang = end
        .gpu_hang
        .as_ref()
        .map_or_else(String::new, |hang| format!("{}; ", hang.describe()));
    let unaccounted = unaccounted.map_or_else(String::new, |count| {
        format!("; {count} of its tests unaccounted for")
    });
    let kept = kept_stderr(launcher.keep_stderr(end.pid, &end.stderr));
    report.note(&format!(
        "{hang}the process ended with {}{unaccounted}\n{}{kept}; its last lines:\n{}\n{}",
        end.kind.describe(),
        in_flight_line(running),
        stderr_tail(&end.stderr),
        kept_layer_log(launcher.keep_layer_log(end.pid))
    ));
    kept
}

/// Report each of `running`, the tests the process `end` took with it, as failed.
fn fail_tests(end: &ProcessEnd, running: Vec<String>, kept: &str, report: &mut dyn Report) {
    let reason = end.kind.describe();
    for name in running {
        let detail = libtest::panic_report(&end.stderr, &name)
            .unwrap_or_else(|| format!("the process ended ({reason}) while this test ran; {kept}"));
        report.result(TestResult {
            name,
            verdict: Verdict::Failed(detail),
        });
    }
}

/// The tests that named themselves on `stderr`, each once, in the order they first did.
///
/// A test names itself on every thread it creates a device from, and its
/// worker threads carry its name, so one test can announce several times.
fn announced(stderr: &str) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for line in stderr.lines() {
        let Some((_, name)) = line.split_once(RUNNING) else {
            continue;
        };
        let name = name.trim();
        if !names.iter().any(|seen| seen == name) {
            names.push(name.to_owned());
        }
    }
    names
}

/// The report line naming what was in flight, or nothing when no test named itself.
fn in_flight_line(running: &[String]) -> String {
    if running.is_empty() {
        return String::new();
    }
    format!("in flight when it ended: {}\n", running.join(", "))
}

/// The test that ended its own process and the exit code it declared.
///
/// A process that ends inside a test reports nothing about it: libtest never
/// prints its result, and the code the process ended with is all that is
/// left to judge it by. So the test names itself in the marker, because
/// nothing else does once the process is gone.
fn declared_exit(stdout: &str) -> Option<(String, i32)> {
    stdout.lines().find_map(|line| {
        let (name, code) = line
            .split_once(ENDS_PROCESS)?
            .1
            .split_once(ENDS_PROCESS_CODE)?;
        Some((name.to_owned(), code.trim().parse().ok()?))
    })
}

#[cfg(test)]
mod tests;
