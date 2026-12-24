//! Unit tests for the attribution loop, over a scripted launcher.
//!
//! Each script is what one process would print and how it would end; the
//! tests pin how many processes a binary costs and which test each ending
//! is charged to: a clean run costs one, a panic names its test and the
//! rest run again, a crash under several threads runs the in-flight set on
//! one thread to find its test, a hang is the test whose start line has no
//! outcome, a binary that dies before any test fails whole, fail-fast stops
//! after the first failure with the rest reported unrun, and a test that
//! declares the code it ends its process with passes only on that code,
//! and a dead process keeps its whole stderr in a file the note names.
//!
//! Two more pin what a death nothing on stderr accounts for still says: the
//! note names the tests that had named themselves and not finished, and
//! only those run again one at a time, and the layer's own log of the
//! process is quoted with them and kept under a name the layer's retention
//! does not match.
//!
//! The last three pin the cross-check a clean end gets: a torn result line
//! costs nothing because the parser reads it, a tally short of libtest's
//! own count names the tests with no outcome and runs them again, and a
//! second round that loses the same result fails it rather than looping.
//!
//! A test with worker threads names itself once per thread, so two more pin
//! that the announcements of one test read as one name, and that a panic
//! on a worker carrying the test's name and its thread id is charged to
//! that test with no serial round.

use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::atomic::{AtomicU32, Ordering},
    time::Duration,
};

use super::{
    BinaryOutcome, GpuHang, Launcher, ListError, ProcessEnd, Report, TestResult, Verdict,
    announced, run_binary,
};
use crate::{
    CutShort,
    binary::{LayerLog, keep_layer_log, keep_process, keep_stderr},
    libtest::Parser,
    run::{Cause, ExitKind},
    stall::is_deadlock,
};

/// The pid every scripted process ends under, so a test knows the file's name.
const PID: u32 = 4242;

/// The process that holds the locks in [`DEADLOCK`].
const STACKS_PID: &str = "8684";

/// The deadlock of Apple's paravirtual GPU driver in the stacks of a silent process.
const DEADLOCK: &str = include_str!("../../tests/fixtures/paravirtual-deadlock.txt");

/// The stacks of a process that waits in the layer, on a machine whose driver is idle.
const OWN_STALL: &str = "\
Process:          e2e [8684]

  Thread 0x663d    11 samples (1-11)
  11  mtld3d_unix::submit::wait_for_slot + 48 (e2e + 4364) [0x102ef110c]
    11  __psynch_cvwait + 8 (libsystem_kernel.dylib + 3104) [0x18fce0c20]

Process:          kernel_task [0]

  Thread 0x173    Thread name \"IOGPU Completion\"    11 samples (1-11)
 *11  IOWorkLoop::threadMain() + 0 (kernel.release.vmapple + 8790456) [0xfffffe000a70e1b8]
";

/// The stem the layer names a scripted process's log after: the binary's name and a hash.
const STEM: &str = "scripted-0a1b2c3d";

/// One scripted process: its stdout, stderr, the layer's log of it, and how it ends.
struct Script {
    stdout: &'static str,
    stderr: String,
    /// What the layer wrote into its own log file; `None` = it wrote none.
    layer: Option<&'static str>,
    kind: ExitKind,
}

struct Scripted {
    batch_size: usize,
    serial_batch_size: usize,
    tests: Vec<&'static str>,
    scripts: VecDeque<Script>,
    /// `(names, threads)` of every process launched.
    launched: Vec<(Option<Vec<String>>, u32)>,
    /// A directory of this launcher's own, so tests running at once do not share one.
    log_dir: PathBuf,
    /// The layer log of the process that ended last, as the script gave it.
    layer: Option<&'static str>,
    /// Whether the `--list` process is one that does not exit.
    list_unreaped: bool,
    /// What `spindump` printed of a process while it was silent.
    stacks: &'static str,
    /// The first process `stacks` are of, counted from 1.
    deadlocks_from: usize,
}

impl Scripted {
    fn new(tests: &[&'static str], scripts: Vec<Script>) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let log_dir = std::env::temp_dir().join(format!(
            "mtld3d-e2e-attr-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        Self {
            batch_size: usize::MAX,
            serial_batch_size: usize::MAX,
            tests: tests.to_vec(),
            scripts: scripts.into(),
            launched: Vec::new(),
            log_dir,
            layer: None,
            list_unreaped: false,
            stacks: "",
            deadlocks_from: 1,
        }
    }
}

impl Launcher for Scripted {
    fn batch_len(&self, names: &[String], threads: u32) -> Result<usize, String> {
        let limit = if threads == 1 {
            self.batch_size.min(self.serial_batch_size)
        } else {
            self.batch_size
        };
        Ok(names.len().min(limit))
    }

    fn run(
        &mut self,
        names: Option<&[String]>,
        threads: u32,
        on_event: &mut dyn FnMut(crate::libtest::Event),
    ) -> Result<ProcessEnd, String> {
        assert!(
            names.is_none_or(|names| names.len() <= self.batch_size),
            "selection exceeds launch limit"
        );
        self.launched.push((names.map(<[String]>::to_vec), threads));
        let script = self.scripts.pop_front().expect("a script per process");
        self.layer = script.layer;
        let mut parser = Parser::default();
        for line in script.stdout.lines() {
            for event in parser.line(line) {
                on_event(event);
            }
        }
        let reported = crate::run::is_gpu_hang_report(&script.stderr)
            || script.layer.is_some_and(crate::run::is_gpu_hang_report);
        let deadlocked = self.launched.len() >= self.deadlocks_from
            && is_deadlock(self.stacks, &[STACKS_PID.to_owned()]);
        Ok(ProcessEnd {
            pid: PID,
            kind: script.kind,
            stdout: script.stdout.to_owned(),
            gpu_hang: GpuHang::of(script.kind, reported, deadlocked),
            stderr: script.stderr,
        })
    }

    fn list(&mut self) -> Result<Vec<String>, ListError> {
        if self.list_unreaped {
            return Err(ListError::Unreaped("--list did not exit".to_owned()));
        }
        Ok(self.tests.iter().map(|t| (*t).to_owned()).collect())
    }

    fn keep_stderr(&self, pid: u32, stderr: &str) -> Result<PathBuf, String> {
        keep_stderr(&self.log_dir, "scripted", pid, stderr)
    }

    fn keep_process(&self, end: &ProcessEnd) -> Result<PathBuf, String> {
        keep_process(&self.log_dir, "scripted", end)
    }

    fn keep_layer_log(&self, pid: u32) -> Result<LayerLog, String> {
        // The layer's file exists only when the script says it logged; the
        // real move then runs on it, so the note names the file it made.
        if let Some(log) = self.layer {
            std::fs::write(self.log_dir.join(format!("{STEM}-{pid}.log")), log).expect("layer log");
        }
        keep_layer_log(&self.log_dir, STEM, "scripted", pid)
    }
}

/// Collects results and notes.
#[derive(Default)]
struct Log {
    results: Vec<TestResult>,
    notes: Vec<String>,
}

impl Report for Log {
    fn result(&mut self, result: TestResult) {
        self.results.push(result);
    }

    fn note(&mut self, note: &str) {
        self.notes.push(note.to_owned());
    }
}

fn collect(launcher: &mut Scripted, threads: u32, fail_fast: bool) -> (Vec<TestResult>, u32) {
    let mut log = Log::default();
    let run = run_binary(launcher, None, threads, fail_fast, &mut log).unwrap();
    (log.results, run.processes)
}

fn verdicts(results: &[TestResult]) -> Vec<(&str, &str)> {
    results
        .iter()
        .map(|r| {
            let verdict = match r.verdict {
                Verdict::Passed => "pass",
                Verdict::Failed(_) => "fail",
                Verdict::Ignored => "ignored",
                Verdict::NotRun => "not run",
            };
            (r.name.as_str(), verdict)
        })
        .collect()
}

#[test]
fn a_clean_run_costs_one_process_and_never_lists() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two", "b::three"],
        vec![Script {
            stdout: "running 3 tests\ntest a::one ... ok\ntest a::two ... ignored\ntest b::three ... ok\n\ntest result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
            stderr: String::new(),
            layer: None,
            kind: ExitKind::Code(0),
        }],
    );
    let (results, processes) = collect(&mut launcher, 4, true);
    assert_eq!(processes, 1);
    assert_eq!(
        verdicts(&results),
        [
            ("a::one", "pass"),
            ("a::two", "ignored"),
            ("b::three", "pass")
        ]
    );
    assert_eq!(launcher.launched, [(None, 4)]);
}

#[test]
fn a_panic_names_its_test_and_the_rest_run_again() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two", "b::three"],
        vec![
            Script {
                stdout: "running 3 tests\ntest a::one ... ok\n",
                stderr: "thread 'a::two' panicked at x.rs:1:1:\nassertion failed: it\n".to_owned(),
                layer: None,
                kind: ExitKind::Code(101),
            },
            Script {
                stdout: "running 1 test\ntest b::three ... ok\n\ntest result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
        ],
    );
    let (results, processes) = collect(&mut launcher, 4, false);
    assert_eq!(processes, 2);
    assert_eq!(
        verdicts(&results),
        [("a::one", "pass"), ("a::two", "fail"), ("b::three", "pass")]
    );
    assert!(
        matches!(&results[1].verdict, Verdict::Failed(r) if r.contains("assertion failed: it"))
    );
    assert_eq!(
        launcher.launched[1],
        (Some(vec!["b::three".to_owned()]), 4),
        "only what was left runs again, still at full width"
    );
}

#[test]
fn an_unnamed_crash_under_threads_is_attributed_on_one_thread() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two", "b::three"],
        vec![
            Script {
                stdout: "running 3 tests\ntest a::one ... ok\n",
                stderr: "wine: Unhandled page fault\n".to_owned(),
                layer: None,
                kind: ExitKind::Code(5),
            },
            Script {
                stdout: "running 2 tests\ntest a::two ... ok\ntest b::three ... ",
                stderr: "wine: Unhandled page fault\n".to_owned(),
                layer: None,
                kind: ExitKind::Code(5),
            },
        ],
    );
    let (results, processes) = collect(&mut launcher, 4, false);
    assert_eq!(processes, 2);
    assert_eq!(
        verdicts(&results),
        [("a::one", "pass"), ("a::two", "pass"), ("b::three", "fail")]
    );
    assert_eq!(
        launcher.launched[1],
        (Some(vec!["a::two".to_owned(), "b::three".to_owned()]), 1)
    );
    assert!(matches!(&results[2].verdict, Verdict::Failed(r) if r.contains("exit code 5")));
}

#[test]
fn a_hang_is_the_test_whose_start_line_has_no_outcome() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two"],
        vec![
            Script {
                stdout: "running 2 tests\ntest a::one ... ",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::TimedOut(Duration::from_secs(5)),
            },
            Script {
                stdout: "running 1 test\ntest a::two ... ok\n\ntest result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
        ],
    );
    let (results, processes) = collect(&mut launcher, 1, false);
    assert_eq!(processes, 2);
    assert_eq!(verdicts(&results), [("a::one", "fail"), ("a::two", "pass")]);
    assert!(matches!(&results[0].verdict, Verdict::Failed(r) if r.contains("no output for 5 s")));
}

#[test]
fn a_binary_that_dies_before_any_test_fails_whole_without_a_retry_loop() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two"],
        vec![
            Script {
                stdout: "",
                stderr: "wine: could not load d3d9.dll\n".to_owned(),
                layer: None,
                kind: ExitKind::Code(1),
            },
            Script {
                stdout: "",
                stderr: "wine: could not load d3d9.dll\n".to_owned(),
                layer: None,
                kind: ExitKind::Code(1),
            },
        ],
    );
    let (results, processes) = collect(&mut launcher, 4, false);
    assert_eq!(processes, 2, "once at width, once on one thread to be sure");
    assert_eq!(verdicts(&results), [("a::one", "fail"), ("a::two", "fail")]);
    assert!(
        matches!(&results[0].verdict, Verdict::Failed(r) if r.contains("before running any test"))
    );
}

#[test]
fn fail_fast_stops_after_the_first_failure_and_reports_the_rest_unrun() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two", "b::three"],
        vec![Script {
            stdout: "running 3 tests\ntest a::one ... ",
            stderr: "thread 'a::one' panicked at x.rs:1:1:\nno\n".to_owned(),
            layer: None,
            kind: ExitKind::Code(101),
        }],
    );
    let (results, processes) = collect(&mut launcher, 1, true);
    assert_eq!(processes, 1);
    assert_eq!(
        verdicts(&results),
        [
            ("a::one", "fail"),
            ("a::two", "not run"),
            ("b::three", "not run")
        ]
    );
}

#[test]
fn a_failure_libtest_survived_is_read_from_its_report() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two"],
        vec![Script {
            stdout: "running 2 tests\ntest a::one ... FAILED\ntest a::two ... ok\n\nfailures:\n\n---- a::one stdout ----\nleft != right\n\n\nfailures:\n    a::one\n\ntest result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
            stderr: String::new(),
            layer: None,
            kind: ExitKind::Code(101),
        }],
    );
    let (results, processes) = collect(&mut launcher, 1, false);
    assert_eq!(
        processes, 1,
        "everything was accounted for, nothing runs again"
    );
    assert_eq!(verdicts(&results), [("a::one", "fail"), ("a::two", "pass")]);
    assert!(matches!(&results[0].verdict, Verdict::Failed(r) if r == "left != right"));
}

#[test]
fn a_selected_name_the_binary_does_not_know_is_a_failure() {
    let mut launcher = Scripted::new(
        &["a::one"],
        vec![Script {
            stdout: "running 1 test\ntest a::one ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 0.1s\n",
            stderr: String::new(),
            layer: None,
            kind: ExitKind::Code(0),
        }],
    );
    let selection = Some(vec!["a::one".to_owned(), "a::gone".to_owned()]);
    let mut log = Log::default();
    let run = run_binary(&mut launcher, selection, 1, false, &mut log).unwrap();
    assert_eq!(run.processes, 1);
    assert_eq!(
        verdicts(&log.results),
        [("a::one", "pass"), ("a::gone", "fail")]
    );
}

#[test]
fn an_unclean_exit_after_a_full_tally_costs_no_list_and_no_process() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two"],
        vec![Script {
            stdout: "running 2 tests\ntest a::one ... ok\ntest a::two ... ok\n\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
            stderr: String::new(),
            layer: None,
            kind: ExitKind::Code(3),
        }],
    );
    let mut log = Log::default();
    let run = run_binary(&mut launcher, None, 4, true, &mut log).unwrap();
    assert_eq!(run.processes, 1);
    assert!(!run.failed);
    assert_eq!(
        verdicts(&log.results),
        [("a::one", "pass"), ("a::two", "pass")]
    );
    assert_eq!(log.notes.len(), 1);
    assert!(log.notes[0].contains("exit code 3"), "{:?}", log.notes);
}

#[test]
fn a_declared_exit_code_the_process_ends_with_passes_its_test() {
    let mut launcher = Scripted::new(
        &["a::ends"],
        vec![Script {
            stdout: "running 1 test\ntest a::ends ... \n[e2e] test a::ends ends this process with exit code 42\n",
            stderr: String::new(),
            layer: None,
            kind: ExitKind::Code(42),
        }],
    );
    let mut log = Log::default();
    let run = run_binary(&mut launcher, None, 1, true, &mut log).unwrap();
    assert_eq!(run.processes, 1);
    assert!(!run.failed);
    assert_eq!(verdicts(&log.results), [("a::ends", "pass")]);
    assert!(log.notes.is_empty(), "{:?}", log.notes);
}

#[test]
fn a_declared_exit_code_the_process_misses_fails_its_test() {
    let mut launcher = Scripted::new(
        &["a::ends"],
        vec![Script {
            stdout: "running 1 test\ntest a::ends ... [e2e] test a::ends ends this process with exit code 42\n",
            stderr: String::new(),
            layer: None,
            kind: ExitKind::Code(0),
        }],
    );
    let mut log = Log::default();
    let run = run_binary(&mut launcher, None, 1, true, &mut log).unwrap();
    assert_eq!(run.processes, 1);
    assert!(run.failed);
    assert_eq!(verdicts(&log.results), [("a::ends", "fail")]);
}

#[test]
fn a_dead_process_keeps_its_whole_stderr_and_the_note_names_the_file() {
    let chatter: String = (0..40)
        .map(|i| format!("fixme:dbghelp:elf_search_auxv can't find symbol {i}\n"))
        .collect::<Vec<_>>()
        .concat();
    let stderr = format!("IOSurfaceClientCreate failed\n{chatter}wine = 929;\n");
    let mut launcher = Scripted::new(
        &["a::one", "a::two"],
        vec![Script {
            stdout: "running 2 tests\ntest a::one ... ok\n",
            stderr: stderr.clone(),
            layer: None,
            kind: ExitKind::Signal(11),
        }],
    );
    let mut log = Log::default();
    let run = run_binary(&mut launcher, None, 1, true, &mut log).unwrap();
    assert_eq!(run.processes, 1);
    let path = launcher.log_dir.join(format!("scripted-{PID}.stderr"));
    let note = log.notes.first().expect("a note about the dead process");
    assert!(note.contains(&path.display().to_string()), "{note}");
    assert!(note.contains("IOSurfaceClientCreate failed"), "{note}");
    assert!(note.contains("wine = 929;"), "{note}");
    assert!(!note.contains("fixme:dbghelp"), "{note}");
    assert_eq!(
        std::fs::read_to_string(&path).expect("the kept stderr"),
        stderr
    );
}

#[test]
fn the_note_names_what_was_in_flight_and_only_those_run_one_at_a_time() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two", "a::three", "a::four"],
        vec![
            Script {
                stdout: "running 4 tests\ntest a::one ... ok\n",
                stderr: "[e2e] running a::one\n[e2e] running a::two\n[e2e] running a::three\n"
                    .to_owned(),
                layer: None,
                kind: ExitKind::Code(1),
            },
            Script {
                stdout: "running 2 tests\ntest a::two ... ok\ntest a::three ... ok\n\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
            Script {
                stdout: "running 1 test\ntest a::four ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
        ],
    );
    let mut log = Log::default();
    let run = run_binary(&mut launcher, None, 4, false, &mut log).unwrap();
    assert_eq!(run.processes, 3);
    assert!(!run.failed);
    assert!(
        log.notes[0].contains("in flight when it ended: a::two, a::three"),
        "{:?}",
        log.notes
    );
    assert_eq!(
        launcher.launched[1],
        (Some(vec!["a::two".to_owned(), "a::three".to_owned()]), 1),
        "only the tests that were running go one at a time"
    );
    assert_eq!(
        launcher.launched[2],
        (Some(vec!["a::four".to_owned()]), 4),
        "the tests the narrowed round set aside run at the caller's width"
    );
}

/// A test that announces on several threads is one name, where it was first seen.
#[test]
fn a_duplicated_announcement_yields_one_name() {
    let stderr = "[e2e] running a::one\n\
        0024:fixme:d3d9:something [e2e] running a::two\n\
        [e2e] running a::one\n\
        [e2e] running a::two\n\
        [e2e] running a::three\n\
        [e2e] running a::one\n";
    assert_eq!(announced(stderr), ["a::one", "a::two", "a::three"]);
    assert_eq!(announced(""), Vec::<String>::new());
}

/// A worker named after its test fails as that test, whatever else the test announced.
///
/// The thread id the hook puts between the name and the verb is the id of
/// the worker, not of libtest's own thread for the test, and the test has
/// announced once per thread; neither changes which test is charged.
#[test]
fn a_named_workers_panic_is_charged_to_its_test_without_a_serial_round() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two", "b::three"],
        vec![
            Script {
                stdout: "running 3 tests\ntest a::one ... ok\n",
                stderr: "[e2e] running a::two\n[e2e] running b::three\n\
                    [e2e] running a::two\n[e2e] running a::two\n\
                    thread 'a::two' (12) panicked at tests/e2e/device.rs:1830:21:\n\
                    attribution probe\n"
                    .to_owned(),
                layer: None,
                kind: ExitKind::Code(101),
            },
            Script {
                stdout: "running 1 test\ntest b::three ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
        ],
    );
    let mut log = Log::default();
    let run = run_binary(&mut launcher, None, 4, false, &mut log).unwrap();
    assert_eq!(
        run.processes, 2,
        "the panic names its test: no serial round"
    );
    assert!(run.failed);
    assert_eq!(
        verdicts(&log.results),
        [("a::one", "pass"), ("a::two", "fail"), ("b::three", "pass")]
    );
    assert!(
        matches!(&log.results[1].verdict, Verdict::Failed(r) if r.contains("attribution probe")),
        "{:?}",
        log.results[1].verdict
    );
    assert!(
        log.notes[0].contains("in flight when it ended: a::two, b::three\n"),
        "each name once: {:?}",
        log.notes
    );
    assert!(
        log.notes
            .iter()
            .all(|note| !note.contains("nothing names the test")),
        "{:?}",
        log.notes
    );
    assert_eq!(
        launcher.launched[1],
        (Some(vec!["b::three".to_owned()]), 4),
        "only what was left runs again, at full width"
    );
}

#[test]
fn a_death_stderr_is_silent_about_is_quoted_from_the_layers_own_log() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two"],
        vec![
            Script {
                stdout: "running 2 tests\n",
                stderr: "[e2e] running a::one\n[e2e] running a::two\n".to_owned(),
                layer: Some(
                    "ordinary line\n[mtld3d::unix] FATAL: SIGSEGV fault=0x0\n[mtld3d::unix] thread=mtld3d-encoder\n",
                ),
                kind: ExitKind::Code(1),
            },
            Script {
                stdout: "running 2 tests\ntest a::one ... ok\ntest a::two ... ok\n\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
        ],
    );
    let mut log = Log::default();
    run_binary(&mut launcher, None, 2, false, &mut log).unwrap();
    let note = &log.notes[0];
    assert!(note.contains("exit code 1"), "{note}");
    assert!(note.contains("[mtld3d::unix] FATAL: SIGSEGV"), "{note}");
    assert!(note.contains("thread=mtld3d-encoder"), "{note}");
    assert!(!note.contains("ordinary line"), "{note}");
    let kept = launcher.log_dir.join(format!("scripted-{PID}.layer-log"));
    assert!(
        note.contains(&format!("kept as {}", kept.display())),
        "{note}"
    );
    assert_eq!(
        std::fs::read_to_string(&kept).expect("the kept layer log"),
        "ordinary line\n[mtld3d::unix] FATAL: SIGSEGV fault=0x0\n[mtld3d::unix] thread=mtld3d-encoder\n",
        "the whole log is kept, not the quoted part"
    );
    assert!(
        !launcher.log_dir.join(format!("{STEM}-{PID}.log")).exists(),
        "the layer's own file is gone, so its retention has nothing to remove"
    );
}

/// A result and an announcement sharing a line still count as a result.
///
/// The tally is complete, so nothing is noted and no second process runs.
#[test]
fn a_torn_result_line_costs_no_note_and_no_process() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two"],
        vec![Script {
            stdout: "running 2 tests\ntest a::one ... ok[e2e] running a::two\n\ntest a::two ... ok\n\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
            stderr: String::new(),
            layer: None,
            kind: ExitKind::Code(0),
        }],
    );
    let mut log = Log::default();
    let run = run_binary(&mut launcher, None, 4, true, &mut log).unwrap();
    assert_eq!(run.processes, 1);
    assert!(!run.failed);
    assert_eq!(
        verdicts(&log.results),
        [("a::one", "pass"), ("a::two", "pass")]
    );
    assert!(log.notes.is_empty(), "{:?}", log.notes);
}

/// A tally short of libtest's own count names what has no outcome and runs it again.
#[test]
fn a_tally_short_of_the_summary_is_noted_and_run_again() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two", "a::three"],
        vec![
            Script {
                stdout: "running 3 tests\ntest a::one ... ok\ntest a::three ... ok\n\ntest result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
            Script {
                stdout: "running 1 test\ntest a::two ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
        ],
    );
    let mut log = Log::default();
    let run = run_binary(&mut launcher, None, 4, true, &mut log).unwrap();
    assert_eq!(run.processes, 2);
    assert!(!run.failed);
    assert_eq!(
        verdicts(&log.results),
        [("a::one", "pass"), ("a::three", "pass"), ("a::two", "pass")],
        "every test the binary lists is reported on"
    );
    // The list is asked for after the process's account is noted.
    assert!(
        log.notes[0].contains("the process ended with exit code 0"),
        "{:?}",
        log.notes
    );
    assert!(
        log.notes[1].contains("libtest counted 3 results and the runner read 2"),
        "{:?}",
        log.notes
    );
    assert!(
        log.notes[1].contains("no outcome for: a::two"),
        "{:?}",
        log.notes
    );
    assert_eq!(
        launcher.launched[1],
        (Some(vec!["a::two".to_owned()]), 4),
        "only the test with no outcome runs again"
    );
}

/// A second round that loses the same result fails the test instead of looping.
#[test]
fn a_result_lost_twice_fails_its_test() {
    let short = Script {
        stdout: "running 1 test\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
        stderr: String::new(),
        layer: None,
        kind: ExitKind::Code(0),
    };
    let mut launcher = Scripted::new(
        &["a::one"],
        vec![
            short,
            Script {
                stdout: "running 1 test\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
        ],
    );
    let mut log = Log::default();
    let run = run_binary(&mut launcher, None, 1, false, &mut log).unwrap();
    assert_eq!(run.processes, 2, "one round to lose it, one to say so");
    assert!(run.failed);
    assert_eq!(verdicts(&log.results), [("a::one", "fail")]);
    assert!(
        matches!(&log.results[0].verdict, Verdict::Failed(r) if r.contains("never reached the runner"))
    );
}

#[test]
fn restart_batches_keep_the_primary_failure_and_every_remaining_test() {
    let mut launcher = Scripted::new(
        &["a", "b", "c", "d"],
        vec![
            Script {
                stdout: "running 4 tests\n",
                stderr: "thread 'a' panicked at file.rs:1:1:\nprimary failure\n".to_owned(),
                layer: None,
                kind: ExitKind::Code(101),
            },
            Script {
                stdout: "test b ... ok\ntest c ... ok\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
            Script {
                stdout: "test d ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
        ],
    );
    launcher.batch_size = 2;
    let mut log = Log::default();
    let run = run_binary(&mut launcher, None, 4, false, &mut log).unwrap();
    assert!(run.failed);
    assert_eq!(run.processes, 3);
    assert_eq!(
        verdicts(&log.results),
        [("a", "fail"), ("b", "pass"), ("c", "pass"), ("d", "pass")]
    );
    assert!(
        matches!(&log.results[0].verdict, Verdict::Failed(detail) if detail.contains("primary failure"))
    );
    assert_eq!(
        launcher.launched[1],
        (Some(vec!["b".to_owned(), "c".to_owned()]), 4)
    );
    assert_eq!(launcher.launched[2], (Some(vec!["d".to_owned()]), 4));
}

#[test]
fn restart_batches_fail_fast_after_a_complete_failed_batch() {
    let mut launcher = Scripted::new(
        &["a", "b", "c"],
        vec![Script {
            stdout: "test a ... FAILED\ntest b ... ok\ntest result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
            stderr: String::new(),
            layer: None,
            kind: ExitKind::Code(101),
        }],
    );
    launcher.batch_size = 2;
    let mut log = Log::default();
    let run = run_binary(
        &mut launcher,
        Some(vec!["a".to_owned(), "b".to_owned(), "c".to_owned()]),
        4,
        true,
        &mut log,
    )
    .unwrap();
    assert!(run.failed);
    assert_eq!(run.processes, 1);
    assert_eq!(
        verdicts(&log.results),
        [("a", "fail"), ("b", "pass"), ("c", "not run")]
    );
}

#[test]
fn restart_batches_keep_serial_suffixes_separate_from_tests_at_caller_width() {
    let mut launcher = Scripted::new(
        &["a", "b", "c", "d", "e"],
        vec![
            Script {
                stdout: "",
                stderr: "[e2e] running a\n[e2e] running b\n".to_owned(),
                layer: None,
                kind: ExitKind::Signal(11),
            },
            Script {
                stdout: "test a ... ",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Signal(11),
            },
            Script {
                stdout: "test b ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
            Script {
                stdout: "test c ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
            Script {
                stdout: "test d ... ok\ntest e ... ok\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
        ],
    );
    launcher.batch_size = 3;
    launcher.serial_batch_size = 1;
    let selection = Some(["a", "b", "c", "d", "e"].map(str::to_owned).into());
    let mut log = Log::default();
    let run = run_binary(&mut launcher, selection, 4, false, &mut log).unwrap();
    assert!(run.failed);
    assert_eq!(run.processes, 5);
    assert_eq!(
        verdicts(&log.results),
        [
            ("a", "fail"),
            ("b", "pass"),
            ("c", "pass"),
            ("d", "pass"),
            ("e", "pass")
        ]
    );
    assert_eq!(
        launcher
            .launched
            .iter()
            .map(|(_, threads)| *threads)
            .collect::<Vec<_>>(),
        [4, 1, 1, 4, 4]
    );
    assert_eq!(launcher.launched[1].0, Some(vec!["a".to_owned()]));
    assert_eq!(launcher.launched[2].0, Some(vec!["b".to_owned()]));
    assert_eq!(launcher.launched[3].0, Some(vec!["c".to_owned()]));
}

#[test]
fn restart_batches_retry_a_missing_result_before_the_queued_suffix() {
    let mut launcher = Scripted::new(
        &["a", "b", "c", "d"],
        vec![
            Script {
                stdout: "test a ... ok\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
            Script {
                stdout: "test b ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
            Script {
                stdout: "test c ... ok\ntest d ... ok\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
        ],
    );
    launcher.batch_size = 2;
    let selection = Some(["a", "b", "c", "d"].map(str::to_owned).into());
    let mut log = Log::default();
    let run = run_binary(&mut launcher, selection, 4, false, &mut log).unwrap();
    assert!(!run.failed);
    assert_eq!(run.processes, 3);
    assert_eq!(
        verdicts(&log.results),
        [("a", "pass"), ("b", "pass"), ("c", "pass"), ("d", "pass")]
    );
    assert_eq!(launcher.launched[1].0, Some(vec!["b".to_owned()]));
    assert_eq!(
        launcher.launched[2].0,
        Some(vec!["c".to_owned(), "d".to_owned()])
    );
}

#[test]
fn restart_batches_attribute_a_panic_in_a_later_batch() {
    let mut launcher = Scripted::new(
        &["a", "b", "c", "d"],
        vec![
            Script {
                stdout: "test a ... ok\ntest b ... ok\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
            Script {
                stdout: "",
                stderr: "thread 'c' panicked at file.rs:1:1:\nlater failure\n".to_owned(),
                layer: None,
                kind: ExitKind::Code(101),
            },
            Script {
                stdout: "test d ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n",
                stderr: String::new(),
                layer: None,
                kind: ExitKind::Code(0),
            },
        ],
    );
    launcher.batch_size = 2;
    let selection = Some(["a", "b", "c", "d"].map(str::to_owned).into());
    let mut log = Log::default();
    let run = run_binary(&mut launcher, selection, 4, false, &mut log).unwrap();
    assert!(run.failed);
    assert_eq!(run.processes, 3);
    assert_eq!(
        verdicts(&log.results),
        [("a", "pass"), ("b", "pass"), ("c", "fail"), ("d", "pass")]
    );
}

#[test]
fn restart_batches_stop_on_gpu_hang_without_launching_the_suffix() {
    let mut launcher = Scripted::new(
        &["a", "b", "c"],
        vec![Script {
            stdout: "",
            stderr: "Caused GPU Hang Error (00000003:kIOAccelCommandBufferCallbackErrorHang)"
                .to_owned(),
            layer: None,
            kind: ExitKind::Code(1),
        }],
    );
    launcher.batch_size = 2;
    let selection = Some(["a", "b", "c"].map(str::to_owned).into());
    let mut log = Log::default();
    let run = run_binary(&mut launcher, selection, 4, false, &mut log).unwrap();
    assert_eq!(run.outcome, BinaryOutcome::GpuHang);
    assert_eq!(run.processes, 1);
    assert_eq!(launcher.launched.len(), 1);
    assert_eq!(log.results, [] as [TestResult; 0]);
}

#[test]
fn restart_batches_stop_and_account_for_every_name_on_startup_failure() {
    let mut launcher = Scripted::new(
        &["a", "b", "c"],
        vec![Script {
            stdout: "",
            stderr: "startup failure".to_owned(),
            layer: None,
            kind: ExitKind::Code(1),
        }],
    );
    launcher.batch_size = 2;
    let selection = Some(["a", "b", "c"].map(str::to_owned).into());
    let mut log = Log::default();
    let run = run_binary(&mut launcher, selection, 1, false, &mut log).unwrap();
    assert!(run.failed);
    assert_eq!(run.processes, 1);
    assert_eq!(launcher.launched.len(), 1);
    assert_eq!(
        verdicts(&log.results),
        [("a", "fail"), ("b", "fail"), ("c", "fail")]
    );
    for result in log.results {
        let Verdict::Failed(detail) = result.verdict else {
            panic!("startup failure must account for every selected name");
        };
        assert!(detail.contains("before running any test"));
        assert!(detail.contains("startup failure"));
    }
}

/// One process that printed two results, had two tests running and did not exit.
fn unreaped_script(stderr: &str) -> Script {
    Script {
        stdout: "running 4 tests\ntest a::one ... ok\ntest a::two ... FAILED\n",
        stderr: format!("[e2e] running a::one\n[e2e] running b::three\n{stderr}"),
        layer: Some("the layer's account\n"),
        kind: ExitKind::Unreaped(Cause::Silent(Duration::from_mins(2))),
    }
}

#[test]
fn an_unreaped_process_reports_its_results_and_ends_the_binary() {
    for (stderr, outcome) in [
        ("last words\n", BinaryOutcome::Unreaped),
        (
            "kIOAccelCommandBufferCallbackErrorHang\n",
            BinaryOutcome::GpuHang,
        ),
    ] {
        let mut launcher = Scripted::new(
            &["a::one", "a::two", "b::three", "b::four"],
            vec![unreaped_script(stderr)],
        );
        let mut log = Log::default();
        let run = run_binary(&mut launcher, None, 4, false, &mut log).unwrap();
        assert_eq!(run.outcome, outcome);
        assert_eq!(run.processes, 1);
        assert!(run.failed);
        assert_eq!(
            verdicts(&log.results),
            [("a::one", "pass"), ("a::two", "fail"), ("b::three", "fail")]
        );
        assert_eq!(log.notes.len(), 1, "{:?}", log.notes);
        let note = &log.notes[0];
        assert!(
            note.contains("in flight when it ended: b::three\n"),
            "{note}"
        );
        assert!(note.contains("no output for 120 s"), "{note}");
        assert!(note.contains(stderr.trim_end()), "{note}");
        assert!(note.contains("the layer's account"), "{note}");
        let kept = launcher.log_dir.join(format!("scripted-{PID}.stderr"));
        assert!(std::fs::read_to_string(kept).unwrap().ends_with(stderr));
        let layer = launcher.log_dir.join(format!("scripted-{PID}.layer-log"));
        assert_eq!(
            std::fs::read_to_string(layer).unwrap(),
            "the layer's account\n"
        );
    }
}

/// What a leg of one process that ends as `kind`, with `stacks` in its record, comes to.
///
/// The code is that of a leg cut short; `None` leaves it to the failed tests.
/// The process had a test that failed and one that panicked.
fn silent_leg(stacks: &'static str, kind: ExitKind) -> (Option<u8>, bool, Log) {
    let script = Script {
        kind,
        ..unreaped_script("thread 'b::three' panicked at src/lib.rs:1:1:\n")
    };
    let mut launcher = Scripted::new(&["a::one", "a::two", "b::three"], vec![script]);
    launcher.stacks = stacks;
    let mut log = Log::default();
    let run = run_binary(&mut launcher, None, 1, false, &mut log).unwrap();
    let code = CutShort::of(&run.outcome).map(|cause| cause.verdict("scripted", false).1);
    (code, run.failed, log)
}

#[test]
fn a_leg_in_the_paravirtual_drivers_deadlock_has_no_verdict() {
    let silent = Duration::from_mins(2);
    for kind in [
        ExitKind::TimedOut(silent),
        ExitKind::Code(101),
        ExitKind::Unreaped(Cause::Silent(silent)),
    ] {
        let (code, _, log) = silent_leg(DEADLOCK, kind);
        assert_eq!(code, Some(3), "{kind:?}");
        assert_eq!(log.notes.len(), 1, "{:?}", log.notes);
        let mut lines = log.notes[0].lines();
        assert_eq!(
            lines.next(),
            Some(
                "Apple's paravirtual GPU driver deadlocked (athei/mtld3d#1484); the leg stopped \
                 at this process, which has no verdict"
            )
        );
        assert_eq!(
            lines.next(),
            Some("failed in it and not counted: a::two, b::three")
        );
        assert_eq!(log.results, [] as [TestResult; 0], "{kind:?}");
    }
}

#[test]
fn a_failure_before_the_deadlock_keeps_its_result() {
    let silent = Duration::from_mins(2);
    for kind in [
        ExitKind::TimedOut(silent),
        ExitKind::Unreaped(Cause::Silent(silent)),
    ] {
        let failed = Script {
            stdout: "running 2 tests\n",
            stderr: "thread 'a::one' panicked at src/lib.rs:1:1:\n".to_owned(),
            layer: None,
            kind: ExitKind::Code(101),
        };
        let deadlocked = Script {
            stdout: "running 1 test\n",
            stderr: String::new(),
            layer: None,
            kind,
        };
        let mut launcher = Scripted::new(&["a::one", "a::two"], vec![failed, deadlocked]);
        launcher.deadlocks_from = 2;
        launcher.stacks = DEADLOCK;
        let mut log = Log::default();
        let run = run_binary(&mut launcher, None, 1, false, &mut log).unwrap();
        assert_eq!(run.outcome, BinaryOutcome::Deadlocked);
        assert_eq!(run.processes, 2);
        assert_eq!(verdicts(&log.results), [("a::one", "fail")]);
        let code = CutShort::of(&run.outcome).map(|cause| cause.verdict("scripted", true).1);
        assert_eq!(code, Some(1), "{kind:?}");
    }
}

#[test]
fn a_silent_process_without_the_whole_deadlock_fails_the_leg() {
    let without = |frame: &str| -> &'static str {
        let lines = DEADLOCK.lines().filter(|line| !line.contains(frame));
        lines.collect::<Vec<_>>().join("\n").leak()
    };
    let resizes = without("AppleParavirtMemoryMap::releaseFromGPUPageTable()");
    let releases = without("AppleParavirtResourceHeap::resize()");
    let silent = Duration::from_mins(2);
    for stacks in [OWN_STALL, resizes, releases, ""] {
        let (code, failed, _) = silent_leg(stacks, ExitKind::TimedOut(silent));
        assert_eq!((code, failed), (None, true), "{stacks}");
        let (code, failed, _) = silent_leg(stacks, ExitKind::Unreaped(Cause::Silent(silent)));
        assert_eq!((code, failed), (Some(2), true), "{stacks}");
    }
}

#[test]
fn a_process_that_ends_cleanly_was_in_no_deadlock() {
    assert_eq!(GpuHang::of(ExitKind::Code(0), false, true), None);
    assert_eq!(
        GpuHang::of(ExitKind::Code(0), true, true),
        Some(GpuHang::Reported)
    );
}

#[test]
fn an_unreaped_list_process_keeps_the_account_of_the_process_before_it() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two"],
        vec![Script {
            stdout: "running 2 tests\ntest a::one ... ok\n",
            stderr: "the crash says why\n".to_owned(),
            layer: Some("the layer's crash report\n"),
            kind: ExitKind::Signal(11),
        }],
    );
    launcher.list_unreaped = true;
    let mut log = Log::default();
    let run = run_binary(&mut launcher, None, 4, false, &mut log).unwrap();
    assert_eq!(run.outcome, BinaryOutcome::Unreaped);
    assert_eq!(run.processes, 1);
    assert!(run.failed);
    assert_eq!(
        verdicts(&log.results),
        [("a::one", "pass"), ("(tests left unrun)", "fail")]
    );
    let notes = log.notes.join("\n");
    assert!(notes.contains("signal 11"), "{notes}");
    assert!(notes.contains("the crash says why"), "{notes}");
    assert!(notes.contains("the layer's crash report"), "{notes}");
    assert!(notes.contains("--list did not exit"), "{notes}");
    for ext in ["stderr", "layer-log"] {
        assert!(
            launcher
                .log_dir
                .join(format!("scripted-{PID}.{ext}"))
                .exists()
        );
    }
}

#[test]
fn a_test_that_panicked_in_an_unreaped_process_fails_and_is_not_running() {
    let mut launcher = Scripted::new(
        &["a::one", "a::two", "b::three"],
        vec![unreaped_script(
            "[e2e] running a::three\nthread 'b::three' panicked at x.rs:1:1:\nboom\n",
        )],
    );
    let mut log = Log::default();
    let run = run_binary(&mut launcher, None, 4, false, &mut log).unwrap();
    assert_eq!(run.outcome, BinaryOutcome::Unreaped);
    assert!(run.failed);
    assert_eq!(
        verdicts(&log.results),
        [
            ("a::one", "pass"),
            ("a::two", "fail"),
            ("b::three", "fail"),
            ("a::three", "fail")
        ]
    );
    let Verdict::Failed(report) = &log.results[2].verdict else {
        panic!("b::three failed");
    };
    assert!(report.contains("boom"), "{report}");
    let note = &log.notes[0];
    assert!(
        note.contains("in flight when it ended: b::three, a::three\n"),
        "{note}"
    );
}
