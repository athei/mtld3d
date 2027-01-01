//! Unit tests for the binary naming and for the accounts a dead process leaves behind.

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use super::{
    BinaryLauncher, COMMAND_LINE_UNITS, FATAL_LINES, KEEP, LAYER_LOG_EXT, PROCESS_LOG_EXT,
    STALL_LOG_EXT, argument_units, binary_name, fitting_prefix, keep_layer_log, keep_process,
    keep_stall, keep_stderr, layer_tail, stderr_tail, test_arguments,
};
use crate::{
    attribute::{
        BinaryOutcome, GpuHang, Launcher as _, ProcessEnd, Report, TestResult, Verdict, run_binary,
    },
    run::{Cause, Exit, ExitKind, Loader},
    test_dir::TestDir,
};

const DRIVER_HANG: &str = "Caused GPU Hang Error \
    (00000003:kIOAccelCommandBufferCallbackErrorHang)";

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

/// A report that also writes each note to a file, for a process to read while the run goes on.
struct FiledLog {
    notes: PathBuf,
    log: Log,
}

impl Report for FiledLog {
    fn result(&mut self, result: TestResult) {
        self.log.result(result);
    }

    fn note(&mut self, note: &str) {
        self.log.note(note);
        std::fs::write(&self.notes, self.log.notes.join("\n") + "\n").expect("write notes");
    }
}

/// A fresh directory under the temp dir, named after the test using it.
fn dir(tag: &str) -> TestDir {
    TestDir::new(&format!("e2e-stderr-{tag}"))
}

/// Dozens of the `fixme:dbghelp` lines Wine prints around a backtrace.
fn chatter(count: usize) -> String {
    (0..count)
        .map(|i| format!("fixme:dbghelp:elf_search_auxv can't find symbol {i}\n"))
        .collect::<Vec<_>>()
        .concat()
}

#[test]
fn the_name_drops_cargos_hash_and_nothing_else() {
    assert_eq!(
        binary_name(Path::new("/t/deps/e2e-1030f4ab05278ecb.exe")),
        "e2e"
    );
    assert_eq!(
        binary_name(Path::new("snmalloc_drift-0a1b2c3d4e5f6071.exe")),
        "snmalloc_drift"
    );
    assert_eq!(binary_name(Path::new("unload.exe")), "unload");
    assert_eq!(
        binary_name(Path::new("multi-device.exe")),
        "multi-device",
        "a dash followed by a non-hex word is part of the name"
    );
}

#[test]
fn the_tail_keeps_the_last_lines() {
    let text = (0..20)
        .map(|i| format!("line {i}\n"))
        .collect::<Vec<_>>()
        .concat();
    let tail = stderr_tail(&text);
    assert!(tail.starts_with("line 5\n"));
    assert!(tail.ends_with("line 19"));
    assert_eq!(stderr_tail("a\nb"), "a\nb");
}

#[test]
fn the_tail_reaches_past_wines_chatter_to_the_failure() {
    let stderr = format!(
        "IOSurfaceClientCreate failed\n{}wine = 929;\nerr:dbghelp:elf_map_file cannot read\n",
        chatter(40)
    );
    let tail = stderr_tail(&stderr);
    assert_eq!(tail, "IOSurfaceClientCreate failed\nwine = 929;");
}

#[test]
fn a_wine_channel_line_is_chatter_only_for_fixme_and_dbghelp() {
    let stderr = "err:module:import_dll library not found\nfixme:d3d:unimplemented\ntrace:dbghelp:noise\nplain: text: line\n";
    assert_eq!(
        stderr_tail(stderr),
        "err:module:import_dll library not found\nplain: text: line"
    );
}

#[test]
fn the_whole_stderr_lands_in_a_file_the_report_can_name() {
    let dir = dir("kept");
    let stderr = format!("IOSurfaceClientCreate failed\n{}", chatter(40));
    let path = keep_stderr(&dir, "e2e", 4242, &stderr).expect("kept");
    assert_eq!(path, dir.join("e2e-4242.stderr"));
    assert_eq!(std::fs::read_to_string(&path).expect("read"), stderr);
}

#[test]
fn the_kept_files_are_capped_per_kind_and_never_touch_the_layers_logs() {
    let dir = dir("capped");
    std::fs::write(dir.join("e2e-1.log"), "the layer's own").expect("log");
    for pid in 0..u32::try_from(KEEP).expect("small") + 5 {
        keep_stderr(&dir, "e2e", pid, "stderr").expect("kept");
        keep_process(
            &dir,
            "e2e",
            &ProcessEnd {
                pid,
                kind: ExitKind::Code(5),
                stdout: "stdout".to_owned(),
                stderr: "stderr".to_owned(),
                gpu_hang: None,
            },
        )
        .expect("process kept");
        std::fs::write(dir.join(format!("e2e-abcd-{pid}.log")), "dead").expect("layer log");
        keep_layer_log(&dir, "e2e-abcd", "e2e", pid).expect("kept");
    }
    let kept = |ext: &str| {
        std::fs::read_dir(&dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().is_some_and(|x| x == ext))
            .count()
    };
    assert_eq!(kept("stderr"), KEEP);
    assert_eq!(kept(LAYER_LOG_EXT), KEEP);
    assert_eq!(kept(PROCESS_LOG_EXT), KEEP);
    assert_eq!(kept("log"), 1, "a live process's log is not the runner's");
}

#[test]
fn each_silence_of_a_process_keeps_a_record_of_its_own() {
    let dir = dir("stalls");
    let keep = |pid, text| keep_stall(&dir, "e2e", pid, text).expect("kept");
    let kept = [
        keep(7, "first"),
        keep(7, "second"),
        keep(8, "other"),
        keep(7, "third"),
    ];
    assert_eq!(
        kept,
        [
            dir.join("e2e-7.stall-log"),
            dir.join("e2e-7-2.stall-log"),
            dir.join("e2e-8.stall-log"),
            dir.join("e2e-7-3.stall-log"),
        ]
    );
    let texts = kept.map(|path| std::fs::read_to_string(path).expect("read"));
    assert_eq!(texts, ["first", "second", "other", "third"]);
}

#[test]
fn stall_records_are_capped_and_the_newest_has_the_highest_number() {
    let dir = dir("stalls-capped");
    let last = KEEP + 3;
    for number in 1..=last {
        let text = format!("state {number}");
        let path = keep_stall(&dir, "e2e", 7, &text).expect("kept");
        let name = if number == 1 {
            "e2e-7.stall-log".to_owned()
        } else {
            format!("e2e-7-{number}.stall-log")
        };
        assert_eq!(path, dir.join(name));
    }
    let newest = dir.join(format!("e2e-7-{last}.stall-log"));
    let text = std::fs::read_to_string(newest).expect("the newest record");
    assert_eq!(text, format!("state {last}"));
    let kept = std::fs::read_dir(&dir)
        .expect("read dir")
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .path()
                .extension()
                .is_some_and(|ext| ext == STALL_LOG_EXT)
        })
        .count();
    assert_eq!(kept, KEEP);
}

#[test]
fn a_layer_log_is_read_from_its_fatal_line_on() {
    let work: String = (0..30)
        .map(|i| format!("[2026-01-01T00:00:00Z INFO  mtld3d::unix] work {i}\n"))
        .collect::<Vec<_>>()
        .concat();
    let log = format!(
        "{work}[mtld3d::unix] FATAL: SIGSEGV fault=0x0\n[mtld3d::unix] thread=mtld3d-encoder\n"
    );
    let tail = layer_tail(&log);
    assert!(tail.starts_with("[mtld3d::unix] FATAL: SIGSEGV"), "{tail}");
    assert!(tail.ends_with("thread=mtld3d-encoder"), "{tail}");
    assert!(!tail.contains("work 29"), "{tail}");
}

#[test]
fn a_layer_log_without_a_fatal_line_is_tailed_like_stderr() {
    let log = (0..20)
        .map(|i| format!("line {i}\n"))
        .collect::<Vec<_>>()
        .concat();
    assert_eq!(layer_tail(&log), stderr_tail(&log));
    assert!(layer_tail(&log).starts_with("line 5\n"));
}

#[test]
fn a_fatal_line_early_in_a_long_log_is_quoted_to_a_bound() {
    let log = format!(
        "[mtld3d::unix] FATAL: SIGABRT\n{}",
        (0..200)
            .map(|i| format!("frame {i}\n"))
            .collect::<Vec<_>>()
            .concat()
    );
    assert_eq!(layer_tail(&log).lines().count(), FATAL_LINES);
}

#[test]
fn the_layers_log_of_a_dead_process_is_moved_out_of_the_layers_retention() {
    let dir = dir("layer");
    let exe = Path::new("/t/deps/e2e-1030f4ab05278ecb.exe");
    let launcher = BinaryLauncher::new(
        Loader::Wine(PathBuf::from("/usr/bin/true")),
        exe,
        Some(&dir),
        Duration::from_secs(1),
        Box::new(|_| {}),
    )
    .expect("absolute test path");
    assert!(
        launcher.keep_layer_log(4242).is_err(),
        "a process that logged nothing has no file"
    );
    let log = "ordinary line\n[mtld3d::unix] FATAL: SIGSEGV fault=0x8\n";
    let own = dir.join("e2e-1030f4ab05278ecb-4242.log");
    std::fs::write(&own, log).expect("layer log");
    let kept = launcher.keep_layer_log(4242).expect("the layer log");
    assert_eq!(kept.path, dir.join("e2e-4242.layer-log"));
    assert_eq!(kept.tail, "[mtld3d::unix] FATAL: SIGSEGV fault=0x8");
    assert!(kept.not_kept.is_none());
    assert!(
        kept.path.extension().is_none_or(|ext| ext != "log"),
        "the layer prunes by the `log` extension"
    );
    assert!(!own.exists(), "moved, not copied");
    assert_eq!(std::fs::read_to_string(&kept.path).expect("read"), log);
}

#[test]
fn a_layer_log_that_cannot_be_moved_is_still_quoted_where_it_is() {
    let dir = dir("unmovable");
    let own = dir.join("e2e-abcd-7.log");
    std::fs::write(&own, "[mtld3d::unix] FATAL: SIGBUS\n").expect("layer log");
    // A directory in the way of the kept name makes the move fail.
    std::fs::create_dir(dir.join("e2e-7.layer-log")).expect("blocker");
    let kept = keep_layer_log(&dir, "e2e-abcd", "e2e", 7).expect("read");
    assert_eq!(kept.path, own);
    assert_eq!(kept.tail, "[mtld3d::unix] FATAL: SIGBUS");
    assert!(
        kept.not_kept
            .is_some_and(|why| why.contains("e2e-7.layer-log"))
    );
}

#[test]
fn a_clean_processes_layer_hang_stops_relaunch_and_keeps_both_accounts() {
    let log_dir = dir("gpu-hang");
    let script = log_dir.join("e2e-abcdef.sh");
    let launch_count = log_dir.join("launches");
    let body = format!(
        "printf x >> '{}'\n\
         echo '[e2e] running a::one' >&2\n\
         echo 'initiating stderr' >&2\n\
         printf '%s\\n' '{DRIVER_HANG}' > \"{}/e2e-abcdef-$$.log\"\n\
         exit 0\n",
        launch_count.display(),
        log_dir.display()
    );
    std::fs::write(&script, body).expect("script");
    let mut launcher = BinaryLauncher::new(
        Loader::Wine(PathBuf::from("/bin/sh")),
        &script,
        Some(&log_dir),
        Duration::from_secs(5),
        Box::new(|_| {}),
    )
    .expect("absolute test path");
    let selection = Some(vec!["a::one".to_owned(), "a::two".to_owned()]);
    let mut log = Log::default();
    let run = run_binary(&mut launcher, selection, 1, false, &mut log).expect("run fake child");

    assert_eq!(run.processes, 1);
    assert_eq!(run.outcome, BinaryOutcome::GpuHang);
    assert!(!run.failed);
    assert!(log.results.is_empty(), "a hung GPU gives no test verdict");
    assert_eq!(
        std::fs::read_to_string(&launch_count).expect("launch count"),
        "x"
    );
    let note = log.notes.first().expect("GPU hang note");
    assert!(note.contains("GPU hang"), "{note}");
    assert!(note.contains("has no verdict"), "{note}");

    let kept: Vec<PathBuf> = std::fs::read_dir(&log_dir)
        .expect("read log dir")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .collect();
    let stderr = kept
        .iter()
        .find(|path| path.extension().is_some_and(|ext| ext == "stderr"))
        .expect("kept stderr");
    let layer = kept
        .iter()
        .find(|path| path.extension().is_some_and(|ext| ext == LAYER_LOG_EXT))
        .expect("kept layer log");
    assert_eq!(
        std::fs::read_to_string(stderr).expect("stderr evidence"),
        "[e2e] running a::one\ninitiating stderr\n"
    );
    assert_eq!(
        std::fs::read_to_string(layer).expect("layer evidence"),
        format!("{DRIVER_HANG}\n")
    );
}

#[test]
fn command_size_counts_windows_quoting_and_utf16_units() {
    for (argument, encoded) in [
        ("", r#""""#),
        ("plain", "plain"),
        ("a b", r#""a b""#),
        ("a\tb", "\"a\tb\""),
        (r#"a"b"#, r#"a\"b"#),
        (r#"a\"b"#, r#"a\\\"b"#),
        (r#"a\\"b"#, r#"a\\\\\"b"#),
        (r"a b\", r#""a b\\""#),
        (r"a b\\", r#""a b\\\\""#),
        ("\u{1f680}", "\u{1f680}"),
    ] {
        assert_eq!(
            argument_units(argument, false),
            encoded.encode_utf16().count(),
            "{argument:?}"
        );
    }
    assert_eq!(argument_units("plain", true), 7, "argv[0] is always quoted");
    assert_eq!(
        argument_units(r"C:\plain\", true),
        12,
        "the final slash doubles inside quotes"
    );
}

#[test]
fn command_size_boundary_includes_path_flags_separators_and_nul() {
    let exe = Path::new("/test path/\u{1f680}/suite.exe");
    let image = r"\\?\unix\test path\🚀\suite.exe";
    let fixed = image.encode_utf16().count()
        + 2
        + 1
        + " --test-threads=4294967295 --nocapture --exact ".len();
    let maximum = "x".repeat(COMMAND_LINE_UNITS - fixed);
    assert_eq!(
        fitting_prefix(exe, std::slice::from_ref(&maximum), u32::MAX, false).unwrap(),
        1
    );
    assert!(fitting_prefix(exe, &[maximum + "x"], u32::MAX, false).is_err());
    assert_eq!(fitting_prefix(exe, &[], u32::MAX, false).unwrap(), 0);
    // A longer path consumes capacity rather than borrowing an arbitrary
    // reserve from every selection, and a surrogate pair consumes two units.
    let short = Path::new("/suite.exe");
    let names = vec!["x".repeat(COMMAND_LINE_UNITS - fixed), "🚀".to_owned()];
    assert_eq!(fitting_prefix(exe, &names, u32::MAX, false).unwrap(), 1);
    assert_eq!(fitting_prefix(short, &names, u32::MAX, false).unwrap(), 2);
    assert_eq!(
        test_arguments(Some(&[]), 7, false, &[]),
        ["--test-threads=7", "--nocapture", "--exact"]
    );
}

#[test]
fn a_whole_binary_run_skips_each_excluded_test_by_its_exact_name() {
    let excluded = ["panic_report::a".to_owned(), "b".to_owned()];
    assert_eq!(
        test_arguments(None, 4, false, &excluded),
        [
            "--test-threads=4",
            "--nocapture",
            "--exact",
            "--skip",
            "panic_report::a",
            "--skip",
            "b"
        ]
    );
    assert_eq!(
        test_arguments(Some(&["c".to_owned()]), 1, false, &excluded),
        ["--test-threads=1", "--nocapture", "--exact", "c"]
    );
    assert_eq!(
        test_arguments(None, 1, false, &[]),
        ["--test-threads=1", "--nocapture"]
    );
}

#[test]
fn an_ignored_run_asks_libtest_for_the_ignored_tests_and_sizes_the_flag() {
    assert_eq!(
        test_arguments(None, 1, true, &[]),
        ["--test-threads=1", "--nocapture", "--ignored"]
    );
    assert_eq!(
        test_arguments(Some(&["a".to_owned()]), 1, true, &[]),
        [
            "--test-threads=1",
            "--nocapture",
            "--ignored",
            "--exact",
            "a"
        ]
    );
    let exe = Path::new("/suite.exe");
    let image = r"\\?\unix\suite.exe";
    let fixed = image.encode_utf16().count()
        + 2
        + 1
        + " --test-threads=1 --nocapture --ignored --exact ".len();
    let name = "x".repeat(COMMAND_LINE_UNITS - fixed);
    assert_eq!(
        fitting_prefix(exe, std::slice::from_ref(&name), 1, true).unwrap(),
        1
    );
    assert!(fitting_prefix(exe, &[name + "x"], 1, true).is_err());
}

#[test]
fn launcher_uses_the_same_absolute_executable_for_sizing_and_launch() {
    let relative = Path::new("tests/../suite.exe");
    let launcher = BinaryLauncher::new(
        Loader::Wine(PathBuf::from("/bin/false")),
        relative,
        None,
        Duration::from_secs(1),
        Box::new(|_| {}),
    )
    .unwrap();
    assert_eq!(launcher.exe, std::path::absolute(relative).unwrap());
    let mut launcher = launcher;
    let mut log = Log::default();
    let error = run_binary(
        &mut launcher,
        Some(vec!["x".repeat(COMMAND_LINE_UNITS)]),
        1,
        false,
        &mut log,
    )
    .err()
    .expect("oversized name rejected before launch");
    assert!(error.contains("executable-path allowance"));
    assert_eq!(log.results, [] as [TestResult; 0]);
}

#[test]
fn large_recovery_launches_bounded_processes_and_keeps_the_primary_failure() {
    let log_dir = dir("large-recovery");
    let script = log_dir.join("suite.sh");
    let runs = log_dir.join("runs");
    let body = format!(
        "joined=\"$*\"\nprintf '%s\\n' \"${{#joined}}\" >> '{}'\n\
         count=0\n\
         for name do\n\
           case \"$name\" in --*) continue;; esac\n\
           if [ \"$name\" = primary ]; then\n\
             echo \"thread 'primary' panicked at suite.rs:1:1:\" >&2\n\
             echo 'original failure' >&2\n\
             exit 101\n\
           fi\n\
           printf 'test %s ... ok\\n' \"$name\"\n\
           count=$((count + 1))\n\
         done\n\
         printf 'test result: ok. %s passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\\n' \"$count\"\n",
        runs.display()
    );
    std::fs::write(&script, body).unwrap();
    let mut names = vec!["primary".to_owned()];
    names.extend((0..570).map(|index| format!("test_{index:03}_{}", "x".repeat(60))));
    let mut launcher = BinaryLauncher::new(
        Loader::Wine(PathBuf::from("/bin/sh")),
        &script,
        Some(&log_dir),
        Duration::from_secs(5),
        Box::new(|_| {}),
    )
    .unwrap();
    let mut log = Log::default();
    let run = run_binary(&mut launcher, Some(names.clone()), 4, false, &mut log).unwrap();
    assert!(run.failed);
    assert_eq!(
        run.processes, 3,
        "primary process, its recovery, and the deferred suffix"
    );
    assert_eq!(
        log.results
            .iter()
            .map(|result| &result.name)
            .collect::<Vec<_>>(),
        names.iter().collect::<Vec<_>>()
    );
    assert!(
        matches!(&log.results[0].verdict, crate::attribute::Verdict::Failed(detail) if detail.contains("original failure"))
    );
    assert!(
        log.results[1..]
            .iter()
            .all(|result| result.verdict == crate::attribute::Verdict::Passed)
    );
    let lengths = std::fs::read_to_string(&runs).unwrap();
    assert_eq!(lengths.lines().count(), 3);
    assert!(
        lengths
            .lines()
            .all(|line| line.parse::<usize>().unwrap() < COMMAND_LINE_UNITS)
    );
}

#[test]
fn complete_nonzero_exit_keeps_captured_output_without_retrying() {
    for custom_dir in [true, false] {
        let root = dir(if custom_dir {
            "complete-custom"
        } else {
            "complete-default"
        });
        let log_dir = root.join(if custom_dir {
            "selected-logs"
        } else {
            "mtld3d-logs"
        });
        let script = root.join("completed-abcdef.sh");
        let body = "printf x >> launches\nprintf '%s' \"$$\" > pid\nprintf '%s\\n' 'early stdout' 'stdout:' 'test a::one ... ok' 'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s' 'late stdout'\nprintf '%s' 'early stderr
stderr:
unterminated stderr' >&2\nexit 5\n";
        std::fs::write(&script, body).expect("script");
        let mut launcher = BinaryLauncher::new(
            Loader::Wine(PathBuf::from("/bin/sh")),
            &script,
            custom_dir.then_some(log_dir.as_path()),
            Duration::from_secs(5),
            Box::new(|_| {}),
        )
        .expect("launcher");
        let mut log = Log::default();
        let run = run_binary(
            &mut launcher,
            Some(vec!["a::one".to_owned()]),
            1,
            true,
            &mut log,
        )
        .expect("fake process");
        assert_eq!(run.processes, 1);
        assert_eq!(run.outcome, BinaryOutcome::Complete);
        assert!(!run.failed);
        assert_eq!(std::fs::read_to_string(root.join("launches")).unwrap(), "x");
        assert_eq!(log.results.len(), 1);
        assert_eq!(log.results[0].name, "a::one");
        assert_eq!(log.results[0].verdict, crate::attribute::Verdict::Passed);
        let pid = std::fs::read_to_string(root.join("pid")).expect("pid");
        let kept = log_dir.join(format!("completed-{pid}.process-log"));
        let output =
            std::fs::read_to_string(&kept).expect("abnormal completed process output retained");
        let stdout = "early stdout\nstdout:\ntest a::one ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\nlate stdout\n";
        let stderr = "early stderr\nstderr:\nunterminated stderr";
        assert_eq!(
            output,
            format!(
                "binary: completed\npid: {pid}\nexit: exit code 5\nstdout-bytes: {}\nstderr-bytes: {}\n\nstdout:\n{stdout}\nstderr:\n{stderr}",
                stdout.len(),
                stderr.len(),
            )
        );
        assert_eq!(log.notes.len(), 1);
        assert!(log.notes[0].contains("exit code 5"));
        assert!(log.notes[0].contains(kept.to_str().unwrap()));
    }
}

#[test]
fn clean_and_declared_exits_keep_no_abnormal_bundle() {
    for declared in [false, true] {
        let root = dir(if declared {
            "declared-complete"
        } else {
            "clean-complete"
        });
        let script = root.join("completed-abcdef.sh");
        let body = if declared {
            "echo '[e2e] test a::one ends this process with exit code 5'\nexit 5\n"
        } else {
            "echo 'test a::one ... ok'\necho 'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s'\nexit 0\n"
        };
        std::fs::write(&script, body).expect("script");
        let log_dir = root.join("logs");
        let mut launcher = BinaryLauncher::new(
            Loader::Wine(PathBuf::from("/bin/sh")),
            &script,
            Some(&log_dir),
            Duration::from_secs(5),
            Box::new(|_| {}),
        )
        .expect("launcher");
        let mut log = Log::default();
        let run = run_binary(
            &mut launcher,
            Some(vec!["a::one".to_owned()]),
            1,
            true,
            &mut log,
        )
        .expect("fake child");
        assert_eq!(run.processes, 1);
        assert!(!run.failed);
        assert_eq!(run.outcome, BinaryOutcome::Complete);
        assert_eq!(log.results.len(), 1);
        assert_eq!(log.results[0].verdict, crate::attribute::Verdict::Passed);
        assert_eq!(log.notes, [] as [String; 0]);
        assert!(
            !log_dir.exists(),
            "clean completion needs no diagnostic directory"
        );
    }
}

#[test]
fn completed_process_retention_error_preserves_the_verdict() {
    let root = dir("complete-retention-error");
    let script = root.join("completed-abcdef.sh");
    std::fs::write(&script, "mkdir -p \"logs/completed-$$.process-log\"\necho 'test a::one ... ok'\necho 'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s'\nexit 5\n").expect("script");
    let log_dir = root.join("logs");
    let mut launcher = BinaryLauncher::new(
        Loader::Wine(PathBuf::from("/bin/sh")),
        &script,
        Some(&log_dir),
        Duration::from_secs(5),
        Box::new(|_| {}),
    )
    .expect("launcher");
    let mut log = Log::default();
    let run = run_binary(
        &mut launcher,
        Some(vec!["a::one".to_owned()]),
        1,
        true,
        &mut log,
    )
    .expect("fake child");
    assert_eq!(run.processes, 1);
    assert!(!run.failed);
    assert_eq!(run.outcome, BinaryOutcome::Complete);
    assert_eq!(log.results.len(), 1);
    assert_eq!(log.results[0].verdict, crate::attribute::Verdict::Passed);
    assert_eq!(log.notes.len(), 1);
    assert!(log.notes[0].contains("exit code 5"));
    assert!(log.notes[0].contains("could not be kept"));
    assert!(log.notes[0].contains(".process-log"));
}

/// A launcher of `e2e.exe` whose layer log for `pid` is a directory, so no read of it succeeds.
fn launcher_with_unreadable_log(tag: &str, pid: u32) -> (TestDir, BinaryLauncher) {
    let dir = dir(tag);
    std::fs::create_dir_all(dir.join(mtld3d_shared::log_paths::log_file_name("e2e", pid)))
        .expect("unreadable log");
    let launcher = BinaryLauncher::new(
        Loader::Direct,
        &dir.join("e2e.exe"),
        Some(&dir),
        Duration::from_secs(1),
        Box::new(|_| {}),
    )
    .expect("launcher");
    (dir, launcher)
}

fn exit(pid: u32, kind: ExitKind) -> Exit {
    Exit {
        pid,
        kind,
        stderr: "last words".to_owned(),
        gpu_hang: false,
    }
}

#[test]
fn an_unreadable_layer_log_does_not_drop_an_unreaped_process() {
    let (_dir, launcher) = launcher_with_unreadable_log("unreadable", 7);
    let kind = ExitKind::Unreaped(Cause::Silent(Duration::from_secs(1)));
    let end = launcher
        .process_end(exit(7, kind), "stdout\n".to_owned(), false)
        .expect("the process is still reported");
    assert_eq!(end.kind, kind);
    assert_eq!(end.stdout, "stdout\n");
    assert_eq!(end.gpu_hang, None);
    assert!(
        end.stderr.starts_with("last words\n[e2e] could not read "),
        "{}",
        end.stderr
    );
    // A process that ended is one the runner would follow with another.
    let why = launcher
        .process_end(exit(7, ExitKind::Code(1)), String::new(), false)
        .err()
        .expect("the hang state is unknown");
    assert!(why.contains("could not read"), "{why}");
}

/// A launcher of a shell script that plays the test binary's `--list`, and its directory.
fn listing(tag: &str, body: &str, timeout: Duration) -> (TestDir, BinaryLauncher) {
    let dir = dir(tag);
    let exe = dir.join("e2e.sh");
    std::fs::write(&exe, body).expect("script");
    let launcher = BinaryLauncher::new(
        Loader::Wine(PathBuf::from("/bin/sh")),
        &exe,
        Some(&dir),
        timeout,
        Box::new(|_| {}),
    )
    .expect("launcher");
    (dir, launcher)
}

#[test]
fn a_silent_process_leaves_its_state_and_the_log_its_child_has_open() {
    let children = dir("silent-child");
    let (_dir, mut launcher) = listing(
        "silent-state",
        &format!(
            "exec 3>'{0}/workload-77.log'\necho 'last line of the child' >&3\n\
             echo 'test a::one ... ok'\nsleep 30\n",
            children.display()
        ),
        Duration::from_secs(1),
    );
    let end = launcher
        .run(None, 1, &mut |_| {})
        .expect("a silent process is an end");
    assert!(matches!(end.kind, ExitKind::TimedOut(_)));
    let state =
        std::fs::read_to_string(launcher.log_dir.join(format!("e2e-{}.stall-log", end.pid)))
            .expect("the state is kept");
    for (section, printed) in [
        ("== ps\n", "sleep 30"),
        ("== /usr/sbin/lsof ", "workload-77.log"),
        ("== /usr/bin/sample ", "Call graph:"),
    ] {
        let from = state.find(section).expect(section);
        assert!(state[from..].contains(printed), "{printed}: {state}");
    }
    assert_eq!(state.matches("== /usr/sbin/ioreg ").count(), 2, "{state}");
    assert_eq!(
        std::fs::read_to_string(launcher.log_dir.join("workload-77.layer-log"))
            .expect("the child's log is kept"),
        "last line of the child\n"
    );
    assert!(
        children.join("workload-77.log").exists(),
        "copied, since the child still writes it"
    );
}

/// How a process that prints `before`, falls silent and goes on with `after` ends.
///
/// Its record shows the deadlock, and is what the script waits for: the
/// process has half its timeout left then, however loaded the machine is.
fn end_after_a_deadlock(tag: &str, before: &str, after: &str) -> ProcessEnd {
    let body = format!("{before}until [ -e recorded ]; do sleep 0.1; done\n{after}");
    let (_dir, mut launcher) = listing(tag, &body, Duration::from_secs(8));
    let recorded = launcher.log_dir.join("recorded");
    let mut records = 0;
    let end = launcher
        .run_recorded(None, 1, &mut |_| {}, &mut |_| {
            records += 1;
            std::fs::write(&recorded, "").expect("the script's go");
            true
        })
        .expect("an end");
    assert_eq!(records, 1);
    end
}

#[test]
fn a_test_that_passes_after_the_record_ends_the_deadlock() {
    let passes = "echo 'test a::two ... ok'\n";
    let fails = "echo 'test a::one ... FAILED'\nexit 101\n";
    let end = end_after_a_deadlock("went-on", "", &format!("{passes}{fails}"));
    assert_eq!(end.kind, ExitKind::Code(101));
    assert_eq!(end.gpu_hang, None);
    // Without it the failure is the harness's, of the child it killed.
    let end = end_after_a_deadlock("child-killed", passes, fails);
    assert_eq!(end.kind, ExitKind::Code(101));
    assert_eq!(end.gpu_hang, Some(GpuHang::Deadlocked));
}

#[test]
fn a_benchmark_is_never_sampled() {
    let (_dir, launcher) = listing(
        "silent-benchmark",
        "echo 'test a::one ... ok'\nsleep 30\n",
        Duration::from_millis(500),
    );
    let mut launcher = launcher.ignored_only(true);
    let end = launcher.run(None, 1, &mut |_| {}).expect("an end");
    assert!(
        !launcher
            .log_dir
            .join(format!("e2e-{}.stall-log", end.pid))
            .exists()
    );
}

#[test]
fn a_silent_list_after_a_silent_process_fails_the_tests_that_were_running() {
    let limit = Duration::from_millis(500);
    let (_dir, mut launcher) = listing(
        "silent-twice",
        "case \"$*\" in *--list*) cp notes at-list; ls *.stderr >>at-list; \
         echo listing >&2; exec sleep 30;; esac\n\
         echo '[e2e] running a::two' >&2\n\
         echo 'test a::one ... ok'\n\
         exec sleep 30\n",
        limit,
    );
    let mut log = FiledLog {
        notes: launcher.log_dir.join("notes"),
        log: Log::default(),
    };
    let run = run_binary(&mut launcher, None, 4, false, &mut log).expect("reported, not an error");
    assert!(run.failed);
    assert_eq!(run.outcome, BinaryOutcome::Complete);
    let results: Vec<(&str, bool)> = log
        .log
        .results
        .iter()
        .map(|result| (result.name.as_str(), result.verdict == Verdict::Passed))
        .collect();
    assert_eq!(results, [("a::one", true), ("a::two", false)]);
    let notes = log.log.notes.join("\n");
    assert_eq!(
        notes.matches("the process ended with").count(),
        1,
        "{notes}"
    );
    let at_list = std::fs::read_to_string(launcher.log_dir.join("at-list")).expect("listed");
    assert!(at_list.contains("no output for 0 s"), "{at_list}");
    assert!(
        at_list.contains("in flight when it ended: a::two"),
        "{at_list}"
    );
    assert!(at_list.contains(".stderr\n"), "{at_list}");
    assert!(notes.contains("in flight when it ended: a::two"), "{notes}");
    assert!(notes.contains("--list ended with no output"), "{notes}");
    assert!(notes.contains("listing"), "{notes}");
    let kept = std::fs::read_dir(&launcher.log_dir)
        .expect("log dir")
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "stderr"))
        .count();
    assert_eq!(kept, 2, "the process's stderr and the list's");
}
