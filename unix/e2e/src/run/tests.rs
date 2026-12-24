//! The process deadlines: `/bin/sh` plays Wine, a script plays the test binary.

use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use super::{ExitKind, Loader, ProcessGroup, Watchdog, run, run_until};

const DRIVER_HANG: &str = "Caused GPU Hang Error \
    (00000003:kIOAccelCommandBufferCallbackErrorHang)";

/// A script in a fresh directory under the target dir, run as `sh <script>`.
fn script(name: &str, body: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mtld3d-e2e-run-{}-{name}", std::process::id()));
    fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join(format!("{name}.sh"));
    fs::write(&path, body).expect("script");
    path
}

fn run_script(path: &Path, timeout: Duration) -> (super::Exit, Duration, Vec<String>) {
    let mut lines = Vec::new();
    let started = Instant::now();
    let exit = run(
        &Loader::Wine(PathBuf::from("/bin/sh")),
        path,
        &[],
        &[],
        Watchdog {
            timeout,
            on_silence: &mut |_| {},
        },
        &mut |line| {
            lines.push(line.to_owned());
        },
    )
    .expect("spawn sh");
    (exit, started.elapsed(), lines)
}

#[test]
fn a_clean_exit_reports_its_code_and_stderr() {
    let path = script("clean", "echo one\necho two >&2\nexit 3\n");
    let (exit, _, lines) = run_script(&path, Duration::from_secs(5));
    assert_eq!(exit.kind, ExitKind::Code(3));
    assert_eq!(lines, ["one"]);
    assert_eq!(exit.stderr, "two\n");
    assert!(!exit.gpu_hang);
}

#[test]
fn a_gpu_hang_split_across_stderr_writes_stops_the_process() {
    let path = script(
        "gpu-hang",
        "printf 'Caused GPU Hang Error (00000003:kIOAccelCommandBuffer' >&2\n\
         sleep 0.1\n\
         printf 'CallbackErrorHang)\\n' >&2\n\
         exec sleep 30\n",
    );
    let started = Instant::now();
    let (exit, elapsed, _) = run_script(&path, Duration::from_secs(5));
    assert!(exit.gpu_hang);
    assert_eq!(exit.stderr, format!("{DRIVER_HANG}\n"));
    assert!(
        elapsed < Duration::from_secs(2),
        "took {elapsed:?}: the runner waited instead of stopping the process"
    );
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[test]
fn a_gpu_hang_racing_with_a_clean_exit_still_counts() {
    let path = script(
        "gpu-hang-clean",
        &format!("printf '%s\\n' '{DRIVER_HANG}' >&2\nexit 0\n"),
    );
    let (exit, _, _) = run_script(&path, Duration::from_secs(5));
    assert!(exit.gpu_hang);
    assert_eq!(exit.stderr, format!("{DRIVER_HANG}\n"));
}

#[test]
fn unrelated_gpu_errors_are_not_hang_reports() {
    for stderr in [
        "0000:err:d3d9: GPU hang is not what this line reports",
        "command buffer failed with Internal Error",
        "kIOAccelCommandBufferCallbackErrorNotPermitted",
    ] {
        assert!(!super::is_gpu_hang_report(stderr), "{stderr}");
    }
}

#[test]
fn a_caller_that_has_what_it_wanted_stops_the_process_at_once() {
    // The script says it is ready and would then run for half a minute; the
    // caller stops it once the line is in, long before the timeout.
    let path = script("stopped", "echo warm\necho ready\nsleep 30\n");
    let mut lines = Vec::new();
    let ready = std::cell::Cell::new(false);
    let mut asked_with = None;
    let started = Instant::now();
    let exit = run_until(
        &Loader::Wine(PathBuf::from("/bin/sh")),
        &path,
        &[],
        &[],
        Watchdog {
            timeout: Duration::from_secs(20),
            on_silence: &mut |_| {},
        },
        &mut |line| {
            ready.set(ready.get() || line == "ready");
            lines.push(line.to_owned());
        },
        &mut |pid| {
            asked_with = Some(pid);
            ready.get()
        },
    )
    .expect("spawn sh");
    assert_eq!(exit.kind, ExitKind::Stopped);
    assert_eq!(lines, ["warm", "ready"]);
    assert_eq!(asked_with, Some(exit.pid));
    assert!(!exit.gpu_hang);
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "took {:?}: the runner waited instead of stopping the process",
        started.elapsed()
    );
}

#[test]
fn a_process_that_ends_before_the_caller_is_done_reports_its_own_exit() {
    let path = script("early-end", "echo warm\nexit 4\n");
    let exit = run_until(
        &Loader::Wine(PathBuf::from("/bin/sh")),
        &path,
        &[],
        &[],
        Watchdog {
            timeout: Duration::from_secs(5),
            on_silence: &mut |_| {},
        },
        &mut |_| {},
        &mut |_| false,
    )
    .expect("spawn sh");
    assert_eq!(exit.kind, ExitKind::Code(4));
}

#[test]
fn silence_on_stdout_is_killed_after_the_timeout() {
    let path = script("silent", "echo start\nsleep 30\n");
    let timeout = Duration::from_millis(500);
    let (exit, elapsed, lines) = run_script(&path, timeout);
    assert_eq!(exit.kind, ExitKind::TimedOut(timeout));
    assert_eq!(lines, ["start"]);
    assert!(elapsed < Duration::from_secs(5), "took {elapsed:?}");
}

/// The pids a run of `body` reports as silent, and whether each still ran when it did.
fn silences(name: &str, body: &str, timeout: Duration) -> (super::Exit, Vec<(u32, bool)>) {
    let path = script(name, body);
    let mut heard = Vec::new();
    let exit = run(
        &Loader::Wine(PathBuf::from("/bin/sh")),
        &path,
        &[],
        &[],
        Watchdog {
            timeout,
            on_silence: &mut |pid| {
                let id = libc::pid_t::try_from(pid).expect("child PID fits pid_t");
                // SAFETY: signal 0 checks that the process exists and sends nothing.
                heard.push((pid, unsafe { libc::kill(id, 0) } == 0));
            },
        },
        &mut |_| {},
    )
    .expect("spawn sh");
    (exit, heard)
}

#[test]
fn a_silent_process_is_reported_once_while_it_still_runs() {
    let timeout = Duration::from_millis(600);
    let (exit, heard) = silences("silence", "echo start\nsleep 30\n", timeout);
    assert_eq!(exit.kind, ExitKind::TimedOut(timeout));
    assert_eq!(heard, [(exit.pid, true)]);
}

#[test]
fn a_line_after_a_reported_silence_lets_the_next_one_be_reported() {
    let timeout = Duration::from_secs(6);
    let (exit, heard) = silences(
        "silence-twice",
        "echo start\nsleep 3.5\necho late\nsleep 3.5\necho end\n",
        timeout,
    );
    assert_eq!(exit.kind, ExitKind::Code(0));
    assert_eq!(heard, [(exit.pid, true), (exit.pid, true)]);
}

/// What libtest prints on stdout after 60 s of a test, as a line of a script.
const WARNING: &str = "echo 'test a::one has been running for over 60 seconds'";

#[test]
fn libtests_slow_warning_does_not_put_off_the_report_of_a_silence() {
    let (exit, heard) = silences(
        "warning-in-silence",
        &format!("echo start\nsleep 2\n{WARNING}\nsleep 2\n"),
        Duration::from_secs(6),
    );
    assert_eq!(exit.kind, ExitKind::Code(0));
    assert_eq!(heard, [(exit.pid, true)]);
}

#[test]
fn libtests_slow_warning_puts_off_the_kill() {
    let path = script(
        "warning-before-kill",
        &format!("echo start\nsleep 2\n{WARNING}\nsleep 2\n"),
    );
    let (exit, _, lines) = run_script(&path, Duration::from_secs(3));
    assert_eq!(exit.kind, ExitKind::Code(0));
    assert_eq!(lines.len(), 2);
}

/// How a run of `body` ends, and its lines, when the call at 2 s of silence outlasts the 4 s.
fn run_past_a_slow_call(name: &str, body: &str) -> (ExitKind, Vec<String>) {
    let path = script(name, body);
    let mut lines = Vec::new();
    let exit = run(
        &Loader::Wine(PathBuf::from("/bin/sh")),
        &path,
        &[],
        &[],
        Watchdog {
            timeout: Duration::from_secs(4),
            on_silence: &mut |_| thread::sleep(Duration::from_secs(3)),
        },
        &mut |line| lines.push(line.to_owned()),
    )
    .expect("spawn sh");
    (exit.kind, lines)
}

#[test]
fn a_line_during_a_slow_report_of_the_silence_keeps_the_process() {
    let (kind, lines) = run_past_a_slow_call(
        "line-in-slow-call",
        "echo start\nsleep 2.5\necho late\nsleep 3.5\n",
    );
    assert_eq!(kind, ExitKind::Code(0));
    assert_eq!(lines, ["start", "late"]);
}

#[test]
fn an_end_during_a_slow_report_of_the_silence_is_the_processes_own() {
    let (kind, lines) = run_past_a_slow_call("end-in-slow-call", "echo start\nsleep 2.5\nexit 7\n");
    assert_eq!(kind, ExitKind::Code(7));
    assert_eq!(lines, ["start"]);
}

#[test]
fn a_process_that_stays_after_closing_stdout_is_reported_too() {
    let timeout = Duration::from_millis(600);
    let (exit, heard) = silences(
        "silence-closed",
        "echo last\nexec 1>&-\nexec 2>&-\nsleep 30\n",
        timeout,
    );
    assert_eq!(exit.kind, ExitKind::Hung(timeout));
    assert_eq!(heard, [(exit.pid, true)]);
}

#[test]
fn a_process_that_keeps_reporting_is_never_reported_silent() {
    let (exit, heard) = silences(
        "no-silence",
        "for i in 1 2 3 4 5; do echo $i; sleep 0.2; done\n",
        Duration::from_secs(2),
    );
    assert_eq!(exit.kind, ExitKind::Code(0));
    assert_eq!(heard, []);
}

#[test]
fn a_process_that_closes_stdout_and_never_exits_is_killed_and_reported_hung() {
    let path = script("hung", "echo last\nexec 1>&-\nexec 2>&-\nsleep 30\n");
    let timeout = Duration::from_millis(500);
    let (exit, elapsed, lines) = run_script(&path, timeout);
    assert_eq!(exit.kind, ExitKind::Hung(timeout));
    assert_eq!(lines, ["last"]);
    assert!(elapsed < Duration::from_secs(5), "took {elapsed:?}");
}

#[test]
fn a_killed_process_whose_survivor_holds_stderr_costs_the_grace_not_the_timeout() {
    // The script goes silent, so the watchdog kills its group; the perl
    // child moved itself to a group of its own first and keeps stderr open
    // past the kill, as Wine's debugger does after a crash.
    let path = script(
        "escaped",
        "echo start\necho early >&2\n(perl -e 'setpgrp(0,0); sleep 30' >/dev/null) &\nsleep 30\n",
    );
    let timeout = Duration::from_secs(2);
    let (exit, elapsed, lines) = run_script(&path, timeout);
    assert_eq!(exit.kind, ExitKind::TimedOut(timeout));
    assert_eq!(lines, ["start"]);
    assert!(
        exit.stderr.starts_with("early\n"),
        "stderr: {:?}",
        exit.stderr
    );
    assert!(
        exit.stderr.contains("stderr not collected in full"),
        "stderr: {:?}",
        exit.stderr
    );
    // One timeout for the silence, the grace for stderr, and slack; the old
    // shape paid the timeout twice.
    assert!(
        elapsed < timeout + Duration::from_secs(2),
        "took {elapsed:?}"
    );
}

#[test]
fn a_descendant_holding_stderr_does_not_park_the_run() {
    // The script exits at once; its background child keeps stderr open.
    let path = script("holder", "echo done\n(sleep 30 >/dev/null) &\nexit 0\n");
    let timeout = Duration::from_millis(500);
    let (exit, elapsed, lines) = run_script(&path, timeout);
    assert_eq!(exit.kind, ExitKind::Code(0));
    assert_eq!(lines, ["done"]);
    assert!(
        exit.stderr.contains("stderr not collected in full"),
        "stderr: {:?}",
        exit.stderr
    );
    assert!(elapsed < Duration::from_secs(5), "took {elapsed:?}");
}

#[test]
fn observing_a_killed_leader_stops_a_descendant_missed_by_the_first_signal() {
    let path = script("missed-child", "sleep 30 &\necho ready\nwait\n");
    let mut child = Command::new("/bin/sh")
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .spawn()
        .expect("spawn group leader");
    let mut ready = String::new();
    BufReader::new(child.stdout.take().expect("stdout piped"))
        .read_line(&mut ready)
        .expect("read readiness");
    assert_eq!(ready, "ready\n");
    // The child exists before the parent is killed. Signalling only the
    // leader models a group signal whose snapshot missed the new child,
    // without requiring the signal to race a particular fork instruction.
    child.kill().expect("kill group leader");
    let pid = child.id();
    let mut stderr = child.stderr.take().expect("stderr piped");
    let mut group = ProcessGroup::new(child);
    group.wait_killed().expect("observe group leader");
    assert_waitable(pid);
    let (closed, eof) = mpsc::channel();
    let reader = thread::spawn(move || {
        let mut bytes = Vec::new();
        closed
            .send(stderr.read_to_end(&mut bytes))
            .expect("report EOF");
    });
    let collected = eof.recv_timeout(Duration::from_secs(1));
    // Clean up the fixture even when the assertion below fails.
    group.kill().expect("clean up group");
    reader.join().expect("stderr reader");
    assert_waitable(pid);
    let status = group.reap().expect("reap group leader");
    assert!(!status.success());
    assert!(
        collected.is_ok(),
        "descendant kept stderr open: {collected:?}"
    );
    assert_eq!(collected.expect("EOF delivered").expect("read stderr"), 0);
}

#[test]
fn observing_a_clean_exit_keeps_the_leader_waitable() {
    let child = Command::new("/bin/sh")
        .args(["-c", "exit 7"])
        .process_group(0)
        .spawn()
        .expect("spawn group leader");
    let pid = child.id();
    let mut group = ProcessGroup::new(child);
    let gpu_hang = std::sync::atomic::AtomicBool::new(false);
    let observed = super::wait_bounded(&mut group, Duration::from_secs(2), &gpu_hang, &mut |_| {})
        .expect("observe group leader");
    assert!(matches!(observed, super::Wait::Exited));
    assert_waitable(pid);
    assert!(
        group
            .observe_exit(libc::WNOHANG)
            .expect("observe exit again")
    );
    assert_waitable(pid);
    super::resolve_group_signal_error(
        std::io::Error::from_raw_os_error(libc::EPERM),
        Duration::ZERO,
        || group.observe_exit(libc::WNOHANG),
    )
    .expect("EPERM accepts an already waitable leader");
    group
        .wait_killed()
        .expect("signal after observing clean exit");
    assert_waitable(pid);
    group.kill().expect("final signal before reap");
    assert_waitable(pid);
    let status = group.reap().expect("reap group leader");
    assert_eq!(status.code(), Some(7));
    assert_reaped(pid);
}

#[test]
fn a_killed_leader_stays_waitable_until_the_final_signal() {
    let child = Command::new("/bin/sleep")
        .arg("30")
        .process_group(0)
        .spawn()
        .expect("spawn group leader");
    let pid = child.id();
    let mut group = ProcessGroup::new(child);
    assert!(
        !group
            .observe_exit(libc::WNOHANG)
            .expect("observe running child")
    );
    group.kill().expect("first group signal");
    group.wait_killed().expect("observe exit and signal again");
    assert_waitable(pid);
    assert!(
        group
            .observe_exit(libc::WNOHANG)
            .expect("observe exit again")
    );
    group.kill().expect("final group signal");
    assert_waitable(pid);
    let status = group.reap().expect("reap group leader");
    assert!(!status.success());
    assert_reaped(pid);
}

#[test]
fn losing_the_waitable_child_disables_group_signals() {
    let mut child = Command::new("/bin/sh")
        .args(["-c", "exit 0"])
        .process_group(0)
        .spawn()
        .expect("spawn group leader");
    // Model an external waiter consuming the child, without reusing any ID.
    child.wait().expect("external reap");
    let mut group = ProcessGroup::new(child);
    let error = super::resolve_group_signal_error(
        std::io::Error::from_raw_os_error(libc::EPERM),
        Duration::from_mins(1),
        || group.observe_exit(libc::WNOHANG),
    )
    .expect_err("EPERM observation must revoke ownership after external reap");
    assert_eq!(error.raw_os_error(), Some(libc::ECHILD));
    assert!(group.child.is_none());
    let error = group.kill().expect_err("ownership stays revoked");
    assert_eq!(error.raw_os_error(), Some(libc::ECHILD));
    let error = group
        .signal_group()
        .expect_err("no signal without ownership");
    assert_eq!(error.raw_os_error(), Some(libc::ECHILD));
}

#[test]
fn dropping_an_unfinished_group_stops_and_reaps_its_leader() {
    let child = Command::new("/bin/sleep")
        .arg("30")
        .process_group(0)
        .spawn()
        .expect("spawn group leader");
    let pid = child.id();
    drop(ProcessGroup::new(child));
    assert_reaped(pid);
}

#[test]
fn an_unexpected_wait_error_retains_ownership_for_cleanup() {
    let child = Command::new("/bin/sleep")
        .arg("30")
        .process_group(0)
        .spawn()
        .expect("spawn group leader");
    let pid = child.id();
    let mut group = ProcessGroup::new(child);
    let error = group
        .observe_exit(libc::c_int::MAX)
        .expect_err("invalid wait options");
    assert_eq!(error.raw_os_error(), Some(libc::EINVAL));
    assert!(group.child.is_some());
    drop(group);
    assert_reaped(pid);
}

#[test]
fn a_group_permission_error_waits_for_delayed_exit_observation() {
    let mut observations = [false, false, true].into_iter();
    super::resolve_group_signal_error(
        std::io::Error::from_raw_os_error(libc::EPERM),
        Duration::from_mins(1),
        || Ok(observations.next().expect("stop observing once exited")),
    )
    .expect("an exiting leader becomes waitable after EPERM");
    assert_eq!(observations.next(), None);
}

#[test]
fn a_group_permission_error_survives_the_exit_observation_deadline() {
    let mut observations = 0;
    let error = super::resolve_group_signal_error(
        std::io::Error::from_raw_os_error(libc::EPERM),
        Duration::ZERO,
        || {
            observations += 1;
            Ok(false)
        },
    )
    .expect_err("a still-running leader does not excuse EPERM");
    assert_eq!(error.raw_os_error(), Some(libc::EPERM));
    assert_eq!(observations, 1);
}

#[test]
fn a_group_permission_error_propagates_wait_errors_without_retrying() {
    for errno in [libc::ECHILD, libc::EIO] {
        let mut observations = 0;
        let error = super::resolve_group_signal_error(
            std::io::Error::from_raw_os_error(libc::EPERM),
            Duration::from_mins(1),
            || {
                observations += 1;
                if observations == 1 {
                    Ok(false)
                } else {
                    Err(std::io::Error::from_raw_os_error(errno))
                }
            },
        )
        .expect_err("wait errors must propagate");
        assert_eq!(error.raw_os_error(), Some(errno));
        assert_eq!(observations, 2);
    }
}

#[test]
fn other_group_signal_errors_do_not_observe_exit() {
    for errno in [libc::EINVAL, libc::EACCES, libc::EINTR] {
        let error = super::resolve_group_signal_error(
            std::io::Error::from_raw_os_error(errno),
            Duration::from_mins(1),
            || panic!("only EPERM needs exit observation"),
        )
        .expect_err("unrelated signal errors must propagate immediately");
        assert_eq!(error.raw_os_error(), Some(errno));
    }
    super::resolve_group_signal_error(
        std::io::Error::from_raw_os_error(libc::ESRCH),
        Duration::from_mins(1),
        || panic!("an absent group needs no exit observation"),
    )
    .expect("ESRCH still accepts an absent group");
}

fn assert_waitable(pid: u32) {
    let info = observe_fixture(pid).expect("exit observation must not reap the leader");
    assert_eq!(info.si_pid.unsigned_abs(), pid);
}

fn assert_reaped(pid: u32) {
    match observe_fixture(pid) {
        Ok(_) => panic!("final reap left a waitable child"),
        Err(error) => assert_eq!(error.raw_os_error(), Some(libc::ECHILD)),
    }
}

fn wait_for_waitable_fixture(pid: u32, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        match observe_fixture(pid) {
            Ok(info) if info.si_pid == 0 => {}
            Ok(info) => {
                assert_eq!(info.si_pid.unsigned_abs(), pid);
                return;
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => panic!("observe finite child: {error}"),
        }
        assert!(
            Instant::now() < deadline,
            "finite fixture child {pid} did not become waitable"
        );
        thread::sleep(Duration::from_millis(10));
    }
}

fn create_fixture_phase(path: &Path, contents: &str) {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .expect("create fixture phase");
    file.write_all(contents.as_bytes())
        .expect("write fixture phase");
}

fn wait_for_fixture_phase(path: &Path, expected: &str, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        match fs::read_to_string(path) {
            Ok(contents) if contents == expected => return,
            Ok(contents) if contents.is_empty() => {}
            Ok(contents) => panic!("unexpected fixture phase {contents:?}"),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => panic!("read fixture phase: {error}"),
        }
        assert!(
            Instant::now() < deadline,
            "fixture phase {} did not arrive",
            path.display()
        );
        thread::sleep(Duration::from_millis(10));
    }
}

fn observe_fixture(pid: u32) -> std::io::Result<libc::siginfo_t> {
    // SAFETY: siginfo_t contains integers and raw pointers, all valid when zeroed.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    // SAFETY: info is writable and P_PID selects only this fixture's direct child.
    let result = unsafe {
        libc::waitid(
            libc::P_PID,
            pid,
            &raw mut info,
            libc::WEXITED | libc::WNOWAIT | libc::WNOHANG,
        )
    };
    if result == 0 {
        Ok(info)
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// Private syscall substitutions, never exposed by the runner CLI.
pub struct Faults {
    pub signal: Option<i32>,
    pub wait: Option<i32>,
    pub wait_interruptions: u8,
    pub reap_interruptions: u8,
    pub reap: Option<i32>,
}

impl Faults {
    pub const fn new() -> Self {
        Self {
            signal: None,
            wait: None,
            wait_interruptions: 0,
            reap_interruptions: 0,
            reap: None,
        }
    }
}

/// Collect a script whose group no signal reaches, so the kill leaves a process that does not exit.
fn collect_unsignalable(name: &str, body: &str) -> (super::Exit, Vec<String>) {
    let child = Command::new("/bin/sh")
        .arg(script(name, body))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .spawn()
        .expect("spawn group leader");
    let pid = libc::pid_t::try_from(child.id()).expect("child PID fits pid_t");
    let mut group = ProcessGroup::new(child);
    group.faults.signal = Some(libc::EPERM);
    let mut lines = Vec::new();
    let exit = super::collect(
        group,
        Watchdog {
            timeout: Duration::from_millis(500),
            on_silence: &mut |_| {},
        },
        &mut |line| lines.push(line.to_owned()),
        &mut |_| false,
        |reader| thread::Builder::new().spawn(reader),
    );
    // SAFETY: the runner gave up on the child without reaping it, so the PID
    // still names this fixture's own group.
    assert_eq!(unsafe { libc::kill(-pid, libc::SIGKILL) }, 0);
    let mut status = 0;
    // SAFETY: status is writable and pid selects only this fixture's child.
    assert_eq!(unsafe { libc::waitpid(pid, &raw mut status, 0) }, pid);
    (
        exit.expect("an unreaped process is an end of its own"),
        lines,
    )
}

#[test]
fn the_ps_listing_keeps_the_process_its_children_and_its_group() {
    let listing = "  PID  PPID  PGID STAT  ELAPSED COMMAND\n\
                    1     0     1 Ss   10:00 /sbin/launchd\n\
                    42    7    42 ?E   00:30 wine a.exe\n\
                    43   42    42 S    00:30 child\n\
                    44    1    42 S    00:30 adopted\n\
                    421   1   421 S    00:30 other\n";
    let rows = super::session_rows(listing, 42);
    let kept: Vec<&str> = rows
        .lines()
        .map(|row| row.split_whitespace().last().expect("a column"))
        .collect();
    assert_eq!(kept, ["COMMAND", "a.exe", "child", "adopted"]);
}

#[test]
fn an_unreaped_process_keeps_its_lines_stderr_and_kill_reason() {
    let (exit, lines) = collect_unsignalable(
        "unreaped",
        "echo 'test a ... ok'\necho '[e2e] running b' >&2\nexec sleep 30\n",
    );
    assert_eq!(lines, ["test a ... ok"]);
    assert_eq!(exit.stderr.lines().next(), Some("[e2e] running b"));
    assert!(!exit.gpu_hang);
    assert_eq!(
        exit.kind.describe(),
        "no output for 0 s, and the process did not exit"
    );
}

#[test]
fn an_unreaped_process_with_a_reported_hang_keeps_the_hang() {
    let (exit, lines) = collect_unsignalable(
        "unreaped-hang",
        &format!(
            "echo 'test a ... ok'\nsleep 0.1\nprintf '%s\\n' '{DRIVER_HANG}' >&2\nexec sleep 30\n"
        ),
    );
    assert_eq!(lines, ["test a ... ok"]);
    assert_eq!(exit.stderr.lines().next(), Some(DRIVER_HANG));
    assert!(exit.gpu_hang);
    assert_eq!(
        exit.kind.describe(),
        "the driver's GPU-hang report, and the process did not exit"
    );
}

#[test]
fn an_unreaped_process_keeps_output_without_a_newline() {
    let (exit, lines) = collect_unsignalable(
        "unreaped-partial",
        "printf 'test a ... ok\\ntest b ... '\nprintf 'whole\\ntail' >&2\nexec sleep 30\n",
    );
    assert_eq!(lines, ["test a ... ok", "test b ... "]);
    let stderr: Vec<&str> = exit.stderr.lines().collect();
    assert_eq!(stderr[..2], ["whole", "tail"], "{stderr:?}");
}

#[test]
fn a_hang_report_in_an_unterminated_line_split_across_writes_is_seen() {
    let (exit, _) = collect_unsignalable(
        "unreaped-partial-hang",
        "printf 'kIOAccelCommandBuffer' >&2\nsleep 0.1\n\
         printf 'CallbackErrorHang' >&2\nexec sleep 30\n",
    );
    assert!(exit.gpu_hang);
    assert!(
        exit.stderr
            .starts_with("kIOAccelCommandBufferCallbackErrorHang"),
        "{:?}",
        exit.stderr
    );
}

/// Invoked only by the parent test, so fatal cleanup cannot end the test runner.
#[test]
fn fatal_cleanup_fixture() {
    let Ok(directory) = std::env::var("E2E_CLEANUP_FIXTURE") else {
        return;
    };
    let mode = std::env::var("E2E_CLEANUP_MODE").expect("fixture mode");
    let adoption = Path::new(&directory).join("adoption");
    let child = Command::new("/usr/bin/perl")
        .args([
            "-e",
            "select undef,undef,undef,$ARGV[1]; open my $f, '>', $ARGV[0] or die $!; print $f qq($$ ),getppid(); close $f;",
        ])
        .arg(adoption)
        .arg(if mode.starts_with("reap-") { "0.2" } else { "3" })
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .spawn()
        .expect("spawn finite owned child");
    fs::write(Path::new(&directory).join("pid"), child.id().to_string()).expect("record child");
    let mut group = ProcessGroup::new(child);
    if mode.starts_with("reap-") {
        let pid = group.child.as_ref().expect("owned child").id();
        wait_for_waitable_fixture(pid, Duration::from_secs(3));
        create_fixture_phase(&Path::new(&directory).join("ready"), "waitable");
        wait_for_fixture_phase(
            &Path::new(&directory).join("go"),
            "start cleanup",
            Duration::from_secs(3),
        );
    }
    group.cleanup_deadline = Some(Instant::now() + Duration::from_millis(100));
    group.faults.signal = Some(libc::EPERM);
    match mode.as_str() {
        "drop" => drop(group),
        "kill" => {
            let error = group.kill().expect_err("injected signal denial");
            eprintln!("initial kill: {error}");
            drop(group);
        }
        "wait" => {
            group.faults.wait = Some(libc::EIO);
            drop(group);
        }
        "interrupt" => {
            group.faults.wait = Some(libc::EINTR);
            drop(group);
        }
        "reap-error" | "reap-interrupt" => {
            let (errno, fault_name) = if mode == "reap-error" {
                (libc::EIO, "EIO")
            } else {
                (libc::EINTR, "EINTR")
            };
            group.faults.reap = Some(errno);
            assert_waitable(group.child.as_ref().expect("owned child").id());
            create_fixture_phase(&Path::new(&directory).join("fault"), fault_name);
            eprintln!("[fixture] consuming reap fault armed: {fault_name}");
            let error = group.reap().expect_err("injected consuming wait failure");
            eprintln!("initial reap: {error}");
            drop(group);
        }
        "reap" => {
            group.faults.reap = Some(libc::EIO);
            let error = group.reap().expect_err("live child cannot be reaped");
            eprintln!("initial reap: {error}");
            drop(group);
        }
        "spawn" => {
            let error = super::collect(
                group,
                Watchdog {
                    timeout: Duration::from_millis(10),
                    on_silence: &mut |_| {},
                },
                &mut |_| {},
                &mut |_| false,
                |_| Err(std::io::Error::from_raw_os_error(libc::EAGAIN)),
            )
            .err();
            panic!("reader spawn returned after failed cleanup: {error:?}");
        }
        _ => panic!("unknown fixture mode"),
    }
}

#[test]
fn persistent_signal_denial_ends_the_runner_and_transfers_reaping_to_the_os() {
    check_fatal_cleanup("drop");
}

#[test]
fn failed_kill_does_not_restart_the_cleanup_budget() {
    check_fatal_cleanup("kill");
}

#[test]
fn persistent_wait_errors_do_not_block_cleanup() {
    check_fatal_cleanup("wait");
}

#[test]
fn interrupted_waits_do_not_restart_the_cleanup_budget() {
    check_fatal_cleanup("interrupt");
}

#[test]
fn consuming_reap_cannot_wait_for_a_live_unsignalable_child() {
    check_fatal_cleanup("reap");
}

#[test]
fn reader_spawn_failure_keeps_a_live_child_owned_until_fatal_exit() {
    check_fatal_cleanup("spawn");
}

fn check_fatal_cleanup(mode: &str) {
    let path = script(&format!("fatal-{mode}"), "");
    let directory = path.parent().expect("fixture directory");
    for name in ["pid", "adoption", "ready", "go", "fault"] {
        match fs::remove_file(directory.join(name)) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => panic!("reset fixture: {error}"),
        }
    }
    let started = Instant::now();
    let mut fixture = Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "run::tests::fatal_cleanup_fixture",
            "--nocapture",
        ])
        .env("E2E_CLEANUP_FIXTURE", directory)
        .env("E2E_CLEANUP_MODE", mode)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .process_group(0)
        .spawn()
        .expect("spawn fixture runner");
    let mut setup_elapsed = None;
    let mut cleanup_started = None;
    let mut status = None;
    if mode.starts_with("reap-") {
        let ready = directory.join("ready");
        let setup_deadline = Instant::now() + Duration::from_secs(6);
        loop {
            match fs::read_to_string(&ready) {
                Ok(contents) if contents == "waitable" => {
                    setup_elapsed = Some(started.elapsed());
                    cleanup_started = Some(Instant::now());
                    create_fixture_phase(&directory.join("go"), "start cleanup");
                    break;
                }
                Ok(contents) if contents.is_empty() => {}
                Ok(contents) => panic!("unexpected fixture readiness {contents:?}"),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => panic!("read fixture readiness: {error}"),
            }
            if let Some(exit) = fixture.try_wait().expect("poll fixture setup") {
                status = Some(exit);
                break;
            }
            if Instant::now() >= setup_deadline {
                fixture.kill().expect("stop fixture missing setup phase");
                status = Some(fixture.wait().expect("reap fixture missing setup phase"));
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
    let status = status.unwrap_or_else(|| {
        loop {
            if let Some(status) = fixture.try_wait().expect("poll fixture runner") {
                break status;
            }
            if started.elapsed() > Duration::from_secs(6) {
                fixture.kill().expect("stop owned fixture runner");
                break fixture.wait().expect("reap owned fixture runner");
            }
            thread::sleep(Duration::from_millis(10));
        }
    });
    let cleanup_elapsed = cleanup_started.map(|cleanup| cleanup.elapsed());
    let elapsed = started.elapsed();
    let mut stderr = String::new();
    fixture
        .stderr
        .take()
        .expect("stderr pipe")
        .read_to_string(&mut stderr)
        .expect("read diagnostic");
    let pid: i32 = fs::read_to_string(directory.join("pid"))
        .expect("child identity")
        .parse()
        .expect("pid");
    // The finite child requires no signal after the runner exits. Observe both
    // its adoption report and its disappearance before retiring this fixture.
    let deadline = Instant::now() + Duration::from_secs(6);
    loop {
        // SAFETY: signal zero only queries existence; no process is signalled.
        let present = unsafe { libc::kill(pid, 0) };
        if present == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "finite fixture child {pid} did not retire"
        );
        thread::sleep(Duration::from_millis(10));
    }
    // SAFETY: signal zero queries group existence without signalling a member.
    assert_eq!(unsafe { libc::kill(-pid, 0) }, -1, "fixture group remains");
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::ESRCH)
    );
    let adoption = fs::read_to_string(directory.join("adoption")).expect("child adoption report");
    eprintln!("{mode}: runner {status} after {elapsed:?}; child {pid} and group retired");
    assert_eq!(status.code(), Some(2), "{mode}: {status}; {stderr}");
    assert!(
        stderr.contains(&format!("fatal cleanup for process {pid}")),
        "{stderr}"
    );
    assert!(stderr.contains("a survivor may remain"), "{stderr}");
    if mode.starts_with("reap-") {
        let setup_elapsed = setup_elapsed.expect("fixture reached waitable setup phase");
        let cleanup_elapsed = cleanup_elapsed.expect("fixture entered cleanup phase");
        assert!(
            setup_elapsed < Duration::from_secs(6),
            "{mode}: setup took {setup_elapsed:?}; {stderr}"
        );
        assert!(
            setup_elapsed > Duration::from_millis(100),
            "{mode}: setup did not exceed cleanup budget: {setup_elapsed:?}"
        );
        assert!(
            cleanup_elapsed < Duration::from_secs(1),
            "{mode}: cleanup took {cleanup_elapsed:?}; {stderr}"
        );
        let expected_fault = if mode == "reap-error" { "EIO" } else { "EINTR" };
        assert_eq!(
            fs::read_to_string(directory.join("fault")).expect("intended reap fault phase"),
            expected_fault
        );
        assert!(
            stderr.contains(&format!(
                "[fixture] consuming reap fault armed: {expected_fault}"
            )),
            "{stderr}"
        );
        let expected_failure = if mode == "reap-error" {
            format!("fatal cleanup for process {pid}: Input/output error")
        } else {
            format!("fatal cleanup for process {pid}: process cleanup deadline expired")
        };
        assert!(stderr.contains(&expected_failure), "{stderr}");
        eprintln!(
            "{mode}: setup {setup_elapsed:?}; cleanup {cleanup_elapsed:?}; fault {expected_fault}"
        );
    } else {
        assert!(
            elapsed < Duration::from_secs(1),
            "{mode}: took {elapsed:?}; {stderr}"
        );
    }
    if !mode.starts_with("reap-") {
        assert_eq!(
            adoption,
            format!("{pid} 1"),
            "child was not adopted by launchd"
        );
    }
    if mode == "spawn" {
        assert!(stderr.contains("start stdout reader"), "{stderr}");
        assert!(
            stderr.contains(&std::io::Error::from_raw_os_error(libc::EAGAIN).to_string()),
            "{stderr}"
        );
    }
    if mode == "wait" || mode == "reap-error" {
        assert!(stderr.contains("Input/output error"), "{stderr}");
    }
    eprintln!("{mode}: infrastructure exit in {elapsed:?}; child {pid} and group retired");
}

#[test]
fn failure_to_start_either_reader_stops_and_reaps_the_owned_child() {
    for fail_at in [0, 1] {
        let child = Command::new("/bin/sleep")
            .arg("30")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .spawn()
            .expect("spawn owned child");
        let pid = child.id();
        let mut starts = 0;
        let mut readers = Vec::new();
        let error = super::collect(
            ProcessGroup::new(child),
            Watchdog {
                timeout: Duration::from_secs(1),
                on_silence: &mut |_| {},
            },
            &mut |_| {},
            &mut |_| false,
            |reader| {
                if starts == fail_at {
                    Err(std::io::Error::from_raw_os_error(libc::EAGAIN))
                } else {
                    starts += 1;
                    let handle = thread::Builder::new().spawn(reader)?;
                    // collect intentionally detaches the handle. This watcher is
                    // owned by the test and verifies the started reader completes.
                    let (done, completed) = mpsc::channel();
                    readers.push(completed);
                    thread::Builder::new().spawn(move || {
                        handle.join().expect("reader");
                        done.send(()).expect("report reader completion");
                    })
                }
            },
        )
        .err()
        .expect("reader spawn fails");
        assert!(
            error.contains(if fail_at == 0 {
                "stdout reader"
            } else {
                "stderr reader"
            }),
            "{error}"
        );
        assert_reaped(pid);
        for reader in readers {
            reader
                .recv_timeout(Duration::from_secs(1))
                .expect("started reader retired");
        }
    }
}

#[test]
fn a_persistent_consuming_wait_error_ends_the_cli_without_releasing_ownership() {
    check_fatal_cleanup("reap-error");
}

#[test]
fn consuming_wait_echild_revokes_ownership_without_another_group_signal() {
    let mut child = Command::new("/bin/sh")
        .args(["-c", "exit 0"])
        .process_group(0)
        .spawn()
        .expect("spawn child");
    let pid = child.id();
    child.wait().expect("external reap");
    let mut group = ProcessGroup::new(child);
    let error = group
        .try_reap()
        .expect_err("external waiter consumed status");
    assert_eq!(error.raw_os_error(), Some(libc::ECHILD));
    assert!(group.child.is_none());
    assert_eq!(
        group
            .signal_group()
            .expect_err("signals revoked")
            .raw_os_error(),
        Some(libc::ECHILD)
    );
    assert_reaped(pid);
}

#[test]
fn a_consuming_wait_interruption_retains_the_child_and_the_deadline() {
    let child = Command::new("/bin/sh")
        .args(["-c", "exit 0"])
        .process_group(0)
        .spawn()
        .expect("spawn child");
    let pid = child.id();
    let mut group = ProcessGroup::new(child);
    group.wait_killed().expect("observe exit");
    let deadline = group.cleanup_deadline;
    group.faults.reap = Some(libc::EINTR);
    let error = group
        .try_reap()
        .expect_err("injected interrupted consuming wait");
    assert_eq!(error.raw_os_error(), Some(libc::EINTR));
    assert_waitable(pid);
    assert_eq!(group.cleanup_deadline, deadline);
    group.faults.reap = None;
    group.reap().expect("final signal then reap");
    assert_reaped(pid);
}

#[test]
fn stderr_chunks_do_not_restart_the_drain_deadline() {
    let (sender, chunks) = mpsc::channel();
    let producer = thread::spawn(move || {
        for _ in 0..100 {
            if sender.send(b"still alive\n".to_vec()).is_err() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
    });
    let started = Instant::now();
    let stderr = super::drain(&chunks, Duration::from_millis(30));
    let elapsed = started.elapsed();
    drop(chunks);
    producer.join().expect("producer retired");
    assert!(!stderr.complete);
    assert!(stderr.text.starts_with("still alive"));
    assert!(elapsed < Duration::from_millis(500), "took {elapsed:?}");
}

#[test]
fn transient_wait_interruptions_preserve_successful_wait_kill_and_reap() {
    let child = Command::new("/bin/sh")
        .args(["-c", "exit 7"])
        .process_group(0)
        .spawn()
        .expect("spawn finite child");
    let pid = child.id();
    let mut group = ProcessGroup::new(child);
    group.faults.wait_interruptions = 1;
    let result = super::wait_bounded(
        &mut group,
        Duration::from_secs(1),
        &std::sync::atomic::AtomicBool::new(false),
        &mut |_| {},
    )
    .expect("normal wait retries an interruption");
    assert!(matches!(result, super::Wait::Exited));
    assert_eq!(group.faults.wait_interruptions, 0);
    assert_waitable(pid);
    group.faults.wait_interruptions = 1;
    group.kill().expect("kill retries an interruption");
    assert_eq!(group.faults.wait_interruptions, 0);
    group.faults.reap_interruptions = 1;
    assert_eq!(
        group.reap().expect("reap retries an interruption").code(),
        Some(7)
    );
    assert_reaped(pid);
}

#[test]
fn permission_grace_retries_interrupted_observation_without_resetting_time() {
    let mut observations = 0;
    super::resolve_group_signal_error(
        std::io::Error::from_raw_os_error(libc::EPERM),
        Duration::from_secs(1),
        || {
            observations += 1;
            if observations == 1 {
                Err(std::io::Error::from_raw_os_error(libc::EINTR))
            } else {
                Ok(true)
            }
        },
    )
    .expect("transient interrupted observation");
    assert_eq!(observations, 2);
    let started = Instant::now();
    let error = super::resolve_group_signal_error(
        std::io::Error::from_raw_os_error(libc::EPERM),
        Duration::from_millis(20),
        || Err(std::io::Error::from_raw_os_error(libc::EINTR)),
    )
    .expect_err("persistent interruptions expire with original denial");
    assert_eq!(error.raw_os_error(), Some(libc::EPERM));
    assert!(started.elapsed() < Duration::from_secs(1));
}

#[test]
fn persistent_consuming_wait_interruptions_expire_with_the_original_deadline() {
    check_fatal_cleanup("reap-interrupt");
}

#[test]
fn a_direct_loader_starts_the_executable_itself_with_its_arguments() {
    // An executable script, started with no loader in front of it: its first
    // argument is the first one the caller passed, not its own path.
    let path = script("direct", "#!/bin/sh\necho \"first=$1\"\nexit 3\n");
    let mut permissions = fs::metadata(&path).expect("script metadata").permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut permissions, 0o755);
    fs::set_permissions(&path, permissions).expect("make the script executable");
    let mut lines = Vec::new();
    let exit = run(
        &Loader::Direct,
        &path,
        &["--list".to_owned()],
        &[],
        Watchdog {
            timeout: Duration::from_secs(5),
            on_silence: &mut |_| {},
        },
        &mut |line| lines.push(line.to_owned()),
    )
    .expect("spawn the script");
    assert_eq!(lines, ["first=--list"]);
    assert_eq!(exit.kind, ExitKind::Code(3));
}

#[test]
fn a_wine_loader_takes_the_executable_as_its_first_argument() {
    let path = script("through-loader", "echo \"script=$0 first=$1\"\n");
    let mut lines = Vec::new();
    let exit = run(
        &Loader::Wine(PathBuf::from("/bin/sh")),
        &path,
        &["--list".to_owned()],
        &[],
        Watchdog {
            timeout: Duration::from_secs(5),
            on_silence: &mut |_| {},
        },
        &mut |line| lines.push(line.to_owned()),
    )
    .expect("spawn sh");
    assert_eq!(lines, [format!("script={} first=--list", path.display())]);
    assert_eq!(exit.kind, ExitKind::Code(0));
}
