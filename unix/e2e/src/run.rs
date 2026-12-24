//! Spawn one test process, under Wine or directly, and stream what it prints.
//!
//! A [`Loader`] says how: a PE test executable is started by the Wine
//! loader, a native one by itself.
//!
//! stdout is handed back line by line as it arrives, because the tests of
//! the whole suite run in one process and a report has to show progress
//! while they run, and because a process that stops reporting is the only
//! sign of a hung test: the watchdog kills it once no line has arrived for
//! the caller's timeout, and tells the caller at half of it, while the
//! process and its children can still be looked at. stderr is collected as
//! it arrives too, but handed back whole once the process has ended; it
//! carries the panic reports, Wine's own diagnostics, and the driver report
//! that stops a process as soon as it says the GPU hung.
//!
//! The same timeout bounds a process that closes stdout and then never
//! exits: it is killed once the timeout passes with no exit. What comes
//! after the process is gone gets only a short grace: a descendant that
//! still holds stderr (Wine's debugger walking a crashed process's DWARF is
//! one) has nothing of the test's left to say, so the run drains what has
//! arrived, kills the group once more and moves on, rather than paying the
//! timeout a second time for an end of stderr that may never come. The
//! child runs in a process group of its own so the kill takes every process
//! Wine forked under it, and never the wineserver the caller booted for the
//! whole run, which belongs to the caller's group.
//!
//! A killed process can fail to exit: a thread in a kernel wait that SIGKILL
//! does not interrupt, or a teardown that never ends. Such a process is an
//! end of its own ([`ExitKind::Unreaped`]): the caller gets everything it
//! delivered and reports it, starts no further process, and leaves the
//! process for the OS to adopt once the runner exits.

use std::{
    io::Read,
    os::unix::process::{CommandExt, ExitStatusExt},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use crate::{libtest::is_slow_warning, tool};

/// How a test executable is started.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Loader {
    /// Through the Wine loader at this path, which takes the executable as its first argument.
    Wine(PathBuf),
    /// By itself: a native executable.
    Direct,
}

impl Loader {
    /// The command that starts `exe`, before its own arguments.
    fn command(&self, exe: &Path) -> Command {
        match self {
            Self::Wine(wine) => {
                let mut command = Command::new(wine);
                command.arg(exe);
                command
            }
            Self::Direct => Command::new(exe),
        }
    }

    /// How a report names the start of `exe`: `<wine> <exe>`, or `<exe>`.
    fn describe(&self, exe: &Path) -> String {
        match self {
            Self::Wine(wine) => format!("{} {}", wine.display(), exe.display()),
            Self::Direct => exe.display().to_string(),
        }
    }
}

/// How a process ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitKind {
    /// It exited on its own with this code.
    Code(i32),
    /// The kernel ended it with this signal.
    Signal(i32),
    /// The watchdog killed it after this long without a line on stdout.
    TimedOut(Duration),
    /// It closed stdout and was killed after this long without exiting.
    Hung(Duration),
    /// The caller ended it: the process had given it what it was run for.
    Stopped,
    /// It was still not reaped when the cleanup budget ran out.
    Unreaped(Cause),
}

/// What the runner was doing with a process whose exit it then could not establish.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cause {
    /// The watchdog killed it after this long without a line on stdout.
    Silent(Duration),
    /// It was killed this long after closing stdout without exiting.
    NoExit(Duration),
    /// It was killed on the driver's GPU-hang report.
    GpuHang,
    /// The caller had what it ran the process for.
    Stopped,
    /// Nothing had killed it: its exit was seen and it could not be reaped.
    Ended,
}

impl ExitKind {
    /// The reason in a report: `exit code 5`, `signal 11`, `no output for 60 s`.
    #[must_use]
    pub fn describe(self) -> String {
        match self {
            Self::Code(code) => format!("exit code {code}"),
            Self::Signal(signal) => format!("signal {signal}"),
            Self::TimedOut(after) => format!("no output for {} s", after.as_secs()),
            Self::Hung(after) => {
                format!("no exit for {} s after its last line", after.as_secs())
            }
            Self::Stopped => "stopped by the runner".to_owned(),
            Self::Unreaped(cause) => {
                let cause = match cause {
                    Cause::Silent(after) => Self::TimedOut(after).describe(),
                    Cause::NoExit(after) => Self::Hung(after).describe(),
                    Cause::GpuHang => "the driver's GPU-hang report".to_owned(),
                    Cause::Stopped => Self::Stopped.describe(),
                    Cause::Ended => "the end of its run".to_owned(),
                };
                format!("{cause}, and the process did not exit")
            }
        }
    }
}

/// A process's end: its pid, how it ended, and everything it wrote to stderr.
pub struct Exit {
    pub pid: u32,
    pub kind: ExitKind,
    pub stderr: String,
    /// The driver reported a GPU hang before this process ended.
    pub gpu_hang: bool,
}

/// Whether output reports one of the driver's hung-GPU codes.
pub fn is_gpu_hang_report(text: &str) -> bool {
    GPU_HANG_MARKERS.iter().any(|marker| text.contains(marker))
}

/// The driver's codes for a hung GPU.
///
/// The conformance runner keeps the same two markers. The runners are
/// separate binaries with no runner-support crate between them, while
/// `mtld3d-shared` is the runtime's wire-format crate.
const GPU_HANG_MARKERS: [&str; 2] = [
    "kIOAccelCommandBufferCallbackErrorHang",
    "kIOAccelCommandBufferCallbackErrorSubmissionsIgnored",
];

/// How often the bounded wait for the process's exit looks again.
const EXIT_POLL: Duration = Duration::from_millis(20);

/// One budget for termination, exit observation and final reap.
const CLEANUP_GRACE: Duration = Duration::from_secs(2);

/// How long EPERM may wait for an owned group leader to become waitable.
const SIGNAL_EXIT_GRACE: Duration = Duration::from_secs(1);

/// How often an EPERM exit observation retries during its grace.
const SIGNAL_EXIT_POLL: Duration = Duration::from_millis(1);

/// How long `ps` may take to list an unreaped process.
const PS_BUDGET: Duration = Duration::from_secs(5);

/// How long stderr may stay open after the process has ended.
///
/// A pipe every holder has died on closes within milliseconds of the kill;
/// one still open past this has a survivor on it, whose output is not the
/// test's.
const STDERR_GRACE: Duration = Duration::from_secs(1);

/// How long a process may stay silent, and who hears of it before the kill.
pub struct Watchdog<'a> {
    /// How long a process may go without a stdout line, or without exiting once stdout closed.
    pub timeout: Duration,
    /// Called with the pid after half the timeout, once for each silence.
    ///
    /// libtest's warning about a slow test puts off the kill as every line
    /// does, but not this call: it comes after 60 s of a test that hangs too.
    /// The process runs on meanwhile, and the time the call takes counts
    /// against the timeout unless a line arrives in it. Half leaves room
    /// before the harness's bound on a workload child, after which the
    /// children it would look at are killed.
    pub on_silence: &'a mut dyn FnMut(u32),
}

/// Run `exe` with `args` through `loader` in its directory, streaming stdout lines to `on_line`.
///
/// Killed, and reported as [`ExitKind::TimedOut`], once the watchdog's
/// timeout passes without a stdout line; killed, and reported as
/// [`ExitKind::Hung`], once it passes after stdout closed without the
/// process exiting. stderr is
/// what arrived before the end plus [`STDERR_GRACE`] after it. The
/// environment is inherited whole, so the caller owns `MTLD3D_CONFIG` and
/// the Wine variables, with `env` set on top: an A/B benchmark runs its two
/// builds from one runner, each leg under a prefix and a log directory of
/// its own.
///
/// # Errors
///
/// Returns a message when the process cannot be spawned or waited for.
pub fn run(
    loader: &Loader,
    exe: &Path,
    args: &[String],
    env: &[(String, String)],
    watchdog: Watchdog<'_>,
    on_line: &mut dyn FnMut(&str),
) -> Result<Exit, String> {
    run_until(loader, exe, args, env, watchdog, on_line, &mut |_| false)
}

/// [`run`], ending the process early once `done` says the caller has what it ran it for.
///
/// `done` is asked with the process's pid after every stdout line and at
/// least every [`EXIT_POLL`] while the process runs; once it answers
/// `true` the process group is killed and the run reports
/// [`ExitKind::Stopped`], whatever the kill made of its exit status.
///
/// # Errors
///
/// Returns a message when the process cannot be spawned or waited for.
pub fn run_until(
    loader: &Loader,
    exe: &Path,
    args: &[String],
    env: &[(String, String)],
    watchdog: Watchdog<'_>,
    on_line: &mut dyn FnMut(&str),
    done: &mut dyn FnMut(u32) -> bool,
) -> Result<Exit, String> {
    let cwd = exe.parent().unwrap_or_else(|| Path::new("."));
    let child = loader
        .command(exe)
        .args(args)
        .envs(env.iter().map(|(key, value)| (key, value)))
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", loader.describe(exe)))?;

    collect(
        ProcessGroup::new(child),
        watchdog,
        on_line,
        done,
        |reader| thread::Builder::new().spawn(reader),
    )
}

/// Collect one owned process, retaining cleanup ownership if a reader cannot start.
fn collect(
    mut group: ProcessGroup,
    watchdog: Watchdog<'_>,
    on_line: &mut dyn FnMut(&str),
    done: &mut dyn FnMut(u32) -> bool,
    mut spawn_reader: impl FnMut(Box<dyn FnOnce() + Send>) -> std::io::Result<thread::JoinHandle<()>>,
) -> Result<Exit, String> {
    let Watchdog {
        timeout,
        on_silence,
    } = watchdog;
    let child = group.child.as_mut().expect("just spawned group leader");
    let pid = child.id();
    let stdout = child.stdout.take().ok_or("stdout not piped")?;
    let stderr = child.stderr.take().ok_or("stderr not piped")?;
    let (stdout_tx, received) = mpsc::channel::<Vec<u8>>();
    // Neither reader is joined: each ends when its pipe does, and a pipe a
    // killed process tree held open ends with the kill. Fatal cleanup ends
    // the entire runner, including readers blocked on a surviving child.
    spawn_reader(Box::new(move || {
        read_chunks(stdout, |chunk| stdout_tx.send(chunk).is_ok());
    }))
    .map_err(|e| {
        let message = format!("start stdout reader for {pid} failed: {e}");
        // Cleanup can terminate this CLI before the error reaches main.
        eprintln!("[e2e] {message}");
        message
    })?;
    // Both pipes come over in chunks as they are read, so that what the
    // process wrote is in hand the moment the runner gives up on it, an
    // unterminated line included; the sender dropping is the EOF.
    let gpu_hang = Arc::new(AtomicBool::new(false));
    let (stderr_tx, stderr_rx) = mpsc::channel::<Vec<u8>>();
    let stderr_gpu_hang = Arc::clone(&gpu_hang);
    spawn_reader(Box::new(move || {
        // The unterminated line so far, so that a report split across reads
        // is still found.
        let mut line = Vec::new();
        read_chunks(stderr, |chunk| {
            line.extend_from_slice(&chunk);
            if is_gpu_hang_report(&String::from_utf8_lossy(&line)) {
                stderr_gpu_hang.store(true, Ordering::Relaxed);
            }
            if let Some(end) = line.iter().rposition(|byte| *byte == b'\n') {
                line.drain(..=end);
            }
            stderr_tx.send(chunk).is_ok()
        });
    }))
    .map_err(|e| {
        let message = format!("start stderr reader for {pid} failed: {e}");
        // Cleanup can terminate this CLI before the error reaches main.
        eprintln!("[e2e] {message}");
        message
    })?;

    // Why the runner killed the process, when it did.
    let mut cause = None;
    let mut silence = Silence::new();
    let mut lines = Lines::default();
    loop {
        if gpu_hang.load(Ordering::Relaxed) {
            cause = Some(Cause::GpuHang);
            break;
        }
        if done(pid) {
            cause = Some(Cause::Stopped);
            break;
        }
        if !silence.told && silence.news.elapsed() >= timeout / 2 {
            silence.told = true;
            on_silence(pid);
            // The call can outlast the timeout, and a line that arrived
            // meanwhile ended the silence.
            for chunk in received.try_iter() {
                silence.hear(&lines.push(&chunk, on_line));
            }
        }
        let until_timeout = timeout.saturating_sub(silence.line.elapsed());
        match received.recv_timeout(EXIT_POLL.min(until_timeout)) {
            Ok(chunk) => silence.hear(&lines.push(&chunk, on_line)),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                lines.finish(on_line);
                break;
            }
        }
        if silence.line.elapsed() >= timeout {
            cause = Some(Cause::Silent(timeout));
            break;
        }
    }
    if cause.is_none() {
        cause = match wait_bounded(&mut group, timeout, &gpu_hang, on_silence)
            .map_err(|e| format!("wait on {pid} failed: {e}"))?
        {
            Wait::Exited => None,
            Wait::GpuHang => Some(Cause::GpuHang),
            Wait::TimedOut => Some(Cause::NoExit(timeout)),
        };
    }
    // A signal that fails does not decide anything: what matters is whether
    // the process can still be reaped within the cleanup budget.
    let stuck = cause.and_then(|_| {
        group.stop(pid);
        group.wait_killed().err()
    });
    // An unreaped process has used the whole cleanup budget, and what it wrote
    // is still to be collected.
    let stderr_grace = group
        .cleanup_deadline
        .filter(|_| stuck.is_none())
        .map_or(STDERR_GRACE, |deadline| {
            STDERR_GRACE.min(deadline.saturating_duration_since(Instant::now()))
        });
    let mut stderr = drain(&stderr_rx, stderr_grace);
    if !stderr.complete {
        // Something the kill did not reach still holds the pipe: a process
        // that put itself in another group. Say so, and try the kill once
        // more for whatever did land in the group since.
        if stuck.is_none() {
            group.stop(pid);
        }
        // On a line of its own: what reads the test names goes by lines.
        if !stderr.text.is_empty() && !stderr.text.ends_with('\n') {
            stderr.text.push('\n');
        }
        stderr.text.push_str(
            "[e2e] stderr not collected in full: the process tree held it open past the end\n",
        );
    }
    let reaped = stuck.map_or_else(|| group.reap(), Err);
    let kind = match reaped {
        Ok(status) => match cause {
            Some(Cause::Silent(after)) => ExitKind::TimedOut(after),
            Some(Cause::NoExit(after)) => ExitKind::Hung(after),
            Some(Cause::Stopped) => ExitKind::Stopped,
            Some(Cause::GpuHang | Cause::Ended) | None => status.signal().map_or_else(
                || ExitKind::Code(status.code().unwrap_or(-1)),
                ExitKind::Signal,
            ),
        },
        Err(error) => {
            // A child some other waiter consumed is not ours to report on.
            if group.child.is_none() {
                return Err(format!("reap {pid} failed: {error}"));
            }
            eprintln!(
                "[e2e] process {pid} is unreaped: {error}; exit/reap not established; a \
                 survivor may remain, which macOS adopts and reaps once the runner exits"
            );
            report_states(pid);
            group.abandon();
            // What the reader delivered that the loop had not come to, and
            // the line the process had not ended: no end of stdout will.
            for chunk in received.try_iter() {
                lines.push(&chunk, on_line);
            }
            lines.finish(on_line);
            ExitKind::Unreaped(cause.unwrap_or(Cause::Ended))
        }
    };
    let gpu_hang = cause == Some(Cause::GpuHang) || gpu_hang.load(Ordering::Relaxed);
    Ok(Exit {
        pid,
        kind,
        stderr: stderr.text,
        gpu_hang,
    })
}

/// Hand each read of `pipe` to `send` until its end, an error, or `send` refusing.
pub fn read_chunks(mut pipe: impl Read, mut send: impl FnMut(Vec<u8>) -> bool) {
    let mut buf = [0; 4096];
    loop {
        match pipe.read(&mut buf) {
            Ok(0) => break,
            Ok(len) => {
                if !send(buf[..len].to_vec()) {
                    break;
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
}

/// What a chunk of stdout completed, the most telling line of it.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Heard {
    /// No line.
    Nothing,
    /// Only libtest's warning that a test still runs.
    SlowWarning,
    /// A line that shows the process getting further.
    News,
}

/// How long a process has been silent, and whether the caller was told.
struct Silence {
    /// When the last line came, which the kill counts from.
    line: Instant,
    /// When the last line other than libtest's warning came, which the call counts from.
    news: Instant,
    told: bool,
}

impl Silence {
    fn new() -> Self {
        let now = Instant::now();
        Self {
            line: now,
            news: now,
            told: false,
        }
    }

    /// Count from now again what `heard` ends.
    fn hear(&mut self, heard: &Heard) {
        let now = Instant::now();
        if *heard >= Heard::SlowWarning {
            self.line = now;
        }
        if *heard == Heard::News {
            self.news = now;
            self.told = false;
        }
    }
}

/// The lines of a stream that arrives in chunks.
#[derive(Default)]
struct Lines {
    /// The line whose end has not arrived.
    pending: Vec<u8>,
}

impl Lines {
    /// Hand `on_line` every line `chunk` completes, and say what there was.
    fn push(&mut self, chunk: &[u8], on_line: &mut dyn FnMut(&str)) -> Heard {
        let mut heard = Heard::Nothing;
        for part in chunk.split_inclusive(|byte| *byte == b'\n') {
            self.pending.extend_from_slice(part);
            let Some(line) = self.pending.strip_suffix(b"\n") else {
                continue;
            };
            let line = String::from_utf8_lossy(line.strip_suffix(b"\r").unwrap_or(line));
            on_line(&line);
            heard = heard.max(if is_slow_warning(&line) {
                Heard::SlowWarning
            } else {
                Heard::News
            });
            self.pending.clear();
        }
        heard
    }

    /// Hand `on_line` the unterminated rest, if there is one.
    fn finish(&mut self, on_line: &mut dyn FnMut(&str)) {
        if !self.pending.is_empty() {
            on_line(&String::from_utf8_lossy(&std::mem::take(&mut self.pending)));
        }
    }
}

/// Print the `ps` state of the process `pid` and its children on stderr.
///
/// `E` in the state column is a process in its exit. `ps` is bounded by
/// [`PS_BUDGET`] and not waited for past it, since it can itself park on the
/// process it is asked about.
fn report_states(pid: u32) {
    let mut ps = Command::new("ps");
    ps.args(["-ax", "-o", "pid,ppid,pgid,stat,etime,command"]);
    match tool::output(ps, Instant::now() + PS_BUDGET) {
        Ok(listing) if listing.complete => eprint!("{}", session_rows(&listing.text, pid)),
        Ok(_) => eprintln!("[e2e] ps did not list the processes"),
        Err(why) => eprintln!("[e2e] ps {why}"),
    }
}

/// The header of a `ps` listing and the rows of `pid`, its children and its group.
///
/// The first three columns are the pid, the parent and the group.
pub fn session_rows(listing: &str, pid: u32) -> String {
    let mut lines = listing.lines();
    let mut rows = String::new();
    for line in lines.next().into_iter().chain(lines.filter(|line| {
        line.split_whitespace()
            .take(3)
            .any(|field| field.parse() == Ok(pid))
    })) {
        rows.push_str("[e2e] ");
        rows.push_str(line);
        rows.push('\n');
    }
    rows
}

/// Everything a pipe delivered, and whether its end was seen.
pub struct Captured {
    pub text: String,
    pub complete: bool,
}

/// Collect a pipe's chunks until it closes or the total `grace` expires.
pub fn drain(chunks: &mpsc::Receiver<Vec<u8>>, grace: Duration) -> Captured {
    let mut buf = Vec::new();
    let deadline = Instant::now() + grace;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        let next = if remaining.is_zero() {
            Err(mpsc::RecvTimeoutError::Timeout)
        } else {
            chunks.recv_timeout(remaining)
        };
        match next {
            Ok(chunk) => buf.extend_from_slice(&chunk),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Captured {
                    text: String::from_utf8_lossy(&buf).into_owned(),
                    complete: true,
                };
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                return Captured {
                    text: String::from_utf8_lossy(&buf).into_owned(),
                    complete: false,
                };
            }
        }
    }
}

/// A group whose leader stays unreaped until all group signals have been sent.
///
/// On macOS an unreaped child reserves its PID and process-group membership.
/// Only this owner waits for the child; observing exit with WNOWAIT retains
/// that reservation. ECHILD revokes ownership instead of trusting a numeric ID.
struct ProcessGroup {
    child: Option<Child>,
    cleanup_deadline: Option<Instant>,
    #[cfg(test)]
    faults: tests::Faults,
}

impl ProcessGroup {
    const fn new(child: Child) -> Self {
        Self {
            child: Some(child),
            cleanup_deadline: None,
            #[cfg(test)]
            faults: tests::Faults::new(),
        }
    }

    /// Start the budget once, including retries made by Drop after an error.
    fn cleanup_deadline(&mut self) -> Instant {
        *self
            .cleanup_deadline
            .get_or_insert_with(|| Instant::now() + CLEANUP_GRACE)
    }

    /// Observe exit without releasing the leader's PID or group membership.
    fn observe_exit(&mut self, options: libc::c_int) -> std::io::Result<bool> {
        let child = self
            .child
            .as_ref()
            .ok_or_else(|| std::io::Error::from_raw_os_error(libc::ECHILD))?;
        // SAFETY: siginfo_t contains integers and raw pointers, valid when zeroed.
        // macOS leaves it untouched for WNOHANG when the child is still running.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        // SAFETY: info is writable and P_PID selects this owner's direct child.
        // WNOWAIT observes exit without consuming the child's waitable status.
        let result = unsafe {
            libc::waitid(
                libc::P_PID,
                child.id(),
                &raw mut info,
                libc::WEXITED | libc::WNOWAIT | options,
            )
        };
        #[cfg(test)]
        if self.faults.wait_interruptions > 0 {
            self.faults.wait_interruptions -= 1;
            return Err(std::io::Error::from_raw_os_error(libc::EINTR));
        }
        #[cfg(test)]
        let result = if self.faults.wait.is_some() {
            -1
        } else {
            result
        };
        if result == 0 {
            return Ok(info.si_pid != 0);
        }
        let error = std::io::Error::last_os_error();
        #[cfg(test)]
        let error = self
            .faults
            .wait
            .map_or(error, std::io::Error::from_raw_os_error);
        if error.raw_os_error() == Some(libc::ECHILD) {
            self.child.take();
        }
        Err(error)
    }

    /// Verify that the leader is still ours before signalling its group.
    fn kill(&mut self) -> std::io::Result<()> {
        let deadline = self.cleanup_deadline();
        loop {
            match self.observe_exit(libc::WNOHANG) {
                Ok(_) => break,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {
                    cleanup_pause(deadline)?;
                }
                Err(error) => return Err(error),
            }
        }
        self.signal_group()
    }

    /// Stop descendants a group signal's fork snapshot may have missed.
    fn wait_killed(&mut self) -> std::io::Result<()> {
        let deadline = self.cleanup_deadline();
        loop {
            match self.observe_exit(libc::WNOHANG) {
                Ok(true) => break,
                Ok(false) => {}
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
            cleanup_pause(deadline)?;
        }
        // The leader has exited, so its in-flight fork has finished. WNOWAIT
        // retains its group identity through this second signal and stderr drain.
        self.signal_group()
    }

    /// Kill the group, printing why when that fails; the wait that follows decides.
    fn stop(&mut self, pid: u32) {
        if let Err(error) = self.kill() {
            eprintln!("[e2e] stop {pid} failed: {error}");
        }
    }

    /// Give up on a leader that did not exit, leaving it for the OS to adopt.
    fn abandon(&mut self) {
        self.child.take();
    }

    /// Send the final group signal before consuming the reserved identity.
    fn reap(&mut self) -> std::io::Result<ExitStatus> {
        let deadline = self.cleanup_deadline();
        self.wait_killed()?;
        loop {
            match self.try_reap() {
                Ok(Some(status)) => return Ok(status),
                Ok(None) => {}
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
            cleanup_pause(deadline)?;
        }
    }

    /// A nonblocking consuming wait; no group signal may follow success or ECHILD.
    fn try_reap(&mut self) -> std::io::Result<Option<ExitStatus>> {
        let child = self
            .child
            .as_ref()
            .ok_or_else(|| std::io::Error::from_raw_os_error(libc::ECHILD))?;
        let pid = libc::pid_t::try_from(child.id()).expect("child PID fits pid_t");
        #[cfg(test)]
        let injected = if self.faults.reap_interruptions > 0 {
            self.faults.reap_interruptions -= 1;
            Some(libc::EINTR)
        } else {
            self.faults.reap
        };
        #[cfg(not(test))]
        let injected = None;
        let result = injected.map_or_else(
            || {
                let mut status = 0;
                // SAFETY: status is writable and pid selects only this owner's child.
                // WNOHANG prevents blocking. EINTR returns to the bounded caller.
                let waited = unsafe { libc::waitpid(pid, &raw mut status, libc::WNOHANG) };
                if waited == pid {
                    Ok(Some(ExitStatus::from_raw(status)))
                } else if waited == 0 {
                    Ok(None)
                } else {
                    Err(std::io::Error::last_os_error())
                }
            },
            |errno| Err(std::io::Error::from_raw_os_error(errno)),
        );
        if matches!(result, Ok(Some(_)))
            || result
                .as_ref()
                .is_err_and(|e| e.raw_os_error() == Some(libc::ECHILD))
        {
            self.child.take();
        }
        result
    }

    /// Signal the group while its leader remains owned and unreaped.
    fn signal_group(&mut self) -> std::io::Result<()> {
        let child = self
            .child
            .as_ref()
            .ok_or_else(|| std::io::Error::from_raw_os_error(libc::ECHILD))?;
        let pid = libc::pid_t::try_from(child.id()).expect("child PID fits pid_t");
        // SAFETY: the child spawned as its own group leader and remains unreaped,
        // so its PID reserves this group's identity until the consuming reap.
        #[cfg(not(test))]
        let result = unsafe { libc::kill(-pid, libc::SIGKILL) };
        #[cfg(test)]
        let result = if self.faults.signal.is_some() {
            -1
        } else {
            // SAFETY: the same owned, unreaped leader reserves this group.
            unsafe { libc::kill(-pid, libc::SIGKILL) }
        };
        if result == 0 {
            return Ok(());
        }
        let error = std::io::Error::last_os_error();
        #[cfg(test)]
        let error = self
            .faults
            .signal
            .map_or(error, std::io::Error::from_raw_os_error);
        let grace = self.cleanup_deadline.map_or(SIGNAL_EXIT_GRACE, |deadline| {
            SIGNAL_EXIT_GRACE.min(deadline.saturating_duration_since(Instant::now()))
        });
        resolve_group_signal_error(error, grace, || self.observe_exit(libc::WNOHANG))
    }
}

impl Drop for ProcessGroup {
    fn drop(&mut self) {
        if self.child.is_none() {
            return;
        }
        let deadline = self.cleanup_deadline();
        if let Err(error) = self.observe_exit(libc::WNOHANG) {
            eprintln!("[e2e] observe process during cleanup failed: {error}");
        }
        if self.child.is_none() {
            return;
        }
        if let Err(error) = self.signal_group() {
            eprintln!("[e2e] stop process group during cleanup failed: {error}");
        }
        loop {
            if self.child.is_none() {
                return;
            }
            match self.wait_killed().and_then(|()| self.try_reap()) {
                Ok(Some(_)) => return,
                Ok(None) => {}
                Err(error) => {
                    eprintln!("[e2e] wait/reap process during cleanup failed: {error}");
                    if self.child.is_none() {
                        return;
                    }
                    // Retain ownership on genuine errors. Retrying the same
                    // failed syscall cannot extend the cleanup budget.
                    if error.kind() != std::io::ErrorKind::Interrupted {
                        self.fatal_cleanup(&error);
                    }
                }
            }
            if let Err(error) = cleanup_pause(deadline) {
                self.fatal_cleanup(&error);
            }
        }
    }
}

impl ProcessGroup {
    /// End this CLI while the OS can still adopt its unresolved direct child.
    fn fatal_cleanup(&self, error: &std::io::Error) -> ! {
        let pid = self
            .child
            .as_ref()
            .expect("unresolved child stays owned")
            .id();
        eprintln!(
            "[e2e] fatal cleanup for process {pid}: {error}; exit/reap not established; \
             a survivor may remain; exiting runner with code 2, macOS will adopt and eventually reap it"
        );
        // SAFETY: this is the CLI's terminal infrastructure failure. _exit ends
        // every reader thread without destructors or atexit handlers. The kernel
        // reparents any remaining children; it does not promise to kill them.
        unsafe { libc::_exit(2) }
    }
}

fn cleanup_timeout() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::TimedOut,
        "process cleanup deadline expired",
    )
}

fn cleanup_pause(deadline: Instant) -> std::io::Result<()> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(cleanup_timeout());
    }
    thread::sleep(EXIT_POLL.min(remaining));
    Ok(())
}

/// Resolve a group signal error without consuming the leader's waitable status.
fn resolve_group_signal_error(
    error: std::io::Error,
    grace: Duration,
    mut observe_exit: impl FnMut() -> std::io::Result<bool>,
) -> std::io::Result<()> {
    if error.raw_os_error() == Some(libc::ESRCH) {
        return Ok(());
    }
    if error.raw_os_error() != Some(libc::EPERM) {
        return Err(error);
    }
    // macOS can stop finding an exiting group member before waitid reports
    // its exit, and skips retained zombies too. Accept EPERM only after exit
    // is observed without reaping. This does not prove descendants exited;
    // an open stderr pipe still reports a survivor.
    let deadline = Instant::now() + grace;
    loop {
        match observe_exit() {
            Ok(true) => return Ok(()),
            Ok(false) => {}
            Err(wait_error) if wait_error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(wait_error) => return Err(wait_error),
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(error);
        }
        thread::sleep(SIGNAL_EXIT_POLL.min(remaining));
    }
}

/// The result of waiting for a process after its stdout closed.
enum Wait {
    Exited,
    GpuHang,
    TimedOut,
}

/// Wait for exit, a driver hang report, or `timeout` after stdout closed.
fn wait_bounded(
    group: &mut ProcessGroup,
    timeout: Duration,
    gpu_hang: &AtomicBool,
    on_silence: &mut dyn FnMut(u32),
) -> std::io::Result<Wait> {
    let half = Instant::now() + timeout / 2;
    let deadline = Instant::now() + timeout;
    let mut told = false;
    loop {
        match group.observe_exit(libc::WNOHANG) {
            Ok(true) => return Ok(Wait::Exited),
            Ok(false) => {}
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
        if gpu_hang.load(Ordering::Relaxed) {
            return Ok(Wait::GpuHang);
        }
        if Instant::now() >= deadline {
            return Ok(Wait::TimedOut);
        }
        if !told && Instant::now() >= half {
            told = true;
            if let Some(child) = &group.child {
                on_silence(child.id());
            }
        }
        thread::sleep(EXIT_POLL.min(deadline.saturating_duration_since(Instant::now())));
    }
}

#[cfg(test)]
mod tests;
