//! Spawn Wine's `d3d9_test.exe` for one `(leg, subtest)` and interpret it.
//!
//! Both paths, the loader and the test binary, come from the caller
//! (`--wine`/`--exe`), as does the wineserver a timed-out subtest is sampled
//! against (`--wineserver`, with the prefix). This module resolves nothing
//! itself: it knows no Wine directory layout and reads no environment for one,
//! so whoever invokes the runner owns where a Wine install keeps its loader and
//! its test binaries. The one thing it knows of a running Wine is how a
//! wineserver names the directory of the prefix it serves, which is what tells
//! one prefix's server from another's (see [`server_dir_for`]), and the one
//! thing it does to one is start the prefix's session again after a subtest
//! that left the display modes changed (see [`restart_session`]).

use std::{
    collections::BTreeSet,
    env,
    ffi::OsString,
    fmt::Write as _,
    fs,
    io::{BufRead, BufReader, Read},
    os::unix::{
        fs::MetadataExt as _,
        process::{CommandExt, ExitStatusExt},
    },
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

use crate::{
    model::{Leg, Subtest, SubtestResult},
    scan,
};

/// The per-subtest wall-clock budget a run has unless its caller sets another.
///
/// A subtest that exceeds it is sampled, killed and reported as a crash rather
/// than blocking the whole run forever: a real reimplementation bug can
/// deadlock `d3d9_test.exe` (e.g. a refcount-forward edge that spins on a GPU
/// wait). The normal subtests finish in seconds. The caller reads
/// `MTLD3D_CONFORMANCE_TIMEOUT_SECS` into [`Launch::timeout`], see
/// [`timeout_from_env`].
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(180);
const HEADLESS_DLL_OVERRIDES: &str = "mscoree,mshtml=";

/// How long the samples of a timed-out subtest may take, together.
///
/// `sample` reads the process for [`SAMPLE_SECONDS`] and then symbolicates,
/// which on a translated Wine process with a few dozen threads has taken ten
/// seconds. A sampler still running past this is killed and the sample says
/// so: the process it was meant to explain must not park the run a second
/// time. The subtest and the wineserver of its prefix are sampled at the same
/// time and share this one budget, so the second account costs the kill
/// nothing.
const SAMPLE_BUDGET: Duration = Duration::from_secs(60);

/// How long `sample` watches the process before symbolicating.
const SAMPLE_SECONDS: &str = "2";

/// Where `sample` writes its report: its own stdout, which the runner reads.
///
/// Without `-file` the tool also keeps a copy of every report in `/tmp`, and
/// nothing removes those. Named as stdout, the report arrives on the pipe as
/// before and the runner alone decides where it is kept; the tool's own
/// progress messages go to its stderr.
const SAMPLE_REPORT: &str = "/dev/stdout";

/// How long a pipe may stay open after the process the runner spawned is gone.
///
/// A pipe every holder has died on ends within milliseconds of the last of
/// them; one still open past this has a survivor on it whose output is not
/// the subtest's. Wine starts `explorer.exe /desktop` for the prefix's first
/// process that needs a desktop, it inherits the subtest's pipes, and it puts
/// itself in a process group of its own, so neither the budget nor the group
/// kill reaches it and the end of those pipes is as far away as the next
/// process of that prefix leaves it. Each pipe gets its own grace, so the
/// wait after the process is gone is at most twice this.
const DRAIN_GRACE: Duration = Duration::from_secs(1);

/// How long starting the prefix's session again may take, lock and steps together.
///
/// The wait for the prefix's configure lock counts against it. The end of the
/// old server is immediate, and the boot of the new one is what costs: the
/// Makefile's boot of a configured prefix (`wineserver -p`, then `wineboot`)
/// took 15 s on a hosted CI image. A step still running past this is killed
/// and the run says the restart failed. The caller passes it to
/// [`restart_session`].
const SESSION_RESTART_BUDGET: Duration = Duration::from_secs(120);

/// How long a killed process may take to be reaped.
///
/// SIGKILL ends a process within milliseconds unless a thread of it sits in a
/// kernel wait the signal does not interrupt: the process then starts its exit
/// and never finishes it, and a wait for its status never returns. Every kill
/// the runner makes is followed by a wait of at most this long. A subtest
/// still unreaped after it ends the leg (see [`report_unreaped`]); a helper
/// tool's is reported where its output would have been.
const REAP_BUDGET: Duration = Duration::from_secs(10);

/// How long one run of a helper tool (`ps`, `lsof`, `wine --version`) may take.
///
/// Each answers within a few seconds, `lsof` over every process the slowest. A
/// caller with a closer deadline of its own, such as the sample budget, passes
/// that one instead.
const TOOL_BUDGET: Duration = Duration::from_secs(20);

/// How often a running child is asked whether it has ended.
const POLL: Duration = Duration::from_millis(50);

/// The driver's codes for a hung GPU, as Metal prints them to stderr.
///
/// The first names the command buffer that hung the GPU, the second every
/// one the driver ignores afterwards for the process's earlier errors. Both
/// mean the same for the counts: every read after the line comes off a GPU
/// that runs nothing, so the subtest is stopped the moment either arrives
/// and the leg ends there (see [`GPU_HANG_EXIT`]).
const GPU_HANG_MARKERS: [&str; 2] = [
    "kIOAccelCommandBufferCallbackErrorHang",
    "kIOAccelCommandBufferCallbackErrorSubmissionsIgnored",
];

/// The runner's exit code for a leg a GPU hang cut short.
///
/// Distinct from a regression (1) and a usage or spawn error (2): the leg
/// has no verdict. On a hosted runner the GPU stays hung for the rest of the
/// machine's life, so the answer is a fresh machine, not another attempt.
pub const GPU_HANG_EXIT: u8 = 3;

/// How many Metal API-validation error messages a leg may log and still pass.
///
/// Zero. The layer's warnings are filtered out (see [`run_subtest`]), so every
/// message that survives is real API misuse and has to read as a regression
/// rather than as noise. The expectation lives beside the reporting code
/// because `baseline.txt` is machine-owned per-site counts whose parser
/// rejects anything else.
const MAX_VALIDATION_ERRORS: usize = 0;

/// What every spawn of the run shares.
///
/// Built once by the caller from the command line and the environment, so
/// the spawn itself reads neither: a test can hand it a shell script as the
/// loader and a scratch directory as the raw dir.
pub struct Launch {
    /// The Wine loader.
    pub wine: PathBuf,
    /// The `d3d9_test.exe` to run.
    pub exe: PathBuf,
    /// The `d3d8_test.exe` to run, on a leg that runs one; `None` runs no `d3d8-*` subtest.
    pub exe8: Option<PathBuf>,
    /// The `RUST_LOG` filter the test process runs under.
    ///
    /// `off` for a gating run: the counts are the measurement and our log is
    /// noise there. A repeat run raises it to see what the layer did before
    /// a process ended without its summary.
    pub log: String,
    /// Where each subtest's raw output and log file go, when they are kept.
    ///
    /// `None` keeps nothing. Set, it is made absolute, since the test process
    /// is handed the same directory as a Windows path.
    pub raw_dir: Option<PathBuf>,
    /// The wall-clock budget of one subtest.
    ///
    /// A process still running at the end of it is sampled, then killed with
    /// its group, and the subtest reads as a crash. [`DEFAULT_TIMEOUT`] unless
    /// the caller has another: the spawn reads no environment.
    pub timeout: Duration,
    /// The wineserver to sample beside a subtest that runs out of budget.
    ///
    /// `None` keeps the process sample alone, and the wineserver sample says
    /// the caller named no server rather than going missing. It is also the
    /// server [`restart_session`] ends and starts again; with `None` a session
    /// left in another display mode stays in it, and the run says so.
    pub wineserver: Option<Wineserver>,
}

impl Launch {
    /// The test binary that runs `subtest`.
    ///
    /// # Errors
    ///
    /// A `d3d8-*` subtest on a launch with no `d3d8_test.exe`.
    pub fn exe_for(&self, subtest: Subtest) -> Result<&Path, String> {
        if subtest.is_d3d8() {
            self.exe8.as_deref().ok_or_else(|| {
                format!("{subtest} needs a d3d8_test.exe (--exe8), which this leg was not given")
            })
        } else {
            Ok(&self.exe)
        }
    }
}

/// The wineserver a timed-out subtest waits on, as the caller names it.
///
/// A subtest parked in `wine_server_call` shows a thread waiting for a reply
/// and nothing of the server that owes it one, so the server is the other
/// account of such a hang. Both paths come from the caller, like every other
/// Wine path here: the binary is the one of the install the loader belongs to,
/// and the prefix is the one the subtest inherits.
pub struct Wineserver {
    /// The `wineserver` binary the running server has to have been exec'd from.
    pub exe: PathBuf,
    /// The prefix the running server has to serve.
    pub prefix: PathBuf,
}

/// How many detail lines one validation message keeps.
///
/// Metal's reports run to a handful of them; the cap keeps a stderr that
/// stopped looking like one from pasting a whole subtest into a single
/// message. A message that hits it ends in an ellipsis.
const MAX_DETAIL_LINES: usize = 8;

/// One subtest's outcome.
///
/// The parsed per-site result, plus how many distinct Metal API-validation
/// error messages the run logged for the caller to gate on.
pub struct SubtestRun {
    /// Failing sites, the crash bit and the marked-failure tallies.
    pub result: SubtestResult,
    /// Distinct Metal API-validation error messages the subtest logged.
    pub validation_errors: usize,
    /// The GPU hung under the subtest, which was stopped on the driver's line.
    ///
    /// Every later subtest would run on a GPU that ignores its command
    /// buffers, so the leg's counts past this point mean nothing: the caller
    /// stops the leg and exits with [`GPU_HANG_EXIT`].
    pub gpu_hang: bool,
}

/// Whether the Metal-validation error messages a run logged fail its leg.
#[must_use]
pub const fn validation_gate_failed(errors: usize) -> bool {
    errors > MAX_VALIDATION_ERRORS
}

/// The subtest budget the environment asks for, else [`DEFAULT_TIMEOUT`].
///
/// `MTLD3D_CONFORMANCE_TIMEOUT_SECS`, a positive number of seconds; anything
/// else reads as unset. Read once by the caller and handed to every spawn
/// through [`Launch::timeout`].
#[must_use]
pub fn timeout_from_env() -> Duration {
    std::env::var("MTLD3D_CONFORMANCE_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&s| s > 0)
        .map_or(DEFAULT_TIMEOUT, Duration::from_secs)
}

/// `wine --version`, or `"unknown"` if it can't be determined within [`TOOL_BUDGET`].
#[must_use]
pub fn wine_version(wine: &Path) -> String {
    run_bounded(
        Command::new(wine).arg("--version"),
        Instant::now() + TOOL_BUDGET,
    )
    .ok()
    .filter(|run| run.status.as_ref().is_ok_and(ExitStatus::success))
    .map(|run| String::from_utf8_lossy(&run.stdout.bytes).trim().to_owned())
    .filter(|s| !s.is_empty())
    .unwrap_or_else(|| "unknown".to_owned())
}

/// Run one subtest in its own process and interpret its output.
///
/// Each subtest is a separate `wine` invocation so a crash in one cannot poison
/// another's counts. The Metal-debug/log/Wine-debug environment is overridden
/// (not inherited) so a validation abort can't mask the failure counts — the
/// same overrides the shell runner used.
///
/// `leg` selects nothing about the binary (the caller already picked it); its
/// variant adds the config entries the run is measured under, and the whole
/// leg is the label the results, raw logs and validation lines are recorded
/// under. `attempt` is the run's number in a repeat run, which keeps every
/// run's raw output; `None` is the one run of a gating leg.
///
/// stderr is read as it arrives, and the driver's GPU-hang line kills the
/// process at once rather than after its budget: what the subtest reads from
/// then on is zeros off a GPU that runs nothing, and the wait would only make
/// the same verdict cost minutes.
///
/// The child runs in a process group of its own, and a kill, for the hang or
/// for the budget, takes that group. It does not take every descendant: a
/// process that puts itself in a group of its own is outside it, keeps the
/// pipes it inherited, and can hold them long past the subtest, whether the
/// subtest exited on its own or was killed. So the collection of what the
/// pipes hold is bounded too ([`DRAIN_GRACE`]), the subtest is judged on what
/// arrived before that, and the raw log says so when the collection was cut
/// short. The wineserver the caller booted for the whole run is in the
/// caller's group and no kill reaches it; only the restart below ends it.
///
/// A subtest whose output says it could not restore the display modes it
/// changed has left its own mode as the session's desktop, which every later
/// process of the prefix would start from. The prefix's session is started
/// again before this returns ([`restart_session`]), so whatever runs next, the
/// next subtest, the next run of a repeat or the next leg, starts from the
/// display's own mode. The raw log says so ahead of the line that says how
/// the process ended. A run that ends on a GPU hang restarts nothing, since
/// the leg ends with it.
///
/// A process still running at `launch.timeout` is sampled before its group is
/// killed, and so is the wineserver of its prefix when the caller named one.
/// Both samples are kept beside the raw output, or printed when nothing is
/// kept, before the kill, so whatever the kill leads to cannot lose them. The
/// raw log of a hang ends in its `TIMED OUT` line and says nothing about where
/// the process was; the samples are that account, and a process waiting on a
/// reply is only half of it.
///
/// A kill, for the hang or for the budget, is followed by a wait of at most
/// [`REAP_BUDGET`] for the process to end. One that has not ended by then is
/// stuck in its exit, which no later subtest of the prefix's session can be
/// trusted to run beside: the Wine processes still running are listed and
/// sampled on stderr and in the raw log ([`report_unreaped`]). A process killed
/// at its budget then fails the run with an error naming it; one killed on the
/// GPU-hang line keeps the hang's verdict ([`unreaped_outcome`]).
///
/// # Errors
///
/// Returns a message when `exe` is not a file, `wine` fails to spawn, or a
/// subtest process killed at its budget does not end within [`REAP_BUDGET`].
pub fn run_subtest(
    launch: &Launch,
    leg: Leg,
    subtest: Subtest,
    attempt: Option<u32>,
) -> Result<SubtestRun, String> {
    let exe = launch.exe_for(subtest)?;
    if !exe.is_file() {
        return Err(format!(
            "test exe not found: {}; an arm64 Wine release from wine-build \
             carries these under lib/wine/tests, the directory WINE_TESTS names",
            exe.display()
        ));
    }
    let raw = launch
        .raw_dir
        .as_deref()
        .map(|dir| RawTarget::new(dir, leg, subtest, attempt));
    let mut command = Command::new(&launch.wine);
    remove_option_variables(&mut command, env::vars_os().map(|(name, _)| name));
    // Metal API validation is left ON (`nslog` mode) so every conformance run
    // surfaces Metal misuse (format/attachment/binding mismatches, oversized
    // inline binds, …). `nslog` *logs* validation failures to stderr instead of
    // aborting, so it cannot mask the per-site counts the way `error`/`abort`
    // mode would — the historical reason the layer was disabled here.
    //
    // The layer's *warnings* are ignored. They are performance hints, not
    // misuse: a resource bound to an encoder no draw went on to read, a state
    // setter overwritten before the next draw. A leg emits thousands of them
    // (one `setVisibilityResultMode` pair per occlusion query, one binding per
    // shader that stops reading a slot), all deduplicated to a handful of
    // lines that read exactly like the error lines and bury them. Only errors
    // are reported, so a new validation line means a new misuse.
    let mut child = command
        .arg(exe)
        .arg(subtest.arg())
        .env("MTL_DEBUG_LAYER", "1")
        .env("MTL_DEBUG_LAYER_ERROR_MODE", "nslog")
        .env("MTL_DEBUG_LAYER_WARNING_MODE", "ignore")
        .env("MTL_HUD_ENABLED", "0")
        .env(
            "WINEDEBUG",
            if subtest.is_d3d8() {
                scan::D3D8_WINEDEBUG
            } else {
                "-all"
            },
        )
        .env("WINEDLLOVERRIDES", HEADLESS_DLL_OVERRIDES)
        .env("WINEMSYNC", "1")
        .env("RUST_LOG", &launch.log)
        .env("MTLD3D_CONFIG", config_entries(leg, raw.as_ref()))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", launch.wine.display()))?;

    // Drain stdout/stderr on their own threads so a full pipe buffer can't
    // wedge the child while we poll for the timeout.
    let hung = Arc::new(AtomicBool::new(false));
    let pipes = Pipes {
        out: drain_on_thread(child.stdout.take().expect("stdout piped")),
        err: drain_stderr_on_thread(
            child.stderr.take().expect("stderr piped"),
            Arc::clone(&hung),
        ),
    };

    let timeout = launch.timeout;
    let start = Instant::now();
    // Whether the process ran out of budget and was killed for it.
    let mut timed_out = false;
    let status = loop {
        if let Some(status) = child
            .try_wait()
            .map_err(|e| format!("wait on {} failed: {e}", launch.wine.display()))?
        {
            break status;
        }
        let killed_on_hang = hung.load(Ordering::Relaxed);
        let killed_for = if killed_on_hang {
            "on the driver's GPU-hang line"
        } else if start.elapsed() >= timeout {
            let samples = sample_timed_out(child.id(), launch.wineserver.as_ref());
            report_timeout(leg, subtest, timeout, &samples, raw.as_ref());
            timed_out = true;
            "at the end of its budget"
        } else {
            thread::sleep(POLL);
            continue;
        };
        kill_group(&child);
        match reap(&mut child, REAP_BUDGET) {
            Ok(status) => break status,
            Err(why) => {
                let pid = child.id();
                let step = format!("the subtest process {pid} was killed {killed_for} and {why}");
                let error = report_unreaped(launch, leg, subtest, raw.as_ref(), &pipes, pid, &step);
                return unreaped_outcome(killed_on_hang, leg, subtest, error);
            }
        }
    };
    // Each pipe from here on is a bounded collection, not a wait for its end:
    // the process is gone and what still holds a pipe is not it.
    let stdout = collect_pipe(&pipes.out, Instant::now() + DRAIN_GRACE);
    let stderr = collect_pipe(&pipes.err, Instant::now() + DRAIN_GRACE);
    // Read after the collection, so a line the process printed just before
    // ending on its own counts too: its later reads were zeros all the same.
    let gpu_hang = hung.load(Ordering::Relaxed);

    // Surface Metal API-validation failures (the layer runs in `nslog` mode, so
    // these are logged rather than aborting). Deduplicated, address/number
    // normalised, prefixed with the subtest. The count is what gates the leg:
    // the per-site pass/fail counts never capture Metal misuse.
    let validation_errors =
        report_validation_errors(leg, subtest, &String::from_utf8_lossy(&stderr.bytes));

    // A timeout is a hang: treat it like a fatal signal so it surfaces as a
    // crash (and a regression vs a clean baseline) rather than a silent count.
    // A GPU hang is one too: the counts stop meaning anything at its line.
    let signaled = timed_out || gpu_hang || status.signal().is_some();
    let mut combined = String::from_utf8_lossy(&stdout.bytes).into_owned();
    combined.push_str(&String::from_utf8_lossy(&stderr.bytes));
    if !stdout.complete || !stderr.complete {
        report_cut_short(leg, subtest, &mut combined);
    }
    // A leg a GPU hang ends has nothing after it to start from the right mode.
    if !gpu_hang && scan::reports_failed_mode_restore(&combined) {
        let note = restart_session(launch, SESSION_RESTART_BUDGET);
        eprintln!("  [{leg}/{subtest}] {note}");
        let _ = write!(combined, "\n[conformance] {note}\n");
    }
    if timed_out {
        let _ = write!(
            combined,
            "\n[conformance] subtest TIMED OUT after {}s and was killed{}\n",
            timeout.as_secs(),
            raw.as_ref().map_or_else(String::new, |raw| {
                format!(
                    "; the samples taken before the kill are {} and {}",
                    raw.sample_file_name(),
                    raw.wineserver_sample_file_name()
                )
            })
        );
    } else {
        let _ = write!(combined, "\n{}\n", exit_trailer(status));
    }
    if gpu_hang {
        let after = start.elapsed().as_secs();
        eprintln!(
            "  [{leg}/{subtest}] GPU hang: the driver reported it after {after}s; the subtest \
             was stopped and the leg ends here"
        );
        let _ = write!(
            combined,
            "\n[conformance] GPU HANG reported by the driver after {after}s; the subtest was \
             stopped and the leg ends here\n"
        );
    }

    // Optionally persist the full raw subtest output (every `Test failed:`
    // assertion message + the Metal-validation lines) for offline triage. The
    // normal run reduces this to per-site counts and drops the text; the actual
    // vs. expected values it carries are what distinguish a real defect from an
    // accepted pixel/caps difference. A write failure is reported but never
    // fails the run.
    if let Some(raw) = &raw {
        raw.save(&combined);
    }

    // A `d3d8_test.exe` that ran Wine's own `d3d8.dll` measured wined3d, so
    // its counts say nothing about the layer: a Wine without the d3d8
    // family's mtld3d tree, or a process without the d3d8=mtld3d rule.
    if subtest.is_d3d8() && !gpu_hang && !scan::loaded_mtld3d_d3d8(&combined) {
        return Err(format!(
            "{leg}/{subtest}: the test process loaded no mtld3d.dll beside d3d8.dll, so the \
             d3d8.dll it ran is not mtld3d's; the Wine needs the d3d8 family's mtld3d tree \
             (Mach9 v0.7.0 or later) with the install's d3d8.dll in it, and the process the \
             compatdb rule d3d8=mtld3d, which the Makefile exports in WINE_COMPATDB"
        ));
    }

    Ok(SubtestRun {
        result: scan::parse_subtest_output(&combined, signaled)
            .with_site_prefix(subtest.site_prefix()),
        validation_errors,
        gpu_hang,
    })
}

/// Read a pipe on a thread of its own, handing each chunk over as it arrives.
///
/// A pipe nobody reads fills, and the writer blocks on it: a child polled for
/// its budget, or a sampler polled for its own, must never wait on the poller.
/// The thread is never joined, because the end of the pipe is not the caller's
/// to wait for: it ends when the last holder of the write end closes it, and
/// the chunks it still sends after the caller has collected go nowhere, since
/// the send fails once the receiver is dropped.
fn drain_on_thread(mut reader: impl Read + Send + 'static) -> mpsc::Receiver<Vec<u8>> {
    let (chunks, received) = mpsc::channel();
    thread::spawn(move || {
        let mut buf = [0_u8; 8192];
        while let Ok(read @ 1..) = reader.read(&mut buf) {
            if chunks.send(buf[..read].to_vec()).is_err() {
                return;
            }
        }
    });
    received
}

/// The chunks of a subtest's stdout and stderr, as their drain threads hand them over.
struct Pipes {
    out: mpsc::Receiver<Vec<u8>>,
    err: mpsc::Receiver<Vec<u8>>,
}

/// Everything a pipe delivered inside the grace, and whether its end was seen.
struct Drained {
    bytes: Vec<u8>,
    complete: bool,
}

/// Collect a pipe's chunks until it ends or `deadline` passes.
///
/// A pipe that ends delivers every chunk it sent before the caller sees the
/// disconnect, so the bound only ever cuts off what has not arrived.
fn collect_pipe(chunks: &mpsc::Receiver<Vec<u8>>, deadline: Instant) -> Drained {
    let mut bytes = Vec::new();
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        let next = if remaining.is_zero() {
            Err(mpsc::RecvTimeoutError::Timeout)
        } else {
            chunks.recv_timeout(remaining)
        };
        match next {
            Ok(chunk) => bytes.extend_from_slice(&chunk),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Drained {
                    bytes,
                    complete: true,
                };
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                return Drained {
                    bytes,
                    complete: false,
                };
            }
        }
    }
}

/// Say, on stderr and in the raw log, that the output is not all of it.
///
/// The counts are still the counts of what arrived, so the verdict is
/// unchanged; what a reader must not have to guess is that the end of the
/// output is missing rather than absent.
fn report_cut_short(leg: Leg, subtest: Subtest, combined: &mut String) {
    let after = DRAIN_GRACE.as_secs();
    eprintln!(
        "  [{leg}/{subtest}] output cut short: something outside the subtest's process group \
         still held its pipes {after}s after it ended"
    );
    let _ = write!(
        combined,
        "\n[conformance] output cut short after {after}s: something outside the subtest's \
         process group still held its pipes open, so the end of this output is missing\n"
    );
}

/// Wait for `child` to end until `deadline`; `Ok(None)` while it still runs.
///
/// # Errors
///
/// Returns the error of a wait that failed.
fn wait_until(child: &mut Child, deadline: Instant) -> std::io::Result<Option<ExitStatus>> {
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status));
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(None);
        }
        thread::sleep(POLL.min(remaining));
    }
}

/// Reap a child the caller has just killed, waiting at most `budget`.
///
/// # Errors
///
/// Returns why the child was not reaped: it had not ended by the end of
/// `budget`, or the wait failed.
fn reap(child: &mut Child, budget: Duration) -> Result<ExitStatus, String> {
    match wait_until(child, Instant::now() + budget) {
        Ok(Some(status)) => Ok(status),
        Ok(None) => Err(format!(
            "did not exit within {}s of SIGKILL",
            budget.as_secs()
        )),
        Err(e) => Err(format!("could not be waited for: {e}")),
    }
}

/// A helper tool's output, and how it ended.
struct ToolRun {
    /// Its exit status, or why there is none.
    ///
    /// The tool was killed at its deadline, or the wait for it failed.
    status: Result<ExitStatus, String>,
    stdout: Drained,
    stderr: Drained,
}

/// Run a helper tool to its end or to `deadline`, whichever comes first.
///
/// stdin is closed and both outputs are read as they arrive, so a full pipe
/// never holds the tool. A tool still running at `deadline` is killed and
/// reaped within [`REAP_BUDGET`], and its status says so; whatever it printed
/// until then is kept.
///
/// # Errors
///
/// Returns why the tool was never started: `deadline` had already passed, or
/// the spawn failed.
fn run_bounded(command: &mut Command, deadline: Instant) -> Result<ToolRun, String> {
    if Instant::now() >= deadline {
        return Err("was not started: its deadline had passed".to_owned());
    }
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not be started: {e}"))?;
    let out_chunks = drain_on_thread(child.stdout.take().expect("stdout piped"));
    let err_chunks = drain_on_thread(child.stderr.take().expect("stderr piped"));
    let status = match wait_until(&mut child, deadline) {
        Ok(Some(status)) => Ok(status),
        Ok(None) => {
            let _ = child.kill();
            Err(match reap(&mut child, REAP_BUDGET) {
                Ok(_) => "was still running at its deadline and was killed".to_owned(),
                Err(why) => format!("was still running at its deadline, was killed and {why}"),
            })
        }
        Err(e) => Err(format!("could not be waited for: {e}")),
    };
    let stdout = collect_pipe(&out_chunks, Instant::now() + DRAIN_GRACE);
    let stderr = collect_pipe(&err_chunks, Instant::now() + DRAIN_GRACE);
    Ok(ToolRun {
        status,
        stdout,
        stderr,
    })
}

/// Give up on a killed subtest process that did not end, and say where the session stands.
///
/// `step` names the process and what it did not do. The line goes to stderr
/// with the Wine processes still running and a sample of each
/// ([`session_report`]); with a raw dir the raw log keeps what the pipes
/// delivered, then the same line and report. Returns the run's error.
fn report_unreaped(
    launch: &Launch,
    leg: Leg,
    subtest: Subtest,
    raw: Option<&RawTarget>,
    pipes: &Pipes,
    pid: u32,
    step: &str,
) -> String {
    eprintln!("  [{leg}/{subtest}] {step}; the Wine processes still running:");
    let report = session_report(launch, pid);
    eprint!("{report}");
    if let Some(raw) = raw {
        let stdout = collect_pipe(&pipes.out, Instant::now() + DRAIN_GRACE);
        let stderr = collect_pipe(&pipes.err, Instant::now() + DRAIN_GRACE);
        let mut combined = String::from_utf8_lossy(&stdout.bytes).into_owned();
        combined.push_str(&String::from_utf8_lossy(&stderr.bytes));
        let _ = write!(
            combined,
            "\n[conformance] {step}; the leg stops here. The Wine processes still running:\n{report}"
        );
        raw.save(&combined);
    }
    format!(
        "{leg}/{subtest}: {step}, so the leg stops here; the Wine processes still running are \
         listed above"
    )
}

/// The stdout line of a leg that ends on a subtest process nothing could reap.
///
/// CI's leg report matches it with `^(e2e|conformance): NO VERDICT in ` and has
/// the leg run once more.
fn unreaped_line(leg: Leg, subtest: Subtest) -> String {
    format!(
        "conformance: NO VERDICT in {leg}/{subtest}: a test process did not exit after it was killed"
    )
}

/// The run's outcome once a killed subtest process could not be reaped.
///
/// A process killed on the driver's GPU-hang line keeps the hang's verdict:
/// the run reads as a GPU hang, so the caller ends the leg with
/// [`GPU_HANG_EXIT`] and CI's rerun on a fresh machine still applies; the
/// process that did not end is one more sign of the hung GPU, and its account
/// is already on stderr and in the raw log. A process killed at its budget
/// prints [`unreaped_line`] and fails the run with `error`.
///
/// # Errors
///
/// Returns `error` for a process that was not killed on the hang line.
fn unreaped_outcome(
    killed_on_hang: bool,
    leg: Leg,
    subtest: Subtest,
    error: String,
) -> Result<SubtestRun, String> {
    if !killed_on_hang {
        println!("{}", unreaped_line(leg, subtest));
        return Err(error);
    }
    eprintln!(
        "  [{leg}/{subtest}] GPU hang: the driver reported it and the subtest it stopped did not \
         end; the leg ends here"
    );
    Ok(SubtestRun {
        result: scan::parse_subtest_output("", true).with_site_prefix(subtest.site_prefix()),
        validation_errors: 0,
        gpu_hang: true,
    })
}

/// The processes of the run's Wine session, with their state and a sample of each.
///
/// A process belongs to the session when, as `lsof` reports it, it was
/// exec'd from the loader or the wineserver the caller named, or works from a
/// directory in the prefix: a Wine process carries its Windows path as its
/// command, which says nothing about which Wine it is. The process the caller
/// gave up on is listed in any case, since one stuck in its exit may no longer
/// show either. `ps` gives each one's state (`E` is a process in its exit);
/// the samples run at the same time and share one [`SAMPLE_BUDGET`], and each
/// tool is bounded, so the report itself cannot park the run.
fn session_report(launch: &Launch, stuck: u32) -> String {
    let mut text = String::new();
    let server = launch.wineserver.as_ref();
    let marks = SessionMarks {
        images: [Some(launch.wine.as_path()), server.map(|s| s.exe.as_path())]
            .into_iter()
            .flatten()
            .filter_map(|image| fs::canonicalize(image).ok())
            .collect(),
        dirs: server
            .and_then(|s| session_dir(&s.prefix))
            .into_iter()
            .collect(),
    };
    let mut pids = BTreeSet::from([stuck]);
    let tool_deadline = Instant::now() + TOOL_BUDGET;
    match run_bounded(
        Command::new("lsof").args(["-n", "-P", "-w", "-d", "cwd,txt", "-F", "pn"]),
        tool_deadline,
    ) {
        Ok(run) => {
            pids.extend(marks.pids(&String::from_utf8_lossy(&run.stdout.bytes)));
            if let Err(how) = run.status {
                let _ = writeln!(text, "[conformance] lsof {how}; the list may be short");
            }
        }
        Err(why) => {
            let _ = writeln!(
                text,
                "[conformance] lsof {why}; only the subtest process is listed"
            );
        }
    }
    let list = pids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    match run_bounded(
        Command::new("ps").args(["-o", "pid,ppid,stat,etime,command", "-p", list.as_str()]),
        tool_deadline,
    ) {
        Ok(run) => text.push_str(&String::from_utf8_lossy(&run.stdout.bytes)),
        Err(why) => {
            let _ = writeln!(text, "[conformance] ps {why}: {list}");
        }
    }
    let sample_deadline = Instant::now() + SAMPLE_BUDGET;
    let samplers: Vec<_> = pids
        .iter()
        .map(|&pid| {
            (
                pid,
                thread::spawn(move || sample_process(pid, sample_deadline)),
            )
        })
        .collect();
    for (pid, sampler) in samplers {
        let sample = sampler
            .join()
            .unwrap_or_else(|_| "[conformance] the sampler panicked\n".to_owned());
        let _ = write!(text, "[conformance] sample of {pid}:\n{sample}");
    }
    text
}

/// What tells the session's processes from the rest of the machine's, as `lsof` spells paths.
///
/// `lsof` reports resolved paths, so both sets are resolved: the loader the
/// caller names is a link to the image Wine's processes are exec'd from.
struct SessionMarks {
    /// The binaries a session's process is exec'd from: the loader and the wineserver.
    images: Vec<PathBuf>,
    /// The directories a session's process may work from: the prefix.
    dirs: Vec<PathBuf>,
}

impl SessionMarks {
    /// The pids in an `lsof -F pn` report that run one of the images or work in one of the dirs.
    ///
    /// The report is a `p<pid>` line per process followed by an `n<path>`
    /// line per file; other field lines are skipped.
    fn pids(&self, report: &str) -> BTreeSet<u32> {
        let mut pids = BTreeSet::new();
        let mut current = None;
        for line in report.lines() {
            if let Some(pid) = line.strip_prefix('p') {
                current = pid.parse().ok();
            } else if let (Some(pid), Some(path)) = (current, line.strip_prefix('n'))
                && self.marks(Path::new(path))
            {
                pids.insert(pid);
            }
        }
        pids
    }

    /// Whether `path` is one of the images or lies in one of the dirs.
    fn marks(&self, path: &Path) -> bool {
        self.images.iter().any(|image| path == image)
            || self.dirs.iter().any(|dir| path.starts_with(dir))
    }
}

/// A directory the session's processes are recognised in, resolved.
///
/// The filesystem root is none: every process works from somewhere under it.
fn session_dir(dir: &Path) -> Option<PathBuf> {
    fs::canonicalize(dir)
        .ok()
        .filter(|dir| dir.parent().is_some())
}

/// What was sampled before a timed-out subtest's group was killed.
struct TimeoutSamples {
    /// The subtest process itself.
    process: String,
    /// The wineserver of its prefix, or why none was sampled.
    wineserver: String,
}

/// Sample the timed-out process and the wineserver of its prefix.
///
/// The two samplers run at the same time and share the one [`SAMPLE_BUDGET`],
/// which starts here: the search for the server runs inside it too, so the
/// second account never delays the kill past what the process sample alone
/// would have cost.
fn sample_timed_out(pid: u32, wineserver: Option<&Wineserver>) -> TimeoutSamples {
    let deadline = Instant::now() + SAMPLE_BUDGET;
    let sampling_server = wineserver.map(|server| {
        let exe = server.exe.clone();
        let prefix = server.prefix.clone();
        thread::spawn(move || sample_wineserver(&exe, &prefix, deadline))
    });
    let process = sample_process(pid, deadline);
    let wineserver = sampling_server.map_or_else(
        || "[conformance] no wineserver was sampled: the runner was given none\n".to_owned(),
        |sampler| {
            sampler.join().unwrap_or_else(|_| {
                "[conformance] no wineserver was sampled: the sampler panicked\n".to_owned()
            })
        },
    );
    TimeoutSamples {
        process,
        wineserver,
    }
}

/// A `sample` of the wineserver serving `prefix`, or why none was taken.
///
/// Nothing but that prefix's own server is read: every other checkout on the
/// machine runs one of its own, and the subtest's hang says nothing about
/// theirs. A server that cannot be found leaves the text saying so, since a
/// missing second account must not cost the run its first one.
fn sample_wineserver(exe: &Path, prefix: &Path, deadline: Instant) -> String {
    match find_wineserver(exe, prefix, deadline) {
        Ok(pid) => format!(
            "[conformance] wineserver {pid} ({}) serving {}\n{}",
            exe.display(),
            prefix.display(),
            sample_process(pid, deadline)
        ),
        Err(why) => format!("[conformance] no wineserver was sampled: {why}\n"),
    }
}

/// The pid of the wineserver `exe` that serves `prefix`, if one runs.
///
/// Two conditions, both exact, because a sample of the wrong server is worse
/// than none. The process has to have been exec'd from that binary, so a
/// server of another Wine install (or of another checkout's isolated clone of
/// one) is not read on the strength of its name. And its working directory has
/// to be this prefix's server directory, which is the server's own statement
/// of what it serves (see [`server_dir_for`]). Both tools run until `deadline`
/// at the latest.
///
/// The binary counts by the path it was named by and by the path that resolves
/// to: the loader starts a server from beside its own libraries, whose path it
/// resolves, so in a tree whose `bin` is a link, as in Mach9's `wine.app`
/// layout, that server runs under the link's target.
///
/// # Errors
///
/// Returns why no server was found: the prefix could not be read, `ps` could
/// not be run, or nothing matched both conditions.
fn find_wineserver(exe: &Path, prefix: &Path, deadline: Instant) -> Result<u32, String> {
    let dir = server_dir_name(prefix)?;
    let table = process_table(deadline)?;
    let resolved = fs::canonicalize(exe).ok();
    let exes: Vec<&Path> = std::iter::once(exe).chain(resolved.as_deref()).collect();
    wineserver_pids(&table, &exes)
        .into_iter()
        .find(|&pid| serves_server_dir(pid, &dir, deadline))
        .ok_or_else(|| {
            format!(
                "no {} runs with the server directory {dir} of {}",
                exe.display(),
                prefix.display()
            )
        })
}

/// Every process's pid and executable path, one per line, as `ps` reports them.
///
/// # Errors
///
/// Returns why the process table could not be read by `deadline`.
fn process_table(deadline: Instant) -> Result<String, String> {
    let run = run_bounded(Command::new("ps").args(["-Ao", "pid=,comm="]), deadline)
        .map_err(|why| format!("ps {why}"))?;
    match run.status {
        Ok(status) if status.success() => {
            Ok(String::from_utf8_lossy(&run.stdout.bytes).into_owned())
        }
        Ok(status) => Err(format!("ps ended with {status}")),
        Err(how) => Err(format!("ps {how}")),
    }
}

/// The pids in a `ps -Ao pid=,comm=` table whose executable is exactly one of `exes`.
fn wineserver_pids(table: &str, exes: &[&Path]) -> Vec<u32> {
    table
        .lines()
        .filter_map(|line| {
            let (pid, command) = line.trim_start().split_once(' ')?;
            if exes.contains(&Path::new(command.trim())) {
                pid.parse().ok()
            } else {
                None
            }
        })
        .collect()
}

/// Whether the process's working directory is the server directory `dir`.
///
/// Read through `lsof`, which reports the directory a process is in whether or
/// not it still holds anything else. A process that cannot be read at all is
/// not this prefix's server as far as the search goes: the caller then reports
/// that none was found rather than sampling one it could not identify, and so
/// is one `lsof` could not report on by `deadline`.
fn serves_server_dir(pid: u32, dir: &str, deadline: Instant) -> bool {
    let pid = pid.to_string();
    let Ok(run) = run_bounded(
        Command::new("lsof").args(["-w", "-a", "-d", "cwd", "-Fn", "-p", pid.as_str()]),
        deadline,
    ) else {
        return false;
    };
    cwd_is_server_dir(&String::from_utf8_lossy(&run.stdout.bytes), dir)
}

/// Whether an `lsof -Fn` report of one process's cwd names `dir`.
///
/// The report is one `n<path>` line per file, and the search asked for the
/// working directory alone, so any path in it is that directory.
fn cwd_is_server_dir(report: &str, dir: &str) -> bool {
    report
        .lines()
        .filter_map(|line| line.strip_prefix('n'))
        .any(|path| Path::new(path).file_name().is_some_and(|name| name == dir))
}

/// The name of the directory a wineserver serves `prefix` from.
///
/// # Errors
///
/// Returns why the prefix could not be read.
fn server_dir_name(prefix: &Path) -> Result<String, String> {
    let meta = fs::metadata(prefix)
        .map_err(|e| format!("the prefix {} could not be read: {e}", prefix.display()))?;
    Ok(server_dir_for(meta.dev(), meta.ino()))
}

/// The directory name wineserver derives from a prefix's device and inode.
///
/// A server creates `/tmp/.wine-<uid>/server-<dev>-<ino>` for the prefix it
/// serves, both numbers in hex, and works from there for its whole life. Two
/// prefixes cannot share a name, and a prefix reached by another spelling of
/// its path still gets the same one, so the pair is what identifies a running
/// server's prefix rather than the string the caller happened to pass.
fn server_dir_for(dev: u64, ino: u64) -> String {
    format!("server-{dev:x}-{ino:x}")
}

/// A `sample` of the process, taken while it still runs.
///
/// The kill that follows leaves a raw log ending in `TIMED OUT` and the
/// process's own log silent on a thread parked in a syscall, so the sample is
/// the one account of where a hang was. The report is read from the tool's
/// stdout ([`SAMPLE_REPORT`]) and leaves no file behind. The tool's stderr and
/// how it ended stay in the text when it fails, so a process it could not read
/// is reported rather than dropped, and a sampler still running at `deadline`
/// is killed and the text says so.
fn sample_process(pid: u32, deadline: Instant) -> String {
    let pid = pid.to_string();
    let run = match run_bounded(
        Command::new("sample").args([
            pid.as_str(),
            SAMPLE_SECONDS,
            "-mayDie",
            "-file",
            SAMPLE_REPORT,
        ]),
        deadline,
    ) {
        Ok(run) => run,
        Err(why) => return format!("[conformance] sample {why}\n"),
    };
    let ended = run.status;
    let (out, err) = (run.stdout, run.stderr);
    let mut text = String::from_utf8_lossy(&out.bytes).into_owned();
    let stderr = String::from_utf8_lossy(&err.bytes).into_owned();
    if !out.complete || !err.complete {
        let _ = write!(
            text,
            "\n[conformance] the sample's own output was cut short after {}s\n",
            DRAIN_GRACE.as_secs()
        );
    }
    match ended {
        Ok(status) if status.success() => {}
        Ok(status) => {
            let _ = write!(
                text,
                "\n[conformance] sample ended with {status}:\n{stderr}"
            );
        }
        Err(how) => {
            let _ = write!(text, "\n[conformance] sample {how}:\n{stderr}");
        }
    }
    text
}

/// Say on stderr that the subtest ran out of budget, and keep its samples.
///
/// With a raw dir each sample is a file beside the raw log and the line names
/// both, the process's first and its prefix's wineserver second. Without one
/// nothing is kept, so the samples themselves follow the line.
fn report_timeout(
    leg: Leg,
    subtest: Subtest,
    timeout: Duration,
    samples: &TimeoutSamples,
    raw: Option<&RawTarget>,
) {
    let after = timeout.as_secs();
    if let Some(raw) = raw {
        raw.save_sample(&samples.process);
        raw.save_wineserver_sample(&samples.wineserver);
        eprintln!(
            "  [{leg}/{subtest}] TIMED OUT after {after}s; the process and the wineserver of its \
             prefix were sampled before the kill: {} and {}",
            raw.dir.join(raw.sample_file_name()).display(),
            raw.dir.join(raw.wineserver_sample_file_name()).display()
        );
    } else {
        eprintln!(
            "  [{leg}/{subtest}] TIMED OUT after {after}s; the process and the wineserver of its \
             prefix were sampled before the kill (set MTLD3D_CONFORMANCE_RAW_DIR to keep the \
             samples as files):"
        );
        eprint!("{}", samples.process);
        eprint!("{}", samples.wineserver);
    }
}

/// Drain stderr on a thread of its own, raising `hung` on the GPU-hang line.
///
/// A chunk is a line, so the line is seen while the process still runs and
/// the poll loop can kill it on the flag instead of waiting out the budget.
/// Every byte is handed over, invalid UTF-8 included: the check reads a lossy
/// copy of each line and the drain never stops on one.
fn drain_stderr_on_thread(
    stderr: impl Read + Send + 'static,
    hung: Arc<AtomicBool>,
) -> mpsc::Receiver<Vec<u8>> {
    let (chunks, received) = mpsc::channel();
    thread::spawn(move || {
        let mut reader = BufReader::new(stderr);
        let mut line = Vec::new();
        while let Ok(1..) = reader.read_until(b'\n', &mut line) {
            if is_gpu_hang_line(&String::from_utf8_lossy(&line)) {
                hung.store(true, Ordering::Relaxed);
            }
            if chunks.send(std::mem::take(&mut line)).is_err() {
                return;
            }
        }
    });
    received
}

/// Whether a stderr line is the driver reporting a hung GPU.
fn is_gpu_hang_line(line: &str) -> bool {
    GPU_HANG_MARKERS.iter().any(|marker| line.contains(marker))
}

/// Start the prefix's wineserver session again, and say how that went.
///
/// win32u keeps a session's display state (the current and the registry mode
/// of every display, and the mode list) in volatile registry keys, which a
/// server builds afresh from the display when it starts and drops when it
/// ends. So a new session is the one way back to the state the leg started
/// in: a mode-set cannot do it, since the display's own mode need not be one
/// win32u lists. Under `EmulateModeset` upstream Wine's win32u lists every
/// size at 60 Hz and the display's own rate only above 60, and winemac
/// reports that rate truncated to whole hertz, so on a display below 60 Hz (a
/// 59.94 Hz monitor reads 59) the current mode is no listed one and the test's
/// restore of it is refused. A display at 60 Hz matches the 60 Hz entries, and
/// one above lists its own rate. Mach9's Wine lists the display's own rate
/// below 60 Hz too, so the restore passes there; the restart stays for the
/// Wines that still refuse it.
///
/// The steps are the ones the Makefile ends its prefix configuration with:
/// end the server, wait for it to go, start a persistent one, boot the prefix
/// in it, and check that a server is left running. They run under the lock
/// that configuration holds while it ends and boots a server (see
/// [`PREFIX_LOCK_FILE`]), so a leg configuring the same prefix meanwhile
/// waits rather than booting a second server beside this one. The lock is
/// asked for again until `budget` runs out, and the run says so when it was
/// never obtained. Ending the server still ends every process of the session,
/// any other run's in that prefix included, which is why only a subtest that
/// reported a refused restore leads here; on a display where the restore
/// works nothing is restarted. A step that fails is reported and the run goes
/// on: a session that could not be started is started by the next subtest's
/// own process.
fn restart_session(launch: &Launch, budget: Duration) -> String {
    const WHY: &str = "the subtest could not restore the display modes it changed";
    let Some(server) = &launch.wineserver else {
        return format!(
            "{WHY}, and the runner was given no wineserver to restart, so what runs next in the \
             prefix starts from the mode it left"
        );
    };
    let started = Instant::now();
    let deadline = started + budget;
    let lock_path = server.prefix.join(PREFIX_LOCK_FILE);
    // Held to the end of this function: the lock goes with the descriptor.
    let _lock = match lock_prefix(&lock_path, deadline) {
        Ok(lock) => lock,
        Err(why) => {
            return format!(
                "{WHY}, and the prefix's configure lock {} {why}, so the session was not \
                 restarted and what runs next starts from the mode it left",
                lock_path.display()
            );
        }
    };
    // `-k` and `-w` find nothing to end when no server runs, which is no
    // failure here; what matters is that the new one starts, boots and stays.
    let steps: [(&Path, &str, bool); 5] = [
        (server.exe.as_path(), "-k", false),
        (server.exe.as_path(), "-w", false),
        (server.exe.as_path(), "-p", true),
        (launch.wine.as_path(), "wineboot", true),
        (server.exe.as_path(), "-k0", true),
    ];
    for (tool, arg, must_succeed) in steps {
        match run_tool(tool, arg, &server.prefix, deadline, budget) {
            Ok(status) if status.success() || !must_succeed => {}
            Ok(status) => {
                return format!(
                    "{WHY}; restarting the prefix's wineserver session failed: `{} {arg}` ended \
                     with {status}",
                    tool.display()
                );
            }
            Err(why) => {
                return format!(
                    "{WHY}; restarting the prefix's wineserver session failed: `{} {arg}` {why}",
                    tool.display()
                );
            }
        }
    }
    format!(
        "{WHY}, so the prefix's wineserver session was started again in {}s and what runs next \
         starts from the display's own mode",
        started.elapsed().as_secs()
    )
}

/// The prefix's configure lock, as the Makefile names it under the prefix.
///
/// `configure-test-prefix` holds an exclusive flock(2) on this file (through
/// `lockf`, whose locks are flock locks) while it ends and boots the prefix's
/// server; the Makefile's `TEST_PREFIX_LOCK` is the same path.
const PREFIX_LOCK_FILE: &str = ".mtld3d-configure.lock";

/// How often a held configure lock is asked for again.
const LOCK_RETRY: Duration = Duration::from_millis(100);

/// Take the exclusive flock on `path`, asking again until `deadline`.
///
/// The file is created when it does not exist yet, as `lockf -k` does.
/// `File::try_lock` is flock(2) with `LOCK_NB` on macOS, the same lock
/// `lockf` holds. The lock is released when the returned file is dropped. The
/// descriptor is close-on-exec, so the persistent server and the residents
/// the restart starts never inherit it and the lock ends with the restart.
///
/// # Errors
///
/// Returns why the lock was not obtained: the file could not be opened,
/// another holder kept it until `deadline`, or the lock call failed for a
/// reason other than a holder ([`retry_lock`]).
fn lock_prefix(path: &Path, deadline: Instant) -> Result<fs::File, String> {
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| format!("could not be opened: {e}"))?;
    retry_lock(|| file.try_lock(), deadline, LOCK_RETRY)?;
    Ok(file)
}

/// Ask `try_lock` for the lock until it is granted or `deadline` passes.
///
/// Only `WouldBlock`, another holder, is worth asking again; any other
/// error ends the wait at once and is named, since asking again would only
/// repeat it for the rest of the budget.
///
/// # Errors
///
/// Returns why the lock was not obtained.
fn retry_lock(
    mut try_lock: impl FnMut() -> Result<(), fs::TryLockError>,
    deadline: Instant,
    retry: Duration,
) -> Result<(), String> {
    loop {
        match try_lock() {
            Ok(()) => return Ok(()),
            Err(fs::TryLockError::WouldBlock) => {}
            Err(fs::TryLockError::Error(e)) => return Err(format!("could not be locked: {e}")),
        }
        if Instant::now() >= deadline {
            return Err("stayed held by another run until the restart's budget ran out".to_owned());
        }
        thread::sleep(retry);
    }
}

/// Run one step of [`restart_session`] with its output discarded, until `deadline`.
///
/// No stream is inherited: the persistent server and the residents
/// `wineboot` leaves behind outlive the step, and a pipe they inherited would
/// stay open for as long as they run. The prefix is named explicitly, as is
/// the synchronization the subtests run under (`WINEMSYNC`), so the server
/// started here is the one the next subtest attaches to; the boot also gets
/// the subtest's debug and DLL-override settings, so it installs nothing and
/// prints nothing. A step still running at `deadline` is killed, the step
/// itself and not what it started, and reaped within [`REAP_BUDGET`]; `budget`
/// is only named in the reason.
fn run_tool(
    tool: &Path,
    arg: &str,
    prefix: &Path,
    deadline: Instant,
    budget: Duration,
) -> Result<ExitStatus, String> {
    let mut child = Command::new(tool)
        .arg(arg)
        .env("WINEPREFIX", prefix)
        .env("WINEMSYNC", "1")
        .env("WINEDEBUG", "-all")
        .env("WINEDLLOVERRIDES", HEADLESS_DLL_OVERRIDES)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("could not be started: {e}"))?;
    match wait_until(&mut child, deadline) {
        Ok(Some(status)) => Ok(status),
        Ok(None) => {
            let _ = child.kill();
            let unreaped = reap(&mut child, REAP_BUDGET)
                .map_or_else(|why| format!(", and it {why}"), |_| String::new());
            Err(format!(
                "was still running at the end of the restart's {}s budget and was killed{unreaped}",
                budget.as_secs()
            ))
        }
        Err(e) => Err(format!("could not be waited for: {e}")),
    }
}

/// SIGKILL the child's process group: the child and everything it forked.
///
/// The child is its own group leader (`process_group(0)` at spawn), so the
/// group id is its pid. A group that is already gone is not an error. The
/// e2e runner keeps the same function for the same reason; the two runners
/// are separate binaries with no crate between them for a process helper.
fn kill_group(child: &Child) {
    let Ok(pid) = i32::try_from(child.id()) else {
        return;
    };
    // SAFETY: kill(2) with a negative pid signals the group; it touches no
    // memory of ours and a stale id is reported as ESRCH, not acted on.
    unsafe {
        let _ = libc::kill(-pid, libc::SIGKILL);
    }
}

/// How the process ended, as the raw log's last line.
///
/// A process that ends without the framework's summary is a crash whatever
/// else its output holds, and this line is what tells the shapes apart. Wine
/// ends a process with an unhandled Win32 exception through the exception
/// code, of which unix keeps the low byte, so an access violation
/// (`0xC0000005`) reads as `code 5`. A run that reached its summary exits
/// with the framework's failure count capped at 255, which the layer carries
/// through the `TerminateProcess` its detach ends the process with. A signal
/// is the number alone (11 `SIGSEGV`, 10 `SIGBUS`, 6 `SIGABRT`, 9 `SIGKILL`):
/// the scanner's crash markers are signal names, and a name here would turn
/// a fault the process survived into a crash.
fn exit_trailer(status: ExitStatus) -> String {
    match (status.code(), status.signal()) {
        (Some(code), _) => format!("[conformance] subtest exited: code {code}"),
        (None, Some(signal)) => format!("[conformance] subtest exited: signal {signal}"),
        (None, None) => "[conformance] subtest exited: unknown status".to_owned(),
    }
}

/// Keep the `MTLD3D_CONFIG_<KEY>` variables among `inherited` out of `command`'s environment.
///
/// Each sets one option below `MTLD3D_CONFIG`, so one that [`config_entries`]
/// does not name would reach the subtest from the caller's shell and change
/// what a baseline records.
fn remove_option_variables(command: &mut Command, inherited: impl IntoIterator<Item = OsString>) {
    for name in inherited {
        if name.as_encoded_bytes().starts_with(b"MTLD3D_CONFIG_") {
            command.env_remove(name);
        }
    }
}

/// The `MTLD3D_CONFIG` a subtest runs under.
///
/// `shaderCache.enable=false`: disable the persistent on-disk shader cache
/// (`mtld3d_shaders.bin`) for every conformance run so the DLL compiles
/// shaders fresh each run — a change to the shader translator (or a
/// `SHADER_CACHE_SCHEMA` bump) is always reflected without having to delete a
/// stale cache by hand.
///
/// `shader.asyncCompile=false`: a draw whose shader or pipeline is still
/// building is kept in its frame, whose submission waits for the build,
/// rather than being left out. The suite reads back the frame a check draws,
/// usually its first, and the answer has to be the draw's, not the clear's.
///
/// `color.hdr.enable=false`: the shipped default is on, but it resolves off
/// the running machine's panel, so an EDR Mac would present through the
/// tone-mapping shader while another machine blits. The baseline has to mean
/// the same thing on every machine that runs it, so pin the SDR path here.
///
/// The leg's variant appends its own entries: the `scale` variant sets the
/// reduced `render.scale` its leg is measured at. A kept run adds `log.dir`,
/// so the process's log file lands beside its raw output.
fn config_entries(leg: Leg, raw: Option<&RawTarget>) -> String {
    let mut entries = format!(
        "shaderCache.enable=false;shader.asyncCompile=false;color.hdr.enable=false{}",
        leg.variant.config_entries()
    );
    if let Some(raw) = raw {
        let _ = write!(entries, ";log.dir={}", raw.log_dir_dos());
    }
    entries
}

/// Where one subtest's raw output and its process's log file go.
///
/// `<dir>/<leg>-<subtest>[-<attempt>].log` for the output and a directory of
/// the same stem for the log file, one per process, so the layer's retention
/// of ten logs per executable never prunes one run's log to make room for
/// another's. A timed-out process's sample is `<stem>.sample.txt` beside them,
/// and the sample of the wineserver it was waiting on `<stem>.wineserver-sample.txt`.
struct RawTarget {
    dir: PathBuf,
    stem: String,
}

impl RawTarget {
    fn new(dir: &Path, leg: Leg, subtest: Subtest, attempt: Option<u32>) -> Self {
        let stem = attempt.map_or_else(
            || format!("{leg}-{subtest}"),
            |n| format!("{leg}-{subtest}-{n}"),
        );
        Self {
            dir: dir.to_path_buf(),
            stem,
        }
    }

    /// The log directory as the test process names it.
    ///
    /// The layer reads `log.dir` on the Windows side, where the unix root is
    /// drive `Z:`, the same convention the e2e legs use for their `LOG_DIR`.
    fn log_dir_dos(&self) -> String {
        format!("Z:{}", self.dir.join(&self.stem).display())
    }

    /// The file the sample of a timed-out process is kept as, beside the raw log.
    fn sample_file_name(&self) -> String {
        format!("{}.sample.txt", self.stem)
    }

    /// The file the sample of that process's wineserver is kept as, beside it.
    fn wineserver_sample_file_name(&self) -> String {
        format!("{}.wineserver-sample.txt", self.stem)
    }

    /// Persist the raw output; a failure is reported and never fails the run.
    fn save(&self, combined: &str) {
        self.write(&format!("{}.log", self.stem), combined);
    }

    /// Persist the sample of a timed-out process; a failure is reported and never fails the run.
    fn save_sample(&self, sample: &str) {
        self.write(&self.sample_file_name(), sample);
    }

    /// Persist that process's wineserver sample; a failure is reported and never fails the run.
    fn save_wineserver_sample(&self, sample: &str) {
        self.write(&self.wineserver_sample_file_name(), sample);
    }

    fn write(&self, file_name: &str, text: &str) {
        if let Err(e) = fs::create_dir_all(&self.dir) {
            eprintln!(
                "  [conformance] could not create raw dir {}: {e}",
                self.dir.display()
            );
            return;
        }
        let path = self.dir.join(file_name);
        if let Err(e) = fs::write(&path, text) {
            eprintln!("  [conformance] could not write {}: {e}", path.display());
        }
    }
}

/// Print a deduplicated, number-normalised summary of any Metal API-validation messages.
///
/// The subtest logged them rather than aborting — the layer runs in `nslog`
/// mode. A message prints as its opening line plus its detail lines, indented
/// under it: the opening line names the check that fired (`Sampler Descriptor
/// Validation`) and the detail names what failed it. Returns how many distinct
/// messages were printed, which is what the leg gates on.
fn report_validation_errors(leg: Leg, subtest: Subtest, stderr: &str) -> usize {
    let seen = validation_errors(stderr);
    for msg in &seen {
        let mut lines = msg.lines();
        if let Some(header) = lines.next() {
            eprintln!("  [{leg}/{subtest}] metal-validation: {header}");
        }
        for detail in lines {
            eprintln!("      {detail}");
        }
    }
    seen.len()
}

/// The distinct Metal API-validation error messages in a subtest's stderr.
///
/// A recognised line opens a message and the lines under it are its detail,
/// which is where the layer names the property it rejected. Volatile addresses
/// and counts collapse to `N` so a repeated message reports once. The layer's
/// warnings never reach here (the run switches them off), so every match is
/// misuse.
fn validation_errors(stderr: &str) -> BTreeSet<String> {
    let lines: Vec<&str> = stderr.lines().collect();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut i = 0;
    while i < lines.len() {
        if !opens_validation_message(lines[i].trim()) {
            i += 1;
            continue;
        }
        let mut msg = normalize_numbers(lines[i].trim());
        i += 1;
        let mut detail = 0;
        while i < lines.len() && continues_validation_message(lines[i]) {
            if detail < MAX_DETAIL_LINES {
                msg.push('\n');
                msg.push_str(&normalize_numbers(lines[i].trim()));
            } else if detail == MAX_DETAIL_LINES {
                msg.push_str("\n…");
            }
            detail += 1;
            i += 1;
        }
        seen.insert(msg);
    }
    seen
}

/// Whether a line opens a Metal API-validation message.
///
/// The layer heads a multi-line report with the check that fired
/// (`… Validation`) and also emits stand-alone error lines carrying no such
/// header, so both shapes open one. Its start-up notice is not an error.
fn opens_validation_message(line: &str) -> bool {
    line.contains("does not match")
        || line.contains("is missing from")
        || line.contains("must be <=")
        || line.contains("incorrect type of texture")
        || line.contains("Insufficient")
        || line.contains("exceeds the limit")
        || (line.contains(" Validation") && !line.contains("Validation Enabled"))
}

/// Whether a line is detail under the validation message above it.
///
/// The layer writes its detail lines unadorned, so a message runs until
/// something the run can attribute to another writer: the next `NSLog` line,
/// a Wine channel line, or a blank line.
fn continues_validation_message(line: &str) -> bool {
    let line = line.trim();
    !line.is_empty() && !is_nslog_line(line) && !is_wine_channel_line(line)
}

/// Whether a line carries an `NSLog` timestamp (`YYYY-MM-DD HH:MM:SS.mmm …`).
fn is_nslog_line(line: &str) -> bool {
    let b = line.as_bytes();
    b.len() > 10
        && b[..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit)
}

/// Whether a line is Wine's own channel output (`0000:err:d3d9:…`).
fn is_wine_channel_line(line: &str) -> bool {
    let Some((id, rest)) = line.split_once(':') else {
        return false;
    };
    id.len() >= 4
        && id.bytes().all(|b| b.is_ascii_hexdigit())
        && matches!(
            rest.split(':').next(),
            Some("err" | "warn" | "fixme" | "trace")
        )
}

/// Collapse hex literals (`0x…`) and decimal runs to `N`.
///
/// Volatile addresses and counts then don't defeat deduplication.
fn normalize_numbers(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'0' && i + 1 < bytes.len() && (bytes[i + 1] | 0x20) == b'x' {
            i += 2;
            while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                i += 1;
            }
            out.push_str("0xN");
        } else if c.is_ascii_digit() {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            out.push('N');
        } else {
            out.push(c as char);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests;
