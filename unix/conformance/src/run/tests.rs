//! Unit tests for the Metal-validation gate and the GPU-hang stop.
//!
//! The recogniser picks the layer's error messages out of a subtest's stderr,
//! keeps the detail lines under each one, collapses volatile numbers so a
//! repeated message reports once, and leaves ordinary Wine and Metal chatter
//! alone. The gate then fails a leg for any message that survives: after the
//! warning filter there is no benign one left.
//!
//! The spawn tests let `/bin/sh` play Wine and a script play the test binary.
//! The driver's hang line has to stop the subtest within seconds, not at its
//! budget, and has to mark the run so its counts never reach a baseline. The
//! raw log has to end with how the process ended, since a run without the
//! framework's summary is a crash whose shape only that line tells, and the
//! process has to be handed a `log.dir` beside its raw output so its log file
//! reaches whoever reads the raw dir. A process that runs out of its budget
//! has to be sampled before the kill, with the sample kept beside the raw log
//! and named on its `TIMED OUT` line: the kill leaves no other account of
//! where the process was. The sample is kept there only: `sample` leaves no
//! copy of it in `/tmp`. Its `TIMED OUT` line names the wineserver sample
//! too, and that file says why it holds no stacks when no server was looked
//! for. A pipe a process outside the subtest's group still
//! holds after the subtest is gone must not park the run: the collection ends
//! at its grace with what arrived, and the raw log says it was cut short.
//!
//! A subtest that reports a refused display-mode restore has to be followed
//! by a new session of its prefix, in the Makefile's order (end the server,
//! wait for it, start a persistent one, boot, check one stayed), with the
//! prefix and `WINEMSYNC` named, the raw log saying so and still ending in how
//! the process ended. A subtest that reports none restarts nothing, nor does a
//! run that ends on a GPU hang. A configure lock `lockf` holds leaves the
//! session alone; only a holder makes the lock be asked for again, and any
//! other lock error is named at once. A step that fails is reported without
//! failing the run, and one still running at the restart's deadline is killed
//! rather than waited for.
//!
//! Which server to sample is decided on a process table and a working
//! directory, so the decision is tested on both rather than on the machine's
//! own processes: a name alone must never pick another checkout's server, and
//! a server counts as this prefix's only when the directory it works from is
//! the one that prefix's device and inode name.
//!
//! Every wait the runner makes after a kill, and every helper tool it runs,
//! ends at a bound: a killed process that has not ended by its reap budget is
//! given up on with a reason, and a tool past its deadline is killed with what
//! it printed kept. The processes a stuck subtest's session is reported with
//! are picked from an `lsof` report by the exact loader and server images and
//! by the prefix, never by a name that only starts like one, nor by the
//! filesystem root.

use std::{
    collections::BTreeSet,
    ffi::OsStr,
    fs,
    io::{BufRead as _, BufReader},
    os::unix::fs::PermissionsExt as _,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant, SystemTime},
};

use super::{
    DEFAULT_TIMEOUT, Launch, PREFIX_LOCK_FILE, SessionMarks, Wineserver, config_entries,
    cwd_is_server_dir, is_gpu_hang_line, normalize_numbers, reap, remove_option_variables,
    restart_session, retry_lock, run_bounded, run_subtest, server_dir_for, session_dir,
    unreaped_outcome, validation_errors, validation_gate_failed, wineserver_pids,
};
use crate::model::{Arch, Leg, ShaderLanguage, Subtest, Variant};

/// The two draw errors the mismatched-sampler-type case logs, with the layer's pixel entry point.
const MISMATCHED_SAMPLER: &str = "\
0000:err:d3d9: something unrelated\n\
2026-08-28 11:59:31.778 wine[27403:71732] Draw Errors Validation\n\
Fragment Function(mtld3d_ps): incorrect type of texture (MTLTextureType2D) bound at Texture binding at index 0 (expect MTLTextureType3D) for s0[0].\n\
Fragment Function(mtld3d_ps): incorrect type of texture (MTLTextureType3D) bound at Texture binding at index 0 (expect MTLTextureType2D) for s0[0].\n";

/// The rejected sampler descriptor a paravirtual GPU logged, verbatim.
const REJECTED_SAMPLER_DESCRIPTOR: &str = "\
2026-08-28 11:59:28.959 wine[27403:71131] Metal API Validation Enabled\n\
2026-08-28 11:59:31.778 wine[27403:71732] Sampler Descriptor Validation\n\
MTLSamplerAddressModeMirrorClampToEdge is not supported on this device\n";

#[test]
fn draw_errors_are_detail_of_one_message() {
    let seen = validation_errors(MISMATCHED_SAMPLER);
    assert_eq!(seen.len(), 1, "one report, not one per line: {seen:?}");
    let msg = seen.iter().next().unwrap();
    assert_eq!(msg.lines().count(), 3, "banner and both draw errors: {msg}");
    assert!(validation_gate_failed(seen.len()));
}

#[test]
fn the_rejected_property_is_kept() {
    let seen = validation_errors(REJECTED_SAMPLER_DESCRIPTOR);
    assert_eq!(seen.len(), 1, "{seen:?}");
    let msg = seen.iter().next().unwrap();
    assert!(
        msg.contains("Sampler Descriptor Validation")
            && msg.contains("MTLSamplerAddressModeMirrorClampToEdge is not supported"),
        "the header alone does not say which property was rejected: {msg}"
    );
}

#[test]
fn a_message_ends_at_the_next_writer() {
    let stderr = "\
2026-08-28 11:59:31.778 wine[27403:71732] Sampler Descriptor Validation\n\
MTLSamplerAddressModeMirrorClampToEdge is not supported on this device\n\
0000:err:d3d9: unrelated, and not this message's detail\n\
2026-08-28 11:59:32.001 wine[27403:71732] Buffer Validation\n\
Insufficient buffer size at buffer binding at index 2\n";
    let seen = validation_errors(stderr);
    assert_eq!(seen.len(), 2, "{seen:?}");
    assert!(
        seen.iter().all(|msg| !msg.contains("unrelated")),
        "a Wine channel line was swallowed as detail: {seen:?}"
    );
}

#[test]
fn one_error_repeated_per_draw_reports_once() {
    let line = "2026-08-28 11:59:31.778 wine[27403:71732] Buffer Validation: \
                Insufficient buffer size at buffer binding at index 2";
    let stderr = format!("{line} 0x600002a1c000\n{line} 0x600002b40480\n");
    assert_eq!(validation_errors(&stderr).len(), 1);
}

#[test]
fn ordinary_output_logs_nothing() {
    let stderr = "\
        d3d9_test.exe: 1234 tests executed (0 marked as todo, 0 failures), 3 skipped.\n\
        visual.c:9100: Test failed: Got unexpected colour 0x00000000.\n\
        Metal API Validation Enabled\n";
    assert!(validation_errors(stderr).is_empty());
    assert!(!validation_gate_failed(0));
}

#[test]
fn numbers_and_addresses_collapse() {
    assert_eq!(
        normalize_numbers("texture at index 3 (0xdeadbeef) must be <= 16"),
        "texture at index N (0xN) must be <= N"
    );
}

/// The two lines a paravirtual GPU's driver printed on a hosted CI runner, verbatim.
const DRIVER_HANG: &str = "2026-09-05 05:23:06.572 wine[86111:201735] Execution of the command \
    buffer was aborted due to an error during execution. Caused GPU Hang Error \
    (00000003:kIOAccelCommandBufferCallbackErrorHang)";
const DRIVER_IGNORED: &str = "2026-09-05 05:23:06.667 wine[86111:201735] Execution of the \
    command buffer was aborted due to an error during execution. Ignored (for causing \
    prior/excessive GPU errors) (00000004:kIOAccelCommandBufferCallbackErrorSubmissionsIgnored)";

#[test]
fn the_drivers_hang_lines_are_recognised_and_nothing_else_is() {
    assert!(is_gpu_hang_line(DRIVER_HANG));
    assert!(is_gpu_hang_line(DRIVER_IGNORED));
    for line in [
        "2026-08-28 11:59:28.959 wine[27403:71131] Metal API Validation Enabled",
        "visual.c:9100: Test failed: Got unexpected colour 0x00000000.",
        "0000:err:d3d9: GPU hang is not what this line reports",
    ] {
        assert!(!is_gpu_hang_line(line), "{line}");
    }
}

/// A script in a fresh directory under the temp dir, run as `sh <script> <subtest>`.
///
/// `/bin/sh` plays Wine and the script plays `d3d9_test.exe`; `run_subtest`
/// only asks that the exe be a file. A script that has to outlive its lines
/// sleeps in a child of its own, which holds the pipes past the shell: the
/// kill has to take the group, or the run would wait for that child.
///
/// The directory holds everything the test writes beside the script: its raw
/// output, its samples, its stand-in Wine tools. It is removed when the value
/// drops, so a test that fails or panics leaves nothing in the temp dir either.
struct Script {
    dir: PathBuf,
}

impl Script {
    fn new(name: &str, body: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "mtld3d-conformance-run-{}-{name}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("temp dir");
        let script = Self { dir };
        fs::write(script.exe(), body).expect("script");
        script
    }

    /// The script `run_subtest` is handed as the test binary.
    fn exe(&self) -> PathBuf {
        self.dir.join("d3d9_test.sh")
    }

    fn dir(&self) -> &Path {
        &self.dir
    }
}

impl Drop for Script {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// The spawn a script stands in for, keeping nothing.
fn launch(exe: PathBuf) -> Launch {
    Launch {
        wine: PathBuf::from("/bin/sh"),
        exe,
        exe8: None,
        shader_language: None,
        log: "off".to_owned(),
        raw_dir: None,
        timeout: DEFAULT_TIMEOUT,
        wineserver: None,
    }
}

/// The spawn a script stands in for, keeping its raw output in the script's directory.
fn launch_kept(exe: PathBuf) -> Launch {
    let dir = exe.parent().expect("script dir").to_path_buf();
    Launch {
        raw_dir: Some(dir),
        ..launch(exe)
    }
}

const LEG: Leg = Leg {
    arch: Arch::I686,
    variant: Variant::Native,
};

/// The framework's summary line, so a run reads as complete.
const SUMMARY: &str = "device: 10 tests executed (0 marked as todo, 1 failures), 0 skipped.";

/// The bound the spawn tests hold the runner to: well under any subtest budget.
const PROMPT: Duration = Duration::from_secs(5);

#[test]
fn a_subtest_that_hangs_the_gpu_is_stopped_at_once() {
    let script = Script::new(
        "hang",
        &format!("echo 'visual.c:100: Test failed: x'\necho '{DRIVER_HANG}' >&2\nsleep 30\n"),
    );
    let started = Instant::now();
    let run = run_subtest(&launch(script.exe()), LEG, Subtest::Visual, None).expect("spawn sh");
    let elapsed = started.elapsed();
    assert!(run.gpu_hang);
    assert!(run.result.crash, "a leg cut short is not a clean count");
    assert!(
        elapsed < PROMPT,
        "took {elapsed:?}: the runner waited instead of killing"
    );
}

#[test]
fn a_hang_line_before_a_clean_exit_still_counts() {
    let script = Script::new(
        "hang-exit",
        &format!(
            "echo '{DRIVER_IGNORED}' >&2\necho 'visual: 10 tests executed (0 marked as todo, 0 failures), 0 skipped.'\nexit 0\n"
        ),
    );
    let run = run_subtest(&launch(script.exe()), LEG, Subtest::Visual, None).expect("spawn sh");
    assert!(run.gpu_hang);
    assert!(
        run.result.crash,
        "a process that survived its hang still read zeros; its counts must not reach the baseline"
    );
}

#[test]
fn a_run_records_its_exit_code_and_keeps_its_log_beside_the_raw_output() {
    let script = Script::new(
        "exit-code",
        &format!(
            "echo 'device.c:10: Test failed: x'; echo '{SUMMARY}'; echo \"$MTLD3D_CONFIG\"; exit 5\n"
        ),
    );
    let launch = launch_kept(script.exe());
    let dir = launch.raw_dir.clone().expect("kept");
    let run = run_subtest(&launch, LEG, Subtest::Device, None).expect("spawn sh");
    assert!(!run.result.crash);

    let raw = fs::read_to_string(dir.join("i686-device.log")).expect("raw log kept");
    assert!(
        raw.trim_end()
            .ends_with("[conformance] subtest exited: code 5"),
        "{raw}"
    );
    // The process is told the same directory as a Windows path, one
    // directory per run, so the layer's retention never prunes across runs.
    let expected = format!("log.dir=Z:{}", dir.join("i686-device").display());
    assert!(raw.contains(&expected), "{raw}");
}

/// What Wine's loader traces for mtld3d's `d3d8.dll`, when the script runs under `+loaddll`.
const MTLD3D_D3D8_LOADS: &str = "if [ \"$WINEDEBUG\" = '-all,+loaddll' ]; then \
     echo '0024:trace:loaddll:build_module Loaded L\"C:\\\\windows\\\\system32\\\\d3d8.dll\" at 7A800000: builtin' >&2; \
     echo '0024:trace:loaddll:build_module Loaded L\"C:\\\\windows\\\\system32\\\\mtld3d.dll\" at 7AA00000: builtin' >&2; \
     fi\n";

#[test]
fn a_d3d8_subtest_runs_d3d8_test_exe_and_prefixes_its_sites() {
    let d3d9 = Script::new("d3d8-pair-9", "echo 'device.c:10: Test failed: x'\n");
    let d3d8 = Script::new(
        "d3d8-pair-8",
        &format!("{MTLD3D_D3D8_LOADS}echo 'device.c:20: Test failed: y'; echo '{SUMMARY}'\n"),
    );
    let launch = Launch {
        exe8: Some(d3d8.exe()),
        ..launch(d3d9.exe())
    };
    let run = run_subtest(&launch, LEG, Subtest::D3d8Device, None).expect("spawn sh");
    let sites: Vec<String> = run.result.sites.keys().map(ToString::to_string).collect();
    assert_eq!(sites, ["d3d8/device.c:20"]);
}

#[test]
fn a_d3d8_subtest_that_ran_wines_own_d3d8_is_refused() {
    let d3d9 = Script::new("d3d8-wine-9", "exit 0\n");
    let d3d8 = Script::new(
        "d3d8-wine-8",
        &format!(
            "echo '0024:trace:loaddll:build_module Loaded L\"C:\\\\windows\\\\system32\\\\d3d8.dll\" at 7A800000: builtin' >&2\n\
             echo '0024:trace:loaddll:build_module Loaded L\"C:\\\\windows\\\\system32\\\\wined3d.dll\" at 7A900000: builtin' >&2\n\
             echo '{SUMMARY}'\n"
        ),
    );
    let launch = Launch {
        exe8: Some(d3d8.exe()),
        ..launch(d3d9.exe())
    };
    let err = run_subtest(&launch, LEG, Subtest::D3d8Visual, None)
        .err()
        .expect("Wine's d3d8 measured nothing of the layer");
    assert!(err.contains("not mtld3d's"), "{err}");
}

#[test]
fn a_d3d8_subtest_without_d3d8_test_exe_is_refused() {
    let script = Script::new("d3d8-missing", "exit 0\n");
    let err = run_subtest(&launch(script.exe()), LEG, Subtest::D3d8Visual, None)
        .err()
        .expect("no d3d8_test.exe");
    assert!(err.contains("--exe8"), "{err}");
}

#[test]
fn a_run_ended_by_a_signal_records_the_number_and_is_a_crash() {
    let script = Script::new(
        "signal",
        "echo 'device.c:10: Test failed: x'; kill -SEGV $$\n",
    );
    let launch = launch_kept(script.exe());
    let dir = launch.raw_dir.clone().expect("kept");
    let run = run_subtest(&launch, LEG, Subtest::Device, None).expect("spawn sh");
    assert!(run.result.crash);
    let raw = fs::read_to_string(dir.join("i686-device.log")).expect("raw log kept");
    assert!(
        raw.trim_end()
            .ends_with("[conformance] subtest exited: signal 11"),
        "{raw}"
    );
}

/// Where `sample` keeps a copy of each report when it is not told where to write it.
const SAMPLE_COPY_DIR: &str = "/tmp";

/// The reports in [`SAMPLE_COPY_DIR`] written since `since` whose first line samples `pid`.
///
/// The report opens with `Analysis of sampling <name> (pid <pid>) ...`. The
/// time bound keeps an older report of a process that had the same pid out of
/// the answer.
fn sample_copies_of(pid: u32, since: SystemTime) -> Vec<PathBuf> {
    let header = format!("(pid {pid})");
    let Ok(entries) = fs::read_dir(SAMPLE_COPY_DIR) else {
        return Vec::new();
    };
    entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.to_string_lossy().ends_with(".sample.txt"))
        .filter(|path| {
            fs::metadata(path)
                .and_then(|meta| meta.modified())
                .is_ok_and(|modified| modified >= since)
        })
        .filter(|path| {
            fs::File::open(path).is_ok_and(|file| {
                let mut first = String::new();
                BufReader::new(file).read_line(&mut first).is_ok() && first.contains(&header)
            })
        })
        .collect()
}

#[test]
fn a_subtest_past_its_budget_is_sampled_before_the_kill() {
    let script = Script::new(
        "budget",
        "echo \"subtest pid $$\"\necho 'device.c:10: Test failed: x'\nsleep 30\n",
    );
    let launch = Launch {
        timeout: Duration::from_secs(1),
        ..launch_kept(script.exe())
    };
    let dir = launch.raw_dir.clone().expect("kept");
    let since = SystemTime::now();
    let run = run_subtest(&launch, LEG, Subtest::Device, None).expect("spawn sh");
    assert!(run.result.crash, "a process killed at its budget is a hang");

    let raw = fs::read_to_string(dir.join("i686-device.log")).expect("raw log kept");
    let pid: u32 = raw
        .lines()
        .find_map(|line| line.strip_prefix("subtest pid "))
        .expect("the subtest printed its pid")
        .trim()
        .parse()
        .expect("a pid");
    let trailer = raw.trim_end().lines().last().expect("trailer");
    assert!(
        trailer.starts_with("[conformance] subtest TIMED OUT after 1s and was killed")
            && trailer.contains("i686-device.sample.txt")
            && trailer.ends_with("i686-device.wineserver-sample.txt"),
        "{trailer}"
    );
    let sample = fs::read_to_string(dir.join("i686-device.sample.txt"))
        .expect("sample kept beside the raw log");
    assert!(
        sample.contains(&format!("(pid {pid})")) && sample.contains("Call graph:"),
        "the sample holds no stacks of the process: {sample}"
    );
    let copies = sample_copies_of(pid, since);
    assert!(
        copies.is_empty(),
        "the sampler left a copy of the report outside the raw dir: {copies:?}"
    );
    // This spawn names no wineserver, so the second file says that rather
    // than being absent: a reader must not have to tell a server that was
    // never looked for from one that was and could not be found.
    let server = fs::read_to_string(dir.join("i686-device.wineserver-sample.txt"))
        .expect("wineserver sample kept beside the process's");
    assert!(
        server.contains("no wineserver was sampled"),
        "the wineserver sample says nothing about why it holds no stacks: {server}"
    );
}

/// A process table in the shape `ps -Ao pid=,comm=` prints, two prefixes deep.
///
/// Two checkouts each run a server out of their own isolated clone of a Wine
/// SDK, a third install has one of its own, and the loader of the first
/// checkout is running too. The first checkout also runs a server the loader
/// started from inside the clone's `wine.app`, where its `bin` link leads.
const PROCESS_TABLE: &str = "  431 /usr/sbin/cfprefsd
 43903 /work/one/.wine-isolated/sdk/bin/wineserver
 44438 /work/two/.wine-isolated/sdk/bin/wineserver
 49324 /Applications/Other.app/Contents/Resources/wine/bin/wineserver
 50001 /work/one/.wine-isolated/sdk/bin/wine
 51000 /work/one/.wine-isolated/sdk/wine.app/Contents/SharedSupport/wine/bin/wineserver
";

#[test]
fn only_the_named_wineserver_binary_matches() {
    assert_eq!(
        wineserver_pids(
            PROCESS_TABLE,
            &[Path::new("/work/one/.wine-isolated/sdk/bin/wineserver")]
        ),
        vec![43903],
        "another checkout's server, another install's, and the loader itself          all carry the same name"
    );
    assert!(
        wineserver_pids(
            PROCESS_TABLE,
            &[Path::new("/work/three/sdk/bin/wineserver")]
        )
        .is_empty(),
        "a binary nothing was exec'd from matches nothing"
    );
}

#[test]
fn a_wineserver_matches_by_its_link_and_by_the_path_the_link_resolves_to() {
    assert_eq!(
        wineserver_pids(
            PROCESS_TABLE,
            &[
                Path::new("/work/one/.wine-isolated/sdk/bin/wineserver"),
                Path::new(
                    "/work/one/.wine-isolated/sdk/wine.app/Contents/SharedSupport/wine/bin/wineserver"
                ),
            ]
        ),
        vec![43903, 51000]
    );
}

#[test]
fn the_server_directory_names_the_prefix_by_device_and_inode() {
    assert_eq!(
        server_dir_for(0x0100_0011, 0x08ac_256f),
        "server-1000011-8ac256f"
    );
}

#[test]
fn a_server_is_its_own_prefix_only_when_its_directory_says_so() {
    let cwd = |dir: &str| format!("p43903\nfcwd\nn/private/tmp/.wine-501/{dir}\n");
    assert!(cwd_is_server_dir(
        &cwd("server-1000011-8ac256f"),
        "server-1000011-8ac256f"
    ));
    assert!(
        !cwd_is_server_dir(&cwd("server-1000011-360f506"), "server-1000011-8ac256f"),
        "another prefix's server directory is not this prefix's"
    );
    assert!(
        !cwd_is_server_dir("", "server-1000011-8ac256f"),
        "a process whose directory could not be read is not a match"
    );
}

/// How long the held-pipe test lets the whole call take.
///
/// The collection is a second per pipe, so a run that stops waiting is back
/// in about two; the rest is room for a loaded machine. The holder lives
/// several times longer, so a run that waits for the pipe misses the bound
/// rather than passing slowly.
const HELD_PIPE_BOUND: Duration = Duration::from_secs(10);

/// How long the held-pipe test's holder keeps the pipes open, in seconds.
const HELD_PIPE_HOLD: &str = "30";

#[test]
fn a_pipe_held_past_the_exit_does_not_park_the_run() {
    // `set -m` gives the background job a process group of its own, which is
    // where `explorer.exe /desktop` puts itself: it inherits the subtest's
    // pipes and neither the budget nor a group kill reaches it. The holder's
    // pid goes beside the script, which `$0` names.
    let script = Script::new(
        "held-pipe",
        &format!(
            "echo 'device.c:10: Test failed: x'\necho '{SUMMARY}'\nset -m\nsleep \
             {HELD_PIPE_HOLD} &\necho $! > \"$(dirname \"$0\")/holder.pid\"\nexit 0\n"
        ),
    );
    let holder_pid = script.dir().join("holder.pid");
    let launch = launch_kept(script.exe());
    let dir = launch.raw_dir.clone().expect("kept");
    let started = Instant::now();
    let run = run_subtest(&launch, LEG, Subtest::Device, None).expect("spawn sh");
    let elapsed = started.elapsed();

    let holder = fs::read_to_string(&holder_pid).expect("the holder wrote its pid");
    let holder: i32 = holder.trim().parse().expect("a pid");
    // SAFETY: kill(2) touches no memory of ours, and the holder is not this
    // process's child, so an id that has already gone is reported as ESRCH
    // rather than acted on.
    unsafe {
        let _ = libc::kill(holder, libc::SIGKILL);
    }

    assert!(
        elapsed < HELD_PIPE_BOUND,
        "took {elapsed:?}: the run waited for a pipe the subtest no longer holds"
    );
    assert_eq!(
        run.result.sites.values().sum::<u32>(),
        1,
        "the output that arrived before the grace is still parsed in full: {:?}",
        run.result.sites
    );
    assert!(
        !run.result.crash,
        "the subtest printed its summary and exited"
    );
    let raw = fs::read_to_string(dir.join("i686-device.log")).expect("raw log kept");
    assert!(
        raw.contains("[conformance] output cut short after"),
        "a collection that stopped early has to say so: {raw}"
    );
}

#[test]
fn a_repeat_run_keeps_one_raw_log_per_attempt() {
    let script = Script::new("repeat", &format!("echo '{SUMMARY}'\n"));
    let launch = launch_kept(script.exe());
    let dir = launch.raw_dir.clone().expect("kept");
    for attempt in 1..=2 {
        run_subtest(&launch, LEG, Subtest::Visual, Some(attempt)).expect("spawn sh");
    }
    assert!(dir.join("i686-visual-1.log").is_file());
    assert!(dir.join("i686-visual-2.log").is_file());
    assert!(!dir.join("i686-visual.log").exists());
}

#[test]
fn the_callers_option_variables_do_not_reach_a_subtest() {
    let mut command = Command::new("wine");
    let inherited = [
        "MTLD3D_CONFIG_RENDER_SCALE",
        "MTLD3D_CONFIG",
        "MTLD3D_CONFIG_BOGUS",
        "MTLD3D_CONFORMANCE_RUNS",
        "PATH",
    ];
    remove_option_variables(&mut command, inherited.map(Into::into));
    let removed: Vec<_> = command.get_envs().collect();
    let expected = ["MTLD3D_CONFIG_BOGUS", "MTLD3D_CONFIG_RENDER_SCALE"];
    assert_eq!(removed, expected.map(|name| (OsStr::new(name), None)));
}

/// The language is one entry more on either variant, and none unless the caller names one.
#[test]
fn a_shader_language_adds_its_entry_to_the_pinned_ones() {
    let scaled = Leg {
        variant: Variant::Scale,
        ..LEG
    };
    for leg in [LEG, scaled] {
        let default = config_entries(leg, None, None);
        assert!(!default.contains("shader.language"), "{default}");
        for (language, entry) in [
            (ShaderLanguage::Msl, ";shader.language=msl"),
            (ShaderLanguage::Air, ";shader.language=air"),
        ] {
            let entries = config_entries(leg, Some(&language), None);
            assert_eq!(entries, format!("{default}{entry}"));
        }
    }
}

/// The process gets the language, and its raw log keeps the name of its leg.
#[test]
fn a_shader_language_reaches_the_test_process() {
    let script = Script::new(
        "shader-language",
        &format!("echo \"$MTLD3D_CONFIG\"; echo '{SUMMARY}'\n"),
    );
    let launch = Launch {
        shader_language: Some(ShaderLanguage::Air),
        ..launch_kept(script.exe())
    };
    run_subtest(&launch, LEG, Subtest::Device, None).expect("spawn sh");
    let raw = fs::read_to_string(script.dir().join("i686-device.log")).expect("raw log kept");
    assert!(raw.contains(";shader.language=air;log.dir="), "{raw}");
}

#[test]
fn nothing_is_kept_and_no_log_dir_is_named_without_a_raw_dir() {
    let script = Script::new(
        "no-raw-dir",
        &format!("echo \"$MTLD3D_CONFIG\"; echo '{SUMMARY}'\n"),
    );
    let dir = script.dir().to_path_buf();
    run_subtest(&launch(script.exe()), LEG, Subtest::Device, None).expect("spawn sh");
    assert!(!dir.join("i686-device.log").exists());
}

/// The failure line `test_mode_change` prints for a refused restore.
const REFUSED_RESTORE: &str = "device.c:5594: Test failed: Failed to restore display modes.";

/// An executable script `name` in `dir`, standing in for a Wine tool.
fn tool(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, body).expect("tool");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod");
    path
}

/// A kept spawn whose Wine and wineserver log every call they get to a file.
///
/// The loader runs the subtest script through `/bin/sh` and records a
/// `wineboot`; the server records its one argument, writes the prefix and
/// `WINEMSYNC` it was handed to `env.txt` beside it, and exits with
/// `server_exit`. The prefix is the script's directory, where the configure
/// lock then lives too. Returns the spawn and the file the calls go to.
fn launch_restartable(exe: PathBuf, server_exit: u8) -> (Launch, PathBuf) {
    let dir = exe.parent().expect("script dir").to_path_buf();
    let calls = dir.join("calls.txt");
    let _ = fs::remove_file(&calls);
    let env = dir.join("env.txt");
    let wine = tool(
        &dir,
        "wine",
        &format!(
            "#!/bin/sh\nif [ \"$1\" = wineboot ]; then echo wineboot >> '{}'; exit 0; fi\nexec \
             /bin/sh \"$@\"\n",
            calls.display()
        ),
    );
    let server = tool(
        &dir,
        "wineserver",
        &format!(
            "#!/bin/sh\necho \"wineserver $1\" >> '{}'\necho \"$WINEPREFIX $WINEMSYNC\" > \
             '{}'\nexit {server_exit}\n",
            calls.display(),
            env.display()
        ),
    );
    let launch = Launch {
        wine,
        wineserver: Some(Wineserver {
            exe: server,
            prefix: dir,
        }),
        ..launch_kept(exe)
    };
    (launch, calls)
}

#[test]
fn a_refused_mode_restore_starts_the_session_again() {
    let script = Script::new(
        "mode-restore",
        &format!("echo '{REFUSED_RESTORE}'\necho '{SUMMARY}'\n"),
    );
    let (launch, calls) = launch_restartable(script.exe(), 0);
    let dir = launch.raw_dir.clone().expect("kept");
    let run = run_subtest(&launch, LEG, Subtest::Device, None).expect("spawn the script");
    assert!(!run.result.crash, "the restart is no part of the verdict");
    assert_eq!(run.result.sites.values().sum::<u32>(), 1);

    let calls = fs::read_to_string(&calls).expect("the session was restarted");
    assert_eq!(
        calls, "wineserver -k\nwineserver -w\nwineserver -p\nwineboot\nwineserver -k0\n",
        "the Makefile's order: end, wait, start a persistent server, boot, check it stayed"
    );
    let env = fs::read_to_string(dir.join("env.txt")).expect("the server wrote its environment");
    assert_eq!(
        env.trim_end(),
        format!("{} 1", dir.display()),
        "the tools are told the prefix and the subtests' WINEMSYNC"
    );
    let raw = fs::read_to_string(dir.join("i686-device.log")).expect("raw log kept");
    assert!(
        raw.contains("[conformance] the subtest could not restore the display modes it changed, so the prefix's wineserver session was started again"),
        "{raw}"
    );
    assert!(
        raw.trim_end()
            .ends_with("[conformance] subtest exited: code 0"),
        "the raw log still ends in how the process ended: {raw}"
    );
}

#[test]
fn a_subtest_that_restored_its_modes_restarts_nothing() {
    let script = Script::new(
        "mode-kept",
        &format!("echo 'device.c:5505: Test failed: x'\necho '{SUMMARY}'\n"),
    );
    let (launch, calls) = launch_restartable(script.exe(), 0);
    run_subtest(&launch, LEG, Subtest::Device, None).expect("spawn the script");
    assert!(
        !calls.exists(),
        "a session nothing changed was restarted: {:?}",
        fs::read_to_string(&calls)
    );
}

#[test]
fn a_failed_restart_is_reported_and_the_run_goes_on() {
    let script = Script::new(
        "mode-restart-fails",
        &format!("echo '{REFUSED_RESTORE}'\necho '{SUMMARY}'\n"),
    );
    let (launch, calls) = launch_restartable(script.exe(), 3);
    let dir = launch.raw_dir.clone().expect("kept");
    let run = run_subtest(&launch, LEG, Subtest::Device, None).expect("spawn the script");
    assert!(!run.result.crash);

    let calls = fs::read_to_string(&calls).expect("the restart was tried");
    assert_eq!(
        calls, "wineserver -k\nwineserver -w\nwineserver -p\n",
        "an end that finds no server is no failure; a start that fails stops before the boot"
    );
    let raw = fs::read_to_string(dir.join("i686-device.log")).expect("raw log kept");
    assert!(
        raw.contains("restarting the prefix's wineserver session failed: `")
            && raw.contains("wineserver -p` ended with exit status: 3"),
        "{raw}"
    );
}

#[test]
fn a_run_ending_on_a_gpu_hang_restarts_nothing() {
    let script = Script::new(
        "mode-restore-hang",
        &format!("echo '{REFUSED_RESTORE}'\necho '{DRIVER_HANG}' >&2\necho '{SUMMARY}'\n"),
    );
    let (launch, calls) = launch_restartable(script.exe(), 0);
    let run = run_subtest(&launch, LEG, Subtest::Device, None).expect("spawn the script");
    assert!(run.gpu_hang);
    assert!(
        !calls.exists(),
        "a leg that ends on the hang was restarted: {:?}",
        fs::read_to_string(&calls)
    );
}

#[test]
fn a_held_configure_lock_leaves_the_session_alone() {
    let script = Script::new(
        "mode-restore-locked",
        &format!("echo '{REFUSED_RESTORE}'\necho '{SUMMARY}'\n"),
    );
    let (launch, calls) = launch_restartable(script.exe(), 0);
    let prefix = launch.wineserver.as_ref().expect("named").prefix.clone();
    // The holder is `lockf`, the tool the Makefile's configure holds the
    // lock with, so the test pins that the two locks see each other. Its
    // command outlives the restart's one-second budget and ends by itself
    // soon after, since a kill of `lockf` does not reach it.
    let ready = prefix.join("lock-held");
    let _ = fs::remove_file(&ready);
    let mut holder = std::process::Command::new("lockf")
        .arg("-k")
        .arg(prefix.join(PREFIX_LOCK_FILE))
        .args(["/bin/sh", "-c", "touch \"$0\"; exec sleep 4"])
        .arg(&ready)
        .spawn()
        .expect("lockf");
    let waited = Instant::now();
    while !ready.exists() {
        assert!(waited.elapsed() < PROMPT, "lockf never took the lock");
        std::thread::sleep(Duration::from_millis(10));
    }

    let started = Instant::now();
    let note = restart_session(&launch, Duration::from_secs(1));
    let elapsed = started.elapsed();
    let _ = holder.kill();
    let _ = holder.wait();
    assert!(
        note.contains("configure lock") && note.contains("was not restarted"),
        "{note}"
    );
    assert!(elapsed < PROMPT, "took {elapsed:?} for a one-second budget");
    assert!(
        !calls.exists(),
        "a step ran without the lock: {:?}",
        fs::read_to_string(&calls)
    );
}

#[test]
fn only_another_holder_makes_the_lock_ask_again() {
    let mut asked = 0;
    let granted = retry_lock(
        || {
            asked += 1;
            if asked < 3 {
                Err(fs::TryLockError::WouldBlock)
            } else {
                Ok(())
            }
        },
        Instant::now() + PROMPT,
        Duration::from_millis(1),
    );
    assert_eq!(granted, Ok(()));
    assert_eq!(
        asked, 3,
        "a held lock is asked for again until it is granted"
    );

    let mut asked = 0;
    let refused = retry_lock(
        || {
            asked += 1;
            Err(fs::TryLockError::Error(std::io::Error::from_raw_os_error(
                libc::EBADF,
            )))
        },
        Instant::now() + PROMPT,
        Duration::from_millis(1),
    );
    assert_eq!(asked, 1, "an error other than a holder is not asked again");
    let why = refused.expect_err("the error is reported");
    assert!(
        why.starts_with("could not be locked: ") && why.contains("Bad file descriptor"),
        "{why}"
    );
}

#[test]
fn a_step_still_running_at_the_deadline_is_killed() {
    let script = Script::new("mode-restore-stuck", &format!("echo '{SUMMARY}'\n"));
    let dir = script.dir().to_path_buf();
    let server = tool(&dir, "wineserver", "#!/bin/sh\nexec sleep 30\n");
    let launch = Launch {
        wineserver: Some(Wineserver {
            exe: server,
            prefix: dir,
        }),
        ..launch(script.exe())
    };
    let started = Instant::now();
    let note = restart_session(&launch, Duration::from_secs(1));
    let elapsed = started.elapsed();
    assert!(
        note.contains("-k` was still running at the end of the restart's 1s budget and was killed"),
        "{note}"
    );
    assert!(
        elapsed < PROMPT,
        "took {elapsed:?}: the step was waited for, not killed"
    );
}

#[test]
fn without_a_wineserver_the_run_says_the_mode_stays() {
    let script = Script::new(
        "mode-no-server",
        &format!("echo '{REFUSED_RESTORE}'\necho '{SUMMARY}'\n"),
    );
    let launch = launch_kept(script.exe());
    let dir = launch.raw_dir.clone().expect("kept");
    run_subtest(&launch, LEG, Subtest::Device, None).expect("spawn sh");
    let raw = fs::read_to_string(dir.join("i686-device.log")).expect("raw log kept");
    assert!(
        raw.contains("the runner was given no wineserver to restart"),
        "{raw}"
    );
}

#[test]
fn a_killed_process_that_does_not_end_is_given_up_on() {
    // A process left running stands in for one a SIGKILL could not end: to
    // the wait both look the same, a status that never arrives.
    let mut child = Command::new("sleep").arg("30").spawn().expect("sleep");
    let started = Instant::now();
    let reaped = reap(&mut child, Duration::from_secs(1));
    let elapsed = started.elapsed();
    let _ = child.kill();
    let _ = child.wait();
    let why = reaped.expect_err("a process that runs on is not reaped");
    assert_eq!(why, "did not exit within 1s of SIGKILL");
    assert!(
        elapsed < PROMPT,
        "took {elapsed:?}: the wait outlived its budget"
    );
}

#[test]
fn an_unreaped_process_killed_on_the_hang_line_keeps_the_hang_verdict() {
    let run = unreaped_outcome(true, LEG, Subtest::Visual, "stuck".to_owned())
        .expect("a hang is a verdict, not a runner error");
    assert!(
        run.gpu_hang,
        "the caller ends the leg with the GPU-hang exit"
    );
    assert!(run.result.crash, "a leg cut short is not a clean count");

    let why = unreaped_outcome(false, LEG, Subtest::Visual, "stuck".to_owned())
        .err()
        .expect("a process killed at its budget fails the run");
    assert_eq!(why, "stuck");
}

#[test]
fn a_killed_process_is_reaped_with_its_status() {
    let mut child = Command::new("sleep").arg("30").spawn().expect("sleep");
    let _ = child.kill();
    let status = reap(&mut child, PROMPT).expect("a killed sleep ends");
    assert!(!status.success());
}

#[test]
fn a_tool_past_its_deadline_is_killed_and_what_it_printed_is_kept() {
    let started = Instant::now();
    let run = run_bounded(
        Command::new("/bin/sh").args(["-c", "echo early; exec sleep 30"]),
        Instant::now() + Duration::from_secs(2),
    )
    .expect("sh starts");
    let elapsed = started.elapsed();
    assert_eq!(
        run.status.expect_err("the tool ran past its deadline"),
        "was still running at its deadline and was killed"
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout.bytes), "early\n");
    assert!(
        elapsed < PROMPT,
        "took {elapsed:?}: the tool was waited for, not killed"
    );
}

#[test]
fn a_tool_that_ends_in_time_reports_its_status_and_output() {
    let run = run_bounded(
        Command::new("/bin/sh").args(["-c", "echo out; echo err >&2; exit 4"]),
        Instant::now() + PROMPT,
    )
    .expect("sh starts");
    assert_eq!(run.status.expect("ended").code(), Some(4));
    assert_eq!(String::from_utf8_lossy(&run.stdout.bytes), "out\n");
    assert_eq!(String::from_utf8_lossy(&run.stderr.bytes), "err\n");
}

#[test]
fn a_tool_is_not_started_past_its_deadline() {
    let why = run_bounded(
        Command::new("/bin/sh").arg("-c").arg("exit 0"),
        Instant::now(),
    )
    .err()
    .expect("no time left to run it");
    assert_eq!(why, "was not started: its deadline had passed");
}

/// The image the loader of the first checkout links to.
const LOADER_IMAGE: &str = "/work/one/sdk/lib/wine/aarch64-unix/wine.app/Contents/MacOS/wine";

/// An `lsof -n -P -w -d cwd,txt -F pn` report of a stuck subtest's session and its neighbours.
///
/// The subtest runs the loader from the checkout, a service process runs it
/// from the prefix's system directory, and the server runs from its own
/// directory. Another checkout's Wine has a service of its own; an unrelated
/// process works from a directory whose name only starts like the prefix's,
/// and another runs a binary whose name only starts like the server's.
const LSOF_REPORT: &str = "p431
fcwd
n/
ftxt
n/usr/sbin/cfprefsd
p10472
fcwd
n/work/one
ftxt
n/work/one/sdk/lib/wine/aarch64-unix/wine.app/Contents/MacOS/wine
ftxt
n/work/one/sdk/lib/wine/aarch64-unix/ntdll.so
p10480
fcwd
n/work/one/prefix/drive_c/windows/system32
ftxt
n/work/one/sdk/lib/wine/aarch64-unix/wine.app/Contents/MacOS/wine
p10490
fcwd
n/private/tmp/.wine-501/server-1000011-8ac256f
ftxt
n/work/one/sdk/bin/wineserver
p20001
fcwd
n/work/two/prefix/drive_c/windows/system32
ftxt
n/work/two/sdk/lib/wine/aarch64-unix/wine.app/Contents/MacOS/wine
p30001
fcwd
n/work/one/prefix-old
ftxt
n/usr/bin/vim
p30002
fcwd
n/work/one
ftxt
n/work/one/sdk/bin/wineserver-old
";

#[test]
fn the_session_is_what_runs_its_loader_or_server_or_works_in_its_prefix() {
    let marks = SessionMarks {
        images: vec![
            PathBuf::from(LOADER_IMAGE),
            PathBuf::from("/work/one/sdk/bin/wineserver"),
        ],
        dirs: vec![PathBuf::from("/work/one/prefix")],
    };
    assert_eq!(
        marks.pids(LSOF_REPORT),
        BTreeSet::from([10472, 10480, 10490]),
        "another checkout's Wine, lookalike names and a system process are not the session"
    );
    let none = SessionMarks {
        images: Vec::new(),
        dirs: Vec::new(),
    };
    assert!(none.pids(LSOF_REPORT).is_empty());
}

#[test]
fn the_filesystem_root_is_no_session_directory() {
    assert_eq!(
        session_dir(Path::new("/")),
        None,
        "every process works from under it"
    );
    let temp = std::env::temp_dir();
    assert_eq!(
        session_dir(&temp),
        Some(fs::canonicalize(&temp).expect("temp dir")),
        "a directory is spelled as lsof spells paths, resolved"
    );
}
