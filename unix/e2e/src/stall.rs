//! What the runner records of a test process that has gone silent, while it still runs.
//!
//! The record has to tell a hung test from a machine whose GPU or window
//! server serves nobody any more, and none of it can be had afterwards: the
//! kill takes the stacks, and the logs of the process's own children are in
//! directories only the children know. So it holds the state of every
//! process of the group, the files they have open, their stacks, the GPU's
//! own counters at the start and the end, and whether a fresh process still
//! gets work done on the GPU (see `probe`).
//!
//! Every tool runs under one deadline and none is waited for past it, since
//! a stall in the kernel can take a tool with it.

use std::{
    collections::BTreeSet,
    fmt::Write as _,
    fs::{self, File},
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};

use mtld3d_shared::log_paths::log_file_stem;

use crate::{probe::PROBE, run::session_rows, tool};

/// How long the tools of a record may take, together.
///
/// The runner records at half its timeout of 120 s, and the harness kills a
/// child 100 s after its start. A child is there to be looked at when it
/// started less than 40 s before the last line of its test process.
const TOOLS_BUDGET: Duration = Duration::from_secs(20);

/// How long each of the listings before and after those tools may take.
const LISTING_BUDGET: Duration = Duration::from_secs(5);

/// The seconds after which `spindump` ends itself.
///
/// It runs as root, so the kill at the end of [`TOOLS_BUDGET`] reaches only
/// the `sudo` before it. This is the shorter of the two, so that it is gone
/// by then and never runs on beside the tests.
const SPINDUMP_LIMIT: Duration = Duration::from_secs(15);

/// How `spindump` is told to sample the kernel.
///
/// It looks a name up in the paths of the executables, and the kernel has
/// none, so `kernel_task` names nothing there.
const KERNEL: &str = "0";

/// Where a process waits in the deadlock of Apple's paravirtual GPU driver (athei/mtld3d#1484).
///
/// It creates a buffer and holds a lock of the driver while it waits to add
/// a command to the work queue, which the thread in [`RELEASE`] prunes.
const RESIZE: &str = "AppleParavirtResourceHeap::resize()";

/// Where the kernel's [`COMPLETION`] thread waits in that deadlock: for a lock the process holds.
const RELEASE: &str = "AppleParavirtMemoryMap::releaseFromGPUPageTable()";

/// How `spindump` names the thread that frees finished commands.
const COMPLETION: &str = "Thread name \"IOGPU Completion\"";

/// How the line starts that `spindump` prints instead of any stacks when it does not find a target.
///
/// `partial name <target>` or `exact name <target>` follows.
const REFUSAL: &str = "Cannot find process with pid or ";

/// The section of a tool that never ran.
const NO_THREAD: &str = "[e2e] no thread could be started\n";

/// The state of a silent process and its group.
pub struct Record {
    /// What every tool printed, one headed section each.
    pub text: String,
    /// The layer logs the group's processes have open.
    pub logs: Vec<PathBuf>,
    /// Whether the stacks show the group in the deadlock of Apple's paravirtual GPU driver.
    pub deadlocked: bool,
}

/// Record the state of the process `pid`, its group and the machine's GPU.
///
/// `system_stacks` adds the user and kernel stacks of the group, of
/// `WindowServer` and of the kernel, which takes a `sudo` that asks for no
/// password. `dir` is where the tool for it keeps its file meanwhile.
pub fn record(pid: u32, dir: &Path, system_stacks: bool) -> Record {
    let ps = run(
        command("ps", &["-ax", "-o", "pid,ppid,pgid,stat,etime,command"]),
        Instant::now() + LISTING_BUDGET,
    );
    let members = group_members(&ps, pid);
    let mut text = section("ps", &session_rows(&ps, pid));

    let group = pid.to_string();
    let mut tools = vec![
        gpu_counters(),
        command(
            "/usr/sbin/lsof",
            &["-n", "-P", "-w", "-a", "-g", &group, "-Fpn"],
        ),
    ];
    if let Ok(runner) = std::env::current_exe() {
        let mut probe = Command::new(runner);
        probe.arg(PROBE);
        tools.push(probe);
    }
    tools.extend(members.iter().map(|member| {
        command(
            "/usr/bin/sample",
            &[member, "1", "-mayDie", "-file", "/dev/stdout"],
        )
    }));
    let report = dir.join(format!("{pid}.spindump"));
    // Held until the record is complete, by when `spindump` has ended.
    let turn = system_stacks
        .then(|| spindump_turn(&std::env::temp_dir().join("mtld3d-e2e-spindump.lock")));
    let mut stacks = None;
    match &turn {
        Some(Ok(_)) => stacks = Some(spindump_targets(&group, &members)),
        Some(Err(why)) => text.push_str(&section("spindump", &format!("[e2e] not run: {why}\n"))),
        None => {}
    }
    let deadline = Instant::now() + TOOLS_BUDGET;
    let mut printed: Vec<(String, String)> = tools
        .iter()
        .map(|tool| (title(tool), NO_THREAD.to_owned()))
        .collect();
    let mut stacks = stacks.map(|targets| {
        let title = title(&spindump(&targets, &report));
        (title, targets, NO_THREAD.to_owned())
    });
    thread::scope(|scope| {
        for (tool, (_, printed)) in tools.into_iter().zip(&mut printed) {
            // A thread that does not start leaves its section saying so.
            let _ =
                thread::Builder::new().spawn_scoped(scope, move || *printed = run(tool, deadline));
        }
        if let Some((_, targets, printed)) = &mut stacks {
            let _ = thread::Builder::new().spawn_scoped(scope, || {
                *printed = without_refused(targets, deadline, |targets| spindump(targets, &report));
            });
        }
    });
    let deadlocked = stacks
        .as_ref()
        .is_some_and(|(_, _, printed)| is_deadlock(printed, &members));
    printed.extend(stacks.map(|(title, _, printed)| (title, printed)));
    let mut logs = BTreeSet::new();
    for (title, printed) in &printed {
        text.push_str(&section(title, printed));
        logs.extend(open_layer_logs(printed));
    }
    let after = gpu_counters();
    text.push_str(&section(
        &title(&after),
        &run(after, Instant::now() + LISTING_BUDGET),
    ));
    let _ = fs::remove_file(report);
    Record {
        text,
        logs: logs.into_iter().collect(),
        deadlocked,
    }
}

/// Whether `spindump` printed both sides of the paravirtual GPU driver's deadlock.
///
/// The kernel's [`COMPLETION`] thread is in [`RELEASE`] and waits for a
/// thread that is in [`RESIZE`], in a process of `members`. Both functions
/// are ordinary work too, so a frame counts only when it is in every sample
/// of its thread.
pub fn is_deadlock(spindump: &str, members: &[String]) -> bool {
    let mut process = "";
    let mut thread = SampledThread::default();
    let mut resizing = BTreeSet::new();
    let mut awaited = None;
    for line in spindump.lines() {
        if let Some(name) = line.strip_prefix("Process:") {
            process = name
                .rsplit_once('[')
                .and_then(|(_, pid)| pid.split_once(']'))
                .map_or("", |(pid, _)| pid);
            thread = SampledThread::default();
        } else if line.trim_start().starts_with("Thread 0x") {
            thread = SampledThread::of(line);
        } else if thread.stays_in(line) {
            if line.contains(RESIZE) && members.iter().any(|member| member == process) {
                resizing.insert(thread.id);
            }
            if process == KERNEL && thread.completes {
                thread.releases |= line.contains(RELEASE);
                if thread.releases {
                    awaited = awaited_thread(line).or(awaited);
                }
            }
        }
    }
    awaited.is_some_and(|id| resizing.contains(id))
}

/// A thread of a `spindump` report, as far as it has been read.
#[derive(Default)]
struct SampledThread<'a> {
    /// Its id, `0x` and hexadecimal digits.
    id: &'a str,
    /// In how many samples it is.
    samples: &'a str,
    /// Whether it is the [`COMPLETION`] thread.
    completes: bool,
    /// Whether it stays in [`RELEASE`].
    releases: bool,
}

impl<'a> SampledThread<'a> {
    /// The thread that `header` begins: `Thread <id> <names> <count> samples (<range>) ...`.
    fn of(header: &'a str) -> Self {
        Self {
            id: header.split_whitespace().nth(1).unwrap_or_default(),
            samples: header
                .split_once(" samples (")
                .and_then(|(before, _)| before.split_whitespace().next_back())
                .unwrap_or_default(),
            completes: header.contains(COMPLETION),
            releases: false,
        }
    }

    /// Whether `frame` is in every sample: `<count> <function> ...`, a kernel's after a `*`.
    fn stays_in(&self, frame: &str) -> bool {
        frame
            .trim_start()
            .trim_start_matches('*')
            .split_whitespace()
            .next()
            == Some(self.samples)
    }
}

/// The id at the end of a frame that is `(blocked by ... waiting for <process> thread <id>)`.
fn awaited_thread(frame: &str) -> Option<&str> {
    let (_, holder) = frame.split_once(" waiting for ")?;
    let (_, id) = holder.rsplit_once(" thread ")?;
    id.strip_suffix(')')
}

/// The lock on `path`, which one `spindump` of the machine at a time runs under.
///
/// # Errors
///
/// Returns why it was not taken, another record's `spindump` among the reasons.
fn spindump_turn(path: &Path) -> Result<File, String> {
    let lock = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    lock.try_lock()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(lock)
}

/// What `spindump` samples: the process `group`, the other `members`, `WindowServer`, the kernel.
fn spindump_targets(group: &str, members: &[String]) -> Vec<String> {
    let others = members.iter().map(String::as_str);
    std::iter::once(group)
        .chain(others.filter(|member| *member != group))
        .chain(["WindowServer", KERNEL])
        .map(str::to_owned)
        .collect()
}

/// The user and kernel stacks of `targets`, the first of them topmost.
///
/// `-onlyTarget` keeps every other process of the machine out of the record,
/// which CI publishes.
fn spindump(targets: &[String], report: &Path) -> Command {
    let mut spindump = command("sudo", &["-n", "/usr/sbin/spindump"]);
    if let Some((first, others)) = targets.split_first() {
        spindump.args([first, "1", "100", "-onlyTarget"]);
        for other in others {
            spindump.args(["-proc", other]);
        }
    }
    let limit = SPINDUMP_LIMIT.as_secs().to_string();
    spindump
        .args(["-noBinary", "-stdout", "-timelimit", &limit, "-o"])
        .arg(report);
    spindump
}

/// Everything `spindump` printed, repeated without each of `targets` it refuses.
///
/// One target it does not find, such as a process that has ended since it was
/// listed, costs the stacks of all the others. It is not repeated once
/// [`SPINDUMP_LIMIT`] no longer fits before `deadline`.
fn without_refused(
    targets: &mut Vec<String>,
    deadline: Instant,
    spindump: impl Fn(&[String]) -> Command,
) -> String {
    let mut printed = String::new();
    loop {
        let attempt = run(spindump(targets), deadline);
        printed.push_str(&attempt);
        let Some(refused) = refused_target(&attempt, targets) else {
            return printed;
        };
        targets.remove(refused);
        if targets.is_empty() {
            return printed;
        }
        if deadline.saturating_duration_since(Instant::now()) < SPINDUMP_LIMIT {
            printed.push_str("[e2e] not repeated without it: no time was left\n");
            return printed;
        }
    }
}

/// Which of `targets` the [`REFUSAL`] in `printed` names, if there is one.
fn refused_target(printed: &str, targets: &[String]) -> Option<usize> {
    let (_, name) = printed
        .lines()
        .find_map(|line| line.strip_prefix(REFUSAL)?.split_once(" name "))?;
    targets.iter().position(|target| target == name)
}

/// The GPU's queues and clients with their submitted and finished counts.
fn gpu_counters() -> Command {
    command(
        "/usr/sbin/ioreg",
        &["-r", "-c", "IOAccelerator", "-d", "2", "-w", "0"],
    )
}

fn command(program: &str, args: &[&str]) -> Command {
    let mut command = Command::new(program);
    command.args(args);
    command
}

/// The command line of `command`, which heads its section.
fn title(command: &Command) -> String {
    let mut title = command.get_program().to_string_lossy().into_owned();
    for arg in command.get_args() {
        title.push(' ');
        title.push_str(&arg.to_string_lossy());
    }
    title
}

/// Everything `command` printed until `deadline`, with a last line when that is not all.
fn run(command: Command, deadline: Instant) -> String {
    match tool::output(command, deadline) {
        Ok(captured) if captured.complete => captured.text,
        Ok(captured) => format!(
            "{}\n[e2e] stopped: it had not finished in its time\n",
            captured.text
        ),
        Err(why) => format!("[e2e] {why}\n"),
    }
}

fn section(title: &str, printed: &str) -> String {
    let mut section = String::new();
    let _ = writeln!(section, "== {title}\n{printed}");
    section
}

/// The pids of the processes in the group `group` leads, from the columns pid, parent, group.
fn group_members(listing: &str, group: u32) -> Vec<String> {
    let group = group.to_string();
    listing
        .lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            let member = fields.next()?;
            (fields.nth(1) == Some(&group)).then(|| member.to_owned())
        })
        .collect()
}

/// The files with a layer log's name in what `lsof -F` printed, one `n<path>` line per file.
fn open_layer_logs(listing: &str) -> impl Iterator<Item = PathBuf> {
    listing
        .lines()
        .filter_map(|line| line.strip_prefix("n/"))
        .map(|path| Path::new("/").join(path))
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| log_file_stem(name).is_some())
        })
}

#[cfg(test)]
mod tests;
