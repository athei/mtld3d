//! Names of the files one process writes into its log directory.
//!
//! Both sides agree on them: the PE side names the directory, the unix side
//! opens the files. One log per process, so a launch never overwrites the
//! log of the one before it, and the GPU traces of a process sit next to
//! its log under the same prefix. `pid` is the host (macOS) process id, not
//! Wine's: Wine numbers its processes per wineserver and hands the first one
//! the same id every launch, so it cannot tell two runs apart. The names read
//! back to their stem, which is how the retention tells the files of one
//! executable from everything else in a shared directory.

/// The log file of process `pid` running executable `stem`: `<stem>-<pid>.log`.
#[must_use]
pub fn log_file_name(stem: &str, pid: u32) -> String {
    format!("{stem}-{pid}.log")
}

/// The `index`-th GPU trace of that process: `<stem>-<pid>-<index>.gputrace`.
#[must_use]
pub fn trace_file_name(stem: &str, pid: u32, index: u32) -> String {
    format!("{stem}-{pid}-{index}.gputrace")
}

/// The stem of a name [`log_file_name`] gives, or `None` for a name of any other shape.
///
/// The pid is the digits after the last `-`, so a stem that holds a `-` and
/// digits of its own still reads back whole. The extension matches as
/// written: `.LOG` is no log of ours.
#[must_use]
pub fn log_file_stem(name: &str) -> Option<&str> {
    let (stem, pid) = name.strip_suffix(".log")?.rsplit_once('-')?;
    is_decimal(pid).then_some(stem)
}

/// The stem of a name [`trace_file_name`] gives, or `None` for a name of any other shape.
#[must_use]
pub fn trace_file_stem(name: &str) -> Option<&str> {
    let (rest, index) = name.strip_suffix(".gputrace")?.rsplit_once('-')?;
    let (stem, pid) = rest.rsplit_once('-')?;
    (is_decimal(pid) && is_decimal(index)).then_some(stem)
}

/// Whether `text` is one or more ASCII digits, the shape of a pid or a trace index.
fn is_decimal(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

#[cfg(test)]
mod tests;
