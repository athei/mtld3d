//! Run a helper tool for at most a given time and collect what it prints.

use std::{
    process::{Command, Stdio},
    sync::mpsc,
    thread,
    time::Instant,
};

use crate::run::{Captured, drain, read_chunks};

/// What `command` prints on stdout and stderr until it ends or `deadline` passes.
///
/// A tool still running at `deadline` is killed, and what it printed until
/// then is returned as incomplete. Neither is waited for past it: a tool can
/// park in the kernel on the very process it is asked about.
///
/// # Errors
///
/// Returns why the tool was not run.
pub fn output(mut command: Command, deadline: Instant) -> Result<Captured, String> {
    if Instant::now() >= deadline {
        return Err("not started: no time was left".to_owned());
    }
    let failed = |error: std::io::Error| format!("could not be started: {error}");
    let (reader, writer) = std::io::pipe().map_err(failed)?;
    let stderr = writer.try_clone().map_err(failed)?;
    let mut tool = command
        .stdin(Stdio::null())
        .stdout(writer)
        .stderr(stderr)
        .spawn()
        .map_err(failed)?;
    // The command holds the write ends too, and the pipe ends with the last.
    drop(command);
    let (sender, chunks) = mpsc::channel();
    let reading = thread::Builder::new()
        .spawn(move || read_chunks(reader, |chunk| sender.send(chunk).is_ok()));
    let captured = reading
        .map(|_| drain(&chunks, deadline.saturating_duration_since(Instant::now())))
        .map_err(failed);
    let _ = tool.kill();
    let _ = tool.try_wait();
    captured
}

#[cfg(test)]
mod tests;
