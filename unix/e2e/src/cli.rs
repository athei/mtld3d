//! Command-line argument parsing for the e2e runner.

use std::{path::PathBuf, time::Duration};

use crate::run::Loader;

/// Parsed invocation options.
#[derive(Debug)]
pub struct Config {
    /// `--wine <path>`, the Wine loader every test binary is spawned with, or `--native`: none.
    pub loader: Loader,
    /// `--jobs`: how many tests a binary runs at once (`--test-threads`).
    pub jobs: u32,
    /// `--timeout`: how long a process may go without reporting a result.
    pub timeout: Duration,
    /// `--no-fail-fast` absent: stop starting processes after the first failure.
    pub fail_fast: bool,
    /// `--filter`: substrings a test id has to contain one of; empty = every test.
    pub filter: Vec<String>,
    /// `--skip`: substrings of which a test id may contain none; empty = skip nothing.
    pub skip: Vec<String>,
    /// `--log-dir`: where the files of a dead process go; `None` = beside the test binary.
    pub log_dir: Option<PathBuf>,
    /// `--ignored`: run only the tests marked `#[ignore]`, which every other run skips.
    pub ignored: bool,
    /// `--known-failures`: the file of tests that fail for a bug with an issue (see `known`).
    pub known_failures: Option<PathBuf>,
    /// `--system-stacks`: a silent process's record holds kernel stacks too (see `stall`).
    pub system_stacks: bool,
    /// The test binaries, after `--`.
    pub exes: Vec<PathBuf>,
}

/// Parse CLI args (excluding `argv[0]`).
///
/// Recognised: `--wine <path>`, `--native`, `--jobs <N>`, `--timeout <secs>`,
/// `--no-fail-fast`, `--filter <patterns>` (whitespace-separated),
/// `--skip <patterns>` (whitespace-separated, applied after `--filter`, so a
/// test that contains one is left out whatever the filter chose),
/// `--log-dir <path>`, `--ignored`, `--known-failures <path>`,
/// `--system-stacks`, then `--` and the test binaries.
/// Exactly one of `--wine` (PE binaries, started by that loader) and
/// `--native` (macOS binaries, started directly) and at least one binary
/// are mandatory; `--jobs` defaults to 1,
/// `--timeout` to 120 seconds, and the log directory to the one the layer
/// writes its own per-process logs to, `mtld3d-logs` beside the test binary.
/// Without `--ignored` the tests marked `#[ignore]` are reported as ignored
/// and never run; with it they are the only ones that run.
///
/// # Errors
///
/// Returns a message on an unknown flag, a flag missing or mis-parsing its
/// value, neither or both of `--wine` and `--native`, or no binary.
pub fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Config, String> {
    let mut wine: Option<PathBuf> = None;
    let mut native = false;
    let mut jobs = 1;
    let mut timeout = Duration::from_mins(2);
    let mut fail_fast = true;
    let mut filter = Vec::new();
    let mut skip = Vec::new();
    let mut log_dir: Option<PathBuf> = None;
    let mut ignored = false;
    let mut known_failures: Option<PathBuf> = None;
    let mut system_stacks = false;
    let mut exes = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--wine" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--wine needs a path".to_owned())?;
                wine = Some(PathBuf::from(value));
            }
            "--native" => native = true,
            "--jobs" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--jobs needs a count".to_owned())?;
                jobs = value
                    .parse::<u32>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("--jobs must be a count >= 1, not {value:?}"))?;
            }
            "--timeout" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--timeout needs seconds".to_owned())?;
                let secs = value
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("--timeout must be seconds >= 1, not {value:?}"))?;
                timeout = Duration::from_secs(secs);
            }
            "--no-fail-fast" => fail_fast = false,
            "--ignored" => ignored = true,
            "--system-stacks" => system_stacks = true,
            "--filter" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--filter needs patterns".to_owned())?;
                filter.extend(value.split_whitespace().map(str::to_owned));
            }
            "--skip" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--skip needs patterns".to_owned())?;
                skip.extend(value.split_whitespace().map(str::to_owned));
            }
            "--log-dir" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--log-dir needs a path".to_owned())?;
                log_dir = Some(PathBuf::from(value));
            }
            "--known-failures" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--known-failures needs a path".to_owned())?;
                known_failures = Some(PathBuf::from(value));
            }
            "--" => {
                exes.extend(args.by_ref().map(PathBuf::from));
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    let loader = match (wine, native) {
        (Some(wine), false) => Loader::Wine(wine),
        (None, true) => Loader::Direct,
        (Some(_), true) => {
            return Err("--wine and --native exclude each other: name one".to_owned());
        }
        (None, false) => {
            return Err(
                "missing --wine <path to the wine loader> or --native for macOS binaries"
                    .to_owned(),
            );
        }
    };
    if exes.is_empty() {
        return Err("no test binary given after --".to_owned());
    }
    Ok(Config {
        loader,
        jobs,
        timeout,
        fail_fast,
        filter,
        skip,
        log_dir,
        ignored,
        known_failures,
        system_stacks,
        exes,
    })
}

#[cfg(test)]
mod tests;
