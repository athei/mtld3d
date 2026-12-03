//! A leg's known failures: tests that fail for a bug an issue tracks, run apart and expected to fail.
//!
//! The file `--known-failures` names holds one test id per line, as the
//! runner prints it (`<binary>::<libtest path>`), followed by a space and
//! `#<issue number>`. Blank lines and lines that start with `#` are
//! comments; a test id never starts with `#`. The runner refuses to start
//! on a line of any other shape, an id listed twice, and an id no binary of
//! the run lists, so an entry cannot outlive its test.
//!
//! A listed test does not run with the rest of its binary. It runs after
//! them in a process of its own (`--exact`, one thread, the usual watchdog
//! and attribution), where failing is what is expected: a failure, a crash
//! or a hang counts as a known failure and leaves the exit status alone,
//! and a pass fails the leg, naming the issue, so the line goes once the bug
//! is fixed.

use std::{collections::BTreeSet, path::Path};

/// The parsed file: every entry in file order.
pub struct KnownFailures {
    entries: Vec<KnownFailure>,
}

/// One test the leg expects to fail, and the issue that tracks why.
struct KnownFailure {
    id: String,
    issue: u32,
}

impl KnownFailures {
    /// Read and parse the file at `path`.
    ///
    /// # Errors
    ///
    /// Returns a message naming the file when it cannot be read or a line is
    /// not an entry (see [`Self::parse`]).
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("could not read the known failures {}: {e}", path.display()))?;
        Self::parse(&text).map_err(|why| format!("{}: {why}", path.display()))
    }

    /// Parse the text of a known-failures file.
    ///
    /// # Errors
    ///
    /// Returns a message naming the line when a line is neither a comment,
    /// blank, nor `<test id> #<issue number>`, and when an id comes twice.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut entries: Vec<KnownFailure> = Vec::new();
        for (index, line) in text.lines().enumerate() {
            let number = index + 1;
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((id, issue)) = line.split_once(" #") else {
                return Err(format!(
                    "line {number}: `{line}` names no issue; an entry is `<test id> #<issue number>`"
                ));
            };
            let id = id.trim_end();
            if id.is_empty() || id.contains(char::is_whitespace) {
                return Err(format!(
                    "line {number}: `{line}` is not one test id followed by ` #<issue number>`"
                ));
            }
            let issue = issue
                .parse::<u32>()
                .ok()
                .filter(|&number| number > 0 && number.to_string() == issue)
                .ok_or_else(|| format!("line {number}: `#{issue}` is no issue number"))?;
            if entries.iter().any(|entry| entry.id == id) {
                return Err(format!("line {number}: `{id}` is listed twice"));
            }
            entries.push(KnownFailure {
                id: id.to_owned(),
                issue,
            });
        }
        Ok(Self { entries })
    }

    /// Fail on an entry whose id is not among `listed`, every test id the run's binaries carry.
    ///
    /// # Errors
    ///
    /// Returns a message naming every such entry.
    pub fn check_listed(&self, listed: &BTreeSet<String>) -> Result<(), String> {
        let stale: Vec<String> = self
            .entries
            .iter()
            .filter(|entry| !listed.contains(&entry.id))
            .map(|entry| format!("{} #{}", entry.id, entry.issue))
            .collect();
        if stale.is_empty() {
            return Ok(());
        }
        Err(format!(
            "no binary of this run lists these known failures; remove their lines: {}",
            stale.join(", ")
        ))
    }

    /// The issue of the entry whose id is exactly `id`.
    #[must_use]
    pub fn issue_of(&self, id: &str) -> Option<u32> {
        self.entries
            .iter()
            .find(|entry| entry.id == id)
            .map(|entry| entry.issue)
    }

    /// The libtest names of the entries of `binary`: their ids with `<binary>::` taken off.
    #[must_use]
    pub fn names_in(&self, binary: &str) -> Vec<String> {
        let prefix = format!("{binary}::");
        self.entries
            .iter()
            .filter_map(|entry| entry.id.strip_prefix(&prefix).map(str::to_owned))
            .collect()
    }
}

#[cfg(test)]
mod tests;
