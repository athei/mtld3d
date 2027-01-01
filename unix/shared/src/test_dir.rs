//! A directory of a unit test's own that goes with the test.
//!
//! The crates whose tests need one include this file by its path, since a
//! crate cannot offer another one an item that only tests build.

use std::{
    env, fs,
    io::ErrorKind,
    ops::Deref,
    path::{Path, PathBuf},
    process,
};

/// A new, empty directory in the temporary directory, removed when this is dropped.
///
/// A failed assertion drops it too. Only a test process that is killed leaves it.
pub struct TestDir(PathBuf);

impl TestDir {
    /// Make one whose name holds `name` and the process.
    pub fn new(name: &str) -> Self {
        let mut number = 0_u32;
        loop {
            let path = env::temp_dir().join(format!("mtld3d-{name}-{}-{number}", process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                // Another test's, or one that a killed process with this pid left.
                Err(error) if error.kind() == ErrorKind::AlreadyExists => number += 1,
                Err(error) => panic!("{}: {error}", path.display()),
            }
        }
    }
}

impl Deref for TestDir {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for TestDir {
    fn as_ref(&self) -> &Path {
        self
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        // No panic: one during the unwinding of a failed test would hide its message.
        if let Err(error) = fs::remove_dir_all(&self.0) {
            eprintln!("{} was not removed: {error}", self.0.display());
        }
    }
}

// Named by its path, as the crates that include this file would look beside it.
#[cfg(test)]
#[path = "test_dir/tests.rs"]
mod tests;
