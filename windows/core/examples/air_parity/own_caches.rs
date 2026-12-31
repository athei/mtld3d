//! A run whose caches are in a directory of its own, which goes when the run ends.
//!
//! Metal makes a folder in `com.apple.gpuarchiver` of the user's cache
//! directory for every binary archive and never removes it. Every process
//! uses that directory, and nothing in a folder says whose it is. So the run
//! is a second process, for which macOS puts a component of our choice behind
//! the user's cache directory. All that is below it is of that process.

use std::{
    env,
    ffi::{OsStr, c_char, c_int},
    fs, io,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    process::{self, Command},
};

/// Names the component. macOS reads it when a process first asks for the directory.
const SUFFIX: &str = "DIRHELPER_USER_DIR_SUFFIX";
/// What the component starts with; the number of the first process follows.
const PREFIX: &str = "mtld3d.air-parity-run.";
/// `_CS_DARWIN_USER_CACHE_DIR`.
const USER_CACHE_DIR: c_int = 65_538;
/// `PATH_MAX`.
const LONGEST: usize = 1024;

unsafe extern "C" {
    /// Writes a string of the system and its zero byte, and returns the length of both.
    fn confstr(name: c_int, buffer: *mut c_char, size: usize) -> usize;
}

/// The directory that holds the caches of this process.
///
/// `getconf` does not answer this: it ignores [`SUFFIX`].
pub fn root() -> io::Result<PathBuf> {
    let mut path = [0_u8; LONGEST];
    // SAFETY: the pointer and length describe `path`, which nothing else uses.
    let length = unsafe { confstr(USER_CACHE_DIR, path.as_mut_ptr().cast(), path.len()) };
    let path = length.checked_sub(1).and_then(|end| path.get(..end));
    let path = path.ok_or_else(|| io::Error::other("macOS names no cache directory"))?;
    Ok(Path::new(OsStr::from_bytes(path)).to_owned())
}

/// Do `work` in a second process with the same arguments, then remove its caches.
///
/// In that process this calls `work`, but only once its caches are apart.
pub fn run(work: impl FnOnce() -> Result<bool, String>) -> Result<bool, String> {
    let text = |error: io::Error| error.to_string();
    let root = root().map_err(text)?;
    if let Some(name) = env::var_os(SUFFIX) {
        if name.as_bytes().starts_with(PREFIX.as_bytes()) && root.ends_with(&name) {
            return work();
        }
        return Err(format!(
            "{SUFFIX} is {}, and {} is no directory of this run",
            name.display(),
            root.display()
        ));
    }
    let name = format!("{PREFIX}{}", process::id());
    let caches = root.join(&name);
    if caches.exists() {
        return Err(format!("{} is already there", caches.display()));
    }
    let status = Command::new(env::current_exe().map_err(text)?)
        .args(env::args_os().skip(1))
        .env(SUFFIX, name)
        .status()
        .map_err(text)?;
    fs::remove_dir_all(&caches).map_err(|error| format!("{}: {error}", caches.display()))?;
    let code = status.code();
    code.map(|code| code == 0)
        .ok_or_else(|| format!("the run ended with {status}"))
}
