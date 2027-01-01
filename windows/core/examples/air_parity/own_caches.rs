//! A run whose caches are in a directory of its own, which goes when the run ends.
//!
//! Metal makes a folder in `com.apple.gpuarchiver` of the user's cache
//! directory for every binary archive and never removes it. Every process
//! uses that directory, and nothing in a folder says whose it is. So the run
//! is a second process, for which macOS puts a component of our choice behind
//! the user's cache directory. All that is below it is of that process.
//!
//! The first process removes the directory when the second has ended. When
//! only the first is killed, the second ends itself and removes it.

use std::{
    env,
    ffi::{OsStr, c_char, c_int},
    fs, io,
    os::unix::{
        ffi::OsStrExt,
        process::{CommandExt, parent_id},
    },
    path::{Path, PathBuf},
    process::{self, Command, Stdio},
    thread,
};

/// Names the component. macOS reads it when a process first asks for the directory.
const SUFFIX: &str = "DIRHELPER_USER_DIR_SUFFIX";
/// What the component starts with; the number of the first process follows and ends it.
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
/// `getconf` does not answer this: it ignores [`SUFFIX`]. The path is absolute.
pub fn root() -> io::Result<PathBuf> {
    let mut path = [0_u8; LONGEST];
    // SAFETY: the pointer and length describe `path`, which nothing else uses.
    let length = unsafe { confstr(USER_CACHE_DIR, path.as_mut_ptr().cast(), path.len()) };
    let path = length.checked_sub(1).and_then(|end| path.get(..end));
    let path = path.map(|path| Path::new(OsStr::from_bytes(path)));
    path.filter(|path| path.is_absolute())
        .map(Path::to_owned)
        .ok_or_else(|| io::Error::other("macOS names no cache directory"))
}

/// Do `work` in a second process with the same arguments, then remove its caches.
///
/// In that process this calls `work`, but only once its caches are apart.
pub fn run(work: impl FnOnce() -> Result<bool, String>) -> Result<bool, String> {
    let text = |error: io::Error| error.to_string();
    if let Some(name) = env::var_os(SUFFIX) {
        // Before `root`, which makes the directory: a process that is refused leaves none.
        if name != format!("{PREFIX}{}", parent_id()).as_str() {
            return Err(format!(
                "{SUFFIX} is {}, which the process that started this one did not choose",
                name.display()
            ));
        }
        let root = root().map_err(text)?;
        if !root.ends_with(&name) {
            return Err(format!("{} is no directory of this run", root.display()));
        }
        end_with_first(root);
        return work();
    }
    let root = root().map_err(text)?;
    let name = format!("{PREFIX}{}", process::id());
    let caches = root.join(&name);
    if caches.exists() {
        return Err(format!("{} is already there", caches.display()));
    }
    let mut second = Command::new(env::current_exe().map_err(text)?)
        .args(env::args_os().skip(1))
        .env(SUFFIX, name)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(text)?;
    // Held until the second has ended: `wait` closes the pipe it finds in the child.
    let pipe = second.stdin.take();
    let status = second.wait().map_err(text)?;
    drop(pipe);
    match fs::remove_dir_all(&caches) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(format!(
            "the run ended with {status}, and {} stays: {error}",
            caches.display()
        )),
        _ => status
            .code()
            .map(|code| code == 0)
            .ok_or_else(|| format!("the run ended with {status}")),
    }
}

/// End this second process when the first is gone, and remove its `caches`.
///
/// Nothing is written to the pipe on standard input, so its end says that
/// the first process no longer holds it.
fn end_with_first(caches: PathBuf) {
    thread::spawn(move || {
        let _ = io::copy(&mut io::stdin(), &mut io::sink());
        // The other threads end as `rm` takes this process over, so none adds to the directory.
        let error = Command::new("/bin/rm").arg("-rf").arg(&caches).exec();
        eprintln!("{} stays: {error}", caches.display());
        process::exit(1);
    });
}
