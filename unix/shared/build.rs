use std::{path::PathBuf, process::Command};

fn main() {
    println!("cargo::rustc-check-cfg=cfg(mtld3d_crumb)");
    println!("cargo:rerun-if-env-changed=MTLD3D_CRUMB");
    if std::env::var("MTLD3D_CRUMB").is_ok_and(|v| !v.is_empty() && v != "0") {
        println!("cargo:rustc-cfg=mtld3d_crumb");
    }

    println!("cargo::rustc-check-cfg=cfg(perf_tracking)");
    println!("cargo:rerun-if-env-changed=MTLD3D_PERF");
    if std::env::var("MTLD3D_PERF").is_ok_and(|v| !v.is_empty() && v != "0") {
        println!("cargo:rustc-cfg=perf_tracking");
    }

    // Stamp the release identity into every cdylib that links this crate, so a
    // captured log names the release it came from. The exact binary is named by
    // the linker-assigned image ID the same log line carries (`crate::image`);
    // this half only has to say which release the source is from.
    println!("cargo:rustc-env=MTLD3D_BUILD={}", build_id());
}

/// Release identity: `git describe` over the release tags, or `unknown` outside a checkout.
///
/// Deliberately no `--dirty`. Keeping that flag honest would mean watching every
/// crate's sources from here, and this crate sits upstream of all three cdylibs,
/// so each source edit would rebuild the whole tree. The image ID in the same log
/// line already changes whenever the binary's contents change, which is what
/// `--dirty` was approximating.
///
/// The release version lives only in the `vX.Y.Z` tag, so a build from an
/// exported source tree has no version to name and stamps `unknown`. The
/// Makefile's `BUILD_ID` computes the same string, and `make bundle` refuses
/// `unknown`.
fn build_id() -> String {
    // Tags matter as much as commits: cutting a release changes the identity
    // without touching a single source file or moving HEAD, and a release
    // artifact stamped with the previous version is the one mistake this line
    // exists to prevent.
    //
    // `HEAD` is per-worktree, and names the ref rather than the commit, so it
    // is the one file read from the worktree's own gitdir: it moves on a branch
    // switch and stays put on a commit. Everything a ref names lives in the
    // common gitdir instead, and resolving one against the worktree gitdir
    // yields a path that does not exist, which the filter below silently drops.
    //
    // The branch's loose ref is not enough on its own: a ref that only lives
    // in `packed-refs` when the build runs has no loose file to watch, and the
    // next commit writes that loose file without touching anything watched, so
    // the stamp would keep naming the packed commit on every later build. The
    // worktree's reflog, `logs/HEAD` in its own gitdir, is appended on every
    // commit, reset, cherry-pick and checkout in that worktree, packed ref or
    // not, and only in that worktree, so commits elsewhere rebuild nothing
    // here. (Watching all of `refs/heads` would rebuild every worktree on any
    // commit in any of them.) A checkout without reflogs has no such file and
    // falls back to the watches above.
    if let (Some(git_dir), Some(common_dir)) = (
        git(&["rev-parse", "--absolute-git-dir"]).map(PathBuf::from),
        common_dir(),
    ) {
        let mut watch = vec![
            git_dir.join("HEAD"),
            git_dir.join("logs").join("HEAD"),
            common_dir.join("packed-refs"),
            common_dir.join("refs").join("tags"),
        ];
        if let Some(head_ref) = git(&["symbolic-ref", "--quiet", "HEAD"]) {
            watch.push(common_dir.join(head_ref));
        }
        for path in watch.iter().filter(|p| p.exists()) {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    git(&["describe", "--tags", "--always", "--match", "v[0-9]*"])
        .unwrap_or_else(|| "unknown".to_owned())
}

/// The gitdir every worktree of a repository shares, as an absolute path.
///
/// Branch refs, tags and `packed-refs` all live here rather than in a
/// worktree's own gitdir; outside a worktree the two are the same directory.
/// `git` reports the path relative to the directory it ran in wherever that is
/// shorter, and every `git` here runs in the manifest directory, so that is
/// what a relative answer is anchored at.
fn common_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(git(&["rev-parse", "--git-common-dir"])?);
    if dir.is_absolute() {
        return Some(dir);
    }
    Some(PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR")?).join(dir))
}

/// Run `git` in the manifest directory, returning trimmed stdout on success.
///
/// Any failure (no git, no checkout, non-zero exit, empty output) yields `None`
/// so the caller can fall back.
fn git(args: &[&str]) -> Option<String> {
    let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR")?;
    Command::new("git")
        .current_dir(manifest_dir)
        .args(args)
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}
