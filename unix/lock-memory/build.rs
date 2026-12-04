//! Compile the Lock heap against the snmalloc headers of the snmalloc-sys cargo resolved.
//!
//! snmalloc-sys ships snmalloc's source but declares no `links` key, so its
//! include directory reaches no build script through the environment. It is
//! looked up in `cargo metadata` for this crate's workspace instead, whose
//! lockfile pins the same snmalloc-sys the global allocator is built from.
//! The heap renames snmalloc's namespace, so a version that drifts from the
//! global allocator's would still link; the lockfiles keep them equal anyway.

use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

const HEAP: &str = "src/heap.cc";

fn main() {
    println!("cargo:rerun-if-changed={HEAP}");
    println!("cargo:rerun-if-changed=../Cargo.lock");
    let include = snmalloc_include();
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .file(HEAP)
        .include(&include)
        // The flags and defines snmalloc-sys builds the global allocator with.
        .flag("-fno-exceptions")
        .flag("-fno-rtti")
        .flag("-ftls-model=initial-exec")
        .define("SNMALLOC_CHECK_LOADS", "false")
        .define("SNMALLOC_PAGEID", "false")
        .define("SNMALLOC_USE_WAIT_ON_ADDRESS", "0")
        .warnings_into_errors(true)
        .compile("mtld3d_lock_heap");
}

/// The `upstream/src` directory of the snmalloc-sys package in this workspace's resolve.
///
/// # Panics
///
/// Panics when `cargo metadata` fails or names no snmalloc-sys package with
/// snmalloc's headers.
fn snmalloc_include() -> PathBuf {
    let cargo = env::var_os("CARGO").expect("cargo runs build scripts with CARGO set");
    let manifest = Path::new(&env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"))
        .join("Cargo.toml");
    let output = Command::new(cargo)
        .args([
            "metadata",
            "--format-version",
            "1",
            "--locked",
            "--manifest-path",
        ])
        .arg(&manifest)
        .output()
        .expect("run cargo metadata");
    assert!(
        output.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata = String::from_utf8(output.stdout).expect("cargo metadata prints UTF-8");
    metadata
        .split("\"manifest_path\":\"")
        .skip(1)
        .filter_map(|rest| rest.split('"').next())
        .map(Path::new)
        .filter(|path| {
            path.parent()
                .and_then(Path::file_name)
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("snmalloc-sys-"))
        })
        .filter_map(|path| path.parent().map(|dir| dir.join("upstream/src")))
        .find(|src| src.join("snmalloc/snmalloc.h").is_file())
        .expect("the workspace resolves an snmalloc-sys package with snmalloc's headers")
}
