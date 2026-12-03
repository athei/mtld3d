fn main() {
    // Every link of `d3d9`, its export list included, is the Makefile's; a
    // native build also needs `mtld3d-unix` to take the native host.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        native_d3d_set();
    }

    // Diagnostic-only: `MTLD3D_CRUMB=1` enables the mmap breadcrumb in
    // `crate::crumb`. Routed through a build-script cfg instead of a
    // `RUSTFLAGS --cfg` flag so it composes with the per-target rustflags
    // set by `.cargo/config.toml` (env RUSTFLAGS *replaces* those, it does
    // not append).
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
}

/// Fails a native build of `d3d9` whose `mtld3d-unix` would take the Wine host.
///
/// `d3d9` picks its native side by target and `mtld3d-unix` its host by
/// `MTLD3D_NATIVE_D3D`, so a native target needs the variable too.
fn native_d3d_set() {
    println!("cargo:rerun-if-env-changed=MTLD3D_NATIVE_D3D");
    let set = std::env::var("MTLD3D_NATIVE_D3D").is_ok_and(|v| !v.is_empty() && v != "0");
    assert!(
        set,
        "a non-Windows d3d9 is the native build: set MTLD3D_NATIVE_D3D=1 (see `make native-d3d`)"
    );
}
