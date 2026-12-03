//! Links the end-to-end test executables for macOS and for Windows.
//!
//! A macOS test executable starts in `mtld3d_tests_entry`
//! (`src/platform/macos/entry.rs`), which keeps the main thread for `AppKit`
//! and runs rustc's `main` on a thread of its own.
//!
//! The Windows executables link the way the Makefile links the DLLs (`windows-i686`,
//! `windows-arm64x`): `lld-link` in its MinGW mode (`-lldmingw`) under
//! `/nodefaultlib`, against the CRT and the import libraries of the llvm-mingw
//! sysroot of the target, in the install `LLVM_MINGW` names. The MinGW mode
//! finds an import library rustc names (`kernel32.lib`) as the sysroot's
//! `libkernel32.a`, and `/nodefaultlib` keeps out every library an object asks
//! for itself (`/DEFAULTLIB:msvcrt`), so no MSVC library takes part.

fn main() {
    println!("cargo:rerun-if-env-changed=LLVM_MINGW");
    println!("cargo:rerun-if-env-changed=WINE_SDK");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-arg-tests=-Wl,-e,_mtld3d_tests_entry");
        return;
    }
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").expect("cargo sets CARGO_CFG_TARGET_ARCH");
    // Spelled out, so a target nobody has linked here fails naming itself
    // rather than linking another sysroot's CRT.
    let (sysroot, wine_dir) = match arch.as_str() {
        "x86" => ("i686-w64-mingw32", "i386-windows"),
        "x86_64" => ("x86_64-w64-mingw32", "x86_64-windows"),
        "aarch64" => ("aarch64-w64-mingw32", "aarch64-windows"),
        // Checked there with the workspace (`clippy-pe-arm64x`), never linked.
        "arm64ec" => return,
        arch => panic!("no test executable is linked for target arch `{arch}`"),
    };
    let mingw = std::env::var("LLVM_MINGW").unwrap_or_else(|_| {
        panic!("LLVM_MINGW is not set; it names the llvm-mingw install whose CRT the test executables link")
    });
    let lib = format!("{mingw}/{sysroot}/lib");
    println!("cargo:rustc-link-search=native={lib}");
    println!("cargo:rustc-link-arg=-lldmingw");
    println!("cargo:rustc-link-arg=/nodefaultlib");
    if arch == "x86" {
        // rustc asks an i386 link for a table of safe exception handlers,
        // which llvm-mingw's CRT is not built for; the DLLs have none either.
        println!("cargo:rustc-link-arg=/safeseh:no");
    }
    println!("cargo:rustc-link-arg={lib}/crt2.o");
    for name in ["mingw32", "mingwex", "ucrt"] {
        println!("cargo:rustc-link-arg={lib}/lib{name}.a");
    }
    // The compiler runtime of llvm-mingw's clang, which its CRT calls
    // (`_alloca` on i386), where its own driver would link it.
    let builtins = std::process::Command::new(format!("{mingw}/bin/clang"))
        .args([&format!("--target={sysroot}"), "-print-libgcc-file-name"])
        .output()
        .expect("running llvm-mingw's clang");
    assert!(
        builtins.status.success(),
        "{mingw}/bin/clang names no compiler runtime for {sysroot}"
    );
    let builtins = String::from_utf8(builtins.stdout).expect("a path is UTF-8");
    println!("cargo:rustc-link-arg={}", builtins.trim());
    // Last, as in the DLLs' link, so that the C runtime functions Wine's ntdll
    // also exports (`memcpy`) come from the UCRT above: the linker takes a
    // symbol from the first library that defines it. It carries the compiler
    // support of MSVC's static CRT that the Rust code calls (`__chkstk`).
    let wine_sdk = std::env::var("WINE_SDK").expect("WINE_SDK must be set");
    println!("cargo:rustc-link-arg={wine_sdk}/lib/wine/{wine_dir}/libntdll.a");
}
