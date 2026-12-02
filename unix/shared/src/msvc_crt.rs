//! The symbols of MSVC's static CRT that the Windows builds need and link no library for.
//!
//! Every PE image links llvm-mingw's CRT under `/nodefaultlib` (the DLLs in
//! `windows-i686` and `windows-arm64x` in the Makefile, the end-to-end test
//! executables in `windows/tests/build.rs`), and no library in that link
//! defines what is here. This crate is the one that every
//! image builds: `mtld3d.dll`, `d3d9.dll` and the end-to-end test executables.
//! The compiler support routines MSVC's static CRT also carries for the
//! `*-pc-windows-msvc` targets (`_chkstk`, the 64-bit arithmetic of i386 such
//! as `_aulldiv`) come from Wine's import library of `ntdll.dll`, which
//! exports them as Windows' does.

/// The `type_info` vtable, under its MSVC decorated name.
///
/// std's object file defines `__rust_panic_type_info`, the C++ type descriptor
/// `catch_unwind` uses for a Rust panic, and that descriptor's first field
/// points at this vtable, so every image that links std needs the name to
/// resolve. The linker takes the vtable's object out of this crate's library
/// for std's reference.
///
/// Nothing reads through it. The C++ frame handler (`__CxxFrameHandler3`,
/// which Wine implements) compares a thrown type with a caught one by
/// descriptor address and then by decorated name, never through the vtable.
#[unsafe(export_name = "??_7type_info@@6B@")]
pub static TYPE_INFO_VFTABLE: [usize; 1] = [0];

// `_fltused`, which LLVM names from every object it compiles for an x86 MSVC
// target that uses floating point: the convention by which MSVC's linker
// pulled in the floating-point support of its CRT. Nothing reads it; MSVC's
// CRT gives it this value. Defined in assembly, as an absolute symbol, so that
// it is no export of a DLL that links this crate.
#[cfg(target_arch = "x86")]
core::arch::global_asm!(".globl __fltused", ".set __fltused, 0x9875");
#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(".globl _fltused", ".set _fltused, 0x9875");

// `_tls_array`, the offset in the i386 thread environment block of the
// thread's TLS slot array, through which LLVM reads a thread-local variable
// for an i386 MSVC target (`fs:[_tls_array]`). MSVC's CRT defines it as an
// absolute symbol of this value; llvm-mingw's reads the offset directly.
#[cfg(target_arch = "x86")]
core::arch::global_asm!(".globl __tls_array", ".set __tls_array, 0x2c");
