//! MSVC's `type_info` vtable for the aarch64 and arm64ec Windows builds.
//!
//! The ARM64X `mtld3d.dll` and `d3d9.dll` link llvm-mingw's CRT under
//! `/nodefaultlib` (see `windows-arm64x` in the Makefile), and no library in
//! that link defines the vtable std references.

/// The `type_info` vtable, under its MSVC decorated name.
///
/// std's object file defines `__rust_panic_type_info`, the C++ type descriptor
/// `catch_unwind` uses for a Rust panic, and that descriptor's first field
/// points at this vtable, so every image that links std needs the name to
/// resolve. Two kinds of image link this definition:
///
/// - The ARM64X `mtld3d.dll` and `d3d9.dll`, which link llvm-mingw's CRT under
///   `/nodefaultlib`, where nothing else defines it. Each links its own std and
///   both build this crate, so the linker takes the vtable's object out of
///   either static library for std's reference.
/// - The aarch64 end-to-end test executables of the native ARM64 leg, which
///   link MSVC's `msvcrt.lib` through the xwin splat. There this definition
///   replaces MSVC's.
///
/// Nothing reads through it in either. The C++ frame handler
/// (`__CxxFrameHandler3`, which Wine implements) compares a thrown type with a
/// caught one by descriptor address and then by decorated name, never through
/// the vtable.
#[unsafe(export_name = "??_7type_info@@6B@")]
pub static TYPE_INFO_VFTABLE: [usize; 1] = [0];
