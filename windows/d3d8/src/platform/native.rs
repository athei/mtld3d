//! The native side of `d3d8`: linked into `libd3d9.dylib` beside the D3D9 device.
//!
//! The D3D9 side is no concern of this file: `d3d9`'s `platform/native.rs`
//! exports `Direct3DCreate8` and passes [`crate::create8`] its own
//! `Direct3DCreate9`. The log lines go to the library's own logger, which
//! that `Direct3DCreate9` sets up.

/// Nothing to keep loaded: this code is part of `libd3d9.dylib`, which the host keeps.
///
/// The PE build pins `d3d8.dll` because a device's objects point into it;
/// here they point into the library the D3D9 device lives in, which outlives
/// every device as it does without D3D8.
pub const fn pin_image() {}
