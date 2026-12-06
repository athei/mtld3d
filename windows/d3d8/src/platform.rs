//! What `d3d8` needs from the system it runs on, behind one interface.
//!
//! The PE build is `d3d8.dll` over mtld3d's `d3d9.dll` and gets the Win32
//! implementation; a native build is linked into `libd3d9.dylib` beside the
//! D3D9 device and gets the native one. Both define [`pin_image`]. The Win32
//! one also defines `heap_string`, for the shader validators that only
//! `d3d8.dll` exports (`validate.rs`, the crate's other Windows-only module).

#[cfg_attr(windows, path = "platform/win32.rs")]
#[cfg_attr(not(windows), path = "platform/native.rs")]
mod imp;
#[cfg(windows)]
pub use imp::heap_string;
pub use imp::pin_image;
