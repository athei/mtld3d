//! What `d3d8` needs from the system it runs on, behind one interface.
//!
//! The PE build is `d3d8.dll` over mtld3d's `d3d9.dll` and gets the Win32
//! implementation, which also holds the DLL's exports; a native build is
//! linked into `libd3d9.dylib` beside the D3D9 device and gets the native
//! one. Both define [`pin_image`], and this declaration is the only place the
//! crate tells the two builds apart.

#[cfg_attr(windows, path = "platform/win32.rs")]
#[cfg_attr(not(windows), path = "platform/native.rs")]
mod imp;
pub use imp::pin_image;
