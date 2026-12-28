//! What the end-to-end suite needs from the system it runs on, behind one interface.
//!
//! The suite drives the layer as a game would: through a window, a message
//! queue and the factory exports of the library it loaded. The Windows build
//! of the suite runs under Wine against `d3d9.dll` and gets the Win32
//! implementation, `platform/win32.rs`; the macOS build of the suite, against
//! the native `libd3d9.dylib`, gets `platform/macos.rs`. Every implementation
//! defines the portable items re-exported here, which the harness and the
//! tests that hold on every platform use, and an `os` module with what only
//! that platform's own tests reach. The declaration below is the one place
//! the suite tells the builds apart.
//!
//! Where the platforms differ, a portable test may not depend on either answer:
//!
//! - `create_window(width, height, ..)` makes a borderless window whose client
//!   area is `width`×`height` on both. A `Framed` window is `width`×`height`
//!   outside its frame on Win32, where `CreateWindowEx` sizes the frame too,
//!   and inside it on macOS. No portable test reads a framed window's size.
//! - Sizes are backing pixels on macOS, and a window's content size there is
//!   a whole number of points: a pixel count the backing scale does not
//!   divide (an odd one at 2x) comes out up to one point off the request.
//! - `pump()` always returns `true` on macOS, where the main thread handles
//!   every window's events and nothing tells a test thread to quit.

#[cfg_attr(windows, path = "platform/win32.rs")]
#[cfg_attr(target_os = "macos", path = "platform/macos.rs")]
mod imp;
pub use imp::{
    GuardedSlice, MemorySample, check_layer_loaded, client_size, copy_test_executable, cpu_time,
    create_window, destroy_window, direct3d_create8, direct3d_create9, direct3d_create9_ex,
    display_mode_lock_dir, forget_window_device, os, pause_responsive, pump, resize_window,
    terminate, wait_responsive,
};

/// Whether a test window needs a title bar and resizing controls.
pub enum WindowStyle {
    /// A window with no frame, for rendering tests.
    Borderless,
    /// A window with a title bar and resizing controls, for window-management tests.
    ///
    /// Its requested size is the outer size on Win32 and the client area on
    /// macOS (see the module documentation).
    Framed,
    /// A style only this platform has, from [`os`].
    Os(os::OsWindowStyle),
}
