//! The macOS implementation of the platform interface, for the suite run against `libd3d9.dylib`.
//!
//! The test executables start in [`entry`]'s process entry point rather than
//! rustc's `main`: the main thread runs the application's event loop
//! (`NSApplication::run`) for the life of the process, and libtest runs on a
//! thread of its own, so the library's synchronous hops to the main queue and
//! the window work here are served while tests block. A test window is a
//! borderless `NSWindow` whose content view is the device window the library
//! presents into; sizes cross the interface in backing pixels, as the
//! library's back buffers are. The library is opened from beside the
//! executable, once, and never closed. [`os`] holds what only the macOS side
//! reaches.
//!
//! This file is reached through a `path` attribute, so its children need one too.

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

#[path = "macos/appkit.rs"]
mod appkit;
#[path = "macos/entry.rs"]
mod entry;
#[path = "macos/factory.rs"]
mod factory;
#[path = "macos/lock_memory.rs"]
mod lock_memory;
#[path = "macos/main_thread.rs"]
mod main_thread;
#[path = "macos/memory.rs"]
mod memory;
#[path = "macos/window.rs"]
mod window;

pub use factory::{check_layer_loaded, direct3d_create8, direct3d_create9, direct3d_create9_ex};
pub use memory::{GuardedSlice, MemorySample, cpu_time};
pub use window::{client_size, create_window, destroy_window, resize_window};

/// What only the macOS side reaches: the main thread, `AppKit` state, the library's own exports.
///
/// The tests of `tests/e2e/native/` use it to hold the main thread, add
/// views of their own, read the tracking areas and cursors the layer puts
/// on a view, hand the layer a Lock memory source, and change a device's
/// frame limit.
pub mod os {
    pub use super::{
        OsWindowStyle,
        appkit::{
            ClaimedCursor, CursorArea, GROWN_POINTS, HeldView, SubviewKind,
            TRACKING_ACTIVE_IN_ACTIVE_APP, TRACKING_CURSOR_UPDATE, TRACKING_IN_VISIBLE_RECT,
            add_subview, arrow_cursor, backing_scale, claimed_cursor, current_cursor, cursor_areas,
            frame_points, layer_area_count, remove_subview, send_cursor_update,
            set_sentinel_cursor, subviews, tracking_area_owner_reads, view_pixels, window_of,
        },
        factory::set_max_fps,
        lock_memory::{LockWindow, WindowReserve},
        main_thread::{MainThreadHold, hold_main_thread, is_main_thread, run_on_main},
    };
}

/// The window styles only macOS has, for `WindowStyle::Os`: none yet.
///
/// The portable `Borderless` and `Framed` cover every window the suite makes
/// on macOS, so no value of this type exists and a `WindowStyle::Os` cannot
/// be built here.
pub struct OsWindowStyle(core::convert::Infallible);

/// Handle the window events waiting for this thread; always `true` on macOS.
///
/// The main thread runs the run loop that handles every window's events, so
/// a test thread has nothing to pump, and nothing tells it to quit.
#[must_use]
pub const fn pump() -> bool {
    true
}

/// Let `duration` pass; the main thread keeps the windows responsive meanwhile.
pub fn pause_responsive(duration: Duration) {
    std::thread::sleep(duration);
}

/// Wait `timeout`; the main thread keeps the windows responsive meanwhile.
///
/// Nothing ends the wait early: no message reaches a test thread here.
pub fn wait_responsive(timeout: Duration) {
    std::thread::sleep(timeout);
}

/// Nothing to forget: no window holds a device of its own on macOS.
pub const fn forget_window_device(_window: usize) {}

/// End this process at once with exit status `code`, running no exit handler.
///
/// # Panics
///
/// Panics if `code` does not fit an exit status.
pub fn terminate(code: u32) -> ! {
    let code = i32::try_from(code).expect("an exit status fits i32");
    // SAFETY: `_exit` ends the process at once; it has no precondition.
    unsafe { libc::_exit(code) }
}

/// The directory of the machine-wide display-mode lock, in the user's cache directory.
///
/// The one a Wine test process reaches through its home directory, so the
/// suites of both platforms meet on one lock.
///
/// # Panics
///
/// Panics when `HOME` is not set.
#[must_use]
pub fn display_mode_lock_dir() -> PathBuf {
    let home = std::env::var_os("HOME").expect("HOME names the user's home directory");
    PathBuf::from(home).join("Library/Caches/mtld3d")
}

/// Copy this test executable and `libd3d9.dylib` beside it into `dir`; the copy's path.
///
/// The copy opens the library beside itself, so the library goes along.
///
/// # Errors
///
/// Returns the error of resolving this executable or of either copy.
pub fn copy_test_executable(dir: &Path, name: &str) -> std::io::Result<PathBuf> {
    let exe = std::env::current_exe()?;
    let copy = dir.join(name);
    std::fs::copy(&exe, &copy)?;
    let library = factory::library_beside(&exe)?;
    std::fs::copy(&library, dir.join(factory::LIBRARY))?;
    Ok(copy)
}
