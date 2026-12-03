//! The harness's Win32-only methods, as traits a Win32 test brings into scope.
//!
//! They reach the device window through user32 and a surface's DC through
//! GDI, which only the Win32 build has.

use super::{
    GWL_EXSTYLE, GWL_STYLE, Rect, capture_mouse, dc_get_pixel, dc_set_pixel, foreground_window,
    get_cursor, make_topmost, script_cursor_hide, scripted_hides, send_message, set_cursor,
    window_long, window_rect,
};
use crate::{Harness, HarnessConfig, SurfaceDc};

/// A fullscreen `width`×`height` X8R8G8B8 device with no depth buffer.
///
/// Exclusive fullscreen is a Win32 mode: a build without it refuses
/// `Windowed = FALSE`.
///
/// # Panics
/// Panics if the factory, window, or device cannot be created.
#[must_use]
pub fn fullscreen_harness(width: u32, height: u32) -> Harness {
    Harness::create(&HarnessConfig {
        width,
        height,
        windowed: 0,
        ..HarnessConfig::default()
    })
}

/// What a test reaches of a [`Harness`]'s window and thread through user32.
pub trait HarnessWin32 {
    /// Capture mouse input without changing `ClipCursor`, for the visible cursor probe.
    ///
    /// Returns whether this window owns capture after the call.
    #[must_use]
    fn capture_mouse(&self, captured: bool) -> bool;

    /// Bring this harness's window to the foreground for a visible probe.
    #[must_use]
    fn foreground(&self) -> bool;

    /// Keep this harness's shown window above every window that is not topmost.
    fn make_topmost(&self);

    /// Have the window's own procedure call this device's `ShowCursor(FALSE)` on every `msg`.
    ///
    /// The hide a game's window procedure makes from inside its handler of a
    /// message. `0` hides on nothing and only has the procedure answer a
    /// synthesized `WM_ACTIVATE` itself (`script_cursor_hide` says why). The
    /// script ends before the harness releases the device.
    fn hide_cursor_from_window_procedure_on(&self, msg: u32);

    /// How many hides the window's procedure made for this device, and what the last one returned.
    #[must_use]
    fn window_procedure_hides(&self) -> (usize, i32);

    /// Send `msg` synchronously through the device window's wndproc.
    ///
    /// mtld3d subclasses that wndproc at `CreateDevice`, so tests can
    /// synthesize the messages macdrv posts (e.g. `WM_SIZE`) deterministically.
    fn send_window_message(&self, msg: u32, wparam: usize, lparam: isize) -> isize;

    /// user32 `GetCursor`: the thread cursor handle the d3d9 cursor module last pushed.
    ///
    /// Zero means none. The harness runs device calls and the window's wndproc
    /// on this thread, so this observes cursor realization directly.
    fn thread_cursor(&self) -> usize;

    /// user32 `SetCursor`: clobber the thread cursor.
    ///
    /// Simulates the native cursor taking over while the pointer was outside
    /// the window.
    fn set_thread_cursor(&self, cursor: usize) -> usize;

    /// user32 `GetWindowRect`: the device window's outer rect, in screen coordinates.
    ///
    /// A fullscreen device stretches that window over the monitor and puts it
    /// back on the way out, so the rect is how tests observe both.
    fn window_rect(&self) -> Rect;

    /// user32 `GetWindowLong(GWL_STYLE)`: the device window's style bits.
    fn window_style(&self) -> u32;

    /// user32 `GetWindowLong(GWL_EXSTYLE)`: the device window's extended style bits.
    fn window_exstyle(&self) -> u32;
}

impl HarnessWin32 for Harness {
    fn capture_mouse(&self, captured: bool) -> bool {
        capture_mouse(self.hwnd(), captured) == self.hwnd()
    }

    fn foreground(&self) -> bool {
        foreground_window(self.hwnd())
    }

    fn make_topmost(&self) {
        make_topmost(self.hwnd());
    }

    fn hide_cursor_from_window_procedure_on(&self, msg: u32) {
        // SAFETY: the device stays live until `Drop` or `release_device`,
        // and both end the window's script before releasing it.
        unsafe { script_cursor_hide(self.hwnd(), self.device(), msg) };
    }

    fn window_procedure_hides(&self) -> (usize, i32) {
        scripted_hides(self.hwnd())
    }

    fn send_window_message(&self, msg: u32, wparam: usize, lparam: isize) -> isize {
        send_message(self.hwnd(), msg, wparam, lparam)
    }

    fn thread_cursor(&self) -> usize {
        get_cursor()
    }

    fn set_thread_cursor(&self, cursor: usize) -> usize {
        set_cursor(cursor)
    }

    fn window_rect(&self) -> Rect {
        window_rect(self.hwnd())
    }

    fn window_style(&self) -> u32 {
        window_long(self.hwnd(), GWL_STYLE)
    }

    fn window_exstyle(&self) -> u32 {
        window_long(self.hwnd(), GWL_EXSTYLE)
    }
}

/// What a test reaches of a held [`SurfaceDc`] through GDI.
pub trait SurfaceDcGdi {
    /// Read one pixel as a `COLORREF` (`0x00BBGGRR`).
    #[must_use]
    fn get_pixel(&self, x: i32, y: i32) -> u32;

    /// Paint one pixel; `color` is a `COLORREF` (`0x00BBGGRR`).
    ///
    /// Returns the colour GDI stored, which for a DIB of a lower-precision
    /// format is the nearest representable one.
    #[must_use]
    fn set_pixel(&self, x: i32, y: i32, color: u32) -> u32;

    /// Paint a `side` x `side` block of `color` (a `COLORREF`), origin at the top left.
    ///
    /// A block rather than a lone pixel: under a `render.scale` the write-back
    /// is a downscale and the read-back an upscale, and only an interior pixel
    /// comes through a resample pair unchanged.
    ///
    /// # Panics
    /// Panics if GDI stores any pixel as a colour other than `color`.
    fn fill_block(&self, side: i32, color: u32) {
        for y in 0..side {
            for x in 0..side {
                assert_eq!(
                    self.set_pixel(x, y, color),
                    color,
                    "SetPixel into the DC stores the colour it was handed",
                );
            }
        }
    }
}

impl SurfaceDcGdi for SurfaceDc<'_> {
    fn get_pixel(&self, x: i32, y: i32) -> u32 {
        dc_get_pixel(self.hdc().addr(), x, y)
    }

    fn set_pixel(&self, x: i32, y: i32, color: u32) -> u32 {
        dc_set_pixel(self.hdc().addr(), x, y, color)
    }
}
