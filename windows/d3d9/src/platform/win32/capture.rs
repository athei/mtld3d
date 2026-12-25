//! The Ctrl+Shift+P chord, read from the keyboard through `GetKeyState`.
//!
//! Not `GetAsyncKeyState`: under Wine that call processes the Mac driver's
//! pending events, so a resize macOS made reaches the window procedure from
//! inside `Present`, and a game may release the presenting device there.
//! `GetKeyState` runs no window procedure. Wine stops updating a thread's key
//! state while a key or mouse button message waits unread in its queue, so a
//! game that leaves those unread loses the chord.

use std::sync::atomic::{AtomicBool, Ordering};

use mtld3d_core::capture_chord::{self, CAPTURE_KEY};

#[link(name = "user32")]
unsafe extern "system" {
    fn GetKeyState(vkey: i32) -> i16;
}

/// Whether the capture chord was pressed since the previous poll, by any device.
///
/// True on the poll that sees P go down while Control and Shift are held and
/// Alt is not; false while P stays held.
pub fn capture_hotkey_pressed() -> bool {
    /// The capture key's state at the previous poll, by any device.
    ///
    /// The resource is process-wide: every device's thread reads the state
    /// of one keyboard, so one latch turns one press into one request.
    /// Two threads that present side by side and see different key states,
    /// one of them with key messages unread, flip the latch on every poll,
    /// so a chord held then requests again and again.
    static CAPTURE_KEY_DOWN_LAST: AtomicBool = AtomicBool::new(false);
    let down = key_down(CAPTURE_KEY);
    let was_down = CAPTURE_KEY_DOWN_LAST.swap(down, Ordering::Relaxed);
    capture_chord::chord_pressed(was_down, down, |modifier| key_down(modifier.virtual_key()))
}

fn key_down(vkey: i32) -> bool {
    // SAFETY: `GetKeyState` is a thread-safe Win32 syscall taking an
    // `int vkey`; every caller passes a valid virtual-key constant.
    unsafe { GetKeyState(vkey) }.cast_unsigned() & 0x8000 != 0
}
