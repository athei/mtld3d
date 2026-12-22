//! Cursor bitmap validation, acknowledged uploads, who places the cursor, and the resize hide rule.
//!
//! Shared by both cursor modes before the COM wrapper reads a locked surface.
//! The native build also takes its `NSCursor` pixels and point geometry from
//! here.

use mtld3d_types::D3DFMT_A8R8G8B8;

pub mod refresh;

/// `SIZE_RESTORED`: the `WM_SIZE` `wParam` of a window resized, neither minimised nor maximised.
pub const SIZE_RESTORED: usize = 0;
/// `SIZE_MINIMIZED`: the `WM_SIZE` `wParam` of a window that was minimised.
pub const SIZE_MINIMIZED: usize = 1;
/// `SIZE_MAXIMIZED`: the `WM_SIZE` `wParam` of a window that was maximised.
pub const SIZE_MAXIMIZED: usize = 2;
/// `SIZE_MAXSHOW`: the `WM_SIZE` `wParam` telling a window another one was restored from maximised.
pub const SIZE_MAXSHOW: usize = 3;
/// `SIZE_MAXHIDE`: the `WM_SIZE` `wParam` telling a window another one was maximised.
pub const SIZE_MAXHIDE: usize = 4;

/// The bitmap dimensions and hotspot before cursor scaling.
pub struct BitmapLayout {
    pub width: u32,
    pub height: u32,
    pub x_hotspot: u32,
    pub y_hotspot: u32,
}

/// A cursor image's size and hotspot in points, the unit `AppKit` sizes a cursor in.
pub struct CursorPoints {
    pub width: f64,
    pub height: f64,
    pub x_hotspot: f64,
    pub y_hotspot: f64,
}

impl BitmapLayout {
    /// Check the D3D9 format, extent, and the arithmetic used by either cursor mode.
    #[must_use]
    pub fn valid(&self, format: u32, display: (u32, u32), scale: u32) -> bool {
        format == D3DFMT_A8R8G8B8
            && self.width.is_power_of_two()
            && self.height.is_power_of_two()
            && self.width <= display.0
            && self.height <= display.1
            && self.scaled(scale).is_some()
    }

    /// Scaled dimensions and hotspot, bounded for GDI, Rust slices, and the wire length.
    #[must_use]
    pub fn scaled(&self, scale: u32) -> Option<Self> {
        if !(1..=8).contains(&scale) {
            return None;
        }
        let result = Self {
            width: self.width.checked_mul(scale)?,
            height: self.height.checked_mul(scale)?,
            x_hotspot: self.x_hotspot.checked_mul(scale)?,
            y_hotspot: self.y_hotspot.checked_mul(scale)?,
        };
        i32::try_from(result.width).ok()?;
        i32::try_from(result.height).ok()?;
        let bytes = result.width.checked_mul(result.height)?.checked_mul(4)?;
        isize::try_from(bytes).ok()?;
        Some(result)
    }

    /// Validate a locked row layout without dereferencing the supplied address.
    ///
    /// The surface owns the allocation contract. This rejects null pointers,
    /// short or negative pitches, and offsets that cannot be used by Rust slices.
    #[must_use]
    pub fn row_pitch(&self, address: usize, pitch: i32) -> Option<usize> {
        if address == 0 || self.height == 0 || self.width == 0 {
            return None;
        }
        let row = usize::try_from(self.width).ok()?.checked_mul(4)?;
        let pitch = usize::try_from(pitch).ok()?;
        if pitch < row {
            return None;
        }
        let last = usize::try_from(self.height - 1).ok()?.checked_mul(pitch)?;
        let length = last.checked_add(row)?;
        isize::try_from(length).ok()?;
        address.checked_add(length)?;
        Some(pitch)
    }
}

/// The size and hotspot in points of an upscaled cursor bitmap at `backing_scale`.
///
/// `pixels` is the bitmap after the upscale, in pixels. A display shows it
/// pixel for pixel when the upscale matched the backing scale, and larger or
/// smaller by their ratio when a fixed `cursor.scale` did not. A backing
/// scale that is not a positive number, which a view outside any window
/// reads, counts as 1.
#[must_use]
pub fn cursor_points(pixels: &BitmapLayout, backing_scale: f64) -> CursorPoints {
    let scale = if backing_scale.is_finite() && backing_scale > 0.0 {
        backing_scale
    } else {
        1.0
    };
    CursorPoints {
        width: f64::from(pixels.width) / scale,
        height: f64::from(pixels.height) / scale,
        x_hotspot: f64::from(pixels.x_hotspot) / scale,
        y_hotspot: f64::from(pixels.y_hotspot) / scale,
    }
}

/// Tight BGRA pixels as premultiplied RGBA, the byte order of an `NSBitmapImageRep`.
///
/// A bitmap rep of four 8-bit samples per pixel reads them premultiplied
/// with the alpha last unless its format says otherwise. A trailing partial
/// pixel is dropped.
#[must_use]
pub fn premultiplied_rgba(bgra: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bgra.len());
    for &[blue, green, red, alpha] in bgra.as_chunks::<4>().0 {
        out.extend_from_slice(&[
            premultiply(red, alpha),
            premultiply(green, alpha),
            premultiply(blue, alpha),
            alpha,
        ]);
    }
    out
}

/// The system cursor over the device window, as the system reports it.
pub enum NativeCursor {
    /// It could not be read, or the platform has none to report.
    Unread,
    /// The device window is not the foreground window, whose cursor is another window's.
    Background,
    /// The device window is the foreground window.
    Foreground {
        /// user32's `ShowCursor` display count is below zero.
        count_hidden: bool,
        /// The window's thread selected no cursor image.
        no_image: bool,
        /// Where the pointer is on the desktop.
        pointer: (i32, i32),
    },
}

impl NativeCursor {
    /// Whether the device window shows no system cursor, for either reason; `None` when unread.
    #[must_use]
    pub const fn hidden(&self) -> Option<bool> {
        match *self {
            Self::Unread => None,
            Self::Background => Some(false),
            Self::Foreground {
                count_hidden,
                no_image,
                ..
            } => Some(count_hidden || no_image),
        }
    }

    /// Whether the display count hides the cursor; `None` when the device window's is not known.
    #[must_use]
    pub const fn count_hidden(&self) -> Option<bool> {
        match *self {
            Self::Unread | Self::Background => None,
            Self::Foreground { count_hidden, .. } => Some(count_hidden),
        }
    }

    /// Where the pointer is, when the read said so.
    #[must_use]
    pub const fn pointer(&self) -> Option<(i32, i32)> {
        match *self {
            Self::Unread | Self::Background => None,
            Self::Foreground { pointer, .. } => Some(pointer),
        }
    }
}

/// Whether the overlay draws the cursor where `SetCursorPosition` puts it, apart from the pointer.
///
/// Asked on every `SetCursorPosition`. A fullscreen game that hides the
/// Win32 cursor, leaves the D3D cursor shown (`shown`: `ShowCursor(TRUE)`
/// with a bitmap set) and still positions it wants that cursor on screen,
/// where no system cursor can be. A windowed device's positions are desktop
/// coordinates, so its cursor stays with the pointer.
///
/// `count_hidden` reads the display count, and only runs once the device's
/// own state allows a placement. It answers `None` while the count of the
/// device window is not known, which keeps the cursor as it is, `placed` or
/// not.
pub fn overlay_takes_position(
    fullscreen: bool,
    shown: bool,
    placed: bool,
    count_hidden: impl FnOnce() -> Option<bool>,
) -> bool {
    fullscreen && shown && count_hidden().unwrap_or(placed)
}

/// Reconcile an upload, retrying a rejected hash-only request once with pixels.
///
/// The result is the upload acknowledgment to retain for the next call. A failed
/// full upload remains unknown, so visibility changes and retargets retry it.
pub fn reconcile_upload(known: bool, mut send: impl FnMut(bool) -> bool) -> bool {
    (known && send(false)) || send(true)
}

/// Whether a `WM_SIZE` of `size_type` drops the hides the game issues while handling it.
///
/// Some games hide the cursor while they answer a resize and show it again
/// only seconds later, which leaves the pointer gone for that long. The
/// device keeps a shown cursor shown across the game's handling of the
/// message dispatch the resize arrived in. Wine sends a restore as one
/// `WM_SYSCOMMAND` inside which the `WM_SIZE` and the activation messages
/// that follow it are sent, so that dispatch is the whole restore. A hide
/// the game issues once that dispatch has returned is honoured, since it is
/// the game hiding the cursor for its own reasons (a mouselook, say). A
/// minimise sizes nothing the game reloads for, and `SIZE_MAXSHOW` and
/// `SIZE_MAXHIDE` tell a window about another window, so they keep nothing.
/// A cursor the game had already hidden has nothing to keep.
#[must_use]
pub const fn resize_suppresses_hide(size_type: usize, cursor_shown: bool) -> bool {
    cursor_shown && matches!(size_type, SIZE_RESTORED | SIZE_MAXIMIZED)
}

/// `channel` scaled by `alpha` out of 255, rounded to the nearest value.
fn premultiply(channel: u8, alpha: u8) -> u8 {
    let scaled = (u16::from(channel) * u16::from(alpha) + 127) / 255;
    u8::try_from(scaled).expect("a channel scaled by at most 255 / 255 fits u8")
}

#[cfg(test)]
mod tests;
