//! Where present puts the frame in a drawable that covers letterbox bars as well.
//!
//! Under `EmulateModeset` win32u keeps a fullscreen window's client rect at
//! the mode, scaled uniformly onto the screen and centred, while winemac
//! sizes the Cocoa window to the whole screen and paints black bars around
//! the client rect, below the client views. The Wine host frames the metal
//! view over the whole screen there (`letterbox_frame` under
//! `macdrv/wine/`), so the game's opaque layer is the only one on the screen,
//! which direct-to-display needs, and publishes the bars on the view's
//! attachment record. Present then draws the frame into the rect between the
//! bars and clears the rest of the drawable to black.
//!
//! The bars travel as shares of each axis rather than as pixels, so they
//! apply to whatever drawable the layer gets, at its own size or capped
//! below it on a scaled display mode.

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLTexture;

use super::bounded_cast;

/// A bar's share of its axis that stands for the whole axis.
///
/// Sixteen bits per bar put an edge within an eighth of a pixel of where it
/// was on an axis of up to 16384 pixels, so rounding to the drawable's
/// pixels lands every edge back on the pixel it came from.
pub const SHARE_ONE: f64 = 65535.0;

/// A rect in drawable pixels, origin at the top left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PictureRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Where a present pass writes: a texture, and the rect of it the picture fills.
pub struct PresentTarget<'a> {
    pub texture: &'a ProtocolObject<dyn MTLTexture>,
    /// The rect the picture fills, `None` for the whole texture.
    ///
    /// A pass with a rect draws inside it and clears the rest of the texture
    /// to opaque black.
    pub picture: Option<PictureRect>,
}

impl<'a> PresentTarget<'a> {
    /// The whole of `texture`.
    #[must_use]
    pub const fn whole(texture: &'a ProtocolObject<dyn MTLTexture>) -> Self {
        Self {
            texture,
            picture: None,
        }
    }

    /// The width and height the picture fills, in pixels.
    #[must_use]
    pub fn extent(&self) -> (usize, usize) {
        self.picture.map_or_else(
            || (self.texture.width(), self.texture.height()),
            |rect| {
                let pixels =
                    |value: u32| usize::try_from(value).expect("a 64-bit host holds every u32");
                (pixels(rect.width), pixels(rect.height))
            },
        )
    }
}

/// The widths of the four bars around the picture, each a share of its axis.
///
/// A share is in units of 1/[`SHARE_ONE`] of the view's width or height.
/// Top and bottom count from the drawable's first and last rows. Packed into
/// one word ([`Self::pack`]) so the main thread publishes all four to the
/// presenter in one store, and the zero word is no bars.
#[derive(Debug, PartialEq, Eq)]
pub struct PictureMargins {
    pub left: u16,
    pub top: u16,
    pub right: u16,
    pub bottom: u16,
}

impl PictureMargins {
    /// No bars: the picture is the whole drawable.
    pub const NONE: Self = Self {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };

    /// Fold the four shares into one word, 16 bits each.
    #[must_use]
    pub fn pack(&self) -> u64 {
        (u64::from(self.left) << 48)
            | (u64::from(self.top) << 32)
            | (u64::from(self.right) << 16)
            | u64::from(self.bottom)
    }

    /// Read back what [`Self::pack`] wrote.
    #[must_use]
    pub fn unpack(bits: u64) -> Self {
        let field =
            |shift: u32| u16::try_from((bits >> shift) & 0xffff).expect("masked to sixteen bits");
        Self {
            left: field(48),
            top: field(32),
            right: field(16),
            bottom: field(0),
        }
    }
}

/// Where the picture goes in a drawable of `drawable` pixels, `None` for the whole drawable.
///
/// Each edge is its bar's share of the axis, rounded to the drawable's
/// pixels. Margins that leave no picture, or none at all, give the whole
/// drawable, which is what a present does in a view that does not reach
/// past its client view.
#[must_use]
pub fn picture_rect(margins: &PictureMargins, drawable: (u32, u32)) -> Option<PictureRect> {
    if *margins == PictureMargins::NONE {
        return None;
    }
    let pixels = |share: u16, axis: u32| {
        let pixel = f64::from(share) / SHARE_ONE * f64::from(axis);
        bounded_cast::f64_to_u32_saturating(pixel.round()).min(axis)
    };
    let x0 = pixels(margins.left, drawable.0);
    let x1 = drawable.0 - pixels(margins.right, drawable.0);
    let y0 = pixels(margins.top, drawable.1);
    let y1 = drawable.1 - pixels(margins.bottom, drawable.1);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let rect = PictureRect {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    };
    let whole = rect.width == drawable.0 && rect.height == drawable.1;
    (!whole).then_some(rect)
}

#[cfg(test)]
mod tests;
