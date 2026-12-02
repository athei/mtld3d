//! What the API thread asks the metal view's cursor to be, read by the main thread.
//!
//! The API thread writes the wanted cursor under the mutex and learns whether
//! a refresh has to be queued; the main thread takes the wanted cursor under
//! the same mutex and does its `AppKit` work after releasing it, so neither
//! side waits for the other's work.

use std::sync::{Arc, Mutex, MutexGuard};

use mtld3d_core::cursor::{BitmapLayout, premultiplied_rgba};

use crate::device::cursor::upscale_sprite;

/// A cursor bitmap upscaled for the display, premultiplied RGBA, ready for `AppKit`.
pub struct CursorBitmap {
    /// The content hash `SetCursorProperties` keyed it by, scale folded in.
    hash: u64,
    /// Width and height in pixels, and the hotspot in those pixels.
    pixels: BitmapLayout,
    /// Tight premultiplied RGBA rows.
    rgba: Vec<u8>,
}

impl CursorBitmap {
    /// Upscale the game's tight BGRA `pixels` of `layout` at `scale`; `None` when it overflows.
    pub fn build(hash: u64, layout: &BitmapLayout, pixels: &[u8], scale: u32) -> Option<Self> {
        layout.scaled(scale)?;
        let sprite = upscale_sprite(layout, pixels, scale);
        Some(Self {
            hash,
            pixels: BitmapLayout {
                width: sprite.width(),
                height: sprite.height(),
                x_hotspot: sprite.x_hotspot(),
                y_hotspot: sprite.y_hotspot(),
            },
            rgba: premultiplied_rgba(sprite.pixels()),
        })
    }

    /// The content hash the bitmap is cached under.
    pub const fn hash(&self) -> u64 {
        self.hash
    }

    /// Size and hotspot in pixels.
    pub const fn pixels(&self) -> &BitmapLayout {
        &self.pixels
    }

    /// Tight premultiplied RGBA rows.
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }
}

/// The cursor the device asks its view to show.
pub enum Wanted {
    /// Nothing asked yet: the host's cursor stays.
    Unset,
    /// The cursor is hidden: a blank cursor over the view.
    Blank,
    /// This bitmap over the view.
    Image(Arc<CursorBitmap>),
}

impl Wanted {
    /// The same request, sharing the bitmap.
    pub fn share(&self) -> Self {
        match self {
            Self::Unset => Self::Unset,
            Self::Blank => Self::Blank,
            Self::Image(bitmap) => Self::Image(Arc::clone(bitmap)),
        }
    }

    /// Whether `other` asks for the cursor this one does.
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Unset, Self::Unset) | (Self::Blank, Self::Blank) => true,
            (Self::Image(a), Self::Image(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// The cursor one device asks its metal view for, shared by its API thread and the main thread.
///
/// Owned by the device's `SystemCursor`, and by each refresh queued for the
/// main thread until it runs.
pub struct ViewCursor {
    state: Mutex<CursorWant>,
}

impl ViewCursor {
    /// Nothing wanted, and no main-thread side.
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(CursorWant {
                wanted: Wanted::Unset,
                main: 0,
                refresh_queued: false,
            }),
        }
    }

    /// Ask for `wanted`; `true` when the caller has to queue a main-thread refresh for it.
    ///
    /// An unchanged request asks nothing. While no main-thread side exists,
    /// or a refresh is already queued and has not yet read the request,
    /// nothing more is queued: the attach or that refresh reads it.
    pub fn want(&self, wanted: Wanted) -> bool {
        let mut state = self.lock();
        if state.wanted.same(&wanted) {
            return false;
        }
        state.wanted = wanted;
        if state.main == 0 || state.refresh_queued {
            return false;
        }
        state.refresh_queued = true;
        true
    }

    /// Take the request for a refresh about to run, and the main-thread side's address.
    ///
    /// The refresh after this one is queued by the next change.
    pub fn take_for_refresh(&self) -> (Wanted, usize) {
        let mut state = self.lock();
        state.refresh_queued = false;
        (state.wanted.share(), state.main)
    }

    /// Whether a main-thread side exists.
    pub fn attached(&self) -> bool {
        self.lock().main != 0
    }

    /// Put `main` in place of the main-thread side's address and return the one it replaces.
    ///
    /// `0` for none. Only the attach and the detach call it, each in a
    /// main-thread hop, so a refresh never finds an address that is being freed.
    pub fn replace_main(&self, main: usize) -> usize {
        core::mem::replace(&mut self.lock().main, main)
    }

    fn lock(&self) -> MutexGuard<'_, CursorWant> {
        self.state.lock().expect("view cursor mutex poisoned")
    }
}

/// The state behind [`ViewCursor`]'s mutex.
struct CursorWant {
    wanted: Wanted,
    /// The address of the main-thread side's box, `0` while detached.
    ///
    /// Read and freed on the main thread only; the API thread only compares
    /// it with zero.
    main: usize,
    /// A refresh is queued and has not yet taken the request.
    refresh_queued: bool,
}
