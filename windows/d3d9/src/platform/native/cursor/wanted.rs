//! What the API thread asks the metal view's cursor to be, and the main thread's side of it.
//!
//! The API thread records the wanted cursor under one mutex and learns
//! whether a refresh has to be queued; `mtld3d_core::cursor::refresh` decides
//! that. The main thread's side lives behind a second mutex that only the
//! main thread takes, held while it does its `AppKit` work, so the API thread
//! never waits behind that work.

use core::marker::PhantomData;
use std::sync::{Arc, Mutex, MutexGuard};

use mtld3d_core::cursor::{
    BitmapLayout, premultiplied_rgba,
    refresh::{CursorRefresh, CursorRequest},
};
use objc2::MainThreadMarker;

use super::appkit::MainSide;
use crate::device::cursor::upscale_sprite;

/// The cursor the device asks its view to show.
pub type Wanted = CursorRequest<Arc<CursorBitmap>>;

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

    /// The request to show `bitmap`.
    pub fn wanted(bitmap: Arc<Self>) -> Wanted {
        CursorRequest::Image {
            hash: bitmap.hash,
            bitmap,
        }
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

/// The cursor one device asks its metal view for, shared by its API thread and the main thread.
///
/// Owned by the device's `SystemCursor`, and by each refresh queued for the
/// main thread until it runs. The device detaches before it lets go of it;
/// a main-thread side still in place when the last owner drops is leaked,
/// since that owner may be on a thread where it cannot be dropped.
pub struct ViewCursor {
    /// The request and the refresh bookkeeping, taken briefly by both threads.
    refresh: Mutex<CursorRefresh<Arc<CursorBitmap>>>,
    /// The main thread's side while attached; only the main thread takes this lock.
    main: Mutex<Option<Parked<MainSide>>>,
}

impl ViewCursor {
    /// Nothing wanted, and no main-thread side.
    pub const fn new() -> Self {
        Self {
            refresh: Mutex::new(CursorRefresh::new()),
            main: Mutex::new(None),
        }
    }

    /// Ask for `wanted`; `true` when the caller has to queue a main-thread refresh for it.
    pub fn want(&self, wanted: Wanted) -> bool {
        self.refresh().want(wanted)
    }

    /// Ask for a refresh of the unchanged request; `true` when the caller has to queue it.
    pub fn nudge(&self) -> bool {
        self.refresh().nudge()
    }

    /// The request for a refresh about to show it; the next change queues the next refresh.
    pub fn take(&self) -> Wanted {
        self.refresh().take()
    }

    /// Whether a main-thread side exists.
    pub fn attached(&self) -> bool {
        self.refresh().attached()
    }

    /// Put `side` in place of the main-thread side and return the one it replaces.
    pub fn replace_main(&self, side: Option<MainSide>, mtm: MainThreadMarker) -> Option<MainSide> {
        let attached = side.is_some();
        let previous =
            core::mem::replace(&mut *self.main(), side.map(|side| Parked::new(side, mtm)));
        self.refresh().set_attached(attached);
        previous.map(|side| side.take(mtm))
    }

    /// Run `f` on the main-thread side; nothing runs while detached.
    ///
    /// The side's lock is held for the call, which only the main thread takes.
    pub fn with_main(&self, mtm: MainThreadMarker, f: impl FnOnce(&mut MainSide)) {
        let mut main = self.main();
        if let Some(side) = main.as_mut() {
            f(side.get_mut(mtm));
        }
    }

    fn refresh(&self) -> MutexGuard<'_, CursorRefresh<Arc<CursorBitmap>>> {
        self.refresh
            .lock()
            .expect("view cursor request mutex poisoned")
    }

    fn main(&self) -> MutexGuard<'_, Option<Parked<MainSide>>> {
        self.main
            .lock()
            .expect("view cursor main-side mutex poisoned")
    }
}

/// A value of the main thread, held by its address so that a `Send` holder can carry it.
///
/// `Parked<T>` is `Send` and `Sync` for every `T`: it holds a `usize` and a
/// `PhantomData<fn() -> T>`, both of which are. That is sound because the
/// value is never reached off the main thread: [`Self::new`] takes the main
/// thread's marker, so the value is made there, and every access to it,
/// [`Self::get_mut`] and [`Self::take`], takes the marker too. A shared
/// `&Parked` reaches nothing. One dropped without [`Self::take`] leaks its
/// value rather than drop it on a thread that may not be the main thread.
pub struct Parked<T> {
    /// The address of the value's box.
    address: usize,
    value: PhantomData<fn() -> T>,
}

impl<T> Parked<T> {
    /// Park `value`.
    pub fn new(value: T, _mtm: MainThreadMarker) -> Self {
        Self {
            address: Box::into_raw(Box::new(value)).expose_provenance(),
            value: PhantomData,
        }
    }

    /// The parked value.
    pub fn get_mut(&mut self, _mtm: MainThreadMarker) -> &mut T {
        // SAFETY: `address` is the box `new` leaked, which only `take` frees
        // and only this `Parked` names, so the value is live and the `&mut
        // self` borrow is the only one; the marker keeps it on the main thread
        // the value was made on.
        unsafe { &mut *core::ptr::with_exposed_provenance_mut::<T>(self.address) }
    }

    /// The parked value, unparked.
    pub fn take(self, _mtm: MainThreadMarker) -> T {
        // SAFETY: as in `get_mut`; `self` is consumed, so the box is freed once.
        *unsafe { Box::from_raw(core::ptr::with_exposed_provenance_mut::<T>(self.address)) }
    }
}
