//! The system half of a device's cursor in the native build: an `NSCursor` over the metal subview.
//!
//! The D3D9 cursor state stays in the shared `CursorState`. What it realizes
//! is built here on the API thread, the game's bitmap upscaled and
//! premultiplied, and shown by the main thread, which claims the device's
//! metal subview with an `NSCursor` (`cursor/appkit.rs`). The API thread
//! hands the cursor over through the device's `ViewCursor`
//! (`cursor/wanted.rs`) and queues a refresh without waiting for it, so
//! `SetCursorProperties`, `ShowCursor` and `Present` never wait for the main
//! thread. Only the attach and the detach, which run inside `CreateDevice`, a
//! retargeting `Reset` and the last `Release`, wait for it, as those calls do
//! already. The pointer is the host's: `SetCursorPosition` does not move it.

use core::{ffi::c_void, fmt};
use std::{sync::Arc, time::Instant};

use log::debug;
use mtld3d_core::cursor::{BitmapLayout, NativeCursor};
use mtld3d_shared::{
    MetalHandle,
    bounded_cache::BoundedCache,
    mtl::{CURSOR_SPRITE_CACHE_ENTRIES, ClientSurfaceRequest},
    mtl_handle::NSViewKind,
};
use objc2::MainThreadMarker;
use wanted::{CursorBitmap, ViewCursor, Wanted};

use crate::{
    device::{
        DeviceInner,
        cursor::{DisplaySinks, LOG_TARGET, elapsed_us, tight_copy},
    },
    platform::cursor::SystemCursorOps,
};

#[path = "cursor/appkit.rs"]
mod appkit;
#[path = "cursor/wanted.rs"]
mod wanted;

/// A cursor image: the bitmap shown, or `None` for the hidden cursor.
///
/// Formats with `{:p}` as the bitmap's address; null for the hidden cursor.
pub struct CursorImage(Option<Arc<CursorBitmap>>);

impl fmt::Pointer for CursorImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let bitmap = self.0.as_ref().map_or(core::ptr::null(), Arc::as_ptr);
        fmt::Pointer::fmt(&bitmap, f)
    }
}

/// The calling thread's id for the cursor log lines; the native build logs none.
pub const fn current_thread_id() -> u32 {
    0
}

/// The id of the thread that handles a window's messages; the native build logs none.
pub const fn window_thread_id(_hwnd: *mut c_void) -> u32 {
    0
}

/// The view a device's cursor state follows, and the cursor it asks that view to show.
pub struct SystemCursor {
    view: *mut c_void,
    /// The request the main thread reads; shared with every refresh queued for it.
    shared: Arc<ViewCursor>,
    /// The bitmap `SetCursorProperties` made current, shown while the cursor is.
    current: Option<Arc<CursorBitmap>>,
    /// The bitmaps built from the game's cursors, by content hash, scale folded in.
    cache: BoundedCache<u64, Arc<CursorBitmap>>,
    /// The window's backing scale as last published, `0` before the first.
    backing_scale: u32,
}

impl SystemCursor {
    /// No overlay window: the cursor is an `NSCursor`.
    pub const HAS_OVERLAY: bool = false;

    /// The system cursor of a device on `view`, with no image yet.
    pub fn new(view: *mut c_void) -> Self {
        Self {
            view,
            shared: Arc::new(ViewCursor::new()),
            current: None,
            cache: BoundedCache::new(CURSOR_SPRITE_CACHE_ENTRIES),
            backing_scale: 0,
        }
    }

    /// The view the device presents into.
    pub const fn window(&self) -> *mut c_void {
        self.view
    }

    /// Follow another view.
    pub const fn set_window(&mut self, view: *mut c_void) {
        self.view = view;
    }

    /// The view's size in pixels the request carried, when it says the size may have changed.
    ///
    /// The unix side measured it on the main thread and put it in the
    /// request, so `Present` asks the main thread nothing.
    pub fn present_client_surface(
        view_handle: MetalHandle<NSViewKind>,
        reasons: ClientSurfaceRequest,
        pixels: Option<(u32, u32)>,
    ) -> Option<(u32, u32)> {
        if !reasons.intersects(ClientSurfaceRequest::CLIENT_AREA_CHANGED) {
            return None;
        }
        debug!(target: LOG_TARGET, "view {view_handle:?} re-framed ({reasons:?}): {pixels:?} pixels");
        pixels
    }

    /// Drop a pending resize: the view that asked for it is no longer the device's.
    pub fn drop_pending_resize(sinks: &DisplaySinks) {
        super::view::drop_resize(sinks.client_surface_request());
    }

    /// The cached bitmap of `hash`, or one built from the tight `pixels`; `None` when it overflows.
    fn bitmap(
        &mut self,
        hash: u64,
        layout: &BitmapLayout,
        pixels: &[u8],
        scale: u32,
    ) -> Option<(Arc<CursorBitmap>, &'static str)> {
        if let Some(bitmap) = self.cache.get(&hash) {
            return Some((Arc::clone(bitmap), "cache-hit"));
        }
        let Some(bitmap) = CursorBitmap::build(hash, layout, pixels, scale) else {
            log::warn!(
                target: LOG_TARGET,
                "cursor: a {}x{} bitmap overflows at {scale}x (hash={hash:#018x})",
                layout.width,
                layout.height,
            );
            return None;
        };
        let bitmap = Arc::new(bitmap);
        self.cache.insert(hash, Arc::clone(&bitmap));
        Some((bitmap, "built-fresh"))
    }

    /// Ask the view for `wanted`, queueing the main-thread refresh it needs without waiting for it.
    fn want(&self, wanted: Wanted) {
        if self.shared.want(wanted) {
            self.queue_refresh();
        }
    }

    /// Queue a main-thread refresh of the view's cursor, without waiting for it.
    fn queue_refresh(&self) {
        let shared = Arc::clone(&self.shared);
        mtld3d_unix::run_on_main_thread_async(move || {
            let mtm = MainThreadMarker::new().expect("the cursor refresh runs on the main thread");
            appkit::refresh(&shared, mtm);
        });
    }
}

impl SystemCursorOps for SystemCursor {
    /// The host's cursor visibility is its own: nothing to publish.
    fn native_cursor(&mut self) -> NativeCursor {
        NativeCursor::Unread
    }

    /// The hidden cursor; software mode is off without an overlay.
    fn blank(&mut self) -> Option<CursorImage> {
        Some(CursorImage(None))
    }

    /// Pick the bitmap for the game's cursor at `scale`, and its log outcome.
    ///
    /// `unchanged` keeps the current bitmap; otherwise the one cached under
    /// `hash` is reused or a new one built from a copy of the locked rows.
    ///
    /// # Safety
    ///
    /// `src` points at `layout.height` rows `pitch` bytes apart, each holding
    /// `layout.width` 4-byte pixels, readable for the duration of the call.
    unsafe fn select(
        &mut self,
        hash: u64,
        unchanged: bool,
        layout: &BitmapLayout,
        src: *const u8,
        pitch: usize,
        scale: u32,
    ) -> Option<(CursorImage, &'static str)> {
        if unchanged && let Some(current) = &self.current {
            return Some((CursorImage(Some(Arc::clone(current))), "unchanged"));
        }
        if let Some(bitmap) = self.cache.get(&hash) {
            return Some((CursorImage(Some(Arc::clone(bitmap))), "cache-hit"));
        }
        // SAFETY: the caller's contract on `src`, `pitch` and `layout` is the
        // one `tight_copy` states.
        let pixels = unsafe { tight_copy(layout.width, layout.height, pitch, src) };
        let (bitmap, outcome) = self.bitmap(hash, layout, &pixels, scale)?;
        Some((CursorImage(Some(bitmap)), outcome))
    }

    /// Rebuild the current cursor from its tight `pixels` at `scale`, shown while `visible`.
    fn rebuild(
        &mut self,
        hash: u64,
        layout: &BitmapLayout,
        pixels: &[u8],
        scale: u32,
        visible: bool,
    ) -> bool {
        let Some((bitmap, _)) = self.bitmap(hash, layout, pixels, scale) else {
            return false;
        };
        self.current = Some(Arc::clone(&bitmap));
        if visible {
            self.want(CursorBitmap::wanted(bitmap));
        }
        true
    }

    /// Make `image` the current one, without showing it.
    fn set_image(&mut self, image: &CursorImage) {
        self.current = image.0.as_ref().map(Arc::clone);
    }

    /// The current image when `shown`, the hidden cursor otherwise.
    fn image(&self, shown: bool) -> CursorImage {
        CursorImage(if shown {
            self.current.as_ref().map(Arc::clone)
        } else {
            None
        })
    }

    /// Ask the view for `image`, returning the microseconds the request took.
    ///
    /// The main thread shows it at its next turn; nothing here waits for it.
    fn apply(&mut self, image: &CursorImage) -> u64 {
        let started = Instant::now();
        self.want(image.0.as_ref().map_or(Wanted::Blank, |bitmap| {
            CursorBitmap::wanted(Arc::clone(bitmap))
        }));
        elapsed_us(started)
    }

    /// Nothing to kick: the cursor is not resolved through a handle.
    fn kick() {}

    /// No cursor to re-assert: the tracking area follows the view's size.
    fn note_resize(&mut self, _reassert: bool) {}

    /// The number of bitmaps the cache holds.
    fn cache_len(&self) -> usize {
        self.cache.len()
    }

    /// No hitch probe.
    fn note_transition(&mut self, _shown: bool) {}

    /// No hitch probe.
    fn note_present(&mut self) {}

    /// Have the view size its cursor again when the window's backing scale changed.
    ///
    /// The cursor is sized in points for the backing scale, which a fixed
    /// `cursor.scale` does not follow, so the change reaches the view through
    /// a refresh of the unchanged request.
    fn note_backing_scale(&mut self, backing_scale: u32) {
        if core::mem::replace(&mut self.backing_scale, backing_scale) != backing_scale
            && self.shared.nudge()
        {
            self.queue_refresh();
        }
    }

    /// Have the main thread follow the metal `view` the attach made, showing what was asked.
    ///
    /// A device with no metal view keeps the host's cursor. No window
    /// procedure is installed: the back buffer follows the view's size at
    /// present.
    fn attach(&self, _dev_ptr: *mut DeviceInner, _scale: u32, view: MetalHandle<NSViewKind>) {
        if view.is_null() {
            mtld3d_shared::log_once_info!(
                target: LOG_TARGET,
                "view {:p}: no metal view, so the device's cursor is not shown",
                self.view,
            );
            return;
        }
        let shared = &self.shared;
        mtld3d_unix::run_on_main_thread(|| {
            let mtm = MainThreadMarker::new().expect("the cursor attaches on the main thread");
            appkit::attach(shared, view, mtm);
        });
        debug!(target: LOG_TARGET, "view {:p}: the device's cursor follows metal view {view:?}", self.view);
    }

    /// Take the cursor off the view; the arrow replaces it when it is current.
    fn detach(&self, _dev_ptr: *mut DeviceInner) {
        if self.shared.attached() {
            let shared = &self.shared;
            mtld3d_unix::run_on_main_thread(|| {
                let mtm = MainThreadMarker::new().expect("the cursor detaches on the main thread");
                appkit::detach(shared, mtm);
            });
        }
        debug!(target: LOG_TARGET, "view {:p}: the device leaves it", self.view);
    }

    /// Nothing to yield: a view belongs to one device.
    fn yield_window(&self, _dev_ptr: *mut DeviceInner) {}

    /// Forget every bitmap; the main-thread side went with the detach.
    fn destroy_images(&mut self, _keep_hidden: bool) {
        self.current = None;
        self.cache.clear();
    }

    /// The pointer is the host's; the position is not applied.
    fn set_position(&mut self, _pointer: Option<(i32, i32)>, x: i32, y: i32) {
        mtld3d_shared::log_once_info!(
            target: LOG_TARGET,
            "SetCursorPosition ({x}, {y}) on view {:p}: the native build leaves the host's \
             pointer alone",
            self.view,
        );
    }
}
