//! The main-thread half of the native cursor: an `NSCursor` claiming the metal subview.
//!
//! The cursor claims the view through an `NSTrackingArea` with
//! `CursorUpdate`, whose owner is the cursor itself: `AppKit` sends the owner
//! `cursorUpdate:` when the pointer enters the view or the view's cursor
//! rects are invalidated under it, and the owner answers with `set`. What
//! shows outside the view, and after the pointer leaves it, stays `AppKit`'s
//! and the host's. Showing another cursor replaces the area; hiding is the
//! same with a 1x1 transparent cursor. Everything here runs on the main
//! thread, which the marker each entry takes proves.

use std::sync::Arc;

use log::debug;
use mtld3d_core::cursor::{BitmapLayout, cursor_points};
use mtld3d_shared::{
    MetalHandle, bounded_cache::BoundedCache, mtl::CURSOR_SPRITE_CACHE_ENTRIES,
    mtl_handle::NSViewKind,
};
use objc2::{
    AllocAnyThread, MainThreadMarker, MainThreadOnly, define_class, extern_methods,
    rc::{Allocated, Retained, Weak},
    runtime::AnyObject,
};
use objc2_app_kit::{
    NSBitmapImageRep, NSColorSpace, NSCursor, NSDeviceRGBColorSpace, NSEvent, NSImage,
    NSTrackingArea, NSTrackingAreaOptions, NSView,
};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};

use super::wanted::{CursorBitmap, Parked, ViewCursor, Wanted};
use crate::device::cursor::LOG_TARGET;

/// The tracking area's options.
///
/// `InVisibleRect` keeps the area the view's visible rect through every
/// resize, so nothing re-frames it. `ActiveInActiveApp` delivers while
/// another window of the host is key, where `ActiveInKeyWindow` would not;
/// `ActiveAlways` delivers no cursor updates.
const AREA_OPTIONS: NSTrackingAreaOptions = NSTrackingAreaOptions::CursorUpdate
    .union(NSTrackingAreaOptions::InVisibleRect)
    .union(NSTrackingAreaOptions::ActiveInActiveApp);

/// Make the main-thread side for the metal view `view_handle` names, and show what is wanted.
///
/// A view no live attachment record names gets no cursor, which is logged.
/// A side left from an earlier attach is taken down first.
pub fn attach(
    shared: &Arc<ViewCursor>,
    view_handle: MetalHandle<NSViewKind>,
    mtm: MainThreadMarker,
) {
    let Some(view) = mtld3d_unix::retain_attached_view(view_handle, mtm) else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "cursor: metal view {:#x} has no attachment record; the host's cursor stays",
            view_handle.raw(),
        );
        return;
    };
    if let Some(previous) = shared.replace_main(Some(MainSide::new(&view)), mtm) {
        retire(previous, mtm);
    }
    refresh(shared, mtm);
}

/// Take the main-thread side down: the area leaves the view.
///
/// A device that never attached has no side, and nothing to take down.
pub fn detach(shared: &ViewCursor, mtm: MainThreadMarker) {
    if let Some(side) = shared.replace_main(None, mtm) {
        retire(side, mtm);
    }
}

/// Show on the view what the device wants now.
///
/// A refresh queued before a detach finds no side, and shows nothing: the
/// next attach shows what is wanted then.
pub fn refresh(shared: &ViewCursor, mtm: MainThreadMarker) {
    let wanted = shared.take();
    shared.with_main(mtm, |side| side.show(&wanted, mtm));
}

/// Take `side`'s area off the view, and drop its cursors in a later main-queue block.
///
/// `AppKit` does not retain an area's owner, so a `cursorUpdate:` already
/// pending for the removed area must still find its cursor alive.
fn retire(side: MainSide, mtm: MainThreadMarker) {
    let cursors = Parked::new(side.leave(mtm), mtm);
    mtld3d_unix::run_on_main_thread_async(move || {
        let mtm = MainThreadMarker::new().expect("the retired cursors drop on the main thread");
        drop(cursors.take(mtm));
    });
}

define_class!(
    /// A cursor that owns the tracking area it claims a view with, and shows itself on entry.
    ///
    /// Carries no state of its own, so the inherited initializers serve it.
    #[unsafe(super(NSCursor))]
    #[thread_kind = MainThreadOnly]
    #[name = "Mtld3dViewCursor"]
    struct ViewCursorOwner;

    impl ViewCursorOwner {
        #[unsafe(method(cursorUpdate:))]
        fn cursor_update(&self, _event: Option<&NSEvent>) {
            self.set();
        }
    }
);

impl ViewCursorOwner {
    extern_methods!(
        #[unsafe(method(initWithImage:hotSpot:))]
        #[unsafe(method_family = init)]
        fn init_with_image(
            this: Allocated<Self>,
            image: &NSImage,
            hot_spot: CGPoint,
        ) -> Retained<Self>;
    );
}

/// What the main thread keeps for one device's view: the area, the cursors it built.
pub struct MainSide {
    /// The metal subview, weakly: a retarget's detach runs after the attach's retire released it.
    view: Weak<NSView>,
    /// The area on the view and the cursor owning it, which the area does not retain.
    claim: Option<(Retained<NSTrackingArea>, Retained<ViewCursorOwner>)>,
    /// The owner of the area taken off last, kept until the next one is.
    ///
    /// A `cursorUpdate:` already pending for that area reaches it after the
    /// refresh that took the area off, and the cache may have let go of it.
    released: Option<Retained<ViewCursorOwner>>,
    /// The cursors built from the device's bitmaps, by content hash.
    images: BoundedCache<u64, Retained<ViewCursorOwner>>,
    /// The 1x1 transparent cursor a hidden cursor shows.
    blank: Option<Retained<ViewCursorOwner>>,
    /// The window's backing scale the cached cursors were sized at.
    backing_scale: f64,
}

impl MainSide {
    fn new(view: &NSView) -> Self {
        Self {
            view: Weak::new(view),
            claim: None,
            released: None,
            images: BoundedCache::new(CURSOR_SPRITE_CACHE_ENTRIES),
            blank: None,
            backing_scale: window_backing_scale(view),
        }
    }

    /// Claim the view with the cursor `wanted` names; an unchanged one keeps its area.
    ///
    /// A changed backing scale sizes every cursor again, the claimed one included.
    fn show(&mut self, wanted: &Wanted, mtm: MainThreadMarker) {
        let Some(view) = self.view.load() else {
            debug!(target: LOG_TARGET, "cursor: the metal view is gone; nothing to claim");
            return;
        };
        let backing_scale = window_backing_scale(&view);
        if backing_scale.to_bits() != self.backing_scale.to_bits() {
            debug!(
                target: LOG_TARGET,
                "cursor: backing scale {} -> {backing_scale}; cursors are sized again",
                self.backing_scale,
            );
            self.backing_scale = backing_scale;
            self.images.clear();
            self.release_claim(&view);
        }
        let cursor = match wanted {
            // The game has set no cursor and shown none: the host's stays.
            Wanted::Unset => return,
            Wanted::Blank => self.blank(mtm),
            Wanted::Image { bitmap, .. } => self.image(bitmap, mtm),
        };
        let Some(cursor) = cursor else {
            return;
        };
        if self.claim.as_ref().is_some_and(|(_, owner)| {
            core::ptr::eq(Retained::as_ptr(owner), Retained::as_ptr(&cursor))
        }) {
            return;
        }
        self.release_claim(&view);
        let rect = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(0.0, 0.0));
        let owner: &AnyObject = &cursor;
        // SAFETY: the owner is a cursor that answers `cursorUpdate:`, the one
        // message a `CursorUpdate` area sends, and `claim` keeps it alive for
        // as long as the area is on the view, which does not retain it; there
        // is no user info.
        let area = unsafe {
            NSTrackingArea::initWithRect_options_owner_userInfo(
                NSTrackingArea::alloc(),
                rect,
                AREA_OPTIONS,
                Some(owner),
                None,
            )
        };
        view.addTrackingArea(&area);
        // A pointer already resting inside sends no enter event, so `AppKit`
        // is asked to resolve the cursor again.
        if let Some(window) = view.window() {
            window.invalidateCursorRectsForView(&view);
        }
        debug!(
            target: LOG_TARGET,
            "cursor: view {:p} claimed by cursor {:p}",
            Retained::as_ptr(&view),
            Retained::as_ptr(&cursor),
        );
        self.claim = Some((area, cursor));
    }

    /// Take the area off the view, keeping its owner until the next area comes off.
    fn release_claim(&mut self, view: &NSView) {
        if let Some((area, owner)) = self.claim.take() {
            view.removeTrackingArea(&area);
            self.released = Some(owner);
        }
    }

    /// Take the area off the view, put the arrow up when the current cursor is one of ours.
    ///
    /// Returns every cursor the side held, for the caller to drop once a
    /// `cursorUpdate:` pending for the area can no longer reach them.
    fn leave(mut self, _mtm: MainThreadMarker) -> Vec<Retained<ViewCursorOwner>> {
        if let Some(view) = self.view.load() {
            self.release_claim(&view);
            if let Some(window) = view.window() {
                window.invalidateCursorRectsForView(&view);
            }
        }
        let cursors: Vec<_> = self
            .images
            .drain()
            .map(|(_, cursor)| cursor)
            .chain(self.blank.take())
            .chain(self.released.take())
            .chain(self.claim.take().map(|(_, cursor)| cursor))
            .collect();
        let current = NSCursor::currentCursor();
        let current = Retained::as_ptr(&current).cast::<ViewCursorOwner>();
        let ours = cursors
            .iter()
            .any(|cursor| core::ptr::eq(Retained::as_ptr(cursor), current));
        if ours {
            NSCursor::arrowCursor().set();
        }
        debug!(target: LOG_TARGET, "cursor: left the view (ours was current: {ours})");
        cursors
    }

    /// The blank cursor, built on first use.
    fn blank(&mut self, mtm: MainThreadMarker) -> Option<Retained<ViewCursorOwner>> {
        if self.blank.is_none() {
            let pixel = BitmapLayout {
                width: 1,
                height: 1,
                x_hotspot: 0,
                y_hotspot: 0,
            };
            self.blank = build_cursor(&pixel, &[0; 4], 1.0, mtm);
        }
        self.blank.clone()
    }

    /// The cursor of `bitmap` at the current backing scale, built on first use.
    fn image(
        &mut self,
        bitmap: &CursorBitmap,
        mtm: MainThreadMarker,
    ) -> Option<Retained<ViewCursorOwner>> {
        if let Some(cursor) = self.images.get(&bitmap.hash()) {
            return Some(cursor.clone());
        }
        let cursor = build_cursor(bitmap.pixels(), bitmap.rgba(), self.backing_scale, mtm)?;
        self.images.insert(bitmap.hash(), cursor.clone());
        Some(cursor)
    }
}

/// The backing scale of the window `view` is in, or 1 outside any window.
fn window_backing_scale(view: &NSView) -> f64 {
    view.window()
        .map_or(1.0, |window| window.backingScaleFactor())
}

/// A cursor of the premultiplied RGBA `rgba`, `pixels` in size, in points for `backing_scale`.
///
/// The bitmap is tagged sRGB, as Wine tags the cursors it builds. `None`
/// when `AppKit` refuses the bitmap, which is logged once.
fn build_cursor(
    pixels: &BitmapLayout,
    rgba: &[u8],
    backing_scale: f64,
    mtm: MainThreadMarker,
) -> Option<Retained<ViewCursorOwner>> {
    let width = isize::try_from(pixels.width).ok()?;
    let height = isize::try_from(pixels.height).ok()?;
    let row = width.checked_mul(4)?;
    if usize::try_from(row.checked_mul(height)?).ok()? != rgba.len() {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "cursor: {}x{} bitmap with {} bytes of pixels → not shown",
            pixels.width,
            pixels.height,
            rgba.len(),
        );
        return None;
    }
    // SAFETY: an immutable `AppKit` constant, initialized before any code of ours runs.
    let device_rgb = unsafe { NSDeviceRGBColorSpace };
    // SAFETY: null planes ask `AppKit` to allocate the storage, `row` bytes
    // per row of four 8-bit samples.
    let rep = unsafe {
        NSBitmapImageRep::initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel(
            NSBitmapImageRep::alloc(),
            core::ptr::null_mut(),
            width,
            height,
            8,
            4,
            true,
            false,
            device_rgb,
            row,
            32,
        )
    };
    let data = rep
        .as_ref()
        .map_or(core::ptr::null_mut(), |rep| rep.bitmapData());
    let Some(rep) = rep.filter(|rep| !data.is_null() && rep.bytesPerRow() == row) else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "cursor: AppKit refused a {}x{} bitmap → not shown",
            pixels.width,
            pixels.height,
        );
        return None;
    };
    // SAFETY: `AppKit` allocated `height` rows of `row` bytes behind `data`,
    // which is `rgba.len()` as checked above, and nothing else holds it yet.
    unsafe { core::ptr::copy_nonoverlapping(rgba.as_ptr(), data, rgba.len()) };
    let Some(rep) = rep.bitmapImageRepByRetaggingWithColorSpace(&NSColorSpace::sRGBColorSpace())
    else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "cursor: the bitmap could not be tagged sRGB → not shown",
        );
        return None;
    };
    let points = cursor_points(pixels, backing_scale);
    let size = CGSize::new(points.width, points.height);
    rep.setSize(size);
    let image = NSImage::initWithSize(NSImage::alloc(), size);
    image.addRepresentation(&rep);
    let hot_spot = CGPoint::new(points.x_hotspot, points.y_hotspot);
    Some(ViewCursorOwner::init_with_image(
        ViewCursorOwner::alloc(mtm),
        &image,
        hot_spot,
    ))
}
