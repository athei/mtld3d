//! The `AppKit` state the native-only tests read and change: views, tracking areas and cursors.
//!
//! Every call here runs its `AppKit` work on the main thread through
//! [`run_on_main`], hands back plain data, and asserts on the calling
//! thread, since a panic on the main thread would name no test. A view a
//! test made crosses the interface as its address, as a test window does,
//! and is looked up in the window module's registry of live views first. An
//! object a query hands back for later is held ([`Held`], [`HeldView`]),
//! which keeps it alive until the test drops it, so its address cannot be
//! reused meanwhile. The layer's cursor class is bound by name: the library
//! registers it the first time it builds a cursor, and a cursor is only
//! named as one after an area's owner was found to be of that class.

use core::ffi::CStr;

use objc2::{
    AnyThread, MainThreadMarker, MainThreadOnly, Message, define_class, extern_class,
    extern_methods,
    rc::{Retained, autoreleasepool},
    runtime::{AnyObject, NSObject},
};
use objc2_app_kit::{
    NSBitmapImageRep, NSCursor, NSEvent, NSTrackingArea, NSTrackingAreaOptions, NSView,
};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};

use super::{
    main_thread::run_on_main,
    window::{backing_pixels, forget_view_tree, register_view, view_at},
};

/// The size in points the growing kinds of [`SubviewKind`] set.
pub const GROWN_POINTS: (f64, f64) = (350.0, 260.0);

/// `NSTrackingCursorUpdate`, a bit of [`CursorArea::options`].
pub const TRACKING_CURSOR_UPDATE: usize = NSTrackingAreaOptions::CursorUpdate.0;

/// `NSTrackingInVisibleRect`, a bit of [`CursorArea::options`].
pub const TRACKING_IN_VISIBLE_RECT: usize = NSTrackingAreaOptions::InVisibleRect.0;

/// `NSTrackingActiveInActiveApp`, a bit of [`CursorArea::options`].
pub const TRACKING_ACTIVE_IN_ACTIVE_APP: usize = NSTrackingAreaOptions::ActiveInActiveApp.0;

/// The name the layer registers its cursor class under.
const VIEW_CURSOR_CLASS: &CStr = c"Mtld3dViewCursor";

/// What a test view does besides being a view, for [`add_subview`].
pub enum SubviewKind {
    /// A plain view the size of its superview.
    Plain,
    /// A plain view of no size.
    Empty,
    /// A view the size of its superview that grows the superview when its pixel size is read.
    ///
    /// The superview takes [`GROWN_POINTS`], as a resize that lands while
    /// the layer reads the new view's size.
    GrowsSuperviewWhenRead,
    /// A view the size of its superview that grows itself when a subview is added to it.
    ///
    /// It takes [`GROWN_POINTS`] as the layer adds its metal view, after the
    /// layer read its size.
    GrowsWhenAttached,
}

/// An Objective-C object a query handed back, held until dropped.
///
/// The reference is given back on the main thread, where `AppKit` objects
/// are released.
pub struct Held {
    address: usize,
}

impl Held {
    /// Hold `object`: the reference it carries becomes this value's.
    fn new<T: Message>(object: Retained<T>) -> Self {
        Self {
            address: Retained::into_raw(object).expose_provenance(),
        }
    }

    /// The object's address, which stays its own while this value lives.
    #[must_use]
    pub const fn address(&self) -> usize {
        self.address
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let address = self.address;
        run_on_main(move || {
            let object = core::ptr::with_exposed_provenance_mut::<AnyObject>(address);
            // SAFETY: `object` carries the reference `Held::new` took over,
            // which this drop gives back once.
            drop(unsafe { Retained::from_raw(object) });
        });
    }
}

/// A view a query handed back, held until dropped: one the layer made, or a test's.
pub struct HeldView {
    held: Held,
}

impl HeldView {
    /// Hold `view`.
    fn new(view: Retained<NSView>) -> Self {
        Self {
            held: Held::new(view),
        }
    }

    /// The view's address, which stays its own while this value lives.
    #[must_use]
    pub const fn address(&self) -> usize {
        self.held.address()
    }

    /// How many tracking areas the layer's cursor owns on this view itself.
    #[must_use]
    pub fn layer_area_count(&self) -> usize {
        let address = self.address();
        run_on_main(move || {
            let view = core::ptr::with_exposed_provenance_mut::<NSView>(address);
            // SAFETY: `view` is the `NSView` this value holds a reference on,
            // alive until the value drops, which it cannot during this call.
            unsafe { Retained::retain(view) }.map_or(0, |view| owned_areas(&view).len())
        })
    }
}

/// A tracking area the layer's cursor owns, and the view it is on.
pub struct CursorArea {
    view: HeldView,
    area: Held,
    options: usize,
}

impl CursorArea {
    /// The view the area is on, kept alive by this value.
    #[must_use]
    pub const fn view(&self) -> &HeldView {
        &self.view
    }

    /// The address of the area, kept alive by this value.
    #[must_use]
    pub const fn area(&self) -> usize {
        self.area.address()
    }

    /// The area's `NSTrackingAreaOptions` bits.
    #[must_use]
    pub const fn options(&self) -> usize {
        self.options
    }
}

/// The one cursor claiming a view, and what it shows.
pub struct ClaimedCursor {
    area: Held,
    cursor: Held,
    size: (f64, f64),
    hot_spot: (f64, f64),
    pixels_wide: Option<isize>,
    centre_pixel: Option<[u8; 4]>,
}

impl ClaimedCursor {
    /// The address of the claiming area, kept alive by this value.
    #[must_use]
    pub const fn area(&self) -> usize {
        self.area.address()
    }

    /// The address of the cursor owning the area, kept alive by this value.
    #[must_use]
    pub const fn cursor(&self) -> usize {
        self.cursor.address()
    }

    /// The size of the cursor's image in points.
    #[must_use]
    pub const fn size(&self) -> (f64, f64) {
        self.size
    }

    /// The cursor's hotspot in points.
    #[must_use]
    pub const fn hot_spot(&self) -> (f64, f64) {
        self.hot_spot
    }

    /// The pixel width of the image's first representation, `None` without one.
    #[must_use]
    pub const fn pixels_wide(&self) -> Option<isize> {
        self.pixels_wide
    }

    /// The centre pixel of the image as its four 8-bit samples in memory order.
    ///
    /// The centre, because a scaled bitmap filters its edges against the
    /// transparent outside. `None` unless the image's one representation is a
    /// meshed bitmap of four 8-bit samples per pixel.
    #[must_use]
    pub const fn centre_pixel(&self) -> Option<[u8; 4]> {
        self.centre_pixel
    }
}

/// The address of the window the test view at `view` sits in.
///
/// # Panics
///
/// Panics when `view` names no live test view, or the view sits in no window.
#[must_use]
pub fn window_of(view: usize) -> usize {
    on_view(view, |view, _| {
        view.window()
            .map(|window| Retained::as_ptr(&window).expose_provenance())
    })
    .unwrap_or_else(|| panic!("the view {view:#x} sits in no window"))
}

/// The size of the test view at `view` in backing pixels.
///
/// # Panics
///
/// Panics when `view` names no live test view.
#[must_use]
pub fn view_pixels(view: usize) -> (u32, u32) {
    on_view(view, |view, _| backing_pixels(view))
}

/// The size of the test view at `view`'s frame in points.
///
/// # Panics
///
/// Panics when `view` names no live test view.
#[must_use]
pub fn frame_points(view: usize) -> (f64, f64) {
    on_view(view, |view, _| {
        let size = view.frame().size;
        (size.width, size.height)
    })
}

/// The backing scale of the window the test view at `view` sits in, 1 outside any window.
///
/// # Panics
///
/// Panics when `view` names no live test view.
#[must_use]
pub fn backing_scale(view: usize) -> f64 {
    on_view(view, |view, _| {
        view.window()
            .map_or(1.0, |window| window.backingScaleFactor())
    })
}

/// Add a test view of `kind` to the test view at `parent`; the new view's address.
///
/// The superview holds the new view until [`remove_subview`] takes it out
/// or the window closes.
///
/// # Panics
///
/// Panics when `parent` names no live test view.
#[must_use]
pub fn add_subview(parent: usize, kind: SubviewKind) -> usize {
    on_view(parent, move |parent_view, mtm| {
        let bounds = parent_view.bounds();
        let view: Retained<NSView> = match kind {
            SubviewKind::Plain => NSView::initWithFrame(NSView::alloc(mtm), bounds),
            SubviewKind::Empty => NSView::new(mtm),
            SubviewKind::GrowsSuperviewWhenRead => {
                let view = SizeReadView::new(mtm);
                view.setFrameSize(bounds.size);
                Retained::into_super(view)
            }
            SubviewKind::GrowsWhenAttached => {
                let view = AttachResizedView::new(mtm);
                view.setFrameSize(bounds.size);
                Retained::into_super(view)
            }
        };
        parent_view.addSubview(&view);
        register_view(&view, parent, mtm)
    })
}

/// Take the test view at `view` out of its superview, which releases it.
///
/// # Panics
///
/// Panics when `view` names no live test view.
pub fn remove_subview(view: usize) {
    on_view(view, |view, mtm| {
        forget_view_tree(core::ptr::from_ref(view).expose_provenance(), mtm);
        view.removeFromSuperview();
    });
}

/// The subviews of the test view at `view`, each held.
///
/// # Panics
///
/// Panics when `view` names no live test view.
#[must_use]
pub fn subviews(view: usize) -> Vec<HeldView> {
    on_view(view, |view, _| {
        view.subviews()
            .to_vec()
            .into_iter()
            .map(HeldView::new)
            .collect()
    })
}

/// The tracking areas the layer's cursor owns on the test view at `view` and on its subviews.
///
/// # Panics
///
/// Panics when `view` names no live test view.
#[must_use]
pub fn cursor_areas(view: usize) -> Vec<CursorArea> {
    on_view(view, |view, _| {
        areas_under(view)
            .into_iter()
            .map(|(on, area)| {
                let options = area.options().0;
                CursorArea {
                    view: HeldView::new(on),
                    area: Held::new(area),
                    options,
                }
            })
            .collect()
    })
}

/// How many tracking areas the layer's cursor owns on the test view at `view` itself.
///
/// # Panics
///
/// Panics when `view` names no live test view.
#[must_use]
pub fn layer_area_count(view: usize) -> usize {
    on_view(view, |view, _| owned_areas(view).len())
}

/// The cursor claiming the test view at `view`, held, and what it shows.
///
/// `None` unless exactly one area of the layer's cursor is on the view or
/// its subviews.
///
/// # Panics
///
/// Panics when `view` names no live test view.
#[must_use]
pub fn claimed_cursor(view: usize) -> Option<ClaimedCursor> {
    on_view(view, |view, _| {
        let (area, cursor) = claimed(view)?;
        let size = cursor.image().size();
        let hot_spot = cursor.hotSpot();
        Some(ClaimedCursor {
            size: (size.width, size.height),
            hot_spot: (hot_spot.x, hot_spot.y),
            pixels_wide: pixels_wide(&cursor),
            centre_pixel: centre_pixel(&cursor),
            area: Held::new(area),
            cursor: Held::new(cursor),
        })
    })
}

/// Send `cursorUpdate:` to the cursor claiming the test view at `view`, as `AppKit` does on entry.
///
/// Returns the address of the cursor it went to, or `None` when no one
/// cursor claims the view.
///
/// # Panics
///
/// Panics when `view` names no live test view.
#[must_use]
pub fn send_cursor_update(view: usize) -> Option<usize> {
    on_view(view, |view, _| {
        let (_, cursor) = claimed(view)?;
        cursor.cursor_update(None);
        Some(Retained::as_ptr(&cursor).expose_provenance())
    })
}

/// Make `AppKit`'s crosshair cursor the current one; its address.
///
/// A cursor nothing of the layer's builds, so a test can tell whether the
/// layer set one of its own after it.
#[must_use]
pub fn set_sentinel_cursor() -> usize {
    run_on_main(|| {
        let cursor = NSCursor::crosshairCursor();
        cursor.set();
        Retained::as_ptr(&cursor).expose_provenance()
    })
}

/// The address of `AppKit`'s current cursor.
#[must_use]
pub fn current_cursor() -> usize {
    run_on_main(|| Retained::as_ptr(&NSCursor::currentCursor()).expose_provenance())
}

/// The address of `AppKit`'s arrow cursor.
#[must_use]
pub fn arrow_cursor() -> usize {
    run_on_main(|| Retained::as_ptr(&NSCursor::arrowCursor()).expose_provenance())
}

/// What a tracking area reads as its owner, before and after the owner's last reference goes.
///
/// The area is never added to a view. The first value says whether the
/// owner read back as the object passed in; the second is the address read
/// after the owner was released, `None` when the area holds it weakly.
#[must_use]
pub fn tracking_area_owner_reads() -> (bool, Option<usize>) {
    run_on_main(|| {
        let (area, before) = autoreleasepool(|_| {
            let owner = NSObject::new();
            let owner_ref: &AnyObject = &owner;
            let rect = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(0.0, 0.0));
            // SAFETY: the area is never added to a view, so it sends its owner
            // nothing; there is no user info.
            let area = unsafe {
                NSTrackingArea::initWithRect_options_owner_userInfo(
                    NSTrackingArea::alloc(),
                    rect,
                    NSTrackingAreaOptions::CursorUpdate | NSTrackingAreaOptions::ActiveInActiveApp,
                    Some(owner_ref),
                    None,
                )
            };
            let before = area
                .owner()
                .is_some_and(|read| core::ptr::eq(Retained::as_ptr(&read), owner_ref));
            drop(owner);
            (area, before)
        });
        let after = area
            .owner()
            .map(|owner| Retained::as_ptr(&owner).expose_provenance());
        (before, after)
    })
}

define_class!(
    /// A view that sets its superview to [`GROWN_POINTS`] when its size in pixels is read.
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "Mtld3dTestsSizeReadView"]
    struct SizeReadView;

    impl SizeReadView {
        #[unsafe(method(convertRectToBacking:))]
        fn convert_rect_to_backing(&self, rect: CGRect) -> CGRect {
            // SAFETY: this runs on the main thread, where the view hierarchy is
            // changed and nowhere else.
            if let Some(superview) = unsafe { self.superview() } {
                superview.setFrameSize(grown_size());
            }
            let scale = self
                .window()
                .map_or(1.0, |window| window.backingScaleFactor());
            CGRect {
                origin: CGPoint {
                    x: rect.origin.x * scale,
                    y: rect.origin.y * scale,
                },
                size: CGSize {
                    width: rect.size.width * scale,
                    height: rect.size.height * scale,
                },
            }
        }
    }
);

impl SizeReadView {
    extern_methods!(
        #[unsafe(method(new))]
        #[unsafe(method_family = new)]
        fn new(mtm: MainThreadMarker) -> Retained<Self>;
    );
}

define_class!(
    /// A view that sets itself to [`GROWN_POINTS`] when a subview is added to it.
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "Mtld3dTestsAttachResizedView"]
    struct AttachResizedView;

    impl AttachResizedView {
        #[unsafe(method(didAddSubview:))]
        fn did_add_subview(&self, _subview: &NSView) {
            self.setFrameSize(grown_size());
        }
    }
);

impl AttachResizedView {
    extern_methods!(
        #[unsafe(method(new))]
        #[unsafe(method_family = new)]
        fn new(mtm: MainThreadMarker) -> Retained<Self>;
    );
}

extern_class!(
    /// The layer's cursor, which owns the tracking area it claims a view with.
    #[unsafe(super(NSCursor, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "Mtld3dViewCursor"]
    struct ViewCursor;
);

impl ViewCursor {
    extern_methods!(
        /// What `AppKit` sends the owner when the pointer enters the area.
        #[unsafe(method(cursorUpdate:))]
        fn cursor_update(&self, event: Option<&NSEvent>);
    );
}

/// Run `work` on the main thread with the test view at `view`; its result.
///
/// `work` must not panic (see [`run_on_main`]); a view that is not live is
/// reported here, on the calling thread.
///
/// # Panics
///
/// Panics when `view` names no live test view.
fn on_view<R: Send>(view: usize, work: impl FnOnce(&NSView, MainThreadMarker) -> R + Send) -> R {
    run_on_main(move || {
        let mtm = MainThreadMarker::new().expect("a test view is read on the main thread");
        view_at(view, mtm).map(|found| work(&found, mtm))
    })
    .unwrap_or_else(|| panic!("{view:#x} is no live test view"))
}

/// [`GROWN_POINTS`] as a size.
const fn grown_size() -> CGSize {
    CGSize {
        width: GROWN_POINTS.0,
        height: GROWN_POINTS.1,
    }
}

/// The tracking areas on `view` itself whose owner is the layer's cursor.
fn owned_areas(view: &NSView) -> Vec<Retained<NSTrackingArea>> {
    view.trackingAreas()
        .to_vec()
        .into_iter()
        .filter(|area| {
            area.owner()
                .is_some_and(|owner| owner.class().name() == VIEW_CURSOR_CLASS)
        })
        .collect()
}

/// The layer's tracking areas on `view` and its subviews, each with the view it is on.
fn areas_under(view: &NSView) -> Vec<(Retained<NSView>, Retained<NSTrackingArea>)> {
    core::iter::once(view.retain())
        .chain(view.subviews().to_vec())
        .flat_map(|on| {
            owned_areas(&on)
                .into_iter()
                .map(move |area| (on.clone(), area))
        })
        .collect()
}

/// The one layer's area on `view` or its subviews and the cursor owning it; `None` unless one.
fn claimed(view: &NSView) -> Option<(Retained<NSTrackingArea>, Retained<ViewCursor>)> {
    let mut areas = areas_under(view);
    if areas.len() != 1 {
        return None;
    }
    let (_, area) = areas.pop()?;
    let owner: Retained<AnyObject> = area.owner()?;
    let cursor = owner.downcast::<ViewCursor>().ok()?;
    Some((area, cursor))
}

/// The pixel width of a cursor image's first representation.
fn pixels_wide(cursor: &NSCursor) -> Option<isize> {
    cursor
        .image()
        .representations()
        .to_vec()
        .first()
        .map(|rep| rep.pixelsWide())
}

/// The centre pixel of a cursor's bitmap, as [`ClaimedCursor::centre_pixel`] describes.
fn centre_pixel(cursor: &NSCursor) -> Option<[u8; 4]> {
    let reps = cursor.image().representations().to_vec();
    let [rep] = reps.as_slice() else {
        return None;
    };
    let bitmap = rep.clone().downcast::<NSBitmapImageRep>().ok()?;
    if bitmap.bitsPerSample() != 8
        || bitmap.samplesPerPixel() != 4
        || bitmap.bitsPerPixel() != 32
        || bitmap.isPlanar()
    {
        return None;
    }
    let data = bitmap.bitmapData();
    if data.is_null() {
        return None;
    }
    let row = usize::try_from(bitmap.bytesPerRow()).ok()?;
    let wide = usize::try_from(bitmap.pixelsWide()).ok()?;
    let high = usize::try_from(bitmap.pixelsHigh()).ok()?;
    if wide == 0 || high == 0 || row < wide.checked_mul(4)? {
        return None;
    }
    let offset = (high / 2)
        .checked_mul(row)?
        .checked_add((wide / 2).checked_mul(4)?)?;
    // SAFETY: a meshed 32-bit bitmap holds `high` rows of `row` bytes behind
    // `data`, each at least `4 * wide` long as checked above, and the centre
    // pixel's four bytes start `offset` bytes in, inside row `high / 2` of
    // them.
    let at = unsafe { data.add(offset) };
    let mut pixel = [0; 4];
    // SAFETY: `at` names the pixel's four bytes, which `bitmap` keeps alive.
    unsafe { core::ptr::copy_nonoverlapping(at, pixel.as_mut_ptr(), 4) };
    Some(pixel)
}
