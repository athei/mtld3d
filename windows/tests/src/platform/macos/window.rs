//! Test windows: an `NSWindow` whose content view is the device window, sized in backing pixels.
//!
//! The native layer takes an `NSView*` as the device window and adds its
//! metal view inside it, and sizes its back buffers in backing pixels. A
//! window is made, read and closed on the main thread; across the interface
//! it is the content view's address. A window owns itself until it is
//! closed: it is released when closed, which gives back the reference its
//! creation made, so nothing here keeps a list of windows.

use objc2::{MainThreadMarker, MainThreadOnly, rc::Retained};
use objc2_app_kit::{NSBackingStoreType, NSView, NSWindow, NSWindowStyleMask};
use objc2_core_foundation::{CGFloat, CGPoint, CGRect, CGSize};

use super::main_thread::run_on_main;
use crate::platform::WindowStyle;

/// Create a test window whose client area is `width`×`height` backing pixels; its content view.
///
/// A borderless window, or a titled one with the standard controls for a
/// framed one, ordered front when `visible` and never shown otherwise. The
/// content view's size in points is the request over the backing scale; a
/// pixel count the scale does not divide (an odd one at 2x) gets the
/// nearest whole point, one pixel off the request.
///
/// # Panics
///
/// Panics when the content view's backing size is more than a point off the request.
#[must_use]
pub fn create_window(width: u32, height: u32, visible: bool, window_style: &WindowStyle) -> usize {
    let mask = match window_style {
        WindowStyle::Borderless => NSWindowStyleMask::Borderless,
        WindowStyle::Framed => {
            NSWindowStyleMask::Titled
                | NSWindowStyleMask::Closable
                | NSWindowStyleMask::Miniaturizable
                | NSWindowStyleMask::Resizable
        }
        WindowStyle::Os(style) => match style.0 {},
    };
    run_on_main(move || {
        let mtm = MainThreadMarker::new().expect("create_window runs on the main thread");
        let first = rect(CGSize {
            width: f64::from(width),
            height: f64::from(height),
        });
        // SAFETY: the designated initializer on a fresh allocation, with a
        // style mask and backing store type `AppKit` defines.
        let window = unsafe {
            NSWindow::initWithContentRect_styleMask_backing_defer(
                NSWindow::alloc(mtm),
                first,
                mask,
                NSBackingStoreType::Buffered,
                false,
            )
        };
        let points = in_points(&window, width, height);
        window.setContentSize(points);
        let view = NSView::initWithFrame(NSView::alloc(mtm), rect(points));
        window.setContentView(Some(&view));
        let scale = window.backingScaleFactor();
        let (got_width, got_height) = backing_pixels(&view);
        assert!(
            within_a_point(got_width, width, scale) && within_a_point(got_height, height, scale),
            "the content view of a {width}x{height} window at backing scale {scale} is \
             {got_width}x{got_height}"
        );
        if visible {
            window.orderFrontRegardless();
        }
        // SAFETY: the window is released when closed, and the reference that
        // release gives back is the one its creation made, handed to the
        // window itself below.
        unsafe { window.setReleasedWhenClosed(true) };
        let address = Retained::as_ptr(&view).expose_provenance();
        let _owned_by_itself = Retained::into_raw(window);
        address
    })
}

/// Close the window [`create_window`] made around the content view at `window`.
///
/// # Panics
///
/// Panics when the view sits in no window, which for a window this process
/// made means it is closed already.
pub fn destroy_window(window: usize) {
    run_on_main(move || {
        let view = content_view(window);
        let owner = view.window().expect("the view sits in its window");
        owner.close();
    });
}

/// The client area of the window around the content view at `window`, in backing pixels.
#[must_use]
pub fn client_size(window: usize) -> (u32, u32) {
    run_on_main(move || backing_pixels(&content_view(window)))
}

/// Resize the window around the content view at `window` so its client area is `width`×`height`.
///
/// The window keeps its origin; the content view follows the window.
///
/// # Panics
///
/// Panics when the view sits in no window.
pub fn resize_window(window: usize, width: u32, height: u32) {
    run_on_main(move || {
        let view = content_view(window);
        let owner = view.window().expect("the view sits in its window");
        owner.setContentSize(in_points(&owner, width, height));
    });
}

/// The content view at `window`, on the main thread.
fn content_view(window: usize) -> Retained<NSView> {
    let _mtm = MainThreadMarker::new().expect("a test window is read on the main thread");
    let view = core::ptr::with_exposed_provenance_mut::<NSView>(window);
    // SAFETY: `window` is the address `create_window` handed out of a content
    // view its window still holds: the caller destroys a window only once.
    unsafe { Retained::retain(view) }.expect("a test window is a live view")
}

/// `width`×`height` backing pixels as a size in points of `window`'s backing scale.
fn in_points(window: &NSWindow, width: u32, height: u32) -> CGSize {
    let scale: CGFloat = window.backingScaleFactor();
    CGSize {
        width: f64::from(width) / scale,
        height: f64::from(height) / scale,
    }
}

/// The size of `view`'s bounds in backing pixels.
fn backing_pixels(view: &NSView) -> (u32, u32) {
    let backing = view.convertRectToBacking(view.bounds());
    (
        whole_pixels(backing.size.width),
        whole_pixels(backing.size.height),
    )
}

/// Whether `got` backing pixels are `wanted` to within one point of `scale` pixels.
///
/// A window's content size is a whole number of points, so a pixel count
/// the backing scale does not divide (an odd one at 2x) comes out as the
/// nearest whole point's pixels.
fn within_a_point(got: u32, wanted: u32, scale: CGFloat) -> bool {
    f64::from(got.abs_diff(wanted)) < scale
}

/// A rectangle of `size` at the origin.
const fn rect(size: CGSize) -> CGRect {
    CGRect {
        origin: CGPoint { x: 0.0, y: 0.0 },
        size,
    }
}

/// A backing extent as whole pixels, read from its decimal form.
///
/// The standard library has no checked conversion from a float to an
/// integer; an extent `AppKit` computes from a whole number of pixels is one,
/// so its rounded decimal form parses.
fn whole_pixels(value: f64) -> u32 {
    let text = format!("{:.0}", value.round());
    text.parse()
        .unwrap_or_else(|_| panic!("a backing extent of {value} is no whole pixel count"))
}
