//! Test windows: an `NSWindow` whose content view is the device window, sized in backing pixels.
//!
//! The native layer takes an `NSView*` as the device window and adds its
//! metal view inside it, and sizes its back buffers in backing pixels. A
//! window is made, read and closed on the main thread; across the interface
//! it is the content view's address. A window owns itself until it is
//! closed: it is released when closed, which gives back the reference its
//! creation made. An address becomes a view again only while
//! [`LIVE_VIEWS`] holds it, so a handle to a closed window is answered as a
//! dead one rather than read as freed memory, unless a view made since got
//! the same address, which the registry cannot tell apart: the handle is
//! the address and nothing more, as an `HWND` is. A test harness can live
//! with that, since each `Harness` destroys its own window once, in `Drop`,
//! and a test that destroys a window by hand does so once too.
//!
//! Every main-thread closure here hands back what it found (a size, an
//! address, whether the view was live) and the calling thread asserts on
//! it, because a panic on the main thread would end the process without
//! naming the test ([`super::main_thread::run_on_main`]).

use std::{cell::RefCell, collections::BTreeMap};

use objc2::{MainThreadMarker, MainThreadOnly, rc::Retained};
use objc2_app_kit::{NSBackingStoreType, NSView, NSWindow, NSWindowStyleMask};
use objc2_core_foundation::{CGFloat, CGPoint, CGRect, CGSize};

use super::main_thread::run_on_main;
use crate::platform::WindowStyle;

thread_local! {
    /// The views this process made and has not closed or removed, each with its parent.
    ///
    /// The parent is 0 for a window's content view and the superview's
    /// address for a view added inside one, so closing a window forgets the
    /// views inside it too. A static because the caller has no object to
    /// reach: a test holds a window as the address [`create_window`] handed
    /// out, as a Win32 test holds an `HWND`, and this registry keyed by that
    /// address is the record that turns it back into a view, as the unix
    /// crate's attachment records are for the layer's views. Read and written
    /// on the main thread only, where every hop runs; any other thread sees
    /// an empty registry, which answers every address as dead.
    static LIVE_VIEWS: RefCell<BTreeMap<usize, usize>> = const { RefCell::new(BTreeMap::new()) };
}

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
    let (address, scale, (got_width, got_height)) = run_on_main(move || {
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
        if visible {
            window.orderFrontRegardless();
        }
        // SAFETY: the window is released when closed, and the reference that
        // release gives back is the one its creation made, handed to the
        // window itself below.
        unsafe { window.setReleasedWhenClosed(true) };
        let address = register_view(&view, 0, mtm);
        let measured = (address, window.backingScaleFactor(), backing_pixels(&view));
        let _owned_by_itself = Retained::into_raw(window);
        measured
    });
    assert!(
        within_a_point(got_width, width, scale) && within_a_point(got_height, height, scale),
        "the content view of a {width}x{height} window at backing scale {scale} is \
         {got_width}x{got_height}"
    );
    address
}

/// Close the window [`create_window`] made around the content view at `window`.
///
/// # Panics
///
/// Panics when `window` names no open test window, which for one this
/// process made means it is closed already.
pub fn destroy_window(window: usize) {
    let closed = run_on_main(move || {
        let mtm = MainThreadMarker::new().expect("destroy_window runs on the main thread");
        let owner = view_at(window, mtm).and_then(|view| view.window())?;
        forget_view_tree(window, mtm);
        owner.close();
        Some(())
    });
    assert!(closed.is_some(), "{window:#x} is no open test window");
}

/// The client area of the window around the content view at `window`, in backing pixels.
///
/// # Panics
///
/// Panics when `window` names no open test window.
#[must_use]
pub fn client_size(window: usize) -> (u32, u32) {
    let size = run_on_main(move || {
        let mtm = MainThreadMarker::new().expect("client_size runs on the main thread");
        view_at(window, mtm).map(|view| backing_pixels(&view))
    });
    size.unwrap_or_else(|| panic!("{window:#x} is no open test window"))
}

/// Resize the window around the content view at `window` so its client area is `width`×`height`.
///
/// The window keeps its origin; the content view follows the window.
///
/// # Panics
///
/// Panics when `window` names no open test window.
pub fn resize_window(window: usize, width: u32, height: u32) {
    let resized = run_on_main(move || {
        let mtm = MainThreadMarker::new().expect("resize_window runs on the main thread");
        let owner = view_at(window, mtm).and_then(|view| view.window())?;
        owner.setContentSize(in_points(&owner, width, height));
        Some(())
    });
    assert!(resized.is_some(), "{window:#x} is no open test window");
}

/// Record `view` as live, inside the view at `parent` or as a content view for 0; its address.
pub fn register_view(view: &NSView, parent: usize, _mtm: MainThreadMarker) -> usize {
    let address = core::ptr::from_ref(view).expose_provenance();
    LIVE_VIEWS.with_borrow_mut(|live| live.insert(address, parent));
    address
}

/// Forget the view at `address` and every recorded view inside it; whether it was live.
pub fn forget_view_tree(address: usize, _mtm: MainThreadMarker) -> bool {
    LIVE_VIEWS.with_borrow_mut(|live| {
        if live.remove(&address).is_none() {
            return false;
        }
        let mut gone = vec![address];
        while let Some(parent) = gone.pop() {
            let children: Vec<usize> = live
                .iter()
                .filter(|&(_, &of)| of == parent)
                .map(|(&child, _)| child)
                .collect();
            for child in children {
                live.remove(&child);
                gone.push(child);
            }
        }
        true
    })
}

/// The view at `address`, when the registry holds it: a test window's content view or a view in it.
pub fn view_at(address: usize, _mtm: MainThreadMarker) -> Option<Retained<NSView>> {
    if !LIVE_VIEWS.with_borrow(|live| live.contains_key(&address)) {
        return None;
    }
    let view = core::ptr::with_exposed_provenance_mut::<NSView>(address);
    // SAFETY: the registry holds `address` only while the view is alive: a
    // content view while its window is open, a view added inside one until
    // it is removed or its window closes, and both forget it first.
    unsafe { Retained::retain(view) }
}

/// The size of `view`'s bounds in backing pixels.
pub fn backing_pixels(view: &NSView) -> (u32, u32) {
    let backing = view.convertRectToBacking(view.bounds());
    (
        whole_pixels(backing.size.width),
        whole_pixels(backing.size.height),
    )
}

/// `width`×`height` backing pixels as a size in points of `window`'s backing scale.
fn in_points(window: &NSWindow, width: u32, height: u32) -> CGSize {
    let scale: CGFloat = window.backingScaleFactor();
    CGSize {
        width: f64::from(width) / scale,
        height: f64::from(height) / scale,
    }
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

/// A backing extent as whole pixels, read from its rounded decimal form.
///
/// The standard library has no checked conversion from a float to an
/// integer; an extent `AppKit` computes from a whole number of pixels is one,
/// so its rounded decimal form parses. Anything else reads as 0, a size no
/// test window has, so the caller's comparison fails rather than the hop.
fn whole_pixels(value: f64) -> u32 {
    format!("{:.0}", value.round()).parse().unwrap_or(0)
}
