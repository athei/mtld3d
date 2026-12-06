//! A metal view in a letterboxed fullscreen window takes the whole content view as its frame.
//!
//! Under `EmulateModeset` a fullscreen mode of another aspect than the
//! screen leaves the Cocoa window covering the screen and the client view at
//! the letterbox, with winemac's black bars beside it as a layer of their
//! own. The metal view stays a subview of the client view, which is what
//! keeps winemac counting the client view as one a metal view presents in
//! (`is_d3dmetal_client_view_presenting`): a window surface flush does not
//! hide it, and the overlay that shows child windows above it is built. Its
//! frame reaches past the client view's bounds to the content view's, so the
//! game's opaque layer covers the screen alone and can go direct to the
//! display; present draws the frame into the rect the client view covers and
//! clears the rest to black (`letterbox`). Only the view of the toplevel's
//! client view, or of a child window's client view that fills it, does so:
//! any other child's view would cover the toplevel's drawing and its other
//! children.
//!
//! Nothing of a view Wine owns is written: the overflow relies on views not
//! clipping their subviews, the default for an app linked against the macOS
//! 14 SDK or later, and a client view, or a view between it and the content
//! view, that clips keeps the metal view at the client view's bounds,
//! composited as before. The frame is fitted at attach, by every main-thread
//! reconciliation, and whenever the metal view, its client view or the
//! window's content view changes frame, which is how a mode change or a
//! return to a window is followed; a view that no longer letterboxes goes
//! back to its client view's bounds.

use core::ptr::NonNull;
use std::sync::Once;

use block2::RcBlock;
use log::{debug, info};
use objc2::{
    MainThreadMarker, Message,
    rc::{Retained, autoreleasepool},
};
use objc2_app_kit::{NSView, NSViewFrameDidChangeNotification};
use objc2_core_foundation::CGRect;
use objc2_foundation::{NSNotification, NSNotificationCenter};

use crate::{
    LOG_TARGET,
    metal::{
        bounded_cast,
        letterbox::{PictureMargins, SHARE_ONE},
        macdrv::attachment::{self, Attachment},
    },
};

/// Slack for edges that come from integer Win32 rects, at most halved.
///
/// Absorbs float noise and stays far below a device pixel.
const EDGE_SLACK: f64 = 1.0 / 64.0;

/// How far a letterbox may sit off centre, in points, and still count as centred.
///
/// win32u centres the scaled client rect in whole pixels, so the two bars of
/// one axis can differ by a pixel, a point in a layer at scale 1.
const CENTRE_SLACK: f64 = 1.0;

/// Frame `view` for its client view's letterbox and publish the bars on `att`.
///
/// **Main thread only.** A view whose client view is, or fills, the
/// toplevel's client view letterboxing a window that covers its screen
/// takes the content view's bounds, and `att` gets the bars around the
/// client view ([`overflow_target`]). Any other view takes its client
/// view's bounds, the frame winemac creates a metal view at and its
/// autoresizing keeps, and the bars are dropped. That puts back a view the
/// fit framed before, which the client view's autoresizing distorts once it
/// leaves the letterbox, and a kept view a previous device left framed over
/// the screen.
pub fn fit(att: &Attachment, view: &NSView, _mtm: MainThreadMarker) {
    // SAFETY: objc2 typed binding; `superview` is unsafe only because the
    // view hierarchy may change under a caller off the main thread, and the
    // marker puts this read on the main thread, where that hierarchy changes.
    let Some(client) = (unsafe { view.superview() }) else {
        return;
    };
    let client_bounds = client.bounds();
    let overflow = overflow_target(att, &client);
    let target = overflow.unwrap_or(client_bounds);
    if view.frame() != target {
        view.setFrame(target);
        debug!(
            target: LOG_TARGET,
            "present: metal view {:#x} framed at {:?} in its client view of {:?}",
            att.view(),
            target,
            client_bounds.size,
        );
    }
    let margins = if overflow.is_some() {
        let picture = view.convertRect_fromView(client_bounds, Some(&client));
        picture_margins(view.bounds(), picture, view.isFlipped())
    } else {
        PictureMargins::NONE
    };
    if att.set_picture_margins(&margins) {
        info!(
            target: LOG_TARGET,
            "present: metal view {:#x} {} (bars as shares of 65535: {margins:?})",
            att.view(),
            if overflow.is_some() {
                "covers the screen around its letterboxed client view"
            } else {
                "is back at its client view's bounds"
            },
        );
    }
}

/// Fit a live record's view when it, its client view or its content view changes frame.
///
/// **Main thread only.** One observer of every view's frame changes,
/// installed once and leaked, matched in the block against the views of the
/// live records, as the occlusion observer matches windows. A Wine view
/// posts the notification by default; none of their settings is changed.
pub fn observe_frames(_mtm: MainThreadMarker) {
    /// The observer is installed.
    ///
    /// The resource is process-wide: one notification center, and one
    /// observer for every attachment the block fits.
    static INSTALLED: Once = Once::new();
    INSTALLED.call_once(|| {
        let block = RcBlock::new(move |notification: NonNull<NSNotification>| {
            autoreleasepool(|_| {
                let Some(mtm) = MainThreadMarker::new() else {
                    return;
                };
                // SAFETY: AppKit hands a valid `NSNotification` for the call,
                // posted on the main thread, where views change frame.
                let notification = unsafe { notification.as_ref() };
                let Some(object) = notification.object() else {
                    return;
                };
                let posted = Retained::as_ptr(&object).addr();
                for att in attachment::live() {
                    let Some(view) = attachment::retain_view(&att, mtm) else {
                        continue;
                    };
                    if frames_view(&view, posted) {
                        fit(&att, &view, mtm);
                    }
                }
            });
        });
        // SAFETY: AppKit-exported notification-name constant, valid for the process lifetime.
        let name = unsafe { NSViewFrameDidChangeNotification };
        // SAFETY: objc2 typed binding; `object: None` observes every view,
        // filtered in the block; `queue: None` delivers on the posting
        // thread, the main thread for a view's frame; the block captures
        // nothing, and the token is leaked so the observer is never removed.
        let token = unsafe {
            NSNotificationCenter::defaultCenter().addObserverForName_object_queue_usingBlock(
                Some(name),
                None,
                None,
                &block,
            )
        };
        core::mem::forget(token);
    });
}

/// Whether the view at `posted` is `view`, its client view or its window's content view.
fn frames_view(view: &NSView, posted: usize) -> bool {
    let address = |candidate: &NSView| core::ptr::from_ref(candidate).addr();
    if address(view) == posted {
        return true;
    }
    // SAFETY: objc2 typed binding; read on the main thread, where the view
    // hierarchy changes, as the observer block runs there.
    let client = unsafe { view.superview() };
    if client
        .as_deref()
        .is_some_and(|client| address(client) == posted)
    {
        return true;
    }
    view.window()
        .and_then(|window| window.contentView())
        .is_some_and(|content| address(&content) == posted)
}

/// The frame that covers the content view around `client`.
///
/// `None` when the metal view keeps the client view's bounds, which is
/// unless the window covers its screen, the toplevel's client view (the
/// one directly under the content view) letterboxes the content view, and
/// `client` is that view or fills it ([`overflow_frame`]). A device on a
/// child window has the child's client view as `client`, inside the
/// toplevel's; its view covers the screen only when that child fills the
/// letterboxed toplevel client view, so it never spreads over the
/// toplevel's own drawing or its other children. A client view that clips
/// its subviews, or one under a view that does, gets `None` too, logged
/// once: the metal view stays at the client view's bounds, where the window
/// is composited as it was before the overflow.
fn overflow_target(att: &Attachment, client: &NSView) -> Option<CGRect> {
    let window = client.window()?;
    let screen = window.screen()?;
    if !same_rect(window.frame(), screen.frame()) {
        return None;
    }
    let content = window.contentView()?;
    let toplevel = toplevel_client_view(client, &content)?;
    let content_in_client = client.convertRect_fromView(content.bounds(), Some(&content));
    let toplevel_in_client = client.convertRect_fromView(toplevel.bounds(), Some(&toplevel));
    let frame = overflow_frame(content_in_client, toplevel_in_client, client.bounds())?;
    if !clip_free(client, &content) {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "present: the client view of metal view {:#x} letterboxes a fullscreen window but \
             clips its subviews, or sits outside the content view; the view stays at the client \
             view's bounds and the window is composited",
            att.view(),
        );
        return None;
    }
    Some(frame)
}

/// The view directly under `content` that holds `client`, or `client` itself when it is that view.
///
/// winemac puts a toplevel window's client view directly in its content
/// view and a child window's client view inside its parent's. `None` when
/// `content` is not among `client`'s ancestors.
fn toplevel_client_view(client: &NSView, content: &NSView) -> Option<Retained<NSView>> {
    let content_address = core::ptr::from_ref(content).addr();
    let mut current = client.retain();
    loop {
        // SAFETY: objc2 typed binding; read on the main thread, where the
        // view hierarchy changes, as every caller of the fit runs there.
        let parent = unsafe { current.superview() }?;
        if Retained::as_ptr(&parent).addr() == content_address {
            return Some(current);
        }
        current = parent;
    }
}

/// Whether neither `client` nor a view between it and `content` clips its subviews.
///
/// `false` too when `content` is not among `client`'s ancestors.
fn clip_free(client: &NSView, content: &NSView) -> bool {
    let content_address = core::ptr::from_ref(content).addr();
    let mut current = Some(client.retain());
    while let Some(view) = current {
        if Retained::as_ptr(&view).addr() == content_address {
            return true;
        }
        let masks = view.layer().is_some_and(|layer| layer.masksToBounds());
        if view.clipsToBounds() || masks {
            return false;
        }
        // SAFETY: objc2 typed binding; read on the main thread, where the
        // view hierarchy changes, as every caller of the fit runs there.
        current = unsafe { view.superview() };
    }
    false
}

/// Whether `a` and `b` are one rect, every edge to within [`EDGE_SLACK`].
///
/// How a window is told to cover its screen: its frame is the screen's.
fn same_rect(a: CGRect, b: CGRect) -> bool {
    let close = |x: f64, y: f64| (x - y).abs() <= EDGE_SLACK;
    let (a_min, a_max, b_min, b_max) = (a.min(), a.max(), b.min(), b.max());
    close(a_min.x, b_min.x)
        && close(a_min.y, b_min.y)
        && close(a_max.x, b_max.x)
        && close(a_max.y, b_max.y)
}

/// The frame a metal view takes in its client view to cover the content view.
///
/// `content` is the content view's bounds, `toplevel` the toplevel's client
/// view's bounds and `client` the metal view's own client view's bounds,
/// all in that client view's coordinates. `Some(content)` when `client`
/// fills `toplevel` and `toplevel` letterboxes the content view
/// ([`letterboxes`]). `None` for a child window's client view that does not
/// fill its toplevel's, whatever its own shape, since covering the screen
/// would cover the toplevel's drawing and its other children.
fn overflow_frame(content: CGRect, toplevel: CGRect, client: CGRect) -> Option<CGRect> {
    (same_rect(client, toplevel) && letterboxes(content, toplevel)).then_some(content)
}

/// Whether `client` is a letterbox of `content`, both in one coordinate space.
///
/// Inside it, centred on both axes, spanning it on one axis and shorter on
/// the other. Not a client view that fills the content view, which needs no
/// frame beyond its own bounds, nor one shorter on both axes, which is not
/// the picture of the whole screen.
fn letterboxes(content: CGRect, client: CGRect) -> bool {
    let (outer_min, outer_max) = (content.min(), content.max());
    let (inner_min, inner_max) = (client.min(), client.max());
    let inside = inner_min.x >= outer_min.x - EDGE_SLACK
        && inner_min.y >= outer_min.y - EDGE_SLACK
        && inner_max.x <= outer_max.x + EDGE_SLACK
        && inner_max.y <= outer_max.y + EDGE_SLACK;
    if !inside {
        return false;
    }
    let bars_x = (inner_min.x - outer_min.x, outer_max.x - inner_max.x);
    let bars_y = (inner_min.y - outer_min.y, outer_max.y - inner_max.y);
    let centred =
        (bars_x.0 - bars_x.1).abs() <= CENTRE_SLACK && (bars_y.0 - bars_y.1).abs() <= CENTRE_SLACK;
    let spans = |bars: (f64, f64)| bars.0 <= EDGE_SLACK && bars.1 <= EDGE_SLACK;
    centred && spans(bars_x) != spans(bars_y)
}

/// The bars around `picture` in a view of bounds `view`, as shares of each axis.
///
/// `picture` is the client view's bounds in the metal view's coordinates,
/// whose y axis runs down when `flipped`. A picture reaching past the view
/// leaves no bar on that side.
fn picture_margins(view: CGRect, picture: CGRect, flipped: bool) -> PictureMargins {
    let share = |bar: f64, axis: f64| {
        if axis <= 0.0 {
            return 0;
        }
        let units = bounded_cast::f64_to_u32_saturating((bar / axis * SHARE_ONE).round());
        u16::try_from(units).unwrap_or(u16::MAX)
    };
    let (outer_min, outer_max) = (view.min(), view.max());
    let (inner_min, inner_max) = (picture.min(), picture.max());
    let (width, height) = (view.size.width, view.size.height);
    let low = share(inner_min.y - outer_min.y, height);
    let high = share(outer_max.y - inner_max.y, height);
    let (top, bottom) = if flipped { (low, high) } else { (high, low) };
    PictureMargins {
        left: share(inner_min.x - outer_min.x, width),
        top,
        right: share(outer_max.x - inner_max.x, width),
        bottom,
    }
}

#[cfg(test)]
#[path = "letterbox_frame/tests.rs"]
mod tests;
