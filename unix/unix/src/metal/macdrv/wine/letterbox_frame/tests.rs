//! Unit tests for the letterbox frame arithmetic.
//!
//! The screen is a 3456x2234 panel in retina mode, 1728x1117 points at scale
//! 2. A 16:9 mode is scaled to 3456x1944 pixels and centred with 145 pixel
//! bars above and below; a 4:3 mode is scaled to 2979x2234 pixels at x 238,
//! with bars of 238 and 239 pixels left and right. `overflow_frame` must
//! answer the content view's rect for both, one per axis, as the client
//! view's coordinates see it, and nothing for a client view that fills the
//! screen, is off centre, reaches past the screen or is shorter on both
//! axes. A child window's client view overflows only when it fills a
//! letterboxed toplevel client view, never for its own letterbox shape
//! inside a toplevel that fills the screen or a letterbox it does not fill.
//! `same_rect` must tell a window covering its screen from one that
//! does not. `picture_margins`, taken through `letterbox::picture_rect`,
//! must give back exactly those pixel bars in either orientation of the
//! view's y axis.

use objc2_core_foundation::{CGPoint, CGRect, CGSize};

use super::{overflow_frame, picture_margins, same_rect};
use crate::metal::letterbox::{PictureMargins, PictureRect, picture_rect};

/// The screen in points.
const SCREEN: CGSize = CGSize {
    width: 1728.0,
    height: 1117.0,
};
/// The screen in pixels at scale 2.
const SCREEN_PIXELS: (u32, u32) = (3456, 2234);

const fn rect(x: f64, y: f64, width: f64, height: f64) -> CGRect {
    CGRect {
        origin: CGPoint { x, y },
        size: CGSize { width, height },
    }
}

/// The metal view's bounds once it covers the screen.
const VIEW: CGRect = rect(0.0, 0.0, SCREEN.width, SCREEN.height);

/// A toplevel's client view of `width` x `height` points at `(x, y)` in the content view.
///
/// Returns the content view's bounds and the client view's bounds, both in
/// the client view's coordinates, which is what the fit hands
/// `overflow_frame` for the toplevel's own metal view.
const fn client_at(x: f64, y: f64, width: f64, height: f64) -> (CGRect, CGRect) {
    (
        rect(-x, -y, SCREEN.width, SCREEN.height),
        rect(0.0, 0.0, width, height),
    )
}

/// `overflow_frame` for the metal view of the toplevel's own client view.
fn toplevel_frame(content: CGRect, client: CGRect) -> Option<CGRect> {
    overflow_frame(content, client, client)
}

#[test]
fn sixteen_by_nine_overflows_above_and_below() {
    let (content, client) = client_at(0.0, 72.5, 1728.0, 972.0);
    let frame = toplevel_frame(content, client).expect("a 16:9 letterbox overflows");
    assert_eq!(frame, rect(0.0, -72.5, 1728.0, 1117.0));
}

#[test]
fn four_by_three_overflows_left_and_right() {
    let (content, client) = client_at(119.0, 0.0, 1489.5, 1117.0);
    let frame = toplevel_frame(content, client).expect("a 4:3 letterbox overflows");
    assert_eq!(frame, rect(-119.0, 0.0, 1728.0, 1117.0));
}

#[test]
fn a_bar_a_point_off_centre_still_counts() {
    let (content, client) = client_at(0.0, 73.0, 1728.0, 972.0);
    assert!(toplevel_frame(content, client).is_some());
}

#[test]
fn a_client_view_filling_the_screen_keeps_its_bounds() {
    let (content, client) = client_at(0.0, 0.0, 1728.0, 1117.0);
    assert_eq!(toplevel_frame(content, client), None);
}

#[test]
fn a_client_view_shorter_on_both_axes_is_no_letterbox() {
    let (content, client) = client_at(364.0, 258.5, 1000.0, 600.0);
    assert_eq!(toplevel_frame(content, client), None);
}

#[test]
fn an_off_centre_client_view_is_no_letterbox() {
    let (content, client) = client_at(0.0, 0.0, 1728.0, 972.0);
    assert_eq!(toplevel_frame(content, client), None);
}

#[test]
fn a_client_view_past_the_content_view_is_no_letterbox() {
    let (content, client) = client_at(0.0, -10.0, 1728.0, 1137.0);
    assert_eq!(toplevel_frame(content, client), None);
}

#[test]
fn a_centred_child_spanning_a_toplevel_that_fills_the_screen_keeps_its_bounds() {
    // A 4:3 render child, full height and centred, in a toplevel client
    // view that fills the 16:10 screen: the child's own rect has the shape
    // of a letterbox, but the toplevel's does not.
    let (content, child) = client_at(119.0, 0.0, 1489.5, 1117.0);
    let toplevel = content;
    assert_eq!(overflow_frame(content, toplevel, child), None);
}

#[test]
fn a_child_inside_a_letterboxed_toplevel_without_filling_it_keeps_its_bounds() {
    // A 16:9 toplevel letterbox with a child centred in it at full width
    // and two thirds of its height.
    let (content, child) = client_at(0.0, 234.5, 1728.0, 648.0);
    let toplevel = rect(0.0, -162.0, 1728.0, 972.0);
    assert_eq!(overflow_frame(content, toplevel, child), None);
}

#[test]
fn a_child_filling_a_letterboxed_toplevel_overflows_with_it() {
    let (content, child) = client_at(119.0, 0.0, 1489.5, 1117.0);
    let frame = overflow_frame(content, child, child).expect("the child is the letterbox");
    assert_eq!(frame, rect(-119.0, 0.0, 1728.0, 1117.0));
}

#[test]
fn a_window_covers_its_screen_only_at_the_screen_frame() {
    assert!(same_rect(VIEW, rect(0.0, 1.0 / 128.0, 1728.0, 1117.0)));
    assert!(!same_rect(VIEW, rect(0.0, 0.0, 1728.0, 1092.0)));
    assert!(!same_rect(VIEW, rect(1728.0, 0.0, 1728.0, 1117.0)));
}

#[test]
fn sixteen_by_nine_bars_are_the_pixel_bars() {
    let margins = picture_margins(VIEW, rect(0.0, 72.5, 1728.0, 972.0), true);
    assert_eq!(
        picture_rect(&margins, SCREEN_PIXELS),
        Some(PictureRect {
            x: 0,
            y: 145,
            width: 3456,
            height: 1944,
        })
    );
}

#[test]
fn four_by_three_bars_are_the_pixel_bars() {
    let margins = picture_margins(VIEW, rect(119.0, 0.0, 1489.5, 1117.0), true);
    assert_eq!(
        picture_rect(&margins, SCREEN_PIXELS),
        Some(PictureRect {
            x: 238,
            y: 0,
            width: 2979,
            height: 2234,
        })
    );
}

#[test]
fn an_unflipped_view_counts_the_top_bar_from_its_far_edge() {
    let margins = picture_margins(VIEW, rect(0.0, 70.0, 1728.0, 972.0), false);
    assert_eq!(
        picture_rect(&margins, SCREEN_PIXELS),
        Some(PictureRect {
            x: 0,
            y: 150,
            width: 3456,
            height: 1944,
        })
    );
}

#[test]
fn a_picture_filling_the_view_has_no_bars() {
    assert_eq!(picture_margins(VIEW, VIEW, true), PictureMargins::NONE);
}
