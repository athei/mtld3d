//! Unit tests for placing the picture between the bars.
//!
//! The drawable covers a 3456x2234 panel. A 16:9 mode leaves bars of 145
//! pixels above and below, shares of 4254 of 65535; a 4:3 mode bars of 238
//! and 239 pixels left and right, shares of 4513 and 4532. `picture_rect`
//! must put the picture exactly between those pixel bars in a drawable of
//! the layer's own size, at the same share of a capped drawable, and over
//! the whole drawable for no bars or bars that leave no picture. The margins
//! must round-trip through the one word the attachment record holds.

use super::{PictureMargins, PictureRect, picture_rect};

/// The panel in pixels.
const PANEL: (u32, u32) = (3456, 2234);

/// The bars of a 16:9 mode on the panel.
const SIXTEEN_BY_NINE: PictureMargins = PictureMargins {
    left: 0,
    top: 4254,
    right: 0,
    bottom: 4254,
};

#[test]
fn sixteen_by_nine_sits_between_the_bars_above_and_below() {
    assert_eq!(
        picture_rect(&SIXTEEN_BY_NINE, PANEL),
        Some(PictureRect {
            x: 0,
            y: 145,
            width: 3456,
            height: 1944,
        })
    );
}

#[test]
fn four_by_three_sits_between_the_bars_left_and_right() {
    let margins = PictureMargins {
        left: 4513,
        top: 0,
        right: 4532,
        bottom: 0,
    };
    assert_eq!(
        picture_rect(&margins, PANEL),
        Some(PictureRect {
            x: 238,
            y: 0,
            width: 2979,
            height: 2234,
        })
    );
}

#[test]
fn a_capped_drawable_takes_the_picture_at_the_same_share() {
    assert_eq!(
        picture_rect(&SIXTEEN_BY_NINE, (1728, 1117)),
        Some(PictureRect {
            x: 0,
            y: 73,
            width: 1728,
            height: 971,
        })
    );
}

#[test]
fn no_bars_leave_the_whole_drawable() {
    assert_eq!(picture_rect(&PictureMargins::NONE, PANEL), None);
}

#[test]
fn bars_that_leave_no_picture_leave_the_whole_drawable() {
    let margins = PictureMargins {
        left: 40000,
        top: 0,
        right: 40000,
        bottom: 0,
    };
    assert_eq!(picture_rect(&margins, PANEL), None);
}

#[test]
fn margins_round_trip_through_their_word() {
    let margins = PictureMargins {
        left: 238,
        top: 1,
        right: 239,
        bottom: u16::MAX,
    };
    assert_eq!(PictureMargins::unpack(margins.pack()), margins);
    assert_eq!(PictureMargins::unpack(0), PictureMargins::NONE);
}
