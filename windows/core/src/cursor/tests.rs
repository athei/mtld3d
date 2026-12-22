//! Bitmap bounds, upload recovery, who places the cursor, the resize hide rule, the native image.

use mtld3d_types::{D3DFMT_A8, D3DFMT_A8R8G8B8, D3DFMT_R5G6B5, D3DFMT_X8R8G8B8};

use super::{
    BitmapLayout, CursorPoints, NativeCursor, SIZE_MAXHIDE, SIZE_MAXIMIZED, SIZE_MAXSHOW,
    SIZE_MINIMIZED, SIZE_RESTORED, cursor_points, overlay_takes_position, premultiplied_rgba,
    reconcile_upload, resize_suppresses_hide,
};

/// The four fields as one comparable value, by their bits.
fn point_bits(points: &CursorPoints) -> [u64; 4] {
    [
        points.width.to_bits(),
        points.height.to_bits(),
        points.x_hotspot.to_bits(),
        points.y_hotspot.to_bits(),
    ]
}

/// A foreground read with the pointer at (3, 4).
const fn foreground(count_hidden: bool, no_image: bool) -> NativeCursor {
    NativeCursor::Foreground {
        count_hidden,
        no_image,
        pointer: (3, 4),
    }
}

#[test]
fn a_cursor_is_placed_while_the_display_count_hides_the_shown_fullscreen_one() {
    for placed in [false, true] {
        assert!(overlay_takes_position(true, true, placed, || Some(true)));
        assert!(!overlay_takes_position(true, true, placed, || Some(false)));
        assert_eq!(overlay_takes_position(true, true, placed, || None), placed);
    }
}

#[test]
fn a_windowed_or_hidden_d3d_cursor_is_not_placed_and_reads_nothing() {
    for (fullscreen, shown) in [(false, true), (true, false), (false, false)] {
        for placed in [false, true] {
            assert!(!overlay_takes_position(fullscreen, shown, placed, || {
                panic!("the display count is read for a device that places no cursor")
            }));
        }
    }
}

#[test]
fn only_the_display_count_of_the_foreground_window_counts_as_a_win32_hide() {
    assert_eq!(foreground(true, false).count_hidden(), Some(true));
    assert_eq!(foreground(false, true).count_hidden(), Some(false));
    assert_eq!(NativeCursor::Background.count_hidden(), None);
    assert_eq!(NativeCursor::Unread.count_hidden(), None);
}

#[test]
fn a_foreground_cursor_is_hidden_by_its_count_or_without_an_image() {
    assert_eq!(foreground(true, false).hidden(), Some(true));
    assert_eq!(foreground(false, true).hidden(), Some(true));
    assert_eq!(foreground(false, false).hidden(), Some(false));
    assert_eq!(NativeCursor::Background.hidden(), Some(false));
    assert_eq!(NativeCursor::Unread.hidden(), None);
}

#[test]
fn only_a_foreground_read_names_the_pointer() {
    assert_eq!(foreground(false, false).pointer(), Some((3, 4)));
    assert_eq!(NativeCursor::Background.pointer(), None);
    assert_eq!(NativeCursor::Unread.pointer(), None);
}

#[test]
fn an_opaque_pixel_keeps_its_channels_in_rgba_order() {
    assert_eq!(
        premultiplied_rgba(&[0x10, 0x20, 0x30, 0xFF]),
        [0x30, 0x20, 0x10, 0xFF]
    );
}

#[test]
fn a_transparent_pixel_carries_no_colour() {
    assert_eq!(premultiplied_rgba(&[0xFF, 0x80, 0x40, 0x00]), [0, 0, 0, 0]);
}

#[test]
fn a_half_transparent_pixel_scales_each_channel_by_its_alpha() {
    assert_eq!(
        premultiplied_rgba(&[0xFF, 0x00, 0x80, 0x80, 0x00, 0x00, 0x00, 0xFF]),
        [0x40, 0x00, 0x80, 0x80, 0x00, 0x00, 0x00, 0xFF],
    );
}

#[test]
fn an_auto_scaled_bitmap_keeps_its_point_size_on_a_retina_window() {
    let upscaled = BitmapLayout {
        width: 64,
        height: 64,
        x_hotspot: 10,
        y_hotspot: 14,
    };
    let expected = CursorPoints {
        width: 32.0,
        height: 32.0,
        x_hotspot: 5.0,
        y_hotspot: 7.0,
    };
    assert_eq!(
        point_bits(&cursor_points(&upscaled, 2.0)),
        point_bits(&expected)
    );
}

#[test]
fn a_fixed_scale_of_two_doubles_the_cursor_on_a_standard_window() {
    let upscaled = BitmapLayout {
        width: 64,
        height: 32,
        x_hotspot: 8,
        y_hotspot: 2,
    };
    let expected = CursorPoints {
        width: 64.0,
        height: 32.0,
        x_hotspot: 8.0,
        y_hotspot: 2.0,
    };
    assert_eq!(
        point_bits(&cursor_points(&upscaled, 1.0)),
        point_bits(&expected)
    );
}

#[test]
fn a_backing_scale_that_is_no_positive_number_counts_as_one() {
    let upscaled = BitmapLayout {
        width: 32,
        height: 16,
        x_hotspot: 3,
        y_hotspot: 5,
    };
    let expected = point_bits(&cursor_points(&upscaled, 1.0));
    for backing in [0.0, -2.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            point_bits(&cursor_points(&upscaled, backing)),
            expected,
            "backing scale {backing}"
        );
    }
}

#[test]
fn a_resize_suppresses_the_hides_of_its_dispatch_while_the_cursor_is_shown() {
    assert!(resize_suppresses_hide(SIZE_RESTORED, true));
    assert!(resize_suppresses_hide(SIZE_MAXIMIZED, true));
}

#[test]
fn a_minimise_or_another_windows_size_change_suppresses_nothing() {
    for size_type in [SIZE_MINIMIZED, SIZE_MAXSHOW, SIZE_MAXHIDE, 5, usize::MAX] {
        assert!(
            !resize_suppresses_hide(size_type, true),
            "size type {size_type}"
        );
    }
}

#[test]
fn a_hidden_cursor_has_nothing_to_keep_across_a_resize() {
    for size_type in [
        SIZE_RESTORED,
        SIZE_MINIMIZED,
        SIZE_MAXIMIZED,
        SIZE_MAXSHOW,
        SIZE_MAXHIDE,
    ] {
        assert!(
            !resize_suppresses_hide(size_type, false),
            "size type {size_type}"
        );
    }
}

fn bitmap() -> BitmapLayout {
    BitmapLayout {
        width: 32,
        height: 32,
        x_hotspot: 4,
        y_hotspot: 6,
    }
}

#[test]
fn only_argb_cursors_are_read_as_four_byte_pixels() {
    assert!(bitmap().valid(D3DFMT_A8R8G8B8, (1920, 1080), 2));
    for format in [D3DFMT_A8, D3DFMT_R5G6B5, D3DFMT_X8R8G8B8] {
        assert!(!bitmap().valid(format, (1920, 1080), 2));
    }
}

#[test]
fn extent_and_hotspot_scaling_are_checked_before_reading() {
    for width in [0, 3, 2048, u32::MAX] {
        let layout = BitmapLayout { width, ..bitmap() };
        assert!(!layout.valid(D3DFMT_A8R8G8B8, (1920, 1080), 2));
    }
    let layout = BitmapLayout {
        x_hotspot: u32::MAX,
        ..bitmap()
    };
    assert!(layout.scaled(1).is_some());
    assert!(layout.scaled(2).is_none());
    let layout = BitmapLayout {
        width: 1 << 29,
        height: 1 << 29,
        ..bitmap()
    };
    assert!(layout.scaled(8).is_none());
    assert!(bitmap().scaled(0).is_none());
    assert!(bitmap().scaled(9).is_none());
}

#[test]
fn locked_rows_must_cover_every_pixel_without_pointer_arithmetic_overflow() {
    let layout = bitmap();
    assert_eq!(layout.row_pitch(0x1000, 128), Some(128));
    assert_eq!(layout.row_pitch(0x1000, 256), Some(256));
    for pitch in [-128, 0, 1, 64, 127] {
        assert!(layout.row_pitch(0x1000, pitch).is_none());
    }
    assert!(layout.row_pitch(0, 128).is_none());
    assert!(layout.row_pitch(usize::MAX - 128, 128).is_none());
    let layout = BitmapLayout {
        height: u32::MAX,
        ..bitmap()
    };
    // This layout overflows a 32-bit slice even though each individual row fits.
    if usize::BITS == 32 {
        assert!(layout.row_pitch(0x1000, i32::MAX).is_none());
    }
}

#[test]
fn failed_first_upload_is_retried_on_retarget_or_show() {
    let mut calls = Vec::new();
    let known = reconcile_upload(false, |pixels| {
        calls.push(pixels);
        false
    });
    assert!(!known);
    assert_eq!(calls, [true]);
    calls.clear();
    assert!(reconcile_upload(known, |pixels| {
        calls.push(pixels);
        true
    }));
    assert_eq!(calls, [true]);
}

#[test]
fn an_unchanged_known_hash_still_reconciles_ownership_and_visibility() {
    let mut calls = Vec::new();
    assert!(reconcile_upload(true, |pixels| {
        calls.push(pixels);
        true
    }));
    assert_eq!(calls, [false]);
}

#[test]
fn rejected_hash_gets_exactly_one_full_retry_and_forgets_failed_acknowledgment() {
    let mut calls = Vec::new();
    let known = reconcile_upload(true, |pixels| {
        calls.push(pixels);
        false
    });
    assert!(!known);
    assert_eq!(calls, [false, true]);
    calls.clear();
    assert!(reconcile_upload(true, |pixels| {
        calls.push(pixels);
        pixels
    }));
    assert_eq!(calls, [false, true]);
}
