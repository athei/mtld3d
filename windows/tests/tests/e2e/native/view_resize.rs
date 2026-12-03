//! A native device's back buffer and the size of the `NSView` it presents into.
//!
//! A zero-size request takes the view's size in pixels. The back buffer
//! follows a resized view at the next `Present`, unless a `Reset` named a
//! size since; a zero-size `Reset` takes the view's new size. A `Reset` onto
//! another view keeps the size it asked for over a resize the old view still
//! had pending, and a refused one keeps that resize pending. A view resized
//! during the attach of a `CreateDevice` or a `Reset` is followed at the next
//! `Present`. Every test that presents counts the drawables it acquired, in a
//! child process of its own.

use mtld3d_tests::{
    Factory, Harness, HarnessConfig, WindowStyle, create_window, destroy_window, os,
    os::SubviewKind, resize_window,
};
use mtld3d_types::{D3D_OK, D3DERR_INVALIDCALL};

use super::{back_buffer_size, in_drawable_child, render_checks};
use crate::device::{await_acquired_drawables, windowed_params};

/// The back-buffer size the explicit `Reset`s and creates here ask for, in pixels.
const RESET_SIZE: (u32, u32) = (256, 128);

/// Wait for exactly `expected` drawables acquired for the view at `view`.
fn acquired(view: usize, expected: usize) {
    let lines = await_acquired_drawables(view, expected);
    assert_eq!(
        lines.len(),
        expected,
        "drawables acquired on view {view:#x}: {lines:?}"
    );
}

/// A device created with zero dimensions on a view takes the view's size in pixels.
#[test]
fn a_zero_size_create_takes_the_view_size_in_pixels() {
    let window = create_window(640, 480, false, &WindowStyle::Borderless);
    let expected = os::view_pixels(window);
    let h = Harness::create(&HarnessConfig {
        width: 0,
        height: 0,
        device_window: window,
        ..HarnessConfig::default()
    });
    let size = back_buffer_size(&h);
    drop(h);
    destroy_window(window);
    assert_eq!(size, expected, "the back buffer of a zero-size create");
}

/// The back buffer follows a resized view at the next `Present`, and renders at the new size.
#[test]
fn the_back_buffer_follows_a_resized_view_at_the_next_present() {
    in_drawable_child("native-follows-resize", || {
        let h = Harness::new();
        resize_window(h.hwnd(), 800, 600);
        let expected = os::view_pixels(h.hwnd());
        assert_eq!(h.present(), D3D_OK, "the present after the resize");
        assert_eq!(back_buffer_size(&h), expected, "the back buffer after it");
        acquired(h.hwnd(), 1);
        render_checks(&h, expected);
        acquired(h.hwnd(), 2);
    });
}

/// A `Reset` to an explicit size after a view resize keeps that size at the next `Present`.
#[test]
fn a_reset_after_a_view_resize_keeps_its_size_at_the_next_present() {
    in_drawable_child("native-reset-after-resize", || {
        let h = Harness::new();
        resize_window(h.hwnd(), 800, 600);
        assert_eq!(h.reset(RESET_SIZE.0, RESET_SIZE.1), D3D_OK, "Reset");
        assert_eq!(h.present(), D3D_OK, "the present after it");
        assert_eq!(back_buffer_size(&h), RESET_SIZE);
        acquired(h.hwnd(), 1);
    });
}

/// A zero-size `Reset` after a view resize takes the view's new size, and renders at it.
#[test]
fn a_zero_size_reset_after_a_view_resize_takes_the_new_size() {
    in_drawable_child("native-zero-reset-after-resize", || {
        let h = Harness::new();
        resize_window(h.hwnd(), 800, 600);
        let expected = os::view_pixels(h.hwnd());
        let mut zero = windowed_params(h.hwnd(), 0, 0);
        assert_eq!(h.reset_params(&mut zero), D3D_OK, "the zero-size Reset");
        assert_eq!(back_buffer_size(&h), expected, "the back buffer after it");
        render_checks(&h, expected);
        acquired(h.hwnd(), 1);
    });
}

/// A `Reset` onto another view keeps its size over a resize the old view had pending.
///
/// The new view grows the old one when its size is read, so that resize
/// lands while the `Reset` reads the new view's size and is pending on the
/// old view afterwards.
#[test]
fn a_reset_onto_another_view_keeps_its_size_over_the_old_views_pending_resize() {
    in_drawable_child("native-reset-onto-other", || {
        let h = Harness::new();
        let other = os::add_subview(h.hwnd(), SubviewKind::GrowsSuperviewWhenRead);
        resize_window(h.hwnd(), 800, 600);
        let mut onto_other = windowed_params(other, RESET_SIZE.0, RESET_SIZE.1);
        assert_eq!(h.reset_params(&mut onto_other), D3D_OK, "the Reset onto it");
        assert_eq!(h.present(), D3D_OK, "the present after it");
        assert_eq!(back_buffer_size(&h), RESET_SIZE);
        acquired(other, 1);
        let (width, height) = os::frame_points(h.hwnd());
        assert_eq!(
            (width.to_bits(), height.to_bits()),
            (os::GROWN_POINTS.0.to_bits(), os::GROWN_POINTS.1.to_bits()),
            "the old view was resized while the Reset read the new one's size: {width}x{height}"
        );
    });
}

/// A refused `Reset` onto an empty view keeps the old view's pending resize.
///
/// The device is extended, so the refusal changes nothing and the next
/// present still follows the view the device is on.
#[test]
fn a_refused_reset_onto_an_empty_view_keeps_the_old_views_pending_resize() {
    in_drawable_child("native-refused-reset-onto-empty", || {
        let h = Harness::create(&HarnessConfig {
            factory: Factory::ExtendedDeviceEx,
            ..HarnessConfig::default()
        });
        let before = os::view_pixels(h.hwnd());
        resize_window(h.hwnd(), 900, 500);
        let expected = os::view_pixels(h.hwnd());
        assert_ne!(expected, before, "the view changed size");
        let empty = os::add_subview(h.hwnd(), SubviewKind::Empty);
        let mut onto_empty = windowed_params(empty, 0, 0);
        assert_eq!(
            h.reset_params(&mut onto_empty),
            D3DERR_INVALIDCALL,
            "the Reset onto an empty view"
        );
        assert_eq!(h.present(), D3D_OK, "the present after it");
        assert_eq!(
            back_buffer_size(&h),
            expected,
            "the back buffer follows the view"
        );
        acquired(h.hwnd(), 1);
    });
}

/// A view resized during the attach of `CreateDevice` is followed at the next `Present`.
#[test]
fn the_present_after_create_device_follows_a_resize_during_its_attach() {
    in_drawable_child("native-resize-in-create-attach", || {
        let window = create_window(640, 480, false, &WindowStyle::Borderless);
        let host = os::add_subview(window, SubviewKind::GrowsWhenAttached);
        let before = os::view_pixels(host);
        let h = Harness::create(&HarnessConfig {
            width: RESET_SIZE.0,
            height: RESET_SIZE.1,
            device_window: host,
            ..HarnessConfig::default()
        });
        let expected = os::view_pixels(host);
        assert_ne!(expected, before, "the view grew during the attach");
        assert_eq!(back_buffer_size(&h), RESET_SIZE, "the back buffer at first");
        assert_eq!(h.present(), D3D_OK, "the present after CreateDevice");
        assert_eq!(back_buffer_size(&h), expected, "the back buffer after it");
        acquired(host, 1);
        drop(h);
        destroy_window(window);
    });
}

/// A view resized during the attach of a `Reset` is followed; one nothing resizes keeps the size.
#[test]
fn the_present_after_a_reset_follows_a_resize_during_its_attach() {
    in_drawable_child("native-resize-in-reset-attach", || {
        let h = Harness::create(&HarnessConfig {
            width: RESET_SIZE.0,
            height: RESET_SIZE.1,
            ..HarnessConfig::default()
        });
        let host = os::add_subview(h.hwnd(), SubviewKind::GrowsWhenAttached);
        let before = os::view_pixels(host);
        let mut onto = windowed_params(host, RESET_SIZE.0, RESET_SIZE.1);
        assert_eq!(h.reset_params(&mut onto), D3D_OK, "the Reset onto the view");
        let expected = os::view_pixels(host);
        assert_ne!(expected, before, "the view grew during the attach");
        assert_eq!(back_buffer_size(&h), RESET_SIZE, "the back buffer at first");
        assert_eq!(h.present(), D3D_OK, "the present after the Reset");
        assert_eq!(back_buffer_size(&h), expected, "the back buffer after it");
        acquired(host, 1);

        let mut back = windowed_params(h.hwnd(), RESET_SIZE.0, RESET_SIZE.1);
        assert_eq!(h.reset_params(&mut back), D3D_OK, "the Reset back");
        assert_eq!(h.present(), D3D_OK, "the present after it");
        assert_eq!(
            back_buffer_size(&h),
            RESET_SIZE,
            "a Reset onto a view its attach leaves alone keeps its size"
        );
        acquired(h.hwnd(), 1);
    });
}
