//! The native cursor: an `NSCursor` claiming the device's metal subview through a tracking area.
//!
//! Nothing is claimed before the first `ShowCursor(TRUE)` after
//! `SetCursorProperties`. A shown cursor claims the metal subview, not the
//! host view, with one cursor-update area whose owner is a cursor of the
//! bitmap's size in points, its hotspot and its premultiplied pixels, and
//! that cursor's `cursorUpdate:` makes it current. A hidden cursor claims the
//! subview with a 1x1 blank, and a repeated hide keeps that area; a show
//! after a hide claims it with the cursor built before, and `ShowCursor`
//! returns the previous states. `SetCursorProperties` while shown swaps the
//! one area to a new cursor, and a retargeting `Reset` while shown moves the
//! area to the new view's subview with the same cursor. The last `Release`
//! takes the area off and puts the arrow up. A tracking area holds its owner
//! weakly, which the layer relies on. `SetCursorProperties`, `ShowCursor` and
//! `Present` return while the main thread runs nothing, and the cursor
//! reaches the view once it runs again. `AppKit`'s current cursor belongs to
//! the process, so every test that reads it or sets one runs in a child of
//! its own.

use std::time::{Duration, Instant};

use mtld3d_tests::{
    Harness, HarnessConfig, Surface, os,
    os::{ClaimedCursor, SubviewKind},
    resize_window,
};
use mtld3d_types::{
    D3D_OK, D3DCREATE_HARDWARE_VERTEXPROCESSING, D3DCREATE_MULTITHREADED, D3DFMT_A8R8G8B8,
    D3DPOOL_SCRATCH,
};

use super::{back_buffer_size, in_drawable_child, in_plain_child, render_checks};
use crate::device::{await_acquired_drawables, windowed_params};

/// The cursor bitmap's size in pixels, which the cursor keeps in points.
const CURSOR_SIZE: u32 = 32;
/// The cursor bitmap's hotspot, in its pixels.
const CURSOR_HOTSPOT: (u32, u32) = (5, 7);
/// The first cursor bitmap's texel: alpha 0x80 over red 0xFF, green 0x40 and blue 0x20.
const CURSOR_ARGB: u32 = 0x80FF_4020;
/// [`CURSOR_ARGB`] as the cursor's bytes: RGBA, each colour times 0x80 / 0xFF, rounded.
const CURSOR_RGBA: [u8; 4] = [0x80, 0x20, 0x10, 0x80];
/// The second cursor bitmap's texel, opaque, so its content differs from the first's.
const SECOND_CURSOR_ARGB: u32 = 0xFF20_C040;
/// [`SECOND_CURSOR_ARGB`] as the cursor's bytes: opaque, so the colours stay as they are.
const SECOND_CURSOR_RGBA: [u8; 4] = [0x20, 0xC0, 0x40, 0xFF];
/// How long a test waits before a check that nothing changed.
const CURSOR_SETTLE: Duration = Duration::from_millis(200);
/// How long a test waits at most for a cursor change to reach the view.
const CURSOR_WAIT: Duration = Duration::from_secs(5);
/// How long the main thread is held at most while the cursor calls and a `Present` run.
const HOLD_LIMIT: Duration = Duration::from_secs(11);

/// `ShowCursor` before a cursor surface reports hidden, and nothing claims the view before a show.
#[test]
fn nothing_claims_the_view_before_the_first_show() {
    in_plain_child("native-cursor-before-show", || {
        let h = Harness::new();
        let sentinel = os::set_sentinel_cursor();
        let shows = (h.show_cursor(true), h.show_cursor(true));
        assert_eq!(
            shows,
            (0, 0),
            "ShowCursor before a cursor surface reports hidden and changes nothing"
        );
        let bitmap = cursor_bitmap(&h, CURSOR_ARGB);
        assert_eq!(set_cursor(&h, &bitmap), D3D_OK, "SetCursorProperties");
        std::thread::sleep(CURSOR_SETTLE);
        let areas = os::cursor_areas(h.hwnd()).len();
        let current = os::current_cursor();
        assert_eq!(
            (areas, current),
            (0, sentinel),
            "nothing claims the view before the first show: areas, current cursor"
        );
    });
}

/// A shown cursor claims the metal subview with the bitmap, and `cursorUpdate:` makes it current.
#[test]
fn a_shown_cursor_claims_the_metal_subview_with_the_bitmap() {
    in_plain_child("native-cursor-shown", || {
        let h = Harness::new();
        let bitmap = cursor_bitmap(&h, CURSOR_ARGB);
        assert_eq!(set_cursor(&h, &bitmap), D3D_OK, "SetCursorProperties");
        assert_eq!(h.show_cursor(true), 0, "the first show");
        let cursor = wait_for_image(h.hwnd()).expect("a shown cursor claims the view");

        let areas = os::cursor_areas(h.hwnd());
        let on_host = os::layer_area_count(h.hwnd());
        let options = areas.first().map(os::CursorArea::options);
        let expected_options = os::TRACKING_CURSOR_UPDATE
            | os::TRACKING_IN_VISIBLE_RECT
            | os::TRACKING_ACTIVE_IN_ACTIVE_APP;
        assert_eq!(
            (areas.len(), on_host, options),
            (1, 0, Some(expected_options)),
            "a shown cursor claims the metal subview with one cursor-update area: areas, \
             areas on the host view, options"
        );

        let edge = f64::from(CURSOR_SIZE);
        let hot = (f64::from(CURSOR_HOTSPOT.0), f64::from(CURSOR_HOTSPOT.1));
        let scale = os::backing_scale(h.hwnd());
        assert!(
            same_points(cursor.size(), (edge, edge))
                && same_points(cursor.hot_spot(), hot)
                && cursor.pixels_wide() == Some(pixels(edge * scale)),
            "the shown cursor keeps the bitmap's size and hotspot in points: size {:?}, \
             hotspot {:?}, {:?} pixels wide at backing scale {scale}",
            cursor.size(),
            cursor.hot_spot(),
            cursor.pixels_wide()
        );
        assert_eq!(
            cursor.centre_pixel(),
            Some(CURSOR_RGBA),
            "the shown cursor holds the bitmap's pixels as premultiplied RGBA"
        );
        assert_eq!(
            os::send_cursor_update(h.hwnd()),
            Some(cursor.cursor()),
            "cursorUpdate: goes to the shown cursor"
        );
        assert_eq!(
            os::current_cursor(),
            cursor.cursor(),
            "cursorUpdate: makes the shown cursor current"
        );
    });
}

/// A hidden cursor claims the subview with a 1x1 blank, and a repeated hide keeps the area.
#[test]
fn a_hidden_cursor_claims_the_subview_with_a_blank_and_a_repeated_hide_keeps_it() {
    in_plain_child("native-cursor-hidden", || {
        let h = Harness::new();
        let bitmap = cursor_bitmap(&h, CURSOR_ARGB);
        assert_eq!(set_cursor(&h, &bitmap), D3D_OK, "SetCursorProperties");
        assert_eq!(h.show_cursor(true), 0, "the show");
        assert!(wait_for_image(h.hwnd()).is_some(), "the shown cursor");
        assert_eq!(h.show_cursor(false), 1, "the hide");
        let hidden = wait_for(|| os::claimed_cursor(h.hwnd()).filter(is_blank));
        let areas = os::cursor_areas(h.hwnd()).len();
        assert!(
            areas == 1 && hidden.is_some(),
            "a hidden cursor claims the subview with a 1x1 blank: {areas} area(s), blank \
             claimed {}",
            hidden.is_some()
        );
        assert_eq!(h.show_cursor(false), 0, "the repeated hide");
        std::thread::sleep(CURSOR_SETTLE);
        let kept = os::claimed_cursor(h.hwnd());
        assert_eq!(
            kept.as_ref().map(ClaimedCursor::area),
            hidden.as_ref().map(ClaimedCursor::area),
            "a repeated hide keeps the area"
        );
    });
}

/// A show after a hide claims the view with the cursor built before; `ShowCursor` reports the past.
#[test]
fn a_show_after_a_hide_reuses_the_cursor_built_before() {
    in_plain_child("native-cursor-show-again", || {
        let h = Harness::new();
        let bitmap = cursor_bitmap(&h, CURSOR_ARGB);
        assert_eq!(set_cursor(&h, &bitmap), D3D_OK, "SetCursorProperties");
        let first = h.show_cursor(true);
        let shown = wait_for_image(h.hwnd()).expect("the shown cursor");
        let second = h.show_cursor(false);
        assert!(
            wait_for(|| os::claimed_cursor(h.hwnd()).filter(is_blank)).is_some(),
            "the hidden cursor"
        );
        let third = h.show_cursor(false);
        let fourth = h.show_cursor(true);
        let reshown = wait_for_image(h.hwnd());
        assert_eq!(
            reshown.as_ref().map(ClaimedCursor::cursor),
            Some(shown.cursor()),
            "a show after a hide claims the view with the cursor built before"
        );
        assert_eq!(
            (first, second, third, fourth),
            (0, 1, 0, 0),
            "ShowCursor returns the previous state"
        );
    });
}

/// `SetCursorProperties` with another bitmap while shown swaps the one area to a new cursor.
#[test]
fn set_cursor_properties_while_shown_swaps_the_one_area_to_a_new_cursor() {
    in_plain_child("native-cursor-swap", || {
        let h = Harness::new();
        let bitmap = cursor_bitmap(&h, CURSOR_ARGB);
        let second_bitmap = cursor_bitmap(&h, SECOND_CURSOR_ARGB);
        assert_eq!(set_cursor(&h, &bitmap), D3D_OK, "SetCursorProperties");
        assert_eq!(h.show_cursor(true), 0, "the show");
        let before = wait_for_image(h.hwnd()).expect("the shown cursor");
        let hr = set_cursor(&h, &second_bitmap);
        let after = wait_for(|| {
            os::claimed_cursor(h.hwnd()).filter(|claimed| claimed.cursor() != before.cursor())
        });
        let areas = os::cursor_areas(h.hwnd());
        let old_area_gone = areas.iter().all(|area| area.area() != before.area());
        let pixel = after.as_ref().and_then(ClaimedCursor::centre_pixel);
        assert!(
            hr == D3D_OK
                && areas.len() == 1
                && after.is_some()
                && old_area_gone
                && pixel == Some(SECOND_CURSOR_RGBA),
            "SetCursorProperties while shown swaps the one area to a new cursor: hr={hr:#x}, \
             {} area(s), new owner {}, old area gone {old_area_gone}, centre pixel {pixel:x?}",
            areas.len(),
            after.is_some()
        );
    });
}

/// The last `Release` takes the area off the view and puts the arrow up in place of its cursor.
#[test]
fn the_last_release_takes_the_area_off_and_puts_the_arrow_up() {
    in_plain_child("native-cursor-release", || {
        let h = Harness::new();
        let bitmap = cursor_bitmap(&h, CURSOR_ARGB);
        assert_eq!(set_cursor(&h, &bitmap), D3D_OK, "SetCursorProperties");
        drop(bitmap);
        assert_eq!(h.show_cursor(true), 0, "the show");
        let shown = wait_for_image(h.hwnd()).expect("the shown cursor");
        // The claimed cursor becomes current, so the release has a cursor of its own to replace.
        assert_eq!(
            os::send_cursor_update(h.hwnd()),
            Some(shown.cursor()),
            "cursorUpdate:"
        );
        drop(shown);
        let subviews = os::subviews(h.hwnd());
        assert_eq!(h.release_device(), 0, "the last Release");
        let left: usize = subviews.iter().map(os::HeldView::layer_area_count).sum();
        let current = os::current_cursor();
        let arrow = os::arrow_cursor();
        assert_eq!(
            (left, current),
            (0, arrow),
            "the last Release takes the area off and puts the arrow up: areas left, current \
             cursor"
        );
    });
}

/// A tracking area holds its owner weakly: once the owner's last reference goes, it reads `None`.
///
/// The layer drops a departing device's cursors at once and relies on this,
/// so that a `cursorUpdate:` still pending for a removed area reaches no one.
/// It runs in a child of its own: were the owner held unretained instead,
/// the read after the release would touch freed memory and end the process,
/// which then is the child's alone.
#[test]
fn a_tracking_areas_owner_reads_none_once_its_last_reference_is_gone() {
    in_plain_child("native-tracking-area-owner", || {
        let (before, after) = os::tracking_area_owner_reads();
        assert!(
            before && after.is_none(),
            "owner read back before the drop {before}, after {after:x?}"
        );
    });
}

/// A retargeting `Reset` while the cursor is shown moves its area to the new view's subview.
///
/// Each attach builds its own cursors, so the one on the new view is compared
/// with the old by its size, hotspot and pixels, not by identity.
#[test]
fn a_retargeting_reset_while_shown_moves_the_area_with_the_same_cursor() {
    in_plain_child("native-cursor-retarget", || {
        let h = Harness::new();
        let bitmap = cursor_bitmap(&h, CURSOR_ARGB);
        let set = set_cursor(&h, &bitmap);
        let shown = h.show_cursor(true);
        let before = wait_for_image(h.hwnd()).map(|claimed| look(&claimed));
        let old = os::cursor_areas(h.hwnd()).pop();
        let other = os::add_subview(h.hwnd(), SubviewKind::Plain);
        let mut onto_other = windowed_params(other, 64, 64);
        let reset = h.reset_params(&mut onto_other);
        let after = wait_for(|| os::claimed_cursor(other)).map(|claimed| look(&claimed));
        let left_on_old = old.as_ref().map(|old| old.view().layer_area_count());
        let on_other_itself = os::layer_area_count(other);
        assert!(
            (set, shown, reset) == (D3D_OK, 0, D3D_OK)
                && before
                    .as_ref()
                    .is_some_and(|look| look.2 == Some(CURSOR_RGBA))
                && before == after
                && left_on_old == Some(0)
                && on_other_itself == 0,
            "a Reset onto another view while shown moves the area there with the same cursor: \
             set={set:#x}, shown={shown}, reset={reset:#x}, before {before:x?}, after \
             {after:x?}, {left_on_old:?} area(s) left on the old subview, {on_other_itself} on \
             the new view itself"
        );
    });
}

/// The cursor calls and a `Present` after a resize return while the main thread runs nothing.
///
/// The calls are `SetCursorProperties`, `ShowCursor` and `Present`. The
/// `Present` follows the new size without asking the main thread, and the
/// cursor calls queue their work for it without waiting, as when the host's
/// main thread waits for its render thread. The cursor reaches the
/// view once the main thread runs again. The hold ends by itself after
/// [`HOLD_LIMIT`], so a call that waits for the main thread fails the test
/// rather than hanging it.
#[test]
fn cursor_calls_and_a_present_return_while_the_main_thread_runs_nothing() {
    in_drawable_child("native-cursor-main-held", || {
        let h = Harness::create(&HarnessConfig {
            behavior_flags: D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED,
            ..HarnessConfig::default()
        });
        let before = os::view_pixels(h.hwnd());
        render_checks(&h, before);
        let lines = await_acquired_drawables(h.hwnd(), 1);
        assert_eq!(
            lines.len(),
            1,
            "the first Present acquired a drawable: {lines:?}"
        );
        resize_window(h.hwnd(), before.0 + 80, before.1 + 60);
        let expected = os::view_pixels(h.hwnd());
        assert_ne!(expected, before, "the view changed size before the Present");
        let bitmap = h.create_offscreen_plain_surface(
            CURSOR_SIZE,
            CURSOR_SIZE,
            D3DFMT_A8R8G8B8,
            D3DPOOL_SCRATCH,
        );

        let hold = os::hold_main_thread(HOLD_LIMIT);
        let calls = (set_cursor(&h, &bitmap), h.show_cursor(true), h.present());
        let size = back_buffer_size(&h);
        let still_held = hold.release();
        assert!(
            calls == (D3D_OK, 0, D3D_OK) && size == expected && still_held,
            "SetCursorProperties, ShowCursor and a Present after a resize return while the main \
             thread runs nothing: {calls:x?}, back buffer {size:?}, view {expected:?}, main \
             thread still held when they returned {still_held}"
        );
        let lines = await_acquired_drawables(h.hwnd(), 2);
        assert_eq!(lines.len(), 2, "the Present acquired a drawable: {lines:?}");
        let edge = f64::from(CURSOR_SIZE);
        let claimed = wait_for(|| os::claimed_cursor(h.hwnd())).map(|claimed| claimed.size());
        assert!(
            claimed.is_some_and(|size| same_points(size, (edge, edge))),
            "the cursor shown while the main thread was held claims the view once it runs: \
             size {claimed:?}"
        );
    });
}

/// A [`CURSOR_SIZE`] square A8R8G8B8 bitmap with every texel `argb`.
fn cursor_bitmap(h: &Harness, argb: u32) -> Surface<'_> {
    let bitmap = h.create_offscreen_plain_surface(
        CURSOR_SIZE,
        CURSOR_SIZE,
        D3DFMT_A8R8G8B8,
        D3DPOOL_SCRATCH,
    );
    let side = usize::try_from(CURSOR_SIZE).expect("the cursor size fits usize");
    bitmap
        .lock_rect(0)
        .write_u32_rect(side, side, &vec![argb; side * side]);
    bitmap
}

/// `SetCursorProperties` with `bitmap` and its hotspot at [`CURSOR_HOTSPOT`].
fn set_cursor(h: &Harness, bitmap: &Surface<'_>) -> i32 {
    h.set_cursor_properties_hr(CURSOR_HOTSPOT.0, CURSOR_HOTSPOT.1, bitmap)
}

/// Ask `probe` every few milliseconds until it answers, for [`CURSOR_WAIT`] at most.
fn wait_for<T>(mut probe: impl FnMut() -> Option<T>) -> Option<T> {
    let started = Instant::now();
    loop {
        if let Some(found) = probe() {
            return Some(found);
        }
        if started.elapsed() >= CURSOR_WAIT {
            return None;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The cursor claiming the view at `view` once it shows an image rather than the blank.
fn wait_for_image(view: usize) -> Option<ClaimedCursor> {
    wait_for(|| os::claimed_cursor(view).filter(|claimed| !is_blank(claimed)))
}

/// Whether a claimed cursor is the 1x1 blank a hidden cursor shows.
fn is_blank(claimed: &ClaimedCursor) -> bool {
    same_points(claimed.size(), (1.0, 1.0)) && claimed.pixels_wide() == Some(1)
}

/// A claimed cursor's size and hotspot in points by their bits, its pixel width and centre pixel.
fn look(claimed: &ClaimedCursor) -> ([u64; 4], Option<isize>, Option<[u8; 4]>) {
    let (width, height) = claimed.size();
    let (x, y) = claimed.hot_spot();
    (
        [width.to_bits(), height.to_bits(), x.to_bits(), y.to_bits()],
        claimed.pixels_wide(),
        claimed.centre_pixel(),
    )
}

/// Whether two sizes or points in points are the same, bit for bit.
const fn same_points(a: (f64, f64), b: (f64, f64)) -> bool {
    a.0.to_bits() == b.0.to_bits() && a.1.to_bits() == b.1.to_bits()
}

/// An extent in points times a backing scale, as the whole pixels a bitmap of it has.
fn pixels(extent: f64) -> isize {
    format!("{:.0}", extent.max(0.0)).parse().unwrap_or(0)
}
