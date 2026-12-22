//! `SetCursorPosition`: who moves, the pointer or a cursor drawn apart from it.
//!
//! A fullscreen game that hides the Win32 cursor, leaves the D3D cursor shown
//! and positions it gets that cursor from the overlay, at the game's position
//! and with the pointer left alone. The thread cursor tells it here: a blank
//! handle stands in for the bitmap's while the overlay draws. Every other
//! state moves the pointer. Which state and position reach the overlay is
//! read from the layer's log, in a process of its own.
//!
//! The pointer and the activation are the session's, so every test here holds
//! the display mode, which one test has at a time.

use mtld3d_tests::{
    Harness, HarnessConfig, WindowStyle, create_window, destroy_window,
    os::{
        HarnessWin32, cursor_is_live, foreground_window, move_pointer, pointer_position,
        show_win32_cursor,
    },
};
use mtld3d_types::{
    D3D_OK, D3DFMT_A8R8G8B8, D3DFMT_X8R8G8B8, D3DPOOL_SCRATCH, D3DPRESENT_PARAMETERS,
    D3DSWAPEFFECT_DISCARD,
};

use crate::device::{await_logged_lines, logged_lines, run_in_private_log_child_with, running_as};

/// Where the game in these tests keeps the pointer.
const PARKED: (i32, i32) = (320, 240);

/// The name the workload child of the overlay test runs under.
const OVERLAY_CHILD_NAME: &str = "cursor-placement.exe";

/// The filter of that child: every state the device sends the overlay is a debug line.
const OVERLAY_LOG_FILTER: &str = "warn,mtld3d::d3d9::cursor=debug";

/// What the debug line of each state sent to the overlay starts with.
const OVERLAY_STATE: &str = "SetCursorOverlay: ";

/// The Win32 cursor hidden through its display count, until the drop shows it again.
struct Win32Hide;

impl Win32Hide {
    /// `ShowCursor(FALSE)` on a thread that shows its cursor.
    fn new() -> Self {
        assert_eq!(show_win32_cursor(false), -1, "the hide of a shown cursor");
        Self
    }
}

impl Drop for Win32Hide {
    fn drop(&mut self) {
        assert_eq!(show_win32_cursor(true), 0, "the show that ends the hide");
    }
}

/// A fullscreen foreground device with `entries` as its configuration.
fn fullscreen(entries: &'static str) -> Harness {
    let h = Harness::create(&HarnessConfig {
        windowed: 0,
        config_entries: entries,
        ..HarnessConfig::default()
    });
    assert!(h.foreground(), "the device window takes the foreground");
    h
}

/// Set a `side`x`side` cursor on `h`.
fn set_cursor_of(h: &Harness, side: u32) {
    let bitmap = h.create_offscreen_plain_surface(side, side, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
    assert_eq!(h.set_cursor_properties_hr(0, 0, &bitmap), D3D_OK);
}

/// Set a `side`x`side` cursor on `h` and show it; the HCURSOR the device realized for it.
fn show_cursor_of(h: &Harness, side: u32) -> usize {
    set_cursor_of(h, side);
    assert_eq!(h.show_cursor(true), 0, "the cursor starts hidden");
    let ours = h.thread_cursor();
    assert_ne!(ours, 0, "ShowCursor(TRUE) realizes the device's HCURSOR");
    ours
}

/// Put the pointer back in the middle, then the cursor at `x`, `y`; where the pointer is then.
fn position(h: &Harness, x: i32, y: i32) -> (i32, i32) {
    move_pointer(PARKED.0, PARKED.1);
    h.set_cursor_position(x, y);
    pointer_position()
}

/// Place the shown cursor under a Win32 hide; the blank HCURSOR the device then realizes.
fn place(h: &Harness, ours: usize) -> usize {
    assert_eq!(position(h, 100, 80), PARKED, "the pointer stays parked");
    let blank = h.thread_cursor();
    assert_ne!(blank, ours, "the overlay draws the bitmap");
    assert!(cursor_is_live(blank), "a blank HCURSOR stands in for it");
    blank
}

#[test]
fn a_cursor_positioned_under_a_win32_hide_leaves_the_pointer_parked() {
    for side in [32, 64] {
        let h = fullscreen("cursor.software=false");
        let ours = show_cursor_of(&h, side);
        let hide = Win32Hide::new();
        // No Present since the hide: the first position already acts on it.
        let blank = place(&h, ours);
        for step in 0..4 {
            assert_eq!(h.present(), D3D_OK);
            assert_eq!(position(&h, 110 + step, 90), PARKED, "{side}x{side}");
            assert_eq!(h.thread_cursor(), blank);
        }
        // Parked outside the picture, as a game does to put its cursor away.
        assert_eq!(position(&h, -200, 900), PARKED);

        set_cursor_of(&h, 16);
        assert_eq!(h.thread_cursor(), blank, "another bitmap stays placed");
        assert_eq!(position(&h, 210, 100), PARKED);

        assert_eq!(h.release_device(), 0);
        assert!(!cursor_is_live(blank), "the release destroys the blank");
        assert!(!cursor_is_live(ours), "and the bitmap's HCURSOR");
        drop(hide);
    }
}

#[test]
fn the_overlay_draws_the_cursor_only_where_the_game_positions_it() {
    if running_as(OVERLAY_CHILD_NAME) {
        overlay_workload();
        return;
    }
    run_in_private_log_child_with(
        OVERLAY_CHILD_NAME,
        OVERLAY_LOG_FILTER,
        "cursor.software=false",
    );
}

/// Hide the Win32 cursor over a shown D3D one, present, position it, then end it every way.
fn overlay_workload() {
    let mut ended = 0;
    for side in [32, 64] {
        let mut placed = logged_lines("HAS_POSITION").len();
        let h = fullscreen("");
        show_cursor_of(&h, side);
        let hide = Win32Hide::new();
        for _ in 0..3 {
            assert_eq!(h.present(), D3D_OK);
        }
        for (x, y) in [(100, 80), (104, 82)] {
            assert_eq!(position(&h, x, y), PARKED);
            placed += 1;
            let lines = await_logged_lines("HAS_POSITION", placed);
            let last = &lines[placed - 1];
            assert!(
                last.contains(&format!("at=({x},{y}) in 640x480")) && last.contains("VISIBLE"),
                "the {side}x{side} sprite goes to the game's position: {last}"
            );
        }
        // Until the game positioned the cursor every state said that the
        // overlay draws nothing.
        for line in logged_lines(OVERLAY_STATE) {
            assert!(
                line.contains("HAS_POSITION") || line.contains("HARDWARE"),
                "an unpositioned cursor under a Win32 hide is not drawn: {line}"
            );
        }
        drop(hide);
        assert_eq!(position(&h, 150, 90), (150, 90));
        assert_overlay_told_first(&mut ended);

        let hide = Win32Hide::new();
        assert_eq!(position(&h, 100, 80), PARKED);
        drop(hide);
        assert_eq!(h.present(), D3D_OK);
        assert_overlay_told_first(&mut ended);

        let hide = Win32Hide::new();
        assert_eq!(position(&h, 100, 80), PARKED);
        assert_eq!(h.show_cursor(false), 1);
        assert_overlay_told_first(&mut ended);

        assert_eq!(h.show_cursor(true), 0);
        assert_eq!(position(&h, 100, 80), PARKED);
        assert_eq!(h.reset(640, 480), D3D_OK);
        assert_overlay_told_first(&mut ended);
        drop(hide);
    }
}

/// The overlay learned of the end of a placement before the bitmap's image was realized.
///
/// `ended` counts the placements ended so far.
fn assert_overlay_told_first(ended: &mut usize) {
    *ended += 1;
    await_logged_lines("the cursor follows the pointer again", *ended);
    let lines = logged_lines("mtld3d::d3d9::cursor");
    let rebuilt = lines
        .iter()
        .rposition(|line| line.contains("cursor image rebuilt"))
        .expect("the end of a placement rebuilds the bitmap's image");
    let state = lines[..rebuilt]
        .iter()
        .rfind(|line| line.contains(OVERLAY_STATE))
        .expect("the overlay was sent its state");
    assert!(
        state.contains("HARDWARE"),
        "the overlay still placed the cursor when its image came back: {state}"
    );
}

#[test]
fn a_win32_hide_with_no_d3d_cursor_to_draw_moves_the_pointer() {
    let h = fullscreen("cursor.software=false");
    let hide = Win32Hide::new();
    assert_eq!(h.present(), D3D_OK);
    assert_eq!(position(&h, 100, 80), (100, 80), "no bitmap");

    set_cursor_of(&h, 64);
    assert_eq!(h.present(), D3D_OK);
    assert_eq!(position(&h, 110, 80), (110, 80), "a bitmap never shown");

    assert_eq!(h.show_cursor(true), 0);
    let ours = h.thread_cursor();
    let blank = place(&h, ours);
    assert_eq!(h.show_cursor(false), 1);
    assert_eq!(h.thread_cursor(), 0, "a D3D hide clears the thread cursor");
    assert_eq!(h.show_cursor(true), 0);
    assert_eq!(
        h.thread_cursor(),
        ours,
        "a show leaves the cursor with the pointer until the game positions it"
    );

    assert_eq!(place(&h, ours), blank);
    assert_eq!(h.show_cursor(false), 1);
    assert_eq!(position(&h, 120, 80), (120, 80), "a D3D cursor hidden");
    drop(hide);
}

#[test]
fn a_windowed_cursor_under_a_win32_hide_moves_the_pointer() {
    let h = Harness::create(&HarnessConfig {
        visible: true,
        config_entries: "cursor.software=false",
        ..HarnessConfig::default()
    });
    h.hold_display_mode();
    assert!(h.foreground(), "the device window takes the foreground");
    let ours = show_cursor_of(&h, 64);
    let hide = Win32Hide::new();
    for x in [100, 110, 120] {
        assert_eq!(h.present(), D3D_OK);
        assert_eq!(position(&h, x, 80), (x, 80));
    }
    assert_eq!(h.thread_cursor(), ours);
    drop(hide);
}

#[test]
fn a_reset_ends_the_placement() {
    let h = fullscreen("cursor.software=false");
    let ours = show_cursor_of(&h, 64);
    let hide = Win32Hide::new();
    let blank = place(&h, ours);

    let mut pp = D3DPRESENT_PARAMETERS {
        back_buffer_width: 640,
        back_buffer_height: 480,
        back_buffer_format: D3DFMT_X8R8G8B8,
        back_buffer_count: 1,
        multi_sample_type: 0,
        multi_sample_quality: 0,
        swap_effect: D3DSWAPEFFECT_DISCARD,
        device_window: h.hwnd(),
        windowed: 0,
        enable_auto_depth_stencil: 0,
        auto_depth_stencil_format: 0,
        flags: 0,
        full_screen_refresh_rate_in_hz: 0,
        presentation_interval: 0,
    };
    assert_eq!(h.reset_params(&mut pp), D3D_OK);
    assert_eq!(h.thread_cursor(), ours, "the bitmap's HCURSOR is back");
    assert_eq!(place(&h, ours), blank, "the next position places it again");

    assert_eq!(h.reset(640, 480), D3D_OK);
    assert_eq!(h.thread_cursor(), ours);
    assert_eq!(position(&h, 150, 90), (150, 90), "a windowed position");
    assert_eq!(h.thread_cursor(), ours);
    drop(hide);
}

#[test]
fn a_win32_show_ends_the_placement() {
    let h = fullscreen("cursor.software=false");
    let ours = show_cursor_of(&h, 64);

    let hide = Win32Hide::new();
    let blank = place(&h, ours);
    assert_eq!(h.present(), D3D_OK);
    drop(hide);
    // No Present since the show: the first position already acts on it.
    assert_eq!(position(&h, 150, 90), (150, 90));
    assert_eq!(h.thread_cursor(), ours);

    let hide = Win32Hide::new();
    assert_eq!(place(&h, ours), blank);
    drop(hide);
    assert_eq!(h.present(), D3D_OK);
    assert_eq!(
        h.thread_cursor(),
        ours,
        "a Present gives the cursor back to a game that stopped positioning it"
    );
}

#[test]
fn a_thread_without_a_cursor_image_is_not_a_win32_hide() {
    let h = fullscreen("cursor.software=false");
    show_cursor_of(&h, 64);
    h.set_thread_cursor(0);
    assert_eq!(h.present(), D3D_OK);
    assert_eq!(position(&h, 100, 80), (100, 80));
}

#[test]
fn a_placed_cursor_outlives_the_foreground() {
    let h = fullscreen("cursor.software=false");
    let ours = show_cursor_of(&h, 64);
    let hide = Win32Hide::new();
    let blank = place(&h, ours);

    let other = create_window(320, 240, true, &WindowStyle::Framed);
    assert!(foreground_window(other), "another window of the game");
    assert_eq!(h.present(), D3D_OK);
    assert_eq!(position(&h, 104, 82), PARKED);
    assert_eq!(h.thread_cursor(), blank);
    destroy_window(other);
    drop(hide);
}

#[test]
fn the_software_cursor_is_placed_by_the_same_rule() {
    let h = fullscreen("cursor.software=true");
    let blank = show_cursor_of(&h, 64);
    assert_eq!(position(&h, 100, 80), (100, 80));
    let hide = Win32Hide::new();
    assert_eq!(position(&h, 104, 82), PARKED);
    assert_eq!(h.thread_cursor(), blank);
    drop(hide);
    assert_eq!(position(&h, 150, 90), (150, 90));
    assert_eq!(h.thread_cursor(), blank);
}
