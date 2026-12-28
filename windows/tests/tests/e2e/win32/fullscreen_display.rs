//! A fullscreen window that an application moves off the screen stays displayed.
//!
//! Fallout 3 moves its window, once it is back from minimised, to a rect
//! whose top and bottom are swapped, which user32 makes a window of no height
//! below the screen. Wine takes such a window off the screen unless the
//! device has named the rect it presents to. Processing the window's
//! messages gives it the monitor's rect back, which `device.rs` tests; here
//! none is processed after the move, so only the named rect keeps the window
//! there.

use mtld3d_tests::{
    Harness, HarnessConfig,
    os::{HarnessWin32, screen_size, set_window_pos},
};
use mtld3d_types::D3D_OK;

use crate::{
    device::{logged_lines, run_in_private_log_child, running_as},
    win32::device::fullscreen_params,
};

/// The name the workload child runs under.
const CHILD_NAME: &str = "fullscreen-display.exe";

/// The child's log filter: unix info records and the per-drawable `presented:` lines.
const LOG_FILTER: &str = "warn,mtld3d::unix=info,mtld3d::unix::present=trace";

/// The line the presented-cadence probe writes for each displayed drawable after the first.
const DISPLAYED: &str = "presented: seq=";

/// The mark of the unix lines on a window's occlusion.
const OCCLUSION: &str = "(occluded ";

/// Presents before the move, and after it before the counted ones.
const SETTLE: u32 = 30;

/// Presents whose drawables are counted.
const PRESENTS: u32 = 60;

#[test]
fn a_fullscreen_window_moved_off_the_screen_stays_displayed() {
    if running_as(CHILD_NAME) {
        workload();
        return;
    }
    // The child's own harness takes the turn on the display that the
    // fullscreen tests of every process wait for.
    run_in_private_log_child(CHILD_NAME, LOG_FILTER);
}

/// Present `count` frames without processing a window message.
fn present(h: &Harness, count: u32) {
    for _ in 0..count {
        assert_eq!(h.clear_target(0xFF20_4060), D3D_OK);
        assert_eq!(h.present(), D3D_OK);
    }
}

/// Present into a shown fullscreen window, move it off the screen, and present again.
///
/// The presents before the move say whether this session shows windows at
/// all: behind a locked screen, or on a display that shows none, there is
/// nothing to compare with, so the test notes that and ends.
fn workload() {
    let h = Harness::create(&HarnessConfig {
        visible: true,
        ..HarnessConfig::default()
    });
    h.hold_display_mode();
    let (width, height) = screen_size();
    let mut pp = fullscreen_params(h.hwnd(), width, height);
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "fullscreen Reset");
    assert!(h.foreground(), "the window takes the foreground");
    assert!(h.pump(), "no WM_QUIT expected");
    present(&h, SETTLE);
    if logged_lines(DISPLAYED).is_empty() {
        eprintln!(
            "a_fullscreen_window_moved_off_the_screen_stays_displayed: a shown window displayed \
             none of its presents (a locked screen, or a display that shows no window); skipped"
        );
        return;
    }

    let (cx, cy) = (
        i32::try_from(width).expect("a screen width fits i32"),
        i32::try_from(height).expect("a screen height fits i32"),
    );
    set_window_pos(h.hwnd(), 0, cy, cx, -cy);
    let rect = h.window_rect();
    assert_eq!(rect.top, rect.bottom, "the window has no height: {rect:?}");
    present(&h, SETTLE);
    let before = logged_lines(DISPLAYED).len();
    present(&h, PRESENTS);
    let displayed = logged_lines(DISPLAYED).len() - before;
    let wanted = usize::try_from(PRESENTS / 2).expect("a present count fits usize");
    assert!(
        displayed >= wanted,
        "the moved window displayed {displayed} of its {PRESENTS} presents; its occlusion: {:#?}",
        logged_lines(OCCLUSION),
    );
}
