//! Unit tests for the clauses of a fullscreen transition's log line.
//!
//! The lines are what a user's log says about an alt-tab or a mode change,
//! so each clause is pinned as rendered: the leave reasons, a rect with its
//! origin (on a monitor left of the primary too), every window placement and
//! the session mode with and without a refresh rate.

use super::{LeaveReason, RectLabel, SessionMode, WindowPlacement};
use crate::display_mode::ModeRequest;

#[test]
fn every_leave_reason_has_its_name() {
    assert_eq!(LeaveReason::WindowedReset.to_string(), "windowed Reset");
    assert_eq!(
        LeaveReason::ProvisionalWindowedReset.to_string(),
        "windowed Reset, provisional until its client area is checked"
    );
    assert_eq!(LeaveReason::Release.to_string(), "device release");
    assert_eq!(
        LeaveReason::HeldByTexturesOnly.to_string(),
        "device released, held by managed textures only"
    );
    assert_eq!(LeaveReason::FailedCreate.to_string(), "failed CreateDevice");
}

#[test]
fn a_rect_renders_its_size_and_origin() {
    assert_eq!(
        RectLabel::new(0, 0, 1728, 1117).to_string(),
        "1728x1117 at (0, 0)"
    );
    assert_eq!(
        RectLabel::new(-1728, 40, 0, 1157).to_string(),
        "1728x1117 at (-1728, 40)"
    );
}

#[test]
fn every_window_placement_says_where_the_window_went() {
    assert_eq!(
        WindowPlacement::Placed(RectLabel::new(0, 0, 1280, 720)).to_string(),
        "window 1280x720 at (0, 0)"
    );
    assert_eq!(
        WindowPlacement::AlreadyPlaced(RectLabel::new(0, 0, 1280, 720)).to_string(),
        "window 1280x720 at (0, 0) already in place"
    );
    assert_eq!(
        WindowPlacement::NoMonitor.to_string(),
        "window not moved, the monitor rect is unreadable"
    );
    assert_eq!(
        WindowPlacement::AppOwned.to_string(),
        "window left to the app (D3DCREATE_NOWINDOWCHANGES)"
    );
    assert_eq!(
        WindowPlacement::Gone.to_string(),
        "window already destroyed"
    );
    assert_eq!(
        WindowPlacement::Unmoved.to_string(),
        "window not moved, its windowed rect was never read"
    );
}

#[test]
fn the_session_mode_names_the_mode_or_its_absence() {
    let mode = ModeRequest {
        width: 1280,
        height: 720,
        refresh_hz: 60,
    };
    assert_eq!(
        SessionMode::new(Some(mode)).to_string(),
        "session display mode 1280x720@60Hz"
    );
    assert_eq!(
        SessionMode::new(None).to_string(),
        "no session display mode"
    );
}

#[test]
fn an_extended_leave_says_the_window_kept_its_rect_and_which_visibility_it_got_back() {
    assert_eq!(
        WindowPlacement::KeptFullscreen {
            shown: true,
            put_back: None
        }
        .to_string(),
        "window kept at its fullscreen rect, shown as before fullscreen"
    );
    assert_eq!(
        WindowPlacement::KeptFullscreen {
            shown: false,
            put_back: None
        }
        .to_string(),
        "window kept at its fullscreen rect, hidden again as before fullscreen"
    );
}

#[test]
fn an_extended_leave_names_a_move_it_undid_and_one_the_application_kept() {
    assert_eq!(
        WindowPlacement::KeptFullscreen {
            shown: false,
            put_back: Some(RectLabel::new(0, 66, 640, 546))
        }
        .to_string(),
        "window kept at its fullscreen rect, put back from 640x480 at (0, 66) where the mode \
         restore moved it, hidden again as before fullscreen"
    );
    assert_eq!(
        WindowPlacement::KeptAppMove { shown: true }.to_string(),
        "window left where the application moved it during the mode restore, shown as before \
         fullscreen"
    );
}
