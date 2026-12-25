//! The Ctrl+Shift+P chord that dumps the next three frames into the log.

use mtld3d_tests::{Harness, os::hold_thread_keys};

use crate::device::{await_logged_lines, logged_lines, run_in_private_log_child, running_as};

/// The name the workload child runs under.
const CHILD_NAME: &str = "capture-chord.exe";

/// The virtual-key codes of the chord: Shift, Control and P.
const CHORD: [u8; 3] = [0x10, 0x11, 0x50];

/// What the dump logs at the start of each of its frames.
const FRAME_START: &str = "[dump] frame start";

/// A chord held in the presenting thread's key state dumps three frames, once per press.
///
/// The state is this thread's own, so no other test sees the chord, and a
/// `Present` that read the keyboard with `GetAsyncKeyState` would not either.
#[test]
fn a_chord_the_presenting_thread_holds_dumps_three_frames() {
    if !running_as(CHILD_NAME) {
        run_in_private_log_child(CHILD_NAME, "warn,mtld3d::d3d9=info");
        return;
    }
    let h = Harness::new();
    h.render_once(0xFF00_FF00, |_| {});
    assert!(logged_lines(FRAME_START).is_empty(), "no chord, no dump");
    for press in 1..=2 {
        hold_thread_keys(&CHORD, true);
        for _ in 0..8 {
            h.render_once(0xFF00_FF00, |_| {});
        }
        hold_thread_keys(&CHORD, false);
        h.render_once(0xFF00_FF00, |_| {});
        let logged = await_logged_lines(FRAME_START, 3 * press);
        assert_eq!(logged.len(), 3 * press, "three frames per press");
    }
}
