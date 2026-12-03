//! The window lifecycle test that needs a `WM_QUIT` posted to the thread's queue.

use mtld3d_tests::{Harness, assert_pixel_eq, os::post_quit_message};

/// A quit posted before a harness is dropped still ends the next pump on that thread.
///
/// The window destruction takes back only the quit it posted itself, so a
/// quit that was already pending reaches the next harness's pump, which
/// removes it, and the frame after that renders.
#[test]
fn a_quit_pending_before_a_harness_drop_reaches_the_next_pump() {
    const GREEN: u32 = 0xFF00_FF00;

    let first = Harness::new();
    post_quit_message();
    drop(first);

    let second = Harness::new();
    assert!(!second.pump(), "the pending quit reaches the pump");
    second.render_once(GREEN, |_| {});
    assert_pixel_eq(
        second.read_pixel(1, 1),
        GREEN,
        "second harness after the quit",
    );
}
