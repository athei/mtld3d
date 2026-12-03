//! The same-size `Reset` test that needs a fullscreen device.

use mtld3d_tests::os::{enumerate_display_sizes, fullscreen_harness};

use crate::same_size_reset::{Made, Scenario, run};

/// The fullscreen form, whose same-size `Reset` also re-applies the fullscreen window.
#[test]
fn a_fullscreen_same_size_reset_keeps_the_replacement_at_full_size() {
    // A fullscreen `Reset` sets the mode through user32, which accepts only a
    // mode the display lists; on a single-mode display the request takes the
    // non-mode path, which `device.rs` tests, and there is nothing to measure.
    if !enumerate_display_sizes().contains(&(640, 480)) {
        return;
    }
    let h = fullscreen_harness(640, 480);
    run(&h, &Scenario::managed(Made::BeforeReset));
}
