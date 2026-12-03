//! The threads a native device runs on: a test thread, or the main thread itself.
//!
//! Every test runs on a thread of its own while the main thread runs the
//! application's event loop, which serves the layer's synchronous hops: a
//! device made, cleared, read back and presented there works. A device whose
//! whole life runs on the main thread works too, the layer's hops running in
//! place. Both count the drawable their present acquired, in a child process
//! of their own; a failed assertion on the main thread ends that child, and
//! its test fails in the suite's process.

use mtld3d_tests::{Harness, HarnessConfig, os};
use mtld3d_types::D3D_OK;

use super::{CLEAR_COLOR, back_buffer_texel, in_drawable_child};
use crate::device::await_acquired_drawables;

/// The back-buffer size of the devices here, in pixels.
const SIZE: u32 = 64;

/// A device made, cleared, read back and presented on a test thread while the main thread serves.
#[test]
fn a_device_on_a_test_thread_renders_while_the_main_thread_serves() {
    in_drawable_child("native-test-thread-device", || {
        assert!(!os::is_main_thread(), "a test runs off the main thread");
        let h = small_device();
        let outcome = render(&h);
        assert_eq!(
            outcome,
            (D3D_OK, CLEAR_COLOR, D3D_OK),
            "Clear, the texel read back, Present"
        );
        let lines = await_acquired_drawables(h.hwnd(), 1);
        assert_eq!(lines.len(), 1, "the Present acquired a drawable: {lines:?}");
    });
}

/// A device whose whole life, window included, runs on the main thread renders and presents.
#[test]
fn a_device_built_wholly_on_the_main_thread_renders() {
    in_drawable_child("native-main-thread-device", || {
        let (on_main, view, outcome) = os::run_on_main(|| {
            let h = small_device();
            (os::is_main_thread(), h.hwnd(), render(&h))
        });
        assert!(on_main, "the device lived on the main thread");
        assert_eq!(
            outcome,
            (D3D_OK, CLEAR_COLOR, D3D_OK),
            "Clear, the texel read back, Present"
        );
        let lines = await_acquired_drawables(view, 1);
        assert_eq!(lines.len(), 1, "the Present acquired a drawable: {lines:?}");
    });
}

/// A [`SIZE`] square device on a window of its own.
fn small_device() -> Harness {
    Harness::create(&HarnessConfig {
        width: SIZE,
        height: SIZE,
        ..HarnessConfig::default()
    })
}

/// Clear to [`CLEAR_COLOR`], read the first texel back and present: each call's answer.
fn render(h: &Harness) -> (i32, u32, i32) {
    let cleared = h.clear_target(0xFF00_0000 | CLEAR_COLOR);
    let texel = back_buffer_texel(h, 0, 0);
    (cleared, texel, h.present())
}
