//! A native device's view outliving the device: a second device on the same view.
//!
//! The view a released device presented into takes a new device, which
//! takes the view's size, renders, reads back and presents there.

use mtld3d_tests::{Harness, HarnessConfig, WindowStyle, create_window, destroy_window, os};
use mtld3d_types::D3D_OK;

use super::{in_drawable_child, render_checks};
use crate::device::await_acquired_drawables;

/// A device recreated on the view a released one presented into renders and presents there.
#[test]
fn a_device_recreated_on_the_same_view_renders() {
    in_drawable_child("native-recreated-on-view", || {
        let window = create_window(640, 480, false, &WindowStyle::Borderless);
        let on_view = || {
            Harness::create(&HarnessConfig {
                width: 0,
                height: 0,
                device_window: window,
                ..HarnessConfig::default()
            })
        };
        let first = on_view();
        assert_eq!(first.reset(320, 240), D3D_OK, "the first device's Reset");
        assert_eq!(first.present(), D3D_OK, "the first device's Present");
        drop(first);
        let again = on_view();
        render_checks(&again, os::view_pixels(window));
        let lines = await_acquired_drawables(window, 2);
        assert_eq!(
            lines.len(),
            2,
            "both devices' presents acquired a drawable: {lines:?}"
        );
        drop(again);
        destroy_window(window);
    });
}
