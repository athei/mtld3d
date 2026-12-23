//! `mtld3d_set_max_fps`: the frame limit of a running device.
//!
//! The changes are counted out of the process log, one `re-paced` line for
//! each the layer was handed, so each test runs in a child process of its
//! own. No test measures a rate: `unshown_pacing.rs` covers the pace a limit
//! keeps.

use core::ffi::c_void;

use mtld3d_tests::{
    Harness, HarnessConfig, WindowStyle, create_window, deref_vtbl, destroy_window, os,
};
use mtld3d_types::{
    D3D_OK, D3DERR_INVALIDCALL, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED, D3DPRESENT_INTERVAL_IMMEDIATE,
    D3DPRESENT_INTERVAL_ONE, IDirect3DDevice8Vtbl, IUnknownVtbl8,
};

use super::{in_drawable_child, in_plain_child};
use crate::{
    d3d8::Device8,
    device::{await_acquired_drawables, await_repacings, logged_lines, windowed_params},
};

/// `mtld3d_set_max_fps(device, hz)` on a device the test holds, or on what it expects refused.
fn set_max_fps(device: *mut c_void, hz: u32) -> i32 {
    // SAFETY: every caller passes null or a live COM object, on the one
    // thread that uses it.
    unsafe { os::set_max_fps(device, hz) }
}

/// A device presenting `IMMEDIATE` under `present.maxFps = max_fps`.
fn capped_device(max_fps: &'static str) -> Harness {
    Harness::create(&HarnessConfig {
        presentation_interval: D3DPRESENT_INTERVAL_IMMEDIATE,
        config_entries: max_fps,
        ..HarnessConfig::default()
    })
}

/// Set `hz` on `h`, present, and wait until the layer was handed exactly `expected` so far.
///
/// `expected` gains the entry `hz` makes on a device presenting `vsync`.
fn expect_limit(h: &Harness, hz: u32, vsync: &str, expected: &mut Vec<(String, u32, u32)>) {
    assert_eq!(set_max_fps(h.device(), hz), D3D_OK, "{hz} Hz");
    assert_eq!(h.present(), D3D_OK, "the present after {hz} Hz");
    expected.push((vsync.to_owned(), hz, 0));
    await_repacings(expected);
}

/// Set the limit `hz` that `h` has already and present, which hands the layer nothing.
///
/// The next [`expect_limit`] fails on a line this made.
fn repeat_limit(h: &Harness, hz: u32) {
    assert_eq!(set_max_fps(h.device(), hz), D3D_OK, "{hz} Hz again");
    assert_eq!(h.present(), D3D_OK, "the present after {hz} Hz again");
}

/// Each new limit reaches the layer with the next `Present`, once.
///
/// The device starts at `present.maxFps`, a second one after it as well. The
/// limit it has already, and one replaced before a `Present`, hand the layer
/// nothing. Null, a surface and the factory are refused and change nothing.
#[test]
fn a_new_limit_reaches_the_layer_with_the_next_present() {
    in_plain_child("native-frame-limit", || {
        let h = capped_device("present.maxFps=40");
        let mut expected = Vec::new();
        repeat_limit(&h, 40);
        expect_limit(&h, 60, "off", &mut expected);
        repeat_limit(&h, 60);

        assert_eq!(set_max_fps(h.device(), 30), D3D_OK, "30 Hz");
        repeat_limit(&h, 60);

        let surface = h.back_buffer(0);
        for refused in [core::ptr::null_mut(), surface.as_ptr(), h.factory()] {
            assert_eq!(
                set_max_fps(refused, 20),
                D3DERR_INVALIDCALL,
                "{refused:p} is no device"
            );
        }
        drop(surface);
        repeat_limit(&h, 60);
        expect_limit(&h, 0, "off", &mut expected);

        let second = capped_device("present.maxFps=40");
        repeat_limit(&second, 40);
        expect_limit(&second, 50, "off", &mut expected);
    });
}

/// A `Reset` keeps the limit that was set, no limit included, and so does a move to another view.
#[test]
fn a_reset_keeps_the_limit() {
    in_plain_child("native-frame-limit-reset", || {
        let h = capped_device("present.maxFps=40");
        let view = create_window(640, 480, false, &WindowStyle::Borderless);
        let reset = |window: usize, interval: u32| {
            let mut pp = windowed_params(window, 640, 480);
            pp.presentation_interval = interval;
            assert_eq!(h.reset_params(&mut pp), D3D_OK, "Reset to {interval:#x}");
            assert_eq!(h.present(), D3D_OK, "the present after the Reset");
        };
        let mut expected = Vec::new();
        expect_limit(&h, 30, "off", &mut expected);
        reset(h.hwnd(), D3DPRESENT_INTERVAL_ONE);
        expected.push(("on".to_owned(), 30, 0));
        await_repacings(&expected);

        expect_limit(&h, 0, "on", &mut expected);
        reset(h.hwnd(), D3DPRESENT_INTERVAL_IMMEDIATE);
        expected.push(("off".to_owned(), 0, 0));
        await_repacings(&expected);

        expect_limit(&h, 25, "off", &mut expected);
        reset(view, D3DPRESENT_INTERVAL_IMMEDIATE);
        repeat_limit(&h, 25);
        expect_limit(&h, 35, "off", &mut expected);
        drop(h);
        destroy_window(view);
    });
}

/// The frame after a hold that is running when the limit rises takes the new limit.
///
/// The presenter holds the presents of a hidden window itself. At 1 Hz it
/// holds the second one for a second after the first, and the limit rises to
/// 60 Hz with the third while it does. The log shows the new minimum duration
/// before the second present's drawable, which the presenter acquires when
/// its hold ends, so the third, which it reads the duration for after that,
/// is held to 60 Hz.
#[test]
fn a_raised_limit_paces_the_frame_after_a_running_hold() {
    in_drawable_child("native-frame-limit-hold", || {
        let h = capped_device("present.maxFps=1");
        assert_eq!(h.present(), D3D_OK, "the present released at once");
        await_acquired_drawables(h.hwnd(), 1);
        assert_eq!(h.present(), D3D_OK, "the present held for a second");
        assert_eq!(set_max_fps(h.device(), 60), D3D_OK, "60 Hz");
        assert_eq!(h.present(), D3D_OK, "the present that carries 60 Hz");
        await_acquired_drawables(h.hwnd(), 3);

        let lines = logged_lines("present: ");
        let positions = |needle: &str| -> Vec<usize> {
            lines
                .iter()
                .enumerate()
                .filter(|(_, line)| line.contains(needle))
                .map(|(at, _)| at)
                .collect()
        };
        let drawables = positions("drawable acquired on window ");
        let changes = positions("minimum present duration 1.00000s -> 0.01667s");
        assert_eq!(
            (drawables.len(), changes.len()),
            (3, 1),
            "three drawables and one new duration: {lines:#?}"
        );
        assert!(
            drawables[0] < changes[0] && changes[0] < drawables[1],
            "the new duration is there before the running hold ends: {lines:#?}"
        );
    });
}

/// `IDirect3DDevice8::Present` of the whole back buffer into the device's window.
fn present_d3d8(device: &Device8) {
    // SAFETY: `device` is live until `finish`, which takes it.
    let vtbl = unsafe { deref_vtbl::<IDirect3DDevice8Vtbl>(device.device) };
    // SAFETY: as above; null rects, window and region ask for the whole back buffer.
    let hr = unsafe {
        (vtbl.present)(
            device.device,
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
            core::ptr::null(),
        )
    };
    assert_eq!(hr, D3D_OK, "Present");
}

/// An `IDirect3DDevice8` takes a limit, which its D3D9 device paces with.
///
/// A windowed D3D8 device asks for no vsync.
#[test]
fn a_d3d8_device_takes_a_limit() {
    in_plain_child("native-frame-limit-d3d8", || {
        let device = Device8::new();
        present_d3d8(&device);
        assert_eq!(set_max_fps(device.device, 45), D3D_OK, "45 Hz");
        present_d3d8(&device);
        await_repacings(&[("off".to_owned(), 45, 0)]);
        device.finish();
    });
}

/// A device that only a managed texture holds takes a limit, and none once the texture is gone.
///
/// The texture's release ends the device, whose pointer is refused from then
/// on. The D3D8 device's pointer names nothing after its end, so it is not
/// asked again.
#[test]
fn a_device_held_by_a_texture_takes_a_limit_until_it_ends() {
    in_plain_child("native-frame-limit-held", || {
        let h = capped_device("present.maxFps=40");
        let mut expected = Vec::new();
        let texture = h.create_texture(4, 4, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
        assert_eq!(h.release_device(), 1, "the texture holds the device");
        expect_limit(&h, 60, "off", &mut expected);
        drop(texture);
        assert_eq!(
            set_max_fps(h.device(), 30),
            D3DERR_INVALIDCALL,
            "the device ended with its texture"
        );

        let device = Device8::new();
        let texture = device.managed_texture();
        assert_eq!(release_d3d8(device.device), 1, "the texture holds it");
        assert_eq!(set_max_fps(device.device, 45), D3D_OK, "45 Hz");
        present_d3d8(&device);
        expected.push(("off".to_owned(), 45, 0));
        await_repacings(&expected);
        assert_eq!(release_d3d8(texture), 0, "the texture's last reference");
        device.finish_ended();
    });
}

/// `Release` of a D3D8 object the test holds a reference on.
fn release_d3d8(object: *mut c_void) -> u32 {
    // SAFETY: the caller passes a live object of the layer's D3D8.
    let vtbl = unsafe { deref_vtbl::<IUnknownVtbl8>(object) };
    // SAFETY: as above.
    unsafe { (vtbl.release)(object) }
}
