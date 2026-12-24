//! The multi-device test that needs the window procedure subclass two devices share.

use mtld3d_tests::{
    Harness, HarnessConfig, MemorySample, Vertex, WindowStyle,
    os::{
        HARNESS_PROBE_REPLY, HarnessWin32, WM_HARNESS_PROBE, WS_CAPTION, WS_POPUP, WS_VISIBLE,
        current_display_mode, fullscreen_harness, harness_window_proc, registry_display_mode,
        screen_size, send_message, set_window_pos, window_proc,
    },
};
use mtld3d_types::{
    D3D_OK, D3DFMT_A8R8G8B8, D3DFVF_DIFFUSE, D3DFVF_XYZ, D3DPOOL_MANAGED, D3DPT_TRIANGLELIST,
    D3DQUERYTYPE_EVENT,
};

use super::device::{display_lists_640x480, fullscreen_params};
use crate::device::{run_in_private_log_child, running_as};

/// Send the window the messages the subclass acts on, then check its own procedure still answers.
///
/// `WM_SETCURSOR` over the client area with no D3D cursor set and `WM_SIZE`
/// at the window's own client size both run through the subclass and on to
/// the procedure it forwards to; the probe is answered by the harness
/// window's procedure alone.
fn window_still_reaches_its_procedure(hwnd: usize, when: &str) {
    const WM_SIZE: u32 = 0x0005;
    const WM_SETCURSOR: u32 = 0x0020;
    const WM_MOUSEMOVE: isize = 0x0200;
    const HTCLIENT: isize = 1;
    // 480 rows in the high word, 640 columns in the low one.
    const CLIENT_SIZE: isize = (0x01E0 << 16) | 0x0280;

    let _ = send_message(hwnd, WM_SETCURSOR, hwnd, (WM_MOUSEMOVE << 16) | HTCLIENT);
    let _ = send_message(hwnd, WM_SIZE, 0, CLIENT_SIZE);
    assert_eq!(
        send_message(hwnd, WM_HARNESS_PROBE, 0, 0),
        HARNESS_PROBE_REPLY,
        "{when}: the window's own procedure receives its messages"
    );
}

/// An object leaked from every recreated device does not keep that device's address space.
///
/// Each device records one frame of 4 MiB of inline vertices, whose storage
/// it keeps for its next frames, and is released to zero over an event query
/// the test never releases. What stays of a device is what the query reads.
/// The first devices are left out: the allocator keeps what they free and
/// hands it to the next ones. The figures are those of the whole process, so
/// a child that runs nothing else takes them.
#[test]
fn a_leaked_object_does_not_keep_the_storage_of_its_device() {
    const CHILD: &str = "ended-devices-memory.exe";
    const WARM: usize = 2;
    const DEVICES: usize = 8;
    const DRAWS: usize = 128;
    const TRIANGLES: u32 = 680;
    const KEPT_BYTES: u64 = 1 << 20;
    if !running_as(CHILD) {
        run_in_private_log_child(CHILD, "warn");
        return;
    }

    let vertex = Vertex {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        color: 0,
    };
    let triangles = vec![vertex; TRIANGLES as usize * 3];
    let mut used = Vec::new();
    for _ in 0..WARM + DEVICES {
        let h = Harness::new();
        assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE), D3D_OK, "SetFVF");
        h.render_once(0, |d| {
            for _ in 0..DRAWS {
                let hr = d.draw_primitive_up(D3DPT_TRIANGLELIST, TRIANGLES, &triangles);
                assert_eq!(hr, D3D_OK, "DrawPrimitiveUP");
            }
        });
        core::mem::forget(h.create_query(D3DQUERYTYPE_EVENT).expect("an event query"));
        assert_eq!(h.release_device(), 1, "the query holds the device");
        // SAFETY: gives back the reference the query holds, as the
        // application under test does.
        assert_eq!(unsafe { h.release_device_ref(h.device()) }, 0);
        drop(h);
        let memory = MemorySample::now();
        used.push(memory.committed() + memory.reserved());
    }
    let grown = used[used.len() - 1].saturating_sub(used[WARM - 1]);
    let devices = u64::try_from(DEVICES).expect("small");
    assert!(
        grown < devices * KEPT_BYTES,
        "{DEVICES} ended devices kept {grown} bytes: {used:?}"
    );
}

/// Two devices on one window share its subclass, and the last one out restores its procedure.
///
/// D3D9 allows several devices on one window. Only the first one hooks the
/// window procedure: a second hook would take the first for the procedure it
/// wraps and forward every message to itself until the stack ran out. With
/// both devices alive a cursor and a resize message reach the window's own
/// procedure, the device left behind after either release keeps receiving
/// them, and once both are gone the window runs its own procedure again, in
/// either release order.
#[test]
fn two_devices_on_one_window_share_its_subclass_in_either_release_order() {
    for first_released_first in [true, false] {
        let order = if first_released_first {
            "first device released first"
        } else {
            "second device released first"
        };
        let first = Harness::new();
        let hwnd = first.hwnd();
        let second = Harness::create(&HarnessConfig {
            device_window: hwnd,
            ..HarnessConfig::default()
        });
        assert_ne!(
            window_proc(hwnd),
            harness_window_proc(),
            "{order}: the window is subclassed while a device lives"
        );
        window_still_reaches_its_procedure(hwnd, &format!("{order}, both devices alive"));

        if first_released_first {
            assert_eq!(
                first.release_device(),
                0,
                "the first device is fully released"
            );
            window_still_reaches_its_procedure(hwnd, &format!("{order}, second device left"));
            assert_eq!(
                second.release_device(),
                0,
                "the second device is fully released"
            );
        } else {
            assert_eq!(
                second.release_device(),
                0,
                "the second device is fully released"
            );
            window_still_reaches_its_procedure(hwnd, &format!("{order}, first device left"));
            assert_eq!(
                first.release_device(),
                0,
                "the first device is fully released"
            );
        }
        assert_eq!(
            window_proc(hwnd),
            harness_window_proc(),
            "{order}: the window runs its own procedure once no device is left"
        );
        assert_eq!(
            send_message(hwnd, WM_HARNESS_PROBE, 0, 0),
            HARNESS_PROBE_REPLY,
            "{order}: the window's own procedure answers once no device is left"
        );
        // The window outlives both devices; the harness that created it destroys it.
        drop(second);
        drop(first);
    }
}

/// A fullscreen device only a managed texture still holds gives the window and the display back.
///
/// The texture keeps the device alive past the application's last `Release`,
/// as D3D9 has it, but the display belongs to whatever the application makes
/// next. The window is back in its own style, position and display mode at
/// that `Release`. The next device then takes the same window fullscreen and
/// receives its messages, and destroying the older one, which the texture's
/// release does, leaves the newer one's window and mode alone.
#[test]
fn a_fullscreen_device_held_by_a_managed_texture_hands_the_window_over() {
    if !display_lists_640x480() {
        return;
    }
    let first = Harness::create(&HarnessConfig {
        window_style: WindowStyle::Framed,
        ..HarnessConfig::default()
    });
    // Held by the harness that is dropped last, over both devices' mode-sets.
    first.hold_display_mode();
    let hwnd = first.hwnd();
    let windowed_rect = first.window_rect();
    let windowed_style = first.window_style();
    let texture = first.create_texture(4, 4, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    let mut pp = fullscreen_params(hwnd, 640, 480);
    assert_eq!(first.reset_params(&mut pp), D3D_OK, "fullscreen Reset");
    assert_eq!(
        current_display_mode(),
        (640, 480),
        "the first device's mode"
    );

    assert_eq!(first.release_device(), 1, "the texture holds the device");
    assert_eq!(
        current_display_mode(),
        registry_display_mode(),
        "the Release puts the display mode back"
    );
    assert_eq!(first.window_rect(), windowed_rect, "and the window's rect");
    assert_eq!(
        first.window_style() & !WS_VISIBLE,
        windowed_style & !WS_VISIBLE,
        "and the window's style"
    );

    let second = Harness::create(&HarnessConfig {
        device_window: hwnd,
        ..HarnessConfig::default()
    });
    let mut pp = fullscreen_params(hwnd, 640, 480);
    assert_eq!(
        second.reset_params_under_held_mode(&mut pp),
        D3D_OK,
        "fullscreen Reset of the second device"
    );
    assert!(
        covers_again_after_a_resize(&second, 520),
        "the released device leaves the window's messages to the next"
    );
    let fullscreen_rect = second.window_rect();
    drop(texture);
    assert_eq!(
        current_display_mode(),
        (640, 480),
        "the older device's destruction leaves the newer one's mode"
    );
    assert_eq!(second.window_rect(), fullscreen_rect, "and its window rect");
    let style = second.window_style();
    assert_eq!(style & WS_CAPTION, 0, "the window still has no caption");
    assert_ne!(style & WS_POPUP, 0, "the window is still a popup");

    assert_eq!(second.release_device(), 0, "the second device is released");
    assert_eq!(
        first.window_rect(),
        windowed_rect,
        "the second device puts back the window the application made"
    );
    drop(second);
    drop(first);
}

/// Resize the window behind its fullscreen device's back; whether event processing covers it again.
///
/// The device covers the monitor again from the window's messages, so this
/// is true only when they reach that device. `width` has to differ from the
/// last call's: a device does not answer the same size twice in a row, which
/// it takes for a window manager that insists.
fn covers_again_after_a_resize(h: &Harness, width: i32) -> bool {
    set_window_pos(h.hwnd(), 0, 0, width, 418);
    assert!(h.pump(), "no WM_QUIT expected");
    let rect = h.window_rect();
    let covered = (
        u32::try_from(rect.right - rect.left).expect("width is positive"),
        u32::try_from(rect.bottom - rect.top).expect("height is positive"),
    );
    mtld3d_core::fullscreen_resize::covers_monitor(covered, screen_size())
}

/// A windowed helper device on a fullscreen device's window leaves the messages to that device.
///
/// The first device on a window receives its messages, as in Wine. A program
/// that makes a second one on the same window, for a loader thread or a
/// video, still expects its fullscreen device to keep the window over the
/// monitor.
#[test]
fn a_windowed_helper_leaves_the_window_to_its_fullscreen_device() {
    if !display_lists_640x480() {
        return;
    }
    let main = fullscreen_harness(640, 480);
    assert!(
        covers_again_after_a_resize(&main, 520),
        "alone on the window"
    );
    let helper = Harness::create(&HarnessConfig {
        device_window: main.hwnd(),
        ..HarnessConfig::default()
    });
    assert!(
        covers_again_after_a_resize(&main, 530),
        "with a windowed device made on the window later"
    );
    assert_eq!(helper.release_device(), 0, "the helper is released");
    assert!(
        covers_again_after_a_resize(&main, 540),
        "and without it again"
    );
    drop(helper);
    drop(main);
}
