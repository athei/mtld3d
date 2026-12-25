//! `Present` leaves the window's messages to the application's own message loop.
//!
//! A game may recreate its device in the handler of a window message. D3D9's
//! `Present` runs no window procedure, so such a handler never runs while the
//! device it releases is still presenting.

use std::{
    cell::{Cell, OnceCell},
    time::{Duration, Instant},
};

use mtld3d_tests::{
    Harness, HarnessConfig, WindowStyle, assert_pixel_eq,
    os::{
        WM_SIZE, pump_until_quiet, run_at_next_message, screen_size, set_window_pos, window_rect,
    },
};
use mtld3d_types::{
    D3D_OK, D3DCREATE_HARDWARE_VERTEXPROCESSING, D3DCREATE_MULTITHREADED, D3DFVF_XYZ,
    D3DPOOL_DEFAULT,
};

use crate::{
    device::{run_in_private_log_child, running_as},
    multi_device::{multithreaded_device, overwrite_freed_device_memory},
};

/// The name the workload child runs under.
const CHILD_NAME: &str = "present-messages.exe";

/// How long the device presents without a pump, for macOS to report the frame it gave the window.
const FRAME_REPORT: Duration = Duration::from_secs(1);

/// How long the message loop then waits for a report that is late.
const LATE_REPORT: Duration = Duration::from_secs(10);

/// A resize macOS makes reaches the game in its message loop, not inside `Present`.
///
/// macOS shrinks a framed window taller than the screen some time after the
/// game sized it, which Wine reports as a `WM_SIZE` once the window's thread
/// processes the driver's events.
#[test]
fn a_resize_by_macos_does_not_reach_the_game_inside_present() {
    if running_as(CHILD_NAME) {
        workload();
        return;
    }
    // The child's shown window takes the activation, so no fullscreen test of
    // any process may be in fullscreen while it runs.
    let mode = Harness::factory_only();
    mode.hold_display_mode();
    run_in_private_log_child(CHILD_NAME, "warn,mtld3d::d3d9=info");
}

/// Size a shown window past the screen and present without pumping, then pump.
///
/// The handler releases the device to zero, creates the next one on the
/// window and overwrites what the first one freed, so a `Present` still
/// running on the first device reads 0xFF.
fn workload() {
    const GREEN: u32 = 0xFF00_FF00;
    let first: &'static Harness = Box::leak(Box::new(Harness::create(&HarnessConfig {
        visible: true,
        window_style: WindowStyle::Framed,
        behavior_flags: D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED,
        ..HarnessConfig::default()
    })));
    let second: &'static OnceCell<Harness> = Box::leak(Box::default());
    let presenting: &'static Cell<bool> = Box::leak(Box::default());
    let inside_present: &'static Cell<bool> = Box::leak(Box::default());
    let hwnd = first.hwnd();
    first.render_once(GREEN, |_| {});
    assert!(
        pump_until_quiet(Duration::from_millis(200), Duration::from_secs(5)),
        "no WM_QUIT"
    );

    let (_, screen_height) = screen_size();
    let taller = i32::try_from(screen_height).expect("a screen height fits i32") + 200;
    let rect = window_rect(hwnd);
    set_window_pos(hwnd, rect.left, rect.top, 640, taller);
    run_at_next_message(hwnd, WM_SIZE, move || {
        inside_present.set(presenting.get());
        assert_eq!(first.release_device(), 0, "the first device is released");
        let next = multithreaded_device(800, 600, hwnd);
        let buffer = next.create_vertex_buffer(64, 0, D3DFVF_XYZ, D3DPOOL_DEFAULT);
        overwrite_freed_device_memory(&buffer);
        drop(buffer);
        assert!(second.set(next).is_ok(), "the handler runs once");
    });

    let start = Instant::now();
    while second.get().is_none() && start.elapsed() < FRAME_REPORT {
        presenting.set(true);
        let hr = first.present();
        presenting.set(false);
        assert_eq!(hr, D3D_OK, "Present");
    }
    let start = Instant::now();
    while second.get().is_none() && start.elapsed() < LATE_REPORT {
        assert!(
            pump_until_quiet(Duration::from_millis(200), Duration::from_secs(5)),
            "no WM_QUIT"
        );
    }
    let second = second.get().unwrap_or_else(|| {
        panic!(
            "macOS left a framed window of {taller} rows on a screen of {screen_height} alone, \
             so no resize was checked"
        )
    });
    assert!(
        !inside_present.get(),
        "Present ran the window's procedure for WM_SIZE"
    );
    second.render_once(GREEN, |_| {});
    assert_pixel_eq(second.read_pixel(1, 1), GREEN, "the second device");
    assert_eq!(second.release_device(), 0, "the second device is released");
}
