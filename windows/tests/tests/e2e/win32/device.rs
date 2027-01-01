//! The device tests that need Win32: fullscreen modes, retargets, the cursor, kept metal views.

use core::ffi::{c_char, c_void};
use std::{
    sync::{
        Barrier, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{Receiver, RecvTimeoutError, Sender, TryRecvError, channel},
    },
    time::{Duration, Instant},
};

use mtld3d_core::display_mode::{
    drop_sizes_above_panel, listed_modes, select_mode_sizes, served_modes, served_sizes,
};
use mtld3d_tests::{
    Harness, HarnessConfig, WindowStyle, assert_pixel_eq, create_window, destroy_window,
    display_mode_holder,
    os::{
        Activation, GWL_STYLE, HarnessWin32, OsWindowStyle, Rect, SC_RESTORE, WM_ACTIVATEAPP,
        WM_SYSCOMMAND, WS_CAPTION, WS_EX_TOPMOST, WS_MINIMIZE, WS_POPUP, WS_VISIBLE, activation,
        current_display_bits_per_pel, current_display_mode, current_display_refresh_hz,
        cursor_clip_made_of, cursor_is_live, cursor_mask_bits, enumerate_display_sizes,
        enumerate_user32_display_modes, foreground_window, fullscreen_harness, keep_commands,
        kept_commands, minimize_window, pump_until_quiet, record_window_at_next_display_change,
        registry_display_mode, registry_display_refresh_hz, screen_size, send_message,
        set_window_pos, window_at_display_change, window_long, window_rect,
    },
    spawn_scoped,
};
use mtld3d_types::{
    D3D_OK, D3DCLEAR_TARGET, D3DCREATE_HARDWARE_VERTEXPROCESSING, D3DCREATE_NOWINDOWCHANGES,
    D3DDISPLAYMODE, D3DERR_DEVICENOTRESET, D3DERR_INVALIDCALL, D3DFMT_A8R8G8B8, D3DFMT_D24S8,
    D3DFMT_L8, D3DFMT_R5G6B5, D3DFMT_X8R8G8B8, D3DGAMMARAMP, D3DPOOL_SCRATCH,
    D3DPRESENT_INTERVAL_IMMEDIATE, D3DPRESENT_INTERVAL_ONE, D3DPRESENT_PARAMETERS,
    D3DSWAPEFFECT_DISCARD, IDirect3D9Vtbl,
};

use crate::device::{
    DRAWABLE_LOG_FILTER, PRESENT_OCCLUDED, PRIVATE_LOG_FILTER, await_acquired_drawables,
    await_logged_lines, await_repacings, logged_lines, run_in_private_log_child,
    run_in_private_log_child_with, running_as, served_modes_of, windowed_params,
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    fn GetCurrentProcess() -> *mut c_void;
    fn TerminateProcess(process: *mut c_void, exit_code: u32) -> i32;
}

/// `LdrLockLoaderLock(flags, result, cookie)`; flags 0 waits for the lock.
type LdrLockLoaderLockFn = unsafe extern "system" fn(u32, *mut u32, *mut usize) -> i32;
/// `LdrUnlockLoaderLock(flags, cookie)`.
type LdrUnlockLoaderLockFn = unsafe extern "system" fn(u32, usize) -> i32;

#[test]
fn the_main_module_enumerates_the_sizes_the_adapter_serves() {
    // The test binary is the process's main module, so its own
    // EnumDisplaySettingsW import is the one d3d9 redirects: the list it
    // walks is user32's, kept to the sizes EnumAdapterModes serves, each
    // still at every depth and rate user32 lists it. The suite sets no
    // display.maxResolutions, so that is every size a fullscreen device may
    // set. The current mode stays readable through the same import.
    let h = Harness::factory_only();
    let served = served_modes_of(&h);
    let enumerated = enumerate_display_sizes();
    assert!(
        !enumerated.is_empty(),
        "the main module enumerates no display mode"
    );
    for size in &enumerated {
        assert!(
            served.iter().any(|(served_size, _)| served_size == size),
            "the main module enumerated {size:?}, which EnumAdapterModes does not serve"
        );
    }
    for (size, _) in &served {
        assert!(
            enumerated.contains(size),
            "EnumAdapterModes serves {size:?}, which the main module does not enumerate"
        );
    }
    let current = current_display_mode();
    assert!(
        current.0 > 0 && current.1 > 0,
        "ENUM_CURRENT_SETTINGS still answers"
    );
}

#[test]
fn enum_adapter_modes_serves_every_settable_size_at_every_listed_rate() {
    // With no display.maxResolutions bound EnumAdapterModes serves every
    // size of user32's own list (read past the main module's redirected
    // import) at the desktop's colour depth that a fullscreen device may set,
    // at every refresh rate user32 lists for it, by size and then rate,
    // except the sizes larger than the panel on a scaled desktop. The
    // desktop is the largest size on both axes, so it comes last. A rate
    // user32 leaves at 0 or 1 reads as the desktop's, and the desktop's own
    // mode is listed whatever user32 lists for its size.
    let h = Harness::factory_only();
    // Held so the adapter display mode read below is the desktop's, which the
    // table was built from, and no other test's fullscreen mode.
    h.hold_display_mode();
    let served = served_modes_of(&h);
    let &(desktop, _) = served.last().expect("EnumAdapterModes serves the desktop");
    let mut current = D3DDISPLAYMODE {
        width: 0,
        height: 0,
        refresh_rate: 0,
        format: 0,
    };
    assert_eq!(h.adapter_display_mode(&mut current), D3D_OK);
    assert_eq!(
        (current.width, current.height),
        desktop,
        "the adapter display mode is the desktop's while the mode is held"
    );
    let listed = enumerate_user32_display_modes(current_display_bits_per_pel());
    let listed_sizes: Vec<(u32, u32)> = listed.iter().map(|&(size, _)| size).collect();
    let mut settable = select_mode_sizes(desktop, listed_sizes.iter().copied());
    // A Win32 process cannot read the panel. The largest served extent other
    // than the desktop's stands for it: every listed size within that extent
    // has to be served, and none outside it.
    let served_extent = served
        .iter()
        .map(|&(size, _)| size)
        .filter(|&size| size != desktop)
        .fold((0, 0), |(w, h), (size_w, size_h)| {
            (w.max(size_w), h.max(size_h))
        });
    drop_sizes_above_panel(&mut settable, served_extent);
    let modes = listed_modes(listed.iter().copied(), (desktop, current.refresh_rate));
    let expected = served_modes(modes, &served_sizes(&settable, 0));
    assert_eq!(
        served, expected,
        "EnumAdapterModes on a {desktop:?} desktop, user32 listing {listed:?}"
    );
    assert!(
        served.iter().any(|&(size, _)| size == (640, 480)) || !settable.contains(&(640, 480)),
        "user32 lists 640x480 and EnumAdapterModes leaves it out: {served:?}"
    );
}

#[test]
fn failed_auto_resize_requires_a_reset_before_presenting() {
    const WM_SIZE: u32 = 0x0005;
    const OVERSIZE_DIMENSION: isize = 0xffff;

    let h = Harness::new();
    h.send_window_message(WM_SIZE, 0, (OVERSIZE_DIMENSION << 16) | OVERSIZE_DIMENSION);

    assert_eq!(
        h.test_cooperative_level(),
        D3DERR_DEVICENOTRESET,
        "an oversized auto-resize back-buffer failure requires Reset"
    );
    assert_eq!(
        h.present(),
        D3DERR_DEVICENOTRESET,
        "Present must not submit the frame with null implicit handles"
    );

    assert_eq!(
        h.reset(640, 480),
        D3D_OK,
        "a valid Reset rebuilds the back buffer"
    );
    assert_eq!(
        h.test_cooperative_level(),
        D3D_OK,
        "a successful Reset clears the latch"
    );
    assert_eq!(h.present(), D3D_OK, "presentation resumes after Reset");
}

/// Where a workload child puts a shown window, one place per process.
///
/// The windows of two suites running at once then do not cover each other,
/// and a window that covers nothing of another keeps displaying.
pub fn per_process_window_origin() -> (i32, i32) {
    let slot = i32::try_from(std::process::id() % 32).expect("below 32");
    (64 + (slot % 8) * 96, 64 + (slot / 8) * 96)
}

/// Whether the display lists the 640x480 mode the fullscreen tests request.
///
/// A fullscreen create or Reset sets the mode through user32, which accepts
/// only a mode the display lists, so on a display with a single mode (a
/// runner's virtual display) the request is a non-mode one and the back
/// buffer follows the window instead; that path has its own test, and the
/// mode tests have nothing to measure there.
pub fn display_lists_640x480() -> bool {
    enumerate_display_sizes().contains(&(640, 480))
}

/// Present parameters for a fullscreen Reset at `width`x`height`.
pub const fn fullscreen_params(hwnd: usize, width: u32, height: u32) -> D3DPRESENT_PARAMETERS {
    D3DPRESENT_PARAMETERS {
        back_buffer_width: width,
        back_buffer_height: height,
        back_buffer_format: D3DFMT_X8R8G8B8,
        back_buffer_count: 1,
        multi_sample_type: 0,
        multi_sample_quality: 0,
        swap_effect: D3DSWAPEFFECT_DISCARD,
        device_window: hwnd,
        windowed: 0,
        enable_auto_depth_stencil: 0,
        auto_depth_stencil_format: 0,
        flags: 0,
        full_screen_refresh_rate_in_hz: 0,
        presentation_interval: 0,
    }
}

#[test]
fn rejected_reset_keeps_the_window_mode() {
    let h = Harness::create(&HarnessConfig {
        window_style: WindowStyle::Framed,
        ..HarnessConfig::default()
    });
    // Held before the first read of the window's geometry, so no other
    // test's mode-set falls between the reads this test compares.
    h.hold_display_mode();
    let original_rect = h.window_rect();
    let original_style = h.window_style();
    let original_exstyle = h.window_exstyle();

    let mut pp = fullscreen_params(h.hwnd(), 137, 101);
    pp.multi_sample_type = u32::MAX;
    assert_eq!(h.reset_params(&mut pp), D3DERR_INVALIDCALL);
    assert_eq!(h.window_rect(), original_rect, "rejected fullscreen entry");
    assert_eq!(h.window_style(), original_style);
    assert_eq!(h.window_exstyle(), original_exstyle);
    assert_eq!(h.test_cooperative_level(), D3DERR_DEVICENOTRESET);

    pp.multi_sample_type = 0;
    assert_eq!(h.reset_params(&mut pp), D3D_OK);
    let fullscreen_rect = h.window_rect();
    let fullscreen_style = h.window_style();
    let fullscreen_exstyle = h.window_exstyle();
    let fullscreen_screen = screen_size();
    let other = create_window(173, 119, false, &WindowStyle::Framed);
    let other_rect = window_rect(other);

    for mut rejected in [
        windowed_params(h.hwnd(), 320, 240),
        fullscreen_params(other, 800, 600),
    ] {
        rejected.multi_sample_type = u32::MAX;
        assert_eq!(h.reset_params(&mut rejected), D3DERR_INVALIDCALL);
        assert_eq!(h.window_rect(), fullscreen_rect, "rejected mode change");
        assert_eq!(h.window_style(), fullscreen_style);
        assert_eq!(h.window_exstyle(), fullscreen_exstyle);
        assert_eq!(screen_size(), fullscreen_screen);
        assert_eq!(window_rect(other), other_rect, "rejected retarget");
        assert_eq!(h.test_cooperative_level(), D3DERR_DEVICENOTRESET);
    }
    destroy_window(other);
    assert_eq!(h.reset(320, 240), D3D_OK, "retry can leave fullscreen");
    assert_eq!(h.window_rect(), original_rect);
    assert_eq!(h.window_style() & !WS_VISIBLE, original_style & !WS_VISIBLE);
    assert_eq!(h.test_cooperative_level(), D3D_OK);
}

#[test]
fn rejected_zero_dimension_reset_restores_fullscreen() {
    let h = Harness::create(&HarnessConfig {
        window_style: WindowStyle::Framed,
        ..HarnessConfig::default()
    });
    // Held before the first read of the window's geometry, so no other
    // test's mode-set falls between the reads this test compares.
    h.hold_display_mode();
    let original_rect = h.window_rect();
    let original_client = h.client_size();
    let original_style = h.window_style();
    let mut pp = fullscreen_params(h.hwnd(), 137, 101);
    assert_eq!(h.reset_params(&mut pp), D3D_OK);
    let fullscreen_rect = h.window_rect();
    let fullscreen_style = h.window_style();
    let fullscreen_exstyle = h.window_exstyle();
    let fullscreen_screen = screen_size();

    let gone = create_window(173, 119, false, &WindowStyle::Framed);
    destroy_window(gone);
    let mut rejected = windowed_params(gone, 0, 0);
    assert_eq!(h.reset_params(&mut rejected), D3DERR_INVALIDCALL);
    assert_eq!(
        h.window_rect(),
        fullscreen_rect,
        "failed client-area resolution"
    );
    assert_eq!(h.window_style(), fullscreen_style);
    assert_eq!(h.window_exstyle(), fullscreen_exstyle);
    assert_eq!(screen_size(), fullscreen_screen);
    assert_eq!(h.test_cooperative_level(), D3DERR_DEVICENOTRESET);

    let mut retry = windowed_params(0, 0, 0);
    assert_eq!(h.reset_params(&mut retry), D3D_OK);
    assert_eq!(
        h.window_rect(),
        original_rect,
        "retry retains the original saved window"
    );
    assert_eq!(h.window_style() & !WS_VISIBLE, original_style & !WS_VISIBLE);
    assert_eq!(
        (retry.back_buffer_width, retry.back_buffer_height),
        original_client,
        "successful zero dimensions use the restored client rect"
    );
    assert_eq!(h.test_cooperative_level(), D3D_OK);
}

#[test]
fn zero_dimension_reset_can_leave_a_destroyed_fullscreen_window() {
    let h = Harness::new();
    let old_target = create_window(320, 240, false, &WindowStyle::Framed);
    let mut pp = fullscreen_params(old_target, 137, 101);
    assert_eq!(h.reset_params(&mut pp), D3D_OK);
    let target = create_window(320, 240, false, &WindowStyle::Framed);
    destroy_window(old_target);

    let mut pp = windowed_params(target, 0, 0);
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "retarget from a destroyed window"
    );
    assert!(pp.back_buffer_width > 0 && pp.back_buffer_height > 0);
    let (hr, backbuffer) = h.back_buffer(0).desc();
    assert_eq!(hr, D3D_OK);
    assert_eq!(
        (backbuffer.width, backbuffer.height),
        (pp.back_buffer_width, pp.back_buffer_height)
    );
    assert_eq!(h.test_cooperative_level(), D3D_OK);
    drop(h);
    destroy_window(target);
}

#[test]
fn reset_fullscreen_adopts_monitor_rect_and_restores() {
    if !display_lists_640x480() {
        return;
    }
    let h = Harness::create(&HarnessConfig {
        window_style: WindowStyle::Framed,
        ..HarnessConfig::default()
    });
    // Held before the first read of the window's geometry, so no other
    // test's mode-set falls between the reads this test compares.
    h.hold_display_mode();
    let hwnd = h.hwnd();
    let windowed_rect = h.window_rect();
    let windowed_style = h.window_style();
    assert_ne!(
        windowed_style & WS_CAPTION,
        0,
        "starts with a caption to restore"
    );

    // 640x480 is a settable mode (one user32 accepts), so the Reset sets it and the monitor
    // rect the window adopts is the mode's. Read after the transition: the
    // metric answers in the mode while one is set.
    let mut pp = fullscreen_params(hwnd, 640, 480);
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "fullscreen Reset");
    let (screen_w, screen_h) = screen_size();

    let rect = h.window_rect();
    assert_eq!(
        (
            u32::try_from(rect.right - rect.left).expect("width is positive"),
            u32::try_from(rect.bottom - rect.top).expect("height is positive")
        ),
        (screen_w, screen_h),
        "fullscreen device window must fill the monitor rect",
    );
    let style = h.window_style();
    assert_ne!(style & WS_POPUP, 0, "fullscreen window must be a popup");
    assert_eq!(
        style & WS_CAPTION,
        0,
        "fullscreen window must lose its caption"
    );
    // Deliberately *not* topmost: raising the window's level deadlocks Wine's
    // mac driver (see `fullscreen::apply_fullscreen_window`), and a borderless
    // window covering the monitor needs no help from the z-order.
    assert_eq!(
        h.window_exstyle() & WS_EX_TOPMOST,
        0,
        "fullscreen window must leave the z-order alone",
    );

    let (bb_hr, bb) = h.back_buffer(0).desc();
    assert_eq!(bb_hr, D3D_OK, "GetDesc on the fullscreen backbuffer");
    assert_eq!(
        (bb.width, bb.height),
        (640, 480),
        "backbuffer is the requested mode; the window covers the monitor, which is the mode",
    );

    // Back to windowed: the window we took over is handed back as it was.
    assert_eq!(h.reset(640, 480), D3D_OK, "windowed Reset");
    assert_eq!(
        h.window_rect(),
        windowed_rect,
        "leaving fullscreen restores the window rect",
    );
    assert_eq!(
        h.window_style() & !WS_VISIBLE,
        windowed_style & !WS_VISIBLE,
        "leaving fullscreen restores the window style",
    );
}

/// Check the window as the 640x480 mode-set found it: borderless and 640x480.
///
/// The mode-set sends `WM_DISPLAYCHANGE` to the window from inside the mode
/// change, so the record is the window before the mode-set returned. A window
/// that still had its caption there is one Wine's mac driver resizes inside
/// the mode change, which deadlocks a driver without the fix for Wine bug
/// 60968. One at the desktop's size has sent the game a `WM_SIZE` for a size
/// it never asked for. Only the size is checked: the mac driver keeps a
/// window that does not cover the screen below the menu bar, so the window
/// placed at the monitor origin can read lower.
fn assert_restyled_before_the_mode_set(window: usize, entry: &str) {
    let (style, rect) = window_at_display_change(window)
        .unwrap_or_else(|| panic!("{entry} at 640x480 changed no display mode"));
    assert_eq!(
        style & WS_CAPTION,
        0,
        "{entry}: the window still had its caption at the mode-set (style {style:#010x})",
    );
    assert_ne!(
        style & WS_POPUP,
        0,
        "{entry}: the window was no popup yet at the mode-set (style {style:#010x})",
    );
    assert_eq!(
        (rect.right - rect.left, rect.bottom - rect.top),
        (640, 480),
        "{entry}: the window was not the back buffer's size at the mode-set ({rect:?})",
    );
}

#[test]
fn fullscreen_create_restyles_the_window_before_the_mode_set() {
    if !display_lists_640x480() {
        return;
    }
    let window = create_window(320, 240, false, &WindowStyle::Framed);
    record_window_at_next_display_change(window);
    let h = Harness::create(&HarnessConfig {
        windowed: 0,
        device_window: window,
        ..HarnessConfig::default()
    });
    assert_restyled_before_the_mode_set(window, "fullscreen create");
    drop(h);
    destroy_window(window);
}

#[test]
fn fullscreen_reset_restyles_the_window_before_the_mode_set() {
    if !display_lists_640x480() {
        return;
    }
    let h = Harness::create(&HarnessConfig {
        window_style: WindowStyle::Framed,
        ..HarnessConfig::default()
    });
    h.hold_display_mode();
    record_window_at_next_display_change(h.hwnd());
    let mut pp = fullscreen_params(h.hwnd(), 640, 480);
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "fullscreen Reset");
    assert_restyled_before_the_mode_set(h.hwnd(), "fullscreen Reset");
}

/// `D3DCREATE_NOWINDOWCHANGES` hands window management to the app.
///
/// A fullscreen Reset must then leave the device window's style, rect and
/// visibility exactly as the app left them, and the windowed Reset back must
/// not show a window the app kept hidden.
#[test]
fn nowindowchanges_leaves_the_device_window_alone() {
    if !display_lists_640x480() {
        return;
    }
    let h = Harness::create(&HarnessConfig {
        window_style: WindowStyle::Framed,
        behavior_flags: D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_NOWINDOWCHANGES,
        ..HarnessConfig::default()
    });
    // Held before the first read of the window's geometry, so no other
    // test's mode-set falls between the reads this test compares.
    h.hold_display_mode();
    let windowed_rect = h.window_rect();
    let windowed_style = h.window_style();
    assert_ne!(
        windowed_style & WS_CAPTION,
        0,
        "starts with a caption to preserve"
    );
    let windowed_exstyle = h.window_exstyle();
    assert_eq!(
        windowed_style & WS_VISIBLE,
        0,
        "the harness window starts hidden, which is what this test turns on",
    );

    let mut pp = fullscreen_params(h.hwnd(), 640, 480);
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "fullscreen Reset");

    assert_eq!(
        h.window_rect(),
        windowed_rect,
        "NOWINDOWCHANGES: a fullscreen Reset must not move the device window",
    );
    assert_eq!(
        h.window_style(),
        windowed_style,
        "NOWINDOWCHANGES: a fullscreen Reset must not restyle or show the device window",
    );
    assert_eq!(
        h.window_exstyle(),
        windowed_exstyle,
        "NOWINDOWCHANGES: a fullscreen Reset must not touch the extended style",
    );

    // The back buffer still follows the D3D9 contract: the window is the
    // app's, the mode is ours.
    let (bb_hr, bb) = h.back_buffer(0).desc();
    assert_eq!(bb_hr, D3D_OK, "GetDesc on the fullscreen backbuffer");
    assert_eq!(
        (bb.width, bb.height),
        (640, 480),
        "back buffer keeps the requested mode even when the window is untouched",
    );

    assert_eq!(h.reset(640, 480), D3D_OK, "windowed Reset");
    assert_eq!(
        h.window_style(),
        windowed_style,
        "NOWINDOWCHANGES: leaving fullscreen must not show a window the app kept hidden",
    );
    assert_eq!(
        h.window_rect(),
        windowed_rect,
        "NOWINDOWCHANGES: leaving fullscreen must not move the device window",
    );
}

#[test]
fn reset_fullscreen_honors_a_settable_mode() {
    if !display_lists_640x480() {
        return;
    }
    let h = Harness::new();
    // 640x480 is a mode user32 accepts (whether or not the bounded list
    // EnumAdapterModes serves carries it), so the Reset sets that mode and
    // the back buffer keeps the requested size; a game that sizes its viewport
    // from its own request covers the frame. Present scales the back buffer
    // to the drawable, which stays at the display's size.
    let mut pp = fullscreen_params(h.hwnd(), 640, 480);
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "fullscreen Reset at a settable mode must succeed",
    );
    assert_eq!(
        (pp.back_buffer_width, pp.back_buffer_height),
        (640, 480),
        "Reset must report the requested mode back unchanged",
    );
    let (bb_hr, bb) = h.back_buffer(0).desc();
    assert_eq!(bb_hr, D3D_OK, "GetDesc on the fullscreen backbuffer");
    assert_eq!(
        (bb.width, bb.height),
        (640, 480),
        "back buffer keeps the requested mode, not the window's size",
    );
    let vp = h.viewport();
    assert_eq!(
        (vp.width, vp.height),
        (640, 480),
        "default viewport covers the requested back buffer",
    );
    let (screen_w, screen_h) = screen_size();
    let rect = h.window_rect();
    assert_eq!(
        (
            u32::try_from(rect.right - rect.left).expect("width is positive"),
            u32::try_from(rect.bottom - rect.top).expect("height is positive")
        ),
        (screen_w, screen_h),
        "the window covers the monitor, which is the mode while one is set",
    );

    // A second fullscreen Reset at another mode takes the recreate path: the
    // resized gate compares against the honored (not window) size.
    let mut pp = fullscreen_params(h.hwnd(), 800, 600);
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "fullscreen Reset to a second mode must succeed",
    );
    let (bb_hr, bb) = h.back_buffer(0).desc();
    assert_eq!(bb_hr, D3D_OK, "GetDesc after the second fullscreen Reset");
    assert_eq!(
        (bb.width, bb.height),
        (800, 600),
        "an in-game mode change recreates the back buffer at the new request",
    );
}

#[test]
fn reset_fullscreen_non_mode_request_follows_the_window() {
    let h = Harness::new();
    h.hold_display_mode();
    let (screen_w, screen_h) = screen_size();
    // 137x101 is in no display-mode list, so no game can depend on it being
    // honored: native would reject the request outright. Games that ask for
    // sizes like this carried their window size into the request (WoW's
    // windowed-to-fullscreen toggle) and size their rendering and mouse
    // handling from the window, so the back buffer follows the client rect
    // and the resolved size is reported back through the present params.
    let mut pp = fullscreen_params(h.hwnd(), 137, 101);
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "fullscreen Reset at a non-mode size must still succeed",
    );
    assert_eq!(
        (pp.back_buffer_width, pp.back_buffer_height),
        (screen_w, screen_h),
        "Reset must report the size it actually used",
    );
    let (bb_hr, bb) = h.back_buffer(0).desc();
    assert_eq!(bb_hr, D3D_OK, "GetDesc on the fullscreen backbuffer");
    assert_eq!(
        (bb.width, bb.height),
        (screen_w, screen_h),
        "a non-mode request follows the monitor-covering window",
    );
}

/// A fullscreen `Reset` naming another device window hands the session over.
///
/// The window the device came from keeps the borderless style and the monitor
/// rect it was put in: the session moves across rather than being given back,
/// so an app that retargets its device sees no screen uncovered behind it. The
/// window that is handed back on the way out is the one the device presents
/// into, the retarget target.
#[test]
fn reset_fullscreen_retarget_keeps_the_previous_window_covered() {
    let h = Harness::new();
    let second = create_window(320, 240, false, &WindowStyle::Framed);
    // The current resolution is a settable mode on any display, so this runs
    // wherever the suite does, unlike the tests that request 640x480.
    h.hold_display_mode();
    let second_rect = window_rect(second);
    let (screen_w, screen_h) = screen_size();

    let mut pp = fullscreen_params(h.hwnd(), screen_w, screen_h);
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "fullscreen Reset on the device's own window",
    );
    let covered = h.window_rect();

    let mut pp = fullscreen_params(second, screen_w, screen_h);
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "fullscreen Reset onto a second device window",
    );
    assert_eq!(
        window_rect(second),
        covered,
        "the new device window must cover the monitor",
    );
    assert_eq!(
        h.window_rect(),
        covered,
        "the window the device came from keeps the fullscreen rect",
    );

    assert_eq!(h.reset(screen_w, screen_h), D3D_OK, "windowed Reset");
    assert_eq!(
        window_rect(second),
        second_rect,
        "leaving fullscreen gives back the window the device presented into",
    );
    destroy_window(second);
}

/// A fullscreen `Reset` onto another window ends the present rect of the one it leaves.
///
/// Wine keeps a window with a present rect over the whole monitor and makes
/// the monitor's rect of an empty cursor clip while that window is in front,
/// so the clip tells whether a window has one. The window the device came
/// from is an ordinary window to the application again.
#[test]
fn reset_fullscreen_retarget_ends_the_present_rect_of_the_previous_window() {
    let point = Rect {
        left: 10,
        top: 10,
        right: 10,
        bottom: 10,
    };
    let h = Harness::new();
    let second = create_window(320, 240, false, &WindowStyle::Framed);
    h.hold_display_mode();
    let (screen_w, screen_h) = screen_size();
    let clip_in_front = |hwnd| {
        assert!(foreground_window(hwnd), "the window takes the foreground");
        assert!(h.pump(), "no WM_QUIT expected");
        cursor_clip_made_of(point)
    };

    let mut pp = fullscreen_params(h.hwnd(), screen_w, screen_h);
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "fullscreen Reset");
    let monitor = h.window_rect();
    assert_eq!(
        clip_in_front(h.hwnd()),
        monitor,
        "the device window presents to the monitor",
    );

    let mut pp = fullscreen_params(second, screen_w, screen_h);
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "Reset onto a second window"
    );
    assert_eq!(
        clip_in_front(second),
        monitor,
        "the new device window presents to the monitor",
    );
    assert_eq!(
        clip_in_front(h.hwnd()),
        point,
        "the window left behind presents to nothing",
    );
    destroy_window(second);
}

/// The name the workload child of `fullscreen_retarget_reset_carries_the_gamma_ramp` runs under.
const GAMMA_RETARGET_CHILD_NAME: &str = "gamma-retarget.exe";

/// A fullscreen `Reset` onto another device window carries the gamma ramp to the layer it attaches.
///
/// The retarget attaches a fresh layer, which carries no ramp, so the device
/// sends the one it holds again. It has to ride a frame that names the new
/// layer: the frames the Reset flushes on its way still name the layer the
/// retarget detached, and the unix side drops a ramp for a layer no
/// attachment record names, logging that once. The workload runs in a
/// process of its own, so the log it reads holds its device's lines alone.
///
/// The child presents into occluded windows too ([`PRESENT_OCCLUDED`]), so
/// every present after the retarget acquires a drawable, whether or not the
/// window turns visible, and the workload counts them. Those presents run the
/// layer's `nextDrawable` under the suite's Main Thread Checker, which ends
/// the process if anything on that call walks `AppKit` off the main thread,
/// as winemac's override of it on the layer Wine creates does.
#[test]
fn fullscreen_retarget_reset_carries_the_gamma_ramp() {
    if running_as(GAMMA_RETARGET_CHILD_NAME) {
        gamma_retarget_workload();
        return;
    }
    run_in_private_log_child_with(
        GAMMA_RETARGET_CHILD_NAME,
        DRAWABLE_LOG_FILTER,
        PRESENT_OCCLUDED,
    );
}

/// Set a ramp on a fullscreen device, retarget it fullscreen onto a second window, and present.
fn gamma_retarget_workload() {
    /// Presents after the retarget, 50 ms apart, past the moment the window may turn visible.
    ///
    /// Few enough that one [`DRAWABLE_TIMEOUT`] each still fits the runner's
    /// per-test bound with the Resets around them.
    const VISIBLE_PRESENTS: u32 = 8;
    let h = Harness::new();
    let second = create_window(320, 240, false, &WindowStyle::Framed);
    h.hold_display_mode();
    let (screen_w, screen_h) = screen_size();
    let mut pp = fullscreen_params(h.hwnd(), screen_w, screen_h);
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "fullscreen Reset on the device's own window"
    );
    // Every level at half its identity value: usable, and not identity.
    let half: [u16; 256] = core::array::from_fn(|level| {
        u16::try_from(level * 128).expect("a level of the halved ramp fits u16")
    });
    h.set_gamma_ramp(
        0,
        0,
        &D3DGAMMARAMP {
            red: half,
            green: half,
            blue: half,
        },
    );
    assert_eq!(h.present(), D3D_OK, "the present that carries the ramp");

    let mut pp = fullscreen_params(second, screen_w, screen_h);
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "fullscreen Reset onto a second device window"
    );
    assert_eq!(h.present(), D3D_OK, "the present after the retarget");
    // A window that turns visible does so once its occlusion state arrives
    // on the main thread; the child acquires a drawable either way.
    for _ in 0..VISIBLE_PRESENTS {
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(h.present(), D3D_OK, "a present into the covered window");
    }
    // The presents after the retarget reached `nextDrawable` on the second
    // window's layer; the first of them may race the window's own attach.
    await_acquired_drawables(
        second,
        usize::try_from(VISIBLE_PRESENTS).expect("a present count fits usize"),
    );
    // The read-back waits for the encoder to have replayed every frame before
    // it, which is where a ramp reaches the layer its frame names.
    let _ = h.read_pixel(1, 1);
    let dropped = logged_lines("with no attachment record");
    assert!(
        dropped.is_empty(),
        "a ramp rode a frame naming a detached layer: {dropped:?}"
    );

    assert_eq!(h.reset(screen_w, screen_h), D3D_OK, "windowed Reset");
    destroy_window(second);
}

/// The name the workload child of `windowed_reset_removes_the_gamma_ramp` runs under.
const GAMMA_WINDOWED_CHILD_NAME: &str = "gamma-windowed.exe";

/// A `Reset` from fullscreen to windowed on the same window removes the gamma ramp from the layer.
///
/// The layer stays attached across a mode change and keeps the table it was
/// sent, and only a fullscreen device applies a ramp, so the device has to
/// send the removal. Neither a read-back nor a pixel sees the ramp, which the
/// present pass applies after both, so the workload counts the unix side's
/// lines for the table it applies and removes, in a process of its own whose
/// log holds its device's lines alone.
#[test]
fn windowed_reset_removes_the_gamma_ramp() {
    if running_as(GAMMA_WINDOWED_CHILD_NAME) {
        gamma_windowed_workload();
        return;
    }
    run_in_private_log_child(GAMMA_WINDOWED_CHILD_NAME, DRAWABLE_LOG_FILTER);
}

/// Set a ramp on a fullscreen device, present, `Reset` it windowed on the same window, and present.
fn gamma_windowed_workload() {
    const APPLIED: &str = "gamma ramp applied to layer";
    const REMOVED: &str = "gamma ramp removed from layer";
    let h = Harness::new();
    h.hold_display_mode();
    let (screen_w, screen_h) = screen_size();
    let mut pp = fullscreen_params(h.hwnd(), screen_w, screen_h);
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "fullscreen Reset");
    // Every level at half its identity value: usable, and not identity.
    let half: [u16; 256] = core::array::from_fn(|level| {
        u16::try_from(level * 128).expect("a level of the halved ramp fits u16")
    });
    h.set_gamma_ramp(
        0,
        0,
        &D3DGAMMARAMP {
            red: half,
            green: half,
            blue: half,
        },
    );
    assert_eq!(h.present(), D3D_OK, "the present that carries the ramp");
    let applied = await_logged_lines(APPLIED, 1);
    assert_eq!(applied.len(), 1, "one table reached the layer: {applied:?}");

    assert_eq!(h.reset(screen_w, screen_h), D3D_OK, "windowed Reset");
    assert_eq!(h.present(), D3D_OK, "the first windowed present");
    await_logged_lines(REMOVED, 1);
    // The read-back waits for the encoder to have replayed every frame before
    // it, so a second removal or a table sent again would be in the log now.
    let _ = h.read_pixel(1, 1);
    let removed = logged_lines(REMOVED);
    assert_eq!(
        removed.len(),
        1,
        "one removal reached the layer: {removed:?}"
    );
    let applied = logged_lines(APPLIED);
    assert_eq!(
        applied.len(),
        1,
        "no table after the windowed Reset: {applied:?}"
    );
}

/// The name the workload child of `a_fullscreen_mode_rate_paces_vsync` runs under.
const MODE_RATE_CHILD_NAME: &str = "fullscreen-mode-rate.exe";

/// A fullscreen device with vsync hands the layer the refresh rate its request names.
///
/// This pins what crosses to the layer, the vsync request, the ceiling and
/// the mode rate of each re-pacing, and not the rate frames reach the screen
/// at: whether a mode rate paces is the unix side's call per display, pinned
/// by its unit tests.
///
/// Every request is at the display's size, so the window stays as it is.
/// What the display mode does with each rate is not asserted here;
/// `a_fullscreen_mode_rate_is_set_at_the_desktop_size` pins it. Each `Reset`
/// changes the pacing the layer holds, so the `Present` after it writes one
/// line: `ONE` at half the display's rate and at the display's own rate each
/// carry that rate as the mode rate and no ceiling, a rate of 0 carries none,
/// `IMMEDIATE` drops the rate, and the windowed `Reset` names none again. The
/// lines are read from the log of a process of its own, so the rate the
/// runner's display runs at changes only the numbers.
#[test]
fn a_fullscreen_mode_rate_paces_vsync() {
    if running_as(MODE_RATE_CHILD_NAME) {
        mode_rate_workload();
        return;
    }
    run_in_private_log_child(MODE_RATE_CHILD_NAME, PRIVATE_LOG_FILTER);
}

/// Reset fullscreen at the display's size through several rates and intervals, then windowed.
fn mode_rate_workload() {
    let h = Harness::new();
    h.hold_display_mode();
    let mut mode = D3DDISPLAYMODE {
        width: 0,
        height: 0,
        refresh_rate: 0,
        format: 0,
    };
    assert_eq!(h.display_mode(&mut mode), D3D_OK, "GetDisplayMode");
    let display_hz = mode.refresh_rate;
    let slower = (display_hz / 2).max(2);
    assert!(
        slower < display_hz,
        "a {display_hz} Hz display has no slower rate above 1 to request"
    );
    let (screen_w, screen_h) = screen_size();
    let mut expected = Vec::new();
    for (interval, hz, vsync, mode_hz) in [
        (D3DPRESENT_INTERVAL_ONE, slower, "on", slower),
        (D3DPRESENT_INTERVAL_ONE, 0, "on", 0),
        (D3DPRESENT_INTERVAL_ONE, display_hz, "on", display_hz),
        (D3DPRESENT_INTERVAL_IMMEDIATE, slower, "off", 0),
    ] {
        let mut pp = fullscreen_params(h.hwnd(), screen_w, screen_h);
        pp.presentation_interval = interval;
        pp.full_screen_refresh_rate_in_hz = hz;
        assert_eq!(
            h.reset_params(&mut pp),
            D3D_OK,
            "fullscreen Reset, interval {interval:#x} at {hz} Hz on a {display_hz} Hz display"
        );
        assert_eq!(
            h.present(),
            D3D_OK,
            "the present after the fullscreen Reset, interval {interval:#x} at {hz} Hz"
        );
        expected.push((vsync.to_owned(), 0, mode_hz));
        await_repacings(&expected);
    }
    let mut pp = windowed_params(h.hwnd(), screen_w, screen_h);
    pp.presentation_interval = D3DPRESENT_INTERVAL_ONE;
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "windowed Reset");
    assert_eq!(h.present(), D3D_OK, "the present after the windowed Reset");
    expected.push(("on".to_owned(), 0, 0));
    await_repacings(&expected);
}

/// The primary display's current size and refresh rate, as user32 reports them.
fn current_mode_and_rate() -> ((u32, u32), u32) {
    (current_display_mode(), current_display_refresh_hz())
}

/// `Reset` `h` fullscreen at `size` and `hz`, then check the current mode reads `expected`.
///
/// The rate may read back 1 Hz off: a display mode with a fractional rate is
/// listed and read back at different integers (a 47.95 Hz mode is listed as
/// 47 and reads back as 48 when it is set).
fn reset_fullscreen_at(
    h: &Harness,
    size: (u32, u32),
    hz: u32,
    expected: ((u32, u32), u32),
    why: &str,
) {
    let mut pp = fullscreen_params(h.hwnd(), size.0, size.1);
    pp.full_screen_refresh_rate_in_hz = hz;
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "fullscreen Reset at {hz} Hz"
    );
    let (current, current_hz) = current_mode_and_rate();
    assert!(
        current == expected.0 && current_hz.abs_diff(expected.1) <= 1,
        "{why}: the current mode is {:?}, expected {expected:?}",
        (current, current_hz)
    );
}

/// The gap in Hz a rate to set must exceed from the registry rate.
///
/// It is twice the 1 Hz a read-back may be off: at a gap of 2 Hz a read-back
/// halfway between the two rates would pass both the "set" check and the
/// "undone" check.
const RATE_SET_MIN_GAP_HZ: u32 = 2;

/// A fullscreen `Reset` at the desktop's size sets the refresh rate it names, if user32 lists it.
///
/// The desktop is the registry mode, the one a device puts back. The rates
/// come from `EnumAdapterModes` at its size, which is user32's list for it.
/// Where that list has a rate more than [`RATE_SET_MIN_GAP_HZ`] from the
/// registry's (60 Hz when listed, else the one furthest from it), the
/// `Reset` at it leaves the current mode reporting it, a second `Reset` with
/// the same parameters keeps it (the mode is all this sees; the log's
/// "already current" line is what shows nothing was set), and each way of
/// dropping that rate puts the registry's back: a fullscreen `Reset` at a
/// rate of 0, one at a rate no list carries, and the windowed `Reset`. A
/// rate read back 1 Hz off counts as set, which is why a rate that close to
/// the registry's is never the one set. No focus change happens in between,
/// so each restore is the `Reset`'s own. Where the display lists no such
/// rate there is nothing to set, and where the current mode differs from the
/// registry mode before the test there is no baseline to come back to; that
/// half is skipped then, with a message naming the rates. A rate no list
/// carries in a session that set none leaves the mode as it was, and the
/// `Reset` still succeeds: the size is right, so nothing else depends on the
/// rate.
#[test]
fn a_fullscreen_mode_rate_is_set_at_the_desktop_size() {
    let h = Harness::new();
    h.hold_display_mode();
    let desktop = (registry_display_mode(), registry_display_refresh_hz());
    let before = current_mode_and_rate();
    let size = desktop.0;
    let listed: Vec<u32> = served_modes_of(&h)
        .into_iter()
        .filter(|&(listed_size, _)| listed_size == size)
        .map(|(_, hz)| hz)
        .collect();
    let unlisted = listed.iter().max().map_or(1000, |&top| top.max(999) + 1);
    // 60 Hz is what games ask for, so it is the rate set where it is listed
    // and far enough from the registry's; otherwise the rate furthest from it.
    let other = if 60_u32.abs_diff(desktop.1) > RATE_SET_MIN_GAP_HZ && listed.contains(&60) {
        Some(60)
    } else {
        listed
            .iter()
            .copied()
            .max_by_key(|&hz| hz.abs_diff(desktop.1))
    }
    .filter(|&hz| hz.abs_diff(desktop.1) > RATE_SET_MIN_GAP_HZ);
    if before != desktop {
        eprintln!(
            "the current mode {before:?} differs from the registry mode {desktop:?} before the \
             test, so the rate-set half is skipped"
        );
    } else if let Some(other) = other {
        let set = (size, other);
        reset_fullscreen_at(&h, size, other, set, "the listed rate is set");
        reset_fullscreen_at(
            &h,
            size,
            other,
            set,
            "a second Reset with the same parameters keeps the rate",
        );
        reset_fullscreen_at(&h, size, 0, desktop, "a rate of 0 undoes the rate set");
        reset_fullscreen_at(&h, size, other, set, "the listed rate is set again");
        reset_fullscreen_at(
            &h,
            size,
            unlisted,
            desktop,
            "an unlisted rate after a set one undoes the rate set",
        );
        reset_fullscreen_at(&h, size, other, set, "the listed rate is set a third time");
        let mut pp = windowed_params(h.hwnd(), size.0, size.1);
        assert_eq!(
            h.reset_params(&mut pp),
            D3D_OK,
            "windowed Reset after {other} Hz"
        );
        assert_eq!(
            current_mode_and_rate(),
            desktop,
            "leaving fullscreen puts the registry mode back"
        );
    } else {
        eprintln!(
            "user32 lists {listed:?} Hz at {size:?} and none is more than \
             {RATE_SET_MIN_GAP_HZ} Hz from the registry rate {} Hz, so the rate-set half is \
             skipped",
            desktop.1
        );
    }
    let before = current_mode_and_rate();
    reset_fullscreen_at(
        &h,
        before.0,
        unlisted,
        before,
        "an unlisted rate leaves the mode as it was",
    );
    let mut pp = windowed_params(h.hwnd(), before.0.0, before.0.1);
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "windowed Reset");
    let expected = if before.0 == size { before } else { desktop };
    assert_eq!(
        current_mode_and_rate(),
        expected,
        "a session that set no rate puts the registry size back and leaves the rate alone"
    );
}

/// A windowed `Reset` naming another device window moves the device onto it.
///
/// The presentation surface and the window subclass are both bound to the
/// window `CreateDevice` attached, and `Reset` re-specifies the swap chain on
/// the window its parameters name. The subclass is the observable half: after
/// the retarget a `WM_SIZE` on the new window resizes the back buffer, and one
/// on the window the device came from no longer reaches it.
#[test]
fn reset_windowed_retarget_moves_the_device_onto_the_new_window() {
    const WM_SIZE: u32 = 0x0005;
    // The client size each WM_SIZE announces, as lparam's low and high words.
    let (new_width, new_height): (isize, isize) = (400, 300);
    let (old_width, old_height): (isize, isize) = (320, 200);
    let h = Harness::new();
    let second = create_window(640, 480, false, &WindowStyle::Framed);

    let mut pp = windowed_params(second, 640, 480);
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "windowed Reset onto a second device window",
    );

    // lparam = client height << 16 | width, the shape macdrv posts.
    let _ = mtld3d_tests::os::send_message(second, WM_SIZE, 0, (new_height << 16) | new_width);
    {
        let (bb_hr, bb) = h.back_buffer(0).desc();
        assert_eq!(bb_hr, D3D_OK, "GetDesc after the resize of the new window");
        assert_eq!(
            (bb.width, bb.height),
            (400, 300),
            "a WM_SIZE on the new device window resizes the back buffer",
        );
    }

    let _ = h.send_window_message(WM_SIZE, 0, (old_height << 16) | old_width);
    {
        let (bb_hr, bb) = h.back_buffer(0).desc();
        assert_eq!(bb_hr, D3D_OK, "GetDesc after the resize of the old window");
        assert_eq!(
            (bb.width, bb.height),
            (400, 300),
            "the window the device left no longer resizes it",
        );
    }

    // The frame goes through the layer the retarget attached, so a released or
    // stale one is a failing Present or a readback of the wrong buffer rather
    // than a silent no-op.
    h.render_once(0xFF20_4060, |_| {});
    assert_pixel_eq(
        h.read_pixel(8, 8),
        0xFF20_4060,
        "the frame presented after the retarget",
    );

    // The device holds the subclass and the metal view of the second window,
    // so it goes first.
    drop(h);
    destroy_window(second);
}

/// The cursor subclass follows a windowed `Reset` onto another device window.
///
/// `WM_SETCURSOR` on the window the device presents into has to reach the
/// device's cursor state: the pointer over that window otherwise keeps the
/// class cursor while the bitmap the application set through
/// `SetCursorProperties` is realized on a window it stopped drawing in.
#[test]
fn reset_windowed_retarget_moves_the_cursor_subclass() {
    const WM_SETCURSOR: u32 = 0x0020;
    /// `WM_MOUSEMOVE` as the trigger message in `WM_SETCURSOR`'s lparam.
    const WM_MOUSEMOVE_LP: isize = 0x0200;
    const HTCLIENT: isize = 1;
    let h = Harness::new();
    let lp_client_move = (WM_MOUSEMOVE_LP << 16) | HTCLIENT;

    {
        let bitmap = h.create_offscreen_plain_surface(32, 32, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
        assert_eq!(h.set_cursor_properties_hr(0, 0, &bitmap), D3D_OK);
    }
    assert_eq!(h.show_cursor(true), 0, "cursor starts hidden");
    let ours = h.thread_cursor();
    assert_ne!(ours, 0, "ShowCursor(TRUE) must realize an HCURSOR");

    let second = create_window(640, 480, false, &WindowStyle::Framed);
    let mut pp = windowed_params(second, 640, 480);
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "windowed Reset onto a second device window",
    );

    // `Reset` clobbers device state, not the cursor the application set, so
    // the bitmap and its visibility are still the device's.
    h.set_thread_cursor(0);
    let _ = mtld3d_tests::os::send_message(second, WM_SETCURSOR, second, lp_client_move);
    assert_eq!(
        h.thread_cursor(),
        ours,
        "WM_SETCURSOR on the new device window must reach the device's cursor",
    );

    drop(h);
    destroy_window(second);
}

/// Rounds every windowed worker of the concurrent-retarget test runs at least.
const RETARGET_ROUNDS: u32 = 16;

/// Fullscreen round trips the windowed workers keep retargeting through.
const FULLSCREEN_TRIPS: u32 = 8;

/// Rounds a windowed worker stops at even if the fullscreen worker is slow.
const MAX_RETARGET_ROUNDS: u32 = 2000;

/// How long workers wait for a concurrent-retarget handshake or transition.
const FULLSCREEN_PROGRESS_TIMEOUT: Duration = Duration::from_secs(30);

/// Time the fullscreen worker withholds its ownership signal once the windowed workers are ready.
const DELAYED_FULLSCREEN_START: Duration = Duration::from_millis(100);

/// Wait for every windowed worker to reach one handshake boundary.
fn wait_for_windowed_workers(
    receiver: &Receiver<()>,
    workers: usize,
    boundary: &str,
) -> Result<(), String> {
    for reached in 0..workers {
        match receiver.recv_timeout(FULLSCREEN_PROGRESS_TIMEOUT) {
            Ok(()) => {}
            Err(RecvTimeoutError::Timeout) => {
                return Err(format!(
                    "only {reached} of {workers} windowed workers reached {boundary} within {} \
                     seconds",
                    FULLSCREEN_PROGRESS_TIMEOUT.as_secs(),
                ));
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err(format!(
                    "a windowed worker stopped before all {workers} reached {boundary}"
                ));
            }
        }
    }
    Ok(())
}

/// Publish a fullscreen transition to every windowed worker.
fn publish_transition(senders: &[Sender<u32>], trips: u32) -> Result<(), String> {
    for (index, sender) in senders.iter().enumerate() {
        if sender.send(trips).is_err() {
            return Err(format!(
                "windowed worker {index} stopped before fullscreen trip {trips}"
            ));
        }
    }
    Ok(())
}

/// Wait until the fullscreen worker signals that it owns the display mode.
fn wait_for_fullscreen_start(receiver: &Receiver<u32>) -> Result<(), String> {
    match receiver.recv_timeout(FULLSCREEN_PROGRESS_TIMEOUT) {
        Ok(0) => Ok(()),
        Ok(trips) => Err(format!(
            "the first fullscreen progress signal was trip {trips}, not the ownership signal"
        )),
        Err(RecvTimeoutError::Timeout) => Err(format!(
            "the fullscreen worker did not signal display-mode ownership within {} seconds",
            FULLSCREEN_PROGRESS_TIMEOUT.as_secs(),
        )),
        Err(RecvTimeoutError::Disconnected) => {
            Err("the fullscreen worker stopped before signalling display-mode ownership".to_owned())
        }
    }
}

/// Wait for the fullscreen worker to publish its next transition.
fn wait_for_transition(receiver: &Receiver<u32>, previous: u32) -> Result<u32, String> {
    match receiver.recv_timeout(FULLSCREEN_PROGRESS_TIMEOUT) {
        Ok(trips) => Ok(trips),
        Err(RecvTimeoutError::Timeout) => Err(format!(
            "the fullscreen worker made no progress after {previous} round trips for {} seconds",
            FULLSCREEN_PROGRESS_TIMEOUT.as_secs(),
        )),
        Err(RecvTimeoutError::Disconnected) => Err(format!(
            "the fullscreen worker stopped after {previous} of {FULLSCREEN_TRIPS} round trips"
        )),
    }
}

/// A `WM_SIZE` lparam: the client height in the high word, the width in the low.
fn client_size_lparam(width: u32, height: u32) -> isize {
    isize::try_from((height << 16) | width).expect("a client size fits 16 bits per axis")
}

/// Retarget one windowed device between its two windows, checking its messages each round.
///
/// Every round moves the device onto the other window with a windowed
/// `Reset`, then sends that window a `WM_SIZE` and a `WM_SETCURSOR` and reads
/// the back buffer and this thread's cursor back; a `WM_SIZE` on the window
/// the device left has to change nothing. Runs `RETARGET_ROUNDS` rounds at
/// least, and on until the fullscreen worker has completed `FULLSCREEN_TRIPS`
/// round trips, so the rounds overlap its window moves. A worker that runs a
/// full burst without a new transition waits for bounded progress instead of
/// consuming the total round cap. `Ok` carries the rounds run; `Err` names the
/// first message that missed the device or the bound that expired.
fn retarget_and_check_messages(
    h: &Harness,
    second: usize,
    ours: usize,
    progress: &Receiver<u32>,
    started: &Sender<()>,
) -> Result<u32, String> {
    const WM_SIZE: u32 = 0x0005;
    const WM_SETCURSOR: u32 = 0x0020;
    /// `WM_MOUSEMOVE` as the trigger message in `WM_SETCURSOR`'s lparam.
    const WM_MOUSEMOVE_LP: isize = 0x0200;
    const HTCLIENT: isize = 1;
    let lp_client_move = (WM_MOUSEMOVE_LP << 16) | HTCLIENT;
    let mut round = 0;
    wait_for_fullscreen_start(progress)?;
    let mut observed_transitions = 0;
    let mut rounds_without_transition = 0;
    while round < MAX_RETARGET_ROUNDS
        && (round < RETARGET_ROUNDS || observed_transitions < FULLSCREEN_TRIPS)
    {
        let even = round.is_multiple_of(2);
        let (target, left) = if even {
            (second, h.hwnd())
        } else {
            (h.hwnd(), second)
        };
        let (width, height): (u32, u32) = if even { (400, 300) } else { (320, 200) };

        let mut pp = windowed_params(target, 640, 480);
        if round == 0 {
            started.send(()).map_err(|_| {
                "the fullscreen worker stopped before windowed work began".to_owned()
            })?;
        }
        let hr = h.reset_params(&mut pp);
        if hr != D3D_OK {
            return Err(format!(
                "round {round}: windowed Reset onto window {target:#x} failed: 0x{hr:08X}"
            ));
        }

        let _ =
            mtld3d_tests::os::send_message(target, WM_SIZE, 0, client_size_lparam(width, height));
        let hr = h.test_cooperative_level();
        if hr != D3D_OK {
            return Err(format!(
                "round {round}: WM_SIZE {width}x{height} on device window {target:#x} left the \
                 device unavailable: TestCooperativeLevel returned 0x{hr:08X}"
            ));
        }
        let (hr, bb) = h.back_buffer(0).desc();
        if hr != D3D_OK {
            return Err(format!(
                "round {round}: GetDesc after the resize failed: 0x{hr:08X}"
            ));
        }
        if (bb.width, bb.height) != (width, height) {
            return Err(format!(
                "round {round}: WM_SIZE {width}x{height} on the device window {target:#x} left \
                 the back buffer at {}x{}",
                bb.width, bb.height,
            ));
        }

        let _ = mtld3d_tests::os::send_message(left, WM_SIZE, 0, client_size_lparam(200, 150));
        let (_, bb) = h.back_buffer(0).desc();
        if (bb.width, bb.height) != (width, height) {
            return Err(format!(
                "round {round}: WM_SIZE on the window the device left {left:#x} resized its back \
                 buffer to {}x{}",
                bb.width, bb.height,
            ));
        }

        h.set_thread_cursor(0);
        let _ = mtld3d_tests::os::send_message(target, WM_SETCURSOR, target, lp_client_move);
        let cursor = h.thread_cursor();
        if cursor != ours {
            return Err(format!(
                "round {round}: WM_SETCURSOR on the device window {target:#x} realized cursor \
                 {cursor:#x}, the device's is {ours:#x}"
            ));
        }
        // A mode-set broadcasts `WM_DISPLAYCHANGE` to every window and waits
        // for each to answer; the pump is that answer.
        let _ = h.pump();
        round += 1;
        rounds_without_transition += 1;
        while let Ok(transitions) = progress.try_recv() {
            if transitions > observed_transitions {
                observed_transitions = transitions;
                rounds_without_transition = 0;
            }
        }
        if round >= RETARGET_ROUNDS
            && observed_transitions < FULLSCREEN_TRIPS
            && rounds_without_transition >= RETARGET_ROUNDS
        {
            observed_transitions = wait_for_transition(progress, observed_transitions)?;
            rounds_without_transition = 0;
        }
    }
    if round == MAX_RETARGET_ROUNDS && observed_transitions < FULLSCREEN_TRIPS {
        return Err(format!(
            "reached the {MAX_RETARGET_ROUNDS}-round bound before the fullscreen worker completed \
             {FULLSCREEN_TRIPS} round trips"
        ));
    }
    Ok(round)
}

/// Take one device through the required fullscreen round trips.
///
/// Each round trip is the `Reset` pair that moves the device's window: onto
/// the monitor at the display's own resolution, which is a settable mode
/// wherever the suite runs, and back to a windowed 640x480. `Ok` carries the
/// round trips completed; `Err` names the first `Reset` that failed.
fn cycle_fullscreen(
    h: &Harness,
    progress: &[Sender<u32>],
    finished: &AtomicUsize,
) -> Result<u32, String> {
    let mut trips = 0;
    while trips < FULLSCREEN_TRIPS {
        if finished.load(Ordering::Acquire) != 0 {
            return Err(format!(
                "a windowed worker stopped after {trips} of {FULLSCREEN_TRIPS} round trips"
            ));
        }
        let (screen_w, screen_h) = screen_size();
        let mut pp = fullscreen_params(h.hwnd(), screen_w, screen_h);
        let hr = h.reset_params(&mut pp);
        if hr != D3D_OK {
            return Err(format!(
                "round trip {trips}: fullscreen Reset failed: 0x{hr:08X}"
            ));
        }
        let mut pp = windowed_params(h.hwnd(), 640, 480);
        let hr = h.reset_params(&mut pp);
        if hr != D3D_OK {
            return Err(format!(
                "round trip {trips}: windowed Reset failed: 0x{hr:08X}"
            ));
        }
        trips += 1;
        publish_transition(progress, trips)?;
    }
    Ok(trips)
}

fn concurrent_retarget_failures(
    windowed: &[Result<u32, String>],
    fullscreen: &Result<u32, String>,
) -> Vec<String> {
    let mut failures = Vec::new();
    for (index, outcome) in windowed.iter().enumerate() {
        match outcome {
            Ok(rounds) if *rounds < RETARGET_ROUNDS => failures.push(format!(
                "windowed device {index} ran {rounds} rounds, fewer than {RETARGET_ROUNDS}"
            )),
            Err(failure) => failures.push(format!("windowed device {index}: {failure}")),
            Ok(_) => {}
        }
    }
    match fullscreen {
        Ok(trips) if *trips < FULLSCREEN_TRIPS => failures.push(format!(
            "the fullscreen device made {trips} round trips, fewer than the {FULLSCREEN_TRIPS} \
             the windowed rounds overlap with"
        )),
        Err(failure) => failures.push(format!("fullscreen device: {failure}")),
        Ok(_) => {}
    }
    failures
}

#[test]
fn concurrent_retarget_outcomes_report_every_returned_failure() {
    let windowed = [
        Err("the fullscreen worker stopped after 2 of 8 round trips".to_owned()),
        Ok(RETARGET_ROUNDS - 1),
        Ok(RETARGET_ROUNDS),
    ];
    let fullscreen = Err("round trip 2: fullscreen Reset failed: 0xC0000001".to_owned());

    assert_eq!(
        concurrent_retarget_failures(&windowed, &fullscreen),
        [
            "windowed device 0: the fullscreen worker stopped after 2 of 8 round trips",
            "windowed device 1 ran 15 rounds, fewer than 16",
            "fullscreen device: round trip 2: fullscreen Reset failed: 0xC0000001",
        ],
    );
    assert_eq!(
        concurrent_retarget_failures(&[Ok(RETARGET_ROUNDS)], &Ok(FULLSCREEN_TRIPS - 1)),
        [
            "the fullscreen device made 7 round trips, fewer than the 8 the windowed rounds overlap with"
        ],
    );
    assert!(
        concurrent_retarget_failures(
            &[Ok(RETARGET_ROUNDS), Ok(RETARGET_ROUNDS + 1)],
            &Ok(FULLSCREEN_TRIPS + 1),
        )
        .is_empty(),
        "workers at or above their bounds have no failures",
    );
}

/// Retargets on several threads keep their messages while another device moves its window.
///
/// Three threads each own a windowed device and a second window and move the
/// device back and forth between the two, checking after every move that a
/// `WM_SIZE` on the device window resizes that device's back buffer, that a
/// `WM_SIZE` on the window it left does not, and that a `WM_SETCURSOR` on the
/// device window realizes that device's cursor. A fourth thread takes its own
/// device in and out of fullscreen the whole time, so the checks land inside
/// its window moves. A device's window management filters the messages its
/// own moves bounce back, and that filter has to be the window's: one that
/// is shared by every device in the process sends the other devices'
/// messages to the default procedure for the duration of the move, so the
/// back buffer stays at the size the `Reset` gave it and the class cursor
/// replaces the device's. The fullscreen worker holds the session's display
/// mode from the creation of its device to the end of the test, and the
/// windowed workers are spawned only once it does, so no other test sets a
/// mode while a windowed worker's windows wait without answering messages.
/// It waits until all three windowed workers are held at the start boundary,
/// then signals its ownership of the display mode to release them, so a
/// delayed fullscreen start cannot consume the bounded retarget rounds.
/// After release, every windowed worker enters a measured round before the
/// fullscreen cycles begin, and each pauses after a bounded burst without
/// fullscreen progress. Every device and window is created and torn down one
/// thread at a time: the driver's window teardown and another thread's
/// window update take two locks in opposite orders.
#[test]
fn concurrent_retargets_deliver_every_window_message_to_its_own_device() {
    const WINDOWED_WORKERS: usize = 3;
    let finished = AtomicUsize::new(0);
    let one_at_a_time = Mutex::new(());
    let done = Barrier::new(WINDOWED_WORKERS + 1);
    let (holding_sender, holding_receiver) = channel();
    let (ready_sender, ready_receiver) = channel();
    let (started_sender, started_receiver) = channel();
    let (progress_senders, progress_receivers): (Vec<_>, Vec<_>) =
        (0..WINDOWED_WORKERS).map(|_| channel()).unzip();

    std::thread::scope(|scope| {
        let fullscreen = spawn_scoped(scope, {
            let done = &done;
            let finished = &finished;
            let one_at_a_time = &one_at_a_time;
            move || {
                let h = {
                    let _serial = one_at_a_time.lock().unwrap_or_else(PoisonError::into_inner);
                    let h = Harness::new();
                    // Held for the whole test, and taken before a windowed
                    // worker exists: a mode-set waits for every window to
                    // answer its `WM_DISPLAYCHANGE`, and a windowed worker
                    // waiting for this one answers nothing, so another
                    // test's mode-set in that span would hold the mode
                    // until the workers' bounded waits expire.
                    h.hold_display_mode();
                    h
                };
                // The parent is gone only if it failed, which ends the test.
                let _ = holding_sender.send(());
                let outcome = wait_for_windowed_workers(
                    &ready_receiver,
                    WINDOWED_WORKERS,
                    "the fullscreen ownership boundary",
                )
                .and_then(|()| {
                    std::thread::sleep(DELAYED_FULLSCREEN_START);
                    match started_receiver.try_recv() {
                        Err(TryRecvError::Empty) => Ok(()),
                        Ok(()) => Err(
                            "a windowed worker began retargeting before the fullscreen worker \
                             signalled its ownership of the display mode"
                                .to_owned(),
                        ),
                        Err(TryRecvError::Disconnected) => {
                            Err("a windowed worker stopped during the delayed start".to_owned())
                        }
                    }
                })
                .and_then(|()| publish_transition(&progress_senders, 0))
                .and_then(|()| {
                    wait_for_windowed_workers(
                        &started_receiver,
                        WINDOWED_WORKERS,
                        "the first measured round",
                    )
                })
                .and_then(|()| cycle_fullscreen(&h, &progress_senders, finished));
                drop(progress_senders);
                done.wait();
                let _serial = one_at_a_time.lock().unwrap_or_else(PoisonError::into_inner);
                drop(h);
                outcome
            }
        });
        // No windowed worker is spawned before the fullscreen worker holds
        // the display mode; the wait is for a test that holds it now.
        assert!(
            holding_receiver
                .recv_timeout(FULLSCREEN_PROGRESS_TIMEOUT)
                .is_ok(),
            "the fullscreen worker did not take the display mode within {} seconds; it is {}",
            FULLSCREEN_PROGRESS_TIMEOUT.as_secs(),
            display_mode_holder(),
        );
        let windowed: Vec<_> = progress_receivers
            .into_iter()
            .map(|progress| {
                let done = &done;
                let finished = &finished;
                let one_at_a_time = &one_at_a_time;
                let ready_sender = ready_sender.clone();
                let started_sender = started_sender.clone();
                spawn_scoped(scope, move || {
                    let (h, second, ours) = {
                        let _serial = one_at_a_time.lock().unwrap_or_else(PoisonError::into_inner);
                        let h = Harness::new();
                        let second = create_window(640, 480, false, &WindowStyle::Framed);
                        {
                            let bitmap = h.create_offscreen_plain_surface(
                                32,
                                32,
                                D3DFMT_A8R8G8B8,
                                D3DPOOL_SCRATCH,
                            );
                            assert_eq!(h.set_cursor_properties_hr(0, 0, &bitmap), D3D_OK);
                        }
                        assert_eq!(h.show_cursor(true), 0, "cursor starts hidden");
                        let ours = h.thread_cursor();
                        assert_ne!(ours, 0, "ShowCursor(TRUE) must realize an HCURSOR");
                        (h, second, ours)
                    };
                    let outcome = ready_sender
                        .send(())
                        .map_err(|_| {
                            "the fullscreen worker stopped before the start boundary".to_owned()
                        })
                        .and_then(|()| {
                            retarget_and_check_messages(
                                &h,
                                second,
                                ours,
                                &progress,
                                &started_sender,
                            )
                        });
                    finished.fetch_add(1, Ordering::AcqRel);
                    done.wait();
                    let _serial = one_at_a_time.lock().unwrap_or_else(PoisonError::into_inner);
                    drop(h);
                    destroy_window(second);
                    outcome
                })
            })
            .collect();
        drop(ready_sender);
        drop(started_sender);

        let windowed_outcomes: Vec<_> = windowed
            .into_iter()
            .map(|worker| worker.join().expect("a windowed worker panicked"))
            .collect();
        let fullscreen_outcome = fullscreen.join().expect("the fullscreen worker panicked");
        let failures = concurrent_retarget_failures(&windowed_outcomes, &fullscreen_outcome);
        assert!(
            failures.is_empty(),
            "concurrent retarget worker failures:\n{}",
            failures.join("\n"),
        );
    });
}

#[test]
fn create_fullscreen_honors_the_requested_resolution() {
    if !display_lists_640x480() {
        return;
    }
    let h = fullscreen_harness(640, 480);

    // Read after the create: the metric answers in the mode while one is set.
    let (screen_w, screen_h) = screen_size();
    let rect = h.window_rect();
    assert_eq!(
        (
            u32::try_from(rect.right - rect.left).expect("width is positive"),
            u32::try_from(rect.bottom - rect.top).expect("height is positive")
        ),
        (screen_w, screen_h),
        "a fullscreen create covers the monitor, which is the mode",
    );
    let (bb_hr, bb) = h.back_buffer(0).desc();
    assert_eq!(bb_hr, D3D_OK, "GetDesc on the fullscreen backbuffer");
    assert_eq!(
        (bb.width, bb.height),
        (640, 480),
        "back buffer keeps the requested mode",
    );
    let mut mode = D3DDISPLAYMODE {
        width: 0,
        height: 0,
        refresh_rate: 0,
        format: 0,
    };
    assert_eq!(h.display_mode(&mut mode), D3D_OK, "GetDisplayMode");
    assert_eq!(
        (mode.width, mode.height),
        (640, 480),
        "GetDisplayMode reports the requested mode",
    );
}

/// A `WM_SIZE` that arrives during a fullscreen device's release resizes nothing.
///
/// Releasing a fullscreen device gives the window back. The mode restore is the
/// first thing the release does to the window, and where the mode-set is real
/// the window manager answers it with a `WM_SIZE` for the restored window
/// trimmed to the visible frame, delivered inside the restore call itself,
/// before the device's own window moves are guarded. Under the test prefix's
/// emulated mode-set nothing answers, so a second thread stands in for the
/// window manager: a cross-thread `SendMessage` waits until the window's thread
/// next pumps, which is that restore. A release that answered the message would
/// destroy the back buffer, its sRGB twin and the depth texture a second time
/// and leak their replacements, which can end the process. The unix side
/// refuses a destroy of a handle that is no longer live, and a build with
/// debug assertions ends the process at that refusal, which is what makes this
/// test fail without the guard.
#[test]
fn releasing_a_fullscreen_device_ignores_a_resize_during_the_release() {
    const WM_SIZE: u32 = 0x0005;
    if !display_lists_640x480() {
        return;
    }
    let h = Harness::with_depth();
    let mut pp = fullscreen_params(h.hwnd(), 640, 480);
    pp.enable_auto_depth_stencil = 1;
    pp.auto_depth_stencil_format = D3DFMT_D24S8;
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "Reset to fullscreen 640x480"
    );
    {
        let (bb_hr, bb) = h.back_buffer(0).desc();
        assert_eq!(bb_hr, D3D_OK, "GetDesc on the fullscreen back buffer");
        assert_eq!(
            (bb.width, bb.height),
            (640, 480),
            "the mode is the back buffer"
        );
    }

    // The stand-in for the window manager: a size the back buffer does not
    // have, sent from another thread so it queues until the release pumps.
    let hwnd = h.hwnd();
    let armed = Barrier::new(2);
    std::thread::scope(|scope| {
        let sender = spawn_scoped(scope, || {
            armed.wait();
            let _ = mtld3d_tests::os::send_message(hwnd, WM_SIZE, 0, (0x1C8 << 16) | 0x258);
        });
        armed.wait();
        // Long enough for the sender to reach its `SendMessage` and block there;
        // a message that arrives after the release is pumped harmlessly below.
        std::thread::sleep(std::time::Duration::from_millis(100));

        assert_eq!(
            h.release_device(),
            0,
            "the harness held the only device reference"
        );
        assert!(h.pump(), "no WM_QUIT expected");
        sender
            .join()
            .expect("the sender thread ends once its message is answered");
    });
    let rect = h.window_rect();
    assert!(
        rect.right - rect.left > 0 && rect.bottom - rect.top > 0,
        "the window outlived the device: {rect:?}",
    );
}

#[test]
fn fullscreen_window_reasserts_monitor_rect_after_external_resize() {
    if !display_lists_640x480() {
        return;
    }
    let h = fullscreen_harness(640, 480);
    let (screen_w, screen_h) = screen_size();

    // The move a self-managing game makes after a mode change: apply the
    // mode's outer rect to its own window (GMmark2 does exactly this after
    // every fullscreen Reset). Native D3D9 leaves the app-set rect in
    // place until window events are processed and only then restores the
    // monitor rect, so the re-cover must not fire synchronously inside
    // the SetWindowPos call.
    mtld3d_tests::os::set_window_pos(h.hwnd(), 0, 0, 520, 418);
    let rect = h.window_rect();
    assert_eq!(
        (rect.right - rect.left, rect.bottom - rect.top),
        (520, 418),
        "the app-set rect survives its own SetWindowPos call",
    );

    // Coverage, not equality: this is the first rect in the test the window
    // manager has had a chance to answer, and its answer can be a pixel
    // larger than the monitor when a monitor dimension does not land on its
    // coordinate grid. Such a window covers the display, which is what a
    // fullscreen window owes, so the assertion reads the same rule the
    // re-cover does.
    assert!(h.pump(), "no WM_QUIT expected");
    let rect = h.window_rect();
    let covered = (
        u32::try_from(rect.right - rect.left).expect("width is positive"),
        u32::try_from(rect.bottom - rect.top).expect("height is positive"),
    );
    assert!(
        mtld3d_core::fullscreen_resize::covers_monitor(covered, (screen_w, screen_h)),
        "processing window events re-covers the monitor: {covered:?} against ({screen_w}, {screen_h})",
    );
    let (bb_hr, bb) = h.back_buffer(0).desc();
    assert_eq!(bb_hr, D3D_OK, "GetDesc after the external resize");
    assert_eq!(
        (bb.width, bb.height),
        (640, 480),
        "the back buffer never follows an external resize",
    );
}

/// A fullscreen window an application gives no height covers the monitor again.
///
/// Fallout 3 moves its window, once it is back from minimised, to a rect
/// whose top and bottom are swapped. user32 makes that a window of no height
/// below the screen, so nothing of it is left to see or to click. It is
/// answered like any other resize of a fullscreen window: the rect stays
/// until the window's messages are processed and covers the monitor after.
#[test]
fn a_fullscreen_window_given_no_height_covers_the_monitor_again() {
    if !display_lists_640x480() {
        return;
    }
    let h = fullscreen_harness(640, 480);

    set_window_pos(h.hwnd(), 0, 480, 640, -480);
    assert_eq!(
        rect_size(h.window_rect()),
        (640, 0),
        "user32 gives the window no height",
    );

    assert!(h.pump(), "no WM_QUIT expected");
    assert_covers_the_monitor(&h);
}

/// The width and height of a window rect.
fn rect_size(rect: Rect) -> (u32, u32) {
    (
        u32::try_from(rect.right - rect.left).expect("width is not negative"),
        u32::try_from(rect.bottom - rect.top).expect("height is not negative"),
    )
}

fn assert_covers_the_monitor(h: &Harness) {
    let (size, screen) = (rect_size(h.window_rect()), screen_size());
    assert!(
        mtld3d_core::fullscreen_resize::covers_monitor(size, screen),
        "the window covers the monitor: {size:?} against {screen:?}",
    );
}

/// A fullscreen window minimised before the device covers the monitor again stays minimised.
///
/// The application gives its window no height and minimises it before it
/// processes the window's messages. The answer to the first size then finds a
/// minimised window, which it leaves alone. Once the window is restored, to
/// the rect of no height, it covers the monitor again.
#[test]
fn a_fullscreen_window_minimised_before_it_is_covered_again_stays_minimised() {
    if !display_lists_640x480() {
        return;
    }
    let h = fullscreen_harness(640, 480);
    let minimised = || window_long(h.hwnd(), GWL_STYLE) & WS_MINIMIZE != 0;
    assert!(h.pump(), "no WM_QUIT expected");

    set_window_pos(h.hwnd(), 0, 480, 640, -480);
    minimize_window(h.hwnd());
    let rect = h.window_rect();
    assert!(minimised(), "the window is minimised");
    assert!(h.pump(), "no WM_QUIT expected");
    assert!(minimised(), "processing window events leaves it minimised");
    assert_eq!(h.window_rect(), rect, "and where the minimise put it");

    let _ = send_message(h.hwnd(), WM_SYSCOMMAND, SC_RESTORE, 0);
    assert!(!minimised(), "the window is restored");
    assert!(h.pump(), "no WM_QUIT expected");
    assert_covers_the_monitor(&h);
}

/// A minimised fullscreen window comes back when its procedure keeps the restore command.
///
/// The command is what a click on the window's Dock tile sends. D3D9 has the
/// default procedure carry it out before the application's procedure sees it,
/// so an application that never passes a `WM_SYSCOMMAND` on is restored too,
/// and still receives the command once.
#[test]
fn a_fullscreen_window_whose_procedure_keeps_the_restore_command_comes_back() {
    if !display_lists_640x480() {
        return;
    }
    let h = fullscreen_harness(640, 480);
    let minimised = || window_long(h.hwnd(), GWL_STYLE) & WS_MINIMIZE != 0;
    keep_commands(h.hwnd());

    minimize_window(h.hwnd());
    assert!(h.pump(), "no WM_QUIT expected");
    assert!(minimised(), "the window is minimised");

    let _ = send_message(h.hwnd(), WM_SYSCOMMAND, SC_RESTORE, 0);
    assert!(!minimised(), "the restore command restores the window");
    assert_eq!(
        kept_commands(h.hwnd()),
        1,
        "the application's procedure receives the command once",
    );

    assert!(h.pump(), "no WM_QUIT expected");
    assert_covers_the_monitor(&h);
}

/// A fullscreen device sets the requested mode through user32, like native.
///
/// The test legs run with Wine's `EmulateModeset`, which compatdb's built-in
/// `emulate_modeset` rule sets in every process, so the mode-set is
/// virtual: win32u answers every metric in the mode and maps mouse input
/// into it. The invariant that keeps a game's clicks on its UI is the client
/// rect equalling the back buffer, which only a mode-set can produce while
/// the window covers the monitor.
#[test]
fn reset_fullscreen_sets_the_display_mode() {
    if !display_lists_640x480() {
        return;
    }
    let h = Harness::new();
    // Held from before the first read of the mode to the end of the test:
    // the windowed Reset and the release below are read against `native`.
    h.hold_display_mode();
    let native = current_display_mode();
    let windowed_client = h.client_size();
    assert_ne!(
        native,
        (640, 480),
        "the desktop is not already at the test mode"
    );

    let mut pp = fullscreen_params(h.hwnd(), 640, 480);
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "fullscreen Reset");
    assert_eq!(
        current_display_mode(),
        (640, 480),
        "a fullscreen Reset at a settable mode sets that display mode",
    );
    assert_eq!(
        screen_size(),
        (640, 480),
        "GetSystemMetrics answers in the mode",
    );
    assert_eq!(
        h.client_size(),
        (640, 480),
        "the client rect is the mode, so mouse coordinates arrive in back-buffer space",
    );
    let rect = h.window_rect();
    assert_eq!(
        (rect.right - rect.left, rect.bottom - rect.top),
        (640, 480),
        "the window covers the monitor, which is the mode",
    );
    let (bb_hr, bb) = h.back_buffer(0).desc();
    assert_eq!(bb_hr, D3D_OK, "GetDesc on the fullscreen backbuffer");
    assert_eq!((bb.width, bb.height), (640, 480), "back buffer is the mode");

    assert_eq!(h.reset(640, 480), D3D_OK, "windowed Reset");
    assert_eq!(
        current_display_mode(),
        native,
        "leaving fullscreen restores the registry display mode",
    );
    assert_eq!(
        h.client_size(),
        windowed_client,
        "the windowed client rect comes back with the desktop mode",
    );

    let mut pp = fullscreen_params(h.hwnd(), 640, 480);
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "second fullscreen Reset");
    assert_eq!(current_display_mode(), (640, 480), "mode set again");
    // The harness keeps the session's display mode until it is dropped, so
    // the device is released by itself and the mode read before another
    // test can set one.
    assert_eq!(h.release_device(), 0, "the device is fully released");
    assert_eq!(
        current_display_mode(),
        native,
        "releasing a fullscreen device restores the registry display mode",
    );
}

/// The focus half of the mode contract: restore on deactivation, re-set on activation.
#[test]
fn fullscreen_device_restores_the_mode_on_deactivation_and_re_sets_it_on_activation() {
    if !display_lists_640x480() {
        return;
    }
    let h = fullscreen_harness(640, 480);
    assert_eq!(
        current_display_mode(),
        (640, 480),
        "fullscreen create sets the mode"
    );
    // The registry mode rather than the mode current before the create:
    // another test's device may have been fullscreen then.
    let native = registry_display_mode();
    assert_ne!(native, (640, 480), "the desktop is not at the test mode");

    h.send_window_message(WM_ACTIVATEAPP, 0, 0);
    assert_eq!(
        current_display_mode(),
        native,
        "WM_ACTIVATEAPP FALSE puts the registry display mode back",
    );

    // The re-set is posted from the activation and runs when the game next
    // pumps messages, so it can never run inside a Reset in flight.
    h.send_window_message(WM_ACTIVATEAPP, 1, 0);
    assert!(h.pump(), "no WM_QUIT expected");
    assert_eq!(
        current_display_mode(),
        (640, 480),
        "WM_ACTIVATEAPP TRUE re-sets the device's mode",
    );
    let rect = h.window_rect();
    assert_eq!(
        (rect.right - rect.left, rect.bottom - rect.top),
        (640, 480),
        "the window covers the monitor again",
    );
}

/// A visible window of the test's thread made the foreground window.
///
/// The activation a fullscreen device takes is measured against it. Its own
/// activation is a focus change, which a fullscreen device of another test
/// would answer by putting the registry mode back, so the caller holds the
/// display mode first.
///
/// Wine's mac driver hands the activation to the Cocoa window on the main
/// thread and reports the Cocoa focus back as an event the window's thread
/// reads when it next looks at its queue. Such an event arriving during the
/// device's mode-set would hand the activation back to the bystander, so the
/// thread pumps until the Cocoa side has settled before the device is made.
fn foreground_bystander() -> usize {
    let bystander = create_window(320, 240, true, &WindowStyle::Framed);
    assert!(
        foreground_window(bystander),
        "SetForegroundWindow on the bystander"
    );
    settle_activation();
    assert_eq!(
        activation(),
        Activation::all(bystander),
        "the bystander holds the activation before the device goes fullscreen",
    );
    bystander
}

/// Pump until no message arrives and the activation stays put for a quiet spell.
///
/// Gives the Cocoa side of an activation change time to report back. Capped,
/// so a queue that never settles ends the wait and the caller's assertion
/// reports what the activation is then.
fn settle_activation() {
    const QUIET: Duration = Duration::from_millis(150);
    const CAP: Duration = Duration::from_secs(2);
    assert!(pump_until_quiet(QUIET, CAP), "no WM_QUIT expected");
}

/// A fullscreen `CreateDevice` activates the focus window, as native D3D9 does.
///
/// The device is created on a hidden window, with no focus window, while
/// another window of the thread is the foreground window. The device window
/// then stands in for the focus window, and once the create returns it is the
/// foreground, active and focus window: a game that never activates its own
/// window takes keyboard input from this alone. It still is once the thread
/// has read what the window system reported back.
#[test]
fn fullscreen_create_activates_the_focus_window() {
    let h = Harness::factory_only();
    h.hold_display_mode();
    let bystander = foreground_bystander();
    let mut pp = fullscreen_params(0, 640, 480);
    let (hr, observed) = h.create_device_observed(&mut pp, |hwnd| {
        let returned = activation();
        settle_activation();
        (hwnd, returned, activation())
    });
    destroy_window(bystander);
    assert_eq!(hr, D3D_OK, "fullscreen CreateDevice");
    let (hwnd, returned, settled) = observed;
    assert_eq!(
        returned,
        Activation::all(hwnd),
        "a fullscreen create activates the device window, the focus window when none is named",
    );
    assert_eq!(
        settled,
        Activation::all(hwnd),
        "the device window keeps the activation once the thread has pumped",
    );
}

/// A `Reset` from windowed to fullscreen activates the focus window, as a fullscreen create does.
///
/// The windowed device's window is hidden and another window of the thread
/// is the foreground window. `D3DCREATE_NOWINDOWCHANGES` leaves the window's
/// style, rect and visibility to the application, but not the activation:
/// native D3D9 activates the focus window under the flag too.
#[test]
fn fullscreen_reset_activates_the_focus_window() {
    for flags in [
        D3DCREATE_HARDWARE_VERTEXPROCESSING,
        D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_NOWINDOWCHANGES,
    ] {
        let h = Harness::create(&HarnessConfig {
            behavior_flags: flags,
            ..HarnessConfig::default()
        });
        h.hold_display_mode();
        let bystander = foreground_bystander();
        let mut pp = fullscreen_params(h.hwnd(), 640, 480);
        let hr = h.reset_params(&mut pp);
        let returned = activation();
        settle_activation();
        let settled = activation();
        destroy_window(bystander);
        assert_eq!(hr, D3D_OK, "fullscreen Reset (flags {flags:#x})");
        assert_eq!(
            returned,
            Activation::all(h.hwnd()),
            "a Reset to fullscreen activates the device window (flags {flags:#x})",
        );
        assert_eq!(
            settled,
            Activation::all(h.hwnd()),
            "the device window keeps the activation once the thread has pumped (flags {flags:#x})",
        );
    }
}

#[test]
fn show_cursor_previous_state_survives_wm_size() {
    // A WM_SIZE that arrives before the game ever showed the cursor must not
    // leak into ShowCursor's previous-state bookkeeping: the first
    // ShowCursor(TRUE) after SetCursorProperties reports the cursor hidden.
    const WM_SIZE: u32 = 0x0005;
    let h = Harness::new();

    // Same-size WM_SIZE (lparam = client height << 16 | width), which leaves
    // the back buffer alone (apply_auto_resize no-ops on equal dims).
    let (width, height): (isize, isize) = (640, 480);
    h.send_window_message(WM_SIZE, 0, (height << 16) | width);

    let cursor = h.create_offscreen_plain_surface(32, 32, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
    assert_eq!(h.set_cursor_properties_hr(0, 0, &cursor), D3D_OK);
    assert_eq!(
        h.show_cursor(true),
        0,
        "first ShowCursor(TRUE) must report the cursor previously hidden \
         even after a WM_SIZE",
    );
    assert_eq!(
        h.show_cursor(true),
        1,
        "second ShowCursor(TRUE) reports the cursor previously shown",
    );
    assert_eq!(
        h.show_cursor(false),
        1,
        "ShowCursor(FALSE) reports previously shown",
    );
}

#[test]
fn cursor_realization_recovers_from_external_clobber() {
    // Entering the window does not re-apply a previously-set cursor: the
    // display shows whatever the last SetCursor pushed, and while the pointer
    // is outside, the native cursor takes over. Both re-entry paths must
    // therefore PUSH the current cursor rather than assume it still sticks:
    // a consumed WM_SETCURSOR (even when not dirty) and ShowCursor (even
    // without a visibility transition). Gating realization on a visibility
    // transition would leave the in-game cursor invisible after a
    // pointer-outside startup until the game's next full hide/show cycle.
    const WM_SETCURSOR: u32 = 0x0020;
    /// `WM_MOUSEMOVE` as the trigger message in `WM_SETCURSOR`'s lparam.
    const WM_MOUSEMOVE_LP: isize = 0x0200;
    const HTCLIENT: isize = 1;
    let h = Harness::new();
    let lp_client_move = (WM_MOUSEMOVE_LP << 16) | HTCLIENT;

    let bitmap = h.create_offscreen_plain_surface(32, 32, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
    assert_eq!(h.set_cursor_properties_hr(0, 0, &bitmap), D3D_OK);
    assert_eq!(h.show_cursor(true), 0, "cursor starts hidden");
    let ours = h.thread_cursor();
    assert_ne!(ours, 0, "ShowCursor(TRUE) must realize an HCURSOR");

    // First consumed WM_SETCURSOR clears the initial DIRTY flag.
    h.send_window_message(WM_SETCURSOR, h.hwnd(), lp_client_move);
    assert_eq!(h.thread_cursor(), ours);

    // Pointer leaves; something else owns the cursor. A later non-dirty
    // WM_SETCURSOR (pointer re-entered the client area) must push ours back.
    h.set_thread_cursor(0);
    h.send_window_message(WM_SETCURSOR, h.hwnd(), lp_client_move);
    assert_eq!(
        h.thread_cursor(),
        ours,
        "non-dirty consumed WM_SETCURSOR must re-assert the cursor",
    );

    // Same for a ShowCursor(TRUE) with no visibility transition.
    h.set_thread_cursor(0);
    assert_eq!(h.show_cursor(true), 1, "already visible (no transition)");
    assert_eq!(
        h.thread_cursor(),
        ours,
        "transition-less ShowCursor(TRUE) must re-assert the cursor",
    );

    // And hide must push the null cursor, not merely flip the flag.
    assert_eq!(h.show_cursor(false), 1);
    assert_eq!(
        h.thread_cursor(),
        0,
        "ShowCursor(FALSE) must clear the cursor"
    );
}

#[test]
fn cursor_and_mask_uses_word_aligned_ddb_rows() {
    let h = Harness::with_config("cursor.scale=1;cursor.software=false");
    let mut shown = false;

    for side in [8usize, 16, 32] {
        let side_u32 = u32::try_from(side).expect("cursor side fits u32");
        let bitmap =
            h.create_offscreen_plain_surface(side_u32, side_u32, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
        let mut pixels = vec![0xFF00_FFFF; side * side];
        for row in 0..side {
            pixels[row * side + row] = 0x0000_FFFF;
        }
        {
            let mut locked = bitmap.lock_rect(0);
            locked.write_u32_rect(side, side, &pixels);
        }
        assert_eq!(h.set_cursor_properties_hr(0, 0, &bitmap), D3D_OK);
        if !shown {
            assert_eq!(h.show_cursor(true), 0, "cursor starts hidden");
            shown = true;
        }

        let word_stride = side.div_ceil(16) * 2;
        let actual = cursor_mask_bits(h.thread_cursor(), word_stride * side);
        let mut expected = vec![0u8; word_stride * side];
        for row in 0..side {
            expected[row * word_stride + row / 8] = 1u8 << (7 - (row & 7));
        }
        let reversed: Vec<u8> = expected
            .chunks_exact(word_stride)
            .rev()
            .flatten()
            .copied()
            .collect();
        assert!(
            actual == expected || actual == reversed,
            "{side}-pixel cursor AND rows were not preserved: {actual:02x?}",
        );
    }
}

#[test]
fn wm_setcursor_forwarded_to_game_while_cursor_hidden() {
    // Native d3d9 never intercepts WM_SETCURSOR: while the D3D cursor is not
    // shown, the game owns the win32 cursor (WoW's login screen never calls
    // ShowCursor(TRUE) — its glove is set by the game's own wndproc). Our
    // subclass must forward in that state; consuming and pushing null would
    // leave the login cursor invisible whenever the pointer entered the window.
    const WM_SETCURSOR: u32 = 0x0020;
    /// `WM_MOUSEMOVE` as the trigger message in `WM_SETCURSOR`'s lparam.
    const WM_MOUSEMOVE_LP: isize = 0x0200;
    const HTCLIENT: isize = 1;
    let h = Harness::new();
    let lp_client_move = (WM_MOUSEMOVE_LP << 16) | HTCLIENT;

    let bitmap = h.create_offscreen_plain_surface(32, 32, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
    assert_eq!(h.set_cursor_properties_hr(0, 0, &bitmap), D3D_OK);

    // Hidden (ShowCursor(TRUE) never called): SetCursorProperties must not
    // have touched the win32 cursor, and WM_SETCURSOR must reach the window's
    // own wndproc — DefWindowProc applies the window-class arrow.
    h.set_thread_cursor(0);
    h.send_window_message(WM_SETCURSOR, h.hwnd(), lp_client_move);
    let class_arrow = h.thread_cursor();
    assert_ne!(
        class_arrow, 0,
        "hidden: WM_SETCURSOR must be forwarded so the class cursor applies",
    );

    // Shown: the subclass owns the cursor and pushes the device HCURSOR.
    assert_eq!(h.show_cursor(true), 0);
    let ours = h.thread_cursor();
    assert_ne!(ours, 0);
    assert_ne!(
        ours, class_arrow,
        "device cursor is distinct from the arrow"
    );
    h.send_window_message(WM_SETCURSOR, h.hwnd(), lp_client_move);
    assert_eq!(
        h.thread_cursor(),
        ours,
        "visible: consumed WM_SETCURSOR pushes the device cursor",
    );

    // Hidden again after an explicit hide: back to forwarding.
    assert_eq!(h.show_cursor(false), 1);
    assert_eq!(h.thread_cursor(), 0, "hide pushes the null cursor");
    h.send_window_message(WM_SETCURSOR, h.hwnd(), lp_client_move);
    assert_eq!(
        h.thread_cursor(),
        class_arrow,
        "hidden again: WM_SETCURSOR forwarded to the class cursor",
    );
}

/// Releasing the device destroys every HCURSOR it built.
///
/// `SetCursorProperties` builds one Win32 cursor per distinct bitmap and
/// keeps every one of them for the device's lifetime, so a game that cycles
/// through pointers hands the device a growing set of handles. They are the
/// device's alone and go with it. The handle that is the thread's cursor at
/// release is replaced by the window's class cursor first: user32 frees a
/// cursor even while it is current, and the thread would otherwise keep a
/// destroyed handle as its cursor.
#[test]
fn device_release_destroys_the_cursors_it_built() {
    const WM_SETCURSOR: u32 = 0x0020;
    /// `WM_MOUSEMOVE` as the trigger message in `WM_SETCURSOR`'s lparam.
    const WM_MOUSEMOVE_LP: isize = 0x0200;
    const HTCLIENT: isize = 1;
    const SIDE: usize = 32;
    /// One more distinct bitmap than the HCURSOR cache keeps.
    const BITMAPS: u32 = 65;
    let h = Harness::new();
    let lp_client_move = (WM_MOUSEMOVE_LP << 16) | HTCLIENT;

    // Hidden, the message is forwarded and the class cursor is what applies.
    h.set_thread_cursor(0);
    h.send_window_message(WM_SETCURSOR, h.hwnd(), lp_client_move);
    let class_arrow = h.thread_cursor();
    assert_ne!(class_arrow, 0, "the window class carries a cursor");

    // One more distinct bitmap than the cache keeps: the first handle is
    // destroyed when the last one is built, while the current one stays live.
    let mut built = Vec::new();
    for fill in (0..BITMAPS).map(|n| 0xFF00_0000_u32 | (n * 0x0004_0201)) {
        let bitmap = h.create_offscreen_plain_surface(
            u32::try_from(SIDE).expect("cursor side fits u32"),
            u32::try_from(SIDE).expect("cursor side fits u32"),
            D3DFMT_A8R8G8B8,
            D3DPOOL_SCRATCH,
        );
        {
            let mut locked = bitmap.lock_rect(0);
            locked.write_u32_rect(SIDE, SIDE, &[fill; SIDE * SIDE]);
        }
        assert_eq!(h.set_cursor_properties_hr(0, 0, &bitmap), D3D_OK);
        assert_eq!(
            h.show_cursor(true),
            i32::from(!built.is_empty()),
            "ShowCursor(TRUE) reports the previous visibility",
        );
        let handle = h.thread_cursor();
        assert_ne!(handle, 0, "ShowCursor(TRUE) must realize an HCURSOR");
        assert_ne!(
            handle, class_arrow,
            "the device cursor is not the class cursor"
        );
        assert!(
            !built.contains(&handle),
            "a distinct bitmap builds a distinct cursor: {handle:#x} again",
        );
        assert!(
            cursor_is_live(handle),
            "the realized handle is a live cursor"
        );
        built.push(handle);
    }
    assert!(
        !cursor_is_live(built[0]),
        "the least recently built cursor is destroyed once the cache is full",
    );
    assert!(
        cursor_is_live(built[built.len() - 1]),
        "the current cursor survives the eviction of the first",
    );
    assert!(
        cursor_is_live(built[1]),
        "only one cursor is evicted per bitmap past the bound",
    );
    assert_eq!(
        h.release_device(),
        0,
        "the harness held the only device reference"
    );

    for handle in &built {
        assert!(
            !cursor_is_live(*handle),
            "cursor {handle:#x} outlived the device that built it",
        );
    }
    assert!(
        !built.contains(&h.thread_cursor()),
        "the thread cursor must not be a destroyed handle: {:#x}",
        h.thread_cursor(),
    );
    assert_eq!(
        h.thread_cursor(),
        class_arrow,
        "the window's class cursor replaces the device's on the thread",
    );
}

#[test]
fn cursor_rejects_invalid_bitmaps_without_replacing_the_previous_cursor() {
    for config in [
        "cursor.software=false;cursor.scale=2",
        "cursor.software=true;cursor.scale=2",
    ] {
        let h = Harness::with_config(config);
        let bitmap = h.create_offscreen_plain_surface(32, 32, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
        bitmap
            .lock_rect(0)
            .write_u32_rect(32, 32, &[0xFFFF_8040; 32 * 32]);
        assert_eq!(h.set_cursor_properties_hr(2, 3, &bitmap), D3D_OK);
        assert_eq!(h.show_cursor(true), 0);
        let previous = h.thread_cursor();
        assert_ne!(previous, 0);
        for format in [D3DFMT_R5G6B5, D3DFMT_L8, D3DFMT_X8R8G8B8] {
            let invalid = h.create_offscreen_plain_surface(128, 128, format, D3DPOOL_SCRATCH);
            assert_eq!(
                h.set_cursor_properties_hr(0, 0, &invalid),
                D3DERR_INVALIDCALL
            );
            assert_eq!(h.thread_cursor(), previous, "{config}: format {format}");
            assert_eq!(h.show_cursor(true), 1, "rejection preserves visibility");
        }
        for (pitch, null_bits) in [(-128, false), (0, false), (64, false), (128, true)] {
            assert_eq!(
                h.cursor_with_invalid_layout(&bitmap, pitch, null_bits),
                (D3DERR_INVALIDCALL, 1, 1)
            );
            assert_eq!(h.thread_cursor(), previous, "{config}: invalid lock layout");
        }
        assert_eq!(
            h.set_cursor_properties_hr(u32::MAX, 0, &bitmap),
            D3DERR_INVALIDCALL
        );
        assert_eq!(
            h.thread_cursor(),
            previous,
            "hotspot scaling rejection preserves cursor"
        );
        assert_eq!(
            h.set_cursor_properties_hr(2, 3, &bitmap),
            D3D_OK,
            "successful locks were balanced"
        );
        assert_eq!(h.show_cursor(false), 1);
        assert_eq!(h.show_cursor(true), 0);
        assert_eq!(h.thread_cursor(), previous);
    }
}

/// A device with the software cursor on.
///
/// The suite pins `color.hdr.enable=false`, under which the default `auto`
/// resolves to the hardware cursor; this harness's interface forces the
/// overlay, and no other harness in the process sees the key.
fn software_cursor_harness() -> Harness {
    Harness::with_config("cursor.software=true")
}

#[test]
fn software_cursor_presents_with_the_sprite_shown() {
    // The overlay path end to end inside the harness: a sprite upload, a
    // main-thread window creation, a sprite render, and show/hide/show across
    // device and swap-chain presents. Nothing may disturb the frame, and a cursor change
    // (second bitmap) ships a second sprite.
    /// One more distinct sprite than the unix side keeps.
    const SPRITES: u32 = 65;
    let h = software_cursor_harness();

    let first = h.create_offscreen_plain_surface(32, 32, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
    assert_eq!(h.set_cursor_properties_hr(2, 3, &first), D3D_OK);
    assert_eq!(h.show_cursor(true), 0);
    for _ in 0..20 {
        assert_eq!(h.clear(D3DCLEAR_TARGET, 0xFF00_80FF, 1.0, 0), D3D_OK);
        assert_eq!(h.present(), D3D_OK);
    }
    assert_eq!(
        h.read_pixel(5, 5) & 0x00FF_FFFF,
        0x0000_80FF,
        "frame unaffected"
    );

    assert_eq!(h.show_cursor(false), 1);
    assert_eq!(h.present(), D3D_OK);
    let second = h.create_offscreen_plain_surface(64, 64, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
    assert_eq!(h.set_cursor_properties_hr(0, 0, &second), D3D_OK);
    assert_eq!(h.show_cursor(true), 0);
    for _ in 0..20 {
        assert_eq!(h.clear(D3DCLEAR_TARGET, 0xFF40_C020, 1.0, 0), D3D_OK);
        assert_eq!(h.present_swapchain(), D3D_OK);
    }
    assert_eq!(
        h.read_pixel(5, 5) & 0x00FF_FFFF,
        0x0040_C020,
        "frame unaffected"
    );

    // One more distinct sprite than the unix side keeps, then the first
    // again: its hash-only request is refused and the pixels are sent anew.
    let many = h.create_offscreen_plain_surface(32, 32, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
    for fill in (0..SPRITES).map(|n| 0xFF00_0000_u32 | (n * 0x0004_0201)) {
        many.lock_rect(0).write_u32_rect(32, 32, &[fill; 32 * 32]);
        assert_eq!(h.set_cursor_properties_hr(0, 0, &many), D3D_OK);
        assert_eq!(h.clear(D3DCLEAR_TARGET, 0xFF40_C020, 1.0, 0), D3D_OK);
        assert_eq!(h.present(), D3D_OK);
    }
    many.lock_rect(0)
        .write_u32_rect(32, 32, &[0xFF00_0000; 32 * 32]);
    assert_eq!(
        h.set_cursor_properties_hr(0, 0, &many),
        D3D_OK,
        "an evicted sprite is accepted again with its pixels"
    );
    assert_eq!(h.show_cursor(true), 1);
    assert_eq!(h.present(), D3D_OK);
    assert_eq!(
        h.read_pixel(5, 5) & 0x00FF_FFFF,
        0x0040_C020,
        "frame unaffected"
    );
}

#[test]
fn software_cursor_never_pushes_a_null_thread_cursor() {
    // With the software cursor on, the overlay window draws the cursor and the
    // Win32 cursor is a blank HCURSOR that is never taken away: a show pushes
    // the blank (a real handle, distinct from the class arrow the forwarded
    // WM_SETCURSOR applies while hidden) and a hide pushes nothing, so the
    // WindowServer cursor plane never toggles. The hardware path pins the
    // opposite in `cursor_realization_recovers_from_external_clobber`.
    const WM_SETCURSOR: u32 = 0x0020;
    /// `WM_MOUSEMOVE` as the trigger message in `WM_SETCURSOR`'s lparam.
    const WM_MOUSEMOVE_LP: isize = 0x0200;
    const HTCLIENT: isize = 1;
    let h = software_cursor_harness();
    let lp_client_move = (WM_MOUSEMOVE_LP << 16) | HTCLIENT;

    let bitmap = h.create_offscreen_plain_surface(32, 32, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
    assert_eq!(h.set_cursor_properties_hr(0, 0, &bitmap), D3D_OK);

    // Hidden: forwarded like the hardware path, the class arrow applies.
    h.set_thread_cursor(0);
    h.send_window_message(WM_SETCURSOR, h.hwnd(), lp_client_move);
    let class_arrow = h.thread_cursor();
    assert_ne!(
        class_arrow, 0,
        "hidden: WM_SETCURSOR must still be forwarded"
    );

    assert_eq!(h.show_cursor(true), 0, "cursor starts hidden");
    let blank = h.thread_cursor();
    assert_ne!(blank, 0, "ShowCursor(TRUE) must realize the blank HCURSOR");
    assert_ne!(blank, class_arrow, "the blank is not the class arrow");

    assert_eq!(h.show_cursor(false), 1);
    assert_eq!(
        h.thread_cursor(),
        blank,
        "ShowCursor(FALSE) must leave the blank in place, never push null",
    );

    // A show after something else took the thread cursor re-asserts the blank.
    h.set_thread_cursor(0);
    assert_eq!(h.show_cursor(true), 0);
    assert_eq!(
        h.thread_cursor(),
        blank,
        "ShowCursor(TRUE) re-asserts the blank"
    );
}

#[test]
fn software_cursor_release_preserves_a_hidden_native_cursor() {
    let h = software_cursor_harness();
    let bitmap = h.create_offscreen_plain_surface(32, 32, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
    assert_eq!(h.set_cursor_properties_hr(0, 0, &bitmap), D3D_OK);
    drop(bitmap);

    assert_eq!(h.show_cursor(true), 0);
    let blank = h.thread_cursor();
    assert_ne!(blank, 0, "the visible overlay owns a blank native cursor");
    assert_eq!(h.show_cursor(false), 1);
    assert_eq!(h.thread_cursor(), blank, "hiding keeps the blank selected");

    // A game can hide the D3D cursor and release its device before switching
    // to a cursor drawn into the back buffer. Releasing the blank handle must
    // preserve that hide instead of selecting the window's class arrow.
    assert_eq!(h.release_device(), 0);
    assert!(!cursor_is_live(blank), "the device's blank cursor is freed");
    assert_eq!(
        h.thread_cursor(),
        0,
        "release must preserve the native hide"
    );
}

/// The name the workload child of the kept-view reuse test runs under.
const KEPT_VIEW_REUSE_CHILD_NAME: &str = "kept-view-reuse.exe";

#[test]
fn a_second_device_on_the_same_window_presents_through_the_kept_metal_view() {
    if running_as(KEPT_VIEW_REUSE_CHILD_NAME) {
        kept_view_reuse_workload();
        return;
    }
    // The reuse is read out of the process log, which in the suite's process
    // carries every other test's attaches, so the workload runs in a process
    // of its own.
    run_in_private_log_child(KEPT_VIEW_REUSE_CHILD_NAME, PRIVATE_LOG_FILTER);
}

/// A device released, and a second device created on its window, which takes its metal view.
///
/// Releasing a device keeps (and hides) its window's metal view for the next
/// device on that window, and that device's attach takes the kept view back
/// and shows it, so the second device here presents through the first one's
/// layer rather than through a layer of its own. Both present past the
/// display-reconciliation interval and read back their own colour; the
/// first device's reference goes while its window stays, and the second
/// device is created on that window. The layer log names the reuse exactly
/// once, for that window, so an attach that fell back to a view of its own
/// fails here rather than passing on the colour alone.
fn kept_view_reuse_workload() {
    const PRESENTS: u32 = 40;
    const RED: u32 = 0xFFFF_0000;
    const BLUE: u32 = 0xFF00_00FF;

    let first = Harness::new();
    for _ in 0..PRESENTS {
        first.render_once(RED, |_| {});
    }
    assert_pixel_eq(first.read_pixel(1, 1), RED, "first device");
    assert_eq!(
        first.release_device(),
        0,
        "the first device is fully released"
    );

    let second = Harness::create(&HarnessConfig {
        device_window: first.hwnd(),
        ..HarnessConfig::default()
    });
    for _ in 0..PRESENTS {
        second.render_once(BLUE, |_| {});
    }
    assert_pixel_eq(
        second.read_pixel(1, 1),
        BLUE,
        "second device on the first device's window",
    );
    let reused = logged_lines("is attached again, layer and all");
    assert_eq!(
        reused.len(),
        1,
        "the kept view is attached again once: {reused:?}"
    );
    assert!(
        reused[0].contains(&format!(
            "kept from the previous device on window {:#x} is attached again",
            first.hwnd()
        )),
        "the reuse names the first device's window: {}",
        reused[0]
    );
    // The window is the first harness's to destroy, after the device on it.
    drop(second);
}

/// The name the workload child of the two-devices-on-one-window surface test runs under.
const SHARED_WINDOW_CHILD_NAME: &str = "shared-window-surface.exe";

/// A device leaving a window another device still presents into hands the window back to it.
///
/// Wine shows one client surface per window, and a device's attach creates
/// one and shows it, hiding the surface of a device already on the window.
/// The layer presents through `CAMetalLayer`'s own `nextDrawable`, which
/// tells Wine nothing, so the departing device's teardown has Wine show the
/// remaining device's surface again; otherwise the window would keep the
/// departed device's last frame. Each attach names its layer class and its
/// client surface, and every surface shown is logged, so the workload runs
/// in a process of its own and reads them back. Every Wine the suite runs on
/// keeps the client surface where attach reads it, so a null one fails. The
/// child presents into occluded windows ([`PRESENT_OCCLUDED`]), so both
/// layers on the window acquire drawables under the Main Thread Checker,
/// before and after the handback.
#[test]
fn a_device_leaving_a_shared_window_hands_it_back_to_the_other() {
    if running_as(SHARED_WINDOW_CHILD_NAME) {
        shared_window_workload();
        return;
    }
    run_in_private_log_child_with(
        SHARED_WINDOW_CHILD_NAME,
        DRAWABLE_LOG_FILTER,
        PRESENT_OCCLUDED,
    );
}

/// Two devices on one window, the later one released first, and the surfaces Wine was told to show.
fn shared_window_workload() {
    const RED: u32 = 0xFFFF_0000;
    const BLUE: u32 = 0xFF00_00FF;

    let first = Harness::new();
    first.render_once(RED, |_| {});
    let second = Harness::create(&HarnessConfig {
        device_window: first.hwnd(),
        ..HarnessConfig::default()
    });
    second.render_once(BLUE, |_| {});
    let attached = await_logged_lines("presents through CAMetalLayer", 2);
    assert_eq!(attached.len(), 2, "both devices attached: {attached:?}");
    for line in &attached {
        assert!(
            line.contains("CAMetalLayer (Bypassed)") || line.contains("CAMetalLayer (Plain)"),
            "every layer presents through CAMetalLayer's own nextDrawable: {line}"
        );
    }
    let surface = attached[0]
        .split_once("client surface ")
        .map(|(_, rest)| rest.trim().to_owned())
        .expect("the attach line names the client surface");
    // Every Wine the suite runs on keeps the client surface on the cocoa
    // view, so a null one means the field moved and the handback is untested.
    assert_ne!(
        surface, "0x0",
        "the attach read the first device's client surface"
    );
    assert_eq!(second.release_device(), 0, "release the later device");
    // The attach and the handback each log their cause in parentheses; the
    // present at a device's own first frame says `again` instead.
    let needle = format!("Wine shows client surface {surface} (");
    let shown = await_logged_lines(&needle, 2);
    assert_eq!(
        shown.len(),
        2,
        "the first device's surface shown at its attach and after the release: {shown:?}"
    );
    assert!(
        shown[1].contains("(the device left on the window)"),
        "the second one is the handback: {shown:?}"
    );
    let last = logged_lines("Wine shows client surface");
    assert_eq!(
        last.last(),
        Some(&shown[1]),
        "the first device's surface is the last one shown: {last:?}"
    );
    first.render_once(RED, |_| {});
    assert_pixel_eq(first.read_pixel(1, 1), RED, "the remaining device");
    // One drawable per present: the first device, the second on the same
    // window, and the first again after the handback.
    await_acquired_drawables(first.hwnd(), 3);
    drop(second);
    drop(first);
}

#[test]
fn a_device_on_a_new_window_presents_through_the_metal_view_a_destroyed_window_left() {
    // An application that destroys its device window between two devices:
    // the device released, its window destroyed, a window created, a device
    // created on it. The first device's release keeps its metal view and the
    // window's destruction leaves that view without a window, so the second
    // device's window, which has no kept view of its own, takes it, layer
    // and all, and the second device presents through it and reads back its
    // own colour.
    const PRESENTS: u32 = 40;
    const RED: u32 = 0xFFFF_0000;
    const BLUE: u32 = 0xFF00_00FF;

    let first = Harness::new();
    for _ in 0..PRESENTS {
        first.render_once(RED, |_| {});
    }
    assert_pixel_eq(first.read_pixel(1, 1), RED, "first device");
    drop(first);
    std::thread::scope(|scope| {
        spawn_scoped(scope, || {
            let second = Harness::new();
            for _ in 0..PRESENTS {
                second.render_once(BLUE, |_| {});
            }
            assert_pixel_eq(
                second.read_pixel(1, 1),
                BLUE,
                "second device on a window of its own",
            );
        });
    });
}

/// The name the workload child of the kept-view move test below runs under.
const KEPT_VIEW_CHILD_NAME: &str = "kept-view-move.exe";

/// The private process that checks retention for a live child window.
const LIVE_CHILD_VIEW_CHILD_NAME: &str = "kept-child-view.exe";

#[test]
fn a_live_child_window_keeps_its_metal_view() {
    if !running_as(LIVE_CHILD_VIEW_CHILD_NAME) {
        run_in_private_log_child(LIVE_CHILD_VIEW_CHILD_NAME, PRIVATE_LOG_FILTER);
        return;
    }

    let parent = create_window(128, 128, false, &WindowStyle::Framed);
    let child = Harness::create(&HarnessConfig {
        window_style: WindowStyle::Os(OsWindowStyle::Child { parent }),
        ..HarnessConfig::default()
    });
    child.render_once(0xFFFF_0000, |_| {});
    assert_eq!(
        child.release_device(),
        0,
        "release the child window's device"
    );

    let other = Harness::new();
    other.render_once(0xFF00_00FF, |_| {});
    let attached = await_logged_lines("attached Metal layer", 2);
    assert_eq!(attached.len(), 2, "both devices attached: {attached:?}");
    assert!(
        logged_lines("is moved into window").is_empty(),
        "a child HWND without its own Cocoa window is still live"
    );
    drop(other);
    drop(child);
    destroy_window(parent);
}

#[test]
fn a_new_window_takes_the_metal_view_a_destroyed_window_left() {
    if running_as(KEPT_VIEW_CHILD_NAME) {
        kept_view_move_workload();
        return;
    }
    // Which window took which view is read out of the process log, and in
    // the suite's process the kept view a window takes may be any test's.
    // The workload therefore runs in a process of its own, where the only
    // kept view is its first device's. It presents into occluded windows
    // too, so the moved layer acquires drawables under the Main Thread
    // Checker.
    run_in_private_log_child_with(KEPT_VIEW_CHILD_NAME, DRAWABLE_LOG_FILTER, PRESENT_OCCLUDED);
}

/// Release a device, destroy its window, create a window and a device on it, and read the log.
///
/// The one line the layer writes for the move names the destroyed window's
/// handle and the new window's; it is pinned exactly once, since the process
/// holds one kept view.
fn kept_view_move_workload() {
    const RED: u32 = 0xFFFF_0000;
    const BLUE: u32 = 0xFF00_00FF;

    let first = Harness::new();
    first.render_once(RED, |_| {});
    let from = first.hwnd();
    drop(first);
    std::thread::scope(|scope| {
        spawn_scoped(scope, || {
            let second = Harness::new();
            second.render_once(BLUE, |_| {});
            assert_pixel_eq(
                second.read_pixel(1, 1),
                BLUE,
                "second device on a window of its own",
            );
            let moved = await_logged_lines("is moved into window", 1);
            assert_eq!(moved.len(), 1, "one kept view moved: {moved:?}");
            assert!(
                moved[0].contains(&format!("kept from window {from:#x},")),
                "the move names the destroyed window: {}",
                moved[0]
            );
            assert!(
                moved[0].contains(&format!("moved into window {:#x},", second.hwnd())),
                "the move names the new window: {}",
                moved[0]
            );
            // The moved layer presents through `CAMetalLayer`'s own
            // `nextDrawable`, which the attach of a moved view reinstates.
            await_acquired_drawables(second.hwnd(), 1);
        });
    });
}

/// The copy of the test executable whose last interface is released under the loader lock.
const LOADER_LOCK_CHILD_NAME: &str = "loader-lock-release.exe";

/// How long the last `Release` may take under the loader lock before it counts as hung.
const LOADER_LOCK_RELEASE_LIMIT: Duration = Duration::from_secs(10);

/// The exit code the loader-lock child ends with when its release hung, libtest's failure code.
const LOADER_LOCK_HUNG_EXIT_CODE: u32 = 101;

/// An `ntdll` export by name, for the calls no import library names.
pub fn ntdll_export(name: &core::ffi::CStr) -> *mut c_void {
    // SAFETY: plain kernel32 lookup by a NUL-terminated name.
    let ntdll = unsafe { GetModuleHandleA(c"ntdll.dll".as_ptr()) };
    assert!(!ntdll.is_null(), "ntdll.dll is loaded in every process");
    // SAFETY: `ntdll` is a live module handle and the name is NUL-terminated.
    let entry = unsafe { GetProcAddress(ntdll, name.as_ptr()) };
    assert!(!entry.is_null(), "ntdll exports {}", name.to_string_lossy());
    entry
}

/// Release the process's last `IDirect3D9` on a thread that holds the loader lock.
///
/// The last interface stops the layer's log thread, and that thread leaves
/// through `FreeLibraryAndExitThread`, which needs the loader lock. A caller
/// that holds it, another DLL's `DLL_PROCESS_DETACH` during a `FreeLibrary`
/// or a TLS destructor, must get its `Release` back rather than wait for a
/// thread that cannot exit before the caller lets the lock go. The main
/// thread watches the release, and a hang ends the process at the limit
/// with a failing exit code. Not through a panic: the default hook's
/// backtrace loads `dbghelp`, which waits for the loader lock the stuck
/// worker holds, so the process would hang instead of failing.
fn last_release_under_loader_lock_workload() {
    let h = Harness::factory_only();
    let factory = h.factory() as usize;
    // The worker releases the harness's reference, the only one in this
    // process, so the harness must not release it again.
    core::mem::forget(h);
    // SAFETY: the export has the `LdrLockLoaderLock` signature declared above.
    let lock: LdrLockLoaderLockFn =
        unsafe { core::mem::transmute(ntdll_export(c"LdrLockLoaderLock")) };
    // SAFETY: the export has the `LdrUnlockLoaderLock` signature declared above.
    let unlock: LdrUnlockLoaderLockFn =
        unsafe { core::mem::transmute(ntdll_export(c"LdrUnlockLoaderLock")) };

    let released = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let worker = spawn_scoped(scope, || {
            let mut cookie = 0usize;
            // SAFETY: flags 0 waits for the lock; a null result is allowed
            // and `cookie` receives the value the unlock takes back.
            let status = unsafe { lock(0, core::ptr::null_mut(), &raw mut cookie) };
            assert_eq!(status, 0, "LdrLockLoaderLock");
            let interface = factory as *mut c_void;
            // SAFETY: `interface` is the live `IDirect3D9` the harness created,
            // whose first word is its vtable.
            let vtbl_ptr = unsafe { *interface.cast::<*const IDirect3D9Vtbl>() };
            // SAFETY: the vtable of a live interface is a `'static` table.
            let vtbl = unsafe { &*vtbl_ptr };
            // SAFETY: vtable thunk; this releases the one reference there is.
            let remaining = unsafe { (vtbl.release)(interface) };
            released.store(true, Ordering::Release);
            // SAFETY: balances the lock above with the cookie it handed out.
            let status = unsafe { unlock(0, cookie) };
            assert_eq!(status, 0, "LdrUnlockLoaderLock");
            remaining
        });
        let deadline = Instant::now() + LOADER_LOCK_RELEASE_LIMIT;
        while !released.load(Ordering::Acquire) {
            if Instant::now() >= deadline {
                eprintln!(
                    "the last IDirect3D9 Release did not return within \
                     {LOADER_LOCK_RELEASE_LIMIT:?} while its thread held the loader lock"
                );
                // SAFETY: plain kernel32 call answering this process's pseudo-handle.
                let process = unsafe { GetCurrentProcess() };
                // SAFETY: the current process's pseudo-handle; the documented
                // self-terminate form.
                unsafe { TerminateProcess(process, LOADER_LOCK_HUNG_EXIT_CODE) };
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let remaining = worker.join().expect("the releasing thread panicked");
        assert_eq!(remaining, 0, "the release was the interface's last");
    });
}

#[test]
fn the_last_interface_release_returns_while_its_caller_holds_the_loader_lock() {
    if running_as(LOADER_LOCK_CHILD_NAME) {
        last_release_under_loader_lock_workload();
        return;
    }
    // Only the process's last interface stops the log thread, and the
    // suite's process always has other interfaces alive, so the workload
    // runs in a process of its own.
    run_in_private_log_child(LOADER_LOCK_CHILD_NAME, PRIVATE_LOG_FILTER);
}
