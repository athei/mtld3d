//! A device its own window's messages end while the layer is in a call to Windows.
//!
//! A display mode change sends `WM_DISPLAYCHANGE` to every top-level window
//! before it returns, so a game's handler runs inside the `Reset`, the
//! `Release` or the message dispatch that made the change. Wine can run the
//! window's procedure in a read of the pointer as well, which `Present` and
//! `SetCursorPosition` make. These handlers release the device to zero there
//! and overwrite the memory it freed, so whatever the layer still reads of
//! the device afterwards is 0xFF, and what it writes shows in the overwritten
//! memory. A device its textures still hold gives display and window back.

use std::{
    cell::Cell,
    sync::{
        Barrier,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};

use mtld3d_core::pe_imports::MappedImage;
use mtld3d_tests::{
    Harness, HarnessConfig, SwapChain, VertexBuffer, WindowStyle, assert_pixel_eq,
    os::{
        GWL_EXSTYLE, GWL_STYLE, HarnessWin32, Rect, WM_ACTIVATEAPP, WM_DISPLAYCHANGE,
        WM_HARNESS_POINTER_READ, WS_CAPTION, WS_EX_TOPMOST, WS_VISIBLE, client_size,
        current_display_mode, cursor_info_after_message, enumerate_display_sizes, make_topmost,
        module_base, pump_until_quiet, registry_display_mode, replace_import, run_at_next_message,
        set_window_long, set_window_pos, show_window, window_long, window_rect,
    },
    spawn_scoped,
};
#[cfg(target_arch = "x86")]
use mtld3d_tests::{deref_vtbl, os::foreground_window};
use mtld3d_types::{
    D3D_OK, D3DCREATE_HARDWARE_VERTEXPROCESSING, D3DCREATE_MULTITHREADED, D3DERR_INVALIDCALL,
    D3DFMT_A8R8G8B8, D3DFVF_XYZ, D3DPOOL_DEFAULT, D3DPOOL_MANAGED, D3DPOOL_SCRATCH,
};
#[cfg(target_arch = "x86")]
use mtld3d_types::{D3DPRESENT_PARAMETERS8, IDirect3DDevice8Vtbl, IUnknownVtbl8};

use super::device::{display_lists_640x480, fullscreen_params};
#[cfg(target_arch = "x86")]
use crate::d3d8::{Device8, windowed_params};
use crate::{
    additional_swap_chain::gdi_chain_params,
    device::{
        DRAWABLE_LOG_FILTER, PRESENT_OCCLUDED, PRIVATE_LOG_FILTER, await_acquired_drawables,
        run_in_private_log_child_with, running_as,
    },
    multi_device::{multithreaded_device, overwrite_freed_device_memory, overwriting_blocks},
};

/// How long a second thread's `Release` may take once the `Reset` it waited for is through.
const RELEASE_LIMIT: Duration = Duration::from_secs(10);

/// How long a `Reset` next to a thread in device calls may take before it counts as stuck.
const RESET_LIMIT: Duration = Duration::from_secs(10);

/// How long a call may take next to a thread that takes the device's lock again at once.
///
/// That is thirty presents of [`SLOW_PRESENTS`]. The lock gives the caller its
/// turn after one or two. A lock without claims leaves it to luck, and the
/// test finds that in about half of its runs (6 of 11 measured); the unit
/// tests of the lock are what proves the claims.
const TURN_LIMIT: Duration = Duration::from_secs(3);

/// Has every present wait 100 ms for the one before it, inside the device's lock.
///
/// A thread that waits for the lock sleeps for 1 ms before it claims a turn,
/// and the system can end that sleep tens of milliseconds late. It still ends
/// within one such present.
const SLOW_PRESENTS: &str =
    "debug.presentOccluded=true;present.maxFps=10;present.maxFrameLatency=1";

/// Where the top edge of the window under test is before fullscreen.
///
/// Well inside the work area: `AppKit` moves a shown window that overlaps the
/// menu bar below it, and the window hears of that when it takes its messages.
const WINDOW_TOP: i32 = 200;

/// Run `workload` in a copy of this executable named `child_name`.
///
/// The child takes the display mode itself, so the parent does not hold it.
fn in_child(child_name: &str, workload: impl FnOnce()) {
    in_child_with(child_name, "", workload);
}

/// [`in_child`] with `entries` added to the child's configuration.
fn in_child_with(child_name: &str, entries: &str, workload: impl FnOnce()) {
    if !running_as(child_name) {
        run_in_private_log_child_with(child_name, PRIVATE_LOG_FILTER, entries);
    } else if display_lists_640x480() {
        workload();
    }
}

/// What stays while the device under test ends in a message.
struct Bystander {
    /// Another device, whose buffer reuses the memory the first one frees.
    other: &'static Harness,
    memory: &'static VertexBuffer<'static>,
    /// The window of the device under test and its rect before fullscreen.
    window: usize,
    rect: Rect,
    /// Its style and extended style at that point.
    styles: (u32, u32),
    /// Set once the handler has released the device.
    released: &'static Cell<bool>,
}

impl Bystander {
    /// Take the display mode for this process, then place `window` and note where it is.
    fn new(window: usize) -> Self {
        let other: &'static Harness = Box::leak(Box::new(multithreaded_device(64, 64, 0)));
        other.hold_display_mode();
        let memory = Box::leak(Box::new(other.create_vertex_buffer(
            64,
            0,
            D3DFVF_XYZ,
            D3DPOOL_DEFAULT,
        )));
        let rect = window_rect(window);
        set_window_pos(
            window,
            rect.left,
            WINDOW_TOP,
            rect.right - rect.left,
            rect.bottom - rect.top,
        );
        Self {
            other,
            memory,
            window,
            rect: window_rect(window),
            styles: window_styles(window),
            released: Box::leak(Box::default()),
        }
    }

    /// Have the window's next `WM_DISPLAYCHANGE` run `end_device`, then overwrite what it freed.
    fn end_at_display_change(&self, end_device: impl FnOnce() + 'static) {
        self.end_at(WM_DISPLAYCHANGE, end_device);
    }

    /// The same in the next read of the pointer `d3d9.dll` makes with the window in front.
    fn end_at_pointer_read(&self, end_device: impl FnOnce() + 'static) {
        let base = module_base(c"d3d9.dll").expect("d3d9.dll is loaded");
        // SAFETY: the loader mapped the image at `base`, and nothing unloads it.
        let image = unsafe { MappedImage::new(base) };
        let slot = image
            .import_slot(Some(b"user32.dll"), b"GetCursorInfo")
            .expect("d3d9.dll imports GetCursorInfo");
        // SAFETY: the slot of this very function, which the replacement has
        // the signature of; only the thread of this test presents.
        unsafe { replace_import(slot, cursor_info_after_message as *const ()) };
        self.end_at(WM_HARNESS_POINTER_READ, end_device);
    }

    fn end_at(&self, msg: u32, end_device: impl FnOnce() + 'static) {
        let (memory, released) = (self.memory, self.released);
        run_at_next_message(self.window, msg, move || {
            end_device();
            overwrite_freed_device_memory(memory);
            released.set(true);
        });
    }

    /// The device ended in the message, gave display and window back, and was not used since.
    fn check_ended(&self) {
        assert!(
            self.released.get(),
            "the message did not reach the window, so nothing was checked"
        );
        for (guid, len) in overwriting_blocks() {
            let mut block = vec![0_u8; len];
            let (hr, _) = self.memory.get_private_data(&guid, Some(&mut block));
            assert_eq!(hr, D3D_OK, "GetPrivateData");
            assert!(
                block.iter().all(|&byte| byte == 0xFF),
                "the layer wrote into memory the device had freed"
            );
        }
        self.check_given_back();
    }

    /// The display mode and the window are as they were, and the other device renders.
    fn check_given_back(&self) {
        const GREEN: u32 = 0xFF00_FF00;
        assert_eq!(
            current_display_mode(),
            registry_display_mode(),
            "the end of the device puts the display mode back"
        );
        assert_eq!(window_rect(self.window), self.rect, "and the window's rect");
        assert_eq!(window_styles(self.window), self.styles, "and its styles");
        self.other.render_once(GREEN, |_| {});
        assert_pixel_eq(self.other.read_pixel(1, 1), GREEN, "the other device");
    }
}

/// The style and the extended style of `window`, but for whether it is shown.
///
/// The suite's windows start hidden, and entering fullscreen shows them.
fn window_styles(window: usize) -> (u32, u32) {
    (
        window_long(window, GWL_STYLE) & !WS_VISIBLE,
        window_long(window, GWL_EXSTYLE),
    )
}

/// A windowed device on a framed window, leaked: a handler of its window ends it.
fn device_to_end(behavior_flags: u32) -> &'static Harness {
    Box::leak(Box::new(Harness::create(&HarnessConfig {
        window_style: WindowStyle::Framed,
        behavior_flags,
        ..HarnessConfig::default()
    })))
}

/// `Reset` to fullscreen at `width`x`height`, the display mode being held already.
fn reset_to_fullscreen(h: &Harness, width: u32, height: u32) -> i32 {
    h.reset_params_under_held_mode(&mut fullscreen_params(h.hwnd(), width, height))
}

/// A game that releases its device in the message of its own fullscreen `Reset`.
#[test]
fn a_device_released_in_a_message_of_its_reset_ends_after_the_reset() {
    in_child("reset-release.exe", || {
        let h = device_to_end(D3DCREATE_HARDWARE_VERTEXPROCESSING);
        let bystander = Bystander::new(h.hwnd());
        bystander.end_at_display_change(move || {
            assert_eq!(h.release_device(), 0, "the last Release");
        });
        assert_eq!(
            reset_to_fullscreen(h, 640, 480),
            D3DERR_INVALIDCALL,
            "Reset of a device that ended in it"
        );
        bystander.check_ended();
    });
}

/// The handler of one `Reset`'s message makes another, whose own message releases the device.
///
/// Both calls are still running then, so the device outlasts the inner one
/// as well as the outer.
#[test]
fn a_device_released_in_a_message_of_a_nested_reset_ends_after_the_outer_reset() {
    in_child("reset-nested-release.exe", || {
        if !enumerate_display_sizes().contains(&(800, 600)) {
            return;
        }
        let h = device_to_end(D3DCREATE_HARDWARE_VERTEXPROCESSING);
        let bystander: &'static Bystander = Box::leak(Box::new(Bystander::new(h.hwnd())));
        run_at_next_message(h.hwnd(), WM_DISPLAYCHANGE, move || {
            bystander.end_at_display_change(move || {
                assert_eq!(h.release_device(), 0, "the last Release");
            });
            assert_eq!(
                reset_to_fullscreen(h, 800, 600),
                D3DERR_INVALIDCALL,
                "the inner Reset"
            );
        });
        assert_eq!(
            reset_to_fullscreen(h, 640, 480),
            D3DERR_INVALIDCALL,
            "the outer Reset"
        );
        bystander.check_ended();
    });
}

/// A device in the middle of a `Reset`, whose handler leaves it to a managed texture.
///
/// `enter` makes the `Reset`. The device gives display and window back once
/// the `Reset` is done with them, and not when the texture goes.
fn leave_to_a_texture_in(h: &'static Harness, bystander: &Bystander, enter: impl FnOnce() -> i32) {
    let texture = h.create_texture(4, 4, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    let released = bystander.released;
    run_at_next_message(h.hwnd(), WM_DISPLAYCHANGE, move || {
        assert_eq!(h.release_device(), 1, "the texture holds the device");
        released.set(true);
    });
    assert_eq!(enter(), D3D_OK, "Reset of a device its texture holds");
    assert!(
        released.get(),
        "no WM_DISPLAYCHANGE reached the window, so nothing was checked"
    );
    bystander.check_given_back();
    drop(texture);
    bystander.check_given_back();
}

#[test]
fn a_device_left_to_its_texture_in_a_reset_to_fullscreen_gives_the_window_back() {
    in_child("reset-settle-enter.exe", || {
        let h = device_to_end(D3DCREATE_HARDWARE_VERTEXPROCESSING);
        let bystander = Bystander::new(h.hwnd());
        leave_to_a_texture_in(h, &bystander, || reset_to_fullscreen(h, 640, 480));
    });
}

#[test]
fn a_device_left_to_its_texture_in_a_reset_to_another_mode_gives_the_window_back() {
    in_child("reset-settle-switch.exe", || {
        if !enumerate_display_sizes().contains(&(800, 600)) {
            return;
        }
        let h = device_to_end(D3DCREATE_HARDWARE_VERTEXPROCESSING);
        let bystander = Bystander::new(h.hwnd());
        assert_eq!(reset_to_fullscreen(h, 640, 480), D3D_OK, "the first Reset");
        leave_to_a_texture_in(h, &bystander, || reset_to_fullscreen(h, 800, 600));
    });
}

/// A fullscreen device in front with its cursor shown, whose next pointer read releases it to zero.
///
/// `SetCursorPosition` reads the pointer only for a cursor that is shown.
fn device_to_end_at_a_pointer_read() -> (&'static Harness, Bystander) {
    let h = device_to_end(D3DCREATE_HARDWARE_VERTEXPROCESSING);
    let bystander = Bystander::new(h.hwnd());
    assert_eq!(reset_to_fullscreen(h, 640, 480), D3D_OK, "Reset");
    show_cursor_in_front(h);
    bystander.end_at_pointer_read(move || {
        assert_eq!(h.release_device(), 0, "the last Release");
    });
    (h, bystander)
}

/// Bring `h`'s shown window to the front and show the device's cursor in it.
fn show_cursor_in_front(h: &Harness) {
    assert!(h.foreground(), "the device's window is in front");
    let bitmap = h.create_offscreen_plain_surface(32, 32, D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH);
    assert_eq!(h.set_cursor_properties_hr(0, 0, &bitmap), D3D_OK);
    drop(bitmap);
    assert_eq!(h.show_cursor(true), 0, "the cursor starts hidden");
}

/// `Present` answers what a `Reset` does whose device ended in it.
#[test]
fn a_device_released_in_the_pointer_read_of_its_present_ends_after_that() {
    in_child("present-release.exe", || {
        let (h, bystander) = device_to_end_at_a_pointer_read();
        assert_eq!(
            h.present(),
            D3DERR_INVALIDCALL,
            "Present of a device that ended in it"
        );
        bystander.check_ended();
    });
}

#[test]
fn a_device_released_in_the_pointer_read_of_its_cursor_placement_ends_after_that() {
    in_child("cursor-position-release.exe", || {
        let (h, bystander) = device_to_end_at_a_pointer_read();
        h.set_cursor_position(100, 80);
        bystander.check_ended();
    });
}

/// `Present` a red 320x200 swap chain whose pointer read releases it to zero, then runs `then`.
///
/// Returns what the `Present` answered. The device is windowed, as one with
/// an additional swap chain has to be.
fn present_a_chain_released_in_it(
    then: impl FnOnce(&'static Harness) + 'static,
) -> (&'static Harness, Bystander, i32) {
    const RED: u32 = 0xFFFF_0000;
    let h = device_to_end(D3DCREATE_HARDWARE_VERTEXPROCESSING);
    let bystander = Bystander::new(h.hwnd());
    show_window(h.hwnd(), true);
    show_cursor_in_front(h);
    let chain: &'static SwapChain<'static> = Box::leak(Box::new(
        h.additional_swapchain_params(&mut gdi_chain_params(h, 320, 200)),
    ));
    assert_eq!(h.color_fill_hr(&chain.back_buffer(), RED), D3D_OK, "fill");
    bystander.end_at_pointer_read(move || {
        assert_eq!(chain.release(), 0, "the chain's last Release");
        then(h);
    });
    let hr = chain.present();
    (h, bystander, hr)
}

/// The frame of a swap chain released in its own `Present` shows it, and the device goes on.
fn check_released_chain_presented(h: &Harness, bystander: &Bystander, hr: i32) {
    const BLUE: u32 = 0xFF00_00FF;
    assert_eq!(hr, D3D_OK, "Present of a swap chain released in it");
    let lines = await_acquired_drawables(h.hwnd(), 1);
    assert!(
        lines[0].ends_with("from 320x200"),
        "the frame shows the swap chain: {}",
        lines[0]
    );
    for _ in 0..3 {
        assert_eq!(h.clear_target(BLUE), D3D_OK, "Clear");
        assert_pixel_eq(h.read_pixel(1, 1), BLUE, "the device's next frame");
        assert_eq!(h.present(), D3D_OK, "the device's next Present");
    }
    bystander.check_ended();
    assert_eq!(h.release_device(), 0, "the last Release");
}

/// Run `workload` in a child that logs the drawables it presents into.
fn in_drawable_child(child_name: &str, workload: impl FnOnce()) {
    if running_as(child_name) {
        workload();
    } else {
        run_in_private_log_child_with(child_name, DRAWABLE_LOG_FILTER, PRESENT_OCCLUDED);
    }
}

#[test]
fn a_swap_chain_released_in_the_pointer_read_of_its_present_is_shown() {
    in_drawable_child("chain-present-release.exe", || {
        let (h, bystander, hr) = present_a_chain_released_in_it(|_| {});
        check_released_chain_presented(h, &bystander, hr);
    });
}

/// The handler goes on using the device, whose frames would destroy the swap chain's texture.
///
/// Each round reads an image back, which sends a frame and waits for it, so
/// the encoder is past every frame that names the texture.
#[test]
fn a_swap_chain_released_in_its_present_is_shown_after_frames_of_the_handler() {
    in_drawable_child("chain-present-release-frames.exe", || {
        let (h, bystander, hr) = present_a_chain_released_in_it(|h| {
            const GREEN: u32 = 0xFF00_FF00;
            for _ in 0..8 {
                assert_eq!(h.clear_target(GREEN), D3D_OK, "Clear");
                assert_pixel_eq(h.read_pixel(1, 1), GREEN, "a frame of the handler");
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        check_released_chain_presented(h, &bystander, hr);
    });
}

/// The handler resets the device, which drains everything the encoder still keeps.
#[test]
fn a_swap_chain_released_in_its_present_is_shown_after_a_reset_of_the_handler() {
    in_drawable_child("chain-present-release-reset.exe", || {
        let (h, bystander, hr) = present_a_chain_released_in_it(|h| {
            assert_eq!(h.reset(640, 480), D3D_OK, "Reset in the handler");
        });
        check_released_chain_presented(h, &bystander, hr);
    });
}

#[test]
fn a_swap_chain_and_its_device_released_in_its_present_end_after_that() {
    in_drawable_child("chain-present-release-device.exe", || {
        let (_, bystander, hr) = present_a_chain_released_in_it(|h| {
            assert_eq!(h.release_device(), 0, "the last Release");
        });
        assert_eq!(
            hr, D3DERR_INVALIDCALL,
            "Present of a swap chain whose device ended in it"
        );
        bystander.check_ended();
    });
}

/// Another thread's `Release` waits for the `Reset` on a multithreaded device, then ends it.
#[test]
fn a_release_on_another_thread_waits_for_the_reset() {
    in_child("reset-thread-release.exe", || {
        let h = device_to_end(D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED);
        let bystander = Bystander::new(h.hwnd());
        let in_reset: &'static Barrier = Box::leak(Box::new(Barrier::new(2)));
        let released: &'static AtomicBool = Box::leak(Box::default());
        run_at_next_message(h.hwnd(), WM_DISPLAYCHANGE, move || {
            in_reset.wait();
            // Time for the other thread to reach its Release.
            std::thread::sleep(Duration::from_millis(100));
            assert!(
                !released.load(Ordering::Acquire),
                "the Release returned while the Reset ran"
            );
        });
        let shared = h.shared();
        std::thread::scope(|scope| {
            let release = spawn_scoped(scope, move || {
                in_reset.wait();
                let left = shared.release();
                released.store(true, Ordering::Release);
                left
            });
            assert_eq!(reset_to_fullscreen(h, 640, 480), D3D_OK, "Reset");
            // The end of the device moves this thread's window, which has to
            // answer the messages that sends.
            let start = Instant::now();
            while !released.load(Ordering::Acquire) && start.elapsed() < RELEASE_LIMIT {
                assert!(
                    pump_until_quiet(Duration::from_millis(20), Duration::from_secs(1)),
                    "no WM_QUIT"
                );
            }
            assert!(released.load(Ordering::Acquire), "the Release never ended");
            let left = release.join().expect("the releasing thread returns");
            assert_eq!(left, 0, "the last Release");
        });
        bystander.check_given_back();
    });
}

/// How far the two threads of a test with a `Reset` next to a busy thread are.
#[derive(Default)]
struct Progress {
    /// Returns of `Reset` under test.
    resets: AtomicU32,
    /// Rounds of device calls the other thread has finished.
    calls: AtomicU32,
    done: AtomicBool,
}

impl Progress {
    /// End the process with `what` once no `Reset` has returned for [`RESET_LIMIT`].
    ///
    /// The threads of a deadlock cannot fail their own test, so a thread
    /// outside it does. In a deadlock the other thread finishes no call
    /// either, which tells it from a `Reset` that is never given the lock.
    fn fail_if_stuck(&self, what: &str) {
        let start = Instant::now();
        let mut resets = (0, start);
        let mut calls = (0, start);
        while !self.done.load(Ordering::Acquire) {
            for (seen, counter) in [(&mut resets, &self.resets), (&mut calls, &self.calls)] {
                let count = counter.load(Ordering::Acquire);
                if count != seen.0 {
                    *seen = (count, Instant::now());
                }
            }
            assert!(
                resets.1.elapsed() < RESET_LIMIT,
                "stuck: no Reset has returned for {} ms, {} did before, and the other thread has \
                 finished no call for {} ms; {what}",
                resets.1.elapsed().as_millis(),
                resets.0,
                calls.1.elapsed().as_millis(),
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

/// A same-size fullscreen `Reset` on another thread while the window's thread calls the device.
///
/// The `Reset` holds the device's lock, and the window's thread waits for
/// that lock without handling messages. So a message the `Reset` sent to the
/// window would never be answered. `change` runs on the window once the
/// device has entered fullscreen.
fn reset_next_to_a_busy_window_thread(child_name: &str, change: impl FnOnce(usize)) {
    in_child(child_name, || {
        let h = device_to_end(D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED);
        h.hold_display_mode();
        assert_eq!(reset_to_fullscreen(h, 640, 480), D3D_OK, "the first Reset");
        change(h.hwnd());
        assert!(h.pump(), "no WM_QUIT expected");
        let shared = h.shared();
        let mut params = fullscreen_params(h.hwnd(), 640, 480);
        let progress = Progress::default();
        std::thread::scope(|scope| {
            spawn_scoped(scope, || {
                progress.fail_if_stuck(
                    "a Reset that holds the device's lock and sends to the window waits for the \
                     window's thread, which waits for the lock",
                );
            });
            let reset = spawn_scoped(scope, || {
                let hr = shared.reset(&mut params);
                progress.done.store(true, Ordering::Release);
                hr
            });
            while !progress.done.load(Ordering::Acquire) {
                assert_eq!(h.test_cooperative_level(), D3D_OK, "TestCooperativeLevel");
                progress.calls.fetch_add(1, Ordering::Release);
                std::thread::yield_now();
            }
            let hr = reset.join().expect("the resetting thread returns");
            assert_eq!(hr, D3D_OK, "the same-size Reset");
        });
        assert_eq!(h.release_device(), 0, "the last Release");
    });
}

#[test]
fn a_same_size_reset_on_another_thread_returns_while_the_window_thread_is_busy() {
    reset_next_to_a_busy_window_thread("reset-thread-busy-window.exe", |_| {});
}

/// The bit a style write cannot set does not make the window count as changed.
#[test]
fn a_same_size_reset_of_a_topmost_window_returns_while_the_window_thread_is_busy() {
    reset_next_to_a_busy_window_thread("reset-thread-busy-topmost.exe", |window| {
        make_topmost(window);
        assert_ne!(window_long(window, GWL_EXSTYLE) & WS_EX_TOPMOST, 0);
    });
}

/// A caption put on and taken off again leaves the client area inset at the monitor's rect.
#[test]
fn a_same_size_reset_gives_an_inset_client_area_its_size_back() {
    in_child("reset-inset-client.exe", || {
        let h = device_to_end(D3DCREATE_HARDWARE_VERTEXPROCESSING);
        h.hold_display_mode();
        assert_eq!(reset_to_fullscreen(h, 640, 480), D3D_OK, "the first Reset");
        assert!(h.pump(), "no WM_QUIT expected");
        let window = h.hwnd();
        let style = window_long(window, GWL_STYLE);
        set_window_long(window, GWL_STYLE, style | WS_CAPTION);
        set_window_pos(window, 0, 0, 600, 400);
        set_window_pos(window, 0, 0, 640, 480);
        set_window_long(window, GWL_STYLE, style);
        assert_ne!(client_size(window), (640, 480), "the client area is inset");
        assert_eq!(reset_to_fullscreen(h, 640, 480), D3D_OK, "the same Reset");
        assert_eq!(client_size(window), (640, 480), "the client area after it");
        assert_eq!(h.release_device(), 0, "the last Release");
    });
}

/// Topmost is not a style the game changed, so the windowed style comes back.
#[test]
fn a_window_made_topmost_in_fullscreen_gets_its_caption_back() {
    in_child("reset-topmost-windowed.exe", || {
        let h = device_to_end(D3DCREATE_HARDWARE_VERTEXPROCESSING);
        h.hold_display_mode();
        assert_eq!(reset_to_fullscreen(h, 640, 480), D3D_OK, "the first Reset");
        assert!(h.pump(), "no WM_QUIT expected");
        make_topmost(h.hwnd());
        assert_eq!(h.reset(640, 480), D3D_OK, "the windowed Reset");
        assert_eq!(h.window_style() & WS_CAPTION, WS_CAPTION, "the caption");
        assert_ne!(h.window_exstyle() & WS_EX_TOPMOST, 0, "still topmost");
        assert_eq!(h.release_device(), 0, "the last Release");
    });
}

/// The same `Reset` on the window's thread, as D3D9 asks, while another thread calls the device.
///
/// That thread spends nothing outside the device, so its next call enters
/// the lock right after the last one left it. The waiting thread still gets
/// its turn in every call.
#[test]
fn a_same_size_reset_on_the_window_thread_returns_while_a_second_thread_is_busy() {
    const RESETS: u32 = 10;
    in_child_with("reset-window-busy-thread.exe", SLOW_PRESENTS, || {
        let h = device_to_end(D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED);
        h.hold_display_mode();
        assert_eq!(reset_to_fullscreen(h, 640, 480), D3D_OK, "the first Reset");
        assert!(h.pump(), "no WM_QUIT expected");
        let shared = h.shared();
        let progress = Progress::default();
        let mut longest = Duration::ZERO;
        std::thread::scope(|scope| {
            spawn_scoped(scope, || {
                progress.fail_if_stuck("the second thread clears and presents");
            });
            spawn_scoped(scope, || {
                while !progress.done.load(Ordering::Acquire) {
                    assert_eq!(shared.clear_target(0xFF00_FF00), D3D_OK, "Clear");
                    assert_eq!(shared.present(), D3D_OK, "Present");
                    progress.calls.fetch_add(1, Ordering::Release);
                }
            });
            for _ in 0..RESETS {
                let start = Instant::now();
                assert_eq!(h.test_cooperative_level(), D3D_OK, "TestCooperativeLevel");
                let polled = Instant::now();
                assert_eq!(reset_to_fullscreen(h, 640, 480), D3D_OK, "Reset");
                longest = longest.max(polled - start).max(polled.elapsed());
                progress.resets.fetch_add(1, Ordering::Release);
                if longest >= TURN_LIMIT {
                    break;
                }
                assert!(h.pump(), "no WM_QUIT expected");
            }
            progress.done.store(true, Ordering::Release);
        });
        assert!(
            longest < TURN_LIMIT,
            "a TestCooperativeLevel or a Reset took {longest:?} next to the busy thread, after {} \
             Resets",
            progress.resets.load(Ordering::Acquire),
        );
        assert_eq!(h.release_device(), 0, "the last Release");
    });
}

/// A game that releases its device when the display mode comes back with the activation.
#[test]
fn a_device_released_while_its_mode_is_set_again_ends_after_that() {
    in_child("reactivate-release.exe", || {
        let h = device_to_end(D3DCREATE_HARDWARE_VERTEXPROCESSING);
        let bystander = Bystander::new(h.hwnd());
        assert_eq!(reset_to_fullscreen(h, 640, 480), D3D_OK, "Reset");
        h.send_window_message(WM_ACTIVATEAPP, 0, 0);
        assert_eq!(
            current_display_mode(),
            registry_display_mode(),
            "WM_ACTIVATEAPP FALSE puts the display mode back"
        );
        bystander.end_at_display_change(move || {
            assert_eq!(h.release_device(), 0, "the last Release");
        });
        h.send_window_message(WM_ACTIVATEAPP, 1, 0);
        assert!(h.pump(), "no WM_QUIT expected");
        bystander.check_ended();
    });
}

/// The `Release` that leaves a device to its texture gives the mode back, and the texture goes.
#[test]
fn a_texture_released_while_its_device_leaves_fullscreen_ends_the_device_after_that() {
    in_child("settle-release.exe", || {
        let h = device_to_end(D3DCREATE_HARDWARE_VERTEXPROCESSING);
        let bystander = Bystander::new(h.hwnd());
        let texture = h.create_texture(4, 4, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
        assert_eq!(reset_to_fullscreen(h, 640, 480), D3D_OK, "Reset");
        bystander.end_at_display_change(move || drop(texture));
        assert_eq!(
            h.release_device(),
            1,
            "the texture held the device at the Release"
        );
        bystander.check_ended();
    });
}

/// [`a_device_released_in_a_message_of_its_reset_ends_after_the_reset`] through Direct3D 8.
///
/// The frontend's own device goes with the D3D9 one, and its `Reset` is
/// still running as well.
#[cfg(target_arch = "x86")]
#[test]
fn a_d3d8_device_released_in_a_message_of_its_reset_ends_after_the_reset() {
    in_child("reset-release-d3d8.exe", || {
        let d = Device8::new();
        let bystander = Bystander::new(d.window);
        bystander.end_at_display_change(last_release_8(&d));
        assert_eq!(
            reset_to_fullscreen_8(&d),
            D3DERR_INVALIDCALL,
            "Reset of a device that ended in it"
        );
        bystander.check_ended();
        d.finish_ended();
    });
}

/// [`a_device_released_in_the_pointer_read_of_its_present_ends_after_that`] through Direct3D 8.
#[cfg(target_arch = "x86")]
#[test]
fn a_d3d8_device_released_in_the_pointer_read_of_its_present_ends_after_that() {
    in_child("present-release-d3d8.exe", || {
        let d = Device8::new();
        let bystander = Bystander::new(d.window);
        assert_eq!(reset_to_fullscreen_8(&d), D3D_OK, "Reset");
        assert!(
            foreground_window(d.window),
            "the device's window is in front"
        );
        bystander.end_at_pointer_read(last_release_8(&d));
        // SAFETY: the device is live at the call.
        let vtbl = unsafe { deref_vtbl::<IDirect3DDevice8Vtbl>(d.device) };
        // SAFETY: as above; null arguments present the whole back buffer.
        let hr = unsafe {
            (vtbl.present)(
                d.device,
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null_mut(),
                core::ptr::null(),
            )
        };
        assert_eq!(
            hr, D3DERR_INVALIDCALL,
            "Present of a device that ended in it"
        );
        bystander.check_ended();
        d.finish_ended();
    });
}

/// The `Release` that ends the device of `d`, for a handler to run.
#[cfg(target_arch = "x86")]
fn last_release_8(d: &Device8) -> impl FnOnce() + 'static {
    let device = d.device;
    move || {
        // SAFETY: the device is live until this, its last `Release`.
        let vtbl = unsafe { deref_vtbl::<IUnknownVtbl8>(device) };
        // SAFETY: as above.
        assert_eq!(unsafe { (vtbl.release)(device) }, 0, "the last Release");
    }
}

/// `Reset` to fullscreen at 640x480, the display mode being held already.
#[cfg(target_arch = "x86")]
fn reset_to_fullscreen_8(d: &Device8) -> i32 {
    let mut params = D3DPRESENT_PARAMETERS8 {
        back_buffer_width: 640,
        back_buffer_height: 480,
        windowed: 0,
        ..windowed_params(d.window)
    };
    // SAFETY: the device is live at the call.
    let vtbl = unsafe { deref_vtbl::<IDirect3DDevice8Vtbl>(d.device) };
    // SAFETY: as above; `params` is writable for the call.
    unsafe { (vtbl.reset)(d.device, &raw mut params) }
}
