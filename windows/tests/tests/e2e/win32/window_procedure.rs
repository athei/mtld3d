//! The window procedure a device installs, as the window's own code reads it back.

use mtld3d_tests::{
    Harness,
    os::{
        HARNESS_PROBE_REPLY, WM_HARNESS_PROBE, call_procedure_directly, harness_window_proc,
        window_proc,
    },
};

/// The high word of every handle user32 hands out in place of a window procedure.
const PROCEDURE_HANDLE: usize = 0xFFFF;

/// An ANSI window reads the device's hook back as an address, and calling that address works.
///
/// user32 hands a procedure of the other character set out as a handle,
/// which only `CallWindowProc` can call. The harness window is an ANSI one,
/// as the windows of many D3D9 games are, and such a game calls the
/// procedure it read from its window directly. So the hook has to be an ANSI
/// procedure there: the address the window reports is the hook's own, and a
/// direct call of it reaches the window's procedure behind the hook.
#[test]
fn an_ansi_window_reads_the_hook_back_as_an_address_it_can_call() {
    let harness = Harness::new();
    let hwnd = harness.hwnd();
    let hook = window_proc(hwnd);
    assert_ne!(
        hook,
        harness_window_proc(),
        "the window is subclassed while a device lives"
    );
    assert_ne!(
        hook >> 16,
        PROCEDURE_HANDLE,
        "the window reports the hook as an address, not as a handle ({hook:#x})"
    );
    // SAFETY: `hook` is the procedure the window runs, and the assertion
    // above showed it is an address.
    let reply = unsafe { call_procedure_directly(hook, hwnd, WM_HARNESS_PROBE, 0, 0) };
    assert_eq!(
        reply, HARNESS_PROBE_REPLY,
        "a direct call of the hook reaches the window's own procedure"
    );
    assert_eq!(harness.release_device(), 0, "the device is fully released");
    assert_eq!(
        window_proc(hwnd),
        harness_window_proc(),
        "the window reports its own procedure once the device is gone"
    );
}
