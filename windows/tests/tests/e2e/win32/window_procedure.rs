//! The window procedure a device installs, as the window's own code reads it back.

use mtld3d_tests::{
    Harness, HarnessConfig, WindowStyle, create_window, destroy_window,
    os::{
        HARNESS_PROBE_REPLY, SUBCLASS_PROBE_REPLY, WM_HARNESS_PROBE, WM_SUBCLASS_PROBE,
        call_procedure_directly, harness_window_proc, harness_window_proc_w, is_window_unicode,
        make_window_unicode, send_message, subclass_window, subclass_window_proc,
        unsubclass_window, window_proc, window_proc_w,
    },
};

/// The high word of every handle user32 hands out in place of a window procedure.
const PROCEDURE_HANDLE: u32 = 0xFFFF;

/// Whether `procedure`, as `GetWindowLong(Ptr)` read it, is a handle rather than an address.
fn is_procedure_handle(procedure: usize) -> bool {
    u32::try_from(procedure).is_ok_and(|value| value >> 16 == PROCEDURE_HANDLE)
}

/// A window of the harness's default size and style, Unicode when `unicode` is set.
fn window_of_kind(unicode: bool) -> usize {
    let config = HarnessConfig::default();
    let hwnd = create_window(config.width, config.height, false, &WindowStyle::Borderless);
    if unicode {
        make_window_unicode(hwnd);
    }
    hwnd
}

/// A device on `hwnd`, a window the test owns and destroys.
fn device_on(hwnd: usize) -> Harness {
    Harness::create(&HarnessConfig {
        device_window: hwnd,
        ..HarnessConfig::default()
    })
}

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
    assert!(
        !is_procedure_handle(hook),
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

/// A Unicode window reads the device's hook back as an address through `GetWindowLong(Ptr)W`.
///
/// The same contract as on an ANSI window, for the other kind: the hook is a
/// Unicode procedure there, so the Unicode read reports its address, a
/// direct call of it reaches the window's own procedure, and the window
/// reports its own procedure again once the device is gone.
#[test]
fn a_unicode_window_reads_the_hook_back_as_an_address_it_can_call() {
    let hwnd = window_of_kind(true);
    let harness = device_on(hwnd);
    let hook = window_proc_w(hwnd);
    assert_ne!(
        hook,
        harness_window_proc_w(),
        "the window is subclassed while a device lives"
    );
    assert!(
        !is_procedure_handle(hook),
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
        window_proc_w(hwnd),
        harness_window_proc_w(),
        "the window reports its own procedure once the device is gone"
    );
    drop(harness);
    destroy_window(hwnd);
}

/// A window keeps its character set while a device lives and after it is released.
///
/// Installing a procedure of the other kind changes what `IsWindowUnicode`
/// answers, and with it how user32 converts the text of every message the
/// window receives. The hook is installed as the window's own kind, so
/// neither an ANSI nor a Unicode window changes kind.
#[test]
fn a_window_keeps_its_character_set_while_a_device_lives_and_after() {
    for unicode in [false, true] {
        let kind = if unicode { "unicode" } else { "ansi" };
        let hwnd = window_of_kind(unicode);
        assert_eq!(
            is_window_unicode(hwnd),
            unicode,
            "{kind}: before the device"
        );
        let harness = device_on(hwnd);
        assert_eq!(
            is_window_unicode(hwnd),
            unicode,
            "{kind}: while the device lives"
        );
        assert_eq!(harness.release_device(), 0, "the device is fully released");
        assert_eq!(
            is_window_unicode(hwnd),
            unicode,
            "{kind}: once the device is gone"
        );
        drop(harness);
        destroy_window(hwnd);
    }
}

/// An application's subclass on top of the hook stays the window's procedure after the release.
///
/// A game that subclasses its window after the device exists forwards to
/// what its `SetWindowLong(Ptr)` returned, the hook. Putting the window's
/// original procedure back at release would cut that subclass out of the
/// chain, and with a subclass of the other kind it would put the original
/// back as the wrong kind. So the release leaves the procedure alone, and the
/// hook keeps forwarding to the window's own procedure: a probe of the
/// subclass reaches the subclass, and a probe of the window's own procedure
/// passes through the subclass and the hook to it. A second device on the
/// window joins the hook without installing it again over the subclass.
/// Both an ANSI subclass and a Unicode one on the ANSI harness window.
#[test]
fn a_subclass_on_top_of_the_hook_stays_the_window_procedure_after_release() {
    for ansi_subclass in [true, false] {
        let kind = if ansi_subclass {
            "ansi subclass"
        } else {
            "unicode subclass"
        };
        let current_proc = |hwnd| {
            if ansi_subclass {
                window_proc(hwnd)
            } else {
                window_proc_w(hwnd)
            }
        };
        let harness = Harness::new();
        let hwnd = harness.hwnd();
        subclass_window(hwnd, ansi_subclass);
        assert_eq!(harness.release_device(), 0, "the device is fully released");
        assert_eq!(
            current_proc(hwnd),
            subclass_window_proc(ansi_subclass),
            "{kind}: the subclass stays the window's procedure once the device is gone"
        );
        assert_eq!(
            is_window_unicode(hwnd),
            !ansi_subclass,
            "{kind}: the window is of the subclass's kind"
        );
        assert_eq!(
            send_message(hwnd, WM_SUBCLASS_PROBE, 0, 0),
            SUBCLASS_PROBE_REPLY,
            "{kind}: the subclass receives the window's messages"
        );
        assert_eq!(
            send_message(hwnd, WM_HARNESS_PROBE, 0, 0),
            HARNESS_PROBE_REPLY,
            "{kind}: a message passes through the subclass and the hook to the window's own procedure"
        );

        let second = device_on(hwnd);
        assert_eq!(
            current_proc(hwnd),
            subclass_window_proc(ansi_subclass),
            "{kind}: a second device joins the hook rather than installing it over the subclass"
        );
        assert_eq!(
            second.release_device(),
            0,
            "the second device is fully released"
        );
        assert_eq!(
            current_proc(hwnd),
            subclass_window_proc(ansi_subclass),
            "{kind}: the subclass stays after the second device too"
        );
        assert_eq!(
            send_message(hwnd, WM_HARNESS_PROBE, 0, 0),
            HARNESS_PROBE_REPLY,
            "{kind}: the window's own procedure still receives its messages"
        );
        // The harness that created the window destroys it, through the subclass and the hook.
        drop(second);
        drop(harness);
    }
}

/// A device on a window whose subclass came off again gives the window its own procedure back.
///
/// The first release leaves the hook under the application's subclass. Once
/// the application takes the subclass off, through the `SetWindowLong(Ptr)`
/// of its kind and the value that call saved, the hook is the window's
/// procedure again. A device that comes then joins the hook, and its release
/// puts the window's own ANSI procedure back, leaving an ANSI window. Both an
/// ANSI subclass and a Unicode one on the ANSI harness window.
#[test]
fn a_device_after_the_subclass_comes_off_gives_the_window_its_procedure_back() {
    for ansi_subclass in [true, false] {
        let kind = if ansi_subclass {
            "ansi subclass"
        } else {
            "unicode subclass"
        };
        let harness = Harness::new();
        let hwnd = harness.hwnd();
        subclass_window(hwnd, ansi_subclass);
        assert_eq!(harness.release_device(), 0, "the device is fully released");
        unsubclass_window(hwnd, ansi_subclass);

        let second = device_on(hwnd);
        assert_eq!(
            second.release_device(),
            0,
            "the second device is fully released"
        );
        assert_eq!(
            window_proc(hwnd),
            harness_window_proc(),
            "{kind}: the window runs its own procedure again"
        );
        assert!(
            !is_window_unicode(hwnd),
            "{kind}: the window is an ANSI window again"
        );
        assert_eq!(
            send_message(hwnd, WM_HARNESS_PROBE, 0, 0),
            HARNESS_PROBE_REPLY,
            "{kind}: the window's own procedure receives its messages"
        );
        drop(second);
        drop(harness);
    }
}
