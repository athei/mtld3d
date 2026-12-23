use super::*;

const WINDOW: usize = 0x1_0000;
const OTHER_WINDOW: usize = 0x2_0000;
const GAME_PROC: usize = 0x40_1000;
const GAME_SUBCLASS: usize = 0x40_2000;
const HOOK: usize = 0x7F_0000;
const FIRST: usize = 0xA000;
const SECOND: usize = 0xB000;

/// A window procedure slot standing in for `SetWindowLongPtr(GWLP_WNDPROC)`.
struct WindowProc {
    current: usize,
    writes: u32,
}

impl WindowProc {
    const fn new() -> Self {
        Self {
            current: GAME_PROC,
            writes: 0,
        }
    }

    fn hook(&mut self) -> usize {
        self.writes += 1;
        core::mem::replace(&mut self.current, HOOK)
    }

    /// Put `original` back while the hook is the current procedure; `false` when it is not.
    fn restore(&mut self, original: usize) -> bool {
        if self.current != HOOK {
            return false;
        }
        self.writes += 1;
        self.current = original;
        true
    }

    /// The application's own subclass on top of whatever runs now.
    fn subclass(&mut self) {
        self.writes += 1;
        self.current = GAME_SUBCLASS;
    }

    /// The application taking its subclass off again, putting back what it replaced.
    fn unsubclass(&mut self) {
        self.writes += 1;
        self.current = HOOK;
    }
}

/// The route of a message to `device`, forwarded to the game's procedure.
const fn routed(device: usize) -> Route {
    Route::Device {
        device,
        original: GAME_PROC,
    }
}

const ORPHAN: Option<Route> = Some(Route::Orphan {
    original: GAME_PROC,
});

#[test]
fn a_second_device_joins_the_hook_instead_of_hooking_the_hook() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    assert_eq!(
        subclasses.register(WINDOW, FIRST, || proc.hook()),
        Registered::Installed
    );
    assert_eq!(
        subclasses.register(WINDOW, SECOND, || proc.hook()),
        Registered::Joined
    );
    assert_eq!(
        proc.writes, 1,
        "only the first device replaces the procedure"
    );
    assert_eq!(
        subclasses.route(WINDOW),
        Some(routed(FIRST)),
        "messages reach the first device and forward to the game's procedure, not the hook"
    );
}

#[test]
fn a_device_that_yielded_receives_messages_only_alone() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || proc.hook());
    subclasses.yield_to_others(WINDOW, FIRST);
    subclasses.yield_to_others(OTHER_WINDOW, FIRST);
    assert_eq!(
        subclasses.route(WINDOW),
        Some(routed(FIRST)),
        "alone on the window it still receives them"
    );
    subclasses.register(WINDOW, SECOND, || proc.hook());
    assert_eq!(
        subclasses.route(WINDOW),
        Some(routed(SECOND)),
        "a device that joins later goes ahead of it"
    );
    assert_eq!(subclasses.devices_on(WINDOW), &[FIRST, SECOND]);
    subclasses.unregister(WINDOW, SECOND, |original| proc.restore(original));
    assert_eq!(subclasses.route(WINDOW), Some(routed(FIRST)));

    subclasses.unregister(WINDOW, FIRST, |original| proc.restore(original));
    subclasses.register(WINDOW, FIRST, || proc.hook());
    subclasses.register(WINDOW, SECOND, || proc.hook());
    assert_eq!(
        subclasses.route(WINDOW),
        Some(routed(FIRST)),
        "a device that left and joined again has not yielded"
    );
}

#[test]
fn releases_in_either_order_give_the_window_its_procedure_back() {
    for first_leaves_first in [true, false] {
        let mut proc = WindowProc::new();
        let mut subclasses = WindowSubclasses::default();
        subclasses.register(WINDOW, FIRST, || proc.hook());
        subclasses.register(WINDOW, SECOND, || proc.hook());

        let (leaves, stays) = if first_leaves_first {
            (FIRST, SECOND)
        } else {
            (SECOND, FIRST)
        };
        assert_eq!(
            subclasses.unregister(WINDOW, leaves, |original| proc.restore(original)),
            Unregistered::Shared
        );
        assert_eq!(proc.current, HOOK, "the hook stays while a device is left");
        assert_eq!(
            subclasses.route(WINDOW),
            Some(routed(stays)),
            "the device left behind receives the messages"
        );

        assert_eq!(
            subclasses.unregister(WINDOW, stays, |original| proc.restore(original)),
            Unregistered::Restored
        );
        assert_eq!(
            proc.current, GAME_PROC,
            "the last device puts the game's procedure back"
        );
        assert_eq!(subclasses.route(WINDOW), None);
        assert_eq!(proc.writes, 2, "one install and one restore");
    }
}

#[test]
fn an_unregistered_device_or_window_changes_nothing() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || proc.hook());

    assert_eq!(
        subclasses.unregister(OTHER_WINDOW, FIRST, |original| proc.restore(original)),
        Unregistered::NotRegistered
    );
    assert_eq!(
        subclasses.unregister(WINDOW, SECOND, |original| proc.restore(original)),
        Unregistered::NotRegistered
    );
    assert_eq!(subclasses.route(WINDOW), Some(routed(FIRST)));
    assert_eq!(proc.current, HOOK);

    // Registering the same device twice keeps one registration.
    subclasses.register(WINDOW, FIRST, || proc.hook());
    assert_eq!(
        subclasses.unregister(WINDOW, FIRST, |original| proc.restore(original)),
        Unregistered::Restored
    );
    assert_eq!(proc.current, GAME_PROC);
}

#[test]
fn every_device_on_a_window_is_listed_oldest_first() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    assert!(subclasses.devices_on(WINDOW).is_empty(), "no device yet");
    subclasses.register(WINDOW, FIRST, || proc.hook());
    subclasses.register(WINDOW, SECOND, || proc.hook());
    assert_eq!(subclasses.devices_on(WINDOW), &[FIRST, SECOND]);
    assert_eq!(subclasses.devices_on(OTHER_WINDOW), []);
    subclasses.unregister(WINDOW, FIRST, |original| proc.restore(original));
    assert_eq!(subclasses.devices_on(WINDOW), &[SECOND]);
    subclasses.unregister(WINDOW, SECOND, |original| proc.restore(original));
    assert!(
        subclasses.devices_on(WINDOW).is_empty(),
        "the window is gone"
    );
}

#[test]
fn a_hold_ends_with_the_outermost_hook_call_not_the_nested_one() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || proc.hook());

    // A restore: the outer `WM_SYSCOMMAND` sends `WM_SIZE`, then the activation.
    assert_eq!(subclasses.enter(WINDOW), Some(routed(FIRST)));
    assert_eq!(subclasses.enter(WINDOW), Some(routed(FIRST)));
    subclasses.hold_until_dispatch_ends(WINDOW, FIRST);
    assert_eq!(
        subclasses.leave(WINDOW),
        None,
        "the WM_SIZE returned inside the dispatch"
    );
    assert_eq!(subclasses.enter(WINDOW), Some(routed(FIRST)));
    assert_eq!(
        subclasses.leave(WINDOW),
        None,
        "the activation returned inside it too"
    );
    assert_eq!(
        subclasses.leave(WINDOW),
        Some(FIRST),
        "the outer call ends the dispatch"
    );

    // The next dispatch was held by nobody.
    assert_eq!(subclasses.enter(WINDOW), Some(routed(FIRST)));
    assert_eq!(subclasses.leave(WINDOW), None);
}

#[test]
fn a_hold_made_by_the_outermost_call_ends_with_it() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || proc.hook());
    subclasses.enter(WINDOW);
    subclasses.hold_until_dispatch_ends(WINDOW, FIRST);
    assert_eq!(subclasses.leave(WINDOW), Some(FIRST));
}

#[test]
fn a_device_that_left_during_the_dispatch_is_not_named() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || proc.hook());
    subclasses.register(WINDOW, SECOND, || proc.hook());
    subclasses.enter(WINDOW);
    subclasses.hold_until_dispatch_ends(WINDOW, FIRST);
    subclasses.unregister(WINDOW, FIRST, |original| proc.restore(original));
    assert_eq!(subclasses.leave(WINDOW), None, "the holder is gone");

    // The last device leaving drops the window's count with it.
    subclasses.enter(WINDOW);
    subclasses.hold_until_dispatch_ends(WINDOW, SECOND);
    subclasses.unregister(WINDOW, SECOND, |original| proc.restore(original));
    assert_eq!(subclasses.leave(WINDOW), None);
    assert_eq!(
        subclasses.enter(WINDOW),
        None,
        "no device, nothing to count"
    );
}

#[test]
fn a_window_registered_again_mid_dispatch_ends_a_hold_early_never_late() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || proc.hook());
    // The outer call, then a handler that releases the only device and makes another.
    subclasses.enter(WINDOW);
    subclasses.unregister(WINDOW, FIRST, |original| proc.restore(original));
    subclasses.register(WINDOW, SECOND, || proc.hook());
    // A nested call on the new registration holds its dispatch.
    subclasses.enter(WINDOW);
    subclasses.hold_until_dispatch_ends(WINDOW, SECOND);
    assert_eq!(
        subclasses.leave(WINDOW),
        Some(SECOND),
        "the new entry never saw the outer call, so the nested one ends the hold"
    );
    assert_eq!(
        subclasses.leave(WINDOW),
        None,
        "the outer call's leave finds nothing held"
    );
}

#[test]
fn a_hold_on_a_window_no_device_holds_keeps_nothing() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.hold_until_dispatch_ends(OTHER_WINDOW, FIRST);
    subclasses.register(OTHER_WINDOW, FIRST, || proc.hook());
    subclasses.enter(OTHER_WINDOW);
    assert_eq!(subclasses.leave(OTHER_WINDOW), None);
    assert_eq!(
        subclasses.leave(OTHER_WINDOW),
        None,
        "an unbalanced leave stays at zero"
    );
}

#[test]
fn a_device_moving_between_windows_leaves_the_one_it_came_from() {
    let mut first_window = WindowProc::new();
    let mut second_window = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || first_window.hook());
    subclasses.register(OTHER_WINDOW, SECOND, || second_window.hook());

    // A Reset that retargets the first device onto the second device's window.
    subclasses.unregister(WINDOW, FIRST, |original| first_window.restore(original));
    subclasses.register(OTHER_WINDOW, FIRST, || second_window.hook());
    assert_eq!(first_window.current, GAME_PROC);
    assert_eq!(second_window.writes, 1, "the second window is hooked once");
    assert_eq!(subclasses.route(OTHER_WINDOW), Some(routed(SECOND)));
}

#[test]
fn a_refused_restore_keeps_the_entry_with_no_device() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || proc.hook());
    proc.subclass();

    assert_eq!(
        subclasses.unregister(WINDOW, FIRST, |original| proc.restore(original)),
        Unregistered::Orphaned
    );
    assert_eq!(
        proc.current, GAME_SUBCLASS,
        "the application's subclass stays the window's procedure"
    );
    assert_eq!(subclasses.devices_on(WINDOW), []);
    assert_eq!(
        subclasses.route(WINDOW),
        ORPHAN,
        "the hook still knows the procedure it forwards to"
    );
    assert_eq!(
        subclasses.unregister(WINDOW, FIRST, |original| proc.restore(original)),
        Unregistered::NotRegistered,
        "a device that already left does not try the restore again"
    );
}

#[test]
fn a_hook_call_with_no_device_forwards_and_is_counted() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || proc.hook());
    proc.subclass();
    subclasses.unregister(WINDOW, FIRST, |original| proc.restore(original));

    assert_eq!(
        subclasses.enter(WINDOW),
        ORPHAN,
        "the outer call has no device"
    );
    // A device joins during the dispatch, and a nested call holds it.
    subclasses.register(WINDOW, SECOND, || proc.hook());
    assert_eq!(subclasses.enter(WINDOW), Some(routed(SECOND)));
    subclasses.hold_until_dispatch_ends(WINDOW, SECOND);
    assert_eq!(
        subclasses.leave(WINDOW),
        None,
        "the nested call returns inside the dispatch"
    );
    assert_eq!(
        subclasses.leave(WINDOW),
        Some(SECOND),
        "the outer call with no device still ends the dispatch"
    );
    assert_eq!(
        subclasses.enter(OTHER_WINDOW),
        None,
        "a window the registry does not know goes to the default procedure"
    );
}

#[test]
fn a_hold_whose_device_leaves_with_the_restore_refused_names_nobody() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || proc.hook());
    proc.subclass();

    subclasses.enter(WINDOW);
    subclasses.hold_until_dispatch_ends(WINDOW, FIRST);
    assert_eq!(
        subclasses.unregister(WINDOW, FIRST, |original| proc.restore(original)),
        Unregistered::Orphaned
    );
    assert_eq!(
        subclasses.leave(WINDOW),
        None,
        "the holder left, though the entry stays"
    );
    assert_eq!(subclasses.route(WINDOW), ORPHAN);
}

#[test]
fn a_device_rejoining_a_window_with_no_device_installs_nothing() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || proc.hook());
    proc.subclass();
    subclasses.unregister(WINDOW, FIRST, |original| proc.restore(original));
    let writes = proc.writes;

    assert_eq!(
        subclasses.register(WINDOW, SECOND, || proc.hook()),
        Registered::Rejoined,
        "the hook still runs on the window, so the device joins it"
    );
    assert_eq!(proc.writes, writes, "the procedure is not replaced again");
    assert_eq!(proc.current, GAME_SUBCLASS);
    assert_eq!(subclasses.route(WINDOW), Some(routed(SECOND)));
}

#[test]
fn a_later_detach_tries_the_restore_again() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || proc.hook());
    proc.subclass();
    subclasses.unregister(WINDOW, FIRST, |original| proc.restore(original));
    subclasses.register(WINDOW, SECOND, || proc.hook());

    // While the application's subclass stays on top, the restore is refused again.
    assert_eq!(
        subclasses.unregister(WINDOW, SECOND, |original| proc.restore(original)),
        Unregistered::Orphaned
    );
    subclasses.register(WINDOW, SECOND, || proc.hook());

    // Once it is gone, the hook is current again and the restore goes through.
    proc.unsubclass();
    assert_eq!(
        subclasses.unregister(WINDOW, SECOND, |original| proc.restore(original)),
        Unregistered::Restored
    );
    assert_eq!(proc.current, GAME_PROC);
    assert_eq!(subclasses.route(WINDOW), None, "the entry is gone");
}

#[test]
fn a_window_that_no_longer_exists_drops_its_entry_without_a_write() {
    for hook_kind in [None, Some(true), Some(false)] {
        assert_eq!(
            restore_action(false, hook_kind, GAME_PROC),
            RestoreAction::Drop,
            "hook kind {hook_kind:?}"
        );
    }
}

#[test]
fn an_install_that_failed_leaves_nothing_to_put_back_or_keep() {
    for hook_kind in [None, Some(true), Some(false)] {
        assert_eq!(
            restore_action(true, hook_kind, 0),
            RestoreAction::Drop,
            "hook kind {hook_kind:?}"
        );
    }
}

#[test]
fn a_hook_under_another_procedure_keeps_its_entry() {
    let action = restore_action(true, None, GAME_PROC);
    assert_eq!(action, RestoreAction::Keep);
    assert!(!action.drops_entry());
}

#[test]
fn a_current_hook_puts_the_original_back_as_its_own_kind() {
    for ansi in [true, false] {
        let action = restore_action(true, Some(ansi), GAME_PROC);
        assert_eq!(action, RestoreAction::Put { ansi });
        assert!(action.drops_entry());
    }
    assert!(RestoreAction::Drop.drops_entry());
}

#[test]
fn a_destroyed_window_drops_its_entry() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || proc.hook());
    proc.subclass();
    subclasses.unregister(WINDOW, FIRST, |original| proc.restore(original));

    assert_eq!(subclasses.forget(WINDOW), None, "nothing was held");
    assert_eq!(subclasses.route(WINDOW), None);

    // A new window under the same handle value installs the hook again.
    let mut reused = WindowProc::new();
    assert_eq!(
        subclasses.register(WINDOW, SECOND, || reused.hook()),
        Registered::Installed
    );
    assert_eq!(reused.current, HOOK);
    assert_eq!(subclasses.forget(OTHER_WINDOW), None, "an unknown window");
}

#[test]
fn a_destroyed_window_drops_an_entry_with_devices_and_names_the_held_one() {
    let mut proc = WindowProc::new();
    let mut subclasses = WindowSubclasses::default();
    subclasses.register(WINDOW, FIRST, || proc.hook());

    // A handler of an outer call destroys the window; the destruction's own calls return first.
    subclasses.enter(WINDOW);
    subclasses.hold_until_dispatch_ends(WINDOW, FIRST);
    assert_eq!(
        subclasses.forget(WINDOW),
        Some(FIRST),
        "the hold of the dispatch still running is handed back"
    );
    assert_eq!(
        subclasses.leave(WINDOW),
        None,
        "the outer call finds no entry"
    );
    assert_eq!(
        subclasses.unregister(WINDOW, FIRST, |original| proc.restore(original)),
        Unregistered::NotRegistered,
        "the device leaves a window the registry no longer knows"
    );
    assert_eq!(proc.current, HOOK, "a destroyed window is not written to");
}
