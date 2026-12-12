//! The presentation pacer on the clock's queue: what each window's pacer is asked, and its waits.
//!
//! Mounted in the clock's tests, whose harness it shares.

use super::*;
use crate::metal::presenter::clock::presentation_pacer::{
    Paced as Pacing, period_ns, refresh_ns, wait_for_change,
};

/// A clock names its period and the display's refresh in ns; a display of unknown rate none.
#[test]
fn a_clock_names_its_period_and_the_displays_refresh_in_ns() {
    let clock = |rate_hz: u32, display_hz: u32| PresentClock {
        rate_micro_hz: rate_hz * 1_000_000,
        display_micro_hz: display_hz * 1_000_000,
    };
    assert_eq!(period_ns(clock(50, 60)), 20_000_000);
    assert_eq!(refresh_ns(clock(50, 60)), 16_666_667);
    assert_eq!(
        refresh_ns(clock(50, 0)),
        0,
        "a display of unknown rate has no refresh"
    );
}
/// A window's pacer is handed that window's frames alone, oldest first.
#[test]
fn a_windows_pacer_is_handed_its_own_frames_alone() {
    let (view_a, a) = window(0x60);
    let (view_b, b) = window(0x61);
    let clock = ClockState::new();
    queue(&clock, &b, 1, 0);
    queue(&clock, &a, 2, 0);
    queue(&clock, &b, 3, 1);
    queue(&clock, &a, 4, 1);
    let seqs = |att: &Arc<Attachment>| -> Vec<u64> {
        let (waiting, count) = clock.lock().waiting_of(att);
        waiting[..count].iter().map(|frame| frame.seq).collect()
    };
    assert_eq!(seqs(&a), [2, 4]);
    assert_eq!(seqs(&b), [1, 3]);
    unregister(view_a);
    unregister(view_b);
}

/// A window whose pacer waits holds no other window's frame: the frame due is shown.
///
/// Window A's frame behind the one it just showed waits for the display's
/// next refresh; window B's frame, queued behind it, is shown meanwhile.
#[test]
fn a_window_waiting_holds_no_other_windows_frame() {
    let (view_a, a) = window(0x64);
    let (view_b, b) = window(0x65);
    let clock = ClockState::new();
    let (_, host_now) = host_clock_now();
    let now_ns = host_seconds_to_ns(host_now);
    queue(&clock, &a, 1, 0);
    let shown = clock.lock().pace(now_ns);
    assert!(matches!(shown, Some((0, Pacing::Show(_)))), "{shown:?}");
    clock.lock().commit(&a, 1);
    clock.lock().take_at(0).expect("a queued frame");
    queue(&clock, &a, 2, 1);
    queue(&clock, &b, 3, 0);
    let paced = clock.lock().pace(now_ns);
    assert!(matches!(paced, Some((1, Pacing::Show(_)))), "{paced:?}");
    let mut a_alone = clock.lock();
    a_alone.queue.remove(1);
    let waits = a_alone.pace(now_ns);
    drop(a_alone);
    assert!(matches!(waits, Some((0, Pacing::Defer(_)))), "{waits:?}");
    unregister(view_a);
    unregister(view_b);
}

/// Whether a minute's `wait_for_change` on its own thread wakes once `change` runs.
fn wakes_on(clock: &ClockState, change: impl FnOnce()) -> bool {
    let (sender, receiver) = mpsc::channel();
    thread::scope(|scope| {
        scope.spawn(|| {
            drop(wait_for_change(
                clock,
                clock.lock(),
                Duration::from_secs(60),
            ));
            let _ = sender.send(());
        });
        assert!(receiver.recv_timeout(PARKED).is_err(), "the wait is parked");
        change();
        let woke = receiver.recv_timeout(WOKEN).is_ok();
        if !woke {
            // Let the waiter go, so the test fails instead of hanging.
            clock.lock().stop = true;
            clock.changed.notify_all();
        }
        woke
    })
}

/// The show thread waiting on a frame wakes when that frame gives way to a newer one at a claim.
#[test]
fn a_wait_ends_when_the_frame_waited_on_gives_way() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let (view, att) = window(0x62);
    let clock = ClockState::new();
    for slot in 0..CLOCK_SLOTS {
        queue(&clock, &att, slot as u64 + 1, slot);
    }
    assert!(wakes_on(&clock, || {
        claim(&clock, &att, SIZE, FORMAT, &device).expect("the oldest gives way");
    }));
    assert_eq!(queued_seqs(&clock), [2, 3]);
    unregister(view);
}

/// The show thread waiting on a frame wakes when a settle drops it.
#[test]
fn a_wait_ends_when_a_settle_drops_the_frame_waited_on() {
    let (view, att) = window(0x63);
    let clock = ClockState::new();
    queue(&clock, &att, 1, 0);
    assert!(wakes_on(&clock, || settle(&clock, Some(&att))));
    assert_eq!(queued_seqs(&clock), [] as [u64; 0]);
    unregister(view);
}
