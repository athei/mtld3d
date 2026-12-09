//! The present clock's ring and queue, without a device.
//!
//! Frames carry a null layer, which their `Drop` accepts, and the rings are
//! built without textures, so no Metal object is touched. What is pinned is
//! which slot a claim takes and which frame gives way when none is free; that
//! leaving the clock and an idle wait drop the queued frames and wait for the
//! one being shown, which another thread frees; and the two rules that drop a
//! frame the show thread took.

use std::{sync::mpsc, thread};

use mtld3d_shared::mtl::ColorSpacePolicy;

use super::*;
use crate::metal::macdrv::attachment::{
    AttachFlags, AttachLatches, register, test_address_block, unregister,
};

/// A 50 Hz clock on a 60 Hz display, which keeps up with it.
const PAL_CLOCK: PresentClock = PresentClock {
    rate_micro_hz: 50_000_000,
    display_micro_hz: 60_000_000,
};

/// A 120 Hz clock on a 60 Hz display, which it outruns.
const FAST_CLOCK: PresentClock = PresentClock {
    rate_micro_hz: 120_000_000,
    display_micro_hz: 60_000_000,
};

/// How long a test lets a waiter run before it reads it as parked.
const PARKED: Duration = Duration::from_millis(50);
/// How long a test waits for a woken waiter to report.
const WOKEN: Duration = Duration::from_secs(5);

/// A registered record for window `hwnd`, and the view address that unregisters it.
fn window(hwnd: u64) -> (usize, Arc<Attachment>) {
    let view = test_address_block();
    let att = register(
        view,
        view + 8,
        &AttachLatches {
            hwnd,
            flags: AttachFlags::empty(),
            color_space: ColorSpacePolicy::Passthrough,
            pacing_bits: 0,
            backing_scale: 1,
            backing_scale_sink: 0,
            cursor_kick_sink: 0,
            client_surface_request_sink: 0,
            screen_sizes_sink: 0,
            client_surface: 0,
        },
    );
    (view, att)
}

/// A frame of `att`'s in `slot`, with tick `tick` on `clock`.
fn frame_at(
    att: &Arc<Attachment>,
    seq: u64,
    slot: usize,
    tick: Instant,
    clock: PresentClock,
) -> ClockFrame {
    ClockFrame {
        seq,
        att: Arc::clone(att),
        layer: MetalHandle::NULL,
        slot,
        tick,
        clock,
        source: (640, 480),
    }
}

fn frame(att: &Arc<Attachment>, seq: u64, slot: usize) -> ClockFrame {
    frame_at(att, seq, slot, Instant::now(), PAL_CLOCK)
}

/// `att`'s ring with `uses`, made as a claim makes it.
fn set_uses(clock: &ClockState, att: &Arc<Attachment>, uses: [SlotUse; CLOCK_SLOTS]) {
    clock.lock().ring_of(att).uses = uses;
}

fn uses_of(clock: &ClockState, att: &Arc<Attachment>) -> Option<[SlotUse; CLOCK_SLOTS]> {
    clock.lock().ring_mut(att).map(|ring| ring.uses)
}

fn queued_seqs(clock: &ClockState) -> Vec<u64> {
    clock.lock().queue.iter().map(|frame| frame.seq).collect()
}

#[test]
fn a_claim_takes_the_lowest_free_slot() {
    let mut uses = [SlotUse::Showing; CLOCK_SLOTS];
    uses[3] = SlotUse::Free;
    uses[1] = SlotUse::Free;
    assert_eq!(pick_slot(uses, Some(0)), SlotPick::Free(1));
    assert_eq!(
        pick_slot([SlotUse::Free; CLOCK_SLOTS], None),
        SlotPick::Free(0)
    );
}

#[test]
fn with_no_slot_free_the_oldest_queued_frame_gives_way() {
    let mut uses = [SlotUse::Showing; CLOCK_SLOTS];
    uses[2] = SlotUse::Queued;
    uses[4] = SlotUse::Queued;
    assert_eq!(pick_slot(uses, Some(4)), SlotPick::GiveWay(4));
    assert_eq!(
        pick_slot([SlotUse::Showing; CLOCK_SLOTS], None),
        SlotPick::Full,
        "every slot is showing"
    );
}

/// The frame that gives way is the window's oldest in the queue; another window's stays.
#[test]
fn a_give_way_takes_the_windows_oldest_frame_out_of_the_queue() {
    let (view_a, a) = window(0x50);
    let (view_b, b) = window(0x51);
    let clock = ClockState::new();
    let mut uses = [SlotUse::Showing; CLOCK_SLOTS];
    uses[2] = SlotUse::Queued;
    uses[3] = SlotUse::Queued;
    set_uses(&clock, &a, uses);
    {
        let mut inner = clock.lock();
        inner.queue.push_back(frame(&b, 1, 0));
        inner.queue.push_back(frame(&a, 2, 3));
        inner.queue.push_back(frame(&a, 3, 2));
    }
    let (pick, victim) = clock.lock().pick(&a);
    assert_eq!(pick, SlotPick::GiveWay(3));
    assert_eq!(victim.map(|victim| victim.seq), Some(2));
    assert_eq!(queued_seqs(&clock), [1, 3]);
    assert_eq!(
        uses_of(&clock, &a).map(|uses| uses[3]),
        Some(SlotUse::Free),
        "the slot is free for the claim"
    );
    unregister(view_a);
    unregister(view_b);
}

/// A window leaving the clock drops its queued frames and waits for the one being shown.
#[test]
fn leaving_the_clock_waits_for_the_frame_being_shown() {
    let (view_a, a) = window(0x52);
    let (view_b, b) = window(0x53);
    let clock = ClockState::new();
    let mut uses = [SlotUse::Free; CLOCK_SLOTS];
    uses[0] = SlotUse::Showing;
    uses[1] = SlotUse::Queued;
    set_uses(&clock, &a, uses);
    {
        let mut inner = clock.lock();
        inner.queue.push_back(frame(&a, 5, 1));
        inner.queue.push_back(frame(&b, 6, 0));
    }
    let (sender, receiver) = mpsc::channel();
    thread::scope(|scope| {
        scope.spawn(|| {
            leave(&clock, &a);
            let _ = sender.send(());
        });
        assert!(receiver.recv_timeout(PARKED).is_err(), "a frame is showing");
        assert_eq!(
            queued_seqs(&clock),
            [6],
            "the window's frame left the queue"
        );
        free_slot(&clock, &a, 0);
        assert_eq!(receiver.recv_timeout(WOKEN), Ok(()));
    });
    assert_eq!(uses_of(&clock, &a), None, "the ring is gone");
    assert_eq!(queued_seqs(&clock), [6], "the other window's frame stays");
    unregister(view_a);
    unregister(view_b);
}

#[test]
fn a_window_that_never_had_a_ring_leaves_at_once() {
    let (view, att) = window(0x54);
    let clock = ClockState::new();
    leave(&clock, &att);
    assert_eq!(uses_of(&clock, &att), None);
    unregister(view);
}

/// An idle wait drops every queued frame and returns once no frame is showing.
#[test]
fn an_idle_wait_drops_the_queue_and_waits_for_the_frame_being_shown() {
    let (view_a, a) = window(0x55);
    let (view_b, b) = window(0x56);
    let clock = ClockState::new();
    let mut uses = [SlotUse::Free; CLOCK_SLOTS];
    uses[0] = SlotUse::Queued;
    set_uses(&clock, &a, uses);
    uses[0] = SlotUse::Showing;
    uses[1] = SlotUse::Queued;
    set_uses(&clock, &b, uses);
    {
        let mut inner = clock.lock();
        inner.queue.push_back(frame(&a, 7, 0));
        inner.queue.push_back(frame(&b, 8, 1));
    }
    let (sender, receiver) = mpsc::channel();
    thread::scope(|scope| {
        scope.spawn(|| {
            drain(&clock);
            let _ = sender.send(());
        });
        assert!(receiver.recv_timeout(PARKED).is_err(), "a frame is showing");
        free_slot(&clock, &b, 0);
        assert_eq!(receiver.recv_timeout(WOKEN), Ok(()));
    });
    assert_eq!(queued_seqs(&clock), [] as [u64; 0]);
    for att in [&a, &b] {
        assert_eq!(uses_of(&clock, att), Some([SlotUse::Free; CLOCK_SLOTS]));
    }
    unregister(view_a);
    unregister(view_b);
}

/// A stop ends a wait for a frame being shown, which the stopped thread may never free.
#[test]
fn a_stop_ends_the_idle_wait() {
    let (view, att) = window(0x57);
    let clock = ClockState::new();
    let mut uses = [SlotUse::Free; CLOCK_SLOTS];
    uses[0] = SlotUse::Showing;
    set_uses(&clock, &att, uses);
    clock.lock().stop = true;
    drain(&clock);
    leave(&clock, &att);
    assert_eq!(uses_of(&clock, &att), None);
    unregister(view);
}

/// A frame taken a clock period after its tick gives way to a newer frame of its window.
#[test]
fn a_late_frame_with_a_newer_one_queued_is_dropped() {
    let (view_a, a) = window(0x58);
    let (view_b, b) = window(0x59);
    let clock = ClockState::new();
    let tick = Instant::now();
    let late = tick + Duration::from_millis(25);
    let taken = frame_at(&a, 9, 0, tick, PAL_CLOCK);
    clock.lock().queue.push_back(frame(&b, 10, 0));
    assert_eq!(
        drop_rule(&clock, &taken, late),
        None,
        "only another window's frame is queued"
    );
    clock.lock().queue.push_back(frame(&a, 11, 1));
    assert_eq!(drop_rule(&clock, &taken, late), Some("drop-late"));
    assert_eq!(
        drop_rule(&clock, &taken, tick + Duration::from_millis(19)),
        None,
        "less than a period late"
    );
    unregister(view_a);
    unregister(view_b);
}

/// A clock that outruns the display drops the frames that find no refresh free.
#[test]
fn a_frame_that_finds_no_refresh_is_dropped() {
    let (view, att) = window(0x5a);
    let clock = ClockState::new();
    let start = Instant::now();
    att.clock_tick(FAST_CLOCK, start);
    let rule = |ms: u64| {
        let tick = start + Duration::from_millis(ms);
        drop_rule(&clock, &frame_at(&att, ms, 0, tick, FAST_CLOCK), tick)
    };
    assert_eq!(rule(0), None);
    assert_eq!(rule(8), None, "the refresh before the first tick was free");
    assert_eq!(rule(12), Some("drop-rate"));
    assert_eq!(rule(17), None);
    let keeps_up = frame_at(&att, 1, 0, start, PAL_CLOCK);
    assert_eq!(
        drop_rule(&clock, &keeps_up, start),
        None,
        "a display that keeps up drops nothing"
    );
    unregister(view);
}
