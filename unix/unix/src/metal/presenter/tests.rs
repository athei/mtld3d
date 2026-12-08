//! The presenter's decisions and bookkeeping, without a device where possible.
//!
//! `Inner` is built by hand with null handles: a packet's `Drop` and a slot's
//! `Drop` both accept a null, so no Metal object is ever touched. The tests
//! that need a queue skip when the machine has no Metal device.

use std::{
    sync::{Arc, atomic::Ordering},
    thread,
    time::Duration,
};

use mtld3d_shared::{
    mtl::PresentDebugFlags,
    mtl_handle::{CAMetalLayerKind, MTLCommandQueueKind, MTLTextureKind},
};
use objc2_metal::MTLPixelFormat;

use super::*;

/// The minimum present duration of the paced presents these tests note.
const PACING: Duration = Duration::from_millis(16);

fn packet(seq: u64, slot: Option<usize>) -> PresentPacket {
    PresentPacket {
        seq,
        source: MetalHandle::<MTLTextureKind>::NULL,
        source_size: (640, 480),
        layer: MetalHandle::<CAMetalLayerKind>::NULL,
        slot,
        view: 0,
        mark: None,
        schedule: ClockSchedule::NONE,
        ready_at: Instant::now(),
    }
}

fn slot(reader: u64) -> Slot {
    Slot {
        texture: MetalHandle::<MTLTextureKind>::NULL,
        width: 640,
        height: 480,
        format: MTLPixelFormat::BGRA8Unorm,
        reader,
        shown: 0,
    }
}

fn empty_inner() -> Inner {
    Inner {
        pending: VecDeque::new(),
        committed_present_seq: 0,
        presented_seq: 0,
        flags: PresenterFlags::empty(),
        slots: [const { None }; SNAPSHOT_SLOTS],
        unreported_drawable_wait_ns: 0,
        gate: None,
    }
}

fn state_with(inner: Inner) -> Arc<PresentState> {
    Arc::new(PresentState {
        inner: Mutex::new(inner),
        submit_cv: Condvar::new(),
        presenter_cv: Condvar::new(),
        present_retired: AtomicU64::new(0),
        thread: Mutex::new(None),
        stalled: AtomicBool::new(false),
        present_occluded: false,
        frame_signal: Arc::new(FrameSignal::new()),
        clock: OnceLock::new(),
    })
}

/// The record owns the queue's only retain, so its thread runs on a live queue.
///
/// `create_command_queue` hands the retain to the record and keeps no copy,
/// and the presenter thread retains the queue again at start. Without the
/// record's retain this is a use after free that a loaded machine turns into
/// a crash at thread start.
#[test]
fn a_record_keeps_the_queue_alive_for_its_thread() {
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let queue = device
        .newCommandQueue()
        .expect("a queue on the default device");
    // SAFETY: the raw address carries this retain, which the record adopts
    // and releases when it drops at the end of this test.
    let handle =
        unsafe { MetalHandle::<MTLCommandQueueKind>::new(Retained::into_raw(queue) as u64) };
    let record = DeviceRecord::new(handle, None, PresentDebugFlags::empty());
    assert!(spawn(&record), "the presenter thread starts");
    stop_and_join(record.present());
}

/// `debug.presentOccluded` reaches the state the presenter reads, and nothing else sets it.
#[test]
fn present_occluded_comes_from_the_queue_flags_alone() {
    assert!(!PresentState::new(None, PresentDebugFlags::empty()).present_occluded);
    assert!(PresentState::new(None, PresentDebugFlags::PRESENT_OCCLUDED).present_occluded);
}

/// A handle round-trips to its record, and only the destroying caller ends it.
///
/// `borrow` hands out a reference without consuming the handle's own, so a
/// thunk that resolves a device leaves the record live for the next one;
/// `consume` takes that last reference back.
#[test]
fn a_record_handle_round_trips_and_only_consume_ends_it() {
    let record = DeviceRecord::new(
        MetalHandle::<MTLCommandQueueKind>::NULL,
        None,
        PresentDebugFlags::empty(),
    );
    let handle = Arc::clone(&record).into_handle();
    {
        // SAFETY: the handle came from `into_handle` above and has not been
        // consumed.
        let borrowed = unsafe { DeviceRecord::borrow(handle) }.expect("the record is live");
        assert!(Arc::ptr_eq(&borrowed, &record), "the same record");
    }
    // SAFETY: as above, and nothing names the handle after this.
    let consumed = unsafe { DeviceRecord::consume(handle) }.expect("the record is live");
    assert!(Arc::ptr_eq(&consumed, &record));
    drop(consumed);
    assert_eq!(
        Arc::strong_count(&record),
        1,
        "the handle's reference is gone"
    );
}

#[test]
fn a_present_bearing_submit_waits_for_the_packet_on_the_back_buffer() {
    let mut inner = empty_inner();
    inner.pending.push_back(packet(5, None));
    assert_eq!(decide(&inner, true), Decision::Wait(5));
}

#[test]
fn a_no_present_submit_snapshots_instead_of_waiting() {
    let mut inner = empty_inner();
    inner.pending.push_back(packet(5, None));
    assert_eq!(decide(&inner, false), Decision::Snapshot(5));
}

#[test]
fn a_retargeted_packet_still_paces_a_present_bearing_submit() {
    let mut inner = empty_inner();
    inner.pending.push_back(packet(5, Some(0)));
    assert_eq!(
        decide(&inner, true),
        Decision::Wait(5),
        "the queue stays one deep whatever the pending present reads"
    );
    assert_eq!(
        decide(&inner, false),
        Decision::Proceed,
        "a partial frame conflicts with nothing once the present reads a copy"
    );
    inner.flags.insert(PresenterFlags::HURRY);
    assert_eq!(
        decide(&inner, true),
        Decision::Proceed,
        "nor does a hurried one"
    );
    assert_eq!(
        decide(&empty_inner(), true),
        Decision::Proceed,
        "nothing pending"
    );
}

#[test]
fn a_submit_waits_for_the_newest_pending_present() {
    let mut inner = empty_inner();
    inner.pending.push_back(packet(5, Some(0)));
    inner.pending.push_back(packet(6, None));
    assert_eq!(decide(&inner, true), Decision::Wait(6));
    assert_eq!(decide(&inner, false), Decision::Snapshot(6));
}

#[test]
fn hurry_turns_a_wait_into_a_snapshot_and_stop_into_nothing() {
    let mut inner = empty_inner();
    inner.pending.push_back(packet(5, None));
    inner.flags.insert(PresenterFlags::HURRY);
    assert_eq!(decide(&inner, true), Decision::Snapshot(5));
    inner.flags.remove(PresenterFlags::HURRY);
    assert_eq!(decide(&inner, true), Decision::Wait(5), "the level cleared");
    inner.flags.insert(PresenterFlags::STOP);
    assert_eq!(
        decide(&inner, true),
        Decision::Proceed,
        "a stopping presenter drops every packet, so nothing reads the back buffer"
    );
}

#[test]
fn slots_prefer_free_then_the_oldest_reader() {
    let mut inner = empty_inner();
    assert_eq!(choose_slot(&inner), SlotChoice::Free(0), "never allocated");
    inner.slots[0] = Some(slot(5));
    assert_eq!(
        choose_slot(&inner),
        SlotChoice::Free(1),
        "slot 0 busy, slot 1 unallocated"
    );
    inner.slots[1] = Some(slot(6));
    assert_eq!(
        choose_slot(&inner),
        SlotChoice::Free(2),
        "slots 0 and 1 busy, slot 2 unallocated"
    );
    inner.slots[2] = Some(slot(7));
    assert_eq!(
        choose_slot(&inner),
        SlotChoice::Free(3),
        "slots 0 to 2 busy, slot 3 unallocated"
    );
    inner.slots[3] = Some(slot(8));
    assert_eq!(
        choose_slot(&inner),
        SlotChoice::Free(4),
        "slots 0 to 3 busy, slot 4 unallocated"
    );
    inner.slots[4] = Some(slot(9));
    assert_eq!(
        choose_slot(&inner),
        SlotChoice::Busy(0),
        "all busy: the oldest reader"
    );
    inner.committed_present_seq = 5;
    assert_eq!(
        choose_slot(&inner),
        SlotChoice::Free(0),
        "reader 5 committed frees slot 0"
    );
    inner.committed_present_seq = 8;
    assert_eq!(
        choose_slot(&inner),
        SlotChoice::Free(0),
        "the first free one wins"
    );
}

/// A slot the clocked present of sequence `shown` read last.
fn presented_slot(shown: u64) -> Slot {
    let mut slot = slot(0);
    slot.shown = shown;
    slot
}

#[test]
fn the_clock_copy_takes_the_free_slot_presented_longest_ago() {
    let mut inner = empty_inner();
    assert_eq!(
        clock::free_slot(&inner),
        Some(0),
        "none allocated: the first"
    );
    inner.slots[0] = Some(presented_slot(9));
    inner.slots[1] = Some(presented_slot(7));
    inner.slots[2] = Some(presented_slot(8));
    inner.slots[3] = Some(presented_slot(10));
    assert_eq!(
        clock::free_slot(&inner),
        Some(1),
        "the oldest present, not the first free slot"
    );
    inner.pending.push_back(packet(11, Some(1)));
    assert_eq!(
        clock::free_slot(&inner),
        Some(2),
        "a slot a waiting frame reads is not free"
    );
    inner.slots[3] = None;
    assert_eq!(
        clock::free_slot(&inner),
        Some(3),
        "a slot never presented counts as the oldest"
    );
    for (seq, slot) in [(12, 0), (13, 2), (14, 3)] {
        inner.pending.push_back(packet(seq, Some(slot)));
    }
    assert_eq!(
        clock::free_slot(&inner),
        None,
        "every slot read by a waiting frame"
    );
}

/// The period of a 119.98 Hz clock (a 285.5 MHz pixel clock over 2080 x 1144) and a 60 Hz refresh.
const CLOCK_120_NS: u64 = 8_334_570;
const REFRESH_60_NS: u64 = 16_666_667;

#[test]
fn only_a_display_slower_than_the_clock_has_surplus_frames() {
    assert_eq!(
        clock::slow_present_ns(CLOCK_120_NS, REFRESH_60_NS),
        Some(12_499_998)
    );
    assert_eq!(
        clock::slow_present_ns(CLOCK_120_NS, 8_333_333),
        None,
        "120 Hz"
    );
    assert_eq!(
        clock::slow_present_ns(REFRESH_60_NS, REFRESH_60_NS),
        None,
        "a 60 Hz clock on a 60 Hz display"
    );
    assert_eq!(
        clock::slow_present_ns(CLOCK_120_NS, 0),
        None,
        "unknown rate"
    );
}

/// Which of the frames due at these microseconds are presented on a 60 Hz display.
fn presented(due_us: impl Iterator<Item = u64>) -> Vec<bool> {
    let mut free = 0;
    due_us
        .map(|us| {
            let due = 1_000_000_000 + us * 1000;
            let shown = !clock::surplus(due, free, REFRESH_60_NS);
            if shown {
                free = clock::next_free(due, free, REFRESH_60_NS);
            }
            shown
        })
        .collect()
}

/// A burst after a stall is presented no faster than the display shows it.
///
/// After a stall every drawable is free, so no frame waits for another and
/// none would give way: the display's refreshes decide which are shown.
#[test]
fn a_burst_after_a_stall_presents_no_more_than_the_display_shows() {
    let shown = presented([0, 49_930, 56_920, 63_720, 71_170, 96_530].into_iter());
    assert_eq!(shown, [true, true, false, true, false, true]);
}

/// Frames that fit no whole number of times in a refresh still give every refresh one.
#[test]
fn frames_of_any_rate_above_the_display_give_every_refresh_one() {
    for period_us in [8_334, 8_960, 9_700, 11_000, 12_500] {
        let frames = 600_000_000 / period_us / 100;
        let count = presented((0..frames).map(|i| i * period_us))
            .iter()
            .filter(|shown| **shown)
            .count();
        let refreshes = usize::try_from(frames * period_us * 1000 / REFRESH_60_NS).expect("small");
        assert!(
            count.abs_diff(refreshes) <= 1,
            "{period_us} us: {count} frames for {refreshes} refreshes"
        );
    }
}

#[test]
fn surplus_is_nothing_without_a_last_frame_or_behind_a_later_one() {
    assert!(!clock::surplus(5, 0, REFRESH_60_NS), "the first frame");
    assert!(
        !clock::surplus(1_000, 10 * REFRESH_60_NS, REFRESH_60_NS),
        "a clock begun again must not drop every frame"
    );
    assert_eq!(
        clock::next_free(1_000, 10 * REFRESH_60_NS, REFRESH_60_NS),
        1_000 + REFRESH_60_NS
    );
}

#[test]
fn a_full_queue_drains_by_one_frame_a_second() {
    const MS: u64 = 1_000_000;
    let slow = clock::slow_present_ns(CLOCK_120_NS, REFRESH_60_NS).expect("a slower display");
    // Presents take a refresh, and frames commit 8 ms past their time.
    let full = || clock::Drain {
        now: 5_008 * MS,
        due: 5_000 * MS,
        last_present: 16_600_000,
        dropped_at: 0,
    };
    let drains = |drain: &clock::Drain| clock::drains(drain, CLOCK_120_NS, slow);
    assert!(drains(&full()));
    assert!(
        !drains(&clock::Drain {
            last_present: 3 * MS,
            ..full()
        }),
        "presents that finish promptly"
    );
    assert!(
        !drains(&clock::Drain {
            now: 5_002 * MS,
            ..full()
        }),
        "a frame about on time"
    );
    assert!(
        !drains(&clock::Drain {
            dropped_at: 4_500 * MS,
            ..full()
        }),
        "one was dropped half a second ago"
    );
    assert!(drains(&clock::Drain {
        dropped_at: 4_000 * MS,
        ..full()
    }));
}

/// A frame is late once it reaches the screen over a refresh and a half after its time.
#[test]
fn a_frame_a_refresh_and_a_half_past_its_time_was_shown_late() {
    const REFRESH_120_NS: u64 = 8_333_333;
    let due = 1_000_000_000;
    assert!(
        !clock::shown_late(due, due + 3_000_000, REFRESH_120_NS),
        "on its refresh"
    );
    assert!(
        !clock::shown_late(due, due + 12_000_000, REFRESH_120_NS),
        "a refresh after its time, as the clock's phase drifts against the panel's"
    );
    assert!(
        clock::shown_late(due, due + 15_900_000, REFRESH_120_NS),
        "behind a frame the display still had to show"
    );
    assert!(
        !clock::shown_late(due, due - 1_000_000, REFRESH_120_NS),
        "early"
    );
}

/// A run of late frames drops one, at most once an interval, and not after futile drops.
#[test]
fn a_late_queue_drains_after_a_run_of_late_frames() {
    const S: u64 = 1_000_000_000;
    let due = || clock::LateDrain {
        run: clock::LATE_RUN,
        futile: 0,
        now_ns: 10 * S,
        dropped_at_ns: 0,
        interval_ns: S,
    };
    assert!(clock::late_queue_drains(&due()));
    assert!(
        !clock::late_queue_drains(&clock::LateDrain {
            run: clock::LATE_RUN - 1,
            ..due()
        }),
        "too short a run"
    );
    assert!(
        !clock::late_queue_drains(&clock::LateDrain {
            dropped_at_ns: 10 * S - S / 2,
            ..due()
        }),
        "within the interval of the last drop"
    );
    assert!(clock::late_queue_drains(&clock::LateDrain {
        dropped_at_ns: 9 * S,
        ..due()
    }));
    assert!(
        !clock::late_queue_drains(&clock::LateDrain {
            futile: clock::MAX_FUTILE_DROPS,
            ..due()
        }),
        "drops in a row that left frames as late"
    );
}

/// A drop that left frames as late doubles the next wait, to a cap; one that helped resets it.
#[test]
fn a_drop_that_did_not_help_waits_longer_for_the_next() {
    const S: u64 = 1_000_000_000;
    assert_eq!(clock::next_interval(S, true), 2 * S);
    assert_eq!(
        clock::next_interval(16 * S, true),
        clock::MAX_LATE_DRAIN_INTERVAL_NS
    );
    assert_eq!(
        clock::next_interval(clock::MAX_LATE_DRAIN_INTERVAL_NS, true),
        clock::MAX_LATE_DRAIN_INTERVAL_NS
    );
    assert_eq!(clock::next_interval(8 * S, false), S);
}

/// Shown frames `from..from + n`, all late or all on time; the sequence after them.
fn note_run(late: &clock::LateQueue, from: u64, n: u32, is_late: bool) -> u64 {
    for seq in from..from + u64::from(n) {
        late.note_shown(seq, is_late);
    }
    from + u64::from(n)
}

/// The late queue counts its runs from presented handlers and judges a drop by the frame after it.
#[test]
fn the_late_queue_counts_a_run_and_judges_its_drops() {
    const S: u64 = 1_000_000_000;
    let late = clock::LateQueue::new();
    let next = note_run(&late, 1, clock::LATE_RUN - 1, true);
    assert!(!late.drains(next, 10 * S), "one frame short of a run");
    late.note_shown(next, false);
    let next = note_run(&late, next + 1, clock::LATE_RUN, true);
    assert!(late.drains(next, 10 * S), "a whole run of late frames");
    assert!(!late.drains(next + 1, 10 * S), "the drop restarted the run");
    // A frame committed before the drop says nothing of it.
    late.note_shown(next - 1, true);
    // The first frame after it, still late: the drop did not help.
    let after = note_run(&late, next + 1, clock::LATE_RUN + 1, true);
    assert!(
        !late.drains(after, 11 * S),
        "a second after a drop that did not help"
    );
    assert!(late.drains(after, 12 * S), "two seconds after it");
    // The first frame after this one on time: the wait is a second again.
    late.note_shown(after + 1, false);
    let next = note_run(&late, after + 2, clock::LATE_RUN, true);
    assert!(late.drains(next, 13 * S));
}

/// Drops that leave frames as late stop until a run of frames is on time again.
#[test]
fn futile_drops_stop_until_frames_are_on_time() {
    let late = clock::LateQueue::new();
    let mut seq = 1;
    let mut now = 10_000_000_000;
    for _ in 0..clock::MAX_FUTILE_DROPS {
        seq = note_run(&late, seq, clock::LATE_RUN, true);
        assert!(late.drains(seq, now));
        // The frame after the drop, and a run behind it: all still late.
        seq = note_run(&late, seq + 1, clock::LATE_RUN, true);
        now += clock::MAX_LATE_DRAIN_INTERVAL_NS;
    }
    assert!(
        !late.drains(seq, now),
        "a latency no drop shortens costs only a few frames"
    );
    // A short spell on time is not enough; a whole run is.
    seq = note_run(&late, seq, clock::LATE_RUN - 1, false);
    seq = note_run(&late, seq, clock::LATE_RUN, true);
    assert!(!late.drains(seq, now));
    seq = note_run(&late, seq, clock::LATE_RUN, false);
    seq = note_run(&late, seq, clock::LATE_RUN, true);
    assert!(late.drains(seq, now), "frames were on time again");
}

/// A packet carries its schedule, and a state makes no clock queue before a clocked frame.
#[test]
fn a_schedule_rides_the_packet_and_marks_it_clocked() {
    let mut clocked = packet(1, None);
    assert!(!clocked.schedule.clocked());
    clocked.set_schedule(ClockSchedule {
        at_ns: 42,
        period_ns: CLOCK_120_NS,
    });
    assert!(clocked.schedule.clocked());
    assert_eq!(clocked.schedule.period_ns, CLOCK_120_NS);
    let state = state_with(empty_inner());
    assert!(
        state.clock().is_none(),
        "no clock queue before the first clocked frame"
    );
}

#[test]
fn a_slot_at_another_geometry_is_replaced() {
    let slot = slot(0);
    assert!(slot.matches(640, 480, MTLPixelFormat::BGRA8Unorm));
    assert!(!slot.matches(641, 480, MTLPixelFormat::BGRA8Unorm));
    assert!(!slot.matches(640, 481, MTLPixelFormat::BGRA8Unorm));
    assert!(!slot.matches(640, 480, MTLPixelFormat::RGBA16Float));
}

#[test]
fn a_dropped_packet_frees_its_slot_and_leaves_retirement_alone() {
    let state = state_with(empty_inner());
    let mut inner = state.lock();
    inner.slots[1] = Some(slot(7));
    inner.slots[2] = Some(slot(8));
    inner.slots[3] = Some(slot(9));
    inner.slots[4] = Some(slot(10));
    assert_eq!(choose_slot(&inner), SlotChoice::Free(0));
    inner.slots[0] = Some(slot(6));
    assert_eq!(choose_slot(&inner), SlotChoice::Busy(0));
    drop_packet(&mut inner, packet(7, Some(1)));
    assert_eq!(inner.committed_present_seq, 7, "consumed like a commit");
    assert_eq!(inner.presented_seq, 0, "nothing was committed to the GPU");
    assert_eq!(
        state.present_retired.load(Ordering::Acquire),
        0,
        "no present buffer carries a dropped sequence"
    );
    assert_eq!(
        choose_slot(&inner),
        SlotChoice::Free(0),
        "readers 6 and 7 are at or below the committed sequence"
    );
}

#[test]
fn a_drop_behind_a_committed_present_keeps_its_retirement_pending() {
    let mut inner = empty_inner();
    // Present 5 committed and is still on the GPU; the counter is behind it.
    inner.committed_present_seq = 5;
    inner.presented_seq = 5;
    inner.pending.push_back(packet(6, None));
    let state = state_with(inner);
    state.present_retired.store(4, Ordering::Release);
    drop_front(&state, 6);
    let inner = state.lock();
    assert_eq!(inner.committed_present_seq, 6, "the drop is consumed");
    assert_eq!(
        inner.presented_seq, 5,
        "an idle wait retires the last committed present"
    );
    assert_eq!(
        state.present_retired.load(Ordering::Acquire),
        4,
        "only present 5's completion handler moves the counter"
    );
}

#[test]
fn stop_wakes_a_submit_parked_in_its_wait() {
    let mut inner = empty_inner();
    inner.pending.push_back(packet(5, None));
    let state = state_with(inner);
    let waiter = Arc::clone(&state);
    let worker = thread::spawn(move || {
        let mut inner = waiter.lock();
        let seq = match decide(&inner, true) {
            Decision::Wait(seq) => seq,
            other => panic!("expected a wait, got {other:?}"),
        };
        inner = waiter
            .submit_cv
            .wait_while(inner, |inner| {
                inner.committed_present_seq < seq
                    && !inner
                        .flags
                        .intersects(PresenterFlags::HURRY | PresenterFlags::STOP)
            })
            .unwrap_or_else(PoisonError::into_inner);
        inner.flags
    });
    thread::sleep(Duration::from_millis(20));
    state.lock().flags.insert(PresenterFlags::STOP);
    state.submit_cv.notify_all();
    let flags = worker.join().expect("the waiter returned");
    assert!(flags.contains(PresenterFlags::STOP));
}

#[test]
fn hurry_wakes_a_submit_parked_in_its_wait() {
    let mut inner = empty_inner();
    inner.pending.push_back(packet(5, None));
    let state = state_with(inner);
    let waiter = Arc::clone(&state);
    let worker = thread::spawn(move || {
        let inner = waiter.lock();
        let inner = waiter
            .submit_cv
            .wait_while(inner, |inner| {
                inner.committed_present_seq < 5
                    && !inner
                        .flags
                        .intersects(PresenterFlags::HURRY | PresenterFlags::STOP)
            })
            .unwrap_or_else(PoisonError::into_inner);
        decide(&inner, true)
    });
    thread::sleep(Duration::from_millis(20));
    state.lock().flags.insert(PresenterFlags::HURRY);
    state.submit_cv.notify_all();
    assert_eq!(
        worker.join().expect("the waiter returned"),
        Decision::Snapshot(5),
        "a hurried waiter re-decides into a snapshot"
    );
}

#[test]
fn an_idle_wait_returns_once_the_presenter_pops_the_last_packet() {
    let mut inner = empty_inner();
    inner.pending.push_back(packet(3, None));
    let state = state_with(inner);
    let waiter = Arc::clone(&state);
    let worker = thread::spawn(move || {
        let inner = waiter.lock();
        let inner = waiter
            .submit_cv
            .wait_while(inner, |inner| {
                !inner.pending.is_empty() && !inner.flags.contains(PresenterFlags::STOP)
            })
            .unwrap_or_else(PoisonError::into_inner);
        (inner.committed_present_seq, inner.presented_seq)
    });
    thread::sleep(Duration::from_millis(20));
    drop_front(&state, 3);
    assert_eq!(
        worker.join().expect("the waiter returned"),
        (3, 0),
        "the dropped packet is consumed and leaves nothing to retire"
    );
}

#[test]
fn two_devices_keep_their_own_wait_policy() {
    let state_a = state_with(empty_inner());
    let state_b = state_with(empty_inner());
    set_wait_policy(&state_a, PresentWaitPolicy::SnapshotPending);
    assert!(state_a.lock().flags.contains(PresenterFlags::HURRY));
    assert!(
        state_b.lock().flags.is_empty(),
        "the other device is untouched"
    );
    set_wait_policy(&state_a, PresentWaitPolicy::WaitForCommit);
    assert!(state_a.lock().flags.is_empty());
}

/// Each push reports the drawable waits committed since the previous one, once.
///
/// Two presents can commit between two pushes, and two pushes can come
/// without a commit between them: the first case reports both waits, the
/// second reports nothing again. A push to a stopped presenter still takes
/// what it was owed.
#[test]
fn a_push_takes_the_drawable_waits_committed_since_the_last_one() {
    let state = state_with(empty_inner());
    state.lock().note_drawable_wait(3_000);
    state.lock().note_drawable_wait(4_000);
    assert_eq!(push(&state, packet(1, None)), 7_000, "both waits");
    assert_eq!(push(&state, packet(2, None)), 0, "none twice");

    state.lock().note_drawable_wait(5_000);
    state.lock().flags.insert(PresenterFlags::STOP);
    assert_eq!(push(&state, packet(3, None)), 5_000);
    assert_eq!(push(&state, packet(4, None)), 0);
}

/// A packet the presenter drops unpresented resolves its paced mark, so the frame can finish.
#[test]
fn a_dropped_paced_packet_finishes_its_frame() {
    use super::super::submission::RetirementCounter;

    let floor = AtomicU64::new(0);
    let state = state_with(empty_inner());
    // SAFETY: `floor` outlives every use of the signal in this test.
    state
        .frame_signal()
        .attach(unsafe { RetirementCounter::from_address(core::ptr::from_ref(&floor) as u64) });
    let mut paced = packet(4, None);
    paced.set_mark(state.frame_signal().note_submission(4, Some(PACING)));
    state.lock().pending.push_back(paced);
    assert_eq!(
        floor.load(Ordering::Acquire),
        3,
        "the paced present holds the floor"
    );
    drop_front(&state, 4);
    assert_eq!(floor.load(Ordering::Acquire), 4, "the drop resolved it");
}

/// Stopping the presenter, the queue's teardown, ends a frame-latency wait behind it.
#[test]
fn stop_ends_a_frame_latency_wait() {
    use std::sync::mpsc;

    use super::super::{frame_signal::FrameWait, submission::RetirementCounter};

    let floor = AtomicU64::new(0);
    let draw = Arc::new(AtomicU64::new(0));
    let state = state_with(empty_inner());
    // SAFETY: `floor` outlives every use of the signal in this test.
    state
        .frame_signal()
        .attach(unsafe { RetirementCounter::from_address(core::ptr::from_ref(&floor) as u64) });
    let (sender, receiver) = mpsc::channel();
    let waiter = {
        let signal = Arc::clone(state.frame_signal());
        let draw = Arc::clone(&draw);
        thread::spawn(move || {
            // SAFETY: the waiter owns a reference to the atomic it reads.
            let draw = unsafe { RetirementCounter::from_address(Arc::as_ptr(&draw) as u64) };
            let _ =
                sender.send(signal.wait(draw, 2, super::super::frame_signal::PACED_PRESENT_CAP));
        })
    };
    assert!(receiver.recv_timeout(Duration::from_millis(50)).is_err());
    stop_and_join(&state);
    assert_eq!(
        receiver.recv_timeout(Duration::from_secs(5)),
        Ok(FrameWait::Ended)
    );
    waiter.join().unwrap();
}

/// A present dropped unshown releases a paced present whose mark is no longer on a packet.
///
/// The mark of a committed paced present lives in its drawable's presented
/// handler; a covered window or a missing drawable means that handler may
/// not run for as long as the window stays so, and the drop of the next
/// packet has to release it.
#[test]
fn an_unshown_drop_releases_a_committed_paced_present() {
    use super::super::submission::RetirementCounter;

    let floor = AtomicU64::new(0);
    let state = state_with(empty_inner());
    // SAFETY: `floor` outlives every use of the signal in this test.
    state
        .frame_signal()
        .attach(unsafe { RetirementCounter::from_address(core::ptr::from_ref(&floor) as u64) });
    // Committed and handed to its drawable's handler: held outside any packet.
    let committed = state.frame_signal().note_submission(3, Some(PACING));
    let mut next = packet(4, None);
    next.set_mark(state.frame_signal().note_submission(4, Some(PACING)));
    state.lock().pending.push_back(next);
    assert_eq!(
        floor.load(Ordering::Acquire),
        2,
        "both paced presents hold the floor"
    );
    drop_unshown(&state, 4);
    assert_eq!(floor.load(Ordering::Acquire), 4, "the drop released both");
    drop(committed);
}

/// A present into an occluded window is paced by its duration, as one into a shown window is.
///
/// The display enforces the duration only for a window it shows; the
/// presenter holds the rest to it, so the frame-latency bound needs the mark
/// either way. Only a present with no duration at all goes unpaced.
#[test]
fn an_occluded_window_keeps_its_pace() {
    let view = super::attachment::test_address_block();
    let att = super::attachment::register(
        view,
        view + 8,
        &super::attachment::AttachLatches {
            hwnd: 0x40,
            flags: super::attachment::AttachFlags::empty(),
            color_space: mtld3d_shared::mtl::ColorSpacePolicy::Passthrough,
            pacing_bits: 0,
            backing_scale: 1,
            backing_scale_sink: 0,
            cursor_kick_sink: 0,
            client_surface_request_sink: 0,
            screen_sizes_sink: 0,
            client_surface: 0,
        },
    );
    let cap = 1.0 / 30.0;
    att.set_min_present_duration(cap);
    att.set_window_occluded(false);
    assert_eq!(pacing(Some(&att)), Some(Duration::from_secs_f64(cap)));
    att.set_window_occluded(true);
    assert_eq!(
        pacing(Some(&att)),
        Some(Duration::from_secs_f64(cap)),
        "an occluded window is paced too"
    );
    att.set_min_present_duration(0.0);
    assert_eq!(pacing(Some(&att)), None, "no duration, no pace");
    assert_eq!(pacing(None), None, "no attachment, no pace");
    super::attachment::unregister(view);
}

/// The presenter keeps the pace of an occluded window and of a visible one that displays nothing.
///
/// A visible window whose paced presents the display shows is paced by the
/// display alone; one whose last paced presents all came back undisplayed is
/// held on the presenter's clock as an occluded one is, until one is shown.
#[test]
fn the_presenter_paces_a_window_that_displays_nothing() {
    let view = super::attachment::test_address_block();
    let att = super::attachment::register(
        view,
        view + 8,
        &super::attachment::AttachLatches {
            hwnd: 0x41,
            flags: super::attachment::AttachFlags::empty(),
            color_space: mtld3d_shared::mtl::ColorSpacePolicy::Passthrough,
            pacing_bits: 0,
            backing_scale: 1,
            backing_scale_sink: 0,
            cursor_kick_sink: 0,
            client_surface_request_sink: 0,
            screen_sizes_sink: 0,
            client_surface: 0,
        },
    );
    let cap = Duration::from_secs_f64(1.0 / 30.0);
    att.set_min_present_duration(cap.as_secs_f64());
    assert_eq!(
        own_clock_pace(&att),
        None,
        "a shown window is paced by the display"
    );
    att.set_window_occluded(true);
    assert_eq!(own_clock_pace(&att), Some(cap), "an occluded window");
    att.set_window_occluded(false);
    for _ in 0..super::attachment::UNDISPLAYED_PACED_LIMIT {
        att.note_paced_present(false);
    }
    assert_eq!(
        own_clock_pace(&att),
        Some(cap),
        "a visible window that displayed none of its last paced presents"
    );
    att.note_paced_present(true);
    assert_eq!(own_clock_pace(&att), None, "until one is displayed");
    super::attachment::unregister(view);
}

/// A hold lasts until its deadline, and a stop ends it early.
#[test]
fn a_hold_ends_at_its_deadline_or_at_a_stop() {
    let state = state_with(empty_inner());
    let start = Instant::now();
    assert!(hold_until(&state, start + PACING), "the deadline passes");
    assert!(start.elapsed() >= PACING, "the hold lasted its duration");

    let holder = {
        let state = Arc::clone(&state);
        thread::spawn(move || hold_until(&state, Instant::now() + Duration::from_secs(30)))
    };
    thread::sleep(Duration::from_millis(50));
    state.lock().flags.insert(PresenterFlags::STOP);
    state.presenter_cv.notify_all();
    assert!(!holder.join().unwrap(), "the stop ended the hold");
}

/// An idle wait releases a held present at once rather than sitting out its pace.
#[test]
fn an_idle_wait_releases_a_held_present() {
    let state = state_with(empty_inner());
    let holder = {
        let state = Arc::clone(&state);
        thread::spawn(move || hold_until(&state, Instant::now() + Duration::from_secs(30)))
    };
    thread::sleep(Duration::from_millis(50));
    state.lock().flags.insert(PresenterFlags::DRAIN);
    state.presenter_cv.notify_all();
    assert!(holder.join().unwrap(), "the drain released the present");
}

/// An occluded drop releases the presents at or below it and keeps the ones behind it owed.
///
/// The present committed while the window was shown is released, since the
/// display may not show it now. The packet behind the dropped one still has
/// to be held to the window's pace when the presenter reaches it, so its
/// mark keeps the frame-latency floor below it.
#[test]
fn an_occluded_drop_keeps_the_presents_behind_it_owed() {
    use super::super::submission::RetirementCounter;

    let floor = AtomicU64::new(0);
    let state = state_with(empty_inner());
    // SAFETY: `floor` outlives every use of the signal in this test.
    state
        .frame_signal()
        .attach(unsafe { RetirementCounter::from_address(core::ptr::from_ref(&floor) as u64) });
    // Committed and handed to its drawable's handler: held outside any packet.
    let committed = state.frame_signal().note_submission(3, Some(PACING));
    for seq in [4, 5] {
        let mut next = packet(seq, None);
        next.set_mark(state.frame_signal().note_submission(seq, Some(PACING)));
        state.lock().pending.push_back(next);
    }
    assert_eq!(floor.load(Ordering::Acquire), 2);
    drop_occluded(&state, 4);
    assert_eq!(
        floor.load(Ordering::Acquire),
        4,
        "the committed present and the dropped one are released, the next one is not"
    );
    drop_front(&state, 5);
    assert_eq!(floor.load(Ordering::Acquire), 5);
    drop(committed);
}
