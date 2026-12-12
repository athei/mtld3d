//! The present clock's ring and queue.
//!
//! Frames carry a null layer, which their `Drop` accepts. The claim tests
//! make their slot textures on the default device and skip without one; the
//! others touch no Metal object. What is pinned is which slot a claim takes
//! and which frame gives way when none is free, and that none does while one
//! is; that leaving the clock and an idle wait drop the queued frames and
//! wait for the one being shown, which another thread frees, that only an
//! idle wait waits for a committed copy to complete, and that leaving waits
//! out the last show time; that two devices on one window keep rings of
//! their own and a stop takes its device's away; and the rate rule.
//! `pipeline` runs the ring and the queue against a model of the display;
//! `resize` resizes a clocked window while a thread waits in `nextDrawable`.

use std::{sync::mpsc, thread, time::Duration};

use mtld3d_shared::mtl::ColorSpacePolicy;
use objc2_metal::MTLCreateSystemDefaultDevice;

use super::*;
use crate::metal::macdrv::attachment::{
    AttachFlags, AttachLatches, clock_ring::CLOCK_SLOTS, register, test_address_block, unregister,
};

#[cfg(not(feature = "presentation-pacer"))]
mod pipeline;
// The pacer's own show thread, in the same harness.
#[cfg(feature = "presentation-pacer")]
#[path = "presentation_pacer/tests.rs"]
mod pacer;
#[cfg(feature = "presentation-pacer")]
#[path = "presentation_pacer/tests/pipeline.rs"]
mod pipeline;
mod resize;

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
/// The size and format of the slot textures the claim tests make.
const SIZE: (u32, u32) = (64, 32);
const FORMAT: MTLPixelFormat = MTLPixelFormat::BGRA8Unorm;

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
        #[cfg(feature = "presentation-pacer")]
        tick_ns: presentation_pacer::host_ns(tick),
        clock,
        source: (640, 480),
    }
}

fn frame(att: &Arc<Attachment>, seq: u64, slot: usize) -> ClockFrame {
    frame_at(att, seq, slot, Instant::now(), PAL_CLOCK)
}

/// Queue `att`'s frame `seq` in `slot`, as a claim and a push leave it.
fn queue(clock: &ClockState, att: &Arc<Attachment>, seq: u64, slot: usize) {
    queue_frame_of(clock, frame(att, seq, slot));
}

/// Queue `frame`, as a claim and a push leave it.
fn queue_frame_of(clock: &ClockState, frame: ClockFrame) {
    let mut inner = clock.lock();
    let key = inner.key();
    frame
        .att
        .clock_rings()
        .ring(key)
        .set_use(frame.slot, SlotUse::Queued);
    inner.note_window(&frame.att);
    clock.has_rings.store(true, Ordering::Relaxed);
    inner.queue.push_back(frame);
}

/// Give `clock`'s ring on `att` a show time, as the show thread's last present does.
fn shown_until(clock: &ClockState, att: &Arc<Attachment>, until: Instant) {
    let mut inner = clock.lock();
    let key = inner.key();
    att.clock_rings().ring(key).set_shown_until(until);
    clock.has_rings.store(true, Ordering::Relaxed);
    inner.note_window(att);
}

/// Whether `clock` has a ring on `att`.
fn has_ring(clock: &ClockState, att: &Arc<Attachment>) -> bool {
    let key = clock.lock().key();
    att.clock_rings().get(key).is_some()
}

/// Mark `att`'s slot `slot` showing, as the show thread's take does.
fn showing(clock: &ClockState, att: &Arc<Attachment>, slot: usize) {
    let mut inner = clock.lock();
    let key = inner.key();
    att.clock_rings().ring(key).set_use(slot, SlotUse::Showing);
    inner.note_window(att);
    clock.has_rings.store(true, Ordering::Relaxed);
    inner.showing += 1;
}

/// What each slot of `clock`'s ring on `att` is doing, read by setting each back to what it was.
fn uses_of(clock: &ClockState, att: &Arc<Attachment>) -> [SlotUse; CLOCK_SLOTS] {
    let key = clock.lock().key();
    let mut rings = att.clock_rings();
    let ring = rings.ring(key);
    let uses = core::array::from_fn(|slot| {
        let slot_use = ring.set_use(slot, SlotUse::Free);
        ring.set_use(slot, slot_use);
        slot_use
    });
    drop(rings);
    uses
}

fn queued_seqs(clock: &ClockState) -> Vec<u64> {
    clock.lock().queue.iter().map(|frame| frame.seq).collect()
}

/// Whether `clock` has a ring on `att` with a texture in it.
fn has_textures(clock: &ClockState, att: &Arc<Attachment>) -> bool {
    let key = clock.lock().key();
    let rings = att.clock_rings();
    rings
        .get(key)
        .is_some_and(|ring| (0..CLOCK_SLOTS).any(|slot| ring.texture(slot).is_some()))
}

#[test]
fn a_claim_takes_the_lowest_free_slot_and_keeps_a_fitting_texture() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let (view, att) = window(0x50);
    let clock = ClockState::new();
    showing(&clock, &att, 0);
    let (slot, first) = claim(&clock, &att, SIZE, FORMAT, &device).expect("a free slot");
    assert_eq!(slot, 1);
    assert_eq!((first.width(), first.height()), (64, 32));
    assert_eq!(uses_of(&clock, &att)[1], SlotUse::Queued);
    clock.lock().free(&att, 1);
    let (slot, again) = claim(&clock, &att, SIZE, FORMAT, &device).expect("a free slot");
    assert_eq!(slot, 1);
    assert!(
        core::ptr::eq(Retained::as_ptr(&first), Retained::as_ptr(&again)),
        "a texture of the same size and format is kept"
    );
    let (_, resized) = claim(&clock, &att, (32, 32), FORMAT, &device).expect("a free slot");
    assert_eq!(resized.width(), 32, "another size makes a new texture");
    unregister(view);
}

/// The frame that gives way is the window's oldest in the queue; another window's stays.
#[test]
fn with_no_slot_free_the_windows_oldest_queued_frame_gives_way() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let (view_a, a) = window(0x51);
    let (view_b, b) = window(0x52);
    let clock = ClockState::new();
    queue(&clock, &b, 1, 0);
    showing(&clock, &a, 0);
    queue(&clock, &a, 2, 2);
    queue(&clock, &a, 3, 1);
    let (slot, _) = claim(&clock, &a, SIZE, FORMAT, &device).expect("a slot given way");
    assert_eq!(slot, 2, "the slot of the window's oldest frame");
    assert_eq!(queued_seqs(&clock), [1, 3]);
    assert_eq!(
        uses_of(&clock, &a),
        [SlotUse::Showing, SlotUse::Queued, SlotUse::Queued]
    );
    unregister(view_a);
    unregister(view_b);
}

#[test]
fn with_every_slot_showing_the_claim_fails() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let (view, att) = window(0x53);
    let clock = ClockState::new();
    for slot in 0..CLOCK_SLOTS {
        showing(&clock, &att, slot);
    }
    assert_eq!(
        claim(&clock, &att, SIZE, FORMAT, &device).err(),
        Some("drop-full")
    );
    unregister(view);
}

/// A slot whose texture cannot be made is not left claimed, and the failure is no full ring.
#[test]
fn a_claim_without_a_texture_frees_its_slot() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let (view, att) = window(0x54);
    let clock = ClockState::new();
    assert_eq!(
        claim(&clock, &att, SIZE, MTLPixelFormat::Invalid, &device).err(),
        Some("drop-texture")
    );
    assert_eq!(uses_of(&clock, &att), [SlotUse::Free; CLOCK_SLOTS]);
    unregister(view);
}

/// A window leaving the clock drops its queued frames and waits for the one being shown.
#[test]
fn leaving_the_clock_waits_for_the_frame_being_shown() {
    let (view_a, a) = window(0x55);
    let (view_b, b) = window(0x56);
    let clock = ClockState::new();
    showing(&clock, &a, 0);
    queue(&clock, &a, 5, 1);
    queue(&clock, &b, 6, 0);
    showing(&clock, &b, 1);
    let (sender, receiver) = mpsc::channel();
    thread::scope(|scope| {
        scope.spawn(|| {
            settle(&clock, Some(&a));
            let _ = sender.send(());
        });
        assert!(receiver.recv_timeout(PARKED).is_err(), "a frame is showing");
        assert_eq!(
            queued_seqs(&clock),
            [6],
            "the window's frame left the queue"
        );
        free_slot(&clock, &a, 0);
        assert_eq!(
            receiver.recv_timeout(WOKEN),
            Ok(()),
            "another window's frame being shown is not waited for"
        );
    });
    assert_eq!(uses_of(&clock, &a), [SlotUse::Free; CLOCK_SLOTS]);
    assert_eq!(queued_seqs(&clock), [6], "the other window's frame stays");
    unregister(view_a);
    unregister(view_b);
}

/// A direct present after leaving is never shown before the last clocked frame's show time.
#[test]
fn leaving_the_clock_waits_out_the_last_show_time() {
    let (view, att) = window(0x57);
    let clock = ClockState::new();
    let until = Instant::now() + PARKED;
    shown_until(&clock, &att, until);
    settle(&clock, Some(&att));
    assert!(Instant::now() >= until);
    assert!(!has_ring(&clock, &att), "the ring left with the clock");
    unregister(view);
}

/// Check that a present of `att` off the clock returns while `clock`'s lock is held elsewhere.
fn leaves_without_the_lock(clock: &ClockState, att: &Arc<Attachment>) {
    let (sender, receiver) = mpsc::channel();
    thread::scope(|scope| {
        let inner = clock.lock();
        scope.spawn(|| {
            settle(clock, Some(att));
            let _ = sender.send(());
        });
        let left = receiver.recv_timeout(WOKEN);
        drop(inner);
        assert_eq!(left, Ok(()), "a device with no ring skips its clock lock");
    });
}

/// A device with no ring on any window leaves without its lock, again once its last ring is gone.
#[test]
fn a_device_without_rings_leaves_without_taking_its_lock() {
    let (view, att) = window(0x58);
    let clock = ClockState::new();
    leaves_without_the_lock(&clock, &att);
    assert!(!has_ring(&clock, &att));
    queue(&clock, &att, 5, 0);
    settle(&clock, Some(&att));
    assert!(!has_ring(&clock, &att));
    leaves_without_the_lock(&clock, &att);
    unregister(view);
}

/// An idle wait drops every queued frame and returns once no frame is showing.
#[test]
fn an_idle_wait_drops_the_queue_and_waits_for_the_frame_being_shown() {
    let (view_a, a) = window(0x59);
    let (view_b, b) = window(0x5a);
    let clock = ClockState::new();
    queue(&clock, &a, 7, 0);
    showing(&clock, &b, 0);
    queue(&clock, &b, 8, 1);
    let (sender, receiver) = mpsc::channel();
    thread::scope(|scope| {
        scope.spawn(|| {
            settle(&clock, None);
            let _ = sender.send(());
        });
        assert!(receiver.recv_timeout(PARKED).is_err(), "a frame is showing");
        free_slot(&clock, &b, 0);
        assert_eq!(receiver.recv_timeout(WOKEN), Ok(()));
    });
    assert_eq!(queued_seqs(&clock), [] as [u64; 0]);
    for att in [&a, &b] {
        assert_eq!(uses_of(&clock, att), [SlotUse::Free; CLOCK_SLOTS]);
    }
    assert_eq!(clock.lock().showing, 0);
    unregister(view_a);
    unregister(view_b);
}

/// Take `att`'s frame `seq` in `slot` and commit its copy, as the show thread does.
fn commit_copy_of(clock: &ClockState, att: &Arc<Attachment>, seq: u64, slot: usize) {
    queue_frame_of(clock, frame(att, seq, slot));
    let taken = clock.lock().take_front().expect("a queued frame");
    commit_copy(clock, &taken, || {
        assert_eq!(
            uses_of(clock, att)[slot],
            SlotUse::Showing,
            "freed after the commit"
        );
        assert!(clock.lock().copies > 0, "counted before the commit");
    });
}

/// A committed copy frees its slot at once; an idle wait still waits for it to complete.
#[test]
fn an_idle_wait_waits_for_a_committed_copy_and_leaving_does_not() {
    let (view, att) = window(0x5d);
    let clock = ClockState::new();
    commit_copy_of(&clock, &att, 9, 0);
    assert_eq!(
        uses_of(&clock, &att)[0],
        SlotUse::Free,
        "the commit freed the slot"
    );
    assert_eq!(clock.lock().showing, 0);
    settle(&clock, Some(&att));
    let (sender, receiver) = mpsc::channel();
    thread::scope(|scope| {
        scope.spawn(|| {
            settle(&clock, None);
            let _ = sender.send(());
        });
        assert!(receiver.recv_timeout(PARKED).is_err(), "a copy is running");
        clock.copy_completed();
        assert_eq!(receiver.recv_timeout(WOKEN), Ok(()));
    });
    unregister(view);
}

/// Two devices presenting into one window never write each other's slots.
///
/// Device A claims slot 0, its pass may still run, and the frame is dropped
/// before any copy; device B's claim then gets slot 0 of its own ring, with
/// a texture of its own, and A's texture stays A's. Each device fills its
/// own ring without overtaking the other's frames.
#[test]
fn two_devices_on_one_window_write_rings_of_their_own() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let (view, att) = window(0x5f);
    let device_a = ClockState::new();
    let device_b = ClockState::new();
    let (slot, written_by_a) = claim(&device_a, &att, SIZE, FORMAT, &device).expect("a slot");
    assert_eq!(slot, 0);
    finish(&device_a, frame(&att, 20, slot), "drop-nodrawable");
    let (slot, written_by_b) = claim(&device_b, &att, SIZE, FORMAT, &device).expect("a slot");
    assert_eq!(slot, 0);
    assert!(
        Retained::as_ptr(&written_by_a) != Retained::as_ptr(&written_by_b),
        "B writes a texture of its own"
    );
    for (slot, seq) in (0..CLOCK_SLOTS).zip(30..) {
        queue_frame_of(&device_a, frame(&att, seq, slot));
    }
    let (slot, overtaken) = device_b
        .lock()
        .claim_slot(&att)
        .expect("B's slot 1 is free");
    assert_eq!(slot, 1);
    assert!(overtaken.is_none());
    assert_eq!(queued_seqs(&device_a), [30, 31, 32], "A's frames stay");
    unregister(view);
}

/// A device that stops takes its ring and its textures off the window; the other keeps its own.
#[test]
fn a_device_that_stops_frees_its_ring_and_leaves_the_other_presenting() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let (view, att) = window(0x62);
    let device_a = ClockState::new();
    let device_b = ClockState::new();
    claim(&device_a, &att, SIZE, FORMAT, &device).expect("a slot");
    let (slot, _) = claim(&device_b, &att, SIZE, FORMAT, &device).expect("a slot");
    queue_frame_of(&device_b, frame(&att, 40, slot));
    stop_and_join(&device_a);
    assert!(!has_ring(&device_a, &att), "A's ring left with A");
    assert!(has_textures(&device_b, &att), "B's ring stays");
    assert_eq!(queued_seqs(&device_b), [40]);
    let (slot, _) = claim(&device_b, &att, SIZE, FORMAT, &device).expect("B keeps presenting");
    assert_eq!(slot, 1);
    unregister(view);
}

/// A stop ends a wait for a frame being shown, which the stopped thread may never free.
#[test]
fn a_stop_ends_the_wait_for_the_frame_being_shown() {
    let (view, att) = window(0x5b);
    let clock = ClockState::new();
    showing(&clock, &att, 0);
    clock.lock().stop = true;
    settle(&clock, None);
    settle(&clock, Some(&att));
    unregister(view);
}

/// A device's teardown drops its queued frames and takes its ring off the window.
#[test]
fn a_stop_drops_the_queued_frames_and_the_ring() {
    let (view, att) = window(0x60);
    let clock = ClockState::new();
    queue(&clock, &att, 12, 0);
    queue(&clock, &att, 13, 2);
    stop_and_join(&clock);
    assert_eq!(queued_seqs(&clock), [] as [u64; 0]);
    assert!(!has_ring(&clock, &att));
    unregister(view);
}

/// While a slot is free a claim drops nothing, however far behind the queued frames are.
#[test]
fn a_claim_with_a_slot_free_keeps_every_queued_frame() {
    let (view, att) = window(0x5c);
    let clock = ClockState::new();
    let long_ago = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .expect("the test started a second after boot");
    queue_frame_of(&clock, frame_at(&att, 9, 0, long_ago, PAL_CLOCK));
    queue_frame_of(&clock, frame_at(&att, 10, 1, long_ago, PAL_CLOCK));
    let (slot, overtaken) = clock.lock().claim_slot(&att).expect("slot 2 is free");
    assert_eq!(slot, 2);
    assert!(overtaken.is_none());
    assert_eq!(queued_seqs(&clock), [9, 10]);
    unregister(view);
}

/// A clock that outruns the display drops the frames that find no refresh free.
#[test]
fn a_frame_that_finds_no_refresh_is_dropped() {
    let (view, att) = window(0x5e);
    let start = Instant::now();
    att.clock_tick(FAST_CLOCK, start);
    let rule = |ms: u64| rate_rule(&att, FAST_CLOCK, start + Duration::from_millis(ms));
    assert_eq!(rule(0), Ok(()));
    #[cfg(not(feature = "presentation-pacer"))]
    assert_eq!(
        rule(8),
        Ok(()),
        "the refresh before the first tick was free"
    );
    #[cfg(feature = "presentation-pacer")]
    assert_eq!(
        rule(8),
        Err("drop-rate"),
        "a clock at twice the display books from the tick it keeps"
    );
    assert_eq!(rule(12), Err("drop-rate"));
    assert_eq!(rule(17), Ok(()));
    assert_eq!(
        rate_rule(&att, PAL_CLOCK, start),
        Ok(()),
        "a display that keeps up drops nothing"
    );
    unregister(view);
}

/// A clock of `rate_hz` on a display of `display_hz`.
fn clock_on(rate_hz: u32, display_hz: u32) -> PresentClock {
    PresentClock {
        rate_micro_hz: rate_hz * 1_000_000,
        display_micro_hz: display_hz * 1_000_000,
    }
}

/// The ticks of a minute of a game that is always ready under `clock` that pass the rate rule.
///
/// Every tick reaches the rule, as on the presenter, which decides before a
/// frame claims a slot.
fn ticks_shown_in_a_minute(hwnd: u64, clock: PresentClock) -> Vec<Instant> {
    let (view, att) = window(hwnd);
    let ready = Instant::now();
    let frames = clock.rate_micro_hz / 1_000_000 * 60;
    let shown = (0..frames)
        .map(|_| att.clock_tick(clock, ready))
        .filter(|&tick| rate_rule(&att, clock, tick).is_ok())
        .collect();
    unregister(view);
    shown
}

/// 240 on 120 shows every other tick, one per display refresh, whatever the display's phase.
#[test]
fn a_clock_at_twice_the_display_shows_one_frame_per_refresh_for_a_minute() {
    let clock = clock_on(240, 120);
    let shown = ticks_shown_in_a_minute(0x60, clock);
    #[cfg(not(feature = "presentation-pacer"))]
    assert_eq!(
        shown.len(),
        7201,
        "one per refresh, and the refresh before the first tick"
    );
    #[cfg(feature = "presentation-pacer")]
    assert_eq!(shown.len(), 7200, "one per refresh");
    let refresh = clock.outrun_refresh().expect("240 outruns 120");
    let period = Duration::from_secs_f64(clock.period_secs());
    // The first tick and the next both pass: the first books the refresh
    // before its tick.
    #[cfg(not(feature = "presentation-pacer"))]
    let steady = &shown[1..];
    #[cfg(feature = "presentation-pacer")]
    let steady = &shown[..];
    let gaps: Vec<Duration> = steady[1..]
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .collect();
    assert!(
        gaps.iter()
            .all(|gap| gap.abs_diff(period * 2) <= Duration::from_nanos(1)),
        "after the start, the frames are two ticks apart: {:?}",
        gaps.iter()
            .find(|gap| gap.abs_diff(period * 2) > Duration::from_nanos(1))
    );
    for eighth in 0..8_u32 {
        let phase = steady[1]
            .checked_sub(refresh * (2 * eighth + 1) / 16)
            .expect("the test started more than a refresh after boot");
        let mut per_refresh = vec![0_u32; 7200];
        for &tick in &steady[1..] {
            let index = (tick - phase).as_nanos() / refresh.as_nanos();
            if let Some(count) = per_refresh.get_mut(usize::try_from(index).expect("fits usize")) {
                *count += 1;
            }
        }
        let full = &per_refresh[..7190];
        assert!(
            full.iter().all(|&count| count == 1),
            "display phase {eighth}/8: a refresh without a frame or with two: {:?}",
            full.iter().position(|&count| count != 1)
        );
    }
}

/// 144 on 120 drops one tick in six and never two in a row.
#[test]
fn a_clock_at_144_on_120_shows_one_frame_per_refresh_for_a_minute() {
    let clock = clock_on(144, 120);
    let shown = ticks_shown_in_a_minute(0x61, clock);
    assert_eq!(
        shown.len(),
        7201,
        "one per refresh, and the refresh before the first tick"
    );
    let period = Duration::from_secs_f64(clock.period_secs());
    assert!(
        shown
            .windows(2)
            .all(|pair| pair[1] - pair[0] <= period * 2 + Duration::from_nanos(1)),
        "no two ticks in a row are dropped"
    );
}
