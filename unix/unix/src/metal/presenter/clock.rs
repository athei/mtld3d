//! Presentation of frames a present clock paces (`present.clock`).
//!
//! `Present` returns on a clock of its own at the rate of the device's
//! display mode, whatever the panel runs at, so nothing here paces the game:
//! each frame names the time it is shown ([`ClockSchedule`]), the display
//! shows what it has a refresh for, and the game's rendering never waits for
//! the display. Four things differ from the module's default arrangement.
//!
//! * Presents commit to a queue of their own. A present waiting for its
//!   drawable then holds nothing on the render queue, where Metal would
//!   otherwise run the next frame's buffers only after it.
//! * Every present reads a copy. The render queue no longer orders a present's
//!   read of the back buffer before the next frame's writes, so each
//!   present-bearing frame's own command buffer ends with a copy of its back
//!   buffer into a slot of a ring, and the present reads the slot. Two events
//!   order the queues on the GPU: the copy signals `copied` with the frame's
//!   sequence and the present waits for it; the present signals `shown` with
//!   its sequence, and the next copy into the same slot waits for that.
//! * The presenter takes a drawable first (`nextDrawable` blocks until one is
//!   free), then a frame, and presents it at its time (`presentDrawable
//!   atTime:`), oldest first, an older frame giving way once a newer one is
//!   already due. Which refresh shows a frame then follows the clock, not how
//!   long the frame took, and the queue between the game and the display is
//!   never deeper than the drawable pool.
//! * On a display slower than the clock a frame is also dropped when no newer
//!   one is waiting, if the display has no refresh for it ([`surplus`]) or to
//!   empty a queue of presents that stays full ([`drains`]). A game held to
//!   the display's rate never has two frames waiting, so nothing else would
//!   ever drop one and the queue would stay full.
//! * On a display that shows every frame of the clock, a frame is dropped
//!   when frames keep reaching the screen over a refresh and a half after
//!   their time ([`LateQueue`]). The display shows one frame a refresh, so a
//!   burst of late frames (a game catching up after a load) leaves its queue
//!   a frame deeper than its time needs, and a game at the display's rate
//!   never lets it empty: every frame after it is shown a refresh late.
//!
//! A frame is shown a fixed headroom after the tick its `Present` returned
//! on, room for its GPU work ([`ClockSchedule::for_frame`]).
//!
//! Ring size: [`CLOCK_SLOTS`]. A copy takes, of the slots no waiting frame
//! reads, the one presented longest ago ([`free_slot`]), since its copy waits
//! for that present. A copy that finds every slot read by a frame still
//! waiting takes the oldest waiting frame's slot: that frame would have given
//! way to a newer one anyway.

use std::{
    sync::{
        Arc, PoisonError,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
    time::Duration,
};

use block2::RcBlock;
use mtld3d_shared::{
    frame_metadata::PresentSchedule,
    perf::{CommandBufferRole, NanosSetTimer},
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLDevice, MTLEvent, MTLOrigin, MTLSize, MTLTexture,
};
use objc2_quartz_core::CAMetalLayer;

use super::{
    Inner, PresentPacket, PresentState, PresenterFlags, command, diagnostics, drop_packet,
    ensure_slot,
    headroom::{headroom_for, shown_at},
    pop_and_drop,
};
use crate::{
    LOG_TARGET, host_clock,
    metal::{
        handle::{IntoRetained, IntoRetainedLayer},
        layer::ScreenPixels,
        macdrv::attachment,
        record::DeviceRecord,
    },
};

/// At most one frame is dropped to empty the display's queue in this long.
const DRAIN_INTERVAL_NS: u64 = 1_000_000_000;

/// Frames in a row shown late ([`shown_late`]) before one is dropped: a quarter second at 120 Hz.
pub(super) const LATE_RUN: u32 = 30;

/// The longest a drop that left frames as late as before puts off the next ([`next_interval`]).
pub(super) const MAX_LATE_DRAIN_INTERVAL_NS: u64 = 32 * DRAIN_INTERVAL_NS;

/// Drops in a row that left frames as late, after which none is tried until frames are on time.
pub(super) const MAX_FUTILE_DROPS: u32 = 3;

/// When a clocked frame is shown, and the period of the clock that named it.
///
/// `at_ns` is on the host clock, handed to `presentDrawable atTime:`; both
/// 0 for a frame no present clock paces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClockSchedule {
    pub at_ns: u64,
    pub period_ns: u64,
}

impl ClockSchedule {
    /// No present clock: the frame is presented as soon as it is finished.
    pub const NONE: Self = Self {
        at_ns: 0,
        period_ns: 0,
    };

    /// When the frame `wire` describes is shown: [`headroom_for`] after its tick ([`shown_at`]).
    #[must_use]
    pub const fn for_frame(wire: &PresentSchedule) -> Self {
        Self {
            at_ns: shown_at(wire, headroom_for(wire)),
            period_ns: wire.period_ns,
        }
    }

    /// Whether a present clock paces the frame.
    #[must_use]
    pub const fn clocked(self) -> bool {
        self.at_ns != 0
    }
}

/// Whether a frame due at `due_ns` and shown at `shown_ns` reached the screen late.
///
/// Later than a refresh and a half after its time: a frame with nothing
/// ahead of it in the display's queue is shown on the first refresh its
/// time and its GPU work allow, within a refresh of its time, and one waiting
/// behind a frame the display still has to show takes a refresh more.
pub(super) const fn shown_late(due_ns: u64, shown_ns: u64, refresh_ns: u64) -> bool {
    shown_ns > due_ns.saturating_add(refresh_ns / 2 * 3)
}

/// What the choice to drop a frame for a late display queue goes by.
pub(super) struct LateDrain {
    /// Frames shown late in a row.
    pub run: u32,
    /// Drops in a row that left frames as late as before.
    pub futile: u32,
    pub now_ns: u64,
    /// When a frame was last dropped for it (0: never).
    pub dropped_at_ns: u64,
    /// How long a drop waits after the one before ([`next_interval`]).
    pub interval_ns: u64,
}

/// Whether a frame is dropped to take one out of the display's queue.
///
/// The last [`LATE_RUN`] frames shown were all late, no frame was dropped
/// for it in the last interval, and the drops before it did not all leave
/// frames as late ([`MAX_FUTILE_DROPS`]): a latency no drop shortens (a
/// compositor's, or a panel held below its rate) costs a few frames, not
/// one every interval for as long as it lasts.
pub(super) const fn late_queue_drains(drain: &LateDrain) -> bool {
    drain.run >= LATE_RUN
        && drain.futile < MAX_FUTILE_DROPS
        && (drain.dropped_at_ns == 0
            || drain.now_ns.saturating_sub(drain.dropped_at_ns) >= drain.interval_ns)
}

/// How long the next drop for a late queue waits, after one that left the next frame `still_late`.
///
/// A drop that helped keeps the wait at a second, for the frames a long
/// burst queued. One that did not doubles it, up to
/// [`MAX_LATE_DRAIN_INTERVAL_NS`].
pub(super) const fn next_interval(interval_ns: u64, still_late: bool) -> u64 {
    if !still_late {
        return DRAIN_INTERVAL_NS;
    }
    let doubled = interval_ns.saturating_mul(2);
    if doubled < MAX_LATE_DRAIN_INTERVAL_NS {
        doubled
    } else {
        MAX_LATE_DRAIN_INTERVAL_NS
    }
}

/// What dropping frames to empty a display's late queue keeps, between presents.
///
/// Presented handlers write the runs of late and on-time frames on Metal's
/// threads; the presenter reads them, drops, and records the drop.
pub(super) struct LateQueue {
    /// Frames shown late in a row, as their presented handlers ran.
    run: AtomicU32,
    /// Frames shown on time in a row; a whole [`LATE_RUN`] of them clears `futile`.
    on_time: AtomicU32,
    /// Drops in a row whose next frame was still late.
    futile: AtomicU32,
    /// When a frame was last dropped for it (0: never).
    dropped_at_ns: AtomicU64,
    /// How long a drop waits after the one before ([`next_interval`]).
    interval_ns: AtomicU64,
    /// The frame last dropped, until the first frame shown after it judges the drop (0: none).
    judged_after: AtomicU64,
}

impl LateQueue {
    pub(super) const fn new() -> Self {
        Self {
            run: AtomicU32::new(0),
            on_time: AtomicU32::new(0),
            futile: AtomicU32::new(0),
            dropped_at_ns: AtomicU64::new(0),
            interval_ns: AtomicU64::new(DRAIN_INTERVAL_NS),
            judged_after: AtomicU64::new(0),
        }
    }

    /// Count frame `seq`, shown `late` or not, and judge the last drop by the first frame after it.
    pub(super) fn note_shown(&self, seq: u64, late: bool) {
        if late {
            self.run.fetch_add(1, Ordering::Relaxed);
            self.on_time.store(0, Ordering::Relaxed);
        } else {
            self.run.store(0, Ordering::Relaxed);
            if self.on_time.fetch_add(1, Ordering::Relaxed) + 1 >= LATE_RUN {
                self.futile.store(0, Ordering::Relaxed);
            }
        }
        let dropped = self.judged_after.load(Ordering::Relaxed);
        if dropped != 0
            && seq > dropped
            && self
                .judged_after
                .compare_exchange(dropped, 0, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            let interval = self.interval_ns.load(Ordering::Relaxed);
            self.interval_ns
                .store(next_interval(interval, late), Ordering::Relaxed);
            if late {
                self.futile.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Forget the frames counted so far: they were shown on a display that drops its own.
    pub(super) fn forget_run(&self) {
        self.run.store(0, Ordering::Relaxed);
        self.on_time.store(0, Ordering::Relaxed);
    }

    /// Whether the presenter drops frame `seq` at `now_ns`; recorded as the last drop when it does.
    pub(super) fn drains(&self, seq: u64, now_ns: u64) -> bool {
        if !late_queue_drains(&LateDrain {
            run: self.run.load(Ordering::Relaxed),
            futile: self.futile.load(Ordering::Relaxed),
            now_ns,
            dropped_at_ns: self.dropped_at_ns.load(Ordering::Relaxed),
            interval_ns: self.interval_ns.load(Ordering::Relaxed),
        }) {
            return false;
        }
        self.run.store(0, Ordering::Relaxed);
        self.dropped_at_ns.store(now_ns, Ordering::Relaxed);
        self.judged_after.store(seq, Ordering::Relaxed);
        true
    }
}

/// Slots a present-bearing frame copies into under a present clock.
pub const CLOCK_SLOTS: usize = 4;
const _: () = assert!(
    CLOCK_SLOTS <= super::SNAPSHOT_SLOTS,
    "the slots are the snapshot ring's"
);

/// The slot a copy takes: of those no waiting frame reads, the one presented longest ago.
///
/// A copy into a slot waits on the GPU for the slot's last present, so the
/// slot whose present is oldest is the one likeliest not to hold the frame
/// back. The first free slot would, with at most one frame waiting, be the
/// slot of the frame two before, and every frame would wait for a present
/// only two frames old: on a display slower than the clock, presents commit
/// at the display's rate, and the game, held to that rate, never gets ahead
/// far enough for an older frame to give way again. A slot never presented
/// counts as the oldest; of equals, the lowest index. `None` when a waiting
/// frame reads every slot.
pub(super) fn free_slot(inner: &Inner) -> Option<usize> {
    (0..CLOCK_SLOTS)
        .filter(|&i| !inner.pending.iter().any(|p| p.slot == Some(i)))
        .min_by_key(|&i| inner.slots[i].as_ref().map_or(0, |slot| slot.shown))
}

/// The least time a present takes when it waits for a display slower than the clock.
///
/// Three quarters of a refresh; `None` on a display that shows every frame of
/// the clock (a clock period of at least that), or of an unknown rate.
pub(super) const fn slow_present_ns(period_ns: u64, refresh_ns: u64) -> Option<u64> {
    let slow = refresh_ns / 4 * 3;
    if period_ns < slow { Some(slow) } else { None }
}

/// Whether the display has no refresh for the frame due at `due_ns`.
///
/// The frames already presented have every refresh before `free_ns`
/// ([`next_free`]; 0: none was presented), and the frame is due more than a
/// quarter of a refresh before that. A time further ahead than any frame
/// claims belongs to a clock since begun again, and drops nothing.
pub(super) const fn surplus(due_ns: u64, free_ns: u64, refresh_ns: u64) -> bool {
    due_ns + refresh_ns / 4 < free_ns && free_ns - due_ns <= 2 * refresh_ns
}

/// The first refresh free once the frame due at `due_ns` takes the one at `free_ns`.
///
/// Counted on from the refresh, not from the frame, so a frame a little late
/// for its refresh does not cost the next one its own; one more than half a
/// refresh late (or the first) starts the count again.
pub(super) const fn next_free(due_ns: u64, free_ns: u64, refresh_ns: u64) -> u64 {
    if due_ns > free_ns + refresh_ns / 2 || free_ns > due_ns + 2 * refresh_ns {
        due_ns + refresh_ns
    } else {
        free_ns + refresh_ns
    }
}

/// What the choice to drop a frame to empty the display's queue goes by, in nanoseconds.
pub(super) struct Drain {
    pub now: u64,
    pub due: u64,
    /// How long the last present to finish took, from its commit.
    pub last_present: u64,
    /// When a frame was last dropped for it (0: never).
    pub dropped_at: u64,
}

/// Whether the frame is dropped so that the display's queue of presents empties by one.
///
/// Presents take about a refresh to finish only while one ahead of them waits
/// for the display, and the frame is then late by more than half a clock
/// period. A lone frame that is merely late, or a game drawing at the
/// display's rate on time, does not count.
pub(super) const fn drains(drain: &Drain, period_ns: u64, slow_ns: u64) -> bool {
    drain.last_present >= slow_ns
        && drain.now > drain.due.saturating_add(period_ns / 2)
        && (drain.dropped_at == 0
            || drain.now.saturating_sub(drain.dropped_at) >= DRAIN_INTERVAL_NS)
}

/// What a device presents clocked frames with.
///
/// The queue of its presents, the two events that order them against the
/// render queue, and what the choice of frames a slower display shows keeps.
pub struct ClockPresent {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Signaled by a frame's copy into its slot, with the frame's sequence.
    copied: Retained<ProtocolObject<dyn MTLEvent>>,
    /// Signaled by a present once it has read its slot, with its sequence.
    shown: Retained<ProtocolObject<dyn MTLEvent>>,
    /// The first refresh no frame presented has taken ([`next_free`]; 0: none was presented).
    free_ns: AtomicU64,
    /// How long the last present to finish took, from its commit.
    last_present_ns: Arc<AtomicU64>,
    /// When a frame was last dropped to empty the display's queue (0: never).
    last_drain_ns: AtomicU64,
    /// The frames shown late, and the drops that empty the display's queue ([`LateQueue`]).
    late: Arc<LateQueue>,
}

// SAFETY: Apple documents command queues as thread-safe (any thread creates
// command buffers on one) and events as objects command buffers on any queue
// encode waits and signals for. `commandBuffer` on the queue and encoding the
// events into a buffer are the only uses, from the submit and presenter
// threads; nothing here touches another surface of either.
unsafe impl Send for ClockPresent {}
// SAFETY: as above.
unsafe impl Sync for ClockPresent {}

impl ClockPresent {
    /// The present queue and events of a device on `device`.
    ///
    /// `None` when Metal gives none of them (logged once); the device's
    /// clocked frames then present as unclocked ones do.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Option<Self> {
        let (Some(queue), Some(copied), Some(shown)) = (
            device.newCommandQueue(),
            device.newEvent(),
            device.newEvent(),
        ) else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "presenter: a present clock needs a queue and two events Metal did not give; \
                 this device presents its frames as soon as they are finished",
            );
            return None;
        };
        queue.setLabel(Some(&objc2_foundation::NSString::from_str(
            "mtld3d-present-queue",
        )));
        copied.setLabel(Some(&objc2_foundation::NSString::from_str(
            "mtld3d-present-copied",
        )));
        shown.setLabel(Some(&objc2_foundation::NSString::from_str(
            "mtld3d-present-shown",
        )));
        log::info!(
            target: LOG_TARGET,
            "presenter: frames on a present clock present on their own queue, each reading a \
             copy of its frame at the time the clock names",
        );
        Some(Self {
            queue,
            copied,
            shown,
            free_ns: AtomicU64::new(0),
            last_present_ns: Arc::new(AtomicU64::new(0)),
            last_drain_ns: AtomicU64::new(0),
            late: Arc::new(LateQueue::new()),
        })
    }

    /// Have `cmd_buf` wait until the last present that read `slot` has read it.
    pub(super) fn encode_wait_for_slot(
        &self,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
        slot: &super::Slot,
    ) {
        if slot.shown > 0 {
            cmd_buf.encodeWaitForEvent_value(&self.shown, slot.shown);
        }
    }
}

/// End a present-bearing frame with the copy its present reads.
///
/// Encodes into `cmd_buf`, the frame's own command buffer, after its work:
/// a wait for the slot's last present to have read it, the copy of the
/// packet's back buffer into the slot, and the signal its present waits for.
/// The packet reads the slot from then on. `false` when no copy could be
/// encoded (logged once); the presenter then drops the frame, since nothing
/// orders its read of the back buffer against the next frame.
pub fn copy_for_present(
    state: &PresentState,
    clock: &ClockPresent,
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    packet: &mut PresentPacket,
) -> bool {
    let Some(source) = packet.source.into_retained() else {
        return false;
    };
    let mut inner = state.lock();
    let index = loop {
        if let Some(free) = free_slot(&inner) {
            break free;
        }
        // Every slot is read by a frame still waiting: the oldest gives way.
        let Some(oldest) = inner.pending.pop_front() else {
            return false;
        };
        mtld3d_shared::crumb!("clock:giveway", oldest.seq);
        drop_packet(&mut inner, oldest);
    };
    let device = cmd_buf.device();
    let Some(slot_texture) = ensure_slot(&mut inner, index, &source, &device) else {
        return false;
    };
    if let Some(slot) = inner.slots[index].as_ref() {
        clock.encode_wait_for_slot(cmd_buf, slot);
    }
    let Some(blit) = cmd_buf.blitCommandEncoder() else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "presenter: blitCommandEncoder() returned nil for a frame's copy; the frame is not \
             presented",
        );
        return false;
    };
    blit.setLabel(Some(&objc2_foundation::NSString::from_str(
        "mtld3d-present-copy",
    )));
    let origin = MTLOrigin { x: 0, y: 0, z: 0 };
    let size = MTLSize {
        width: source.width(),
        height: source.height(),
        depth: 1,
    };
    // SAFETY: objc2 typed binding; both textures are live, same format and
    // extent (`ensure_slot`), and the region is their whole level 0.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            &source, 0, 0, origin, size, &slot_texture, 0, 0, origin,
        );
    }
    blit.endEncoding();
    cmd_buf.encodeSignalEvent_value(&clock.copied, packet.seq);
    if let Some(slot) = inner.slots[index].as_mut() {
        slot.reader = packet.seq;
    }
    drop(inner);
    packet.slot = Some(index);
    mtld3d_shared::crumb!("clock:copy", packet.seq, index as u64);
    true
}

/// One presenter iteration for clocked frames.
///
/// A drawable, then the frame it shows: the oldest waiting one, at the time
/// its clock named. `false` once the state is stopped.
pub fn present_frame(record: &Arc<DeviceRecord>, clock: &ClockPresent) -> bool {
    let state = record.present();
    let (layer, view, source_size) = {
        let inner = state.lock();
        let mut inner = state
            .presenter_cv
            .wait_while(inner, |inner| {
                inner.pending.is_empty() && !inner.flags.contains(PresenterFlags::STOP)
            })
            .unwrap_or_else(PoisonError::into_inner);
        if inner.flags.contains(PresenterFlags::STOP) {
            while let Some(packet) = inner.pending.pop_front() {
                drop_packet(&mut inner, packet);
            }
            state.submit_cv.notify_all();
            return false;
        }
        let newest = inner.pending.back().expect("the wait ended on a packet");
        let picked = (newest.layer, newest.view, newest.source_size);
        drop(inner);
        picked
    };
    let attachment = attachment::find(view);
    // An occluded window shows nothing, and its compositor recycles no
    // drawables: every frame waiting is dropped, as `nextDrawable` would only
    // run out its timeout. The clock, not the display, paces the game, so
    // nothing has to be held to a duration here.
    if attachment.as_ref().is_some_and(|att| att.window_occluded()) && !state.present_occluded {
        drop_all(state);
        return true;
    }
    let Some(layer): Option<Retained<CAMetalLayer>> = IntoRetainedLayer::into_retained(layer)
    else {
        drop_all(state);
        return true;
    };
    let refresh = attachment.as_deref().map_or(0, refresh_ns);
    // Before a drawable is taken, so the drop leaves the pool as it was.
    if drop_for_late_queue(record, clock, refresh) {
        return true;
    }
    let screen = attachment
        .as_deref()
        .map_or(ScreenPixels::UNKNOWN, attachment::Attachment::screen_pixels);
    let _ = super::super::layer::sync_drawable_size(&layer, &screen, Some(source_size));
    let mut drawable_wait_ns: u64 = 0;
    let drawable = {
        let _wait = NanosSetTimer::start(&raw mut drawable_wait_ns);
        layer.nextDrawable()
    };
    state.note_stall(drawable.is_none());
    let Some(drawable) = drawable else {
        drop_all(state);
        return true;
    };

    let mut inner = state.lock();
    // Frames are presented at their times, in order: an older one gives way
    // only once a newer frame is already due, as it could no longer be shown
    // at its own time. A frame no clock timed (one queued before a `Reset`
    // took the device to the clock) gives way to any newer one.
    let now_ns = host_clock::now_ns();
    while inner.pending.len() > 1 {
        let next_due = inner.pending.get(1).map_or(0, |next| next.schedule.at_ns);
        let scheduled = inner
            .pending
            .front()
            .is_some_and(|front| front.schedule.clocked());
        if scheduled && next_due > now_ns {
            break;
        }
        let older = inner.pending.pop_front().expect("more than one is waiting");
        drop_packet(&mut inner, older);
    }
    let Some(front) = inner.pending.front() else {
        return true;
    };
    let seq = front.seq;
    let schedule = front.schedule;
    if schedule.clocked() && unshowable(clock, schedule, now_ns, attachment.as_deref()) {
        mtld3d_shared::crumb!("clock:surplus", seq);
        pop_and_drop(&mut inner, state);
        return true;
    }
    let Some((index, source)) = front.slot.and_then(|index| {
        inner.slots[index]
            .as_ref()
            .and_then(|slot| slot.texture.into_retained())
            .map(|texture| (index, texture))
    }) else {
        // No copy was made: nothing orders a read of the back buffer.
        pop_and_drop(&mut inner, state);
        return true;
    };
    let Some(cb) = diagnostics::command_buffer(&clock.queue) else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "presenter: commandBuffer() returned nil on the present queue; the frame is not \
             presented",
        );
        pop_and_drop(&mut inner, state);
        return true;
    };
    cb.setLabel(Some(&objc2_foundation::NSString::from_str(&format!(
        "mtld3d-present-{seq:#x}"
    ))));
    cb.encodeWaitForEvent_value(&clock.copied, seq);
    command::encode_present(
        &cb,
        &drawable,
        &command::PresentEncode {
            record,
            attachment: attachment.as_ref(),
            source: &source,
            seq,
            drawable_wait_ns,
            present_at_ns: schedule.at_ns,
        },
    );
    cb.encodeSignalEvent_value(&clock.shown, seq);
    watch_lateness(clock, &drawable, schedule, seq, refresh);
    if let Some(slot) = inner.slots[index].as_mut() {
        slot.shown = seq;
    }
    super::super::upscale::retire_evicted(&cb, record.upscale());
    let present_ptr = state.present_retired_ptr();
    let committed_ns = host_clock::now_ns();
    let last_present_ns = Arc::clone(&clock.last_present_ns);
    let owner = Arc::clone(record);
    let handler = RcBlock::new(
        move |cb_ptr: core::ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            // SAFETY: Metal invokes the block with the buffer it ended; the
            // pointer is valid for the handler's duration.
            let cb = unsafe { cb_ptr.as_ref() };
            // A buffer released uncommitted runs its handlers too, and never
            // ran: nothing to record or publish.
            if !command::ended(cb) {
                return;
            }
            last_present_ns.store(
                host_clock::now_ns().saturating_sub(committed_ns),
                Ordering::Relaxed,
            );
            owner.gpu_time().record(CommandBufferRole::Present, cb);
            if cb.status() == MTLCommandBufferStatus::Error {
                let (code, desc) = command::command_buffer_error(cb.error().as_deref());
                mtld3d_shared::log_once_warn_by!(
                    target: LOG_TARGET,
                    key: code,
                    "presenter: present buffer for frame seq={seq} failed on the GPU (code \
                     {code}: {desc}); the drawable showed undefined memory",
                );
            }
            command::retire_finished(owner.pending(), present_ptr, 0, "present-retire");
        },
    );
    // SAFETY: objc2 typed binding; Metal retains the block on registration,
    // so the local `handler` may drop when this returns.
    unsafe { cb.addCompletedHandler(RcBlock::as_ptr(&handler)) };
    mtld3d_shared::crumb!("present:commit", seq);
    command::commit_registered(record.pending(), &cb, present_ptr, seq);
    let free_ns = clock.free_ns.load(Ordering::Relaxed);
    clock.free_ns.store(
        next_free(schedule.at_ns, free_ns, refresh),
        Ordering::Relaxed,
    );
    let packet = inner.pending.pop_front();
    inner.committed_present_seq = inner.committed_present_seq.max(seq);
    inner.presented_seq = seq;
    inner.note_drawable_wait(drawable_wait_ns);
    drop(inner);
    state.submit_cv.notify_all();
    drop(packet);
    true
}

/// The display's refresh period under the window, in nanoseconds (0: unknown).
fn refresh_ns(attachment: &attachment::Attachment) -> u64 {
    Duration::try_from_secs_f64(attachment.refresh_period_sec())
        .ok()
        .and_then(|period| u64::try_from(period.as_nanos()).ok())
        .unwrap_or(0)
}

/// Whether a clocked frame is dropped though no newer one is waiting.
///
/// Only on a display slower than the clock ([`slow_present_ns`]): by
/// [`surplus`] or by [`drains`], which it records.
fn unshowable(
    clock: &ClockPresent,
    schedule: ClockSchedule,
    now_ns: u64,
    attachment: Option<&attachment::Attachment>,
) -> bool {
    let refresh_ns = attachment.map_or(0, refresh_ns);
    let Some(slow_ns) = slow_present_ns(schedule.period_ns, refresh_ns) else {
        return false;
    };
    if surplus(
        schedule.at_ns,
        clock.free_ns.load(Ordering::Relaxed),
        refresh_ns,
    ) {
        return true;
    }
    let drain = Drain {
        now: now_ns,
        due: schedule.at_ns,
        last_present: clock.last_present_ns.load(Ordering::Relaxed),
        dropped_at: clock.last_drain_ns.load(Ordering::Relaxed),
    };
    if !drains(&drain, schedule.period_ns, slow_ns) {
        return false;
    }
    clock.last_drain_ns.store(now_ns, Ordering::Relaxed);
    true
}

/// Drop the oldest frame waiting if the display's queue stays a frame deep ([`LateQueue`]).
///
/// Only a clocked frame on a display that shows every frame of the clock,
/// its refresh known: a slower one drops its own ([`unshowable`]).
fn drop_for_late_queue(record: &DeviceRecord, clock: &ClockPresent, refresh_ns: u64) -> bool {
    let state = record.present();
    let mut inner = state.lock();
    let now_ns = host_clock::now_ns();
    // A newer frame already due: the older gives way anyway, and dropping it
    // here would take nothing more out of the display's queue.
    let newer_due = inner
        .pending
        .get(1)
        .is_some_and(|next| next.schedule.at_ns <= now_ns);
    let dropped = inner
        .pending
        .front()
        .map(|front| (front.seq, front.schedule))
        .filter(|&(seq, schedule)| {
            refresh_ns != 0
                && schedule.clocked()
                && slow_present_ns(schedule.period_ns, refresh_ns).is_none()
                && !newer_due
                && clock.late.drains(seq, now_ns)
        });
    let Some((seq, _)) = dropped else {
        drop(inner);
        return false;
    };
    mtld3d_shared::crumb!("clock:late-queue", seq);
    pop_and_drop(&mut inner, state);
    true
}

/// Count, when the display shows `drawable`, whether its frame reached the screen late.
fn watch_lateness(
    clock: &ClockPresent,
    drawable: &ProtocolObject<dyn objc2_quartz_core::CAMetalDrawable>,
    schedule: ClockSchedule,
    seq: u64,
    refresh_ns: u64,
) {
    use objc2_metal::MTLDrawable as _;
    if !schedule.clocked() || refresh_ns == 0 {
        return;
    }
    // A display slower than the clock shows its frames late by design.
    if slow_present_ns(schedule.period_ns, refresh_ns).is_some() {
        clock.late.forget_run();
        return;
    }
    let late = Arc::clone(&clock.late);
    let handler = RcBlock::new(
        move |drawable: core::ptr::NonNull<ProtocolObject<dyn objc2_metal::MTLDrawable>>| {
            // SAFETY: Metal invokes the block with the presented drawable;
            // the pointer is valid for the handler's duration.
            let presented_s = unsafe { drawable.as_ref() }.presentedTime();
            // A drawable never shown (0) says nothing about the queue.
            if presented_s > 0.0 {
                let shown_ns = super::super::layer::host_seconds_to_ns(presented_s);
                late.note_shown(seq, shown_late(schedule.at_ns, shown_ns, refresh_ns));
            }
        },
    );
    // SAFETY: objc2 typed binding; Metal copies (retains) the block on
    // registration, so the local `handler` may drop when this returns.
    unsafe { drawable.addPresentedHandler(RcBlock::as_ptr(&handler)) };
}

/// Drop every frame waiting: its window shows nothing, or no drawable came.
fn drop_all(state: &PresentState) {
    {
        let mut inner = state.lock();
        while let Some(packet) = inner.pending.pop_front() {
            drop_packet(&mut inner, packet);
        }
    }
    state.submit_cv.notify_all();
}
