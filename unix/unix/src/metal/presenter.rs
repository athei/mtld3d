//! Per-queue presentation: packets, snapshot slots, and the thread that presents them.
//!
//! A frame's render command buffer commits without a drawable. What it
//! leaves for presentation is a [`PresentPacket`]: the layer, the texture the
//! present reads, and the frame's sequence. One native thread per queue takes
//! the packets in order, acquires the drawable, encodes the present route into
//! a command buffer of its own and commits it. A read-back that flushes the
//! frame in progress therefore waits for committed render work and the GPU,
//! never for the display.
//!
//! The one hazard the split creates is a later render overwriting the back
//! buffer before a pending present has read it. A present-bearing submit
//! waits for the previous present to commit, which is the cadence the display
//! set before the split and costs nothing. A submit that must not wait, a
//! no-present partial frame or one a barrier hurries, copies the pending
//! present's source into a slot and retargets the packet at it, so the frame
//! it shows is the one it was given. At most one pending packet reads the back
//! buffer; every later one reads a slot. A slot is reused once the present
//! that read it has committed: the next copy into it is a later buffer on the
//! same queue, and Metal executes a queue's buffers in commit order.
//!
//! A window under a present clock has each frame's present pass written into
//! a ring texture and shown by a thread of its own ([`clock`]), and the
//! presenter holds the frame to its clock tick.
//!
//! Lock order, top to bottom: a state's `inner`, held across the encode and
//! commit of one present or snapshot buffer and never across `nextDrawable`,
//! `waitUntilCompleted`, the gate or a synchronous main-thread hop; then the
//! clock state and a window's clock ring, held for a claim or a push; then
//! the upscale caches, the in-flight command buffer registry, the attachment
//! registry and its per-record streak, the cursor overlay's shared state, in
//! that order, each held for a lookup or one encode and taking nothing below
//! it. A present's completion handler takes the in-flight registry alone.
//! The only blocking under `inner` is a wait on one of the state's own
//! condition variables. A record's clock schedule is taken with no lock
//! held, for one tick or one refresh booking, and takes nothing below it.

use std::{
    collections::VecDeque,
    io,
    path::PathBuf,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use block2::RcBlock;
use clock::{ClockFrame, ClockState};
use mtld3d_shared::{
    mtl::{PRESENT_PIPELINE_DEPTH, PresentDebugFlags, PresentWaitPolicy, SnapshotFlags},
    mtl_handle::{CAMetalLayerKind, MTLCommandQueueKind, MTLTextureKind, MetalHandle},
    perf::{CommandBufferRole, NanosSetTimer},
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLDrawable, MTLOrigin, MTLPixelFormat, MTLResource, MTLSize, MTLTexture,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use wake_timer::WakeTimer;

use super::{
    command::{self, PresentEncode, diagnostics},
    frame_signal::{FrameSignal, PacedMark},
    handle::{IntoRetained, IntoRetainedLayer, ReleaseRetain},
    layer::{DrawableSizes, PresentClock, ScreenPixels},
    macdrv::attachment,
    record::DeviceRecord,
    texture,
};
use crate::{LOG_TARGET, scheduling::ThreadClass};

pub mod clock;
mod wake_timer;

/// Slots a snapshot can copy into, per queue.
///
/// A slot is busy from the copy until the present reading it commits, and
/// the presents that can be pending at once are as many as the PE pipeline
/// holds ahead of a partial submit, which is what [`PRESENT_PIPELINE_DEPTH`]
/// counts. A read-back behind a full pipeline hurries every one of those
/// frames past the presenter and copies each frame's image once, so this
/// many slots keep one read-back off the display whatever the pipeline
/// holds; one fewer and the last copy would wait for the oldest present to
/// commit, which is the display's pacing again. Read-backs on consecutive
/// frames that outrun the display still meet a busy ring, and the perf
/// grid's `Slot waits` counts that. Textures are allocated only when a copy
/// needs the slot.
pub const SNAPSHOT_SLOTS: usize = PRESENT_PIPELINE_DEPTH;

/// How often a parked presenter looks for the gate file to be gone.
const GATE_POLL: Duration = Duration::from_millis(1);

bitflags::bitflags! {
    /// The two switches a state carries besides its queue of packets.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct PresenterFlags: u8 {
        /// Snapshot a pending present instead of waiting for it.
        ///
        /// A level the PE-side barrier sets before it waits for the submits
        /// in flight and clears after, so a submit parked in its wait wakes
        /// and copies, and one that reaches the decision meanwhile copies
        /// too. Not a one-shot: two submits can be in flight behind one
        /// barrier.
        const HURRY = 1 << 0;
        /// The queue is going away: drop every packet, wake every waiter.
        const STOP = 1 << 1;
        /// An idle wait is draining the queue: a held present goes at once.
        ///
        /// Set by [`wait_for_present_idle`] for the length of its wait, so a
        /// `Reset`, a teardown or a capture behind a backlog of unshown
        /// presents does not sit out their pace; nothing of them is shown.
        /// A clocked frame's hold ends too, and its mark resolves then.
        const DRAIN = 1 << 2;
        /// The presenter holds a clocked frame it took out of the queue to its tick.
        ///
        /// Its mark resolves when the hold ends, so an idle wait waits for
        /// this flag as it waits for the queue ([`release_at_tick`]).
        const HOLD = 1 << 3;
    }
}

/// What one queue keeps for presentation, shared by its threads.
pub struct PresentState {
    inner: Mutex<Inner>,
    /// Woken when a present commits or drops, a slot frees, or a flag moves.
    submit_cv: Condvar,
    /// Woken when a packet is pushed or `STOP` is set.
    presenter_cv: Condvar,
    /// Highest sequence whose present buffer retired.
    ///
    /// The counter the present buffers register under in the in-flight map,
    /// so the retirement wait serves presentation as it serves rendering. It
    /// lives here rather than on the PE side because nothing there reads it.
    /// Only a present buffer's completion handler advances it: a packet the
    /// presenter drops has no buffer, and the idle wait targets the last
    /// buffer that was committed (`Inner::presented_seq`), never a dropped
    /// sequence.
    present_retired: AtomicU64,
    thread: Mutex<Option<JoinHandle<()>>>,
    /// Whether the presenter's last drawable acquisition failed, for the stall dump.
    ///
    /// Written by this device's presenter thread alone; an atomic because
    /// the record it lives on is shared. Per device so two presenters do not
    /// clear each other's edge and swallow the dump; the show thread keeps
    /// its own edge ([`clock::ClockState`]).
    stalled: AtomicBool,
    /// `debug.presentOccluded`: acquire a drawable for a window that reads as occluded.
    ///
    /// Fixed at creation. Read only on the occluded branch of a present, so a
    /// present into a visible window never looks at it.
    present_occluded: bool,
    /// The device's frame-latency signal, which the paced presents of this queue hold up.
    frame_signal: Arc<FrameSignal>,
    /// What a hold waits on: its deadline, or a stop or an idle wait waking it.
    timer: WakeTimer,
    /// The ring and show thread of the windows under a present clock.
    clock: ClockState,
}

struct Inner {
    /// Packets in presentation order; the front is the one being presented.
    pending: VecDeque<PresentPacket>,
    /// Sequence of the last packet the presenter committed or dropped.
    ///
    /// What a submit waits for and what frees a slot: a dropped packet
    /// consumed its sequence like a committed one.
    committed_present_seq: u64,
    /// Sequence of the last present buffer the presenter committed.
    ///
    /// What an idle wait retires. A dropped packet leaves it alone, since no
    /// buffer carries the dropped sequence and none will retire it.
    presented_seq: u64,
    flags: PresenterFlags,
    slots: [Option<Slot>; SNAPSHOT_SLOTS],
    /// The `nextDrawable` waits of the presents committed since the last push.
    ///
    /// Each push takes the sum, so every wait reaches exactly one submit's
    /// outcome, however the presents and the pushes interleave.
    unreported_drawable_wait_ns: u64,
    /// The gate file `debug.presentGateFile` named, `None` = no gate.
    gate: Option<PathBuf>,
}

/// One frame's presentation, from the render buffer's commit to the present.
///
/// Owns a retain on the texture it presents and on the layer, as wire
/// handles rather than `Retained` objects so the state stays `Send` without
/// asserting it. The texture is the frame's present texture, the back buffer or
/// an additional swap chain's, until a snapshot retargets the packet at a slot.
pub struct PresentPacket {
    seq: u64,
    source: MetalHandle<MTLTextureKind>,
    /// The source texture's width and height, which a snapshot slot it is retargeted at shares.
    source_size: (u32, u32),
    layer: MetalHandle<CAMetalLayerKind>,
    slot: Option<usize>,
    /// The `NSView*` the layer belongs to: the attachment record's key.
    view: usize,
    /// The frame-latency mark of a paced present, resolved when it is presented or dropped.
    mark: Option<PacedMark>,
    /// When the frame was ready to present: the submit thread built the packet.
    ///
    /// Before the submit waits for the previous present to commit, so a
    /// hold that ends late does not move it, and the frames that were ready
    /// meanwhile keep the schedule an unshown window's pace set
    /// ([`attachment::next_unshown_release`]).
    ready_at: Instant,
}

impl PresentPacket {
    /// Take ownership of one retain on each object for the packet's lifetime.
    pub fn new(
        seq: u64,
        source: Retained<ProtocolObject<dyn MTLTexture>>,
        layer: Retained<CAMetalLayer>,
        view: usize,
    ) -> Self {
        let source_size = (
            u32::try_from(source.width()).expect("a texture width fits u32"),
            u32::try_from(source.height()).expect("a texture height fits u32"),
        );
        // SAFETY: `Retained::into_raw` transfers the retain into the raw
        // address; the handle carries it until `Drop` releases it.
        let source =
            unsafe { MetalHandle::<MTLTextureKind>::new(Retained::into_raw(source) as u64) };
        // SAFETY: as above, for the layer.
        let layer =
            unsafe { MetalHandle::<CAMetalLayerKind>::new(Retained::into_raw(layer) as u64) };
        Self {
            seq,
            source,
            source_size,
            layer,
            slot: None,
            view,
            mark: None,
            ready_at: Instant::now(),
        }
    }

    /// Give the packet the frame-latency mark of its paced present.
    pub fn set_mark(&mut self, mark: Option<PacedMark>) {
        self.mark = mark;
    }
}

impl Drop for PresentPacket {
    fn drop(&mut self) {
        // SAFETY: the handle holds the retain `new` took and no copy of it
        // outlives the packet; a command buffer that encoded the object holds
        // its own.
        unsafe { self.source.release_retain() };
        // SAFETY: as above, for the layer.
        unsafe { self.layer.release_retain() };
    }
}

/// A texture a snapshot copies the back buffer into.
///
/// Busy while `reader` names a packet the presenter has not committed or
/// dropped; free once it has, since the next copy into it is a later command
/// buffer on the same queue.
struct Slot {
    texture: MetalHandle<MTLTextureKind>,
    width: u32,
    height: u32,
    format: MTLPixelFormat,
    /// Sequence of the packet retargeted at this slot.
    reader: u64,
}

impl Slot {
    fn matches(&self, width: u32, height: u32, format: MTLPixelFormat) -> bool {
        self.width == width && self.height == height && self.format == format
    }

    const fn busy(&self, committed_present_seq: u64) -> bool {
        self.reader > committed_present_seq
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        texture::destroy_texture(self.texture.raw());
    }
}

/// How long a present into `attachment`'s window is paced for, `None` if it is not.
///
/// A present is paced when the attachment carries a minimum present duration:
/// vsync, a divided interval or the frame cap. Into a window the compositor
/// shows, the display enforces the duration and the present finishes its
/// frame once it reached the screen. Into a hidden, minimised or fully covered
/// window, or any window behind a locked screen, nothing is displayed and so
/// nothing measures the duration: the presenter releases one such present per
/// duration on its own clock ([`attachment::next_unshown_release`]) and the
/// present finishes its frame then. A window that reads visible while its
/// paced presents keep coming back undisplayed
/// ([`attachment::Attachment::displays_nothing`]) is held the same way, but
/// its presents still go to the display, and such a frame finishes when the
/// drawable's presented handler reports; the first one shown ends the hold.
/// A window under a present clock is paced at the clock's period, whatever
/// it shows: the presenter holds each frame to a tick and the frame
/// finishes there. Any other frame finishes with its GPU work.
pub fn pacing(attachment: Option<&attachment::Attachment>) -> Option<Duration> {
    let attachment = attachment?;
    if let Some(clock) = attachment.present_clock() {
        return Duration::try_from_secs_f64(clock.period_secs()).ok();
    }
    let duration = attachment.min_present_duration_sec();
    (duration > 0.0).then(|| Duration::from_secs_f64(duration))
}

/// The pace the presenter holds a present into `att`'s window to itself, `None` if it does not.
///
/// A paced present into an occluded window, or into a visible one whose
/// recent paced presents the display all let go unshown, has nothing on
/// screen to count its duration from, so the presenter keeps it on its own
/// clock. Into a window that displays, the display keeps the pace.
fn own_clock_pace(att: &attachment::Attachment) -> Option<Duration> {
    if att.window_occluded() || att.displays_nothing() {
        pacing(Some(att))
    } else {
        None
    }
}

/// What a submit does about the pending present that reads the back buffer.
#[derive(Debug, PartialEq, Eq)]
enum Decision {
    /// No pending present reads the back buffer.
    Proceed,
    /// Wait for the present with this sequence to commit.
    Wait(u64),
    /// Copy the back buffer into a slot and retarget the present with this sequence.
    Snapshot(u64),
}

/// Which slot a snapshot takes.
#[derive(Debug, PartialEq, Eq)]
enum SlotChoice {
    Free(usize),
    /// Every slot is busy; this one's reader is the oldest.
    Busy(usize),
}

impl Inner {
    /// Keep a committed present's `nextDrawable` wait for the next push to report.
    const fn note_drawable_wait(&mut self, ns: u64) {
        self.unreported_drawable_wait_ns = self.unreported_drawable_wait_ns.saturating_add(ns);
    }
}

impl PresentState {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn present_retired_ptr(&self) -> u64 {
        core::ptr::from_ref(&self.present_retired) as u64
    }

    /// Build a device's presentation state, with no thread yet.
    ///
    /// The thread starts separately, once the record that owns this state
    /// exists, since the thread holds a reference to it.
    ///
    /// # Errors
    ///
    /// The error the hold's kqueue answered: a presenter cannot hold a
    /// present without it.
    pub fn new(gate: Option<PathBuf>, debug: PresentDebugFlags) -> io::Result<Self> {
        let timer = WakeTimer::new()?;
        if let Some(path) = &gate {
            log::info!(
                target: LOG_TARGET,
                "presenter: gated at {} (parks before each drawable while it exists)",
                path.display(),
            );
        }
        let present_occluded = debug.contains(PresentDebugFlags::PRESENT_OCCLUDED);
        if present_occluded {
            log::info!(
                target: LOG_TARGET,
                "presenter: presents into occluded windows too (debug.presentOccluded)",
            );
        }
        Ok(Self {
            inner: Mutex::new(Inner {
                pending: VecDeque::new(),
                committed_present_seq: 0,
                presented_seq: 0,
                flags: PresenterFlags::empty(),
                slots: [const { None }; SNAPSHOT_SLOTS],
                unreported_drawable_wait_ns: 0,
                gate,
            }),
            submit_cv: Condvar::new(),
            presenter_cv: Condvar::new(),
            present_retired: AtomicU64::new(0),
            thread: Mutex::new(None),
            stalled: AtomicBool::new(false),
            present_occluded,
            frame_signal: Arc::new(FrameSignal::new()),
            timer,
            clock: ClockState::new(),
        })
    }

    /// The device's frame-latency signal.
    pub const fn frame_signal(&self) -> &Arc<FrameSignal> {
        &self.frame_signal
    }

    /// Note whether the presenter's current present failed to acquire its drawable.
    ///
    /// See [`note_stall_edge`].
    fn note_stall(&self, stalled: bool) {
        note_stall_edge(&self.stalled, stalled);
    }
}

/// The presented-cadence probe's state, one per device.
///
/// Read and written by the presented handlers Metal runs on its own thread,
/// so both halves are atomics. Per device because the probe reports the
/// interval between consecutive frames of one swap chain: two devices
/// sharing it would report the interleaving of two cadences as one.
pub struct Presented {
    last_ns: AtomicU64,
    typical_ns: AtomicU64,
}

impl Default for Presented {
    fn default() -> Self {
        Self::new()
    }
}

impl Presented {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_ns: AtomicU64::new(0),
            typical_ns: AtomicU64::new(0),
        }
    }

    /// Host time of the previous presented frame, replaced by this one's.
    ///
    /// Zero means unseeded: the first frame of a device has no interval.
    pub fn swap_last(&self, now_ns: u64) -> u64 {
        self.last_ns.swap(now_ns, Ordering::AcqRel)
    }

    /// Exponential running average of the presented interval, ns; 0 = unseeded.
    pub fn typical(&self) -> u64 {
        self.typical_ns.load(Ordering::Relaxed)
    }

    pub fn set_typical(&self, ns: u64) {
        self.typical_ns.store(ns, Ordering::Relaxed);
    }
}

/// Decide for one submit, given what is pending.
///
/// A present-bearing submit waits for every pending present to commit,
/// whether the newest reads the back buffer or a copy: that is the pacing
/// the display sets, and it keeps the queue one deep except behind a
/// barrier. A submit that must not wait, a no-present partial frame or one
/// a barrier hurried, copies the newest pending present's frame if it still
/// reads the back buffer, and proceeds if it does not. The pending packet
/// reading the back buffer is at most one and always the last pushed, since
/// every submit waits for it or retargets it before pushing its own. `STOP`
/// means every packet is about to be dropped, so nothing will read the back
/// buffer.
fn decide(inner: &Inner, present_bearing: bool) -> Decision {
    if inner.flags.contains(PresenterFlags::STOP) {
        return Decision::Proceed;
    }
    let Some(newest) = inner.pending.back() else {
        return Decision::Proceed;
    };
    if present_bearing && !inner.flags.contains(PresenterFlags::HURRY) {
        Decision::Wait(newest.seq)
    } else if newest.slot.is_none() {
        Decision::Snapshot(newest.seq)
    } else {
        Decision::Proceed
    }
}

/// The first free slot, else the one whose reader is oldest.
fn choose_slot(inner: &Inner) -> SlotChoice {
    let committed = inner.committed_present_seq;
    let mut oldest = (0, u64::MAX);
    for (index, slot) in inner.slots.iter().enumerate() {
        match slot {
            Some(slot) if slot.busy(committed) => {
                if slot.reader < oldest.1 {
                    oldest = (index, slot.reader);
                }
            }
            _ => return SlotChoice::Free(index),
        }
    }
    SlotChoice::Busy(oldest.0)
}

/// Start the presenter thread for `record`.
///
/// `false` when the thread cannot start, which leaves the device unable to
/// present; the caller fails the device rather than run one that renders
/// into nothing. The thread holds an `Arc` of the record, so the record
/// outlives it whatever the PE side does with its handle.
pub fn spawn(record: &Arc<DeviceRecord>) -> bool {
    let worker = Arc::clone(record);
    let queue = record.queue();
    let spawned = crate::scheduling::spawn("mtld3d-present", ThreadClass::Frame, move || {
        presenter_main(&worker, queue);
    });
    let handle = match spawned {
        Ok(handle) => handle,
        Err(error) => {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "presenter: cannot start the presenter thread for queue {:#x} ({error}); \
                 the device is refused",
                queue.raw(),
            );
            return false;
        }
    };
    *record
        .present()
        .thread
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(handle);
    true
}

/// Stop the presenter thread and join it: drop every packet, wake every waiter.
///
/// Runs before the queue is released, and after the PE side has drained its
/// submit thread and waited for presentation to go idle, so the stop finds
/// nothing pending in the ordinary case; a packet it does find is dropped
/// with a warning. A thread inside `nextDrawable` is joined once that call
/// returns, within the layer's timeout. The show thread is stopped and
/// joined after the presenter, which is what queues frames for it.
pub fn stop_and_join(state: &PresentState) {
    // Nothing presents from here on, so no frame waiting on the latency
    // bound will finish; the wait ends with the queue.
    state.frame_signal.end();
    state.lock().flags.insert(PresenterFlags::STOP);
    state.presenter_cv.notify_all();
    state.submit_cv.notify_all();
    state.timer.wake();
    let handle = state
        .thread
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    if let Some(handle) = handle
        && handle.join().is_err()
    {
        log::error!(target: LOG_TARGET, "presenter: the presenter thread panicked");
    }
    clock::stop_and_join(&state.clock);
}

/// Set or clear the hurry level for `queue`.
///
/// Each change is logged at debug level on the present target, so a test can
/// read which policy a barrier left behind.
pub fn set_wait_policy(state: &PresentState, policy: PresentWaitPolicy) {
    log::debug!(
        target: super::command::PRESENT_LOG_TARGET,
        "presenter {:p}: wait policy {policy:?}",
        core::ptr::from_ref(state)
    );
    {
        let mut inner = state.lock();
        match policy {
            PresentWaitPolicy::WaitForCommit => inner.flags.remove(PresenterFlags::HURRY),
            PresentWaitPolicy::SnapshotPending => inner.flags.insert(PresenterFlags::HURRY),
        }
    }
    state.submit_cv.notify_all();
}

/// Wait until every queued present has committed or dropped, and the last one retired.
///
/// The caller has drained its submit thread, so no packet is pushed
/// meanwhile and the wait ends. The retirement wait runs outside the lock,
/// against the present counter and with no failed-submit sink: a present the
/// GPU killed is logged by its completion handler and never marks the frame's
/// uploads as failed. It targets the last present buffer the presenter
/// committed, not the last packet it consumed: a dropped packet has no
/// buffer, so its sequence never retires and must not be waited for, and a
/// drop behind a committed present must not stand in for that present's
/// retirement either. A clocked frame the presenter holds to its tick counts
/// as queued ([`PresenterFlags::HOLD`]): the drain ends its hold, and the
/// wait returns once its mark resolved. The show thread's untaken frames are
/// dropped and the frame it shows is waited for ([`clock::settle`]).
pub fn wait_for_present_idle(record: &DeviceRecord) {
    let state = record.present();
    let presented = {
        let mut inner = state.lock();
        inner.flags.insert(PresenterFlags::DRAIN);
        state.presenter_cv.notify_all();
        state.timer.wake();
        inner = state
            .submit_cv
            .wait_while(inner, |inner| {
                let busy = !inner.pending.is_empty() || inner.flags.contains(PresenterFlags::HOLD);
                busy && !inner.flags.contains(PresenterFlags::STOP)
            })
            .unwrap_or_else(PoisonError::into_inner);
        inner.flags.remove(PresenterFlags::DRAIN);
        let presented = inner.presented_seq;
        drop(inner);
        presented
    };
    clock::settle(&state.clock, None);
    command::wait_for_gpu_retire(
        record.pending(),
        presented,
        state.present_retired_ptr(),
        0,
        0,
    );
}

/// Hand a frame's presentation to the presenter; returns the drawable waits not yet reported.
///
/// Those are the waits of the presents committed since the previous push,
/// which is what the perf grid reports for the submit that hands the next
/// one over. Taking them here reports each wait once.
pub fn push(state: &PresentState, packet: PresentPacket) -> u64 {
    let mut inner = state.lock();
    let waits = core::mem::take(&mut inner.unreported_drawable_wait_ns);
    if inner.flags.contains(PresenterFlags::STOP) {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "presenter: a frame was pushed after the queue's presenter stopped; it is not presented",
        );
        drop_packet(&mut inner, packet);
        return waits;
    }
    inner.pending.push_back(packet);
    drop(inner);
    state.presenter_cv.notify_one();
    waits
}

/// Make the pending present and this submit's render work compatible.
///
/// Called after the frame's buffers are encoded and before they commit.
/// Waits for the pending present to commit, or copies its source into a slot
/// and retargets it, as the module doc says; `params.present_wait_ns` takes
/// the wait and `params.snapshot_flags` says whether a copy was made and
/// whether it had to wait for a slot.
pub fn resolve_present_conflict(
    state: &PresentState,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    params: &mut super::submission::SubmissionOutcome,
    present_bearing: bool,
) {
    let mut inner = state.lock();
    loop {
        match decide(&inner, present_bearing) {
            Decision::Proceed => break,
            Decision::Wait(seq) => {
                mtld3d_shared::crumb!("submit:presentwait", seq);
                let _wait = NanosSetTimer::start(&raw mut params.present_wait_ns);
                inner = state
                    .submit_cv
                    .wait_while(inner, |inner| {
                        inner.committed_present_seq < seq
                            && !inner
                                .flags
                                .intersects(PresenterFlags::HURRY | PresenterFlags::STOP)
                    })
                    .unwrap_or_else(PoisonError::into_inner);
            }
            Decision::Snapshot(seq) => match choose_slot(&inner) {
                SlotChoice::Busy(index) => {
                    let reader = inner.slots[index].as_ref().map_or(0, |slot| slot.reader);
                    params.snapshot_flags.insert(SnapshotFlags::SLOT_WAITED);
                    mtld3d_shared::log_once_warn!(
                        target: LOG_TARGET,
                        "presenter: every snapshot slot holds a present still waiting for its \
                         drawable; this submit waits for the oldest to commit",
                    );
                    inner = state
                        .submit_cv
                        .wait_while(inner, |inner| {
                            inner.committed_present_seq < reader
                                && !inner.flags.contains(PresenterFlags::STOP)
                        })
                        .unwrap_or_else(PoisonError::into_inner);
                }
                SlotChoice::Free(index) => {
                    if snapshot_into(&mut inner, index, seq, queue) {
                        params.snapshot_flags.insert(SnapshotFlags::TAKEN);
                        break;
                    }
                    mtld3d_shared::log_once_warn!(
                        target: LOG_TARGET,
                        "presenter: no snapshot could be taken; this submit waits for the \
                         pending present to commit instead",
                    );
                    inner = state
                        .submit_cv
                        .wait_while(inner, |inner| {
                            inner.committed_present_seq < seq
                                && !inner.flags.contains(PresenterFlags::STOP)
                        })
                        .unwrap_or_else(PoisonError::into_inner);
                }
            },
        }
    }
}

/// Copy the pending present's source into slot `index` and retarget the packet.
///
/// The copy rides a command buffer of its own, committed here, ahead of the
/// caller's render work on the same queue. `false` when the slot cannot be
/// allocated or the buffer cannot be created; nothing is retargeted then.
fn snapshot_into(
    inner: &mut Inner,
    index: usize,
    seq: u64,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
) -> bool {
    let Some(source) = inner
        .pending
        .iter()
        .find(|packet| packet.seq == seq)
        .and_then(|packet| packet.source.into_retained())
    else {
        return false;
    };
    let width = u32::try_from(source.width()).expect("a texture width fits u32");
    let height = u32::try_from(source.height()).expect("a texture height fits u32");
    let format = source.pixelFormat();
    let fits = inner.slots[index]
        .as_ref()
        .is_some_and(|slot| slot.matches(width, height, format));
    if !fits {
        let Some(wire_format) = texture::wire_pixel_format(format) else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "presenter: {format:?} is not a format a snapshot slot can take",
            );
            return false;
        };
        let device = queue.device();
        let Some(handle) = texture::create_upscale_target(
            &device,
            width,
            height,
            wire_format,
            "mtld3d-snapshot-slot",
        ) else {
            return false;
        };
        if let Some(slot_texture) = handle.into_retained() {
            let label =
                objc2_foundation::NSString::from_str(&format!("mtld3d-snapshot-slot-{index}"));
            slot_texture.setLabel(Some(&label));
        }
        // A replaced slot's texture stays alive in the buffers that encoded it.
        inner.slots[index] = Some(Slot {
            texture: handle,
            width,
            height,
            format,
            reader: 0,
        });
    }
    let Some(slot_texture) = inner.slots[index]
        .as_ref()
        .and_then(|slot| slot.texture.into_retained())
    else {
        return false;
    };
    let Some(cb) = diagnostics::command_buffer(queue) else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "presenter: commandBuffer() returned nil for a snapshot",
        );
        return false;
    };
    let label = objc2_foundation::NSString::from_str(&format!("mtld3d-snapshot-{seq:#x}"));
    cb.setLabel(Some(&label));
    let Some(blit) = cb.blitCommandEncoder() else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "presenter: blitCommandEncoder() returned nil for a snapshot",
        );
        return false;
    };
    let blit_label = objc2_foundation::NSString::from_str("mtld3d-snapshot-blit");
    blit.setLabel(Some(&blit_label));
    let origin = MTLOrigin { x: 0, y: 0, z: 0 };
    let size = MTLSize {
        width: source.width(),
        height: source.height(),
        depth: 1,
    };
    // SAFETY: objc2 typed binding; both textures are live, same format and
    // extent, and the region is their whole level 0.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            &source, 0, 0, origin, size, &slot_texture, 0, 0, origin,
        );
    }
    blit.endEncoding();
    mtld3d_shared::crumb!("submit:snapshot", seq, index as u64);
    cb.commit();
    if let Some(packet) = inner.pending.iter_mut().find(|packet| packet.seq == seq) {
        packet.slot = Some(index);
    }
    if let Some(slot) = inner.slots[index].as_mut() {
        slot.reader = seq;
    }
    true
}

/// Consume a packet that presents nothing.
///
/// Marks it committed so a submit waiting for it goes on and a slot it read
/// frees. The retirement counter stays where it is: no present buffer
/// carries this sequence, and advancing the counter past a committed
/// present still on the GPU would end an idle wait early.
fn drop_packet(inner: &mut Inner, packet: PresentPacket) {
    inner.committed_present_seq = inner.committed_present_seq.max(packet.seq);
    drop(packet);
}

/// Drop the front packet, which the caller peeked as `seq`.
fn drop_front(state: &PresentState, seq: u64) {
    {
        let mut inner = state.lock();
        if let Some(packet) = inner.pending.pop_front() {
            debug_assert_eq!(packet.seq, seq, "only the presenter pops");
            drop_packet(&mut inner, packet);
        }
    }
    state.submit_cv.notify_all();
}

/// Drop the front packet because no drawable came, and release the rest.
///
/// A drawable that did not come means the drawables already committed may
/// not be shown either until that ends, so every paced present still owed is
/// resolved with this one: a `Present` waiting on one of them goes on, as the
/// frames do.
fn drop_unshown(state: &PresentState, seq: u64) {
    drop_front(state, seq);
    state.frame_signal.release_paced();
}

/// Drop the front packet because its window is occluded, and release the presents before it.
///
/// The drawables committed while the window was shown may not be shown
/// until it is again, so the paced presents at or below `seq` are resolved.
/// The ones behind it stay owed: each is held to its window's pace when the
/// presenter reaches it, which is what keeps the frame-latency bound pacing
/// the game.
fn drop_occluded(state: &PresentState, seq: u64) {
    drop_front(state, seq);
    state.frame_signal.release_paced_through(seq);
}

/// Park the presenter until `at`; `false` when the queue stopped meanwhile.
///
/// Waits on the state's kqueue timer ([`WakeTimer`]), which a stop and an
/// idle wait wake: a stop ends the hold, and an idle wait releases the
/// present at once, so neither sits out a slow frame cap or a slow clock;
/// the idle wait keeps `DRAIN` set until the held present is done, whether
/// its packet is still queued or a clocked one was taken out
/// ([`PresenterFlags::HOLD`]). The flags are read under the lock before each
/// wait, and a wake-up set after that read is still pending when the wait
/// starts, so none is lost.
fn hold_until(state: &PresentState, at: Instant) -> bool {
    loop {
        let flags = state.lock().flags;
        if flags.contains(PresenterFlags::STOP) {
            return false;
        }
        if flags.contains(PresenterFlags::DRAIN) || at <= Instant::now() {
            return true;
        }
        state.timer.wait_until(at);
    }
}

/// The presenter thread's body.
fn presenter_main(record: &Arc<DeviceRecord>, queue: MetalHandle<MTLCommandQueueKind>) {
    let Some(queue) = queue.into_retained() else {
        log::error!(target: LOG_TARGET, "presenter: queue retain failed (handle={queue:#x})");
        return;
    };
    while objc2::rc::autoreleasepool(|_| present_frame(record, &queue)) {}
}

/// One presenter iteration: take the front packet through to its commit.
///
/// `false` once the state is stopped and every packet dropped.
fn present_frame(record: &Arc<DeviceRecord>, queue: &ProtocolObject<dyn MTLCommandQueue>) -> bool {
    let state = record.present();
    let (seq, layer, source_size, ready_at, view, gate) = {
        let inner = state.lock();
        let mut inner = state
            .presenter_cv
            .wait_while(inner, |inner| {
                inner.pending.is_empty() && !inner.flags.contains(PresenterFlags::STOP)
            })
            .unwrap_or_else(PoisonError::into_inner);
        if inner.flags.contains(PresenterFlags::STOP) {
            if !inner.pending.is_empty() {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "presenter: stopped with {} present(s) still queued; they are dropped",
                    inner.pending.len(),
                );
            }
            while let Some(packet) = inner.pending.pop_front() {
                drop_packet(&mut inner, packet);
            }
            state.submit_cv.notify_all();
            return false;
        }
        let packet = inner.pending.front().expect("the wait ended on a packet");
        (
            packet.seq,
            packet.layer,
            packet.source_size,
            packet.ready_at,
            packet.view,
            inner.gate.clone(),
        )
    };
    if let Some(gate) = gate {
        while gate.exists() {
            if state.lock().flags.contains(PresenterFlags::STOP) {
                return true;
            }
            thread::sleep(GATE_POLL);
        }
    }
    let attachment = attachment::find(view);
    if attachment.is_none() {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "presenter: view {view:#x} has no attachment record; presenting as not \
             occluded, headroom 1.0, unthrottled, shader route",
        );
    }
    if let Some(att) = attachment.as_ref() {
        if let Some(present_clock) = att.present_clock() {
            present_clocked(record, queue, att, present_clock, seq);
            return true;
        }
        clock::settle(&state.clock, Some(att));
    }
    // Nothing of an occluded window is displayed, nor of a visible one whose
    // paced presents keep coming back undisplayed, so nothing enforces their
    // present's minimum duration: the presenter holds the present to it.
    if let Some(att) = attachment.as_deref()
        && let Some(duration) = own_clock_pace(att)
        && !hold_until(state, att.unshown_release_at(ready_at, duration))
    {
        return true;
    }
    // Read again after the hold: a window shown meanwhile takes this present.
    if let Some(att) = attachment.as_ref().filter(|att| att.window_occluded())
        && !state.present_occluded
    {
        // Window fully occluded: the compositor is not recycling drawables,
        // so `nextDrawable` would block its full timeout for nothing that
        // reaches the screen. The render work committed already; the frame
        // is simply not shown. `debug.presentOccluded` presents anyway, so
        // the test suite, whose windows stay hidden, runs this path.
        mtld3d_shared::crumb!("present:occluded-skip", layer.raw());
        // The skipped present still counts towards the reconciliation that
        // re-reads the view's window: Wine may have moved the view out of
        // the occluded window into a shown one. No lock is held here.
        attachment::count_present(att);
        drop_occluded(state, seq);
        return true;
    }
    let Some((layer, _)) = retain_and_size(layer, attachment.as_ref(), source_size) else {
        drop_front(state, seq);
        return true;
    };
    mtld3d_shared::crumb!("present:nextdraw", seq);
    let mut drawable_wait_ns: u64 = 0;
    let drawable = {
        let _wait = NanosSetTimer::start(&raw mut drawable_wait_ns);
        layer.nextDrawable()
    };
    // A nil drawable means `nextDrawable` exhausted its timeout; self-dump
    // the ring on the onset and on recovery so an intermittent stall is
    // captured in the log without manual timing.
    state.note_stall(drawable.is_none());
    let Some(drawable) = drawable else {
        // Visible, yet no drawable within the timeout: a rare compositor
        // stall, or an occlusion signal that has not propagated yet. The
        // frame is dropped; its render work is committed already.
        mtld3d_shared::crumb!("present:nodrawable", seq, drawable_wait_ns);
        drop_unshown(state, seq);
        return true;
    };

    let mut inner = state.lock();
    let Ok((source, cb)) = present_inputs(&inner, queue, seq) else {
        pop_and_drop(&mut inner, state);
        return true;
    };
    let paced = command::encode_present(
        &cb,
        &drawable,
        &PresentEncode {
            record,
            attachment: attachment.as_ref(),
            source: &source,
            seq,
            drawable_wait_ns,
        },
    );
    // A present that waits for the display finishes its frame once it is on
    // screen: its mark moves into the drawable's presented handler, which
    // also tells the window's record whether the display showed it. Any
    // other mark stays on the packet and resolves when the packet drops below.
    if paced {
        let mark = inner
            .pending
            .front_mut()
            .and_then(|packet| packet.mark.take());
        resolve_when_presented(&drawable, mark, attachment);
    }
    super::upscale::retire_evicted(&cb, record.upscale());
    commit_present(record, &cb, seq);
    let packet = pop_front(&mut inner, seq, true);
    inner.note_drawable_wait(drawable_wait_ns);
    drop(inner);
    state.submit_cv.notify_all();
    drop(packet);
    true
}

/// Dump the recent crumb ring on each edge of one thread's stall condition, kept in `edge`.
///
/// An intermittent present stall then self-documents in the log with no
/// manual timing. `stalled` is whether the thread's current present failed
/// to acquire its drawable; the ring is written when that flips in either
/// direction, so the rising edge captures the lead-up and the falling edge
/// the whole episode.
fn note_stall_edge(edge: &AtomicBool, stalled: bool) {
    if edge.swap(stalled, Ordering::Relaxed) != stalled {
        mtld3d_shared::crumb::dump_recent(512);
    }
}

/// Retain a present's layer and size its drawable for the screen under `attachment`'s window.
///
/// `None` when the layer cannot be retained. The sizes are `None` when the
/// layer has no bounds to size the drawable from. For a direct present,
/// whose `nextDrawable` follows on this thread.
fn retain_and_size(
    layer: MetalHandle<CAMetalLayerKind>,
    attachment: Option<&Arc<attachment::Attachment>>,
    source_size: (u32, u32),
) -> Option<(Retained<CAMetalLayer>, Option<DrawableSizes>)> {
    // Re-point the drawable at the layer's backing store before acquiring
    // one. A window resize changes the layer under us and `drawableSize`
    // does not follow on its own, so without this the frames between the
    // resize and the guest's own reaction would be composited at the old
    // size, which means rescaled. In a scaled display mode it is capped at
    // the panel's pixels, once the main thread has published them.
    let (layer, sizes) = retain_and_measure(layer, attachment, source_size)?;
    if let Some(sizes) = sizes.as_ref() {
        super::layer::apply_drawable_size(&layer, sizes.drawable);
    }
    Some((layer, sizes))
}

/// Retain a present's layer and read the drawable size it asks for, without writing it.
///
/// As [`retain_and_size`], with getters only: a clocked present's drawable
/// is sized by the show thread before its own `nextDrawable`
/// (`clock::show`), since `setDrawableSize:` with a new size waits while
/// that thread is inside `nextDrawable` on the layer. A cap at the panel is
/// logged when it starts or ends.
fn retain_and_measure(
    layer: MetalHandle<CAMetalLayerKind>,
    attachment: Option<&Arc<attachment::Attachment>>,
    source_size: (u32, u32),
) -> Option<(Retained<CAMetalLayer>, Option<DrawableSizes>)> {
    let layer = IntoRetainedLayer::into_retained(layer)?;
    let screen = attachment.map_or(ScreenPixels::UNKNOWN, |att| att.screen_pixels());
    let sizes = super::layer::drawable_sizes(&layer, &screen, Some(source_size));
    if let (Some(att), Some(sizes)) = (attachment, sizes.as_ref()) {
        log_drawable_cap(att, sizes, &screen);
    }
    Some((layer, sizes))
}

/// A present's source texture and the command buffer its pass is encoded into.
type PresentInputs = (
    Retained<ProtocolObject<dyn MTLTexture>>,
    Retained<ProtocolObject<dyn MTLCommandBuffer>>,
);

/// The front packet's texture and a labelled command buffer for its present.
///
/// Under the caller's lock, which keeps a snapshot from retargeting the
/// packet meanwhile. `Err` names what could not be had, logged once.
fn present_inputs(
    inner: &Inner,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    seq: u64,
) -> Result<PresentInputs, &'static str> {
    let packet = inner.pending.front().ok_or("drop-gone")?;
    debug_assert_eq!(packet.seq, seq, "only the presenter pops");
    let source_handle = packet.slot.map_or(packet.source, |index| {
        inner.slots[index]
            .as_ref()
            .map_or(MetalHandle::NULL, |slot| slot.texture)
    });
    let Some(source) = source_handle.into_retained() else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "presenter: the frame's texture could not be retained; the frame is not presented",
        );
        return Err("drop-source");
    };
    let Some(cb) = diagnostics::command_buffer(queue) else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "presenter: commandBuffer() returned nil; the frame is not presented",
        );
        return Err("drop-buffer");
    };
    let label = objc2_foundation::NSString::from_str(&format!("mtld3d-present-{seq:#x}"));
    cb.setLabel(Some(&label));
    Ok((source, cb))
}

/// Take the front packet `seq` out of the queue: its present buffer committed when `committed`.
///
/// A packet consumed either way frees the submit that waits for it; only a
/// committed one is what an idle wait retires.
fn pop_front(inner: &mut Inner, seq: u64, committed: bool) -> Option<PresentPacket> {
    let packet = inner.pending.pop_front();
    debug_assert!(
        packet.as_ref().is_none_or(|packet| packet.seq == seq),
        "only the presenter pops"
    );
    inner.committed_present_seq = inner.committed_present_seq.max(seq);
    if committed {
        inner.presented_seq = seq;
    }
    packet
}

/// One present into a window under a present clock: the pass into a ring slot, then the hold.
///
/// The frame takes its tick from the window's schedule. Into an occluded
/// window it is held to the tick and dropped, as an unshown present is held
/// to its pace. A frame the display has no refresh for is dropped by the
/// rate rule ([`clock::rate_rule`]) before it claims a slot. Otherwise the
/// present pass writes a ring slot of the
/// drawable's size and format, its buffer commits as a present's does, and
/// the show thread gets the frame. Shown or dropped, the frame then ends in
/// [`release_at_tick`], so its `Present` returns on the clock either way, and
/// it is counted once towards the window's reconciliation: by the pass, or
/// here when there is none. The presenter never waits for a drawable or a
/// slot here.
fn present_clocked(
    record: &Arc<DeviceRecord>,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    att: &Arc<attachment::Attachment>,
    present_clock: PresentClock,
    seq: u64,
) {
    let state = record.present();
    let Some((layer, source_size, ready_at)) = state
        .lock()
        .pending
        .front()
        .map(|packet| (packet.layer, packet.source_size, packet.ready_at))
    else {
        return;
    };
    let tick = att.clock_tick(present_clock, ready_at);
    let prepared = if att.window_occluded() && !state.present_occluded {
        mtld3d_shared::crumb!("present:occluded-skip", layer.raw());
        Err("drop-occluded")
    } else {
        match retain_and_measure(layer, Some(att), source_size) {
            None => Err("drop-layer"),
            Some((_, None)) => Err("drop-size"),
            Some((layer, Some(sizes))) => Ok((layer, sizes.drawable)),
        }
    };
    let outcome = prepared.and_then(|(layer, size)| {
        clock::rate_rule(att, present_clock, tick)?;
        let (slot, target) = clock::claim(
            &state.clock,
            att,
            size,
            layer.pixelFormat(),
            &queue.device(),
        )?;
        let inner = state.lock();
        if let Err(outcome) = pass_into_slot(record, queue, &inner, att, &target, seq) {
            drop(inner);
            clock::free_slot(&state.clock, att, slot);
            return Err(outcome);
        }
        drop(inner);
        let source = (
            usize::try_from(source_size.0).expect("a u32 fits usize"),
            usize::try_from(source_size.1).expect("a u32 fits usize"),
        );
        // Queued before `release_at_tick` takes the packet out, so an idle
        // wait, which waits for the presenter's queue to empty, finds the
        // frame in one queue or the other.
        clock::queue_frame(
            record,
            ClockFrame::new(
                seq,
                Arc::clone(att),
                layer,
                slot,
                tick,
                present_clock,
                source,
            ),
        );
        Ok(())
    });
    let counted = outcome.is_ok();
    release_at_tick(state, seq, tick, outcome);
    if !counted {
        attachment::count_present(att);
    }
}

/// Write the front packet's present pass into the ring texture `target` of `att` and commit it.
///
/// Under the caller's lock, as a direct present encodes and commits; the
/// slot is claimed before it, so its texture is made with no lock held.
/// `Err` names why there is no pass.
fn pass_into_slot(
    record: &Arc<DeviceRecord>,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    inner: &Inner,
    att: &Arc<attachment::Attachment>,
    target: &ProtocolObject<dyn MTLTexture>,
    seq: u64,
) -> Result<(), &'static str> {
    let (source, cb) = present_inputs(inner, queue, seq)?;
    command::encode_present_into(
        &cb,
        target,
        &PresentEncode {
            record,
            attachment: Some(att),
            source: &source,
            seq,
            drawable_wait_ns: 0,
        },
    );
    super::upscale::retire_evicted(&cb, record.upscale());
    commit_present(record, &cb, seq);
    Ok(())
}

/// End a clocked frame: take its packet out, hold to its tick, then resolve its mark.
///
/// `outcome` is `Ok` when its pass committed, else why it is dropped; the
/// trace names it. The packet leaves the queue before the hold, so a submit
/// waiting for it goes on, and the mark leaves with it, in the same critical
/// section that sets [`PresenterFlags::HOLD`]: that flag keeps an idle wait
/// waiting until the mark resolved, and that wait's `DRAIN` ends the hold at
/// once, as it ends any hold.
fn release_at_tick(
    state: &PresentState,
    seq: u64,
    tick: Instant,
    outcome: Result<(), &'static str>,
) {
    let mut inner = state.lock();
    let mark = inner
        .pending
        .front_mut()
        .and_then(|packet| packet.mark.take());
    let packet = pop_front(&mut inner, seq, outcome.is_ok());
    inner.flags.insert(PresenterFlags::HOLD);
    drop(inner);
    state.submit_cv.notify_all();
    let ahead = packet.as_ref().map_or(Duration::ZERO, |packet| {
        tick.saturating_duration_since(packet.ready_at)
    });
    drop(packet);
    if hold_until(state, tick) {
        clock::trace_release(seq, tick, ahead, outcome);
    }
    drop(mark);
    state.lock().flags.remove(PresenterFlags::HOLD);
    state.submit_cv.notify_all();
}

/// Commit a present buffer registered for the retirement waits, with its completion handler.
///
/// The handler records the buffer's GPU time, names a failure for the log
/// once, and retires the present counter.
fn commit_present(record: &Arc<DeviceRecord>, cb: &ProtocolObject<dyn MTLCommandBuffer>, seq: u64) {
    let state = record.present();
    let present_ptr = state.present_retired_ptr();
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
            owner.gpu_time().record(CommandBufferRole::Present, cb);
            // The completion and failure records are `retire_finished`'s,
            // once per buffer; this names the failure for the log once.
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
    command::commit_registered(record.pending(), cb, present_ptr, seq);
}

/// Resolve `mark` when `drawable` reaches the screen, or when Metal lets go of the handler.
///
/// The handler runs once Metal has shown or skipped the drawable. A handler
/// Metal releases without calling it drops the mark, which resolves it too,
/// so the frame stays unfinished no longer than the drawable lives. It also
/// counts the present on `attachment` while the window reads visible,
/// displayed when its `presentedTime` is not 0, which is how a visible window
/// that shows nothing comes to be paced like an occluded one
/// ([`attachment::Attachment::displays_nothing`]).
fn resolve_when_presented(
    drawable: &ProtocolObject<dyn CAMetalDrawable>,
    mark: Option<PacedMark>,
    attachment: Option<Arc<attachment::Attachment>>,
) {
    let handler = RcBlock::new(
        move |drawable: core::ptr::NonNull<ProtocolObject<dyn MTLDrawable>>| {
            // A window that reads occluded displays nothing by design and is
            // held for that already; only a visible one's presents count.
            if let Some(att) = attachment.as_deref().filter(|att| !att.window_occluded()) {
                // SAFETY: Metal invokes the block with the presented
                // drawable; the pointer is valid for the handler's duration.
                let displayed = unsafe { drawable.as_ref() }.presentedTime() > 0.0;
                count_paced_present(att, displayed);
            }
            if let Some(mark) = &mark {
                mark.resolve();
            }
        },
    );
    // SAFETY: objc2 typed binding; Metal copies (retains) the block on
    // registration, so the local `handler` may drop when this returns.
    unsafe { drawable.addPresentedHandler(RcBlock::as_ptr(&handler)) };
}

/// Count one paced present on `att`, and log when the window starts or stops displaying nothing.
fn count_paced_present(att: &attachment::Attachment, displayed: bool) {
    match att.note_paced_present(displayed) {
        Some(true) => {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "presenter: window {:#x} reads visible, yet its last {} paced presents were not \
                 displayed; its presents are held to their duration on the presenter's clock \
                 until one is",
                att.hwnd(),
                attachment::UNDISPLAYED_PACED_LIMIT,
            );
            log::debug!(
                target: LOG_TARGET,
                "presenter: window {:#x} displays nothing; paced on the presenter's clock",
                att.hwnd(),
            );
        }
        Some(false) => log::debug!(
            target: LOG_TARGET,
            "presenter: window {:#x} displays its presents again",
            att.hwnd(),
        ),
        None => {}
    }
}

/// Log when the drawable of `att`'s layer starts or stops being capped at the panel.
fn log_drawable_cap(att: &attachment::Attachment, sizes: &DrawableSizes, screen: &ScreenPixels) {
    let capped = sizes.drawable != sizes.natural;
    if !att.note_drawable_capped(capped) {
        return;
    }
    let ((natural_w, natural_h), (drawable_w, drawable_h)) = (sizes.natural, sizes.drawable);
    let (panel, backing) = (
        screen.panel.unwrap_or_default(),
        sizes.backing.unwrap_or_default(),
    );
    let what = if capped {
        "capped at the panel"
    } else {
        "back at the layer's size"
    };
    log::info!(
        target: LOG_TARGET,
        "presenter: window {:#x} drawable {what}, {natural_w}x{natural_h} -> \
         {drawable_w}x{drawable_h} (panel {}x{}, screen backing {}x{})",
        att.hwnd(),
        panel.0,
        panel.1,
        backing.0,
        backing.1,
    );
}

/// Pop the front packet under the caller's lock and consume it unpresented.
fn pop_and_drop(inner: &mut MutexGuard<'_, Inner>, state: &PresentState) {
    if let Some(packet) = inner.pending.pop_front() {
        drop_packet(inner, packet);
    }
    state.submit_cv.notify_all();
}

#[cfg(test)]
mod tests;
