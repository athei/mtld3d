//! The present clock's frame ring and show thread.
//!
//! A window under a present clock (`present.clock`) has each frame's present
//! pass written into a texture of its ring rather than into a drawable, so
//! the presenter never waits in `nextDrawable` for a clocked frame: it hands
//! the frame to the show thread and holds it to its tick, where its `Present`
//! returns. The presenter makes no `CAMetalLayer` setter call for a clocked
//! frame either. The show thread sizes the frame's own layer's drawable to
//! the frame's slot, acquires a drawable on it, copies the ring texture onto
//! it and presents it at the tick plus a headroom, on the queue the pass was
//! committed on, so the queue orders the copy after the pass.
//!
//! The ring is this device's on the window, kept on its attachment record
//! ([`crate::metal::macdrv::attachment::clock_ring`]), so every pass into it
//! and every copy out of it is committed on this device's queue. A slot is
//! queued from the presenter's claim until the show thread takes the frame,
//! and showing until the copy out of it is committed. The presenter never
//! waits for a slot: when none is free, the window's oldest frame not yet
//! taken gives way. That is the one place a frame is dropped for being
//! behind; the show thread shows every frame it takes, however late.
//!
//! Lock order: this state's `inner`, then a window's rings; the presenter's
//! `inner` is above both. This device's ring changes only under this
//! state's `inner`, so a wait on its condition variable sees every change.
//! None is held across `setDrawableSize:`, `nextDrawable`, a texture's
//! creation or a GPU wait.

use core::sync::atomic::{AtomicBool, Ordering};
use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak},
    thread::{self, JoinHandle},
    time::Instant,
};

use block2::RcBlock;
use mtld3d_shared::{
    mtl_handle::{CAMetalLayerKind, MTLCommandQueueKind, MetalHandle},
    perf::NanosSetTimer,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLDevice, MTLPixelFormat, MTLTexture};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};

use crate::{
    LOG_TARGET,
    metal::{
        command::{self, diagnostics},
        handle::{IntoRetained, IntoRetainedLayer, ReleaseRetain},
        layer::{
            PresentClock, apply_drawable_size, host_clock_now, host_seconds_at, host_seconds_to_ns,
        },
        letterbox::PresentTarget,
        macdrv::attachment::{
            Attachment,
            clock_ring::{ClockRing, SlotTexture, SlotUse},
        },
        record::DeviceRecord,
    },
    scheduling::ThreadClass,
};

#[cfg(feature = "presentation-pacer")]
pub mod presentation_pacer;

/// A claimed ring slot and its texture, retained for the pass that writes it.
pub type ClaimedSlot = (usize, Retained<ProtocolObject<dyn MTLTexture>>);

/// Rings taken off their windows, each with its window, to be dropped with no lock held.
type TakenRings = Vec<(Arc<Attachment>, Option<ClockRing>)>;

/// The show thread's state, one per presenter.
pub struct ClockState {
    inner: Mutex<ClockInner>,
    /// Woken when a frame is queued, a slot frees, a copy completes, or the state stops.
    changed: Condvar,
    /// The show thread, started with the first clocked frame.
    thread: Mutex<Option<JoinHandle<()>>>,
    /// Whether the show thread's last drawable acquisition failed, for the stall dump.
    ///
    /// The show thread's own edge, apart from the presenter's, so a device
    /// with a clocked and a direct window does not clear the edge the other
    /// thread set and swallow its dump.
    stalled: AtomicBool,
    /// Whether this device may have a ring on a window, so a present off the clock skips the lock.
    ///
    /// Set by a claim, cleared when a leave takes the device's last ring.
    /// Both run on the presenter thread, which alone reads it ([`settle`]).
    has_rings: AtomicBool,
}

/// A frame released on the clock, from the presenter's claim to the show thread's copy.
///
/// Carries its own attachment and a retain on its own layer, so the copy
/// lands in the drawable of the window the frame was rendered for.
pub struct ClockFrame {
    seq: u64,
    att: Arc<Attachment>,
    layer: MetalHandle<CAMetalLayerKind>,
    slot: usize,
    tick: Instant,
    /// `tick` on the host clock, read once so every call to the pacer names the frame alike.
    #[cfg(feature = "presentation-pacer")]
    tick_ns: u64,
    clock: PresentClock,
    /// The width and height of the frame's source, for the drawable's log line.
    source: (usize, usize),
}

struct ClockInner {
    /// Frames for the show thread, oldest first.
    queue: VecDeque<ClockFrame>,
    /// Slots of every ring that are showing.
    showing: usize,
    /// Copies committed whose command buffer has not completed, for the idle wait.
    copies: usize,
    /// The windows this device has a ring on, so a stop takes the rings away.
    windows: Vec<Weak<Attachment>>,
    /// The pacer of each window in `windows`.
    #[cfg(feature = "presentation-pacer")]
    pacers: presentation_pacer::Pacers,
    stop: bool,
}

impl ClockState {
    pub const fn new() -> Self {
        Self {
            inner: Mutex::new(ClockInner {
                queue: VecDeque::new(),
                showing: 0,
                copies: 0,
                windows: Vec::new(),
                #[cfg(feature = "presentation-pacer")]
                pacers: presentation_pacer::Pacers::new(),
                stop: false,
            }),
            changed: Condvar::new(),
            thread: Mutex::new(None),
            stalled: AtomicBool::new(false),
            has_rings: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> MutexGuard<'_, ClockInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Count a copy's command buffer completed and wake the idle wait.
    fn copy_completed(&self) {
        let mut inner = self.lock();
        inner.copies = inner.copies.saturating_sub(1);
        drop(inner);
        self.changed.notify_all();
    }
}

impl Default for ClockState {
    fn default() -> Self {
        Self::new()
    }
}

impl ClockFrame {
    /// Take ownership of one retain on `layer` for the frame's lifetime.
    pub fn new(
        seq: u64,
        att: Arc<Attachment>,
        layer: Retained<CAMetalLayer>,
        slot: usize,
        tick: Instant,
        clock: PresentClock,
        source: (usize, usize),
    ) -> Self {
        // SAFETY: `Retained::into_raw` transfers the retain into the raw
        // address; the handle carries it until `Drop` releases it.
        let layer =
            unsafe { MetalHandle::<CAMetalLayerKind>::new(Retained::into_raw(layer) as u64) };
        Self {
            seq,
            att,
            layer,
            slot,
            tick,
            #[cfg(feature = "presentation-pacer")]
            tick_ns: presentation_pacer::host_ns(tick),
            clock,
            source,
        }
    }
}

impl Drop for ClockFrame {
    fn drop(&mut self) {
        // SAFETY: the handle holds the retain `new` took and no copy of it
        // outlives the frame; a command buffer that presented into the layer
        // holds its own.
        unsafe { self.layer.release_retain() };
    }
}

impl ClockInner {
    /// The key of this device's rings on its windows: this state's address.
    ///
    /// Fixed while the device lives: the state lives in its device record,
    /// and the rings go when the presenter stops ([`stop_and_join`]).
    fn key(&self) -> usize {
        core::ptr::from_ref(self).addr()
    }

    /// Mark `att`'s slot `slot` free, and count a showing slot out.
    fn free(&mut self, att: &Attachment, slot: usize) {
        let key = self.key();
        if att.clock_rings().ring(key).set_use(slot, SlotUse::Free) == SlotUse::Showing {
            self.showing = self.showing.saturating_sub(1);
        }
    }

    /// Take the frames of `att`, or of every window for `None`, out of the queue; free their slots.
    fn drop_queued(&mut self, att: Option<&Arc<Attachment>>) -> Vec<ClockFrame> {
        let (dropped, kept): (Vec<ClockFrame>, Vec<ClockFrame>) = self
            .queue
            .drain(..)
            .partition(|frame| att.is_none_or(|att| Arc::ptr_eq(&frame.att, att)));
        self.queue = kept.into();
        for frame in &dropped {
            self.free(&frame.att, frame.slot);
        }
        dropped
    }

    /// Whether a slot of this device's ring on `att`, or of any ring for `None`, is showing.
    fn showing(&self, att: Option<&Arc<Attachment>>) -> bool {
        att.map_or(self.showing > 0, |att| {
            att.clock_rings()
                .get(self.key())
                .is_some_and(ClockRing::any_showing)
        })
    }

    /// Mark a slot of this device's ring on `att` queued: a free one, else the oldest frame's.
    ///
    /// The window's oldest frame the show thread has not taken gives way and
    /// is returned, to be traced as overtaken. `drop-full` when every slot is
    /// showing. See [`claim`].
    fn claim_slot(
        &mut self,
        att: &Arc<Attachment>,
    ) -> Result<(usize, Option<ClockFrame>), &'static str> {
        let key = self.key();
        let mut rings = att.clock_rings();
        let ring = rings.ring(key);
        let (index, overtaken) = if let Some(index) = ring.free_slot() {
            (index, None)
        } else {
            let oldest = self
                .queue
                .iter()
                .position(|frame| Arc::ptr_eq(&frame.att, att));
            let overtaken = oldest
                .and_then(|position| self.queue.remove(position))
                .ok_or("drop-full")?;
            (overtaken.slot, Some(overtaken))
        };
        ring.set_use(index, SlotUse::Queued);
        drop(rings);
        self.note_window(att);
        Ok((index, overtaken))
    }

    /// Note that this device has a ring on `att`, for [`Self::take_rings`].
    fn note_window(&mut self, att: &Arc<Attachment>) {
        if !self
            .windows
            .iter()
            .any(|window| window.as_ptr() == Arc::as_ptr(att))
        {
            self.windows.retain(|window| window.strong_count() > 0);
            self.windows.push(Arc::downgrade(att));
        }
    }

    /// The oldest queued frame, its slot marked showing.
    fn take_front(&mut self) -> Option<ClockFrame> {
        let frame = self.queue.pop_front()?;
        let key = self.key();
        frame
            .att
            .clock_rings()
            .ring(key)
            .set_use(frame.slot, SlotUse::Showing);
        self.showing += 1;
        Some(frame)
    }

    /// Take this device's ring off `att`, or off every window for `None`, for the caller to drop.
    ///
    /// Each ring comes with its window, which the caller drops after this
    /// lock: the window may be the last hold on its record, whose drop frees
    /// other devices' rings too. Answers whether the device has a ring left.
    fn take_rings(&mut self, att: Option<&Arc<Attachment>>) -> (TakenRings, bool) {
        let key = self.key();
        let (taken, mut kept): (Vec<_>, Vec<_>) = self
            .windows
            .drain(..)
            .partition(|window| att.is_none_or(|att| window.as_ptr() == Arc::as_ptr(att)));
        kept.retain(|window| window.strong_count() > 0);
        self.windows = kept;
        let rings = taken
            .iter()
            .filter_map(Weak::upgrade)
            .map(|window| {
                let ring = window.clock_rings().take(key);
                (window, ring)
            })
            .collect();
        #[cfg(feature = "presentation-pacer")]
        self.pacers.keep(&self.windows);
        (rings, !self.windows.is_empty())
    }
}

/// Commit the copy out of `frame`'s slot with `commit`, then free the slot.
///
/// The copy is counted first, for the idle wait, so its completion never
/// comes before its count. The slot is freed after the commit, so the next
/// pass into it, committed on the same queue as every pass and copy of the
/// ring, runs after the copy has read the slot: the slot texture is tracked
/// (made by `newTextureWithDescriptor:`, not on a heap), so Metal orders the
/// write after the read. A texture a resize replaces stays retained by the
/// copy's command buffer, which retains its references.
fn commit_copy(clock: &ClockState, frame: &ClockFrame, commit: impl FnOnce()) {
    clock.lock().copies += 1;
    commit();
    free_slot(clock, &frame.att, frame.slot);
}

/// Claim a slot of `att`'s ring for a frame of `size` and `format`, with its texture.
///
/// A free slot first, else the slot of the window's oldest frame the show
/// thread has not taken, which gives way: it leaves the queue and is traced
/// as overtaken. Its `Present` returned at its tick already. This is the one
/// place a frame is dropped for being behind: a frame the show thread took
/// is shown however late, so a backlog costs a refresh of latency per frame
/// in it and the ring bounds it. `Err` names why no slot could be had: every
/// slot is showing (`drop-full`), or no texture of that size and format
/// could be made (`drop-texture`). A slot whose texture is of another size
/// or format gets a new one, made with no lock held: the claimed slot is the
/// presenter's until it queues the frame, and only the presenter thread
/// gives a ring textures or takes them away. The old one stays alive in the
/// command buffers that encoded it.
pub fn claim(
    clock: &ClockState,
    att: &Arc<Attachment>,
    size: (u32, u32),
    format: MTLPixelFormat,
    device: &ProtocolObject<dyn MTLDevice>,
) -> Result<ClaimedSlot, &'static str> {
    let mut inner = clock.lock();
    clock.has_rings.store(true, Ordering::Relaxed);
    let (index, overtaken) = inner.claim_slot(att).inspect_err(|_| {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "presenter: every clock slot of window {:#x} is being shown; the frame is dropped",
            att.hwnd(),
        );
    })?;
    let key = inner.key();
    let fitting = att
        .clock_rings()
        .ring(key)
        .fitting_texture(index, size, format);
    drop(inner);
    if let Some(overtaken) = overtaken {
        // A frame the pacer deferred may be the one that gave way: its wait ends.
        #[cfg(feature = "presentation-pacer")]
        clock.changed.notify_all();
        log_drop(&overtaken, "drop-overtaken");
    }
    if let Some(texture) = fitting {
        return Ok((index, texture));
    }
    let created = SlotTexture::create(device, size, format);
    let Some(texture) = created.as_ref().and_then(SlotTexture::retained) else {
        free_slot(clock, att, index);
        return Err("drop-texture");
    };
    let replaced = created.and_then(|created| {
        let _inner = clock.lock();
        att.clock_rings().ring(key).install(index, created)
    });
    drop(replaced);
    Ok((index, texture))
}

/// Free `att`'s slot `slot` and wake the waiters on the state.
pub fn free_slot(clock: &ClockState, att: &Attachment, slot: usize) {
    clock.lock().free(att, slot);
    clock.changed.notify_all();
}

/// Hand `frame` to the show thread, which `record`'s first clocked frame starts.
///
/// A frame the thread cannot take, because it cannot start or the state
/// stopped, is dropped and its slot freed.
pub fn queue_frame(record: &Arc<DeviceRecord>, frame: ClockFrame) {
    let clock = &record.present().clock;
    if !ensure_thread(record) {
        finish(clock, frame, "drop-nothread");
        return;
    }
    let mut inner = clock.lock();
    if inner.stop {
        drop(inner);
        finish(clock, frame, "drop-stopped");
        return;
    }
    inner.queue.push_back(frame);
    drop(inner);
    clock.changed.notify_all();
}

/// Drop the frames the show thread has not taken, and wait until it shows none.
///
/// For `None`, an idle wait, every window's: nothing of a drained backlog is
/// shown, as nothing of the presenter's is, the frame being shown ends
/// within the layer's drawable timeout, and the wait lasts until every copy
/// committed has completed, as a present's retirement does for an
/// unclocked frame. For `Some(att)`, a window leaving the clock (a `Reset`
/// to `IMMEDIATE` or the key turned off), only that window's; the wait then
/// lasts until the time the last frame presented from its ring asked to be
/// shown at has passed, so no direct present into the window is shown
/// before it, and this device's ring on it is freed. That wait needs no copy
/// to complete: a direct present is committed after it on the same queue,
/// and its command buffer keeps the textures alive. A device with no ring on
/// any window costs a load; one with a ring elsewhere, two locks. A stop
/// ends the wait.
pub fn settle(clock: &ClockState, att: Option<&Arc<Attachment>>) {
    if att.is_some() && !clock.has_rings.load(Ordering::Relaxed) {
        return;
    }
    let mut inner = clock.lock();
    if let Some(att) = att {
        let key = inner.key();
        if att.clock_rings().get(key).is_none_or(ClockRing::is_idle) {
            return;
        }
    }
    let dropped = inner.drop_queued(att);
    // A frame the pacer deferred may be among them: its wait ends.
    #[cfg(feature = "presentation-pacer")]
    clock.changed.notify_all();
    inner = clock
        .changed
        .wait_while(inner, |inner| {
            let copying = att.is_none() && inner.copies > 0;
            !inner.stop && (inner.showing(att) || copying)
        })
        .unwrap_or_else(PoisonError::into_inner);
    let mut rings = att.map_or_else(Vec::new, |att| {
        let (rings, left) = inner.take_rings(Some(att));
        clock.has_rings.store(left, Ordering::Relaxed);
        rings
    });
    drop(inner);
    let shown_until = rings
        .iter_mut()
        .find_map(|(_, ring)| ring.as_mut()?.take_shown_until());
    drop(rings);
    let outcome = if att.is_some() {
        "drop-unclocked"
    } else {
        "drop-idle"
    };
    for frame in &dropped {
        trace(frame.seq, frame.tick, outcome);
    }
    if let Some(shown_until) = shown_until {
        thread::sleep(shown_until.saturating_duration_since(Instant::now()));
    }
    if let Some(att) = att {
        log::debug!(
            target: LOG_TARGET,
            "presenter: window {:#x} left the present clock",
            att.hwnd(),
        );
    }
}

/// Stop the show thread and join it; the frames it has not taken are dropped.
///
/// Runs once the presenter thread is joined, so nothing queues a frame
/// meanwhile. A thread inside `nextDrawable` is joined once that call
/// returns, within the layer's timeout. Once it is joined, this device's
/// rings are taken off its windows and their textures freed; a copy still
/// running keeps its own retain on the texture it reads.
pub fn stop_and_join(clock: &ClockState) {
    let dropped = {
        let mut inner = clock.lock();
        inner.stop = true;
        inner.drop_queued(None)
    };
    clock.changed.notify_all();
    drop(dropped);
    let handle = clock
        .thread
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    if let Some(handle) = handle
        && handle.join().is_err()
    {
        log::error!(target: LOG_TARGET, "presenter: the show thread panicked");
    }
    let (rings, _) = clock.lock().take_rings(None);
    clock.has_rings.store(false, Ordering::Relaxed);
    drop(rings);
}

/// The trace line of a clocked frame: its tick, how late now is, and its outcome.
///
/// `tick_us` is host time on the base of the `presented:` line's `t_us`,
/// which says when the display showed the same `seq`. A shown frame's
/// outcome adds its `nextDrawable` wait (`wait_us`) and its commit lead
/// (`lead_us`), the time from the commit to the show time it asked for.
pub fn trace(seq: u64, tick: Instant, outcome: &str) {
    if !log::log_enabled!(target: command::PRESENT_LOG_TARGET, log::Level::Trace) {
        return;
    }
    let (now, host_now) = host_clock_now();
    log::trace!(
        target: command::PRESENT_LOG_TARGET,
        "clock: seq={seq} tick_us={} late_us={} {outcome}",
        host_seconds_to_ns(host_seconds_at(tick, now, host_now)) / 1000,
        now.saturating_duration_since(tick).as_micros(),
    );
}

/// `drop-rate` when `clock` outruns the display and no refresh is free for `att`'s frame at `tick`.
///
/// Decided on the presenter, from the tick times alone, before the frame
/// claims a slot: a frame the display has no refresh for costs no pass and
/// no slot, so every frame of the clock reaches the rule and the frames it
/// lets through are a refresh apart; on the show thread it would see only
/// the frames a full ring left and pair adjacent ticks. A frame that passes
/// books its refresh
/// ([`Attachment::take_refresh`]), which stays booked if the frame is
/// dropped later.
#[cfg(not(feature = "presentation-pacer"))]
pub fn rate_rule(att: &Attachment, clock: PresentClock, tick: Instant) -> Result<(), &'static str> {
    match clock.outrun_refresh() {
        Some(refresh) if !att.take_refresh(tick, refresh) => Err("drop-rate"),
        _ => Ok(()),
    }
}

/// Start `record`'s show thread unless it runs; `false` when it cannot start, logged once.
///
/// A frame thread: every clocked frame's show time depends on it.
fn ensure_thread(record: &Arc<DeviceRecord>) -> bool {
    let mut thread = record
        .present()
        .clock
        .thread
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if thread.is_some() {
        return true;
    }
    let worker = Arc::clone(record);
    let queue = record.queue();
    let spawned = crate::scheduling::spawn("mtld3d-show", ThreadClass::Frame, move || {
        show_main(&worker, queue);
    });
    let started = spawned.map(|handle| *thread = Some(handle));
    drop(thread);
    match started {
        Ok(()) => true,
        Err(error) => {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "presenter: cannot start the show thread for queue {:#x} ({error}); clocked \
                 frames are not shown",
                queue.raw(),
            );
            false
        }
    }
}

#[cfg(feature = "presentation-pacer")]
pub use presentation_pacer::rate_rule;
#[cfg(feature = "presentation-pacer")]
use presentation_pacer::show_frame;

/// The show thread's body.
fn show_main(record: &Arc<DeviceRecord>, queue: MetalHandle<MTLCommandQueueKind>) {
    let Some(queue) = queue.into_retained() else {
        log::error!(target: LOG_TARGET, "presenter: show thread queue retain failed ({queue:#x})");
        return;
    };
    while objc2::rc::autoreleasepool(|_| show_frame(record, &queue)) {}
}

/// Take the next frame and show it, or drop it by the rules; `false` once the state stopped.
#[cfg(not(feature = "presentation-pacer"))]
fn show_frame(record: &Arc<DeviceRecord>, queue: &ProtocolObject<dyn MTLCommandQueue>) -> bool {
    let clock = &record.present().clock;
    let Some(frame) = take(clock) else {
        return false;
    };
    if let Err(outcome) = show(record, queue, &frame) {
        finish(clock, frame, outcome);
    }
    true
}

/// Wait for a frame and take it; `None` once the state stopped.
#[cfg(not(feature = "presentation-pacer"))]
fn take(clock: &ClockState) -> Option<ClockFrame> {
    let inner = clock.lock();
    let mut inner = clock
        .changed
        .wait_while(inner, |inner| inner.queue.is_empty() && !inner.stop)
        .unwrap_or_else(PoisonError::into_inner);
    if inner.stop {
        return None;
    }
    inner.take_front()
}

/// Copy `frame`'s slot onto a drawable of its layer and present it at the frame's time.
///
/// `Err` names why the frame is dropped instead. An occluded window gets no
/// drawable, as an unclocked present into it does not: `nextDrawable` would
/// wait out its timeout for every frame and hold up every other window's. A
/// frame is shown however late it is taken or gets its drawable: only the
/// presenter's claim drops a frame for being behind ([`claim`]).
/// The drawable is sized to the frame's slot here, before `nextDrawable`,
/// rather than on the presenter, which measures the layer but never writes
/// it: `setDrawableSize:` with a new size waits while another thread is
/// inside `nextDrawable` on the same layer, and that would hold the frame's
/// `Present` past its tick. Frames queued before a resize are shown at their
/// own size. The drawable is framebuffer-only, so the copy is a render pass
/// ([`command::encode_exact_copy`]); a drawable that does not fit the slot,
/// of another format after a display change, drops the frame and the next
/// one is written in the new format. The rate rule ([`rate_rule`]) ran
/// on the presenter before the frame got here. The buffer commits at once,
/// mostly a period or more before the frame's time; a commit near the tick
/// makes the display's intervals uneven. The commit frees the slot
/// ([`commit_copy`]). The buffer is not registered for the retirement
/// waits: an idle wait counts the copies in flight instead ([`settle`]).
#[cfg(not(feature = "presentation-pacer"))]
fn show(
    record: &Arc<DeviceRecord>,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    frame: &ClockFrame,
) -> Result<(), &'static str> {
    let state = record.present();
    if frame.att.window_occluded() && !state.present_occluded {
        return Err("drop-occluded");
    }
    let layer = IntoRetainedLayer::into_retained(frame.layer).ok_or("drop-layer")?;
    let key = state.clock.lock().key();
    let slot_texture = frame
        .att
        .clock_rings()
        .ring(key)
        .texture(frame.slot)
        .ok_or("drop-slot")?;
    let slot_size = (
        u32::try_from(slot_texture.width()).expect("a slot is made from a u32 size"),
        u32::try_from(slot_texture.height()).expect("a slot is made from a u32 size"),
    );
    apply_drawable_size(&layer, slot_size);
    let mut drawable_wait_ns: u64 = 0;
    let drawable = {
        let _wait = NanosSetTimer::start(&raw mut drawable_wait_ns);
        layer.nextDrawable()
    };
    super::note_stall_edge(&state.clock.stalled, drawable.is_none());
    let drawable = drawable.ok_or("drop-nodrawable")?;
    let target = drawable.texture();
    let fits = slot_texture.width() == target.width()
        && slot_texture.height() == target.height()
        && slot_texture.pixelFormat() == target.pixelFormat();
    if !fits {
        return Err("drop-size");
    }
    let cb = diagnostics::command_buffer(queue).ok_or("drop-buffer")?;
    let label = objc2_foundation::NSString::from_str(&format!("mtld3d-show-{:#x}", frame.seq));
    cb.setLabel(Some(&label));
    if !command::encode_exact_copy(&cb, &slot_texture, &PresentTarget::whole(&target)) {
        return Err("drop-copy");
    }
    let (now, host_now) = host_clock_now();
    let show_target = frame.clock.show_target(frame.tick, now);
    let show_at = host_seconds_at(show_target, now, host_now);
    cb.presentDrawable_atTime(ProtocolObject::from_ref(&*drawable), show_at);
    frame
        .att
        .clock_rings()
        .ring(key)
        .set_shown_until(show_target);
    command::note_drawable(
        &drawable,
        record,
        frame.att.hwnd(),
        frame.seq,
        frame.source,
        drawable_wait_ns,
    );
    let owner = Arc::clone(record);
    let handler = RcBlock::new(
        move |_cb: core::ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            owner.present().clock.copy_completed();
        },
    );
    // SAFETY: objc2 typed binding; Metal retains the block on registration,
    // so the local `handler` may drop when this returns.
    unsafe { cb.addCompletedHandler(RcBlock::as_ptr(&handler)) };
    if log::log_enabled!(target: command::PRESENT_LOG_TARGET, log::Level::Trace) {
        let lead_us = show_target.saturating_duration_since(now).as_micros();
        let outcome = format!(
            "shown wait_us={} lead_us={lead_us}",
            drawable_wait_ns / 1000
        );
        trace(frame.seq, frame.tick, &outcome);
    }
    commit_copy(&state.clock, frame, || cb.commit());
    Ok(())
}

/// Drop `frame` unshown: trace it, log the window's first drop, free its slot.
fn finish(clock: &ClockState, frame: ClockFrame, outcome: &str) {
    log_drop(&frame, outcome);
    free_slot(clock, &frame.att, frame.slot);
    drop(frame);
}

/// Trace a dropped frame, and log the first drop of its window.
fn log_drop(frame: &ClockFrame, outcome: &str) {
    trace(frame.seq, frame.tick, outcome);
    mtld3d_shared::log_once_info_by!(
        target: LOG_TARGET,
        key: frame.att.hwnd(),
        "presenter: window {:#x} dropped a clocked frame ({outcome}); later drops are traced \
         only",
        frame.att.hwnd(),
    );
}

#[cfg(test)]
mod tests;
