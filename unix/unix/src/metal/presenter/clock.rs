//! The present clock's frame ring and show thread.
//!
//! A window under a present clock (`present.clock`) has each frame's present
//! pass written into a texture of its ring rather than into a drawable, so
//! the presenter never waits in `nextDrawable` for a clocked frame: it hands
//! the frame to the show thread and holds it to its tick, where its `Present`
//! returns. The show thread acquires a drawable on the frame's own layer,
//! copies the ring texture onto it and presents it at the tick plus a
//! headroom, on the queue the pass was committed on, so the queue orders the
//! copy after the pass.
//!
//! The ring is the window's, on its attachment record. A slot is queued from
//! the presenter's claim until the show thread takes the frame, and showing
//! until the copy's command buffer completes. The presenter never waits for
//! a slot: when none is free, the window's oldest frame not yet taken gives
//! way.
//!
//! Lock order: the presenter's `inner`, then this state's `inner`, then a
//! window's ring. A ring's slots change only under this state's `inner`, so
//! a wait on its condition variable sees every change. Neither is held
//! across `nextDrawable` or a GPU wait.

use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use block2::RcBlock;
use mtld3d_shared::{
    mtl_handle::{CAMetalLayerKind, MTLCommandQueueKind, MTLTextureKind, MetalHandle},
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
        layer::{PresentClock, host_clock_now, host_seconds_at, host_seconds_to_ns},
        letterbox::PresentTarget,
        macdrv::attachment::{self, Attachment},
        record::DeviceRecord,
        texture,
    },
    scheduling::ThreadClass,
};

/// Ring slots per clocked window.
///
/// A slot is held from the presenter's claim until the show thread's copy
/// out of it completes, which on the one queue is right after the pass that
/// wrote it. So it is held by the frame the presenter writes, by the frame
/// the show thread holds while it waits for a drawable, and by one more:
/// a frame queued behind that wait, or a copy committed and not yet
/// completed. A deeper ring would only keep older frames waiting, which the
/// late rule drops anyway ([`attachment::gives_way`]).
pub const CLOCK_SLOTS: usize = 3;

/// The show thread's state, one per presenter.
pub struct ClockState {
    inner: Mutex<ClockInner>,
    /// Woken when a frame is queued, a slot frees, or the state stops.
    changed: Condvar,
    /// The show thread, started with the first clocked frame.
    thread: Mutex<Option<JoinHandle<()>>>,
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
    clock: PresentClock,
    /// The width and height of the frame's source, for the drawable's log line.
    source: (usize, usize),
}

/// A window's ring of clocked frames, kept on its attachment record.
pub struct ClockRing {
    uses: [SlotUse; CLOCK_SLOTS],
    textures: [Option<SlotTexture>; CLOCK_SLOTS],
    /// When the last frame the show thread presented from the ring asked to be shown.
    shown_until: Option<Instant>,
}

struct ClockInner {
    /// Frames for the show thread, oldest first.
    queue: VecDeque<ClockFrame>,
    /// Slots of every ring that are showing.
    showing: usize,
    stop: bool,
}

/// What a ring slot is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotUse {
    Free,
    /// Claimed by the presenter, or in the queue: the show thread has not taken it.
    Queued,
    /// Taken by the show thread, until its copy completes.
    Showing,
}

/// A ring slot's texture, destroyed with the slot.
struct SlotTexture {
    handle: MetalHandle<MTLTextureKind>,
    size: (u32, u32),
    format: MTLPixelFormat,
}

impl ClockState {
    pub const fn new() -> Self {
        Self {
            inner: Mutex::new(ClockInner {
                queue: VecDeque::new(),
                showing: 0,
                stop: false,
            }),
            changed: Condvar::new(),
            thread: Mutex::new(None),
        }
    }

    fn lock(&self) -> MutexGuard<'_, ClockInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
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

impl ClockRing {
    pub const fn new() -> Self {
        Self {
            uses: [SlotUse::Free; CLOCK_SLOTS],
            textures: [const { None }; CLOCK_SLOTS],
            shown_until: None,
        }
    }

    /// Whether nothing of the clock is left in the ring: no texture, no slot in use, nothing shown.
    fn is_idle(&self) -> bool {
        self.shown_until.is_none()
            && self.uses.iter().all(|slot| *slot == SlotUse::Free)
            && self.textures.iter().all(Option::is_none)
    }
}

impl Default for ClockRing {
    fn default() -> Self {
        Self::new()
    }
}

impl ClockInner {
    /// Mark `att`'s slot `slot` free, and count a showing slot out.
    fn free(&mut self, att: &Attachment, slot: usize) {
        let mut ring = att.clock_ring();
        if ring.uses[slot] == SlotUse::Showing {
            self.showing = self.showing.saturating_sub(1);
        }
        ring.uses[slot] = SlotUse::Free;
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

    /// Whether a slot of `att`'s ring, or of any ring for `None`, is showing.
    fn showing(&self, att: Option<&Arc<Attachment>>) -> bool {
        att.map_or(self.showing > 0, |att| {
            att.clock_ring().uses.contains(&SlotUse::Showing)
        })
    }
}

impl SlotTexture {
    /// A ring texture for the drawables of one layer; `None`, logged once, when none can be made.
    fn create(
        device: &ProtocolObject<dyn MTLDevice>,
        size: (u32, u32),
        format: MTLPixelFormat,
    ) -> Option<Self> {
        let Some(wire_format) = texture::wire_pixel_format(format) else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "presenter: {format:?} is not a format a clock slot can take",
            );
            return None;
        };
        let handle = texture::create_upscale_target(device, size.0, size.1, wire_format)?;
        Some(Self {
            handle,
            size,
            format,
        })
    }
}

impl Drop for SlotTexture {
    fn drop(&mut self) {
        texture::destroy_texture(self.handle.raw());
    }
}

/// A claimed ring slot and its texture, retained for the pass that writes it.
pub type ClaimedSlot = (usize, Retained<ProtocolObject<dyn MTLTexture>>);

/// Claim a slot of `att`'s ring for a frame of `size` and `format`, with its texture.
///
/// A free slot first, else the slot of the window's oldest frame the show
/// thread has not taken, which gives way: it leaves the queue and is traced
/// as overtaken. Its `Present` returned at its tick already. `Err` names why
/// no slot could be had: every slot is showing (`drop-full`), or no texture
/// of that size and format could be made (`drop-texture`). A slot whose
/// texture is of another size or format gets a new one; the old one stays
/// alive in the command buffers that encoded it.
pub fn claim(
    clock: &ClockState,
    att: &Arc<Attachment>,
    size: (u32, u32),
    format: MTLPixelFormat,
    device: &ProtocolObject<dyn MTLDevice>,
) -> Result<ClaimedSlot, &'static str> {
    let mut inner = clock.lock();
    let mut ring = att.clock_ring();
    let free = ring.uses.iter().position(|slot| *slot == SlotUse::Free);
    let (index, overtaken) = if let Some(index) = free {
        (index, None)
    } else {
        let oldest = inner
            .queue
            .iter()
            .position(|frame| Arc::ptr_eq(&frame.att, att));
        let Some(overtaken) = oldest.and_then(|position| inner.queue.remove(position)) else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "presenter: every clock slot of window {:#x} is being shown; the frame is \
                 dropped",
                att.hwnd(),
            );
            return Err("drop-full");
        };
        (overtaken.slot, Some(overtaken))
    };
    let fits = ring.textures[index]
        .as_ref()
        .is_some_and(|slot| slot.size == size && slot.format == format);
    if !fits {
        ring.textures[index] = SlotTexture::create(device, size, format);
    }
    let texture = ring.textures[index]
        .as_ref()
        .and_then(|slot| slot.handle.into_retained());
    ring.uses[index] = if texture.is_some() {
        SlotUse::Queued
    } else {
        SlotUse::Free
    };
    drop(ring);
    drop(inner);
    if let Some(overtaken) = overtaken {
        log_drop(&overtaken, "drop-overtaken");
    }
    texture
        .map(|texture| (index, texture))
        .ok_or("drop-texture")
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
/// shown, as nothing of the presenter's is, and the frame being shown ends
/// within the layer's drawable timeout. For `Some(att)`, a window leaving the
/// clock (a `Reset` to `IMMEDIATE` or the key turned off), only that
/// window's; the wait then lasts until the time the last frame presented
/// from its ring asked to be shown at has passed, so no direct present into
/// the window is shown before it, and the ring's textures are freed. A
/// window with nothing in its ring costs one lock. A stop ends the wait.
pub fn settle(clock: &ClockState, att: Option<&Arc<Attachment>>) {
    if att.is_some_and(|att| att.clock_ring().is_idle()) {
        return;
    }
    let mut inner = clock.lock();
    let dropped = inner.drop_queued(att);
    inner = clock
        .changed
        .wait_while(inner, |inner| !inner.stop && inner.showing(att))
        .unwrap_or_else(PoisonError::into_inner);
    let shown_until = att.and_then(|att| {
        let mut ring = att.clock_ring();
        ring.textures = [const { None }; CLOCK_SLOTS];
        ring.shown_until.take()
    });
    drop(inner);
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
/// meanwhile. The dropped frames' slots are freed: the rings are the
/// windows', which can outlive the device and take a later device's frames.
/// A thread inside `nextDrawable` is joined once that call returns, within
/// the layer's timeout.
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

/// The show thread's body.
fn show_main(record: &Arc<DeviceRecord>, queue: MetalHandle<MTLCommandQueueKind>) {
    let Some(queue) = queue.into_retained() else {
        log::error!(target: LOG_TARGET, "presenter: show thread queue retain failed ({queue:#x})");
        return;
    };
    while objc2::rc::autoreleasepool(|_| show_frame(record, &queue)) {}
}

/// Take the next frame and show it, or drop it by the rules; `false` once the state stopped.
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
fn take(clock: &ClockState) -> Option<ClockFrame> {
    let inner = clock.lock();
    let mut inner = clock
        .changed
        .wait_while(inner, |inner| inner.queue.is_empty() && !inner.stop)
        .unwrap_or_else(PoisonError::into_inner);
    if inner.stop {
        return None;
    }
    let frame = inner.queue.pop_front()?;
    frame.att.clock_ring().uses[frame.slot] = SlotUse::Showing;
    inner.showing += 1;
    drop(inner);
    Some(frame)
}

/// Copy `frame`'s slot onto a drawable of its layer and present it at the frame's time.
///
/// `Err` names why the frame is dropped instead. A window that shows nothing
/// gets no drawable, as an unclocked present into it does not: `nextDrawable`
/// would wait out its timeout for every frame and hold up every other
/// window's. A frame that gives way to a newer one is dropped before and
/// after the wait for its drawable ([`late_rule`]). The drawable is
/// framebuffer-only, so the copy is a render pass
/// ([`command::encode_exact_copy`]); a drawable of another size or format
/// than the slot, after a resize or a display change, drops the frame and the
/// next one is written at the new size. The rate rule
/// ([`rate_rule`]) books a refresh only for a frame that is presented. The
/// buffer commits at once, mostly a period or more before the frame's time:
/// committing near the tick left the display's intervals uneven. The copy's
/// completion frees the slot. The buffer is not registered for the
/// retirement waits: an idle wait waits for the slots instead ([`settle`]).
fn show(
    record: &Arc<DeviceRecord>,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    frame: &ClockFrame,
) -> Result<(), &'static str> {
    let state = record.present();
    if frame.att.window_occluded() && !state.present_occluded {
        return Err("drop-occluded");
    }
    late_rule(&state.clock, frame, Instant::now())?;
    let layer = IntoRetainedLayer::into_retained(frame.layer).ok_or("drop-layer")?;
    let mut drawable_wait_ns: u64 = 0;
    let drawable = {
        let _wait = NanosSetTimer::start(&raw mut drawable_wait_ns);
        layer.nextDrawable()
    };
    state.note_stall(drawable.is_none());
    let drawable = drawable.ok_or("drop-nodrawable")?;
    late_rule(&state.clock, frame, Instant::now())?;
    let slot_texture = frame.att.clock_ring().textures[frame.slot]
        .as_ref()
        .and_then(|slot| slot.handle.into_retained())
        .ok_or("drop-slot")?;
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
    rate_rule(frame)?;
    let (now, host_now) = host_clock_now();
    let show_target = frame.clock.show_target(frame.tick, now);
    let show_at = host_seconds_at(show_target, now, host_now);
    cb.presentDrawable_atTime(ProtocolObject::from_ref(&*drawable), show_at);
    frame.att.clock_ring().shown_until = Some(show_target);
    command::note_drawable(
        &drawable,
        record,
        frame.att.hwnd(),
        frame.seq,
        frame.source,
        drawable_wait_ns,
    );
    let owner = Arc::clone(record);
    let att = Arc::clone(&frame.att);
    let slot = frame.slot;
    let handler = RcBlock::new(
        move |_cb: core::ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            free_slot(&owner.present().clock, &att, slot);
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
    cb.commit();
    Ok(())
}

/// `drop-late` when `frame`, taken at `now`, gives way to a newer frame of its window.
///
/// See [`attachment::gives_way`].
fn late_rule(clock: &ClockState, frame: &ClockFrame, now: Instant) -> Result<(), &'static str> {
    let newer_queued = clock
        .lock()
        .queue
        .iter()
        .any(|queued| Arc::ptr_eq(&queued.att, &frame.att));
    let period = Duration::try_from_secs_f64(frame.clock.period_secs()).ok();
    if period.is_some_and(|period| attachment::gives_way(frame.tick, now, period, newer_queued)) {
        Err("drop-late")
    } else {
        Ok(())
    }
}

/// `drop-rate` when the clock outruns the display and no refresh is free for `frame`.
///
/// A frame that passes books its refresh
/// ([`attachment::Attachment::take_refresh`]).
fn rate_rule(frame: &ClockFrame) -> Result<(), &'static str> {
    match frame.clock.outrun_refresh() {
        Some(refresh) if !frame.att.take_refresh(frame.tick, refresh) => Err("drop-rate"),
        _ => Ok(()),
    }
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

/// Free `att`'s slot `slot` and wake the waiters on the state.
fn free_slot(clock: &ClockState, att: &Attachment, slot: usize) {
    clock.lock().free(att, slot);
    clock.changed.notify_all();
}

#[cfg(test)]
mod tests;
