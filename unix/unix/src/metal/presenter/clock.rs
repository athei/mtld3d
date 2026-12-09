//! The present clock's frame ring and show thread.
//!
//! A window under a present clock (`present.clock`) has each frame's present
//! pass written into a ring texture of the drawable's size and format rather
//! than into a drawable, so the presenter never waits in `nextDrawable` for
//! a clocked frame: it hands the frame to the show thread and holds the frame
//! to its tick, where its `Present` returns. The show thread acquires a
//! drawable on the frame's own layer, copies the ring texture onto it and
//! presents it at the tick plus a headroom, on the queue the pass was
//! committed on, so the queue orders the copy after the pass.
//!
//! A slot is queued from the presenter's claim until the show thread takes
//! the frame, and showing until the copy's command buffer completes. The
//! presenter never waits for a slot: when none is free, the oldest frame of
//! the window not yet taken gives way.
//!
//! Lock order: the presenter's `inner`, then this state's `inner`, which is
//! held for a claim, a push, a take or a release and never across
//! `nextDrawable` or a GPU wait. The show thread, a copy's completion
//! handler and the idle and leave waits take it alone.

use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak},
    thread::JoinHandle,
    time::{Duration, Instant},
};

use block2::RcBlock;
use mtld3d_shared::{
    mtl_handle::{CAMetalLayerKind, MTLCommandQueueKind, MTLTextureKind, MetalHandle},
    perf::NanosSetTimer,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandQueue, MTLDevice, MTLPixelFormat, MTLResource, MTLTexture,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};

use crate::{
    LOG_TARGET,
    metal::{
        command::{self, DrawableNote, diagnostics},
        handle::{IntoRetained, IntoRetainedLayer, ReleaseRetain},
        layer::{
            DRAWABLE_POOL_DEPTH, PresentClock, host_clock_now, host_seconds_at, host_seconds_to_ns,
        },
        letterbox::PresentTarget,
        macdrv::attachment::{self, Attachment},
        record::DeviceRecord,
        texture,
    },
    scheduling::ThreadClass,
};

/// Ring slots per clocked window.
///
/// A slot is busy from the present pass that writes it until the show
/// thread's copy out of it completes. The show thread holds one frame, each
/// copy it committed and that has not completed holds one of the layer's
/// [`DRAWABLE_POOL_DEPTH`] drawables, so at most that many are outstanding,
/// and the presenter writes one more: with this many slots a frame gives
/// way only when the presenter runs ahead of the show thread.
pub const CLOCK_SLOTS: usize = DRAWABLE_POOL_DEPTH + 2;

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

/// A ring slot the presenter claimed for one frame's present pass.
pub struct Claimed {
    pub index: usize,
    pub texture: Retained<ProtocolObject<dyn MTLTexture>>,
}

struct ClockInner {
    rings: Vec<Ring>,
    /// Frames for the show thread, oldest first.
    queue: VecDeque<ClockFrame>,
    stop: bool,
}

/// One clocked window's ring.
struct Ring {
    /// The window's record; a ring whose record is gone is dropped at the next claim.
    owner: Weak<Attachment>,
    uses: [SlotUse; CLOCK_SLOTS],
    textures: [Option<SlotTexture>; CLOCK_SLOTS],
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

/// Which slot a claim takes.
#[derive(Debug, PartialEq, Eq)]
enum SlotPick {
    Free(usize),
    /// No slot is free; the oldest frame not yet taken gives way and this slot is its.
    GiveWay(usize),
    /// Every slot is showing.
    Full,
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
                rings: Vec::new(),
                queue: VecDeque::new(),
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

impl ClockInner {
    fn ring_index(&self, att: &Arc<Attachment>) -> Option<usize> {
        self.rings
            .iter()
            .position(|ring| ring.owner.as_ptr() == Arc::as_ptr(att))
    }

    fn ring_mut(&mut self, att: &Arc<Attachment>) -> Option<&mut Ring> {
        let index = self.ring_index(att)?;
        self.rings.get_mut(index)
    }

    /// Mark `att`'s slot `slot` as `to`; nothing when the ring is gone.
    fn set_use(&mut self, att: &Arc<Attachment>, slot: usize, to: SlotUse) {
        if let Some(ring) = self.ring_mut(att) {
            ring.uses[slot] = to;
        }
    }

    /// Take `att`'s frames out of the queue and free their slots.
    fn drop_queued(&mut self, att: &Arc<Attachment>) -> Vec<ClockFrame> {
        let (dropped, kept): (Vec<ClockFrame>, Vec<ClockFrame>) = self
            .queue
            .drain(..)
            .partition(|frame| Arc::ptr_eq(&frame.att, att));
        self.queue = kept.into();
        for frame in &dropped {
            self.set_use(&frame.att, frame.slot, SlotUse::Free);
        }
        dropped
    }

    /// Whether a slot of `att`'s ring is showing.
    fn showing(&self, att: &Arc<Attachment>) -> bool {
        self.ring_index(att)
            .is_some_and(|index| self.rings[index].uses.contains(&SlotUse::Showing))
    }

    /// The ring of `att`, made when it has none.
    fn ring_of(&mut self, att: &Arc<Attachment>) -> &mut Ring {
        let index = self.ring_index(att).unwrap_or_else(|| {
            self.rings.push(Ring {
                owner: Arc::downgrade(att),
                uses: [SlotUse::Free; CLOCK_SLOTS],
                textures: [const { None }; CLOCK_SLOTS],
            });
            self.rings.len() - 1
        });
        &mut self.rings[index]
    }

    /// Pick a slot of `att`'s ring; a frame that gives way leaves the queue and is returned.
    fn pick(&mut self, att: &Arc<Attachment>) -> (SlotPick, Option<ClockFrame>) {
        let oldest_queued = self
            .queue
            .iter()
            .find(|frame| Arc::ptr_eq(&frame.att, att))
            .map(|frame| frame.slot);
        let uses = self.ring_of(att).uses;
        let pick = pick_slot(uses, oldest_queued);
        let SlotPick::GiveWay(slot) = pick else {
            return (pick, None);
        };
        let position = self
            .queue
            .iter()
            .position(|frame| Arc::ptr_eq(&frame.att, att) && frame.slot == slot);
        let victim = position.and_then(|position| self.queue.remove(position));
        self.set_use(att, slot, SlotUse::Free);
        (pick, victim)
    }
}

impl SlotTexture {
    /// A ring texture for the drawables of one layer; `None`, logged once, when none can be made.
    fn create(
        device: &ProtocolObject<dyn MTLDevice>,
        size: (u32, u32),
        format: MTLPixelFormat,
        index: usize,
    ) -> Option<Self> {
        let Some(wire_format) = texture::wire_pixel_format(format) else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "presenter: {format:?} is not a format a clock slot can take",
            );
            return None;
        };
        let handle = texture::create_upscale_target(device, size.0, size.1, wire_format)?;
        if let Some(slot_texture) = handle.into_retained() {
            let label = objc2_foundation::NSString::from_str(&format!("mtld3d-clock-slot-{index}"));
            slot_texture.setLabel(Some(&label));
        }
        Some(Self {
            handle,
            size,
            format,
        })
    }

    fn matches(&self, size: (u32, u32), format: MTLPixelFormat) -> bool {
        self.size == size && self.format == format
    }
}

impl Drop for SlotTexture {
    fn drop(&mut self) {
        texture::destroy_texture(self.handle.raw());
    }
}

/// Claim a slot of `att`'s ring for a frame of `size` and `format`; `None` when none can be had.
///
/// A free slot first, else the slot of the window's oldest frame the show
/// thread has not taken, which gives way: it is traced and dropped. Its
/// `Present` returned at its tick already. `None`, logged once, when every
/// slot is showing or no texture can be made. A slot whose texture is of
/// another size or format gets a new one; the old one stays alive in the
/// command buffers that encoded it.
pub fn claim(
    clock: &ClockState,
    att: &Arc<Attachment>,
    size: (u32, u32),
    format: MTLPixelFormat,
    device: &ProtocolObject<dyn MTLDevice>,
) -> Option<Claimed> {
    let mut inner = clock.lock();
    inner.rings.retain(|ring| ring.owner.strong_count() > 0);
    let (pick, victim) = inner.pick(att);
    let index = match pick {
        SlotPick::Free(index) | SlotPick::GiveWay(index) => index,
        SlotPick::Full => {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "presenter: every clock slot of window {:#x} is being shown; the frame is \
                 dropped",
                att.hwnd(),
            );
            return None;
        }
    };
    if let Some(victim) = victim {
        log_drop(&victim, "drop-full");
    }
    let ring = inner.ring_of(att);
    if !ring.textures[index]
        .as_ref()
        .is_some_and(|slot| slot.matches(size, format))
    {
        ring.textures[index] = SlotTexture::create(device, size, format, index);
    }
    let texture = ring.textures[index]
        .as_ref()
        .and_then(|slot| slot.handle.into_retained());
    if texture.is_some() {
        ring.uses[index] = SlotUse::Queued;
    }
    drop(inner);
    texture.map(|texture| Claimed { index, texture })
}

/// Give a claimed slot back unwritten.
pub fn release(clock: &ClockState, att: &Arc<Attachment>, slot: usize) {
    free_slot(clock, att, slot);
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

/// Drop every frame the show thread has not taken, and wait until it shows none.
///
/// An idle wait's half for the clock: nothing of a drained backlog is
/// shown, as nothing of the presenter's is, and the frame being shown ends
/// within the layer's drawable timeout.
pub fn drain(clock: &ClockState) {
    let mut inner = clock.lock();
    let dropped: Vec<ClockFrame> = inner.queue.drain(..).collect();
    for frame in &dropped {
        inner.set_use(&frame.att, frame.slot, SlotUse::Free);
    }
    inner = clock
        .changed
        .wait_while(inner, |inner| {
            !inner.stop
                && inner
                    .rings
                    .iter()
                    .any(|ring| ring.uses.contains(&SlotUse::Showing))
        })
        .unwrap_or_else(PoisonError::into_inner);
    drop(inner);
    for frame in &dropped {
        trace(frame.seq, frame.tick, "drop-idle");
    }
}

/// Take `att`'s window off the clock: drop its queued frames, await the shown one, drop the ring.
///
/// A `Reset` to `IMMEDIATE` or a key turned off: the presenter then presents
/// the window's frames into its drawables directly, and none of them may be
/// shown before a clocked frame still in flight. A window that never had a
/// ring costs one lock.
pub fn leave(clock: &ClockState, att: &Arc<Attachment>) {
    let mut inner = clock.lock();
    if inner.ring_index(att).is_none() {
        return;
    }
    let dropped = inner.drop_queued(att);
    inner = clock
        .changed
        .wait_while(inner, |inner| !inner.stop && inner.showing(att))
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(index) = inner.ring_index(att) {
        inner.rings.remove(index);
    }
    drop(inner);
    for frame in &dropped {
        trace(frame.seq, frame.tick, "drop-unclocked");
    }
    log::debug!(
        target: LOG_TARGET,
        "presenter: window {:#x} left the present clock",
        att.hwnd(),
    );
}

/// Stop the show thread and join it; the frames it has not taken are dropped.
///
/// Runs once the presenter thread is joined, so nothing queues a frame
/// meanwhile. A thread inside `nextDrawable` is joined once that call
/// returns, within the layer's timeout.
pub fn stop_and_join(clock: &ClockState) {
    let dropped: Vec<ClockFrame> = {
        let mut inner = clock.lock();
        inner.stop = true;
        inner.queue.drain(..).collect()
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

/// The free slot with the lowest index, else the slot of the oldest frame not taken.
fn pick_slot(uses: [SlotUse; CLOCK_SLOTS], oldest_queued: Option<usize>) -> SlotPick {
    if let Some(index) = uses.iter().position(|slot| *slot == SlotUse::Free) {
        return SlotPick::Free(index);
    }
    oldest_queued.map_or(SlotPick::Full, SlotPick::GiveWay)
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
    let Some(layer) = IntoRetainedLayer::into_retained(frame.layer) else {
        finish(clock, frame, "drop-layer");
        return true;
    };
    let mut drawable_wait_ns: u64 = 0;
    let drawable = {
        let _wait = NanosSetTimer::start(&raw mut drawable_wait_ns);
        layer.nextDrawable()
    };
    let taken = Instant::now();
    let Some(drawable) = drawable else {
        finish(clock, frame, "drop-nodrawable");
        return true;
    };
    if let Some(outcome) = drop_rule(clock, &frame, taken) {
        finish(clock, frame, outcome);
        return true;
    }
    show(record, queue, frame, &drawable, drawable_wait_ns);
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
    inner.set_use(&frame.att, frame.slot, SlotUse::Showing);
    drop(inner);
    Some(frame)
}

/// The rule that drops `frame`, taken at `taken`, `None` when it is shown.
///
/// `drop-late` when it gives way to a newer frame of its window
/// ([`attachment::gives_way`]), `drop-rate` when the clock outruns the
/// display and no refresh is free ([`attachment::Attachment::take_refresh`]).
fn drop_rule(clock: &ClockState, frame: &ClockFrame, taken: Instant) -> Option<&'static str> {
    let newer_queued = clock
        .lock()
        .queue
        .iter()
        .any(|queued| Arc::ptr_eq(&queued.att, &frame.att));
    let period = Duration::try_from_secs_f64(frame.clock.period_secs()).ok();
    if period.is_some_and(|period| attachment::gives_way(frame.tick, taken, period, newer_queued)) {
        return Some("drop-late");
    }
    let shown = frame
        .clock
        .outrun_refresh()
        .is_none_or(|refresh| frame.att.take_refresh(frame.tick, refresh));
    (!shown).then_some("drop-rate")
}

/// Copy `frame`'s slot onto `drawable` and present it at the frame's time.
///
/// The drawable is framebuffer-only, so the copy is a render pass
/// ([`command::encode_exact_copy`]). A drawable of another size or format
/// than the slot, after a resize or a display change, drops the frame; the
/// next one is written at the new size. The buffer commits at once, mostly
/// a period or more before the frame's time: committing near the tick left
/// the display's intervals uneven. The copy's completion frees the slot. The
/// buffer is not registered for the retirement waits: an idle wait waits for
/// the slots instead ([`drain`]).
fn show(
    record: &Arc<DeviceRecord>,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    frame: ClockFrame,
    drawable: &ProtocolObject<dyn CAMetalDrawable>,
    drawable_wait_ns: u64,
) {
    let clock = &record.present().clock;
    let target = drawable.texture();
    let slot_texture = clock
        .lock()
        .ring_mut(&frame.att)
        .and_then(|ring| ring.textures[frame.slot].as_ref())
        .and_then(|slot| slot.handle.into_retained());
    let Some(slot_texture) = slot_texture else {
        finish(clock, frame, "drop-slot");
        return;
    };
    let fits = slot_texture.width() == target.width()
        && slot_texture.height() == target.height()
        && slot_texture.pixelFormat() == target.pixelFormat();
    if !fits {
        finish(clock, frame, "drop-size");
        return;
    }
    let Some(cb) = diagnostics::command_buffer(queue) else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "presenter: commandBuffer() returned nil for a clocked frame; it is not shown",
        );
        finish(clock, frame, "drop-buffer");
        return;
    };
    let label = objc2_foundation::NSString::from_str(&format!("mtld3d-show-{:#x}", frame.seq));
    cb.setLabel(Some(&label));
    if !command::encode_exact_copy(&cb, &slot_texture, &PresentTarget::whole(&target)) {
        finish(clock, frame, "drop-copy");
        return;
    }
    let (now, host_now) = host_clock_now();
    let show_at = frame.clock.show_at(frame.tick, now, host_now);
    cb.presentDrawable_atTime(ProtocolObject::from_ref(drawable), show_at);
    super::resolve_when_presented(drawable, None, Some(Arc::clone(&frame.att)));
    command::note_drawable(
        drawable,
        &DrawableNote {
            record,
            hwnd: frame.att.hwnd(),
            seq: frame.seq,
            source: frame.source,
            drawable_wait_ns,
        },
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
        let lead_us = host_seconds_to_ns(show_at - host_now) / 1000;
        let outcome = format!(
            "shown wait_us={} lead_us={lead_us}",
            drawable_wait_ns / 1000
        );
        trace(frame.seq, frame.tick, &outcome);
    }
    cb.commit();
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
fn free_slot(clock: &ClockState, att: &Arc<Attachment>, slot: usize) {
    clock.lock().set_use(att, slot, SlotUse::Free);
    clock.changed.notify_all();
}

#[cfg(test)]
mod tests;
