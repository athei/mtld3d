//! The presentation pacer: when the show thread shows each clocked frame, and which it drops.
//!
//! Each window this device presents into on the clock has a pacer
//! ([`pacing`]), kept for as long as the device's ring on it. Asked about the
//! oldest frame, with the window's frames behind it, it says when to show it,
//! to drop it, or to ask again later, and it is told when the display showed
//! each frame it timed. It follows the display's refresh grid from those
//! times, so frames are shown at one latency and a backlog the display
//! leaves is drained.
//!
//! The show thread asks twice: once to know whose drawable to wait for, and
//! again with the drawable in hand ([`show_frame`]). The rate rule's bookings
//! ([`rate_rule`]) keep the tick that makes each refresh when the clock is
//! a whole multiple of the display, and move when the display's reports show
//! a kept tick early or late. What the pacer reads of the display, whether
//! it varies its refresh and whether the window server composites the
//! window, is followed on the main thread ([`follow_display`]).
//!
//! Lock order as the clock's: its `inner`, then a window's rings or its
//! rate rule's schedule.

mod compositing;
pub(super) mod pacing;

use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::{
    sync::{Arc, MutexGuard, PoisonError, Weak},
    time::{Duration, Instant},
};

use objc2::{MainThreadMarker, rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLDrawable, MTLTexture};
use objc2_quartz_core::CAMetalLayer;
use pacing::{
    Compositing,
    thinned::Move,
    window::{Display, Pacing, Waiting, WindowPacer},
};
#[cfg(test)]
pub(super) use pacing::{HEADROOM_NS, window::Pacing as Paced};

// The show thread's names come through the clock, whose own show thread
// this one stands in for.
use super::{
    CAMetalDrawable, ClockFrame, ClockInner, ClockState, IntoRetainedLayer, MTLCommandBuffer,
    MTLCommandQueue, NanosSetTimer, PresentTarget, RcBlock, apply_drawable_size, command,
    commit_copy, diagnostics, finish, log_drop, trace,
};
use crate::{
    LOG_TARGET,
    metal::{
        layer::{PresentClock, host_clock_now, host_seconds_at, host_seconds_to_ns},
        macdrv::attachment::{self, Attachment, clock_ring::CLOCK_SLOTS},
        record::DeviceRecord,
    },
};

/// The pacers of a device's windows on the clock, one per window it has a ring on.
pub struct Pacers(Vec<PacedWindow>);

/// A window this device has a ring on, and the pacer of the device's frames in it.
struct PacedWindow {
    att: Weak<Attachment>,
    pacer: WindowPacer,
}

impl Pacers {
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// `att`'s pacer, made the first time the window is asked about.
    fn of(&mut self, att: &Arc<Attachment>) -> &mut WindowPacer {
        let found = self
            .0
            .iter()
            .position(|window| window.att.as_ptr() == Arc::as_ptr(att));
        let index = found.unwrap_or_else(|| {
            self.0.retain(|window| window.att.strong_count() > 0);
            self.0.push(PacedWindow {
                att: Arc::downgrade(att),
                pacer: WindowPacer::new(),
            });
            self.0.len() - 1
        });
        &mut self.0[index].pacer
    }

    /// The window `att` and its pacer, if the device has a ring on it.
    fn find(&mut self, att: *const Attachment) -> Option<&mut PacedWindow> {
        self.0.iter_mut().find(|window| window.att.as_ptr() == att)
    }

    /// Forget the pacers of windows the device no longer has a ring on.
    pub fn keep(&mut self, windows: &[Weak<Attachment>]) {
        self.0.retain(|window| {
            windows
                .iter()
                .any(|kept| kept.as_ptr() == window.att.as_ptr())
        });
    }
}

/// What a window's pacer reads of its display, followed on the main thread ([`follow_display`]).
pub struct DisplayFacts {
    /// Whether the display varies its refresh ([`screen_adaptive`]).
    adaptive: AtomicBool,
    /// How the window server shows the layer, a [`Compositing`].
    compositing: AtomicU8,
}

impl DisplayFacts {
    pub const fn new() -> Self {
        Self {
            adaptive: AtomicBool::new(false),
            compositing: AtomicU8::new(Compositing::Unknown as u8),
        }
    }

    fn adaptive(&self) -> bool {
        self.adaptive.load(Ordering::Relaxed)
    }

    fn compositing(&self) -> Compositing {
        match self.compositing.load(Ordering::Relaxed) {
            1 => Compositing::Direct,
            2 => Compositing::Composited,
            _ => Compositing::Unknown,
        }
    }

    /// Store `compositing`; `true` when it changed.
    fn set_compositing(&self, compositing: Compositing) -> bool {
        self.compositing.swap(compositing as u8, Ordering::Relaxed) != compositing as u8
    }
}

/// Follow what `att`'s pacer reads of `screen`, the window's. **Main thread only.**
pub fn follow_display(
    att: &Arc<Attachment>,
    screen: &objc2_app_kit::NSScreen,
    mtm: MainThreadMarker,
) {
    att.presentation_pacer()
        .adaptive
        .store(screen_adaptive(screen), Ordering::Relaxed);
    follow_compositing(att, mtm);
}

/// Whether a screen varies its refresh: its longest refresh interval is over its shortest.
///
/// A `ProMotion` panel or an Adaptive-Sync display; one held at a fixed mode
/// reports the same interval for both.
fn screen_adaptive(screen: &objc2_app_kit::NSScreen) -> bool {
    screen.maximumRefreshInterval() > screen.minimumRefreshInterval() * 1.01
}

/// Read how the window server shows the layer. **Main thread only.**
///
/// Logged once per change, with whether the app is active: a window in the
/// background is composited.
fn follow_compositing(att: &Arc<Attachment>, mtm: MainThreadMarker) {
    // Only a clocked window's pacer reads the path.
    if att.present_clock().is_none() {
        return;
    }
    let Some(layer) = attachment::retain_layer(att, mtm) else {
        return;
    };
    let now = compositing::read(&layer);
    if att.presentation_pacer().set_compositing(now) {
        log::debug!(
            target: LOG_TARGET,
            "present: layer {:#x} is {now:?} (app active {})",
            att.layer(),
            objc2_app_kit::NSApplication::sharedApplication(mtm).isActive()
        );
    }
}

/// The clock's period in ns.
pub(super) fn period_ns(clock: PresentClock) -> u64 {
    Duration::try_from_secs_f64(clock.period_secs()).map_or(0, |period| {
        u64::try_from(period.as_nanos()).unwrap_or(u64::MAX)
    })
}

/// The display's refresh period in ns; 0 while its rate is unknown.
pub(super) fn refresh_ns(clock: PresentClock) -> u64 {
    if clock.display_micro_hz == 0 {
        return 0;
    }
    Duration::try_from_secs_f64(1e6 / f64::from(clock.display_micro_hz)).map_or(0, |refresh| {
        u64::try_from(refresh.as_nanos()).unwrap_or(u64::MAX)
    })
}

/// `tick` on the host clock, in ns.
pub(super) fn host_ns(tick: Instant) -> u64 {
    let (now, host_now) = host_clock_now();
    host_seconds_to_ns(host_seconds_at(tick, now, host_now))
}

/// Tell the pacer of `att`'s frames when its frame `seq` reached the screen.
///
/// Its copy completed on the GPU at `ready_ns` and it was shown at `shown_ns` (0: never).
/// Nothing when the device's ring on the window is gone, and its pacer with it.
///
/// When the frame shows the rate rule keeping a tick earlier than the
/// display needs, or one about to miss its refresh, its bookings move a
/// clock period (`pacing::thinned`), after the device's lock is let go.
pub(super) fn report(
    clock: &ClockState,
    att: *const Attachment,
    seq: u64,
    shown_ns: u64,
    ready_ns: u64,
) {
    let mut inner = clock.lock();
    let Some(window) = inner.pacers.find(att) else {
        return;
    };
    let moved = window.pacer.report(seq, shown_ns, ready_ns);
    let owner = window.att.upgrade();
    drop(inner);
    match (moved, owner) {
        (Some(Move::Later(period)), Some(owner)) => {
            shift_refresh(&owner, Duration::from_nanos(period), true);
        }
        (Some(Move::Earlier(period)), Some(owner)) => {
            shift_refresh(&owner, Duration::from_nanos(period), false);
        }
        _ => {}
    }
}

impl ClockInner {
    /// `att`'s queued frames, oldest first, as its pacer reads them, and how many.
    ///
    /// Another window's frames are not among them.
    pub(super) fn waiting_of(&self, att: &Arc<Attachment>) -> ([Waiting; CLOCK_SLOTS], usize) {
        let mut waiting = [Waiting::NONE; CLOCK_SLOTS];
        let mut count = 0;
        for (slot, frame) in waiting.iter_mut().zip(
            self.queue
                .iter()
                .filter(|frame| Arc::ptr_eq(&frame.att, att)),
        ) {
            *slot = Waiting {
                seq: frame.seq,
                tick_ns: frame.tick_ns,
                period_ns: period_ns(frame.clock),
                thinned_at_ns: frame.clock.outrun_refresh().map(|_| {
                    let at = frame.clock.show_target(frame.tick, frame.tick);
                    let headroom = at.saturating_duration_since(frame.tick).as_nanos();
                    frame
                        .tick_ns
                        .saturating_add(u64::try_from(headroom).unwrap_or(u64::MAX))
                }),
            };
            count += 1;
        }
        (waiting, count)
    }

    /// The `seq` of the oldest and the newest frame queued.
    fn ends(&self) -> (Option<u64>, Option<u64>) {
        (
            self.queue.front().map(|frame| frame.seq),
            self.queue.back().map(|frame| frame.seq),
        )
    }

    /// What each window's pacer says of its oldest frame at `now_ns`; `None` with no frame queued.
    ///
    /// The windows are asked in the order of their oldest frames, each
    /// pacer handed its window's frames alone, oldest first. The first frame
    /// shown or dropped is answered with its place in the queue; when every
    /// window waits, the soonest of their times is, at place 0. A window
    /// waiting holds no other window's frames.
    pub(super) fn pace(&mut self, now_ns: u64) -> Option<(usize, Pacing)> {
        let mut soonest: Option<u64> = None;
        for index in 0..self.queue.len() {
            let frame = &self.queue[index];
            if self
                .queue
                .iter()
                .take(index)
                .any(|before| Arc::ptr_eq(&before.att, &frame.att))
            {
                continue;
            }
            match self.ask(index, now_ns) {
                Pacing::Defer(until_ns) => {
                    soonest = Some(soonest.map_or(until_ns, |soonest| soonest.min(until_ns)));
                }
                pacing => return Some((index, pacing)),
            }
        }
        soonest.map(|until_ns| (0, Pacing::Defer(until_ns)))
    }

    /// What `att`'s pacer says of its oldest frame at `now_ns`, with that frame's place.
    ///
    /// `None` with none of `att`'s frames queued.
    fn pace_window(&mut self, att: &Arc<Attachment>, now_ns: u64) -> Option<(usize, Pacing)> {
        let index = self
            .queue
            .iter()
            .position(|frame| Arc::ptr_eq(&frame.att, att))?;
        Some((index, self.ask(index, now_ns)))
    }

    /// What the pacer of the frame at `index`, its window's oldest, says of it at `now_ns`.
    fn ask(&mut self, index: usize, now_ns: u64) -> Pacing {
        let frame = &self.queue[index];
        let att = Arc::clone(&frame.att);
        let display = Display {
            refresh_ns: refresh_ns(frame.clock),
            adaptive: att.presentation_pacer().adaptive(),
            path: att.presentation_pacer().compositing(),
        };
        let (waiting, count) = self.waiting_of(&att);
        self.pacers
            .of(&att)
            .schedule(&waiting[..count], display, now_ns)
    }

    /// The show thread commits `att`'s frame `seq`, as its pacer last chose.
    pub(super) fn commit(&mut self, att: &Arc<Attachment>, seq: u64) {
        if let Some(window) = self.pacers.find(Arc::as_ptr(att)) {
            window.pacer.commit(seq);
        }
    }

    /// The queued frame at `index`, its slot marked showing.
    pub(super) fn take_at(&mut self, index: usize) -> Option<ClockFrame> {
        let frame = self.queue.remove(index)?;
        self.queue.push_front(frame);
        self.take_front()
    }
}

/// Choose a frame, wait for a drawable, choose again and show it; `false` once the state stopped.
///
/// The window's pacer is asked twice: once to know whose drawable to wait
/// for, and again with the drawable in hand, so a frame that went stale
/// while the layer held its drawables (the compositor holding them longer)
/// gives way to the newest. Only the second choice is committed.
pub(super) fn show_frame(
    record: &Arc<DeviceRecord>,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
) -> bool {
    let state = record.present();
    let clock = &state.clock;
    let Some(Chosen {
        att,
        layer,
        slot_size,
    }) = choose(clock)
    else {
        return false;
    };
    if att.window_occluded() && !state.present_occluded {
        if let Some((frame, _)) = take_for(clock, &att) {
            finish(clock, frame, "drop-occluded");
        }
        return true;
    }
    // Sized here, not on the presenter, which measures the layer but never
    // writes it: `setDrawableSize:` with a new size waits while another
    // thread is inside `nextDrawable` on the same layer, and that would hold
    // a frame's `Present` past its tick. Frames queued before a resize are
    // shown at their own size.
    apply_drawable_size(&layer, slot_size);
    let mut drawable_wait_ns: u64 = 0;
    let drawable = {
        let _wait = NanosSetTimer::start(&raw mut drawable_wait_ns);
        layer.nextDrawable()
    };
    super::super::note_stall_edge(&clock.stalled, drawable.is_none());
    let Some((frame, at)) = take_for(clock, &att) else {
        return true;
    };
    let Some(drawable) = drawable else {
        finish(clock, frame, "drop-nodrawable");
        return true;
    };
    if let Err(outcome) = show(record, queue, &frame, at, &drawable, drawable_wait_ns) {
        finish(clock, frame, outcome);
    }
    true
}

/// The window of the frame the show thread first chose, and what it needs for a drawable.
struct Chosen {
    att: Arc<Attachment>,
    layer: Retained<CAMetalLayer>,
    /// The width and height of the frame's slot, which the drawable is sized to.
    slot_size: (u32, u32),
}

/// Wait for a frame to show, and name its window, layer and slot size; `None` once stopped.
///
/// Each window's pacer is asked about its oldest frame: a frame one drops
/// is freed here and they are asked again, and a later time waits until
/// then or until the queue changes, a newer frame queued or the oldest
/// given way. The frame stays queued: [`take_for`] takes it, or a newer one.
fn choose(clock: &ClockState) -> Option<Chosen> {
    let mut inner = clock.lock();
    loop {
        inner = clock
            .changed
            .wait_while(inner, |inner| inner.queue.is_empty() && !inner.stop)
            .unwrap_or_else(PoisonError::into_inner);
        if inner.stop {
            return None;
        }
        let (_, host_now) = host_clock_now();
        let now_ns = host_seconds_to_ns(host_now);
        let Some((index, pacing)) = inner.pace(now_ns) else {
            continue;
        };
        match pacing {
            Pacing::Show(_) => {
                let key = inner.key();
                let frame = &inner.queue[index];
                let att = Arc::clone(&frame.att);
                let found = IntoRetainedLayer::into_retained(frame.layer)
                    .ok_or("drop-layer")
                    .and_then(|layer| {
                        let slot = att.clock_rings().ring(key).texture(frame.slot);
                        Ok((layer, slot.ok_or("drop-slot")?))
                    });
                let (layer, slot) = match found {
                    Ok(found) => found,
                    Err(outcome) => {
                        let frame = inner.queue.remove(index).expect("the frame asked about");
                        drop(inner);
                        finish(clock, frame, outcome);
                        inner = clock.lock();
                        continue;
                    }
                };
                let slot_size = (
                    u32::try_from(slot.width()).expect("a slot is made from a u32 size"),
                    u32::try_from(slot.height()).expect("a slot is made from a u32 size"),
                );
                return Some(Chosen {
                    att,
                    layer,
                    slot_size,
                });
            }
            Pacing::Discard => inner = discard(clock, inner, index),
            Pacing::Defer(until_ns) => {
                let wait = Duration::from_nanos(until_ns.saturating_sub(now_ns));
                inner = wait_for_change(clock, inner, wait);
            }
        }
    }
}

/// Take `att`'s frame to show now, with the time its pacer gives it; `None` with none left.
///
/// [`show`] commits it with its pacer once nothing can stop its present.
///
/// Its pacer is asked again: a frame it drops is freed and the next asked
/// about, and a later time is waited for. `None` once stopped, or once the
/// window has no frame queued (a claim or a settle took them).
fn take_for(clock: &ClockState, att: &Arc<Attachment>) -> Option<(ClockFrame, Instant)> {
    let mut inner = clock.lock();
    loop {
        if inner.stop {
            return None;
        }
        let (now, host_now) = host_clock_now();
        let now_ns = host_seconds_to_ns(host_now);
        let (index, pacing) = inner.pace_window(att, now_ns)?;
        match pacing {
            Pacing::Show(at_ns) => {
                let at = instant_at(at_ns, now, now_ns);
                return inner.take_at(index).map(|frame| (frame, at));
            }
            Pacing::Discard => inner = discard(clock, inner, index),
            Pacing::Defer(until_ns) => {
                let wait = Duration::from_nanos(until_ns.saturating_sub(now_ns));
                inner = wait_for_change(clock, inner, wait);
            }
        }
    }
}

/// Drop the queued frame at `index` as its pacer said, and wake the waits; the lock again.
fn discard<'a>(
    clock: &'a ClockState,
    mut inner: MutexGuard<'a, ClockInner>,
    index: usize,
) -> MutexGuard<'a, ClockInner> {
    let Some(frame) = inner.queue.remove(index) else {
        return inner;
    };
    inner.free(&frame.att, frame.slot);
    drop(inner);
    clock.changed.notify_all();
    log_drop(&frame, "drop-paced");
    drop(frame);
    clock.lock()
}

/// Wait up to `wait` for the queue to change or the state to stop.
///
/// A change is a frame queued or the oldest gone: shown, given way to a
/// newer frame at a claim ([`claim`](super::claim)), or dropped by a
/// settle ([`settle`](super::settle)); each notifies, so a pacer asked
/// again sees the queue as it is.
pub(super) fn wait_for_change<'a>(
    clock: &'a ClockState,
    inner: MutexGuard<'a, ClockInner>,
    wait: Duration,
) -> MutexGuard<'a, ClockInner> {
    let ends = inner.ends();
    clock
        .changed
        .wait_timeout_while(inner, wait, |inner| !inner.stop && inner.ends() == ends)
        .unwrap_or_else(PoisonError::into_inner)
        .0
}

/// The moment of host time `at_ns`, through one moment `now` read as `now_ns`.
fn instant_at(at_ns: u64, now: Instant, now_ns: u64) -> Instant {
    if at_ns >= now_ns {
        now.checked_add(Duration::from_nanos(at_ns - now_ns))
            .unwrap_or(now)
    } else {
        now.checked_sub(Duration::from_nanos(now_ns - at_ns))
            .unwrap_or(now)
    }
}

/// Copy `frame`'s slot onto a drawable of its layer and present it at the frame's time.
///
/// `Err` names why the frame is dropped instead. An occluded window gets no
/// drawable, as an unclocked present into it does not: `nextDrawable` would
/// wait out its timeout for every frame and hold up every other window's. A
/// frame is shown however late it is taken or gets its drawable: only the
/// presenter's claim drops a frame for being behind ([`claim`](super::claim)).
/// The drawable was sized to the first frame chosen's slot before
/// `nextDrawable` ([`show_frame`]). The drawable is framebuffer-only, so the copy is a render pass
/// ([`command::encode_exact_copy`]); a drawable that does not fit the slot,
/// of another format after a display change, drops the frame and the next
/// one is written in the new format. The rate rule ([`rate_rule`]) ran
/// on the presenter before the frame got here. The buffer commits at once,
/// mostly a period or more before the frame's time; a commit near the tick
/// makes the display's intervals uneven. The commit frees the slot
/// ([`commit_copy`]). The buffer is not registered for the retirement
/// waits: an idle wait counts the copies in flight instead ([`settle`](super::settle)).
fn show(
    record: &Arc<DeviceRecord>,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    frame: &ClockFrame,
    at: Instant,
    drawable: &ProtocolObject<dyn CAMetalDrawable>,
    drawable_wait_ns: u64,
) -> Result<(), &'static str> {
    let state = record.present();
    let key = state.clock.lock().key();
    let slot_texture = frame
        .att
        .clock_rings()
        .ring(key)
        .texture(frame.slot)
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
    let (now, host_now) = host_clock_now();
    let show_target = at.max(now);
    let show_at = host_seconds_at(show_target, now, host_now);
    // When the copy completes on the GPU, the frame is ready: until then,
    // the commit's time.
    let ready_ns = Arc::new(AtomicU64::new(host_seconds_to_ns(host_now)));
    state.clock.lock().commit(&frame.att, frame.seq);
    report_when_shown(
        drawable,
        record,
        &frame.att,
        frame.seq,
        Arc::clone(&ready_ns),
    );
    cb.presentDrawable_atTime(ProtocolObject::from_ref(drawable), show_at);
    frame
        .att
        .clock_rings()
        .ring(key)
        .set_shown_until(show_target);
    command::note_drawable(
        drawable,
        record,
        frame.att.hwnd(),
        frame.seq,
        frame.source,
        drawable_wait_ns,
    );
    let owner = Arc::clone(record);
    let handler = RcBlock::new(
        move |cb: core::ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            // SAFETY: Metal invokes the block with the completed buffer; the
            // pointer is valid for the handler's duration.
            let end = unsafe { cb.as_ref() }.GPUEndTime();
            if end > 0.0 {
                ready_ns.store(host_seconds_to_ns(end), Ordering::Relaxed);
            }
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

/// Tell the pacer of `att`'s frames when the display showed `drawable`.
///
/// The drawable carries the window's frame `seq`, ready at `ready_ns` once its copy completed.
/// The presented handler runs on a Metal thread once the drawable is shown
/// or dropped (`presentedTime` 0). Registered before the drawable is
/// presented, as Metal requires.
fn report_when_shown(
    drawable: &ProtocolObject<dyn CAMetalDrawable>,
    record: &Arc<DeviceRecord>,
    att: &Arc<Attachment>,
    seq: u64,
    ready_ns: Arc<AtomicU64>,
) {
    let owner = Arc::clone(record);
    let window = Arc::downgrade(att);
    let handler = RcBlock::new(
        move |shown: core::ptr::NonNull<ProtocolObject<dyn MTLDrawable>>| {
            // SAFETY: Metal invokes the block with the presented drawable;
            // the pointer is valid for the handler's duration.
            let shown_ns = host_seconds_to_ns(unsafe { shown.as_ref() }.presentedTime());
            report(
                &owner.present().clock,
                window.as_ptr(),
                seq,
                shown_ns,
                ready_ns.load(Ordering::Relaxed),
            );
        },
    );
    // SAFETY: objc2 typed binding; Metal copies (retains) the block on
    // registration, so the local `handler` may drop when this returns.
    unsafe { drawable.addPresentedHandler(RcBlock::as_ptr(&handler)) };
}

/// `drop-rate` when `clock` outruns the display and no refresh is free for `att`'s frame at `tick`.
///
/// The clock's rule ([`super::rate_rule`]), with the bookings of
/// [`take_refresh`]: a frame that passes books its refresh, which stays
/// booked if the frame is dropped later.
pub fn rate_rule(att: &Attachment, clock: PresentClock, tick: Instant) -> Result<(), &'static str> {
    match clock.outrun_refresh() {
        Some(refresh)
            if !take_refresh(att, tick, refresh, Duration::from_nanos(period_ns(clock))) =>
        {
            Err("drop-rate")
        }
        _ => Ok(()),
    }
}

/// Whether the display has a refresh free for `att`'s frame with tick `tick`, booked if so.
///
/// What [`Attachment::take_refresh`] answers, for a clock of `period`.
///
/// A display whose refresh is a whole number of the clock's periods
/// (120 on 60) has its next refresh booked from the tick kept, half a
/// period before the tick that whole number later: the tick kept stays
/// the same one of each run however the clock and the display's
/// nominal rate drift, and only [`shift_refresh`] changes it. Booked a
/// refresh apart, the bookings would drift across the ticks and keep the
/// one between now and then on their own.
fn take_refresh(att: &Attachment, tick: Instant, refresh: Duration, period: Duration) -> bool {
    let taken = att.take_refresh(tick, refresh);
    if taken && let Some(ticks) = whole_ticks(refresh, period) {
        att.with_free_refresh(|free_at| {
            *free_at = (period * ticks)
                .checked_sub(period / 2)
                .and_then(|until| tick.checked_add(until));
        });
    }
    taken
}

/// Book `att`'s refreshes `by` later, or earlier: the rule keeps another tick for each.
///
/// Nothing while no refresh is booked.
fn shift_refresh(att: &Attachment, by: Duration, later: bool) {
    att.with_free_refresh(|free_at| {
        if let Some(free) = free_at.as_mut()
            && let Some(moved) = if later {
                free.checked_add(by)
            } else {
                free.checked_sub(by)
            }
        {
            *free = moved;
        }
    });
}

/// How many periods of a clock `period` long a display's `refresh` is, a whole number above one.
///
/// Within a hundredth of a period: a display's nominal rate and a clock
/// set to a multiple of it differ by far less.
fn whole_ticks(refresh: Duration, period: Duration) -> Option<u32> {
    let ratio = refresh.as_secs_f64() / period.as_secs_f64();
    let ticks = ratio.round();
    ((ratio - ticks).abs() <= 0.01 && ticks >= 2.0)
        .then(|| crate::metal::bounded_cast::f64_to_u32_saturating(ticks))
}
