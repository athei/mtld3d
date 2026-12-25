//! One window's pacer, asked about its oldest frame with the window's frames behind it.
//!
//! [`PresentPacer`] reads the frames waiting as a queue and makes every
//! choice for them; this puts it behind the show thread's loop, which takes
//! one frame at a time. The show thread asks about the oldest frame of the
//! device's queue and hands the pacer that frame's window's frames, oldest
//! first, so a frame of another window never counts as newer. When the pacer
//! drops the oldest it is dropped and the show thread asks again; when it
//! presents a frame it is the oldest, shown at the time the pacer names; when
//! it waits, the show thread asks again then, or as soon as the queue changes.
//! The pacer holds no queued frame: each call reads them afresh, so a frame
//! the presenter's claim or a window's leave takes away is simply not there.

use std::collections::VecDeque;

use super::{
    Compositing, FrameSchedule, Next, Present, PresentPacer, WaitingFrames, Watch,
    thinned::{Move, Thinned},
};
use crate::metal::{command::PRESENT_LOG_TARGET, macdrv::attachment::clock_ring::CLOCK_SLOTS};

/// Frames shown and not yet reported that a pacer keeps a watch for.
const WATCHED: usize = 16;
/// A frame of the window waiting to be shown.
#[derive(Clone, Copy)]
pub struct Waiting {
    pub seq: u64,
    /// The tick its `Present` returned on, in host-clock ns.
    pub tick_ns: u64,
    /// Its clock's period, in ns.
    pub period_ns: u64,
    /// When it is shown, if its clock outruns the display: its tick plus the clock's headroom.
    ///
    /// The rate rule drops the ticks the display has no refresh for
    /// (`PresentClock::outrun_refresh`) and keeps the rest a refresh apart,
    /// so none waits behind another; the headroom (`PresentClock::show_target`)
    /// leaves the copy room to finish before the refresh it is meant for.
    pub thinned_at_ns: Option<u64>,
}

/// The display under the window, as the pacer reads it at each call.
#[derive(Clone, Copy, Debug)]
pub struct Display {
    /// Its refresh period at its fastest, in ns (0: unknown).
    pub refresh_ns: u64,
    /// It varies its refresh (`ProMotion`, Adaptive-Sync).
    pub adaptive: bool,
    /// How the window reaches it.
    pub path: Compositing,
}

/// What happens to the oldest waiting frame.
#[derive(Debug, PartialEq, Eq)]
pub enum Pacing {
    /// Show it at this host time, or at once if that time has passed.
    Show(u64),
    /// Drop it unshown, and ask about the next.
    Discard,
    /// Ask again at this host time, always a later one, or once the queue changes.
    Defer(u64),
}

/// One window's frame pacing on one device.
pub struct WindowPacer {
    pacer: PresentPacer,
    /// The frame last answered [`Pacing::Show`], until the show thread commits it.
    chosen: Option<Present>,
    /// Frames shown, by `seq`, until their reports come.
    watches: VecDeque<(u64, Watch)>,
    /// The frames of a clock the rate rule thins, shown outside the pacer.
    thinned: Thinned,
    /// The next thinned frame is dropped: the display holds a frame more than it needs.
    drain: bool,
}

/// The window's frames waiting, as [`PresentPacer::next`] reads and drops them.
struct Asked {
    frames: [(u64, FrameSchedule); CLOCK_SLOTS],
    count: usize,
    dropped: bool,
}

impl WaitingFrames for Asked {
    fn count(&self) -> usize {
        self.count
    }

    fn frame(&self, index: usize) -> (u64, FrameSchedule) {
        self.frames[index]
    }

    fn retime(&mut self, index: usize, schedule: FrameSchedule) {
        self.frames[index].1 = schedule;
    }

    fn drop_frame(&mut self, index: usize) {
        // The pacer drops only the oldest, and the show thread asks again
        // once it is gone: the call ends with the first drop.
        if index == 0 {
            self.dropped = true;
            self.count = 0;
        }
    }
}

impl Waiting {
    /// No frame: a place in an array not yet filled.
    pub const NONE: Self = Self {
        seq: 0,
        tick_ns: 0,
        period_ns: 0,
        thinned_at_ns: None,
    };
}

impl WindowPacer {
    /// A pacer that has seen no frame.
    pub fn new() -> Self {
        Self {
            pacer: PresentPacer::new(),
            chosen: None,
            watches: VecDeque::with_capacity(WATCHED),
            thinned: Thinned::new(),
            drain: false,
        }
    }

    /// What to do with `frames[0]`, the window's oldest waiting frame, at `now_ns`.
    ///
    /// `frames` are the window's frames waiting, oldest first; past the
    /// ring's slots, the newest are not read.
    pub fn schedule(&mut self, frames: &[Waiting], display: Display, now_ns: u64) -> Pacing {
        let Some(oldest) = frames.first() else {
            return Pacing::Defer(now_ns.saturating_add(1));
        };
        let (refresh_ns, adaptive) = (display.refresh_ns, display.adaptive);
        // A clock the rate rule thins on a fixed display has a frame for
        // every refresh: each is shown in order a short headroom after its
        // tick, so the display's queue fills every refresh. A refresh the
        // display loses leaves the frames a refresh behind, and with one let
        // through per refresh nothing else would drain it: the display's
        // reports drop one frame ([`Thinned`]). A clock within the rule's
        // tolerance is not thinned and goes through the pacer, which drains
        // a backlog its own way.
        if !adaptive && let Some(at_ns) = oldest.thinned_at_ns {
            if self.drain {
                self.drain = false;
                return Pacing::Discard;
            }
            self.thinned.chose(
                oldest.seq,
                oldest.tick_ns,
                at_ns,
                oldest.period_ns,
                refresh_ns,
            );
            return Pacing::Show(at_ns);
        }
        let mut asked = Asked {
            frames: [(0, FrameSchedule::NONE); CLOCK_SLOTS],
            count: frames.len().min(CLOCK_SLOTS),
            dropped: false,
        };
        for (slot, frame) in asked.frames.iter_mut().zip(frames) {
            *slot = (
                frame.seq,
                FrameSchedule::for_frame(frame.tick_ns, frame.period_ns),
            );
        }
        let next = self
            .pacer
            .next(&mut asked, now_ns, refresh_ns, adaptive, display.path);
        self.log_events();
        if asked.dropped {
            return Pacing::Discard;
        }
        match next {
            Next::Present(present) => {
                let at_ns = present.schedule.at_ns;
                self.chosen = Some(present);
                Pacing::Show(at_ns)
            }
            Next::Wait { until_ns } => Pacing::Defer(until_ns),
            Next::Idle => Pacing::Defer(now_ns.saturating_add(1)),
        }
    }

    /// The show thread commits the frame `seq`, the last one answered [`Pacing::Show`].
    ///
    /// The show thread asks, waits for a drawable, and asks again: the frame
    /// it commits is the one chosen with the drawable in hand, and a frame
    /// that went stale while it waited gave way at the second asking.
    pub fn commit(&mut self, seq: u64) {
        if self.thinned.commit(seq) {
            return;
        }
        let Some(present) = self.chosen.take().filter(|present| present.seq == seq) else {
            return;
        };
        if let Some(watch) = self.pacer.committed(&present) {
            if self.watches.len() == WATCHED {
                self.watches.pop_front();
            }
            self.watches.push_back((seq, watch));
        }
    }

    /// The frame `seq`, its copy done on the GPU at `ready_ns`, was shown at `shown_ns` (0: never).
    ///
    /// A frame ready late for its time, after its own GPU work or a wait for
    /// a drawable, says nothing about the display's latency.
    ///
    /// Which way the rate rule should move the window's bookings ([`Thinned::report`]).
    pub fn report(&mut self, seq: u64, shown_ns: u64, ready_ns: u64) -> Option<Move> {
        if let Some(shift) = self.thinned.report(seq, shown_ns, ready_ns) {
            log::debug!(target: PRESENT_LOG_TARGET, "pacer: frame {seq:#x}: {shift:?}");
            if shift == Move::Drain {
                self.drain = true;
                return None;
            }
            return Some(shift);
        }
        while self
            .watches
            .front()
            .is_some_and(|&(watched, _)| watched < seq)
        {
            self.watches.pop_front();
        }
        if self
            .watches
            .front()
            .is_some_and(|&(watched, _)| watched == seq)
            && let Some((_, watch)) = self.watches.pop_front()
        {
            self.pacer.shown(&watch, shown_ns, ready_ns);
            self.log_events();
        }
        None
    }

    /// Log the pacer's events: how it follows the display, for a pacing trace.
    fn log_events(&mut self) {
        for event in self.pacer.take_events() {
            log::debug!(target: PRESENT_LOG_TARGET, "pacer: {event}");
        }
    }
}

#[cfg(test)]
mod tests;
