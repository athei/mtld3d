//! Which tick of a thinned clock's ticks each refresh shows.
//!
//! A clock the rate rule thins on a fixed display has more ticks than the
//! display has refreshes, and the rule books one per refresh on a grid of
//! its own, at the display's nominal rate. The display's refreshes, and the
//! time a frame must be presented before one to make it, are another grid:
//! the two drift apart, so the rule keeps, for a while, a tick a clock
//! period earlier than one that would still have made the same refresh.
//! Such a frame waits a clock period longer than it needs to on the screen,
//! and at the top of the drift it holds its drawable past the pool's turn,
//! so the show thread waits on the pool and shows every frame later.
//!
//! The display's reports say which tick it should be. A frame shown at
//! least a clock period, and a margin, after the soonest any frame of the
//! window was shown after its time would have been shown on the same
//! refresh a tick later: the rule moves its bookings a clock period later
//! ([`Thinned::report`] answers the clock period), and keeps the later tick
//! of each pair from then on. A frame that finds its refresh gone shows a
//! refresh later, past the same mark, and moves the bookings back onto
//! the refresh it still makes. A frame shown a refresh or more past the
//! soonest waited behind a frame the display held: one frame is dropped
//! ([`Move::Drain`]) and the one held fills its refresh.
//!
//! A clock a little slower than the display's refreshes drifts the other
//! way: its frames are shown sooner and sooner after their times, until one
//! misses its refresh and the display shows a frame twice. The reports show
//! the drift coming: once frames drifting sooner, frame after frame, come
//! within [`EDGE_NS`] of the soonest, the rule books a clock period
//! earlier ([`Move::Earlier`]) and keeps the tick between, a half step on
//! the screen in place of a frame shown twice.
//!
//! A clock that keeps time with the display, or drifts the other way,
//! never shows how soon a frame could be shown: the first frame may have
//! just missed a refresh, and every frame after it waits a clock period
//! longer than it needs to. After [`PROBE_AFTER`] steady frames the rule
//! tries the later tick ([`Move::Later`]) when it could be shown sooner
//! than any frame yet and the display has not ruled that out. Shown a
//! clock period sooner, it stays; shown a refresh later, the display
//! showed a frame twice, the rule moves back, and tries no more.

use std::collections::VecDeque;

/// Frames shown and not yet reported that are kept for their reports.
const WATCHED: usize = 16;

/// How much later than the soonest a frame must be shown for its successor to make its refresh.
///
/// Beyond a clock period. `presentedTime`
/// is a refresh's time, steady to well under this on the panels measured.
pub const MARGIN_NS: u64 = 1_000_000;

/// How near the soonest a frame drifting sooner may be shown before the bookings move earlier.
///
/// A clock that drifts against the display moves each frame a few
/// microseconds, so the reports, two frames behind, see it coming.
pub const EDGE_NS: u64 = 500_000;

/// How much sooner each frame of a drift is shown than the one before, at most.
///
/// A drift moves a frame microseconds; a clock whose kept ticks fall
/// unevenly between refreshes (144 on 120) moves them milliseconds.
pub const DRIFT_STEP_NS: u64 = 250_000;

/// Steady frames without a move before the rule tries a later tick.
pub const PROBE_AFTER: u32 = 120;

/// Frames in a row, steady or drifting, before the bookings move.
///
/// One frame shown late by a hitch moves nothing.
pub const STREAK: u32 = 4;

/// Which way the rate rule's bookings move, by a clock period in ns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    /// Book later: a later tick still makes each refresh.
    Later(u64),
    /// Book earlier: the tick kept is about to miss its refresh.
    Earlier(u64),
    /// Drop one frame: the display holds a frame more than it needs.
    Drain,
}

/// A thinned frame chosen or shown, until its report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shown {
    seq: u64,
    tick_ns: u64,
    /// The time it was asked to be shown at, in host-clock ns.
    target_ns: u64,
    period_ns: u64,
    /// The display's refresh period.
    refresh_ns: u64,
}

/// The reports of one window's thinned frames, and when its bookings move.
#[derive(Debug, Default)]
pub struct Thinned {
    /// The frame last answered `Show`, until the show thread commits it.
    chosen: Option<Shown>,
    watches: VecDeque<Shown>,
    /// The soonest after its time any frame was shown, among frames ready in time.
    soonest_ns: Option<u64>,
    /// The tick of the newest frame chosen.
    newest_tick_ns: u64,
    /// Frames with ticks up to this were booked before the bookings last moved.
    moved_after_ns: u64,
    /// How long after its time the last frame reported was shown.
    last_after_ns: u64,
    /// Frames in a row each shown a little sooner after its time than the one before.
    drifting: u32,
    /// Frames in a row each shown within a drift step of the one before it, the first included.
    steady: u32,
    /// Frames reported since the bookings last moved.
    since_move: u32,
    /// How soon after its time a frame can not be shown, below the soonest seen.
    ///
    /// A frame's refresh was the first it could make, so the one before it
    /// was too soon; a later tick tried and missed is too soon too.
    too_soon_ns: Option<u64>,
    /// How long after its time the frame before a tried later tick was shown.
    trying: Option<u64>,
    /// A later tick tried missed its refresh: the rule tries no more.
    tried_out: bool,
}

impl Thinned {
    pub fn new() -> Self {
        Self::default()
    }

    /// The frame `seq`, tick `tick_ns` of a clock `period_ns` long, is shown at `target_ns`.
    ///
    /// The display refreshes every `refresh_ns`.
    pub fn chose(
        &mut self,
        seq: u64,
        tick_ns: u64,
        target_ns: u64,
        period_ns: u64,
        refresh_ns: u64,
    ) {
        self.newest_tick_ns = self.newest_tick_ns.max(tick_ns);
        self.chosen = Some(Shown {
            seq,
            tick_ns,
            target_ns,
            period_ns,
            refresh_ns,
        });
    }

    /// The show thread commits the frame `seq`.
    ///
    /// Whether it was the thinned frame last chosen.
    pub fn commit(&mut self, seq: u64) -> bool {
        let Some(shown) = self.chosen.take().filter(|shown| shown.seq == seq) else {
            return false;
        };
        if self.watches.len() == WATCHED {
            self.watches.pop_front();
        }
        self.watches.push_back(shown);
        true
    }

    /// The frame `seq`, ready on the GPU at `ready_ns`, was shown at `shown_ns` (0: never).
    ///
    /// Which way the rule should move its bookings, if at all. The frames
    /// already chosen by then were booked before, and count for nothing.
    pub fn report(&mut self, seq: u64, shown_ns: u64, ready_ns: u64) -> Option<Move> {
        while self.watches.front().is_some_and(|shown| shown.seq < seq) {
            self.watches.pop_front();
        }
        let shown = self
            .watches
            .front()
            .copied()
            .filter(|shown| shown.seq == seq)?;
        self.watches.pop_front();
        if shown_ns == 0 || shown.tick_ns <= self.moved_after_ns {
            return None;
        }
        let after = shown_ns.saturating_sub(shown.target_ns);
        // A frame ready after its time was held up before the display: its
        // own GPU work, or a wait for a drawable. It does not show how soon
        // the display shows a frame, but it does count against the mark.
        if ready_ns <= shown.target_ns {
            self.soonest_ns = Some(self.soonest_ns.map_or(after, |soonest| soonest.min(after)));
            self.too_soon_ns
                .get_or_insert_with(|| after.saturating_sub(shown.refresh_ns));
        }
        let drifts = after < self.last_after_ns && self.last_after_ns - after <= DRIFT_STEP_NS;
        self.drifting = if drifts { self.drifting + 1 } else { 0 };
        let steady = after.abs_diff(self.last_after_ns) <= DRIFT_STEP_NS;
        self.steady = if steady { self.steady + 1 } else { 1 };
        self.last_after_ns = after;
        self.since_move = self.since_move.saturating_add(1);
        if let Some(before) = self.trying.take()
            && after.saturating_add(shown.period_ns / 2) > before
        {
            // The later tick missed its refresh: back to the tick before.
            self.too_soon_ns = Some(before.saturating_sub(shown.period_ns));
            self.tried_out = true;
            return Some(self.moved(Move::Earlier(shown.period_ns)));
        }
        let soonest = self.soonest_ns?;
        let mark = soonest
            .saturating_add(shown.period_ns)
            .saturating_add(MARGIN_NS);
        if self.drifting >= STREAK && after < soonest.saturating_add(EDGE_NS) {
            return Some(self.moved(Move::Earlier(shown.period_ns)));
        }
        if after >= mark {
            // Frames on the wrong tick are shown the same time after theirs,
            // frame after frame; frames a stall held up are shown later or
            // sooner each as the stall clears, and say nothing of which tick.
            if self.steady < STREAK {
                return None;
            }
            // A frame shown about a refresh or more past the soonest could
            // have made the refresh before: the display held a frame in front
            // of it, and one frame fewer drains it, where a later tick would
            // only wait behind the same one.
            if after.saturating_add(MARGIN_NS) >= soonest.saturating_add(shown.refresh_ns) {
                return Some(self.moved(Move::Drain));
            }
            return Some(self.moved(Move::Later(shown.period_ns)));
        }
        let sooner = after.saturating_sub(shown.period_ns);
        let ruled_out = self
            .too_soon_ns
            .is_none_or(|too_soon| sooner <= too_soon.saturating_add(MARGIN_NS));
        if self.tried_out
            || self.since_move < PROBE_AFTER
            || self.steady < STREAK
            || sooner >= soonest
            || ruled_out
        {
            return None;
        }
        self.trying = Some(after);
        Some(self.moved(Move::Later(shown.period_ns)))
    }

    /// The bookings move: the frames already chosen were booked before, and the counts start over.
    const fn moved(&mut self, shift: Move) -> Move {
        self.moved_after_ns = self.newest_tick_ns;
        self.drifting = 0;
        self.steady = 0;
        self.since_move = 0;
        shift
    }
}

#[cfg(test)]
mod tests;
