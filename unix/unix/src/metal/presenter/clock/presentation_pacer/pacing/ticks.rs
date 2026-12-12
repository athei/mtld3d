//! Frames on a panel that refreshes on the ticks of its own clock.
//!
//! A `ProMotion` panel shows a frame on the first tick of its 240 Hz clock at
//! or after the frame reaches it, two or more ticks after the refresh before.
//! The game's clock and the panel's are not locked together (the game keeps
//! its cabinet's rate), so this is a crossing between two clock domains, done
//! the way a serial receiver samples a line:
//!
//! * **Track the other clock's phase.** Every frame shown lands on a tick,
//!   and its `presentedTime` is exact to tens of microseconds, so where the
//!   ticks fall is known from the reports, followed by a loop of low gain.
//! * **Never aim at an edge.** A frame is handed a time half a tick before
//!   the tick it is meant for. A time on a tick lands on it or the next as
//!   the frame happens to arrive, and frames alternate 3 and 5 ticks apart;
//!   a time just past the tick before lands on that one, as the panel takes
//!   a frame due up to half a millisecond after a tick on it.
//! * **Choose the tick with hysteresis.** Each frame takes the tick at the
//!   same lead over its own time as the frame before, while that lead stays
//!   within a band a tick and [`HYSTERESIS_NS`] wide. The clocks' drift moves the lead
//!   slowly across the band, and once it leaves, the next frame takes the
//!   other end: one gap a tick long or short per wrap of the drift, not one
//!   per frame.

/// How far past a tick's width the band of leads reaches.
///
/// The frames' own times are exact, so the band only has to outlast the
/// jitter of the ticks' phase as the reports place it; a target stays within
/// a tick of the first tick a frame could make.
const HYSTERESIS_NS: u64 = 250_000;

/// Frames on their ticks after a drain within which lateness again is the latency's.
///
/// Half a second at 120 Hz.
const DRAIN_MEMORY: u32 = 64;

/// Frames in a row on the wrong tick, the same way, that resync the schedule.
pub(super) const VOTES: u32 = 2;

/// Frames in a row queued after a drain that set the latency thought to what they took.
///
/// More than [`VOTES`]: a compositor's latency lasts, while a `ProMotion`
/// panel's judder and the frames of a schedule still finding the ticks are
/// late two in a row at most.
const MEASURE_VOTES: u32 = 4;

/// Drains in a row that leave the lateness as it was before it is taken for latency.
///
/// A display can hold several frames more than it was given ticks for,
/// each drain taking out one and the frames after it a refresh less late,
/// and a game that falls behind leaves queue after queue, each drained and
/// followed by frames on their ticks. A compositor's latency outlasts any
/// number of drains, the frames after each as late as before it.
const DRAINS: u32 = 2;

/// Frames at one latency, changing nothing, that make it a floor a later raise can go back to.
const FLOOR_STEADY: u32 = 60;

/// Where a frame meant for a tick was shown.
pub(super) enum Landed {
    OnTick,
    /// A tick or more after it, by itself: its time and latency came after the tick.
    Late,
    /// A tick or more before it: its time and latency came before the tick before.
    Early,
    /// A refresh after the frame before, past its tick.
    ///
    /// The display holds a frame more than it was given ticks for.
    Queued,
}

/// What the schedule does about frames on the wrong tick.
pub(super) enum Resync {
    None,
    /// The latency thought moved half a tick.
    Latency,
    /// The display holds a frame more than it was given ticks for: a frame is dropped.
    Drain,
    /// Both: lateness a drain did not end is the latency's.
    LatencyAndDrain,
}

/// How late a presenter waiting for a time may wake.
const WAKE_SLACK_NS: u64 = 500_000;

/// Frames in a row shown off the ticks that show a display not of ticks.
pub(super) const OFF_TICKS_LIMIT: u32 = 3;

bitflags::bitflags! {
    /// What the last frames late in a row showed.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct RunFlags: u8 {
        /// A queued frame is among them.
        const QUEUED = 1 << 0;
        /// One had its GPU work done into its tick's last half.
        const GPU_LATE = 1 << 1;
    }
}

/// The schedule of frames on a panel of ticks.
pub(super) struct Ticks {
    /// The panel's tick (0: not a panel of ticks).
    tick_ns: u64,
    /// A tick's time, as the reports place it.
    phase_ns: u64,
    /// The last target's lead over its frame's own time (0: none chosen yet).
    lead_ns: u64,
    /// Frames in a row shown more than a quarter tick off the ticks.
    off_run: u32,
    /// How long a frame is thought to take from its time to the panel.
    latency_ns: u64,
    /// The last frames on the wrong tick: how, and how many in a row.
    votes: (Landed, u32),
    /// Frames on their ticks still to come before a drain is forgotten (0: none to remember).
    drained: u32,
    /// Drains in a row with no frame on its tick between them, none of which made frames less late.
    drains: u32,
    /// What the frames late before the last drain took at the least ([`Self::run_took_ns`]).
    drain_took_ns: u64,
    /// What the last frames late in a row showed ([`RunFlags`]).
    run: RunFlags,
    /// The least time from its handed time to the panel of the last frames late in a row.
    run_took_ns: u64,
    /// The latency thought before the frames came late and raised it (`None`: not raised).
    ///
    /// A compositor that takes the window raises the latency, and once it
    /// lets go nothing shows it: frames handed for the later tick land on
    /// it. The schedule goes back to this when told the window is direct
    /// again, or when a try at it holds ([`Self::lower_to_floor`]).
    floor_ns: Option<u64>,
    /// Frames since the latency thought last changed that changed nothing.
    ///
    /// A frame a panel holds a tick by its own choice counts, as it moves
    /// nothing: a juddering `ProMotion` panel shows every other one so.
    steady: u32,
}

impl Ticks {
    /// No panel of ticks.
    pub(super) const NONE: Self = Self {
        tick_ns: 0,
        phase_ns: 0,
        lead_ns: 0,
        off_run: 0,
        latency_ns: 0,
        votes: (Landed::OnTick, 0),
        drained: 0,
        drains: 0,
        drain_took_ns: 0,
        run: RunFlags::empty(),
        run_took_ns: 0,
        floor_ns: None,
        steady: 0,
    };

    /// Ticks of `tick_ns`, one of them at `shown_ns`.
    ///
    /// The frame after it takes the first tick the least lead allows.
    pub(super) const fn new(tick_ns: u64, shown_ns: u64) -> Self {
        Self {
            tick_ns,
            phase_ns: shown_ns,
            lead_ns: 0,
            off_run: 0,
            latency_ns: 0,
            votes: (Landed::OnTick, 0),
            drained: 0,
            drains: 0,
            drain_took_ns: 0,
            run: RunFlags::empty(),
            run_took_ns: 0,
            floor_ns: None,
            steady: 0,
        }
    }

    /// Whether frames are scheduled on ticks.
    pub(super) const fn known(&self) -> bool {
        self.tick_ns != 0
    }

    /// The first tick at or after `t`.
    pub(super) const fn up(&self, t: u64) -> u64 {
        let tick = self.tick_ns;
        if t <= self.phase_ns {
            self.phase_ns - (self.phase_ns - t) / tick * tick
        } else {
            self.phase_ns + (t - self.phase_ns).div_ceil(tick) * tick
        }
    }

    /// The tick nearest `t`.
    const fn nearest(&self, t: u64) -> u64 {
        self.up(t.saturating_sub(self.tick_ns / 2))
    }

    /// How long before its target a frame is handed its time, the least lead a target may have.
    ///
    /// The latency thought and half a tick: the frame reaches the panel mid
    /// way through the tick before its own, as a UART samples a bit at its
    /// middle, so an error of under half a tick in the latency thought
    /// still lands it on its tick. A frame's time is never before its own.
    const fn need(&self) -> u64 {
        self.latency_ns.saturating_add(self.tick_ns / 2)
    }

    /// How long a frame is thought to take from its time to the panel.
    pub(super) const fn latency(&self) -> u64 {
        self.latency_ns
    }

    /// The tick for a frame of own time `own_ns`, reaching the panel no sooner than `soonest_ns`.
    ///
    /// The tick at the last frame's lead while that lead stays within the
    /// band; the first tick the least lead allows when it has left it.
    pub(super) const fn target(&self, own_ns: u64, soonest_ns: u64) -> u64 {
        let least = own_ns + self.need();
        let fresh = self.up(least);
        let chosen = if self.lead_ns == 0 {
            fresh
        } else {
            let kept = self.nearest(own_ns + self.lead_ns);
            if kept >= least && kept < least + self.tick_ns + HYSTERESIS_NS {
                kept
            } else {
                fresh
            }
        };
        // A frame committed late takes the first tick it can still reach.
        let late = self.up(soonest_ns + HYSTERESIS_NS);
        if late > chosen { late } else { chosen }
    }

    /// Whether `target_ns` is past the band for a frame of own time `own_ns`.
    pub(super) const fn behind(&self, own_ns: u64, target_ns: u64) -> bool {
        target_ns >= own_ns + self.need() + self.tick_ns + HYSTERESIS_NS
    }

    /// The frame of own time `own_ns` takes `target_ns`: later frames keep its lead.
    pub(super) const fn keep(&mut self, own_ns: u64, target_ns: u64) {
        self.lead_ns = target_ns.saturating_sub(own_ns);
    }

    /// The time handed to `presentDrawable atTime:` for the frame meant for `target_ns`.
    pub(super) const fn request(&self, target_ns: u64) -> u64 {
        target_ns.saturating_sub(self.need())
    }

    /// The last commit, `margin_ns` before it reaches the panel, that makes the tick `target_ns`.
    ///
    /// [`WAKE_SLACK_NS`] sooner, as a presenter waiting for it may wake that late.
    pub(super) const fn deadline(target_ns: u64, margin_ns: u64) -> u64 {
        target_ns.saturating_sub(HYSTERESIS_NS + margin_ns + WAKE_SLACK_NS)
    }

    /// A frame was shown at `shown_ns`: the ticks' phase follows it.
    ///
    /// An eighth of the way, so a report's jitter moves the phase little and
    /// a panel clock's drift from its nominal tick is followed. One more than
    /// a quarter tick off is not on a tick, and moves nothing; whether
    /// [`OFF_TICKS_LIMIT`] have come in a row, as on a display that starts a
    /// refresh for each frame.
    pub(super) const fn observe(&mut self, shown_ns: u64) -> bool {
        let on = self.nearest(shown_ns);
        let quarter = self.tick_ns / 4;
        if shown_ns.abs_diff(on) > quarter {
            self.off_run += 1;
            return self.off_run >= OFF_TICKS_LIMIT;
        }
        self.off_run = 0;
        self.phase_ns = if shown_ns >= on {
            on + (shown_ns - on) / 8
        } else {
            on - (on - shown_ns) / 8
        };
        false
    }

    /// A frame meant for a tick was shown on another, `how`: what the schedule does about it.
    ///
    /// One frame on the wrong tick changes nothing; [`VOTES`] in a row the
    /// same way do, so a panel that holds every other frame a tick by its
    /// own choice (a `ProMotion` panel's judder at 60 Hz) moves nothing.
    /// Frames late with a queued one among them show a queue: it is drained
    /// first. Late again right after, the lateness is the latency's: it
    /// grows half a tick, and the queue that left is drained too. Late with
    /// none queued (a panel that shows each frame on its own tick), the
    /// latency grows at once.
    ///
    /// Late again, queued or not, while a drain is remembered, the drain did
    /// not end it: no queue is behind it, the latency is. A compositor that
    /// takes the window looks like a queue from the first frame on, and
    /// draining again only drops frames. The latency thought becomes what
    /// the late frames took from their handed time to the panel, `took_ns`
    /// at the least, less half a tick: the panel shows a frame on the first
    /// tick at or after it arrives, so what a frame took is its latency and
    /// up to a tick more. A frame whose GPU work was done into its tick's
    /// last half (`gpu_late`) was late by it, not by the latency, and a run
    /// with one in it is drained as before.
    pub(super) const fn landed(&mut self, how: &Landed, took_ns: u64, gpu_late: bool) -> Resync {
        let resync = self.land(how, took_ns, gpu_late);
        // A latency change starts the count again itself; a drain leaves
        // the latency as it was.
        if matches!(resync, Resync::None) {
            self.steady = self.steady.saturating_add(1);
        }
        resync
    }

    /// What [`Self::landed`] does, but for counting the frames that change nothing.
    const fn land(&mut self, how: &Landed, took_ns: u64, gpu_late: bool) -> Resync {
        match how {
            Landed::OnTick => {
                self.votes = (Landed::OnTick, 0);
                self.drained = self.drained.saturating_sub(1);
                // A frame on its tick after a drain: the drain ended the lateness.
                self.drains = 0;
                Resync::None
            }
            Landed::Early => {
                let run = if matches!(self.votes.0, Landed::Early) {
                    self.votes.1 + 1
                } else {
                    1
                };
                if run < VOTES {
                    self.votes = (Landed::Early, run);
                    return Resync::None;
                }
                self.votes = (Landed::OnTick, 0);
                self.latency_ns = self.latency_ns.saturating_sub(self.tick_ns / 2);
                self.steady = 0;
                if let Some(floor) = self.floor_ns
                    && self.latency_ns <= floor
                {
                    self.floor_ns = None;
                }
                Resync::Latency
            }
            Landed::Late | Landed::Queued => {
                let behind = matches!(self.votes.0, Landed::Late | Landed::Queued);
                let (first_late, run) = if behind {
                    (matches!(self.votes.0, Landed::Late), self.votes.1 + 1)
                } else {
                    self.run = RunFlags::empty();
                    self.run_took_ns = took_ns;
                    (matches!(how, Landed::Late), 1)
                };
                if took_ns < self.run_took_ns {
                    self.run_took_ns = took_ns;
                }
                if gpu_late {
                    self.run = self.run.union(RunFlags::GPU_LATE);
                }
                if matches!(how, Landed::Queued) {
                    self.run = self.run.union(RunFlags::QUEUED);
                }
                // Frames as late as before the last drain, or later.
                let unmoved = self.run_took_ns + self.tick_ns / 2 > self.drain_took_ns;
                let measuring = self.drains >= DRAINS
                    && unmoved
                    && !first_late
                    && !self.run.contains(RunFlags::GPU_LATE);
                if run < VOTES || (measuring && run < MEASURE_VOTES) {
                    self.votes = (
                        if first_late {
                            Landed::Late
                        } else {
                            Landed::Queued
                        },
                        run,
                    );
                    return Resync::None;
                }
                self.votes = (Landed::OnTick, 0);
                if self.drained > 0 && first_late {
                    // Late by itself again soon after a drain: the margin
                    // is too thin for the latency, not a queue.
                    self.drained = DRAIN_MEMORY;
                    self.raise(self.latency_ns.saturating_add(self.tick_ns / 2));
                    if self.run.contains(RunFlags::QUEUED) {
                        Resync::LatencyAndDrain
                    } else {
                        Resync::Latency
                    }
                } else if measuring {
                    // Queued from the first frame again after drains in a
                    // row: they left the lateness as it was.
                    self.drained = DRAIN_MEMORY;
                    let took = self.run_took_ns.saturating_sub(self.tick_ns / 2);
                    if took > self.latency_ns {
                        self.raise(took);
                    }
                    Resync::Latency
                } else if self.run.contains(RunFlags::QUEUED) {
                    self.drained = DRAIN_MEMORY;
                    // A drain the frames after came less late from took a
                    // frame out of a queue: it starts the count again.
                    self.drains = if self.drains == 0 || unmoved {
                        self.drains + 1
                    } else {
                        1
                    };
                    self.drain_took_ns = self.run_took_ns;
                    Resync::Drain
                } else {
                    self.raise(self.latency_ns.saturating_add(self.tick_ns / 2));
                    Resync::Latency
                }
            }
        }
    }

    /// The latency thought becomes `latency_ns`, more than it was.
    ///
    /// One that frames kept to for [`FLOOR_STEADY`] is the floor, unless
    /// one already is: a schedule still finding its latency has none.
    const fn raise(&mut self, latency_ns: u64) {
        if self.floor_ns.is_none() && self.steady >= FLOOR_STEADY {
            self.floor_ns = Some(self.latency_ns);
        }
        self.latency_ns = latency_ns;
        self.steady = 0;
    }

    /// The latency thought now is the floor to go back to, unless one is set.
    ///
    /// Called when the compositor just took the window.
    ///
    /// The path is read now and then, so the compositor's raise can come
    /// before the read that says it took the window; the floor that raise
    /// kept is the one to go back to.
    pub(super) const fn mark_floor(&mut self) {
        if self.floor_ns.is_none() {
            self.floor_ns = Some(self.latency_ns);
        }
    }

    /// The latency thought before frames came late and raised it, if they did.
    pub(super) const fn floor(&self) -> Option<u64> {
        self.floor_ns
    }

    /// The latency thought goes back to the floor; the next frame takes the first tick it allows.
    ///
    /// The lead kept from the raised latency would hold the frames a tick
    /// late for good: within the band, a frame keeps the later tick rather
    /// than give way. The votes and drains of the raised schedule are
    /// forgotten. The caller drops a frame, so the next can come a tick
    /// sooner.
    pub(super) const fn lower_to_floor(&mut self) {
        if let Some(floor) = self.floor_ns {
            self.latency_ns = floor;
        }
        self.floor_ns = None;
        self.lead_ns = 0;
        self.votes = (Landed::OnTick, 0);
        self.drained = 0;
        self.drains = 0;
        self.steady = 0;
    }

    /// A try at the floor failed: the latency and floor go back to `latency_ns` and `floor_ns`.
    pub(super) const fn restore(&mut self, latency_ns: u64, floor_ns: u64) {
        self.latency_ns = latency_ns;
        self.floor_ns = Some(floor_ns);
        self.lead_ns = 0;
        self.votes = (Landed::OnTick, 0);
        self.steady = 0;
    }

    /// The tick and the lead.
    pub(super) const fn parts(&self) -> (u64, u64) {
        (self.tick_ns, self.lead_ns)
    }
}
