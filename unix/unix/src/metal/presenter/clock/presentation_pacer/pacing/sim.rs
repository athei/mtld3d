//! A torture simulator for the pacer: a game, a GPU, the presenter thread and a display.
//!
//! The game's `Present` returns as the real [`TickClock`] says, the
//! presenter's choices are the real [`PresentPacer`]'s, and everything else
//! is a model, deterministic from a seed. Each run ends with [`check`], the
//! oracle, which names the first invariant a run breaks.
//!
//! The models, all times in host-clock nanoseconds:
//!
//! * **Game.** Each frame wakes when its last `Present` returned, plus a
//!   sleep jitter of up to half a millisecond, works for a share of the clock
//!   period plus up to 15 % more, and calls `Present`, which takes the first
//!   tick of the clock at or after it, as the present clock gives one. A hitch adds whole
//!   ticks and most of another to one frame; a load stall adds seconds; a slow
//!   stretch makes frames take longer than the period.
//! * **Submit and GPU.** A frame reaches the presenter's queue up to a
//!   millisecond after its `Present`, in order. Its GPU work runs after the
//!   frame before's, for a base time plus up to half as much again; a late
//!   stretch adds enough to finish past the headroom. The present's own GPU
//!   work takes [`PRESENT_GPU_NS`] after both the commit and the frame's work.
//! * **Copy ring.** A fourth frame waiting drops the oldest, as the
//!   present clock's claim finds every one of its three slots held by a
//!   frame still waiting.
//! * **Presenter thread.** It waits for a frame, asks the pacer for the
//!   frame to present or the time to wait for, takes a drawable, asks again
//!   with it in hand, and commits the frame the second answer names. Each
//!   wake from a wait costs a latency of its own. Three drawables:
//!   one is free again once a later frame replaces its frame on screen,
//!   or, for a frame never shown, once its refresh passes.
//!   A present completes on the GPU when its work is done, and not before
//!   the display has shown the frame ahead of it in the display's queue: a
//!   present waits about a refresh only while another waits for the display.
//! * **Display.** A frame is shown on the first refresh at or after its time
//!   (or when its present is done, if later) plus a compositor latency, one
//!   frame a refresh, in order (`presentDrawable:atTime:`). A fixed rate is a
//!   rational period at a random phase, so its drift against the clock is
//!   real. An adaptive panel held at a rate is a fixed one whose refreshes
//!   each land up to a jitter off the grid. A free adaptive panel starts a
//!   refresh for a frame at once, no sooner than its shortest interval after
//!   the last refresh; with no frame for its longest interval it repeats the
//!   last one, which starts the shortest interval again. A `ProMotion` panel
//!   refreshes on the ticks of a 240 Hz clock, two or more ticks apart: a
//!   frame is shown on the first tick at or after it reaches the panel and
//!   two ticks after the last refresh (and one due a hair after a tick, up to
//!   [`PROMOTION_LATCH_NS`], on that tick), so a frame a hair late for a tick
//!   is shown a tick later, and its compositor may take up to a millisecond
//!   more for some frames. The presenter is told the fixed period, the free panel's
//!   shortest interval, or for the `ProMotion` panel its own (two ticks) or
//!   a display mode's rate the host named (four ticks: 60 Hz).
//! * **Presented handler.** It runs half a millisecond after the refresh,
//!   and reports the refresh's time give or take a jitter, or 0 for a
//!   drawable never shown, which takes no refresh.

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, VecDeque},
    fmt::Write as _,
};

use clock_model::{ClockCounts, ClockPeriod, TickClock, rate_label};

use super::{Compositing, FrameSchedule, Next, PresentPacer, WaitingFrames, Watch, headroom_ns};
use crate::metal::macdrv::attachment::clock_ring::CLOCK_SLOTS;

pub mod clock_model;

/// Frames at the start no invariant judges: the clock's first ticks are taken at once.
pub const WARMUP: u32 = 30;

/// Frames after a disturbance in which pacing may still be off: then every frame is on its slot.
///
/// A hitch's catch-up frames are themselves disturbed, so the count starts
/// once the game is on its ticks again. A frame's presented handler runs a
/// refresh or so after its commit, while up to three frames are already
/// committed behind it, and one more shows the result.
pub const K: u32 = 10;

/// The present's own GPU work: the copy into the drawable.
const PRESENT_GPU_NS: u64 = 300_000;

/// A presenter iteration that commits nothing.
const OP_NS: u64 = 30_000;

/// A presenter iteration that commits a frame.
const COMMIT_NS: u64 = 150_000;

/// `nextDrawable` when a drawable is free.
const DRAWABLE_NS: u64 = 20_000;

/// From a refresh to its presented handler running.
const HANDLER_NS: u64 = 500_000;

/// The drawables a layer hands out.
const DRAWABLES: usize = 3;

/// The slots of the presenter's copy ring: a frame more than this waiting drops the oldest.
const COPY_SLOTS: usize = CLOCK_SLOTS;

/// When the game's first frame comes.
const START_NS: u64 = 1_000_000_000;

/// When the display's refreshes begin, before its phase.
const DISPLAY_START_NS: u64 = 500_000_000;

/// The streams of the counter-based generator.
const WAKE: u64 = 1;
const CPU: u64 = 2;
const SUBMIT: u64 = 3;
const GPU: u64 = 4;
const PRESENTER: u64 = 5;
const HELD: u64 = 6;
const SHOWN: u64 = 7;
const COMPOSITOR: u64 = 8;
const COMPOSITOR_LATE: u64 = 9;

/// A display, as Core Animation shows a layer's frames on it.
#[derive(Clone, Copy, Debug)]
pub enum Display {
    /// A fixed rate; the first refresh comes `phase_ns` after the display starts.
    Fixed { period: ClockPeriod, phase_ns: u64 },
    /// An adaptive panel held at a rate: each refresh lands up to `jitter_ns` off the grid.
    Held {
        period: ClockPeriod,
        phase_ns: u64,
        jitter_ns: u64,
    },
    /// An adaptive panel free to start a refresh between `min_ns` and `max_ns` after the last.
    Free { min_ns: u64, max_ns: u64 },
    /// A `ProMotion` panel: refreshes on ticks of a 240 Hz clock, at least two ticks apart.
    ///
    /// A frame is shown on the first tick at or after it reaches the panel,
    /// two or more after the last refresh: one a hair late for a tick waits
    /// for the next, so the panel's refreshes move a tick, half its fastest
    /// refresh, and the ones after follow from there. The presenter is told
    /// a refresh of `told_ticks` ticks: 2, the panel's fastest, or the rate
    /// of a display mode the host named (4 for 60 Hz).
    ///
    /// With `judder`, the panel keeps three and five ticks between refreshes
    /// in turn, as macOS has a `ProMotion` panel do for a 60 Hz game: every
    /// other frame a tick late, however early it comes.
    ProMotion {
        phase_ns: u64,
        told_ticks: u64,
        judder: bool,
    },
}

/// Wraps a `ProMotion` panel's frames may take while the pacer learns how late frames come.
const PROMOTION_LEARNING_WRAPS: u64 = 2;

/// How long a queue a disturbance leaves may hold frames late: frames, then runs.
const QUEUE_RUN: u32 = 8;
const RETEST_RUN: u32 = 60;
const MAX_RETEST_DOUBLINGS: u32 = 5;

/// How far before a frame's time and latency a refresh of the grid may fall and still show it.
const GRID_SLACK_NS: u64 = 100_000;

/// Slack for a refresh rounded to whole nanoseconds.
const ROUNDING_NS: u64 = 1_000;

/// A `ProMotion` panel's tick, to the nanosecond.
pub const PROMOTION_TICK_NS: u64 = 4_166_667;

/// How long after a tick a `ProMotion` panel's frame may be due and still be shown on it.
///
/// A `MacBook Pro`'s panel showed frames on the tick up to 476 us before the
/// time they were handed, which fell just after it.
pub const PROMOTION_LATCH_NS: u64 = 500_000;

/// A `ProMotion` panel's tick: 240 Hz.
fn promotion_tick() -> ClockPeriod {
    ClockPeriod::from_hz(240, 1).expect("a rate")
}

/// Something that throws the game, the GPU, the presenter or the display off its steady pace.
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    /// One frame takes `ticks` ticks and 87 % of another longer.
    Hitch { ticks: u32 },
    /// One frame takes `ms` milliseconds longer: a load.
    Stall { ms: u32 },
    /// `frames` frames take `permille` thousandths of the period each.
    Slow { frames: u32, permille: u32 },
    /// `frames` frames' GPU work takes `extra_ns` longer.
    GpuLate { frames: u32, extra_ns: u64 },
    /// The frame's drawable is reported never shown.
    NeverShown,
    /// The presenter wakes `ns` late once, at the frame's arrival.
    WakeSpike { ns: u64 },
    /// For `frames` frames the compositor takes `latency_ns`.
    ///
    /// The window went from the display to the compositor, as a system
    /// dialog over it makes it.
    Composite { latency_ns: u64, frames: u32 },
    /// The display shows nothing new on the refresh the frame lands on.
    ///
    /// As when the window goes to the compositor for a notification: the
    /// frames behind it queue a refresh deeper.
    LostRefresh,
    /// For `frames` frames the system reports nothing of how the window reaches the display.
    ///
    /// As a locked screen reads.
    Locked { frames: u32 },
}

/// A disturbance at a frame.
#[derive(Clone, Copy, Debug)]
pub struct Disturbance {
    pub frame: u32,
    pub kind: Kind,
}

/// One run: the clock, the display, the game's and the machine's parameters, and what goes wrong.
#[derive(Debug)]
pub struct Scenario {
    pub seed: u64,
    pub clock: ClockPeriod,
    pub display: Display,
    /// From a frame's time to the first refresh that can show it ([`latency`]).
    pub latency_ns: u64,
    pub frames: u32,
    /// The game's work a frame, in thousandths of the clock period, before its jitter.
    pub cpu_permille: u32,
    /// A frame's GPU work, before its jitter.
    pub gpu_ns: u64,
    /// The presenter's wake latency, before its jitter.
    pub wake_ns: u64,
    /// How far `presentedTime` strays from the refresh, either way.
    pub shown_jitter_ns: u64,
    /// How much the compositor's latency varies from frame to frame, above `latency_ns`.
    pub latency_jitter_ns: u64,
    /// Frames in a thousand the variance comes to (0: every frame).
    ///
    /// A Mac compositor is on time far more often than not, and now and
    /// then late by up to `latency_jitter_ns`.
    pub latency_jitter_permille: u32,
    pub disturbances: Vec<Disturbance>,
    /// Each frame's work as a played game recorded it (empty: the work is generated).
    ///
    /// From its last `Present` returning to its next being called, the
    /// game's own limiter included.
    pub work_ns: Vec<u64>,
    /// The system reports whether the window is composited ([`Compositing`]).
    pub reports_path: bool,
}

/// What became of a frame.
#[derive(Debug)]
pub enum Fate {
    /// Never decided: the run ended first.
    Lost,
    /// Shown on refresh `refresh` (a count, on a free panel) at `at_ns`.
    Shown { refresh: u64, at_ns: u64 },
    /// Committed, and reported never shown.
    NeverShown,
    /// Dropped by the pacer.
    Dropped,
    /// Dropped by the copy ring.
    GaveWaySlot,
}

/// A frame as the clock released it, all in host nanoseconds.
///
/// The pacer is handed the tick and the period alone, as the show thread
/// hands them; when the `Present` came is the invariants' to judge by.
#[derive(Clone, Copy, Debug)]
pub struct Wire {
    /// The tick its `Present` returned on.
    pub tick: u64,
    /// When its `Present` came.
    pub presented: u64,
    /// The clock's period.
    pub period: u64,
}

/// One frame of a run.
#[derive(Debug)]
pub struct Frame {
    pub seq: u64,
    pub wire: Wire,
    /// Its schedule as the pacer last left it.
    pub schedule: FrameSchedule,
    /// When it reached the presenter's queue.
    pub push_ns: u64,
    /// When its GPU work is done.
    pub gpu_done_ns: u64,
    /// When the presenter committed it (0: never).
    pub commit_ns: u64,
    /// It is part of a disturbance: no invariant holds it to its slot.
    pub disturbed: bool,
    /// Its time and the latency fall so near a refresh that jitter says which one it makes.
    pub on_edge: bool,
    pub fate: Fate,
}

impl Frame {
    /// Whether its time is its own tick's: its `Present` was on time.
    #[must_use]
    pub const fn on_tick(&self) -> bool {
        self.wire.presented <= self.wire.tick
    }

    /// The earliest it could be shown: the headroom after its tick, or after a later `Present`.
    #[must_use]
    pub const fn ideal_ns(&self) -> u64 {
        let from = if self.wire.presented > self.wire.tick {
            self.wire.presented
        } else {
            self.wire.tick
        };
        from + headroom_ns(self.wire.period)
    }

    /// The time it was shown, if it was.
    #[must_use]
    pub const fn shown_ns(&self) -> Option<u64> {
        match self.fate {
            Fate::Shown { at_ns, .. } => Some(at_ns),
            _ => None,
        }
    }

    /// Whether the pacer or the copy ring dropped it.
    #[must_use]
    pub const fn dropped(&self) -> bool {
        matches!(self.fate, Fate::Dropped | Fate::GaveWaySlot)
    }
}

/// An invariant a run broke, at a frame.
#[derive(Debug)]
pub struct Violation {
    pub invariant: &'static str,
    /// The frame's index in the run.
    pub frame: usize,
    pub detail: String,
}

impl Violation {
    /// A violation of `invariant` at frame `frame`, with nothing more to say.
    const fn at(invariant: &'static str, frame: usize) -> Self {
        Self {
            invariant,
            frame,
            detail: String::new(),
        }
    }
}

/// A run's frames and its display.
pub struct Run {
    pub frames: Vec<Frame>,
    screen: Screen,
}

/// A permuted congruential generator: the scenarios' source of choices.
pub struct Pcg(u64);

impl Pcg {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed ^ 0x853c_49e6_748f_ea9b)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let x = self.0;
        let rot = u32::try_from(x >> 59).expect("five bits");
        ((x ^ (x >> 18)) >> 27).rotate_right(rot)
    }

    /// A number in `lo..hi`.
    pub fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo)
    }

    /// One of `items`.
    pub fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        let len = u64::try_from(items.len()).expect("small");
        let index = usize::try_from(self.range(0, len)).expect("small");
        items[index]
    }
}

/// A number in `lo..hi` drawn for `index` of `stream`, the same however the run goes.
const fn uniform(seed: u64, stream: u64, index: u64, lo: u64, hi: u64) -> u64 {
    if hi <= lo {
        return lo;
    }
    let mut z = seed
        .wrapping_add(stream.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(index.wrapping_mul(0xbf58_476d_1ce4_e5b9));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    lo + z % (hi - lo)
}

/// The clock rates scenarios draw from: 30, 59.94, 60, 119.982 and 120 Hz.
#[must_use]
pub fn clocks() -> [ClockPeriod; 5] {
    [
        ClockPeriod::from_hz(30, 1).expect("a rate"),
        ClockPeriod::from_hz(60_000, 1001).expect("a rate"),
        ClockPeriod::from_hz(60, 1).expect("a rate"),
        ClockPeriod::from_ns(8_334_570, 1).expect("a period"),
        ClockPeriod::from_hz(120, 1).expect("a rate"),
    ]
}

/// The fixed display rates scenarios draw from: 59.94, 60, 119.9994, 120, 144, 165 and 240 Hz.
#[must_use]
pub fn display_rates() -> [ClockPeriod; 7] {
    [
        ClockPeriod::from_hz(60_000, 1001).expect("a rate"),
        ClockPeriod::from_hz(60, 1).expect("a rate"),
        ClockPeriod::from_hz(1_199_994, 10_000).expect("a rate"),
        ClockPeriod::from_hz(120, 1).expect("a rate"),
        ClockPeriod::from_hz(144, 1).expect("a rate"),
        ClockPeriod::from_hz(165, 1).expect("a rate"),
        ClockPeriod::from_hz(240, 1).expect("a rate"),
    ]
}

/// The range of the draw [`latency`] maps.
const LATENCY_DRAW: u64 = 4_000_000;

/// A compositor latency from a draw under [`LATENCY_DRAW`].
///
/// Three draws in four are under 100 us: Core Animation shows a frame
/// committed ahead on the first refresh at or after its time, and
/// `presentedTime` is that refresh's own time, so a panel's delay never shows
/// in it (games' traces fall to 0 us). The rest are 1.5 to 5 ms, a
/// compositor that wants a frame that long before its refresh, for the
/// pacer to learn.
const fn latency(draw: u64) -> u64 {
    if draw < 3_000_000 {
        draw / 30
    } else {
        1_500_000 + (draw - 3_000_000) * 7 / 2
    }
}

impl Scenario {
    /// A scenario of `frames` frames drawn from `seed`; `disturbed` adds disturbances.
    #[must_use]
    pub fn generate(seed: u64, frames: u32, disturbed: bool) -> Self {
        let mut rng = Pcg::new(seed);
        let clock = rng.pick(&clocks());
        let display = match rng.range(0, 10) {
            0..=6 => {
                let period = rng.pick(&display_rates());
                Display::Fixed {
                    period,
                    phase_ns: rng.range(0, period.whole_ns()),
                }
            }
            7 => {
                let period = ClockPeriod::from_hz(120, 1).expect("a rate");
                Display::Held {
                    period,
                    phase_ns: rng.range(0, period.whole_ns()),
                    jitter_ns: rng.range(10_000, 100_000),
                }
            }
            8 => Display::ProMotion {
                phase_ns: rng.range(0, PROMOTION_TICK_NS),
                // A host names the game's rate: four ticks for a game of 60 Hz or less.
                told_ticks: if clock.whole_ns() > 3 * PROMOTION_TICK_NS && rng.range(0, 2) == 0 {
                    4
                } else {
                    2
                },
                judder: false,
            },
            _ => Display::Free {
                min_ns: 6_944_444,
                max_ns: 20_833_333,
            },
        };
        // A draw the seeds were chosen with: the clock's queue, which the
        // present clock does not have.
        let _ = rng.range(1, 4);
        let mut scenario = Self {
            seed,
            clock,
            display,
            latency_ns: latency(rng.range(0, LATENCY_DRAW)),
            frames,
            cpu_permille: u32::try_from(rng.range(200, 600)).expect("small"),
            gpu_ns: rng.range(800_000, 4_000_000),
            wake_ns: rng.range(20_000, 300_000),
            shown_jitter_ns: rng.range(0, 150_000),
            latency_jitter_ns: 0,
            latency_jitter_permille: 0,
            disturbances: Vec::new(),
            work_ns: Vec::new(),
            // Every other run is told how the window reaches the display, as
            // a macOS with the status is; the rest leave the pacer to try.
            reports_path: seed.is_multiple_of(2),
        };
        // A ProMotion panel's compositor may take up to a millisecond more for some frames.
        if let Display::ProMotion { .. } = display {
            scenario.latency_jitter_ns = rng.range(0, 1_000_000);
            scenario.latency_jitter_permille = u32::try_from(rng.range(0, 500)).expect("small");
        }
        if disturbed && frames > WARMUP + 2 * K {
            let count = rng.range(1, 2 + u64::from(frames) / 600);
            for _ in 0..count {
                let frame = u32::try_from(rng.range(u64::from(WARMUP + K), u64::from(frames)))
                    .expect("a frame");
                let kind = match rng.range(0, 6) {
                    0 => Kind::Hitch {
                        ticks: u32::try_from(rng.range(1, 11)).expect("small"),
                    },
                    1 => Kind::Stall {
                        ms: u32::try_from(rng.range(1_000, 3_000)).expect("small"),
                    },
                    2 => Kind::Slow {
                        frames: u32::try_from(rng.range(5, 120)).expect("small"),
                        permille: u32::try_from(rng.range(1_050, 1_600)).expect("small"),
                    },
                    3 => Kind::GpuLate {
                        frames: u32::try_from(rng.range(1, 20)).expect("small"),
                        extra_ns: rng.range(3_000_000, 12_000_000),
                    },
                    4 => Kind::NeverShown,
                    _ => Kind::WakeSpike {
                        ns: rng.range(2_000_000, 30_000_000),
                    },
                };
                scenario.disturbances.push(Disturbance { frame, kind });
            }
            scenario.disturbances.sort_by_key(|d| d.frame);
        }
        scenario
    }

    /// This scenario with `frames` frames and only `disturbances`.
    #[must_use]
    pub fn with(&self, frames: u32, disturbances: Vec<Disturbance>) -> Self {
        Self {
            frames,
            disturbances,
            work_ns: self.work_ns.clone(),
            ..*self
        }
    }

    /// The clock and the kind of display, to group failures by.
    #[must_use]
    pub fn class(&self) -> String {
        let display = match self.display {
            Display::Fixed { period, .. } => format!("fixed {}", rate_label(period)),
            Display::Held { period, .. } => format!("held {}", rate_label(period)),
            Display::Free { min_ns, .. } => format!("free from {} us", min_ns / 1000),
            Display::ProMotion { .. } => "ProMotion".to_owned(),
        };
        format!(
            "{} on {display}{}",
            rate_label(self.clock),
            if self.disturbances.is_empty() {
                ", steady"
            } else {
                ""
            }
        )
    }

    /// One line naming the clock, the display and the game.
    #[must_use]
    pub fn summary(&self) -> String {
        let display = match self.display {
            Display::Fixed { period, phase_ns } => {
                format!("fixed {} phase {phase_ns} ns", rate_label(period))
            }
            Display::Held {
                period,
                phase_ns,
                jitter_ns,
            } => format!(
                "adaptive held at {} phase {phase_ns} ns jitter {jitter_ns} ns",
                rate_label(period)
            ),
            Display::Free { min_ns, max_ns } => {
                format!("adaptive free {min_ns}..{max_ns} ns")
            }
            Display::ProMotion {
                phase_ns,
                told_ticks,
                judder,
            } => format!(
                "ProMotion phase {phase_ns} ns, told {told_ticks} ticks{}",
                if judder { ", 3/5 judder" } else { "" }
            ),
        };
        format!(
            "seed {:#x}: clock {} on {display}, latency {} us, {} frames, cpu {} \
             permille, gpu {} us, wake {} us, shown jitter {} us, disturbances {:?}",
            self.seed,
            rate_label(self.clock),
            self.latency_ns / 1000,
            self.frames,
            self.cpu_permille,
            self.gpu_ns / 1000,
            self.wake_ns / 1000,
            self.shown_jitter_ns / 1000,
            self.disturbances,
        )
    }

    /// The compositor's latency for frame `n`: a [`Kind::Composite`]'s while one lasts.
    #[must_use]
    pub fn latency_at(&self, n: usize) -> u64 {
        let n = u32::try_from(n).expect("small");
        self.disturbances
            .iter()
            .find_map(|d| match d.kind {
                Kind::Composite { latency_ns, frames } if n >= d.frame && n < d.frame + frames => {
                    Some(latency_ns)
                }
                _ => None,
            })
            .unwrap_or(self.latency_ns)
    }

    /// How the system reports the window reaches the display while frame `n` is the oldest.
    #[must_use]
    pub fn path_at(&self, n: usize) -> Compositing {
        let at = u32::try_from(n).expect("small");
        let locked = self.disturbances.iter().any(
            |d| matches!(d.kind, Kind::Locked { frames } if at >= d.frame && at < d.frame + frames),
        );
        if !self.reports_path || locked {
            Compositing::Unknown
        } else if self.latency_at(n) == self.latency_ns {
            Compositing::Direct
        } else {
            Compositing::Composited
        }
    }

    /// The disturbances at frame `n`.
    fn at(&self, n: u32) -> impl Iterator<Item = Kind> + '_ {
        self.disturbances
            .iter()
            .filter(move |d| d.frame == n)
            .map(|d| d.kind)
    }

    /// Whether frame `n` is inside a stretch `kind` describes from `from`.
    const fn covers(kind: Kind, from: u32, n: u32) -> bool {
        match kind {
            Kind::Slow { frames, .. } | Kind::GpuLate { frames, .. } => {
                n >= from && n < from + frames
            }
            // The frames behind it are a refresh late until the pacer's queue test drops one.
            Kind::LostRefresh => n >= from && n <= from + QUEUE_RUN + 3,
            // Any frame may miss while the compositor holds the drawables
            // longer; the queue it leaves is then tested for.
            // Tests while it lasts back off the one that finds the queue it leaves.
            Kind::Composite { frames, .. } => {
                n >= from
                    && n <= from + frames + (RETEST_RUN << MAX_RETEST_DOUBLINGS) + QUEUE_RUN + 3
            }
            _ => n == from,
        }
    }
}

/// The display: where its refreshes fall and which it has shown.
struct Screen {
    display: Display,
    seed: u64,
    /// The last refresh that showed a frame: its number and time.
    last: Option<(u64, u64)>,
    /// A juddering `ProMotion` panel's next gap is its longer one.
    long_next: bool,
}

impl Screen {
    /// The refresh the presenter is told of.
    const fn refresh_ns(&self) -> u64 {
        match self.display {
            Display::Fixed { period, .. } | Display::Held { period, .. } => period.whole_ns(),
            Display::Free { min_ns, .. } => min_ns,
            Display::ProMotion { told_ticks, .. } => told_ticks * PROMOTION_TICK_NS,
        }
    }

    /// When refresh `m` of a fixed or held display falls (a `ProMotion` panel's tick `m`).
    fn refresh_time(&self, m: u64) -> u64 {
        match self.display {
            Display::Fixed { period, phase_ns } => period.tick(DISPLAY_START_NS + phase_ns, m),
            Display::Held {
                period,
                phase_ns,
                jitter_ns,
            } => {
                period.tick(DISPLAY_START_NS + phase_ns, m) - jitter_ns
                    + uniform(self.seed, HELD, m, 0, 2 * jitter_ns)
            }
            Display::ProMotion { phase_ns, .. } => {
                promotion_tick().tick(DISPLAY_START_NS + phase_ns, m)
            }
            Display::Free { .. } => unreachable!("a free panel has no grid"),
        }
    }

    /// The first refresh of a fixed or held display at or after `t`: its number and time.
    fn first_at(&self, t: u64) -> (u64, u64) {
        let (period, start, jitter) = match self.display {
            Display::Fixed { period, phase_ns } => (period, DISPLAY_START_NS + phase_ns, 0),
            Display::Held {
                period,
                phase_ns,
                jitter_ns,
            } => (period, DISPLAY_START_NS + phase_ns, jitter_ns),
            Display::ProMotion { phase_ns, .. } => {
                (promotion_tick(), DISPLAY_START_NS + phase_ns, 0)
            }
            Display::Free { .. } => unreachable!("a free panel has no grid"),
        };
        let mut m = period
            .ticks_in(t.saturating_sub(start + jitter))
            .saturating_sub(1);
        while self.refresh_time(m) < t {
            m += 1;
        }
        (m, self.refresh_time(m))
    }

    /// The refresh that shows a frame no sooner than `earliest`; `take` marks it shown.
    fn show(&mut self, earliest: u64, take: bool) -> (u64, u64) {
        let shown = if let Display::Free { min_ns, max_ns } = self.display {
            match self.last {
                None => (0, earliest),
                Some((count, last)) => {
                    let mut refresh = last;
                    while refresh + max_ns < earliest {
                        refresh += max_ns;
                    }
                    (count + 1, earliest.max(refresh + min_ns))
                }
            }
        } else {
            let (mut m, _) = self.first_at(earliest);
            if let Some((last, _)) = self.last {
                // A ProMotion panel's refreshes are two ticks apart at the least.
                m = m.max(
                    last + match self.display {
                        Display::ProMotion { judder: true, .. } => {
                            if self.long_next {
                                5
                            } else {
                                3
                            }
                        }
                        Display::ProMotion { .. } => 2,
                        _ => 1,
                    },
                );
            }
            (m, self.refresh_time(m))
        };
        if take {
            self.last = Some(shown);
            self.long_next = !self.long_next;
        }
        shown
    }

    /// The time a frame due at `at_ns` is shown with nothing ahead of it: its slot.
    fn slot(&self, at_ns: u64, latency_ns: u64) -> u64 {
        match self.display {
            Display::Free { .. } => at_ns + latency_ns,
            _ => self.first_at(at_ns + latency_ns).1,
        }
    }

    /// Whether a refresh can fall on either side of `frame`'s time, as the pacer places it.
    fn near_edge(&self, frame: &Frame, latency_ns: u64, shown_jitter_ns: u64) -> bool {
        // The pacer places refreshes from reports a jitter off them, to its
        // grid slack: a frame closer than that to a refresh could be judged
        // on either side of it.
        let placed = GRID_SLACK_NS + 2 * shown_jitter_ns;
        let (period, phase_ns, edge) = match self.display {
            Display::Fixed { period, phase_ns } => (period, phase_ns, placed),
            Display::Held {
                period,
                phase_ns,
                jitter_ns,
            } => (period, phase_ns, placed.max(2 * jitter_ns)),
            Display::ProMotion { phase_ns, .. } => (promotion_tick(), phase_ns, placed),
            Display::Free { .. } => return false,
        };
        let t = frame.ideal_ns() + latency_ns;
        let start = DISPLAY_START_NS + phase_ns;
        let m = period.ticks_in(t.saturating_sub(start));
        [m, m + 1]
            .iter()
            .any(|&k| period.tick(start, k).abs_diff(t) <= edge)
    }

    /// The display's longest refresh: a fixed one's, or a held one's with its jitter both ways.
    const fn longest_ns(&self) -> u64 {
        match self.display {
            Display::Fixed { period, .. } => period.whole_ns() + 1,
            Display::Held {
                period, jitter_ns, ..
            } => period.whole_ns() + 1 + 2 * jitter_ns,
            Display::Free { min_ns, .. } => min_ns,
            Display::ProMotion { .. } => 2 * PROMOTION_TICK_NS + 1,
        }
    }
}

/// The frames waiting for the simulated presenter.
struct Queue<'a> {
    pending: &'a mut VecDeque<usize>,
    frames: &'a mut [Frame],
}

impl WaitingFrames for Queue<'_> {
    fn count(&self) -> usize {
        self.pending.len()
    }

    /// The frame at `index`, as the show thread hands it afresh at each asking.
    ///
    /// A time an earlier asking gave it is not kept.
    fn frame(&self, index: usize) -> (u64, FrameSchedule) {
        let frame = &self.frames[self.pending[index]];
        (
            frame.seq,
            FrameSchedule::for_frame(frame.wire.tick, frame.wire.period),
        )
    }

    fn retime(&mut self, index: usize, schedule: FrameSchedule) {
        self.frames[self.pending[index]].schedule = schedule;
    }

    fn drop_frame(&mut self, index: usize) {
        let n = self.pending.remove(index).expect("a waiting frame");
        self.frames[n].fate = Fate::Dropped;
    }
}

/// What a handler reports to the pacer, and when.
enum Event {
    Shown {
        watch: Watch,
        shown_ns: u64,
        ready_ns: u64,
    },
}

/// The handlers still to run, in time order.
#[derive(Default)]
struct Events {
    heap: BinaryHeap<Reverse<(u64, usize)>>,
    payloads: Vec<Option<Event>>,
}

impl Events {
    fn push(&mut self, at_ns: u64, event: Event) {
        self.heap.push(Reverse((at_ns, self.payloads.len())));
        self.payloads.push(Some(event));
    }

    /// Run every handler due by `now` against `pacer`.
    fn run_until(&mut self, now: u64, pacer: &mut PresentPacer) {
        while let Some(&Reverse((at, id))) = self.heap.peek()
            && at <= now
        {
            self.heap.pop();
            match self.payloads[id].take() {
                Some(Event::Shown {
                    watch,
                    shown_ns,
                    ready_ns,
                }) => pacer.shown(&watch, shown_ns, ready_ns),
                None => {}
            }
        }
    }
}

/// A drawable the presenter took: free once `frees_ns` has passed (`None`: on screen).
struct Drawable {
    /// The sequence of the frame it shows.
    seq: u64,
    frees_ns: Option<u64>,
}

/// The game: every frame's schedule, arrival and GPU time, which nothing downstream changes.
fn game(scenario: &Scenario) -> Vec<Frame> {
    let seed = scenario.seed;
    let period = scenario.clock;
    let period_ns = period.whole_ns();
    let mut clock = TickClock::new(period, ClockCounts::default());
    let mut release = START_NS;
    let mut push_prev = 0;
    let mut gpu_free = 0;
    let mut frames = Vec::with_capacity(usize::try_from(scenario.frames).expect("small"));
    for n in 0..scenario.frames {
        let i = u64::from(n);
        let recorded = scenario
            .work_ns
            .get(usize::try_from(n).expect("small"))
            .copied();
        let wake = release + recorded.map_or_else(|| uniform(seed, WAKE, i, 0, 500_000), |_| 0);
        let mut cpu = recorded.unwrap_or_else(|| {
            period_ns * u64::from(scenario.cpu_permille) / 1000
                + uniform(seed, CPU, i, 0, period_ns * 15 / 100)
        });
        let mut gpu = scenario.gpu_ns + uniform(seed, GPU, i, 0, scenario.gpu_ns / 2);
        let mut disturbed = n < WARMUP;
        for d in &scenario.disturbances {
            if !Scenario::covers(d.kind, d.frame, n) {
                continue;
            }
            disturbed = true;
            match d.kind {
                Kind::Hitch { ticks } => cpu += u64::from(ticks) * period_ns + period_ns * 87 / 100,
                Kind::Stall { ms } => cpu += u64::from(ms) * 1_000_000,
                Kind::Slow { permille, .. } => {
                    cpu = period_ns * u64::from(permille) / 1000
                        + uniform(seed, CPU, i, 0, period_ns * 15 / 100);
                }
                Kind::GpuLate { extra_ns, .. } => gpu += extra_ns,
                Kind::NeverShown
                | Kind::WakeSpike { .. }
                | Kind::Composite { .. }
                | Kind::LostRefresh
                | Kind::Locked { .. } => {}
            }
        }
        let present = wake + cpu;
        let tick = clock.next(present, n);
        release = tick.release;
        let wire = Wire {
            tick: tick.returns_on,
            presented: tick.came,
            period: period_ns,
        };
        let schedule = FrameSchedule::for_frame(wire.tick, wire.period);
        let push = push_prev.max(present + uniform(seed, SUBMIT, i, 200_000, 1_000_000));
        push_prev = push;
        let gpu_done = push.max(gpu_free) + gpu;
        gpu_free = gpu_done;
        let mut frame = Frame {
            seq: i + 1,
            wire,
            schedule,
            push_ns: push,
            gpu_done_ns: gpu_done,
            commit_ns: 0,
            disturbed,
            on_edge: false,
            fate: Fate::Lost,
        };
        // Late for its own tick, or not ready by its time: part of a disturbance.
        if !frame.on_tick()
            || gpu_done + PRESENT_GPU_NS > frame.schedule.at_ns
            || push + 2_000_000 > frame.schedule.at_ns
        {
            frame.disturbed = true;
        }
        frames.push(frame);
    }
    frames
}

/// Run `scenario` through the game, the pacer and the display.
#[must_use]
pub fn run(scenario: &Scenario) -> Run {
    let seed = scenario.seed;
    let mut frames = game(scenario);
    let mut screen = Screen {
        display: scenario.display,
        seed,
        last: None,
        long_next: true,
    };
    let refresh = screen.refresh_ns();
    let mut pacer = PresentPacer::new();
    let mut events = Events::default();
    let mut pending: VecDeque<usize> = VecDeque::new();
    let mut drawables: Vec<Drawable> = Vec::new();
    // The frame on screen, whose drawable a later one frees.
    let mut on_screen: Option<u64> = None;
    let mut next = 0;
    let mut wakes = 0u64;
    let wake = |wakes: &mut u64| {
        *wakes += 1;
        uniform(
            seed,
            PRESENTER,
            *wakes,
            scenario.wake_ns,
            2 * scenario.wake_ns + 1,
        )
    };
    let mut pt = frames.first().map_or(0, |f| f.push_ns);
    // The presenter holds a drawable it has not yet committed a frame to.
    let mut holding = false;
    // Admit every frame that reached the queue and run every handler due by `t`.
    let admit = |t: u64,
                 next: &mut usize,
                 pending: &mut VecDeque<usize>,
                 frames: &mut [Frame],
                 events: &mut Events,
                 pacer: &mut PresentPacer| {
        events.run_until(t, pacer);
        while *next < frames.len() && frames[*next].push_ns <= t {
            if pending.len() >= COPY_SLOTS
                && let Some(oldest) = pending.pop_front()
            {
                frames[oldest].fate = Fate::GaveWaySlot;
            }
            pending.push_back(*next);
            *next += 1;
        }
    };
    loop {
        admit(
            pt,
            &mut next,
            &mut pending,
            &mut frames,
            &mut events,
            &mut pacer,
        );
        if pending.is_empty() {
            let Some(arrival) = frames.get(next) else {
                break;
            };
            let spike: u64 = scenario
                .at(u32::try_from(next).expect("small"))
                .map(|kind| match kind {
                    Kind::WakeSpike { ns } => ns,
                    _ => 0,
                })
                .sum();
            pt = pt.max(arrival.push_ns) + wake(&mut wakes) + spike;
            continue;
        }
        // The choice, then a drawable, then the choice again with it in
        // hand, as the show thread makes them: a frame that comes while it
        // waits for the drawable is in the second, and only the second is
        // committed.
        let path = scenario.path_at(pending.front().copied().unwrap_or(next));
        let decision = pacer.next(
            &mut Queue {
                pending: &mut pending,
                frames: &mut frames,
            },
            pt,
            refresh,
            !matches!(scenario.display, Display::Fixed { .. }),
            path,
        );
        let present = match decision {
            Next::Present(present) => present,
            Next::Idle => {
                // No frame left to show: a drawable held goes back.
                holding = false;
                pt += OP_NS;
                continue;
            }
            Next::Wait { until_ns } => {
                // Woken at the time, or by a new frame; a drawable held is kept.
                let arrival = frames.get(next).map_or(u64::MAX, |f| f.push_ns);
                pt = until_ns.min(arrival).max(pt + OP_NS) + wake(&mut wakes);
                continue;
            }
        };
        if !holding {
            loop {
                drawables.retain(|d| d.frees_ns.is_none_or(|at| at > pt));
                if drawables.len() < DRAWABLES {
                    break;
                }
                let frees = drawables
                    .iter()
                    .filter_map(|d| d.frees_ns)
                    .min()
                    .expect("a drawable behind the one on screen frees");
                pt = frees + wake(&mut wakes);
            }
            pt += DRAWABLE_NS;
            holding = true;
            admit(
                pt,
                &mut next,
                &mut pending,
                &mut frames,
                &mut events,
                &mut pacer,
            );
            continue;
        }
        holding = false;
        let n = pending.pop_front().expect("the pacer presents the oldest");
        let frame = &mut frames[n];
        frame.commit_ns = pt;
        // When the present's copy completes on the GPU, as the show thread
        // reads it from its command buffer.
        let ready = pt.max(frame.gpu_done_ns) + PRESENT_GPU_NS;
        // (A ProMotion panel takes a frame due a hair after a tick on that tick.)
        let due = if matches!(scenario.display, Display::ProMotion { .. }) {
            present.schedule.at_ns.saturating_sub(PROMOTION_LATCH_NS)
        } else {
            present.schedule.at_ns
        };
        let earliest = due.max(ready)
            + scenario.latency_at(n)
            + if scenario.latency_jitter_permille == 0
                || uniform(seed, COMPOSITOR_LATE, n as u64, 0, 1000)
                    < u64::from(scenario.latency_jitter_permille)
            {
                uniform(
                    seed,
                    COMPOSITOR,
                    n as u64,
                    0,
                    scenario.latency_jitter_ns + 1,
                )
            } else {
                0
            };
        let never = scenario
            .at(u32::try_from(n).expect("small"))
            .any(|kind| matches!(kind, Kind::NeverShown));
        let lost = scenario
            .at(u32::try_from(n).expect("small"))
            .any(|kind| matches!(kind, Kind::LostRefresh));
        let earliest = earliest + if lost { screen.refresh_ns() } else { 0 };
        let (refresh_no, shown) = screen.show(earliest, !never);
        let mut drawable = Drawable {
            seq: frame.seq,
            frees_ns: None,
        };
        if never {
            frame.fate = Fate::NeverShown;
            drawable.frees_ns = Some(shown);
        } else {
            frame.fate = Fate::Shown {
                refresh: refresh_no,
                at_ns: shown,
            };
            if let Some(d) = drawables.iter_mut().find(|d| Some(d.seq) == on_screen) {
                d.frees_ns = Some(shown);
            }
        }
        if let Some(watch) = pacer.committed(&present) {
            let reported = if never {
                0
            } else {
                shown
                    + uniform(
                        seed,
                        SHOWN,
                        present.seq,
                        0,
                        2 * scenario.shown_jitter_ns + 1,
                    )
                    - scenario.shown_jitter_ns
            };
            events.push(
                shown + HANDLER_NS,
                Event::Shown {
                    watch,
                    shown_ns: reported,
                    ready_ns: ready,
                },
            );
        }
        drawables.push(drawable);
        if !never {
            on_screen = Some(present.seq);
        }
        pt += COMMIT_NS;
    }
    // A held panel's refresh jittering across a frame's time disturbs it as a hitch would.
    for (n, f) in frames.iter_mut().enumerate() {
        f.on_edge = screen.near_edge(
            f,
            scenario.latency_at(n) + scenario.latency_jitter_ns,
            scenario.shown_jitter_ns,
        );
        f.disturbed |= f.on_edge;
    }
    Run { frames, screen }
}

/// The period ratio `(num, den)` of the display's rate, or `None` for a free panel.
fn display_period(display: Display) -> Option<ClockPeriod> {
    match display {
        Display::Fixed { period, .. } | Display::Held { period, .. } => Some(period),
        Display::ProMotion { .. } => ClockPeriod::from_hz(120, 1),
        Display::Free { .. } => None,
    }
}

/// Refreshes the display has in a run of `frames` frames of the clock, minus the frames.
///
/// Positive: refreshes to spare; negative: frames the display has no refresh for.
fn spare_refreshes(clock: ClockPeriod, display: ClockPeriod, frames: u32) -> i128 {
    let (cn, cd) = clock.ns_ratio();
    let (dn, dd) = display.ns_ratio();
    // Over frames * cn / cd ns, the display has (frames * cn / cd) * dd / dn refreshes.
    let span = i128::from(frames) * i128::from(cn) * i128::from(dd);
    let refreshes = span / (i128::from(cd) * i128::from(dn));
    refreshes - i128::from(frames)
}

/// The whole number of refreshes a frame of the clock lasts, if the rates fit one within 0.2 %.
fn cadence(clock: ClockPeriod, display: ClockPeriod) -> Option<u64> {
    let (cn, cd) = clock.ns_ratio();
    let (dn, dd) = display.ns_ratio();
    // clock period / display period = cn * dd / (cd * dn).
    let num = u128::from(cn) * u128::from(dd);
    let den = u128::from(cd) * u128::from(dn);
    let m = (num + den / 2) / den;
    if m == 0 {
        return None;
    }
    let diff = num.abs_diff(m * den);
    (diff * 500 <= num).then(|| u64::try_from(m).expect("small"))
}

/// Drift wraps a run of `frames` frames may show at `m` refreshes a frame: the rate difference.
fn drift_wraps(clock: ClockPeriod, display: ClockPeriod, m: u64, frames: u32) -> u64 {
    let (cn, cd) = clock.ns_ratio();
    let (dn, dd) = display.ns_ratio();
    // Refreshes over the run minus m per frame, in refreshes.
    let span = u128::from(frames) * u128::from(cn) * u128::from(dd);
    let refreshes = span / (u128::from(cd) * u128::from(dn));
    let expected = u128::from(m) * u128::from(frames);
    u64::try_from(refreshes.abs_diff(expected)).expect("small") + 2
}

/// The drops of undisturbed frames the disturbances of `scenario` account for.
///
/// A disturbed frame may be dropped at no cost; after a disturbance, the
/// frames a queue it left holds may be too.
fn disturbance_drops(scenario: &Scenario) -> u64 {
    let recovery = 3;
    recovery
        + scenario
            .disturbances
            .iter()
            .map(|d| match d.kind {
                Kind::Hitch { .. }
                | Kind::Stall { .. }
                | Kind::Slow { .. }
                | Kind::Composite { .. }
                | Kind::LostRefresh => recovery,
                Kind::GpuLate { .. } | Kind::NeverShown | Kind::WakeSpike { .. } => 2,
                Kind::Locked { .. } => 0,
            })
            .sum::<u64>()
}

/// Whether frame `n` and the [`K`] before it are all undisturbed: its pacing is steady.
fn steady(frames: &[Frame], n: usize) -> bool {
    n >= usize::try_from(WARMUP + K).expect("small")
        && frames[n - usize::try_from(K).expect("small")..=n]
            .iter()
            .all(|f| !f.disturbed)
}

/// Frames shown in order: one shown before its time or out of order.
pub const ORDER: &str = "order: before its time, out of order, or two on a refresh";
/// A steady frame shown on another refresh than its slot.
pub const OFF_SLOT: &str = "steady: shown off its slot";
/// A steady frame dropped on a display at least as fast as the clock, or never shown.
pub const NOT_SHOWN: &str = "steady: not shown";
/// A steady frame later to the screen than a refresh plus the compositor's latency.
pub const LATENCY: &str = "latency: over a refresh plus the compositor's";
/// At a whole multiple of the clock's rate, a steady frame held other than the period.
pub const CADENCE: &str = "cadence: a frame held other than the period";
/// A frame shown on a refresh a newer frame was ready and due for.
pub const NEWEST: &str = "newest wins: shown on a refresh a newer frame was due for";
/// More drops than the rates and the disturbances account for.
pub const BUDGET: &str = "drop budget: more drops than the rates and disturbances account for";

/// The oracle: the first violation of each invariant `run` of `scenario` breaks.
#[must_use]
pub fn check(scenario: &Scenario, run: &Run) -> Vec<Violation> {
    let frames = &run.frames;
    let screen = &run.screen;
    // A frame's slot is the refresh it is sure to make, at the most the compositor takes.
    let most_latency = |n: usize| scenario.latency_at(n) + scenario.latency_jitter_ns;
    let longest = screen.longest_ns();
    let mut out: Vec<Violation> = Vec::new();
    let note = |out: &mut Vec<Violation>, v: Violation| {
        if !out.iter().any(|seen| seen.invariant == v.invariant) {
            out.push(v);
        }
    };
    // Order: in order, never early, never two on one refresh.
    let mut last: Option<(u64, u64)> = None;
    for (n, f) in frames.iter().enumerate() {
        if let Fate::Shown { refresh, at_ns } = f.fate {
            let out_of_order = last.is_some_and(|(r, t)| refresh <= r || at_ns <= t);
            let latch = if matches!(scenario.display, Display::ProMotion { .. }) {
                PROMOTION_LATCH_NS
            } else {
                0
            };
            if at_ns + latch < f.schedule.at_ns || out_of_order {
                note(&mut out, Violation::at(ORDER, n));
            }
            last = Some((refresh, at_ns));
        }
    }
    let display_period = display_period(scenario.display);
    let at_least_as_fast = display_period.is_none_or(|d| !slower(scenario.clock, d));
    // Steady play and recovery: every steady frame on its slot, with a latency under a refresh.
    for (n, f) in frames.iter().enumerate() {
        if !steady(frames, n) {
            continue;
        }
        let slot = screen.slot(f.ideal_ns(), most_latency(n));
        match f.fate {
            Fate::Shown { at_ns, .. } => {
                // A free adaptive panel keeps up to a quarter refresh of a
                // late frame's delay rather than drop a frame for it.
                // A ProMotion panel shows a frame that reaches it sooner than
                // the most latency a tick sooner, which the pacer cannot hold
                // off; and once a frame is a tick late the frames after it
                // stay a tick late, as no refresh comes sooner than two ticks
                // after the last, and only a dropped frame catches up.
                // On any grid the pacer keeps a frame up to a refresh past
                // its slot rather than aim at the refresh's edge: a frame
                // whose time and latency fall that close to a refresh lands
                // on it or the next as it happens to arrive.
                let (early, allowed) = match scenario.display {
                    Display::Free { .. } => (0, screen.refresh_ns() / 4),
                    Display::ProMotion { .. } => (PROMOTION_TICK_NS, PROMOTION_TICK_NS),
                    Display::Held { jitter_ns, .. } => {
                        (0, screen.refresh_ns() + 2 * jitter_ns + ROUNDING_NS)
                    }
                    Display::Fixed { .. } => (0, screen.refresh_ns() + ROUNDING_NS),
                };
                if at_ns + early < slot || at_ns > slot + allowed {
                    let late = at_ns.saturating_sub(slot);
                    let back = frames[n..]
                        .iter()
                        .position(|g| {
                            g.shown_ns() == Some(screen.slot(g.ideal_ns(), most_latency(n)))
                        })
                        .unwrap_or(frames.len() - n);
                    note(
                        &mut out,
                        Violation {
                            detail: format!(
                                "{} us after its slot; {back} frames until one is on its slot",
                                late / 1000
                            ),
                            ..Violation::at(OFF_SLOT, n)
                        },
                    );
                }
                if at_ns.saturating_sub(f.ideal_ns()) > most_latency(n) + longest + allowed {
                    note(&mut out, Violation::at(LATENCY, n));
                }
            }
            Fate::Dropped | Fate::GaveWaySlot if !at_least_as_fast => {}
            _ => note(
                &mut out,
                Violation {
                    detail: format!("{:?}", f.fate),
                    ..Violation::at(NOT_SHOWN, n)
                },
            ),
        }
    }
    // Cadence: at a whole multiple of the clock's rate, each steady frame lasts the period.
    // (A ProMotion panel's refreshes are counted in its ticks.)
    let display_period = if matches!(scenario.display, Display::ProMotion { .. }) {
        Some(promotion_tick())
    } else {
        display_period
    };
    if let Some(display) = display_period {
        if let Some(m) = cadence(scenario.clock, display) {
            // A ProMotion panel's frames wrap a tick a time more until the
            // pacer has seen the most latency frames take.
            let allowed = drift_wraps(scenario.clock, display, m, scenario.frames)
                + if matches!(scenario.display, Display::ProMotion { .. }) {
                    PROMOTION_LEARNING_WRAPS
                } else {
                    0
                };
            let mut wraps = 0;
            for n in 1..frames.len() {
                if !steady(frames, n) {
                    continue;
                }
                if let (Fate::Shown { refresh: a, .. }, Fate::Shown { refresh: b, .. }) =
                    (&frames[n - 1].fate, &frames[n].fate)
                    && b - a != m
                {
                    wraps += 1;
                    if wraps > allowed {
                        note(
                            &mut out,
                            Violation {
                                detail: format!(
                                    "{} refreshes for {m}; {wraps} of {allowed} wraps",
                                    b - a
                                ),
                                ..Violation::at(CADENCE, n)
                            },
                        );
                        break;
                    }
                }
            }
        }
    } else {
        for n in 1..frames.len() {
            if !steady(frames, n) {
                continue;
            }
            if let (Some(a), Some(b)) = (frames[n - 1].shown_ns(), frames[n].shown_ns()) {
                let gap = b - a;
                let period = frames[n].ideal_ns() - frames[n - 1].ideal_ns();
                // A frame kept late by the panel's shortest interval, within
                // the quarter refresh a free panel may keep (as for its slot),
                // is caught up on at the panel's fastest, the frame after it
                // shown sooner than the period, but no sooner than its slot.
                let slot = screen.slot(frames[n].ideal_ns(), most_latency(n));
                let late_before = a > screen.slot(frames[n - 1].ideal_ns(), most_latency(n - 1));
                let catching_up =
                    gap < period && late_before && b >= slot && b - slot <= screen.refresh_ns() / 4;
                if gap.abs_diff(period) > 2 && !catching_up {
                    note(
                        &mut out,
                        Violation {
                            detail: format!("{gap} ns for a period of {period} ns"),
                            ..Violation::at(CADENCE, n)
                        },
                    );
                    break;
                }
            }
        }
    }
    // A frame is committed before its GPU work is done and cannot be taken
    // back: one whose work ends past its own refresh is shown on a later one,
    // and so is each frame shown behind it a refresh at a time, whatever a
    // newer frame could have made of their refreshes.
    let mut gpu_held = vec![false; frames.len()];
    let mut ahead: Option<(usize, u64)> = None;
    for (n, f) in frames.iter().enumerate() {
        let Some(shown) = f.shown_ns() else {
            continue;
        };
        let slot = screen.slot(f.ideal_ns(), most_latency(n));
        let own = f.gpu_done_ns + PRESENT_GPU_NS + most_latency(n) > slot;
        let behind = shown > slot
            && ahead.is_some_and(|(a, at)| {
                gpu_held[a] && shown <= at + screen.refresh_ns() + screen.refresh_ns() / 2
            });
        gpu_held[n] = own || behind;
        ahead = Some((n, shown));
    }
    // Newest wins: no frame shown on a refresh a newer frame was ready and due for.
    'newest: for (n, f) in frames
        .iter()
        .enumerate()
        .skip(usize::try_from(WARMUP).expect("small"))
    {
        let Some(shown) = f.shown_ns() else {
            continue;
        };
        // A frame on a refresh's edge may make the refresh before its slot,
        // where no newer frame is due: the pacer commits it for that one.
        // A refresh the display lost, or a compositor holding the drawables,
        // holds the frames behind it late until the pacer's queue test finds
        // them, whatever it did.
        let disturbed = scenario.disturbances.iter().any(|d| {
            matches!(d.kind, Kind::LostRefresh | Kind::Composite { .. })
                && Scenario::covers(d.kind, d.frame, u32::try_from(n).expect("small"))
        });
        if gpu_held[n] || f.on_edge || disturbed {
            continue;
        }
        // The pacer knows the latency to within the refresh a frame lands
        // in, so it commits by the latest moment that bound allows: a newer
        // frame is held for only if it is there by then.
        let known_by = shown.saturating_sub(
            most_latency(n)
                + display_period.map_or(0, ClockPeriod::whole_ns)
                + super::COMMIT_MARGIN_NS,
        );
        for (i, g) in frames.iter().enumerate().skip(n + 1) {
            if g.ideal_ns() + most_latency(i) > shown {
                break;
            }
            let ready = g.push_ns <= g.ideal_ns().min(known_by)
                && g.gpu_done_ns + PRESENT_GPU_NS <= g.ideal_ns()
                && !matches!(g.fate, Fate::NeverShown);
            // (On a grid a frame may be shown a refresh, or a `ProMotion`
            // tick, past its slot: the one before it is then shown on that
            // slot.)
            let allowed = match scenario.display {
                Display::Fixed { .. } => screen.refresh_ns() + ROUNDING_NS,
                Display::Held { jitter_ns, .. } => {
                    screen.refresh_ns() + 2 * jitter_ns + ROUNDING_NS
                }
                Display::ProMotion { .. } => PROMOTION_TICK_NS + ROUNDING_NS,
                Display::Free { .. } => 0,
            };
            if ready && screen.slot(g.ideal_ns(), most_latency(i)) + allowed <= shown {
                note(
                    &mut out,
                    Violation {
                        detail: format!("frame #{i} was ready and due"),
                        ..Violation::at(NEWEST, n)
                    },
                );
                break 'newest;
            }
        }
    }
    // Drop budget: the rate difference and the disturbances account for every drop.
    let drops = frames
        .iter()
        .filter(|f| f.dropped() && !f.disturbed)
        .count();
    let drops = u64::try_from(drops).expect("small");
    let rate = display_period.map_or(0, |d| {
        u64::try_from((-spare_refreshes(scenario.clock, d, scenario.frames)).max(0)).expect("small")
    });
    // A recorded game's late frames are its disturbances.
    let late = if scenario.work_ns.is_empty() {
        0
    } else {
        let late = frames.iter().filter(|f| !f.on_tick()).count();
        u64::try_from(late).expect("small") * 3
    };
    let budget = rate + 2 + disturbance_drops(scenario) + late;
    if drops > budget {
        let last_drop = frames
            .iter()
            .rposition(|f| f.dropped() && !f.disturbed)
            .unwrap_or(0);
        note(
            &mut out,
            Violation {
                detail: format!("{drops} drops for a budget of {budget} ({rate} by rate)"),
                ..Violation::at(BUDGET, last_drop)
            },
        );
    }
    out
}

/// Whether a display of period `display` is slower than a clock of period `clock`.
fn slower(clock: ClockPeriod, display: ClockPeriod) -> bool {
    let (cn, cd) = clock.ns_ratio();
    let (dn, dd) = display.ns_ratio();
    u128::from(dn) * u128::from(cd) > u128::from(cn) * u128::from(dd)
}

/// Frame-level detail around `center`, for a failure's report.
#[must_use]
pub fn frames_around(run: &Run, scenario: &Scenario, center: usize) -> String {
    let mut out = String::new();
    let from = center.saturating_sub(12);
    let to = (center + 6).min(run.frames.len());
    let base = run.frames.get(from).map_or(0, |f| f.wire.tick);
    let us = |t: u64| i128::from(t) / 1000 - i128::from(base) / 1000;
    for (n, f) in run.frames.iter().enumerate().take(to).skip(from) {
        let slot = run.screen.slot(
            f.ideal_ns(),
            scenario.latency_at(n) + scenario.latency_jitter_ns,
        );
        let _ = writeln!(
            out,
            "  #{n:<6} tick {:>8} presented {:>8} at {:>8} push {:>8} gpu {:>8} commit {:>8} \
             slot {:>8} {}{} {:?}",
            us(f.wire.tick),
            us(f.wire.presented),
            us(f.schedule.at_ns),
            us(f.push_ns),
            us(f.gpu_done_ns),
            if f.commit_ns == 0 { 0 } else { us(f.commit_ns) },
            us(slot),
            if f.disturbed { "D" } else { "-" },
            if f.on_tick() { "T" } else { "-" },
            match f.fate {
                Fate::Shown { at_ns, .. } => format!("shown {}", us(at_ns)),
                ref other => format!("{other:?}"),
            },
        );
    }
    out
}
