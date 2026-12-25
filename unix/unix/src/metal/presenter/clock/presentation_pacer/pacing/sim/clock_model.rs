//! The game side of the present clock, as the simulator models it: `Present` on a steady clock.
//!
//! Taken from mtld3d's own clock, which this pacer was first written for, so
//! the simulator's games return from `Present` as they would there.
//!
//! A fullscreen D3D9 device sets its own display mode, and `Present` with a
//! vsync interval returns once per refresh of that mode, so a game may time
//! itself by counting presents. A Mac panel keeps its own rate whatever mode
//! the game asks for, so under `present.clock` the device's `Present` returns
//! on a clock kept here instead, at the mode's rate, and each frame is shown
//! at the time its tick names, whatever the panel's rate.
//!
//! Ticks are counted from the first `Present`, tick `k` at `start + k * num /
//! den` nanoseconds from a rational period, so no rate drifts. The swap
//! chain's queue is modeled rather than a wait for every tick: each frame
//! takes the next free tick, and `Present` returns once no more than the
//! device's frame latency of frames are queued, on the tick that many before
//! its own. A game a little ahead keeps the queue full and returns on every
//! tick, and a `Present` a little late still finds its tick free. A frame
//! later than the queue can absorb skips the ticks already past and takes
//! the next one still to come, as a missed vertical blank does, and the schedule never shifts.

use std::collections::VecDeque;

/// Nanoseconds in a second.
const NS_PER_SEC: u64 = 1_000_000_000;

/// The period of a clock, `num / den` nanoseconds.
///
/// A rational, so a rate no whole number of hertz or nanoseconds expresses
/// (an NTSC 60000/1001 Hz, or a pixel clock over a frame's total pixels) is
/// kept exactly and its ticks never drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockPeriod {
    num: u64,
    den: u64,
}

impl ClockPeriod {
    /// The period of a rate of `hz_num / hz_den` hertz; `None` for a zero or unrepresentable one.
    #[must_use]
    pub fn from_hz(hz_num: u64, hz_den: u64) -> Option<Self> {
        if hz_num == 0 || hz_den == 0 {
            return None;
        }
        let num = hz_den.checked_mul(NS_PER_SEC)?;
        let divisor = gcd(num, hz_num);
        Some(Self {
            num: num / divisor,
            den: hz_num / divisor,
        })
    }

    /// A period of `num / den` nanoseconds; `None` for a zero numerator or denominator.
    #[must_use]
    pub const fn from_ns(num: u64, den: u64) -> Option<Self> {
        if num == 0 || den == 0 {
            return None;
        }
        let divisor = gcd(num, den);
        Some(Self {
            num: num / divisor,
            den: den / divisor,
        })
    }

    /// The period as the ratio `(num, den)` of nanoseconds, in lowest terms.
    #[must_use]
    pub const fn ns_ratio(self) -> (u64, u64) {
        (self.num, self.den)
    }

    /// The period in whole nanoseconds, rounded down.
    #[must_use]
    pub const fn whole_ns(self) -> u64 {
        self.num / self.den
    }

    /// When tick `k` falls, `start` being tick 0's time, in nanoseconds.
    #[must_use]
    pub fn tick(self, start: u64, k: u64) -> u64 {
        let offset = u128::from(k) * u128::from(self.num) / u128::from(self.den);
        start.saturating_add(u64::try_from(offset).unwrap_or(u64::MAX))
    }

    /// The last tick at or before `start + elapsed`, or the one before it, from tick 0 at `start`.
    ///
    /// The tick's time rounds down to a whole nanosecond, so a time on a tick
    /// can count as the tick before; a caller that needs the exact tick steps
    /// on with [`Self::tick`].
    #[must_use]
    pub fn ticks_in(self, elapsed: u64) -> u64 {
        let k = u128::from(elapsed) * u128::from(self.den) / u128::from(self.num);
        u64::try_from(k).unwrap_or(u64::MAX)
    }

    /// The rate in millihertz, rounded to the nearest, for the log.
    #[must_use]
    pub fn millihertz(self) -> u64 {
        let mhz = (u128::from(self.den) * u128::from(NS_PER_SEC) * 1000 + u128::from(self.num) / 2)
            / u128::from(self.num);
        u64::try_from(mhz).unwrap_or(u64::MAX)
    }
}

/// A period's rate as the log writes it, in hertz to the millihertz: `59.940 Hz`.
#[must_use]
pub fn rate_label(period: ClockPeriod) -> String {
    let mhz = period.millihertz();
    format!("{}.{:03} Hz", mhz / 1000, mhz % 1000)
}

/// What one `Present` takes of the clock, in host-clock nanoseconds.
#[derive(Debug, PartialEq, Eq)]
pub struct Tick {
    /// When the `Present` returns: its return tick, or at once when that has passed.
    pub release: u64,
    /// The tick the `Present` returns on, its frame shown a headroom after it.
    pub returns_on: u64,
    /// When the `Present` came.
    pub came: u64,
}

/// A present a clock has shown: its number and the refresh it was shown on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShownPresent {
    /// The `Present`'s number, counted from the device's first.
    pub present: u32,
    /// The refresh it was shown on.
    pub refresh: u64,
}

/// What a clock hands the next one: where the refresh count stands and the last present shown.
///
/// A display's refreshes keep counting through a mode change, so a new
/// clock's first tick numbers on from the last one's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClockCounts {
    /// The number the next clock's first tick takes.
    pub next_refresh: u64,
    /// The last present shown, all zero before the first.
    pub shown: ShownPresent,
}

/// One device's present clock: its period and the ticks its presents have taken.
///
/// Each tick is a refresh, numbered on from the clock before it. A present
/// is shown on the tick its `Present` returns on, or on the first tick after
/// it came when that has passed.
#[derive(Debug)]
pub struct TickClock {
    period: ClockPeriod,
    /// Tick 0's time; `None` until the first `Present` or the first look at the raster.
    start: Option<u64>,
    /// The tick the last `Present` took.
    k: u64,
    /// The number tick 0 takes.
    first_refresh: u64,
    /// Presents not yet shown, oldest first: each one's number and the tick it is shown on.
    queued: VecDeque<(u32, u64)>,
    /// The last present whose tick has come.
    shown: ShownPresent,
}

impl TickClock {
    /// A clock ticking at `period` whose first tick is the next `Present`.
    ///
    /// Its refreshes count on from `counts`, and its last present shown is
    /// that one's until it shows one.
    #[must_use]
    pub const fn new(period: ClockPeriod, counts: ClockCounts) -> Self {
        Self {
            period,
            start: None,
            k: 0,
            first_refresh: counts.next_refresh,
            queued: VecDeque::new(),
            shown: counts.shown,
        }
    }

    /// The tick `present` at `now` takes: the first at or after `now`, after the last taken.
    ///
    /// The first `Present` takes tick 0 at `now` and returns at once. Every
    /// later one takes the tick after the last one taken, or, once that has
    /// passed, skips the missed ticks and takes the next one still to come
    /// at `now`, and returns on it.
    /// Its frame is shown a headroom after the tick it returns on: the time
    /// is what decides which frames a slower display shows, and a frame shown
    /// from when its `Present` came instead would flip that choice back and
    /// forth.
    pub fn next(&mut self, now: u64, present: u32) -> Tick {
        self.settle(now);
        let period = self.period;
        let Some(start) = self.start else {
            self.start = Some(now);
            self.k = 0;
            self.queued.push_back((present, 0));
            return Tick {
                release: now,
                returns_on: now,
                came: now,
            };
        };
        let mut k = self.k + 1;
        if period.tick(start, k) < now {
            k = period.ticks_in(now - start);
            while period.tick(start, k) < now {
                k += 1;
            }
        }
        self.k = k;
        let returns_tick = k;
        let returns_on = period.tick(start, returns_tick);
        // Shown on the tick it returns on, or, when that has passed, on the
        // first tick after it came, as a frame that misses a vertical blank
        // goes out on the next.
        let mut shown_tick = returns_tick;
        if returns_on < now {
            shown_tick = shown_tick.max(period.ticks_in(now - start));
            while period.tick(start, shown_tick) < now {
                shown_tick += 1;
            }
        }
        self.queued.push_back((present, shown_tick));
        Tick {
            release: returns_on.max(now),
            returns_on,
            came: now,
        }
    }

    /// The refresh number of tick `k`.
    const fn refresh(&self, k: u64) -> u64 {
        self.first_refresh.saturating_add(k)
    }

    /// Mark shown every queued present whose tick has come by `now`.
    fn settle(&mut self, now: u64) {
        let Some(start) = self.start else {
            return;
        };
        while let Some(&(present, k)) = self.queued.front()
            && self.period.tick(start, k) <= now
        {
            self.shown = ShownPresent {
                present,
                refresh: self.refresh(k),
            };
            self.queued.pop_front();
        }
    }
}

/// The greatest common divisor of `a` and `b`, 1 when both are 0.
const fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    if a == 0 { 1 } else { a }
}
