//! The present clock: `Present` returns on a steady clock at a fullscreen mode's refresh rate.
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

use mtld3d_types::D3DPRESENT_PARAMETERS;

use crate::present::{DisplaySync, display_sync_for, interval_divisor};

/// Nanoseconds in a second.
const NS_PER_SEC: u64 = 1_000_000_000;

/// The refresh rate `present.clock = game` reads a mode's `0` (the adapter default) as.
pub const DEFAULT_MODE_HZ: u32 = 60;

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

    /// The period of `n` ticks of this one.
    #[must_use]
    pub fn times(self, n: u32) -> Option<Self> {
        let num = self.num.checked_mul(u64::from(n))?;
        let divisor = gcd(num, self.den);
        Some(Self {
            num: num / divisor,
            den: self.den / divisor,
        })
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

/// `present.clock`: what a fullscreen device's `Present` is paced by.
///
/// A clocked frame is shown a fixed headroom after its tick, room for its GPU work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentClockSetting {
    /// The display: `Present` returns at the panel's refresh, capped by `present.maxFps`.
    Display,
    /// A clock at the refresh rate the game's mode asked for, `0` read as [`DEFAULT_MODE_HZ`].
    Game,
    /// A clock at this period, whatever the device's mode.
    Period(ClockPeriod),
}

/// The slowest rate `present.clock` accepts, in hertz.
const MIN_CLOCK_HZ: u64 = 1;

/// The fastest rate `present.clock` accepts, in hertz.
const MAX_CLOCK_HZ: u64 = 1000;

/// The most decimal places a `present.clock` rate may carry.
const MAX_DECIMALS: usize = 6;

impl PresentClockSetting {
    /// Parse a `present.clock` value; `None` for one that names no setting.
    ///
    /// `display`; or `game` or a rate in hertz from 1 to 1000, as a decimal
    /// (`50`, `59.94`) or a ratio of integers (`60000/1001`).
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        if value.eq_ignore_ascii_case("display") {
            return Some(Self::Display);
        }
        if value.eq_ignore_ascii_case("game") {
            return Some(Self::Game);
        }
        let (hz_num, hz_den) = match value.split_once('/') {
            Some((num, den)) => (whole(num)?, whole(den)?),
            None => decimal(value)?,
        };
        if hz_den == 0
            || hz_num < MIN_CLOCK_HZ.checked_mul(hz_den)?
            || hz_num > MAX_CLOCK_HZ.checked_mul(hz_den)?
        {
            return None;
        }
        ClockPeriod::from_hz(hz_num, hz_den).map(Self::Period)
    }

    /// How the setting reads in the log: `display`, `game`, or the clock's rate.
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::Display => "display".to_owned(),
            Self::Game => "game".to_owned(),
            Self::Period(period) => rate_label(period),
        }
    }
}

/// A period's rate as the log writes it, in hertz to the millihertz: `59.940 Hz`.
#[must_use]
pub fn rate_label(period: ClockPeriod) -> String {
    let mhz = period.millihertz();
    format!("{}.{:03} Hz", mhz / 1000, mhz % 1000)
}

/// An unsigned integer of ASCII digits alone, no sign or spaces.
fn whole(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// A decimal such as `59.94` as the ratio `5994 / 100`.
fn decimal(text: &str) -> Option<(u64, u64)> {
    let (int, frac) = match text.split_once('.') {
        Some((int, frac)) => (int, Some(frac)),
        None => (text, None),
    };
    let int = whole(int)?;
    let Some(frac) = frac else {
        return Some((int, 1));
    };
    if frac.len() > MAX_DECIMALS {
        return None;
    }
    let scale = 10_u64.pow(u32::try_from(frac.len()).ok()?);
    let frac = whole(frac)?;
    Some((int.checked_mul(scale)?.checked_add(frac)?, scale))
}

/// The clock a device presenting with `pp` keeps under `setting`, `None` for the display.
///
/// Only a fullscreen device that presents on vertical blanks is paced by a
/// clock: a windowed one shares the desktop's refresh, and `IMMEDIATE`
/// waits for none. A divided interval (`TWO`, `THREE`, `FOUR`) returns on
/// every second, third or fourth tick.
#[must_use]
pub fn device_clock(
    setting: PresentClockSetting,
    pp: &D3DPRESENT_PARAMETERS,
) -> Option<ClockPeriod> {
    if pp.windowed != 0 || display_sync_for(pp.presentation_interval) == DisplaySync::Off {
        return None;
    }
    let rate_period = match setting {
        PresentClockSetting::Display => return None,
        PresentClockSetting::Game => {
            let hz = match pp.full_screen_refresh_rate_in_hz {
                0 => DEFAULT_MODE_HZ,
                hz => hz,
            };
            ClockPeriod::from_hz(u64::from(hz), 1)?
        }
        PresentClockSetting::Period(period) => period,
    };
    rate_period.times(interval_divisor(pp.presentation_interval))
}

/// Whether a `Reset` from `previous` to `next` begins the clock again.
///
/// A change of the display mode (its size or rate), of windowed or
/// fullscreen, or of the interval: a mode change on a real display starts
/// its refreshes over.
#[must_use]
pub const fn restarts(previous: &D3DPRESENT_PARAMETERS, next: &D3DPRESENT_PARAMETERS) -> bool {
    previous.windowed != next.windowed
        || previous.back_buffer_width != next.back_buffer_width
        || previous.back_buffer_height != next.back_buffer_height
        || previous.full_screen_refresh_rate_in_hz != next.full_screen_refresh_rate_in_hz
        || previous.presentation_interval != next.presentation_interval
}

/// What one `Present` takes of the clock, in host-clock nanoseconds.
#[derive(Debug, PartialEq, Eq)]
pub struct Tick {
    /// When the `Present` returns: its return tick, or at once when that has passed.
    pub release_ns: u64,
    /// The tick the `Present` returns on, its frame shown a headroom after it.
    pub tick_ns: u64,
    /// When the `Present` came.
    pub presented_ns: u64,
}

/// Vertical-blank lines a clocked display scans after a mode's visible ones.
///
/// D3D9's display mode names no total line count, so the vertical blank is
/// taken as twenty lines, the count Wine's own raster status assumes.
pub const VBLANK_LINES: u32 = 20;

/// Where a clocked display's raster is, as `GetRasterStatus` reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasterStatus {
    /// Whether the raster is in the vertical blank.
    pub in_vblank: bool,
    /// The visible line the raster is on, 0 in the vertical blank.
    pub scan_line: u32,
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

    /// The period the clock ticks at, a divided interval's included.
    #[must_use]
    pub const fn period(&self) -> ClockPeriod {
        self.period
    }

    /// Start the clock at `now` if it has not started.
    ///
    /// A game may watch the raster before its first `Present`; the clock's
    /// ticks then count from that look, and the first `Present` takes the
    /// next tick to come.
    pub const fn start_at(&mut self, now: u64) {
        if self.start.is_none() {
            self.start = Some(now);
        }
    }

    /// The tick `present` at `now` takes, with `queue_frames` frames allowed queued.
    ///
    /// The first `Present` takes tick 0 at `now` and returns at once. Every
    /// later one takes the tick after the last one taken, or, once that has
    /// passed, skips the missed ticks and takes the next one still to come
    /// at `now`; it returns on the tick `queue_frames - 1` before its own, or
    /// at once when that has passed.
    /// Its frame is shown a headroom after the tick it returns on: the time
    /// is what decides which frames a slower display shows, and a frame shown
    /// from when its `Present` came instead would flip that choice back and
    /// forth.
    pub fn next(&mut self, now: u64, queue_frames: u32, present: u32) -> Tick {
        self.settle(now);
        let period = self.period;
        let Some(start) = self.start else {
            self.start = Some(now);
            self.k = 0;
            self.queued.push_back((present, 0));
            return Tick {
                release_ns: now,
                tick_ns: now,
                presented_ns: now,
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
        let ahead = u64::from(queue_frames.saturating_sub(1));
        let returns_tick = k.saturating_sub(ahead);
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
            release_ns: returns_on.max(now),
            tick_ns: returns_on,
            presented_ns: now,
        }
    }

    /// The last tick at or before `now`: its number from tick 0 and its time.
    ///
    /// `None` before the clock starts.
    #[must_use]
    pub fn last_tick(&self, now: u64) -> Option<(u64, u64)> {
        let start = self.start?;
        if now < start {
            return Some((0, start));
        }
        let mut k = self.period.ticks_in(now - start);
        while self.period.tick(start, k + 1) <= now {
            k += 1;
        }
        Some((k, self.period.tick(start, k)))
    }

    /// When the first tick after `now` falls; `None` before the clock starts.
    #[must_use]
    pub fn next_tick_after(&self, now: u64) -> Option<u64> {
        let start = self.start?;
        if now < start {
            return Some(start);
        }
        let (k, _) = self.last_tick(now)?;
        Some(self.period.tick(start, k + 1))
    }

    /// The refresh number of tick `k`.
    const fn refresh(&self, k: u64) -> u64 {
        self.first_refresh.saturating_add(k)
    }

    /// The last refresh at or before `now`, with its time; `None` before the clock starts.
    #[must_use]
    pub fn last_refresh(&self, now: u64) -> Option<(u64, u64)> {
        self.last_tick(now).map(|(k, at)| (self.refresh(k), at))
    }

    /// Where the raster of a mode `visible_lines` tall is at `now`; `None` before the clock starts.
    ///
    /// A tick is the start of a vertical blank, the moment a vsync
    /// `Present` returns on, and the visible lines are scanned evenly over
    /// the rest of the period.
    #[must_use]
    pub fn raster(&self, now: u64, visible_lines: u32) -> Option<RasterStatus> {
        let start = self.start?;
        let (k, at) = self.last_tick(now)?;
        let period = self.period.tick(start, k + 1).saturating_sub(at).max(1);
        let total = u64::from(visible_lines) + u64::from(VBLANK_LINES);
        let elapsed = now.saturating_sub(at).min(period - 1);
        let line = u128::from(elapsed) * u128::from(total) / u128::from(period);
        let line = u32::try_from(line).unwrap_or(u32::MAX);
        Some(if line < VBLANK_LINES || visible_lines == 0 {
            RasterStatus {
                in_vblank: true,
                scan_line: 0,
            }
        } else {
            RasterStatus {
                in_vblank: false,
                scan_line: (line - VBLANK_LINES).min(visible_lines - 1),
            }
        })
    }

    /// The last present shown by `now`.
    pub fn shown(&mut self, now: u64) -> ShownPresent {
        self.settle(now);
        self.shown
    }

    /// What the clock hands the next one at `now`.
    pub fn counts(&mut self, now: u64) -> ClockCounts {
        let shown = self.shown(now);
        let next_refresh = match self.last_refresh(now) {
            Some((refresh, _)) => refresh.saturating_add(1),
            None => self.first_refresh,
        };
        ClockCounts {
            next_refresh,
            shown,
        }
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

#[cfg(test)]
mod tests;
