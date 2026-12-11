//! Presents released on `present.clock`.
//!
//! A shown window whose device presents at `ONE` under `present.clock=50`
//! has each present released on the presenter's 50 Hz clock, so `Present`
//! returns 20 ms apart whatever the display's rate; at `TWO` the clock runs
//! at half the rate, 40 ms apart. `IMMEDIATE` is not clocked. The workload
//! runs in a child with a private log and reads back the clock line the
//! attachment logged for each window and the drawables the show thread
//! acquired for it. A window that acquires no drawable (a locked screen, or
//! a display that shows no window) is timed all the same, with a note: its
//! frames are held to their ticks unshown.

use std::time::{Duration, Instant};

use mtld3d_tests::{
    Harness, HarnessConfig,
    os::{HarnessWin32, set_window_pos},
};
use mtld3d_types::{
    D3D_OK, D3DPRESENT_INTERVAL_IMMEDIATE, D3DPRESENT_INTERVAL_ONE, D3DPRESENT_INTERVAL_TWO,
};

use crate::{
    device::{DRAWABLE_LOG_FILTER, logged_lines, run_in_private_log_child, running_as},
    win32::device::per_process_window_origin,
};

/// The name the workload child runs under.
const CHILD_NAME: &str = "present-clock.exe";

/// The configuration entry every window of the workload runs under.
const CLOCK_ENTRY: &str = "present.clock=50";

/// Presents before the timed ones, so the window is on screen and its clock has started.
const WARMUP: u32 = 15;

/// Timed presents per clocked window.
const PRESENTS: u32 = 100;

/// Timed intervals over [`LONG_INTERVAL_PERIODS`] periods a clocked window may have.
///
/// A stall of the test thread or the presenter gives one long interval
/// however long it lasts, and the presents queued behind it return early by
/// up to about two periods: the mean of the hundred rises by the stall less
/// that, this count by one. Hosted runners stall a run now and then; five in
/// a hundred lets a run through that a few stalls hit. A burst of them within
/// a second can fill the count while the median holds, so a run that fails
/// the count alone is timed once more on the same window, and the second run
/// decides. A clock that skips one tick in ten gives about ten intervals of
/// two periods in every run and fails both.
const LONG_INTERVALS_ALLOWED: usize = 5;

/// Periods past which an interval counts towards [`LONG_INTERVALS_ALLOWED`].
///
/// A skipped tick gives two periods give or take the timer's jitter, a few
/// milliseconds, so it always counts. A late wake the presenter recovers
/// from stays below: about one and a half periods at most for a test process
/// in the background.
const LONG_INTERVAL_PERIODS: f64 = 1.75;

/// The slowest presents a pace report names.
const SLOWEST_REPORTED: usize = 5;

/// Presents of the `IMMEDIATE` window, which only has to show it is not clocked.
const IMMEDIATE_PRESENTS: u32 = 30;

/// A shown window under a 50 Hz clock presents 20 ms apart at `ONE`, 40 ms at `TWO`.
#[test]
fn a_present_clock_paces_one_and_two_and_leaves_immediate_alone() {
    if running_as(CHILD_NAME) {
        workload();
        return;
    }
    // The child's shown windows take the activation, and a fullscreen device
    // that loses it puts the registry mode back, so the mode is held while
    // the child runs.
    let mode = Harness::factory_only();
    mode.hold_display_mode();
    run_in_private_log_child(CHILD_NAME, DRAWABLE_LOG_FILTER);
}

fn workload() {
    assert_clock_pace(D3DPRESENT_INTERVAL_ONE, 50, Duration::from_millis(20));
    assert_clock_pace(D3DPRESENT_INTERVAL_TWO, 25, Duration::from_millis(40));
    let h = shown_window(D3DPRESENT_INTERVAL_IMMEDIATE);
    for _ in 0..IMMEDIATE_PRESENTS {
        present(&h);
    }
    assert_eq!(
        clock_lines(h.hwnd()),
        Vec::<String>::new(),
        "an IMMEDIATE window is not clocked"
    );
}

/// A device on a shown, topmost window placed for this process, at `interval` under the clock.
fn shown_window(interval: u32) -> Harness {
    let h = Harness::create(&HarnessConfig {
        visible: true,
        presentation_interval: interval,
        config_entries: CLOCK_ENTRY,
        ..HarnessConfig::default()
    });
    let (x, y) = per_process_window_origin();
    set_window_pos(h.hwnd(), x, y, 640, 480);
    h.make_topmost();
    h
}

/// Pump, clear and present once; how long the `Present` call took.
fn present(h: &Harness) -> Duration {
    assert!(h.pump(), "the window's thread got no WM_QUIT");
    assert_eq!(h.clear_target(0xFF20_4060), D3D_OK);
    let call = Instant::now();
    assert_eq!(h.present(), D3D_OK);
    call.elapsed()
}

/// The clock lines the attachment logged for `hwnd`.
fn clock_lines(hwnd: usize) -> Vec<String> {
    logged_lines(&format!("window {hwnd:#x} clocked at"))
}

/// Time a window's presents at `interval` against `period`.
///
/// The clock line has to name `rate_hz`, the median interval has to be
/// within 5 % of `period`, at most [`LONG_INTERVALS_ALLOWED`] intervals may
/// be longer than [`LONG_INTERVAL_PERIODS`] periods, and the mean may not be
/// shorter than `period` by more than 5 %. A stall lengthens one interval and
/// the presents queued behind it return early, so it raises the mean, adds
/// one to the count and leaves the median alone; a clock that runs fast
/// lowers the mean, one that runs more than 5 % slow moves the median, and
/// one that skips ticks fills the count. A run that passes the median and
/// the mean and fails only the count is timed once more and the second run
/// decides; a failure then reports both runs. A failure names the
/// [`SLOWEST_REPORTED`] slowest presents. A frame the show thread cannot show
/// is held to its tick all the same, so the pace holds without a drawable; a
/// window that acquired none (a locked screen, or a display that shows no
/// window) gets a note that its frames were not shown.
fn assert_clock_pace(interval: u32, rate_hz: u32, period: Duration) {
    let h = shown_window(interval);
    for _ in 0..WARMUP {
        present(&h);
    }
    let long_bound = period.mul_f64(LONG_INTERVAL_PERIODS);
    let first = TimedRun::time(&h);
    let (run, earlier) = if first.in_pace(period) && first.long(long_bound) > LONG_INTERVALS_ALLOWED
    {
        let report = first.report(rate_hz, period, drawables(h.hwnd()));
        (TimedRun::time(&h), format!("; timed again after {report}"))
    } else {
        (first, String::new())
    };
    let hwnd = h.hwnd();
    let drawables = drawables(hwnd);
    if drawables == 0 {
        eprintln!(
            "{rate_hz} Hz: the shown window acquired no drawable (a locked screen, or a display \
             that shows no window); its frames were held to their ticks unshown"
        );
    }
    let clocked = clock_lines(hwnd);
    assert!(
        clocked
            .iter()
            .any(|line| line.contains(&format!("clocked at {rate_hz} Hz"))),
        "no clock line at {rate_hz} Hz for window {hwnd:#x}: {clocked:?}"
    );
    let report = format!("{}{earlier}", run.report(rate_hz, period, drawables));
    let median = run.median();
    assert!(
        median >= period.mul_f64(0.95) && median <= period.mul_f64(1.05),
        "{report}: the median is off"
    );
    assert!(
        run.long(long_bound) <= LONG_INTERVALS_ALLOWED,
        "{report}: more than {LONG_INTERVALS_ALLOWED} intervals are longer than \
         {LONG_INTERVAL_PERIODS} periods"
    );
    assert!(
        run.mean() >= period.mul_f64(0.95),
        "{report}: the mean is shorter than the period"
    );
}

/// The drawables the show thread acquired for `hwnd` so far.
fn drawables(hwnd: usize) -> usize {
    logged_lines(&format!("drawable acquired on window {hwnd:#x} for")).len()
}

/// [`PRESENTS`] presents into one window, timed.
struct TimedRun {
    /// When each present returned, after the first one was called.
    returned: Vec<Duration>,
    /// How long each `Present` call took; the rest of its interval was the test's pump and clear.
    in_present: Vec<Duration>,
    /// The interval each present ended: from the previous one's return, the first from its call.
    intervals: Vec<Duration>,
    /// `intervals`, shortest first.
    sorted: Vec<Duration>,
}

impl TimedRun {
    /// Present [`PRESENTS`] times into `h`'s window.
    fn time(h: &Harness) -> Self {
        let start = Instant::now();
        let (in_present, returned): (Vec<Duration>, Vec<Duration>) =
            (0..PRESENTS).map(|_| (present(h), start.elapsed())).unzip();
        let intervals: Vec<Duration> = returned
            .iter()
            .scan(Duration::ZERO, |last, &at| {
                let interval = at.saturating_sub(*last);
                *last = at;
                Some(interval)
            })
            .collect();
        let mut sorted = intervals.clone();
        sorted.sort_unstable();
        Self {
            returned,
            in_present,
            intervals,
            sorted,
        }
    }

    fn mean(&self) -> Duration {
        self.intervals.iter().sum::<Duration>() / PRESENTS
    }

    fn median(&self) -> Duration {
        self.sorted[self.sorted.len() / 2]
    }

    /// How many intervals are longer than `bound`.
    fn long(&self, bound: Duration) -> usize {
        self.intervals.iter().filter(|&&i| i > bound).count()
    }

    /// Whether the median is within 5 % of `period` and the mean no more than 5 % short of it.
    fn in_pace(&self, period: Duration) -> bool {
        let median = self.median();
        median >= period.mul_f64(0.95)
            && median <= period.mul_f64(1.05)
            && self.mean() >= period.mul_f64(0.95)
    }

    /// The run's pace against `period`, the window's `drawables` and the slowest presents.
    fn report(&self, rate_hz: u32, period: Duration, drawables: usize) -> String {
        let long_bound = period.mul_f64(LONG_INTERVAL_PERIODS);
        format!(
            "{rate_hz} Hz: presents {:?} apart (median {:?}, p10 {:?}, p90 {:?}) against \
             {period:?}, {} longer than {long_bound:?}; {drawables} drawables acquired; slowest: \
             {}",
            self.mean(),
            self.median(),
            self.sorted[self.sorted.len() / 10],
            self.sorted[self.sorted.len() * 9 / 10],
            self.long(long_bound),
            self.slowest(),
        )
    }

    /// The [`SLOWEST_REPORTED`] longest intervals, slowest first.
    ///
    /// Each names its present, counted from 1 among the run's, the interval
    /// that ended with it, how much of that the `Present` call took, and when
    /// it returned after the run's first present was called, so a failure
    /// says when the stall was and whether `Present` or the test's own pump
    /// and clear took it.
    fn slowest(&self) -> String {
        let mut order: Vec<usize> = (0..self.intervals.len()).collect();
        order.sort_unstable_by_key(|&index| core::cmp::Reverse(self.intervals[index]));
        order
            .iter()
            .take(SLOWEST_REPORTED)
            .map(|&index| {
                format!(
                    "present {} took {:?} ({:?} in Present) and returned at {:?}",
                    index + 1,
                    self.intervals[index],
                    self.in_present[index],
                    self.returned[index]
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}
