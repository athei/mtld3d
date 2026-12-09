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

fn present(h: &Harness) {
    assert!(h.pump(), "the window's thread got no WM_QUIT");
    assert_eq!(h.clear_target(0xFF20_4060), D3D_OK);
    assert_eq!(h.present(), D3D_OK);
}

/// The clock lines the attachment logged for `hwnd`.
fn clock_lines(hwnd: usize) -> Vec<String> {
    logged_lines(&format!("window {hwnd:#x} clocked at"))
}

/// Time a window's presents at `interval` against `period`.
///
/// The clock line has to name `rate_hz`, the mean has to be within 5 % of
/// `period` and the median within 10 %. A frame the show thread cannot show
/// is held to its tick all the same, so the pace holds without a drawable;
/// a window that acquired none (a locked screen, or a display that shows no
/// window) gets a note that its frames were not shown.
fn assert_clock_pace(interval: u32, rate_hz: u32, period: Duration) {
    let h = shown_window(interval);
    for _ in 0..WARMUP {
        present(&h);
    }
    let mut last = Instant::now();
    let mut intervals: Vec<Duration> = (0..PRESENTS)
        .map(|_| {
            present(&h);
            let now = Instant::now();
            let interval = now - last;
            last = now;
            interval
        })
        .collect();
    let hwnd = h.hwnd();
    let drawables = logged_lines(&format!("drawable acquired on window {hwnd:#x} for")).len();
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
    let mean = intervals.iter().sum::<Duration>() / PRESENTS;
    intervals.sort_unstable();
    let median = intervals[intervals.len() / 2];
    let report = format!(
        "{rate_hz} Hz: presents {mean:?} apart (median {median:?}, p10 {:?}, p90 {:?}) against \
         {period:?}; {drawables} drawables acquired",
        intervals[intervals.len() / 10],
        intervals[intervals.len() * 9 / 10],
    );
    assert!(
        mean >= period.mul_f64(0.95) && mean <= period.mul_f64(1.05),
        "{report}: the mean is off"
    );
    assert!(
        median >= period.mul_f64(0.9) && median <= period.mul_f64(1.1),
        "{report}: the median is off"
    );
}
