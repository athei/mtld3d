//! Presents released on `present.clock`.
//!
//! A shown window whose device presents at `ONE` under `present.clock=50`
//! has each present released on the presenter's 50 Hz clock, 20 ms apart
//! whatever the display's rate; at `TWO` the clock runs at half the rate,
//! 40 ms apart. `IMMEDIATE` is not clocked. The workload runs in a child
//! with a private log and reads back the clock line the attachment logged
//! for each window, the drawables the show thread acquired for it, and the
//! tick the presenter gave each frame with how long before it the frame was
//! ready.
//!
//! A machine that stalls the test, the presenter or the GPU delays single
//! returns of `Present` by any amount, and a frame it makes ready late
//! rightly takes a later tick. So the ticks are judged frame by frame, and
//! the returns by what a stall leaves alone: none comes before the tick it
//! waits for. A window that acquires no drawable (a locked screen, or a
//! display that shows no window) is judged all the same, with a note: its
//! frames are held to their ticks unshown.
//!
//! Not covered: a hold that ends late while the ticks are right, since a
//! stall looks the same. One that ends 10 ms late on every second frame at
//! 50 Hz passes.

use std::time::{Duration, Instant};

use mtld3d_tests::{
    Harness, HarnessConfig,
    os::{HarnessWin32, set_window_pos},
};
use mtld3d_types::{
    D3D_OK, D3DPRESENT_INTERVAL_IMMEDIATE, D3DPRESENT_INTERVAL_ONE, D3DPRESENT_INTERVAL_TWO,
};

use crate::{
    device::{await_logged_lines, logged_lines, run_in_private_log_child, running_as},
    win32::device::per_process_window_origin,
};

/// The name the workload child runs under.
const CHILD_NAME: &str = "present-clock.exe";

/// The child's log filter: the present target's trace carries a line per released frame.
const CLOCK_LOG_FILTER: &str = "warn,mtld3d::unix=info,mtld3d::unix::present=trace";

/// The configuration entry every window of the workload runs under.
const CLOCK_ENTRY: &str = "present.clock=50";

/// The field only the presenter's line of a released frame carries.
const AHEAD: &str = " ahead_us=";

/// Presents before the judged ones, so the window is on screen and its clock has started.
const WARMUP: usize = 15;

/// Periods without a present before the judged ones, after which no frame is left in flight.
///
/// The first judged frames are then ready right after their calls, which
/// [`assert_no_early_return`] needs of one frame.
const IDLE_PERIODS: u32 = 5;

/// Judged presents per clocked window.
const PRESENTS: usize = 100;

/// Presents of the `IMMEDIATE` window, which only has to show it is not clocked.
const IMMEDIATE_PRESENTS: usize = 30;

/// The frames a `Present` runs ahead of the clock: the default frame latency.
const FRAME_LATENCY: usize = 3;

/// The frames that have to be ready before the tick ahead of theirs.
///
/// Such a frame waited for the clock and nothing else. A `Present` that keeps
/// up with the clock runs [`FRAME_LATENCY`] frames ahead of it, so all but
/// the first frame after a longer stall are; one that is slower than the
/// clock, by whatever holds it, has only a few (2 to 7 measured). A quarter
/// leaves room for a stall before three frames in four.
const MIN_HELD: usize = PRESENTS / 4;

/// How far a logged time may lie off: the log's whole microseconds and two clocks read in turn.
const TOLERANCE: Duration = Duration::from_micros(100);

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
    run_in_private_log_child(CHILD_NAME, CLOCK_LOG_FILTER);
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

/// Pump, clear and present once; when `Present` was called.
fn present(h: &Harness) -> Instant {
    assert!(h.pump(), "the window's thread got no WM_QUIT");
    assert_eq!(h.clear_target(0xFF20_4060), D3D_OK);
    let called = Instant::now();
    assert_eq!(h.present(), D3D_OK);
    called
}

/// The clock lines the attachment logged for `hwnd`.
fn clock_lines(hwnd: usize) -> Vec<String> {
    logged_lines(&format!("window {hwnd:#x} clocked at"))
}

/// Present into a window at `interval` and judge its frames against `period`.
///
/// The clock line has to name `rate_hz`, and the frames after the warm-up
/// have to pass [`assert_ticks`] and [`assert_no_early_return`]. A window that
/// acquired no drawable gets a note that its frames were not shown.
fn assert_clock_pace(interval: u32, rate_hz: u32, period: Duration) {
    // The windows before this one logged a line for each of their presents.
    let earlier = logged_lines(AHEAD).len();
    let h = shown_window(interval);
    for _ in 0..WARMUP {
        present(&h);
    }
    std::thread::sleep(period * IDLE_PERIODS);
    let start = Instant::now();
    let calls: Vec<PresentCall> = (0..PRESENTS)
        .map(|_| {
            let called = present(&h).duration_since(start);
            PresentCall {
                called,
                returned: start.elapsed(),
            }
        })
        .collect();
    let frames: Vec<ReleasedFrame> = await_logged_lines(AHEAD, earlier + WARMUP + PRESENTS)
        .iter()
        .skip(earlier + WARMUP)
        .map(|line| ReleasedFrame::parse(line))
        .collect();
    assert_eq!(frames.len(), PRESENTS, "one line for each present");

    let hwnd = h.hwnd();
    if logged_lines(&format!("drawable acquired on window {hwnd:#x} for")).is_empty() {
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
    assert_ticks(&frames, rate_hz, period);
    assert_no_early_return(&frames, &calls, rate_hz);
}

/// A judged `Present` on the test's clock, counted from before the first one.
struct PresentCall {
    called: Duration,
    returned: Duration,
}

/// A clocked frame as the presenter logged it when its hold ended.
#[derive(Debug)]
struct ReleasedFrame {
    /// The frame's tick, as host time.
    tick: Duration,
    /// How long before its tick the frame was ready.
    ahead: Duration,
}

impl ReleasedFrame {
    fn parse(line: &str) -> Self {
        let micros = |field: &str| {
            line.split_once(field)
                .and_then(|(_, rest)| rest.split_whitespace().next())
                .and_then(|value| value.parse().ok())
                .map_or_else(
                    || panic!("no number at {field:?} in {line:?}"),
                    Duration::from_micros,
                )
        };
        Self {
            tick: micros(" tick_us="),
            ahead: micros(AHEAD),
        }
    }
}

/// Every frame took the first tick free when it was ready, on one schedule of `period`.
///
/// A tick lies a whole number of periods after the first one, so a clock that
/// runs slow or fast, or starts over, leaves the schedule. No two frames
/// share a tick. A frame more than one period after the one before was ready
/// only after the tick ahead of its own, so a clock that skips a tick a frame
/// was ready for fails however long a stall made other frames wait. At least
/// [`MIN_HELD`] frames have to have been ready before the tick ahead of
/// theirs, or `Present` did not keep up with the clock.
fn assert_ticks(frames: &[ReleasedFrame], rate_hz: u32, period: Duration) {
    let first = frames[0].tick;
    let mut held = 0;
    for (index, pair) in frames.windows(2).enumerate() {
        let frame = &pair[1];
        let step = frame.tick.saturating_sub(pair[0].tick);
        let name = format!(
            "{rate_hz} Hz: frame {} of {PRESENTS}, ready {:?} before its tick, {step:?} after \
             the tick before",
            index + 2,
            frame.ahead
        );
        let elapsed = frame.tick.saturating_sub(first);
        let periods = (elapsed.as_secs_f64() / period.as_secs_f64()).round();
        assert!(
            elapsed.abs_diff(period.mul_f64(periods)) <= TOLERANCE,
            "{name}: {elapsed:?} after the first tick is no multiple of {period:?}"
        );
        assert!(
            step + TOLERANCE >= period,
            "{name}: two frames on one tick of {period:?}"
        );
        assert!(
            step <= period + TOLERANCE || frame.ahead < period + TOLERANCE,
            "{name}: the clock skipped a tick of {period:?} the frame was ready for"
        );
        if frame.ahead >= step {
            held += 1;
        }
    }
    assert!(
        held >= MIN_HELD,
        "{rate_hz} Hz: {held} of {PRESENTS} frames were ready before the tick ahead of theirs, \
         expected {MIN_HELD}: Present is slower than the clock; {frames:?}"
    );
}

/// No `Present` returned before the tick of the frame [`FRAME_LATENCY`] presents back.
///
/// The ticks are host time and the calls the test's own, so the ticks are
/// placed on the test's clock first. A frame is ready after its `Present` was
/// called, so its tick lies at least `ahead` after the call; every frame
/// gives such a bound for the whole schedule, and the latest one holds. It
/// places the ticks too early by the shortest time a frame took from the call
/// to being ready, and never too late: a stall makes that time longer and a
/// return later, so it cannot fail this check. A frame behind others is ready
/// up to a period after its call, since the one before has to be committed
/// first; the first frames after [`IDLE_PERIODS`] are ready well under a
/// millisecond after theirs, so a hold that ends a millisecond early on a
/// single frame fails.
fn assert_no_early_return(frames: &[ReleasedFrame], calls: &[PresentCall], rate_hz: u32) {
    let after_first = |frame: &ReleasedFrame| frame.tick.saturating_sub(frames[0].tick);
    let first_tick = frames
        .iter()
        .zip(calls)
        .map(|(frame, call)| (call.called + frame.ahead).saturating_sub(after_first(frame)))
        .max()
        .expect("a judged frame");
    for (index, (call, frame)) in calls.iter().skip(FRAME_LATENCY).zip(frames).enumerate() {
        let tick = first_tick + after_first(frame);
        assert!(
            call.returned + TOLERANCE >= tick,
            "{rate_hz} Hz: present {} of {PRESENTS} returned {:?} before the tick it waits for, \
             at {:?}",
            index + FRAME_LATENCY + 1,
            tick.saturating_sub(call.returned),
            call.returned
        );
    }
}
