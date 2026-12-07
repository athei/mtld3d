//! `present.clock`: a fullscreen device's `Present` keeps its mode's refresh rate, not the panel's.
//!
//! Each test takes a device fullscreen at a refresh rate no Mac panel runs
//! at, presents until its clock has settled, and times the `Present` calls
//! that follow. They return on the clock's ticks whether or not the window
//! is shown, since the API thread keeps the clock, so the hidden window the
//! suite uses measures the same pace a shown one would.

use std::time::{Duration, Instant};

use mtld3d_tests::{Harness, HarnessConfig};
use mtld3d_types::{
    D3D_OK, D3DCLEAR_TARGET, D3DFMT_X8R8G8B8, D3DPRESENT_INTERVAL_ONE, D3DPRESENT_PARAMETERS,
    D3DSWAPEFFECT_DISCARD,
};

/// Presents before the timed ones: the clock's first presents fill its queue and return at once.
const WARM_UP_PRESENTS: usize = 10;

/// How far the median interval may stray from the clock's period, as a fraction of it.
///
/// Wide, so a loaded runner's late wake-ups do not fail it, and still far
/// narrower than the gap between the clock's rate and any panel's.
const MEDIAN_TOLERANCE: f64 = 0.15;

/// The least the mean interval may be, as a fraction of the clock's period.
///
/// A late `Present` takes a later tick, so a slow runner only lengthens the
/// mean; one shorter than this means `Present` returned faster than the clock.
const MEAN_FLOOR: f64 = 0.95;

/// A device created under `config_entries` and taken fullscreen at `refresh_hz`.
fn fullscreen_at(config_entries: &'static str, refresh_hz: u32) -> Harness {
    let h = Harness::create(&HarnessConfig {
        config_entries,
        ..HarnessConfig::default()
    });
    let mut pp = D3DPRESENT_PARAMETERS {
        back_buffer_width: 640,
        back_buffer_height: 480,
        back_buffer_format: D3DFMT_X8R8G8B8,
        back_buffer_count: 1,
        multi_sample_type: 0,
        multi_sample_quality: 0,
        swap_effect: D3DSWAPEFFECT_DISCARD,
        device_window: h.hwnd(),
        windowed: 0,
        enable_auto_depth_stencil: 0,
        auto_depth_stencil_format: 0,
        flags: 0,
        full_screen_refresh_rate_in_hz: refresh_hz,
        presentation_interval: D3DPRESENT_INTERVAL_ONE,
    };
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "fullscreen Reset at {refresh_hz} Hz"
    );
    h
}

/// The intervals between `frames` presents that follow the warm-up.
fn present_intervals(h: &Harness, frames: usize) -> Vec<Duration> {
    let present = |i: usize| {
        let color = if i.is_multiple_of(2) {
            0xff20_2030
        } else {
            0xff30_2020
        };
        assert_eq!(h.clear(D3DCLEAR_TARGET, color, 1.0, 0), D3D_OK, "Clear {i}");
        assert_eq!(h.present(), D3D_OK, "Present {i}");
        Instant::now()
    };
    for i in 0..WARM_UP_PRESENTS {
        present(i);
    }
    let times: Vec<Instant> = (0..=frames)
        .map(|i| present(WARM_UP_PRESENTS + i))
        .collect();
    times.windows(2).map(|pair| pair[1] - pair[0]).collect()
}

/// Assert that `intervals` keep a clock of `period`, naming `what` on failure.
fn assert_paced_at(intervals: &[Duration], period: Duration, what: &str) {
    let mut sorted = intervals.to_vec();
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    let mean = intervals.iter().sum::<Duration>() / u32::try_from(intervals.len()).unwrap();
    let off = (median.as_secs_f64() - period.as_secs_f64()).abs() / period.as_secs_f64();
    assert!(
        off <= MEDIAN_TOLERANCE,
        "{what}: median Present interval {median:?} is more than {}% off the clock's {period:?} \
         (mean {mean:?})",
        MEDIAN_TOLERANCE * 100.0
    );
    assert!(
        mean.as_secs_f64() >= period.as_secs_f64() * MEAN_FLOOR,
        "{what}: mean Present interval {mean:?} is shorter than the clock's {period:?} allows \
         (median {median:?})"
    );
}

/// Under `game`, a 50 Hz mode's `Present` returns every 20 ms, whatever the panel's rate.
#[test]
fn a_fullscreen_mode_paces_present_at_its_own_refresh_rate() {
    let h = fullscreen_at("present.clock=game", 50);
    let intervals = present_intervals(&h, 60);
    assert_paced_at(
        &intervals,
        Duration::from_millis(20),
        "present.clock=game at 50 Hz",
    );
}

/// A rate given as a ratio paces at that rate, whatever the mode asked for.
#[test]
fn a_rational_clock_rate_overrides_the_mode() {
    let h = fullscreen_at("present.clock=100000/1001", 50);
    let intervals = present_intervals(&h, 100);
    assert_paced_at(
        &intervals,
        Duration::from_micros(10_010),
        "present.clock=100000/1001 over a 50 Hz mode",
    );
}
