//! Unit tests for the present pacing.
//!
//! `min_present_duration` folds the guest's vsync request, the user's
//! `present.maxFps` ceiling and the refresh rate a fullscreen request names
//! into the minimum seconds handed to `presentDrawable:afterMinimumDuration:`.
//! Bit-exact assertions pin every combination of the inputs: the lower of the
//! vsync and cap rates wins, an unknown panel rate still honours the user cap,
//! a mode rate paces only under vsync on a panel that is a whole multiple of
//! it, and only IMMEDIATE with no cap resolves to `0.0` for an unthrottled
//! free run. `mode_refresh_periods` is pinned at its boundaries directly, and
//! `mode_rate_left_to_the_panel`, which gates the warning, case by case.
//!
//! `pack_pacing` and `unpack_pacing` fold the same inputs into the one word an
//! attachment record holds. The round trip is pinned for both vsync states,
//! with and without a cap and a mode rate, and for the widest values.
//!
//! `backing_pixels` takes the screen's frame to the layer's scale, and
//! `ScreenPixels` round-trips through its one word. The panel cap itself is
//! tested where it lives, in `mtld3d_shared::render_size`.
//!
//! `PresentClock` round-trips through its one word, drops frames for the
//! rate only when it outruns the display, and asks to show a frame at its
//! tick plus the headroom, never more than a period and never in the past.
//! The clock pair an `Instant` converts through is read again when the thread
//! was descheduled between its two reads.

use std::time::{Duration, Instant};

use super::{
    CLOCK_PAIR_GAP, PACKED_MODE_HZ_MAX, PresentClock, PresentPacing, ScreenPixels, backing_pixels,
    closest_pair, host_seconds_at, micro_hz, min_present_duration, mode_rate_left_to_the_panel,
    mode_refresh_periods, pack_pacing, unpack_pacing,
};

/// A 1470x956 "looks like" mode on a 2560x1664 panel: its frame in points.
const AIR_POINTS: (u32, u32) = (1470, 956);
/// That frame in retina mode, at scale 2.
const AIR_BACKING: (u32, u32) = (2940, 1912);
const AIR_PANEL: (u32, u32) = (2560, 1664);
/// A 59.94 Hz display as `CGDisplayModeGetRefreshRate` gives it, 60000/1001.
const NTSC_HZ: f64 = 60_000.0 / 1001.0;

/// A clock at `rate_hz` on a display at `display_hz`, 0 for unknown.
fn clock(rate_hz: f64, display_hz: f64) -> PresentClock {
    PresentClock {
        rate_micro_hz: micro_hz(rate_hz),
        display_micro_hz: micro_hz(display_hz),
    }
}

#[test]
fn only_a_clock_that_outruns_the_display_drops_for_the_rate() {
    for (rate_hz, display_hz, refresh_hz) in [
        (60.0, NTSC_HZ, Some(NTSC_HZ)),
        (120.0, 60.0, Some(60.0)),
        (144.0, 120.0, Some(120.0)),
        (119.982_18, 120.0, None),
        (120.0, 119.9994, None),
        (60.0, 60.0, None),
        (50.0, 60.0, None),
        (144.0, 0.0, None),
    ] {
        let refresh = clock(rate_hz, display_hz).outrun_refresh();
        assert_eq!(
            refresh.map(|refresh| (1.0 / refresh.as_secs_f64()).round()),
            refresh_hz.map(f64::round),
            "{rate_hz} Hz on a {display_hz} Hz display"
        );
    }
}

#[test]
fn a_clocked_frame_is_shown_its_headroom_after_its_tick() {
    let ms = |ms: u64| Duration::from_millis(ms);
    let earlier = Instant::now();
    let now = earlier + ms(10);
    let target = |clock: PresentClock, tick| clock.show_target(tick, now);
    let pal = clock(50.0, 60.0);
    assert_eq!(target(pal, now + ms(5)), now + ms(9));
    assert_eq!(
        target(pal, earlier + ms(8)),
        now + ms(2),
        "a frame late by less than the headroom keeps the target its tick set"
    );
    assert_eq!(
        target(pal, earlier),
        now,
        "a later one is shown at the next refresh, never in the past"
    );
    assert_eq!(
        target(clock(1000.0, 60.0), now),
        now + ms(1),
        "the headroom is never more than a clock period"
    );
    assert_eq!(
        target(clock(50.0, 0.0), now),
        now + ms(4),
        "an unknown display rate changes nothing"
    );
}

#[test]
fn an_instant_converts_to_host_time_through_one_moment() {
    let earlier = Instant::now();
    let micros = |us: u64| Duration::from_micros(us);
    let now = earlier + micros(1500);
    assert!((host_seconds_at(now + micros(1500), now, 2.0) - 2.0015).abs() < 1e-12);
    assert!((host_seconds_at(earlier, now, 2.0) - 1.9985).abs() < 1e-12);
}

/// The rate and the display's rate share one word, each in its half.
#[test]
fn a_clock_survives_the_round_trip_through_one_word() {
    for (rate, display) in [(59_940_000, 120_000_000), (1, 0), (u32::MAX, u32::MAX)] {
        assert_eq!(
            PresentClock::from_bits(PresentClock::to_bits(rate, display)),
            Some(PresentClock {
                rate_micro_hz: rate,
                display_micro_hz: display,
            })
        );
    }
    assert_eq!(
        PresentClock::from_bits(PresentClock::to_bits(0, 60_000_000)),
        None,
        "no rate, no clock, whatever the display"
    );
}

/// The index of the pair [`closest_pair`] takes for reads `gaps` apart, and the reads it made.
fn pair_taken(gaps: &[Duration]) -> (usize, usize) {
    let mut reads = 0;
    let taken = closest_pair(|| {
        reads += 1;
        (gaps[reads - 1], reads - 1)
    });
    (taken, reads)
}

#[test]
fn a_clock_pair_is_read_again_until_nothing_came_between() {
    let wide = |times: u32| CLOCK_PAIR_GAP * times;
    assert_eq!(pair_taken(&[CLOCK_PAIR_GAP]), (0, 1), "close at once");
    assert_eq!(
        pair_taken(&[wide(5000), CLOCK_PAIR_GAP]),
        (1, 2),
        "the second read is close"
    );
    assert_eq!(
        pair_taken(&[wide(9), wide(3), wide(2), wide(4)]),
        (2, 4),
        "none is close: the closest of four"
    );
}

#[test]
fn a_rate_in_hertz_rounds_to_micro_hertz() {
    assert_eq!(micro_hz(NTSC_HZ), 59_940_060);
    assert_eq!(micro_hz(119.9994), 119_999_400);
    assert_eq!(micro_hz(0.0), 0);
    assert_eq!(micro_hz(-1.0), 0);
    assert_eq!(micro_hz(f64::NAN), 0);
}

#[test]
fn vsync_only_paces_at_panel_rate() {
    let pacing = PresentPacing {
        vsync_requested: true,
        max_fps: 0,
        mode_hz: 0,
    };
    let d = min_present_duration(120.0, &pacing);
    assert_eq!(d.to_bits(), (1.0_f64 / 120.0).to_bits());
}

#[test]
fn cap_only_bounds_the_free_run() {
    let pacing = PresentPacing {
        vsync_requested: false,
        max_fps: 30,
        mode_hz: 0,
    };
    let d = min_present_duration(120.0, &pacing);
    assert_eq!(d.to_bits(), (1.0_f64 / 30.0).to_bits());
}

#[test]
fn lower_rate_wins_when_both_active() {
    let below_panel = PresentPacing {
        vsync_requested: true,
        max_fps: 60,
        mode_hz: 0,
    };
    let d = min_present_duration(120.0, &below_panel);
    assert_eq!(d.to_bits(), (1.0_f64 / 60.0).to_bits());

    let above_panel = PresentPacing {
        vsync_requested: true,
        max_fps: 240,
        mode_hz: 0,
    };
    let d = min_present_duration(120.0, &above_panel);
    assert_eq!(d.to_bits(), (1.0_f64 / 120.0).to_bits());
}

#[test]
fn immediate_and_uncapped_free_runs() {
    let pacing = PresentPacing {
        vsync_requested: false,
        max_fps: 0,
        mode_hz: 0,
    };
    let d = min_present_duration(120.0, &pacing);
    assert_eq!(d.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn unknown_panel_rate_still_honours_the_cap() {
    let pacing = PresentPacing {
        vsync_requested: true,
        max_fps: 60,
        mode_hz: 0,
    };
    let d = min_present_duration(0.0, &pacing);
    assert_eq!(d.to_bits(), (1.0_f64 / 60.0).to_bits());
}

/// The duration `min_present_duration` derives on a `panel_hz` panel, as bits.
fn duration_bits(panel_hz: f64, vsync_requested: bool, max_fps: u32, mode_hz: u32) -> u64 {
    min_present_duration(
        panel_hz,
        &PresentPacing {
            vsync_requested,
            max_fps,
            mode_hz,
        },
    )
    .to_bits()
}

/// `1 / hz` as bits.
fn period_bits(hz: f64) -> u64 {
    (1.0_f64 / hz).to_bits()
}

#[test]
fn a_mode_rate_the_panel_is_a_whole_multiple_of_paces_every_nth_refresh() {
    for (panel, mode, paced) in [
        (120.0, 60, 60.0),
        (240.0, 60, 60.0),
        (120.0, 59, 60.0),
        (119.0, 60, 60.0),
        (59.0, 30, 30.0),
        (120.0, 40, 40.0),
        (120.0, 24, 24.0),
    ] {
        assert_eq!(
            duration_bits(panel, true, 0, mode),
            period_bits(paced),
            "{mode} Hz on a {panel} Hz panel"
        );
    }
}

#[test]
fn a_mode_rate_the_panel_is_no_whole_multiple_of_paces_at_the_panel() {
    for (panel, mode) in [
        (144.0, 60),
        (165.0, 60),
        (60.0, 50),
        (60.0, 75),
        (120.0, 100),
    ] {
        assert_eq!(
            duration_bits(panel, true, 0, mode),
            period_bits(panel),
            "{mode} Hz on a {panel} Hz panel"
        );
    }
}

#[test]
fn a_mode_rate_one_refresh_long_paces_at_the_panel() {
    for (panel, mode) in [(60.0, 60), (60.0, 59), (59.0, 60)] {
        assert_eq!(
            duration_bits(panel, true, 0, mode),
            period_bits(panel),
            "{mode} Hz on a {panel} Hz panel"
        );
    }
}

#[test]
fn the_cap_and_the_mode_rate_pace_at_the_lower_rate() {
    assert_eq!(duration_bits(120.0, true, 30, 60), period_bits(30.0));
    assert_eq!(duration_bits(120.0, true, 100, 60), period_bits(60.0));
}

#[test]
fn a_cap_just_below_the_panel_rate_holds() {
    assert_eq!(duration_bits(60.0, true, 59, 0), period_bits(59.0));
}

#[test]
fn a_mode_rate_needs_vsync_and_a_known_panel_rate() {
    assert_eq!(duration_bits(120.0, false, 0, 60), 0.0_f64.to_bits());
    assert_eq!(duration_bits(0.0, true, 0, 60), 0.0_f64.to_bits());
}

#[test]
fn the_refresh_periods_round_to_the_nearest_whole_multiple() {
    assert_eq!(mode_refresh_periods(60.0, 60), Some(1));
    assert_eq!(mode_refresh_periods(60.0, 59), Some(1));
    assert_eq!(mode_refresh_periods(60.0, 61), Some(1));
    assert_eq!(mode_refresh_periods(120.0, 60), Some(2));
    assert_eq!(mode_refresh_periods(118.0, 60), Some(2));
    assert_eq!(mode_refresh_periods(122.0, 60), Some(2));
}

#[test]
fn the_refresh_periods_allow_one_hz_per_refresh_and_no_more() {
    assert_eq!(mode_refresh_periods(60.0, 58), None);
    assert_eq!(mode_refresh_periods(117.0, 60), None);
    assert_eq!(mode_refresh_periods(123.0, 60), None);
    assert_eq!(mode_refresh_periods(144.0, 60), None);
}

#[test]
fn the_refresh_periods_need_both_rates() {
    assert_eq!(mode_refresh_periods(0.0, 60), None);
    assert_eq!(mode_refresh_periods(120.0, 0), None);
}

#[test]
fn the_refresh_periods_refuse_a_mode_rate_above_the_panel() {
    assert_eq!(mode_refresh_periods(60.0, 75), None);
    assert_eq!(mode_refresh_periods(60.0, 1000), None);
}

/// Whether `mode_rate_left_to_the_panel` holds for `mode_hz` on a `panel_hz` panel.
fn left_to_the_panel(panel_hz: f64, vsync_requested: bool, max_fps: u32, mode_hz: u32) -> bool {
    mode_rate_left_to_the_panel(
        panel_hz,
        &PresentPacing {
            vsync_requested,
            max_fps,
            mode_hz,
        },
    )
}

#[test]
fn a_mode_rate_the_panel_cannot_pace_is_left_to_the_panel() {
    assert!(left_to_the_panel(144.0, true, 0, 60));
    assert!(left_to_the_panel(60.0, true, 0, 75));
}

#[test]
fn a_ceiling_at_or_above_the_panel_rate_still_leaves_the_mode_rate_to_the_panel() {
    assert!(left_to_the_panel(144.0, true, 200, 60));
    assert!(left_to_the_panel(144.0, true, 144, 60));
}

#[test]
fn a_ceiling_below_the_panel_rate_paces_in_place_of_the_panel() {
    assert!(!left_to_the_panel(144.0, true, 30, 60));
    assert!(!left_to_the_panel(144.0, true, 60, 60));
}

#[test]
fn a_mode_rate_the_panel_paces_is_not_left_to_it() {
    assert!(!left_to_the_panel(120.0, true, 0, 60));
    assert!(!left_to_the_panel(60.0, true, 0, 59));
}

#[test]
fn no_mode_rate_is_left_to_the_panel_without_vsync_a_panel_rate_or_a_mode_rate() {
    assert!(!left_to_the_panel(144.0, false, 0, 60));
    assert!(!left_to_the_panel(0.0, true, 0, 60));
    assert!(!left_to_the_panel(144.0, true, 0, 0));
}

#[test]
fn pacing_survives_the_round_trip_through_one_word() {
    for (vsync_requested, max_fps, mode_hz) in [
        (true, 0, 0),
        (false, 0, 0),
        (true, 60, 0),
        (false, 240, 0),
        (true, 0, 60),
        (true, 30, 59),
    ] {
        let packed = pack_pacing(&PresentPacing {
            vsync_requested,
            max_fps,
            mode_hz,
        });
        let back = unpack_pacing(packed);
        assert_eq!(back.vsync_requested, vsync_requested);
        assert_eq!(back.max_fps, max_fps);
        assert_eq!(back.mode_hz, mode_hz);
    }
}

#[test]
fn the_widest_cap_and_mode_rate_survive_the_round_trip() {
    let packed = pack_pacing(&PresentPacing {
        vsync_requested: true,
        max_fps: u32::MAX,
        mode_hz: PACKED_MODE_HZ_MAX,
    });
    let back = unpack_pacing(packed);
    assert!(back.vsync_requested);
    assert_eq!(back.max_fps, u32::MAX);
    assert_eq!(back.mode_hz, PACKED_MODE_HZ_MAX);
}

#[test]
fn a_mode_rate_past_31_bits_saturates() {
    let packed = pack_pacing(&PresentPacing {
        vsync_requested: false,
        max_fps: 0,
        mode_hz: u32::MAX,
    });
    let back = unpack_pacing(packed);
    assert!(!back.vsync_requested);
    assert_eq!(back.max_fps, 0);
    assert_eq!(back.mode_hz, PACKED_MODE_HZ_MAX);
}

#[test]
fn the_backing_follows_the_layer_scale() {
    assert_eq!(backing_pixels(Some(AIR_POINTS), 2.0), Some(AIR_BACKING));
    // Retina off: the backing is in the layer's pixels, the points, so a
    // layer at scale 1 is never capped below its own size.
    assert_eq!(backing_pixels(Some(AIR_POINTS), 1.0), Some(AIR_POINTS));
    assert_eq!(backing_pixels(None, 2.0), None);
    assert_eq!(backing_pixels(Some(AIR_POINTS), 0.0), None);
}

#[test]
fn screen_pixels_survive_the_round_trip_through_one_word() {
    let back = ScreenPixels::unpack(
        ScreenPixels {
            panel: Some(AIR_PANEL),
            frame: Some(AIR_POINTS),
        }
        .pack(),
    );
    assert_eq!(
        (back.panel, back.frame),
        (Some(AIR_PANEL), Some(AIR_POINTS))
    );
    let back = ScreenPixels::unpack(ScreenPixels::UNKNOWN.pack());
    assert_eq!((back.panel, back.frame), (None, None));
    // A dimension past 16 bits is unknown rather than truncated.
    let back = ScreenPixels::unpack(
        ScreenPixels {
            panel: Some((70_000, 1664)),
            frame: Some(AIR_POINTS),
        }
        .pack(),
    );
    assert_eq!((back.panel, back.frame), (None, Some(AIR_POINTS)));
}
