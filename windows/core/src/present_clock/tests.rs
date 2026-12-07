use mtld3d_types::{
    D3DPRESENT_INTERVAL_DEFAULT, D3DPRESENT_INTERVAL_IMMEDIATE, D3DPRESENT_INTERVAL_ONE,
    D3DPRESENT_INTERVAL_TWO, D3DSWAPEFFECT_DISCARD,
};

use super::*;

const MS: u64 = 1_000_000;

/// A fullscreen 640x480 mode at `hz` presenting at `interval`.
const fn fullscreen(hz: u32, interval: u32) -> D3DPRESENT_PARAMETERS {
    D3DPRESENT_PARAMETERS {
        back_buffer_width: 640,
        back_buffer_height: 480,
        back_buffer_format: 0,
        back_buffer_count: 1,
        multi_sample_type: 0,
        multi_sample_quality: 0,
        swap_effect: D3DSWAPEFFECT_DISCARD,
        device_window: 0,
        windowed: 0,
        enable_auto_depth_stencil: 0,
        auto_depth_stencil_format: 0,
        flags: 0,
        full_screen_refresh_rate_in_hz: hz,
        presentation_interval: interval,
    }
}

fn ntsc() -> ClockPeriod {
    ClockPeriod::from_hz(60_000, 1_001).expect("a rate")
}

/// A 1920x1080 mode's 285.5 MHz pixel clock over its 2080 x 1144 total pixels.
fn pixel_clock_120() -> ClockPeriod {
    ClockPeriod::from_hz(285_500_000, 2_080 * 1_144).expect("a rate")
}

#[test]
fn a_rational_rate_keeps_its_exact_period() {
    assert_eq!(ntsc().whole_ns(), 16_683_333);
    assert_eq!(ntsc().millihertz(), 59_940);
    assert_eq!(pixel_clock_120().whole_ns(), 8_334_570);
    assert_eq!(pixel_clock_120().millihertz(), 119_982);
    let sixty = ClockPeriod::from_hz(60, 1).expect("a rate");
    assert_eq!(sixty.whole_ns(), 16_666_666);
    assert_eq!(sixty.millihertz(), 60_000);
    assert_eq!(ClockPeriod::from_hz(0, 1), None, "no rate");
    assert_eq!(ClockPeriod::from_hz(60, 0), None, "no rate");
    assert_eq!(
        ClockPeriod::from_hz(5_994, 100),
        Some(ClockPeriod::from_hz(2_997, 50).expect("a rate")),
        "a period is kept in lowest terms, so equal rates compare equal"
    );
}

#[test]
fn ticks_do_not_drift_over_many_periods() {
    let start = 7 * MS;
    // 60000 ticks of 1001/60000 s are 1001 s exactly.
    assert_eq!(ntsc().tick(start, 60_000), start + 1_001 * 1_000_000_000);
    // A whole-nanosecond period would be 20 us short after the same ticks.
    assert_eq!(60_000 * ntsc().whole_ns(), 1_000_999_980_000);
    // 285.5 million ticks of 2379520 / 285.5 MHz are 2379520 s; a day of
    // ticks lands within a nanosecond of its exact time.
    assert_eq!(
        pixel_clock_120().tick(0, 285_500_000),
        2_379_520 * 1_000_000_000
    );
    let day_ticks = 86_400 * 285_500_000 / (2_080 * 1_144);
    let exact = u128::from(day_ticks) * 2_080 * 1_144 * 1_000_000_000 / 285_500_000;
    assert_eq!(
        u128::from(pixel_clock_120().tick(0, day_ticks)),
        exact,
        "tick {day_ticks}"
    );
    for k in [0, 1, 2, 1_000, 123_456_789] {
        let at = ntsc().tick(start, k);
        let counted = ntsc().ticks_in(at - start);
        assert!(
            counted == k || counted + 1 == k,
            "tick {k} counts as {counted}"
        );
        assert!(ntsc().tick(start, counted) <= at, "never past the time");
    }
}

#[test]
fn a_divided_period_is_whole_ticks_of_the_rate() {
    let two = ntsc().times(2).expect("a period");
    assert_eq!(two.tick(0, 30_000), ntsc().tick(0, 60_000));
    assert_eq!(two.millihertz(), 29_970);
}

#[test]
fn the_first_present_takes_tick_zero_and_returns_at_once() {
    let mut clock = TickClock::new(ntsc(), ClockCounts::default());
    let tick = clock.next(5 * MS, 3, 0);
    assert_eq!(
        tick,
        Tick {
            release_ns: 5 * MS,
            tick_ns: 5 * MS,
            presented_ns: 5 * MS,
        }
    );
}

/// A game slightly ahead of the clock gets a return on every tick, its queue full.
#[test]
fn a_game_ahead_of_the_clock_returns_on_every_tick() {
    let period = ClockPeriod::from_hz(60, 1).expect("a rate");
    let mut clock = TickClock::new(period, ClockCounts::default());
    let start = 1_000 * MS;
    let mut now = start;
    let mut releases = Vec::new();
    for k in 0..12 {
        let tick = clock.next(now, 3, 0);
        releases.push(tick.release_ns);
        assert_eq!(
            tick.tick_ns,
            period.tick(start, k.max(2) - 2),
            "shown from the tick it returns on"
        );
        assert_eq!(tick.presented_ns, now);
        // The game's frame takes 2 ms, well inside a period.
        now = tick.release_ns + 2 * MS;
    }
    // The first three fill the queue: tick 0 returns at once, ticks 1 and 2
    // return as soon as they are asked for, since the tick two before has passed.
    assert_eq!(releases[0], start);
    assert_eq!(releases[1], start + 2 * MS);
    assert_eq!(releases[2], start + 4 * MS);
    // From then on each returns on the tick two before its own.
    for (i, release) in releases.iter().enumerate().skip(3) {
        let k = u64::try_from(i).expect("small");
        assert_eq!(*release, period.tick(start, k - 2), "present {i}");
    }
}

/// A `Present` that comes a little after its return tick still finds its own tick free.
#[test]
fn a_present_a_little_late_keeps_its_tick() {
    let period = ClockPeriod::from_hz(120, 1).expect("a rate");
    let mut clock = TickClock::new(period, ClockCounts::default());
    let start = 0;
    clock.next(start, 3, 0);
    clock.next(start + MS, 3, 0);
    clock.next(start + 2 * MS, 3, 0);
    // Tick 3 returns on tick 1 (8.33 ms); the game asks at 9 ms, a little after it.
    let tick = clock.next(9 * MS, 3, 0);
    assert_eq!(tick.release_ns, 9 * MS, "its return tick passed: at once");
    assert_eq!(
        tick.tick_ns,
        period.tick(start, 1),
        "still shown from its tick"
    );
    assert_eq!(tick.presented_ns, 9 * MS, "the presenter sees it came late");
    let next = clock.next(10 * MS, 3, 0);
    assert_eq!(next.release_ns, period.tick(start, 2), "the schedule holds");
}

/// A frame later than the queue absorbs skips to the next tick still to come; the schedule stays.
#[test]
fn a_late_frame_takes_the_first_tick_not_before_now() {
    let period = ntsc();
    let mut clock = TickClock::new(period, ClockCounts::default());
    let start = 3 * MS;
    clock.next(start, 3, 0);
    // A stall of about ten periods.
    let late = period.tick(start, 10) + 1;
    let tick = clock.next(late, 3, 0);
    assert_eq!(tick.release_ns, late, "its return tick passed: at once");
    // It took tick 11, the first still to come at `late`; its return tick is 9.
    assert_eq!(tick.tick_ns, period.tick(start, 9));
    // The next takes tick 12 and returns on tick 10, already past, so at once;
    // the one after takes 13 and returns on tick 11, on the original schedule.
    let next = clock.next(late + MS, 3, 0);
    assert_eq!(next.release_ns, late + MS);
    let after = clock.next(late + 2 * MS, 3, 0);
    assert_eq!(after.release_ns, period.tick(start, 11));
    assert_eq!(after.tick_ns, period.tick(start, 11));
}

/// A present exactly on a tick takes that tick, not the next.
#[test]
fn a_present_on_a_tick_takes_it() {
    let period = ClockPeriod::from_hz(50, 1).expect("a rate");
    let mut clock = TickClock::new(period, ClockCounts::default());
    clock.next(0, 1, 0);
    let tick = clock.next(period.tick(0, 5), 1, 0);
    assert_eq!(tick.release_ns, period.tick(0, 5));
    let next = clock.next(period.tick(0, 5) + MS, 1, 0);
    assert_eq!(next.release_ns, period.tick(0, 6), "a queue of one waits");
}

/// A maximum frame latency of one returns each `Present` on its own tick.
#[test]
fn a_queue_of_one_returns_on_each_frames_own_tick() {
    let period = ClockPeriod::from_hz(100, 1).expect("a rate");
    let mut clock = TickClock::new(period, ClockCounts::default());
    clock.next(0, 1, 0);
    for k in 1..20 {
        let asked = period.tick(0, k - 1) + MS;
        assert_eq!(clock.next(asked, 1, 0).release_ns, period.tick(0, k));
    }
}

#[test]
fn the_clock_paces_only_a_fullscreen_device_on_vertical_blanks() {
    let game = PresentClockSetting::Game;
    assert_eq!(
        device_clock(game, &fullscreen(0, D3DPRESENT_INTERVAL_DEFAULT)),
        ClockPeriod::from_hz(u64::from(DEFAULT_MODE_HZ), 1),
        "0 Hz is 60"
    );
    assert_eq!(
        device_clock(game, &fullscreen(120, D3DPRESENT_INTERVAL_ONE)),
        ClockPeriod::from_hz(120, 1)
    );
    assert_eq!(
        device_clock(game, &fullscreen(120, D3DPRESENT_INTERVAL_TWO)),
        ClockPeriod::from_hz(60, 1),
        "a divided interval returns on every second tick"
    );
    assert_eq!(
        device_clock(game, &fullscreen(120, D3DPRESENT_INTERVAL_IMMEDIATE)),
        None,
        "IMMEDIATE waits for no refresh"
    );
    let mut windowed = fullscreen(120, D3DPRESENT_INTERVAL_ONE);
    windowed.windowed = 1;
    assert_eq!(device_clock(game, &windowed), None, "windowed");
    assert_eq!(
        device_clock(
            PresentClockSetting::Display,
            &fullscreen(120, D3DPRESENT_INTERVAL_ONE)
        ),
        None
    );
    assert_eq!(
        device_clock(
            PresentClockSetting::Period(ntsc()),
            &fullscreen(120, D3DPRESENT_INTERVAL_ONE)
        ),
        Some(ntsc()),
        "a named rate over the mode's"
    );
}

#[test]
fn a_reset_that_changes_the_mode_restarts_the_clock() {
    let before = fullscreen(60, D3DPRESENT_INTERVAL_ONE);
    assert!(!restarts(&before, &before));
    let mut changed = before;
    changed.full_screen_refresh_rate_in_hz = 120;
    assert!(restarts(&before, &changed), "rate");
    changed = before;
    changed.back_buffer_width = 800;
    assert!(restarts(&before, &changed), "size");
    changed = before;
    changed.windowed = 1;
    assert!(restarts(&before, &changed), "windowed");
    changed = before;
    changed.presentation_interval = D3DPRESENT_INTERVAL_TWO;
    assert!(restarts(&before, &changed), "interval");
    changed = before;
    changed.back_buffer_count = 2;
    assert!(!restarts(&before, &changed), "the swap chain alone");
}

/// The refresh count is the tick number, from a raster look before any `Present` too.
#[test]
fn the_raster_counts_ticks_from_its_first_look() {
    let period = ClockPeriod::from_hz(50, 1).expect("a rate");
    let mut clock = TickClock::new(period, ClockCounts::default());
    assert_eq!(clock.last_refresh(MS), None, "not started");
    assert_eq!(clock.raster(MS, 480), None, "not started");
    clock.start_at(100 * MS);
    clock.start_at(200 * MS);
    assert_eq!(clock.last_refresh(100 * MS), Some((0, 100 * MS)));
    assert_eq!(clock.last_refresh(119 * MS), Some((0, 100 * MS)));
    assert_eq!(
        clock.last_refresh(120 * MS),
        Some((1, 120 * MS)),
        "a tick counts at its time"
    );
    assert_eq!(clock.next_tick_after(120 * MS), Some(140 * MS));
    assert_eq!(clock.next_tick_after(139 * MS), Some(140 * MS));
    // The first `Present` after the look takes the next tick to come.
    let tick = clock.next(125 * MS, 1, 1);
    assert_eq!(tick.release_ns, 140 * MS);
}

/// The vertical blank starts on the tick; the visible lines fill the rest of the period.
#[test]
fn the_raster_scans_the_period_after_a_vertical_blank() {
    let period = ClockPeriod::from_hz(50, 1).expect("a rate");
    let mut clock = TickClock::new(period, ClockCounts::default());
    clock.start_at(0);
    // 480 visible lines and 20 of blank: 500 lines of 40 µs.
    let line_ns = 40_000;
    let blank = RasterStatus {
        in_vblank: true,
        scan_line: 0,
    };
    assert_eq!(clock.raster(0, 480), Some(blank));
    assert_eq!(clock.raster(20 * line_ns - 1, 480), Some(blank));
    assert_eq!(
        clock.raster(20 * line_ns, 480),
        Some(RasterStatus {
            in_vblank: false,
            scan_line: 0,
        })
    );
    assert_eq!(
        clock.raster(260 * line_ns + 1, 480),
        Some(RasterStatus {
            in_vblank: false,
            scan_line: 240,
        })
    );
    assert_eq!(
        clock.raster(20 * MS - 1, 480),
        Some(RasterStatus {
            in_vblank: false,
            scan_line: 479,
        })
    );
    assert_eq!(
        clock.raster(20 * MS, 480),
        Some(blank),
        "the next tick blanks again"
    );
}

/// A present is shown on the tick its `Present` returns on, once that tick has come.
#[test]
fn a_present_is_shown_on_its_return_tick() {
    let period = ClockPeriod::from_hz(100, 1).expect("a rate");
    let mut clock = TickClock::new(period, ClockCounts::default());
    assert_eq!(clock.shown(0), ShownPresent::default());
    clock.next(0, 3, 1);
    assert_eq!(
        clock.shown(0),
        ShownPresent {
            present: 1,
            refresh: 0,
        },
        "the first is shown at once"
    );
    // Presents 2 and 3 fill the queue and return at once on tick 0, already
    // past, so they are shown on tick 1, the next after they came. Present 4
    // returns on tick 1 and present 5 on tick 2.
    clock.next(MS, 3, 2);
    clock.next(2 * MS, 3, 3);
    assert_eq!(clock.next(3 * MS, 3, 4).release_ns, 10 * MS);
    assert_eq!(
        clock.shown(10 * MS - 1),
        ShownPresent {
            present: 1,
            refresh: 0,
        }
    );
    assert_eq!(
        clock.shown(10 * MS),
        ShownPresent {
            present: 4,
            refresh: 1,
        },
        "three presents due on one tick: the newest is the one shown"
    );
    assert_eq!(clock.next(11 * MS, 3, 5).release_ns, 20 * MS);
    assert_eq!(
        clock.shown(20 * MS),
        ShownPresent {
            present: 5,
            refresh: 2,
        }
    );
}

/// A new clock numbers its refreshes on from the last and keeps the last present shown.
#[test]
fn refreshes_count_on_through_a_new_clock() {
    let period = ClockPeriod::from_hz(60, 1).expect("a rate");
    let mut clock = TickClock::new(period, ClockCounts::default());
    clock.next(0, 1, 1);
    let at = period.tick(0, 10) + MS;
    let counts = clock.counts(at);
    assert_eq!(
        counts,
        ClockCounts {
            next_refresh: 11,
            shown: ShownPresent {
                present: 1,
                refresh: 0,
            },
        }
    );
    let mut next = TickClock::new(ClockPeriod::from_hz(50, 1).expect("a rate"), counts);
    assert_eq!(next.shown(at), counts.shown, "nothing new shown yet");
    next.next(at, 1, 2);
    assert_eq!(next.last_refresh(at), Some((11, at)));
    assert_eq!(
        next.shown(at),
        ShownPresent {
            present: 2,
            refresh: 11,
        }
    );
}
