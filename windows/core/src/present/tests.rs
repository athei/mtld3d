//! Unit tests for the present-interval to layer-pacing mapping.
//!
//! Every interval D3D9 names but `IMMEDIATE` asks for vsync, and a bit pattern that names
//! none takes the `Fallthrough` arm, which still takes `ONE`'s pacing but asks the caller
//! to warn. The polarity assertions guard `enabled()`, where flipping a single arm would
//! silently drop vsync for a whole class of intervals. The ceiling tests pin how a divided
//! interval, the mode's refresh rate and `present.maxFps` fold into one number. The mode-rate
//! tests pin which fullscreen request names a rate and that only a vsync interval hands it on.
//! The clock tests pin how `present.clock` folds with the interval and that a clocked layer
//! carries neither the ceiling nor the mode rate.

use mtld3d_types::{
    D3DPRESENT_INTERVAL_DEFAULT, D3DPRESENT_INTERVAL_FOUR, D3DPRESENT_INTERVAL_IMMEDIATE,
    D3DPRESENT_INTERVAL_ONE, D3DPRESENT_INTERVAL_THREE, D3DPRESENT_INTERVAL_TWO,
};

use super::{
    DisplaySync, LayerPacing, clock_rate_for, display_sync_for, effective_max_fps,
    interval_divisor, intervals_pace_alike, layer_pacing_for, queued_pacing, requested_mode_rate,
};

/// `present.clock = 59.94`, in micro-hertz.
const NTSC_MICRO_HZ: u32 = 59_940_000;

/// `DEFAULT` and `ONE` wait for every tick, `TWO` to `FOUR` for every 2nd to 4th, rounded.
#[test]
fn the_clock_rate_follows_the_interval() {
    assert_eq!(
        clock_rate_for(D3DPRESENT_INTERVAL_DEFAULT, NTSC_MICRO_HZ),
        NTSC_MICRO_HZ
    );
    assert_eq!(
        clock_rate_for(D3DPRESENT_INTERVAL_ONE, NTSC_MICRO_HZ),
        NTSC_MICRO_HZ
    );
    assert_eq!(
        clock_rate_for(0x1234, NTSC_MICRO_HZ),
        NTSC_MICRO_HZ,
        "an unknown pattern paces as ONE"
    );
    assert_eq!(
        clock_rate_for(D3DPRESENT_INTERVAL_TWO, NTSC_MICRO_HZ),
        29_970_000
    );
    assert_eq!(
        clock_rate_for(D3DPRESENT_INTERVAL_THREE, NTSC_MICRO_HZ),
        19_980_000
    );
    assert_eq!(
        clock_rate_for(D3DPRESENT_INTERVAL_THREE, 50_000_000),
        16_666_667,
        "rounded to the nearest micro-hertz"
    );
    assert_eq!(
        clock_rate_for(D3DPRESENT_INTERVAL_FOUR, NTSC_MICRO_HZ),
        14_985_000
    );
}

#[test]
fn immediate_and_a_key_turned_off_are_not_clocked() {
    assert_eq!(
        clock_rate_for(D3DPRESENT_INTERVAL_IMMEDIATE, NTSC_MICRO_HZ),
        0
    );
    assert_eq!(clock_rate_for(D3DPRESENT_INTERVAL_ONE, 0), 0);
    assert_eq!(clock_rate_for(D3DPRESENT_INTERVAL_TWO, 0), 0);
}

/// A clocked layer carries the clock alone: the clock replaces the ceiling and the mode rate.
#[test]
fn a_clocked_layer_carries_no_ceiling_and_no_mode_rate() {
    assert_eq!(
        layer_pacing_for(D3DPRESENT_INTERVAL_TWO, 60, 30, 60, NTSC_MICRO_HZ),
        LayerPacing {
            display_sync: true,
            max_fps: 0,
            mode_hz: 0,
            clock_micro_hz: 29_970_000,
        }
    );
    assert_eq!(
        layer_pacing_for(D3DPRESENT_INTERVAL_IMMEDIATE, 60, 30, 60, NTSC_MICRO_HZ),
        pacing(false, 30),
        "IMMEDIATE keeps the ceiling and goes unclocked"
    );
}

/// A `Reset` that moves a layer onto or off the clock queues the change.
#[test]
fn a_clock_change_queues_a_pacing_change() {
    let clocked = layer_pacing_for(D3DPRESENT_INTERVAL_ONE, 60, 0, 0, NTSC_MICRO_HZ);
    let unclocked = layer_pacing_for(D3DPRESENT_INTERVAL_ONE, 60, 0, 0, 0);
    assert_eq!(queued_pacing(unclocked, clocked), Some(clocked));
    assert_eq!(queued_pacing(clocked, unclocked), Some(unclocked));
    assert_eq!(queued_pacing(clocked, clocked), None);
}

const fn pacing(display_sync: bool, max_fps: u32) -> LayerPacing {
    paced_mode(display_sync, max_fps, 0)
}

const fn paced_mode(display_sync: bool, max_fps: u32, mode_hz: u32) -> LayerPacing {
    LayerPacing {
        display_sync,
        max_fps,
        mode_hz,
        clock_micro_hz: 0,
    }
}

#[test]
fn intervals_pace_alike_when_the_layer_could_not_tell_them_apart() {
    assert!(intervals_pace_alike(
        D3DPRESENT_INTERVAL_DEFAULT,
        D3DPRESENT_INTERVAL_ONE
    ));
    assert!(intervals_pace_alike(D3DPRESENT_INTERVAL_ONE, 0x1234));
    assert!(intervals_pace_alike(
        D3DPRESENT_INTERVAL_TWO,
        D3DPRESENT_INTERVAL_TWO
    ));
    assert!(!intervals_pace_alike(
        D3DPRESENT_INTERVAL_DEFAULT,
        D3DPRESENT_INTERVAL_IMMEDIATE
    ));
    assert!(!intervals_pace_alike(
        D3DPRESENT_INTERVAL_ONE,
        D3DPRESENT_INTERVAL_TWO
    ));
    assert!(!intervals_pace_alike(
        D3DPRESENT_INTERVAL_THREE,
        D3DPRESENT_INTERVAL_FOUR
    ));
}

#[test]
fn default_and_one_enable_vsync() {
    assert_eq!(
        display_sync_for(D3DPRESENT_INTERVAL_DEFAULT),
        DisplaySync::On
    );
    assert_eq!(display_sync_for(D3DPRESENT_INTERVAL_ONE), DisplaySync::On);
}

#[test]
fn immediate_disables_vsync() {
    assert_eq!(
        display_sync_for(D3DPRESENT_INTERVAL_IMMEDIATE),
        DisplaySync::Off
    );
}

#[test]
fn divided_intervals_enable_vsync_without_a_warning() {
    assert_eq!(display_sync_for(D3DPRESENT_INTERVAL_TWO), DisplaySync::On);
    assert_eq!(display_sync_for(D3DPRESENT_INTERVAL_THREE), DisplaySync::On);
    assert_eq!(display_sync_for(D3DPRESENT_INTERVAL_FOUR), DisplaySync::On);
}

#[test]
fn unknown_bits_fall_through() {
    assert_eq!(display_sync_for(0x1234_5678), DisplaySync::Fallthrough);
    assert!(display_sync_for(0x1234_5678).enabled());
    // Two interval bits at once name no interval.
    assert_eq!(
        display_sync_for(D3DPRESENT_INTERVAL_ONE | D3DPRESENT_INTERVAL_TWO),
        DisplaySync::Fallthrough
    );
}

#[test]
fn enabled_polarity() {
    assert!(DisplaySync::On.enabled());
    assert!(!DisplaySync::Off.enabled());
    assert!(DisplaySync::Fallthrough.enabled());
}

#[test]
fn the_divisor_is_the_interval_count_not_its_bit_value() {
    assert_eq!(interval_divisor(D3DPRESENT_INTERVAL_DEFAULT), 1);
    assert_eq!(interval_divisor(D3DPRESENT_INTERVAL_ONE), 1);
    assert_eq!(interval_divisor(D3DPRESENT_INTERVAL_TWO), 2);
    assert_eq!(interval_divisor(D3DPRESENT_INTERVAL_THREE), 3);
    assert_eq!(interval_divisor(D3DPRESENT_INTERVAL_FOUR), 4);
    assert_eq!(interval_divisor(D3DPRESENT_INTERVAL_IMMEDIATE), 1);
    assert_eq!(interval_divisor(0x1234_5678), 1);
}

#[test]
fn a_divided_interval_is_a_ceiling_of_the_refresh_rate_over_n() {
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_TWO, 60, 0), 30);
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_THREE, 60, 0), 20);
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_FOUR, 60, 0), 15);
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_TWO, 120, 0), 60);
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_THREE, 120, 0), 40);
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_FOUR, 120, 0), 30);
}

#[test]
fn a_fractional_quotient_rounds_up() {
    // 75 / 2 = 37.5: a 38 Hz ceiling is a minimum duration just under two
    // refresh periods, so the present lands on the second one.
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_TWO, 75, 0), 38);
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_FOUR, 75, 0), 19);
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_THREE, 144, 0), 48);
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_FOUR, 1, 0), 1);
}

#[test]
fn the_lower_of_the_interval_and_the_configured_ceiling_wins() {
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_TWO, 60, 24), 24);
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_TWO, 60, 30), 30);
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_TWO, 60, 144), 30);
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_FOUR, 120, 60), 30);
}

#[test]
fn an_undivided_interval_leaves_the_configured_ceiling_alone() {
    for interval in [
        D3DPRESENT_INTERVAL_DEFAULT,
        D3DPRESENT_INTERVAL_ONE,
        D3DPRESENT_INTERVAL_IMMEDIATE,
        0x1234_5678,
    ] {
        assert_eq!(effective_max_fps(interval, 60, 0), 0);
        assert_eq!(effective_max_fps(interval, 60, 45), 45);
        assert_eq!(effective_max_fps(interval, 0, 45), 45);
    }
}

#[test]
fn a_fullscreen_request_names_its_refresh_rate() {
    let mut pp = present_params(mtld3d_types::D3DSWAPEFFECT_DISCARD, 1);
    pp.windowed = 0;
    for hz in [60, 59] {
        pp.full_screen_refresh_rate_in_hz = hz;
        assert_eq!(requested_mode_rate(&pp), hz, "rate {hz}");
    }
}

#[test]
fn a_default_rate_names_no_rate() {
    let mut pp = present_params(mtld3d_types::D3DSWAPEFFECT_DISCARD, 1);
    pp.windowed = 0;
    for hz in [0, 1] {
        pp.full_screen_refresh_rate_in_hz = hz;
        assert_eq!(requested_mode_rate(&pp), 0, "rate {hz}");
    }
}

#[test]
fn a_windowed_device_names_no_rate() {
    let mut pp = present_params(mtld3d_types::D3DSWAPEFFECT_DISCARD, 1);
    pp.full_screen_refresh_rate_in_hz = 60;
    assert_eq!(requested_mode_rate(&pp), 0);
}

#[test]
fn an_unknown_refresh_rate_divides_nothing() {
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_TWO, 0, 0), 0);
    assert_eq!(effective_max_fps(D3DPRESENT_INTERVAL_TWO, 0, 50), 50);
}

#[test]
fn layer_pacing_pairs_the_vsync_request_with_the_ceiling() {
    assert_eq!(
        layer_pacing_for(D3DPRESENT_INTERVAL_DEFAULT, 60, 0, 0, 0),
        pacing(true, 0)
    );
    assert_eq!(
        layer_pacing_for(D3DPRESENT_INTERVAL_ONE, 60, 90, 0, 0),
        pacing(true, 90)
    );
    assert_eq!(
        layer_pacing_for(D3DPRESENT_INTERVAL_TWO, 60, 0, 0, 0),
        pacing(true, 30)
    );
    assert_eq!(
        layer_pacing_for(D3DPRESENT_INTERVAL_THREE, 60, 0, 0, 0),
        pacing(true, 20)
    );
    assert_eq!(
        layer_pacing_for(D3DPRESENT_INTERVAL_FOUR, 60, 10, 0, 0),
        pacing(true, 10)
    );
    assert_eq!(
        layer_pacing_for(D3DPRESENT_INTERVAL_IMMEDIATE, 60, 0, 0, 0),
        pacing(false, 0)
    );
    assert_eq!(
        layer_pacing_for(D3DPRESENT_INTERVAL_IMMEDIATE, 60, 72, 0, 0),
        pacing(false, 72)
    );
}

#[test]
fn a_vsync_interval_carries_the_mode_rate_beside_its_ceiling() {
    for interval in [
        D3DPRESENT_INTERVAL_DEFAULT,
        D3DPRESENT_INTERVAL_ONE,
        0x1234_5678,
    ] {
        assert_eq!(
            layer_pacing_for(interval, 120, 0, 60, 0),
            paced_mode(true, 0, 60)
        );
        assert_eq!(
            layer_pacing_for(interval, 120, 90, 60, 0),
            paced_mode(true, 90, 60)
        );
    }
    assert_eq!(
        layer_pacing_for(D3DPRESENT_INTERVAL_TWO, 120, 0, 60, 0),
        paced_mode(true, 60, 60)
    );
}

#[test]
fn immediate_drops_the_mode_rate() {
    assert_eq!(
        layer_pacing_for(D3DPRESENT_INTERVAL_IMMEDIATE, 120, 0, 60, 0),
        pacing(false, 0)
    );
    assert_eq!(
        layer_pacing_for(D3DPRESENT_INTERVAL_IMMEDIATE, 120, 72, 60, 0),
        pacing(false, 72)
    );
}

#[test]
fn a_reset_at_the_pacing_the_layer_holds_queues_nothing() {
    assert_eq!(queued_pacing(pacing(true, 0), pacing(true, 0)), None);
    assert_eq!(queued_pacing(pacing(false, 0), pacing(false, 0)), None);
    assert_eq!(queued_pacing(pacing(true, 30), pacing(true, 30)), None);
}

#[test]
fn a_reset_that_moves_the_pacing_queues_the_new_value() {
    assert_eq!(
        queued_pacing(pacing(true, 0), pacing(false, 0)),
        Some(pacing(false, 0))
    );
    assert_eq!(
        queued_pacing(pacing(false, 0), pacing(true, 0)),
        Some(pacing(true, 0))
    );
}

#[test]
fn a_reset_that_moves_only_the_ceiling_queues_the_new_value() {
    // ONE to TWO keeps the vsync request and moves the ceiling.
    assert_eq!(
        queued_pacing(pacing(true, 0), pacing(true, 30)),
        Some(pacing(true, 30))
    );
    assert_eq!(
        queued_pacing(pacing(true, 30), pacing(true, 0)),
        Some(pacing(true, 0))
    );
}

#[test]
fn a_reset_that_moves_only_the_mode_rate_queues_the_new_value() {
    assert_eq!(
        queued_pacing(paced_mode(true, 0, 0), paced_mode(true, 0, 60)),
        Some(paced_mode(true, 0, 60))
    );
    assert_eq!(
        queued_pacing(paced_mode(true, 0, 60), paced_mode(true, 0, 30)),
        Some(paced_mode(true, 0, 30))
    );
    assert_eq!(
        queued_pacing(paced_mode(true, 0, 60), paced_mode(true, 0, 60)),
        None
    );
}

#[test]
fn the_answer_is_the_whole_queue_not_a_delta() {
    // Asked twice against a layer that has not moved, the second answer
    // empties the queue the first filled rather than leaving it to be
    // written back as the value the layer never left.
    let held = pacing(true, 0);
    assert_eq!(
        queued_pacing(held, pacing(false, 0)),
        Some(pacing(false, 0))
    );
    assert_eq!(queued_pacing(held, pacing(true, 0)), None);
}

#[test]
fn capture_marks_bracket_the_run() {
    use super::capture_marks;
    assert_eq!(capture_marks(1, 3), (true, false));
    assert_eq!(capture_marks(2, 3), (false, false));
    assert_eq!(capture_marks(3, 3), (false, true));
}

#[test]
fn capture_marks_one_frame_run_starts_and_stops() {
    use super::capture_marks;
    assert_eq!(capture_marks(1, 1), (true, true));
}

#[test]
fn capture_marks_outside_the_run_carry_nothing() {
    use super::capture_marks;
    assert_eq!(capture_marks(0, 3), (false, false));
    assert_eq!(capture_marks(4, 3), (false, false));
}

#[test]
fn a_submitted_frame_hands_on_the_stop_and_keeps_the_start() {
    use super::carried_capture_marks;
    assert_eq!(carried_capture_marks((true, false), true), (false, false));
    assert_eq!(carried_capture_marks((false, true), true), (false, true));
    assert_eq!(carried_capture_marks((true, true), true), (false, true));
}

#[test]
fn a_dropped_frame_hands_on_every_mark_it_holds() {
    use super::carried_capture_marks;
    assert_eq!(carried_capture_marks((false, true), false), (false, true));
    assert_eq!(carried_capture_marks((true, true), false), (true, true));
    assert_eq!(carried_capture_marks((true, false), false), (true, false));
}

#[test]
fn an_unmarked_frame_hands_on_nothing() {
    use super::carried_capture_marks;
    assert_eq!(carried_capture_marks((false, false), true), (false, false));
    assert_eq!(carried_capture_marks((false, false), false), (false, false));
}

fn present_params(swap_effect: u32, back_buffer_count: u32) -> mtld3d_types::D3DPRESENT_PARAMETERS {
    mtld3d_types::D3DPRESENT_PARAMETERS {
        back_buffer_width: 640,
        back_buffer_height: 480,
        back_buffer_format: 0,
        back_buffer_count,
        multi_sample_type: 0,
        multi_sample_quality: 0,
        swap_effect,
        device_window: 0,
        windowed: 1,
        enable_auto_depth_stencil: 0,
        auto_depth_stencil_format: 0,
        flags: 0,
        full_screen_refresh_rate_in_hz: 0,
        presentation_interval: 0,
    }
}

#[test]
fn a_plain_device_takes_three_swap_effects_and_three_back_buffers() {
    use mtld3d_types::{
        D3DSWAPEFFECT_COPY, D3DSWAPEFFECT_DISCARD, D3DSWAPEFFECT_FLIP, D3DSWAPEFFECT_FLIPEX,
        D3DSWAPEFFECT_OVERLAY,
    };

    use super::present_params_are_valid;
    assert!(!present_params_are_valid(&present_params(0, 1), false));
    for effect in [
        D3DSWAPEFFECT_DISCARD,
        D3DSWAPEFFECT_FLIP,
        D3DSWAPEFFECT_COPY,
    ] {
        assert!(present_params_are_valid(&present_params(effect, 1), false));
    }
    for effect in [D3DSWAPEFFECT_OVERLAY, D3DSWAPEFFECT_FLIPEX] {
        assert!(!present_params_are_valid(&present_params(effect, 1), false));
    }
    assert!(present_params_are_valid(
        &present_params(D3DSWAPEFFECT_DISCARD, 3),
        false
    ));
    assert!(!present_params_are_valid(
        &present_params(D3DSWAPEFFECT_DISCARD, 4),
        false
    ));
    assert!(present_params_are_valid(
        &present_params(D3DSWAPEFFECT_COPY, 0),
        false
    ));
    assert!(!present_params_are_valid(
        &present_params(D3DSWAPEFFECT_COPY, 2),
        false
    ));
}

#[test]
fn an_extended_device_adds_overlay_flipex_and_thirty_back_buffers() {
    use mtld3d_types::{
        D3DSWAPEFFECT_COPY, D3DSWAPEFFECT_DISCARD, D3DSWAPEFFECT_FLIP, D3DSWAPEFFECT_FLIPEX,
        D3DSWAPEFFECT_OVERLAY,
    };

    use super::present_params_are_valid;
    assert!(!present_params_are_valid(&present_params(0, 1), true));
    for effect in [
        D3DSWAPEFFECT_DISCARD,
        D3DSWAPEFFECT_FLIP,
        D3DSWAPEFFECT_COPY,
        D3DSWAPEFFECT_OVERLAY,
        D3DSWAPEFFECT_FLIPEX,
    ] {
        assert!(present_params_are_valid(&present_params(effect, 1), true));
    }
    assert!(!present_params_are_valid(
        &present_params(D3DSWAPEFFECT_FLIPEX + 1, 1),
        true
    ));
    assert!(present_params_are_valid(
        &present_params(D3DSWAPEFFECT_FLIP, 30),
        true
    ));
    assert!(!present_params_are_valid(
        &present_params(D3DSWAPEFFECT_FLIP, 31),
        true
    ));
    assert!(!present_params_are_valid(
        &present_params(D3DSWAPEFFECT_COPY, 2),
        true
    ));
}

#[test]
fn an_interval_that_names_no_interval_is_refused() {
    use super::present_params_are_valid;
    let mut pp = present_params(mtld3d_types::D3DSWAPEFFECT_DISCARD, 1);
    pp.presentation_interval = 5;
    assert!(!present_params_are_valid(&pp, false));
    assert!(!present_params_are_valid(&pp, true));
}

#[test]
fn a_lockable_back_buffer_is_refused_only_when_multisampled() {
    use mtld3d_types::{
        D3DMULTISAMPLE_2_SAMPLES, D3DMULTISAMPLE_4_SAMPLES, D3DMULTISAMPLE_NONE,
        D3DMULTISAMPLE_NONMASKABLE, D3DPRESENTFLAG_DISCARD_DEPTHSTENCIL,
        D3DPRESENTFLAG_LOCKABLE_BACKBUFFER, D3DSWAPEFFECT_DISCARD,
    };

    use super::{present_flags_are_valid, present_params_are_valid};
    let mut pp = present_params(D3DSWAPEFFECT_DISCARD, 1);
    for samples in [
        D3DMULTISAMPLE_NONE,
        D3DMULTISAMPLE_NONMASKABLE,
        D3DMULTISAMPLE_2_SAMPLES,
        D3DMULTISAMPLE_4_SAMPLES,
    ] {
        pp.multi_sample_type = samples;
        pp.flags = 0;
        assert!(present_flags_are_valid(&pp), "type {samples}, not lockable");
    }
    pp.flags = D3DPRESENTFLAG_LOCKABLE_BACKBUFFER;
    pp.multi_sample_type = D3DMULTISAMPLE_NONE;
    assert!(present_flags_are_valid(&pp), "lockable, single-sampled");
    for samples in [
        D3DMULTISAMPLE_NONMASKABLE,
        D3DMULTISAMPLE_2_SAMPLES,
        D3DMULTISAMPLE_4_SAMPLES,
    ] {
        pp.multi_sample_type = samples;
        assert!(!present_flags_are_valid(&pp), "lockable, type {samples}");
        // The swap-effect, count and interval rules do not read the flags.
        assert!(present_params_are_valid(&pp, false));
        assert!(present_params_are_valid(&pp, true));
    }
    // Other flag bits beside the lockable one change nothing.
    pp.flags = D3DPRESENTFLAG_LOCKABLE_BACKBUFFER | D3DPRESENTFLAG_DISCARD_DEPTHSTENCIL;
    assert!(!present_flags_are_valid(&pp));
    pp.flags = D3DPRESENTFLAG_DISCARD_DEPTHSTENCIL;
    assert!(present_flags_are_valid(&pp));
}

#[test]
fn only_the_discard_flag_discards_the_implicit_depth_stencil() {
    use mtld3d_types::{
        D3DPRESENTFLAG_DISCARD_DEPTHSTENCIL, D3DPRESENTFLAG_LOCKABLE_BACKBUFFER,
        D3DSWAPEFFECT_DISCARD,
    };

    use super::discards_depth_stencil;
    let mut pp = present_params(D3DSWAPEFFECT_DISCARD, 1);
    pp.flags = 0;
    assert!(!discards_depth_stencil(&pp));
    pp.flags = D3DPRESENTFLAG_LOCKABLE_BACKBUFFER;
    assert!(!discards_depth_stencil(&pp));
    pp.flags = D3DPRESENTFLAG_LOCKABLE_BACKBUFFER | D3DPRESENTFLAG_DISCARD_DEPTHSTENCIL;
    assert!(discards_depth_stencil(&pp));
}

#[test]
fn copy_and_a_windowed_single_buffer_discard_chain_keep_one_buffer() {
    use mtld3d_types::{D3DSWAPEFFECT_COPY, D3DSWAPEFFECT_DISCARD};

    use super::swap_chain_rotates;
    for windowed in [0, 1] {
        for count in [0, 1] {
            let mut pp = present_params(D3DSWAPEFFECT_COPY, count);
            pp.windowed = windowed;
            assert!(
                !swap_chain_rotates(&pp),
                "COPY, windowed {windowed}, {count} back buffers"
            );
        }
    }
    for count in [0, 1] {
        assert!(
            !swap_chain_rotates(&present_params(D3DSWAPEFFECT_DISCARD, count)),
            "windowed DISCARD, {count} back buffers"
        );
    }
}

#[test]
fn every_other_chain_rotates_through_a_front_buffer() {
    use mtld3d_types::{
        D3DSWAPEFFECT_DISCARD, D3DSWAPEFFECT_FLIP, D3DSWAPEFFECT_FLIPEX, D3DSWAPEFFECT_OVERLAY,
    };

    use super::swap_chain_rotates;
    for effect in [
        D3DSWAPEFFECT_FLIP,
        D3DSWAPEFFECT_OVERLAY,
        D3DSWAPEFFECT_FLIPEX,
    ] {
        for windowed in [0, 1] {
            for count in [0, 1, 3] {
                let mut pp = present_params(effect, count);
                pp.windowed = windowed;
                assert!(
                    swap_chain_rotates(&pp),
                    "swap effect {effect}, windowed {windowed}, {count} back buffers"
                );
            }
        }
    }
    let mut fullscreen = present_params(D3DSWAPEFFECT_DISCARD, 1);
    fullscreen.windowed = 0;
    assert!(swap_chain_rotates(&fullscreen), "fullscreen DISCARD");
    for count in [2, 3] {
        assert!(
            swap_chain_rotates(&present_params(D3DSWAPEFFECT_DISCARD, count)),
            "windowed DISCARD, {count} back buffers"
        );
    }
}

#[test]
fn a_chain_that_flips_keeps_each_back_buffer_and_a_front_buffer() {
    use mtld3d_types::{
        D3DSWAPEFFECT_COPY, D3DSWAPEFFECT_DISCARD, D3DSWAPEFFECT_FLIP, D3DSWAPEFFECT_FLIPEX,
    };

    use super::swap_chain_buffers;
    for (effect, count, buffers) in [
        (D3DSWAPEFFECT_COPY, 0, 1),
        (D3DSWAPEFFECT_COPY, 1, 1),
        (D3DSWAPEFFECT_DISCARD, 0, 1),
        (D3DSWAPEFFECT_DISCARD, 1, 1),
        (D3DSWAPEFFECT_DISCARD, 2, 3),
        (D3DSWAPEFFECT_DISCARD, 3, 4),
        (D3DSWAPEFFECT_FLIP, 0, 2),
        (D3DSWAPEFFECT_FLIP, 1, 2),
        (D3DSWAPEFFECT_FLIPEX, 30, 31),
    ] {
        assert_eq!(
            swap_chain_buffers(&present_params(effect, count)),
            buffers,
            "swap effect {effect}, {count} back buffers"
        );
    }
    let mut fullscreen = present_params(D3DSWAPEFFECT_DISCARD, 1);
    fullscreen.windowed = 0;
    assert_eq!(swap_chain_buffers(&fullscreen), 2, "fullscreen DISCARD");
}
