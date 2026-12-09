//! Decoding the control records the encoder replays.

use mtld3d_core::{encoder_packet::metadata::LayerPacingRecord, present::LayerPacing};
use mtld3d_shared::encoder_wire::WireError;

use super::present_pacing_of;

/// The record the PE side encodes for `pacing` on layer 7.
fn record(pacing: LayerPacing) -> LayerPacingRecord {
    LayerPacingRecord::new(7, pacing)
}

#[test]
fn a_pacing_record_hands_the_layer_its_mode_rate() {
    let (pacing, clock) = present_pacing_of(&record(LayerPacing {
        display_sync: true,
        max_fps: 30,
        mode_hz: 60,
        clock_micro_hz: 0,
    }))
    .expect("a well-formed record decodes");
    assert_eq!(
        (
            pacing.vsync_requested,
            pacing.max_fps,
            pacing.mode_hz,
            clock
        ),
        (true, 30, 60, 0)
    );
}

#[test]
fn a_saturated_mode_rate_widens_to_its_16_bit_ceiling() {
    let (pacing, _) = present_pacing_of(&record(LayerPacing {
        display_sync: true,
        max_fps: 0,
        mode_hz: 100_000,
        clock_micro_hz: 0,
    }))
    .expect("a well-formed record decodes");
    assert_eq!(pacing.mode_hz, u32::from(u16::MAX));
}

#[test]
fn a_vsync_flag_past_one_is_refused() {
    let mut bad = record(LayerPacing {
        display_sync: false,
        max_fps: 0,
        mode_hz: 0,
        clock_micro_hz: 0,
    });
    bad.display_sync = 2;
    assert!(matches!(
        present_pacing_of(&bad),
        Err(WireError::InvalidValue)
    ));
}

/// The clock's rate crosses as it was encoded, beside a vsync request.
#[test]
fn a_pacing_record_hands_the_layer_its_clock() {
    let (pacing, clock) = present_pacing_of(&record(LayerPacing {
        display_sync: true,
        max_fps: 0,
        mode_hz: 0,
        clock_micro_hz: 59_940_000,
    }))
    .expect("a well-formed record decodes");
    assert!(pacing.vsync_requested);
    assert_eq!(clock, 59_940_000);
}

/// A clock without vsync names no interval the PE side clocks, and is refused.
#[test]
fn a_clock_without_vsync_is_refused() {
    let bad = record(LayerPacing {
        display_sync: false,
        max_fps: 0,
        mode_hz: 0,
        clock_micro_hz: 50_000_000,
    });
    assert!(matches!(
        present_pacing_of(&bad),
        Err(WireError::InvalidValue)
    ));
}
