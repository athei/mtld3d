use super::{EDGE_NS, MARGIN_NS, Move, PROBE_AFTER, STREAK, Thinned};

/// 120 Hz.
const PERIOD_NS: u64 = 8_333_333;
/// 60 Hz.
const REFRESH_NS: u64 = 16_666_667;
/// How soon after its time the display shows a frame.
const SOONEST_NS: u64 = 20_000_000;

/// Choose, commit and report frame `seq`, shown `after_ns` after its time; what the report answers.
fn show(thinned: &mut Thinned, seq: u64, after_ns: u64) -> Option<Move> {
    let tick_ns = 1_000_000_000 + seq * 2 * PERIOD_NS;
    let target_ns = tick_ns + 4_000_000;
    thinned.chose(seq, tick_ns, target_ns, PERIOD_NS, REFRESH_NS);
    assert!(thinned.commit(seq));
    thinned.report(seq, target_ns + after_ns, tick_ns)
}

/// A tracker that tries no later tick.
fn tried_out() -> Thinned {
    Thinned {
        tried_out: true,
        ..Thinned::new()
    }
}

/// Frames within a clock period of the soonest, never drifting near it, move nothing.
#[test]
fn frames_within_a_period_of_the_soonest_move_nothing() {
    let mut thinned = tried_out();
    assert_eq!(show(&mut thinned, 0, SOONEST_NS), None);
    for seq in 1..200 {
        let after = SOONEST_NS + EDGE_NS + (seq * 40_000) % (PERIOD_NS - EDGE_NS);
        assert_eq!(show(&mut thinned, seq, after), None, "frame {seq}");
    }
}

/// A run of frames a clock period past the soonest moves the bookings once, and they show sooner.
#[test]
fn a_run_past_the_mark_moves_the_bookings_a_period_later() {
    let mut thinned = Thinned::new();
    assert_eq!(show(&mut thinned, 0, SOONEST_NS), None);
    let mut late = SOONEST_NS + PERIOD_NS + MARGIN_NS;
    let mut moved = Vec::new();
    for seq in 1..=u64::from(STREAK) * 3 {
        if let Some(shift) = show(&mut thinned, seq, late) {
            moved.push((seq, shift));
            late -= PERIOD_NS;
        }
    }
    assert_eq!(
        moved,
        [(u64::from(STREAK), Move::Later(PERIOD_NS))],
        "once, after the streak"
    );
}

/// Frames a stall held up, each shown a different time after its own, move nothing.
#[test]
fn frames_held_up_by_a_stall_move_nothing() {
    let mut thinned = Thinned::new();
    assert_eq!(show(&mut thinned, 0, SOONEST_NS), None);
    for seq in 1..20 {
        let after = 3 * REFRESH_NS - seq * (REFRESH_NS - 2 * PERIOD_NS + MARGIN_NS);
        assert_eq!(show(&mut thinned, seq, after), None, "frame {seq}");
    }
}

/// Frames a refresh or more behind, the same each, drop a frame.
#[test]
fn frames_steadily_a_refresh_behind_drain_a_frame() {
    let mut thinned = Thinned::new();
    assert_eq!(show(&mut thinned, 0, SOONEST_NS), None);
    let after = SOONEST_NS + REFRESH_NS;
    let moved: Vec<Move> = (1..=u64::from(STREAK))
        .filter_map(|seq| show(&mut thinned, seq, after))
        .collect();
    assert_eq!(moved, [Move::Drain]);
}

/// Frames drifting sooner move the bookings earlier, each time before one misses its refresh.
#[test]
fn frames_drifting_to_the_soonest_move_the_bookings_earlier() {
    let mut thinned = tried_out();
    assert_eq!(show(&mut thinned, 0, SOONEST_NS), None);
    let mut after = SOONEST_NS + PERIOD_NS / 2;
    let mut moved = Vec::new();
    for seq in 1..4_000 {
        if let Some(shift) = show(&mut thinned, seq, after) {
            moved.push((after, shift));
            after += PERIOD_NS;
        }
        after -= 5_000;
    }
    assert!(moved.len() > 1, "{moved:?}");
    for &(after, shift) in &moved {
        assert_eq!(shift, Move::Earlier(PERIOD_NS));
        assert!(
            (SOONEST_NS..SOONEST_NS + EDGE_NS).contains(&after),
            "{after}"
        );
    }
}

/// Frames that stay at the soonest, a clock that keeps time with the display, move nothing.
#[test]
fn frames_at_the_soonest_move_nothing() {
    let mut thinned = tried_out();
    for seq in 0..500 {
        assert_eq!(show(&mut thinned, seq, SOONEST_NS), None, "frame {seq}");
    }
}

/// Steady frames try the later tick once; it made the refresh, so it stays, and no other is tried.
#[test]
fn a_later_tick_that_makes_the_refresh_stays() {
    let mut thinned = Thinned::new();
    let mut after = SOONEST_NS + PERIOD_NS + MARGIN_NS / 2;
    let mut moved = Vec::new();
    for seq in 0..2_000 {
        if let Some(shift) = show(&mut thinned, seq, after) {
            moved.push((seq, shift));
            after -= PERIOD_NS;
        }
    }
    assert_eq!(
        moved,
        [(u64::from(PROBE_AFTER) - 1, Move::Later(PERIOD_NS))]
    );
}

/// A later tick that misses its refresh moves the bookings back, and no other is tried.
#[test]
fn a_later_tick_that_misses_moves_back_and_tries_no_more() {
    let mut thinned = Thinned::new();
    let mut moved = Vec::new();
    let mut after = SOONEST_NS;
    for seq in 0..2_000 {
        if let Some(shift) = show(&mut thinned, seq, after) {
            moved.push(shift);
            // The later tick shows a refresh after the one it was meant for.
            after = match shift {
                Move::Later(_) => SOONEST_NS - PERIOD_NS + REFRESH_NS,
                Move::Earlier(_) | Move::Drain => SOONEST_NS,
            };
        }
    }
    assert_eq!(moved, [Move::Later(PERIOD_NS), Move::Earlier(PERIOD_NS)]);
}

/// One frame late by a hitch moves nothing.
#[test]
fn one_late_frame_moves_nothing() {
    let mut thinned = Thinned::new();
    for seq in 0..50 {
        let after = if seq % 10 == 5 {
            SOONEST_NS + 3 * PERIOD_NS
        } else {
            SOONEST_NS
        };
        assert_eq!(show(&mut thinned, seq, after), None, "frame {seq}");
    }
}

/// A frame ready after its time does not lower the soonest; a dropped one counts for nothing.
#[test]
fn late_ready_and_dropped_frames_do_not_set_the_soonest() {
    let mut thinned = Thinned::new();
    thinned.chose(0, 1_000, 2_000, PERIOD_NS, REFRESH_NS);
    assert!(thinned.commit(0));
    assert_eq!(thinned.report(0, 2_000 + 1_000, 5_000), None);
    thinned.chose(1, 3_000, 4_000, PERIOD_NS, REFRESH_NS);
    assert!(thinned.commit(1));
    assert_eq!(thinned.report(1, 0, 0), None);
    // The soonest is still unknown: no frame ready in time was shown.
    assert_eq!(thinned.soonest_ns, None);
}

/// A frame not chosen as thinned is not this tracker's to commit.
#[test]
fn a_frame_not_chosen_is_not_committed() {
    let mut thinned = Thinned::new();
    assert!(!thinned.commit(3));
    thinned.chose(4, 0, 0, PERIOD_NS, REFRESH_NS);
    assert!(!thinned.commit(5));
}
