//! The fixed headroom against fake clocks.

use super::*;

const MS: u64 = 1_000_000;

/// A 120 Hz period.
const PERIOD_120_NS: u64 = 8_333_333;

/// A 60 Hz period.
const PERIOD_60_NS: u64 = 16_666_666;

/// A clocked frame at `tick_ns` of a clock of `period_ns` queueing `queue_frames`.
const fn wire(tick_ns: u64, period_ns: u64, queue_frames: u32) -> PresentSchedule {
    PresentSchedule {
        tick_ns,
        presented_ns: tick_ns,
        period_ns,
        queue_frames,
        reserved: 0,
    }
}

/// At 60 Hz and 120 Hz, whatever the queue, a frame is shown the headroom after its tick.
#[test]
fn the_headroom_is_fixed_at_the_usual_rates() {
    for period in [PERIOD_60_NS, PERIOD_120_NS] {
        for queue in [1, 2, 3] {
            assert_eq!(headroom_for(&wire(100 * MS, period, queue)), HEADROOM_NS);
        }
    }
}

/// A clock whose queue is shorter than the headroom shows its frames at the end of the queue.
#[test]
fn the_headroom_is_capped_at_the_queue() {
    // 240 Hz with one frame queued: a period of 4.17 ms.
    let fast = wire(100 * MS, 4_166_666, 1);
    assert_eq!(headroom_for(&fast), 4_166_666);
    assert_eq!(
        cap_ns(PERIOD_120_NS, 0),
        PERIOD_120_NS,
        "an empty queue still holds a frame"
    );
}

/// A `Present` later than its tick plus the headroom is shown that long after it came.
#[test]
fn a_late_present_is_shown_a_headroom_after_it_came() {
    let mut late = wire(100 * MS, PERIOD_120_NS, 3);
    late.presented_ns = 103 * MS;
    assert_eq!(shown_at(&late, 2 * MS), 105 * MS);
    assert_eq!(shown_at(&late, 4 * MS), 104 * MS, "still on its tick");
}
