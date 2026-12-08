//! The headroom of a present clock: how long after its tick a frame is shown.
//!
//! A clocked frame is shown at its tick plus a headroom, room for its GPU
//! work, so the refresh that shows it follows from the tick alone. Too
//! little and frames finish after their time, so the display drops or holds
//! them; too much only adds latency. The headroom is fixed at
//! [`HEADROOM_NS`], no more than the clock's queue, `queue frames` periods,
//! where a frame would be shown after the next ones. A fixed time keeps the
//! latency on screen the same from the first frame to the last, where a
//! game's own timing offset can absorb it, and leaves no slow frame or
//! change of scene a way to move it.

use mtld3d_shared::frame_metadata::PresentSchedule;

/// The headroom: 6.25 ms after the tick.
///
/// Three quarters of a 120 Hz period and three eighths of a 60 Hz one. All
/// but the rarest frames of a game that keeps to either rate finish inside
/// it, those rendered at 1920x1080 included, and a frame shown a fraction
/// of a refresh after its tick adds little latency.
pub const HEADROOM_NS: u64 = 6_250_000;

/// The most headroom a clock of `period_ns` queueing `queue_frames` frames takes.
#[must_use]
pub const fn cap_ns(period_ns: u64, queue_frames: u32) -> u64 {
    let frames = if queue_frames == 0 {
        1
    } else {
        queue_frames as u64
    };
    period_ns.saturating_mul(frames)
}

/// The headroom for the frame `wire` describes: [`HEADROOM_NS`], within its clock's cap.
#[must_use]
pub const fn headroom_for(wire: &PresentSchedule) -> u64 {
    let cap = cap_ns(wire.period_ns, wire.queue_frames);
    let headroom = if HEADROOM_NS < cap { HEADROOM_NS } else { cap };
    if headroom == 0 { 1 } else { headroom }
}

/// When the frame `wire` describes is shown, `headroom_ns` after its tick.
///
/// Or that long after its `Present`, when that came later than the tick
/// plus the headroom: a time already past would leave the frame overdue
/// before its GPU work is done.
#[must_use]
pub const fn shown_at(wire: &PresentSchedule, headroom_ns: u64) -> u64 {
    let on_tick = wire.tick_ns + headroom_ns;
    if on_tick > wire.presented_ns {
        on_tick
    } else {
        wire.presented_ns + headroom_ns
    }
}

#[cfg(test)]
mod tests;
