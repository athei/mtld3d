//! One window's pacer, asked one frame at a time with the window's frames behind it.
//!
//! A small loop plays the show thread: it asks about each frame on its tick,
//! shows a frame the pacer shows on the display's first refresh at or after
//! that time, and reports it. What is pinned is that a steady clock
//! on a display of its rate is shown one frame a refresh at a steady
//! latency, that a frame late enough gives way to the newer one behind it,
//! and that a report for a frame never shown changes nothing.

use super::{Display, Pacing, Waiting, WindowPacer};
use crate::metal::presenter::clock::presentation_pacer::pacing::{Compositing, HEADROOM_NS};

const HZ60_NS: u64 = 16_666_667;
const START_NS: u64 = 1_000_000_000;

/// A fixed display refreshing every `refresh_ns`.
const fn display(refresh_ns: u64) -> Display {
    Display {
        refresh_ns,
        adaptive: false,
        path: Compositing::Unknown,
    }
}

/// The frames of `ticks` waiting, the first numbered `first`, on a clock of `period_ns`.
fn waiting(first: u64, ticks: &[u64], period_ns: u64) -> Vec<Waiting> {
    ticks
        .iter()
        .zip(first..)
        .map(|(&tick_ns, seq)| Waiting {
            seq,
            tick_ns,
            period_ns,
            thinned_at_ns: None,
        })
        .collect()
}

/// The first refresh at or after `at_ns` of a display of `refresh_ns` refreshing from `phase_ns`.
fn refresh_at(at_ns: u64, refresh_ns: u64, phase_ns: u64) -> u64 {
    let since = at_ns.saturating_sub(phase_ns);
    phase_ns + since.div_ceil(refresh_ns) * refresh_ns
}

/// Ask about `frames[0]` until the pacer shows or drops it: its time, or `None`.
fn ask(
    pacer: &mut WindowPacer,
    frames: &[Waiting],
    refresh_ns: u64,
    mut now_ns: u64,
) -> Option<u64> {
    for _ in 0..8 {
        match pacer.schedule(frames, display(refresh_ns), now_ns) {
            Pacing::Show(at_ns) => {
                pacer.commit(frames[0].seq);
                return Some(at_ns);
            }
            Pacing::Discard => return None,
            Pacing::Defer(until_ns) => {
                assert!(until_ns > now_ns, "a later time is in the future");
                now_ns = until_ns;
            }
        }
    }
    panic!("the pacer never decided about frame {}", frames[0].seq);
}

#[test]
fn the_first_frame_is_shown_a_headroom_after_its_tick() {
    let mut pacer = WindowPacer::new();
    assert_eq!(
        ask(
            &mut pacer,
            &waiting(0, &[START_NS], HZ60_NS),
            HZ60_NS,
            START_NS
        ),
        Some(START_NS + HEADROOM_NS)
    );
}

#[test]
fn a_steady_clock_on_a_display_of_its_rate_shows_every_frame_at_one_latency() {
    let mut pacer = WindowPacer::new();
    let phase = START_NS + 3_000_000;
    let mut latencies = Vec::new();
    for k in 0..600 {
        let tick = START_NS + k * HZ60_NS;
        let frame = waiting(k, &[tick], HZ60_NS);
        let at = ask(&mut pacer, &frame, HZ60_NS, tick).expect("a frame alone is shown");
        let shown = refresh_at(at, HZ60_NS, phase);
        let _ = pacer.report(k, shown, 0);
        latencies.push(shown - tick);
    }
    let settled = &latencies[60..];
    let low = settled.iter().min().copied().unwrap_or_default();
    let high = settled.iter().max().copied().unwrap_or_default();
    assert!(high - low < 1_000_000, "latency varies {low}..{high} ns");
    assert!(
        high < HZ60_NS + HEADROOM_NS,
        "latency {high} ns is over a refresh"
    );
}

/// A fixed display whose refreshes move half a refresh keeps its ticks, placed again.
///
/// As another display of the same rate, a mode set at it or a wake from
/// sleep moves them. Every frame is still shown, at one latency again.
#[test]
fn a_fixed_display_whose_refreshes_move_is_followed_on_its_new_ticks() {
    let mut pacer = WindowPacer::new();
    let mut latencies = Vec::new();
    for k in 0..900 {
        let phase = START_NS + 3_000_000 + if k >= 300 { HZ60_NS / 2 } else { 0 };
        let tick = START_NS + k * HZ60_NS;
        let at = ask(&mut pacer, &waiting(k, &[tick], HZ60_NS), HZ60_NS, tick)
            .expect("a frame alone is shown");
        let shown = refresh_at(at, HZ60_NS, phase);
        let _ = pacer.report(k, shown, 0);
        latencies.push(shown - tick);
    }
    assert_eq!(
        pacer.pacer.tick_ns, HZ60_NS,
        "the display's ticks are followed"
    );
    assert!(pacer.pacer.ticks.known(), "and placed");
    let settled = &latencies[400..];
    let low = settled.iter().min().copied().unwrap_or_default();
    let high = settled.iter().max().copied().unwrap_or_default();
    assert!(high - low < 1_000_000, "latency varies {low}..{high} ns");
}

#[test]
fn with_a_newer_frame_due_the_older_gives_way() {
    let mut pacer = WindowPacer::new();
    let phase = START_NS + 3_000_000;
    for k in 0..120 {
        let tick = START_NS + k * HZ60_NS;
        let at = ask(&mut pacer, &waiting(k, &[tick], HZ60_NS), HZ60_NS, tick).expect("shown");
        let _ = pacer.report(k, refresh_at(at, HZ60_NS, phase), 0);
    }
    // A stall: the frame of tick 120 is asked about only once 121's and 122's wait behind it.
    let late = START_NS + 122 * HZ60_NS;
    let ticks: Vec<u64> = (120..123).map(|k| START_NS + k * HZ60_NS).collect();
    assert_eq!(
        ask(&mut pacer, &waiting(120, &ticks, HZ60_NS), HZ60_NS, late),
        None,
        "a frame two ticks late gives way to the one behind it"
    );
}

/// A frame chosen and never committed loses no report of the frames shown before it.
///
/// Frame 0 is shown and its report has not come; frame 1 is chosen, but
/// finds no drawable and is never committed. Frame 0's report still places
/// the ticks, and nothing watches for frame 1.
#[test]
fn a_frame_chosen_and_not_committed_keeps_the_report_of_the_one_before() {
    let mut pacer = WindowPacer::new();
    let next = START_NS + HZ60_NS;
    assert!(
        ask(
            &mut pacer,
            &waiting(0, &[START_NS], HZ60_NS),
            HZ60_NS,
            START_NS
        )
        .is_some()
    );
    assert!(matches!(
        pacer.schedule(&waiting(1, &[next], HZ60_NS), display(HZ60_NS), next),
        Pacing::Show(_)
    ));
    let _ = pacer.report(0, refresh_at(START_NS + HEADROOM_NS, HZ60_NS, START_NS), 0);
    assert!(
        pacer.pacer.ticks.known(),
        "frame 0's report placed the ticks"
    );
    assert_eq!(pacer.watches.len(), 0, "frame 1 was never committed");
}

#[test]
fn a_report_for_a_frame_never_shown_is_ignored() {
    let mut pacer = WindowPacer::new();
    let _ = pacer.report(0, START_NS + 20_000_000, 0);
    assert!(
        ask(
            &mut pacer,
            &waiting(0, &[START_NS], HZ60_NS),
            HZ60_NS,
            START_NS
        )
        .is_some()
    );
}

/// Play the show thread over frames on `ticks`, each queued as its tick comes.
///
/// The oldest is asked about with the frames queued behind it; a later time
/// waits until then or until the next frame is queued, which asks again.
/// Returns how many frames were dropped and the latencies of those shown.
fn show_thread(
    pacer: &mut WindowPacer,
    ticks: &[u64],
    period_ns: u64,
    refresh_ns: u64,
    phase_ns: u64,
) -> (usize, Vec<u64>) {
    let mut dropped = 0;
    let mut latencies = Vec::new();
    let mut queued = 0; // frames queued so far: ticks[..queued]
    let mut front = 0; // the oldest not yet shown or dropped
    let mut now = ticks[0];
    while front < ticks.len() {
        while queued < ticks.len() && ticks[queued] <= now {
            queued += 1;
        }
        if front == queued {
            now = ticks[queued];
            continue;
        }
        let frames = waiting(front as u64, &ticks[front..queued], period_ns);
        match pacer.schedule(&frames, display(refresh_ns), now) {
            Pacing::Show(at_ns) => {
                let shown = refresh_at(at_ns.max(now), refresh_ns, phase_ns);
                let _ = pacer.report(front as u64, shown, 0);
                latencies.push(shown - ticks[front]);
                front += 1;
            }
            Pacing::Discard => {
                dropped += 1;
                front += 1;
            }
            Pacing::Defer(until_ns) => {
                assert!(until_ns > now, "a later time is in the future");
                let next = ticks.get(queued).copied().unwrap_or(u64::MAX);
                now = until_ns.min(next).max(now + 1);
            }
        }
    }
    (dropped, latencies)
}

#[test]
fn a_clock_at_the_display_rate_shows_every_frame_through_the_show_thread() {
    let mut pacer = WindowPacer::new();
    let ticks: Vec<u64> = (0..1200).map(|k| START_NS + k * HZ60_NS).collect();
    let (dropped, _) = show_thread(&mut pacer, &ticks, HZ60_NS, HZ60_NS, START_NS + 3_000_000);
    assert_eq!(dropped, 0);
}

/// A later time the pacer asks for is always after now, whatever the clock, the display or a stall.
///
/// The show thread waits until then holding nothing; a time at or before
/// now would have it ask again at once, for as long as the answer stayed.
#[test]
fn a_later_time_is_always_after_now() {
    // Rates in millihertz.
    let period_of = |millihertz: u64| 1_000_000_000_000 / millihertz;
    for (clock, display) in [
        (50_000, 60_000),
        (59_940, 60_000),
        (60_000, 60_000),
        (50_000, 120_000),
        (59_940, 120_000),
        (119_982, 120_000),
    ] {
        let (period, refresh) = (period_of(clock), period_of(display));
        let mut ticks: Vec<u64> = (0..600).map(|k| START_NS + k * period).collect();
        let resume = ticks[599] + 40 * period;
        ticks.extend((0..600).map(|k| resume + k * period));
        let mut pacer = WindowPacer::new();
        // `show_thread` asserts every later time is after the moment it was asked.
        show_thread(&mut pacer, &ticks, period, refresh, START_NS + 3_000_000);
    }
}
