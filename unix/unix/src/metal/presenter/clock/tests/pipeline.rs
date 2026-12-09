//! A model of the clocked pipeline, run on the clock's own ring, queue and rules.
//!
//! The presenter's side is the real one: each frame takes its tick from the
//! window's schedule, passes the rate rule, and claims a slot of the ring
//! (`ClockInner::claim_slot`) as soon as it is ready, a fixed time after the
//! previous tick, as a game that is always ready is. The show thread takes
//! frames from the real queue (`ClockInner::take_front`) and shows each one it
//! takes. The rest is a model: a drawable comes back when the display shows
//! the one after it, of a pool of [`DRAWABLE_POOL_DEPTH`]; a present is shown
//! at the first refresh at or after its asked-for time plus the compositor's
//! latency, one per refresh, in commit order; a copy is committed through the
//! real `commit_copy`, which frees its slot, and completes a fixed time after
//! it, or, as a parameter ([`Hold`]), holds its slot until then. With that
//! latency the pool runs dry, as on the 120 Hz panel the traces came from,
//! where the show thread waited for most of its drawables. A replay drives
//! the same ring and queue with the drawable times a trace logged instead of
//! the model's.

use std::collections::VecDeque;

use super::*;
use crate::metal::layer::DRAWABLE_POOL_DEPTH;

/// From the time a present asks for to the earliest refresh that can show it.
const COMPOSITOR_LATENCY: Duration = Duration::from_millis(16);
/// From a copy's commit to its completion on a GPU with nothing queued.
const FAST_COPY: Duration = Duration::from_millis(1);
/// From a copy's commit to its completion behind the next frame's draws, as the trace implies.
const SLOW_COPY: Duration = Duration::from_millis(10);
/// From a frame's tick to the game's next frame being ready.
const READY_AFTER_TICK: Duration = Duration::from_micros(45);
/// The panel the traces came from.
const PANEL_HZ: u32 = 120;
/// The most a frame the show thread commits before its time waits from its tick to the panel.
///
/// The compositor's latency, the show headroom, and a refresh for the phase.
const SETTLED_LATENCY: Duration = Duration::from_micros(16_000 + 4_000 + 8_334);

/// Until when a slot the show thread copied out of stays held from the presenter's claims.
enum Hold {
    /// The copy's commit, as the clock holds it (`commit_copy`).
    Commit,
    /// The copy's completion: what holding every slot that long would cost.
    Completion,
}

/// Where the show thread's drawables come from and its presents go.
trait Screen {
    /// When `nextDrawable`, asked at `asked` for frame `seq`, returns.
    fn next_drawable(&mut self, seq: u64, asked: Instant) -> Instant;
    /// When a present committed at `commit` that asked for `at` is shown.
    fn present(&mut self, commit: Instant, at: Instant) -> Instant;
}

/// The modelled display.
struct Display {
    first_vsync: Instant,
    refresh: Duration,
    /// When each committed drawable is shown, in commit order.
    shown_at: Vec<Instant>,
    /// A span in which the display shows nothing, so no drawable comes back.
    stall: Option<(Instant, Instant)>,
}

impl Display {
    /// A panel of `PANEL_HZ` whose refreshes fall `eighths` eighths of one after `start`'s.
    fn at(start: Instant, eighths: u32) -> Self {
        let refresh = Duration::from_secs_f64(1.0 / f64::from(PANEL_HZ));
        let first_vsync = start
            .checked_sub(Duration::from_secs(1))
            .expect("the test started a second after boot")
            + refresh * eighths / 8;
        Self {
            first_vsync,
            refresh,
            shown_at: Vec::new(),
            stall: None,
        }
    }

    /// The panel's first refresh at or after `at`.
    fn refresh_at_or_after(&self, at: Instant) -> Instant {
        let since = at.saturating_duration_since(self.first_vsync);
        let index = since.as_nanos().div_ceil(self.refresh.as_nanos());
        self.first_vsync + self.refresh * u32::try_from(index).expect("fits u32")
    }

    /// How much later than the earliest refresh its tick allows a frame shown at `shown` was.
    fn behind(&self, clock: PresentClock, tick: Instant, shown: Instant) -> Duration {
        let earliest = self.refresh_at_or_after(clock.show_target(tick, tick) + COMPOSITOR_LATENCY);
        shown.saturating_duration_since(earliest)
    }
}

impl Screen for Display {
    fn next_drawable(&mut self, _seq: u64, asked: Instant) -> Instant {
        let Some(last) = self.shown_at.len().checked_sub(1) else {
            return asked;
        };
        let later = self
            .shown_at
            .iter()
            .rev()
            .take_while(|&&shown| shown > asked)
            .count()
            .min(last);
        if 1 + later < DRAWABLE_POOL_DEPTH {
            return asked;
        }
        self.shown_at[self.shown_at.len() - later]
    }

    fn present(&mut self, commit: Instant, at: Instant) -> Instant {
        let mut earliest = at.max(commit) + COMPOSITOR_LATENCY;
        if let Some((from, until)) = self.stall
            && earliest >= from
            && earliest < until
        {
            earliest = until;
        }
        if let Some(&last) = self.shown_at.last() {
            earliest = earliest.max(last + self.refresh / 2);
        }
        let shown = self.refresh_at_or_after(earliest);
        self.shown_at.push(shown);
        shown
    }
}

/// The time each frame got its drawable in a trace, by `seq`.
struct Script(Vec<(u64, Instant)>);

impl Screen for Script {
    fn next_drawable(&mut self, seq: u64, asked: Instant) -> Instant {
        let logged = self
            .0
            .iter()
            .find(|(logged, _)| *logged == seq)
            .map_or(asked, |&(_, at)| at);
        logged.max(asked)
    }

    fn present(&mut self, commit: Instant, _at: Instant) -> Instant {
        commit
    }
}

/// One window's frames through the presenter's claim, the queue, the show thread and `S`.
struct Run<S> {
    att: Arc<Attachment>,
    state: ClockState,
    screen: S,
    copy: Duration,
    /// Whether a slot stays held until its copy completes, not only until its commit.
    held_to_completion: bool,
    /// When each queued frame was queued, oldest first, beside the real queue.
    queued_at: VecDeque<Instant>,
    /// When the show thread finished its last frame.
    idle_from: Instant,
    /// The frame the show thread waits for a drawable for, and when it gets one.
    holding: Option<(ClockFrame, Instant)>,
    /// When each copy committed and not completed completes, and its slot.
    copies: Vec<(Instant, usize)>,
    /// Each shown frame: its `seq`, its tick, and when the display showed it.
    shown: Vec<(u64, Instant, Instant)>,
    /// Each frame dropped after the rate rule, with why.
    dropped: Vec<(u64, &'static str)>,
    /// The most frames of the window queued at a claim, before it.
    most_queued: usize,
}

impl<S: Screen> Run<S> {
    fn new(att: Arc<Attachment>, screen: S, copy: Duration, hold: &Hold, start: Instant) -> Self {
        Self {
            att,
            state: ClockState::new(),
            screen,
            copy,
            held_to_completion: matches!(hold, Hold::Completion),
            queued_at: VecDeque::new(),
            idle_from: start,
            holding: None,
            copies: Vec::new(),
            shown: Vec::new(),
            dropped: Vec::new(),
            most_queued: 0,
        }
    }

    /// Run the show thread and the copies up to `to`.
    fn advance(&mut self, to: Instant) {
        loop {
            if let Some((frame, drawable_at)) = self.holding.take() {
                if drawable_at > to {
                    self.holding = Some((frame, drawable_at));
                    break;
                }
                let at = frame.clock.show_target(frame.tick, drawable_at);
                let shown = self.screen.present(drawable_at, at);
                self.shown.push((frame.seq, frame.tick, shown));
                self.copies.push((drawable_at + self.copy, frame.slot));
                if self.held_to_completion {
                    self.state.lock().copies += 1;
                } else {
                    commit_copy(&self.state, &frame, || {});
                }
                self.idle_from = drawable_at;
                continue;
            }
            let Some(queued) = self.queued_at.pop_front() else {
                break;
            };
            let taken = self.idle_from.max(queued);
            let frame = self.state.lock().take_front().expect("a queued frame");
            let drawable_at = self.screen.next_drawable(frame.seq, taken);
            self.holding = Some((frame, drawable_at));
        }
        let (done, running): (Vec<_>, Vec<_>) = self
            .copies
            .iter()
            .partition(|&&(completes, _)| completes <= to);
        self.copies = running;
        for (_, slot) in done {
            self.state.copy_completed();
            if self.held_to_completion {
                free_slot(&self.state, &self.att, slot);
            }
        }
    }

    /// The presenter's claim at `at` for frame `seq` with tick `tick`, and its queueing.
    fn claim(&mut self, seq: u64, tick: Instant, clock: PresentClock, at: Instant) {
        self.advance(at);
        let claimed = {
            let mut inner = self.state.lock();
            self.most_queued = self.most_queued.max(inner.queue.len());
            let claimed = inner.claim_slot(&self.att);
            if let Ok((slot, _)) = claimed {
                inner
                    .queue
                    .push_back(frame_at(&self.att, seq, slot, tick, clock));
            }
            claimed
        };
        match claimed {
            Ok((_, overtaken)) => {
                if let Some(overtaken) = overtaken {
                    self.queued_at.pop_front();
                    self.dropped.push((overtaken.seq, "drop-overtaken"));
                }
                self.queued_at.push_back(at);
            }
            Err(outcome) => self.dropped.push((seq, outcome)),
        }
    }
}

/// A clock at `rate_micro_hz` on the panel.
const fn clock_at(rate_micro_hz: u32) -> PresentClock {
    PresentClock {
        rate_micro_hz,
        display_micro_hz: PANEL_HZ * 1_000_000,
    }
}

/// `seconds` of a game always ready under `clock`, its first frame at `start`, shown on `display`.
fn run_clock(
    hwnd: u64,
    clock: PresentClock,
    display: Display,
    seconds: u32,
    start: Instant,
) -> Run<Display> {
    run_clock_with(hwnd, clock, display, seconds, start, FAST_COPY)
}

/// [`run_clock`] with copies that each complete `copy` after their commit.
fn run_clock_with(
    hwnd: u64,
    clock: PresentClock,
    display: Display,
    seconds: u32,
    start: Instant,
    copy: Duration,
) -> Run<Display> {
    let (view, att) = window(hwnd);
    let mut run = Run::new(att, display, copy, &Hold::Commit, start);
    let mut ready = start;
    let frames = clock.rate_micro_hz / 1_000_000 * seconds;
    for seq in 0..u64::from(frames) {
        let tick = run.att.clock_tick(clock, ready);
        if rate_rule(&run.att, clock, tick).is_ok() {
            run.claim(seq, tick, clock, ready);
        }
        ready = tick + READY_AFTER_TICK;
    }
    run.advance(ready + Duration::from_secs(1));
    unregister(view);
    run
}

/// The shown frames after `from` that followed the previous one by more than a refresh.
fn refreshes_without_a_frame(
    shown: &[(u64, Instant, Instant)],
    refresh: Duration,
    from: Instant,
) -> Vec<(u64, Duration)> {
    shown
        .windows(2)
        .filter(|pair| pair[0].2 >= from && pair[1].2 - pair[0].2 > refresh * 3 / 2)
        .map(|pair| (pair[1].0, pair[1].2 - pair[0].2))
        .collect()
}

/// A clock that outruns the panel shows a frame every refresh, whatever the panel's phase.
///
/// No frame is dropped after the first second, the latency varies by less
/// than a refresh over the minute, and at most two frames wait in the ring.
#[test]
fn a_clock_above_the_panel_rate_fills_every_refresh_at_a_steady_latency() {
    let start = Instant::now();
    let refresh = Duration::from_secs_f64(1.0 / f64::from(PANEL_HZ));
    let settled = start + Duration::from_secs(1);
    for (rate, hwnd) in [(240_000_000, 0x70), (144_000_000, 0x71)] {
        for eighths in 0..8 {
            let run = run_clock(hwnd, clock_at(rate), Display::at(start, eighths), 60, start);
            let label = format!("{rate} uHz, panel phase {eighths}/8");
            assert_eq!(
                refreshes_without_a_frame(&run.shown, refresh, settled),
                [],
                "{label}"
            );
            assert!(run.shown.len() > 7_190, "{label}: {}", run.shown.len());
            let late_drops: Vec<_> = run
                .dropped
                .iter()
                .filter(|(seq, _)| *seq >= u64::from(rate / 1_000_000))
                .collect();
            assert_eq!(late_drops, [] as [&(u64, &str); 0], "{label}");
            assert!(run.most_queued <= 2, "{label}: {}", run.most_queued);
            let latencies = run
                .shown
                .iter()
                .filter(|frame| frame.2 >= settled)
                .map(|frame| frame.2 - frame.1);
            let least = latencies.clone().min().expect("frames shown");
            let most = latencies.max().expect("frames shown");
            assert!(
                most.abs_diff(least) < refresh,
                "{label}: {least:?} to {most:?}"
            );
        }
    }
}

/// A clock that outruns the panel keeps the backlog a stall leaves: nothing drains it.
///
/// The rate rule lets one frame through per refresh and the show thread
/// shows one per refresh, so a backlog stays until the ring overflows, and
/// here the ring never fills. 240 on 120 runs a refresh behind the earliest
/// refresh each tick allows from its start; after a 50 ms stall it runs a
/// refresh behind again, two at one phase of the panel, to the end of the
/// run, and no frame is dropped. Accepted until it is measured on the panel.
#[test]
fn after_a_stall_a_clock_above_the_panel_rate_keeps_a_refresh_of_backlog() {
    let clock = clock_at(240_000_000);
    for eighths in 0..8 {
        let start = Instant::now();
        let mut display = Display::at(start, eighths);
        let from = start + Duration::from_secs(10);
        display.stall = Some((from, from + Duration::from_millis(50)));
        let run = run_clock(0x7a, clock, display, 20, start);
        let refresh = run.screen.refresh;
        let past = from + Duration::from_millis(200);
        let behind: Vec<Duration> = run
            .shown
            .iter()
            .filter(|frame| frame.1 >= past)
            .map(|frame| run.screen.behind(clock, frame.1, frame.2))
            .collect();
        assert!(
            behind.len() > 1_150,
            "panel phase {eighths}/8: {}",
            behind.len()
        );
        let before: Vec<Duration> = run
            .shown
            .iter()
            .filter(|frame| frame.1 >= start + Duration::from_secs(1) && frame.2 < from)
            .map(|frame| run.screen.behind(clock, frame.1, frame.2))
            .collect();
        let refreshes = |late: &[Duration], count: u32| {
            late.iter()
                .all(|late| late.abs_diff(refresh * count) < Duration::from_micros(1))
        };
        assert!(refreshes(&before, 1), "panel phase {eighths}/8: {before:?}");
        let after_stall = if eighths == 4 { 2 } else { 1 };
        assert!(
            refreshes(&behind, after_stall),
            "panel phase {eighths}/8: {behind:?}"
        );
        let first_past = run
            .shown
            .iter()
            .find(|frame| frame.1 >= past)
            .map_or(u64::MAX, |frame| frame.0);
        assert!(
            run.dropped.iter().all(|&(seq, _)| seq < first_past),
            "panel phase {eighths}/8: {:?}",
            run.dropped
        );
    }
}

/// 119.98218 on 120 drops nothing: each phase crossing shows one frame for two refreshes.
///
/// The clock gives the panel one frame less than it has refreshes every
/// 56 seconds, so one refresh per crossing has no new frame; nothing else
/// is lost, and the latency stays in its settled range. A copy that
/// completes behind the next frame's draws changes nothing: its slot was
/// free at its commit.
#[test]
fn a_clock_just_below_the_panel_rate_drops_nothing_at_a_phase_crossing() {
    let start = Instant::now();
    let refresh = Duration::from_secs_f64(1.0 / f64::from(PANEL_HZ));
    for (copy, hwnd) in [(FAST_COPY, 0x72), (SLOW_COPY, 0x79)] {
        let clock = clock_at(119_982_180);
        let run = run_clock_with(hwnd, clock, Display::at(start, 3), 130, start, copy);
        assert_eq!(run.dropped, [], "{copy:?}");
        let crossings = refreshes_without_a_frame(&run.shown, refresh, start);
        assert_eq!(crossings.len(), 2, "{copy:?}: {crossings:?}");
        assert!(
            crossings
                .iter()
                .all(|(_, gap)| gap.abs_diff(refresh * 2) <= Duration::from_micros(1)),
            "{copy:?}: {crossings:?}"
        );
        let worst = run
            .shown
            .iter()
            .map(|frame| frame.2 - frame.1)
            .max()
            .expect("frames shown");
        assert!(worst <= SETTLED_LATENCY, "{copy:?}: {worst:?}");
    }
}

/// What a stall of the panel leaves: the stale frames shown after it, and when the last one is.
fn after_a_stall(
    hwnd: u64,
    rate_micro_hz: u32,
    outage: Duration,
) -> (Run<Display>, Vec<Duration>, Duration) {
    let start = Instant::now();
    let mut display = Display::at(start, 3);
    let from = start + Duration::from_secs(10);
    let until = from + outage;
    display.stall = Some((from, until));
    let run = run_clock(hwnd, clock_at(rate_micro_hz), display, 20, start);
    let behind: Vec<(Duration, Instant)> = run
        .shown
        .iter()
        .filter(|frame| frame.2 >= until && frame.2 - frame.1 > SETTLED_LATENCY)
        .map(|frame| (frame.2 - frame.1, frame.2))
        .collect();
    let back_after = behind
        .last()
        .map_or(Duration::ZERO, |&(_, shown)| shown - until);
    (
        run,
        behind.into_iter().map(|(latency, _)| latency).collect(),
        back_after,
    )
}

/// After a 200 ms stall of the panel a few stale frames are shown, then the clock is back.
///
/// The frames the show thread had committed or held when the panel
/// stalled are shown late, a refresh apart; the ring meanwhile keeps the
/// newest frames, the older ones giving way at each claim, so the next
/// frame is shown at its settled latency.
#[test]
fn after_a_stall_the_clock_shows_a_few_stale_frames_and_is_back() {
    let outage = Duration::from_millis(200);
    let (run, behind, back_after) = after_a_stall(0x73, 119_982_180, outage);
    assert_eq!(behind.len(), 3, "{behind:?}");
    assert!(
        behind
            .iter()
            .all(|&latency| latency < outage + SETTLED_LATENCY),
        "{behind:?}"
    );
    assert!(back_after < Duration::from_millis(25), "{back_after:?}");
    assert!(
        run.dropped
            .iter()
            .all(|(_, outcome)| *outcome == "drop-overtaken")
    );
    let (run, behind, back_after) = after_a_stall(0x74, 59_940_000, outage);
    assert_eq!(behind.len(), 4, "{behind:?}");
    assert!(
        behind
            .iter()
            .all(|&latency| latency < outage + SETTLED_LATENCY),
        "{behind:?}"
    );
    assert!(back_after < Duration::from_millis(30), "{back_after:?}");
    assert!(
        run.dropped
            .iter()
            .all(|(_, outcome)| *outcome == "drop-overtaken")
    );
}

/// The 119.98218 Hz trace around its phase crossing: `seq`, tick and drawable time, in us.
///
/// From `opt-in/runs/r1-f11998/layer.log`, ticks less 2081644900000. The
/// drawable time is the commit the `shown` line logs: the tick plus 4 ms
/// less `lead_us`, or the tick plus `late_us` when the lead was 0. Seq 1739
/// waited 8.1 ms for its drawable and was shown a refresh late, 1741 waited
/// 16.5 ms, and 1741 to 1743 were taken with lead 0, 8.1 to 8.3 ms after
/// their ticks; 1744 found every slot showing and was dropped.
const TRACE: [(u64, u64, Option<u64>); 12] = [
    (1736, 70_908, Some(64_133)),
    (1737, 79_243, Some(72_429)),
    (1738, 87_577, Some(80_842)),
    (1739, 95_912, Some(95_751)),
    (1740, 104_246, Some(104_083)),
    (1741, 112_581, Some(120_813)),
    (1742, 120_915, Some(129_049)),
    (1743, 129_250, Some(137_471)),
    (1744, 137_585, None),
    (1745, 145_919, Some(145_747)),
    (1746, 154_254, Some(154_005)),
    (1747, 162_588, Some(162_408)),
];
/// The tick before the trace's first frame, in us.
const TRACE_TICK_BEFORE: u64 = 62_573;

/// Replay the trace with each copy completing `copy` after its commit, its slot held to `hold`.
///
/// Held to completion, as the trace's slots were, each frame gets the
/// drawable it logged. Held to commit, the logged drawables are handed out
/// in order: from 1744 on each frame gets the one the frame after it got, as
/// if 1744 were shown in the drawable 1745 got. 1744's claim comes before
/// any of those, so it finds the ring as the trace left it either way.
fn replay(hwnd: u64, copy: Duration, hold: &Hold) -> Run<Script> {
    let start = Instant::now();
    let at = |us: u64| start + Duration::from_micros(us);
    let drawables = TRACE.iter().filter_map(|&(_, _, drawable)| drawable);
    let script = TRACE
        .iter()
        .filter(|&&(_, _, drawable)| matches!(hold, Hold::Commit) || drawable.is_some())
        .zip(drawables)
        .map(|(&(seq, _, _), drawable)| (seq, at(drawable)))
        .collect();
    let (view, att) = window(hwnd);
    let mut run = Run::new(att, Script(script), copy, hold, start);
    let clock = clock_at(119_982_180);
    let mut previous_tick = TRACE_TICK_BEFORE;
    for &(seq, tick, _) in &TRACE {
        run.claim(seq, at(tick), clock, at(previous_tick) + READY_AFTER_TICK);
        previous_tick = tick;
    }
    run.advance(at(previous_tick) + Duration::from_secs(1));
    unregister(view);
    run
}

/// How long after its tick each frame of `seqs` was committed, in the order shown.
fn committed_after_tick(run: &Run<Script>, seqs: core::ops::RangeInclusive<u64>) -> Vec<Duration> {
    run.shown
        .iter()
        .filter(|frame| seqs.contains(&frame.0))
        .map(|frame| frame.2.saturating_duration_since(frame.1))
        .collect()
}

/// The traced crossing replayed: slots held to copy completion drop 1744, held to commit none.
///
/// In the trace 1744 found every slot held: 1743 waiting for its drawable,
/// and the copies of 1742 and 1741, committed 0.2 and 8.5 ms before, not
/// completed (the claims before found a slot only if the copies took
/// between 8.5 and 15 ms). Held to completion with 10 ms copies, the replay
/// drops 1744 as the trace did, and the frames after it are committed by
/// their ticks. Held to commit, 1744 takes 1742's slot with copies of 1, 10
/// or 15 ms, and the backlog 1744's drop cleared stays: 1744 to 1746 are
/// committed a refresh after their ticks, so each is shown a refresh late.
#[test]
fn the_traced_phase_crossing_replayed_drops_only_with_slots_held_to_completion() {
    let traced: Vec<u64> = TRACE.iter().map(|&(seq, _, _)| seq).collect();
    let refresh = Duration::from_secs_f64(1.0 / f64::from(PANEL_HZ));
    let held = replay(0x75, SLOW_COPY, &Hold::Completion);
    assert_eq!(held.dropped, [(1744, "drop-full")]);
    let shown: Vec<u64> = held.shown.iter().map(|frame| frame.0).collect();
    let kept: Vec<u64> = traced.iter().copied().filter(|&seq| seq != 1744).collect();
    assert_eq!(shown, kept);
    assert!(
        held.shown
            .iter()
            .filter(|frame| frame.0 > 1744)
            .all(|frame| frame.2 <= frame.1),
        "{:?}",
        held.shown
    );
    let copies = [FAST_COPY, SLOW_COPY, Duration::from_millis(15)];
    for (copy, hwnd) in copies.into_iter().zip(0x76..) {
        let run = replay(hwnd, copy, &Hold::Commit);
        assert_eq!(run.dropped, [], "{copy:?}");
        let shown: Vec<u64> = run.shown.iter().map(|frame| frame.0).collect();
        assert_eq!(shown, traced, "{copy:?}");
        let late = committed_after_tick(&run, 1744..=1746);
        assert_eq!(late.len(), 3, "{copy:?}");
        assert!(
            late.iter().all(
                |&after| refresh.abs_diff(after) < Duration::from_micros(500) && after < refresh
            ),
            "{copy:?}: {late:?}"
        );
    }
}
