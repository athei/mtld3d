//! A model of the clocked pipeline, run on the clock's own ring, queue and rules.
//!
//! The presenter's side is the real one: each frame takes its tick from the
//! window's schedule, passes the rate rule, and claims a slot of the ring
//! (`ClockInner::claim_slot`) as soon as it is ready, a fixed time after the
//! previous tick, as a game that is always ready is. The show thread takes
//! frames from the real queue (`ClockInner::take_at`) and shows each one it
//! takes. The rest is a model: a drawable comes back when the display shows
//! the one after it, of a pool of [`DRAWABLE_POOL_DEPTH`]; a present is shown
//! at the first refresh at or after its asked-for time plus the compositor's
//! latency, one per refresh, in commit order; a copy is committed through the
//! real `commit_copy`, which frees its slot, and completes a fixed time after
//! it. With that latency the pool runs dry, as on the 120 Hz panel the traces came from,
//! where the show thread waited for most of its drawables. A replay drives
//! the same ring and queue with the drawable times a trace logged instead of
//! the model's.
//!
//! The display shows one present a refresh, in commit order: each at the
//! first refresh its asked-for time allows and at least a refresh after the
//! one before. A present arriving while the display is behind waits for
//! those before it, so a refresh it loses is a refresh of latency for every
//! frame after, until one is dropped: the rate rule drops one for a clock
//! it thins, and the window's pacer drops one for the others (a drain).

use std::collections::VecDeque;

use super::*;
use crate::metal::{
    layer::DRAWABLE_POOL_DEPTH,
    presenter::clock::presentation_pacer::{HEADROOM_NS, Paced as Pacing, period_ns, report},
};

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
/// One refresh of the panel.
const PANEL_REFRESH: Duration = Duration::from_nanos(1_000_000_000 / PANEL_HZ as u64);
/// The most a frame committed before its time waits from its tick to the panel, once settled.
///
/// The sum of four waits:
///
/// * [`HEADROOM_NS`], from the tick to the frame's own time, the
///   earliest the pacer shows it: room for the game's frame to finish.
/// * Half a refresh, the pacer's margin. It hands a present a time half a
///   refresh before the refresh it is meant for ([`pacing`]'s `ticks`: never
///   aim at an edge), so a present a few milliseconds early or late still
///   lands on that refresh, and the refresh it means comes half a refresh or
///   more after the frame's own time.
/// * [`COMPOSITOR_LATENCY`], from the time a present asks for to the
///   earliest refresh that can show it.
/// * A refresh for the phase: the frame's own time falls anywhere between
///   two refreshes.
const SETTLED_LATENCY: Duration = Duration::from_nanos(HEADROOM_NS)
    .saturating_add(Duration::from_nanos(500_000_000 / PANEL_HZ as u64))
    .saturating_add(COMPOSITOR_LATENCY)
    .saturating_add(PANEL_REFRESH);

/// Where the show thread's drawables come from and its presents go.
trait Screen {
    /// When `nextDrawable`, asked at `asked` for frame `seq`, returns.
    fn next_drawable(&mut self, seq: u64, asked: Instant) -> Instant;
    /// When a present committed at `commit` that asked for `at` is shown.
    fn present(&mut self, commit: Instant, at: Instant) -> Instant;
    /// The `presentedTime` Metal reports for a present shown at `shown`.
    fn presented_time(&self, shown: Instant) -> Instant {
        shown
    }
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
        let headroom = Duration::from_nanos(HEADROOM_NS.min(period_ns(clock)));
        let earliest = self.refresh_at_or_after(tick + headroom + COMPOSITOR_LATENCY);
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

    /// The refresh at or after the asked-for time that the frame was shown on.
    ///
    /// The compositor's latency is not in it.
    /// Measured on a 60 Hz and a 120 Hz panel, `presentedTime` falls within
    /// a refresh of the time a present asks for; the compositor's latency is
    /// how long it keeps the drawable, which this model folds into the shown
    /// time to run the pool dry.
    fn presented_time(&self, shown: Instant) -> Instant {
        self.refresh_at_or_after(shown.checked_sub(COMPOSITOR_LATENCY).unwrap_or(shown))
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
    /// The moment the model's host clock reads 1 s at, so every time it hands the pacer is past 0.
    origin: Instant,
    /// When each queued frame was queued, oldest first, beside the real queue.
    queued_at: VecDeque<Instant>,
    /// When the show thread next asks its pacer: after its last frame, or when a wait ends.
    idle_from: Instant,
    /// Whether the show thread waits as its pacer asked, so a newer frame queued wakes it.
    deferred: bool,
    /// The frame waiting on a drawable, the time its pacer gave, and when the drawable comes.
    holding: Option<(ClockFrame, Instant, Instant)>,
    /// When each copy committed and not completed completes.
    copies: Vec<Instant>,
    /// Reports not yet given to the pacer: a frame's `seq`, when it was shown, when committed.
    reports: VecDeque<(u64, Instant, Instant)>,
    /// Each shown frame: its `seq`, its tick, and when the display showed it.
    shown: Vec<(u64, Instant, Instant)>,
    /// Each frame dropped after the rate rule, with why.
    dropped: Vec<(u64, &'static str)>,
    /// The most frames of the window queued at a claim, before it.
    most_queued: usize,
}

impl<S: Screen> Run<S> {
    fn new(att: Arc<Attachment>, screen: S, copy: Duration, start: Instant) -> Self {
        Self {
            att,
            state: ClockState::new(),
            screen,
            copy,
            origin: start
                .checked_sub(Duration::from_secs(1))
                .expect("the test started a second after boot"),
            queued_at: VecDeque::new(),
            idle_from: start,
            deferred: false,
            holding: None,
            copies: Vec::new(),
            reports: VecDeque::new(),
            shown: Vec::new(),
            dropped: Vec::new(),
            most_queued: 0,
        }
    }

    /// `at` on the model's host clock, in ns.
    fn ns(&self, at: Instant) -> u64 {
        u64::try_from(at.saturating_duration_since(self.origin).as_nanos()).expect("fits u64")
    }

    /// The moment the model's host clock reads `ns`.
    fn instant(&self, ns: u64) -> Instant {
        self.origin + Duration::from_nanos(ns)
    }

    /// Hand the pacer the reports of the frames shown by `now`, as presented handlers do.
    fn report_until(&mut self, now: Instant) {
        while let Some(&(seq, shown, committed)) = self.reports.front()
            && shown <= now
        {
            self.reports.pop_front();
            let (shown_ns, committed_ns) = (self.ns(shown), self.ns(committed));
            report(
                &self.state,
                Arc::as_ptr(&self.att),
                seq,
                shown_ns,
                committed_ns,
            );
        }
    }

    /// Run the show thread and the copies up to `to`.
    ///
    /// The show thread asks the window's pacer about the oldest frame, as
    /// `take` does: a frame it drops leaves the queue, a frame it waits on is
    /// asked about again when the wait ends or a newer frame is queued, and a
    /// frame it shows gets a drawable and is presented at the time it gave.
    fn advance(&mut self, to: Instant) {
        loop {
            if let Some((frame, at, drawable_at)) = self.holding.take() {
                if drawable_at > to {
                    self.holding = Some((frame, at, drawable_at));
                    break;
                }
                let shown = self.screen.present(drawable_at, at.max(drawable_at));
                self.shown.push((frame.seq, frame.tick, shown));
                self.reports
                    .push_back((frame.seq, self.screen.presented_time(shown), drawable_at));
                self.copies.push(drawable_at + self.copy);
                commit_copy(&self.state, &frame, || {});
                self.idle_from = drawable_at;
                continue;
            }
            let Some(&queued) = self.queued_at.front() else {
                break;
            };
            let asked = self.idle_from.max(queued);
            if asked > to {
                break;
            }
            self.report_until(asked);
            self.deferred = false;
            let pacing = self.state.lock().pace(self.ns(asked));
            match pacing.map(|(index, pacing)| {
                assert_eq!(index, 0, "one window: its oldest frame is the queue's");
                pacing
            }) {
                Some(Pacing::Show(at_ns)) => {
                    self.queued_at.pop_front();
                    let mut inner = self.state.lock();
                    let att = Arc::clone(&inner.queue[0].att);
                    let seq = inner.queue[0].seq;
                    inner.commit(&att, seq);
                    let frame = inner.take_at(0).expect("a queued frame");
                    drop(inner);
                    let drawable_at = self.screen.next_drawable(frame.seq, asked);
                    self.holding = Some((frame, self.instant(at_ns), drawable_at));
                }
                Some(Pacing::Discard) => {
                    self.queued_at.pop_front();
                    let mut inner = self.state.lock();
                    let frame = inner.queue.pop_front().expect("a queued frame");
                    inner.free(&frame.att, frame.slot);
                    drop(inner);
                    self.dropped.push((frame.seq, "drop-paced"));
                    self.idle_from = asked;
                }
                Some(Pacing::Defer(until_ns)) => {
                    assert!(until_ns > self.ns(asked), "a wait ends later");
                    self.idle_from = self.instant(until_ns);
                    self.deferred = true;
                }
                None => break,
            }
        }
        let before = self.copies.len();
        self.copies.retain(|&completes| completes > to);
        for _ in self.copies.len()..before {
            self.state.copy_completed();
        }
    }

    /// The presenter's claim at `at` for frame `seq` with tick `tick`, and its queueing.
    fn claim(&mut self, seq: u64, tick: Instant, clock: PresentClock, at: Instant) {
        self.advance(at);
        let tick_ns = self.ns(tick);
        let claimed = {
            let mut inner = self.state.lock();
            self.most_queued = self.most_queued.max(inner.queue.len());
            let claimed = inner.claim_slot(&self.att);
            if let Ok((slot, _)) = claimed {
                let mut frame = frame_at(&self.att, seq, slot, tick, clock);
                frame.tick_ns = tick_ns;
                inner.queue.push_back(frame);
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
                // A newer frame queued ends a wait the pacer asked for.
                if self.deferred {
                    self.idle_from = self.idle_from.min(at);
                }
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
    let mut run = Run::new(att, display, copy, start);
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
/// After the first seconds, in which a later tick tried and missed leaves
/// at most one refresh without a new frame, no refresh goes without one
/// and no frame is dropped; the latency varies by less than a refresh over
/// the rest of the minute, and at most two frames wait in the ring.
#[test]
fn a_clock_above_the_panel_rate_fills_every_refresh_at_a_steady_latency() {
    let start = Instant::now();
    let refresh = Duration::from_secs_f64(1.0 / f64::from(PANEL_HZ));
    let settled = start + Duration::from_secs(5);
    for (rate, hwnd) in [(240_000_000, 0x70), (144_000_000, 0x71)] {
        for eighths in 0..8 {
            let run = run_clock(hwnd, clock_at(rate), Display::at(start, eighths), 60, start);
            let label = format!("{rate} uHz, panel phase {eighths}/8");
            let tried =
                refreshes_without_a_frame(&run.shown, refresh, start + Duration::from_secs(1));
            assert!(tried.len() <= 1, "{label}: {tried:?}");
            assert_eq!(
                refreshes_without_a_frame(&run.shown, refresh, settled),
                [],
                "{label}"
            );
            assert!(run.shown.len() > 7_190, "{label}: {}", run.shown.len());
            let late_drops: Vec<_> = run
                .dropped
                .iter()
                .filter(|(seq, _)| *seq >= 5 * u64::from(rate / 1_000_000))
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

/// A clock that outruns the panel drains the backlog a stall leaves.
///
/// The rate rule lets one frame through per refresh and the show thread
/// shows one per refresh, so a backlog would stay for good: the display's
/// reports show it, and one frame is dropped. 240 on 120 runs at most
/// a refresh behind the earliest refresh each tick allows, the same for
/// every frame; within 200 ms of a 50 ms stall it runs as it did before, at
/// every phase of the panel, and no frame is dropped after that. The
/// frames the stall holds up do not move the rule's bookings.
#[test]
fn after_a_stall_a_clock_above_the_panel_rate_drains_its_backlog() {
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
            .filter(|frame| frame.1 >= start + Duration::from_secs(5) && frame.2 < from)
            .map(|frame| run.screen.behind(clock, frame.1, frame.2))
            .collect();
        let Some(&steady) = before.first() else {
            panic!("panel phase {eighths}/8: no frame before the stall");
        };
        let at = |late: &[Duration]| {
            late.iter()
                .all(|late| late.abs_diff(steady) < Duration::from_micros(1))
        };
        assert!(
            steady < refresh * 2 && at(&before),
            "panel phase {eighths}/8: {before:?}"
        );
        assert!(at(&behind), "panel phase {eighths}/8: {behind:?}");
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

/// 119.98218 on 120 drops nothing once settled: a phase crossing shows a frame for two refreshes.
///
/// The clock gives the panel one frame less than it has refreshes every
/// 56 seconds, so one refresh per crossing has no new frame; nothing else
/// is lost after the first second, in which the window's pacer learns the
/// display and drains what it finds queued (two frames at most; a new
/// pacer does so each time a window joins the clock), and the latency
/// stays in its settled range. A copy that
/// completes behind the next frame's draws changes nothing: its slot was
/// free at its commit.
#[test]
fn a_clock_just_below_the_panel_rate_drops_nothing_at_a_phase_crossing() {
    let start = Instant::now();
    let refresh = Duration::from_secs_f64(1.0 / f64::from(PANEL_HZ));
    for (copy, hwnd) in [(FAST_COPY, 0x72), (SLOW_COPY, 0x79)] {
        let clock = clock_at(119_982_180);
        let run = run_clock_with(hwnd, clock, Display::at(start, 3), 130, start, copy);
        assert!(
            run.dropped
                .iter()
                .all(|&(seq, outcome)| seq < 120 && outcome == "drop-paced"),
            "{copy:?}: {:?}",
            run.dropped
        );
        assert!(run.dropped.len() <= 2, "{copy:?}: {:?}", run.dropped);
        let settled = start + Duration::from_secs(1);
        let crossings = refreshes_without_a_frame(&run.shown, refresh, settled);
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
/// newest frames, the older ones giving way at each claim or dropped by the
/// window's pacer as it drains what the display left queued, so the next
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
            .all(|(_, outcome)| matches!(*outcome, "drop-overtaken" | "drop-paced")),
        "{:?}",
        run.dropped
    );
    let (run, behind, back_after) = after_a_stall(0x74, 59_940_000, outage);
    assert_eq!(behind.len(), 3, "{behind:?}");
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
            .all(|(_, outcome)| matches!(*outcome, "drop-overtaken" | "drop-paced")),
        "{:?}",
        run.dropped
    );
}

/// The 119.98218 Hz trace around its phase crossing: `seq`, tick and drawable time, in us.
///
/// From a `present=trace` log of a 119.98218 Hz clock on a 120 Hz panel,
/// ticks less 2081644900000. The drawable time is the commit the `shown`
/// line logs: the tick plus 4 ms less `lead_us`, or the tick plus `late_us`
/// when the lead was 0. Seq 1739 waited 8.1 ms for its drawable and was
/// shown a refresh late, 1741 waited 16.5 ms, and 1741 to 1743 were taken
/// with lead 0, 8.1 to 8.3 ms after their ticks. 1744 logged no drawable.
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

/// Replay the trace with each copy completing `copy` after its commit.
///
/// The logged drawables are handed out in order: from 1744 on each frame
/// gets the one the frame after it got, as if 1744 were shown in the
/// drawable 1745 got. 1744's claim comes before any of those, so it finds
/// the ring as the trace left it.
fn replay(hwnd: u64, copy: Duration) -> Run<Script> {
    let start = Instant::now();
    let at = |us: u64| start + Duration::from_micros(us);
    let drawables = TRACE.iter().filter_map(|&(_, _, drawable)| drawable);
    let script = TRACE
        .iter()
        .zip(drawables)
        .map(|(&(seq, _, _), drawable)| (seq, at(drawable)))
        .collect();
    let (view, att) = window(hwnd);
    let mut run = Run::new(att, Script(script), copy, start);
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

/// The traced crossing replayed drops nothing: a slot is free at its copy's commit.
///
/// At 1744's claim 1743 waits for its drawable and the copies of 1742 and
/// 1741, committed 0.2 and 8.5 ms before, have not completed. Their slots
/// are free from the commit, so 1744 takes 1742's with copies of 1, 10 or
/// 15 ms, and the backlog stays: 1744 to 1746 are committed a refresh after
/// their ticks, so each is shown a refresh late. A slot held to its copy's
/// completion would leave 1744 none (`drop-full`).
#[test]
fn the_traced_phase_crossing_replayed_drops_nothing() {
    let traced: Vec<u64> = TRACE.iter().map(|&(seq, _, _)| seq).collect();
    let refresh = Duration::from_secs_f64(1.0 / f64::from(PANEL_HZ));
    let copies = [FAST_COPY, SLOW_COPY, Duration::from_millis(15)];
    for (copy, hwnd) in copies.into_iter().zip(0x76..) {
        let run = replay(hwnd, copy);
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

/// A clock at the panel's rate, or within the rate rule's tolerance above it, drains a backlog.
///
/// The rate rule counts such a clock as the display's rate and drops none
/// of its ticks, so nothing in order would ever drain a refresh the display
/// lost; the window's pacer finds the frames landing a refresh late and
/// drops one. From two seconds after the stall every frame is shown on the
/// refresh it is shown on in the same run without the stall, at every phase
/// of the panel. The clock drifts across the panel's refreshes on its own,
/// so the run without the stall is the measure, not a fixed latency.
#[test]
fn after_a_stall_a_clock_at_the_panel_rate_drains_the_backlog() {
    for (eighths, rate) in
        (0..8).flat_map(|eighths| [(eighths, 120_000_000), (eighths, 120_005_000)])
    {
        let clock = clock_at(rate);
        assert!(
            clock.outrun_refresh().is_none(),
            "the rate rule thins {rate}"
        );
        let start = Instant::now();
        let from = start + Duration::from_secs(5);
        let past = from + Duration::from_secs(2);
        let shown_after = |stall: bool, hwnd: u64| {
            let mut display = Display::at(start, eighths);
            if stall {
                display.stall = Some((from, from + Duration::from_millis(50)));
            }
            let run = run_clock(hwnd, clock, display, 20, start);
            run.shown
                .iter()
                .filter(|frame| frame.1 >= past)
                .map(|frame| (frame.1, frame.2))
                .collect::<Vec<_>>()
        };
        let calm = shown_after(false, 0x7b);
        let stalled = shown_after(true, 0x7c);
        assert!(
            stalled.len() > 1_500,
            "{rate} uHz, panel phase {eighths}/8: {}",
            stalled.len()
        );
        let late: Vec<_> = stalled
            .iter()
            .filter(|frame| !calm.contains(frame))
            .collect();
        assert_eq!(
            late,
            [] as [&(Instant, Instant); 0],
            "{rate} uHz, panel phase {eighths}/8"
        );
    }
}

/// The shown frames' intervals after `from`, in whole refreshes of `refresh`.
fn intervals_in_refreshes(
    shown: &[(u64, Instant, Instant)],
    refresh: Duration,
    from: Instant,
) -> Vec<u32> {
    shown
        .windows(2)
        .filter(|pair| pair[0].2 >= from)
        .map(|pair| {
            let gap = (pair[1].2 - pair[0].2).as_secs_f64() / refresh.as_secs_f64();
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a gap of a few refreshes"
            )]
            let whole = gap.round() as u32;
            whole
        })
        .collect()
}

/// A clock below the panel's rate shows its frames in its own cadence, none off the pattern.
///
/// 50 on 120 shows a frame for two or three refreshes, five frames in every
/// twelve refreshes. 59.94 on 120 shows each for two, and for three once per
/// refresh of drift, every 500 frames (8.3 s); 60 on 120 for two, always.
/// Nothing is dropped, at every phase of the panel.
#[test]
fn a_clock_below_the_panel_rate_keeps_its_cadence() {
    let refresh = Duration::from_secs_f64(1.0 / f64::from(PANEL_HZ));
    for eighths in 0..8 {
        let start = Instant::now();
        let settled = start + Duration::from_secs(1);
        let run = run_clock(
            0x80,
            clock_at(50_000_000),
            Display::at(start, eighths),
            60,
            start,
        );
        let label = format!("50 Hz, panel phase {eighths}/8");
        let intervals = intervals_in_refreshes(&run.shown, refresh, settled);
        assert!(intervals.len() > 2_900, "{label}: {}", intervals.len());
        assert!(intervals.iter().all(|&n| n == 2 || n == 3), "{label}");
        assert!(
            intervals
                .windows(5)
                .all(|five| five.iter().sum::<u32>() == 12),
            "{label}"
        );
        assert_eq!(run.dropped, [], "{label}");

        let run = run_clock(
            0x81,
            clock_at(59_940_000),
            Display::at(start, eighths),
            60,
            start,
        );
        let label = format!("59.94 Hz, panel phase {eighths}/8");
        let intervals = intervals_in_refreshes(&run.shown, refresh, settled);
        assert!(intervals.len() > 3_400, "{label}: {}", intervals.len());
        let threes = intervals.iter().filter(|&&n| n == 3).count();
        assert!(intervals.iter().all(|&n| n == 2 || n == 3), "{label}");
        assert!((6..=8).contains(&threes), "{label}: {threes}");
        assert!(intervals.windows(2).all(|pair| pair != [3, 3]), "{label}");
        assert_eq!(run.dropped, [], "{label}");

        let run = run_clock(
            0x82,
            clock_at(60_000_000),
            Display::at(start, eighths),
            60,
            start,
        );
        let label = format!("60 Hz, panel phase {eighths}/8");
        let intervals = intervals_in_refreshes(&run.shown, refresh, settled);
        assert!(intervals.len() > 3_500, "{label}: {}", intervals.len());
        assert!(intervals.iter().all(|&n| n == 2), "{label}");
        assert_eq!(run.dropped, [], "{label}");
    }
}

/// A thinned clock's frames show the latest tick that makes each refresh as the panel drifts.
///
/// 120 on a 60 Hz panel keeps one tick of two, and the panel's refreshes
/// drift against the rule's bookings: 119.982 (a Lightning Model's clock)
/// on a panel at 60.0024, 120 on one at 60.0085, and on a 59.94 TV. Over
/// two minutes at every phase, a later tick tried in the first seconds
/// leaves at most one refresh without a new frame; after them none goes
/// without one, the frames are shown within a clock period of each other's
/// latency, and on average within a refresh and a clock period of the
/// compositor's. A clock slower than twice the panel's rate keeps the tick
/// between now and then, a half step in place of a frame shown twice.
#[test]
fn a_thinned_clock_keeps_the_tick_that_makes_each_refresh() {
    let start = Instant::now();
    for (rate, panel_micro_hz, reported) in [
        (119_982_000, 60_002_400, 60_000_000),
        (120_000_000, 60_008_500, 60_000_000),
        (120_000_000, 59_940_000, 59_940_000),
    ] {
        let clock = PresentClock {
            rate_micro_hz: rate,
            display_micro_hz: reported,
        };
        let refresh = Duration::from_secs_f64(1e6 / f64::from(panel_micro_hz));
        let bound = COMPOSITOR_LATENCY + refresh + Duration::from_nanos(period_ns(clock));
        for eighths in 0..8 {
            let mut display = Display::at(start, 0);
            display.refresh = refresh;
            display.first_vsync = start
                .checked_sub(Duration::from_secs(1))
                .expect("the test started a second after boot")
                + refresh * eighths / 8;
            let run = run_clock(0x7c, clock, display, 120, start);
            let label = format!("{rate} uHz on {panel_micro_hz}, panel phase {eighths}/8");
            let settled = start + Duration::from_secs(5);
            let shown: Vec<Duration> = run
                .shown
                .iter()
                .filter(|frame| frame.2 >= settled)
                .map(|frame| frame.2 - frame.1)
                .collect();
            let mean =
                shown.iter().sum::<Duration>() / u32::try_from(shown.len()).expect("fits u32");
            assert!(mean < bound, "{label}: {mean:?} on average");
            let tried = refreshes_without_a_frame(&run.shown, refresh, start);
            assert!(tried.len() <= 1, "{label}: {tried:?}");
            let empty = refreshes_without_a_frame(&run.shown, refresh, settled);
            assert_eq!(empty, [], "{label}");
            let least = shown.iter().min().copied().unwrap_or_default();
            let most = shown.iter().max().copied().unwrap_or_default();
            assert!(
                most.saturating_sub(least)
                    < Duration::from_nanos(period_ns(clock)) + Duration::from_micros(1_500),
                "{label}: {least:?} to {most:?}"
            );
        }
    }
}
