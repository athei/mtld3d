//! Frame pacing under a present clock: which clocked frames the display shows, and when.
//!
//! `Present` returns on the clock's ticks, so nothing here paces the game:
//! each frame names the earliest time it is shown ([`FrameSchedule`]). This
//! module makes every choice the show thread makes for those frames and
//! nothing else: it reads no clock, touches no Metal object and keeps no
//! atomics. The show thread hands it a window's frames waiting
//! ([`WaitingFrames`]), the time and the display's refresh, and reports when
//! each frame it showed reached the screen; [`PresentPacer::next`] says what
//! to do, and [`window`] puts that behind the show thread's loop.
//!
//! A display that shows frames on a grid of refreshes takes frames from one
//! clock to another, as a UART's receiver does: it follows the grid's ticks
//! from the times frames were shown, gives each frame the tick its own time
//! makes, with hysteresis, and hands it a time half a tick before that tick,
//! as far from either edge as it can be. A fixed display's tick
//! is its refresh; a `ProMotion` panel's is its 240 Hz clock, two ticks to a
//! refresh at the least. Each tick goes to the newest frame that can make
//! it, so a backlog the display leaves (a refresh it lost, a stall) is
//! drained rather than shown a refresh late for good.
//!
//! A display with no grid, one that starts a refresh for each frame, needs
//! none of this: each frame is presented at its own time, and an older one
//! gives way once a newer one is due. So is every frame until the display
//! has shown one, and every frame on an adaptive display whose frames are
//! seen off the ticks.
//!
//! A frame is shown a fixed headroom after its tick, room for its GPU work,
//! or the same headroom after its `Present` when that came later. The
//! headroom is fixed at [`HEADROOM_NS`], no more than the clock's queue,
//! `queue frames` periods, where a frame would be shown after the next ones.
//! Too little and frames finish after their time, so the display drops or
//! holds them; too much only adds latency. A fixed time keeps the latency on
//! screen the same from the first frame to the last, where a game's own
//! timing offset can absorb it.

use crate::metal::command::PRESENT_LOG_TARGET;

#[cfg(test)]
mod sim;
pub mod thinned;
mod ticks;
pub mod window;

/// The headroom: 6.25 ms after the tick.
///
/// Three quarters of a 120 Hz period and three eighths of a 60 Hz one. All
/// but the rarest frames of a game that keeps to either rate finish inside
/// it, those rendered at 1920x1080 included, and a frame shown a fraction
/// of a refresh after its tick adds little latency.
pub const HEADROOM_NS: u64 = 6_250_000;

/// How long before a refresh's last moment the show thread commits a frame it held for it.
///
/// Room for the show thread's wake, its drawable and its present's GPU work;
/// never more than a third of a refresh.
const COMMIT_MARGIN_NS: u64 = 1_500_000;

/// Frames committed and not yet reported shown that the pacer follows.
const FOLLOWED: usize = 8;

/// How long frames keep their ticks at a raised latency before the floor is tried, not composited.
///
/// Each try that fails doubles it, up to [`PROBE_WAIT_MAX_NS`]: a window
/// the compositor keeps pays for each try, more and more rarely.
const PROBE_WAIT_NS: u64 = 2_000_000_000;

/// The longest wait between tries at the floor.
const PROBE_WAIT_MAX_NS: u64 = 64_000_000_000;

/// Frames on their ticks after a try at the floor that keep it.
const PROBE_HOLDS: u32 = 8;

/// Frames late in a row after a try at the floor that end it.
///
/// A compositor still there makes every frame late. A panel that holds
/// frames a tick by its own choice holds every other one, and two in a row
/// where the frame the try drops moves its pattern.
const PROBE_FAILS: u32 = 4;

/// How the window reaches the display, as the system reports it.
///
/// Not told the window is composited, the pacer tries for itself whether a raised latency
/// still holds ([`Probe`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Compositing {
    Unknown,
    Direct,
    Composited,
}

/// A try at the latency floor while no report says the compositor keeps the window.
///
/// A raised latency stays raised once what raised it is gone, as frames
/// handed for the later tick land on it. Unless told the compositor keeps
/// the window, the pacer goes back to the floor once frames have been on
/// their ticks for a while: if the cause is gone they keep to the sooner
/// tick, and if not they come late and the raised latency is put back. With
/// no report, that cause is most often the compositor; on a window told
/// direct it is the window's own lateness, as a second lost refresh soon
/// after a drain or a frame heavy on the GPU makes it.
struct Probe {
    /// When the floor is next tried (0: not set).
    at_ns: u64,
    /// How long after a latency change or a failed try the floor is tried.
    wait_ns: u64,
    /// The try under way: the latency and floor before it.
    trying: Option<(u64, u64)>,
    /// Frames of the try on their ticks so far.
    held: u32,
    /// Frames of the try late in a row.
    late: u32,
}

impl Probe {
    const NEW: Self = Self {
        at_ns: 0,
        wait_ns: PROBE_WAIT_NS,
        trying: None,
        held: 0,
        late: 0,
    };
}

/// A `ProMotion` panel's tick: its refreshes fall on a 240 Hz clock, two ticks apart at least.
///
/// Apple lists `ProMotion`'s frame intervals as 8, 12, 16, 20, 25 and 33 ms
/// (120, 80, 60, 48, 40 and 30 Hz): whole ticks of 4.17 ms. A frame a hair
/// late for a refresh is shown a tick later, not a refresh later, and the
/// panel's refreshes after it follow from there: every gap between frames a
/// `MacBook Pro`'s panel was seen to show is a whole number of ticks.
const PROMOTION_TICK_NS: u64 = 4_166_667;

/// The grid an adaptive display of fastest refresh `refresh_ns` may show frames on.
///
/// A `ProMotion` panel's tick, where the refresh is a whole number of them,
/// two or more (to a percent): its fastest refresh is two, and a host may name
/// a display mode's rate instead (60 Hz, four). Any other adaptive display's
/// refresh: it has no finer grid, and one that starts a refresh for each frame
/// is found to have none at all.
const fn adaptive_grid(refresh_ns: u64) -> u64 {
    let ticks = (refresh_ns + PROMOTION_TICK_NS / 2) / PROMOTION_TICK_NS;
    if ticks >= 2 && refresh_ns.abs_diff(ticks * PROMOTION_TICK_NS) <= refresh_ns / 100 {
        refresh_ns / ticks
    } else {
        refresh_ns
    }
}

/// The fastest refresh of an adaptive display told a refresh of `refresh_ns`.
///
/// A `ProMotion` panel's is two ticks whatever rate a host names (a 60 Hz
/// display mode is four): a frame a tick late is shown a tick later, not a
/// named refresh later, and a frame half that refresh after the last can be
/// shown. Any other display's is the refresh it is told.
const fn fastest_refresh(refresh_ns: u64, adaptive: bool) -> u64 {
    let tick = adaptive_grid(refresh_ns);
    if adaptive && tick < refresh_ns {
        2 * tick
    } else {
        refresh_ns
    }
}

/// The headroom a frame of a clock of `period_ns` is given: [`HEADROOM_NS`], at most a period.
///
/// A frame shown more than a period after its tick would be shown after the next.
#[must_use]
pub const fn headroom_ns(period_ns: u64) -> u64 {
    let headroom = if HEADROOM_NS < period_ns {
        HEADROOM_NS
    } else {
        period_ns
    };
    if headroom == 0 { 1 } else { headroom }
}

/// [`COMMIT_MARGIN_NS`], at most a third of a refresh.
const fn commit_margin(refresh_ns: u64) -> u64 {
    if COMMIT_MARGIN_NS < refresh_ns / 3 {
        COMMIT_MARGIN_NS
    } else {
        refresh_ns / 3
    }
}

/// When a clocked frame can be shown, its tick, and the period of the clock that named it.
///
/// All on the host clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameSchedule {
    /// The earliest the frame is shown: the headroom after its tick.
    ///
    /// Once the pacer presents the frame, the time handed to
    /// `presentDrawable atTime:`, never earlier.
    pub at_ns: u64,
    /// The tick its `Present` returned on.
    pub tick: u64,
    pub period_ns: u64,
    /// The headroom its time was given ([`headroom_ns`]).
    pub headroom_ns: u64,
}

impl FrameSchedule {
    /// No frame: a place in an array not yet filled.
    pub const NONE: Self = Self {
        at_ns: 0,
        tick: 0,
        period_ns: 0,
        headroom_ns: 0,
    };

    /// When the frame of `tick_ns` on a clock of `period_ns` can be shown.
    ///
    /// Its tick plus [`headroom_ns`].
    #[must_use]
    pub const fn for_frame(tick_ns: u64, period_ns: u64) -> Self {
        let headroom = headroom_ns(period_ns);
        Self {
            at_ns: tick_ns + headroom,
            tick: tick_ns,
            period_ns,
            headroom_ns: headroom,
        }
    }

    /// The earliest time the next frame of the same clock can be shown at, at `now_ns`.
    ///
    /// Its tick is at least a period after this one's, and its `Present`
    /// comes no sooner than now; either way it takes a headroom more.
    const fn next_at(self, now_ns: u64) -> u64 {
        let tick = self.tick.saturating_add(self.period_ns);
        let from = if tick > now_ns { tick } else { now_ns };
        from.saturating_add(self.headroom_ns)
    }
}

/// The frames waiting for the show thread, oldest first, as the pacer reads and drops them.
///
/// The window pacer's view of the show thread's queue implements it
/// ([`window`]), one window's frames at a time; the pacer never holds a
/// frame, so the queue stays the show thread's and nothing is allocated.
pub trait WaitingFrames {
    /// How many frames are waiting.
    fn count(&self) -> usize;

    /// The `index`th oldest frame's sequence and schedule.
    fn frame(&self, index: usize) -> (u64, FrameSchedule);

    /// Give the `index`th oldest frame a new time.
    fn retime(&mut self, index: usize, schedule: FrameSchedule);

    /// Drop the `index`th oldest frame unpresented.
    ///
    /// A newer one takes its refresh, or would be held past its own behind it.
    fn drop_frame(&mut self, index: usize);
}

/// What the show thread does next.
pub enum Next {
    /// Commit the oldest waiting frame, at the time its schedule now names.
    Present(Present),
    /// Commit nothing before `until_ns`, unless a new frame comes to take the oldest's refresh.
    Wait { until_ns: u64 },
    /// No frame waits.
    Idle,
}

/// The frame the show thread commits: the oldest waiting, at its time.
pub struct Present {
    pub seq: u64,
    pub schedule: FrameSchedule,
    /// The tick it is meant for (0: presented at its own time).
    expect_ns: u64,
}

/// What a committed frame's presented handler reports back ([`PresentPacer::shown`]).
pub struct Watch {
    seq: u64,
}

bitflags::bitflags! {
    /// What a [`PresentPacer`] knows of the display, and owes it.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct PacerFlags: u8 {
        /// The display can vary its rate.
        const ADAPTIVE = 1 << 0;
        /// A frame was seen on an adaptive panel's finer ticks between its refreshes.
        const FINE_SURE = 1 << 1;
        /// The display holds a frame more than it was given ticks for: the next tick goes empty.
        const DRAIN = 1 << 2;
    }
}

/// The pacing of one window's clocked frames on one device.
///
/// It keeps the display's ticks and the frames it follows.
///
/// One per window on each device, kept on the clock's state and asked by
/// the show thread under its lock, which the presented handlers of
/// committed frames take briefly to report when the display showed them.
pub struct PresentPacer {
    /// The display's fastest refresh, as last told (0: unknown).
    refresh_ns: u64,
    /// What it knows of the display, and owes it ([`PacerFlags`]).
    flags: PacerFlags,
    /// The refresh the host named.
    told_ns: u64,
    /// Frames in a row meant between an adaptive panel's refreshes and shown a tick late.
    odd_late: u32,
    /// The tick of the grid the display shows frames on.
    ///
    /// 0: none, and frames are presented at their own times.
    tick_ns: u64,
    /// The schedule on the grid, once a frame has been seen on it.
    ticks: ticks::Ticks,
    /// Frames committed and not yet reported shown, oldest first.
    followed: [Followed; FOLLOWED],
    /// The first of `followed` in use.
    head: usize,
    /// How many of `followed` are in use.
    len: usize,
    /// When the display last showed a frame (0: none yet).
    last_shown_ns: u64,
    /// The tick the last frame committed was given (0: none, or presented at its own time).
    last_target_ns: u64,
    /// The time the last frame committed was handed (0: none).
    last_at_ns: u64,
    /// The tick a drain leaves without a frame (0: none).
    skip_ns: u64,
    /// The last frame committed.
    last_seq: u64,
    /// The first frame committed after the schedule last resynced.
    ///
    /// Frames before it were aimed by the schedule it changed.
    settle_seq: u64,
    /// The oldest frame waiting when the pacer last looked, and when it first saw it.
    seen: (u64, u64),
    /// How the window reaches the display, as last told.
    path: Compositing,
    /// The last path told other than [`Compositing::Unknown`].
    ///
    /// A locked screen reads as unknown between two known paths.
    known_path: Compositing,
    /// Tries at the latency floor while no report says the compositor keeps the window.
    probe: Probe,
    /// Events for the present log ([`Self::take_events`]).
    events: Vec<String>,
}

/// A committed frame the pacer follows until the display shows it.
struct Followed {
    seq: u64,
    /// The tick it was given (0: presented at its own time).
    expect_ns: u64,
    /// The tick the display shows it on, as the frames before it leave it: its own, or later.
    due_ns: u64,
    /// The time it was handed.
    at_ns: u64,
}

impl Followed {
    const EMPTY: Self = Self {
        seq: 0,
        expect_ns: 0,
        due_ns: 0,
        at_ns: 0,
    };
}

impl PresentPacer {
    /// A pacer that has seen no frame.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            refresh_ns: 0,
            flags: PacerFlags::empty(),
            told_ns: 0,
            odd_late: 0,
            tick_ns: 0,
            ticks: ticks::Ticks::NONE,
            followed: [const { Followed::EMPTY }; FOLLOWED],
            head: 0,
            len: 0,
            last_shown_ns: 0,
            last_target_ns: 0,
            last_at_ns: 0,
            skip_ns: 0,
            last_seq: 0,
            settle_seq: 0,
            seen: (0, 0),
            path: Compositing::Unknown,
            known_path: Compositing::Unknown,
            probe: Probe::NEW,
            events: Vec::new(),
        }
    }

    /// The events since the last call, oldest first, for the present log.
    pub fn take_events(&mut self) -> Vec<String> {
        core::mem::take(&mut self.events)
    }

    /// Note an event for the log; past 256 waiting, the newest are lost.
    ///
    /// Formatted only when the present log is on: nothing is allocated
    /// under the clock's lock otherwise.
    fn note(&mut self, event: core::fmt::Arguments<'_>) {
        if self.events.len() < 256
            && log::log_enabled!(target: PRESENT_LOG_TARGET, log::Level::Debug)
        {
            self.events.push(event.to_string());
        }
    }

    /// What the show thread does next with the frames waiting, at `now_ns`.
    ///
    /// The display refreshes every `refresh_ns` at its fastest (0: unknown),
    /// and slower too if `adaptive`; `path` is how the window reaches it.
    ///
    /// Drops the frames the display has no refresh for, and names the
    /// oldest left to commit, or a time to wait for.
    pub fn next(
        &mut self,
        frames: &mut impl WaitingFrames,
        now_ns: u64,
        refresh_ns: u64,
        adaptive: bool,
        path: Compositing,
    ) -> Next {
        self.set_refresh(fastest_refresh(refresh_ns, adaptive), refresh_ns, adaptive);
        self.follow_path(path);
        if frames.count() == 0 {
            return Next::Idle;
        }
        let (oldest, _) = frames.frame(0);
        if self.seen.0 != oldest || self.seen.1 == 0 {
            self.seen = (oldest, now_ns);
        }
        if !self.ticks.known() {
            return self.present_now(frames, now_ns);
        }
        self.next_ticked(frames, now_ns)
    }

    /// The newest frame due when the display can next show one, at its own time.
    ///
    /// The display shows no frame sooner than its fastest refresh after the
    /// last: a frame due before then waits for it, and gives way to a newer
    /// one due by then (frames catching up after a stall).
    fn present_now(&self, frames: &mut impl WaitingFrames, now_ns: u64) -> Next {
        let free_ns = if self.last_at_ns == 0 {
            0
        } else {
            self.last_at_ns + self.refresh_ns
        };
        let by = now_ns.max(free_ns);
        while frames.count() > 1 && frames.frame(1).1.at_ns <= by {
            frames.drop_frame(0);
        }
        if frames.count() == 0 {
            return Next::Idle;
        }
        let (seq, schedule) = frames.frame(0);
        let commit = free_ns.saturating_sub(commit_margin(self.refresh_ns));
        if now_ns < commit && schedule.at_ns < free_ns {
            return Next::Wait { until_ns: commit };
        }
        let schedule = if schedule.at_ns < free_ns {
            let schedule = FrameSchedule {
                at_ns: free_ns,
                ..schedule
            };
            frames.retime(0, schedule);
            schedule
        } else {
            schedule
        };
        Next::Present(Present {
            seq,
            schedule,
            expect_ns: 0,
        })
    }

    /// [`Self::next`] on a grid of ticks ([`ticks`]).
    ///
    /// Each frame is meant for a tick chosen by its own time, and handed a
    /// time half a tick before it. A frame the next waiting one could take
    /// the tick from gives way to it, and one the frame before holds past
    /// the band of leads gives way to the next, so the frames after it come
    /// at a lead the band allows.
    fn next_ticked(&mut self, frames: &mut impl WaitingFrames, now_ns: u64) -> Next {
        if frames.count() == 0 {
            return Next::Idle;
        }
        let refresh = self.refresh_ns;
        let soonest = now_ns + commit_margin(refresh);
        let busy = self.busy_ns();
        let (tick, _) = self.ticks.parts();
        let not_before = if busy == 0 { 0 } else { self.free_after(busy) };
        // Each tick goes to the newest frame that can make it: the oldest
        // gives way while the next could be shown on the tick it would take,
        // behind the frames before, or sooner.
        while frames.count() > 1 {
            let first = self
                .ticks
                .target(frames.frame(0).1.at_ns, soonest)
                .max(not_before);
            if self.ticks.target(frames.frame(1).1.at_ns, soonest) > first {
                break;
            }
            frames.drop_frame(0);
        }
        // A queue may end its reading at a drop, to be asked again.
        if frames.count() == 0 {
            return Next::Idle;
        }
        let (seq, schedule) = frames.frame(0);
        let own = schedule.at_ns;
        let chosen = self.ticks.target(own, soonest);
        let target = chosen.max(not_before);
        // A drain leaves the next tick without a frame, so the display shows
        // the one it holds on it: every frame meant for it is dropped, and the
        // frames after keep their own ticks.
        if self.flags.contains(PacerFlags::DRAIN) {
            self.flags.remove(PacerFlags::DRAIN);
            self.skip_ns = target;
        }
        if self.skip_ns != 0 {
            if target <= self.skip_ns {
                frames.drop_frame(0);
                return self.next_ticked(frames, now_ns);
            }
            self.skip_ns = 0;
        }
        // The first tick a frame of the latency thought makes.
        let slot = self.ticks.up(own + self.ticks.latency());
        if target > chosen && self.ticks.behind(own, target) && target > slot + tick {
            // Held past the band by the frames before (a frame shown late, or
            // a clock a hair faster than the display's), more than a tick past
            // its slot: the next frame takes its place, once it comes or its
            // own time passes, and those after come at a lead the band allows.
            // Within a tick of its slot it keeps the later tick, a tick of
            // latency, where giving way shows a frame twice.
            if frames.count() > 1 {
                self.note(format_args!(
                    "tick slip #{seq}: lead {} us past the band, gives way",
                    (target - own) / 1000
                ));
                frames.drop_frame(0);
                return self.next_ticked(frames, now_ns);
            }
            let next = schedule.next_at(0);
            if now_ns < next {
                return Next::Wait { until_ns: next };
            }
        }
        // A frame not yet here that could take this tick: hold the frame for
        // it, so the newer is shown if it comes (a clock faster than the
        // display, or a game catching up after a stall).
        if frames.count() == 1 {
            // (The tick it had when first seen: one chosen afresh as time
            // passes moves on, and the frame would wait for good.)
            let first = self
                .ticks
                .target(own, self.seen.1 + commit_margin(refresh))
                .max(not_before);
            let deadline = ticks::Ticks::deadline(first, commit_margin(refresh));
            // Until the next frame's own time, as it was when this one came:
            // one not there by then is not coming soon (a stall, or the
            // last). One already past it then is a game catching up, and
            // comes any moment.
            let next_own = schedule.next_at(self.seen.1);
            let until = if next_own > self.seen.1 {
                deadline.min(next_own)
            } else {
                deadline
            };
            if now_ns < until && self.ticks.target(next_own, soonest) <= target {
                return Next::Wait { until_ns: until };
            }
        }
        let (_, lead_before) = self.ticks.parts();
        self.ticks.keep(own, target);
        let (_, lead) = self.ticks.parts();
        if lead.abs_diff(lead_before) >= tick / 2 {
            self.note(format_args!(
                "tick lead #{seq}: {} -> {} us",
                lead_before / 1000,
                lead / 1000
            ));
        }
        let at_ns = self.ticks.request(target).max(own);
        let schedule = FrameSchedule { at_ns, ..schedule };
        frames.retime(0, schedule);
        Next::Present(Present {
            seq,
            schedule,
            expect_ns: target,
        })
    }

    /// The show thread committed `present`.
    ///
    /// `Some` when its presented handler is to report when the display
    /// showed it ([`Self::shown`]): a frame on a display of known rate.
    pub const fn committed(&mut self, present: &Present) -> Option<Watch> {
        if self.refresh_ns == 0 {
            return None;
        }
        if self.len == FOLLOWED {
            self.forget_oldest();
        }
        self.last_target_ns = present.expect_ns;
        self.last_at_ns = present.schedule.at_ns;
        self.last_seq = present.seq;
        let slot = (self.head + self.len) % FOLLOWED;
        self.followed[slot] = Followed {
            seq: present.seq,
            expect_ns: present.expect_ns,
            due_ns: present.expect_ns,
            at_ns: present.schedule.at_ns,
        };
        self.len += 1;
        Some(Watch { seq: present.seq })
    }

    /// The display showed the frame `watch` follows at `shown_ns` (`presentedTime`; 0: never).
    ///
    /// Its GPU work was done at `ready_ns` (0: unknown).
    pub fn shown(&mut self, watch: &Watch, shown_ns: u64, ready_ns: u64) {
        let Some(frame) = self.take_followed(watch.seq) else {
            return;
        };
        if shown_ns == 0 {
            return;
        }
        let previous_ns = self.last_shown_ns;
        self.last_shown_ns = shown_ns;
        self.follow_ticks(&frame, previous_ns, shown_ns, ready_ns);
        self.queue_behind(shown_ns);
    }

    /// The first tick the display can show a frame on after one at `busy_ns`.
    ///
    /// It shows the frames it is given in order, one a refresh, and none can
    /// be taken back.
    const fn free_after(&self, busy_ns: u64) -> u64 {
        let (tick, _) = self.ticks.parts();
        self.ticks.up(busy_ns + self.refresh_ns - tick / 4)
    }

    /// The frames committed and not yet shown queue behind one shown at `shown_ns`.
    ///
    /// Each is due on its own tick, or on the first the one before leaves
    /// free where that is later: a frame shown late moves every one behind
    /// it. A frame shown late on the tick it was due is late by the queue.
    ///
    /// The next frame committed is still given a tick by the last one's own
    /// ([`Self::busy_ns`]), not by where the queue leaves that one: frames
    /// landing behind a queue are what show it is there, and it is drained.
    fn queue_behind(&mut self, shown_ns: u64) {
        if !self.ticks.known() {
            return;
        }
        let mut free = shown_ns;
        for k in 0..self.len {
            let slot = (self.head + k) % FOLLOWED;
            let expect = self.followed[slot].expect_ns;
            if expect == 0 {
                continue;
            }
            let after = self.free_after(free);
            free = if after > expect { after } else { expect };
            self.followed[slot].due_ns = free;
        }
    }

    /// The ticks follow a frame shown at `shown_ns`, the one before at `previous_ns`.
    ///
    /// Its GPU work was done at `ready_ns` (0: unknown).
    ///
    /// The first frame shown places them. A frame aimed half a tick before
    /// its tick lands on it whatever error of under half a tick the latency
    /// thought has. Frames in a row on the wrong tick resync the schedule
    /// ([`ticks::Ticks::landed`]): a queue is drained by a tick without a
    /// frame, and lateness a drain did not end moves the latency thought half
    /// a tick. Frames committed before a resync do not vote on the next.
    ///
    /// [`ticks::OFF_TICKS_LIMIT`] in a row shown off the ticks show an
    /// adaptive display that refreshes between them: a `ProMotion` panel's
    /// 240 Hz clock is tried, and off that, frames are presented at their own
    /// times, for good. On a fixed display they show its ticks moved, and
    /// the next report places them again.
    fn follow_ticks(&mut self, frame: &Followed, previous_ns: u64, shown_ns: u64, ready_ns: u64) {
        let grid = self.tick_ns;
        if grid == 0 {
            return;
        }
        if !self.ticks.known() {
            self.ticks = ticks::Ticks::new(grid, shown_ns);
            if self.known_path == Compositing::Composited {
                self.ticks.mark_floor();
            }
            return;
        }
        if self.ticks.observe(shown_ns) {
            if !self.flags.contains(PacerFlags::ADAPTIVE) {
                // A fixed display refreshes on its ticks, but their phase
                // moved: another display of the same rate, a mode set at it,
                // or a wake from sleep. The next report places them again.
                self.note(format_args!(
                    "off ticks #{}: {} frames in a row; placed again",
                    frame.seq,
                    ticks::OFF_TICKS_LIMIT
                ));
                self.ticks = ticks::Ticks::NONE;
                self.settle_seq = self.last_seq + 1;
                return;
            }
            // An adaptive panel that shows frames between its refreshes:
            // a `ProMotion` panel's finer clock, then none.
            let finer = adaptive_grid(self.told_ns);
            self.tick_ns = if finer < grid { finer } else { 0 };
            self.flags.insert(PacerFlags::FINE_SURE);
            self.note(format_args!(
                "off ticks #{}: {} frames in a row; tick {} us",
                frame.seq,
                ticks::OFF_TICKS_LIMIT,
                self.tick_ns / 1000
            ));
            self.ticks = ticks::Ticks::NONE;
            return;
        }
        if frame.expect_ns == 0 {
            return;
        }
        let late = shown_ns >= frame.expect_ns + grid / 2;
        // Queued: shown on the tick the frames before left it, or a whole
        // refresh or more past its own, further than any latency under one
        // carries it.
        let queued = shown_ns < frame.due_ns + grid / 2
            || shown_ns >= frame.expect_ns + self.refresh_ns + grid / 2;
        // Its GPU work done into its tick's last half: late by it, not the latency.
        let gpu_late = ready_ns + grid / 2 > frame.expect_ns;
        let how = if late && queued {
            ticks::Landed::Queued
        } else if late && gpu_late {
            ticks::Landed::OnTick
        } else if late {
            ticks::Landed::Late
        } else if shown_ns + grid / 2 <= frame.expect_ns {
            ticks::Landed::Early
        } else {
            ticks::Landed::OnTick
        };
        if self.coarse_grid(
            frame,
            previous_ns,
            shown_ns,
            matches!(how, ticks::Landed::Late),
        ) {
            return;
        }
        // Frames committed before the last resync were aimed by the schedule
        // it changed: what they landed on says nothing of the new one.
        if frame.seq < self.settle_seq {
            return;
        }
        if self.follow_probe(frame, &how, shown_ns) {
            return;
        }
        let latency_before = self.ticks.latency();
        let resync = self
            .ticks
            .landed(&how, shown_ns.saturating_sub(frame.at_ns), gpu_late);
        if !matches!(resync, ticks::Resync::None) {
            self.settle_seq = self.last_seq + 1;
            self.probe.at_ns = shown_ns + self.probe.wait_ns;
        }
        match resync {
            ticks::Resync::None => {}
            ticks::Resync::Latency => self.note(format_args!(
                "tick resync #{}: latency {} us -> {} us",
                frame.seq,
                latency_before / 1000,
                self.ticks.latency() / 1000
            )),
            ticks::Resync::LatencyAndDrain => {
                self.note(format_args!(
                    "tick resync #{}: latency {} us -> {} us, and a frame queued",
                    frame.seq,
                    latency_before / 1000,
                    self.ticks.latency() / 1000
                ));
                self.flags.insert(PacerFlags::DRAIN);
            }
            ticks::Resync::Drain => {
                // The display holds a frame more than it was given ticks for
                // (a refresh it lost, or frames it took slower than they
                // came): the next tick goes without a frame, and the display
                // shows the one it holds on its tick.
                self.note(format_args!("tick drain #{}: a frame queued", frame.seq));
                self.flags.insert(PacerFlags::DRAIN);
            }
        }
    }

    /// The window reaches the display by `path`: the floor is marked, or gone back to.
    ///
    /// A change is read between known paths: an unknown one between them
    /// (a locked screen) changes nothing.
    fn follow_path(&mut self, path: Compositing) {
        self.path = path;
        let was = self.known_path;
        if path == Compositing::Unknown || path == was {
            return;
        }
        self.known_path = path;
        self.probe = Probe::NEW;
        if path == Compositing::Composited && self.ticks.known() {
            self.ticks.mark_floor();
        }
        if was == Compositing::Composited && path == Compositing::Direct {
            self.lower_to_floor("direct again");
        }
    }

    /// The latency thought goes back to its floor, if it was raised; whether it was.
    ///
    /// The next frame's sooner tick is the oldest's, which then gives way:
    /// a frame is dropped, as any latency taken off drops one.
    fn lower_to_floor(&mut self, why: &str) -> bool {
        let Some(floor) = self.ticks.floor().filter(|_| self.ticks.known()) else {
            return false;
        };
        let before = self.ticks.latency();
        self.ticks.lower_to_floor();
        self.settle_seq = self.last_seq + 1;
        self.note(format_args!(
            "tick floor: {why}, latency {} us -> {} us",
            before / 1000,
            floor / 1000
        ));
        true
    }

    /// A try at the latency floor, not told the window is composited ([`Probe`]).
    ///
    /// Answers whether it took `frame`'s report.
    ///
    /// Started once frames have kept their ticks for the wait at a raised
    /// latency. Frames of the try on their ticks [`PROBE_HOLDS`] times keep
    /// the floor; [`PROBE_FAILS`] late in a row put the raised latency
    /// back, without a drain, and double the wait.
    fn follow_probe(&mut self, frame: &Followed, how: &ticks::Landed, shown_ns: u64) -> bool {
        if self.path == Compositing::Composited {
            return false;
        }
        let late = matches!(how, ticks::Landed::Late | ticks::Landed::Queued);
        if let Some((latency, floor)) = self.probe.trying {
            if !late {
                self.probe.late = 0;
                self.probe.held += 1;
                if self.probe.held >= PROBE_HOLDS {
                    self.probe.trying = None;
                    self.probe.wait_ns = PROBE_WAIT_NS;
                    self.probe.at_ns = shown_ns + self.probe.wait_ns;
                    self.note(format_args!("tick floor: try held #{}", frame.seq));
                }
                return false;
            }
            self.probe.held = 0;
            self.probe.late += 1;
            if self.probe.late >= PROBE_FAILS {
                self.ticks.restore(latency, floor);
                self.settle_seq = self.last_seq + 1;
                self.probe.trying = None;
                self.probe.wait_ns = (self.probe.wait_ns * 2).min(PROBE_WAIT_MAX_NS);
                self.probe.at_ns = shown_ns + self.probe.wait_ns;
                self.note(format_args!(
                    "tick floor: try failed #{}, latency back to {} us; next in {} s",
                    frame.seq,
                    latency / 1000,
                    self.probe.wait_ns / 1_000_000_000
                ));
            }
            return true;
        }
        let Some(floor) = self.ticks.floor() else {
            return false;
        };
        // Timed from the last change to the schedule (a resync restarts
        // it): a frame a panel holds a tick by its own choice changes nothing.
        if self.probe.at_ns == 0 {
            self.probe.at_ns = shown_ns + self.probe.wait_ns;
            return false;
        }
        if shown_ns < self.probe.at_ns || !matches!(how, ticks::Landed::OnTick) {
            return false;
        }
        let latency = self.ticks.latency();
        if self.lower_to_floor("trying it") {
            self.probe.trying = Some((latency, floor));
            self.probe.held = 0;
            self.probe.late = 0;
        }
        true
    }

    /// Whether an adaptive panel on finer ticks refreshes on every other one only.
    ///
    /// As one held at its rate does.
    ///
    /// Such a panel shows no two frames an odd number of ticks apart, and a
    /// frame meant for such a tick a tick later: [`ticks::VOTES`] of those in
    /// a row, with no frame ever seen an odd number of ticks after the one
    /// before, make its refresh the tick. One frame seen so proves the finer
    /// ticks, as a `ProMotion` panel's.
    fn coarse_grid(
        &mut self,
        frame: &Followed,
        previous_ns: u64,
        shown_ns: u64,
        late: bool,
    ) -> bool {
        let grid = self.tick_ns;
        if !self.flags.contains(PacerFlags::ADAPTIVE)
            || grid >= self.refresh_ns
            || self.flags.contains(PacerFlags::FINE_SURE)
            || previous_ns == 0
        {
            return false;
        }
        let apart = |t: u64| (t.saturating_sub(previous_ns) + grid / 2) / grid;
        if apart(shown_ns) % 2 == 1 {
            self.flags.insert(PacerFlags::FINE_SURE);
            self.odd_late = 0;
            return false;
        }
        if !late || apart(frame.expect_ns) % 2 == 0 || apart(shown_ns) != apart(frame.expect_ns) + 1
        {
            return false;
        }
        self.odd_late += 1;
        if self.odd_late < ticks::VOTES {
            return true;
        }
        self.note(format_args!(
            "coarse ticks #{}: frames meant between refreshes shown a tick late; tick {} us",
            frame.seq,
            self.refresh_ns / 1000
        ));
        self.tick_ns = self.refresh_ns;
        self.ticks = ticks::Ticks::NONE;
        true
    }

    /// When the display is busy until: the tick of the last frame committed, or the last shown.
    ///
    /// The display shows the frames it is given in order, one a refresh, and
    /// none can be taken back: a frame is given a tick a refresh after it.
    const fn busy_ns(&self) -> u64 {
        if self.last_target_ns > self.last_shown_ns {
            self.last_target_ns
        } else {
            self.last_shown_ns
        }
    }

    /// A display of another refresh starts again.
    ///
    /// `fastest_ns` is its fastest refresh, `told_ns` the one the host named.
    /// Its tick is its fastest refresh, until frames are seen off it
    /// ([`Self::follow_ticks`]).
    fn set_refresh(&mut self, fastest_ns: u64, told_ns: u64, adaptive: bool) {
        if fastest_ns == self.refresh_ns && adaptive == self.flags.contains(PacerFlags::ADAPTIVE) {
            return;
        }
        self.refresh_ns = fastest_ns;
        self.flags.set(PacerFlags::ADAPTIVE, adaptive);
        // An adaptive panel on no `ProMotion` clock starts a refresh for
        // each frame: its frames are presented at their own times.
        self.tick_ns = if !adaptive {
            fastest_ns
        } else if adaptive_grid(told_ns) < told_ns {
            adaptive_grid(told_ns)
        } else {
            0
        };
        self.told_ns = told_ns;
        self.flags.remove(PacerFlags::FINE_SURE);
        self.odd_late = 0;
        self.ticks = ticks::Ticks::NONE;
        self.last_shown_ns = 0;
        self.last_target_ns = 0;
        self.last_at_ns = 0;
        for k in 0..self.len {
            self.followed[(self.head + k) % FOLLOWED].expect_ns = 0;
        }
    }

    /// Take frame `seq` off the frames followed, with every older one whose report never came.
    const fn take_followed(&mut self, seq: u64) -> Option<Followed> {
        while self.len > 0 {
            let head = &mut self.followed[self.head];
            if head.seq > seq {
                return None;
            }
            let frame = core::mem::replace(head, Followed::EMPTY);
            self.head = (self.head + 1) % FOLLOWED;
            self.len -= 1;
            if frame.seq == seq {
                return Some(frame);
            }
        }
        None
    }

    /// Stop following the oldest frame: more were committed than are followed.
    const fn forget_oldest(&mut self) {
        self.followed[self.head] = Followed::EMPTY;
        self.head = (self.head + 1) % FOLLOWED;
        self.len -= 1;
    }
}

#[cfg(test)]
mod tests;
