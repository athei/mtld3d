//! Reentrant per-device lock behind `D3DCREATE_MULTITHREADED`.
//!
//! An application that creates its device with the flag may call the device
//! and every object it created from any thread. Each COM entry point then
//! holds this lock for its duration: one owner thread at a time, re-entered
//! freely by that thread (`Reset` applies state through the setters an
//! application calls, a child `Release` reaches the device's own release),
//! released when the outermost entry returns. The threads the device owns
//! (encoder, submit, prewarm, log) never take it: none of them calls back
//! into the device, so a thread holding the lock while it waits on them
//! cannot form a cycle.
//!
//! A release frees the lock and wakes one waiter, and whichever thread comes
//! first takes it, usually the one that just left: two threads that share a
//! device would otherwise switch at every call. A waiter that nobody woke for
//! `CLAIM_AFTER`, or that keeps being woken and finds the lock taken or claimed
//! each time, ends that. It claims the next turn, and a thread that finds the
//! lock free but claimed waits as well, for up to `CLAIM_AFTER`, so the one that
//! just left does not take it again. Which of several waiters that claim comes
//! first is open; the others claim the turn after it.
//!
//! A sleep of `CLAIM_AFTER` can end late. It takes about 1.5 ms, and tens of
//! milliseconds in a process the system runs in the background, where the
//! releases of the other thread end one sleep after the other before it times
//! out. A waiter therefore counts the wakes it lost, and looks at the clock at
//! every `WAKES_PER_LOOK`th of them: it claims at the first look that comes
//! `CLAIM_AFTER` or more after its first one, and after `LOST_WAKES` in any
//! case. Next to holds that long the claim comes at the second look at the
//! latest, `2 * WAKES_PER_LOOK` lost wakes after the wait began.
//!
//! It does not look at every wake: it would do so under the mutex that every
//! call on the device takes, and that costs two threads which contend for the
//! lock a part of their calls.
//!
//! A claim lasts for one turn, and a waiter renews it each time it finds the
//! lock taken. One the application terminates while it waits leaves at most
//! one claim behind, which costs the next thread `CLAIM_AFTER` once. It also
//! stays in the count of waiters, so every later release makes a wake call,
//! needed or not. A thread terminated while it holds the lock keeps it, as it
//! would keep a Win32 critical section.
//!
//! A thread that has waited two seconds for one holder logs who holds the lock
//! and since which entry point, once per hold, so the log of a freeze names
//! both sides. A D3D8 call enters through one function of `d3d9.dll`, so its
//! hold names that function and not the D3D8 entry point. Only a thread that
//! has to wait anyway sets a timeout.
//!
//! The `Mutex` guards the owner and depth for the few instructions
//! of a state update, never across an entry point's body, so no panic can
//! poison it while it matters; waiters block on a `Condvar` and are woken by
//! the release that empties the lock.

use core::fmt;
use std::{
    panic::Location,
    sync::{Condvar, Mutex, MutexGuard, PoisonError},
    thread::ThreadId,
    time::{Duration, Instant},
};

/// How long a thread sleeps before it claims the next turn, and how long a claim is honoured.
///
/// Far above what a call holds the lock for, so two threads that share a
/// device do not switch at every call, and far below a frame.
const CLAIM_AFTER: Duration = Duration::from_millis(1);

/// How many wakes a thread loses to another before it claims the next turn.
///
/// Next to a thread that makes one short call after the other no sleep lasts
/// [`CLAIM_AFTER`]. The looks at the clock end that wait too; the count ends it
/// sooner where the wakes come less than about 10 us apart.
const LOST_WAKES: u32 = 100;

/// How many wakes a thread loses between two looks at the clock.
const WAKES_PER_LOOK: u32 = 10;

/// How long a thread waits for one holder before it logs that.
///
/// Far above a frame, but no proof of a freeze: a display mode change waits up
/// to two seconds for each window that answers no message, and a flush waits for
/// the GPU without a limit, so a `Reset` that ends well can reach it.
const LONG_WAIT: Duration = Duration::from_secs(2);

/// Reentrant lock: an owner thread plus a depth.
pub struct ApiLock {
    holder: Mutex<Holder>,
    released: Condvar,
}

/// Who holds the lock and how many times they entered it.
struct Holder {
    owner: Option<ThreadId>,
    depth: u32,
    /// Where the owner took the lock; that of the last owner while nobody holds it.
    entered_at: Option<&'static Location<'static>>,
    /// Counts the times the lock was taken, so a waiter knows one hold from the next.
    hold: u32,
    /// The hold a waiter has logged as long.
    reported: Option<u32>,
    /// Work to run once the lock is released; see [`ApiLock::after_leave`].
    after: Vec<AfterLeave>,
    /// The threads that wait.
    waiting: u32,
    /// Whether a thread that has waited long enough is to have the next turn.
    ///
    /// Set for as long as such a thread sleeps, so a release that finds it
    /// unset has none of them to wake.
    claimed: bool,
}

impl Holder {
    /// Begin `thread`'s hold of the lock, which nobody holds; this is the turn a claim was for.
    const fn begin(&mut self, thread: ThreadId, at: &'static Location<'static>) {
        self.owner = Some(thread);
        self.depth = 1;
        self.entered_at = Some(at);
        self.hold = self.hold.wrapping_add(1);
        self.claimed = false;
    }

    /// Who has held the lock since `hold` began, the first time a waiter asks about that hold.
    ///
    /// `None` when the lock is free or another hold has begun since.
    fn report_long(&mut self, hold: u32) -> Option<LongHold> {
        let owner = self.owner?;
        if self.hold != hold || self.reported == Some(hold) {
            return None;
        }
        self.reported = Some(hold);
        Some(LongHold {
            owner,
            entered_at: self.entered_at,
        })
    }
}

/// A hold a waiter reports, as its log line names it.
struct LongHold {
    owner: ThreadId,
    entered_at: Option<&'static Location<'static>>,
}

impl fmt::Display for LongHold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} holds it", self.owner)?;
        if let Some(entered_at) = self.entered_at {
            write!(f, " since the call that entered at {entered_at}")?;
        }
        f.write_str("; a display mode change or a flush can take this long; logged once per hold")
    }
}

/// One call [`ApiLock::after_leave`] put off, and the address it is for.
struct AfterLeave {
    run: fn(usize),
    on: usize,
}

impl ApiLock {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            holder: Mutex::new(Holder {
                owner: None,
                depth: 0,
                entered_at: None,
                hold: 0,
                reported: None,
                after: Vec::new(),
                waiting: 0,
                claimed: false,
            }),
            released: Condvar::new(),
        }
    }

    /// Take the lock for the calling thread, or deepen it if the thread holds it already.
    ///
    /// Blocks while another thread holds it, for as long as the module's
    /// documentation says. The guard releases one level on drop; a thread that
    /// entered three times deep releases on its third.
    ///
    /// # Safety
    /// `self` must outlive the returned guard: the guard releases through a
    /// raw pointer when dropped.
    #[track_caller]
    pub unsafe fn enter(&self) -> ApiGuard {
        let thread = std::thread::current().id();
        let at = Location::caller();
        let mut holder = self.holder.lock().unwrap_or_else(PoisonError::into_inner);
        match holder.owner {
            Some(owner) if owner == thread => holder.depth += 1,
            None if !holder.claimed => holder.begin(thread, at),
            _ => holder = self.wait_for_turn(holder, thread, at, CLAIM_AFTER, Instant::now),
        }
        drop(holder);
        ApiGuard { lock: self }
    }

    /// Wait until `thread` holds the lock.
    ///
    /// Until it sleeps for `sleep` unwoken, finds two of its looks at the clock
    /// `now` that far apart, or has lost [`LOST_WAKES`], it takes the lock only
    /// when it finds it free and unclaimed. From then on it takes it whenever it
    /// is free, and claims the next turn each time it is not.
    ///
    /// Not inlined: [`Self::enter`] is part of every entry point of a device
    /// with a lock, and almost none of those calls has to wait.
    #[cold]
    #[inline(never)]
    fn wait_for_turn<'a>(
        &'a self,
        mut holder: MutexGuard<'a, Holder>,
        thread: ThreadId,
        at: &'static Location<'static>,
        sleep: Duration,
        now: impl Fn() -> Instant,
    ) -> MutexGuard<'a, Holder> {
        let mut lost: u32 = 0;
        let mut first_look = None;
        holder.waiting += 1;
        while (holder.owner.is_some() || holder.claimed) && lost < LOST_WAKES {
            let (woken, waited) = self
                .released
                .wait_timeout(holder, sleep)
                .unwrap_or_else(PoisonError::into_inner);
            holder = woken;
            if waited.timed_out() {
                break;
            }
            lost += 1;
            if lost.is_multiple_of(WAKES_PER_LOOK) {
                let look = now();
                if look.duration_since(*first_look.get_or_insert(look)) >= sleep {
                    break;
                }
            }
        }
        while holder.owner.is_some() {
            holder.claimed = true;
            holder = self.wait_for_release(holder, LONG_WAIT);
        }
        holder.waiting -= 1;
        holder.begin(thread, at);
        holder
    }

    /// Wait for a release, or for `limit`, after which a hold that lasted all of it is logged.
    ///
    /// The caller checks the owner again either way. The mutex is given up
    /// for the log line, so the holder can leave meanwhile.
    fn wait_for_release<'a>(
        &'a self,
        holder: MutexGuard<'a, Holder>,
        limit: Duration,
    ) -> MutexGuard<'a, Holder> {
        let hold = holder.hold;
        let (mut holder, waited) = self
            .released
            .wait_timeout(holder, limit)
            .unwrap_or_else(PoisonError::into_inner);
        if !waited.timed_out() {
            return holder;
        }
        let Some(long) = holder.report_long(hold) else {
            return holder;
        };
        drop(holder);
        log::warn!(
            target: crate::LOG_TARGET,
            "{:?} has waited {limit:?} for the device's lock; {long}",
            std::thread::current().id(),
        );
        self.holder.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Where the calling thread took the lock, or `None` when it does not hold it.
    ///
    /// The outermost entry however often the thread entered since: the entry
    /// point the application called, not one that call runs inside. The
    /// location is that of the `enter` call, or of the caller of a
    /// `#[track_caller]` function around it.
    #[must_use]
    pub fn entry(&self) -> Option<&'static Location<'static>> {
        let holder = self.holder.lock().unwrap_or_else(PoisonError::into_inner);
        let held = holder.owner == Some(std::thread::current().id());
        held.then_some(holder.entered_at).flatten()
    }

    /// Run `run(on)` on the thread that next releases the lock, right after it did.
    ///
    /// For work an entry point finds to do on another device, whose own lock
    /// it needs: taken inside this one, the two locks could be waited for in
    /// both orders.
    pub fn after_leave(&self, run: fn(usize), on: usize) {
        self.holder
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .after
            .push(AfterLeave { run, on });
    }

    /// Release one level; at depth zero the lock is free.
    ///
    /// A claimed one wakes every waiter, since one that may not take it
    /// yet would use up a single wake.
    ///
    /// Not inlined: every entry point drops a guard, also on a device without
    /// a lock, and as part of the drop this would save its registers ahead of
    /// the null test there.
    #[inline(never)]
    fn leave(&self) {
        let mut holder = self.holder.lock().unwrap_or_else(PoisonError::into_inner);
        holder.depth -= 1;
        if holder.depth == 0 {
            let after = core::mem::take(&mut holder.after);
            holder.owner = None;
            let (waiting, claimed) = (holder.waiting, holder.claimed);
            drop(holder);
            if claimed {
                self.released.notify_all();
            } else if waiting != 0 {
                self.released.notify_one();
            }
            for work in after {
                (work.run)(work.on);
            }
        }
    }
}

impl Default for ApiLock {
    fn default() -> Self {
        Self::new()
    }
}

/// Releases one level of its lock on drop; `NOOP` for a device without the flag.
///
/// Holds a raw pointer rather than a reference so a thunk can go on to take
/// exclusive borrows of the objects the lock protects.
#[must_use = "bind to `_api`; `let _ = ...` releases the lock at once"]
pub struct ApiGuard {
    lock: *const ApiLock,
}

impl ApiGuard {
    /// The guard of a device that has no lock: dropping it does nothing.
    pub const NOOP: Self = Self {
        lock: core::ptr::null(),
    };

    /// Give the guard up without leaving, as the lock it holds; null for [`Self::NOOP`].
    ///
    /// For a caller in another image that holds the lock across a call
    /// boundary as an opaque value and hands it back to [`Self::from_raw`].
    #[must_use]
    pub const fn into_raw(self) -> *const ApiLock {
        let lock = self.lock;
        core::mem::forget(self);
        lock
    }

    /// The guard [`Self::into_raw`] gave up, which leaves its lock on drop.
    ///
    /// # Safety
    /// `lock` came from [`Self::into_raw`] on this thread, and is turned back
    /// into a guard once.
    pub const unsafe fn from_raw(lock: *const ApiLock) -> Self {
        Self { lock }
    }
}

impl Drop for ApiGuard {
    #[inline]
    fn drop(&mut self) {
        if self.lock.is_null() {
            return;
        }
        // SAFETY: `enter` requires its lock to outlive the guard, so a non-null
        // pointer names a lock that is still live.
        unsafe { (*self.lock).leave() };
    }
}

#[cfg(test)]
mod tests;
