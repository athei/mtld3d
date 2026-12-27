//! The reentrant lock's contract: the owner re-enters, everyone else waits until depth zero.
//!
//! Every lock here lives on the test's stack and every guard is dropped before
//! the lock goes out of scope, which is the lifetime `enter` asks for; the
//! scoped threads join before that as well.

use core::cell::UnsafeCell;
use std::{
    panic::Location,
    sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    thread,
    time::{Duration, Instant},
};

use super::{ApiGuard, ApiLock, CLAIM_AFTER};

/// How long a thread of a test may wait for another before the test counts as stuck.
const PATIENCE: Duration = Duration::from_secs(20);

fn depth(lock: &ApiLock) -> u32 {
    lock.holder.lock().expect("holder mutex").depth
}

fn is_held(lock: &ApiLock) -> bool {
    lock.holder.lock().expect("holder mutex").owner.is_some()
}

#[test]
fn reenters_on_the_owner_thread() {
    let lock = ApiLock::new();
    // SAFETY: every guard drops before `lock` does.
    let outer = unsafe { lock.enter() };
    // SAFETY: as above.
    let middle = unsafe { lock.enter() };
    // SAFETY: as above.
    let inner = unsafe { lock.enter() };
    assert_eq!(depth(&lock), 3);
    drop(inner);
    assert_eq!(depth(&lock), 2);
    assert!(is_held(&lock));
    drop(middle);
    drop(outer);
    assert_eq!(depth(&lock), 0);
    assert!(!is_held(&lock));
}

/// Enter `lock` for the caller, the way an entry point's helper does.
#[track_caller]
fn enter_for_caller(lock: &ApiLock) -> ApiGuard {
    // SAFETY: every test drops its guards before its lock.
    unsafe { lock.enter() }
}

#[test]
fn a_nested_entry_names_the_outermost_one() {
    let lock = ApiLock::new();
    let line = |entry: Option<&'static Location<'static>>| entry.map(Location::line);
    assert_eq!(line(lock.entry()), None, "nobody holds the lock");
    let (outer, entered_on) = (enter_for_caller(&lock), line!());
    assert_eq!(line(lock.entry()), Some(entered_on), "entered once");
    let middle = enter_for_caller(&lock);
    let inner = enter_for_caller(&lock);
    assert_eq!(line(lock.entry()), Some(entered_on));
    thread::scope(|scope| {
        let other = scope.spawn(|| line(lock.entry()));
        let seen = other.join().expect("the other thread panicked");
        assert_eq!(seen, None, "another thread is inside no entry of its own");
    });
    drop(inner);
    drop(middle);
    drop(outer);
    assert_eq!(line(lock.entry()), None, "given up");
}

#[test]
fn excludes_a_second_thread() {
    let lock = ApiLock::new();
    let hold = Duration::from_millis(50);
    thread::scope(|scope| {
        // SAFETY: dropped below, inside the scope, before `lock` goes away.
        let guard = unsafe { lock.enter() };
        let started = Instant::now();
        let other = scope.spawn(|| {
            // SAFETY: the guard drops inside this scope, before `lock` does.
            let _guard = unsafe { lock.enter() };
            Instant::now()
        });
        thread::sleep(hold);
        let released = Instant::now();
        drop(guard);
        let acquired = other.join().expect("the other thread panicked");
        assert!(
            acquired >= released,
            "the second thread got in {:?} after the owner took the lock, before it released",
            acquired - started
        );
    });
}

#[test]
fn a_long_hold_is_reported_once_and_the_next_one_again() {
    let lock = ApiLock::new();
    let report = |hold: u32| {
        let long = lock.holder.lock().expect("holder mutex").report_long(hold);
        long.map(|long| long.to_string())
    };
    let current = || lock.holder.lock().expect("holder mutex").hold;
    let (guard, entered_on) = (enter_for_caller(&lock), line!());
    let first = current();
    let line = report(first).expect("nobody reported this hold");
    let owner = thread::current().id();
    assert!(line.starts_with(&format!("{owner:?} holds it")), "{line}");
    assert!(line.contains(&format!("tests.rs:{entered_on}:")), "{line}");
    assert_eq!(report(first), None, "a second waiter on the same hold");
    drop(guard);
    assert_eq!(report(first), None, "nobody holds the lock");
    let guard = enter_for_caller(&lock);
    let second = current();
    assert_ne!(first, second, "taking the lock again is another hold");
    assert_eq!(report(first), None, "the hold the waiter saw has ended");
    assert!(report(second).is_some());
    drop(guard);
}

#[test]
fn a_waiter_that_reported_a_hold_still_gets_the_lock() {
    let lock = ApiLock::new();
    let limit = Duration::from_millis(10);
    thread::scope(|scope| {
        // SAFETY: dropped below, inside the scope, before `lock` goes away.
        let guard = unsafe { lock.enter() };
        let other = scope.spawn(|| {
            let mut holder = lock.holder.lock().expect("holder mutex");
            while holder.owner.is_some() {
                holder = lock.wait_for_release(holder, limit);
            }
            holder.reported == Some(holder.hold)
        });
        let deadline = Instant::now() + Duration::from_secs(10);
        while lock.holder.lock().expect("holder mutex").reported.is_none()
            && Instant::now() < deadline
        {
            thread::sleep(limit);
        }
        drop(guard);
        let reported = other.join().expect("the other thread panicked");
        assert!(
            reported,
            "the hold outlasted the limit and was not reported"
        );
    });
}

#[test]
fn releases_at_depth_zero_not_before() {
    let lock = ApiLock::new();
    let acquired = AtomicBool::new(false);
    thread::scope(|scope| {
        // SAFETY: both guards drop inside the scope, before `lock` does.
        let outer = unsafe { lock.enter() };
        // SAFETY: as above.
        let inner = unsafe { lock.enter() };
        let other = scope.spawn(|| {
            // SAFETY: the guard drops inside this scope, before `lock` does.
            let _guard = unsafe { lock.enter() };
            acquired.store(true, Ordering::Release);
        });
        drop(inner);
        thread::sleep(Duration::from_millis(50));
        assert!(
            !acquired.load(Ordering::Acquire),
            "the other thread got in while the owner still held one level"
        );
        drop(outer);
        other.join().expect("the other thread panicked");
        assert!(acquired.load(Ordering::Acquire));
    });
}

#[test]
fn work_put_off_runs_once_after_the_outermost_release() {
    /// The lock the work looks at, and how often it ran with that lock free.
    static PROBED: ApiLock = ApiLock::new();
    static RAN_UNLOCKED: AtomicUsize = AtomicUsize::new(0);
    fn probe(on: usize) {
        if !is_held(&PROBED) {
            RAN_UNLOCKED.fetch_add(on, Ordering::AcqRel);
        }
    }

    // SAFETY: the lock is a static, which outlives every guard.
    let outer = unsafe { PROBED.enter() };
    // SAFETY: as above.
    let inner = unsafe { PROBED.enter() };
    PROBED.after_leave(probe, 1);
    PROBED.after_leave(probe, 10);
    drop(inner);
    assert_eq!(
        RAN_UNLOCKED.load(Ordering::Acquire),
        0,
        "nothing runs while a level is held"
    );
    drop(outer);
    assert_eq!(RAN_UNLOCKED.load(Ordering::Acquire), 11);
    // SAFETY: as above.
    drop(unsafe { PROBED.enter() });
    assert_eq!(
        RAN_UNLOCKED.load(Ordering::Acquire),
        11,
        "the next release has nothing left to run"
    );
}

#[test]
fn noop_guard_touches_nothing() {
    let lock = ApiLock::new();
    // SAFETY: dropped below, before `lock`.
    let guard = unsafe { lock.enter() };
    drop(ApiGuard::NOOP);
    assert_eq!(
        depth(&lock),
        1,
        "a no-op guard does not release a real level"
    );
    drop(guard);
    drop(ApiGuard::NOOP);
    assert!(!is_held(&lock));
}

#[test]
fn a_raw_guard_holds_its_level_until_taken_back() {
    let lock = ApiLock::new();
    // SAFETY: the guard, raw or not, drops below, before `lock`.
    let raw = unsafe { lock.enter() }.into_raw();
    assert_eq!(
        raw, &raw const lock,
        "the raw guard names the lock it holds"
    );
    assert_eq!(depth(&lock), 1, "giving the guard up does not leave");
    // SAFETY: `raw` came from `into_raw` on this thread and is taken back once.
    drop(unsafe { ApiGuard::from_raw(raw) });
    assert!(!is_held(&lock));
    assert!(ApiGuard::NOOP.into_raw().is_null());
}

/// A counter with no synchronisation of its own; the lock is what keeps its sum exact.
struct Counter(UnsafeCell<u64>);

// SAFETY: every access happens under an `ApiLock` guard, which admits one
// thread at a time.
unsafe impl Sync for Counter {}

impl Counter {
    /// Add one, under the lock the caller holds.
    fn bump(&self) {
        // SAFETY: the caller holds the lock, so this is the only access.
        unsafe { *self.0.get() += 1 };
    }

    /// The sum, once every thread that bumped it has joined.
    fn total(&self) -> u64 {
        // SAFETY: the caller joined every thread; nothing else touches it.
        unsafe { *self.0.get() }
    }
}

#[test]
fn many_threads_count_to_n() {
    const THREADS: u64 = 8;
    const INCREMENTS: u64 = 1000;
    let lock = ApiLock::new();
    let counter = Counter(UnsafeCell::new(0));
    thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                for _ in 0..INCREMENTS {
                    // SAFETY: the guard drops at the end of the iteration,
                    // inside the scope, before `lock` does.
                    let _guard = unsafe { lock.enter() };
                    counter.bump();
                }
            });
        }
    });
    assert_eq!(counter.total(), THREADS * INCREMENTS);
}

/// Wait until a thread has claimed the turn after the caller's hold of `lock`.
fn wait_for_claim(lock: &ApiLock) {
    let start = Instant::now();
    while !lock.holder.lock().expect("holder mutex").claimed {
        assert!(start.elapsed() < PATIENCE, "nobody claimed the next turn");
        thread::sleep(CLAIM_AFTER);
    }
}

/// Assert that nobody holds `lock`, waits for it or has claimed it.
fn assert_idle(lock: &ApiLock) {
    let holder = lock.holder.lock().expect("holder mutex");
    assert_eq!(holder.owner, None);
    assert_eq!((holder.waiting, holder.claimed), (0, false));
}

/// A thread that leaves only to enter again does not keep the lock from one that waits.
///
/// Every turn starts inside a new hold of the busy thread, which lasts longer
/// than a waiter waits before its claim, so a turn takes about one hold. The limit
/// leaves room for a waiter the system runs late. The busy thread stops there,
/// so a lock that gives no turns fails the test and does not hang it.
#[test]
fn a_waiter_gets_a_turn_next_to_a_thread_that_never_pauses() {
    const TURNS: u32 = 20;
    const LIMIT: u32 = 5 * TURNS;
    const HOLD: Duration = Duration::from_millis(5);
    let lock = ApiLock::new();
    let done = AtomicBool::new(false);
    let holds = AtomicU32::new(0);
    thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Acquire) && holds.load(Ordering::Acquire) < LIMIT {
                let _guard = enter_for_caller(&lock);
                let start = Instant::now();
                holds.fetch_add(1, Ordering::Release);
                while start.elapsed() < HOLD {
                    core::hint::spin_loop();
                }
            }
        });
        for _ in 0..TURNS {
            let before = holds.load(Ordering::Acquire);
            while before < LIMIT && holds.load(Ordering::Acquire) == before {
                thread::yield_now();
            }
            drop(enter_for_caller(&lock));
        }
        done.store(true, Ordering::Release);
    });
    let holds = holds.into_inner();
    assert!(holds < LIMIT, "{TURNS} turns took {holds} holds or more");
}

/// A waiter that is woken all the time claims a turn too, though no sleep of it times out.
///
/// Its sleeps last an hour, so only the count of its wakes can lead to the claim.
#[test]
fn a_waiter_that_loses_every_wake_claims_the_next_turn() {
    const SLEEP: Duration = Duration::from_secs(3600);
    let lock = ApiLock::new();
    thread::scope(|scope| {
        let guard = enter_for_caller(&lock);
        let other = scope.spawn(|| {
            let holder = lock.holder.lock().expect("holder mutex");
            let thread = thread::current().id();
            drop(lock.wait_for_turn(holder, thread, Location::caller(), SLEEP));
            lock.leave();
        });
        let start = Instant::now();
        while !lock.holder.lock().expect("holder mutex").claimed && start.elapsed() < PATIENCE {
            lock.released.notify_all();
            thread::yield_now();
        }
        let claimed = lock.holder.lock().expect("holder mutex").claimed;
        drop(guard);
        other.join().expect("the other thread panicked");
        assert!(claimed, "nobody claimed the next turn");
    });
    assert_idle(&lock);
}

/// A thread terminated while it waits leaves its claim and its count behind.
///
/// The next thread honours the claim once, and nobody waits for it again.
#[test]
fn a_waiter_that_died_delays_one_entry_and_no_more() {
    const ENTRIES: u32 = 1000;
    let lock = ApiLock::new();
    let guard = enter_for_caller(&lock);
    {
        let mut holder = lock.holder.lock().expect("holder mutex");
        holder.waiting += 1;
        holder.claimed = true;
    }
    drop(guard);
    let start = Instant::now();
    let guard = enter_for_caller(&lock);
    let waited = start.elapsed();
    assert!(
        waited >= CLAIM_AFTER,
        "the claim was passed over: {waited:?}"
    );
    drop(guard);
    for _ in 0..ENTRIES {
        assert!(!lock.holder.lock().expect("holder mutex").claimed);
        drop(enter_for_caller(&lock));
    }
    let taken = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard = enter_for_caller(&lock);
        scope.spawn(|| {
            let _guard = enter_for_caller(&lock);
            taken.store(true, Ordering::Release);
        });
        wait_for_claim(&lock);
        drop(guard);
    });
    assert!(taken.load(Ordering::Acquire), "a live waiter gets its turn");
}

/// Each of several threads past the wait gets a turn, though one release serves only one.
#[test]
fn every_thread_that_claims_gets_a_turn() {
    const THREADS: u32 = 4;
    let lock = ApiLock::new();
    let turns = AtomicU32::new(0);
    thread::scope(|scope| {
        let guard = enter_for_caller(&lock);
        for _ in 0..THREADS {
            scope.spawn(|| {
                let _guard = enter_for_caller(&lock);
                turns.fetch_add(1, Ordering::AcqRel);
                thread::sleep(CLAIM_AFTER * 2);
            });
        }
        wait_for_claim(&lock);
        thread::sleep(CLAIM_AFTER * 5);
        drop(guard);
    });
    assert_eq!(turns.load(Ordering::Acquire), THREADS);
    assert_idle(&lock);
}

/// A thread past the wait looks at the lock when its bounded wait ends, whether or not a wake came.
#[test]
fn a_release_whose_wake_is_missed_is_not_lost() {
    let lock = ApiLock::new();
    thread::scope(|scope| {
        let guard = enter_for_caller(&lock);
        let other = scope.spawn(|| drop(enter_for_caller(&lock)));
        wait_for_claim(&lock);
        // A release that wakes nobody.
        lock.holder.lock().expect("holder mutex").owner = None;
        core::mem::forget(guard);
        other.join().expect("the other thread panicked");
    });
    assert_idle(&lock);
}

/// A claim does not stop the owner from nesting, and its outermost release is what it waits for.
#[test]
fn a_claim_waits_for_the_end_of_a_nested_hold() {
    let lock = ApiLock::new();
    let taken = AtomicBool::new(false);
    thread::scope(|scope| {
        let outer = enter_for_caller(&lock);
        let inner = enter_for_caller(&lock);
        scope.spawn(|| {
            let first = enter_for_caller(&lock);
            let second = enter_for_caller(&lock);
            assert_eq!(depth(&lock), 2);
            taken.store(true, Ordering::Release);
            drop(second);
            assert!(is_held(&lock));
            drop(first);
        });
        wait_for_claim(&lock);
        drop(inner);
        let again = enter_for_caller(&lock);
        assert_eq!(depth(&lock), 2, "the owner nests past the claim");
        drop(again);
        assert!(!taken.load(Ordering::Acquire));
        drop(outer);
    });
    assert!(taken.load(Ordering::Acquire));
    assert_idle(&lock);
}

/// Waiters whose first claim meets the release lose no count and let one thread in at a time.
///
/// Holds of about [`CLAIM_AFTER`] make the two meet.
#[test]
fn claims_that_meet_a_release_admit_one_thread_at_a_time() {
    const THREADS: u64 = 4;
    const TURNS: u64 = 60;
    let lock = ApiLock::new();
    let counter = Counter(UnsafeCell::new(0));
    thread::scope(|scope| {
        for at in 0..THREADS {
            let (lock, counter) = (&lock, &counter);
            scope.spawn(move || {
                for turn in 0..TURNS {
                    let _guard = enter_for_caller(lock);
                    assert_eq!(depth(lock), 1, "two owners");
                    counter.bump();
                    let share = u32::try_from((at + turn) % 5).expect("below five");
                    thread::sleep(CLAIM_AFTER * share / 4);
                }
            });
        }
    });
    assert_eq!(counter.total(), THREADS * TURNS);
    assert_idle(&lock);
}
