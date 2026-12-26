//! The reentrant lock's contract: the owner re-enters, everyone else waits until depth zero.
//!
//! Every lock here lives on the test's stack and every guard is dropped before
//! the lock goes out of scope, which is the lifetime `enter` asks for; the
//! scoped threads join before that as well.

use core::cell::UnsafeCell;
use std::{
    panic::Location,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    thread,
    time::{Duration, Instant},
};

use super::{ApiGuard, ApiLock};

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
