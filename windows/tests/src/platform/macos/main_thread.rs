//! The hop onto the main thread, where `AppKit` objects are made, read and released.
//!
//! The work goes through libdispatch's `dispatch_sync_f` on the main queue,
//! which the main thread's run loop serves ([`super::entry`]). The closure and
//! its result live on the caller's stack for the length of the synchronous
//! call, so the hop needs no allocation and no static. [`hold_main_thread`]
//! queues the other way, with `dispatch_async_f`, a block that keeps the main
//! thread from serving anything else until its guard lets go.

use core::ffi::c_void;
use std::{
    sync::{Arc, Condvar, Mutex, PoisonError},
    thread,
    time::{Duration, Instant},
};

unsafe extern "C" {
    /// libdispatch's main-queue singleton, exported by libSystem as `_dispatch_main_q`.
    ///
    /// `dispatch_get_main_queue()` is a C macro that resolves to
    /// `&_dispatch_main_q`; taking the address here matches that expansion.
    static _dispatch_main_q: c_void;
    /// libdispatch's function-pointer `dispatch_sync`: runs `work(ctx)` on the queue and waits.
    fn dispatch_sync_f(queue: *mut c_void, ctx: *mut c_void, work: extern "C" fn(*mut c_void));
    /// libdispatch's function-pointer `dispatch_async`: queues `work(ctx)` and returns at once.
    fn dispatch_async_f(queue: *mut c_void, ctx: *mut c_void, work: extern "C" fn(*mut c_void));
}

/// Whether the calling thread is the process's main thread.
#[must_use]
pub fn is_main_thread() -> bool {
    // SAFETY: `pthread_main_np` reads the calling thread's identity; it has
    // no precondition.
    unsafe { libc::pthread_main_np() != 0 }
}

/// Run `work` on the main thread and hand back its result, in place when the caller is there.
///
/// The work runs in an autorelease pool of its own, so what it autoreleases
/// drains when it returns. It must not panic: once a harness has installed
/// the failure hook (`failure_exit.rs`), a panic in `work` ends the process
/// on the main thread, where the hook runs, with the report naming
/// `<unnamed>` rather than the test. So `work` hands back what it found and
/// the caller asserts on it. Only before any harness exists is a panic in
/// `work` caught and resumed on the calling thread.
///
/// This is the test crate's own copy of the unix crate's synchronous door
/// (`run_on_main_thread_sync` in `metal/macdrv.rs`): the harness must not link
/// `mtld3d-unix`, so it cannot call that one.
///
/// # Panics
///
/// Panics with the panic of `work`, when no failure hook has ended the process first.
pub fn run_on_main<F, R>(work: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    if is_main_thread() {
        return objc2::rc::autoreleasepool(|_| work());
    }
    let mut hop = Hop {
        work: Some(work),
        result: None,
    };
    // SAFETY: the main queue is libdispatch's static singleton, and `hop`
    // lives on this stack until `dispatch_sync_f` has run `run_hop` on it and
    // returned; `run_hop::<F, R>` reads it as the `Hop<F, R>` it is.
    unsafe {
        dispatch_sync_f(
            (&raw const _dispatch_main_q).cast_mut(),
            (&raw mut hop).cast::<c_void>(),
            run_hop::<F, R>,
        );
    }
    match hop
        .result
        .expect("dispatch_sync_f ran the hop before it returned")
    {
        Ok(value) => value,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// End the process with status `code` from the main thread; the calling thread waits for it.
///
/// The exit runs the process's exit handlers and static destructors, the
/// library's among them, so it is queued on the main thread, where it runs
/// between two turns of the application's event loop, rather than run here
/// while that loop may be inside `AppKit`'s event handling. Called by the
/// thread that ran libtest, with the status libtest's `main` returned.
pub fn exit_on_main(code: i32) -> ! {
    let status = usize::try_from(code.cast_unsigned()).expect("an exit status fits usize");
    let ctx = core::ptr::without_provenance_mut::<c_void>(status);
    // SAFETY: the main queue is libdispatch's static singleton, and
    // `exit_with` reads `ctx` as the integer it carries and dereferences
    // nothing.
    unsafe { dispatch_async_f((&raw const _dispatch_main_q).cast_mut(), ctx, exit_with) };
    loop {
        thread::park();
    }
}

/// Keep the main thread from serving anything until the guard lets go, or for `limit` at most.
///
/// A block queued on the main queue takes the main thread and waits there;
/// this returns once it has started, so from then on nothing else the main
/// queue or the run loop holds runs, as when a host's main thread waits for
/// its render thread. The block gives the main thread back by itself after
/// `limit`, so a call that waits for the main thread meanwhile ends late
/// rather than never, and [`MainThreadHold::release`] says which happened.
///
/// # Panics
///
/// Panics on the main thread, which cannot wait for itself, and when the
/// block has not started within `limit`.
#[must_use]
pub fn hold_main_thread(limit: Duration) -> MainThreadHold {
    assert!(
        !is_main_thread(),
        "the main thread cannot be held from itself"
    );
    let state = Arc::new(HoldState {
        phase: Mutex::new(HoldPhase::Queued),
        changed: Condvar::new(),
        limit,
    });
    let ctx = Arc::into_raw(Arc::clone(&state))
        .cast_mut()
        .cast::<c_void>();
    // SAFETY: the main queue is libdispatch's static singleton, and `ctx` is
    // a strong reference to a `HoldState` that `run_hold` takes back exactly
    // once, so it stays alive until the block has run.
    unsafe { dispatch_async_f((&raw const _dispatch_main_q).cast_mut(), ctx, run_hold) };
    let timed_out = state
        .changed
        .wait_timeout_while(
            state.phase.lock().unwrap_or_else(PoisonError::into_inner),
            limit,
            |phase| *phase == HoldPhase::Queued,
        )
        .unwrap_or_else(PoisonError::into_inner)
        .1
        .timed_out();
    assert!(
        !timed_out,
        "the main thread did not take the hold within {limit:?}"
    );
    MainThreadHold { state }
}

/// The main thread held by [`hold_main_thread`]; dropping it lets go.
pub struct MainThreadHold {
    state: Arc<HoldState>,
}

impl MainThreadHold {
    /// Let the main thread go; `true` when it was still held, `false` when its limit had let it go.
    #[must_use]
    pub fn release(self) -> bool {
        self.end()
    }

    /// Let the main thread go if it is still held, and say whether it was.
    fn end(&self) -> bool {
        let mut phase = self
            .state
            .phase
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if *phase != HoldPhase::Holding {
            return false;
        }
        *phase = HoldPhase::Released;
        drop(phase);
        self.state.changed.notify_all();
        true
    }
}

impl Drop for MainThreadHold {
    fn drop(&mut self) {
        self.end();
    }
}

/// What a hold and the block holding the main thread share.
struct HoldState {
    phase: Mutex<HoldPhase>,
    changed: Condvar,
    /// How long the block holds the main thread at most.
    limit: Duration,
}

/// Where a hold is: queued, holding the main thread, or over.
#[derive(PartialEq, Eq)]
enum HoldPhase {
    /// The block waits in the main queue.
    Queued,
    /// The block runs on the main thread and waits to be let go.
    Holding,
    /// The guard let the main thread go.
    Released,
    /// The block let the main thread go by itself, at its limit.
    TimedOut,
}

/// The main-thread side of [`exit_on_main`]: end the process with the status `ctx` carries.
extern "C" fn exit_with(ctx: *mut c_void) {
    let code = u32::try_from(ctx.addr()).map_or(1, u32::cast_signed);
    std::process::exit(code)
}

/// The main-thread side of [`hold_main_thread`]: say it started, then wait to be let go.
///
/// Nothing here panics: a poisoned lock is taken over, and the wait ends at
/// the limit whatever the guard does.
extern "C" fn run_hold(ctx: *mut c_void) {
    // SAFETY: `ctx` is the strong reference `hold_main_thread` made with
    // `Arc::into_raw` for this block, which runs once and takes it back here.
    let state = unsafe { Arc::from_raw(ctx.cast_const().cast::<HoldState>()) };
    let started = Instant::now();
    let mut phase = state.phase.lock().unwrap_or_else(PoisonError::into_inner);
    *phase = HoldPhase::Holding;
    state.changed.notify_all();
    while *phase == HoldPhase::Holding {
        let left = state.limit.saturating_sub(started.elapsed());
        if left.is_zero() {
            *phase = HoldPhase::TimedOut;
            break;
        }
        phase = state
            .changed
            .wait_timeout(phase, left)
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    }
    drop(phase);
}

/// The work a hop carries to the main thread, and what it gave back.
struct Hop<F, R> {
    work: Option<F>,
    result: Option<thread::Result<R>>,
}

/// The main-thread side of [`run_on_main`]: run the work once and keep its result or panic.
extern "C" fn run_hop<F: FnOnce() -> R, R>(ctx: *mut c_void) {
    // SAFETY: `ctx` is the `Hop<F, R>` `run_on_main` handed `dispatch_sync_f`,
    // alive and borrowed by nothing else while that call waits for this one.
    let hop = unsafe { &mut *ctx.cast::<Hop<F, R>>() };
    let work = hop.work.take().expect("a hop runs once");
    hop.result = Some(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || objc2::rc::autoreleasepool(|_| work()),
    )));
}
