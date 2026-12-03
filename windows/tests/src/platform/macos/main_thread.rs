//! The hop onto the main thread, where `AppKit` objects are made, read and released.
//!
//! The work goes through libdispatch's `dispatch_sync_f` on the main queue,
//! which the main thread's run loop serves ([`super::entry`]). The closure and
//! its result live on the caller's stack for the length of the synchronous
//! call, so the hop needs no allocation and no static.

use core::ffi::c_void;
use std::thread;

unsafe extern "C" {
    /// libdispatch's main-queue singleton, exported by libSystem as `_dispatch_main_q`.
    ///
    /// `dispatch_get_main_queue()` is a C macro that resolves to
    /// `&_dispatch_main_q`; taking the address here matches that expansion.
    static _dispatch_main_q: c_void;
    /// libdispatch's function-pointer `dispatch_sync`: runs `work(ctx)` on the queue and waits.
    fn dispatch_sync_f(queue: *mut c_void, ctx: *mut c_void, work: extern "C" fn(*mut c_void));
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
