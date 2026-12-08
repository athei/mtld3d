//! The host clock a frame's presentation time counts in.
//!
//! `CLOCK_UPTIME_RAW` in nanoseconds: `mach_absolute_time` scaled to
//! nanoseconds, which is what `CACurrentMediaTime` counts in seconds and so
//! what `presentDrawable atTime:` and a drawable's `presentedTime` read.
//! The PE side reads it, and waits on it, through the `HostClock` thunk.

/// Nanoseconds in a second.
const NS_PER_SEC: u64 = 1_000_000_000;

/// The host clock now, in nanoseconds.
pub fn now_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: writes the clock's time into the local timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_UPTIME_RAW, &raw mut ts) };
    u64::try_from(ts.tv_sec).unwrap_or(0) * NS_PER_SEC + u64::try_from(ts.tv_nsec).unwrap_or(0)
}

/// Sleep until the host clock reads `deadline_ns`, to within the kernel's wake-up latency.
///
/// A kernel timer with `NOTE_CRITICAL` gets no timer coalescing, where a
/// plain sleep may wake a millisecond or more late, a sixteenth of a 60 Hz
/// refresh. A signal that wakes the thread early sleeps the rest. When no
/// kqueue can be made the thread sleeps the plain way.
pub fn sleep_until(deadline_ns: u64) {
    let queue = KernelQueue::new();
    loop {
        let now = now_ns();
        if now >= deadline_ns {
            return;
        }
        let remaining = deadline_ns - now;
        let Some(queue) = &queue else {
            std::thread::sleep(std::time::Duration::from_nanos(remaining));
            continue;
        };
        if !queue.wait_ns(remaining) {
            return;
        }
    }
}

/// A kqueue, closed on drop.
struct KernelQueue(libc::c_int);

impl KernelQueue {
    fn new() -> Option<Self> {
        // SAFETY: kqueue takes no arguments and returns a new descriptor or -1.
        let fd = unsafe { libc::kqueue() };
        (fd >= 0).then_some(Self(fd))
    }

    /// Wait out a one-shot timer of `ns` nanoseconds; `false` when the wait failed outright.
    fn wait_ns(&self, ns: u64) -> bool {
        let timer = libc::kevent {
            ident: 1,
            filter: libc::EVFILT_TIMER,
            flags: libc::EV_ADD | libc::EV_ONESHOT,
            fflags: libc::NOTE_NSECONDS | libc::NOTE_CRITICAL,
            data: isize::try_from(ns).unwrap_or(isize::MAX),
            udata: core::ptr::null_mut(),
        };
        let mut fired = timer;
        // SAFETY: the queue is open, and both event pointers name one live,
        // initialized kevent each for the call.
        let n = unsafe {
            libc::kevent(
                self.0,
                &raw const timer,
                1,
                &raw mut fired,
                1,
                core::ptr::null(),
            )
        };
        n >= 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
    }
}

impl Drop for KernelQueue {
    fn drop(&mut self) {
        // SAFETY: the descriptor came from kqueue and is closed only here.
        unsafe { libc::close(self.0) };
    }
}
