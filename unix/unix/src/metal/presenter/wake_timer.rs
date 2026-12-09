//! The presenter's timed wait: a kqueue timer at a deadline, and a user event that ends it early.
//!
//! A condition variable's timed wait fires late on macOS by about a quarter
//! of its length, at every `QoS` class, so a 16 ms hold would end 4 ms past its
//! deadline. A kqueue `EVFILT_TIMER` armed with `NOTE_CRITICAL` at an absolute
//! Mach time is not coalesced that way. The `EVFILT_USER` event carries the
//! wake-ups a hold must not sit out: a stop and an idle wait.
//!
//! `libc` deprecates its Mach time functions in favour of a crate this one
//! does not depend on, so the two are declared here.

use core::ffi::c_int;
use std::{
    io,
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    thread,
    time::{Duration, Instant},
};

use crate::LOG_TARGET;

/// The identifier of the deadline's `EVFILT_TIMER` event.
const TIMER_IDENT: usize = 1;

/// The identifier of the wake-up's `EVFILT_USER` event.
const WAKE_IDENT: usize = 2;

/// The timer's flags: a deadline in absolute Mach time, not coalesced with other timers.
const TIMER_FLAGS: u32 = libc::NOTE_CRITICAL | libc::NOTE_MACHTIME | libc::NOTE_ABSOLUTE;

/// `mach_timebase_info_data_t` of `<mach/mach_time.h>`: nanoseconds per tick as a fraction.
#[repr(C)]
struct TimebaseInfo {
    numer: u32,
    denom: u32,
}

unsafe extern "C" {
    /// The host's Mach absolute time, in timebase ticks.
    fn mach_absolute_time() -> u64;
    /// The fraction that turns Mach ticks into nanoseconds.
    fn mach_timebase_info(info: *mut TimebaseInfo) -> c_int;
}

/// One presenter's kqueue, with its timer and its wake-up event; closed when it drops.
///
/// Only the presenter thread waits on it. Any thread may wake it.
pub struct WakeTimer {
    kq: OwnedFd,
    /// The timebase numerator: nanoseconds per `denom` ticks.
    numer: u32,
    denom: u32,
}

impl WakeTimer {
    /// Open the kqueue and register its wake-up event.
    ///
    /// # Errors
    ///
    /// The error `kqueue` or `kevent` answered, or one naming
    /// `mach_timebase_info` when it gave no usable fraction.
    pub fn new() -> io::Result<Self> {
        // SAFETY: `kqueue` has no preconditions: it takes no pointer and
        // answers a new descriptor this call owns, or -1, which is checked.
        let fd = unsafe { libc::kqueue() };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is the descriptor `kqueue` just opened, which nothing else owns.
        let kq = unsafe { OwnedFd::from_raw_fd(fd) };
        let mut info = TimebaseInfo { numer: 0, denom: 0 };
        // SAFETY: `info` is a live out slot with the C struct's layout.
        let status = unsafe { mach_timebase_info(&raw mut info) };
        if status != 0 || info.numer == 0 || info.denom == 0 {
            return Err(io::Error::other(format!(
                "mach_timebase_info answered {status} with {}/{}",
                info.numer, info.denom
            )));
        }
        let timer = Self {
            kq,
            numer: info.numer,
            denom: info.denom,
        };
        timer.change(&event(
            WAKE_IDENT,
            libc::EVFILT_USER,
            libc::EV_ADD | libc::EV_CLEAR,
            0,
            0,
        ))?;
        Ok(timer)
    }

    /// End the wait in progress, or the next one if none is.
    pub fn wake(&self) {
        let trigger = event(WAKE_IDENT, libc::EVFILT_USER, 0, libc::NOTE_TRIGGER, 0);
        if let Err(error) = self.change(&trigger) {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "presenter: triggering the hold's wake-up failed ({error}); a stop or an idle \
                 wait waits for the hold's deadline",
            );
        }
    }

    /// Wait until `deadline` or a [`Self::wake`]; `true` when the deadline passed.
    ///
    /// A wake-up that came before the call ends it at once. A kqueue that
    /// fails the wait sleeps until the deadline instead, logged once, so a
    /// caller that loops on the deadline never spins.
    pub fn wait_until(&self, deadline: Instant) -> bool {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return true;
        }
        // SAFETY: `mach_absolute_time` has no preconditions: it takes no
        // pointer, touches no memory of ours and cannot fail.
        let now = unsafe { mach_absolute_time() };
        let at = now.saturating_add(self.ticks(left));
        let timer = event(
            TIMER_IDENT,
            libc::EVFILT_TIMER,
            libc::EV_ADD | libc::EV_ONESHOT,
            TIMER_FLAGS,
            isize::try_from(at).unwrap_or(isize::MAX),
        );
        let mut fired = event(0, 0, 0, 0, 0);
        // SAFETY: the change and the event slot are live `kevent` structs for
        // one entry each, and a null timeout waits until an event comes.
        let count = unsafe {
            libc::kevent(
                self.kq.as_raw_fd(),
                &raw const timer,
                1,
                &raw mut fired,
                1,
                core::ptr::null(),
            )
        };
        if count < 0 {
            let error = io::Error::last_os_error();
            if error.kind() != io::ErrorKind::Interrupted {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "presenter: the hold's kqueue wait failed ({error}); holds sleep instead",
                );
                thread::sleep(deadline.saturating_duration_since(Instant::now()));
            }
            return deadline <= Instant::now();
        }
        count == 1 && fired.ident == TIMER_IDENT
    }

    /// `span` in Mach ticks, rounded up so the timer never fires before the deadline.
    fn ticks(&self, span: Duration) -> u64 {
        let ticks = (span.as_nanos() * u128::from(self.denom)).div_ceil(u128::from(self.numer));
        u64::try_from(ticks).unwrap_or(u64::MAX)
    }

    /// Apply one change to the kqueue without waiting for an event.
    fn change(&self, change: &libc::kevent) -> io::Result<()> {
        // SAFETY: `change` is a live `kevent` struct for one entry, and no
        // event list is passed, so the call only applies it.
        let status = unsafe {
            libc::kevent(
                self.kq.as_raw_fd(),
                change,
                1,
                core::ptr::null_mut(),
                0,
                core::ptr::null(),
            )
        };
        if status < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
}

/// One `kevent` entry.
const fn event(
    ident: usize,
    filter: i16,
    flags: u16,
    filter_flags: u32,
    data: isize,
) -> libc::kevent {
    libc::kevent {
        ident,
        filter,
        flags,
        fflags: filter_flags,
        data,
        udata: core::ptr::null_mut(),
    }
}

#[cfg(test)]
mod tests;
