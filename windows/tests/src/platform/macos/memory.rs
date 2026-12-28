//! The guarded slice and the memory figures, from the host's virtual memory calls.

use core::{ffi::c_void, time::Duration};

/// Span of the readable part and of the guard of a [`GuardedSlice`] at least.
///
/// 16 KiB, as on Win32, so a slice holds the same at most; each span is
/// rounded up to the system's page size.
const GUARD_SPAN: usize = 16 * 1024;

/// A copy of a slice that ends where a no-access page begins.
///
/// Reading one byte past the copy faults, so a test can pin that a call reads
/// no more of an application's array than the API promises it may.
pub struct GuardedSlice<T: Copy> {
    base: *mut c_void,
    span: usize,
    data: *const T,
    len: usize,
}

impl<T: Copy> GuardedSlice<T> {
    /// Copy `items` so that their last byte is the last readable one.
    ///
    /// # Panics
    ///
    /// Panics if `items` exceed 16 KiB, are not a multiple of `T`'s alignment
    /// long, or the mapping or protection change fails.
    #[must_use]
    pub fn new(items: &[T]) -> Self {
        let bytes = size_of_val(items);
        assert!(bytes <= GUARD_SPAN, "a guarded slice holds at most 16 KiB");
        assert!(
            bytes.is_multiple_of(align_of::<T>()),
            "the copy ends on the guard, so its start keeps T's alignment"
        );
        let span = GUARD_SPAN.next_multiple_of(page_size());
        // SAFETY: a fresh private anonymous mapping of two spans at an
        // address the system picks; no existing memory is touched.
        let base = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                2 * span,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert!(base != libc::MAP_FAILED, "mmap of a guarded slice failed");
        // SAFETY: the guard span lies inside the mapping just made.
        let guard = unsafe { base.cast::<u8>().add(span) };
        // SAFETY: the second span of the mapping above, page-aligned.
        let ok = unsafe { libc::mprotect(guard.cast::<c_void>(), span, libc::PROT_NONE) };
        assert!(ok == 0, "mprotect of the guard span failed");
        // SAFETY: `bytes <= span`, so the copy starts inside the first span.
        let data = unsafe { guard.sub(bytes) }.cast::<T>();
        // SAFETY: `data` addresses `bytes` writable bytes, aligned for `T`
        // (the mapping is page-aligned and `bytes` a multiple of the
        // alignment), disjoint from `items`.
        unsafe { core::ptr::copy_nonoverlapping(items.as_ptr(), data, items.len()) };
        Self {
            base,
            span,
            data: data.cast_const(),
            len: items.len(),
        }
    }

    /// The copy, ending at the guard.
    #[must_use]
    pub const fn as_slice(&self) -> &[T] {
        // SAFETY: `new` wrote `len` initialized items at `data`, which stay
        // mapped read-write until `drop` unmaps them.
        unsafe { core::slice::from_raw_parts(self.data, self.len) }
    }
}

impl<T: Copy> Drop for GuardedSlice<T> {
    fn drop(&mut self) {
        // SAFETY: `base` is the two-span mapping `new` made, unmapped once.
        let ok = unsafe { libc::munmap(self.base, 2 * self.span) };
        assert!(ok == 0, "munmap of a guarded slice failed");
    }
}

/// This process's memory, as the host reports it, in bytes.
///
/// A 64-bit process has no address space to run out of, so the Win32
/// figures of reserved space and of the largest free region have no meaning
/// here and read zero. Committed memory is the process's physical
/// footprint, the memory the system charges to it, and the peak working set
/// is the peak resident size.
pub struct MemorySample {
    committed: u64,
    peak_working_set: u64,
}

impl MemorySample {
    /// Read the footprint and the peak resident size now.
    ///
    /// # Panics
    ///
    /// Panics if either query fails, which for the current process it does not.
    #[must_use]
    pub fn now() -> Self {
        let pid = i32::try_from(std::process::id()).expect("a process id fits pid_t");
        let mut info = core::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
        // SAFETY: the calling process's own id, the V4 flavour and a buffer of
        // that flavour's size, which the call fills.
        let ok = unsafe {
            libc::proc_pid_rusage(
                pid,
                libc::RUSAGE_INFO_V4,
                info.as_mut_ptr().cast::<libc::rusage_info_t>(),
            )
        };
        assert!(ok == 0, "proc_pid_rusage of this process failed");
        // SAFETY: the call above succeeded and filled the structure.
        let info = unsafe { info.assume_init() };
        let mut usage = core::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: an owned, writable `rusage` for the calling process.
        let ok = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        assert!(ok == 0, "getrusage of this process failed");
        // SAFETY: the call above succeeded and filled the structure.
        let usage = unsafe { usage.assume_init() };
        Self {
            committed: info.ri_phys_footprint,
            // `ru_maxrss` is in bytes on macOS.
            peak_working_set: u64::try_from(usage.ru_maxrss).expect("a resident size is positive"),
        }
    }

    /// The process's physical footprint.
    #[must_use]
    pub const fn committed(&self) -> u64 {
        self.committed
    }

    /// Zero: a 64-bit macOS process reserves no address space it could run out of.
    #[must_use]
    pub const fn reserved(&self) -> u64 {
        0
    }

    /// Zero: a 64-bit macOS process has no largest free region that bounds it.
    #[must_use]
    pub const fn largest_free(&self) -> u64 {
        0
    }

    /// The peak resident size so far (`ru_maxrss`).
    #[must_use]
    pub const fn peak_working_set(&self) -> u64 {
        self.peak_working_set
    }
}

/// CPU time every thread of this process has used so far, in user and system mode.
///
/// # Panics
///
/// Panics if `getrusage` fails, which for the current process it does not.
#[must_use]
pub fn cpu_time() -> Duration {
    let mut usage = core::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: an owned, writable `rusage` for the calling process.
    let ok = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    assert!(ok == 0, "getrusage of this process failed");
    // SAFETY: the call above succeeded and filled the structure.
    let usage = unsafe { usage.assume_init() };
    [usage.ru_utime, usage.ru_stime]
        .iter()
        .map(|time| {
            Duration::from_secs(u64::try_from(time.tv_sec).expect("a CPU time is positive"))
                + Duration::from_micros(
                    u64::try_from(time.tv_usec).expect("a CPU time is positive"),
                )
        })
        .sum()
}

/// The system's page size.
fn page_size() -> usize {
    // SAFETY: `sysconf` reads a system constant; it has no precondition.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(size).expect("the page size is positive")
}
