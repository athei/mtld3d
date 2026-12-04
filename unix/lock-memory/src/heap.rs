//! The Lock heap's source and its allocator, over the C++ instance in `heap.cc`.

use core::{
    alloc::{GlobalAlloc, Layout},
    ffi::c_void,
};

/// The host's callback: `len` read-write bytes aligned to `align`, or null.
///
/// The heap calls it with `len == align`, a power of two of at least 16 MiB,
/// on the thread whose allocation needs the space, while the heap's range
/// lock is held, and never hands the space back.
pub type Reserve = unsafe extern "C" fn(user: *mut c_void, len: usize, align: usize) -> *mut c_void;

unsafe extern "C" {
    fn mtld3d_lock_heap_set_source(reserve: Reserve, user: *mut c_void) -> bool;
    safe fn mtld3d_lock_heap_seal() -> bool;
    safe fn mtld3d_lock_heap_has_source() -> bool;
    safe fn mtld3d_lock_heap_alloc(size: usize, align: usize, zeroed: bool) -> *mut c_void;
    fn mtld3d_lock_heap_dealloc(ptr: *mut c_void, size: usize, align: usize);
}

/// Take `reserve`, called with `user`, as the process's source of Lock memory.
///
/// `false`, leaving the source as it was, when one was already set or
/// [`seal`] already ran: a process names its source once, before the first
/// page box.
///
/// # Safety
///
/// For the rest of the process, `reserve` returns null or the start of
/// `len` bytes aligned to `align` that stay readable and writable and that
/// nothing else uses, and it may run with the heap's range lock held: it
/// must not allocate Lock memory or wait for a thread that does.
pub unsafe fn set_source(reserve: Reserve, user: *mut c_void) -> bool {
    // SAFETY: the caller's contract is the one the heap relies on.
    unsafe { mtld3d_lock_heap_set_source(reserve, user) }
}

/// Close the source to later [`set_source`] calls; whether a source was set.
#[must_use]
pub fn seal() -> bool {
    mtld3d_lock_heap_seal()
}

/// Whether a source was set, so that [`LockHeap`] serves allocations.
#[must_use]
pub fn has_source() -> bool {
    mtld3d_lock_heap_has_source()
}

/// The Lock heap: allocations in address space from the process's source.
///
/// Without a source every allocation answers null; [`has_source`] tells.
pub struct LockHeap;

// SAFETY: the instance answers a block of at least `size` bytes aligned to
// `align`, or null, and a free takes back only what it handed out, given the
// same size and alignment.
unsafe impl GlobalAlloc for LockHeap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        mtld3d_lock_heap_alloc(layout.size(), layout.align(), false).cast()
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        mtld3d_lock_heap_alloc(layout.size(), layout.align(), true).cast()
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `GlobalAlloc::dealloc`'s contract: `ptr` came from this
        // heap for `layout`.
        unsafe { mtld3d_lock_heap_dealloc(ptr.cast(), layout.size(), layout.align()) };
    }
}

#[cfg(test)]
mod tests;
