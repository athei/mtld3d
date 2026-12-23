//! A window of address space a test hands the layer as its Lock memory source.
//!
//! The window is one anonymous read-write mapping the test reserved. The
//! layer's `reserve` calls are served from it in address order, each block
//! aligned as the call asks, and logged, so a test can check that a `Lock`
//! pointer lies inside it and what the calls asked for. A switch makes every
//! later call answer null, as a host out of memory would.

use core::ffi::c_void;
use std::sync::{
    Mutex, PoisonError,
    atomic::{AtomicBool, Ordering},
};

use super::factory;

/// One `reserve` call the layer made: what it asked for and the answer.
pub struct WindowReserve {
    /// The length asked for.
    pub len: usize,
    /// The alignment asked for.
    pub align: usize,
    /// The address handed back; 0 for a refused call.
    pub base: usize,
}

/// The reserved range and the calls served from it.
pub struct LockWindow {
    base: usize,
    len: usize,
    refuse: AtomicBool,
    state: Mutex<WindowState>,
}

/// The first unused offset of the window and every call so far.
struct WindowState {
    next: usize,
    reserves: Vec<WindowReserve>,
}

impl LockWindow {
    /// Reserve `len` bytes and hand them to the layer as its Lock memory source.
    ///
    /// The window is leaked: the layer may use its memory and call its
    /// `reserve` until the process ends. The answer of
    /// `mtld3d_set_lock_memory_source` comes back with it.
    ///
    /// # Panics
    ///
    /// Panics when the mapping fails or the library has no such export.
    #[must_use]
    pub fn install(len: usize) -> (&'static Self, i32) {
        // SAFETY: a fresh private anonymous mapping at an address the system
        // picks; no existing memory is touched.
        let base = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert!(
            base != libc::MAP_FAILED,
            "mmap of the Lock memory window failed"
        );
        let window: &'static Self = Box::leak(Box::new(Self {
            base: base.expose_provenance(),
            len,
            refuse: AtomicBool::new(false),
            state: Mutex::new(WindowState {
                next: 0,
                reserves: Vec::new(),
            }),
        }));
        let set = factory::set_lock_memory_source()
            .expect("the library exports mtld3d_set_lock_memory_source");
        let user = core::ptr::from_ref(window).cast_mut().cast::<c_void>();
        // SAFETY: `reserve` keeps the source's contract over a window that is
        // never unmapped, and `user` is the leaked window it reads.
        let hr = unsafe { set(Some(reserve), user) };
        (window, hr)
    }

    /// Whether `len` bytes from `ptr` lie inside the window.
    #[must_use]
    pub fn contains(&self, ptr: *const u8, len: usize) -> bool {
        let start = ptr.addr();
        start >= self.base && start + len <= self.base + self.len
    }

    /// Make every later `reserve` answer null, or serve again.
    pub fn refuse(&self, refuse: bool) {
        self.refuse.store(refuse, Ordering::Release);
    }

    /// Hand every call so far to `read`.
    pub fn with_reserves<R>(&self, read: impl FnOnce(&[WindowReserve]) -> R) -> R {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        read(&state.reserves)
    }

    /// The bytes handed out so far: the lengths of the served calls.
    #[must_use]
    pub fn reserved_bytes(&self) -> usize {
        self.with_reserves(|calls| {
            calls
                .iter()
                .filter(|call| call.base != 0)
                .map(|call| call.len)
                .sum()
        })
    }

    /// Serve one call: the next block of `len` bytes aligned to `align`, or null.
    fn serve(&self, len: usize, align: usize) -> *mut c_void {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let start = (self.base + state.next).checked_next_multiple_of(align);
        let block = start.filter(|&start| {
            !self.refuse.load(Ordering::Acquire)
                && start
                    .checked_add(len)
                    .is_some_and(|end| end <= self.base + self.len)
        });
        if let Some(start) = block {
            state.next = start + len - self.base;
        }
        let base = block.unwrap_or(0);
        state.reserves.push(WindowReserve { len, align, base });
        drop(state);
        core::ptr::with_exposed_provenance_mut(base)
    }
}

/// The source the layer calls: a block of the window `user` points at.
///
/// # Safety
///
/// `user` is the leaked [`LockWindow`] `install` passed.
unsafe extern "C" fn reserve(user: *mut c_void, len: usize, align: usize) -> *mut c_void {
    // SAFETY: the caller's contract: `user` is a window that lives forever.
    let window = unsafe { &*user.cast::<LockWindow>() };
    window.serve(len, align)
}
