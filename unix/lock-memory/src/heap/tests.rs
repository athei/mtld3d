//! The heap against a counting `reserve`.
//!
//! The source is set once per process, and the runner gives each test a
//! process of its own, so every test sets the source it needs.

use core::{
    alloc::{GlobalAlloc, Layout},
    ffi::c_void,
};
use std::{
    alloc::System,
    sync::Mutex,
    thread::{self, ThreadId},
};

use super::{LockHeap, has_source, seal, set_source};

/// 16 MiB, the least a reserve asks for.
const MIN_RESERVE: usize = 16 << 20;

/// The page size `d3d9`'s page boxes align to.
const PAGE: usize = 16 << 10;

/// One `reserve` call: its arguments, its thread and the base it answered.
struct Call {
    len: usize,
    align: usize,
    thread: ThreadId,
    base: usize,
}

/// Every `reserve` call, and whether to refuse the next ones.
#[derive(Default)]
struct Recorder {
    calls: Mutex<Vec<Call>>,
    refuse: bool,
}

impl Recorder {
    /// A recorder that lives for the rest of the test process, as a source does.
    fn leak(refuse: bool) -> &'static Self {
        Box::leak(Box::new(Self {
            refuse,
            ..Self::default()
        }))
    }

    /// Set this recorder as the source.
    fn install(&'static self) -> bool {
        let user = core::ptr::from_ref(self).cast_mut().cast::<c_void>();
        // SAFETY: `counting_reserve` answers fresh, aligned, read-write
        // memory of the system allocator that is never freed, or null, and
        // takes no lock the heap holds.
        unsafe { set_source(counting_reserve, user) }
    }

    /// Calls so far.
    fn count(&self) -> usize {
        self.calls.lock().expect("recorder lock").len()
    }

    /// Run `check` over the calls so far.
    fn check<R>(&self, check: impl FnOnce(&[Call]) -> R) -> R {
        check(&self.calls.lock().expect("recorder lock"))
    }

    /// Whether `[p, p + len)` lies inside one range a call answered.
    fn holds(&self, p: *mut u8, len: usize) -> bool {
        let p = p as usize;
        self.check(|calls| {
            calls
                .iter()
                .any(|c| c.base != 0 && p >= c.base && p + len <= c.base + c.len)
        })
    }
}

/// A `reserve` over the system allocator that records each call in its `Recorder`.
unsafe extern "C" fn counting_reserve(user: *mut c_void, len: usize, align: usize) -> *mut c_void {
    // SAFETY: `Recorder::install` passes a leaked `Recorder`.
    let recorder = unsafe { &*user.cast::<Recorder>() };
    let base = if recorder.refuse {
        core::ptr::null_mut()
    } else {
        let layout = Layout::from_size_align(len, align).expect("the heap asks for a valid layout");
        // SAFETY: `layout` has a nonzero size, at least 16 MiB.
        unsafe { System.alloc(layout) }
    };
    recorder.calls.lock().expect("recorder lock").push(Call {
        len,
        align,
        thread: thread::current().id(),
        base: base as usize,
    });
    base.cast()
}

/// Allocate `len` page-aligned bytes from the Lock heap.
fn alloc(len: usize) -> (*mut u8, Layout) {
    let layout = Layout::from_size_align(len, PAGE).expect("a page-aligned layout");
    // SAFETY: `layout` has a nonzero size.
    (unsafe { LockHeap.alloc(layout) }, layout)
}

/// Give back what [`alloc`] returned.
fn free((p, layout): (*mut u8, Layout)) {
    // SAFETY: `p` came from `LockHeap` for `layout`.
    unsafe { LockHeap.dealloc(p, layout) };
}

#[test]
fn every_reserve_is_a_power_of_two_of_16_mib_or_more_on_the_allocating_thread() {
    let recorder = Recorder::leak(false);
    assert!(recorder.install(), "the first source is taken");
    assert!(seal(), "sealing reports the source");

    let small = alloc(64 << 10);
    assert!(!small.0.is_null(), "a small allocation succeeds");
    assert!(
        recorder.holds(small.0, 64 << 10),
        "it lies in a reserved range"
    );
    let large = alloc(20 << 20);
    assert!(!large.0.is_null(), "a 20 MiB allocation succeeds");
    assert!(
        recorder.holds(large.0, 20 << 20),
        "it lies in a reserved range"
    );
    let here = thread::current().id();

    let (other, there) = thread::spawn(|| (alloc(40 << 20).0 as usize, thread::current().id()))
        .join()
        .expect("the allocating thread finishes");
    assert_ne!(other, 0, "a 40 MiB allocation on another thread succeeds");

    recorder.check(|calls| {
        assert!(!calls.is_empty(), "the heap reserved address space");
        for call in calls {
            assert_eq!(call.len, call.align, "len == align");
            assert!(
                call.len.is_power_of_two(),
                "a power of two: {:#x}",
                call.len
            );
            assert!(call.len >= MIN_RESERVE, "at least 16 MiB: {:#x}", call.len);
        }
        assert!(
            calls.iter().any(|c| c.len == 32 << 20 && c.thread == here),
            "the 20 MiB allocation asked for 32 MiB on its own thread"
        );
        let last = calls.last().expect("a call");
        assert_eq!(
            (last.len, last.thread),
            (64 << 20, there),
            "the 40 MiB allocation asked for 64 MiB on the thread that allocated"
        );
    });
    free(small);
    free(large);
}

#[test]
fn freed_lock_memory_is_reused_without_a_new_reserve() {
    let recorder = Recorder::leak(false);
    assert!(recorder.install(), "the first source is taken");

    let boxes: Vec<_> = (0..64).map(|_| alloc(3 * PAGE)).collect();
    let large = alloc(20 << 20);
    assert!(
        boxes.iter().chain([&large]).all(|(p, _)| !p.is_null()),
        "every allocation succeeds"
    );
    let calls = recorder.count();
    boxes.into_iter().for_each(free);
    free(large);

    let again: Vec<_> = (0..64).map(|_| alloc(3 * PAGE)).collect();
    let large = alloc(20 << 20);
    assert!(
        again.iter().chain([&large]).all(|(p, _)| !p.is_null()),
        "every allocation succeeds again"
    );
    assert_eq!(recorder.count(), calls, "no new reserve for the same sizes");
    again.into_iter().for_each(free);
    free(large);
}

#[test]
fn a_refused_reserve_fails_the_allocation() {
    let recorder = Recorder::leak(true);
    assert!(recorder.install(), "the first source is taken");
    assert!(alloc(PAGE).0.is_null(), "no address space, no allocation");
    assert!(recorder.count() > 0, "the heap asked");
}

#[test]
fn the_source_is_set_once() {
    assert!(!has_source(), "no source yet");
    assert!(Recorder::leak(false).install(), "the first source is taken");
    assert!(has_source(), "a source");
    assert!(!Recorder::leak(false).install(), "a second one is refused");
}

#[test]
fn sealing_refuses_a_later_source() {
    assert!(!seal(), "no source to report");
    let recorder = Recorder::leak(false);
    assert!(!recorder.install(), "a source after the seal is refused");
    assert!(!has_source(), "still no source");
    assert!(alloc(PAGE).0.is_null(), "and no Lock memory");
    assert_eq!(recorder.count(), 0, "the refused source is never called");
}
