//! Unit tests for the page-aligned heap backing behind dynamic VB/IB data.
//!
//! Two halves. The allocator cutoff maths: the over-1-MiB uncached band stays
//! derived from snmalloc's chunk rounding rather than hardcoded, and the bound
//! agrees with upstream's mask-bits form at every chunk size. Then `PageBox`
//! itself: page-aligned pointers, a padded length rounded up to a page multiple
//! (one page even at zero), and the full logical range readable and writable.
//! The fallible constructors answer `None` for a length no layout can hold and
//! allocate like the infallible ones otherwise. A box from a heap of its own
//! frees to that heap. A packed box is aligned for SSE copies, keeps zeroed slack
//! behind its end, and takes whole pages where a slab block is no smaller.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
};

use super::{
    PACKED_ALIGN, PACKED_SLACK, PAGE_SIZE, PageBox, PageBoxRead, PageSource,
    SNMALLOC_LOCAL_CACHE_BYTES, bypasses_local_cache, snmalloc_block_size, snmalloc_chunk_size,
};

#[test]
fn read_guards_exclude_cached_owners_and_survive_independent_drops() {
    let backing = Arc::new(PageBox::new_zeroed(64));
    let cached = Arc::clone(&backing);
    let other = Arc::new(PageBox::new_zeroed(64));
    assert!(!backing.has_readers());
    let job = PageBoxRead::new(Arc::clone(&backing));
    let emitted = PageBoxRead::new(Arc::clone(job.backing()));
    assert!(backing.has_readers());
    assert!(!other.has_readers());
    drop(job);
    assert!(backing.has_readers());
    drop(emitted);
    assert!(!backing.has_readers());
    assert_eq!(Arc::strong_count(&backing), 2);
    assert!(Arc::ptr_eq(&backing, &cached));
}

#[test]
fn moving_read_guard_across_threads_keeps_it_live_until_release() {
    let backing = Arc::new(PageBox::new_zeroed(64));
    let read = PageBoxRead::new(Arc::clone(&backing));
    let (release_tx, release_rx) = mpsc::sync_channel(0);
    let (released_tx, released_rx) = mpsc::sync_channel(0);
    std::thread::scope(|scope| {
        scope.spawn(move || {
            release_rx.recv().expect("release signal");
            drop(read);
            released_tx.send(()).expect("released signal");
        });
        assert!(backing.has_readers());
        release_tx.send(()).expect("release signal");
        released_rx.recv().expect("released signal");
        assert!(!backing.has_readers());
    });
}

#[test]
fn recycled_backing_has_no_reader_state_to_reset() {
    let backing = Arc::new(PageBox::new_zeroed(64));
    let read = PageBoxRead::new(Arc::clone(&backing));
    let backing = Arc::try_unwrap(backing)
        .err()
        .expect("read retains backing");
    drop(read);
    let backing = Arc::try_unwrap(backing).ok().expect("last read released");
    let generation = backing.generation();
    let pool = crate::page_box_pool::PageBoxPool::new(PAGE_SIZE);
    assert!(pool.recycle(backing).is_none());
    let reused = pool.acquire(128).expect("same page class");
    assert_eq!(reused.generation(), generation);
    assert!(!reused.has_readers());
    let reused = Arc::new(reused);
    let read = PageBoxRead::new(Arc::clone(&reused));
    assert!(reused.has_readers());
    drop(read);
    assert!(!reused.has_readers());
}

/// The derived cutoff sits just above 1 MiB, and nothing hardcodes it.
#[test]
fn local_cache_cutoff_is_one_mib_exclusive() {
    const MIB: usize = 1024 * 1024;
    assert!(!bypasses_local_cache(MIB));
    assert!(bypasses_local_cache(MIB + 1));
    // The measured dominant renamed VB: 176 pages, rounding to 4 MiB.
    assert!(bypasses_local_cache(176 * PAGE_SIZE));
    assert_eq!(snmalloc_chunk_size(176 * PAGE_SIZE), 4 * MIB);
}

/// Our `>= 2^21` test and upstream's `>= 2^21 - 1` agree on every chunk.
///
/// Chunk sizes are always powers of two, and none lies between the two
/// bounds, so the apparent off-by-one is not one.
#[test]
fn chunk_bound_agrees_with_upstream_mask_bits() {
    let upstream_bound = SNMALLOC_LOCAL_CACHE_BYTES - 1;
    let mut chunk = PAGE_SIZE;
    while chunk <= 64 * 1024 * 1024 {
        assert_eq!(
            chunk >= SNMALLOC_LOCAL_CACHE_BYTES,
            chunk >= upstream_bound,
            "disagreement at chunk size {chunk}"
        );
        chunk *= 2;
    }
}

#[test]
fn uninit_alloc_is_page_aligned_and_page_sized() {
    let pb = PageBox::new_uninit(1);
    assert_eq!(pb.as_ptr() as usize % PAGE_SIZE, 0);
    assert_eq!(pb.len(), PAGE_SIZE);
    assert_eq!(pb.logical_len(), 1);
}

#[test]
fn length_rounds_up_to_page_multiple() {
    let pb = PageBox::new_uninit(PAGE_SIZE + 1);
    assert_eq!(pb.len(), 2 * PAGE_SIZE);
    assert_eq!(pb.logical_len(), PAGE_SIZE + 1);
}

#[test]
fn exact_page_multiple_is_not_rounded_further() {
    let pb = PageBox::new_uninit(3 * PAGE_SIZE);
    assert_eq!(pb.len(), 3 * PAGE_SIZE);
}

#[test]
fn zero_length_still_allocates_one_page() {
    let pb = PageBox::new_uninit(0);
    assert_eq!(pb.len(), PAGE_SIZE);
    assert_eq!(pb.logical_len(), 0);
}

#[test]
fn writable_across_full_logical_len() {
    let logical = 5000usize;
    let mut pb = PageBox::new_uninit(logical);
    let ptr = pb.as_mut_ptr();
    for i in 0..logical {
        let byte = u8::try_from(i & 0xff).expect("masked to 0xFF fits u8");
        // SAFETY: `ptr + i` stays within the just-allocated `logical`-byte slab.
        let dst = unsafe { ptr.add(i) };
        // SAFETY: same slab; `u8` writes are always aligned.
        unsafe { dst.write(byte) };
    }
    let rp = pb.as_ptr();
    for i in 0..logical {
        // SAFETY: `rp + i` stays within the just-written `logical`-byte slab.
        let src = unsafe { rp.add(i) };
        // SAFETY: same slab; `u8` reads are always aligned.
        let v = unsafe { src.read() };
        let expected = u8::try_from(i & 0xff).expect("masked to 0xFF fits u8");
        assert_eq!(v, expected);
    }
}

#[test]
fn multiple_allocs_do_not_alias() {
    let a = PageBox::new_uninit(PAGE_SIZE);
    let b = PageBox::new_uninit(PAGE_SIZE);
    assert_ne!(a.as_ptr(), b.as_ptr());
}

#[test]
fn zeroed_init_is_actually_zero() {
    let pb = PageBox::new_zeroed(100);
    let p = pb.as_ptr();
    for i in 0..100 {
        // SAFETY: `p + i` stays within the just-allocated 100-byte zeroed slab.
        let byte_ptr = unsafe { p.add(i) };
        // SAFETY: same slab; `byte_ptr` is well-aligned for `u8`.
        let byte = unsafe { byte_ptr.read() };
        assert_eq!(byte, 0);
    }
}

#[test]
fn zero_logical_zeroes_the_logical_bytes_and_leaves_the_padding() {
    let mut pb = PageBox::new_uninit(100);
    pb.as_mut_slice().fill(0xAB);
    pb.zero_logical();
    let bytes = pb.as_slice();
    assert!(bytes[..100].iter().all(|&byte| byte == 0));
    assert!(bytes[100..].iter().all(|&byte| byte == 0xAB));
}

#[test]
fn drop_does_not_panic() {
    for _ in 0..16 {
        drop(PageBox::new_uninit(64 * 1024));
        drop(PageBox::new_zeroed(8 * 1024));
    }
}

#[test]
fn guest_lease_shares_reader_count_and_never_enters_native_pool() {
    use core::ptr::NonNull;

    use mtld3d_shared::encoder_wire::{LeaseCompletion, LeaseCompletionPtr};

    let owner = Arc::new(PageBox::new_zeroed(64));
    let publication_read = PageBoxRead::new(Arc::clone(&owner));
    let completion = LeaseCompletion::new();
    // SAFETY: The stack cell remains alive until the native owner is dropped below.
    let completion_ptr =
        unsafe { LeaseCompletionPtr::new(core::ptr::from_ref(&completion) as u64) };
    // SAFETY: The original Arc pins the initialized pages and counter through
    // native destruction; the publication read predates the native reader.
    let native = unsafe {
        PageBox::from_guest_lease(
            NonNull::new(owner.as_ptr().cast_mut()).expect("allocated pages"),
            owner.len(),
            owner.logical_len(),
            owner.generation(),
            completion_ptr,
            owner.reader_count_ptr(),
        )
    };
    let native = Arc::new(native);
    let native_read = PageBoxRead::new(Arc::clone(&native));
    drop(publication_read);
    assert!(
        owner.has_readers(),
        "native upload still protects guest writes"
    );
    assert!(!completion.is_complete());
    drop(native_read);
    assert!(
        !owner.has_readers(),
        "cached native owner alone is not a reader"
    );
    let native = Arc::try_unwrap(native).unwrap_or_else(|_| panic!("sole native owner"));
    let pool = crate::page_box_pool::PageBoxPool::new(PAGE_SIZE * 2);
    let rejected = pool
        .recycle(native)
        .expect("guest pages must not be recycled natively");
    assert_eq!(pool.pooled_bytes(), 0);
    assert!(!completion.is_complete());
    drop(rejected);
    assert!(completion.is_complete());
    assert_eq!(
        owner.as_slice()[0],
        0,
        "guest allocation still belongs to its owner"
    );
}

#[test]
fn fallible_constructors_refuse_a_length_no_layout_holds() {
    assert!(
        PageBox::try_new_uninit(usize::MAX).is_none(),
        "rounding up overflows"
    );
    assert!(
        PageBox::try_new_zeroed(isize::MAX.cast_unsigned()).is_none(),
        "the rounded length is past what a layout holds"
    );
    let page = PageBox::try_new_zeroed(10).expect("a small allocation succeeds");
    assert_eq!((page.len(), page.logical_len()), (PAGE_SIZE, 10));
    assert!(page.as_slice().iter().all(|&byte| byte == 0), "zeroed");
    let page = PageBox::try_new_uninit(PAGE_SIZE + 1).expect("a small allocation succeeds");
    assert_eq!(page.len(), 2 * PAGE_SIZE);
}

/// A heap of its own over the system allocator, counting what passes through it.
#[derive(Default)]
struct CountingHeap {
    allocs: AtomicUsize,
    frees: AtomicUsize,
    refuse: bool,
}

impl CountingHeap {
    /// A heap that lives as long as the test process, as a source does.
    fn leak(refuse: bool) -> &'static Self {
        Box::leak(Box::new(Self {
            refuse,
            ..Self::default()
        }))
    }

    /// Allocations and frees so far.
    fn counts(&self) -> (usize, usize) {
        (
            self.allocs.load(Ordering::Relaxed),
            self.frees.load(Ordering::Relaxed),
        )
    }
}

// SAFETY: every call forwards to the system allocator with the caller's
// layout, or answers null.
unsafe impl GlobalAlloc for CountingHeap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if self.refuse {
            return core::ptr::null_mut();
        }
        self.allocs.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the caller's layout has a nonzero size.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.frees.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `ptr` came from `System.alloc` for `layout` above.
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[test]
fn a_box_from_a_heap_of_its_own_frees_to_that_heap() {
    let heap = CountingHeap::leak(false);
    let source = PageSource::Heap(heap);
    let zeroed = PageBox::new_zeroed_in(source, 10);
    assert!(zeroed.as_slice().iter().all(|&byte| byte == 0), "zeroed");
    let uninit = PageBox::try_new_uninit_in(source, PAGE_SIZE + 1).expect("the heap serves it");
    assert_eq!(
        uninit.len(),
        2 * PAGE_SIZE,
        "padded as from the global allocator"
    );
    assert!(
        zeroed.is_from(source) && uninit.is_from(source),
        "the recycle pool may park them"
    );
    assert_eq!(heap.counts(), (2, 0), "both came from the heap");
    drop(zeroed);
    drop(uninit);
    assert_eq!(heap.counts(), (2, 2), "both went back to it");
}

#[test]
fn a_box_names_the_source_it_came_from() {
    let (heap, other) = (CountingHeap::leak(false), CountingHeap::leak(false));
    let own = PageBox::new_uninit_in(PageSource::Heap(heap), 10);
    assert!(own.is_from(PageSource::Heap(heap)));
    assert!(!own.is_from(PageSource::Heap(other)), "another heap");
    assert!(!own.is_from(PageSource::Global));
    let global = PageBox::new_uninit(10);
    assert!(global.is_from(PageSource::Global));
    assert!(!global.is_from(PageSource::Heap(heap)));
}

#[test]
fn a_pool_over_a_heap_of_its_own_takes_its_staging_from_there() {
    let heap = CountingHeap::leak(false);
    for cap in [0, 4 * PAGE_SIZE] {
        let pool = crate::page_box_pool::PageBoxPool::with_source(cap, PageSource::Heap(heap));
        let (staging, misses) = {
            let mut take = pool.take_staging();
            let staging = take.take(PAGE_SIZE);
            (staging, take.finish().1)
        };
        assert_eq!(misses, u32::from(cap != 0), "a miss, counted while enabled");
        drop(staging);
    }
    assert_eq!(
        heap.counts(),
        (2, 2),
        "the disabled and the enabled pool both"
    );
}

#[test]
fn a_heap_that_refuses_fails_the_fallible_constructors() {
    let source = PageSource::Heap(CountingHeap::leak(true));
    assert!(PageBox::try_new_zeroed_in(source, 10).is_none(), "zeroed");
    assert!(
        PageBox::try_new_uninit_in(source, 10).is_none(),
        "uninitialized"
    );
}

#[test]
fn a_slab_block_takes_one_of_four_sizes_to_a_power_of_two() {
    for (len, block) in [
        (64, 64),
        (1088, 1280),
        (4096, 4096),
        (4160, 5120),
        (16 * 1024 + 64, 20 * 1024),
        (64 * 1024, 64 * 1024),
        (64 * 1024 + 64, 128 * 1024),
    ] {
        assert_eq!(snmalloc_block_size(len), block, "{len} bytes");
    }
}

#[test]
fn a_packed_box_is_aligned_and_ends_in_zeroed_slack() {
    for logical_len in [0, 1, 600, 4096, 14_000, 20_000, 40_000] {
        let packed =
            PageBox::try_new_zeroed_packed_in(&System, logical_len).expect("the heap serves it");
        assert!(
            packed.as_ptr().addr().is_multiple_of(PACKED_ALIGN),
            "{logical_len}"
        );
        assert_eq!(packed.logical_len(), logical_len);
        assert!(packed.len() >= logical_len + PACKED_SLACK, "{logical_len}");
        assert!(!packed.is_paged(), "{logical_len}");
        assert!(packed.as_slice().iter().all(|&byte| byte == 0));
    }
}

#[test]
fn a_packed_box_takes_whole_pages_where_a_block_is_no_smaller() {
    for logical_len in [
        16_300,
        PAGE_SIZE,
        2 * PAGE_SIZE,
        4 * PAGE_SIZE,
        100_000,
        300_000,
    ] {
        let packed =
            PageBox::try_new_zeroed_packed_in(&System, logical_len).expect("the heap serves it");
        assert_eq!(packed.len(), PageBox::padded_len(logical_len));
        assert!(packed.is_paged());
        assert!(packed.as_ptr().addr().is_multiple_of(PAGE_SIZE));
    }
    assert!(PageBox::try_new_zeroed_packed_in(&System, usize::MAX).is_none());
}
