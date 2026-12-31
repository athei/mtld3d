//! Page-aligned, page-sized heap backing for dynamic VB/IB data.
//!
//! Metal's `newBufferWithBytesNoCopy:length:options:deallocator:` requires
//! both the backing pointer and the length to be page-aligned. 16 KiB
//! covers both Apple Silicon (16 KiB pages) and x86 macOS (4 KiB pages,
//! so a 16 KiB multiple is also 4 KiB-aligned).
//!
//! `logical_len` is the unrounded length the game sees through Lock; the
//! raw `len` is the rounded-up page multiple that Metal sees. Everything
//! past `logical_len` is padding — game writes never reach it, GPU reads
//! stay within the vertex/index stride × count the draw specifies.
//!
//! A packed box ([`PageBox::try_new_zeroed_packed_in`]) is the exception: memory
//! Metal never sees, which shares its pages with other blocks. It comes from a
//! heap of its own, never from the global allocator, whose blocks are this
//! library's objects: a program that writes past its buffer must not reach them.
//! Neither the recycle pool nor a lease to native code takes a packed box.
//!
//! A slot ([`PageBox::slot`]) is a part of a page that several index buffers share. Metal
//! wraps the whole page, never the slot (see [`crate::shared_pages`]).

#[cfg(perf_tracking)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::{
    alloc::{self, GlobalAlloc, Layout},
    ptr::NonNull,
    sync::{Arc, atomic::AtomicU32},
};

#[cfg(not(windows))]
use mtld3d_shared::encoder_wire::{LeaseCompletion, LeaseCompletionPtr};

use crate::shared_pages::PageSlot;

mod deferred;
pub use deferred::{DeferredFrees, FREES_PER_PRESENT, deferred_frees};

/// Bytes held by live `PageBox`es, always on: one add per alloc, one sub per free.
///
/// The address-space watch reports it next to the free-space figures, so a
/// 32-bit game's log says how much of the space is ours.
static PAGEBOX_LIVE_BYTES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// The most bytes live `PageBox`es have held in the global allocator at once.
///
/// The resource is process-wide: the page boxes of every device come from the
/// image's one global allocator, and this is the high-water mark of that one
/// heap's page boxes, not a per-device figure, so no device can own it. The
/// address-space watch sets it beside the heap's own peak, so a log can tell
/// a heap the allocator kept after a page-box peak from live blocks.
static PAGEBOX_PEAK_BYTES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// The part of [`PAGEBOX_LIVE_BYTES`] that came from a heap other than the global allocator.
///
/// The address-space watch takes it out of the page boxes it sets against
/// that allocator's committed bytes.
static PAGEBOX_OWN_HEAP_BYTES: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

/// Bytes live `PageBox`es hold in the global allocator.
#[must_use]
pub fn global_live_bytes() -> u64 {
    live_bytes().saturating_sub(PAGEBOX_OWN_HEAP_BYTES.load(core::sync::atomic::Ordering::Relaxed))
}

/// Bytes currently held by live `PageBox`es.
#[must_use]
pub fn live_bytes() -> u64 {
    PAGEBOX_LIVE_BYTES.load(core::sync::atomic::Ordering::Relaxed)
}

/// The most bytes live `PageBox`es have held in the global allocator at once.
#[must_use]
pub fn peak_bytes() -> u64 {
    PAGEBOX_PEAK_BYTES.load(core::sync::atomic::Ordering::Relaxed)
}

/// The counter [`live_bytes`] reads, for a reader in another linkage unit.
///
/// Each linkage unit has its own copy of this crate and of the counter, so
/// the native encoder reads `d3d9.dll`'s through this address, which the
/// device passes at encoder creation. The static lives as long as the image.
#[must_use]
pub const fn live_bytes_counter() -> &'static core::sync::atomic::AtomicU64 {
    &PAGEBOX_LIVE_BYTES
}

/// Cumulative count of `PageBox` allocations served by the global allocator.
#[cfg(perf_tracking)]
static PAGEBOX_ALLOCS: AtomicU64 = AtomicU64::new(0);
/// Cumulative padded bytes behind `PAGEBOX_ALLOCS`.
#[cfg(perf_tracking)]
static PAGEBOX_ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
/// Cumulative count of `PageBox` frees returned to the global allocator.
#[cfg(perf_tracking)]
static PAGEBOX_FREES: AtomicU64 = AtomicU64::new(0);
/// Cumulative padded bytes behind `PAGEBOX_FREES`.
#[cfg(perf_tracking)]
static PAGEBOX_FREE_BYTES: AtomicU64 = AtomicU64::new(0);
/// Subset of `PAGEBOX_ALLOCS` that snmalloc cannot serve from its cache.
///
/// See [`bypasses_local_cache`]: each one costs a commit on the way in
/// and a decommit on the way out. `PageBoxPool` hits never reach here,
/// so what this counts is traffic no pool is currently absorbing.
#[cfg(perf_tracking)]
static PAGEBOX_UNCACHED_ALLOCS: AtomicU64 = AtomicU64::new(0);

/// Count one `PageBox` allocation of `len` padded bytes.
///
/// Relaxed bumps on process-wide statics: the constructors run on the API
/// thread and the encoder thread (padded blit staging), so per-frame
/// counter homes would need two copies. Cheap enough to stay ungated.
#[cfg(perf_tracking)]
fn note_alloc(len: usize) {
    PAGEBOX_ALLOCS.fetch_add(1, Ordering::Relaxed);
    PAGEBOX_ALLOC_BYTES.fetch_add(len as u64, Ordering::Relaxed);
    if bypasses_local_cache(len) {
        PAGEBOX_UNCACHED_ALLOCS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Twin of `note_alloc`: compiles away without `perf_tracking`.
#[cfg(not(perf_tracking))]
const fn note_alloc(_len: usize) {}

/// Count one `PageBox` free of `len` padded bytes.
///
/// Same statics discipline as `note_alloc`; called from `Drop`, which can
/// run on either thread.
#[cfg(perf_tracking)]
fn note_free(len: usize) {
    PAGEBOX_FREES.fetch_add(1, Ordering::Relaxed);
    PAGEBOX_FREE_BYTES.fetch_add(len as u64, Ordering::Relaxed);
}

/// Twin of `note_free`: compiles away without `perf_tracking`.
#[cfg(not(perf_tracking))]
const fn note_free(_len: usize) {}

/// Snapshot of the cumulative `PageBox` allocator-traffic counters.
///
/// All values are process-wide and monotonically increasing since start;
/// consumers delta two snapshots to get a window. `frees` lags `allocs`
/// by the number of live boxes.
pub struct PageBoxVolume {
    pub allocs: u64,
    pub alloc_bytes: u64,
    pub frees: u64,
    pub free_bytes: u64,
    /// Subset of `allocs` that missed snmalloc's per-thread cache.
    ///
    /// Each one is a commit/decommit syscall round trip rather than a
    /// buddy operation, so this is the count worth driving to zero. See
    /// [`bypasses_local_cache`].
    pub uncached_allocs: u64,
}

impl Default for PageBoxVolume {
    fn default() -> Self {
        Self::new()
    }
}

impl PageBoxVolume {
    /// All-zero snapshot, doubling as the "no baseline yet" sentinel.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            allocs: 0,
            alloc_bytes: 0,
            frees: 0,
            free_bytes: 0,
            uncached_allocs: 0,
        }
    }

    /// True when nothing has ever been counted.
    ///
    /// A real process is never at zero after the first buffer create, so
    /// this identifies a fresh baseline (or the `not(perf_tracking)` twin).
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        self.allocs == 0 && self.frees == 0
    }

    /// Element-wise `self - prev`, saturating.
    ///
    /// Turns two cumulative snapshots into a per-window volume.
    #[must_use]
    pub const fn delta(&self, prev: &Self) -> Self {
        Self {
            allocs: self.allocs.saturating_sub(prev.allocs),
            alloc_bytes: self.alloc_bytes.saturating_sub(prev.alloc_bytes),
            frees: self.frees.saturating_sub(prev.frees),
            free_bytes: self.free_bytes.saturating_sub(prev.free_bytes),
            uncached_allocs: self.uncached_allocs.saturating_sub(prev.uncached_allocs),
        }
    }
}

/// Snapshot the cumulative `PageBox` traffic counters (Relaxed loads).
///
/// The counters only ever grow, so a delta between two snapshots is the
/// traffic that reached the global allocator in between: a recycle path
/// that reuses boxes without dropping them is invisible here by design.
#[cfg(perf_tracking)]
#[must_use]
pub fn pagebox_volume() -> PageBoxVolume {
    PageBoxVolume {
        allocs: PAGEBOX_ALLOCS.load(Ordering::Relaxed),
        alloc_bytes: PAGEBOX_ALLOC_BYTES.load(Ordering::Relaxed),
        frees: PAGEBOX_FREES.load(Ordering::Relaxed),
        free_bytes: PAGEBOX_FREE_BYTES.load(Ordering::Relaxed),
        uncached_allocs: PAGEBOX_UNCACHED_ALLOCS.load(Ordering::Relaxed),
    }
}

/// Twin of `pagebox_volume`: no counters exist without `perf_tracking`.
#[cfg(not(perf_tracking))]
#[must_use]
pub const fn pagebox_volume() -> PageBoxVolume {
    PageBoxVolume::new()
}

/// Apple Silicon page size.
///
/// Metal's `newBufferWithBytesNoCopy` demands the backing be page-aligned +
/// page-sized; 16 KiB satisfies both `ASi` and x86 macOS.
pub const PAGE_SIZE: usize = 16 * 1024;

/// Alignment of a packed box: a cache line.
///
/// Programs copy into a locked buffer with aligned SSE stores, and D3D9 on Windows
/// aligns a vertex buffer's pointer to 16 bytes at least.
pub const PACKED_ALIGN: usize = 64;

/// Bytes a packed box keeps behind its logical end, for a program that writes past it.
///
/// They also protect the next block of the slab from that, and this one's from a
/// program that writes ahead of its pointer.
pub const PACKED_SLACK: usize = 64;

/// The largest block snmalloc serves from a slab, on every supported target.
const SNMALLOC_SLAB_MAX_BYTES: usize = 64 * 1024;

/// snmalloc's per-thread large-object cache budget, in bytes.
///
/// `LocalCacheSizeBits = 21` in the vendored `backend/base_constants.h`,
/// with no target `#ifdef` around it, so the budget is the same on every
/// target we build. This is the cache *budget*, not an allocation-size
/// cutoff: a chunk that large cannot fit inside the budget, so
/// `backend_helpers/largebuddyrange.h` forwards both its alloc and its
/// free past the thread-local buddy to `CommitRange`, turning every
/// alloc into a `VirtualAlloc(MEM_COMMIT)` and every free into a
/// `VirtualFree(MEM_DECOMMIT)`.
pub const SNMALLOC_LOCAL_CACHE_BYTES: usize = 2 * 1024 * 1024;

/// Chunk size snmalloc serves a large request from.
///
/// `large_size_to_chunk_size` is `bits::next_pow2` in the vendored
/// `ds/sizeclasstable.h`, so a large request rounds up to the next
/// power of two. That rounding is why the uncached band starts well
/// below [`SNMALLOC_LOCAL_CACHE_BYTES`].
///
/// Only meaningful above the small-sizeclass ceiling; below it snmalloc
/// serves size classes from slabs. That ceiling is 64 KiB on every supported
/// target, so callers that depend on the exact value must stay above 64 KiB.
#[must_use]
pub const fn snmalloc_chunk_size(padded: usize) -> usize {
    padded.next_power_of_two()
}

/// What snmalloc takes for a block of `len` bytes.
///
/// A slab's size classes are four to each power of two; above them a block
/// takes a chunk of its own ([`snmalloc_chunk_size`]).
#[must_use]
pub const fn snmalloc_block_size(len: usize) -> usize {
    if len > SNMALLOC_SLAB_MAX_BYTES {
        return snmalloc_chunk_size(len);
    }
    len.next_multiple_of(len.next_power_of_two() / 8)
}

/// Does an allocation of `padded` bytes miss snmalloc's per-thread cache?
///
/// True means every alloc/free pair at this size is a commit/decommit
/// syscall round trip instead of a thread-local buddy operation.
///
/// The effective cutoff is *over 1 MiB*, derived rather than written
/// down so that it tracks both upstream facts automatically:
///
/// | `padded` | [`snmalloc_chunk_size`] | result |
/// |---|---|---|
/// | 1 MiB | 1 MiB | `false`, cached |
/// | 1 MiB + 1 | 2 MiB | `true`, uncached |
/// | 2.75 MB | 4 MiB | `true`, uncached |
///
/// Hardcoding 1 MiB instead would go stale the moment either the budget
/// or the rounding rule changed, with nothing to catch it.
///
/// Upstream tests `>= mask_bits(21)`, i.e. `2^21 - 1`, where this tests
/// `>= 2^21`. The two agree on every input, because the argument is
/// always a power of two and none lies in between.
#[must_use]
pub const fn bypasses_local_cache(padded: usize) -> bool {
    snmalloc_chunk_size(padded) >= SNMALLOC_LOCAL_CACHE_BYTES
}

/// Monotonic identity for every fresh [`PageBox`] allocation.
///
/// The global allocator can hand a freed allocation's address back to a
/// later one, and a `bytesNoCopy` `MTLBuffer` cached against the address
/// alone would then pair GPU-pinned pages of the dead allocation with CPU
/// writes into the new one. The generation names the allocation, not the
/// address, so identity checks survive address reuse. A pool re-acquire
/// keeps the parked allocation's value: parked pages were never freed, so
/// they stay resident and coherent.
static PAGE_BOX_GENERATION: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// RAII wrapper around a page-aligned byte region from a [`PageSource`].
///
/// Sized to the next page multiple of `logical_len`; both the raw pointer
/// and the reported length are safe to hand to Metal via
/// `newBufferWithBytesNoCopy:`. A packed box is neither page-aligned nor a page
/// multiple and must not go to Metal; [`PageBox::is_paged`] tells them apart.
pub struct PageBox {
    ptr: NonNull<u8>,
    /// Rounded-up page multiple, or a packed box's bytes with their slack.
    ///
    /// What `len()` reports and, of a box that [`PageBox::is_paged`], what the `MTLBuffer` wraps.
    len: usize,
    /// Original request from the caller. Game's visible buffer length.
    logical_len: usize,
    /// Allocator ownership or a guest lease acknowledged when the last native reader leaves.
    ownership: PageOwnership,
    /// This allocation's [`PAGE_BOX_GENERATION`] stamp.
    generation: u64,
    /// Upload jobs and emitted reads, excluding cached buffer-wrapper owners.
    readers: AtomicU32,
}

/// Where a [`PageBox`]'s pages come from.
///
/// `d3d9` names its platform's source for every box it allocates; everything
/// else takes the global allocator through the constructors without `_in`.
/// A native host can give the library address space of its own for the
/// memory `Lock` returns, which `d3d9` then allocates from a heap of its own.
#[derive(Clone, Copy)]
pub enum PageSource {
    /// The global allocator.
    Global,
    /// An allocator of its own; a box frees to the heap it came from.
    Heap(&'static (dyn GlobalAlloc + Sync)),
}

impl PageSource {
    /// `layout`'s allocation from this source, zeroed on request; null when it fails.
    ///
    /// # Safety
    ///
    /// `layout` has a nonzero size.
    unsafe fn alloc(self, layout: Layout, zeroed: bool) -> *mut u8 {
        match (self, zeroed) {
            // SAFETY: the caller's nonzero size.
            (Self::Global, false) => unsafe { alloc::alloc(layout) },
            // SAFETY: the caller's nonzero size.
            (Self::Global, true) => unsafe { alloc::alloc_zeroed(layout) },
            // SAFETY: the caller's nonzero size.
            (Self::Heap(heap), false) => unsafe { heap.alloc(layout) },
            // SAFETY: the caller's nonzero size.
            (Self::Heap(heap), true) => unsafe { heap.alloc_zeroed(layout) },
        }
    }
}

/// The runtime responsible for releasing a page allocation.
enum PageOwnership {
    Native(Layout),
    /// An allocation of a heap of its own, freed to that heap.
    Heap(Layout, &'static (dyn GlobalAlloc + Sync)),
    /// A part of a shared page, which counts the page's bytes and frees them.
    Slot(PageSlot),
    #[cfg(not(windows))]
    Guest {
        completion: LeaseCompletionPtr,
        readers: u64,
    },
}

/// Every vertex and index buffer has a [`PageBox`] inside, so a slot must not make one larger.
const _: () =
    assert!(size_of::<PageOwnership>() == size_of::<(Layout, &'static (dyn GlobalAlloc + Sync))>());

// SAFETY: The allocation is owned here or pinned by a guest lease until Drop.
// The constructors require externally synchronized access to its bytes, and
// the guest completion cell is atomic. Moving the owner preserves that contract.
unsafe impl Send for PageBox {}
// SAFETY: same as Send above — `&PageBox` only exposes the raw pointer, so
// `Sync` requires the same caller-synchronized contract.
unsafe impl Sync for PageBox {}

impl PageBox {
    /// Allocate `logical_len` bytes rounded up to the next page multiple.
    ///
    /// Contents are uninitialized. For any caller that returns the
    /// pointer to the game, the game is expected to write every byte it
    /// later reads.
    ///
    /// # Panics
    ///
    /// Panics when the allocation fails. Both profiles build with
    /// `panic = "abort"`, so this aborts either way, but panicking runs
    /// the panic hook first, which dumps the crumb ring
    /// (`std::alloc::handle_alloc_error` would abort straight away with no
    /// trace). Every allocation is infallible this way except two, which go
    /// through [`Self::try_new_uninit`] and [`Self::try_new_zeroed`]: the
    /// system-memory copy a resource gets at creation, so the create can answer
    /// `E_OUTOFMEMORY` as D3D9 does, and a chunk of the texture upload-snapshot
    /// arena, whose refusal leaves the upload reading its staging. Otherwise
    /// there is no recovery to attempt past creation: retained VB/IB bytes are
    /// bounded proactively by the retention cap long before the address space
    /// runs out.
    #[must_use]
    pub fn new_uninit(logical_len: usize) -> Self {
        Self::new_uninit_in(PageSource::Global, logical_len)
    }

    /// [`Self::new_uninit`] from `source`.
    ///
    /// # Panics
    ///
    /// Same allocation-failure contract as `new_uninit`.
    #[must_use]
    pub fn new_uninit_in(source: PageSource, logical_len: usize) -> Self {
        Self::try_new_uninit_in(source, logical_len).expect("PageBox alloc failed")
    }

    /// Same as `new_uninit` but zero-initializes the full padded region.
    ///
    /// Used by VB/IB creation so a first-draw-before-Lock sees defined
    /// bytes. Costs one `bzero` per buffer create, negligible compared
    /// to the alternative of every rename paying for the same zero init.
    ///
    /// # Panics
    ///
    /// Same allocation-failure contract as `new_uninit`.
    #[must_use]
    pub fn new_zeroed(logical_len: usize) -> Self {
        Self::new_zeroed_in(PageSource::Global, logical_len)
    }

    /// [`Self::new_zeroed`] from `source`.
    ///
    /// # Panics
    ///
    /// Same allocation-failure contract as `new_uninit`.
    #[must_use]
    pub fn new_zeroed_in(source: PageSource, logical_len: usize) -> Self {
        Self::try_new_zeroed_in(source, logical_len).expect("PageBox alloc failed")
    }

    /// [`Self::new_uninit`] that answers `None` where that one panics.
    ///
    /// For the two allocations with a fallback: a length whose page-rounded
    /// layout the platform cannot express, or an allocation the allocator
    /// refuses, is `None`, which a resource create answers with
    /// `E_OUTOFMEMORY` and the upload-snapshot arena with an upload from the
    /// staging.
    #[must_use]
    pub fn try_new_uninit(logical_len: usize) -> Option<Self> {
        Self::try_new_uninit_in(PageSource::Global, logical_len)
    }

    /// [`Self::try_new_uninit`] from `source`.
    #[must_use]
    pub fn try_new_uninit_in(source: PageSource, logical_len: usize) -> Option<Self> {
        Self::try_alloc(
            source,
            logical_len,
            Self::try_layout_for(logical_len)?,
            false,
        )
    }

    /// [`Self::new_zeroed`] that answers `None` where that one panics.
    ///
    /// The same fallback-only contract as [`Self::try_new_uninit`].
    #[must_use]
    pub fn try_new_zeroed(logical_len: usize) -> Option<Self> {
        Self::try_new_zeroed_in(PageSource::Global, logical_len)
    }

    /// [`Self::try_new_zeroed`] from `source`.
    #[must_use]
    pub fn try_new_zeroed_in(source: PageSource, logical_len: usize) -> Option<Self> {
        Self::try_alloc(
            source,
            logical_len,
            Self::try_layout_for(logical_len)?,
            true,
        )
    }

    /// A zeroed box from `heap` for memory only the CPU reads, which needs no page to itself.
    ///
    /// Aligned to [`PACKED_ALIGN`], with [`PACKED_SLACK`] zeroed bytes behind the
    /// logical length. `None` when that saves nothing over whole pages, or the
    /// heap has no memory.
    #[must_use]
    pub fn try_new_zeroed_packed_in(
        heap: &'static (dyn GlobalAlloc + Sync),
        logical_len: usize,
    ) -> Option<Self> {
        let layout = Self::try_packed_layout_for(logical_len)?;
        Self::try_alloc(PageSource::Heap(heap), logical_len, layout, true)
    }

    /// A box of `logical_len` bytes from `source`, zeroed on request; `None` when that fails.
    ///
    /// Boxes that wait to be freed make way for it ([`DeferredFrees::allocate`]).
    fn try_alloc(
        source: PageSource,
        logical_len: usize,
        layout: Layout,
        zeroed: bool,
    ) -> Option<Self> {
        let len = layout.size();
        let ptr = deferred_frees().allocate(len, || {
            // SAFETY: neither layout function returns a zero size.
            NonNull::new(unsafe { source.alloc(layout, zeroed) })
        })?;
        let ownership = match source {
            PageSource::Global => PageOwnership::Native(layout),
            PageSource::Heap(heap) => PageOwnership::Heap(layout, heap),
        };
        Some(Self::adopt(ptr, len, logical_len, ownership))
    }

    /// Wrap a fresh allocation owned as `ownership` and count it.
    fn adopt(ptr: NonNull<u8>, len: usize, logical_len: usize, ownership: PageOwnership) -> Self {
        note_alloc(len);
        if matches!(ownership, PageOwnership::Heap(..)) {
            PAGEBOX_OWN_HEAP_BYTES.fetch_add(len as u64, core::sync::atomic::Ordering::Relaxed);
        }
        PAGEBOX_LIVE_BYTES.fetch_add(len as u64, core::sync::atomic::Ordering::Relaxed);
        PAGEBOX_PEAK_BYTES.fetch_max(global_live_bytes(), core::sync::atomic::Ordering::Relaxed);
        Self {
            ptr,
            len,
            logical_len,
            ownership,
            generation: PAGE_BOX_GENERATION.fetch_add(1, core::sync::atomic::Ordering::Relaxed) + 1,
            readers: AtomicU32::new(0),
        }
    }

    /// Whether a queued, replayable or in-flight upload still reads these pages.
    #[must_use]
    pub fn has_readers(&self) -> bool {
        self.reader_count()
            .load(core::sync::atomic::Ordering::Acquire)
            != 0
    }

    /// Borrow pages retained by the guest until this lease is acknowledged.
    ///
    /// Native wrappers may retain the resulting box but cannot recycle its allocation.
    ///
    /// # Safety
    ///
    /// `ptr` names a `len`-byte allocation with `PAGE_SIZE` alignment, `len` is a
    /// nonzero page multiple, and `logical_len <= len`. Every range the consumer
    /// reads must be initialized, as with an owned `new_uninit` allocation;
    /// transferring a lease does not initialize unused pages or padding. The caller keeps the
    /// allocation and the aligned completion cell alive until the completion is
    /// observed with Acquire ordering. The lease grants the same externally
    /// synchronized access as an owned box, and this is its sole native owner.
    /// `readers` names the original box's aligned `AtomicU32` reader count and
    /// stays alive for the same lease. A read guard must already exist before
    /// publication whenever the native consumer will acquire a new read.
    #[must_use]
    #[cfg(not(windows))]
    pub const unsafe fn from_guest_lease(
        ptr: NonNull<u8>,
        len: usize,
        logical_len: usize,
        generation: u64,
        completion: LeaseCompletionPtr,
        readers: u64,
    ) -> Self {
        Self {
            ptr,
            len,
            logical_len,
            ownership: PageOwnership::Guest {
                completion,
                readers,
            },
            generation,
            readers: AtomicU32::new(0),
        }
    }

    /// Wrap a slot of a shared page.
    ///
    /// Zeroes the slack behind `logical_len`; the bytes before it stay the last owner's.
    /// `generation` is the page's, since the page is what Metal wraps.
    ///
    /// # Safety
    ///
    /// `ptr` names `len` bytes inside the page `slot` keeps, with `logical_len <= len`, which
    /// nothing else uses while `slot` lives.
    #[must_use]
    pub const unsafe fn from_slot(
        ptr: NonNull<u8>,
        len: usize,
        logical_len: usize,
        generation: u64,
        slot: PageSlot,
    ) -> Self {
        // SAFETY: `logical_len <= len`, so this stays in the caller's `len` bytes.
        let slack = unsafe { ptr.add(logical_len) };
        // SAFETY: the rest of the caller's bytes, which nothing else uses.
        unsafe { slack.write_bytes(0, len - logical_len) };
        Self {
            ptr,
            len,
            logical_len,
            ownership: PageOwnership::Slot(slot),
            generation,
            readers: AtomicU32::new(0),
        }
    }

    /// The slot of a shared page behind this box, `None` for a box with memory of its own.
    #[must_use]
    pub const fn slot(&self) -> Option<&PageSlot> {
        match &self.ownership {
            PageOwnership::Slot(slot) => Some(slot),
            _ => None,
        }
    }

    /// Whether the bytes behind the logical end are all zero, as a slot is handed out with.
    #[must_use]
    pub fn slack_is_clean(&self) -> bool {
        self.as_slice()[self.logical_len..]
            .iter()
            .fold(0, |seen, byte| seen | byte)
            == 0
    }

    /// Whether these pages came from `source`, and so free to it.
    ///
    /// A guest lease owns no allocation, so it comes from no source.
    #[must_use]
    pub fn is_from(&self, source: PageSource) -> bool {
        match (&self.ownership, source) {
            (PageOwnership::Native(_), PageSource::Global) => true,
            (PageOwnership::Heap(_, own), PageSource::Heap(heap)) => {
                core::ptr::addr_eq(core::ptr::from_ref(*own), core::ptr::from_ref(heap))
            }
            (PageOwnership::Slot(slot), source) => slot.is_from(source),
            _ => false,
        }
    }

    /// Address of the fixed-width reader count kept alive by a page lease.
    #[must_use]
    pub fn reader_count_ptr(&self) -> u64 {
        core::ptr::from_ref(self.reader_count()) as u64
    }

    const fn reader_count(&self) -> &AtomicU32 {
        match &self.ownership {
            PageOwnership::Native(_) | PageOwnership::Heap(..) | PageOwnership::Slot(_) => {
                &self.readers
            }
            #[cfg(not(windows))]
            PageOwnership::Guest { readers, .. } => {
                // SAFETY: from_guest_lease pins the original aligned counter until Drop.
                unsafe { &*(*readers as *const AtomicU32) }
            }
        }
    }

    #[must_use]
    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub const fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// The allocation's identity stamp (see `PAGE_BOX_GENERATION`).
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Borrow the full padded region as a slice.
    ///
    /// Matches `Box<[u8]>`'s deref semantic: callers that consume `&[u8]`
    /// see exactly the same byte range.
    #[must_use]
    pub const fn as_slice(&self) -> &[u8] {
        // SAFETY: The allocator or guest lease keeps these initialized bytes
        // alive through this borrow, under the constructor's access contract.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Mutable counterpart of `as_slice`.
    ///
    /// Caller takes the unique-borrow guarantee from `&mut self`.
    pub const fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: The allocator or guest lease keeps these bytes alive and
        // the constructor's access contract makes this mutable borrow exclusive.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Zero the first `logical_len` bytes, the ones a lock or an upload can reach, in one memset.
    ///
    /// The padding past them up to the page multiple is left as it is: no lock
    /// pitch, upload or read back reaches it.
    pub const fn zero_logical(&mut self) {
        // SAFETY: the allocation spans `len >= logical_len` writable bytes, and
        // `&mut self` makes the write exclusive under the constructor's access
        // contract.
        unsafe { self.ptr.as_ptr().write_bytes(0, self.logical_len) };
    }

    /// Padded length: a page multiple, except for a packed box and a slot ([`Self::is_paged`]).
    ///
    /// This is what the Metal `MTLBuffer` wrapper of a paged box sees.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the box is whole pages, as Metal and a lease need; a packed box and a slot are not.
    #[must_use]
    pub const fn is_paged(&self) -> bool {
        self.len.is_multiple_of(PAGE_SIZE)
    }

    /// Original `logical_len` the caller requested.
    ///
    /// What the game sees through Lock.
    #[must_use]
    pub const fn logical_len(&self) -> usize {
        self.logical_len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.logical_len == 0
    }

    /// Padded length a `logical_len` request allocates (next page multiple, min one page).
    ///
    /// Public so the recycle pool can classify a request by the padded
    /// size the constructors would produce, without allocating.
    ///
    /// # Panics
    ///
    /// Panics when rounding up overflows `usize` — unreachable for any
    /// length a 32-bit D3D9 buffer can carry.
    #[must_use]
    pub fn padded_len(logical_len: usize) -> usize {
        logical_len
            .max(1)
            .div_ceil(PAGE_SIZE)
            .checked_mul(PAGE_SIZE)
            .expect("PageBox length overflow")
    }

    /// Retarget a recycled box to a new request of the same padded size.
    ///
    /// Only the logical length changes; pointer, padded length, and layout
    /// stay. Contents are stale bytes from the previous owner, the same
    /// caller contract as `new_uninit`.
    pub fn set_logical_len(&mut self, logical_len: usize) {
        debug_assert_eq!(
            Self::padded_len(logical_len),
            self.len,
            "recycled PageBox must keep its padded length"
        );
        self.logical_len = logical_len;
    }

    /// The page-multiple layout of a `logical_len` request, `None` past what a layout holds.
    fn try_layout_for(logical_len: usize) -> Option<Layout> {
        // A zero-length PageBox is still allocated at one page so the
        // returned pointer is non-null and the MTLBuffer wrap doesn't
        // choke on length=0.
        let padded = logical_len
            .max(1)
            .div_ceil(PAGE_SIZE)
            .checked_mul(PAGE_SIZE)?;
        Layout::from_size_align(padded, PAGE_SIZE).ok()
    }

    /// The layout of a packed `logical_len` request, `None` where that saves nothing over pages.
    fn try_packed_layout_for(logical_len: usize) -> Option<Layout> {
        let paged = Self::try_layout_for(logical_len)?;
        let packed = (logical_len + PACKED_SLACK).next_multiple_of(PACKED_ALIGN);
        if snmalloc_block_size(packed) >= paged.size() {
            return None;
        }
        Layout::from_size_align(packed, PACKED_ALIGN).ok()
    }

    /// Count this box's pages as freed, ahead of their free.
    fn note_freed(&self) {
        note_free(self.len);
        PAGEBOX_LIVE_BYTES.fetch_sub(self.len as u64, core::sync::atomic::Ordering::Relaxed);
        if matches!(self.ownership, PageOwnership::Heap(..)) {
            PAGEBOX_OWN_HEAP_BYTES
                .fetch_sub(self.len as u64, core::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl Drop for PageBox {
    fn drop(&mut self) {
        match &self.ownership {
            PageOwnership::Native(layout) => {
                self.note_freed();
                // SAFETY: same layout used to alloc; pointer came from that
                // allocator; nothing else owns this allocation.
                unsafe { alloc::dealloc(self.ptr.as_ptr(), *layout) };
            }
            PageOwnership::Heap(layout, heap) => {
                self.note_freed();
                // SAFETY: the pointer came from this heap for this layout,
                // and nothing else owns the allocation.
                unsafe { heap.dealloc(self.ptr.as_ptr(), *layout) };
            }
            PageOwnership::Slot(_) => {}
            #[cfg(not(windows))]
            PageOwnership::Guest { completion, .. } => {
                // SAFETY: from_guest_lease keeps this cell alive until this final acknowledgment.
                let completion = unsafe { &*(completion.raw() as *const LeaseCompletion) };
                completion.publish();
            }
        }
    }
}

/// A queued, replayable or in-flight read of a `PageBox`.
///
/// The owning `Arc` keeps the allocation alive. Its separate reader count lets
/// a writer distinguish reads from cached wrappers that only keep pages alive.
/// New reads must be acquired before publication to another thread, or from
/// an already-held read, so a writer observing zero cannot race a new reader.
pub struct PageBoxRead {
    backing: Arc<PageBox>,
}

impl PageBoxRead {
    /// Acquire one published read of an allocation.
    ///
    /// # Panics
    ///
    /// Panics if the fixed-width shared reader count is exhausted.
    #[must_use]
    pub fn new(backing: Arc<PageBox>) -> Self {
        // The fixed-width count is shared across PE and native runtimes. Reject
        // exhaustion rather than publishing a wrapped zero to a guest writer.
        backing
            .reader_count()
            .try_update(
                core::sync::atomic::Ordering::Relaxed,
                core::sync::atomic::Ordering::Relaxed,
                |count| count.checked_add(1),
            )
            .expect("PageBox reader count exhausted");
        Self { backing }
    }

    #[must_use]
    pub const fn backing(&self) -> &Arc<PageBox> {
        &self.backing
    }
}

impl Drop for PageBoxRead {
    fn drop(&mut self) {
        // Construction increments once and the guard is move-only,
        // so every drop has exactly one outstanding increment to release.
        self.backing
            .reader_count()
            .fetch_sub(1, core::sync::atomic::Ordering::Release);
    }
}

#[cfg(test)]
#[cfg(target_os = "macos")]
mod tests;
