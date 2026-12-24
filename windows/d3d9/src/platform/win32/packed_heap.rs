//! The heap of packed buffer backings: a Win32 heap of its own, apart from the image's allocator.
//!
//! A program that writes outside a packed buffer reaches its neighbours. In
//! snmalloc those could be any object of this image; here they are other
//! buffers' memory and the heap's own bookkeeping. Behind a buffer lies the
//! slack of its page box, ahead of it [`GUARD`] bytes nothing reads.
//!
//! Under Wine a growable heap starts at 64 KiB and about 20 KiB of tables, and
//! grows by regions of 1 MiB that double up to 15.8 MiB, committed as they
//! fill. It keeps freed blocks of the sizes in use for the next buffers: of a
//! shower of 41,000 released ones about 1 MiB came back, measured in a
//! large-address-aware 32-bit process with 4 GiB. A second snmalloc would take
//! about 34 MiB before its first block.
//!
//! The first buffer creates the heap and nothing destroys it. A buffer needs a
//! device, a device pins this image, and the process exit ends the process
//! before any teardown, so no block outlives its heap.

use core::{
    alloc::{GlobalAlloc, Layout},
    ffi::c_void,
    ptr::null_mut,
    sync::atomic::{AtomicBool, Ordering},
};
use std::sync::LazyLock;

use crate::LOG_TARGET;

const HEAP_ZERO_MEMORY: u32 = 0x8;

unsafe extern "system" {
    fn HeapCreate(options: u32, initial: usize, maximum: usize) -> *mut c_void;
    fn HeapAlloc(heap: *mut c_void, flags: u32, bytes: usize) -> *mut c_void;
    fn HeapFree(heap: *mut c_void, flags: u32, block: *mut c_void) -> i32;
}

/// The address of a block, stored [`HEADER`] bytes below the aligned pointer into it.
type BlockAddress = [u8; size_of::<usize>()];

/// Bytes ahead of every pointer that nothing reads, for a program that writes before its buffer.
const GUARD: usize = 64;
/// The least distance from a block to the pointer into it: the stored address and the guard.
const HEADER: usize = size_of::<BlockAddress>() + GUARD;
/// What `HeapAlloc` aligns to: 8 bytes on i686, 16 on `x86_64`.
const BLOCK_ALIGN: usize = 2 * size_of::<usize>();

/// A growable Win32 heap, by its handle, behind [`GlobalAlloc`] so a page box can own a block.
pub struct PackedHeap(usize);

/// The process's one such heap, which serves every device; `None` when Windows refused it.
pub fn packed_heap() -> Option<&'static PackedHeap> {
    /// Made by the first call and never destroyed.
    static HEAP: LazyLock<Option<PackedHeap>> = LazyLock::new(|| {
        // SAFETY: kernel32 export; no options, and sizes of 0 ask for a growable heap.
        let heap = unsafe { HeapCreate(0, 0, 0) };
        (!heap.is_null()).then_some(PackedHeap(heap as usize))
    });
    HEAP.as_ref()
}

/// Whether [`PackedHeap::allocate`] can have made `ptr`, aligned to `align`, in a block at `block`.
fn is_block_of(ptr: usize, block: usize, align: usize) -> bool {
    block.is_multiple_of(BLOCK_ALIGN)
        && ptr
            .checked_sub(block)
            .is_some_and(|ahead| (HEADER..HEADER + align).contains(&ahead))
}

/// Report, once per process, a block that stays allocated because its address was overwritten.
fn warn_leaked_block() {
    /// Set by the first report. The heap is the process's, and so is the program that damages it.
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        log::warn!(
            target: LOG_TARGET,
            "the program wrote more than {GUARD} bytes ahead of a vertex or index buffer, or past \
             the one before it; the memory of such a buffer is not freed"
        );
    }
}

impl PackedHeap {
    /// A block of `layout`, or null.
    ///
    /// The block is larger by [`HEADER`] and the alignment. Its address lies
    /// ahead of the guard, where a write just before the buffer misses it.
    fn allocate(&self, layout: Layout, flags: u32) -> *mut u8 {
        let Some(bytes) = layout.size().checked_add(HEADER + layout.align()) else {
            return null_mut();
        };
        // SAFETY: kernel32 export; the handle is a heap that is never destroyed.
        let block = unsafe { HeapAlloc(self.0 as *mut c_void, flags, bytes) }.cast::<u8>();
        if block.is_null() {
            return null_mut();
        }
        let ahead = (block.addr() + HEADER).next_multiple_of(layout.align()) - block.addr();
        // SAFETY: `ahead` is below `HEADER` plus the alignment, by which the block is larger.
        let aligned = unsafe { block.add(ahead) };
        // SAFETY: `ahead` is at least `HEADER`, so the address lies in the block.
        let address = unsafe { aligned.sub(HEADER) }.cast::<BlockAddress>();
        // SAFETY: as above, and nothing else owns the block yet.
        unsafe { address.write(block.addr().to_ne_bytes()) };
        aligned
    }
}

// SAFETY: `allocate` answers null or a block of the layout that nothing else
// owns, zeroed on request, and `dealloc` frees the address it stored or nothing.
unsafe impl GlobalAlloc for PackedHeap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.allocate(layout, 0)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        self.allocate(layout, HEAP_ZERO_MEMORY)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `allocate`, whose block starts `HEADER` bytes or more below it.
        let address = unsafe { ptr.sub(HEADER) }.cast::<BlockAddress>();
        // SAFETY: `allocate` wrote these bytes. A program may have since, so the value is checked.
        let block = usize::from_ne_bytes(unsafe { address.read() });
        if !is_block_of(ptr.addr(), block, layout.align()) {
            warn_leaked_block();
            return;
        }
        // SAFETY: kernel32 export; the block came from this heap and is freed once.
        unsafe { HeapFree(self.0 as *mut c_void, 0, block as *mut c_void) };
    }
}
