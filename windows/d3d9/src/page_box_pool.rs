//! Process-wide instance of the `PageBox` recycle pool.
//!
//! One static rather than per-device state, on two of the accepted
//! arguments. The VB/IB lane outlives every object: it keeps pages
//! committed across the global allocator, which is process-wide by nature,
//! and a box one device retired serves the next device's renames. The byte
//! cap bounds one process-wide resource, the 32-bit address space, and the
//! texture staging lane shares it, so both lanes live under the one cap.
//! A staging lease carries the pool as a `&'static` reference because it
//! can retire, and hand over the last owner of its pages, after the
//! texture that allocated them was released. The staging lane's contents
//! still end with a device: `EncoderThread::shutdown` drains the lane once
//! native destruction has retired every lease, and a texture detached from
//! its device drops its staging instead of parking it. The drain empties
//! the whole process-wide lane, so a device that is still alive loses its
//! parked boxes too (warm pages, not correctness).
//!
//! Pops run inside D3D9 calls (`DeviceInner::alloc_backing_capped`,
//! `DeviceInner::alloc_upload_copy_capped` and texture staging creation);
//! pushes run at lease retirement, under the device's retirement lock, and
//! at texture release or Lock-rename.

use std::sync::LazyLock;

use mtld3d_core::{
    config::DEFAULT_PAGEBOX_POOL_CAP_BYTES,
    page_box::{PageBox, PageSource},
    page_box_pool::PageBoxPool,
};

/// The pool, at the default cap until a `Direct3DCreate9` applies `memory.pageboxPoolCapMB`.
///
/// A cap of 0 disables the pool: `acquire` never hits and `recycle`
/// hands every box back for a plain drop, restoring the
/// everything-through-the-allocator behaviour (the measured baseline
/// arm of the warm-page A/B). Its staging comes from Lock memory, the
/// source of every whole-page box a `Lock` can return. The first use is in a
/// `Direct3DCreate9`, after it made that source final.
pub static PAGEBOX_POOL: LazyLock<PageBoxPool> = LazyLock::new(|| {
    PageBoxPool::with_source(
        usize::try_from(DEFAULT_PAGEBOX_POOL_CAP_BYTES).unwrap_or(usize::MAX),
        crate::platform::lock_pages(),
    )
});

/// Check, in builds with debug assertions, that memory a `Lock` returns is Lock memory.
///
/// Called with the box behind every pointer handed to the program. A native
/// host's guest can only address the range it named, and upload copies come
/// from outside it. A packed buffer's copy comes from the platform's heap for
/// those, which is that same range on a native host.
pub fn debug_assert_lock_memory(pages: &PageBox) {
    debug_assert!(
        pages.is_from(crate::platform::lock_pages())
            || crate::platform::packed_heap()
                .is_some_and(|heap| pages.is_from(PageSource::Heap(heap))),
        "a Lock returns memory that did not come from Lock memory"
    );
}
