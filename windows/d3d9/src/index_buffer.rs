//! `IDirect3DIndexBuffer9` COM wrapper.
//!
//! Mirrors `vertex_buffer.rs`; the vtable type, the `fvf` → `format` field
//! swap and the reported resource type differ, and so does a contended
//! plain partial `Lock` of a `Direct` buffer, which is settled against the
//! index bytes queued draws read rather than handed back in place. A
//! `D3DLOCK_NOOVERWRITE` `Lock` is settled the same way against the reads
//! queued before the last `Lock` without that flag, which its promise does
//! not cover (`settle_index_lock`).

use core::ffi::c_void;
use std::{borrow::Cow, sync::atomic::Ordering};

use mtld3d_core::{
    buffer_backing::{
        BackingBinding, BackingState, BufferBacking, classify_backing, frees_backing_at_release,
        may_release_backing, new_backing,
    },
    buffer_rename::{
        BufferMapMode, IndexLockParams, IndexLockPlan, PreserveKind, index_lock_skips_reads,
        may_trust_lock_bounds, record_lock_boundary, records_dirty_range, retire_awaited_reads,
        settle_index_lock,
    },
    dirty_range::DirtyRange,
    ids::BufferId,
    open_locks::{LockEnd, OpenLocks},
    page_box::PageBox,
    pending_reads::PendingReads,
};
use mtld3d_shared::{InPtr, InPtrMut, OutPtr, ValueIn};
use mtld3d_types::{
    D3DFMT_INDEX32, D3DINDEXBUFFER_DESC, D3DLOCK_DISCARD, D3DLOCK_KNOWN_BITS, D3DLOCK_READONLY,
    D3DRTYPE_INDEXBUFFER, Guid, IDirect3DIndexBuffer9Vtbl,
};

use super::{
    D3D_OK, D3DERR_INVALIDCALL,
    com_ref::ComUnknown,
    device::{DeviceInner, await_frame_seq},
    private_data::PrivateDataStore,
};

static DIRECT3D_INDEX_BUFFER9_VTBL: IDirect3DIndexBuffer9Vtbl = IDirect3DIndexBuffer9Vtbl {
    query_interface: ib_query_interface,
    add_ref: ib_add_ref,
    release: ib_release,
    get_device: ib_get_device,
    set_private_data: ib_set_private_data,
    get_private_data: ib_get_private_data,
    free_private_data: ib_free_private_data,
    set_priority: ib_set_priority,
    get_priority: ib_get_priority,
    pre_load: ib_pre_load,
    get_type: ib_get_type,
    lock: ib_lock,
    unlock: ib_unlock,
    get_desc: ib_get_desc,
};

#[repr(C)]
pub struct Direct3DIndexBuffer9 {
    vtbl: *const IDirect3DIndexBuffer9Vtbl,
    refcount: u32,
    /// Device-internal "bound slot" refcount, kept in sync by `CachedComPtr<_, Bound>`.
    ///
    /// The wrapper is destroyed only when both `refcount` and
    /// `private_refcount` reach zero.
    private_refcount: u32,
    inner: *mut IndexBufferInner,
}

pub struct IndexBufferInner {
    device_inner: *mut DeviceInner,
    buffer_id: BufferId,
    length: u32,
    usage: u32,
    format: u32,
    pool: u32,
    /// GUID-keyed application private data (`Set/Get/FreePrivateData`).
    ///
    /// Any stored `IUnknown` is released when this `IndexBufferInner` drops.
    private_data: PrivateDataStore,
    /// `Direct` (zero-copy) vs `Staged` (separate device buffer + dirty-range upload).
    ///
    /// Decided once at creation from `usage`/`pool`.
    map_mode: BufferMapMode,
    /// `Staged` only: byte range dirtied since the last upload.
    dirty: DirtyRange,
    /// `Staged` under `buffer.drawTimeUpload`: the draw uploads `dirty`, not `Unlock`.
    ///
    /// Latched at creation, as the vertex buffer's twin field is.
    draw_time_upload: bool,
    /// Canonical CPU backing.
    ///
    /// Released like a vertex buffer's once an upload has carried every
    /// byte of a buffer D3D9 promises no readback (see
    /// `mtld3d_core::buffer_backing`). The indexed triangle-fan rewrite is
    /// the one path that still reads these bytes on the CPU; it reads them
    /// back off the GPU instead and pins what it installs.
    backing: BufferBacking,
    last_submit_seq: u64,
    /// `Direct` only: the index bytes queued draws may still read, one span per submit seq.
    ///
    /// It may over-cover but never under-cover, since a missed byte lets a
    /// plain partial `Lock` write under a draw that reads it. A lock without
    /// NOOVERWRITE drops the spans of retired seqs before it decides, while a
    /// NOOVERWRITE lock retires only `reads_before_lock`. A rename clears the
    /// record, and a wait retires it through the seq it waited for.
    pending_reads: PendingReads,
    /// `Direct` only: `pending_reads` as of the last successful lock without NOOVERWRITE.
    ///
    /// A later NOOVERWRITE lock may overwrite the indices these draws read,
    /// since its promise covers only the draws after that lock, so it is
    /// settled against this record. Only a `Direct` buffer's lock takes it.
    /// A rename or a wait empties it: a rename clears `pending_reads` too,
    /// and a wait retires `pending_reads` through the seq it waited for.
    reads_before_lock: PendingReads,
    /// The `Lock`s not yet ended by an `Unlock`, and the backings renamed under them.
    ///
    /// D3D9 lets a locked buffer be locked again, and every pointer handed
    /// out stays valid until the last `Unlock`, which is the one that
    /// publishes the writes. A backing a rename replaces while a lock is
    /// open is kept here until then. An `Unlock` with no lock out is logged
    /// once.
    locks: OpenLocks,
    /// Whether the buffer never takes a slot of a shared page again.
    ///
    /// Set once a draw read past its end, where a slot has another buffer behind a few bytes of
    /// slack and whole pages have nothing.
    own_pages: bool,
    /// References state blocks hold on this index buffer.
    ///
    /// A `D3DPOOL_DEFAULT` index buffer a state block keeps alive is a `Reset`
    /// blocker until this and the public refcount are both zero
    /// (`ComChild::state_block_refs_mut`).
    state_block_refs: u32,
    /// App-set resource priority, round-tripped by `GetPriority` / `SetPriority`.
    ///
    /// D3D9 honours priority for the pool a memory manager pages, which
    /// orders its evictions: `D3DPOOL_MANAGED` on a plain device and
    /// `D3DPOOL_DEFAULT` on an extended one. For every other pool both
    /// accessors are fixed at `0`. Metal has no eviction-order hint, so this
    /// is app-visible state only and never acted upon.
    priority: u32,
}

impl IndexBufferInner {
    pub const fn buffer_id(&self) -> BufferId {
        self.buffer_id
    }

    /// The buffer's D3D9-visible length in bytes.
    pub const fn length(&self) -> u32 {
        self.length
    }

    /// Whether CPU reads need a complete copy from the device buffer.
    ///
    /// A released backing has no bytes; a partial backing holds only the
    /// ranges written since its restoration. Neither can supply fan indices
    /// outside those ranges until readback completes the mirror.
    #[must_use]
    pub const fn backing_needs_readback(&self) -> bool {
        !matches!(self.backing.state(), BackingState::Mirrors)
    }

    /// Adopt index bytes read back out of the device buffer.
    ///
    /// Installs them as the backing and pins it, so the buffer never pays
    /// the read's GPU stall twice.
    pub fn adopt_device_copy(&mut self, page_box: PageBox) {
        self.backing.adopt_device_copy(page_box);
    }

    /// Give a released buffer a backing again, zeroed.
    ///
    /// Every write path calls this before it touches the backing. The
    /// fresh pages hold no contents: only what is written into them from
    /// here on matches the device buffer, which is what
    /// `BackingState::Partial` records.
    fn restore_backing(&mut self) {
        if !self.backing.is_released() {
            return;
        }
        self.backing.restore(
            new_backing(
                crate::platform::lock_pages(),
                crate::platform::packed_heap(),
                self.map_mode,
                self.length as usize,
            )
            .expect("PageBox alloc failed"),
        );
        mtld3d_shared::log_once_trace_by!(
            target: crate::LOG_TARGET,
            key: self.buffer_id.raw(),
            "index buffer {:#x}: backing re-created for a write",
            self.buffer_id.raw()
        );
    }

    /// Upload a `Staged` buffer's dirty span before a draw reads it.
    ///
    /// So an indexed draw issued while the buffer is mapped reads the latest
    /// CPU writes, per D3D9 behaviour. `dirty` is left set then, so `Unlock`
    /// (and any later draw) re-flushes. Under `buffer.drawTimeUpload` an
    /// unlocked buffer's span is uploaded here as well and cleared. No-op
    /// unless `Staged` + dirty and either locked or under that key.
    #[inline]
    pub fn flush_staged_before_draw(&mut self, dev: &mut DeviceInner) {
        if !self.locks.is_open() && (!self.draw_time_upload || self.dirty.is_empty()) {
            return;
        }
        if !matches!(self.map_mode, BufferMapMode::Staged) {
            return;
        }
        self.upload_dirty_span_for_draw(dev);
    }

    /// The upload behind [`Self::flush_staged_before_draw`].
    ///
    /// Out of line and cold so a draw inlines only the lock and key tests: a
    /// draw issued while its buffer is still mapped is rare, and so is a
    /// title under `buffer.drawTimeUpload`.
    #[cold]
    #[inline(never)]
    fn upload_dirty_span_for_draw(&mut self, dev: &mut DeviceInner) {
        let Some((min, max)) = self.dirty.span() else {
            return;
        };
        let Some(src) = self.backing.read_ptr_at(min as usize) else {
            mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                "flush_staged_before_draw: no CPU backing behind the dirty range a draw reads");
            return;
        };
        let size = (max - min) as usize;
        let mut transient = match dev.alloc_upload_copy_capped(size) {
            Ok(value) => value,
            Err(_hr) => return,
        };
        // SAFETY: `src` spans `[min, max)` of the backing; `transient` is a
        // fresh `PageBox` of ≥ `size` bytes; the two allocations are disjoint.
        unsafe {
            core::ptr::copy_nonoverlapping(src, transient.as_mut_ptr(), size);
        }
        self.backing.note_upload(min, max);
        dev.push_stage_upload(self.buffer_id, transient, min, max - min);
        // An unlocked buffer has no `Unlock` left to carry the span, so it is
        // done once the upload is queued; a locked one keeps it for its `Unlock`.
        if !self.locks.is_open() && dev.encoder_status().is_ok() {
            self.dirty.clear();
        }
    }

    pub const fn format(&self) -> u32 {
        self.format
    }

    /// `len` index bytes from `offset` on (see `BufferBacking::padded_bytes`).
    pub fn index_bytes(&self, offset: usize, len: usize) -> Option<Cow<'_, [u8]>> {
        self.backing.padded_bytes(offset, len)
    }

    /// The `MTLBuffer` a draw reads this buffer through (see `BufferBacking::binding`).
    pub fn binding(&self) -> BackingBinding {
        self.backing.binding(self.buffer_id)
    }

    /// Whether the GPU reads the CPU backing in place. Only such a backing can be a slot.
    #[inline]
    pub const fn is_direct(&self) -> bool {
        matches!(self.map_mode, BufferMapMode::Direct)
    }

    /// [`Self::binding`] of a buffer that is not `Direct`.
    #[inline]
    pub fn own_binding(&self) -> BackingBinding {
        self.backing.own_binding(self.buffer_id)
    }

    /// What a draw binds that reads the indices before `end`.
    pub fn draw_binding(&mut self, dev: &mut DeviceInner, end: u64) -> BackingBinding {
        if self.backing.shares_page() && self.index_bytes_before(end) > u64::from(self.length) {
            self.binding_past_end(dev)
        } else {
            self.binding()
        }
    }

    /// The bytes in front of index `end`.
    const fn index_bytes_before(&self, end: u64) -> u64 {
        end * if self.format == D3DFMT_INDEX32 { 4 } else { 2 }
    }

    /// What a draw binds that reads past the end of this buffer in a shared page.
    ///
    /// Whole pages with the buffer's bytes, what the program wrote into the slack and zeros behind
    /// it, as any buffer with pages of its own has them. The buffer moves there for good, and its
    /// slot goes back once the draws recorded from it are done.
    ///
    /// While a `Lock` is open the buffer stays where the program's pointers address it, so what is
    /// written through any of them is in the buffer at once. This draw alone then reads the pages,
    /// which go once it is done.
    ///
    /// Not under the retention cap: a submission here would end the frame between a draw's checks
    /// and its capture.
    #[cold]
    #[inline(never)]
    fn binding_past_end(&mut self, dev: &mut DeviceInner) -> BackingBinding {
        self.own_pages = true;
        let mut pages = PageBox::new_zeroed_in(crate::platform::lock_pages(), self.length as usize);
        let written = self.backing.as_slice();
        pages.as_mut_slice()[..written.len()].copy_from_slice(written);
        if self.locks.is_open() {
            let copy = BackingBinding {
                buffer: BufferId::new_unique(),
                address: pages.as_ptr() as usize,
                length: pages.len(),
                generation: pages.generation(),
                offset: 0,
            };
            dev.queue_vbib_retention(copy.buffer, pages, dev.current_seq());
            return copy;
        }
        if let Some(slot) = self.backing.replace(pages) {
            dev.queue_vbib_retention(self.buffer_id, slot, self.last_submit_seq);
        }
        self.last_submit_seq = 0;
        self.pending_reads.clear();
        self.reads_before_lock.clear();
        self.binding()
    }

    /// Report a write past the end of a buffer in a shared page, once per device.
    ///
    /// The device then hands out no more slots, so this buffer and the others that share get pages
    /// of their own at their next rename.
    #[cold]
    #[inline(never)]
    fn note_overrun(&self, dev: Option<&mut DeviceInner>) {
        if dev.is_some_and(DeviceInner::note_index_overrun) {
            log::warn!(target: crate::LOG_TARGET,
                "the program wrote past the end of a dynamic index buffer of {} bytes, which can \
                 damage another one behind it; small index buffers created or renamed from here on \
                 get pages of their own",
                self.length);
        }
    }

    /// Stamp a draw's submit seq and, on a `Direct` backing, the index bytes it reads.
    ///
    /// `[offset, offset + size)`, with `size == 0` meaning to the end of the
    /// buffer, as [`PendingReads::note`] takes it, recorded under the draw's
    /// seq. Spans of retired seqs are dropped at `Lock`, so a draw never
    /// reads the GPU's progress.
    pub fn note_draw(&mut self, dev: &DeviceInner, offset: u32, size: u32) {
        let seq = dev.current_seq();
        if self.is_direct() {
            self.pending_reads.note(seq, offset, size, self.length);
        }
        if seq > self.last_submit_seq {
            self.last_submit_seq = seq;
        }
    }
}

pub struct IndexBufferCreateInfo {
    pub device_inner: *mut DeviceInner,
    pub length: u32,
    pub usage: u32,
    pub format: u32,
    pub pool: u32,
    pub map_mode: BufferMapMode,
    /// The buffer's CPU copy, zeroed (`DeviceInner::new_index_backing`).
    pub backing: PageBox,
    /// The device's `buffer.drawTimeUpload`.
    pub draw_time_upload: bool,
}

impl Direct3DIndexBuffer9 {
    /// A buffer of `info.length` zeroed bytes in `info.backing`.
    pub fn new(info: IndexBufferCreateInfo) -> Self {
        // Zeroed and full-dirty for the same reasons as
        // `Direct3DVertexBuffer9::new`: a `Staged` buffer's opening upload
        // carries every byte, so untouched bytes must be defined, and that
        // opening upload is unconditional because the device buffer starts
        // undefined, no blit command can fill it, and a fill made only
        // through locks `records_dirty_range` rejects announces nothing.
        let backing = BufferBacking::new(
            info.backing,
            info.length,
            classify_backing(info.usage, info.pool),
        );
        let staged = matches!(info.map_mode, BufferMapMode::Staged);
        let dirty = if staged {
            DirtyRange::full(info.length)
        } else {
            DirtyRange::empty()
        };
        let inner = Box::into_raw(Box::new(IndexBufferInner {
            device_inner: info.device_inner,
            buffer_id: BufferId::new_unique(),
            length: info.length,
            usage: info.usage,
            format: info.format,
            pool: info.pool,
            private_data: PrivateDataStore::default(),
            map_mode: info.map_mode,
            dirty,
            draw_time_upload: staged && info.draw_time_upload,
            backing,
            last_submit_seq: 0,
            pending_reads: PendingReads::empty(),
            reads_before_lock: PendingReads::empty(),
            locks: OpenLocks::default(),
            own_pages: false,
            state_block_refs: 0,
            priority: 0,
        }));
        Self {
            vtbl: &raw const DIRECT3D_INDEX_BUFFER9_VTBL,
            refcount: 1,
            private_refcount: 0,
            inner,
        }
    }

    pub const fn vtbl(&self) -> &IDirect3DIndexBuffer9Vtbl {
        // SAFETY: `self.vtbl` is the `'static`
        // `DIRECT3D_INDEX_BUFFER9_VTBL` installed at `Self::new`.
        unsafe { &*self.vtbl }
    }

    pub fn inner(&self) -> &IndexBufferInner {
        // SAFETY: `self.inner` was installed by `Self::new` as a
        // `Box::into_raw` and is dropped only in `ib_release` at refcount
        // zero, so it stays live for every live wrapper reference.
        unsafe { &*self.inner }
    }

    pub fn inner_mut(&mut self) -> &mut IndexBufferInner {
        // SAFETY: see [`Self::inner`] — same `Box::into_raw` lifetime
        // contract; `&mut self` guarantees exclusive access.
        unsafe { &mut *self.inner }
    }
}

// ── IUnknown ──

#[inline]
fn ib_timer(this: *mut c_void) -> mtld3d_core::perf::ApiTimer {
    use mtld3d_core::perf::{ApiCategory, ApiTimer};
    // SAFETY: vtable thunk; `this` is *mut Direct3DIndexBuffer9 per ABI.
    let storage = (unsafe { InPtr::<Direct3DIndexBuffer9>::opt(this) }).and_then(|obj| {
        // SAFETY: the entry point holds the API lock and the device is live at timer entry.
        unsafe { crate::device::DeviceInner::perf_storage_of(obj.inner().device_inner) }
    });
    ApiTimer::start(storage, ApiCategory::IndexBuffer)
}

extern "system" fn ib_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    // SAFETY: vtable thunk; `this`, `riid` and `ppv` are the caller's per the
    // IUnknown::QueryInterface ABI.
    unsafe {
        crate::private_interface::query_interface(
            this,
            riid,
            ppv,
            &[
                mtld3d_types::IID_IUNKNOWN,
                mtld3d_types::IID_IDIRECT3DRESOURCE9,
                mtld3d_types::IID_IDIRECT3DINDEXBUFFER9,
            ],
            ib_add_ref,
            "IDirect3DIndexBuffer9",
            crate::private_interface::PrivateOps::child(
                crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>,
            ),
        )
    }
}

extern "system" fn ib_add_ref(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    // SAFETY: IDirect3DIndexBuffer9 IUnknown AddRef thunk; the D3D9 ABI
    // guarantees `this` is the live wrapper for the call.
    unsafe { crate::com_ref::com_add_ref::<Direct3DIndexBuffer9>(this) }
}

extern "system" fn ib_release(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    // SAFETY: IDirect3DIndexBuffer9 IUnknown Release thunk; the D3D9 ABI
    // guarantees `this` is the live wrapper for the call.
    unsafe { crate::com_ref::com_release::<Direct3DIndexBuffer9>(this) }
}

/// Destroy a `Direct3DIndexBuffer9` wrapper once `refcount` and `private_refcount` reach zero.
///
/// Hands a backing the GPU or an open `Lock` may still use to the device's
/// retention pipeline, which keeps it until the matching submit retires,
/// and frees any other at once (`frees_backing_at_release`).
///
/// # Safety
/// `this` must point to a live `Direct3DIndexBuffer9` wrapper with both
/// counters at zero; caller must not access the wrapper afterwards.
unsafe fn finalize_index_buffer(this: *mut Direct3DIndexBuffer9) {
    // SAFETY: caller asserts wrapper still live; both counters at zero
    // means no other reference can be outstanding.
    let obj = unsafe { &*this };
    let inner_ptr = obj.inner;
    // SAFETY: both counters reached zero; `inner_ptr` is the original
    // `Box::into_raw(IndexBufferInner)` from `Self::new` and no
    // other reference can survive.
    let mut inner_box = unsafe { Box::from_raw(inner_ptr) };
    let retained = !frees_backing_at_release(inner_box.map_mode, inner_box.locks.is_open());
    let current_box = inner_box.backing.release();
    let backed_len = current_box
        .is_some()
        .then(|| inner_box.backing.padded_len());
    let current_box = current_box.filter(|_| retained);
    let IndexBufferInner {
        device_inner,
        buffer_id,
        map_mode,
        last_submit_seq,
        mut locks,
        ..
    } = *inner_box;
    if !device_inner.is_null() {
        // SAFETY: `device_inner` was stamped at `Self::new` from a
        // live `DeviceInner`; the device outlives all its child
        // resources per D3D9 lifetime rules.
        let dev = unsafe { &mut *device_inner };
        // A buffer released while locked still holds the backings renamed
        // under its open locks.
        locks.release(|page_box, seq| dev.queue_vbib_retention(buffer_id, page_box, seq));
        dev.retire_released_buffer(
            buffer_id,
            map_mode,
            current_box,
            backed_len,
            last_submit_seq,
        );
    }
    // SAFETY: both counters reached zero; `this` is the original
    // `Box::into_raw(Direct3DIndexBuffer9)` allocation.
    drop(unsafe { Box::from_raw(this) });
}

impl ComUnknown for Direct3DIndexBuffer9 {
    fn private_refcount_inc(&mut self) {
        self.private_refcount += 1;
    }
    unsafe fn private_refcount_dec_maybe_finalize(this: *mut Self) {
        // SAFETY: caller asserts `this` points to a live wrapper with
        // at least one private refcount outstanding.
        let obj = unsafe { &mut *this };
        obj.private_refcount -= 1;
        if obj.refcount == 0 && obj.private_refcount == 0 {
            // SAFETY: both counters reached zero — no other reference
            // can survive; finalize takes exclusive ownership.
            unsafe { finalize_index_buffer(this) };
        }
    }
}

// SAFETY: `refcount_mut`/`private_refcount` expose this wrapper's own counters;
// `finalize` frees it exactly once when both reach zero.
unsafe impl crate::com_ref::ComChild for Direct3DIndexBuffer9 {
    fn refcount_mut(&mut self) -> &mut u32 {
        &mut self.refcount
    }
    fn blocks_reset_while_referenced(&self) -> bool {
        self.inner().pool == mtld3d_types::D3DPOOL_DEFAULT
    }
    fn state_block_refs_mut(&mut self) -> Option<&mut u32> {
        Some(&mut self.inner_mut().state_block_refs)
    }
    fn private_refcount(&self) -> u32 {
        self.private_refcount
    }
    fn owning_device(&self) -> *mut c_void {
        crate::device::device_wrapper_from(self.inner().device_inner)
    }
    unsafe fn finalize(this: *mut Self) {
        // SAFETY: forwarded from the engine — both counters are zero.
        unsafe { finalize_index_buffer(this) };
    }
}

// ── IDirect3DResource9 ──

extern "system" fn ib_get_device(this: *mut c_void, device: *mut *mut c_void) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DIndexBuffer9 per its ABI, and `device` is
    // the caller's out-param.
    unsafe { crate::com_ref::com_get_device::<Direct3DIndexBuffer9>(this, device) }
}

extern "system" fn ib_set_private_data(
    this: *mut c_void,
    guid: *const Guid,
    data: *const c_void,
    size: u32,
    flags: u32,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    // SAFETY: vtable in-param; `guid` is *const Guid per IDirect3DResource9 ABI; alignment is not
    // assumed.
    let Some(guid) = (unsafe { ValueIn::<Guid>::read_opt(guid.cast()) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: vtable thunk; `this` is *mut Direct3DIndexBuffer9 per ABI.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DIndexBuffer9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let store = &mut obj.inner_mut().private_data;
    // SAFETY: `data`/`size`/`flags` are the caller-supplied payload per the
    // D3D9 ABI; `set` validates them.
    unsafe { store.set(&guid, data, size, flags) }
}

extern "system" fn ib_get_private_data(
    this: *mut c_void,
    guid: *const Guid,
    data: *mut c_void,
    size: *mut u32,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    // SAFETY: vtable in-param; `guid` is *const Guid per IDirect3DResource9 ABI; alignment is not
    // assumed.
    let Some(guid) = (unsafe { ValueIn::<Guid>::read_opt(guid.cast()) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: vtable thunk; `this` is *mut Direct3DIndexBuffer9 per ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DIndexBuffer9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: `data`/`size` are the caller-owned out buffer + size slot per
    // the D3D9 ABI; the store validates the size before any copy.
    unsafe { obj.inner().private_data.get(&guid, data, size) }
}

extern "system" fn ib_free_private_data(this: *mut c_void, guid: *const Guid) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    // SAFETY: vtable in-param; `guid` is *const Guid per IDirect3DResource9 ABI; alignment is not
    // assumed.
    let Some(guid) = (unsafe { ValueIn::<Guid>::read_opt(guid.cast()) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: vtable thunk; `this` is *mut Direct3DIndexBuffer9 per ABI.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DIndexBuffer9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    obj.inner_mut().private_data.free(&guid)
}

// Priority is honoured for the pool a device's memory manager pages:
// `D3DPOOL_MANAGED` on a plain device, `D3DPOOL_DEFAULT` on an extended one.
// For every other pool both accessors are fixed at `0`. Metal has no
// eviction-order hint, so the value is stored and round-tripped but never
// acted upon.
extern "system" fn ib_set_priority(this: *mut c_void, priority: u32) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DIndexBuffer9 per ABI.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DIndexBuffer9>::opt(this) }) else {
        return 0;
    };
    let inner = obj.inner_mut();
    let extended = inner.pool == mtld3d_types::D3DPOOL_DEFAULT
        // SAFETY: a default-pool buffer forwards a reference to its device,
        // so `device_inner` is null or that live device.
        && unsafe { crate::device::device_inner_is_extended(inner.device_inner as u64) };
    if !mtld3d_core::pool::priority_settable(inner.pool, extended) {
        return 0;
    }
    core::mem::replace(&mut inner.priority, priority)
}

extern "system" fn ib_get_priority(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DIndexBuffer9 per ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DIndexBuffer9>::opt(this) }) else {
        return 0;
    };
    obj.inner().priority
}

extern "system" fn ib_pre_load(this: *mut c_void) {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    // See IDirect3DTexture9::PreLoad — Metal has no resident-set hint.
    mtld3d_shared::log_once_info!(
        target: crate::LOG_TARGET,
        "IDirect3DIndexBuffer9::PreLoad: no Metal analog, no-op"
    );
}

extern "system" fn ib_get_type(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    D3DRTYPE_INDEXBUFFER
}

// ── IDirect3DIndexBuffer9 ──

extern "system" fn ib_lock(
    this: *mut c_void,
    offset_to_lock: u32,
    size_to_lock: u32,
    pp_data: *mut *mut c_void,
    flags: u32,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    if pp_data.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: vtable thunk; `this` is *mut Direct3DIndexBuffer9 per ABI.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DIndexBuffer9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let inner = obj.inner_mut();
    if offset_to_lock > inner.length {
        // SAFETY: `pp_data` is non-null (checked above) and per the D3D9 ABI points to a writable
        // `*mut c_void` slot owned by the caller; alignment is not assumed.
        unsafe { OutPtr::write_opt(pp_data, core::ptr::null_mut()) };
        return D3DERR_INVALIDCALL;
    }
    if size_to_lock != 0 && offset_to_lock.saturating_add(size_to_lock) > inner.length {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "ib_lock: clamping out-of-range range (off={offset_to_lock}, size={size_to_lock}, len={})",
            inner.length
        );
    }

    if inner.backing.is_released() {
        // The bytes live on the GPU alone. A read through this pointer sees
        // zeros rather than the buffer's contents, which is why only the
        // usages D3D9 promises no readback release their backing at all.
        if flags & D3DLOCK_READONLY != 0 {
            mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                "ib_lock: D3DLOCK_READONLY on a D3DUSAGE_WRITEONLY buffer whose backing was released; the mapped bytes read as zero");
        }
        inner.restore_backing();
    }

    if matches!(inner.map_mode, BufferMapMode::Staged) {
        // Separate CPU staging: record the dirtied range for the Unlock
        // upload. No rename / no `plan_lock` — the GPU reads a distinct
        // device buffer, so a partial write can't race an in-flight draw.
        // `records_dirty_range` drops the locks that leave the device
        // buffer nothing to pick up: READONLY, in the one pool that keeps
        // a system-memory copy whose upload it can skip, and
        // NO_DIRTY_UPDATE is not honoured: it is not a promise that
        // nothing was written, and this path has no later upload to carry
        // the bytes, so dropping the range would drop the write.
        if records_dirty_range(flags, inner.pool) {
            if flags & D3DLOCK_DISCARD != 0 {
                mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                    "ib_lock: D3DLOCK_DISCARD on a non-DYNAMIC (Staged) buffer — treating as a normal dirtied-range upload");
            }
            // `(0, 0)` is `conjoin`'s "to end of buffer"; see the twin
            // comment in `vb_lock`, which also carries the reason a
            // re-created backing may not widen.
            let trusted = may_trust_lock_bounds(
                flags,
                inner.usage,
                inner.pool,
                size_to_lock,
                ignore_lock_bounds(inner),
            );
            let discard = flags & D3DLOCK_DISCARD != 0;
            let widen = !trusted && (inner.backing.may_widen_upload() || discard);
            if !trusted && !widen {
                mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                    "ib_lock: keeping the announced lock window on a re-created backing; a widened upload would overwrite device bytes the buffer no longer holds");
            }
            let (dirty_offset, dirty_size) = if widen {
                (0, 0)
            } else {
                (offset_to_lock, size_to_lock)
            };
            inner.dirty.conjoin(dirty_offset, dirty_size, inner.length);
        }
    }

    let skips_reads = index_lock_skips_reads(flags, &inner.reads_before_lock);
    if !skips_reads
        && matches!(inner.map_mode, BufferMapMode::Direct)
        && inner.device_inner.is_null()
    {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET, "ib_lock: device_inner null on rename path");
    }

    if !skips_reads
        && matches!(inner.map_mode, BufferMapMode::Direct)
        && !inner.device_inner.is_null()
    {
        // SAFETY: `inner.device_inner` was stamped at `Self::new` from a
        // live `DeviceInner`; the device outlives all its child
        // resources per D3D9 lifetime rules.
        let dev = unsafe { &mut *inner.device_inner };
        // A stale coherent seq is a lower bound on GPU progress (only the
        // unix side raises it, with a `fetch_max` once the GPU retires the
        // frame), so it can turn a legal in-place write into an
        // unnecessary rename or wait, never the reverse.
        let params = IndexLockParams {
            flags,
            usage: inner.usage,
            logical_len: inner.length,
            offset_to_lock,
            size_to_lock,
            last_submit_seq: inner.last_submit_seq,
            coherent_seq: dev.coherent_seq_arc().load(Ordering::Acquire),
            another_lock_open: inner.locks.is_open(),
        };
        match settle_index_lock(
            &params,
            &mut inner.pending_reads,
            &mut inner.reads_before_lock,
        ) {
            IndexLockPlan::WriteInPlace => {}
            IndexLockPlan::AwaitQueuedDraws { seq } => {
                dev.perf_mut().bump_ib_lock_wait();
                if let Err(hr) = await_frame_seq(dev, seq) {
                    // SAFETY: `pp_data` is non-null (checked above) and per the D3D9 ABI points
                    // to a writable `*mut c_void` slot owned by the caller; alignment is not
                    // assumed.
                    unsafe { OutPtr::write_opt(pp_data, core::ptr::null_mut()) };
                    return hr;
                }
                retire_awaited_reads(
                    seq,
                    &mut inner.pending_reads,
                    &mut inner.reads_before_lock,
                    &mut inner.last_submit_seq,
                );
            }
            IndexLockPlan::Rename { preserve } => {
                let buffer_id = inner.buffer_id;
                let old_seq = inner.last_submit_seq;
                let logical_len = inner.length as usize;
                let fresh = match dev.alloc_index_backing_capped(logical_len, inner.own_pages) {
                    Ok(value) => value,
                    Err(hr) => {
                        // SAFETY: `pp_data` is non-null (checked above) and per the D3D9 ABI
                        // points to a writable `*mut c_void` slot owned by the caller;
                        // alignment is not assumed.
                        unsafe { OutPtr::write_opt(pp_data, core::ptr::null_mut()) };
                        return hr;
                    }
                };
                // `Direct` buffers never release their backing (the GPU
                // reads it), so the swap always hands the old one back.
                let Some(old_box) = inner.backing.replace(fresh) else {
                    mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                        "ib_lock: rename found no backing to retain");
                    // SAFETY: `pp_data` is non-null (checked above) and per the D3D9 ABI points
                    // to a writable `*mut c_void` slot owned by the caller; alignment is not
                    // assumed.
                    unsafe { OutPtr::write_opt(pp_data, core::ptr::null_mut()) };
                    return D3DERR_INVALIDCALL;
                };
                match preserve {
                    PreserveKind::None => {
                        dev.perf_mut().bump_ib_discard();
                    }
                    PreserveKind::Cpu => {
                        // D3D9 does not discard on a plain Lock: the game may
                        // read any byte through the pointer, and the bytes a
                        // partial lock leaves alone are what later draws read.
                        dev.perf_mut().bump_vbib_preserve_cpu();
                        let dst = inner
                            .backing
                            .write_ptr_at(0)
                            .expect("the fresh rename backing was just installed");
                        // SAFETY: both `old_box` and the fresh backing are
                        // `PageBox`es of `logical_len` bytes; two allocations
                        // or two slots, so they don't alias.
                        unsafe {
                            core::ptr::copy_nonoverlapping(old_box.as_ptr(), dst, logical_len);
                        }
                    }
                }
                dev.perf_mut().bump_ib_rename();
                let renamed_bytes = inner.backing.as_slice().len();
                dev.perf_mut().bump_vbib_rename_bytes(renamed_bytes);
                // An earlier Lock's pointer may still address the old backing,
                // which then stays allocated until the last Unlock.
                inner
                    .locks
                    .retire_replaced(old_box, old_seq, |page_box, seq| {
                        dev.queue_vbib_retention(buffer_id, page_box, seq);
                    });
                inner.last_submit_seq = 0;
                inner.pending_reads.clear();
                inner.reads_before_lock.clear();
            }
        }
    }

    let unknown = flags & !D3DLOCK_KNOWN_BITS;
    if unknown != 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET, "ib_lock: unrecognised D3DLOCK bits {unknown:#x} ignored");
    }
    // `offset_to_lock <= inner.length` is checked above and the backing is
    // allocated for `inner.length` bytes, so the offset lands inside it.
    let Some(ptr) = inner.backing.write_ptr_at(offset_to_lock as usize) else {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET, "ib_lock: no backing to map");
        // SAFETY: `pp_data` is non-null (checked above) and per the D3D9 ABI points to a writable
        // `*mut c_void` slot owned by the caller; alignment is not assumed.
        unsafe { OutPtr::write_opt(pp_data, core::ptr::null_mut()) };
        return D3DERR_INVALIDCALL;
    };
    if let Some(pages) = inner.backing.pages() {
        crate::page_box_pool::debug_assert_lock_memory(pages);
    }
    // A refused lock neither starts a new NOOVERWRITE promise nor adds
    // a mapping for Unlock to end.
    record_lock_boundary(
        flags,
        inner.map_mode,
        &inner.pending_reads,
        &mut inner.reads_before_lock,
    );
    inner.locks.begin();
    // SAFETY: `pp_data` is non-null (checked above) and per the D3D9
    // ABI points to a writable `*mut c_void` slot owned by the caller; alignment is not assumed.
    unsafe { OutPtr::write_opt(pp_data, ptr.cast::<c_void>()) };
    D3D_OK
}

extern "system" fn ib_unlock(this: *mut c_void) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DIndexBuffer9 per ABI.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DIndexBuffer9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let inner = obj.inner_mut();
    let buffer_id = inner.buffer_id;
    // SAFETY: `inner.device_inner` is null or was stamped at `Self::new` from
    // a live `DeviceInner` that outlives its children.
    let mut dev = unsafe { inner.device_inner.as_mut() };
    // A buffer that outlived its device's teardown has no queued draw left
    // to read a kept backing, so with no device the backing is just dropped.
    match inner.locks.end(|page_box, seq| {
        if let Some(dev) = dev.as_deref_mut() {
            dev.queue_vbib_retention(buffer_id, page_box, seq);
        }
    }) {
        LockEnd::Unbalanced => {
            mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET, "ib_unlock: Unlock without matching Lock → S_OK");
        }
        // An earlier lock is still out: the writes publish at the Unlock that
        // ends the last lock, as D3D9 counts them.
        LockEnd::StillOpen => return D3D_OK,
        LockEnd::Closed => {}
    }
    if inner.backing.shares_page() && inner.backing.is_overrun() {
        inner.note_overrun(dev);
    }
    if inner.draw_time_upload {
        // The next draw that reads the buffer uploads `dirty`, so what the
        // game writes through the pointer after this `Unlock` reaches it too.
        return D3D_OK;
    }
    if matches!(inner.map_mode, BufferMapMode::Staged)
        && let Some((min, max)) = inner.dirty.span()
        && !inner.device_inner.is_null()
    {
        // SAFETY: `inner.device_inner` was stamped at `Self::new` from
        // a live `DeviceInner` that outlives its children.
        let dev = unsafe { &mut *inner.device_inner };
        let Some(src) = inner.backing.read_ptr_at(min as usize) else {
            mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                "ib_unlock: dirty range with no CPU backing behind it, dropping the upload");
            inner.dirty.clear();
            return D3D_OK;
        };
        let size = (max - min) as usize;
        let mut transient = match dev.alloc_upload_copy_capped(size) {
            Ok(value) => value,
            Err(hr) => return hr,
        };
        // SAFETY: `src` spans `[min, max)` of the backing; `transient` is
        // a fresh `PageBox` of ≥ `size` bytes; the two allocations are
        // disjoint.
        unsafe {
            core::ptr::copy_nonoverlapping(src, transient.as_mut_ptr(), size);
        }
        // Push the upload as an inline op so the encoder sees it in
        // draw order (for rename-at-overlap). No Metal thunk here.
        inner.backing.note_upload(min, max);
        dev.push_stage_upload(inner.buffer_id, transient, min, max - min);
        if let Err(hr) = dev.encoder_status() {
            return hr;
        }
        // Only once the upload is actually queued: the range is the
        // only record that these bytes still owe a copy to the device
        // buffer, so clearing it on a path that queued nothing would
        // drop them silently.
        inner.dirty.clear();
        release_backing_after_upload(inner);
    }
    D3D_OK
}

/// `buffer.ignoreLockBounds` of the device that owns this buffer.
///
/// A buffer with no device behind it (the pointer is stamped at creation and
/// is null only for a buffer that outlived a teardown) answers the default.
fn ignore_lock_bounds(inner: &IndexBufferInner) -> bool {
    if inner.device_inner.is_null() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "ib: no device behind the buffer; buffer.ignoreLockBounds reads as false");
        return false;
    }
    // SAFETY: `inner.device_inner` was stamped at `Self::new` from a live
    // `DeviceInner`; the device outlives all its child resources per D3D9
    // lifetime rules.
    let dev = unsafe { &*inner.device_inner };
    dev.config().buffer_ignore_lock_bounds
}

/// Release the CPU backing of an index buffer whose upload just carried every byte.
///
/// Same class and same guards as the vertex-buffer release: the transient
/// the upload owns holds the bytes until the GPU has them, `D3DPOOL_DEFAULT`
/// `D3DUSAGE_WRITEONLY` is the one class D3D9 promises no readback, and
/// `buffer.ignoreLockBounds` names the titles whose uploads have to be able
/// to widen out of the CPU copy. A pinned backing is the extra guard an
/// index buffer needs: the indexed triangle-fan rewrite has already paid a
/// GPU stall to read these bytes back, so releasing them would only buy
/// another one.
fn release_backing_after_upload(inner: &mut IndexBufferInner) {
    if inner.locks.is_open()
        || inner.backing.is_pinned()
        || ignore_lock_bounds(inner)
        || !may_release_backing(inner.usage, inner.pool)
        || !inner.backing.may_widen_upload()
    {
        return;
    }
    // The release is this class's ordinary path and logs nothing. What would
    // be a bug is a read of the bytes afterwards, and the one read a lock
    // declares, `D3DLOCK_READONLY`, warns in `ib_lock`.
    drop(inner.backing.release());
}

extern "system" fn ib_get_desc(this: *mut c_void, desc: *mut D3DINDEXBUFFER_DESC) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DIndexBuffer9>(this);
    let _timer = ib_timer(this);
    if desc.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: vtable thunk; `this` is *mut Direct3DIndexBuffer9 per ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DIndexBuffer9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let inner = obj.inner();
    // SAFETY: `desc` is non-null (checked above) and per the D3D9 ABI points to a writable
    // `D3DINDEXBUFFER_DESC` slot owned by the caller; alignment is not assumed.
    unsafe {
        OutPtr::write_opt(
            desc,
            D3DINDEXBUFFER_DESC {
                format: inner.format,
                resource_type: D3DRTYPE_INDEXBUFFER,
                usage: inner.usage,
                pool: inner.pool,
                size: inner.length,
            },
        );
    }
    D3D_OK
}
