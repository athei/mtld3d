//! Pure decision helper for VB/IB `Lock` contention handling.
//!
//! `plan_lock` serves only `Direct` (DYNAMIC) buffers — see
//! [`classify_map_mode`]. Their backing is CPU-placed memory the GPU
//! reads directly at command-buffer execution time, so overwriting bytes
//! while a prior submit is still in flight would corrupt draws the GPU
//! hasn't reached yet. Non-DYNAMIC buffers are `Staged`: they write a
//! separate CPU staging buffer and upload only the dirtied range to a
//! device buffer on Unlock, so they never reach `plan_lock`.
//!
//! Rename only when there's no other option. The decision tree:
//! - `D3DLOCK_NOOVERWRITE` / `D3DLOCK_READONLY`, or uncontended
//!   (`last_submit_seq <= coherent_seq`): `WriteInPlace`.
//! - `D3DLOCK_DISCARD`: Rename, no preserve (game promised the old
//!   bytes are gone).
//! - Whole-buffer contended: Rename, because the game has access to
//!   every byte and might overwrite anything the GPU is currently
//!   reading. Preserve the old contents, even on a `D3DUSAGE_WRITEONLY`
//!   buffer: D3D9 does not discard on a plain Lock, so the game may
//!   rely on bytes it did not write.
//! - Partial non-DISCARD contended: `ContendedPartial`, which each buffer
//!   kind settles its own way.
//!   - A vertex buffer writes in place. The (DYNAMIC) game opted into the
//!     "I manage timing" contract (DISCARD/NOOVERWRITE discipline), the
//!     same one non-persistent mapped-buffer APIs (e.g. OpenGL
//!     `glBufferSubData`) make implicitly. Append-only UI batchers live
//!     here; renaming them on every call drives memory-allocation-failure
//!     symptoms. D3D9 promises no such thing on a plain Lock, so this is a
//!     deliberate divergence: `docs/STATUS.md#kept-divergences` lists it
//!     and `unix/conformance/CONFORMANCE.md` carries its conformance-site
//!     rationale. It has no other side effect, so `d3d9` counts it into a
//!     perf row. The overlap test the index buffer makes cannot serve
//!     here: an indexed draw's vertex range is known only from below
//!     (`indexed_vb_range_lower_bound`), so every window above a draw's
//!     base vertex would overlap and a batcher would rename on every lock.
//!   - An index buffer knows the bytes its queued draws read, per submit
//!     seq (`PendingReads`), so `refine_index_lock` keeps the D3D9
//!     contract for this lock: a window that misses the bytes of draws
//!     not yet retired writes in place, one that overlaps them renames
//!     with a CPU preserve, or waits for those draws while another lock
//!     is open. A NOOVERWRITE lock of an index buffer is checked the same
//!     way against the reads queued before the last lock without that
//!     flag, since the promise covers only the draws after it
//!     (`settle_index_lock`).
//!
//! A DISCARD or plain whole-buffer Lock taken while another Lock of the
//! buffer is open renames like any other, for both buffer kinds. The earlier
//! Lock's pointer then addresses the backing the rename replaced, not the
//! live one, and stays valid until its `Unlock`: the caller keeps that
//! backing out of retention while any Lock is open
//! ([`crate::open_locks::OpenLocks`]).
//!
//! `Staged` buffers get their own two rules here. `records_dirty_range`
//! decides whether a `Lock` widens the pending-upload range at all, which
//! is where `D3DLOCK_READONLY` is honoured, and only in the pool that
//! gives it meaning. `may_trust_lock_bounds`
//! then decides whether the `[OffsetToLock, SizeToLock)` window a title
//! announces bounds the bytes it actually writes, and therefore whether
//! the Unlock upload can be narrowed to that window or has to carry the
//! whole buffer. It answers yes for an ordinary lock unless
//! `buffer.ignoreLockBounds` is set, because a whole-buffer range here is
//! not a wider memcpy but a rename; it answers no either way for the two
//! lock shapes that name no narrower window, `D3DLOCK_DISCARD` and a zero
//! `SizeToLock`.
//!
//! Side effects (allocate `PageBox`, sync memcpy preserve, queue or keep
//! the old backing, wait for queued draws, bump perf counters) stay in `d3d9`;
//! this module returns a verdict, and drops the retired spans of the read
//! record it consults.

use mtld3d_types::{
    D3DLOCK_DISCARD, D3DLOCK_NOOVERWRITE, D3DLOCK_READONLY, D3DPOOL_DEFAULT, D3DPOOL_MANAGED,
    D3DUSAGE_DYNAMIC,
};

use crate::pending_reads::PendingReads;

/// What the caller should do with the old backing's contents on a rename.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreserveKind {
    /// No preserve needed: `D3DLOCK_DISCARD` was set.
    ///
    /// The game explicitly abandons the prior bytes.
    None,
    /// Carry the old bytes across via synchronous memcpy inside the `Lock` call.
    ///
    /// Reached by every whole-buffer non-DISCARD contended Lock (the game
    /// may read the whole buffer via the Lock pointer, and D3D9 does not
    /// discard on a plain Lock, even for a `D3DUSAGE_WRITEONLY` buffer),
    /// and by a partial index-buffer Lock whose window overlaps bytes
    /// queued draws still read (`refine_index_lock`), whose untouched
    /// bytes must survive in the new backing.
    /// The memcpy is synchronous because the game is allowed to read back
    /// via CPU, and a deferred GPU blit would not be visible in time.
    Cpu,
}

/// Decision for a single `Lock` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockPlan {
    /// Hand back a pointer into the existing backing.
    ///
    /// Either uncontended, or the caller promised no in-flight overlap
    /// (NOOVERWRITE / READONLY).
    WriteInPlace,
    /// Check the lock window against the bytes queued draws may still read.
    ///
    /// D3D9 keeps the write from reaching those draws. A vertex buffer
    /// writes in place anyway, the kept divergence the module doc
    /// describes; an index buffer settles it with `refine_index_lock`.
    ContendedPartial,
    /// Swap the buffer's current backing for a fresh allocation and apply `preserve`.
    ///
    /// Caller must hand the old backing to seq-gated retention through
    /// [`crate::open_locks::OpenLocks::retire_replaced`] before returning the
    /// Lock pointer, which keeps it allocated while another Lock is open.
    Rename { preserve: PreserveKind },
}

/// Decision for a single `Lock` call on a `Direct` index buffer.
#[derive(Debug, PartialEq, Eq)]
pub enum IndexLockPlan {
    /// Hand back a pointer into the existing backing.
    WriteInPlace,
    /// As [`LockPlan::Rename`].
    Rename { preserve: PreserveKind },
    /// Wait until the GPU has finished submit seq `seq`, then write in place.
    ///
    /// A partial plain lock or a NOOVERWRITE lock reaching an earlier
    /// lock's queued reads takes this path while another lock is open.
    /// A plain lock waits for the buffer's last submit seq. A NOOVERWRITE
    /// lock waits only for the newest seq of the reads queued before the
    /// last lock without that flag: the draws after it are covered by the
    /// promise, and a wait for the frame being recorded would flush it.
    /// That Lock's pointer still maps the current backing, and what the
    /// game writes through it after this call has to reach the backing
    /// later draws read, which a rename would leave behind. A DISCARD or
    /// plain whole-buffer Lock in the same position renames instead: the open
    /// Lock's pointer then addresses the backing the rename replaced, which
    /// stays allocated until that Lock's `Unlock`, and its writes no longer
    /// reach the backing later draws read.
    AwaitQueuedDraws { seq: u64 },
}

/// Decide how to handle a `Lock` given the buffer's state and the caller's flags.
///
/// - `flags` is the raw `D3DLOCK_*` bitfield from the game.
/// - `_usage` is the buffer's `D3DUSAGE_*` bitfield captured at creation.
///   Currently unread — a plain Lock preserves contents regardless of
///   `D3DUSAGE_WRITEONLY` — but kept for caller symmetry and the test matrix.
/// - `logical_len` is the buffer's length in bytes (the D3D9-visible
///   size, not the `PageBox`-padded capacity).
/// - `offset_to_lock` / `size_to_lock` are the lock range. A
///   `size_to_lock` of 0 means "to end of buffer" per D3D9.
/// - `last_submit_seq` is the submit seq at which this buffer was
///   last referenced by a GPU-visible draw. Zero if never submitted.
/// - `coherent_seq` is the encoder thread's last retired submit seq.
///
/// Unknown high bits in `flags` are ignored here — the caller logs
/// them via `log_once_warn!`.
#[must_use]
pub fn plan_lock(
    flags: u32,
    _usage: u32,
    logical_len: u32,
    offset_to_lock: u32,
    size_to_lock: u32,
    last_submit_seq: u64,
    coherent_seq: u64,
) -> LockPlan {
    if flags & (D3DLOCK_NOOVERWRITE | D3DLOCK_READONLY) != 0 {
        return LockPlan::WriteInPlace;
    }
    if last_submit_seq <= coherent_seq {
        return LockPlan::WriteInPlace;
    }
    if flags & D3DLOCK_DISCARD != 0 {
        return LockPlan::Rename {
            preserve: PreserveKind::None,
        };
    }

    // `size_to_lock == 0` means "to end of buffer" per D3D9.
    let effective_size = if size_to_lock == 0 {
        logical_len.saturating_sub(offset_to_lock)
    } else {
        size_to_lock.min(logical_len.saturating_sub(offset_to_lock))
    };
    let whole_buffer = offset_to_lock == 0 && effective_size >= logical_len;
    if whole_buffer {
        // A plain (non-DISCARD) whole-buffer Lock must preserve the old bytes
        // even for a D3DUSAGE_WRITEONLY buffer: D3D9 does not discard on a plain
        // Lock, so the prior contents survive a contended rename. The "app
        // abandons old bytes" case is the explicit D3DLOCK_DISCARD branch above
        // (PreserveKind::None).
        return LockPlan::Rename {
            preserve: PreserveKind::Cpu,
        };
    }

    // Partial non-DISCARD non-NOOVERWRITE contended Lock. `plan_lock`
    // serves only `Direct` (DYNAMIC) buffers, where the game opted into
    // the DISCARD/NOOVERWRITE timing contract, and the caller decides
    // what that contract buys for its buffer kind. (Non-DYNAMIC buffers
    // are `Staged`: their partial writes upload only the dirtied range to
    // a separate device buffer on Unlock and never reach `plan_lock`, so
    // there is no partial-rename race to guard against here.)
    LockPlan::ContendedPartial
}

/// Settle a `Direct` index buffer's `Lock` against the bytes its queued draws read.
///
/// Only [`LockPlan::ContendedPartial`] changes: a window that misses
/// `pending_reads` writes in place, since D3D9 keeps queued draws from
/// seeing a write and these draws read none of its bytes. One that
/// overlaps them renames with a CPU preserve, which carries the bytes
/// outside the window into the new backing. While another lock is open it
/// waits for the draws instead (see [`IndexLockPlan::AwaitQueuedDraws`]).
/// Every other plan keeps its `plan_lock` verdict, open lock or not.
///
/// - `pending_reads` holds the ranges these draws may still read,
///   with the spans of retired seqs already dropped
///   ([`PendingReads::retire_through`]). It may over-cover but never
///   under-cover, or a write lands under a draw that reads it.
/// - `offset_to_lock` / `size_to_lock` are the lock window, a
///   `size_to_lock` of 0 meaning to end of buffer per D3D9, and
///   `logical_len` is the buffer's D3D9-visible length.
/// - `another_lock_open` is whether a `Lock` on the buffer has not yet
///   been ended by its `Unlock`.
/// - `await_seq` is the submit seq a wait has to reach, after which no
///   draw `pending_reads` counts reads the backing.
#[must_use]
pub fn refine_index_lock(
    plan: LockPlan,
    pending_reads: &PendingReads,
    offset_to_lock: u32,
    size_to_lock: u32,
    logical_len: u32,
    another_lock_open: bool,
    await_seq: u64,
) -> IndexLockPlan {
    match plan {
        LockPlan::WriteInPlace => IndexLockPlan::WriteInPlace,
        LockPlan::Rename { preserve } => IndexLockPlan::Rename { preserve },
        LockPlan::ContendedPartial => {
            let requested_end = offset_to_lock.saturating_add(size_to_lock);
            let end = if size_to_lock == 0 || requested_end > logical_len {
                logical_len
            } else {
                requested_end
            };
            if !pending_reads.overlaps(offset_to_lock, end) {
                IndexLockPlan::WriteInPlace
            } else if another_lock_open {
                IndexLockPlan::AwaitQueuedDraws { seq: await_seq }
            } else {
                IndexLockPlan::Rename {
                    preserve: PreserveKind::Cpu,
                }
            }
        }
    }
}

/// The lock request and buffer state a `Direct` index buffer's `Lock` is settled on.
pub struct IndexLockParams {
    /// The raw `D3DLOCK_*` bitfield from the game.
    pub flags: u32,
    /// The buffer's creation `D3DUSAGE_*` bitfield, passed on to [`plan_lock`].
    pub usage: u32,
    /// The buffer's D3D9-visible length in bytes.
    pub logical_len: u32,
    /// The start of the lock window.
    pub offset_to_lock: u32,
    /// The size of the lock window, 0 meaning to end of buffer per D3D9.
    pub size_to_lock: u32,
    /// The submit seq of the buffer's last GPU-visible draw, 0 if never submitted.
    pub last_submit_seq: u64,
    /// The last submit seq the GPU retired.
    pub coherent_seq: u64,
    /// Whether a `Lock` on the buffer has not yet been ended by its `Unlock`.
    pub another_lock_open: bool,
}

/// Whether a `Direct` index buffer's `Lock` writes in place without consulting any queued reads.
///
/// `D3DLOCK_READONLY` promises no write. `D3DLOCK_NOOVERWRITE` promises to
/// miss the bytes of every draw since the last lock without that flag, so
/// when no read was queued before that lock (`reads_before_lock` is empty)
/// nothing is left to check. The caller asks this before the map mode, the
/// device and its coherent seq, so a NOOVERWRITE append with an empty
/// snapshot costs the READONLY and NOOVERWRITE flag tests and one length
/// test here, then one flag test in [`record_lock_boundary`].
#[must_use]
pub const fn index_lock_skips_reads(flags: u32, reads_before_lock: &PendingReads) -> bool {
    flags & D3DLOCK_READONLY != 0
        || (flags & D3DLOCK_NOOVERWRITE != 0 && reads_before_lock.is_empty())
}

/// Whether a successful `Lock` with these flags starts a new `D3DLOCK_NOOVERWRITE` promise.
///
/// NOOVERWRITE promises only that the write misses the draws issued since
/// the last lock without that flag. Every such lock, plain, READONLY or
/// DISCARD, moves that boundary: the draws queued before it are the ones a
/// later NOOVERWRITE lock may still overwrite, so the caller records their
/// reads as `reads_before_lock` once the lock has succeeded.
#[must_use]
pub const fn starts_nooverwrite_promise(flags: u32) -> bool {
    flags & D3DLOCK_NOOVERWRITE == 0
}

/// Decide a `Direct` index buffer's `Lock` against the queued reads it may reach.
///
/// A lock [`index_lock_skips_reads`] lets through writes in place. A
/// `D3DLOCK_NOOVERWRITE` lock, with `D3DLOCK_DISCARD` or without, is checked
/// as [`LockPlan::ContendedPartial`] against `reads_before_lock` whatever its
/// window, since its promise covers only the draws after the last lock
/// without the flag. Any other lock takes [`plan_lock`]'s verdict, checked
/// against `pending_reads`. The record consulted first drops the spans of
/// seqs the GPU has retired ([`PendingReads::retire_through`]), and
/// [`refine_index_lock`] then decides. A wait is for the buffer's last
/// submit seq, or for a NOOVERWRITE lock the newest seq left in
/// `reads_before_lock` (see [`IndexLockPlan::AwaitQueuedDraws`]); after it
/// the caller updates both records with [`retire_awaited_reads`].
///
/// - `pending_reads` holds the index bytes every draw not yet retired may
///   still read.
/// - `reads_before_lock` holds those of the draws queued before the last
///   lock without `D3DLOCK_NOOVERWRITE`.
#[must_use]
pub fn settle_index_lock(
    params: &IndexLockParams,
    pending_reads: &mut PendingReads,
    reads_before_lock: &mut PendingReads,
) -> IndexLockPlan {
    if index_lock_skips_reads(params.flags, reads_before_lock) {
        return IndexLockPlan::WriteInPlace;
    }
    let (plan, reads, await_seq) = if params.flags & D3DLOCK_NOOVERWRITE != 0 {
        reads_before_lock.retire_through(params.coherent_seq);
        // An empty record overlaps no window, so the fallback is never waited for.
        let await_seq = reads_before_lock
            .newest_seq()
            .unwrap_or(params.last_submit_seq);
        (LockPlan::ContendedPartial, &*reads_before_lock, await_seq)
    } else {
        pending_reads.retire_through(params.coherent_seq);
        let plan = plan_lock(
            params.flags,
            params.usage,
            params.logical_len,
            params.offset_to_lock,
            params.size_to_lock,
            params.last_submit_seq,
            params.coherent_seq,
        );
        (plan, &*pending_reads, params.last_submit_seq)
    };
    refine_index_lock(
        plan,
        reads,
        params.offset_to_lock,
        params.size_to_lock,
        params.logical_len,
        params.another_lock_open,
        await_seq,
    )
}

/// Update a `Direct` index buffer's read records once its `Lock` has waited for submit seq `seq`.
///
/// The wait answers for every read the snapshot holds, so it empties.
/// `pending_reads` drops only the spans at or below `seq`: a NOOVERWRITE
/// lock waits for the reads before the last lock without that flag, and the
/// draws after it stay queued. `last_submit_seq` goes to 0 only when the
/// wait reached it, which also empties `pending_reads`, since no span's seq
/// is above it. A draw that recorded no span (its window starts past the
/// buffer's end) still raises `last_submit_seq`, so an empty `pending_reads`
/// alone does not say that no draw is queued.
pub fn retire_awaited_reads(
    seq: u64,
    pending_reads: &mut PendingReads,
    reads_before_lock: &mut PendingReads,
    last_submit_seq: &mut u64,
) {
    reads_before_lock.clear();
    pending_reads.retire_through(seq);
    if seq >= *last_submit_seq {
        *last_submit_seq = 0;
    }
}

/// Take the snapshot a successful `Lock` leaves for the next `D3DLOCK_NOOVERWRITE` lock.
///
/// A lock that [`starts_nooverwrite_promise`] on a `Direct` buffer copies
/// `pending_reads`, as the lock left it, into `reads_before_lock`; any other
/// leaves the snapshot alone. The flags are tested before the map mode, so
/// a NOOVERWRITE append stops at the flag test. The caller runs this only
/// once the lock has succeeded: a refused lock starts no promise.
pub fn record_lock_boundary(
    flags: u32,
    map_mode: BufferMapMode,
    pending_reads: &PendingReads,
    reads_before_lock: &mut PendingReads,
) {
    if starts_nooverwrite_promise(flags) && matches!(map_mode, BufferMapMode::Direct) {
        reads_before_lock.snapshot_from(pending_reads);
    }
}

/// How a VB/IB's CPU writes reach the GPU — chosen once at creation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferMapMode {
    /// Zero-copy: a single `bytesNoCopy` backing the GPU reads directly.
    ///
    /// The game manages write/draw timing via `DISCARD`/`NOOVERWRITE`.
    /// Reached only by `D3DPOOL_DEFAULT` + `D3DUSAGE_DYNAMIC` buffers — the
    /// per-frame UI batcher. This is the path `plan_lock` serves.
    Direct,
    /// Separate CPU staging + a persistent GPU device buffer.
    ///
    /// `Unlock` uploads only the dirtied range. Reached by everything else:
    /// any non-`DEFAULT` pool (regardless of usage) or any non-`DYNAMIC`
    /// buffer — typically static geometry, where renaming the whole backing
    /// on every Lock would allocate far more than a dirty-range upload.
    Staged,
}

/// Pick a buffer's map mode at creation from its pool and usage.
///
/// `Direct` (zero-copy) only when the buffer is `D3DPOOL_DEFAULT` *and*
/// `D3DUSAGE_DYNAMIC`; everything else is `Staged`. D3D9 forbids
/// `MANAGED + DYNAMIC`, so in practice `DYNAMIC` implies `DEFAULT`, but
/// keying on both is the exact rule and routes `MANAGED`/`SYSTEMMEM`
/// statics to `Staged` correctly.
#[must_use]
pub const fn classify_map_mode(usage: u32, pool: u32) -> BufferMapMode {
    if pool == D3DPOOL_DEFAULT && usage & D3DUSAGE_DYNAMIC != 0 {
        BufferMapMode::Direct
    } else {
        BufferMapMode::Staged
    }
}

/// Whether a `Staged` buffer's `Lock` bounds may be taken as the extent of its writes.
///
/// A `Staged` buffer has a device buffer separate from its CPU staging and
/// uploads only the range recorded at `Lock`, so every byte a title writes
/// through the returned pointer without naming it is dropped and the GPU
/// reads whatever the device allocation happened to hold. A real D3D9
/// driver never noticed such a write, because the pointer it handed back
/// was into the single allocation the GPU read.
///
/// `true`, the default, means the announcement is taken at its word: it is
/// the dirty range D3D9 describes, the titles that overrun it are rare,
/// and widening is far more expensive here than the extra copy it looks
/// like. A whole-buffer range always overlaps a range a draw already read
/// this frame, so it takes the rename-at-overlap path, which costs a fresh
/// device buffer, a full device-to-device preserve copy, and retention
/// against `memory.vbibRetentionCapMB`, where reaching the cap forces a
/// synchronous mid-frame submit.
///
/// `ignore_configured` is `buffer.ignoreLockBounds`, for a title that
/// provably writes outside the window it names. It applies to every
/// `Staged` buffer, whatever its pool and usage: no pool's contract says
/// how far a write through the returned pointer may reach, so a title that
/// miscounts the window it announces miscounts it on a `MANAGED` buffer as
/// readily as on a `DEFAULT` one.
///
/// Two further terms hold in both positions, because neither names a
/// narrower window to disbelieve in the first place. `D3DLOCK_DISCARD`
/// abandons the whole buffer's contents by definition, and reaching it on
/// a `Staged` buffer means the flag was used outside the
/// `D3DUSAGE_DYNAMIC` it is defined for, which the caller warns about.
/// `SizeToLock == 0` is documented as locking the entire buffer, which
/// also settles the undocumented `(offset > 0, 0)` form: widening to
/// `[0, logical_len)` uploads the head rather than leaving it as the
/// previous upload left it.
///
/// - `flags` is the raw `D3DLOCK_*` bitfield from the game.
/// - `_usage` / `_pool` are the buffer's creation `D3DUSAGE_*` bitfield and
///   `D3DPOOL_*` value. Neither is read: the rule has no pool or usage
///   term. They stay so the caller passes what it has, and so the test
///   matrix can pin that independence over every pair reaching `Staged`.
/// - `size_to_lock` is the announced size, `0` meaning to end of buffer.
#[must_use]
pub const fn may_trust_lock_bounds(
    flags: u32,
    _usage: u32,
    _pool: u32,
    size_to_lock: u32,
    ignore_configured: bool,
) -> bool {
    !ignore_configured && size_to_lock != 0 && flags & D3DLOCK_DISCARD == 0
}

/// Whether a `Staged` buffer's `Lock` widens the range its `Unlock` will upload.
///
/// `D3DLOCK_READONLY` promises the caller will not write, and that promise
/// buys something only where a system-memory master copy exists whose
/// upload can be skipped, which is `D3DPOOL_MANAGED`: the pool is defined
/// by the runtime holding that copy and refreshing the device one from the
/// ranges the application dirties. An unmanaged pool has no second copy
/// and nothing to read back, so the flag carries no information there and
/// a write made under it has to reach the device buffer like any other.
///
/// `D3DLOCK_NO_DIRTY_UPDATE` is deliberately **not** honoured, and the
/// difference from READONLY is the whole point: it asks that the region
/// stay out of the dirty record, but it is not a promise that nothing was
/// written. Dropping the range would drop the write. That is safe only for
/// an implementation that uploads a managed buffer at draw time from a
/// standing whole-buffer dirty range, where the bytes ride along on the
/// next upload anyway. This one uploads at `Unlock` and clears the range,
/// so the write would simply be lost. The conformance suite pins that it
/// must not be: it fills a `MANAGED` buffer under no flags, refills it
/// under `NO_DIRTY_UPDATE` with no draw in between, and requires the draw
/// to show the second fill.
///
/// Returning `false` never loses a buffer's opening contents: creation
/// seeds a `Staged` buffer's range full, so the first `Unlock` carries
/// every byte however the title filled it, and a fill made entirely
/// through locks this rejects still reaches the GPU once.
///
/// - `flags` is the raw `D3DLOCK_*` bitfield from the game.
/// - `pool` is the buffer's creation `D3DPOOL_*` value.
#[must_use]
pub const fn records_dirty_range(flags: u32, pool: u32) -> bool {
    !(flags & D3DLOCK_READONLY != 0 && pool == D3DPOOL_MANAGED)
}

/// Whether an overlapping staged upload leaves bytes to preserve on rename.
///
/// `device_len` is the allocated, padded device-buffer length, not the
/// logical length exposed to the application. Only an exact full upload
/// replaces every byte; a partial upload must carry the old complement.
#[must_use]
pub const fn stage_upload_needs_preserve(device_len: u64, offset: u32, size: u32) -> bool {
    offset != 0 || size as u64 != device_len
}

#[cfg(test)]
mod tests;
