//! Unit tests for the VB/IB `Lock` planner.
//!
//! A matrix over lock flags, usage, lock range and submit-seq contention pins every arm of
//! `plan_lock`: `D3DLOCK_NOOVERWRITE` / `D3DLOCK_READONLY` and uncontended locks write in
//! place, `D3DLOCK_DISCARD` renames with no preserve, a contended whole-buffer lock renames
//! and preserves, and a contended partial lock is `ContendedPartial`, which a vertex buffer
//! writes in place so an append-only batcher is not renamed per call. `refine_index_lock` is
//! pinned on that arm: a window that misses the queued reads writes in place, one that
//! overlaps them renames with a CPU preserve, or waits while another lock is open, a window
//! over reads whose seq has retired writes in place, and every other plan passes through.
//! `settle_index_lock` is pinned on which record a lock consults (a NOOVERWRITE lock, DISCARD
//! with it or not, the reads queued before the last lock without NOOVERWRITE, any other lock
//! the live reads, READONLY none) and on the seq a wait is for: the newest seq of the snapshot
//! for NOOVERWRITE, the last submit seq otherwise. `index_lock_skips_reads` and
//! `starts_nooverwrite_promise` are pinned on the flags and the empty record they key on.
//! `retire_awaited_reads` is pinned on what a wait leaves queued and when it resets the last
//! submit seq, and `record_lock_boundary` on which locks replace the snapshot.
//! `classify_map_mode` pins `Direct` to `DEFAULT` plus `DYNAMIC` alone.
//! `may_trust_lock_bounds` is pinned over every pool/usage pair that reaches `Staged`, under
//! both `buffer.ignoreLockBounds` positions: off it trusts every announcement, on it trusts
//! none of them, `MANAGED` and `DYNAMIC` included. The two cases where there is no narrower
//! announcement to disbelieve (`D3DLOCK_DISCARD` and a zero `SizeToLock`) and the flags that
//! are no part of the rule are pinned in both positions too. `records_dirty_range` is pinned
//! per pool: `D3DLOCK_READONLY` suppresses the range only on `MANAGED`,
//! `D3DLOCK_NO_DIRTY_UPDATE` suppresses it nowhere, and any other lock records its range in
//! every pool.

use mtld3d_types::{D3DLOCK_NO_DIRTY_UPDATE, D3DUSAGE_WRITEONLY};

use super::*;

const DEFAULT_FLAGS: u32 = 0;
const NO_USAGE: u32 = 0;
const RETIRED_SEQ: u64 = 10;
const IN_FLIGHT_SEQ: u64 = 20;
const COHERENT: u64 = 15;
const LEN: u32 = 4096;

#[test]
fn noncontended_lock_is_write_in_place() {
    assert_eq!(
        plan_lock(DEFAULT_FLAGS, NO_USAGE, LEN, 0, 1024, RETIRED_SEQ, COHERENT),
        LockPlan::WriteInPlace
    );
}

#[test]
fn readonly_bypasses_rename_even_when_contended() {
    assert_eq!(
        plan_lock(
            D3DLOCK_READONLY,
            NO_USAGE,
            LEN,
            0,
            1024,
            IN_FLIGHT_SEQ,
            COHERENT
        ),
        LockPlan::WriteInPlace
    );
}

#[test]
fn nooverwrite_bypasses_rename_even_when_contended() {
    assert_eq!(
        plan_lock(
            D3DLOCK_NOOVERWRITE,
            NO_USAGE,
            LEN,
            0,
            1024,
            IN_FLIGHT_SEQ,
            COHERENT
        ),
        LockPlan::WriteInPlace
    );
}

/// `plan_lock` writes NOOVERWRITE and READONLY in place over any window, the whole buffer too.
///
/// A vertex buffer takes this verdict as it is. An index buffer settles
/// these flags in `settle_index_lock` instead, pinned with it below.
#[test]
fn nooverwrite_or_readonly_contended_lock_of_any_window_writes_in_place() {
    for flags in [D3DLOCK_NOOVERWRITE, D3DLOCK_READONLY] {
        for (offset, size) in [(1024, 1024), (0, LEN), (0, 0), (256, 0)] {
            assert_eq!(
                plan_lock(flags, NO_USAGE, LEN, offset, size, IN_FLIGHT_SEQ, COHERENT),
                LockPlan::WriteInPlace,
                "flags={flags:#x} offset={offset} size={size}"
            );
        }
    }
}

#[test]
fn discard_contended_renames_with_no_preserve() {
    assert_eq!(
        plan_lock(
            D3DLOCK_DISCARD,
            NO_USAGE,
            LEN,
            0,
            1024,
            IN_FLIGHT_SEQ,
            COHERENT
        ),
        LockPlan::Rename {
            preserve: PreserveKind::None
        }
    );
}

/// Partial plain contended Locks are `ContendedPartial`, regardless of usage.
///
/// `plan_lock` serves only `Direct` (DYNAMIC) buffers, which manage
/// write/draw timing via DISCARD/NOOVERWRITE; non-DYNAMIC buffers are
/// `Staged` and never reach here (their partial writes upload a dirty
/// range instead).
#[test]
fn partial_contended_lock_is_contended_partial() {
    for usage in [NO_USAGE, D3DUSAGE_DYNAMIC, D3DUSAGE_WRITEONLY] {
        assert_eq!(
            plan_lock(
                DEFAULT_FLAGS,
                usage,
                LEN,
                256,
                1024,
                IN_FLIGHT_SEQ,
                COHERENT
            ),
            LockPlan::ContendedPartial,
            "usage={usage:#x}"
        );
    }
}

/// Whole-buffer WRITEONLY contended still renames.
///
/// The game has access to every byte; no-overlap is impossible to
/// guarantee. A plain (non-DISCARD) whole-buffer Lock preserves the old
/// bytes even for a WRITEONLY buffer — per the D3D9 lock model a plain
/// Lock does not discard.
#[test]
fn writeonly_whole_buffer_contended_lock_renames_with_cpu_preserve() {
    assert_eq!(
        plan_lock(
            DEFAULT_FLAGS,
            D3DUSAGE_WRITEONLY,
            LEN,
            0,
            LEN,
            IN_FLIGHT_SEQ,
            COHERENT
        ),
        LockPlan::Rename {
            preserve: PreserveKind::Cpu
        }
    );
}

/// Whole-buffer non-WRITEONLY contended renames AND preserves.
///
/// The game might read the whole buffer through the Lock pointer. Rare
/// in practice — non-WRITEONLY VBs are usually static.
#[test]
fn plain_whole_buffer_contended_lock_renames_with_cpu_preserve() {
    assert_eq!(
        plan_lock(
            DEFAULT_FLAGS,
            NO_USAGE,
            LEN,
            0,
            LEN,
            IN_FLIGHT_SEQ,
            COHERENT
        ),
        LockPlan::Rename {
            preserve: PreserveKind::Cpu
        }
    );
}

#[test]
fn writeonly_zero_size_is_whole_buffer() {
    // `size_to_lock == 0` means "to end of buffer" — from offset 0 that's the
    // whole buffer, which a plain Lock preserves (D3D9 doesn't discard).
    assert_eq!(
        plan_lock(
            DEFAULT_FLAGS,
            D3DUSAGE_WRITEONLY,
            LEN,
            0,
            0,
            IN_FLIGHT_SEQ,
            COHERENT
        ),
        LockPlan::Rename {
            preserve: PreserveKind::Cpu
        }
    );
}

/// Zero size from a nonzero offset reaches end of buffer but not the start.
///
/// Still partial, so `ContendedPartial`.
#[test]
fn zero_size_with_nonzero_offset_is_contended_partial() {
    assert_eq!(
        plan_lock(
            DEFAULT_FLAGS,
            D3DUSAGE_WRITEONLY,
            LEN,
            256,
            0,
            IN_FLIGHT_SEQ,
            COHERENT
        ),
        LockPlan::ContendedPartial
    );
}

#[test]
fn never_submitted_is_write_in_place() {
    // `last_submit_seq == 0` against any `coherent_seq >= 0` is
    // retired — nothing in flight to race with.
    assert_eq!(
        plan_lock(DEFAULT_FLAGS, NO_USAGE, LEN, 0, 1024, 0, 0),
        LockPlan::WriteInPlace
    );
}

#[test]
fn equal_seqs_are_retired() {
    // `last_submit_seq == coherent_seq` means the GPU has caught
    // up to this buffer's last submit; in-place is safe.
    assert_eq!(
        plan_lock(DEFAULT_FLAGS, NO_USAGE, LEN, 0, 1024, COHERENT, COHERENT),
        LockPlan::WriteInPlace
    );
}

#[test]
fn nooverwrite_wins_over_discard_under_contention() {
    // NOOVERWRITE's disjoint-write promise makes in-place safe
    // even under contention; the DISCARD bit is ignored.
    assert_eq!(
        plan_lock(
            D3DLOCK_DISCARD | D3DLOCK_NOOVERWRITE,
            NO_USAGE,
            LEN,
            0,
            1024,
            IN_FLIGHT_SEQ,
            COHERENT
        ),
        LockPlan::WriteInPlace
    );
}

#[test]
fn unknown_high_bits_do_not_affect_decision() {
    let unknown = 0x8000_0000;
    assert_eq!(
        plan_lock(
            unknown | D3DLOCK_DISCARD,
            NO_USAGE,
            LEN,
            0,
            1024,
            IN_FLIGHT_SEQ,
            COHERENT
        ),
        LockPlan::Rename {
            preserve: PreserveKind::None
        }
    );
    // No recognized flags + partial contended → ContendedPartial; the
    // unknown bit is ignored and doesn't perturb the decision.
    assert_eq!(
        plan_lock(unknown, NO_USAGE, LEN, 0, 1024, IN_FLIGHT_SEQ, COHERENT),
        LockPlan::ContendedPartial
    );
}

/// A lock range that runs past the buffer end clamps to the remaining bytes.
///
/// Still partial, so `ContendedPartial`.
#[test]
fn size_clamped_to_buffer_end_is_contended_partial() {
    assert_eq!(
        plan_lock(
            DEFAULT_FLAGS,
            D3DUSAGE_WRITEONLY,
            LEN,
            LEN - 256,
            1024,
            IN_FLIGHT_SEQ,
            COHERENT
        ),
        LockPlan::ContendedPartial
    );
}

// ── refine_index_lock ──

/// Queued draws read bytes `[1024, 2048)` of the buffer, split over two in-flight seqs.
fn pending_reads() -> PendingReads {
    let mut reads = PendingReads::empty();
    reads.note(IN_FLIGHT_SEQ - 1, 1024, 512, LEN);
    reads.note(IN_FLIGHT_SEQ, 1536, 512, LEN);
    reads
}

/// `plan_lock` then `refine_index_lock`, as `ib_lock` calls them, on a contended buffer.
fn plan_index_lock(
    flags: u32,
    usage: u32,
    offset_to_lock: u32,
    size_to_lock: u32,
    another_lock_open: bool,
) -> IndexLockPlan {
    plan_index_lock_at(
        flags,
        usage,
        offset_to_lock,
        size_to_lock,
        IN_FLIGHT_SEQ,
        another_lock_open,
    )
}

/// As [`plan_index_lock`], with the buffer's last submit seq given.
fn plan_index_lock_at(
    flags: u32,
    usage: u32,
    offset_to_lock: u32,
    size_to_lock: u32,
    last_submit_seq: u64,
    another_lock_open: bool,
) -> IndexLockPlan {
    refine_index_lock(
        plan_lock(
            flags,
            usage,
            LEN,
            offset_to_lock,
            size_to_lock,
            last_submit_seq,
            COHERENT,
        ),
        &pending_reads(),
        offset_to_lock,
        size_to_lock,
        LEN,
        another_lock_open,
        last_submit_seq,
    )
}

/// A plain partial lock over bytes a queued draw reads renames and carries the rest across.
#[test]
fn index_lock_over_queued_reads_renames_with_cpu_preserve() {
    for (offset, size) in [(1536, 256), (512, 1024), (2047, 1), (0, 1025)] {
        assert_eq!(
            plan_index_lock(DEFAULT_FLAGS, NO_USAGE, offset, size, false),
            IndexLockPlan::Rename {
                preserve: PreserveKind::Cpu
            },
            "offset={offset} size={size}"
        );
    }
}

/// A plain partial lock that misses every byte a queued draw reads writes in place.
#[test]
fn index_lock_beside_queued_reads_writes_in_place() {
    for (offset, size) in [(0, 1024), (2048, 1024), (3072, 1024), (2048, 0)] {
        assert_eq!(
            plan_index_lock(DEFAULT_FLAGS, NO_USAGE, offset, size, false),
            IndexLockPlan::WriteInPlace,
            "offset={offset} size={size}"
        );
    }
}

/// A zero `SizeToLock` reaches the end of the buffer, so from below the reads it overlaps them.
#[test]
fn index_lock_of_zero_size_reaches_the_end_of_the_buffer() {
    assert_eq!(
        plan_index_lock(DEFAULT_FLAGS, NO_USAGE, 256, 0, false),
        IndexLockPlan::Rename {
            preserve: PreserveKind::Cpu
        }
    );
    assert_eq!(
        plan_index_lock(DEFAULT_FLAGS, NO_USAGE, 2048, 0, false),
        IndexLockPlan::WriteInPlace
    );
}

/// A window running past the end is clamped there before the overlap test.
#[test]
fn index_lock_window_is_clamped_to_the_buffer() {
    assert_eq!(
        plan_index_lock(DEFAULT_FLAGS, NO_USAGE, LEN - 256, u32::MAX, false),
        IndexLockPlan::WriteInPlace
    );
    assert_eq!(
        plan_index_lock(DEFAULT_FLAGS, NO_USAGE, 1536, u32::MAX, false),
        IndexLockPlan::Rename {
            preserve: PreserveKind::Cpu
        }
    );
}

/// With no queued reads recorded, a plain partial lock writes in place.
#[test]
fn index_lock_with_no_queued_reads_writes_in_place() {
    for another_lock_open in [false, true] {
        assert_eq!(
            refine_index_lock(
                LockPlan::ContendedPartial,
                &PendingReads::empty(),
                0,
                0,
                LEN,
                another_lock_open,
                IN_FLIGHT_SEQ,
            ),
            IndexLockPlan::WriteInPlace,
            "another_lock_open={another_lock_open}"
        );
    }
}

/// A lock over bytes only retired draws read writes in place while later draws are queued.
///
/// `ib_lock` retires the spans through the coherent seq before it decides;
/// without that the retired frame's span would still force a rename.
#[test]
fn index_lock_over_retired_reads_writes_in_place() {
    let mut reads = PendingReads::empty();
    reads.note(RETIRED_SEQ, 0, 1024, LEN);
    reads.note(IN_FLIGHT_SEQ, 2048, 1024, LEN);
    let plan = plan_lock(
        DEFAULT_FLAGS,
        NO_USAGE,
        LEN,
        256,
        256,
        IN_FLIGHT_SEQ,
        COHERENT,
    );
    assert_eq!(plan, LockPlan::ContendedPartial);
    assert_eq!(
        refine_index_lock(plan, &reads, 256, 256, LEN, false, IN_FLIGHT_SEQ),
        IndexLockPlan::Rename {
            preserve: PreserveKind::Cpu
        },
        "before the retire"
    );
    reads.retire_through(COHERENT);
    assert_eq!(
        refine_index_lock(plan, &reads, 256, 256, LEN, false, IN_FLIGHT_SEQ),
        IndexLockPlan::WriteInPlace,
        "after the retire"
    );
    assert_eq!(
        refine_index_lock(plan, &reads, 2048, 256, LEN, false, IN_FLIGHT_SEQ),
        IndexLockPlan::Rename {
            preserve: PreserveKind::Cpu
        },
        "the in-flight span still counts"
    );
}

/// An uncontended lock over the recorded reads writes in place: the draws have finished.
#[test]
fn uncontended_index_lock_over_queued_reads_writes_in_place() {
    for last_submit_seq in [0, RETIRED_SEQ, COHERENT] {
        for another_lock_open in [false, true] {
            assert_eq!(
                plan_index_lock_at(
                    DEFAULT_FLAGS,
                    NO_USAGE,
                    1024,
                    1024,
                    last_submit_seq,
                    another_lock_open,
                ),
                IndexLockPlan::WriteInPlace,
                "last_submit_seq={last_submit_seq} another_lock_open={another_lock_open}"
            );
        }
    }
}

/// `D3DUSAGE_WRITEONLY` does not drop the preserve: the bytes outside the window are live.
#[test]
fn writeonly_index_lock_over_queued_reads_still_preserves() {
    assert_eq!(
        plan_index_lock(
            DEFAULT_FLAGS,
            D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY,
            1536,
            256,
            false
        ),
        IndexLockPlan::Rename {
            preserve: PreserveKind::Cpu
        }
    );
}

/// With another lock open, a plain partial lock over the queued reads waits for them.
#[test]
fn index_lock_over_queued_reads_with_another_lock_open_waits() {
    assert_eq!(
        plan_index_lock(DEFAULT_FLAGS, NO_USAGE, 1536, 256, true),
        IndexLockPlan::AwaitQueuedDraws { seq: IN_FLIGHT_SEQ }
    );
    assert_eq!(
        plan_index_lock(DEFAULT_FLAGS, NO_USAGE, 2048, 256, true),
        IndexLockPlan::WriteInPlace,
        "a window beside the reads needs no wait"
    );
}

/// A DISCARD or whole-buffer lock renames as `plan_lock` says, whether or not another is open.
#[test]
fn index_lock_rename_ignores_another_open_lock() {
    for another_lock_open in [false, true] {
        assert_eq!(
            plan_index_lock(D3DLOCK_DISCARD, NO_USAGE, 1536, 256, another_lock_open),
            IndexLockPlan::Rename {
                preserve: PreserveKind::None
            },
            "DISCARD, another_lock_open={another_lock_open}"
        );
        assert_eq!(
            plan_index_lock(DEFAULT_FLAGS, NO_USAGE, 0, 0, another_lock_open),
            IndexLockPlan::Rename {
                preserve: PreserveKind::Cpu
            },
            "whole buffer, another_lock_open={another_lock_open}"
        );
    }
}

// ── settle_index_lock ──

/// Reads queued before the last lock without NOOVERWRITE: `[1024, 1536)`, in flight.
fn reads_before_lock() -> PendingReads {
    let mut reads = PendingReads::empty();
    reads.note(IN_FLIGHT_SEQ - 1, 1024, 512, LEN);
    reads
}

/// Every queued read: those of [`reads_before_lock`] and `[2048, 2560)` drawn after that lock.
fn live_reads() -> PendingReads {
    let mut reads = reads_before_lock();
    reads.note(IN_FLIGHT_SEQ, 2048, 512, LEN);
    reads
}

/// A lock of `[offset_to_lock, offset_to_lock + size_to_lock)` on a contended `DYNAMIC` buffer.
const fn params(
    flags: u32,
    offset_to_lock: u32,
    size_to_lock: u32,
    another_lock_open: bool,
) -> IndexLockParams {
    IndexLockParams {
        flags,
        usage: D3DUSAGE_DYNAMIC,
        logical_len: LEN,
        offset_to_lock,
        size_to_lock,
        last_submit_seq: IN_FLIGHT_SEQ,
        coherent_seq: COHERENT,
        another_lock_open,
    }
}

/// `settle_index_lock` over [`live_reads`] and [`reads_before_lock`].
fn settle(
    flags: u32,
    offset_to_lock: u32,
    size_to_lock: u32,
    another_lock_open: bool,
) -> IndexLockPlan {
    settle_index_lock(
        &params(flags, offset_to_lock, size_to_lock, another_lock_open),
        &mut live_reads(),
        &mut reads_before_lock(),
    )
}

/// A NOOVERWRITE window that misses the reads queued before the last plain lock writes in place.
///
/// `[2048, 2560)` is read only by a draw after that lock, which the promise
/// covers, so overlapping it costs nothing.
#[test]
fn nooverwrite_lock_beside_the_reads_before_the_last_plain_lock_writes_in_place() {
    for (offset, size) in [(2048, 512), (0, 1024), (1536, 2048)] {
        for another_lock_open in [false, true] {
            assert_eq!(
                settle(D3DLOCK_NOOVERWRITE, offset, size, another_lock_open),
                IndexLockPlan::WriteInPlace,
                "offset={offset} size={size} another_lock_open={another_lock_open}"
            );
        }
    }
}

/// A NOOVERWRITE window over the reads queued before the last plain lock renames and preserves.
#[test]
fn nooverwrite_lock_over_the_reads_before_the_last_plain_lock_renames_with_cpu_preserve() {
    for (offset, size) in [(1024, 256), (1500, 100), (0, 0)] {
        assert_eq!(
            settle(D3DLOCK_NOOVERWRITE, offset, size, false),
            IndexLockPlan::Rename {
                preserve: PreserveKind::Cpu
            },
            "offset={offset} size={size}"
        );
    }
}

/// With another lock open, a NOOVERWRITE window over the reads before the plain lock waits.
///
/// The wait is for the snapshot's seq alone: the draw at the buffer's last
/// submit seq came after the plain lock, and the promise covers it.
#[test]
fn nooverwrite_lock_over_the_reads_before_the_last_plain_lock_with_another_lock_open_waits() {
    assert_eq!(
        settle(D3DLOCK_NOOVERWRITE, 1024, 256, true),
        IndexLockPlan::AwaitQueuedDraws {
            seq: IN_FLIGHT_SEQ - 1
        }
    );
}

/// A NOOVERWRITE wait is for the newest seq the snapshot holds, its last submit seq included.
#[test]
fn nooverwrite_wait_is_for_the_newest_seq_of_the_snapshot() {
    let mut before = reads_before_lock();
    before.note(IN_FLIGHT_SEQ, 2048, 512, LEN);
    assert_eq!(
        settle_index_lock(
            &params(D3DLOCK_NOOVERWRITE, 1024, 256, true),
            &mut live_reads(),
            &mut before,
        ),
        IndexLockPlan::AwaitQueuedDraws { seq: IN_FLIGHT_SEQ }
    );
}

/// A plain lock's wait is for the buffer's last submit seq, whatever seqs its reads carry.
#[test]
fn plain_index_lock_wait_is_for_the_last_submit_seq() {
    let mut request = params(DEFAULT_FLAGS, 1024, 256, true);
    request.last_submit_seq = IN_FLIGHT_SEQ + 1;
    assert_eq!(
        settle_index_lock(&request, &mut live_reads(), &mut reads_before_lock()),
        IndexLockPlan::AwaitQueuedDraws {
            seq: IN_FLIGHT_SEQ + 1
        }
    );
}

/// A NOOVERWRITE window over reads before the plain lock whose seq has retired writes in place.
#[test]
fn nooverwrite_lock_over_retired_reads_before_the_last_plain_lock_writes_in_place() {
    let mut before = PendingReads::empty();
    before.note(RETIRED_SEQ, 1024, 512, LEN);
    assert_eq!(
        settle_index_lock(
            &params(D3DLOCK_NOOVERWRITE, 1024, 256, true),
            &mut live_reads(),
            &mut before,
        ),
        IndexLockPlan::WriteInPlace
    );
    assert!(
        before.is_empty(),
        "the consulted record drops the retired span"
    );
}

/// `D3DLOCK_READONLY` writes in place whatever the reads, with NOOVERWRITE or DISCARD or alone.
#[test]
fn readonly_index_lock_writes_in_place_whatever_the_reads() {
    for flags in [
        D3DLOCK_READONLY,
        D3DLOCK_READONLY | D3DLOCK_NOOVERWRITE,
        D3DLOCK_READONLY | D3DLOCK_DISCARD,
    ] {
        assert!(index_lock_skips_reads(flags, &reads_before_lock()));
        for (offset, size) in [(1024, 256), (2048, 256), (0, 0)] {
            for another_lock_open in [false, true] {
                assert_eq!(
                    settle(flags, offset, size, another_lock_open),
                    IndexLockPlan::WriteInPlace,
                    "flags={flags:#x} offset={offset} size={size} open={another_lock_open}"
                );
            }
        }
    }
}

/// A NOOVERWRITE lock with no reads queued before the last plain lock skips every check.
#[test]
fn nooverwrite_lock_with_an_empty_snapshot_skips_the_reads() {
    let empty = PendingReads::empty();
    assert!(index_lock_skips_reads(D3DLOCK_NOOVERWRITE, &empty));
    assert!(!index_lock_skips_reads(
        D3DLOCK_NOOVERWRITE,
        &reads_before_lock()
    ));
    assert!(!index_lock_skips_reads(DEFAULT_FLAGS, &empty));
    assert_eq!(
        settle_index_lock(
            &params(D3DLOCK_NOOVERWRITE, 2048, 256, true),
            &mut live_reads(),
            &mut PendingReads::empty(),
        ),
        IndexLockPlan::WriteInPlace,
        "the live reads under the window are not consulted"
    );
}

/// A lock without NOOVERWRITE is checked against the live reads, never the snapshot.
///
/// The snapshot here covers `[0, 1024)`, which no live read does, and the
/// live reads cover `[2048, 2560)`, which the snapshot does not.
#[test]
fn index_lock_without_nooverwrite_consults_the_live_reads_not_the_snapshot() {
    let mut before = PendingReads::empty();
    before.note(IN_FLIGHT_SEQ - 1, 0, 1024, LEN);
    assert_eq!(
        settle_index_lock(
            &params(DEFAULT_FLAGS, 0, 512, false),
            &mut live_reads(),
            &mut before,
        ),
        IndexLockPlan::WriteInPlace,
        "a window over the snapshot alone"
    );
    assert_eq!(
        settle_index_lock(
            &params(DEFAULT_FLAGS, 2048, 256, false),
            &mut live_reads(),
            &mut PendingReads::empty(),
        ),
        IndexLockPlan::Rename {
            preserve: PreserveKind::Cpu
        },
        "a window over the live reads alone"
    );
}

/// `D3DLOCK_DISCARD` with `D3DLOCK_NOOVERWRITE` is settled as NOOVERWRITE alone.
///
/// The DISCARD bit is dropped: a window beside the reads before the last
/// plain lock keeps the backing, and one over them copies the old bytes.
#[test]
fn discard_with_nooverwrite_is_settled_as_nooverwrite() {
    const BOTH: u32 = D3DLOCK_DISCARD | D3DLOCK_NOOVERWRITE;
    assert_eq!(settle(BOTH, 2048, 256, false), IndexLockPlan::WriteInPlace);
    assert_eq!(
        settle(BOTH, 1024, 256, false),
        IndexLockPlan::Rename {
            preserve: PreserveKind::Cpu
        }
    );
    assert!(!starts_nooverwrite_promise(BOTH));
}

/// Every lock without NOOVERWRITE starts a new promise, and one with it does not.
#[test]
fn only_a_lock_without_nooverwrite_starts_a_new_promise() {
    for flags in [DEFAULT_FLAGS, D3DLOCK_READONLY, D3DLOCK_DISCARD] {
        assert!(starts_nooverwrite_promise(flags), "flags={flags:#x}");
    }
    for flags in [D3DLOCK_NOOVERWRITE, D3DLOCK_READONLY | D3DLOCK_NOOVERWRITE] {
        assert!(!starts_nooverwrite_promise(flags), "flags={flags:#x}");
    }
}

/// A plain partial lock over a span whose seq has retired writes in place and drops it.
///
/// A later draw that recorded no span keeps the buffer contended, so only the
/// retirement of `pending_reads` lets the lock through.
#[test]
fn plain_index_lock_over_retired_live_reads_writes_in_place_and_retires_them() {
    let mut live = PendingReads::empty();
    live.note(RETIRED_SEQ, 1024, 512, LEN);
    assert_eq!(
        settle_index_lock(
            &params(DEFAULT_FLAGS, 1024, 256, false),
            &mut live,
            &mut PendingReads::empty(),
        ),
        IndexLockPlan::WriteInPlace
    );
    assert!(live.is_empty());
}

// ── retire_awaited_reads ──

/// A plain lock's wait for the last submit seq empties both records and resets the seq.
#[test]
fn wait_for_the_last_submit_seq_empties_both_records() {
    let mut live = live_reads();
    let mut before = reads_before_lock();
    let mut last_submit_seq = IN_FLIGHT_SEQ;
    retire_awaited_reads(IN_FLIGHT_SEQ, &mut live, &mut before, &mut last_submit_seq);
    assert!(live.is_empty());
    assert!(before.is_empty());
    assert_eq!(last_submit_seq, 0);
}

/// A NOOVERWRITE wait for an older seq keeps the newer reads queued and contended.
///
/// The span drawn after the plain lock stays in `pending_reads`, the last
/// submit seq stays, and a later plain partial lock over that span still
/// renames, or waits for the last submit seq while another lock is open.
#[test]
fn wait_for_an_older_seq_keeps_the_newer_reads_queued() {
    let mut live = live_reads();
    let mut before = reads_before_lock();
    let mut last_submit_seq = IN_FLIGHT_SEQ;
    retire_awaited_reads(
        IN_FLIGHT_SEQ - 1,
        &mut live,
        &mut before,
        &mut last_submit_seq,
    );
    assert!(before.is_empty());
    assert_eq!(last_submit_seq, IN_FLIGHT_SEQ);
    assert!(!live.overlaps(1024, 1536), "the awaited span retired");
    assert_eq!(
        settle_index_lock(
            &params(DEFAULT_FLAGS, 2048, 256, false),
            &mut live,
            &mut before,
        ),
        IndexLockPlan::Rename {
            preserve: PreserveKind::Cpu
        }
    );
    assert_eq!(
        settle_index_lock(
            &params(DEFAULT_FLAGS, 2048, 256, true),
            &mut live,
            &mut before,
        ),
        IndexLockPlan::AwaitQueuedDraws { seq: IN_FLIGHT_SEQ }
    );
}

/// A wait below the last submit seq keeps that seq, even when it leaves no span behind.
///
/// A draw whose window starts past the buffer's end records no span but
/// still raises the last submit seq, and that draw is still queued.
#[test]
fn wait_below_the_last_submit_seq_keeps_it_when_no_span_is_left() {
    let mut live = reads_before_lock();
    let mut before = reads_before_lock();
    let mut last_submit_seq = IN_FLIGHT_SEQ;
    retire_awaited_reads(
        IN_FLIGHT_SEQ - 1,
        &mut live,
        &mut before,
        &mut last_submit_seq,
    );
    assert!(live.is_empty());
    assert!(before.is_empty());
    assert_eq!(last_submit_seq, IN_FLIGHT_SEQ);
}

// ── record_lock_boundary ──

/// A DISCARD lock leaves an empty snapshot, so the next NOOVERWRITE lock skips every check.
///
/// Contended, it renames and the caller clears both records; uncontended,
/// it retires every span. Either way nothing is left to snapshot.
#[test]
fn discard_lock_leaves_an_empty_snapshot() {
    let mut live = live_reads();
    let mut before = reads_before_lock();
    assert_eq!(
        settle_index_lock(
            &params(D3DLOCK_DISCARD, 0, 0, false),
            &mut live,
            &mut before
        ),
        IndexLockPlan::Rename {
            preserve: PreserveKind::None
        }
    );
    live.clear();
    before.clear();
    record_lock_boundary(D3DLOCK_DISCARD, BufferMapMode::Direct, &live, &mut before);
    assert!(
        index_lock_skips_reads(D3DLOCK_NOOVERWRITE, &before),
        "contended"
    );

    let mut live = live_reads();
    let mut before = reads_before_lock();
    let mut uncontended = params(D3DLOCK_DISCARD, 0, 0, false);
    uncontended.coherent_seq = IN_FLIGHT_SEQ;
    assert_eq!(
        settle_index_lock(&uncontended, &mut live, &mut before),
        IndexLockPlan::WriteInPlace
    );
    record_lock_boundary(D3DLOCK_DISCARD, BufferMapMode::Direct, &live, &mut before);
    assert!(
        index_lock_skips_reads(D3DLOCK_NOOVERWRITE, &before),
        "uncontended"
    );
}

/// A plain lock beside the queued reads that wrote in place snapshots exactly those reads.
#[test]
fn plain_lock_in_place_snapshots_the_queued_reads() {
    let mut live = live_reads();
    let mut before = PendingReads::empty();
    assert_eq!(
        settle_index_lock(
            &params(DEFAULT_FLAGS, 0, 1024, false),
            &mut live,
            &mut before
        ),
        IndexLockPlan::WriteInPlace
    );
    record_lock_boundary(DEFAULT_FLAGS, BufferMapMode::Direct, &live, &mut before);
    assert!(before.overlaps(1024, 1536));
    assert!(before.overlaps(2048, 2560));
    assert!(!before.overlaps(1536, 2048));
    assert_eq!(before.newest_seq(), live.newest_seq());
}

/// A NOOVERWRITE lock, or any lock of a `Staged` buffer, leaves the snapshot alone.
#[test]
fn nooverwrite_or_staged_lock_leaves_the_snapshot_alone() {
    let live = live_reads();
    for (flags, map_mode) in [
        (D3DLOCK_NOOVERWRITE, BufferMapMode::Direct),
        (
            D3DLOCK_READONLY | D3DLOCK_NOOVERWRITE,
            BufferMapMode::Direct,
        ),
        (DEFAULT_FLAGS, BufferMapMode::Staged),
    ] {
        let mut before = reads_before_lock();
        record_lock_boundary(flags, map_mode, &live, &mut before);
        assert!(
            !before.overlaps(2048, 2560),
            "flags={flags:#x} map_mode={map_mode:?}"
        );
        assert_eq!(before.newest_seq(), Some(IN_FLIGHT_SEQ - 1));
    }
}

// ── classify_map_mode ──

use mtld3d_types::{D3DPOOL_MANAGED, D3DPOOL_SCRATCH, D3DPOOL_SYSTEMMEM};

#[test]
fn default_dynamic_is_direct() {
    // The only zero-copy case: DEFAULT pool + DYNAMIC (the UI batcher).
    assert_eq!(
        classify_map_mode(D3DUSAGE_DYNAMIC, D3DPOOL_DEFAULT),
        BufferMapMode::Direct
    );
}

#[test]
fn default_static_is_staged() {
    assert_eq!(
        classify_map_mode(NO_USAGE, D3DPOOL_DEFAULT),
        BufferMapMode::Staged
    );
}

#[test]
fn default_writeonly_without_dynamic_is_staged() {
    // WRITEONLY alone doesn't make it Direct — DYNAMIC is required.
    assert_eq!(
        classify_map_mode(D3DUSAGE_WRITEONLY, D3DPOOL_DEFAULT),
        BufferMapMode::Staged
    );
}

#[test]
fn managed_dynamic_is_staged() {
    // Non-DEFAULT pool → Staged regardless of usage (D3D9 forbids
    // MANAGED+DYNAMIC, but the rule keys on pool).
    assert_eq!(
        classify_map_mode(D3DUSAGE_DYNAMIC, D3DPOOL_MANAGED),
        BufferMapMode::Staged
    );
}

#[test]
fn managed_static_is_staged() {
    assert_eq!(
        classify_map_mode(NO_USAGE, D3DPOOL_MANAGED),
        BufferMapMode::Staged
    );
}

#[test]
fn systemmem_is_staged() {
    assert_eq!(
        classify_map_mode(D3DUSAGE_DYNAMIC, D3DPOOL_SYSTEMMEM),
        BufferMapMode::Staged
    );
}

// ── may_trust_lock_bounds ──

/// The two `buffer.ignoreLockBounds` positions, named so the matrix rows read as prose.
const TRUST: bool = false;
const IGNORE: bool = true;
const SOME_SIZE: u32 = 1024;

/// Every pool/usage pair that reaches `Staged`, under both knob positions.
///
/// Off, the shipped default, every announcement binds. On, none does: the
/// rule has no pool or usage term, so `MANAGED` and `DYNAMIC` widen to the
/// whole buffer with everything else. The third column is the expected
/// answer with the knob on, written out per row rather than recomputed, so
/// a pool or usage carve-out reappearing in the predicate fails here; and
/// `classify_map_mode` is asserted per row so a row that stopped being
/// `Staged` fails here instead of quietly testing nothing.
#[test]
fn pool_usage_matrix_under_both_knob_positions() {
    const DYNAMIC_WRITEONLY: u32 = D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY;
    for (pool, usage, want_when_ignoring) in [
        // DEFAULT + DYNAMIC (with or without WRITEONLY) is `Direct`, so it
        // is absent: a `Direct` buffer shares its allocation with the GPU
        // and never consults a dirty range at all.
        (D3DPOOL_DEFAULT, NO_USAGE, false),
        (D3DPOOL_DEFAULT, D3DUSAGE_WRITEONLY, false),
        (D3DPOOL_MANAGED, NO_USAGE, false),
        (D3DPOOL_MANAGED, D3DUSAGE_WRITEONLY, false),
        (D3DPOOL_MANAGED, D3DUSAGE_DYNAMIC, false),
        (D3DPOOL_MANAGED, DYNAMIC_WRITEONLY, false),
        (D3DPOOL_SYSTEMMEM, NO_USAGE, false),
        (D3DPOOL_SYSTEMMEM, D3DUSAGE_WRITEONLY, false),
        (D3DPOOL_SYSTEMMEM, D3DUSAGE_DYNAMIC, false),
        (D3DPOOL_SYSTEMMEM, DYNAMIC_WRITEONLY, false),
        (D3DPOOL_SCRATCH, NO_USAGE, false),
        (D3DPOOL_SCRATCH, D3DUSAGE_WRITEONLY, false),
        (D3DPOOL_SCRATCH, D3DUSAGE_DYNAMIC, false),
        (D3DPOOL_SCRATCH, DYNAMIC_WRITEONLY, false),
    ] {
        assert_eq!(
            classify_map_mode(usage, pool),
            BufferMapMode::Staged,
            "row is not Staged: pool={pool} usage={usage:#x}"
        );
        assert!(
            may_trust_lock_bounds(DEFAULT_FLAGS, usage, pool, SOME_SIZE, TRUST),
            "knob off trusts every announcement: pool={pool} usage={usage:#x}"
        );
        assert_eq!(
            may_trust_lock_bounds(DEFAULT_FLAGS, usage, pool, SOME_SIZE, IGNORE),
            want_when_ignoring,
            "knob on: pool={pool} usage={usage:#x}"
        );
    }
}

/// A zero `SizeToLock` names no narrower window, in either knob position.
///
/// D3D9 documents `OffsetToLock` and `SizeToLock` both zero as locking the
/// entire buffer, so there is no announcement here to disbelieve and the
/// term is unconditional rather than part of the opt-in. Widening to
/// `[0, logical_len)` also settles the undocumented `(offset > 0, 0)` form,
/// which would otherwise upload `[offset, logical_len)` and leave the head
/// of the buffer carrying whatever the previous upload left.
#[test]
fn zero_size_to_lock_is_never_trusted() {
    for (usage, pool) in [
        (NO_USAGE, D3DPOOL_MANAGED),
        (D3DUSAGE_DYNAMIC, D3DPOOL_SYSTEMMEM),
        (NO_USAGE, D3DPOOL_DEFAULT),
    ] {
        for knob in [TRUST, IGNORE] {
            assert!(
                !may_trust_lock_bounds(DEFAULT_FLAGS, usage, pool, 0, knob),
                "pool={pool} usage={usage:#x} knob={knob}"
            );
        }
    }
}

/// `D3DLOCK_DISCARD` abandons the old bytes, in either knob position.
///
/// D3D9 documents the flag as discarding the whole buffer for a vertex or
/// index buffer, whatever range accompanies it, so like a zero
/// `SizeToLock` it leaves no announcement to disbelieve and the term is
/// unconditional. Reaching it on a `Staged` buffer means the title used
/// the flag outside the `D3DUSAGE_DYNAMIC` it is defined for, which
/// `vb_lock` warns about separately; taking the whole buffer is the
/// reading that matches what the flag claims.
#[test]
fn discard_always_voids_the_announcement() {
    for (usage, pool) in [
        (NO_USAGE, D3DPOOL_MANAGED),
        (D3DUSAGE_DYNAMIC, D3DPOOL_SYSTEMMEM),
        (D3DUSAGE_WRITEONLY, D3DPOOL_DEFAULT),
    ] {
        for knob in [TRUST, IGNORE] {
            assert!(
                !may_trust_lock_bounds(D3DLOCK_DISCARD, usage, pool, SOME_SIZE, knob),
                "pool={pool} usage={usage:#x} knob={knob}"
            );
        }
    }
}

/// Only `D3DLOCK_DISCARD` is part of the rule; the other flags leave it alone.
///
/// `D3DLOCK_READONLY` and `D3DLOCK_NO_DIRTY_UPDATE` decide whether a range
/// is recorded at all, which is `records_dirty_range`'s question, not this
/// one; an unrecognised high bit is ignored here as everywhere.
#[test]
fn unrelated_lock_flags_do_not_void_the_announcement() {
    const UNKNOWN_BIT: u32 = 0x8000_0000;
    for flags in [
        D3DLOCK_NOOVERWRITE,
        D3DLOCK_READONLY,
        D3DLOCK_NO_DIRTY_UPDATE,
        UNKNOWN_BIT,
    ] {
        for (usage, pool) in [
            (NO_USAGE, D3DPOOL_MANAGED),
            (D3DUSAGE_DYNAMIC, D3DPOOL_SYSTEMMEM),
            (D3DUSAGE_WRITEONLY, D3DPOOL_DEFAULT),
        ] {
            assert!(
                may_trust_lock_bounds(flags, usage, pool, SOME_SIZE, TRUST),
                "knob off: flags={flags:#x} pool={pool} usage={usage:#x}"
            );
            assert!(
                !may_trust_lock_bounds(flags, usage, pool, SOME_SIZE, IGNORE),
                "knob on: flags={flags:#x} pool={pool} usage={usage:#x}"
            );
        }
    }
}

// ── records_dirty_range ──

/// Every `D3DPOOL_*` value a `Staged` buffer can be created in.
const STAGED_POOLS: [u32; 4] = [
    D3DPOOL_MANAGED,
    D3DPOOL_DEFAULT,
    D3DPOOL_SYSTEMMEM,
    D3DPOOL_SCRATCH,
];

/// A lock that names neither flag records its range in every pool.
#[test]
fn a_plain_lock_records_its_range_in_every_pool() {
    for pool in STAGED_POOLS {
        for flags in [DEFAULT_FLAGS, D3DLOCK_NOOVERWRITE, D3DLOCK_DISCARD] {
            assert!(
                records_dirty_range(flags, pool),
                "pool={pool} flags={flags:#x}"
            );
        }
    }
}

/// `D3DLOCK_READONLY` suppresses the range only in `D3DPOOL_MANAGED`.
///
/// Managed is the pool that keeps a system-memory master copy, so skipping
/// the upload is what the promise buys. Elsewhere there is no second copy
/// to read back, the flag says nothing about what the device buffer needs,
/// and a title that writes under it anyway is still carried.
#[test]
fn read_only_is_honoured_only_by_the_managed_pool() {
    assert!(!records_dirty_range(D3DLOCK_READONLY, D3DPOOL_MANAGED));
    for pool in [D3DPOOL_DEFAULT, D3DPOOL_SYSTEMMEM, D3DPOOL_SCRATCH] {
        assert!(records_dirty_range(D3DLOCK_READONLY, pool), "pool={pool}");
    }
}

/// `D3DLOCK_NO_DIRTY_UPDATE` never suppresses the range, in any pool.
///
/// The flag asks that the region stay out of the dirty record, but it is
/// not a promise that nothing was written, so honouring it here would drop
/// the write: this path uploads at `Unlock` and clears the range, with no
/// later draw-time upload to carry the bytes. The conformance suite pins
/// it: a `MANAGED` buffer filled under no flags and refilled under this
/// flag, with no draw in between, must draw the second fill. Honouring the
/// flag drew the first.
#[test]
fn no_dirty_update_never_suppresses_the_range() {
    for pool in [
        D3DPOOL_DEFAULT,
        D3DPOOL_MANAGED,
        D3DPOOL_SYSTEMMEM,
        D3DPOOL_SCRATCH,
    ] {
        assert!(
            records_dirty_range(D3DLOCK_NO_DIRTY_UPDATE, pool),
            "pool={pool}"
        );
    }
}

/// With both flags set only the READONLY half suppresses, and only on `MANAGED`.
#[test]
fn read_only_and_no_dirty_update_together_suppress_only_on_managed() {
    const BOTH: u32 = D3DLOCK_READONLY | D3DLOCK_NO_DIRTY_UPDATE;
    assert!(!records_dirty_range(BOTH, D3DPOOL_MANAGED));
    for pool in [D3DPOOL_DEFAULT, D3DPOOL_SYSTEMMEM, D3DPOOL_SCRATCH] {
        assert!(records_dirty_range(BOTH, pool), "pool={pool}");
    }
}

#[test]
fn staged_rename_preserves_partial_and_padded_allocations() {
    for len in [16_384, 32_768, 1_048_576, u64::from(u32::MAX)] {
        let size = u32::try_from(len).expect("test size fits upload");
        assert!(!stage_upload_needs_preserve(len, 0, size));
        assert!(stage_upload_needs_preserve(len, 0, size - 1));
        assert!(stage_upload_needs_preserve(len, 1, size - 1));
        assert!(stage_upload_needs_preserve(len, 0, 0));
        assert!(stage_upload_needs_preserve(len, 1, size));
    }
    // A PE32 upload cannot cover an allocation whose padding reached 4 GiB.
    assert!(stage_upload_needs_preserve(1_u64 << 32, 0, u32::MAX));
}

#[test]
fn staged_rename_chain_preserves_old_draws_and_unwritten_sentinels() {
    const LEN: usize = 16_384;
    let mut expected = vec![0x19; LEN];
    let mut generations = vec![expected.clone()];
    let mut snapshots = vec![expected.clone()];
    // Full, partial, nonzero offset, and a logical fill with a padded tail.
    for (offset, size, byte) in [
        (0, LEN, 0x37),
        (0, 48, 0x51),
        (64, 64, 0x73),
        (0, LEN - 4, 0x95),
    ] {
        let previous = generations.last().expect("initial generation");
        let mut fresh = vec![0xcd; LEN];
        if stage_upload_needs_preserve(
            LEN as u64,
            u32::try_from(offset).expect("offset fits"),
            u32::try_from(size).expect("size fits"),
        ) {
            fresh.copy_from_slice(previous);
        }
        fresh[offset..offset + size].fill(byte);
        expected[offset..offset + size].fill(byte);
        assert_eq!(fresh, expected);
        generations.push(fresh);
        snapshots.push(expected.clone());
        // Prior draws retain their original generation through later writes.
        assert_eq!(generations, snapshots);
    }
}
