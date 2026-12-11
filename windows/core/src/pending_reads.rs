//! The index bytes a `Direct` index buffer's queued draws may still read, per submit seq.
//!
//! A buffer drawn every frame always has a draw on the GPU, so a single
//! span covering every draw since the last rename never shrinks, and a
//! plain partial `Lock` over bytes whose draws retired frames ago would
//! still rename. One span per submit seq lets the lock drop the spans of
//! retired frames first (`retire_through`), then test the window against
//! what is left.
//!
//! The record may over-cover but never under-cover: a byte range noted at
//! seq `s` stays covered until `retire_through` is called with a seq at or
//! above `s`. A missed byte would let a partial `Lock` write in place under
//! a draw that reads it. Pure arithmetic with no heap allocation, so the
//! draw path can call `note` on every indexed draw.

use crate::dirty_range::DirtyRange;

/// Spans kept before the two oldest merge.
///
/// The GPU holds a few frames at most and the frame being recorded adds
/// one, so four spans keep each in-flight frame's reads apart.
const CAPACITY: usize = 4;

/// The filler of an unused slot, never read past `len`.
const NO_SPAN: PendingSpan = PendingSpan {
    seq: 0,
    range: DirtyRange::empty(),
};

/// Per-seq spans of the index bytes queued draws may still read.
pub struct PendingReads {
    /// Oldest first, with strictly increasing seqs; only `[..len]` is live.
    spans: [PendingSpan; CAPACITY],
    len: usize,
}

impl PendingReads {
    /// No queued reads.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            spans: [NO_SPAN; CAPACITY],
            len: 0,
        }
    }

    /// Record that a draw at submit seq `seq` reads `[offset, offset + size)`.
    ///
    /// `size == 0` means to the end of the buffer and the range is clamped
    /// to `logical_len`, as [`DirtyRange::conjoin`] takes it. A seq below
    /// the newest span's folds into that span, which retires no earlier.
    /// When every span is taken, the two oldest merge first into one that
    /// carries the higher of their seqs and the hull of their ranges.
    pub fn note(&mut self, seq: u64, offset: u32, size: u32, logical_len: u32) {
        let mut range = DirtyRange::empty();
        range.conjoin(offset, size, logical_len);
        if range.is_empty() {
            return;
        }
        if let Some(newest) = self.spans[..self.len].last_mut()
            && seq <= newest.seq
        {
            newest.range.conjoin_range(range);
            return;
        }
        if self.len == CAPACITY {
            self.merge_two_oldest();
        }
        self.spans[self.len] = PendingSpan { seq, range };
        self.len += 1;
    }

    /// Drop every span whose seq is at or below `coherent_seq`, the last seq the GPU retired.
    pub fn retire_through(&mut self, coherent_seq: u64) {
        let retired = self.spans[..self.len].partition_point(|span| span.seq <= coherent_seq);
        self.spans.copy_within(retired..self.len, 0);
        self.len -= retired;
    }

    /// Whether any remaining span overlaps the half-open `[start, end)`.
    #[must_use]
    pub fn overlaps(&self, start: u32, end: u32) -> bool {
        self.spans[..self.len]
            .iter()
            .any(|span| span.range.overlaps(start, end))
    }

    /// Forget every span, once no queued draw reads the backing.
    pub const fn clear(&mut self) {
        self.len = 0;
    }

    /// Whether no submit has reads recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The seq after whose retirement no recorded draw reads the backing, `None` when empty.
    ///
    /// Every span carries a seq at or above each draw it counts, a merge or a
    /// fold keeping the higher one, so waiting for this seq never stops short
    /// of a recorded read.
    #[must_use]
    pub fn newest_seq(&self) -> Option<u64> {
        self.spans[..self.len].last().map(|span| span.seq)
    }

    /// Remember the current live spans at a lock boundary.
    ///
    /// Later draws, even in the same submit, must not widen the copied spans.
    pub fn snapshot_from(&mut self, reads: &Self) {
        self.len = reads.len;
        self.spans[..self.len].copy_from_slice(&reads.spans[..self.len]);
    }

    /// Fold the oldest span into the second oldest, freeing the last slot.
    fn merge_two_oldest(&mut self) {
        let oldest = self.spans[0];
        let next = &mut self.spans[1];
        next.seq = next.seq.max(oldest.seq);
        next.range.conjoin_range(oldest.range);
        self.spans.copy_within(1..self.len, 0);
        self.len -= 1;
    }
}

/// The index bytes the draws of one submit seq read.
#[derive(Clone, Copy)]
struct PendingSpan {
    /// The seq after whose retirement no draw counted in `range` reads the backing.
    seq: u64,
    range: DirtyRange,
}

#[cfg(test)]
mod tests;
