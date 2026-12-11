//! Unit tests for the per-seq record of the index bytes queued draws read.
//!
//! Pins how spans are kept (same seq conjoins, a new seq appends, a full record merges its two
//! oldest spans under the higher seq, a lower seq folds into the newest span), that
//! `retire_through` drops only spans at or below the retired seq, that `overlaps` consults
//! every span, that `newest_seq` is never below a noted seq, and that `snapshot_from` copies
//! spans and seqs that later notes do not widen. A deterministic run of notes and retires
//! against a plain list of every noted range pins the invariant: the record never
//! under-covers.

use super::*;

const LEN: u32 = 4096;

/// The live spans as `(seq, [min, max))`, oldest first.
fn live(reads: &PendingReads) -> Vec<(u64, (u32, u32))> {
    reads.spans[..reads.len]
        .iter()
        .map(|span| {
            (
                span.seq,
                span.range.span().expect("a live span is never empty"),
            )
        })
        .collect()
}

#[test]
fn empty_records_nothing() {
    let reads = PendingReads::empty();
    assert_eq!(reads.len, 0);
    assert!(!reads.overlaps(0, LEN));
}

/// `newest_seq` covers every noted seq through a fold and a merge, and is `None` when empty.
#[test]
fn newest_seq_covers_every_noted_seq() {
    let mut reads = PendingReads::empty();
    assert_eq!(reads.newest_seq(), None);
    for seq in 1..=6 {
        reads.note(seq, 0, 6, LEN);
    }
    reads.note(3, 12, 6, LEN);
    assert_eq!(reads.len, CAPACITY, "the record merged its oldest spans");
    assert_eq!(reads.newest_seq(), Some(6));
    reads.retire_through(5);
    assert_eq!(reads.newest_seq(), Some(6));
    reads.retire_through(6);
    assert_eq!(reads.newest_seq(), None);
}

/// `snapshot_from` copies spans and seqs, and later notes to the source leave the copy alone.
///
/// A note of the same seq after the snapshot widens only the source, the
/// copy retires by its own seqs, and a snapshot of an empty record is empty.
#[test]
fn snapshot_from_copies_spans_and_seqs_but_not_later_notes() {
    let mut reads = PendingReads::empty();
    reads.note(1, 0, 6, LEN);
    reads.note(2, 48, 6, LEN);
    let mut before = PendingReads::empty();
    before.snapshot_from(&reads);
    reads.note(2, 12, 6, LEN);
    assert!(!before.overlaps(12, 18));
    before.retire_through(1);
    assert!(!before.overlaps(0, 6));
    assert!(before.overlaps(48, 54));
    reads.clear();
    before.snapshot_from(&reads);
    assert!(before.is_empty());
}

/// Draws of one seq share a span, widened to cover each of them.
#[test]
fn same_seq_conjoins() {
    let mut reads = PendingReads::empty();
    reads.note(5, 0, 256, LEN);
    reads.note(5, 1024, 256, LEN);
    assert_eq!(live(&reads), [(5, (0, 1280))]);
}

/// A draw of a later seq starts a span of its own.
#[test]
fn new_seq_appends() {
    let mut reads = PendingReads::empty();
    reads.note(5, 0, 256, LEN);
    reads.note(6, 1024, 256, LEN);
    assert_eq!(live(&reads), [(5, (0, 256)), (6, (1024, 1280))]);
}

/// A zero size reaches the end of the buffer, and a window past the end records nothing.
#[test]
fn note_takes_the_window_as_conjoin_does() {
    let mut reads = PendingReads::empty();
    reads.note(5, 3072, 0, LEN);
    reads.note(6, LEN + 16, 256, LEN);
    reads.note(7, 0, 0, 0);
    assert_eq!(live(&reads), [(5, (3072, LEN))]);
}

/// With every slot taken, the two oldest spans merge under the higher seq and the hull.
#[test]
fn overflow_merges_the_two_oldest_with_the_higher_seq() {
    let mut reads = PendingReads::empty();
    reads.note(1, 0, 256, LEN);
    reads.note(2, 1024, 256, LEN);
    reads.note(3, 2048, 256, LEN);
    reads.note(4, 3072, 256, LEN);
    reads.note(5, 512, 128, LEN);
    assert_eq!(
        live(&reads),
        [
            (2, (0, 1280)),
            (3, (2048, 2304)),
            (4, (3072, 3328)),
            (5, (512, 640)),
        ]
    );
}

/// A seq below the newest span's folds into that span instead of retiring early.
#[test]
fn lower_seq_folds_into_the_newest_span() {
    let mut reads = PendingReads::empty();
    reads.note(5, 0, 256, LEN);
    reads.note(8, 1024, 256, LEN);
    reads.note(6, 2048, 256, LEN);
    assert_eq!(live(&reads), [(5, (0, 256)), (8, (1024, 2304))]);
}

/// `retire_through` drops the spans at or below the seq and keeps every later one.
#[test]
fn retire_through_drops_only_spans_at_or_below_the_seq() {
    let mut reads = PendingReads::empty();
    reads.note(3, 0, 256, LEN);
    reads.note(4, 1024, 256, LEN);
    reads.note(6, 2048, 256, LEN);

    reads.retire_through(2);
    assert_eq!(live(&reads).len(), 3);

    reads.retire_through(4);
    assert_eq!(live(&reads), [(6, (2048, 2304))]);

    reads.retire_through(6);
    assert_eq!(reads.len, 0);
}

/// `overlaps` reports a window that touches any span, not only the newest.
#[test]
fn overlaps_consults_every_span() {
    let mut reads = PendingReads::empty();
    reads.note(1, 0, 256, LEN);
    reads.note(2, 1024, 256, LEN);
    reads.note(3, 2048, 256, LEN);
    assert!(reads.overlaps(128, 129));
    assert!(reads.overlaps(1100, 1200));
    assert!(reads.overlaps(2303, LEN));
    assert!(!reads.overlaps(256, 1024));
    assert!(!reads.overlaps(1280, 2048));
    assert!(!reads.overlaps(2304, LEN));
}

#[test]
fn clear_empties() {
    let mut reads = PendingReads::empty();
    reads.note(1, 0, 256, LEN);
    reads.note(2, 1024, 256, LEN);
    reads.clear();
    assert_eq!(reads.len, 0);
    assert!(!reads.overlaps(0, LEN));
}

/// Once its frame retires, a range stops blocking a lock while later frames are queued.
///
/// A buffer drawn every frame always has a later draw queued, which a single
/// span could never forget.
#[test]
fn a_retired_frame_no_longer_overlaps() {
    let mut reads = PendingReads::empty();
    reads.note(1, 0, 1024, LEN);
    reads.note(2, 2048, 1024, LEN);
    assert!(reads.overlaps(256, 512));

    reads.retire_through(1);
    assert!(!reads.overlaps(256, 512));
    assert!(reads.overlaps(2048, 2049));
}

/// A tiny linear congruential generator, so the run is the same on every machine.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, bound: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let high = u32::try_from(self.0 >> 32).expect("the high half fits");
        high % bound
    }
}

/// Every range a plain list still holds overlaps a window, the record does too.
///
/// The list keeps every noted `(seq, range)` until a retire at or above its
/// seq. The run mixes same-seq draws, new seqs, out-of-order seqs, retires
/// and enough seqs to overflow the record many times.
#[test]
fn never_under_covers() {
    const SMALL_LEN: u32 = 64;
    let mut rng = Lcg(0x5eed);
    let mut reads = PendingReads::empty();
    let mut model: Vec<(u64, DirtyRange)> = Vec::new();
    let mut seq = 1_u64;
    let mut coherent = 0_u64;
    for step in 0..20_000 {
        match rng.below(10) {
            0..=5 => {
                let offset = rng.below(SMALL_LEN + 4);
                let size = rng.below(24);
                let draw_seq = if rng.below(8) == 0 {
                    seq.saturating_sub(u64::from(rng.below(4)))
                } else {
                    seq
                };
                reads.note(draw_seq, offset, size, SMALL_LEN);
                let mut range = DirtyRange::empty();
                range.conjoin(offset, size, SMALL_LEN);
                model.push((draw_seq, range));
            }
            6..=7 => seq += 1,
            _ => {
                coherent = (coherent + u64::from(rng.below(3))).min(seq);
                reads.retire_through(coherent);
                model.retain(|&(noted, _)| noted > coherent);
            }
        }
        for start in 0..SMALL_LEN {
            let end = start + 1 + rng.below(SMALL_LEN - start);
            let model_overlaps = model.iter().any(|(_, range)| range.overlaps(start, end));
            assert!(
                !model_overlaps || reads.overlaps(start, end),
                "step {step}: [{start}, {end}) is read by a queued draw but not covered"
            );
        }
        assert!(reads.len <= CAPACITY);
        assert!(
            reads.spans[..reads.len]
                .windows(2)
                .all(|pair| pair[0].seq < pair[1].seq),
            "step {step}: seqs not strictly increasing"
        );
    }
}
