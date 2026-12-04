//! A device's arena of upload snapshots: copies of the box a partial texture upload carries.
//!
//! A partial upload normally reads the level's staging pages in place, from
//! when it is scheduled until the GPU has copied them and the encoder has seen
//! that copy, replays included. A level the game rewrites in part while such an
//! upload is queued would have to move its staging to fresh pages, carrying the
//! whole level, on every lock. Once a level has needed that once, its partial
//! uploads copy their box here instead when they are scheduled, so they no
//! longer read the staging and the next lock writes it in place.
//!
//! The arena is a short list of chunks. Snapshots are appended to the active
//! chunk at the next aligned offset; a chunk that cannot fit a request goes to
//! the back of the queue of full chunks, and the chunk at the front of that
//! queue starts over from offset zero once nothing reads it any more, which
//! [`PageBox::has_readers`] answers: it stays raised until every upload that
//! read a snapshot in it has been copied by the GPU and acknowledged by the
//! encoder, including an upload the encoder replays after an aborted submit.
//! A sequence-stamped ring cannot use the submit sequence for that: an
//! aborted submission's sequence retires while its uploads still wait to be
//! replayed from the same bytes. A front chunk still read means a new chunk,
//! up to [`MAX_CHUNKS`]. Past that the arena refuses the write and names the
//! submission the oldest chunk waits for ([`UploadSnapshots::wait_target`]):
//! the caller can wait for it to retire and write again, or upload from the
//! staging as it would without a snapshot, and the lock rule covers the next
//! write.
//!
//! Its unix-side twin, the encoder's upload ring for inline draw data, keeps
//! its chunks in native memory. These bytes are PE pages instead, because the
//! texture-upload record, its page lease and its replay already carry PE pages
//! across the boundary: a snapshot is the same kind of source as the staging
//! it was copied from, at an offset into a shared chunk.

use std::{collections::VecDeque, sync::Arc};

use crate::page_box::{PageBox, PageBoxRead, PageSource};

/// Bytes of one arena chunk.
///
/// About eight times the largest snapshot a sprite-atlas workload takes
/// (129x112 texels at four bytes, 57 KiB of rows), so a chunk holds a run of
/// small boxes, and below snmalloc's 1 MiB local-cache cutoff
/// ([`crate::page_box::bypasses_local_cache`]), so allocating a chunk stays a
/// buddy operation rather than a commit.
pub const CHUNK_BYTES: usize = 256 * 1024;

/// The largest snapshot the arena takes: a whole chunk.
///
/// A snapshot of a box never costs more than the whole-level copy a rename
/// of its level would, so any box that fits a chunk is worth taking. One that
/// does not fit the active chunk's tail moves the arena to the next chunk,
/// leaving the tail unused; large snapshots are rare, since only a level a
/// partial lock had to rename takes any, and [`MAX_CHUNKS`] bounds the arena
/// whatever they waste.
pub const SNAPSHOT_MAX_BYTES: usize = CHUNK_BYTES;

/// The most chunks the arena holds, 16 MiB of the 32-bit address space.
///
/// The arena has to hold every snapshot still read, and a chunk's reads drop
/// once the encoder has seen the GPU retire the frame that filled it. With the
/// default frame latency of 3, a presenting window holds about 5 frames of
/// snapshots at once: the 3 unfinished presented frames, the frame being
/// recorded, and one more because the encoder releases the reads at its next
/// frame. A game (`SetMaximumFrameLatency`) or `present.maxFrameLatency` can
/// raise the latency up to 30. The pipeline then bounds a displayed window:
/// the frame being recorded, `PRESENT_PIPELINE_DEPTH` (5) frames ahead of the
/// presenter and `DRAWABLE_POOL_DEPTH` (3) drawables the display has not
/// returned, about 9 frames. A frame that relocks a sprite atlas 268 times,
/// from 10x20 to 129x112 texels at two bytes, writes about 1.4 MiB of rows,
/// so 9 frames take about 12.6 MiB. A scene the GPU cannot keep up with under
/// a raised latency runs further ahead than that, and so does work a device
/// submits without presenting (an EVENT query's flush), which no frame bound
/// holds; there the wait for the oldest chunk
/// ([`UploadSnapshots::wait_target`]) bounds the arena whatever its size.
/// Chunks are allocated as a workload first needs them and kept for the
/// device's life.
pub const MAX_CHUNKS: usize = 64;

/// Offset alignment of every snapshot: the largest D3D9 texel or compressed block.
pub const SNAPSHOT_ALIGN: usize = 16;

/// Where a snapshot landed: a read of its chunk and the byte offset into it.
pub struct UploadSnapshot {
    /// A published read of the chunk, raised before the snapshot leaves the arena.
    pub read: PageBoxRead,
    /// Byte offset of the snapshot's first row in the chunk.
    pub offset: u32,
}

/// The active chunk with its bump cursor, and the full chunks oldest first.
///
/// Every chunk carries the submit sequence of the frame its newest snapshot
/// was recorded in, which is the submission whose retirement lets the chunk
/// start over.
pub struct UploadSnapshots {
    /// Where a new chunk's pages come from.
    source: PageSource,
    active: Option<Chunk>,
    /// First byte of the active chunk no snapshot handed out since its start covers.
    cursor: usize,
    full: VecDeque<Chunk>,
    /// The newest submit sequence a wait for the oldest chunk has already covered.
    ///
    /// A wait that freed nothing (a replay after an aborted submit keeps the
    /// chunk read past its sequence) is not repeated for that chunk.
    waited_through: u64,
}

/// One arena chunk and the submit sequence of its newest snapshot.
struct Chunk {
    pages: Arc<PageBox>,
    last_seq: u64,
}

impl Default for UploadSnapshots {
    fn default() -> Self {
        Self::new(PageSource::Global)
    }
}

impl UploadSnapshots {
    /// An empty arena whose chunks come from `source`.
    #[must_use]
    pub const fn new(source: PageSource) -> Self {
        Self {
            source,
            active: None,
            cursor: 0,
            full: VecDeque::new(),
            waited_through: 0,
        }
    }

    /// Copy a snapshot of `len` bytes, for the frame submitting as `seq`, into the arena.
    ///
    /// `fill` writes the snapshot into the slice it is given and answers
    /// whether it did; a `false` leaves the slice unclaimed. `None` when the
    /// request is empty or over [`SNAPSHOT_MAX_BYTES`], when every chunk is
    /// still read and the arena holds [`MAX_CHUNKS`], when a new chunk could
    /// not be allocated, or when `fill` declined. Nothing here waits: the
    /// caller asks [`Self::wait_target`] whether a wait could free room, and
    /// otherwise uploads from the staging.
    pub fn write(
        &mut self,
        len: usize,
        seq: u64,
        fill: impl FnOnce(&mut [u8]) -> bool,
    ) -> Option<UploadSnapshot> {
        if len == 0 || len > SNAPSHOT_MAX_BYTES {
            return None;
        }
        let start = self.room_for(len)?;
        let offset = u32::try_from(start).ok()?;
        let chunk = self.active.as_mut()?;
        let base = chunk.pages.as_ptr().cast_mut().wrapping_add(start);
        // SAFETY: `room_for` placed `[start, start + len)` inside the chunk at
        // or past the cursor, so no snapshot handed out since the chunk started
        // covers it, and a chunk starts over only once no upload reads it. The
        // chunk was allocated zeroed, so every byte is initialized, and no
        // other reference to these bytes exists while the slice lives.
        let destination = unsafe { core::slice::from_raw_parts_mut(base, len) };
        if !fill(destination) {
            return None;
        }
        let read = PageBoxRead::new(Arc::clone(&chunk.pages));
        chunk.last_seq = seq;
        self.cursor = start + len;
        Some(UploadSnapshot { read, offset })
    }

    /// The submit sequence a wait has to see retired before the arena has room again.
    ///
    /// `Some` only when the arena holds [`MAX_CHUNKS`] and its oldest chunk is
    /// still read, the one state in which [`Self::write`] can neither reuse
    /// a chunk nor allocate one, and only when no earlier wait covered that
    /// chunk's sequence ([`Self::note_wait`]); the answer is the sequence of
    /// the frame that recorded the chunk's newest snapshot. A chunk starts
    /// over only once [`PageBox::has_readers`] drops, which an upload the
    /// encoder replays after an aborted submit can hold past that sequence,
    /// so a write after the wait may still find no room, and waiting again
    /// for the same sequence would free nothing more.
    #[must_use]
    pub fn wait_target(&self) -> Option<u64> {
        if self.chunk_count() < MAX_CHUNKS {
            return None;
        }
        let oldest = self.full.front()?;
        (oldest.pages.has_readers() && oldest.last_seq > self.waited_through)
            .then_some(oldest.last_seq)
    }

    /// Record that a wait for the uploads through `seq` ran, whatever it freed.
    pub fn note_wait(&mut self, seq: u64) {
        self.waited_through = self.waited_through.max(seq);
    }

    /// Padded bytes of every chunk the arena holds.
    #[must_use]
    pub fn held_bytes(&self) -> u64 {
        self.active
            .iter()
            .chain(self.full.iter())
            .map(|chunk| chunk.pages.len() as u64)
            .sum()
    }

    /// Chunks the arena holds, active and full.
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.full.len() + usize::from(self.active.is_some())
    }

    /// The offset in the active chunk a request of `len` bytes goes to, moving chunks if needed.
    fn room_for(&mut self, len: usize) -> Option<usize> {
        let start = self.cursor.next_multiple_of(SNAPSHOT_ALIGN);
        if self.active.is_some() && start + len <= CHUNK_BYTES {
            return Some(start);
        }
        if let Some(chunk) = self.active.take() {
            self.full.push_back(chunk);
        }
        if self
            .full
            .front()
            .is_some_and(|chunk| !chunk.pages.has_readers())
        {
            self.active = self.full.pop_front();
        } else if self.chunk_count() < MAX_CHUNKS {
            self.active = Some(Chunk {
                pages: Arc::new(PageBox::try_new_zeroed_in(self.source, CHUNK_BYTES)?),
                last_seq: 0,
            });
        } else {
            return None;
        }
        self.cursor = 0;
        Some(0)
    }
}

#[cfg(test)]
mod tests;
