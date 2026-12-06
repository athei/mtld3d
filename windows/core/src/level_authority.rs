//! Which copy of a texture subresource holds the pixels the subresource is defined by.
//!
//! A `StretchRect` or a `ColorFill` into a texture-backed surface writes the
//! destination's Metal texture and never its CPU staging, so from that point
//! the subresource's pixels live on the GPU alone. Every path that writes a
//! subresource's staging asks [`LevelAuthorityMask::plan_write`] what to do
//! about that first, then calls [`LevelAuthorityMask::staging_wrote`] only
//! after the staging contains the subresource's pixels.
//!
//! A subresource is a (face, level) pair: a 2D or volume texture uses face 0
//! alone, a cube map all six. Face and level are tracked separately because a
//! write of one cube face says nothing about the other five.
//!
//! Two writes exist. One that covers the whole level defines every byte of it,
//! so the GPU's copy is dead and no read back is worth paying for: a
//! `D3DLOCK_DISCARD` map promises exactly that, and a whole-level copy performs
//! it. One that leaves pixels untouched needs the level read back first, or the
//! staging the next upload pushes holds the GPU's pixels nowhere.
//!
//! An upload the encoder declined is retried once the API thread learns of the
//! decline, after GPU writes the application issued after it. The mask numbers
//! every upload and every claim on one clock, so the retry can tell a claim
//! made after its upload, whose pixels are newer than the ones it carries, from
//! one it was scheduled under ([`LevelAuthorityMask::claimed_after`]).
//!
//! Passes draw into a level bound as an attachment without claiming it, so
//! the binding is what the clock reads: a level leaving an attachment slot,
//! and a level still bound when a retry is weighed, is stamped
//! ([`LevelAuthorityMask::gpu_drew`]). Every pass that drew into the level
//! ran before that stamp, so a stamp after an upload supersedes it as a claim
//! does.
//!
//! A CPU read of a render-target or a shared texture presumes the GPU drew
//! into it and reads it back ([`LevelAuthorityMask::gpu_presumed`]). That
//! claim reads no time off the clock and drops no retry.

/// What a CPU write of a texture subresource has to do about the GPU's copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WritePlan {
    /// Write into the staging: it already holds every byte of the subresource.
    WriteStaging,
    /// Read the subresource back from the GPU, then write into the staging.
    ///
    /// The GPU holds pixels the staging does not and the write leaves some of
    /// them untouched, so only the read back makes the staging whole.
    ReadBackFirst,
    /// Write into the staging with no read back: the write defines every byte.
    Overwrite,
}

/// A cube map's six faces. Every other texture kind occupies face 0 alone.
const FACE_COUNT: u32 = 6;

/// Which copy holds the pixels of each subresource of one texture.
///
/// One bit per level per face, set while the Metal texture holds pixels that
/// subresource's staging does not. A D3D9 mip chain tops out at 15 levels, so a
/// face's mask covers every level a texture can carry; the bound is a guard,
/// not a limit anything reaches.
#[derive(Debug, Default)]
pub struct LevelAuthorityMask {
    gpu: [u32; FACE_COUNT as usize],
    /// The claims in `gpu` that stand for a presumed GPU write, laid out as `gpu` is.
    presumed: [u32; FACE_COUNT as usize],
    /// The texture's write clock: every scheduled upload and every claim reads the next value.
    clock: u32,
    /// The clock value of each subresource's latest claim, at `level * FACE_COUNT + face`.
    ///
    /// Grown at a subresource's first claim, so a texture nothing claims
    /// carries none.
    claimed_at: Vec<u32>,
    /// The clock value of each subresource's latest draw stamp, laid out as `claimed_at`.
    ///
    /// `None` for a subresource never stamped: a zero would read as a stamp
    /// after every upload numbered in the half of the clock before it.
    drawn_at: Vec<Option<u32>>,
}

impl LevelAuthorityMask {
    /// A texture whose staging defines every subresource.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            gpu: [0; FACE_COUNT as usize],
            presumed: [0; FACE_COUNT as usize],
            clock: 0,
            claimed_at: Vec::new(),
            drawn_at: Vec::new(),
        }
    }

    /// Record that the GPU wrote `(face, level)` and its staging did not receive the write.
    pub fn gpu_wrote(&mut self, face: u32, level: usize) {
        if face >= FACE_COUNT || level >= u32::BITS as usize {
            return;
        }
        self.gpu[face as usize] |= 1u32 << level;
        self.presumed[face as usize] &= !(1u32 << level);
        let now = self.tick();
        let index = level * FACE_COUNT as usize + face as usize;
        if self.claimed_at.len() <= index {
            self.claimed_at.resize(index + 1, 0);
        }
        self.claimed_at[index] = now;
    }

    /// Stamp that passes may have drawn into `(face, level)` up to now.
    ///
    /// Called when the level leaves an attachment slot, and for a level still
    /// bound when a retry is weighed. A pass draws into a level only while it
    /// is bound, so every such pass ran before the stamp that closes or cuts
    /// its binding, and [`Self::claimed_after`] reads the stamp as it reads a
    /// claim. A binding that drew only before an upload it spans still
    /// stamps after it, and drops that upload's retry. The stamp claims
    /// nothing: the read and write plans stay as they were.
    pub fn gpu_drew(&mut self, face: u32, level: usize) {
        if face >= FACE_COUNT || level >= u32::BITS as usize {
            return;
        }
        let now = self.tick();
        let index = level * FACE_COUNT as usize + face as usize;
        if self.drawn_at.len() <= index {
            self.drawn_at.resize(index + 1, None);
        }
        self.drawn_at[index] = Some(now);
    }

    /// Presume the GPU drew into `(face, level)` at a time nothing recorded.
    ///
    /// The claim a CPU read of a render-target or a shared texture takes
    /// before it reads the subresource back. It plans the read back as any
    /// claim does, but it carries no time on the clock, so it supersedes no
    /// upload ([`Self::claimed_after`]). A claim already standing is left as
    /// it is, so a recorded GPU write keeps its time.
    pub const fn gpu_presumed(&mut self, face: u32, level: usize) {
        if self.gpu_holds(face, level) || face >= FACE_COUNT || level >= u32::BITS as usize {
            return;
        }
        self.gpu[face as usize] |= 1u32 << level;
        self.presumed[face as usize] |= 1u32 << level;
    }

    /// Whether `(face, level)` is held by a presumed GPU write alone ([`Self::gpu_presumed`]).
    #[must_use]
    pub const fn presumed(&self, face: u32, level: usize) -> bool {
        self.gpu_holds(face, level) && self.presumed[face as usize] & (1u32 << level) != 0
    }

    /// Number an upload being scheduled now, on the clock the claims read.
    ///
    /// The number travels with the upload, and a decline hands it back for
    /// [`Self::claimed_after`].
    pub const fn number_upload(&mut self) -> u32 {
        self.tick()
    }

    /// Whether a GPU write recorded after the upload numbered `upload` supersedes it.
    ///
    /// A standing claim made after the upload, or a draw stamp after it
    /// ([`Self::gpu_drew`]), is a GPU write the application issued after the
    /// write the upload carries, so the GPU's copy is the newer one: a retry
    /// of that upload would put older pixels over it. A claim or a stamp the
    /// upload was scheduled after is older than the upload, which lands over it
    /// as the application ordered them, and a presumed claim has no time. A
    /// draw stamp outlives a staging write, which does not undo the draw. The
    /// clock wraps, and the comparison holds while fewer than 2^31 readings
    /// separate the write from the upload.
    #[must_use]
    pub fn claimed_after(&self, face: u32, level: usize, upload: u32) -> bool {
        if face >= FACE_COUNT || level >= u32::BITS as usize {
            return false;
        }
        let after = |stamp: u32| stamp.wrapping_sub(upload).cast_signed() > 0;
        let index = level * FACE_COUNT as usize + face as usize;
        let claimed = self.gpu_holds(face, level)
            && !self.presumed(face, level)
            && self
                .claimed_at
                .get(index)
                .is_some_and(|&claim| after(claim));
        claimed
            || self
                .drawn_at
                .get(index)
                .copied()
                .flatten()
                .is_some_and(after)
    }

    /// Whether the Metal texture holds pixels `(face, level)`'s staging does not.
    #[must_use]
    pub const fn gpu_holds(&self, face: u32, level: usize) -> bool {
        face < FACE_COUNT
            && level < u32::BITS as usize
            && self.gpu[face as usize] & (1u32 << level) != 0
    }

    /// Plan a CPU write of `(face, level)` without releasing the GPU's claim.
    ///
    /// `whole_level` says the write covers every byte of the subresource. The
    /// caller commits with [`Self::staging_wrote`] after a successful readback
    /// or overwrite. A failed attempt leaves the GPU's pixels available for retry.
    #[must_use]
    pub const fn plan_write(&self, face: u32, level: usize, whole_level: bool) -> WritePlan {
        if !self.gpu_holds(face, level) {
            return WritePlan::WriteStaging;
        }
        if whole_level {
            WritePlan::Overwrite
        } else {
            WritePlan::ReadBackFirst
        }
    }

    /// Record that staging holds the complete contents of `(face, level)`.
    pub const fn staging_wrote(&mut self, face: u32, level: usize) {
        if face < FACE_COUNT && level < u32::BITS as usize {
            self.gpu[face as usize] &= !(1u32 << level);
            self.presumed[face as usize] &= !(1u32 << level);
        }
    }

    /// Advance the write clock and return its new value.
    const fn tick(&mut self) -> u32 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }
}

#[cfg(test)]
mod tests;
