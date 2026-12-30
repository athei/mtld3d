//! Shader identities shared by the live draw path and the on-disk shader cache.
//!
//! The record kind and the content keys a compiled shader is known by. The draw
//! path and the perf records use them in every build; the cache that stores
//! records under them sits behind `mtld3d-core`'s `disk-cache` feature.

use mtld3d_shared::shader_create::ShaderStage;

use crate::shader_compile_stats::CompileBucket;

pub mod fields;
pub mod input;

/// On-disk record kind.
///
/// Discriminants are bytes of the cache file: a new kind takes a new number,
/// and none is renumbered or used again.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CachedKind {
    FfVs = 0,
    FfPs = 1,
    Sm1Vs = 2,
    Sm1Ps = 3,
    Sm2Vs = 4,
    Sm2Ps = 5,
    Sm3Vs = 6,
    Sm3Ps = 7,
}

impl CachedKind {
    /// Round-trip helper for the parser.
    ///
    /// `None` if the byte is outside the discriminant range, and the parser
    /// drops the record.
    #[must_use]
    pub const fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Self::FfVs),
            1 => Some(Self::FfPs),
            2 => Some(Self::Sm1Vs),
            3 => Some(Self::Sm1Ps),
            4 => Some(Self::Sm2Vs),
            5 => Some(Self::Sm2Ps),
            6 => Some(Self::Sm3Vs),
            7 => Some(Self::Sm3Ps),
            _ => None,
        }
    }

    /// Map to the live-compile bucket.
    ///
    /// Pre-warm uses the same `(FF, SM1, SM2, SM3)` breakdown as the
    /// existing burst log.
    #[must_use]
    pub const fn compile_bucket(self) -> CompileBucket {
        match self {
            Self::FfVs | Self::FfPs => CompileBucket::Ff,
            Self::Sm1Vs | Self::Sm1Ps => CompileBucket::Sm1,
            Self::Sm2Vs | Self::Sm2Ps => CompileBucket::Sm2,
            Self::Sm3Vs | Self::Sm3Ps => CompileBucket::Sm3,
        }
    }

    /// The stage the summary line counts this record's library under.
    #[must_use]
    pub const fn shader_stage(self) -> ShaderStage {
        if self.is_vertex() {
            ShaderStage::Vertex
        } else {
            ShaderStage::Pixel
        }
    }

    #[must_use]
    pub const fn is_vertex(self) -> bool {
        matches!(self, Self::FfVs | Self::Sm1Vs | Self::Sm2Vs | Self::Sm3Vs)
    }

    #[must_use]
    pub const fn is_pixel(self) -> bool {
        matches!(self, Self::FfPs | Self::Sm1Ps | Self::Sm2Ps | Self::Sm3Ps)
    }

    #[must_use]
    pub const fn is_programmable(self) -> bool {
        !matches!(self, Self::FfVs | Self::FfPs)
    }

    /// The fixed-function kind of a stage.
    #[must_use]
    pub const fn fixed(is_pixel: bool) -> Self {
        if is_pixel { Self::FfPs } else { Self::FfVs }
    }

    /// Programmable: derive the kind from `(sm_major, is_pixel_shader)`.
    ///
    /// `None` for SM majors d3d9 should never see (DX10+).
    #[must_use]
    pub const fn from_programmable(sm_major: u8, is_pixel: bool) -> Option<Self> {
        match (sm_major, is_pixel) {
            (1, false) => Some(Self::Sm1Vs),
            (1, true) => Some(Self::Sm1Ps),
            (2, false) => Some(Self::Sm2Vs),
            (2, true) => Some(Self::Sm2Ps),
            (3, false) => Some(Self::Sm3Vs),
            (3, true) => Some(Self::Sm3Ps),
            _ => None,
        }
    }

    /// The Metal entry-point name of a library of this kind: `mtld3d_vs` or `mtld3d_ps`.
    ///
    /// One name per stage, so two keys whose shaders emit the same text emit
    /// the same code and build one library. The emitter writes it into the
    /// function definition and the unix side looks it up with
    /// `newFunctionWithName:`; the library and function labels name the body
    /// instead (`BodyId::label`).
    #[must_use]
    pub const fn entry_name(self) -> &'static str {
        match self {
            Self::FfVs | Self::Sm1Vs | Self::Sm2Vs | Self::Sm3Vs => crate::dxso::VS_ENTRY,
            Self::FfPs | Self::Sm1Ps | Self::Sm2Ps | Self::Sm3Ps => crate::dxso::PS_ENTRY,
        }
    }
}

/// Hash any `Hash`-implementing key to a u64 through its in-memory identity.
///
/// Not the key of a cache record, which is [`input::ShaderInput::disk_key`]:
/// this one moves with every field a key type gains. The tests of the keys
/// tell two of them apart by it.
#[cfg(test)]
pub fn ff_key_hash<T: std::hash::Hash>(key: &T) -> u64 {
    use std::hash::Hasher;

    let mut h = xxhash_rust::xxh3::Xxh3::new();
    key.hash(&mut h);
    h.finish()
}

#[cfg(test)]
mod tests;
