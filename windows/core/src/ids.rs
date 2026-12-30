//! Strongly-typed identifiers for the encoder's cache keys.
//!
//! Each type keeps its number private and is constructed only through a
//! domain-specific factory that takes authentic source material: there is no
//! constructor from a raw number. The encoder wire codec reconstructs existing minted
//! identities field by field without exposing their representation to callers.

use std::{
    fmt,
    hash::Hasher,
    sync::atomic::{AtomicU64, Ordering},
};

use mtld3d_shared::{VertexAttrDesc, shader_create::ShaderStage};
use xxhash_rust::xxh3::{Xxh3, xxh3_64, xxh3_128};

use crate::shader_emit::ShaderLanguage;
pub use crate::{depth_stencil_state::DepthStencilKey, sampler_state::SamplerKey};

/// Content-hash identity for a parsed DXSO program.
///
/// Stable across destroy/recreate of shader COM objects carrying
/// identical bytecode.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(transparent)]
pub struct ProgramId(u64);

/// Process-unique id for an `IDirect3DTexture9`.
///
/// Keys the encoder's `texture_cache` and survives across draws.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(transparent)]
pub struct TextureId(u64);

/// Process-unique id for an `IDirect3DVertexBuffer9` / `IDirect3DIndexBuffer9`.
///
/// Keys the encoder's `buffer_cache` so a VB/IB's lazily-wrapped `MTLBuffer`
/// survives across draws. Minted once at Create and never reused.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BufferId(u64);

/// Content-hash identity of a resolved vertex attribute list.
///
/// Stands in for the list in the render-pipeline key with no compare behind
/// it, so it is an xxh3 content hash.
#[derive(PartialEq, Eq, Hash, Debug)]
pub struct VertexAttrsHash(u64);

/// Content identity of a shader body: the code a shader key emits.
///
/// Every library's entry point is named for its stage alone, so two shader
/// records with one body emit the same code. The id is the 128-bit xxh3 of
/// the code and the language it is written in, so an MSL body and an AIR
/// body never share one. The body table takes equal ids of equal length as
/// one body without comparing the code.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BodyId {
    hash: u128,
    language: ShaderLanguage,
}

impl ProgramId {
    /// Recover the content identity returned by native shader creation.
    #[must_use]
    pub const fn from_shader_reply(raw: u64) -> Self {
        Self(raw)
    }

    /// Mint from a DXSO token stream.
    ///
    /// The token bytes are hashed into a stable u64 that survives
    /// shader-object churn.
    ///
    /// `xxh3_64` (not `DefaultHasher`) so the value is stable across
    /// `rustc` versions — the same `ProgramId` is the on-disk shader-cache
    /// key (`shader_key.rs`), so a hasher whose output is allowed to
    /// shift between toolchains would silently invalidate the cache.
    #[must_use]
    pub fn from_tokens(tokens: &[u32]) -> Self {
        let mut h = Xxh3::new();
        for &t in tokens {
            h.write_u32(t);
        }
        Self(h.finish())
    }

    /// Raw u64 for use as the on-disk shader-cache key.
    ///
    /// The disk record stores this directly so the warm-cache lookup at
    /// next launch reproduces the same `ProgramId`.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl TextureId {
    /// Recover a logical texture identity, without acquiring resource ownership.
    #[must_use]
    pub const fn from_raw(value: u64) -> Self {
        Self(value)
    }

    /// Mint the next process-wide unique texture id.
    pub fn new_unique() -> Self {
        Self(NEXT_TEXTURE_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// Inner u64.
    ///
    /// Used as a dedup key for `log_once_trace_by!` at the
    /// `texture_unlock_rect` deferred-upload trace site.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl BufferId {
    /// Recover a logical buffer key from the paired encoder record.
    ///
    /// This value is an identity, not a memory address or ownership token.
    #[must_use]
    pub const fn from_raw(value: u64) -> Self {
        Self(value)
    }

    /// Mint the next process-wide unique buffer id.
    pub fn new_unique() -> Self {
        Self(NEXT_BUFFER_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// Inner u64.
    ///
    /// Used as a dedup key for `log_once_trace_by!` at the VB/IB
    /// wrap-fail early-return sites in `emit_draw` so one trace line
    /// fires per distinct failing buffer.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl VertexAttrsHash {
    /// Hash the attributes a vertex descriptor is built from.
    ///
    /// Runs on every pipeline key build, so a list of up to sixteen
    /// attributes is hashed in one shot from a stack copy: the streaming
    /// hasher's setup costs more than the hash itself. A longer list streams
    /// the same bytes, which gives the same digest.
    #[must_use]
    pub fn from_attrs(attrs: &[VertexAttrDesc]) -> Self {
        const INLINE_ATTRS: usize = 16;
        let mut inline = [0u8; ATTR_BYTES * INLINE_ATTRS];
        if attrs.len() <= INLINE_ATTRS {
            for (chunk, attr) in inline.as_chunks_mut::<ATTR_BYTES>().0.iter_mut().zip(attrs) {
                *chunk = attr_bytes(attr);
            }
            return Self(xxh3_64(&inline[..attrs.len() * ATTR_BYTES]));
        }
        let mut hash = Xxh3::new();
        for attr in attrs {
            hash.update(&attr_bytes(attr));
        }
        Self(hash.digest())
    }
}

impl BodyId {
    /// Hash MSL text as given.
    #[must_use]
    pub fn of_msl(msl: &str) -> Self {
        Self {
            hash: xxh3_128(msl.as_bytes()),
            language: ShaderLanguage::Msl,
        }
    }

    /// The body of a metallib with the hash `Metallib::hash` answers.
    #[must_use]
    pub const fn of_air(hash: u128) -> Self {
        Self {
            hash,
            language: ShaderLanguage::Air,
        }
    }

    /// The Metal label of the library and function built from this body.
    ///
    /// `mtld3d-vs-` or `mtld3d-ps-`, `air-` for an AIR body, and the hash in
    /// 32 hex digits: one library serves every key of its body, so the body
    /// is what names it.
    #[must_use]
    pub fn label(self, stage: &ShaderStage) -> String {
        let stage = match stage {
            ShaderStage::Vertex => "vs",
            ShaderStage::Pixel => "ps",
        };
        let language = match self.language {
            ShaderLanguage::Msl => "",
            ShaderLanguage::Air => "air-",
        };
        format!("mtld3d-{stage}-{language}{:032x}", self.hash)
    }
}

impl fmt::LowerHex for ProgramId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerHex::fmt(&self.0, f)
    }
}

impl fmt::LowerHex for TextureId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerHex::fmt(&self.0, f)
    }
}

impl fmt::LowerHex for BufferId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerHex::fmt(&self.0, f)
    }
}

impl fmt::LowerHex for VertexAttrsHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerHex::fmt(&self.0, f)
    }
}

impl fmt::LowerHex for BodyId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerHex::fmt(&self.hash, f)
    }
}

/// Bytes one attribute contributes to a [`VertexAttrsHash`].
const ATTR_BYTES: usize = 16;

/// The four fields of `attr`, little-endian, in declaration order.
fn attr_bytes(attr: &VertexAttrDesc) -> [u8; ATTR_BYTES] {
    let mut bytes = [0u8; ATTR_BYTES];
    bytes[0..4].copy_from_slice(&attr.attr_index.to_le_bytes());
    bytes[4..8].copy_from_slice(&attr.buffer_index.to_le_bytes());
    bytes[8..12].copy_from_slice(&attr.offset.to_le_bytes());
    bytes[12..16].copy_from_slice(&(attr.format as u32).to_le_bytes());
    bytes
}

static NEXT_TEXTURE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_BUFFER_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
mod tests;
