//! What one shader is emitted from, and the record encoding and key of it.

use xxhash_rust::xxh3::xxh3_64;

use super::{
    CachedKind,
    fields::{
        read_fixed_pixel, read_fixed_vertex, read_sampler_kinds, read_variant, write_fixed_pixel,
        write_fixed_vertex, write_sampler_kinds, write_variant,
    },
};
use crate::{
    dxso::{FfPsKey, FfVsKey, VariantKey, VsSamplerKinds},
    ids::ProgramId,
    tagged::{FieldReader, FieldWriter},
    vs_draw::MAX_CLIP_PLANES,
};

/// Tags of a shader record, [`ShaderInput`] with its program ([`crate::tagged`] has the rules).
///
/// A record has the tags of its own stage only. The kind beside it in the
/// file says which stage that is.
mod tags {
    /// The token stream in a record, and the [`super::ProgramId`] of it in a key.
    pub const PROGRAM: u8 = 1;
    pub const PROVIDED_INPUT_MASK: u8 = 2;
    pub const CLIP_PLANE_COUNT: u8 = 3;
    pub const SAMPLER_KINDS: u8 = 4;
    pub const VARIANT: u8 = 5;
    pub const FIXED_VERTEX: u8 = 6;
    pub const FIXED_PIXEL: u8 = 7;
}

/// Everything a shader is emitted from, with its program as a `P`.
///
/// `P` is a parsed program where a shader is emitted, the token stream in a
/// cache record and the program's id where only the key is needed.
#[derive(Debug, PartialEq, Eq)]
pub enum ShaderInput<P> {
    Vertex {
        program: P,
        /// See `ProgrammableVsSource::provided_input_mask`.
        provided_input_mask: u16,
        /// See `ProgrammableVsSource::clip_plane_count`.
        clip_plane_count: u8,
        /// See `ProgrammableVsSource::sampler_kinds`.
        sampler_kinds: VsSamplerKinds,
    },
    Pixel {
        program: P,
        variant: VariantKey,
    },
    FixedVertex(FfVsKey),
    FixedPixel {
        key: FfPsKey,
        variant: VariantKey,
    },
}

impl<P> ShaderInput<P> {
    #[must_use]
    pub const fn is_vertex(&self) -> bool {
        matches!(self, Self::Vertex { .. } | Self::FixedVertex(_))
    }

    #[must_use]
    pub const fn is_programmable(&self) -> bool {
        matches!(self, Self::Vertex { .. } | Self::Pixel { .. })
    }

    /// The program; `None` for a fixed-function shader.
    #[must_use]
    pub const fn program(&self) -> Option<&P> {
        match self {
            Self::Vertex { program, .. } | Self::Pixel { program, .. } => Some(program),
            Self::FixedVertex(_) | Self::FixedPixel { .. } => None,
        }
    }

    /// The same input with its program converted by `convert`.
    ///
    /// # Errors
    ///
    /// Returns the error of `convert`.
    pub fn try_with_program<Q, E>(
        &self,
        convert: impl FnOnce(&P) -> Result<Q, E>,
    ) -> Result<ShaderInput<Q>, E> {
        Ok(match self {
            Self::Vertex {
                program,
                provided_input_mask,
                clip_plane_count,
                sampler_kinds,
            } => ShaderInput::Vertex {
                program: convert(program)?,
                provided_input_mask: *provided_input_mask,
                clip_plane_count: *clip_plane_count,
                sampler_kinds: *sampler_kinds,
            },
            Self::Pixel { program, variant } => ShaderInput::Pixel {
                program: convert(program)?,
                variant: *variant,
            },
            Self::FixedVertex(key) => ShaderInput::FixedVertex(key.clone()),
            Self::FixedPixel { key, variant } => ShaderInput::FixedPixel {
                key: key.clone(),
                variant: *variant,
            },
        })
    }

    /// Write the input as tagged fields, the program as the bytes `append` adds.
    pub fn write(&self, fields: &mut FieldWriter<'_>, append: impl FnOnce(&P, &mut Vec<u8>)) {
        match self {
            Self::Vertex {
                program,
                provided_input_mask,
                clip_plane_count,
                sampler_kinds,
            } => {
                fields.payload(tags::PROGRAM, |out| append(program, out));
                fields.scalar(tags::PROVIDED_INPUT_MASK, *provided_input_mask, 0);
                fields.scalar(tags::CLIP_PLANE_COUNT, *clip_plane_count, 0);
                fields.nested(tags::SAMPLER_KINDS, |fields| {
                    write_sampler_kinds(fields, *sampler_kinds);
                });
            }
            Self::Pixel { program, variant } => {
                fields.payload(tags::PROGRAM, |out| append(program, out));
                fields.nested(tags::VARIANT, |fields| write_variant(fields, *variant));
            }
            Self::FixedVertex(key) => {
                fields.nested(tags::FIXED_VERTEX, |fields| write_fixed_vertex(fields, key));
            }
            Self::FixedPixel { key, variant } => {
                fields.nested(tags::VARIANT, |fields| write_variant(fields, *variant));
                fields.nested(tags::FIXED_PIXEL, |fields| write_fixed_pixel(fields, key));
            }
        }
    }
}

impl<'a> ShaderInput<&'a [u8]> {
    /// Read what [`ShaderInput::write`] wrote for a shader of `kind`.
    ///
    /// `None` for a field this build does not know or a value no draw produces.
    #[must_use]
    pub fn read(kind: CachedKind, record: &'a [u8]) -> Option<Self> {
        FieldReader::read_all(record, |fields| {
            Some(match (kind.is_programmable(), kind.is_vertex()) {
                (true, true) => Self::Vertex {
                    program: fields.payload(tags::PROGRAM)?,
                    provided_input_mask: fields.scalar(tags::PROVIDED_INPUT_MASK, 0)?,
                    clip_plane_count: fields
                        .scalar(tags::CLIP_PLANE_COUNT, 0)
                        .filter(|&count: &u8| usize::from(count) <= MAX_CLIP_PLANES)?,
                    sampler_kinds: fields.nested(tags::SAMPLER_KINDS, read_sampler_kinds)?,
                },
                (true, false) => Self::Pixel {
                    program: fields.payload(tags::PROGRAM)?,
                    variant: fields.nested(tags::VARIANT, read_variant)?,
                },
                (false, true) => {
                    Self::FixedVertex(fields.nested(tags::FIXED_VERTEX, read_fixed_vertex)?)
                }
                (false, false) => Self::FixedPixel {
                    variant: fields.nested(tags::VARIANT, read_variant)?,
                    key: fields.nested(tags::FIXED_PIXEL, read_fixed_pixel)?,
                },
            })
        })
    }
}

impl ShaderInput<ProgramId> {
    /// The key of this shader's cache record, which also names it in the logs.
    ///
    /// The hash of the record's own encoding with the program's id in place of
    /// its tokens. A field at its default is not in it, so the key outlives
    /// fields added later. It costs an allocation, so no draw computes it
    /// outside a miss or a diagnostic.
    #[must_use]
    pub fn disk_key(&self) -> u64 {
        let mut bytes = Vec::with_capacity(256);
        self.write(&mut FieldWriter::new(&mut bytes), |id, out| {
            out.extend_from_slice(&id.raw().to_le_bytes());
        });
        xxh3_64(&bytes)
    }
}

#[cfg(test)]
mod tests;
