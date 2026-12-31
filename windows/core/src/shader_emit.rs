//! Emission of a shader from what the draw path or a cache record names it by.

use std::sync::Arc;

use crate::{
    dxso::{
        self, DxsoProgram,
        air::{self, AirError, Metallib},
        emit_ps_ff, emit_ps_programmable, emit_vs_ff, emit_vs_programmable_with,
    },
    ids::{BodyId, ProgramId},
    shader_key::{CachedKind, input::ShaderInput},
};

pub mod fallback;

/// The language a shader is handed to Metal in, the choice of `shader.language`.
// Clone, Copy: a one-byte tag, part of every `BodyId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShaderLanguage {
    /// Source text, which Metal's compiler parses.
    Msl,
    /// A metallib of Apple's LLVM bitcode, which skips that parse.
    Air,
}

/// The code of one shader, as Metal takes it.
pub enum ShaderCode {
    Msl(String),
    Air {
        /// The metallib.
        bytes: Vec<u8>,
        /// Its hash, from `Metallib::hash`.
        hash: u128,
    },
}

impl ShaderCode {
    #[must_use]
    pub const fn language(&self) -> ShaderLanguage {
        match self {
            Self::Msl(_) => ShaderLanguage::Msl,
            Self::Air { .. } => ShaderLanguage::Air,
        }
    }

    /// The identity of the code, under which its library is shared.
    #[must_use]
    pub fn body(&self) -> BodyId {
        match self {
            Self::Msl(msl) => BodyId::of_msl(msl),
            Self::Air { hash, .. } => BodyId::of_air(*hash),
        }
    }

    /// Bytes of the code.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::Msl(msl) => msl.len(),
            Self::Air { bytes, .. } => bytes.len(),
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A shader's code, and why it is not in the language asked for.
pub struct Emitted {
    pub code: ShaderCode,
    /// Why the AIR emitter refused the shader, whose code then is MSL.
    pub refusal: Option<String>,
}

/// Emits shaders in one language, one after the other, for the thread that owns it.
pub struct ShaderEmitter {
    language: ShaderLanguage,
    /// Keeps its buffers from shader to shader; unused under MSL.
    air: air::Emitter,
}

impl ShaderEmitter {
    #[must_use]
    pub fn new(language: ShaderLanguage) -> Self {
        Self {
            language,
            air: air::Emitter::new(),
        }
    }

    #[must_use]
    pub const fn language(&self) -> ShaderLanguage {
        self.language
    }

    /// The code of `input` in this emitter's language, or its MSL when it has no AIR.
    ///
    /// # Errors
    ///
    /// Returns the MSL emitter's diagnostic for a shader that has no MSL either.
    pub fn emit(&mut self, input: &ShaderInput<ShaderProgram>) -> Result<Emitted, String> {
        let refusal = match self.language {
            ShaderLanguage::Msl => None,
            ShaderLanguage::Air => match input.emit_air(&mut self.air) {
                Ok(metallib) => {
                    return Ok(Emitted {
                        code: ShaderCode::Air {
                            bytes: metallib.bytes().to_vec(),
                            hash: metallib.hash(),
                        },
                        refusal: None,
                    });
                }
                Err(AirError::TooLarge) => Some("too large for the AIR emitter".to_owned()),
                Err(AirError::Unsupported(what)) => {
                    Some(format!("the AIR emitter does not translate {what}"))
                }
            },
        };
        Ok(Emitted {
            code: ShaderCode::Msl(input.emit_msl()?),
            refusal,
        })
    }
}

/// A parsed program and its content id.
pub struct ShaderProgram {
    pub id: ProgramId,
    pub parsed: Arc<DxsoProgram>,
}

impl ShaderInput<ShaderProgram> {
    /// Parse the program of a stored input.
    ///
    /// # Errors
    ///
    /// Returns the parser's diagnostic for tokens it rejects.
    pub fn parse(stored: &ShaderInput<Arc<[u32]>>) -> Result<Self, String> {
        stored.try_with_program(|tokens| {
            Ok(ShaderProgram {
                id: ProgramId::from_tokens(tokens),
                parsed: dxso::parse(tokens)
                    .map(Arc::new)
                    .map_err(|error| format!("DXSO parse: {error:?}"))?,
            })
        })
    }

    /// The kind of the shader's cache record; `None` for a shader model with none.
    #[must_use]
    pub fn kind(&self) -> Option<CachedKind> {
        self.program().map_or_else(
            || Some(CachedKind::fixed(!self.is_vertex())),
            |program| CachedKind::from_programmable(program.parsed.major, !self.is_vertex()),
        )
    }

    /// The input as a cache record holds it, sharing the program's tokens.
    #[must_use]
    pub fn stored(&self) -> ShaderInput<Arc<[u32]>> {
        self.with_program(|program| Arc::clone(program.parsed.bytecode()))
    }

    /// The MSL of the shader.
    ///
    /// # Errors
    ///
    /// Returns the emitter's diagnostic for a program it cannot translate.
    pub fn emit_msl(&self) -> Result<String, String> {
        match self {
            Self::Vertex {
                program,
                provided_input_mask,
                clip_plane_count,
                sampler_kinds,
            } => emit_vs_programmable_with(
                &program.parsed,
                *provided_input_mask,
                *clip_plane_count,
                *sampler_kinds,
            )
            .map_err(|error| format!("MSL emission: {error:?}")),
            Self::Pixel { program, variant } => emit_ps_programmable(&program.parsed, *variant)
                .map_err(|error| format!("MSL emission: {error:?}")),
            Self::FixedVertex(key) => Ok(emit_vs_ff(key)),
            Self::FixedPixel { key, variant } => Ok(emit_ps_ff(key, *variant)),
        }
    }

    /// The metallib of the shader, in the buffer of `emitter`.
    ///
    /// # Errors
    ///
    /// Returns [`AirError`] for a shader the emitter has no translation of.
    pub fn emit_air<'a>(&self, emitter: &'a mut air::Emitter) -> Result<Metallib<'a>, AirError> {
        match self {
            Self::Vertex {
                program,
                provided_input_mask,
                clip_plane_count,
                sampler_kinds,
            } => emitter.vertex(
                &program.parsed,
                *provided_input_mask,
                *clip_plane_count,
                *sampler_kinds,
            ),
            Self::Pixel { program, variant } => emitter.pixel(&program.parsed, *variant),
            Self::FixedVertex(key) => emitter.fixed_vertex(key),
            Self::FixedPixel { key, variant } => emitter.fixed_pixel(key, *variant),
        }
    }
}

#[cfg(test)]
mod tests;
