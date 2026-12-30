//! The stored form of one shader: what it is emitted from.

use std::sync::Arc;

use super::ShaderRecordRef;
use crate::{
    ids::ProgramId,
    shader_key::{CachedKind, input::ShaderInput},
    tagged::FieldWriter,
};

/// One shader record: the inputs of its emission, with the program as its DXSO tokens.
///
/// It holds no emitted code. A launch emits it with the emitter it has, in
/// the language it is configured for, so nothing in the file goes stale.
// Clone is required by the round-trip and concurrent-writer test fixtures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheEntry {
    kind: CachedKind,
    key: u64,
    input: ShaderInput<Arc<[u32]>>,
}

impl CacheEntry {
    /// The record of a shader; `None` when its tokens are not a program of its stage.
    #[must_use]
    pub fn new(input: ShaderInput<Arc<[u32]>>) -> Option<Self> {
        let is_pixel = !input.is_vertex();
        let kind = match input.program() {
            Some(tokens) => program_kind(tokens, is_pixel)?,
            None => CachedKind::fixed(is_pixel),
        };
        let key = input
            .with_program(|tokens| ProgramId::from_tokens(tokens))
            .disk_key();
        Some(Self { kind, key, input })
    }

    #[must_use]
    pub const fn kind(&self) -> CachedKind {
        self.kind
    }

    /// The hash of the inputs, [`ShaderInput::disk_key`].
    #[must_use]
    pub const fn key(&self) -> u64 {
        self.key
    }

    /// The name a pipeline recipe has for this record.
    #[must_use]
    pub const fn reference(&self) -> ShaderRecordRef {
        ShaderRecordRef::new(self.kind, self.key)
    }

    #[must_use]
    pub const fn input(&self) -> &ShaderInput<Arc<[u32]>> {
        &self.input
    }

    pub(super) fn encode(&self, out: &mut Vec<u8>) {
        self.input.write(&mut FieldWriter::new(out), |tokens, out| {
            out.extend(tokens.iter().flat_map(|token| token.to_le_bytes()));
        });
    }

    /// Read what [`Self::encode`] wrote for a shader of `kind`.
    pub(super) fn decode(kind: CachedKind, record: &[u8]) -> Option<Self> {
        let input = ShaderInput::read(kind, record)?.try_with_program(|program| {
            let (words, rest) = program.as_chunks::<4>();
            if rest.is_empty() {
                Ok(words.iter().map(|word| u32::from_le_bytes(*word)).collect())
            } else {
                Err(())
            }
        });
        Self::new(input.ok()?).filter(|entry| entry.kind == kind)
    }
}

/// The record kind of a token stream; `None` when it is not a whole program of the stage.
fn program_kind(tokens: &[u32], is_pixel: bool) -> Option<CachedKind> {
    let header = *tokens.first()?;
    let stage = if is_pixel { 0xFFFF } else { 0xFFFE };
    // Match the opcode-only END check used by shader creation and DXSO parsing.
    if header >> 16 != stage || tokens.last()? & 0xFFFF != 0xFFFF {
        return None;
    }
    CachedKind::from_programmable(header.to_le_bytes()[1], is_pixel)
}
