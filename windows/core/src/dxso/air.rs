//! Writes Apple AIR, the LLVM bitcode of a metallib, without a compiler.
//!
//! An [`Emitter`] turns one function at a time into a metallib that
//! `newLibraryWithData:` loads. The function is built as single-assignment
//! records through [`FunctionBuilder`], one backward pass finds what its result
//! needs, and the encoder writes the rest around module parts built at
//! compile time. The names, types and binding of the signature match what the
//! MSL emitter's source compiles to, so a stage written here links with one
//! compiled from MSL.

mod bits;
mod metallib;
mod module;
mod signature;
mod ssa;
mod template;

/// Records a function may have, which keeps every value id below 2^20.
const MAX_INSTS: usize = 1 << 17;

pub use signature::{Argument, Buffer, Output, Stage, TextureKind};
pub use ssa::{BlockId, FloatCompare, FunctionBuilder, IntCompare, Lod, Value};
pub use template::{Intrinsic, Ty};

/// Why a shader has no AIR.
#[derive(Debug, PartialEq, Eq)]
pub enum AirError {
    /// The function has more records than the encoding has room for.
    TooLarge,
}

/// A finished metallib in the buffer of its [`Emitter`].
pub struct Metallib<'a> {
    bytes: &'a [u8],
    hash: u128,
}

impl<'a> Metallib<'a> {
    /// The file, as `newLibraryWithData:` takes it.
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// The hash of the file, which also is its `HASH` tag.
    ///
    /// It covers everything Metal compiles, so it can identify the shader
    /// without hashing the bytes again.
    #[must_use]
    pub const fn hash(&self) -> u128 {
        self.hash
    }
}

/// Writes metallibs, one after the other, into buffers it keeps.
pub struct Emitter {
    builder: FunctionBuilder,
    /// Per record, zero when nothing needs it, then its value id.
    numbers: Vec<u32>,
    /// The metallib, in a buffer that only grows.
    out: Vec<u8>,
}

impl Default for Emitter {
    fn default() -> Self {
        Self::new()
    }
}

impl Emitter {
    /// An emitter with empty buffers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            builder: FunctionBuilder::new(),
            numbers: Vec::new(),
            out: Vec::new(),
        }
    }

    /// Start a function for `stage` and return its builder.
    pub fn begin(&mut self, stage: Stage) -> &mut FunctionBuilder {
        self.builder.begin(stage);
        &mut self.builder
    }

    /// Write the metallib of the function started last.
    ///
    /// # Errors
    ///
    /// Returns [`AirError::TooLarge`] for a function past the size limit.
    pub fn finish(&mut self) -> Result<Metallib<'_>, AirError> {
        if self.builder.insts().len() > MAX_INSTS {
            return Err(AirError::TooLarge);
        }
        let reach = self.builder.mark(&mut self.numbers);
        let room = metallib::overhead() + module::capacity(&self.builder);
        if self.out.len() < room {
            self.out.resize(room, 0);
        }
        let attributes = self.builder.attributes();
        let start = metallib::bitcode_offset(attributes);
        let len = module::encode(
            &self.builder,
            &reach,
            &mut self.numbers,
            &mut self.out[start..],
        );
        let file = metallib::finish(self.builder.stage(), attributes, &mut self.out, len);
        Ok(Metallib {
            bytes: &self.out[..file.len],
            hash: file.hash,
        })
    }
}

#[cfg(test)]
mod tests;
