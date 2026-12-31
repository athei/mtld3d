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
mod fixed;
mod linkage;
mod lower;
mod metallib;
mod module;
mod parts;
mod pixel_stage;
mod sampling;
mod signature;
mod ssa;
mod template;
mod vertex_stage;

use super::{DxsoProgram, FfPsKey, FfVsKey, VariantKey, VsSamplerKinds};

/// Records and listed operands a function may have.
///
/// It keeps every value id below 2^20, which the fields of the module have
/// room for: a record takes at most four ids, one per lane of a vector.
const MAX_SIZE: usize = 1 << 18;

pub use fixed::limits_colors;
pub use lower::reads_covered_inputs;
pub use signature::{Argument, Buffer, Output, Stage, TextureKind};
pub use ssa::{BlockId, FloatCompare, FunctionBuilder, IntCompare, Lod, Value};
pub use template::{Intrinsic, Ty};

/// Why a shader has no AIR.
#[derive(Debug, PartialEq, Eq)]
pub enum AirError {
    /// The function has more records and operands than the encoding has room for.
    TooLarge,
    /// The shader uses what this module cannot translate, with the name of it.
    Unsupported(&'static str),
}

bitflags::bitflags! {
    /// What an [`Emitter`] does with the products and powers of every shader.
    // Clone, Copy: a one-byte set, passed into each lowering by value.
    #[derive(Clone, Copy)]
    struct Options: u8 {
        /// A product with a zero factor is zero for every other factor.
        const ZERO_PRODUCTS = 1 << 0;
        /// A power that is too large stays infinite.
        const INFINITE_POWERS = 1 << 1;
    }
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
    /// The records to go back to while the needed ones are marked.
    later: Vec<u32>,
    /// The metallib, in a buffer that only grows.
    out: Vec<u8>,
    /// The open blocks of a shader.
    flow: lower::Flow,
    options: Options,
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
            later: Vec::new(),
            out: Vec::new(),
            flow: lower::Flow::new(),
            options: Options::empty(),
        }
    }

    /// Make zero times an infinite value or a NaN zero in the shaders from now on.
    ///
    /// D3D9 defines every product with a zero factor as zero, which IEEE
    /// arithmetic does not. This adds a test per factor to `mul`, `mad`,
    /// `crs`, `dst`, `nrm`, the dot products and the matrix instructions,
    /// except where the factor is a finite number anyway, and one of the
    /// weight to `lrp`. Off by default.
    pub fn set_zero_products(&mut self, is_on: bool) {
        self.options.set(Options::ZERO_PRODUCTS, is_on);
    }

    /// Leave the overflow of `exp`, `pow` and `lit` infinite from now on, as the MSL emitter does.
    ///
    /// Only the parity tool uses it, to tell which differences from an MSL
    /// shader come from the finite number an overflow has here. Off by default.
    pub fn set_infinite_powers(&mut self, is_on: bool) {
        self.options.set(Options::INFINITE_POWERS, is_on);
    }

    /// Translate a vertex shader for a draw.
    ///
    /// `provided_mask` has a bit per vertex attribute the declaration of the
    /// draw provides; an input without one reads zero, and so does one the
    /// shader does not declare.
    ///
    /// # Errors
    ///
    /// Returns [`AirError::Unsupported`] with the name of what has no
    /// translation, and [`AirError::TooLarge`] for a function past the size
    /// limit.
    pub fn vertex(
        &mut self,
        program: &DxsoProgram,
        provided_mask: u16,
        clip_plane_count: u8,
        kinds: VsSamplerKinds,
    ) -> Result<Metallib<'_>, AirError> {
        let workspace = self.workspace();
        lower::vertex(workspace, program, provided_mask, clip_plane_count, kinds)?;
        self.finish()
    }

    /// Translate a pixel shader for a variant.
    ///
    /// # Errors
    ///
    /// As for [`Emitter::vertex`].
    pub fn pixel(
        &mut self,
        program: &DxsoProgram,
        variant: VariantKey,
    ) -> Result<Metallib<'_>, AirError> {
        lower::pixel(self.workspace(), program, variant)?;
        self.finish()
    }

    /// Write the vertex stage of the fixed-function pipeline for its state.
    ///
    /// # Errors
    ///
    /// As for [`Emitter::vertex`]; no key of a draw or of a cache record is refused.
    pub fn fixed_vertex(&mut self, key: &FfVsKey) -> Result<Metallib<'_>, AirError> {
        fixed::vertex(&mut self.builder, key)?;
        self.finish()
    }

    /// Write the pixel stage of the fixed-function pipeline for its state and a variant.
    ///
    /// # Errors
    ///
    /// As for [`Emitter::vertex`].
    pub fn fixed_pixel(
        &mut self,
        key: &FfPsKey,
        variant: VariantKey,
    ) -> Result<Metallib<'_>, AirError> {
        fixed::pixel(&mut self.builder, key, variant)?;
        self.finish()
    }

    const fn workspace(&mut self) -> lower::Workspace<'_> {
        lower::Workspace {
            builder: &mut self.builder,
            flow: &mut self.flow,
            options: self.options,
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
        if self.builder.size() > MAX_SIZE {
            return Err(AirError::TooLarge);
        }
        let reach = self.builder.mark(&mut self.numbers, &mut self.later);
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
