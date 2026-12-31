//! The semantics a shader declares for its registers.
//!
//! A pixel shader of model 3 reads what the vertex shader wrote under the same
//! semantic, whichever registers the two use.

use super::super::{
    super::{
        ir::{DeclUsage, Declaration, DstMods, DxsoProgram, Register},
        link::Semantic,
    },
    linkage::{FOG, POINT_SIZE, fixed_member},
};

/// The declaration of an input or output register.
pub struct Element {
    pub semantic: Semantic,
    pub reg: Register,
    /// The lanes the semantic has in the register, one bit each and never none.
    pub mask: u8,
    /// Whether it asks for the value at a covered place of the pixel.
    pub is_centroid: bool,
}

/// The register declarations of a shader, in order.
pub fn elements(program: &DxsoProgram) -> impl Iterator<Item = Element> + '_ {
    program.declarations.iter().filter_map(|decl| match decl {
        Declaration::Semantic {
            usage,
            usage_index,
            reg,
            mask,
            mods,
        } => Some(Element {
            semantic: Semantic::new(*usage, *usage_index),
            reg: *reg,
            mask: if mask.0 == 0 { 0b1111 } else { mask.0 },
            is_centroid: mods.contains(DstMods::CENTROID),
        }),
        Declaration::Sampler { .. } => None,
    })
}

impl Element {
    /// Whether the text of D3D9 keeps the input to the covered part of a pixel, from model 2 on.
    ///
    /// It says so of every colour and of what is declared with `_centroid`.
    pub fn is_covered(&self) -> bool {
        self.is_centroid || self.semantic.usage() == DeclUsage::Color
    }

    /// The first lane the semantic has.
    pub const fn first_lane(&self) -> usize {
        self.mask.trailing_zeros() as usize
    }

    /// Whether the member is one number, read from the first lane of the semantic.
    pub fn is_scalar(&self) -> bool {
        matches!(fixed_member(self.semantic), Some(FOG | POINT_SIZE))
    }
}
