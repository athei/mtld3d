//! The varyings between the stages, by the semantic of their declarations.
//!
//! A pixel shader of model 3 reads what the vertex shader wrote under the same
//! semantic, whichever registers the two use. Each semantic travels in a
//! varying of its own and keeps its lanes. The fixed ones are in every stage;
//! the others only where a shader declares them.

use super::super::super::{
    ir::{DeclUsage, Declaration, DxsoProgram, Register},
    link::Semantic,
};

/// Members of the fixed set, in the order both stages declare them.
///
/// The position comes first and the point size last, which are no varyings a
/// pixel shader can declare.
pub const POSITION: usize = 0;
pub const POSITION1: usize = 1;
pub const TEXCOORD: usize = 2;
pub const COLOR: usize = 18;
pub const FOG: usize = 20;
pub const POINT_SIZE: usize = 21;
/// The number of fixed members.
pub const FIXED: usize = 22;

/// The declaration of an input or output register.
pub struct Element {
    pub semantic: Semantic,
    pub reg: Register,
    /// The lanes the semantic has in the register, one bit each and never none.
    pub mask: u8,
}

/// The register declarations of a shader, in order.
pub fn elements(program: &DxsoProgram) -> impl Iterator<Item = Element> + '_ {
    program.declarations.iter().filter_map(|decl| match decl {
        Declaration::Semantic {
            usage,
            usage_index,
            reg,
            mask,
        } => Some(Element {
            semantic: Semantic::new(*usage, *usage_index),
            reg: *reg,
            mask: if mask.0 == 0 { 0b1111 } else { mask.0 },
        }),
        Declaration::Sampler { .. } => None,
    })
}

impl Element {
    /// The first lane the semantic has.
    pub const fn first_lane(&self) -> usize {
        self.mask.trailing_zeros() as usize
    }

    /// Whether the member is one number, read from the first lane of the semantic.
    pub fn is_scalar(&self) -> bool {
        matches!(fixed_member(self.semantic), Some(FOG | POINT_SIZE))
    }
}

/// The fixed member that carries a semantic; `None` for one of the others.
pub fn fixed_member(semantic: Semantic) -> Option<usize> {
    let index = usize::from(semantic.index());
    match (semantic.usage(), index) {
        (DeclUsage::Position, 0 | 1) => Some(POSITION + index),
        (DeclUsage::Texcoord, _) => Some(TEXCOORD + index),
        (DeclUsage::Color, 0 | 1) => Some(COLOR + index),
        (DeclUsage::Fog, 0) => Some(FOG),
        (DeclUsage::PSize, 0) => Some(POINT_SIZE),
        _ => None,
    }
}

/// The varyings among the fixed members with the member each one is.
pub fn fixed_varyings() -> impl Iterator<Item = (usize, Semantic)> {
    let position = std::iter::once(Semantic::new(DeclUsage::Position, 1));
    let coordinates = (0..16).map(|index| Semantic::new(DeclUsage::Texcoord, index));
    let colors = (0..2).map(|index| Semantic::new(DeclUsage::Color, index));
    let fog = std::iter::once(Semantic::new(DeclUsage::Fog, 0));
    (POSITION1..).zip(position.chain(coordinates).chain(colors).chain(fog))
}
