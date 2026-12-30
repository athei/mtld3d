//! The varyings every stage has, by semantic.
//!
//! A pixel stage reads what the vertex stage wrote under the same semantic.
//! Each semantic travels in a varying of its own and keeps its lanes. The
//! fixed ones are in every stage; the others only where a shader declares them
//! or a vertex declaration passes them through.

use super::super::{ir::DeclUsage, link::Semantic};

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
