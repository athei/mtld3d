//! Diagnostic counts over a cache's records: shared shader bodies and the pipelines they build.
//!
//! A body is a record's MSL with its entry-point name taken out
//! ([`msl_body_id`]): the name carries the record's key, and is the only text
//! in which two records of one body differ. [`count_recipes_by_body`] counts
//! the recipes left once each names its shaders by body, and
//! [`count_pipeline_keys`] the distinct pipelines among the recipes: the pair
//! of shader records or of body ids with the [`PipelineKey`] the runtime
//! derives from the recipe, which
//! already reads the declaration identity, stale blend states and the state of
//! absent targets as one. A [`PipelineRule`] rewrites the inputs of that key
//! to show how many more pipelines a candidate rule would merge.
//!
//! [`PipelineKey`]: crate::pipeline_state::PipelineKey

use std::hash::Hash;

use mtld3d_shared::{
    MetalHandle, VertexAttrDesc,
    mtl::{PixelFormat, VertexStepFunction},
};
use mtld3d_types::{D3DBLEND_ONE, D3DBLEND_ZERO, D3DBLENDOP_ADD};
use rustc_hash::FxHashSet;

use super::{PipelineRecipe, ShaderRecordRef};
use crate::{
    ids::BodyId,
    pipeline_state::{PipelineRsFlags, PipelineSnapshot, key_from_snapshot},
    shader_key::CachedKind,
};

/// What [`msl_body_id`] puts in place of a record's entry-point name.
const MSL_BODY_ENTRY_TOKEN: &str = "mtld3d_entry";

/// A shader record's body identity, as [`msl_body_id`] reads it.
pub struct MslBody {
    pub id: BodyId,
    /// Whether the MSL holds the record's entry-point name at all.
    ///
    /// Without it the id is that of the MSL as stored, which shares a body
    /// only with byte-identical MSL.
    pub entry_found: bool,
}

/// How many distinct pipeline keys a set of recipes builds, see [`count_pipeline_keys`].
pub struct KeyCount {
    /// Distinct pairs of shader identities with a pipeline key.
    pub distinct: usize,
    /// Recipes whose pipeline key the rule changed; 0 without a rule.
    pub rewritten: usize,
}

/// A candidate rule under which two pipeline recipes build one pipeline.
///
/// Each rewrites the snapshot or attribute list of a recipe before its
/// pipeline key is built, so the key's own normalization still applies.
pub enum PipelineRule {
    /// Blending on with `ONE`, `ZERO`, `ADD` on both equations reads as off.
    ///
    /// Applies only when no colour target has a float format. Without
    /// separate alpha the alpha equation is the colour one (D3D9 spec);
    /// `BOTH*` factors and `MIN`/`MAX` never read as `ONE`/`ZERO`/`ADD`.
    IdentityBlendAsOff,
    /// Blending reads as off when no colour target is written.
    ///
    /// See [`PipelineSnapshot::writes_no_color`]. The key itself turns
    /// blending off only for a pipeline without a colour output.
    BlendOffWithoutColorWrite,
    /// The vertex attributes compare as a set by index, the last of a repeated index winning.
    AttributesAsSet,
    /// A per-instance stream layout reads as a constant one.
    ///
    /// An upper bound: a recipe does not record whether its draw was
    /// instanced, so this also merges pipelines of draws that were.
    InstancingAsConstant,
}

impl PipelineRule {
    pub const ALL: [Self; 4] = [
        Self::IdentityBlendAsOff,
        Self::BlendOffWithoutColorWrite,
        Self::AttributesAsSet,
        Self::InstancingAsConstant,
    ];

    /// The row name the inventory report gives the rule.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::IdentityBlendAsOff => "(a) ONE/ZERO/ADD blending as off, no float target",
            Self::BlendOffWithoutColorWrite => "(b) blending as off without a colour write",
            Self::AttributesAsSet => "(c) vertex attributes as a set by index",
            Self::InstancingAsConstant => "(d) per-instance streams as constant (upper bound)",
        }
    }

    fn apply(&self, snapshot: &mut PipelineSnapshot, attrs: &mut Vec<VertexAttrDesc>) {
        match self {
            Self::IdentityBlendAsOff => {
                if identity_blend(snapshot) && !has_float_target(snapshot) {
                    snapshot.rs.flags.remove(PipelineRsFlags::BLEND_ENABLE);
                }
            }
            Self::BlendOffWithoutColorWrite => {
                if snapshot.writes_no_color() {
                    snapshot.rs.flags.remove(PipelineRsFlags::BLEND_ENABLE);
                }
            }
            Self::AttributesAsSet => {
                let mut set: Vec<VertexAttrDesc> = Vec::with_capacity(attrs.len());
                for attr in attrs.iter().rev() {
                    if !set.iter().any(|kept| kept.attr_index == attr.attr_index) {
                        set.push(*attr);
                    }
                }
                set.sort_by_key(|attr| attr.attr_index);
                *attrs = set;
            }
            Self::InstancingAsConstant => {
                for layout in &mut snapshot.stream_layouts {
                    if matches!(layout.step, VertexStepFunction::PerInstance) {
                        layout.step = VertexStepFunction::Constant;
                        layout.step_rate = 0;
                    }
                }
            }
        }
    }
}

/// Body identity of a shader record's MSL: every occurrence of its entry-point name replaced.
///
/// The emitter writes [`CachedKind::entry_name`] of the record's key into the
/// function signature, so two records whose MSL differs only in that name
/// compile to the same code and share an id.
#[must_use]
pub fn msl_body_id(kind: CachedKind, key: u64, msl: &str) -> MslBody {
    let name = kind.entry_name(key);
    let entry_found = msl.contains(&name);
    let id = if entry_found {
        BodyId::of_msl(&msl.replace(&name, MSL_BODY_ENTRY_TOKEN))
    } else {
        BodyId::of_msl(msl)
    };
    MslBody { id, entry_found }
}

/// The recipes left once each names its two shaders by body instead of by record.
///
/// `body_of` gives the body of each shader record a recipe names. Two recipes
/// count once when their body ids match and their stored state encodes
/// alike, field for field as the cache stores it.
#[must_use]
pub fn count_recipes_by_body(
    recipes: &[PipelineRecipe],
    body_of: impl Fn(ShaderRecordRef) -> BodyId,
) -> usize {
    let mut distinct = FxHashSet::default();
    for recipe in recipes {
        // The references are zeroed so the encoding holds the pipeline state
        // alone; the body ids stand in for them.
        let state = PipelineRecipe {
            vs: ShaderRecordRef::new(recipe.vs.kind, 0),
            ps: ShaderRecordRef::new(recipe.ps.kind, 0),
            snapshot: recipe.snapshot.clone(),
            vertex_attrs: recipe.vertex_attrs.clone(),
        };
        distinct.insert((body_of(recipe.vs), body_of(recipe.ps), state.disk_key()));
    }
    distinct.len()
}

/// The distinct pipelines among `recipes`, shaders named by `shader_of`, after `rule` if any.
///
/// A pipeline is the pair of shader identities `shader_of` gives the two
/// records a recipe names, with the key [`key_from_snapshot`] builds from the
/// recipe's snapshot and attributes, its function handles left null since
/// the shader identities stand in for them. The record reference itself
/// counts the pipelines pre-warm builds; a body id counts them once records
/// of one body share a function.
#[must_use]
pub fn count_pipeline_keys<T: Hash + Eq>(
    recipes: &[PipelineRecipe],
    shader_of: impl Fn(ShaderRecordRef) -> T,
    rule: Option<&PipelineRule>,
) -> KeyCount {
    let mut distinct = FxHashSet::default();
    let mut rewritten = 0;
    for recipe in recipes {
        let mut snapshot = recipe.resolve(MetalHandle::NULL, MetalHandle::NULL);
        let mut key = key_from_snapshot(&snapshot, &recipe.vertex_attrs);
        if let Some(rule) = rule {
            let mut attrs = recipe.vertex_attrs.clone();
            rule.apply(&mut snapshot, &mut attrs);
            let ruled = key_from_snapshot(&snapshot, &attrs);
            if ruled != key {
                rewritten += 1;
                key = ruled;
            }
        }
        distinct.insert((shader_of(recipe.vs), shader_of(recipe.ps), key));
    }
    KeyCount {
        distinct: distinct.len(),
        rewritten,
    }
}

/// Whether blending is on with `ONE`, `ZERO`, `ADD` on the colour and the alpha equation.
fn identity_blend(snapshot: &PipelineSnapshot) -> bool {
    let identity = |src: u8, dst: u8, op: u8| {
        u32::from(src) == D3DBLEND_ONE
            && u32::from(dst) == D3DBLEND_ZERO
            && u32::from(op) == D3DBLENDOP_ADD
    };
    let rs = &snapshot.rs;
    rs.blend_enable()
        && identity(rs.src_blend, rs.dst_blend, rs.blend_op)
        && (!rs.separate_alpha_blend_enable()
            || identity(rs.src_blend_alpha, rs.dst_blend_alpha, rs.blend_op_alpha))
}

/// Whether a colour target the recipe declares has a float format.
fn has_float_target(snapshot: &PipelineSnapshot) -> bool {
    let float = |format: PixelFormat| {
        matches!(
            format,
            PixelFormat::R16Float
                | PixelFormat::R32Float
                | PixelFormat::Rg16Float
                | PixelFormat::Rg32Float
                | PixelFormat::Rgba16Float
                | PixelFormat::Rgba32Float
        )
    };
    (snapshot.has_color_output() && float(snapshot.color_format))
        || (0..3)
            .any(|index| snapshot.extra.is_present(index) && float(snapshot.extra.formats[index]))
}

#[cfg(test)]
mod tests;
