//! Fixed-Function MSL emitter.
//!
//! Converts a pair of `FFVSKey` / `FFPSKey` (summaries of the current D3D9
//! fixed-function state) into Metal Shading Language text that plugs into the
//! same `mtld3d_vs` / `mtld3d_ps` entry-point contract used by the DXSO
//! translator in `emit.rs`:
//!
//! - Vertex attributes at `[[attribute(N)]]` with N matching
//!   `fvf_to_vertex_attrs` (0=position, 1=normal, 2=diffuse, 3=specular,
//!   4..11=texcoord0..7), and from 15 up the declaration elements a
//!   pre-transformed draw passes through to the pixel stage by semantic.
//! - Varyings struct: `position` first, then `texcoord0..7`, then
//!   `color0..1` (texcoord-before-color workaround for a Metal
//!   shader-compiler crash).
//! - Constants on buffer slot 15 as `float4 *vs_c` / `ps_c` with layout
//!   documented inline where they are referenced.
//!
//! Feature scope: World/View/Projection transform, directional/point
//! lighting with Blinn-Phong specular (spot collapses to directional), the
//! common texture-stage combiner ops, the end-of-cascade specular add, and
//! alpha test. Remaining advanced FF features are deferred.
//!
//! `FfVsKey` / `FfStage` / `FfPsKey` fields are part of the crate's public
//! cache-key contract with `d3d9::ff_state` — callers construct them
//! field-by-field from D3D9 state and use them as hash-map keys, so every
//! field is deliberately `pub`. Unlike the (private) IR operand types, the
//! transparency here is intentional.

use std::fmt::Write;

use mtld3d_shared::mtl::{
    PS_LOD_BIAS_SLOT, PS_SUBTEXEL_SLOT, VERTEX_ATTRIBUTE_SLOTS, VS_DRAW_SLOT, VS_FLOAT_CONST_SLOT,
    VS_POS_FIXUP_SLOT,
};
use mtld3d_types::{
    D3DCMP_ALWAYS, D3DCMP_EQUAL, D3DCMP_GREATER, D3DCMP_GREATEREQUAL, D3DCMP_LESS,
    D3DCMP_LESSEQUAL, D3DCMP_NEVER, D3DCMP_NOTEQUAL, D3DDECLUSAGE_BLENDINDICES,
    D3DDECLUSAGE_BLENDWEIGHT, D3DDECLUSAGE_COLOR, D3DDECLUSAGE_NORMAL, D3DDECLUSAGE_POSITION,
    D3DDECLUSAGE_POSITIONT, D3DDECLUSAGE_PSIZE, D3DDECLUSAGE_TEXCOORD, D3DTA_ALPHAREPLICATE,
    D3DTA_COMPLEMENT, D3DTA_CONSTANT, D3DTA_CURRENT, D3DTA_DIFFUSE, D3DTA_SELECTMASK,
    D3DTA_SPECULAR, D3DTA_TEMP, D3DTA_TEXTURE, D3DTA_TFACTOR, D3DTOP_ADD, D3DTOP_ADDSIGNED,
    D3DTOP_ADDSIGNED2X, D3DTOP_ADDSMOOTH, D3DTOP_BLENDCURRENTALPHA, D3DTOP_BLENDDIFFUSEALPHA,
    D3DTOP_BLENDFACTORALPHA, D3DTOP_BLENDTEXTUREALPHA, D3DTOP_BLENDTEXTUREALPHAPM,
    D3DTOP_BUMPENVMAP, D3DTOP_BUMPENVMAPLUMINANCE, D3DTOP_DISABLE, D3DTOP_DOTPRODUCT3, D3DTOP_LERP,
    D3DTOP_MODULATE, D3DTOP_MODULATE2X, D3DTOP_MODULATE4X, D3DTOP_MODULATEALPHA_ADDCOLOR,
    D3DTOP_MODULATECOLOR_ADDALPHA, D3DTOP_MODULATEINVALPHA_ADDCOLOR,
    D3DTOP_MODULATEINVCOLOR_ADDALPHA, D3DTOP_MULTIPLYADD, D3DTOP_PREMODULATE, D3DTOP_SELECTARG1,
    D3DTOP_SELECTARG2, D3DTOP_SUBTRACT,
};

use super::{
    emit::{
        VariantFlags, VariantKey, bump_lum_exprs, bump_matrix_exprs, fog_blend_active,
        write_fog_blend, write_point_sprite_prologue,
    },
    link::{
        MAX_LINKED_INPUTS, Semantic, passthrough_carries_fog, passthrough_extras,
        write_extra_members, write_passthrough_inputs, write_passthrough_outputs,
    },
};

/// First FF VS constant row of the world-matrix palette.
///
/// Every section below it has a fixed row range (`FfVsDirty` in `ff_state`
/// names each one); the palette runs from here to the end of the constant
/// block, four rows per matrix, and the emitted FF VS reads it as
/// `vs_c + FF_VS_PALETTE_BASE_ROW + idx * 4`.
pub const FF_VS_PALETTE_BASE_ROW: u16 = 95;

/// World matrices a vertex can be blended over: one per lane of its indices.
pub const MAX_BLENDED_MATRICES: u8 = 4;

/// The fog mode of an [`FfVsKey`] whose factor is the alpha of the specular vertex colour.
///
/// It is the highest one; the others are `D3DFOG_*`.
pub const SUPPLIED_FOG: u8 = 4;

/// Highest `D3DTS_WORLDMATRIX(i)` index a draw can read through vertex blending.
///
/// The encoder binds 256 FF VS constant rows (`CONSTANT_ROWS` in the `d3d9`
/// crate, which asserts that its mirror still holds this index), so rows
/// 95..=255 carry 40 whole matrices and 39 is the last index whose four rows
/// are inside the block. `caps::fill` reports it as
/// `D3DCAPS9::MaxVertexBlendMatrixIndex`, so a title that sizes its bone
/// palette from the cap never asks for a matrix the layout has no rows for.
/// The emitted FF VS clamps a blend index to it.
pub const MAX_VERTEX_BLEND_MATRIX_INDEX: u32 = 39;

/// Vertex attribute of the first declaration element a pre-transformed draw passes through.
///
/// Entry `k` of `FfVsKey::passthrough` reads the attribute `k` slots above
/// this one, past every fixed-function attribute `ff_attr_index_for_semantic`
/// hands out.
pub const FF_PASSTHROUGH_ATTR_BASE: u16 = 15;

const _: () = assert!(
    FF_PASSTHROUGH_ATTR_BASE as usize + MAX_LINKED_INPUTS <= VERTEX_ATTRIBUTE_SLOTS as usize
);

// The FF emitter stores D3D9 texture-op / texture-arg / compare-func codes in
// `u8` cache-key fields and matches on them; the canonical `mtld3d_types`
// constants are `u32`, so each scrutinee is widened via `u32::from(...)` at the
// match — Rust match patterns require the pattern and scrutinee to share a type.

bitflags::bitflags! {
    /// Boolean predicates for `FfVsKey`.
    ///
    /// Packs boolean fields into a `u16` so the cache key stays compact and
    /// `Hash` walks one word. The shader cache stores the bits, so a flag
    /// never moves, and a bit that format 23 has stored is never used again
    /// for another flag. A new flag takes a free bit, and clear has to mean
    /// what the shader did before the flag existed.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    #[repr(transparent)]
    pub struct FfVsFlags: u16 {
        /// Vertex declaration has a NORMAL element.
        ///
        /// Canonicalized on the encoder: clear on a pre-transformed layout,
        /// which reads no normal.
        const HAS_NORMAL = 1 << 0;
        /// Vertex declaration has a COLOR0 element (diffuse).
        ///
        /// One on a stream nothing feeds counts too: the constant layout of
        /// that stream gives the shader zeros.
        const HAS_COLOR0 = 1 << 1;
        /// Vertex declaration has a COLOR1 element (specular).
        const HAS_COLOR1 = 1 << 2;
        /// `D3DRS_LIGHTING` enabled.
        ///
        /// XYZRHW bypasses per-vertex lighting regardless of the RS, so this
        /// is always false when `HAS_RHW`.
        const LIGHTING_ENABLED = 1 << 3;
        /// `D3DFVF_XYZRHW`: position is pre-transformed (screen-space with 1/w).
        ///
        /// `emit_vs` takes a different code path that skips WVP + lighting and
        /// maps `(screen_x, screen_y)` through the viewport dimensions into
        /// clip space.
        const HAS_RHW = 1 << 4;
        /// `D3DRS_COLORVERTEX`, which gates the material-source override.
        ///
        /// When clear, the resolver ignores `*_source` and always reads
        /// from the material constant. Canonicalized on the encoder: only set
        /// on a lit draw with a material source that reads a vertex colour
        /// the vertex carries.
        const COLOR_VERTEX = 1 << 5;
        /// `D3DRS_SPECULARENABLE`.
        ///
        /// Gates per-light Blinn-Phong specular emission into `color1`; when
        /// clear, a lit `color1` is the vertex specular colour, or zero
        /// without one. Canonicalized on the encoder: only set on a lit draw,
        /// since the unlit `color1` is the vertex specular colour either way.
        const SPECULAR_ENABLE = 1 << 6;
        /// `D3DRS_INDEXEDVERTEXBLENDENABLE`: the world-matrix index source.
        ///
        /// When set, per-vertex BLENDINDICES select world matrices from
        /// `world_palette[idx[i]]`; when clear, sequential matrices
        /// `world_palette[0..count]` are used. Only set when the declaration
        /// carries BLENDINDICES (`DECLARED_INDICES`): without them the
        /// render state blends the sequential matrices. Canonicalized on the
        /// encoder: clear without blending.
        const VERTEX_BLEND_INDEXED = 1 << 7;
        /// Vertex declaration has a BLENDINDICES element.
        ///
        /// Mirrored into the key so adding the indices attribute triggers a
        /// fresh shader variant. Canonicalized on the encoder: clear without
        /// blending, which declares no indices attribute.
        const DECLARED_INDICES = 1 << 8;
        /// `D3DRS_LOCALVIEWER` — selects the specular view-vector model.
        ///
        /// Per-vertex `normalize(-posEye)` when set (the D3D9 default), the
        /// constant infinite-viewer `(0, 0, -1)` when clear. Canonicalized on
        /// the encoder: only set on a lit, specular draw with a normal and an
        /// active light, the one case that computes V.
        const LOCAL_VIEWER = 1 << 9;
        /// `D3DRS_LOCALVIEWER` is off and a stage generates its coordinate from a reflection.
        ///
        /// The AIR shaders then reflect the view axis `(0, 0, 1)`, not the
        /// direction from the eye to the vertex; the MSL shaders ignore it.
        /// Canonicalized on the encoder: only set where a stage reads the
        /// reflection vector or the sphere map.
        const FAR_REFLECTION = 1 << 10;
        // Bit 11 is free: no record of format 23 has it.
        /// `D3DRS_NORMALIZENORMALS` is enabled.
        ///
        /// The FF VS then renormalizes the eye-space normal that lighting and
        /// texgen share; when clear (the D3D9 default) the transformed normal
        /// keeps its magnitude, so a non-unit normal scales the lighting and
        /// the generated coordinates. Canonicalized on the encoder: only set
        /// when something reads the normal.
        const NORMALIZE_NORMALS = 1 << 12;
        /// Vertex declaration has a PSIZE element (`D3DFVF_PSIZE`).
        ///
        /// The per-vertex size replaces `D3DRS_POINTSIZE` as the point size
        /// before the scale and clamp.
        const HAS_PSIZE = 1 << 13;
        /// `D3DRS_POINTSCALEENABLE`: the point size is attenuated by eye distance.
        ///
        /// Canonicalized on the encoder: clear on a pre-transformed layout,
        /// which has no eye-space distance to scale by.
        const POINT_SCALE = 1 << 14;
        /// Computed vertex fog uses distance from the eye instead of Z.
        ///
        /// Canonicalized off for disabled, table and supplied-factor fog.
        const RANGE_FOG = 1 << 15;
    }
}

/// Summary of the current D3D9 Fixed-Function vertex state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct FfVsKey {
    /// Boolean predicates. See `FfVsFlags` for individual bit semantics.
    pub flags: FfVsFlags,
    /// Number of TEXCOORD input attributes the VS declares.
    ///
    /// I.e. the number of `float4 v{4+i} [[attribute(4+i)]]` entries in
    /// `VertexIn`. Equal to the vertex-stream texcoord count derived from the
    /// FVF / `VertexDeclaration` (`FfVsLayout::tex_coord_count`). Must agree
    /// with the `MTLVertexDescriptor` built by `convert::resolve_attrs_for_ff`.
    pub input_tex_coord_count: u8,
    /// Number of per-stage texcoord *varyings* the VS emits for the PS to sample.
    ///
    /// Covers every stage whose TCI generates a coordinate or routes a set
    /// the stream carries, whatever its `COLOROP`, since a programmable PS
    /// samples the stages it names. Inflated above `input_tex_coord_count`
    /// by such a stage, and by an active textured stage with no matching
    /// vertex-stream texcoords, whose passthru read falls back to zero.
    pub tex_coord_count: u8,
    /// Bit `i` set iff slot `i`'s `D3DLIGHT9` contributes to FF VS shading.
    ///
    /// I.e. its `Type` is POINT, SPOT or DIRECTIONAL AND it is enabled via
    /// `LightEnable(i, TRUE)`.
    /// The emitter needs only per-slot activity plus the type masks below, so
    /// the light type is carried as bitmasks rather than a per-slot array.
    pub light_active_mask: u8,
    /// Bit `i` set iff active light `i` is DIRECTIONAL.
    ///
    /// Only meaningful when the corresponding `light_active_mask` bit is set.
    pub light_directional_mask: u8,
    /// Bit `i` set iff active light `i` is SPOT.
    ///
    /// Only meaningful when the corresponding `light_active_mask` bit is set;
    /// a slot with neither type bit takes the POINT branch.
    pub light_spot_mask: u8,
    /// `D3DRS_DIFFUSEMATERIALSOURCE` (0 = `MCS_MATERIAL`, 1 = `MCS_COLOR1`, 2 = `MCS_COLOR2`).
    ///
    /// Routed through `resolve_mat` at the diffuse modulation site. This and
    /// the other three sources are canonicalized on the encoder to
    /// `MCS_MATERIAL` unless the draw is lit, `COLOR_VERTEX` is set and the
    /// vertex carries the colour the source names, the only case that reads
    /// a vertex colour.
    pub diffuse_source: u8,
    /// `D3DRS_AMBIENTMATERIALSOURCE`.
    ///
    /// Routed through `resolve_mat` at the ambient accumulation site;
    /// canonicalized as `diffuse_source` is.
    pub ambient_source: u8,
    /// `D3DRS_SPECULARMATERIALSOURCE`.
    ///
    /// Routed through `resolve_mat` to weight the specular sum after the
    /// light loop; canonicalized as `diffuse_source` is, and to
    /// `MCS_MATERIAL` without `SPECULAR_ENABLE`, which computes no sum.
    pub specular_source: u8,
    /// `D3DRS_EMISSIVEMATERIALSOURCE`.
    ///
    /// Routed through `resolve_mat` at the initial `diffuseAccum` emissive
    /// term; canonicalized as `diffuse_source` is.
    pub emissive_source: u8,
    /// Vertex fog mode, resolved from the fog render states and `HAS_RHW`.
    ///
    /// 0 = off, 1 = EXP, 2 = EXP2, 3 = LINEAR, 4 = factor taken straight from
    /// the specular (COLOR1) alpha, which is what D3D9 does when fog is enabled
    /// and both `D3DRS_FOGVERTEXMODE` and `D3DRS_FOGTABLEMODE` are
    /// `D3DFOG_NONE`. A non-`NONE` table mode fogs per-pixel and holds this at
    /// 0. XYZRHW vertices bypass the vertex-fog computation, so a `HAS_RHW`
    /// draw carries either 0 (fog off, or table fog) or 4. Canonicalized on
    /// the encoder: 4 without a specular colour reads the unfogged default and
    /// keys as 0, unless a pre-transformed draw passes `FOG0` through.
    pub fog_mode: u8,
    /// Per-stage `D3DTSS_TEXCOORDINDEX`, narrowed to a byte by [`tci_entry`].
    ///
    /// The high nibble is the TCI mode (0 = PASSTHRU, 1 = CAMERASPACENORMAL,
    /// 2 = CAMERASPACEPOSITION, 3 = CAMERASPACEREFLECTIONVECTOR,
    /// 4 = SPHEREMAP; higher values are undefined and fall back to passthru
    /// with a one-shot warn), the low nibble the input coordinate set
    /// (0..7), the two halves the D3D9 value itself carries. Read them with
    /// [`FfVsKey::tci_mode`] and [`FfVsKey::tci_set`]. Canonicalized on the
    /// encoder: zero for every stage at or past `tex_coord_count`, which the
    /// shader writes as a zero coordinate whatever its TCI; set 0 for a
    /// generated coordinate; mode 0 for a pre-transformed vertex and an
    /// undefined mode; set 7 for a stage that reads a zero coordinate, from
    /// a set the stream lacks or a normal the vertex lacks.
    pub tci: [u8; 8],
    /// The declaration elements a pre-transformed draw passes to the pixel stage by semantic.
    ///
    /// The list `link::decl_passthrough_code` describes: a semantic code per
    /// entry, zero past the end, entry `k` read from attribute
    /// [`FF_PASSTHROUGH_ATTR_BASE`] `+ k`. Empty on an untransformed layout.
    pub passthrough: [u8; MAX_LINKED_INPUTS],
    /// Declared component count (1..=4) of each *input* TEXCOORD set.
    ///
    /// Indexed by coord-set (= `usage_index`); `0` if the set is absent.
    /// Mirrors `FfVsLayout::tex_coord_dims`. The texcoord-transform emission
    /// uses this to expand a `FLOATn` coordinate per the D3D9 fixed-function
    /// rule before the per-stage texture matrix multiply. Canonicalized on
    /// the encoder: zero for every set no emitted stage passes through.
    pub tex_coord_dims: [u8; 8],
    /// Per-stage texture-transform flags packed: low 3 bits = count, bit 4 = `D3DTTFF_PROJECTED`.
    ///
    /// Canonicalized on the encoder: zero for every stage at or past
    /// `tex_coord_count`, as `tci` is, and on a pre-transformed vertex;
    /// `PROJECTED` clear where no component carries a divisor (`COUNT4`, or
    /// a passed-through coordinate with no component).
    pub tt_flags: [u8; 8],
    /// Number of world matrices blended per vertex. `0` disables blending.
    ///
    /// Derived from `D3DRS_VERTEXBLEND`; canonicalized on the encoder to 0 on a
    /// pre-transformed vertex, which is never blended.
    pub vertex_blend_count: u8,
    /// Number of weight lanes the vertex decl declares.
    ///
    /// Canonicalized on the encoder to 0 without blending and to 1 with it:
    /// the function declares the weights attribute when there is one, and
    /// the blend mode alone picks the lanes it reads.
    pub declared_weights_count: u8,
    /// User clip planes the draw applies (`vs_draw::clip_plane_count`), 0..=6.
    ///
    /// The VS emits one `[[clip_distance]]` lane per plane, computed from
    /// the world-space position; always 0 on an RHW layout, which D3D9 never
    /// clips against user planes.
    pub clip_plane_count: u8,
    /// Initialized padding in the canonical capture record.
    pub reserved: u8,
}

// Preserve the existing cache identity: canonical padding is not shader state.
impl core::hash::Hash for FfVsKey {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        core::hash::Hash::hash(&self.flags, state);
        core::hash::Hash::hash(&self.input_tex_coord_count, state);
        core::hash::Hash::hash(&self.tex_coord_count, state);
        core::hash::Hash::hash(&self.light_active_mask, state);
        core::hash::Hash::hash(&self.light_directional_mask, state);
        core::hash::Hash::hash(&self.light_spot_mask, state);
        core::hash::Hash::hash(&self.diffuse_source, state);
        core::hash::Hash::hash(&self.ambient_source, state);
        core::hash::Hash::hash(&self.specular_source, state);
        core::hash::Hash::hash(&self.emissive_source, state);
        core::hash::Hash::hash(&self.fog_mode, state);
        core::hash::Hash::hash(&self.tci, state);
        core::hash::Hash::hash(&self.passthrough, state);
        core::hash::Hash::hash(&self.tex_coord_dims, state);
        core::hash::Hash::hash(&self.tt_flags, state);
        core::hash::Hash::hash(&self.vertex_blend_count, state);
        core::hash::Hash::hash(&self.declared_weights_count, state);
        core::hash::Hash::hash(&self.clip_plane_count, state);
    }
}

impl FfVsKey {
    #[inline]
    #[must_use]
    pub const fn has_normal(&self) -> bool {
        self.flags.contains(FfVsFlags::HAS_NORMAL)
    }
    #[inline]
    #[must_use]
    pub const fn has_color0(&self) -> bool {
        self.flags.contains(FfVsFlags::HAS_COLOR0)
    }
    #[inline]
    #[must_use]
    pub const fn has_color1(&self) -> bool {
        self.flags.contains(FfVsFlags::HAS_COLOR1)
    }
    #[inline]
    #[must_use]
    pub const fn lighting_enabled(&self) -> bool {
        self.flags.contains(FfVsFlags::LIGHTING_ENABLED)
    }
    #[inline]
    #[must_use]
    pub const fn has_rhw(&self) -> bool {
        self.flags.contains(FfVsFlags::HAS_RHW)
    }
    #[inline]
    #[must_use]
    pub const fn has_psize(&self) -> bool {
        self.flags.contains(FfVsFlags::HAS_PSIZE)
    }
    #[inline]
    #[must_use]
    pub const fn point_scale(&self) -> bool {
        self.flags.contains(FfVsFlags::POINT_SCALE)
    }
    #[inline]
    #[must_use]
    pub const fn color_vertex(&self) -> bool {
        self.flags.contains(FfVsFlags::COLOR_VERTEX)
    }
    #[inline]
    #[must_use]
    pub const fn specular_enable(&self) -> bool {
        self.flags.contains(FfVsFlags::SPECULAR_ENABLE)
    }
    #[inline]
    #[must_use]
    pub const fn local_viewer(&self) -> bool {
        self.flags.contains(FfVsFlags::LOCAL_VIEWER)
    }
    #[inline]
    #[must_use]
    pub const fn far_reflection(&self) -> bool {
        self.flags.contains(FfVsFlags::FAR_REFLECTION)
    }
    #[inline]
    #[must_use]
    pub const fn normalize_normals(&self) -> bool {
        self.flags.contains(FfVsFlags::NORMALIZE_NORMALS)
    }
    #[inline]
    #[must_use]
    pub const fn vertex_blend_indexed(&self) -> bool {
        self.flags.contains(FfVsFlags::VERTEX_BLEND_INDEXED)
    }
    #[inline]
    #[must_use]
    pub const fn declared_indices(&self) -> bool {
        self.flags.contains(FfVsFlags::DECLARED_INDICES)
    }
    /// The TCI mode of `stage`, the high nibble of its `tci` entry.
    #[inline]
    #[must_use]
    pub const fn tci_mode(&self, stage: usize) -> u8 {
        self.tci[stage] >> 4
    }
    /// The input coordinate set of `stage` (0..7), the low nibble of its `tci` entry.
    #[inline]
    #[must_use]
    pub const fn tci_set(&self, stage: usize) -> u8 {
        self.tci[stage] & 0x0F
    }
}

/// One `FfVsKey::tci` entry from a TCI mode and an input coordinate set.
///
/// A mode above 15 keeps the nibble's highest value and a set above 7 reads
/// set 7, the same undefined-mode passthru and the same coordinate set the
/// emitter takes for the raw values.
#[must_use]
pub const fn tci_entry(mode: u8, set: u8) -> u8 {
    let mode = if mode > 15 { 15 } else { mode };
    let set = if set > 7 { 7 } else { set };
    (mode << 4) | set
}

/// Texture-transform flag accessor helpers.
///
/// Kept as free functions rather than methods to avoid pulling `impl FfVsKey`
/// into the public surface.
pub const fn tt_count(flags: u8) -> u8 {
    flags & 0x07
}

pub const fn tt_projected(flags: u8) -> bool {
    (flags & 0x10) != 0
}

/// Whether `op` is `D3DTOP_BUMPENVMAP` or `D3DTOP_BUMPENVMAPLUMINANCE`.
///
/// A colour operation of either kind makes its stage a bump-environment stage:
/// the stage writes no register and its texture displaces, and for the
/// luminance kind also scales, the next stage's sample.
#[must_use]
pub const fn is_bump_env_op(op: u32) -> bool {
    matches!(op, D3DTOP_BUMPENVMAP | D3DTOP_BUMPENVMAPLUMINANCE)
}

/// Whether `op` reads a third argument, `D3DTSS_COLORARG0` or `D3DTSS_ALPHAARG0`.
///
/// Only `D3DTOP_MULTIPLYADD` and `D3DTOP_LERP` do. The key builder packs a
/// stage's ARG0 for these two and leaves its bits zero for every other
/// operation, so a stage that does not read ARG0 keys as it did without it.
#[must_use]
pub const fn op_reads_arg0(op: u32) -> bool {
    matches!(op, D3DTOP_MULTIPLYADD | D3DTOP_LERP)
}

bitflags::bitflags! {
    /// Texture presence, result destination and the ARG0 selectors share one byte in the stage key.
    ///
    /// `COLOR_ARG0` and `ALPHA_ARG0` are three-bit fields, not flags: each
    /// holds the `D3DTA_*` selector of that operation's ARG0, which
    /// [`FfStage::color_arg0`] and [`FfStage::alpha_arg0`] read back. The
    /// shader cache stores the bits, so none of them ever changes its meaning.
    // Copy keeps the existing FfStage value semantics.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    #[repr(transparent)]
    pub struct FfStageFlags: u8 {
        const HAS_TEXTURE = 1 << 0;
        const RESULT_TEMP = 1 << 1;
        const COLOR_ARG0 = ARG0_SELECTOR_MASK << ARG0_COLOR_SELECTOR_SHIFT;
        const ALPHA_ARG0 = ARG0_SELECTOR_MASK << ARG0_ALPHA_SELECTOR_SHIFT;
    }
}

impl FfStageFlags {
    /// Whether `bits` is a flags byte the key builder can produce.
    ///
    /// Every bit has a meaning, so the one thing out of range is an ARG0
    /// selector field holding 7, which no `D3DTA_*` source names.
    #[must_use]
    pub fn is_canonical(bits: u8) -> bool {
        let in_space = |field: u8| u32::from(field) <= D3DTA_CONSTANT;
        in_space((bits >> ARG0_COLOR_SELECTOR_SHIFT) & ARG0_SELECTOR_MASK)
            && in_space(bits >> ARG0_ALPHA_SELECTOR_SHIFT)
    }
}

/// The bits of a narrowed `D3DTA_*` argument that name its source.
///
/// A narrowed argument is a selector no greater than `D3DTA_CONSTANT` plus
/// `D3DTA_COMPLEMENT` and `D3DTA_ALPHAREPLICATE`, so bits 3, 6 and 7 are
/// always clear.
const ARG0_SELECTOR_MASK: u8 = 0b0000_0111;
/// The modifier bits of a narrowed argument, `D3DTA_COMPLEMENT | D3DTA_ALPHAREPLICATE`.
const ARG0_MODIFIER_MASK: u8 = 0b0011_0000;
/// How far a modifier pair moves to sit in the clear top bits of ARG2.
const ARG0_MODIFIER_SHIFT: u8 = 2;
/// The bits of an ARG1 or ARG2 byte that hold the argument itself.
const ARG_BITS: u8 = 0b0011_1111;
/// Where the colour ARG0 selector sits in [`FfStageFlags`].
const ARG0_COLOR_SELECTOR_SHIFT: u8 = 2;
/// Where the alpha ARG0 selector sits in [`FfStageFlags`].
const ARG0_ALPHA_SELECTOR_SHIFT: u8 = 5;

/// `D3DTOP_DISABLE` as a stage key byte.
const DISABLE_BYTE: u8 = D3DTOP_DISABLE.to_le_bytes()[0];
/// `D3DTOP_SELECTARG1` as a stage key byte.
const SELECT_ARG1_BYTE: u8 = D3DTOP_SELECTARG1.to_le_bytes()[0];
/// `D3DTOP_ADD` as a stage key byte.
const ADD_BYTE: u8 = D3DTOP_ADD.to_le_bytes()[0];
/// `D3DTOP_SELECTARG1` of `D3DTA_CURRENT`, the operation a missing texture's reader takes.
const SELECT_CURRENT: (u8, [u8; 3]) = (SELECT_ARG1_BYTE, [0, D3DTA_CURRENT.to_le_bytes()[0], 0]);

/// A stage at or past the end of the cascade, as the key holds it.
///
/// The shader cache leaves such a stage out of its records and reads a
/// missing one as this, so no field of it ever changes.
pub const DISABLED_STAGE: FfStage = FfStage {
    color_op: DISABLE_BYTE,
    color_arg1: 0,
    color_arg2: 0,
    alpha_op: 0,
    alpha_arg1: 0,
    alpha_arg2: 0,
    flags: FfStageFlags::empty(),
};

/// The canonical stage for every active stage the emitter writes nothing for.
///
/// Two kinds exist: a stage writing a temporary nothing reads, and a
/// bump-environment stage that neither displaces nor scales the next stage's
/// sample. A `D3DTOP_BUMPENVMAP` stage without a texture is the second kind
/// wherever it stands, so it stands for both.
const SILENT_STAGE: FfStage = FfStage {
    color_op: D3DTOP_BUMPENVMAP.to_le_bytes()[0],
    color_arg1: 0,
    color_arg2: 0,
    alpha_op: DISABLE_BYTE,
    alpha_arg1: 0,
    alpha_arg2: 0,
    flags: FfStageFlags::empty(),
};

/// Where one texture stage's result alpha comes from.
enum AlphaRole {
    /// The colour operation writes all four channels (`D3DTOP_DOTPRODUCT3`).
    FromColor,
    /// The register keeps its alpha: a disabled or bump-environment alpha operation.
    Kept,
    /// The alpha operation reads a missing texture and takes CURRENT.
    Fallback,
    /// The alpha operation's own expression.
    Op,
}

/// A stage-local value whose readers decide whether the emitter writes it.
enum StageLocal {
    /// The stage's texture sample, `t{i}`.
    Texture,
    /// The temporary register, `temp`.
    Temp,
}

/// Register receiving one whole texture-stage result.
// Copy lets the stage setter accept this scalar selector by value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfStageResult {
    Current,
    Temp,
}

/// Per-stage texture combiner state derived from `texture_stage_states[stage]`.
///
/// Note: D3D9's `D3DTSS_TEXCOORDINDEX` controls *both* the VS (TCI mode +
/// input coord-set selection) and the PS (which varying to sample from).
/// Both concerns are handled on the VS side (`FfVsKey::tci`, one entry per
/// stage) so the VS emits the correct coord for each stage into
/// `Varyings.texcoord[stage]`. The PS then samples stage `N` using
/// `Varyings.texcoord[N]` — no per-stage indirection needed here.
///
/// `D3DTSS_COLORARG0` and `D3DTSS_ALPHAARG0` ride in bits no other field
/// uses, and only when their operation reads a third argument
/// ([`op_reads_arg0`]); every other stage leaves those bits zero. An ARG0's
/// selector sits in [`FfStageFlags::COLOR_ARG0`] or
/// [`FfStageFlags::ALPHA_ARG0`], and its two modifiers in the top two bits of
/// `color_arg2` or `alpha_arg2`, which a narrowed argument never sets. Read
/// and write them with [`Self::color_arg0`], [`Self::set_color_arg0`] and
/// their alpha twins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct FfStage {
    pub color_op: u8,
    pub color_arg1: u8,
    pub color_arg2: u8,
    pub alpha_op: u8,
    pub alpha_arg1: u8,
    pub alpha_arg2: u8,
    pub flags: FfStageFlags,
}

impl FfStage {
    #[must_use]
    pub const fn has_texture(&self) -> bool {
        self.flags.contains(FfStageFlags::HAS_TEXTURE)
    }

    #[must_use]
    pub const fn result(&self) -> FfStageResult {
        if self.flags.contains(FfStageFlags::RESULT_TEMP) {
            FfStageResult::Temp
        } else {
            FfStageResult::Current
        }
    }

    /// Whether the effective color or alpha operation consumes this argument source.
    ///
    /// An alpha operation of a missing texture reads CURRENT, DOTPRODUCT3
    /// supplies alpha itself, and a disabled alpha operation keeps the result
    /// register's alpha without reading an argument. Unsupported operations
    /// conservatively retain their inputs so their arg1 fallback cannot read an
    /// unbound constant buffer.
    #[must_use]
    pub fn reads_argument(&self, selector: u32) -> bool {
        self.color_reads(selector)
            || (!self.color_writes_alpha()
                && if self.alpha_uses_unbound_fallback() {
                    selector == D3DTA_CURRENT
                } else {
                    self.alpha_reads(selector)
                })
    }

    pub fn set_result(&mut self, result: FfStageResult) {
        self.flags
            .set(FfStageFlags::RESULT_TEMP, result == FfStageResult::Temp);
    }

    /// The colour operation's ARG0, a narrowed `D3DTA_*` value.
    ///
    /// Zero unless the operation reads one.
    #[must_use]
    pub const fn color_arg0(&self) -> u8 {
        unpack_arg0(
            self.flags.bits() >> ARG0_COLOR_SELECTOR_SHIFT,
            self.color_arg2,
        )
    }

    /// The alpha operation's ARG0, a narrowed `D3DTA_*` value.
    ///
    /// Zero unless the operation reads one.
    #[must_use]
    pub const fn alpha_arg0(&self) -> u8 {
        unpack_arg0(
            self.flags.bits() >> ARG0_ALPHA_SELECTOR_SHIFT,
            self.alpha_arg2,
        )
    }

    /// Pack `arg`, a narrowed `D3DTA_*` value, as the colour operation's ARG0.
    ///
    /// Call it after `color_arg2` is set: the modifiers share that byte.
    pub const fn set_color_arg0(&mut self, arg: u8) {
        self.flags = FfStageFlags::from_bits_retain(pack_arg0_selector(
            self.flags.bits(),
            FfStageFlags::COLOR_ARG0.bits(),
            ARG0_COLOR_SELECTOR_SHIFT,
            arg,
        ));
        self.color_arg2 = pack_arg0_modifiers(self.color_arg2, arg);
    }

    /// Pack `arg`, a narrowed `D3DTA_*` value, as the alpha operation's ARG0.
    ///
    /// Call it after `alpha_arg2` is set: the modifiers share that byte.
    pub const fn set_alpha_arg0(&mut self, arg: u8) {
        self.flags = FfStageFlags::from_bits_retain(pack_arg0_selector(
            self.flags.bits(),
            FfStageFlags::ALPHA_ARG0.bits(),
            ARG0_ALPHA_SELECTOR_SHIFT,
            arg,
        ));
        self.alpha_arg2 = pack_arg0_modifiers(self.alpha_arg2, arg);
    }

    /// The colour operation's arguments, in `[ARG0, ARG1, ARG2]` order, ARG0 unpacked.
    const fn color_args(self) -> [u8; 3] {
        [
            self.color_arg0(),
            self.color_arg1,
            self.color_arg2 & ARG_BITS,
        ]
    }

    /// The alpha operation's arguments, in `[ARG0, ARG1, ARG2]` order, ARG0 unpacked.
    const fn alpha_args(self) -> [u8; 3] {
        [
            self.alpha_arg0(),
            self.alpha_arg1,
            self.alpha_arg2 & ARG_BITS,
        ]
    }

    /// Whether the colour operation consumes an argument naming `selector`.
    ///
    /// ARG0 is unpacked only for an operation that reads it.
    fn color_reads(self, selector: u32) -> bool {
        op_reads_argument(self.color_op, self.color_arg1, self.color_arg2, selector)
            || (op_reads_arg0(u32::from(self.color_op)) && selects(self.color_arg0(), selector))
    }

    /// Whether the alpha operation consumes an argument naming `selector`.
    ///
    /// ARG0 is unpacked only for an operation that reads it.
    fn alpha_reads(self, selector: u32) -> bool {
        op_reads_argument(self.alpha_op, self.alpha_arg1, self.alpha_arg2, selector)
            || (op_reads_arg0(u32::from(self.alpha_op)) && selects(self.alpha_arg0(), selector))
    }

    /// Whether the cascade ends ahead of this stage.
    ///
    /// It does at a disabled colour operation, and at one with an argument
    /// that names the texture of a stage without one. Neither the alpha
    /// operation nor a blend by the alpha of a missing texture ends it.
    fn ends_cascade(self) -> bool {
        u32::from(self.color_op) == D3DTOP_DISABLE
            || (!self.has_texture() && self.color_reads(D3DTA_TEXTURE))
    }

    fn alpha_uses_unbound_fallback(self) -> bool {
        !self.has_texture() && self.alpha_reads(D3DTA_TEXTURE)
    }

    fn color_writes_alpha(self) -> bool {
        u32::from(self.color_op) == D3DTOP_DOTPRODUCT3
    }

    /// Whether this stage runs as a bump-environment stage.
    ///
    /// Without a texture it reads a zero texel, unless an argument names the
    /// missing texture, which ends the cascade ([`Self::ends_cascade`]).
    fn is_bump_env(self) -> bool {
        is_bump_env_op(u32::from(self.color_op))
    }

    /// Whether this bump-environment stage also scales the next stage's sample.
    fn is_bump_env_luminance(self) -> bool {
        u32::from(self.color_op) == D3DTOP_BUMPENVMAPLUMINANCE
    }

    /// Where this stage's result alpha comes from, which [`stage_expressions`] emits.
    fn alpha_role(self) -> AlphaRole {
        if self.color_writes_alpha() {
            AlphaRole::FromColor
        } else if u32::from(self.alpha_op) == D3DTOP_DISABLE {
            AlphaRole::Kept
        } else if self.alpha_uses_unbound_fallback() {
            AlphaRole::Fallback
        } else if is_bump_env_op(u32::from(self.alpha_op)) {
            AlphaRole::Kept
        } else {
            AlphaRole::Op
        }
    }

    /// Whether this stage's emitted expressions name `local`.
    ///
    /// Meaningful for a stage with expressions, one that is not a
    /// bump-environment stage. An alpha operation of a missing texture reads
    /// CURRENT alone, and an alpha the colour writes or the stage keeps names
    /// nothing.
    fn expressions_read(self, local: &StageLocal) -> bool {
        let reads = |(op, args)| op_reads_local(op, args, self.has_texture(), local);
        reads(self.color_operation())
            || (matches!(self.alpha_role(), AlphaRole::Op) && reads(self.alpha_operation()))
    }

    /// The colour operation and arguments the emitter writes ([`emitted_operation`]).
    fn color_operation(self) -> (u8, [u8; 3]) {
        emitted_operation(self.color_op, self.color_args(), self.has_texture())
    }

    /// The alpha operation and arguments the emitter writes ([`emitted_operation`]).
    fn alpha_operation(self) -> (u8, [u8; 3]) {
        emitted_operation(self.alpha_op, self.alpha_args(), self.has_texture())
    }

    /// This stage as the operations its expressions are written from.
    ///
    /// Each side keys the operation and arguments the emitter writes
    /// ([`emitted_operation`]). An alpha operation of a missing texture reads
    /// CURRENT whatever its operation and arguments, which is the text of
    /// `D3DTOP_SELECTARG1` of `D3DTA_CURRENT`. An alpha the colour operation
    /// writes or the stage keeps keys as `D3DTOP_DISABLE`. A bump-environment
    /// stage writes no register, and with no argument it names no missing
    /// texture, so it keys its colour operation and its texture alone.
    fn canonical(self) -> Self {
        let mut out = Self {
            color_op: self.color_op,
            alpha_op: DISABLE_BYTE,
            flags: self
                .flags
                .intersection(FfStageFlags::HAS_TEXTURE | FfStageFlags::RESULT_TEMP),
            ..Self::default()
        };
        if self.is_bump_env() {
            out.flags.remove(FfStageFlags::RESULT_TEMP);
            return out;
        }
        let (color_op, [arg0, arg1, arg2]) = self.color_operation();
        out.color_op = color_op;
        out.color_arg1 = arg1;
        out.color_arg2 = arg2;
        out.set_color_arg0(arg0);
        let alpha = match self.alpha_role() {
            AlphaRole::FromColor | AlphaRole::Kept => None,
            AlphaRole::Fallback => Some(SELECT_CURRENT),
            AlphaRole::Op => Some(self.alpha_operation()),
        };
        if let Some((alpha_op, [arg0, arg1, arg2])) = alpha {
            out.alpha_op = alpha_op;
            out.alpha_arg1 = arg1;
            out.alpha_arg2 = arg2;
            out.set_alpha_arg0(arg0);
        }
        out
    }

    /// Whether the stage writes the temporary register while nothing reads it.
    ///
    /// Such a write is dead: the emitter writes nothing for the stage, its
    /// sample included. `reads_temp` is [`FfPsKey::reads_temp`] of the cascade.
    const fn writes_dead_temp(self, reads_temp: bool) -> bool {
        matches!(self.result(), FfStageResult::Temp) && !reads_temp
    }

    /// Whether the alpha side's text is the stage's own result register, bare.
    ///
    /// Such an alpha writes the register's alpha back to itself, the text a
    /// kept alpha writes.
    fn alpha_selects_own_register(self) -> bool {
        let own = match self.result() {
            FfStageResult::Current => D3DTA_CURRENT,
            FfStageResult::Temp => D3DTA_TEMP,
        };
        let (op, [_, arg1, _]) = self.alpha_operation();
        matches!(self.alpha_role(), AlphaRole::Op)
            && op == SELECT_ARG1_BYTE
            && u32::from(arg1) == own
    }

    fn references_texture_factor(self) -> bool {
        let selects_factor = |a: u8| selects(a, D3DTA_TFACTOR);
        u32::from(self.color_op) == D3DTOP_BLENDFACTORALPHA
            || u32::from(self.alpha_op) == D3DTOP_BLENDFACTORALPHA
            || selects_factor(self.color_arg1)
            || selects_factor(self.color_arg2)
            || (op_reads_arg0(u32::from(self.color_op)) && selects_factor(self.color_arg0()))
            || (u32::from(self.alpha_op) != D3DTOP_DISABLE
                && (selects_factor(self.alpha_arg1)
                    || selects_factor(self.alpha_arg2)
                    || (op_reads_arg0(u32::from(self.alpha_op))
                        && selects_factor(self.alpha_arg0()))))
    }
}

/// Summary of the current D3D9 Fixed-Function pixel state.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct FfPsKey {
    pub stages: [FfStage; 8],
    /// `D3DRS_SPECULARENABLE`.
    ///
    /// When set, the interpolated specular color (`color1`) is added to the
    /// cascade result after the last texture stage and before fog — the D3D9
    /// fixed-function "specular add" stage. FF-only: a bound programmable PS
    /// never applies it.
    pub specular_add: bool,
    /// Bit `i` set iff stage `i` has `D3DTTFF_PROJECTED`.
    ///
    /// The FF sampler then divides the texture coordinate by its `.w`
    /// component before sampling (the projective divide), matching the FF /
    /// `ps_1_x` `tex` semantics. The VS leaves the divisor in `.w`
    /// (`tex_coord_dims` transform), so this is a per-pixel divide. `.w == 0`
    /// samples at the origin (D3D9 returns the `(0,0)` texel there).
    pub tt_projected_mask: u8,
}

impl FfPsKey {
    /// The stages of the active cascade, ahead of the first one that ends it.
    fn active_stages(&self) -> &[FfStage] {
        let count = self
            .stages
            .iter()
            .take_while(|stage| !stage.ends_cascade())
            .count();
        &self.stages[..count]
    }

    /// Whether a stage's expressions read the temporary register.
    ///
    /// The register is a local of the fragment function whose readers are the
    /// active cascade's own expressions. With no reader, the register and every
    /// stage writing it are dead.
    fn reads_temp(&self) -> bool {
        self.active_stages()
            .iter()
            .any(|stage| !stage.is_bump_env() && stage.expressions_read(&StageLocal::Temp))
    }

    /// Stages of the active cascade that carry a bound texture, as a bit mask.
    ///
    /// On a canonical key ([`Self::canonical`]) these are exactly the stages
    /// the emitted fragment function samples, since the pass keeps a stage's
    /// texture only where the function samples it. A stage outside the mask
    /// is one the shader never samples, so binding the game's texture there
    /// costs encoder work no draw reads.
    #[must_use]
    pub fn sampled_stage_mask(&self) -> u16 {
        let mut mask = 0u16;
        for (i, stage) in self.active_stages().iter().enumerate() {
            if stage.has_texture() {
                mask |= 1u16 << i;
            }
        }
        mask
    }

    /// Whether bump-environment stage `stage` changes the next stage's sample.
    ///
    /// One that is itself displaced does not, neither by its matrix nor by its
    /// luminance: the stage behind it samples at its own coordinate. In a row
    /// the first, the third and so on act. A stage without a texture displaces
    /// nothing.
    fn bump_env_acts(&self, stage: usize) -> bool {
        let row = self.stages[..stage]
            .iter()
            .rev()
            .take_while(|before| before.is_bump_env() && before.has_texture());
        self.stages[stage].is_bump_env() && row.count() % 2 == 0
    }

    /// Stages whose texture the emitted fragment function samples, as a bit mask.
    ///
    /// Bit `i` is set for exactly the stages `emit_ps` declares
    /// `[[texture(i)]]` / `[[sampler(i)]]` arguments for and samples. A stage
    /// with expressions samples when one of them names its texture, unless it
    /// writes a temporary nothing reads, which is never emitted. A
    /// bump-environment stage samples when it has a texture, the next stage
    /// samples and [`Self::bump_env_acts`], since its texel feeds that stage's
    /// lookup and nothing else. The walk runs from the last active stage back
    /// so the next stage's bit is known first.
    fn emitted_stage_mask(&self) -> u16 {
        let reads_temp = self.reads_temp();
        let mut mask = 0u16;
        for (i, stage) in self.active_stages().iter().enumerate().rev() {
            let samples = if stage.is_bump_env() {
                stage.has_texture() && self.bump_env_acts(i) && mask & (1u16 << (i + 1)) != 0
            } else {
                !stage.writes_dead_temp(reads_temp) && stage.expressions_read(&StageLocal::Texture)
            };
            mask |= u16::from(samples) << i;
        }
        mask
    }

    /// This key as the fragment function it emits, so two keys that emit one function are one key.
    ///
    /// State the cascade never reads then forks no shader:
    ///
    /// - Each active stage keys the operations its expressions are written
    ///   from, as the emitter rewrites them.
    /// - An alpha that writes its own register's alpha back keys as a kept
    ///   alpha, which writes the same line. A kept alpha does not read the
    ///   temporary, so where such alphas are the temporary's only readers,
    ///   the first of them keeps reading it and the rest key as kept.
    /// - A stage the emitter writes nothing for keys as one silent stage: a
    ///   stage writing a temporary nothing reads, and a bump-environment stage
    ///   whose next stage does not sample, that is itself displaced, or that
    ///   has neither a texture to displace with nor a luminance scale. Silent
    ///   stages that end the cascade end it at the first of them instead.
    /// - A stage keeps its texture only where the function samples it
    ///   (`emitted_stage_mask`): any other stage's texture is neither
    ///   declared nor named. Only a sampled stage's coordinate is divided, so
    ///   only its projected bit stays.
    /// - Every stage past the cascade is a bare `D3DTOP_DISABLE`, the one that
    ///   ends it by a missing texture included.
    #[must_use]
    pub fn canonical(&self) -> Self {
        let active = self.active_stages().len();
        let mut stages = [DISABLED_STAGE; 8];
        for (out, stage) in stages.iter_mut().zip(self.active_stages()) {
            *out = stage.canonical();
        }
        let mut key = Self {
            stages,
            specular_add: self.specular_add,
            tt_projected_mask: self.tt_projected_mask,
        };
        key.keep_own_register_alphas();
        let reads_temp = key.reads_temp();
        let sampled = key.emitted_stage_mask();
        let silent = (0..active).fold(0u16, |mask, i| {
            let stage = key.stages[i];
            let writes_nothing = if stage.is_bump_env() {
                !key.bump_env_feeds_next(i, sampled)
            } else {
                stage.writes_dead_temp(reads_temp)
            };
            mask | (u16::from(writes_nothing) << i)
        });
        for (i, stage) in key.stages[..active].iter_mut().enumerate() {
            if silent & (1u16 << i) != 0 {
                *stage = SILENT_STAGE;
            }
            stage
                .flags
                .set(FfStageFlags::HAS_TEXTURE, sampled & (1u16 << i) != 0);
        }
        for stage in key.stages[..active].iter_mut().rev() {
            if *stage != SILENT_STAGE {
                break;
            }
            *stage = DISABLED_STAGE;
        }
        key.tt_projected_mask &= sampled.to_le_bytes()[0];
        key
    }

    /// Key every alpha that writes its own register's alpha back as a kept alpha, the same line.
    ///
    /// A kept alpha reads no register, while one selecting the temporary is a
    /// reader that keeps the temporary and its writers emitted. Where the
    /// temporary has no other reader, the first such alpha on a stage writing
    /// it stays a reader, so the temporary stays live.
    fn keep_own_register_alphas(&mut self) {
        let active = self.active_stages().len();
        let mut temp_reader = None;
        for (i, stage) in self.stages[..active].iter_mut().enumerate() {
            if stage.is_bump_env() || matches!(stage.alpha_role(), AlphaRole::FromColor) {
                continue;
            }
            let own_temp = stage.result() == FfStageResult::Temp;
            if stage.alpha_selects_own_register() {
                if own_temp && temp_reader.is_none() {
                    temp_reader = Some(i);
                }
                stage.alpha_op = DISABLE_BYTE;
                stage.alpha_arg1 = 0;
            }
        }
        if let Some(i) = temp_reader
            && !self.reads_temp()
        {
            let first_kept = self.stages[..active]
                .iter()
                .position(|s| {
                    !s.is_bump_env()
                        && s.result() == FfStageResult::Temp
                        && matches!(s.alpha_role(), AlphaRole::Kept)
                })
                .unwrap_or(i);
            self.stages[first_kept].alpha_op = SELECT_ARG1_BYTE;
            self.stages[first_kept].alpha_arg1 = D3DTA_TEMP.to_le_bytes()[0];
        }
    }

    /// Whether bump-environment stage `stage` displaces or scales the next stage's sample.
    ///
    /// It displaces the next stage's coordinate with its own texel and scales
    /// the next stage's sample by its luminance terms, so it feeds that sample
    /// when the next stage samples (`sampled`, [`Self::emitted_stage_mask`]),
    /// it is not itself displaced ([`Self::bump_env_acts`]) and it has a
    /// texture or a luminance scale. Otherwise the emitter writes
    /// nothing for it and binds no bump-environment uniform for it.
    fn bump_env_feeds_next(&self, stage: usize, sampled: u16) -> bool {
        let bump = self.stages[stage];
        self.bump_env_acts(stage)
            && sampled & (1u16 << (stage + 1)) != 0
            && (bump.has_texture() || bump.is_bump_env_luminance())
    }

    /// Number of fragment constant rows read by the active combiner cascade.
    ///
    /// Row zero retains texture factor; row `stage + 1` holds that stage's
    /// constant. Zero skips the binding, one keeps the ordinary 16-byte path.
    #[must_use]
    pub fn constant_rows(&self) -> u8 {
        let mut rows = 0;
        for (extent, stage) in (2u8..).zip(self.active_stages()) {
            if stage.reads_argument(D3DTA_CONSTANT) {
                rows = extent;
            } else if rows == 0 && stage.references_texture_factor() {
                rows = 1;
            }
        }
        rows
    }
}

/// Fixed-function attribute convention used by `emit_vertex_in`.
///
/// Returns the `[[attribute(N)]]` index that a vertex element with the given
/// `(usage, usage_index)` lands on in the FF VS. `None` means the FF VS does
/// not consume this semantic, and callers skip the element unless a
/// pre-transformed layout passes it through (`FF_PASSTHROUGH_ATTR_BASE`).
///
/// This is the single source of truth for the FF input layout: the vertex
/// descriptor built by the pipeline and the `struct VertexIn` emitted here
/// must agree. Whenever `emit_vertex_in` changes, this function changes
/// with it.
///
/// `usage` / `usage_index` use the D3DDECLUSAGE_* byte values (0=POSITION,
/// 3=NORMAL, 5=TEXCOORD, 9=POSITIONT, 10=COLOR, …).
#[must_use]
pub const fn ff_attr_index_for_semantic(usage: u8, usage_index: u8) -> Option<u16> {
    match (usage, usage_index) {
        (D3DDECLUSAGE_POSITION | D3DDECLUSAGE_POSITIONT, 0) => Some(0),
        (D3DDECLUSAGE_NORMAL, 0) => Some(1),
        (D3DDECLUSAGE_COLOR, 0) => Some(2),
        (D3DDECLUSAGE_COLOR, 1) => Some(3),
        (D3DDECLUSAGE_TEXCOORD, i) if i < 8 => Some(4 + i as u16),
        (D3DDECLUSAGE_BLENDWEIGHT, 0) => Some(12),
        (D3DDECLUSAGE_BLENDINDICES, 0) => Some(13),
        (D3DDECLUSAGE_PSIZE, 0) => Some(14),
        _ => None,
    }
}

/// Emit the MSL of the fixed-function vertex shader for `vs_key`.
#[must_use]
pub fn emit_vs_ff(vs_key: &FfVsKey) -> String {
    let mut out = String::new();
    out.push_str("#include <metal_stdlib>\n");
    out.push_str("using namespace metal;\n\n");
    emit_vertex_in(&mut out, vs_key);
    emit_varyings(
        &mut out,
        false,
        vs_key.clip_plane_count,
        &passthrough_extras(vs_key.passthrough),
    );
    out.push_str(super::emit::POS_FIXUP_MSL);
    out.push_str(crate::vs_draw::VS_DRAW_MSL);
    if reads_eye_normal(vs_key) && vs_key.vertex_blend_count == 0 {
        emit_normal_matrix_helpers(&mut out);
    }
    emit_vs(&mut out, vs_key);
    out
}

/// Whether the FF VS reads the eye-space normal `n`.
///
/// Its readers are lighting with an active light, for the diffuse N.L term
/// and the specular half-angle, and the CAMERASPACENORMAL,
/// CAMERASPACEREFLECTIONVECTOR and SPHEREMAP texgen modes of an emitted
/// stage. All of them need a vertex normal, and a pre-transformed vertex has
/// neither lighting nor texgen.
fn reads_eye_normal(vs: &FfVsKey) -> bool {
    let active = usize::from(vs.tex_coord_count).min(8);
    let texgen_reads_normal = (0..active).any(|stage| matches!(vs.tci_mode(stage), 1 | 3 | 4));
    let lit_reads_normal = vs.lighting_enabled() && vs.light_active_mask != 0;
    vs.has_normal() && !vs.has_rhw() && (texgen_reads_normal || lit_reads_normal)
}

/// The input coordinate set a stage reading no set keys, past every set a stream can carry.
const ABSENT_SET: u8 = 7;

/// The MSL of a raw texture coordinate that reads zero.
const ZERO_COORDINATE: &str = "float4(0.0)";

/// The raw coordinate a stage's TCI writes before the texture transform.
enum RawCoordinate {
    /// Input set `set` of dimension `dim`; 0 when the stream lacks it, which reads zero.
    Set { set: u8, dim: u8 },
    /// A coordinate the TCI mode generates, of three components.
    Generated(TexGen),
    /// `CAMERASPACENORMAL` of a vertex without a normal: the zero normal, of three components.
    ZeroNormal,
}

/// A texture coordinate generation mode, the high word of `D3DTSS_TEXCOORDINDEX`.
///
/// One variant per mode the emitter writes text for, so a mode added here
/// needs its text in `emit_vs` before the match there compiles.
enum TexGen {
    /// `D3DTSS_TCI_CAMERASPACENORMAL`, mode 1.
    CameraSpaceNormal,
    /// `D3DTSS_TCI_CAMERASPACEPOSITION`, mode 2.
    CameraSpacePosition,
    /// `D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR`, mode 3.
    CameraSpaceReflection,
    /// `D3DTSS_TCI_SPHEREMAP`, mode 4.
    SphereMap,
}

impl TexGen {
    /// The generation mode TCI mode `mode` names; `None` for passthrough and the undefined modes.
    const fn from_tci_mode(mode: u8) -> Option<Self> {
        match mode {
            1 => Some(Self::CameraSpaceNormal),
            2 => Some(Self::CameraSpacePosition),
            3 => Some(Self::CameraSpaceReflection),
            4 => Some(Self::SphereMap),
            _ => None,
        }
    }

    /// The TCI mode nibble the canonical key keeps for this mode.
    const fn tci_mode(self) -> u8 {
        match self {
            Self::CameraSpaceNormal => 1,
            Self::CameraSpacePosition => 2,
            Self::CameraSpaceReflection => 3,
            Self::SphereMap => 4,
        }
    }
}

impl RawCoordinate {
    /// The coordinate's dimension, which the texture transform pads and projects by.
    const fn dim(&self) -> u8 {
        match self {
            Self::Set { dim, .. } => *dim,
            Self::Generated(_) | Self::ZeroNormal => 3,
        }
    }

    /// Whether the coordinate is [`ZERO_COORDINATE`].
    const fn reads_zero(&self) -> bool {
        matches!(self, Self::Set { dim: 0, .. } | Self::ZeroNormal)
    }
}

impl FfVsKey {
    /// Whether the lit vertex reads the specular material power and the view vector `V`.
    ///
    /// Their readers are the half-angle and the power term inside the
    /// per-light block, so they need an active light slot as much as they
    /// need a normal and `D3DRS_SPECULARENABLE`.
    const fn lit_specular(&self) -> bool {
        self.lighting_enabled()
            && self.has_normal()
            && self.specular_enable()
            && self.light_active_mask != 0
    }

    /// The vertex colours the material sources may read, and whether they may read one.
    fn material_color_flags(&self) -> MatColorFlags {
        let mut flags = MatColorFlags::empty();
        flags.set(MatColorFlags::COLOR_VERTEX, self.color_vertex());
        flags.set(MatColorFlags::HAS_COLOR0, self.has_color0());
        flags.set(MatColorFlags::HAS_COLOR1, self.has_color1());
        flags
    }

    /// The raw coordinate stage `stage` writes.
    ///
    /// A pre-transformed vertex has no eye space and passes every mode
    /// through, as an untransformed one passes an undefined mode through.
    fn raw_coordinate(&self, stage: usize) -> RawCoordinate {
        let generated = if self.has_rhw() {
            None
        } else {
            TexGen::from_tci_mode(self.tci_mode(stage))
        };
        match generated {
            Some(TexGen::CameraSpaceNormal) if !self.has_normal() => RawCoordinate::ZeroNormal,
            Some(mode) => RawCoordinate::Generated(mode),
            None => {
                let set = self.tci_set(stage);
                RawCoordinate::Set {
                    set,
                    dim: input_dim(self, u32::from(set)),
                }
            }
        }
    }

    /// The key with every value the emitted vertex function does not read cleared.
    ///
    /// Two states whose keys share a canonical form emit one function, so
    /// they share one shader and one pipeline. Each rule follows a branch of
    /// the emitter, and the readers of the constant sections only lose rows
    /// the function never reads.
    #[must_use]
    pub fn canonical(&self) -> Self {
        let mut key = self.clone();
        key.canonicalize_lighting();
        key.canonicalize_inputs();
        key.canonicalize_coordinates();
        key.canonicalize_fog();
        key
    }

    /// Clear the lighting state an unlit draw, a missing normal or no light leaves unread.
    fn canonicalize_lighting(&mut self) {
        let lit = self.lighting_enabled();
        self.flags
            .set(FfVsFlags::SPECULAR_ENABLE, lit && self.specular_enable());
        let colours = self.material_color_flags();
        let read = |source: u8| {
            if lit && source_reads_vertex_colour(source, colours) {
                source
            } else {
                0
            }
        };
        self.diffuse_source = read(self.diffuse_source);
        self.ambient_source = read(self.ambient_source);
        self.emissive_source = read(self.emissive_source);
        // Without specular lighting the specular colour leaves the material out.
        self.specular_source = if self.specular_enable() {
            read(self.specular_source)
        } else {
            0
        };
        let reads_vertex_colour = [
            self.diffuse_source,
            self.ambient_source,
            self.specular_source,
            self.emissive_source,
        ] != [0; 4];
        self.flags.set(FfVsFlags::COLOR_VERTEX, reads_vertex_colour);
        self.flags.set(
            FfVsFlags::LOCAL_VIEWER,
            self.local_viewer() && self.lit_specular(),
        );
        self.flags.set(
            FfVsFlags::NORMALIZE_NORMALS,
            self.normalize_normals() && reads_eye_normal(self),
        );
    }

    /// Clear the normal, blend and point-scale state the function does not read.
    ///
    /// A pre-transformed vertex is neither lit, generated nor blended, and
    /// has no eye-space distance to scale a point size by. With
    /// blending on, the function declares the weights when the vertex has any,
    /// whatever their count, since the blend mode alone picks the lanes it reads.
    fn canonicalize_inputs(&mut self) {
        if self.has_rhw() {
            self.flags
                .remove(FfVsFlags::HAS_NORMAL | FfVsFlags::POINT_SCALE);
            self.vertex_blend_count = 0;
        }
        if self.vertex_blend_count == 0 {
            self.declared_weights_count = 0;
            self.flags
                .remove(FfVsFlags::DECLARED_INDICES | FfVsFlags::VERTEX_BLEND_INDEXED);
        } else {
            self.declared_weights_count = self.declared_weights_count.min(1);
        }
    }

    /// Key each stage by the coordinate it writes, and each set by whether a stage reads it.
    ///
    /// A stage past `tex_coord_count` writes a zero coordinate. A generated
    /// coordinate reads no set; a pre-transformed vertex passes every mode
    /// through with no transform; an undefined mode passes the set through.
    /// A set the stream lacks reads as zero whichever it is, and a projected
    /// flag no component carries divides by nothing.
    fn canonicalize_coordinates(&mut self) {
        let active = usize::from(self.tex_coord_count).min(8);
        let rhw = self.has_rhw();
        let mut routed = 0u8;
        for stage in 0..8 {
            if stage >= active {
                self.tci[stage] = 0;
                self.tt_flags[stage] = 0;
                continue;
            }
            let mode = self.tci_mode(stage);
            if rhw && matches!(mode, 1..=4) {
                mtld3d_shared::log_once_warn!(target: super::LOG_TARGET,
                    "dxso FF: TCI mode {mode} on XYZRHW stage {stage}: eye space undefined, falling back to passthru"
                );
            } else if mode > 4 {
                mtld3d_shared::log_once_warn!(target: super::LOG_TARGET, "dxso FF: TCI mode {mode} is undefined → passthru");
            }
            let coordinate = self.raw_coordinate(stage);
            let dim = coordinate.dim();
            let flags = if rhw {
                0
            } else {
                canonical_tt_flags(self.tt_flags[stage], dim)
            };
            // The zero normal writes the absent set's text unless a transform
            // pads its third component, which an absent set does not have.
            let absent = coordinate.reads_zero()
                && (dim == 0 || flags == 0)
                && self.input_tex_coord_count <= ABSENT_SET;
            self.tci[stage] = match coordinate {
                _ if absent => tci_entry(0, ABSENT_SET),
                RawCoordinate::Generated(mode) => tci_entry(mode.tci_mode(), 0),
                RawCoordinate::ZeroNormal => tci_entry(1, 0),
                RawCoordinate::Set { set, .. } => {
                    if dim != 0 {
                        routed |= 1 << set;
                    }
                    tci_entry(0, set)
                }
            };
            self.tt_flags[stage] = flags;
        }
        let reflects = (0..active).any(|stage| matches!(self.tci_mode(stage), 3 | 4));
        self.flags
            .set(FfVsFlags::FAR_REFLECTION, self.far_reflection() && reflects);
        for (set, dim) in self.tex_coord_dims.iter_mut().enumerate() {
            if routed & (1 << set) == 0 {
                *dim = 0;
            }
        }
    }

    /// Clear a supplied fog factor the vertex lacks, and the range flag outside computed fog.
    ///
    /// Without a specular colour the supplied factor is the unfogged default,
    /// as it is with fog off, unless a passed-through `FOG0` would take the
    /// fog member that the supplied factor otherwise holds.
    fn canonicalize_fog(&mut self) {
        if self.fog_mode == SUPPLIED_FOG
            && !self.has_color1()
            && !passthrough_carries_fog(self.passthrough)
        {
            self.fog_mode = 0;
        }
        self.flags.set(
            FfVsFlags::RANGE_FOG,
            self.flags.contains(FfVsFlags::RANGE_FOG) && matches!(self.fog_mode, 1..=3),
        );
    }
}

/// A stage's texture-transform flags as the emitter reads them.
///
/// `dim` is the dimension of the stage's raw coordinate, 0 when it reads
/// none. A count outside 2..=4 passes the coordinate through. `COUNT4` keeps
/// all four transformed components whether projected or not, and a
/// passed-through coordinate with no component has no divisor to copy.
fn canonical_tt_flags(flags: u8, dim: u8) -> u8 {
    let count = tt_count(flags);
    let count = if (2..=4).contains(&count) { count } else { 0 };
    let reads_projected = if count == 0 { dim >= 1 } else { count != 4 };
    if tt_projected(flags) && reads_projected {
        count | 0x10
    } else {
        count
    }
}

/// Emit the generalised cross product the FF VS builds its normal matrix from.
///
/// `mtld3d_cross4(u, v, w)` is the 4-vector `x` with `dot(x, t) ==
/// det(float4x4(u, v, w, t))` for every `t` (the columns in that order), so it
/// is orthogonal to `u`, `v` and `w`. Rows of the adjugate of a 4x4 matrix are
/// these products of its columns, which is how the VS gets the upper-left 3x3
/// block of `inverse(WV)` without a matrix inverse (Metal has none).
fn emit_normal_matrix_helpers(out: &mut String) {
    out.push_str("static inline float mtld3d_det3(float3 a, float3 b, float3 c) {\n");
    out.push_str("    return dot(a, cross(b, c));\n");
    out.push_str("}\n\n");
    out.push_str("static inline float4 mtld3d_cross4(float4 u, float4 v, float4 w) {\n");
    out.push_str("    return float4(-mtld3d_det3(u.yzw, v.yzw, w.yzw),\n");
    out.push_str("                   mtld3d_det3(u.xzw, v.xzw, w.xzw),\n");
    out.push_str("                  -mtld3d_det3(u.xyw, v.xyw, w.xyw),\n");
    out.push_str("                   mtld3d_det3(u.xyz, v.xyz, w.xyz));\n");
    out.push_str("}\n\n");
}

/// Emit the MSL of the fixed-function pixel shader for `ps_key` under `variant`.
#[must_use]
pub fn emit_ps_ff(ps_key: &FfPsKey, variant: VariantKey) -> String {
    let mut out = String::new();
    out.push_str("#include <metal_stdlib>\n");
    out.push_str("using namespace metal;\n\n");
    emit_varyings(
        &mut out,
        variant.flags.contains(VariantFlags::FLAT_SHADE),
        0,
        &[],
    );
    if variant.flags.contains(VariantFlags::SRGB_WRITE) {
        super::emit::emit_srgb_write_helper(&mut out);
    }
    emit_ps(&mut out, ps_key, variant);
    out
}

// ── Vertex input ──
// Declare each FVF-derived attribute as float4 at the matching index; Metal
// fills missing lanes per spec (xyz → w=1; xy → z=0,w=1).

fn emit_vertex_in(out: &mut String, vs: &FfVsKey) {
    out.push_str("struct VertexIn {\n");
    // Position: XYZ path is float3-padded (Metal zero-fills w), XYZRHW path
    // needs all four lanes (screen_x, screen_y, z, rhw).
    out.push_str("    float4 v0 [[attribute(0)]];\n");
    // A pre-transformed vertex is neither lit, texgen'd nor blended, so its
    // normal and blend inputs have no reader; a `ps_3_0` reads them through
    // the passthrough inputs below instead.
    if vs.has_normal() && !vs.has_rhw() {
        out.push_str("    float4 v1 [[attribute(1)]];\n");
    }
    if vs.has_color0() {
        out.push_str("    float4 v2 [[attribute(2)]];\n");
    }
    if vs.has_color1() {
        out.push_str("    float4 v3 [[attribute(3)]];\n");
    }
    for i in 0..coordinate_sets(vs) {
        let _ = writeln!(out, "    float4 v{idx} [[attribute({idx})]];", idx = 4 + i);
    }
    // Vertex blending inputs. Only declared when the resolved blend mode
    // will use them — keeps the MTLVertexDescriptor and VertexIn in lock-
    // step with what the game actually wired up.
    if vs.vertex_blend_count > 0 && vs.declared_weights_count > 0 && !vs.has_rhw() {
        out.push_str("    float4 blend_weight [[attribute(12)]];\n");
    }
    // Read as floats whatever the declared type, which Metal converts every
    // vertex format into; `emit_vertex_blend` rounds each lane to an index.
    if vs.vertex_blend_count > 0 && vs.declared_indices() && !vs.has_rhw() {
        out.push_str("    float4 blend_indices [[attribute(13)]];\n");
    }
    // Per-vertex point size (`D3DFVF_PSIZE`), a FLOAT1 the descriptor
    // zero-pads; only `.x` is read.
    if vs.has_psize() {
        out.push_str("    float4 psize [[attribute(14)]];\n");
    }
    write_passthrough_inputs(out, vs.passthrough, FF_PASSTHROUGH_ATTR_BASE);
    out.push_str("};\n\n");
}

/// The input coordinate sets of the vertex stream, at most as many as a key describes.
fn coordinate_sets(vs: &FfVsKey) -> u8 {
    vs.input_tex_coord_count.min(8)
}

/// Declared dimension (1..=4) of the input texcoord set `src`.
///
/// 0 when the set is not present in the vertex stream. Guards against reading
/// a `VertexIn` attribute the vertex declaration never provided.
fn input_dim(vs: &FfVsKey, src: u32) -> u8 {
    if src < u32::from(coordinate_sets(vs)) {
        vs.tex_coord_dims[src as usize]
    } else {
        0
    }
}

/// MSL `float4` expression for the raw vertex texcoord at coord-set `src`.
///
/// Components beyond the declared dimension are forced to 0.0. D3D9 fills
/// unbacked texcoord components with 0 (Metal would fill `.w` with 1.0), so
/// the masking is explicit. Returns the zero coordinate when the set is absent
/// (warned once per site).
fn masked_input_rhs(vs: &FfVsKey, stage: usize, src: u32) -> String {
    let attr = 4 + src;
    match input_dim(vs, src) {
        1 => format!("float4(in.v{attr}.x, 0.0, 0.0, 0.0)"),
        2 => format!("float4(in.v{attr}.xy, 0.0, 0.0)"),
        3 => format!("float4(in.v{attr}.xyz, 0.0)"),
        4 => format!("in.v{attr}"),
        _ => {
            mtld3d_shared::log_once_warn!(target: super::LOG_TARGET,
                "dxso FF: stage {stage} passthru coord-set {src} not in vertex stream (input_tex_coord_count={}) → float4(0)",
                vs.input_tex_coord_count
            );
            ZERO_COORDINATE.to_string()
        }
    }
}

fn emit_varyings(out: &mut String, flat: bool, clip_planes: u8, extras: &[Semantic]) {
    out.push_str("struct Varyings {\n");
    // Must match `dxso::emit::emit_varyings` byte-for-byte — see the
    // invariance comment there. Analog of an `Invariant` decoration on
    // a SPIR-V `gl_Position` output.
    out.push_str("    float4 position [[position, invariant]];\n");
    // Secondary POSITION user varying — must match `dxso::emit::emit_varyings`
    // at the same declaration index (bare positional varying) for FF↔
    // programmable stage-in linkage. The FF VS never writes it.
    out.push_str("    float4 position1;\n");
    // Sixteen slots, matching `dxso::emit::emit_varyings`.
    for i in 0..16 {
        let _ = writeln!(out, "    float4 texcoord{i};");
    }
    // `[[flat]]` (D3DSHADE_FLAT) on the PS struct only — matches
    // `dxso::emit::emit_varyings`; the qualifier is ignored on VS output, and
    // `flat` is false for the FF VS, so field-index stage-in linkage holds.
    let q = if flat { " [[flat]]" } else { "" };
    for i in 0..2 {
        let _ = writeln!(out, "    float4 color{i}{q};");
    }
    // Fog factor carried in .x (1.0 = unfogged pixel, 0.0 = fog color).
    // Always declared so VS and PS agree on the layout regardless of fog key.
    out.push_str("    float4 fog;\n");
    // NDC depth (`clip.z / clip.w`) for the table-fog Z source, interpolated
    // like the rasterizer's own depth. Deliberately NOT `in.position.z`:
    // Metal folds the encoder `setDepthBias` into the fragment `[[position]]`
    // depth (scaled to float-buffer ulps), while D3D9 pixel fog wants the
    // RAW `D3DRS_DEPTHBIAS` added to the unbiased depth.
    // Matches `dxso::emit::emit_varyings` byte-for-byte.
    out.push_str("    float fog_z [[center_no_perspective]];\n");
    // Match `dxso::emit::emit_varyings` — a programmable VS that writes
    // oPts / dcl_psize must link to an FF PS, and vice versa, so the
    // layout has to stay identical.
    out.push_str("    float point_size [[point_size]];\n");
    // The extra semantics a pre-transformed draw passes through, one member
    // each, named as `dxso::emit::emit_varyings` names them; the FF PS reads
    // none and declares none.
    write_extra_members(out, extras);
    // VS-only: see `dxso::emit::emit_varyings`.
    if clip_planes > 0 {
        let _ = writeln!(
            out,
            "    float clip_distance [[clip_distance]] [{clip_planes}];"
        );
    }
    out.push_str("};\n\n");
}

/// Emit `out.point_size` from the per-vertex or render-state size.
///
/// `D3DFVF_PSIZE` wins over `D3DRS_POINTSIZE`. With `scale` (the
/// `D3DRS_POINTSCALEENABLE` key bit), the D3D9 attenuation applies:
/// `S = Vh * Si / sqrt(A + B * De + C * De^2)` with `De` the eye-space
/// distance of the vertex and `Vh` the viewport height. The attenuation
/// denominator is floored at zero so a degenerate factor set clamps to
/// `POINTSIZE_MAX` instead of producing a NaN size. `POINTSIZE_MIN/MAX`
/// clamp the result either way. Needs `pos_view` in scope when `scale`.
///
/// Every size in the expression is a D3D9 length, i.e. logical pixels: the
/// vertex and render-state sizes, the clamp range, and `Vh`, which is why the
/// viewport height the half-pixel fixup carries as `-1 / Vh` (in the bound
/// target's own space) is divided back by `pos_fixup.w`. Only the clamped
/// result converts, once, to the render pixels `[[point_size]]` is measured
/// in, so `render.scale` moves a point's diameter with the rest of the frame
/// instead of leaving it at its logical size.
fn emit_point_size(out: &mut String, vs: &FfVsKey, scale: bool) {
    if vs.has_psize() {
        out.push_str("    float psize = in.psize.x;\n");
    } else {
        out.push_str("    float psize = vs_draw.point.x;\n");
    }
    if scale {
        out.push_str("    float de = length(pos_view.xyz);\n");
        out.push_str(
            "    psize *= ((-1.0 / pos_fixup.y) / pos_fixup.w) / sqrt(max(vs_draw.point_scale.x + vs_draw.point_scale.y * de + vs_draw.point_scale.z * de * de, 0.0));\n",
        );
    }
    out.push_str(
        "    out.point_size = clamp(psize, vs_draw.point.y, vs_draw.point.z) * pos_fixup.w;\n",
    );
}

/// Emit the vertex-blending block that computes `pos_view` and, when `needs_normal`, `n_blend`.
///
/// Sourced from the per-bone pre-multiplied
/// `transpose(world_palette[i] × view)` matrices packed at
/// `vs_c[FF_VS_PALETTE_BASE_ROW + bone*4 ..][..4]` by `ff_state::build_vs_constants`.
///
/// Position formula (K = `vertex_blend_count`):
///
/// ```text
///   pos_view = Σ_{i=0..K-1} w[i] · M[idx[i]] · pos + (1 − Σ w[i]) · M[idx[K-1]] · pos
/// ```
///
/// Normal uses the top-3x3 of the same per-bone matrix. D3D9 takes the
/// inverse transpose of each, which is the same for a rotation and costs GPU
/// time in every blended vertex.
///
/// Index source:
/// - Indexed mode (`vertex_blend_indexed = true`): `idx[i] = in.blend_indices[i]`,
///   rounded to the nearest integer and clamped to
///   [`MAX_VERTEX_BLEND_MATRIX_INDEX`]. The lanes arrive as floats from any
///   declared type: a `UBYTE4` index is its byte value, as is a `D3DCOLOR`
///   one, which the descriptor feeds as bytes in memory order, and a `FLOAT`
///   index is its own value. D3D9 leaves a `BLENDINDICES` value above
///   `MaxVertexBlendMatrixIndex` undefined, and the palette only reaches that
///   far, so the clamp is what keeps the read inside the bound constant
///   block, and every in-range index is unchanged.
/// - Sequential mode: `idx[i] = i` (matrices come from `world_palette[0..K]`),
///   already inside the cap since K is at most `D3DVBF_3WEIGHTS + 1`.
///
/// Special case K=1 with `vertex_blend_indexed = true` (`D3DVBF_0WEIGHTS`):
/// no explicit weights, single matrix at `in.blend_indices[0]` with weight 1.
///
/// `needs_normal` is the caller's predicate over the readers of `n_blend`,
/// the eye normal and the texgen normal: a vertex normal alone does not mean
/// the blended normal is read.
fn emit_vertex_blend(out: &mut String, vs: &FfVsKey, needs_normal: bool) {
    debug_assert!(vs.vertex_blend_count > 0);
    let k = vs.vertex_blend_count as usize;
    let indexed = vs.vertex_blend_indexed();
    out.push_str("    float4 pos_view = float4(0.0);\n");
    if needs_normal {
        out.push_str("    float3 n_blend = float3(0.0);\n");
    }

    // D3DVBF_0WEIGHTS indexed-only path: K=1, weight = 1.0, single matrix.
    if k == 1 && indexed {
        out.push_str("    {\n");
        let _ = writeln!(
            out,
            "        uint idx = uint(clamp(rint(in.blend_indices[0]), 0.0, {MAX_VERTEX_BLEND_MATRIX_INDEX}.0));"
        );
        let _ = writeln!(
            out,
            "        constant float4 *m = vs_c + {FF_VS_PALETTE_BASE_ROW} + idx * 4u;"
        );
        out.push_str(
            "        pos_view = float4(dot(pos, m[0]), dot(pos, m[1]), dot(pos, m[2]), dot(pos, m[3]));\n",
        );
        if needs_normal {
            out.push_str("        n_blend = float3(dot(in.v1.xyz, m[0].xyz), dot(in.v1.xyz, m[1].xyz), dot(in.v1.xyz, m[2].xyz));\n");
        }
        out.push_str("    }\n");
        return;
    }

    // Normal mode (D3DVBF_kWEIGHTS): K = (k-1) explicit weights + 1 implicit.
    // K==1 here means no explicit weights — implicit single-bone (rare via
    // sequential mode; weight collapses to 1.0).
    let explicit = k.saturating_sub(1);
    out.push_str("    float weight_sum = 0.0;\n");
    for i in 0..explicit {
        out.push_str("    {\n");
        let _ = writeln!(out, "        float w = in.blend_weight[{i}];");
        if indexed {
            let _ = writeln!(
                out,
                "        uint idx = uint(clamp(rint(in.blend_indices[{i}]), 0.0, {MAX_VERTEX_BLEND_MATRIX_INDEX}.0));"
            );
        } else {
            let _ = writeln!(out, "        uint idx = {i}u;");
        }
        let _ = writeln!(
            out,
            "        constant float4 *m = vs_c + {FF_VS_PALETTE_BASE_ROW} + idx * 4u;"
        );
        out.push_str(
            "        pos_view += w * float4(dot(pos, m[0]), dot(pos, m[1]), dot(pos, m[2]), dot(pos, m[3]));\n",
        );
        if needs_normal {
            out.push_str("        n_blend += w * float3(dot(in.v1.xyz, m[0].xyz), dot(in.v1.xyz, m[1].xyz), dot(in.v1.xyz, m[2].xyz));\n");
        }
        out.push_str("        weight_sum += w;\n");
        out.push_str("    }\n");
    }
    // Implicit last-weight contribution.
    out.push_str("    {\n");
    out.push_str("        float w = 1.0 - weight_sum;\n");
    let last = explicit;
    if indexed {
        let _ = writeln!(
            out,
            "        uint idx = uint(clamp(rint(in.blend_indices[{last}]), 0.0, {MAX_VERTEX_BLEND_MATRIX_INDEX}.0));"
        );
    } else {
        let _ = writeln!(out, "        uint idx = {last}u;");
    }
    // The implicit last-weight contribution reads the same palette base as
    // the explicit-weight loop and the K=1 indexed path.
    let _ = writeln!(
        out,
        "        constant float4 *m = vs_c + {FF_VS_PALETTE_BASE_ROW} + idx * 4u;"
    );
    out.push_str(
        "        pos_view += w * float4(dot(pos, m[0]), dot(pos, m[1]), dot(pos, m[2]), dot(pos, m[3]));\n",
    );
    if needs_normal {
        out.push_str("        n_blend += w * float3(dot(in.v1.xyz, m[0].xyz), dot(in.v1.xyz, m[1].xyz), dot(in.v1.xyz, m[2].xyz));\n");
    }
    out.push_str("    }\n");
}

// ── VS ──
// Constant buffer layout (float4 rows at `vs_c[i]`):
//   [0..3]    transpose(WorldView) full 4 rows — clip-position step 1
//                                              (full row dot), plus
//                                              eye-space normal (.xyz lanes
//                                              of rows 0..2), eye-space
//                                              position (full 4-component
//                                              dot of rows 0..2), and
//                                              eye-space Z (row 2) for fog.
//   [4..7]    transpose(Projection) — clip-position step 2 (Proj·(WV·pos)).
//                                     Two-step decomposition is load-bearing:
//                                     pre-multiplying WVP CPU-side produces
//                                     a different FP-rounding shape than
//                                     any programmable shader, causing
//                                     FF↔programmable z-fight on AMD-Mac.
//   [8]       fog params: (fogStart, fogEnd, fogDensity, 0). Kept low in the
//             layout so enabling fog on an otherwise-light draw does not force
//             uploading rows 9..53. Read only when `fog_mode != 0`;
//             zero-filled otherwise.
//   [9]       global ambient RGBA
//   [10]      material.diffuse RGBA
//   [11]      material.ambient RGBA
//   [12]      material.specular RGBA
//   [13]      material.emissive RGBA
//   [14]      material.power in .x (.yzw unused)
//   [15..62]  per-light × 8 slots, 6 float4s each (light i at base 15+i*6):
//     +0  position.xyz, light_type (.w; 0 = disabled)
//     +1  direction.xyz (eye space, normalized), spot falloff (.w)
//     +2  diffuse.rgb, specular alpha (.w)
//     +3  ambient.rgb, spot_offset (.w)
//     +4  attenuation0/1/2 (.xyz), range (.w)
//     +5  specular.rgb, spot_scale (.w)
//   [63..94]  per-stage texture-transform matrices (8 stages × 4 rows each)
//             stored as `transpose(D3DTS_TEXTUREn)` so the VS applies them
//             via `dot(tc, vs_c[63+stage*4 + i])`. Reserved even when
//             `tt_flags[stage] == 0`; the VS only reads slots it needs.
//
// XYZRHW path — the transform constants are unused; the *same* slot 0 holds
// `(viewport_width, viewport_height, 0, 0)` instead. The VS skips lighting
// because D3D9 disables per-vertex lighting for XYZRHW regardless of the
// D3DRS_LIGHTING state, and bypasses vertex fog for the same reason.
//
// The encoder-side builder in `windows/d3d9/src/ff_state.rs` packs this layout;
// changes here must stay in sync.
fn emit_vs(out: &mut String, vs: &FfVsKey) {
    let _ = writeln!(out, "vertex Varyings {}(", super::VS_ENTRY);
    out.push_str("    VertexIn in [[stage_in]],\n");
    let _ = writeln!(
        out,
        "    constant float4 *vs_c [[buffer({VS_FLOAT_CONST_SLOT})]],"
    );
    // Half-pixel rasterization fixup uniform:
    // `(1/vp_w, -1/vp_h, depth_clamp, render_scale)`, supplied per-draw by
    // the encoder from the live viewport. Read by the transformed-position
    // epilogue below (the XYZRHW branch folds the same offset into
    // `ndc_x`/`ndc_y` directly) and by the point-size epilogue, which uses
    // `.w` to convert a logical length to render pixels. The uniform slots
    // sit above the sixteen vertex-stream slots, so no app stream can
    // collide with them.
    let _ = writeln!(
        out,
        "    constant PosFixup &pos_fixup [[buffer({VS_POS_FIXUP_SLOT})]],"
    );
    // Per-draw point state (`crate::vs_draw`): `D3DRS_POINTSIZE` for a
    // layout without PSIZE, the `POINTSIZE_MIN/MAX` clamp, and the
    // `POINTSCALE_A/B/C` attenuation factors.
    let _ = writeln!(
        out,
        "    constant VsDraw &vs_draw [[buffer({VS_DRAW_SLOT})]]"
    );
    out.push_str(") {\n");
    out.push_str("    Varyings out;\n");

    if vs.has_rhw() {
        // Pre-transformed screen-space vertices: `(in.v0.x, in.v0.y)` are
        // pixel coordinates in render-target space. Metal's `setViewport`
        // maps NDC back to the viewport's pixel rect, so the VS must
        // subtract the viewport origin before normalizing — otherwise an
        // XYZRHW vertex at RT pixel (100, 100) with viewport origin
        // (0, 200) ends up at RT pixel (100, −100+200) instead of
        // (100, 100). `vs_c[0] = (vp_w, vp_h, vp_x, vp_y)` from
        // `ff_state::build_vs_constants`. Y is flipped (D3D9 top-down →
        // Metal bottom-up NDC). `in.v0.w` is the reciprocal of the
        // homogeneous w from the original transform; clip space wants us
        // to undo it so perspective-correct interpolation behaves
        // (multiply all lanes by w so `pos / pos.w` lands back in NDC).
        //
        // Half-pixel rasterization fixup: D3D9's window→NDC mapping is shifted
        // half a pixel from Metal's, so on-boundary geometry lands one pixel
        // up-left of the D3D9 reference. Add
        // half a pixel right (`+ 1/vp_w` in NDC) and down (`- 1/vp_h` in NDC,
        // since Metal NDC is +y-up so framebuffer-down is −y). Half a pixel is
        // `1/vp` in NDC because NDC spans 2.0 across `vp` pixels. Applied to
        // `ndc_x`/`ndc_y` before the `* w` so the offset survives the divide.
        out.push_str("    float2 vp = vs_c[0].xy;\n");
        out.push_str("    float2 vp_origin = vs_c[0].zw;\n");
        out.push_str("    float rhw = in.v0.w;\n");
        out.push_str("    float w = 1.0 / max(rhw, 1e-30);\n");
        out.push_str(
            "    float ndc_x = ((in.v0.x - vp_origin.x) / vp.x) * 2.0 - 1.0 + 1.0 / vp.x;\n",
        );
        out.push_str(
            "    float ndc_y = 1.0 - ((in.v0.y - vp_origin.y) / vp.y) * 2.0 - 1.0 / vp.y;\n",
        );
        out.push_str("    out.position = float4(ndc_x * w, ndc_y * w, in.v0.z * w, w);\n");
        // Pre-transformed points take their size as given (per vertex or from
        // the render state) and skip the eye-distance scale, which has no
        // eye space to measure in.
        emit_point_size(out, vs, false);

        if vs.has_color0() {
            out.push_str("    out.color0 = in.v2;\n");
        } else {
            out.push_str("    out.color0 = float4(1.0);\n");
        }
        // Pre-transformed geometry carries its specular (oD1) in the
        // COLOR1 attribute; pass it through for the PS specular add /
        // D3DTA_SPECULAR consumers.
        if vs.has_color1() {
            out.push_str("    out.color1 = in.v3;\n");
        } else {
            out.push_str("    out.color1 = float4(0.0);\n");
        }

        // XYZRHW (pre-transformed) geometry bypasses the texture-coordinate
        // transform entirely: D3D9 passes the declared texcoord components
        // straight through with the standard `.w = 1.0` fill, ignoring
        // D3DTSS_TEXTURETRANSFORMFLAGS and D3DTSS_TEXCOORDINDEX texgen modes
        // (eye-space `n` / `posEye` are undefined for pre-transformed verts).
        // We still honour the coord-set selector so a stage reading a
        // non-default set picks the right attribute.
        for i in 0..vs.tex_coord_count as usize {
            let src = u32::from(vs.tci_set(i));
            let n = input_dim(vs, src);
            let raw = masked_input_rhs(vs, i, src);
            if (1..4).contains(&n) {
                // FLOATn (n<4): pre-transformed texcoords fill `.w` with 1.0.
                let _ = writeln!(out, "    out.texcoord{i} = float4(({raw}).xyz, 1.0);");
            } else {
                let _ = writeln!(out, "    out.texcoord{i} = {raw};");
            }
        }
        for i in vs.tex_coord_count as usize..8 {
            let _ = writeln!(out, "    out.texcoord{i} = float4(0.0);");
        }

        // XYZRHW bypasses vertex fog COMPUTATION, but D3D9 still fogs
        // pre-transformed geometry from the specular (COLOR1) alpha when table
        // mode is NONE (fog_mode 4). The PS reads out.fog.x as the fog factor.
        let is_supplied = vs.fog_mode == SUPPLIED_FOG;
        if is_supplied && vs.has_color1() {
            out.push_str("    out.fog = float4(in.v3.w, 0.0, 0.0, 0.0);\n");
        } else {
            out.push_str("    out.fog = float4(1.0);\n");
        }
        // Every other element a `ps_3_0` reads by semantic, straight from the
        // declaration. A `FOG0` element replaces the fog varying only when
        // the specular alpha is not the vertex fog factor: under fog mode 4
        // the FF PS reads the factor there, and the key cannot tell whether
        // a `ps_3_0`, which owns its fog, is bound instead.
        write_passthrough_outputs(out, vs.passthrough, !is_supplied);
        // NDC depth for the table-fog Z source (see the Varyings decl). The
        // clip-space round trip (`z*w / w`) keeps the FP rounding shape the
        // rasterizer's own depth uses.
        out.push_str("    out.fog_z = out.position.z / out.position.w;\n");
        // `D3DRS_DEPTHBIAS`, after `fog_z` (the table-fog source adds the raw
        // bias itself) and ahead of the clamp below.
        out.push_str(super::emit::POS_FIXUP_DEPTH_BIAS_MSL);

        // Depth-clamp for pre-transformed geometry with the depth test
        // inactive: D3D9 does not z-clip an
        // XYZRHW draw when no depth test can reject it, so out-of-[0,1] z
        // must survive to the raster stage. Clamped here in clip space
        // instead of via `MTLDepthClipMode::Clamp` because the hosted
        // runner's paravirtual GPU clips regardless under Metal's validation
        // layer, which the e2e and conformance legs run (the `Paravirtual:
        // depth clip mode clamp` rows of `.github/workflows/probe-metal.yml`),
        // failing zenable_test; a VS-side clamp behaves identically
        // everywhere at one clamp per RHW vertex: z is unused
        // downstream in this variant (depth test inactive means no depth
        // write either), and the table-fog Z source above reads the
        // unclamped value. `pos_fixup.z != 0` selects it per-draw — the
        // predicate lives in `draw.rs` (depth test active keeps clipping;
        // both conjuncts are load-bearing, see zenable_test's second half
        // and depth_clamp_test).
        out.push_str(
            "    if (pos_fixup.z != 0.0) { out.position.z = clamp(out.position.z, 0.0, out.position.w); }\n",
        );

        out.push_str("    return out;\n");
        out.push_str("}\n");
        return;
    }

    // Eye-space locals and the vertex-blend normal, each stated as the
    // emitter's own branch structure rather than resting on the key builder,
    // and each declared only where something reads it. Declared anywhere
    // else it is a local nothing reads, which Metal's compiler warns about.
    //
    // The eye-space normal `n` is one value for lighting and texgen alike
    // (`reads_eye_normal` names its readers); without a vertex normal the
    // emitter takes a normal-less arm.
    let active = vs.tex_coord_count as usize;
    let needs_normal = reads_eye_normal(vs);
    let lit_specular = vs.lit_specular();
    // The eye-space position: texgen reads it for CAMERASPACEPOSITION,
    // CAMERASPACEREFLECTIONVECTOR and SPHEREMAP. Lighting reads it for the
    // vertex-to-light vector of a POINT or SPOT slot and for the
    // local-viewer `V`.
    let texgen_reads_pos_eye = (0..active).any(|stage| matches!(vs.tci_mode(stage), 2..=4));
    let lit_reads_pos_eye = (vs.lighting_enabled()
        && (vs.light_active_mask & !vs.light_directional_mask) != 0)
        || (lit_specular && vs.local_viewer());
    let needs_pos_eye = texgen_reads_pos_eye || lit_reads_pos_eye;
    let blended = vs.vertex_blend_count > 0;

    // Clip-space position via two-step `Proj · (WV · pos)`. The
    // two-step decomposition is load-bearing for FF↔programmable z
    // parity at the math level: pre-multiplying WVP CPU-side and
    // emitting one matmul produces a different FP-rounding shape than
    // any programmable shader. Plain MSL `dot()`, since Apple Silicon has
    // hardware dot-product. Cross-shader bit-invariance is not the
    // goal: z parity between different shaders is not guaranteed, and the
    // only depth bias is the one the application's render states set;
    // `[[position, invariant]]` + `setPreserveInvariance(true)` on the
    // VS compile keep the clip-space position identical when the same
    // vertex shader runs in different pipelines (a depth prepass and an
    // EQUAL-tested pass, or one VS paired with different pixel shaders),
    // which multipass rendering relies on.
    out.push_str("    float4 pos = float4(in.v0.xyz, 1.0);\n");
    if blended {
        // The accumulation that feeds `n_blend` costs a multiply-add per
        // bone, so it runs only for a shader that reads the eye normal.
        emit_vertex_blend(out, vs, needs_normal);
    } else {
        out.push_str(
            "    float4 pos_view = float4(dot(pos, vs_c[0]), dot(pos, vs_c[1]), dot(pos, vs_c[2]), dot(pos, vs_c[3]));\n",
        );
    }
    out.push_str(
        "    out.position = float4(dot(pos_view, vs_c[4]), dot(pos_view, vs_c[5]), dot(pos_view, vs_c[6]), dot(pos_view, vs_c[7]));\n",
    );
    // Half-pixel rasterization fixup: shift the clip-space position half a
    // pixel right (+x) and down (−y in Metal's +y-up NDC) so on-boundary
    // geometry matches the D3D9 reference.
    // `pos_fixup.xy = (1/vp_w, -1/vp_h)`; scale by `.w` so the offset holds
    // after the perspective divide.
    out.push_str("    out.position.x += pos_fixup.x * out.position.w;\n");
    out.push_str("    out.position.y += pos_fixup.y * out.position.w;\n");
    emit_point_size(out, vs, vs.point_scale());
    // User clip planes are world-space for the fixed-function pipeline.
    // The shader only has the eye-space position (WV is pre-multiplied on
    // the CPU), so it walks back through the inverse view the VsDraw
    // uniform carries (rows = columns of inverse(view), same convention
    // as the `vs_c` matrices) and emits one clip distance per enabled
    // plane; Metal discards fragments where any lane is negative.
    if vs.clip_plane_count > 0 {
        out.push_str(
            "    float4 world_pos = float4(dot(pos_view, vs_draw.inv_view[0]), dot(pos_view, vs_draw.inv_view[1]), dot(pos_view, vs_draw.inv_view[2]), dot(pos_view, vs_draw.inv_view[3]));\n",
        );
        for i in 0..vs.clip_plane_count {
            let _ = writeln!(
                out,
                "    out.clip_distance[{i}] = dot(world_pos, vs_draw.clip[{i}]);"
            );
        }
    }

    // The eye-space normal, shared by lighting and texgen. A blended vertex
    // takes the weighted sum of its bones' normals, which `emit_vertex_blend`
    // accumulated through the 3x3 block of each palette x view matrix. A
    // single matrix takes the D3D9 normal matrix, the upper-left 3x3 block
    // of inverse(WV). For an affine WV that is the inverse of its own 3x3
    // block, so a pure rotation R gives R·n (the direction the position
    // transform gives), a uniform scale s gives R·n / s, and shear is
    // handled. The block is taken from the FULL 4x4 inverse because a
    // projective WV (a non-trivial fourth column) changes it; `vs_c[0..3]`
    // are the columns of WV (the rows of transpose(WV)), and row i of
    // adj(WV) is the generalised cross product of the other three columns,
    // with the sign of the cyclic permutation that brings column i to the
    // front. Computed inline to avoid a separate constant slot. A singular
    // WV has no inverse and is used unchanged, where D3D9 leaves the normal
    // unchanged. D3D9 renormalizes only when D3DRS_NORMALIZENORMALS is
    // set, lit or not, so a non-unit normal otherwise scales the lighting
    // and the generated coordinates.
    if needs_normal {
        if blended {
            out.push_str("    float3 n = n_blend;\n");
        } else {
            out.push_str("    float4 nadj0 = -mtld3d_cross4(vs_c[1], vs_c[2], vs_c[3]);\n");
            out.push_str("    float4 nadj1 = mtld3d_cross4(vs_c[2], vs_c[3], vs_c[0]);\n");
            out.push_str("    float4 nadj2 = -mtld3d_cross4(vs_c[3], vs_c[0], vs_c[1]);\n");
            out.push_str("    float nwvdet = dot(nadj0, vs_c[0]);\n");
            out.push_str("    float3 n = (abs(nwvdet) > 1e-12)\n");
            out.push_str("        ? float3(dot(nadj0.xyz, in.v1.xyz), dot(nadj1.xyz, in.v1.xyz), dot(nadj2.xyz, in.v1.xyz)) / nwvdet\n");
            out.push_str("        : float3(dot(float3(vs_c[0].x, vs_c[1].x, vs_c[2].x), in.v1.xyz), dot(float3(vs_c[0].y, vs_c[1].y, vs_c[2].y), in.v1.xyz), dot(float3(vs_c[0].z, vs_c[1].z, vs_c[2].z), in.v1.xyz));\n");
        }
        if vs.normalize_normals() {
            out.push_str("    n = normalize(n);\n");
        }
    }
    // TCI pre-scan: a stage that reads the eye-space position with lighting
    // off has no lighting branch to declare it, so it is declared here
    // instead. The lighting branch owns it whenever lighting is enabled and
    // something reads it.
    if needs_pos_eye && !vs.lighting_enabled() {
        if blended {
            out.push_str("    float3 posEye = pos_view.xyz;\n");
        } else {
            out.push_str("    float3 posEye = float3(dot(pos, vs_c[0]), dot(pos, vs_c[1]), dot(pos, vs_c[2]));\n");
        }
    }

    // Diffuse / specular color.
    if vs.lighting_enabled() {
        // Ambient and emissive contributions are normal-independent, so FF
        // lighting still runs without a vertex normal — D3D9 zeroes only the
        // per-light N·L diffuse/specular terms. `has_n` gates the normal-only
        // math; everything else (material resolution, emissive, global and
        // per-light ambient) applies regardless.
        let has_n = vs.has_normal();
        let mat_flags = vs.material_color_flags();
        let mat_diffuse = resolve_mat(vs.diffuse_source, 10, mat_flags);
        let mat_ambient = resolve_mat(vs.ambient_source, 11, mat_flags);
        let mat_specular = resolve_mat(vs.specular_source, 12, mat_flags);
        let mat_emissive = resolve_mat(vs.emissive_source, 13, mat_flags);
        if blended {
            // Blended-WV path: `pos_view` is accumulated in
            // `emit_vertex_blend` from the per-bone palette × view matrices.
            if needs_pos_eye {
                out.push_str("    float3 posEye = pos_view.xyz;\n");
            }
        } else {
            // Single-WV path: eye-space position (needs only `pos`) for
            // point-light vectors and the local viewer. `vs_c[0..2]` hold full
            // rows of transpose(WV) including translation.
            if needs_pos_eye {
                out.push_str("    float3 posEye = float3(dot(pos, vs_c[0]), dot(pos, vs_c[1]), dot(pos, vs_c[2]));\n");
            }
        }
        if lit_specular {
            out.push_str("    float mat_power = vs_c[14].x;\n");
            if vs.local_viewer() {
                // Local viewer: per-vertex direction to the eye (the eye
                // sits at the origin of eye space).
                out.push_str("    float3 V = normalize(-posEye);\n");
            } else {
                // Infinite viewer: constant view vector along the view
                // axis (LH eye space looks down +z, so toward the eye
                // is -z).
                out.push_str("    float3 V = float3(0.0, 0.0, -1.0);\n");
            }
        }
        let _ = writeln!(
            out,
            "    float4 diffuseAccum = {mat_emissive} + vs_c[9] * {mat_ambient};"
        );
        if vs.specular_enable() {
            out.push_str("    float4 specAccum = float4(0.0);\n");
        }
        // Walk active light slots via the bitmask (1 bit per slot, MSB→LSB
        // order is irrelevant since each iteration emits an independent
        // accumulation block). The per-light DIRECTIONAL/SPOT/POINT branch
        // reads the two type masks; a slot with neither bit is POINT.
        let mut active = vs.light_active_mask;
        while active != 0 {
            let i = active.trailing_zeros() as usize;
            active &= active - 1;
            let base = 15 + i * 6;
            let is_directional = (vs.light_directional_mask & (1u8 << i)) != 0;
            let is_spot = (vs.light_spot_mask & (1u8 << i)) != 0;
            // The unit light vector feeds the diffuse N.L term and the
            // specular half-angle, neither of which a normal-less vertex
            // computes, and the spot cone factor, which only the POINT / SPOT
            // branch emits. Declared anywhere else it is a local nothing
            // reads, which Metal's compiler warns about once per light.
            let needs_light_vector = has_n || (is_spot && !is_directional);
            let _ = writeln!(out, "    {{");
            if is_directional {
                // DIRECTIONAL — constant direction, no attenuation.
                if needs_light_vector {
                    let _ = writeln!(out, "        float3 L = -vs_c[{b}].xyz;", b = base + 1);
                }
                out.push_str("        float atten = 1.0;\n");
            } else {
                // POINT / SPOT — eye-space vector from vertex to light.
                let _ = writeln!(out, "        float3 toL = vs_c[{base}].xyz - posEye;");
                out.push_str("        float dist = length(toL);\n");
                if needs_light_vector {
                    out.push_str("        float3 L = toL / max(dist, 1e-30);\n");
                }
                // Attenuation: 1 / (a0 + a1*d + a2*d²). Clamp to zero when
                // beyond range (.w of the attenuation slot) per D3D9 spec —
                // `step(dist, range)` is 1.0 when dist <= range, else 0.
                let _ = writeln!(out, "        float4 atten_k = vs_c[{b}];", b = base + 4);
                out.push_str(
                    "        float atten = 1.0 / max(atten_k.x + atten_k.y * dist + atten_k.z * dist * dist, 1e-30);\n",
                );
                out.push_str("        atten *= step(dist, atten_k.w);\n");
                if is_spot {
                    // Spot cone factor: rho is the cosine of the angle
                    // between the light→vertex ray and the spot axis;
                    // saturate(rho·scale + offset) is 1 inside theta, 0
                    // outside phi, the penumbra fraction between (scale /
                    // offset are precomputed at pack time on the specular /
                    // ambient rows' .w; falloff rides the direction row's
                    // .w).
                    let _ = writeln!(
                        out,
                        "        float rho = dot(-L, vs_c[{b1}].xyz);",
                        b1 = base + 1
                    );
                    let _ = writeln!(
                        out,
                        "        atten *= pow(saturate(rho * vs_c[{b5}].w + vs_c[{b3}].w), vs_c[{b1}].w);",
                        b5 = base + 5,
                        b3 = base + 3,
                        b1 = base + 1
                    );
                }
            }
            // The diffuse N·L term needs the surface normal; a normal-less
            // vertex contributes no diffuse/specular light (D3D9 behaviour). The
            // per-light ambient term below is normal-independent and always
            // applies, both modulated by attenuation.
            if has_n {
                // Clamp to [0,1]: the eye normal is now un-renormalized (unless
                // D3DRS_NORMALIZENORMALS), so a magnitude > 1 can push the dot
                // past 1. D3D9 limits only the sum of the lights there.
                out.push_str("        float ndotl = clamp(dot(n, L), 0.0, 1.0);\n");
                let _ = writeln!(
                    out,
                    "        diffuseAccum += atten * ndotl * (vs_c[{d}] * {mat_diffuse});",
                    d = base + 2
                );
            }
            let _ = writeln!(
                out,
                "        diffuseAccum += atten * (vs_c[{a}] * {mat_ambient});",
                a = base + 3
            );
            if has_n && vs.specular_enable() {
                // Blinn-Phong specular: H = normalize(L + V), NdotH = max(0, n·H),
                // specFactor = NdotH^power, zero when either N·L or N·H is not
                // positive: a power of zero would otherwise raise a zero N·H
                // to one and light a surface turned away from the viewer. The light's
                // specular colour is the RGB of its specular row and the alpha
                // its diffuse row carries in `.w`; the material specular weights
                // the sum after the loop, all four channels.
                out.push_str("        float3 H = normalize(L + V);\n");
                out.push_str("        float ndoth = max(0.0, dot(n, H));\n");
                out.push_str(
                    "        float specFactor = (ndotl > 0.0 && ndoth > 0.0) ? pow(ndoth, mat_power) : 0.0;\n",
                );
                let _ = writeln!(
                    out,
                    "        specAccum += atten * specFactor * float4(vs_c[{s}].rgb, vs_c[{d}].w);",
                    s = base + 5,
                    d = base + 2
                );
            }
            let _ = writeln!(out, "    }}");
        }
        // The lit alpha is the material diffuse alpha, clamped like the colour.
        let _ = writeln!(
            out,
            "    out.color0 = saturate(float4(diffuseAccum.rgb, {mat_diffuse}.a));"
        );
        if vs.specular_enable() {
            let _ = writeln!(
                out,
                "    out.color1 = saturate(specAccum * {mat_specular});"
            );
        } else if vs.has_color1() {
            // With specular lighting off, oD1 is the vertex specular colour,
            // as on the unlit path.
            out.push_str("    out.color1 = in.v3;\n");
        } else {
            out.push_str("    out.color1 = float4(0.0);\n");
        }
    } else {
        if vs.has_color0() {
            out.push_str("    out.color0 = in.v2;\n");
        } else {
            // A missing DIFFUSE stream reads opaque white in FF — the
            // same default the XYZRHW branch uses. Material diffuse is
            // NOT the unlit fallback.
            out.push_str("    out.color0 = float4(1.0);\n");
        }
        // Unlit oD1 is the vertex COLOR1 attribute (specular) when declared.
        if vs.has_color1() {
            out.push_str("    out.color1 = in.v3;\n");
        } else {
            out.push_str("    out.color1 = float4(0.0);\n");
        }
    }

    // Per-stage texcoord emission — the D3D9 fixed-function texture-coordinate
    // transform. The TCI mode picks the raw source coordinate; D3DTTFF then
    // optionally multiplies it by the per-stage texture matrix at
    // `vs_c[63 + i*4]` (pre-transposed) and selects how many components
    // survive. PROJECTED stashes the projective divisor in `.w` for the PS to
    // divide by (the PS reads the varying un-divided, so the divide
    // must happen at sample time, not here). Implements the D3D9 D3DTTFF
    // texture-coordinate transform per the spec.
    for i in 0..vs.tex_coord_count as usize {
        // Raw source coordinate `raw{i}` (components beyond its dimension `n`
        // already zeroed) and its dimension `n`.
        let coordinate = vs.raw_coordinate(i);
        let n = coordinate.dim();
        let tt = canonical_tt_flags(vs.tt_flags[i], n);
        let count = tt_count(tt); // 0 (passthru) or 2/3/4 (matrix transform)
        let projected = tt_projected(tt);
        match coordinate {
            RawCoordinate::Set { set, .. } => {
                let src = u32::from(set);
                let _ = writeln!(out, "    float4 raw{i} = {};", masked_input_rhs(vs, i, src));
            }
            RawCoordinate::ZeroNormal => {
                let _ = writeln!(out, "    float4 raw{i} = {ZERO_COORDINATE};");
            }
            RawCoordinate::Generated(TexGen::CameraSpaceNormal) => {
                let _ = writeln!(out, "    float4 raw{i} = float4(n, 0.0);");
            }
            RawCoordinate::Generated(TexGen::CameraSpacePosition) => {
                let _ = writeln!(out, "    float4 raw{i} = float4(posEye, 0.0);");
            }
            RawCoordinate::Generated(TexGen::CameraSpaceReflection) => {
                // D3D9 defines R = 2 (E.N) N - E with E the unit vector from
                // the vertex to the eye. `posEye` is the vertex in camera
                // space, so `E_tci` = normalize(posEye) points the other way
                // and R = E_tci - 2 (E_tci.N) N = reflect(E_tci, N). A vertex
                // without a normal reads a zero normal, which leaves R = E.
                let _ = writeln!(out, "    float4 raw{i};");
                let _ = writeln!(out, "    {{");
                out.push_str("        float3 E_tci = normalize(posEye);\n");
                if vs.has_normal() {
                    out.push_str("        float3 R_tci = reflect(E_tci, n);\n");
                } else {
                    out.push_str("        float3 R_tci = E_tci;\n");
                }
                let _ = writeln!(out, "        raw{i} = float4(R_tci, 0.0);");
                let _ = writeln!(out, "    }}");
            }
            RawCoordinate::Generated(TexGen::SphereMap) => {
                // A sphere map of the reflection vector
                // R = reflect(E, N), with E the unit eye-to-vertex direction:
                // m = 2 * |R + (0, 0, -1)|, (u, v) = R.xy / m + 0.5. The
                // coordinate has dimension 3 like the other generated modes,
                // so a texture transform multiplies (u, v, 0, 1). A vertex
                // without a normal reads a zero normal, which leaves R = E.
                let _ = writeln!(out, "    float4 raw{i};");
                let _ = writeln!(out, "    {{");
                out.push_str("        float3 E_tci = normalize(posEye);\n");
                if vs.has_normal() {
                    out.push_str("        float3 R_tci = reflect(E_tci, n);\n");
                } else {
                    out.push_str("        float3 R_tci = E_tci;\n");
                }
                out.push_str(
                    "        float m_tci = 2.0 * length(R_tci - float3(0.0, 0.0, 1.0));\n",
                );
                let _ = writeln!(
                    out,
                    "        raw{i} = float4(R_tci.xy / m_tci + 0.5, 0.0, 0.0);"
                );
                let _ = writeln!(out, "    }}");
            }
        }

        if count != 0 {
            // D3DTTFF_COUNT2..4: pad the first unbacked component to 1.0,
            // multiply by the texture matrix, keep `count` components (zero
            // the rest), and — when PROJECTED — copy the last kept component
            // into `.w` so the PS divides by it.
            let base = 63 + i * 4;
            if (1..4).contains(&n) {
                let _ = writeln!(out, "    raw{i}[{n}] = 1.0;");
            }
            let _ = writeln!(
                out,
                "    float4 r{i} = float4(dot(raw{i}, vs_c[{r0}]), dot(raw{i}, vs_c[{r1}]), dot(raw{i}, vs_c[{r2}]), dot(raw{i}, vs_c[{r3}]));",
                r0 = base,
                r1 = base + 1,
                r2 = base + 2,
                r3 = base + 3,
            );
            let tc_expr = match (count, projected) {
                (2, false) => format!("float4(r{i}.x, r{i}.y, 0.0, 0.0)"),
                (2, true) => format!("float4(r{i}.x, r{i}.y, 0.0, r{i}.y)"),
                (3, false) => format!("float4(r{i}.x, r{i}.y, r{i}.z, 0.0)"),
                (3, true) => format!("float4(r{i}.x, r{i}.y, r{i}.z, r{i}.z)"),
                // COUNT4 keeps all four; `.w` is already the projective divisor.
                _ => format!("r{i}"),
            };
            let _ = writeln!(out, "    out.texcoord{i} = {tc_expr};");
        } else {
            // Passthru (DISABLE / COUNT1 / count > COUNT4): the masked raw
            // coordinate unchanged. PROJECTED copies the last provided
            // component (index n-1) into `.w` as the divisor; a coordinate
            // with no component keeps no projected flag.
            if projected {
                let comp = ['x', 'y', 'z', 'w'][(n - 1) as usize];
                let _ = writeln!(
                    out,
                    "    out.texcoord{i} = float4(raw{i}.xyz, raw{i}.{comp});"
                );
            } else {
                let _ = writeln!(out, "    out.texcoord{i} = raw{i};");
            }
        }
    }
    for i in vs.tex_coord_count as usize..8 {
        let _ = writeln!(out, "    out.texcoord{i} = float4(0.0);");
    }

    // Vertex fog factor (linear / exp / exp2) from the eye-space vertex,
    // `pos_view`, which already includes the world/view transforms and any
    // sequential or indexed vertex blending, before projection. Without
    // blending its `.z` is `dot(pos, vs_c[2])`, row 2 of transpose(WV). Fog
    // params live at vs_c[8] (see the layout comment above).
    let fog_coordinate = if vs.flags.contains(FfVsFlags::RANGE_FOG) {
        "        float eyeZ = length(pos_view.xyz);\n"
    } else {
        "        float eyeZ = abs(pos_view.z);\n"
    };
    match vs.fog_mode {
        1 => {
            // EXP: exp(-density * z) = exp2(-1.442695 * density * z)
            out.push_str("    {\n");
            out.push_str(fog_coordinate);
            out.push_str("        float fogDensity = vs_c[8].z;\n");
            out.push_str("        float f = saturate(exp2(-1.442695 * fogDensity * eyeZ));\n");
            out.push_str("        out.fog = float4(f, 0.0, 0.0, 0.0);\n");
            out.push_str("    }\n");
        }
        2 => {
            // EXP2: exp(-(density*z)^2) = exp2(-1.442695 * (density*z)^2)
            out.push_str("    {\n");
            out.push_str(fog_coordinate);
            out.push_str("        float fogDensity = vs_c[8].z;\n");
            out.push_str("        float dz = fogDensity * eyeZ;\n");
            out.push_str("        float f = saturate(exp2(-1.442695 * dz * dz));\n");
            out.push_str("        out.fog = float4(f, 0.0, 0.0, 0.0);\n");
            out.push_str("    }\n");
        }
        3 => {
            // LINEAR: (end - z) / (end - start)
            out.push_str("    {\n");
            out.push_str(fog_coordinate);
            out.push_str("        float fogStart = vs_c[8].x;\n");
            out.push_str("        float fogEnd = vs_c[8].y;\n");
            // Signed denominator (no `max(..,eps)`): reversed fog (start>end)
            // needs the negative range, and start==end is fully fogged (f=0)
            // per D3D9 — a clamped denominator would instead yield +inf. For
            // the normal start<end case the denominator is exactly `end-start`.
            out.push_str("        float fogRange = fogEnd - fogStart;\n");
            out.push_str(
                "        float f = fogRange == 0.0 ? 0.0 : saturate((fogEnd - eyeZ) / fogRange);\n",
            );
            out.push_str("        out.fog = float4(f, 0.0, 0.0, 0.0);\n");
            out.push_str("    }\n");
        }
        // Per-vertex fog factor sourced from the specular (COLOR1) alpha — the
        // D3D9 path when fog is enabled but both vertex and table fog modes are
        // D3DFOG_NONE. No declared specular falls through to the unfogged
        // default below (`float4(1.0)`), matching the D3D9 oFog default.
        4 if vs.has_color1() => {
            out.push_str("    out.fog = float4(in.v3.w, 0.0, 0.0, 0.0);\n");
        }
        _ => {
            out.push_str("    out.fog = float4(1.0);\n");
        }
    }
    // NDC depth for the table-fog Z source (see the Varyings decl).
    out.push_str("    out.fog_z = out.position.z / out.position.w;\n");
    // `D3DRS_DEPTHBIAS`, after `fog_z`: the table-fog source adds the raw bias itself.
    out.push_str(super::emit::POS_FIXUP_DEPTH_BIAS_MSL);

    out.push_str("    return out;\n");
    out.push_str("}\n");
}

bitflags::bitflags! {
    /// Vertex-colour availability that gates FF material-source resolution.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct MatColorFlags: u8 {
        /// `D3DRS_COLORVERTEX` is on — per-vertex colour may override the material constant.
        const COLOR_VERTEX = 1 << 0;
        /// The vertex carries a `COLOR0` (diffuse) channel.
        const HAS_COLOR0 = 1 << 1;
        /// The vertex carries a `COLOR1` (specular) channel.
        const HAS_COLOR1 = 1 << 2;
    }
}

/// Resolves a D3D9 D3DMATERIALCOLORSOURCE field to its MSL expression.
///
/// The field (0 = `MCS_MATERIAL`, 1 = `MCS_COLOR1`, 2 = `MCS_COLOR2`) selects
/// the expression that feeds the FF lighting math. When `D3DRS_COLORVERTEX` is
/// false, the override is ignored and the material constant is always used,
/// and so it is when the vertex format, a declaration or an FVF alike, carries
/// no colour of the kind the field names. A colour the declaration names on a
/// stream nothing feeds is carried, and reads zero.
fn resolve_mat(source: u8, mat_slot: u32, flags: MatColorFlags) -> String {
    if source_reads_vertex_colour(source, flags) {
        return if source == 1 { "in.v2" } else { "in.v3" }.to_string();
    }
    if flags.contains(MatColorFlags::COLOR_VERTEX) && source > 2 {
        mtld3d_shared::log_once_warn!(target: super::LOG_TARGET, "dxso FF: unknown material source {source} → MCS_MATERIAL");
    }
    format!("vs_c[{mat_slot}]")
}

/// Whether a material source reads a vertex colour rather than the material constant.
///
/// `MCS_COLOR1` reads the diffuse and `MCS_COLOR2` the specular vertex colour,
/// under `D3DRS_COLORVERTEX` and only when the vertex carries that colour.
const fn source_reads_vertex_colour(source: u8, flags: MatColorFlags) -> bool {
    flags.contains(MatColorFlags::COLOR_VERTEX)
        && ((source == 1 && flags.contains(MatColorFlags::HAS_COLOR0))
            || (source == 2 && flags.contains(MatColorFlags::HAS_COLOR1)))
}

// ── PS ──
// Constant buffer layout (float4 rows at `ps_c[i]`):
//   [0]  texture factor RGBA
// Alpha reference lives in a dedicated scalar buffer on slot 14 and fog
// color in a dedicated float4 on slot 13 — same contract as the
// user-shader path in `emit.rs::emit_ps_function`.
fn emit_ps(out: &mut String, ps: &FfPsKey, variant: VariantKey) {
    // The cascade ends at the first stage that is disabled or names a missing
    // texture. Each stage's expressions are built once; a bump-environment
    // stage has none, since it writes no register.
    let active = ps.active_stages();
    let exprs: Vec<Option<(String, StageAlpha)>> = active
        .iter()
        .enumerate()
        .map(|(i, stage)| (!stage.is_bump_env()).then(|| stage_expressions(*stage, i)))
        .collect();
    // With no reader the temporary's declaration would be a local nothing
    // reads, which Metal's compiler warns about, so it and every write to it
    // are dropped. A stage that reads the temporary makes the register live
    // and is therefore never one of the writes this drops. A stage that keeps
    // its result register's alpha does not read that register: the value it
    // keeps is already the register's own.
    let reads_temp = ps.reads_temp();
    let sampled = ps.emitted_stage_mask();
    // A bump-environment stage reads its matrix and luminance terms only for a
    // next stage that samples: the matrix when its own texture displaces that
    // sample, the luminance terms when it scales it.
    let reads_bump_env = (0..active.len()).any(|i| ps.bump_env_feeds_next(i, sampled));
    // Discover which stages sample a texture so we know which textures+samplers
    // to declare in the entry-point signature.
    // `D3DRS_MULTISAMPLEMASK` has no pipeline-state equivalent on Metal, so a
    // masked draw returns a struct carrying the coverage instead of a bare
    // colour. The fixed-function pipeline writes one colour output, so the
    // struct exists only for this.
    let writes_sample_mask = variant.flags.contains(VariantFlags::SAMPLE_MASK);
    if writes_sample_mask {
        out.push_str("struct FfPsOut {\n    float4 oC0 [[color(0)]];\n");
        out.push_str("    uint oMask [[sample_mask]];\n};\n\n");
        let _ = writeln!(out, "fragment FfPsOut {}(", super::PS_ENTRY);
    } else {
        let _ = writeln!(out, "fragment float4 {}(", super::PS_ENTRY);
    }
    let point_sprite = variant.flags.contains(VariantFlags::POINT_SPRITE);
    if point_sprite {
        // See `emit::write_point_sprite_prologue`.
        out.push_str("    Varyings in_stage [[stage_in]],\n");
        out.push_str("    float2 point_coord [[point_coord]],\n");
    } else {
        out.push_str("    Varyings in [[stage_in]],\n");
    }
    out.push_str("    constant float4 *ps_c [[buffer(15)]]");
    let alpha_test_active =
        variant.alpha_func != 0 && u32::from(variant.alpha_func) != D3DCMP_ALWAYS;
    if alpha_test_active {
        out.push_str(",\n    constant float &alpha_ref [[buffer(14)]]");
    }
    if fog_blend_active(variant) {
        out.push_str(",\n    constant float4 *fog_data [[buffer(13)]]");
    }
    // The bump-environment matrix and luminance terms share the slot-12
    // uniform the SM1 bump instructions read.
    if reads_bump_env {
        out.push_str(",\n    constant float4 *bump_env [[buffer(12)]]");
    }
    // Per-slot `D3DSAMP_MIPMAPLODBIAS` and explicit-level clamp. Metal
    // samplers carry no LOD bias and ignore their clamps at an explicit
    // level, so the cascade's sample sites apply both; declared only for the
    // variant that needs it, so a plain scene keeps the shader it had.
    let lod_bias = variant.flags.contains(VariantFlags::LOD_BIAS);
    if lod_bias {
        let _ = write!(
            out,
            ",\n    constant float4 *lod_bias [[buffer({PS_LOD_BIAS_SLOT})]]"
        );
    }
    // Per-slot sub-texel offsets for the point-filtered 2D samples
    // (`subtexel_coord`); declared only for a variant that has one.
    if variant.point_filter_mask != 0 {
        let _ = write!(
            out,
            ",\n    constant float2 *subtexel [[buffer({PS_SUBTEXEL_SLOT})]]"
        );
    }
    for i in 0..active.len() {
        if sampled & (1u16 << i) != 0 {
            // A depth-format texture bound to this slot (sampleable shadow
            // map) must be declared `depth2d<float>` — Metal rejects binding a
            // `Depth32Float` texture to a `texture2d<float>` slot. Mirrors the
            // programmable emitter's depth branch (`emit.rs`).
            let tex_ty = if (variant.depth_sampler_mask & (1u16 << i)) != 0 {
                "depth2d<float>"
            } else if (variant.volume_sampler_mask & (1u16 << i)) != 0 {
                // Volume (3D) texture bound: the underlying MTLTexture is
                // `MTLTextureType3D`; binding it via `texture2d<float>` fails
                // Metal's type-check and samples black.
                "texture3d<float>"
            } else if (variant.cube_sampler_mask & (1u16 << i)) != 0 {
                "texturecube<float>"
            } else {
                "texture2d<float>"
            };
            let _ = write!(
                out,
                ",\n    {tex_ty} s{i} [[texture({i})]],\n    sampler samp{i} [[sampler({i})]]"
            );
        }
    }
    out.push_str("\n) {\n");
    if point_sprite {
        write_point_sprite_prologue(out);
    }

    // current = diffuse by default (CURRENT at stage 0 resolves to DIFFUSE
    // since no previous stage contributed).
    out.push_str("    float4 current = in.color0;\n");
    if reads_temp {
        out.push_str("    float4 temp = float4(0.0);\n");
    }

    for (i, (stage, expressions)) in active.iter().zip(&exprs).enumerate() {
        let sampled_here = sampled & (1u16 << i) != 0;
        let Some((color_expr, alpha)) = expressions else {
            // A bump-environment stage writes neither CURRENT nor TEMP, colour
            // or alpha. Its sample exists only for the next stage's lookup.
            if sampled_here {
                emit_stage_sample(out, ps, variant, i);
            }
            continue;
        };
        if stage.writes_dead_temp(reads_temp) {
            continue;
        }
        let result = match stage.result() {
            FfStageResult::Current => "current",
            FfStageResult::Temp => "temp",
        };
        // The sample feeds this stage's own expressions and nothing else, so
        // it is emitted for the stage that names it and skipped for the stage
        // that discards it. The texture and sampler arguments stay as they
        // are: an unread sample costs a declaration, not a binding.
        if sampled_here {
            emit_stage_sample(out, ps, variant, i);
        }
        // Both expressions read the old register values before either channel
        // changes, including when this stage reads its own destination.
        match alpha {
            StageAlpha::FromColor => {
                let _ = writeln!(out, "    {result} = {color_expr};");
            }
            StageAlpha::Kept => {
                let _ = writeln!(
                    out,
                    "    {result} = float4(({color_expr}).rgb, ({result}).a);",
                );
            }
            StageAlpha::Op(alpha_expr) => {
                let _ = writeln!(
                    out,
                    "    {result} = float4(({color_expr}).rgb, ({alpha_expr}).a);",
                );
            }
        }
    }

    // End-of-cascade specular add: oD1 joins the cascade result after the
    // last stage and before fog, rgb only (alpha untouched). The sum is
    // clamped to [0, 1] before fog blends it, as the fixed-function colour
    // sum is.
    if ps.specular_add {
        out.push_str("    current = float4(saturate(current.rgb + in.color1.rgb), current.a);\n");
    }

    out.push_str("    float4 oC0 = current;\n");

    // Fog blend (vertex fog from `in.fog.x`, or per-pixel table fog from the
    // rasterizer position — see `emit::write_fog_blend`). Alpha untouched per
    // D3D9 spec. Fog data binds on slot 13, shared with the programmable PS
    // emitter so both paths stay in lockstep.
    write_fog_blend(out, variant, "oC0");

    // Alpha test from VariantKey (packs D3DCMP_* in .alpha_func; 0 or
    // D3DCMP_ALWAYS → no discard). Ref value read from scalar buffer slot 14.
    let af = u32::from(variant.alpha_func);
    if af != 0 && af != D3DCMP_ALWAYS {
        let cmp = match af {
            D3DCMP_NEVER => "false",
            D3DCMP_LESS => "oC0.a < alpha_ref",
            D3DCMP_EQUAL => "oC0.a == alpha_ref",
            D3DCMP_LESSEQUAL => "oC0.a <= alpha_ref",
            D3DCMP_GREATER => "oC0.a > alpha_ref",
            D3DCMP_NOTEQUAL => "oC0.a != alpha_ref",
            D3DCMP_GREATEREQUAL => "oC0.a >= alpha_ref",
            other => {
                mtld3d_shared::log_once_warn!(target: super::LOG_TARGET, "ff-fallback alpha_func unhandled={other} → always-pass");
                "true"
            }
        };
        let _ = writeln!(out, "    if (!({cmp})) discard_fragment();");
    }
    // D3DRS_SRGBWRITEENABLE: in-shader linear→sRGB encode on the final colour,
    // after fog/specular/alpha-test, alpha left linear. Shared helper with the
    // programmable PS emitter (`emit::emit_srgb_write_helper`).
    if variant.flags.contains(VariantFlags::SRGB_WRITE) {
        out.push_str("    oC0.rgb = mtld3d_linear_to_srgb(oC0.rgb);\n");
    }
    if writes_sample_mask {
        let _ = writeln!(
            out,
            "    return FfPsOut {{ oC0, {}u }};",
            variant.sample_mask
        );
    } else {
        out.push_str("    return oC0;\n");
    }
    out.push_str("}\n");
}

/// Emit stage `i`'s `t{i}` sample.
///
/// The VS emits the TCI-resolved coordinate for stage `i` into
/// `Varyings.texcoord[i]`, so the stage samples slot `i` at it directly,
/// unless the stage before is a bump-environment stage. A bump stage with a
/// texture displaces this coordinate: after the projective divide, `xy` moves
/// by its 2x2 matrix applied to its texel's `(du, dv)`, and `z` and `w` stay,
/// for every destination kind. A luminance bump stage then scales all four
/// channels of the sample by `saturate(l * lscale + loffset)`, `l` being its
/// texel's third channel, or zero for a bump stage without a texture. The
/// matrix and the luminance terms are the bump stage's own.
fn emit_stage_sample(out: &mut String, ps: &FfPsKey, variant: VariantKey, i: usize) {
    let lod_bias = variant.flags.contains(VariantFlags::LOD_BIAS);
    // Depth samples pin a level rather than compute one: the stage's finest
    // level, the row's `.w` under the table (below 0 for a slot with no
    // clamp).
    let depth_level = || {
        if lod_bias {
            format!("level(max(lod_bias[{i}].w, 0.0))")
        } else {
            "level(0)".to_string()
        }
    };
    let bump = i
        .checked_sub(1)
        .filter(|n| ps.bump_env_acts(*n))
        .map(|n| (n, ps.stages[n]));
    // A displaced coordinate is already divided, so the sample below takes it
    // as it is.
    let (tc, projected) = match bump {
        Some((n, stage)) if stage.has_texture() => {
            write_displaced_coordinate(out, ps, i, n);
            (format!("bc{i}"), false)
        }
        _ => (
            format!("in.texcoord{i}"),
            (ps.tt_projected_mask & (1u8 << i)) != 0,
        ),
    };
    // Depth slots are comparison samplers (`compareFunction = LessEqual`); a
    // `depth2d` texture must be read with `sample_compare` (reference = the
    // texcoord's z), matching the programmable emitter's `sample_or_compare`
    // depth branch.
    if (variant.fetch4_mask & (1u16 << i)) != 0 {
        let uv = if projected {
            format!("({tc}.w != 0.0 ? {tc}.xy / {tc}.w : float2(0.0))")
        } else {
            format!("{tc}.xy")
        };
        let sample = super::emit::fetch4_sample(
            u16::try_from(i).expect("eight texture stages fit u16"),
            &uv,
            variant.depth_sampler_mask & (1u16 << i) != 0,
            variant.fetch4_alpha_mask & (1u16 << i) != 0,
        );
        let _ = writeln!(out, "    float4 t{i} = {sample};");
    } else if (variant.depth_fetch_mask & (1u16 << i)) != 0 {
        // INTZ/DF24/DF16 read stored depth without a shadow comparison,
        // honouring D3DTTFF_PROJECTED like the colour path. INTZ broadcasts
        // depth; DF formats fill GBA as 0,0,1.
        let uv = if projected {
            format!("({tc}.w != 0.0 ? {tc}.xy / {tc}.w : float2(0.0))")
        } else {
            format!("{tc}.xy")
        };
        let fill = if variant.raw_depth_red_mask & (1u16 << i) != 0 {
            ", 0.0, 0.0, 1.0"
        } else {
            ""
        };
        let level = depth_level();
        let _ = writeln!(
            out,
            "    float4 t{i} = float4(s{i}.sample(samp{i}, {uv}, {level}){fill});"
        );
    } else if (variant.depth_sampler_mask & (1u16 << i)) != 0 {
        // D3DTTFF_PROJECTED divides the reference depth by `.w` along with the
        // coordinate, the projective shadow-map lookup; `.w == 0` reads the
        // origin against a zero reference, as the colour path reads the
        // origin.
        let coord = if projected {
            let _ = writeln!(
                out,
                "    float3 proj{i} = {tc}.w != 0.0 ? {tc}.xyz / {tc}.w : float3(0.0);"
            );
            format!("proj{i}")
        } else {
            tc
        };
        let level = depth_level();
        let _ = writeln!(
            out,
            "    float4 t{i} = float4(s{i}.sample_compare(samp{i}, {coord}.xy, saturate({coord}.z), {level}));",
        );
    } else {
        // D3DTTFF_PROJECTED: divide the coordinate by `.w` before sampling
        // (the FF / ps_1_x projective sample). `.w == 0` samples at the
        // origin, matching native (D3D9 returns the (0,0) texel there). A
        // volume-bound slot samples with the full `.xyz` coordinate (texture3d
        // takes a float3).
        let three_dimensional = (variant.volume_sampler_mask & (1u16 << i)) != 0
            || (variant.cube_sampler_mask & (1u16 << i)) != 0;
        let (sw, zero) = if three_dimensional {
            ("xyz", "float3(0.0)")
        } else {
            ("xy", "float2(0.0)")
        };
        let uv = if projected {
            format!("({tc}.w != 0.0 ? {tc}.{sw} / {tc}.w : {zero})")
        } else {
            format!("{tc}.{sw}")
        };
        // The bias applies to this implicit-LOD sample only: the depth
        // branches above pin a level, which supplies it outright.
        let bias = if lod_bias {
            format!(", bias(lod_bias[{i}].x)")
        } else {
            String::new()
        };
        // A point-sampled 2D coordinate at D3D's sub-texel precision
        // (`emit::subtexel_coord`).
        let uv = if !three_dimensional && (variant.point_filter_mask & (1u16 << i)) != 0 {
            super::emit::subtexel_coord(i, &uv)
        } else {
            uv
        };
        let _ = writeln!(out, "    float4 t{i} = s{i}.sample(samp{i}, {uv}{bias});");
    }
    if let Some((n, stage)) = bump.filter(|(_, stage)| stage.is_bump_env_luminance()) {
        let (lscale, loffset) =
            bump_lum_exprs(u16::try_from(n).expect("eight texture stages fit u16"));
        let luminance = if stage.has_texture() {
            format!("saturate(t{n}.z * {lscale} + {loffset})")
        } else {
            format!("saturate({loffset})")
        };
        let _ = writeln!(out, "    t{i} *= {luminance};");
    }
}

/// Declare `bc{i}`, stage `i`'s coordinate displaced by bump-environment stage `n`'s texel.
///
/// A projected coordinate is divided by its `.w` first, reading the origin for
/// a `.w` of 0, so the displacement is not divided with it; the divided
/// coordinate's `.w` is 1.
fn write_displaced_coordinate(out: &mut String, ps: &FfPsKey, i: usize, n: usize) {
    let base = if (ps.tt_projected_mask & (1u8 << i)) != 0 {
        let _ = writeln!(
            out,
            "    float4 pc{i} = in.texcoord{i}.w != 0.0 ? float4(in.texcoord{i}.xyz / in.texcoord{i}.w, 1.0) : float4(0.0, 0.0, 0.0, 1.0);"
        );
        format!("pc{i}")
    } else {
        format!("in.texcoord{i}")
    };
    let (m00, m01, m10, m11) =
        bump_matrix_exprs(u16::try_from(n).expect("eight texture stages fit u16"));
    let _ = writeln!(
        out,
        "    float4 bc{i} = float4({base}.xy + float2({m00} * t{n}.x + {m10} * t{n}.y, {m01} * t{n}.x + {m11} * t{n}.y), {base}.zw);"
    );
}

/// Where one texture stage's result alpha comes from.
enum StageAlpha {
    /// The colour operation writes all four channels (`D3DTOP_DOTPRODUCT3`).
    FromColor,
    /// `D3DTOP_DISABLE` under an enabled colour operation: the register keeps its alpha.
    ///
    /// The register is the stage's own destination, CURRENT or TEMP, so a
    /// stage writing TEMP keeps TEMP's alpha, zero until a stage writes it. A
    /// bump-environment operation in the alpha role keeps the alpha the same
    /// way, since it computes no value.
    Kept,
    /// The alpha operation's expression, whose `.a` the stage writes.
    Op(String),
}

/// The colour and alpha expressions one texture stage's result is assembled from.
///
/// An alpha operation with an argument that names a missing texture resolves to
/// SELECTARG1(CURRENT), which is just `current`. A colour operation with one
/// ends the cascade ahead of its stage ([`FfStage::ends_cascade`]). A disabled
/// alpha operation reads no argument, so it never takes that fallback. A
/// bump-environment alpha operation that reads no missing texture keeps the
/// alpha. A bump-environment colour operation has no expressions; the caller
/// emits that stage itself. Every other operation is written as
/// [`emitted_operation`] rewrites it.
fn stage_expressions(stage: FfStage, i: usize) -> (String, StageAlpha) {
    let has_texture = stage.has_texture();
    let (op, args) = stage.color_operation();
    let color_expr = apply_op(op, &resolve_args(args, i, has_texture), i);
    let alpha = match stage.alpha_role() {
        AlphaRole::FromColor => StageAlpha::FromColor,
        AlphaRole::Kept => StageAlpha::Kept,
        AlphaRole::Fallback => StageAlpha::Op("current".to_string()),
        AlphaRole::Op => {
            let (op, args) = stage.alpha_operation();
            StageAlpha::Op(apply_op_scalar(op, &resolve_args(args, i, has_texture), i))
        }
    };
    (color_expr, alpha)
}

/// Does `op` consume ARG1 or ARG2 naming `selector`?
///
/// An op that selects only the other slot (SELECTARG1 ignores arg2, SELECTARG2
/// ignores arg1) does not consume the unread one. `D3DTOP_DISABLE` consumes
/// none: a disabled colour operation ends the cascade, and a disabled alpha
/// operation keeps the register's alpha. ARG0 is the caller's
/// ([`FfStage::color_reads`]), so a stage whose operation reads none never
/// unpacks it.
fn op_reads_argument(op: u8, arg1: u8, arg2: u8, selector: u32) -> bool {
    let op = u32::from(op);
    op != D3DTOP_DISABLE
        && ((selects(arg1, selector) && op != D3DTOP_SELECTARG2)
            || (selects(arg2, selector) && op != D3DTOP_SELECTARG1))
}

/// The operation and `[ARG0, ARG1, ARG2]` whose text the emitter writes for `op` over `args`.
///
/// Every slot the text does not contain is cleared, so an argument the
/// operation discards forks no shader. An operation whose text is one of its
/// arguments is `D3DTOP_SELECTARG1` of that argument: `D3DTOP_SELECTARG2`,
/// `D3DTOP_PREMODULATE`, which the emitter does not implement and renders as
/// its first argument, and `D3DTOP_BLENDTEXTUREALPHA` without a texture, whose
/// zero texture alpha selects its second. `D3DTOP_BLENDTEXTUREALPHAPM` without
/// a texture is the clamped sum of `D3DTOP_ADD`. These rewrites differ from
/// [`op_reads_argument`], which decides on the operation as set whether it
/// reads a missing texture; a caller applies that rule first.
fn emitted_operation(op: u8, [arg0, arg1, arg2]: [u8; 3], has_texture: bool) -> (u8, [u8; 3]) {
    match u32::from(op) {
        D3DTOP_SELECTARG2 => (SELECT_ARG1_BYTE, [0, arg2, 0]),
        D3DTOP_BLENDTEXTUREALPHA if !has_texture => (SELECT_ARG1_BYTE, [0, arg2, 0]),
        D3DTOP_BLENDTEXTUREALPHAPM if !has_texture => (ADD_BYTE, [0, arg1, arg2]),
        D3DTOP_PREMODULATE => (SELECT_ARG1_BYTE, [0, arg1, 0]),
        D3DTOP_MULTIPLYADD | D3DTOP_LERP => (op, [arg0, arg1, arg2]),
        D3DTOP_MODULATE
        | D3DTOP_MODULATE2X
        | D3DTOP_MODULATE4X
        | D3DTOP_ADD
        | D3DTOP_ADDSIGNED
        | D3DTOP_ADDSIGNED2X
        | D3DTOP_SUBTRACT
        | D3DTOP_ADDSMOOTH
        | D3DTOP_BLENDDIFFUSEALPHA
        | D3DTOP_BLENDTEXTUREALPHA
        | D3DTOP_BLENDFACTORALPHA
        | D3DTOP_BLENDTEXTUREALPHAPM
        | D3DTOP_BLENDCURRENTALPHA
        | D3DTOP_MODULATEALPHA_ADDCOLOR
        | D3DTOP_MODULATECOLOR_ADDALPHA
        | D3DTOP_MODULATEINVALPHA_ADDCOLOR
        | D3DTOP_MODULATEINVCOLOR_ADDALPHA
        | D3DTOP_DOTPRODUCT3 => (op, [0, arg1, arg2]),
        _ => (op, [0, arg1, 0]),
    }
}

/// Whether the text of `op` over `args`, both as [`emitted_operation`] returns them, names `local`.
///
/// A texture argument of a stage without a texture resolves to a constant,
/// and the two texture-alpha blends name the texture whether or not an
/// argument does.
fn op_reads_local(op: u8, args: [u8; 3], has_texture: bool, local: &StageLocal) -> bool {
    let names = |selector: u32| args.iter().any(|arg| selects(*arg, selector));
    match local {
        StageLocal::Temp => names(D3DTA_TEMP),
        StageLocal::Texture => {
            has_texture
                && (names(D3DTA_TEXTURE)
                    || matches!(
                        u32::from(op),
                        D3DTOP_BLENDTEXTUREALPHA | D3DTOP_BLENDTEXTUREALPHAPM
                    ))
        }
    }
}

/// Whether the argument byte `arg` names the source `selector`, whatever its modifiers.
fn selects(arg: u8, selector: u32) -> bool {
    u32::from(arg) & D3DTA_SELECTMASK == selector
}

/// ARG0 from its selector field (in the low three bits of `selector_bits`) and its ARG2 carrier.
const fn unpack_arg0(selector_bits: u8, carrier: u8) -> u8 {
    (selector_bits & ARG0_SELECTOR_MASK) | ((carrier >> ARG0_MODIFIER_SHIFT) & ARG0_MODIFIER_MASK)
}

/// `flags` with the ARG0 selector field `field`, at `shift`, set to `arg`'s selector.
const fn pack_arg0_selector(flags: u8, field: u8, shift: u8, arg: u8) -> u8 {
    (flags & !field) | ((arg & ARG0_SELECTOR_MASK) << shift)
}

/// The ARG2 byte `carrier` with its top two bits set to `arg`'s modifiers.
const fn pack_arg0_modifiers(carrier: u8, arg: u8) -> u8 {
    (carrier & ARG_BITS) | ((arg & ARG0_MODIFIER_MASK) << ARG0_MODIFIER_SHIFT)
}

/// One operation's resolved argument expressions.
struct OpArgs {
    arg0: String,
    arg1: String,
    arg2: String,
}

/// Resolve `[ARG0, ARG1, ARG2]` on stage `stage`, as [`emitted_operation`] returns them.
fn resolve_args(selectors: [u8; 3], stage: usize, has_texture: bool) -> OpArgs {
    let [arg0, arg1, arg2] = selectors.map(|arg| resolve_arg(arg, stage, has_texture));
    OpArgs { arg0, arg1, arg2 }
}

fn resolve_arg(arg: u8, stage: usize, has_texture: bool) -> String {
    let selector = u32::from(arg & 0x0f);
    let arg32 = u32::from(arg);
    let resolved = match selector {
        D3DTA_DIFFUSE => "in.color0".to_string(),
        D3DTA_CURRENT => "current".to_string(),
        D3DTA_TEMP => "temp".to_string(),
        D3DTA_SPECULAR => "in.color1".to_string(),
        D3DTA_TEXTURE => {
            if has_texture {
                format!("t{stage}")
            } else {
                "float4(1.0)".to_string()
            }
        }
        D3DTA_TFACTOR => "ps_c[0]".to_string(),
        D3DTA_CONSTANT => format!("ps_c[{}]", stage + 1),
        other => {
            mtld3d_shared::log_once_warn!(target: super::LOG_TARGET,
                "ff-fallback texture-arg unhandled={other} (stage={stage}) → float4(1.0)"
            );
            "float4(1.0)".to_string()
        }
    };
    // D3DTA_ALPHAREPLICATE broadcasts the alpha channel across RGBA, then
    // D3DTA_COMPLEMENT inverts (1 - x) — applied in that order per D3D9.
    let mut expr = resolved;
    if arg32 & D3DTA_ALPHAREPLICATE != 0 {
        expr = format!("{expr}.aaaa");
    }
    if arg32 & D3DTA_COMPLEMENT != 0 {
        expr = format!("(1.0 - {expr})");
    }
    let unhandled = arg32 & 0xf0 & !(D3DTA_ALPHAREPLICATE | D3DTA_COMPLEMENT);
    if unhandled != 0 {
        mtld3d_shared::log_once_warn!(target: super::LOG_TARGET,
            "ff-fallback texture-arg modifier unhandled={unhandled:#x} (arg={arg:#x})"
        );
    }
    expr
}

/// The expression of `op`, an operation as [`emitted_operation`] returns it.
///
/// The two texture-alpha blends reach here only with a texture bound.
fn apply_op(op: u8, args: &OpArgs, stage: usize) -> String {
    let (a, b) = (args.arg1.as_str(), args.arg2.as_str());
    match u32::from(op) {
        D3DTOP_SELECTARG1 => a.to_string(),
        D3DTOP_MODULATE => format!("({a} * {b})"),
        D3DTOP_MODULATE2X => format!("saturate(2.0 * {a} * {b})"),
        D3DTOP_MODULATE4X => format!("saturate(4.0 * {a} * {b})"),
        D3DTOP_MODULATEALPHA_ADDCOLOR => format!("saturate({a} + ({a}).a * {b})"),
        D3DTOP_MODULATECOLOR_ADDALPHA => format!("saturate({a} * {b} + ({a}).a)"),
        D3DTOP_MODULATEINVALPHA_ADDCOLOR => format!("saturate({a} + (1.0 - ({a}).a) * {b})"),
        D3DTOP_MODULATEINVCOLOR_ADDALPHA => format!("saturate((1.0 - {a}) * {b} + ({a}).a)"),
        D3DTOP_ADD => format!("saturate({a} + {b})"),
        D3DTOP_ADDSIGNED => format!("saturate({a} + {b} - 0.5)"),
        D3DTOP_ADDSIGNED2X => format!("saturate(2.0 * ({a} + {b} - 0.5))"),
        D3DTOP_SUBTRACT => format!("saturate({a} - {b})"),
        D3DTOP_ADDSMOOTH => format!("saturate({a} + {b} * (1.0 - {a}))"),
        D3DTOP_BLENDDIFFUSEALPHA => {
            format!("({a} * in.color0.a + {b} * (1.0 - in.color0.a))")
        }
        D3DTOP_BLENDTEXTUREALPHA => format!("({a} * t{stage}.a + {b} * (1.0 - t{stage}.a))"),
        D3DTOP_BLENDTEXTUREALPHAPM => format!("saturate({a} + {b} * (1.0 - t{stage}.a))"),
        D3DTOP_BLENDFACTORALPHA => format!("({a} * ps_c[0].a + {b} * (1.0 - ps_c[0].a))"),
        D3DTOP_BLENDCURRENTALPHA => format!("({a} * current.a + {b} * (1.0 - current.a))"),
        // result = saturate(4 * dot(Arg1.rgb - 0.5, Arg2.rgb - 0.5)), broadcast
        // to RGBA (including alpha) — the D3D9 signed dot-product for tangent-
        // space normal lighting.
        D3DTOP_DOTPRODUCT3 => {
            format!("float4(saturate(4.0 * dot(({a}).rgb - 0.5, ({b}).rgb - 0.5)))")
        }
        D3DTOP_MULTIPLYADD => format!("saturate({a} * {b} + {})", args.arg0),
        // result = Arg0 * Arg1 + (1 - Arg0) * Arg2, per channel: ARG0 is the
        // interpolant, and the result is not clamped.
        D3DTOP_LERP => {
            let c = &args.arg0;
            format!("({c} * {a} + (1.0 - {c}) * {b})")
        }
        other => {
            mtld3d_shared::log_once_warn!(target: super::LOG_TARGET, "ff-fallback texture-op unhandled={other} → SELECTARG1");
            a.to_string()
        }
    }
}

fn apply_op_scalar(op: u8, args: &OpArgs, stage: usize) -> String {
    // Same algebra — MSL handles float4 and scalar uniformly; we take .a below.
    apply_op(op, args, stage)
}

#[cfg(test)]
mod tests;
