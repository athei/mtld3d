//! DXSO → MSL text emitter.
//!
//! Emits each stage (VS or PS) as its own MSL translation unit with a single
//! entry point (`mtld3d_vs` or `mtld3d_ps`), so a render pipeline can freely
//! mix custom-VS + FF-PS or vice versa.
//!
//! Layout conventions:
//! - Float constants live in buffer slot 15 as `float4 *vs_c` / `ps_c`.
//! - Dynamic VS integer constants (a `loop`/`rep` counter fed by
//!   `SetVertexShaderConstantI`) live in vertex buffer slot 14 as `int4 *vs_i`,
//!   declared only when the shader reads a non-`defi` integer constant.
//! - Vertex attributes are declared at `[[attribute(N)]]` where N is the
//!   D3D9 input register index (v0 → attribute 0). The pipeline's vertex
//!   descriptor must place matching data at those slots.
//! - Varyings use `position` first, then texcoord0..7, then color0..1.
//!   Texcoord-before-color ordering works around a Metal shader-compiler
//!   crash. The same struct shape is emitted by every per-stage
//!   function — VS and PS from independent libraries still link at
//!   pipeline-creation time.

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};

use mtld3d_shared::mtl::{
    PS_BOOL_CONST_SLOT, PS_DRAW_SLOT, PS_INT_CONST_SLOT, PS_LOD_BIAS_SLOT, PS_SUBTEXEL_SLOT,
    VS_BOOL_CONST_SLOT, VS_DRAW_SLOT, VS_FLOAT_CONST_SLOT, VS_INT_CONST_SLOT, VS_LOD_SLOT,
    VS_POS_FIXUP_SLOT,
};
use mtld3d_types::{MAX_SOFTWARE_VERTEX_SHADER_CONST, MAX_VERTEX_SHADER_CONST};

use super::{
    ir::{
        Declaration, DstMods, DstOperand, DxsoProgram, InstrFlags, Instruction, RegKind, Register,
        RelativeAddr, ShaderType, SrcModifier, SrcOperand, Swizzle, TextureType, WriteMask,
    },
    link::{self, PsInputs, Semantic, VsOutputs},
    opcode::Opcode,
};

bitflags::bitflags! {
    /// Per-variant boolean features folded into the PS shader cache key.
    ///
    /// The shader cache stores the low byte, so a flag in it never moves, and a bit
    /// that format 23 has stored is never used again for another flag. The flags
    /// above it have a tag of their own there each.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    #[repr(transparent)]
    pub struct VariantFlags: u16 {
        /// Table-fog source select, only meaningful when `fog_table_mode != 0`.
        ///
        /// Clear otherwise, to avoid variant churn: clear = pixel depth
        /// (`in.position.z` + `D3DRS_DEPTHBIAS`), set = eye W
        /// (`1 / in.position.w`). D3D9 picks by the projection matrix's 4th
        /// column — (0,0,0,1) means W==1 everywhere (orthographic) so fog reads
        /// Z; anything else reads W (the D3D9 pixel-fog source rule).
        const FOG_SOURCE_W = 1 << 0;
        /// `D3DRS_SHADEMODE == D3DSHADE_FLAT`.
        ///
        /// When set, the PS `Varyings` struct declares `color0`/`color1` with
        /// the `[[flat]]` interpolation qualifier so the diffuse/specular
        /// colours come from the provoking (first) vertex instead of being
        /// perspective-interpolated. Folded into the PS cache key so FLAT and
        /// GOURAUD draws get distinct libraries; a programmable PS that reads
        /// neither colour keys without it.
        const FLAT_SHADE = 1 << 1;
        /// `D3DRS_SRGBWRITEENABLE != 0` on a target that takes the write through its linear view.
        ///
        /// When set, the PS applies the linear→sRGB OETF to the final colour
        /// rgb (alpha untouched) just before output, after
        /// fog/specular/alpha-test. This is the fallback path: where the
        /// bound colour target has an sRGB twin view the render pass attaches
        /// it instead and the hardware encodes after the blender, which is
        /// what D3D9 does; the encoder clears this flag for such a draw. A
        /// target of a format without an sRGB twin (R5G6B5, the 16-bit and
        /// float formats) takes no sRGB write in D3D9 and is written linear,
        /// so the flag stays set only for a twin-capable target whose twin
        /// view Metal declined, where the encode lands before the blender.
        /// A programmable PS skips the targets bits 4..7 of
        /// [`VariantKey::color_out_mask`] name. Folded into the PS cache key
        /// so sRGB-write and plain draws get distinct libraries.
        const SRGB_WRITE = 1 << 2;
        /// `D3DRS_POINTSPRITEENABLE != 0` on a point-list draw.
        ///
        /// When set, the PS takes `[[point_coord]]` and substitutes it for
        /// every texture-coordinate varying before the body runs, which is
        /// what D3D9 does for point sprites: each point is textured as a whole
        /// quad regardless of the vertex's own coordinates. The API thread
        /// sets it from the render state and `emit_draw` clears it for any
        /// primitive other than points, so triangle draws keep their
        /// libraries. Folded into the PS cache key.
        const POINT_SPRITE = 1 << 3;
        /// The render pass has no depth attachment.
        ///
        /// A PS writing `oDepth` computes the value but does not export it:
        /// D3D9 discards the write, while Metal rejects a pipeline whose
        /// fragment function declares a depth output against no depth
        /// attachment. Folded into the PS cache key of a PS that writes
        /// depth only.
        const NO_DEPTH_ATTACHMENT = 1 << 4;
        /// A sampler slot this draw binds carries a LOD bias or an explicit-LOD clamp.
        ///
        /// Metal samplers have no LOD bias, and ignore their LOD clamps for a
        /// sample at an explicit level, so both are applied at the sample
        /// site: the PS takes the per-slot LOD table on `PS_LOD_BIAS_SLOT`,
        /// every implicit-LOD sample passes `bias(...)`, and every sample at
        /// an explicit level clamps it by the slot's row
        /// (`sampler_state::explicit_lod_row`). A draw with neither compiles
        /// the unchanged shader and binds nothing, so the common case costs
        /// nothing. Folded into the PS cache key.
        const LOD_BIAS = 1 << 5;
        /// The bound colour target is rasterized below the resolution D3D9 reports.
        ///
        /// Set only for a `ps_3_0` shader that declares `vPos`: the function
        /// then takes the `PsDraw` uniform and reads the register as the
        /// rasterized position scaled into the reported space, so a shader
        /// comparing `vPos` against the back-buffer size it was told, or
        /// dividing by it for a screen-space UV, sees the same values it
        /// would at the identity. A shader without `vPos` never carries the
        /// bit, so its MSL and its key are unchanged.
        const VPOS_SCALE = 1 << 7;
        /// `D3DRS_MULTISAMPLEMASK` selects fewer than all samples.
        ///
        /// When set, the fragment function returns a struct carrying a
        /// `[[sample_mask]]` member and writes `VariantKey::sample_mask` to
        /// it, which is the only per-draw sample coverage control Metal
        /// offers: there is no equivalent of Vulkan's `pSampleMask` on the
        /// pipeline descriptor. Set only for a maskable multisampled render
        /// target whose mask is not already all-ones, so single-sampled draws
        /// keep their existing libraries. Folded into the PS cache key.
        const SAMPLE_MASK = 1 << 6;
        /// The PS blends the interpolated vertex fog factor.
        ///
        /// Clear under table fog. The vertex formula lives in
        /// `FfVsKey::fog_mode`, which the PS never reads.
        const VERTEX_FOG = 1 << 8;
        /// A shader in AIR drawn into a target with several samples per pixel.
        ///
        /// The AIR emitter then keeps the inputs D3D9 names to the covered part of
        /// a pixel, which costs GPU time and with one sample changes nothing. The
        /// encoder sets it from the bound target, for a pixel shader that has such
        /// an input. The MSL emitter reads every input at the centre and never
        /// this flag. Part of the PS cache key.
        const MULTISAMPLED = 1 << 9;
    }
}

/// Shader specialization key carried through PS emission.
///
/// Covers the features that aren't part of the per-stage pixel combiner state.
///
/// `alpha_func` is the D3DCMP_* value for the alpha test, `D3DCMP_NEVER` to
/// `D3DCMP_GREATEREQUAL`, or 0 for no test (a disabled test, `D3DCMP_ALWAYS`
/// and an out-of-range value alike).
///
/// A programmable PS keys on the subset its program reads:
/// [`super::ProgramReads::narrow_ps_variant`] clears the rest per draw.
// Copy is required by the encoder's pass-specific key adjustment and cache-key probes.
// The key contains only narrow masks and flags; no resource or heap storage is copied.
// Three words: a draw copies the key several times, and with a size that is no
// multiple of eight every copy waits for the stores of the one before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct VariantKey {
    pub alpha_func: u8,
    /// Per-pixel ("table") fog — `D3DRS_FOGTABLEMODE`.
    ///
    /// Set when fog is enabled and the table mode isn't NONE: 1 = EXP,
    /// 2 = EXP2, 3 = LINEAR (`D3DFOG_*`). Non-zero makes the PS compute the fog
    /// factor per-pixel from the rasterizer position (the interpolated
    /// `in.fog.x` vertex factor is ignored); [`VariantFlags::VERTEX_FOG`] is
    /// clear in that case. Fog params arrive in `fog_data[1]` = (start, end,
    /// density, depth-bias) on buffer 13.
    pub fog_table_mode: u8,
    /// Bit `i` set ⇒ the bound vertex shader outputs the PS's `i`-th extra input semantic.
    ///
    /// The extra inputs are the `ps_3_0` input semantics outside the members
    /// every `Varyings` struct declares (NORMAL, TANGENT, COLOR2, …), in the
    /// order [`super::LinkInputs`] lists them. The PS declares a stage-in
    /// member for each set bit and reads zero for each clear one, since Metal
    /// rejects a fragment input the vertex function does not write. The
    /// encoder derives it from the draw's two shaders; the API sends zero.
    /// Part of the PS cache key.
    pub linked_input_mask: u8,
    /// Bit `i` set ⇒ texture stage `i` has `D3DTTFF_PROJECTED`.
    ///
    /// The fixed-function and `ps_1_0`..`ps_1_3` pixel pipelines apply an
    /// IMPLICIT per-pixel projective divide (coord ÷ its `.w`) before sampling
    /// that stage; `ps_1_4` projects via DZ/DW modifiers and `ps_2_0`+ ignore
    /// TTFF, so the SM1 emitter consumes this only for `shader_minor < 4`.
    /// Folded in at draw time (the FF PS uses its own `FfPsKey` mask), and
    /// for a programmable PS only for the stages an instruction projects
    /// that are not bound to a cube. Part of the PS cache key.
    pub tt_projected_mask: u8,
    /// Bit `i` set ⇒ sampler slot `i` is bound to a depth-format texture.
    ///
    /// The PS emitter outputs `depth2d<float>` for that slot and wraps
    /// `s{i}.sample(...)` in `float4(...)` (the depth sampler returns a
    /// single-channel scalar; downstream code reads `.x/.y/.z/.w` and would
    /// otherwise miscompile). Every depth-format texture is 2D, so this wins
    /// over the volume and cube masks. Folded into the PS shader cache key so
    /// different bind shapes get distinct compiled libraries.
    pub depth_sampler_mask: u16,
    /// Bit `i` set ⇒ sampler slot `i` is a "readable raw depth" FOURCC texture.
    ///
    /// INTZ/DF24/DF16 are a subset of `depth_sampler_mask`. The slot still
    /// binds as `depth2d<float>`, but reads the stored depth through `.sample()`
    /// and a non-comparison sampler. `raw_depth_red_mask` selects the result's
    /// channel fill. Part of the PS cache key.
    pub depth_fetch_mask: u16,
    /// Slots using a native four-texel gather instead of a filtered sample.
    pub fetch4_mask: u16,
    /// Gather slots reading alpha rather than red (the A8 format).
    pub fetch4_alpha_mask: u16,
    /// DF16/DF24 raw samples return red with zero green/blue and alpha one.
    pub raw_depth_red_mask: u16,
    /// Bit `i` set ⇒ sampler slot `i` is bound to a volume (3D) texture.
    ///
    /// A `CreateVolumeTexture` resource with `depth > 1`, which the unix
    /// side creates as `MTLTextureType3D`. Both pixel-shader emitters declare
    /// `texture3d<float>` and sample with the texcoord's `.xyz` for such
    /// slots; declaring `texture2d<float>` would fail Metal's binding
    /// type-check and sample black. Part of the PS cache key.
    pub volume_sampler_mask: u16,
    /// Bit `i` set when sampling slot `i` is bound to a cube texture.
    ///
    /// Both pixel-shader emitters declare `texturecube<float>` and sample with
    /// the texcoord's `.xyz` for such slots. Part of the PS cache key.
    pub cube_sampler_mask: u16,
    /// Bit `i` set ⇒ sampler slot `i` picks texels by point.
    ///
    /// [`crate::sampler_state::point_filtered`] of the slot's filters. A 2D
    /// colour sample on such a slot moves its coordinate onto D3D's
    /// sub-texel grid (`subtexel_coord`); every other sample reads its
    /// coordinate as given, so its texture read stays independent of shader
    /// arithmetic. The encoder fills it per draw, for the stages the pixel
    /// shader samples, from the stages' filters, as it does the LOD-bias
    /// table; the API thread leaves it zero. Part of the PS cache key.
    pub point_filter_mask: u16,
    /// Bit `i` set ⇒ colour attachment `i` is present in the render pass and the PS writes `oCi`.
    ///
    /// The programmable PS exports `[[color(i)]]` only for attachments that
    /// are both present here and written by the shader (see
    /// `DxsoProgram::color_out_mask`), so the draw keys the present
    /// attachments the shader writes; a write to any other `oCi` sinks into
    /// a plain local. Metal rejects a pipeline whose fragment function writes
    /// a colour slot the pass leaves unbound, so the mask must match the
    /// pass exactly. Bit 0 is implied: the emitter ORs it in, so the
    /// `Default` (0) still means "render target 0 only" and the FF PS, which
    /// writes one output, keys on the default.
    ///
    /// Bits 4..7 matter only under [`VariantFlags::SRGB_WRITE`]: bit `4 + i`
    /// set ⇒ colour output `i` stays linear, its target's format taking no
    /// sRGB write. Clear bits encode every exported output. Part of the PS
    /// cache key.
    pub color_out_mask: u8,
    /// `D3DRS_MULTISAMPLEMASK` narrowed to the pass's sample count.
    ///
    /// Bit `i` selects sample `i`. Only read when
    /// [`VariantFlags::SAMPLE_MASK`] is set, and held at 0 otherwise so a
    /// render state a single-sampled draw ignores cannot fragment the cache.
    /// `u8` because Metal caps a texture at 8 samples.
    pub sample_mask: u8,
    /// Packed boolean features — pixel-fog source, flat shade, sRGB write.
    ///
    /// See [`VariantFlags`].
    pub flags: VariantFlags,
}

impl VariantKey {
    /// The [`Default`] key, usable in a `const`.
    pub const DEFAULT: Self = Self {
        alpha_func: 0,
        fog_table_mode: 0,
        linked_input_mask: 0,
        depth_sampler_mask: 0,
        depth_fetch_mask: 0,
        fetch4_mask: 0,
        fetch4_alpha_mask: 0,
        raw_depth_red_mask: 0,
        volume_sampler_mask: 0,
        cube_sampler_mask: 0,
        point_filter_mask: 0,
        tt_projected_mask: 0,
        color_out_mask: 0,
        sample_mask: 0,
        flags: VariantFlags::empty(),
    };
}

impl Default for VariantKey {
    fn default() -> Self {
        Self::DEFAULT
    }
}

// Field by field, so the hash shape stays explicit and independent of the record layout.
impl core::hash::Hash for VariantKey {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        core::hash::Hash::hash(&self.alpha_func, state);
        core::hash::Hash::hash(&self.fog_table_mode, state);
        core::hash::Hash::hash(&self.depth_sampler_mask, state);
        core::hash::Hash::hash(&self.depth_fetch_mask, state);
        core::hash::Hash::hash(&self.fetch4_mask, state);
        core::hash::Hash::hash(&self.fetch4_alpha_mask, state);
        core::hash::Hash::hash(&self.raw_depth_red_mask, state);
        core::hash::Hash::hash(&self.volume_sampler_mask, state);
        core::hash::Hash::hash(&self.cube_sampler_mask, state);
        core::hash::Hash::hash(&self.point_filter_mask, state);
        core::hash::Hash::hash(&self.tt_projected_mask, state);
        core::hash::Hash::hash(&self.color_out_mask, state);
        core::hash::Hash::hash(&self.sample_mask, state);
        core::hash::Hash::hash(&self.flags, state);
        core::hash::Hash::hash(&self.linked_input_mask, state);
    }
}

/// A point-filtered 2D colour sample's coordinate, moved onto D3D's sub-texel grid.
///
/// D3D9 leaves the texel a point sample on a texel boundary picks unspecified.
/// D3D hardware rounds the coordinate to 8 bits of sub-texel precision (16.8
/// fixed point in texels, the D3D10 functional spec's rule) before it picks
/// texels, so a coordinate within half a step (1/512 texel) below a texel
/// boundary picks the texel above it, and applications rely on that. Metal
/// samples the float it is given: interpolated across a quad's two triangles,
/// a boundary coordinate lands a hair below the boundary on one and on it on
/// the other, and a point-sampled sprite drawn texel for pixel (whose vertices
/// sit on whole pixels, so every sample is on a boundary) shifts by one texel
/// along the quad's diagonal. Moving the coordinate up by that half step picks
/// the texel D3D's rounding picks, without rounding it. The encoder passes
/// that half step per sampler slot in the `subtexel` table
/// (`PS_SUBTEXEL_SLOT`), so the sample adds a uniform rather than reading the
/// texture's size. Only a point sample's texel choice depends on the
/// rounding, so only slots in `VariantKey::point_filter_mask` take it; a
/// linear sample keeps its coordinate as given, and with it a texture read
/// that waits on no shader arithmetic.
pub(super) fn subtexel_coord(slot: impl core::fmt::Display, uv: &str) -> String {
    format!("({uv} + subtexel[{slot}])")
}

/// Emit the Fetch4 texel ordering through one native gather.
///
/// Fetch4 selects the point-addressed texel and its right/bottom neighbours.
/// Fetch4 ignores texldb/texldd/texldl LOD controls and always reads the base mip.
/// The half-texel shift converts that footprint to gather's bilinear footprint;
/// Metal returns bottom-left, bottom-right, top-right, top-left, whereas Fetch4
/// returns top-right, bottom-left, bottom-right, top-left in RGBA order.
pub(super) fn fetch4_sample(slot: u16, uv: &str, depth: bool, alpha: bool) -> String {
    let component = if depth {
        ""
    } else if alpha {
        ", int2(0), component::w"
    } else {
        ""
    };
    format!(
        "s{slot}.gather(samp{slot}, ({uv}) + 0.5 / float2(s{slot}.get_width(), s{slot}.get_height()){component}).zxyw"
    )
}

/// MSL expressions for texture stage `stage`'s 2×2 bump-environment matrix.
///
/// `D3DTSS_BUMPENVMAT00/01/10/11`, packed by the d3d9 side as a `float4`
/// `(m00, m01, m10, m11)` at `bump_env[stage*2]`. Returns
/// `(m00, m01, m10, m11)`. The SM1 bump instructions and the fixed-function
/// bump-environment stages read the same uniform.
pub(super) fn bump_matrix_exprs(stage: u16) -> (String, String, String, String) {
    let i = stage * 2;
    (
        format!("bump_env[{i}].x"),
        format!("bump_env[{i}].y"),
        format!("bump_env[{i}].z"),
        format!("bump_env[{i}].w"),
    )
}

/// MSL expressions for stage `stage`'s bump luminance scale/offset.
///
/// `D3DTSS_BUMPENVLSCALE`/`LOFFSET`, packed as `(lscale, loffset, 0, 0)` at
/// `bump_env[stage*2+1]`. Returns `(lscale, loffset)`.
pub(super) fn bump_lum_exprs(stage: u16) -> (String, String) {
    let i = stage * 2 + 1;
    (format!("bump_env[{i}].x"), format!("bump_env[{i}].y"))
}

/// Texture kind bound to each vertex-fetch sampler slot.
///
/// The four `D3DVERTEXTEXTURESAMPLER0..3` slots (API stages 257..260) bind
/// whatever `SetTexture` last put there, which need not be the kind the
/// `vs_3_0` declared with `dcl_2d` / `dcl_cube` / `dcl_volume`. The vertex
/// emitter types the `[[texture(n)]]` argument and picks the sample coordinate
/// swizzle from these masks instead of from the declaration, so the Metal
/// binding always matches the texture the draw actually binds. A slot with
/// neither bit set is 2D, which is also what an unbound slot gets: the black
/// fallback the draw path binds there is 2D as well.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct VsSamplerKinds {
    /// Bit `i` set ⇒ vertex slot `i` binds a volume (3D) texture.
    pub volume_mask: u8,
    /// Bit `i` set ⇒ vertex slot `i` binds a cube texture.
    pub cube_mask: u8,
    /// A slot the shader samples carries a texture LOD, a LOD bias or a finest level.
    ///
    /// Metal ignores a sampler's LOD clamps for a sample at an explicit level
    /// and has no sampler bias, so every `texldl` then reads its slot's row of
    /// the vertex LOD table on `VS_LOD_SLOT`
    /// (`sampler_state::VertexLodTable`) and samples
    /// `level(max(lod + offset, floor))`. The encoder derives it from the
    /// draw's vertex sampler states and the shader's `texldl` slots; the API
    /// sends false. A draw without it compiles the unchanged shader and binds
    /// nothing. Part of the VS library and disk keys.
    pub lod_table: bool,
}

impl VsSamplerKinds {
    /// Number of vertex texture fetch slots D3D9 defines.
    pub const SLOT_COUNT: u16 = 4;

    /// The texture kind bound at vertex slot `idx`.
    ///
    /// Record the kind bound at slot `idx`.
    ///
    /// `volume` and `cube` come straight off the bound texture, so at most one
    /// is true; both false is a 2D texture or an empty slot. Slots at or past
    /// [`Self::SLOT_COUNT`] are ignored (D3D9 defines exactly four).
    pub const fn set_slot(&mut self, idx: usize, volume: bool, cube: bool) {
        if idx >= Self::SLOT_COUNT as usize {
            return;
        }
        let bit = 1u8 << idx;
        self.volume_mask = if volume {
            self.volume_mask | bit
        } else {
            self.volume_mask & !bit
        };
        self.cube_mask = if cube {
            self.cube_mask | bit
        } else {
            self.cube_mask & !bit
        };
    }

    /// The texture kind bound at vertex slot `idx`.
    ///
    /// A texture is volume or cube or neither, so the two masks never share a
    /// bit; the order below only settles a mask a caller built wrong. Slots at
    /// or past [`Self::SLOT_COUNT`] read as 2D.
    #[must_use]
    pub const fn kind(self, idx: u16) -> TextureType {
        if idx >= Self::SLOT_COUNT {
            return TextureType::Texture2D;
        }
        let bit = 1u8 << idx;
        if (self.volume_mask & bit) != 0 {
            TextureType::Texture3D
        } else if (self.cube_mask & bit) != 0 {
            TextureType::TextureCube
        } else {
            TextureType::Texture2D
        }
    }
}

#[derive(Debug)]
pub enum EmitError {
    WrongShaderType,
    UnsupportedInstruction(String),
    UnsupportedRegisterKind(String),
}

/// MSL declaration of the per-draw position fixup uniform, emitted ahead of every vertex function.
///
/// `(x, y) = (1/vp_w, -1/vp_h)` is the half-pixel shift, `z` selects the
/// fixed-function RHW depth clamp, `w` is render pixels per logical pixel,
/// and `depth_bias` is `D3DRS_DEPTHBIAS` as a clip-space offset
/// (`crate::convert::d3d_depth_bias_to_clip`). The encoder packs the same
/// five floats in `emit_draw`; the two move in lock-step.
pub const POS_FIXUP_MSL: &str = "struct PosFixup {\n    float x;\n    float y;\n    float z;\n    float w;\n    float depth_bias;\n};\n\n";

/// The epilogue lines that apply `D3DRS_DEPTHBIAS` to the clip-space position.
///
/// Scaled by `.w` so the offset is constant after the perspective divide.
/// D3D9 biases a fragment after clipping and clamps the result to the depth
/// range, so a bias never removes geometry: a vertex inside the depth range
/// is clamped back into it, where the sum alone would hand a quad on the far
/// plane under a positive bias (or one on the near plane under a negative
/// one) to the clipper. A vertex outside the range keeps the plain sum, so a
/// triangle crossing a plane is still clipped and its visible part carries
/// the full bias. Shared by both vertex emitters so the two stay
/// byte-identical.
pub const POS_FIXUP_DEPTH_BIAS_MSL: &str = concat!(
    "    float4 _pos = out.position;\n",
    "    float _depth_biased = _pos.z + pos_fixup.depth_bias * _pos.w;\n",
    "    _pos.z = select(_depth_biased, clamp(_depth_biased, 0.0, _pos.w), _pos.z >= 0.0 && _pos.z <= _pos.w);\n",
    "    out.position = _pos;\n",
);

/// The VS / PS entry-point names of every library the layer builds.
///
/// One name per stage keeps the entry point out of what tells two bodies
/// apart: keys whose shaders emit the same text emit the same MSL and share
/// one library (`CachedKind::entry_name`). Xcode tells the libraries apart by
/// their labels, which carry the body id.
pub const VS_ENTRY: &str = "mtld3d_vs";
pub const PS_ENTRY: &str = "mtld3d_ps";

/// Emit MSL for a vertex shader with every input provided, no clip planes and 2D vertex samplers.
///
/// # Errors
///
/// See [`emit_vs_programmable_with`].
pub fn emit_vs_programmable(vs: &DxsoProgram) -> Result<String, EmitError> {
    emit_vs_programmable_with(vs, u16::MAX, 0, VsSamplerKinds::default())
}

/// Emit MSL for a vertex shader under the draw's inputs, clip planes and vertex sampler kinds.
///
/// # Errors
///
/// [`EmitError::WrongShaderType`] if `vs.shader_type` isn't [`ShaderType::Vertex`];
/// [`EmitError::UnsupportedInstruction`] for opcodes not yet lowered;
/// [`EmitError::UnsupportedRegisterKind`] for register classes outside the
/// SM2/SM3 set we model.
pub fn emit_vs_programmable_with(
    vs: &DxsoProgram,
    provided_mask: u16,
    clip_plane_count: u8,
    sampler_kinds: VsSamplerKinds,
) -> Result<String, EmitError> {
    if vs.shader_type != ShaderType::Vertex {
        return Err(EmitError::WrongShaderType);
    }
    let mut out = String::new();
    w(&mut out, "#include <metal_stdlib>\n");
    w(&mut out, "using namespace metal;\n\n");
    emit_vertex_in(&mut out, vs, provided_mask);
    let outputs = VsOutputs::build(vs);
    emit_varyings(
        &mut out,
        false,
        clip_plane_count,
        outputs.as_ref().map_or(&[], VsOutputs::extras),
    );
    w(&mut out, POS_FIXUP_MSL);
    w(&mut out, crate::vs_draw::VS_DRAW_MSL);
    emit_scalar_ops(&mut out, vs);
    emit_const_rel_helper(&mut out, vs);
    emit_vs_function(
        &mut out,
        vs,
        &VsFunctionKey {
            provided_mask,
            clip_plane_count,
            sampler_kinds,
        },
        outputs.as_ref(),
    )?;
    Ok(out)
}

/// `rcp`, `rsq` and `log` as MSL functions with a finite result for a zero operand.
///
/// D3D9 multiplies by the rule that 0 times anything is 0, so a program may
/// scale the reciprocal or the logarithm of zero by zero. With an infinite
/// result that product is NaN in IEEE arithmetic.
///
/// 1e19 is above the `rsqrt` of every normal float (at most 2^63), and its
/// square is finite. `FLT_MAX` would not do: fast math folds a program's
/// constant factors into it, and the overflow is infinite again. Operands below
/// the normal range count as zero, as their reciprocal can overflow too.
const SCALAR_OPS_MSL: &str = "\
inline float mtld3d_rcp(float x) {
    return abs(x) < FLT_MIN ? 1e19 : 1.0 / x;
}

inline float mtld3d_rsq(float x) {
    return x < FLT_MIN ? 1e19 : rsqrt(x);
}

inline float mtld3d_log(float x) {
    return x < FLT_MIN ? -1e19 : log2(x);
}

";

/// Emit [`SCALAR_OPS_MSL`] for a program that calls one of its functions.
fn emit_scalar_ops(out: &mut String, prog: &DxsoProgram) {
    let used = prog.all_instructions().any(|inst| {
        matches!(
            inst.opcode,
            Opcode::Rcp | Opcode::Rsq | Opcode::Log | Opcode::LogP
        )
    });
    if used {
        w(out, SCALAR_OPS_MSL);
    }
}

/// Relative constant addressing (`c[a0.<comp> + N]`) must index the FULL constant space.
///
/// That includes `def`-declared constants. Those are emitted as scalar `c{n}`
/// locals (cheap direct reads), so the dynamic index can't reach them through
/// the uniform buffer alone — slots a shader `def`s but the app never uploads
/// would read zero. Emit a lookup helper that returns the `def` value for any
/// matching register index and falls back to the uniform buffer (`cb`)
/// otherwise. Only emitted when the shader both uses relative addressing and
/// declares at least one `def` constant; the `load_src` rel-addr path routes
/// through it under the same condition.
fn emit_const_rel_helper(out: &mut String, prog: &DxsoProgram) {
    if !prog.uses_relative_const_addressing() || prog.def_constants.is_empty() {
        return;
    }
    w(
        out,
        "inline float4 mtld3d_const_rel(int idx, constant float4 *cb) {\n",
    );
    w(out, "    switch (idx) {\n");
    for def in &prog.def_constants {
        let v = def.value;
        let _ = writeln!(
            out,
            "        case {idx}: return float4({x}, {y}, {z}, {w});",
            idx = def.reg.index,
            x = fmt_float(v[0]),
            y = fmt_float(v[1]),
            z = fmt_float(v[2]),
            w = fmt_float(v[3])
        );
    }
    w(out, "        default: break;\n");
    w(out, "    }\n");
    // Clamp the fallback index into the D3D9 const-register range so a negative
    // or out-of-range `a0` can never index the uniform buffer out of bounds.
    let _ = writeln!(
        out,
        "    return cb[clamp(idx, 0, {})];",
        relative_float_register_ceiling(prog)
    );
    w(out, "}\n\n");
}

/// The last float constant register a relative read of `prog` may reach.
///
/// `c255` unless `prog` is a vertex shader naming a register past it. Only a
/// software or mixed device accepts such a shader, and its file runs to
/// `c8191`; every shader a hardware device accepts keeps the `c255` ceiling.
fn relative_float_register_ceiling(prog: &DxsoProgram) -> u32 {
    let software = prog.shader_type == ShaderType::Vertex
        && prog
            .max_float_register()
            .is_some_and(|max| u32::from(max) >= MAX_VERTEX_SHADER_CONST);
    if software {
        MAX_SOFTWARE_VERTEX_SHADER_CONST - 1
    } else {
        MAX_VERTEX_SHADER_CONST - 1
    }
}

/// Emit MSL for a pixel shader under `variant`.
///
/// # Errors
///
/// [`EmitError::WrongShaderType`] if `ps.shader_type` isn't [`ShaderType::Pixel`];
/// [`EmitError::UnsupportedInstruction`] / [`EmitError::UnsupportedRegisterKind`]
/// per [`emit_vs_programmable_with`].
pub fn emit_ps_programmable(ps: &DxsoProgram, variant: VariantKey) -> Result<String, EmitError> {
    if ps.shader_type != ShaderType::Pixel {
        return Err(EmitError::WrongShaderType);
    }
    let mut out = String::new();
    w(&mut out, "#include <metal_stdlib>\n");
    w(&mut out, "using namespace metal;\n\n");
    let inputs = PsInputs::build(ps, variant.linked_input_mask);
    emit_varyings(
        &mut out,
        variant.flags.contains(VariantFlags::FLAT_SHADE),
        0,
        inputs.extras(),
    );
    emit_scalar_ops(&mut out, ps);
    emit_const_rel_helper(&mut out, ps);
    if variant.flags.contains(VariantFlags::SRGB_WRITE) {
        emit_srgb_write_helper(&mut out);
    }
    if variant.flags.contains(VariantFlags::VPOS_SCALE) && ps.reads_vpos() {
        w(&mut out, crate::ps_draw::PS_DRAW_MSL);
    }
    emit_ps_function(&mut out, ps, variant, &inputs)?;
    Ok(out)
}

fn w(out: &mut String, s: &str) {
    out.push_str(s);
}

/// Emit the linear→sRGB OETF helper for `D3DRS_SRGBWRITEENABLE`.
///
/// Emitted only for a colour target whose format takes the sRGB write but
/// whose sRGB twin view Metal declined, where the RT stays at its plain pixel
/// format and the encode can only happen in the pixel shader, on the final
/// colour rgb (alpha is left linear). Per channel this is the standard sRGB
/// transfer function:
/// `c <= 0.0031308 ? 12.92*c : 1.055*c^(1/2.4) - 0.055`.
/// `select(hi, lo, cond)` returns `cond ? lo : hi` per component; the `pow`
/// domain is guarded with `max(c, 0)` so a negative lane never yields a NaN
/// (that lane always selects the linear branch anyway). Shared by the FF PS
/// emitter (`ff::emit_ps_ff`).
pub fn emit_srgb_write_helper(out: &mut String) {
    w(
        out,
        "static inline float3 mtld3d_linear_to_srgb(float3 c) {\n",
    );
    w(out, "    float3 lo = 12.92 * c;\n");
    w(
        out,
        "    float3 hi = 1.055 * pow(max(c, float3(0.0)), 1.0 / 2.4) - 0.055;\n",
    );
    w(out, "    return select(hi, lo, c <= 0.0031308);\n");
    w(out, "}\n\n");
}

// ── Vertex input struct ──
// One attribute per semantic declaration on an input register. Width is always
// float4 in MSL; Metal fills missing components from the attribute format.

fn emit_vertex_in(out: &mut String, vs: &DxsoProgram, provided_mask: u16) {
    w(out, "struct VertexIn {\n");
    for decl in &vs.declarations {
        if let Declaration::Semantic { reg, .. } = decl
            && reg.kind == RegKind::Input
        {
            // Only declare attributes the vertex declaration provides; an omitted
            // input is read as float4(0) in the body, so there is no descriptor
            // slot to back it.
            if reg.index >= 16 || (provided_mask & (1u16 << reg.index)) != 0 {
                let _ = writeln!(
                    out,
                    "    float4 v{idx} [[attribute({idx})]];",
                    idx = reg.index
                );
            }
        }
    }
    w(out, "};\n\n");
}

// ── Varyings ──
// Always emits a fixed shape. Unwritten fields have undefined value in the VS
// return; Metal's pipeline validation doesn't complain, and unused inputs get
// dead-code-eliminated by the MSL compiler.

fn emit_varyings(out: &mut String, flat: bool, clip_planes: u8, extras: &[Semantic]) {
    w(out, "struct Varyings {\n");
    // `invariant` (the analog of an `Invariant` decoration on a SPIR-V
    // `gl_Position` output) keeps the clip-space position identical when the
    // same vertex shader runs in different pipelines (with
    // `setPreserveInvariance(true)` at VS compile time), which multipass
    // rendering relies on. It does not make the FF and programmable pipelines
    // agree bit-for-bit; see the `Dp3`/`Dp4` emission for why cross-shader
    // bit-invariance is not the goal.
    w(out, "    float4 position [[position, invariant]];\n");
    // Secondary POSITION semantic (`dcl_positionN`, N>=1) as an interpolated
    // user varying — a VS may output it and a PS read it, distinct from the
    // clip-space `[[position]]`. Bare field (no `[[user(N)]]`), so it MUST stay
    // at the same declaration index in `ff::emit_varyings` for FF↔programmable
    // stage-in linkage.
    w(out, "    float4 position1;\n");
    // SM3 declares texture coordinates by usage index up to 15; sixteen slots
    // keep every `dcl_texcoordN` linkable and stay well inside Metal's
    // fragment-input budget.
    for i in 0..16 {
        let _ = writeln!(out, "    float4 texcoord{i};");
    }
    // `[[flat]]` on the PS input takes diffuse/specular from the provoking
    // (first) vertex (D3DSHADE_FLAT). Only emitted on the PS struct — the
    // VS-output qualifier is ignored by Metal (the fragment-input qualifier
    // governs), and `flat` is always false for VS emission, so FF↔programmable
    // stage-in linkage by field index is preserved.
    let q = if flat { " [[flat]]" } else { "" };
    for i in 0..2 {
        let _ = writeln!(out, "    float4 color{i}{q};");
    }
    // Fog varying — must match `ff::emit_varyings` so FF / programmable
    // pipelines are swappable at the VS↔PS boundary.
    w(out, "    float4 fog;\n");
    // NDC depth for the table-fog Z source — see `ff::emit_varyings` for why
    // this is not `in.position.z` (Metal folds the rasterizer depth bias into
    // the fragment `[[position]]`).
    w(out, "    float fog_z [[center_no_perspective]];\n");
    // VS point-size output for point-sprite primitives. `[[point_size]]`
    // is a VS-only attribute Metal consumes during rasterization for
    // point primitives; it's ignored on triangles and not propagated
    // into fragment input. Always-present so VS and PS struct layouts
    // stay aligned (FF + programmable mix-and-match).
    w(out, "    float point_size [[point_size]];\n");
    // SM3 semantics outside the members above (NORMAL, TANGENT, COLOR2, …),
    // one member each, named after the semantic. Metal links a vertex output
    // to a fragment input by member name, so the two structs may differ
    // here: the VS declares every extra it outputs, the PS only those the
    // bound VS outputs (see `dxso::link`).
    link::write_extra_members(out, extras);
    // User clip planes: one `[[clip_distance]]` lane per enabled plane, a
    // VS-only output the rasterizer consumes (a fragment with any negative
    // lane is discarded). Metal rejects the attribute on a fragment input,
    // so the PS struct is emitted with `clip_planes == 0`; Metal links the
    // two structs by member name, so the VS-side extra member is fine.
    // MSL puts the attribute between the name and the array dimension.
    if clip_planes > 0 {
        let _ = writeln!(
            out,
            "    float clip_distance [[clip_distance]] [{clip_planes}];"
        );
    }
    w(out, "};\n\n");
}

// ── VS function ──

/// Per-variant inputs to [`emit_vs_function`].
///
/// The vertex signature depends on more than the parsed program: which vertex
/// attributes the declaration provides, how many user clip planes the draw
/// enables, and the texture kind bound at each vertex fetch slot. Bundled so
/// the emitter takes one parameter instead of three positional integers of
/// near-identical type.
struct VsFunctionKey {
    provided_mask: u16,
    clip_plane_count: u8,
    sampler_kinds: VsSamplerKinds,
}

fn emit_vs_function(
    out: &mut String,
    vs: &DxsoProgram,
    key: &VsFunctionKey,
    outputs: Option<&VsOutputs>,
) -> Result<(), EmitError> {
    let provided_mask = key.provided_mask;
    let clip_plane_count = key.clip_plane_count;
    let _ = writeln!(out, "vertex Varyings {VS_ENTRY}(");
    w(out, "    VertexIn in [[stage_in]],\n");
    let _ = write!(
        out,
        "    constant float4 *vs_c [[buffer({VS_FLOAT_CONST_SLOT})]]"
    );
    // Half-pixel rasterization fixup uniform:
    // `(1/vp_w, -1/vp_h, depth_clamp, render_scale)`, supplied per-draw by
    // the encoder from the live viewport. Read by the position epilogue below
    // and by the point-size epilogue, which uses `.w` to convert a logical
    // length to render pixels. The three uniform slots sit above the sixteen
    // vertex-stream slots (stream `n` binds at buffer `n`), so neither an app
    // stream nor an app-uploaded constant can collide with them: D3D9 float
    // consts are rows of vs_c.
    let _ = write!(
        out,
        ",\n    constant PosFixup &pos_fixup [[buffer({VS_POS_FIXUP_SLOT})]]"
    );
    // Per-draw point state (`crate::vs_draw`): the `D3DRS_POINTSIZE` default
    // for a shader that never writes `oPts`, and the `POINTSIZE_MIN/MAX`
    // clamp applied to whichever size wins.
    let _ = write!(
        out,
        ",\n    constant VsDraw &vs_draw [[buffer({VS_DRAW_SLOT})]]"
    );
    // A dynamic integer constant (typically a `loop aL, iN` / `rep iN` counter
    // fed by SetVertexShaderConstantI) reads the runtime int4 buffer.
    if vs.uses_dynamic_int_constants() {
        let _ = write!(
            out,
            ",\n    constant int4 *vs_i [[buffer({VS_INT_CONST_SLOT})]]"
        );
    }
    // A dynamic boolean constant (a `bN` no `defb` defines, fed by
    // SetVertexShaderConstantB, typically the condition of a static `if`)
    // reads bit N of the runtime bitmask.
    if vs.uses_dynamic_bool_constants() {
        let _ = write!(
            out,
            ",\n    constant uint &vs_b [[buffer({VS_BOOL_CONST_SLOT})]]"
        );
    }
    // Vertex texture fetch (`vs_3_0`): every declared sampler becomes a
    // texture/sampler argument pair, same names as the fragment side so the
    // shared sample-expression path serves both stages. The model only
    // allows `texldl` (explicit LOD), which is also the only sample form
    // MSL permits in a vertex function. Depth-format bindings are not
    // routed to the vertex stage, so the only per-slot override is the kind
    // of texture the draw binds there.
    let samplers = bound_vs_samplers(vs, key.sampler_kinds);
    for (idx, ty) in &samplers {
        let tex_ty = msl_texture_type(*ty);
        let _ = write!(
            out,
            ",\n    {tex_ty} s{idx} [[texture({idx})]],\n    sampler samp{idx} [[sampler({idx})]]"
        );
    }
    // The per-slot `(offset, floor)` rows every `texldl` applies to the level
    // it names (see `VsSamplerKinds::lod_table`).
    let lod_table = key.sampler_kinds.lod_table && !samplers.is_empty();
    if lod_table {
        let _ = write!(
            out,
            ",\n    constant float2 *vs_lod [[buffer({VS_LOD_SLOT})]]"
        );
    }
    w(out, "\n) {\n");
    // Temporaries start at zero, so a register read before any write (a
    // partly written output alpha, say) yields 0 rather than whatever the
    // GPU register held.
    w(out, "    float4 r[32] = {};\n");
    // D3D9 address register `a0`. SM2 has exactly one int4 a0; the emitter
    // allocates one int4 local so `mova` / `c[a0.x + N]` / reading `a0`
    // directly all go through the same identifier. Zero-init so early
    // reads before any `mova` produce a defined value.
    w(out, "    int4 a = int4(0);\n");
    // SM3 predicate register p0 — written by `setp_<cmp>`, read by
    // predicated instructions and `breakp`. Default false so reads
    // before any setp produce a defined value (predicated writes are
    // skipped, predicated reads return 0).
    w(out, "    bool4 p0 = bool4(false);\n");
    w(out, "    Varyings out;\n");
    w(out, "    out.position = float4(0.0);\n");
    // Secondary POSITION varying — defined default so a `dcl_position1` read
    // by a paired PS is never garbage when the VS leaves it unwritten.
    w(out, "    out.position1 = float4(0.0);\n");
    // D3D9 default vertex colours when the VS omits oD0/oD1: diffuse = opaque
    // white, specular = black. A shader that writes
    // oD0/oD1 overwrites these via register_write_target, so any shader emitting
    // diffuse/specular is unchanged.
    w(out, "    out.color0 = float4(1.0);\n");
    w(out, "    out.color1 = float4(0.0);\n");
    // A texture coordinate the VS never writes, or writes in part, reads as
    // zero in the lanes it left alone, as on D3D9 hardware. The FF emitter
    // zeroes its unwritten texcoords the same way; without this the paired PS
    // reads whatever the register held, which differs by device and by
    // unrelated changes to the shader.
    for i in 0..16 {
        let _ = writeln!(out, "    out.texcoord{i} = float4(0.0);");
    }
    // Default-initialize fog to 1.0 (unfogged) so shaders that never write
    // oFog pair safely with the FF PS fog-blend (`VERTEX_FOG`
    // would read garbage otherwise). Writes to oFog land here too, via
    // register_write_target's RastOut 1 → "out.fog" mapping.
    w(out, "    out.fog = float4(1.0);\n");
    // VS oPts / `dcl_psize` writes route through `_psize_storage` so
    // `store_dst`'s write_mask path applies cleanly even though the
    // Varyings field itself is scalar. Seeded with `D3DRS_POINTSIZE`, which
    // is the size D3D9 gives a point whose vertex shader never writes
    // `oPts`; extracted (clamped) to `out.point_size` at return.
    w(
        out,
        "    float4 _psize_storage = float4(vs_draw.point.x);\n",
    );
    // Discard sink for RastOut indices we don't route to a varying.
    // Writing to this local instead of `out.position` keeps the
    // position computation from being clobbered on the following line.
    w(out, "    float4 _rastout_discard = float4(0.0);\n");
    // SM3: the extra semantic members start at zero, and every output
    // register several semantics share gets its staging local.
    if let Some(outputs) = outputs {
        outputs.write_prologue(out);
    }

    for def in &vs.def_constants {
        let v = def.value;
        let _ = writeln!(
            out,
            "    float4 c{idx} = float4({x}, {y}, {z}, {w});",
            idx = def.reg.index,
            x = fmt_float(v[0]),
            y = fmt_float(v[1]),
            z = fmt_float(v[2]),
            w = fmt_float(v[3])
        );
    }
    for def in &vs.def_int_constants {
        let _ = writeln!(
            out,
            "    int4 i{idx} = int4({}, {}, {}, {});",
            def.value[0],
            def.value[1],
            def.value[2],
            def.value[3],
            idx = def.reg.index
        );
    }

    for def in &vs.def_bool_constants {
        let _ = writeln!(out, "    bool b{} = {};", def.reg.index, def.value);
    }

    let def_consts: BTreeSet<u16> = vs.def_constants.iter().map(|d| d.reg.index).collect();
    let def_int_consts: BTreeSet<u16> = vs.def_int_constants.iter().map(|d| d.reg.index).collect();
    let def_bool_consts: BTreeSet<u16> =
        vs.def_bool_constants.iter().map(|d| d.reg.index).collect();
    let subs = (!vs.subroutines.is_empty()).then_some(&vs.subroutines);
    let ctx = EmitContext::vs(&VsInit {
        major: vs.major,
        minor: vs.minor,
        samplers: (!samplers.is_empty()).then_some(&samplers),
        def_consts: &def_consts,
        def_int_consts: &def_int_consts,
        def_bool_consts: &def_bool_consts,
        vs_output_map: outputs.map(VsOutputs::targets),
        subroutines: subs,
        vs_provided_mask: provided_mask,
        lod_table,
    });
    for inst in &vs.instructions {
        translate_instruction(out, inst, &ctx)?;
    }
    // SM3: move each semantic out of a shared output register into its
    // member, before the fog fallback and the position epilogue read them.
    if let Some(outputs) = outputs {
        outputs.write_epilogue(out);
    }

    // SM1/SM2 clamp the vertex colour outputs (oD0/oD1) to [0,1] before
    // interpolation; SM3 does not clamp them (per the D3D9 shader-model
    // rules). Apply at the epilogue so per-instruction `out.color0 = …`
    // writes stay verbatim.
    if vs.major < 3 {
        w(out, "    out.color0 = saturate(out.color0);\n");
        w(out, "    out.color1 = saturate(out.color1);\n");
    }
    // D3D9 vertex fog with a programmable VS that never writes oFog takes the
    // per-vertex fog factor from the OUTPUT specular alpha instead. Only
    // statically fog-writing shaders keep the prologue's unfogged 1.0 default
    // (which then also covers a dynamically-skipped predicated oFog write).
    // `out.color1` defaults to 0.0, so a shader writing neither oFog nor oD1
    // is fully fogged — matching the D3D9 zero specular-alpha default.
    if !vs_writes_fog(vs, outputs) {
        w(out, "    out.fog = float4(out.color1.w);\n");
    }
    // User clip planes are clip-space for the programmable pipeline: one
    // distance per enabled plane against the shader's own `oPos`, taken
    // before the half-pixel fixup below so the plane sees the position the
    // application computed, which is the space D3D9 defines the planes in.
    for i in 0..clip_plane_count {
        let _ = writeln!(
            out,
            "    out.clip_distance[{i}] = dot(out.position, vs_draw.clip[{i}]);"
        );
    }
    // Half-pixel rasterization fixup (see the buffer-13 `pos_fixup` arg): shift
    // the clip-space position half a pixel right (+x) and down (−y in Metal's
    // +y-up NDC) so on-boundary geometry matches the D3D9 reference.
    // `pos_fixup.xy = (1/vp_w, -1/vp_h)`; scaled by `.w` so the offset
    // survives the perspective divide. Applied after every instruction so
    // per-op `oPos` writes stay verbatim.
    w(out, "    out.position.x += pos_fixup.x * out.position.w;\n");
    w(out, "    out.position.y += pos_fixup.y * out.position.w;\n");
    // NDC depth for the table-fog Z source (see the Varyings decl).
    w(out, "    out.fog_z = out.position.z / out.position.w;\n");
    // `D3DRS_DEPTHBIAS` (see `POS_FIXUP_MSL`). After `fog_z`, which stays
    // unbiased because the table-fog source adds the raw bias itself.
    w(out, POS_FIXUP_DEPTH_BIAS_MSL);
    // `D3DRS_POINTSIZE_MIN/MAX` clamp the final size whether it came from
    // the shader (`oPts` / `dcl_psize`) or the render-state default. The
    // clamp runs in the logical pixels D3D9 states every point size in, and
    // `pos_fixup.w` then converts the result to the render pixels
    // `[[point_size]]` is measured in (an identity unless `render.scale`
    // shrank the bound target).
    w(
        out,
        "    out.point_size = clamp(_psize_storage.x, vs_draw.point.y, vs_draw.point.z) * pos_fixup.w;\n",
    );
    w(out, "    return out;\n");
    w(out, "}\n");
    Ok(())
}

/// Whether any instruction (main body or subroutine) writes the fog output.
///
/// `oFog` (`RastOut` index 1) in SM1/SM2, or the lane of the output register
/// `dcl`-ed with `FOG0` in SM3. An SM3 output write without a matching dcl is
/// sunk, so it does not count.
fn vs_writes_fog(vs: &DxsoProgram, outputs: Option<&VsOutputs>) -> bool {
    vs.instructions
        .iter()
        .chain(vs.subroutines.values().flatten())
        .filter_map(|inst| inst.dst.as_ref())
        .any(|dst| {
            if let Some(outputs) = outputs {
                return outputs.writes_fog(*dst);
            }
            dst.reg.kind == RegKind::RastOut && dst.reg.index == 1
        })
}

// ── PS function ──

/// Redirect every texture-coordinate varying at the point coordinate.
///
/// D3D9 point sprites (`D3DRS_POINTSPRITEENABLE`) texture each point as a
/// full quad: the rasterizer replaces all eight texture-coordinate sets with
/// the fragment's position inside the point, `(0,0)` at the top left and
/// `(1,1)` at the bottom right, which is also Metal's `[[point_coord]]`
/// convention. The body keeps reading `in.texcoordN`, so the substitution
/// happens on a local copy of the stage input. Shared by the FF and DXSO
/// pixel-shader emitters.
pub fn write_point_sprite_prologue(out: &mut String) {
    w(out, "    Varyings in = in_stage;\n");
    for i in 0..8 {
        let _ = writeln!(
            out,
            "    in.texcoord{i} = float4(point_coord.x, point_coord.y, 0.0, 0.0);"
        );
    }
}

/// Declared VS sampler slots and their texture dimensionality.
///
/// Vertex texture fetch: only `vs_3_0` can declare samplers (four slots,
/// `D3DVERTEXTEXTURESAMPLER0..3` on the API side, `s0..s3` in bytecode),
/// and only `texldl` may read them. The runtime binds the matching
/// vertex-stage texture and sampler for each entry.
#[must_use]
pub fn declared_vs_samplers(vs: &DxsoProgram) -> BTreeMap<u16, TextureType> {
    let mut samplers: BTreeMap<u16, TextureType> = BTreeMap::new();
    for decl in &vs.declarations {
        if let Declaration::Sampler { texture_type, reg } = decl {
            samplers.insert(reg.index, *texture_type);
        }
    }
    samplers
}

/// The VS sampler slots the shader declares, typed by the bound texture.
///
/// The vertex twin of [`bound_ps_samplers`]: which slots exist comes from the
/// `dcl_<dim>` set, each slot's type from [`VsSamplerKinds::kind`]. Drives the
/// vertex function's `[[texture(n)]]` arguments and the coordinate swizzle at
/// every `texldl` site.
fn bound_vs_samplers(vs: &DxsoProgram, kinds: VsSamplerKinds) -> BTreeMap<u16, TextureType> {
    let mut samplers = declared_vs_samplers(vs);
    for (idx, ty) in &mut samplers {
        let bound = kinds.kind(*idx);
        if *ty == TextureType::Unknown {
            mtld3d_shared::log_once_warn!(target: super::LOG_TARGET,
                "dxso: vertex sampler s{idx} declares an unknown TextureType → binding {bound:?}"
            );
        } else if *ty != bound {
            mtld3d_shared::log_once_info_by!(target: super::LOG_TARGET,
                key: u64::from(*idx),
                "dxso: vertex sampler s{idx} declares {ty:?} but is bound to {bound:?} → fetching \
                 from the bound texture"
            );
        }
        *ty = bound;
    }
    samplers
}

/// The MSL texture type an emitted vertex sampler argument carries.
///
/// A declaration the parser could not classify samples as 2D, which is what
/// every `vs_3_0` vertex fetch a title issues uses.
const fn msl_texture_type(ty: TextureType) -> &'static str {
    match ty {
        TextureType::TextureCube => "texturecube<float>",
        TextureType::Texture3D => "texture3d<float>",
        TextureType::Texture2D | TextureType::Unknown => "texture2d<float>",
    }
}

/// Declared PS sampler slots and their texture dimensionality.
///
/// The single source of truth for which `[[texture(n)]]`/`[[sampler(n)]]`
/// arguments the fragment function carries and their type: the emitter builds
/// the signature from this, and the encoder binds an opaque-black fallback to
/// any declared slot the game left unbound. SM2/SM3 read the explicit
/// `dcl_<dim> sN`; SM1 has no sampler dcl, so a 2D sampler is synthesized for
/// every stage a sampling op targets (dimensionality is not encoded in SM1
/// bytecode, and 2D matches every conformance case).
#[must_use]
pub fn declared_ps_samplers(ps: &DxsoProgram) -> BTreeMap<u16, TextureType> {
    let mut samplers: BTreeMap<u16, TextureType> = BTreeMap::new();
    for decl in &ps.declarations {
        if let Declaration::Sampler { texture_type, reg } = decl {
            samplers.insert(reg.index, *texture_type);
        }
    }
    if ps.major == 1 {
        for inst in &ps.instructions {
            if sm1_op_samples(inst.opcode)
                && let Some(d) = inst.dst.as_ref()
            {
                samplers
                    .entry(d.reg.index)
                    .or_insert(TextureType::Texture2D);
            }
        }
    }
    samplers
}

/// Sampler slots a `texldl` names, bit `i` for `s<i>`.
///
/// Metal ignores a sampler's LOD clamps for a sample at an explicit level, so
/// these are the slots whose stage state the shader applies itself: through
/// the pixel `lod_bias` rows `.z` and `.w`, or for a `vs_3_0` the vertex
/// `vs_lod` rows (`VsSamplerKinds::lod_table`). The encoder keys either table
/// on them, so a stage clamp the shader cannot observe mints no variant.
/// Subroutine bodies count, since the emitter inlines them.
#[must_use]
pub fn explicit_lod_samplers(program: &DxsoProgram) -> u16 {
    program
        .instructions
        .iter()
        .chain(program.subroutines.values().flatten())
        .filter(|inst| inst.opcode == Opcode::TexLdL)
        .filter_map(|inst| inst.srcs.get(1))
        .filter(|sampler| sampler.reg.index < 16)
        .fold(0, |mask, sampler| mask | (1u16 << sampler.reg.index))
}

/// The texture kind sampler slot `idx` reads, taken from the live bindings.
///
/// D3D9 samples the texture the application bound rather than the kind the
/// shader's `dcl_<dim>` names: a `dcl_2d` slot carrying a volume texture reads
/// the volume, and a `dcl_volume` slot carrying a 2D texture reads the 2D
/// texture. The declaration therefore decides only which slots exist. A slot
/// with nothing bound leaves every mask bit clear and reads the 1x1 black
/// texture the encoder binds for it, which is 2D for the same reason.
#[must_use]
pub const fn bound_sampler_type(variant: VariantKey, idx: u16) -> TextureType {
    if idx >= 16 {
        return TextureType::Texture2D;
    }
    let bit = 1u16 << idx;
    if (variant.volume_sampler_mask & bit) != 0 {
        TextureType::Texture3D
    } else if (variant.cube_sampler_mask & bit) != 0 {
        TextureType::TextureCube
    } else {
        TextureType::Texture2D
    }
}

/// The PS sampler slots the shader declares, typed by the bound texture.
///
/// The single source of truth for the fragment function's `[[texture(n)]]`
/// arguments: which slots exist comes from the `dcl_<dim>` set, each slot's
/// type from [`bound_sampler_type`]. Drives the argument list, the coordinate
/// swizzle at every sample site, and the gradient overload `texldd` picks.
fn bound_ps_samplers(ps: &DxsoProgram, variant: VariantKey) -> BTreeMap<u16, TextureType> {
    let mut samplers = declared_ps_samplers(ps);
    for (idx, ty) in &mut samplers {
        let bound = bound_sampler_type(variant, *idx);
        if *ty == TextureType::Unknown {
            mtld3d_shared::log_once_warn!(target: super::LOG_TARGET,
                "dxso: sampler s{idx} declares an unknown TextureType → binding {bound:?}"
            );
        } else if *ty != bound {
            mtld3d_shared::log_once_info_by!(target: super::LOG_TARGET,
                key: u64::from(*idx),
                "dxso: sampler s{idx} declares {ty:?} but is bound to {bound:?} → sampling the \
                 bound texture"
            );
        }
        *ty = bound;
    }
    samplers
}

fn emit_ps_function(
    out: &mut String,
    ps: &DxsoProgram,
    variant: VariantKey,
    inputs: &PsInputs,
) -> Result<(), EmitError> {
    // PS 2.0 DCL usage is structural only — the register kind fixes the
    // semantic: `RegKind::Input` is v0..vN (COLOR0..COLORN per D3D9 SM2),
    // `RegKind::Addr` is t0..tN (read via `in.texcoord{index}` in
    // `register_read_expr`, no map entry needed). PS 3.0 unifies inputs under
    // `RegKind::Input` and links each by its `dcl_<usage><index> vN.mask`
    // semantic; `inputs` holds the read expression of every input register.
    // The declared sampler set drives the fragment-function signature, typed
    // by the texture each slot is bound to. Shared with the encoder's
    // unbound-slot fallback so the MSL and the bind side cannot disagree on
    // which slots exist or their type.
    let samplers = bound_ps_samplers(ps, variant);

    // SM3 PS dedicated registers: `MiscType` reg 0 = vPos (screen-space
    // pixel coord), reg 1 = vFace (front-facing flag). Identified by
    // register index, not the dcl usage — the D3D9 spec allows the
    // dcl token's usage to be Position/Face but the index is the
    // canonical disambiguator.
    let has_vpos = ps.reads_vpos();
    let mut has_vface = false;
    for decl in &ps.declarations {
        if let Declaration::Semantic { reg, .. } = decl
            && reg.kind == RegKind::MiscType
        {
            match reg.index {
                0 => {}
                1 => has_vface = true,
                other => {
                    mtld3d_shared::log_once_warn_by!(
                        target: super::LOG_TARGET,
                        key: u64::from(other),
                        "dxso: PS3 MiscType reg {other} unrecognized (only 0=vPos, 1=vFace) → reads return zero"
                    );
                }
            }
        }
    }
    let vpos_scaled = has_vpos && variant.flags.contains(VariantFlags::VPOS_SCALE);
    // SM2/SM3 oDepth: the PS function must return a struct binding
    // both `oC0 [[color(0)]]` and `oDepth [[depth(any)]]` instead of
    // a bare float4. Pre-scan so we only pay the struct cost when the
    // shader actually writes oDepth (most don't). A write inside a
    // subroutine counts: `call` inline-expands it into this function. Both
    // the explicit write and the SM1 side-effect ops route through the
    // `_depth_storage` / `PsOut` path below.
    let has_depth_out = ps.writes_depth();
    // The value is still computed (writes route through `_depth_storage`),
    // but it only reaches `[[depth(any)]]` when the pass has a depth
    // attachment: see `VariantFlags::NO_DEPTH_ATTACHMENT`.
    let exports_depth = has_depth_out && !variant.flags.contains(VariantFlags::NO_DEPTH_ATTACHMENT);
    // Colour outputs. `written` is what the bytecode stores to; `exported` is
    // the subset the render pass can receive (bit 0 always). A bare `float4`
    // return covers the common single-output case; anything else returns a
    // `PsOut` struct with one `[[color(i)]]` member per exported slot. Locals
    // exist for every written register so a non-exported write still has a
    // target.
    let written_colors = ps.color_out_mask();
    let exported_colors = (written_colors & variant.color_out_mask) | 1;
    let color_local_count = 8 - written_colors.leading_zeros().min(7);
    let writes_sample_mask = variant.flags.contains(VariantFlags::SAMPLE_MASK);
    let returns_struct = exports_depth || exported_colors != 1 || writes_sample_mask;
    if returns_struct {
        w(out, "struct PsOut {\n");
        for i in 0..4u32 {
            if exported_colors & (1 << i) != 0 {
                let _ = writeln!(out, "    float4 oC{i} [[color({i})]];");
            }
        }
        if exports_depth {
            w(out, "    float oDepth [[depth(any)]];\n");
        }
        if writes_sample_mask {
            w(out, "    uint oMask [[sample_mask]];\n");
        }
        w(out, "};\n\n");
    }

    // texbem/texbeml/bem read the per-stage bump-environment matrix +
    // luminance scale/offset from a dedicated PS uniform (buffer 12), packed
    // d3d9-side from the texture-stage state. Emitted only when such an op is
    // present so non-bump shaders carry no extra binding.
    let has_bump_env = ps
        .instructions
        .iter()
        .any(|i| matches!(i.opcode, Opcode::TexBem | Opcode::TexBemL | Opcode::Bem));

    if returns_struct {
        let _ = writeln!(out, "fragment PsOut {PS_ENTRY}(");
    } else {
        let _ = writeln!(out, "fragment float4 {PS_ENTRY}(");
    }
    let point_sprite = variant.flags.contains(VariantFlags::POINT_SPRITE);
    if point_sprite {
        // Point sprite: the varyings arrive under another name so the body's
        // `in.texcoordN` reads can be redirected at the point coordinate
        // through a local copy (see the prologue below).
        w(out, "    Varyings in_stage [[stage_in]],\n");
        w(out, "    float2 point_coord [[point_coord]],\n");
    } else {
        w(out, "    Varyings in [[stage_in]],\n");
    }
    w(out, "    constant float4 *ps_c [[buffer(15)]]");
    let alpha_test_active = variant.alpha_func != 0 && variant.alpha_func != 8;
    if alpha_test_active {
        w(out, ",\n    constant float &alpha_ref [[buffer(14)]]");
    }
    if fog_blend_active(variant) {
        w(out, ",\n    constant float4 *fog_data [[buffer(13)]]");
    }
    if has_bump_env {
        w(out, ",\n    constant float4 *bump_env [[buffer(12)]]");
    }
    // Per-slot `D3DSAMP_MIPMAPLODBIAS`, one `float4` row per sampler slot.
    // Metal samplers carry no LOD bias, so the sample sites apply it; the
    // argument exists only for the biased variant.
    if variant.flags.contains(VariantFlags::LOD_BIAS) {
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
    // The render-scale uniform behind a scaled `vPos` read; only a shader
    // that declares the register into a scaled target takes it.
    if vpos_scaled {
        let _ = write!(
            out,
            ",\n    constant PsDraw &ps_draw [[buffer({PS_DRAW_SLOT})]]"
        );
    }
    // Dynamic integer / boolean constants (a non-`defi` `iN` / non-`defb`
    // `bN`, fed by SetPixelShaderConstantI/B) read the runtime files, the
    // fragment-side twins of `vs_i` / `vs_b`.
    if ps.uses_dynamic_int_constants() {
        let _ = write!(
            out,
            ",\n    constant int4 *ps_i [[buffer({PS_INT_CONST_SLOT})]]"
        );
    }
    if ps.uses_dynamic_bool_constants() {
        let _ = write!(
            out,
            ",\n    constant uint &ps_b [[buffer({PS_BOOL_CONST_SLOT})]]"
        );
    }
    for (idx, ty) in &samplers {
        // Depth-format binding (sampleable shadow map): the texture slot must
        // be `depth2d<float>`, because the underlying MTLTexture is
        // `Depth32Float` and `texture2d<float>` would fail Metal validation.
        // Every depth-format texture is 2D, so this outranks the volume and
        // cube kinds, which cannot be set on the same slot.
        let depth_bound = (variant.depth_sampler_mask & (1u16 << *idx)) != 0;
        let tex_ty = if depth_bound {
            "depth2d<float>"
        } else {
            match ty {
                TextureType::TextureCube => "texturecube<float>",
                TextureType::Texture3D => "texture3d<float>",
                // `bound_ps_samplers` resolves every slot to one of the three
                // bound kinds, so `Unknown` never reaches here.
                TextureType::Texture2D | TextureType::Unknown => "texture2d<float>",
            }
        };
        let _ = write!(
            out,
            ",\n    {tex_ty} s{idx} [[texture({idx})]],\n    sampler samp{idx} [[sampler({idx})]]"
        );
    }
    // SM3 vPos reads the post-rasterizer screen-space pixel coord — i.e. the
    // `[[position]]` value, which the `Varyings` struct ALREADY declares as
    // `position [[position, invariant]]`, so the vPos read uses `in.position`
    // (see the MiscType read path). Declaring a SECOND `float4 v_pos
    // [[position]]` fragment arg is a duplicate-`[[position]]` MSL error that
    // fails the whole shader to compile (it then silently never renders — the
    // clear shows through), so do NOT emit one.
    if has_vface {
        // MSL gives front-facing as a bool; SM3 vFace is +1.0 / -1.0.
        // Conversion happens in the prologue so reads can use the
        // `v_face` float directly.
        w(out, ",\n    bool v_face_in [[front_facing]]");
    }
    w(out, "\n) {\n");
    if point_sprite {
        write_point_sprite_prologue(out);
    }
    // Input registers several semantics share, assembled after the point
    // sprite substitution so their texture-coordinate lanes see it.
    inputs.write_prologue(out);
    // Zeroed for the same reason as in `emit_vs_function`.
    w(out, "    float4 r[32] = {};\n");
    // SM1 pixel shaders: `tN` (RegKind::Addr) is a read-write register that
    // holds the iterated texture coordinate AND receives `tex`/`texcoord`/
    // `texbem`/… results. Back it with a mutable array seeded from the
    // texcoord varyings; SM1 register read/write routes here (see
    // `register_read_expr` / `register_write_target`). SM2+ leaves `tN`
    // read-only (`in.texcoordN`) so this array isn't emitted.
    if ps.major == 1 {
        w(out, "    float4 t[8];\n");
        for i in 0..8 {
            let _ = writeln!(out, "    t[{i}] = in.texcoord{i};");
        }
    }
    if has_vface {
        w(out, "    float v_face = v_face_in ? 1.0 : -1.0;\n");
    }
    // PS rel-addr (`c[a0.x + N]`) flows through the same `load_src` path as
    // VS, which emits `ps_c[a.<comp> + N]`. Declare `a` so the emitted MSL
    // compiles even though SM2.x PS doesn't write `a0` itself — relevant
    // for SM3 PS, which does support relative const addressing.
    w(out, "    int4 a = int4(0);\n");
    // See `emit_vs_function` for the rationale — same SM3 predicate
    // register, same default.
    w(out, "    bool4 p0 = bool4(false);\n");
    for i in 0..color_local_count {
        let _ = writeln!(out, "    float4 oC{i} = float4(0.0);");
    }
    if has_depth_out {
        // DepthOut writes go through `store_dst`, which expects a
        // float4 target so the write_mask path is uniform. Stash the
        // value in a float4 local; extract `.x` at return.
        w(out, "    float4 _depth_storage = float4(0.0);\n");
    }

    // ps_1_x clamps its float constants to [-1, 1] (the fixed-point range the
    // hardware held them in). ps_2_0+ keep full range.
    // Clamp at the definition so every `cN` read observes the clamped value.
    let clamp_ps1 = |x: f32| if ps.major == 1 { x.clamp(-1.0, 1.0) } else { x };
    for def in &ps.def_constants {
        let v = def.value;
        let _ = writeln!(
            out,
            "    float4 c{idx} = float4({x}, {y}, {z}, {w});",
            idx = def.reg.index,
            x = fmt_float(clamp_ps1(v[0])),
            y = fmt_float(clamp_ps1(v[1])),
            z = fmt_float(clamp_ps1(v[2])),
            w = fmt_float(clamp_ps1(v[3]))
        );
    }
    for def in &ps.def_int_constants {
        let _ = writeln!(
            out,
            "    int4 i{idx} = int4({}, {}, {}, {});",
            def.value[0],
            def.value[1],
            def.value[2],
            def.value[3],
            idx = def.reg.index
        );
    }

    for def in &ps.def_bool_constants {
        let _ = writeln!(out, "    bool b{} = {};", def.reg.index, def.value);
    }

    let def_consts: BTreeSet<u16> = ps.def_constants.iter().map(|d| d.reg.index).collect();
    let def_int_consts: BTreeSet<u16> = ps.def_int_constants.iter().map(|d| d.reg.index).collect();
    let def_bool_consts: BTreeSet<u16> =
        ps.def_bool_constants.iter().map(|d| d.reg.index).collect();
    let subs = (!ps.subroutines.is_empty()).then_some(&ps.subroutines);
    let mut ps_context_flags = EmitContextFlags::empty();
    ps_context_flags.set(EmitContextFlags::PS_HAS_VPOS, has_vpos);
    ps_context_flags.set(EmitContextFlags::PS_VPOS_SCALE, vpos_scaled);
    ps_context_flags.set(EmitContextFlags::PS_HAS_VFACE, has_vface);
    ps_context_flags.set(EmitContextFlags::PS_HAS_DEPTH_OUT, has_depth_out);
    ps_context_flags.set(
        EmitContextFlags::PS_LOD_BIAS,
        variant.flags.contains(VariantFlags::LOD_BIAS),
    );
    let ctx = EmitContext::ps(&PsInit {
        major: ps.major,
        minor: ps.minor,
        map: inputs.reads(),
        samplers: &samplers,
        depth_sampler_mask: variant.depth_sampler_mask,
        depth_fetch_mask: variant.depth_fetch_mask,
        raw_depth_red_mask: variant.raw_depth_red_mask,
        fetch4_mask: variant.fetch4_mask,
        fetch4_alpha_mask: variant.fetch4_alpha_mask,
        point_filter_mask: variant.point_filter_mask,
        tt_projected_mask: variant.tt_projected_mask,
        def_consts: &def_consts,
        def_int_consts: &def_int_consts,
        def_bool_consts: &def_bool_consts,
        flags: ps_context_flags,
        subroutines: subs,
    });
    for inst in &ps.instructions {
        translate_instruction(out, inst, &ctx)?;
    }

    // SM1 pixel shaders have no explicit colour-output register: the final
    // pixel colour is whatever the shader left in `r0` (`D3DSPR_COLOROUT` was
    // introduced in ps_2_0). SM2+ writes `oC0` directly, so this bridge is
    // SM1-only. Emitted before alpha-test/fog because both operate on `oC0`.
    if ps.major == 1 {
        w(out, "    oC0 = r[0];\n");
    }

    // Alpha test uses a dedicated slot-14 constant buffer so it doesn't
    // collide with the user shader's own PS constants on slot 15.
    emit_alpha_test(out, variant.alpha_func);
    // Fog blend mirrors the FF PS path in `ff.rs::emit_ps` — shared helper,
    // shared slot-13 `fog_data` invariant. For vertex fog the VS-side oFog
    // default/fallback (see `emit_vs_function`) supplies `in.fog.x`.
    write_fog_blend(out, variant, "oC0");
    // D3DRS_SRGBWRITEENABLE: in-shader linear→sRGB encode on the final colour,
    // after fog/specular/alpha-test, alpha left linear. See the helper doc.
    // D3D9 encodes only the targets whose format takes an sRGB write; the
    // encoder names the exported targets that stay linear in bits 4..7 of
    // `color_out_mask`.
    if variant.flags.contains(VariantFlags::SRGB_WRITE) {
        let linear_colors = variant.color_out_mask >> 4;
        for i in 0..4u32 {
            if exported_colors & !linear_colors & (1 << i) != 0 {
                let _ = writeln!(out, "    oC{i}.rgb = mtld3d_linear_to_srgb(oC{i}.rgb);");
            }
        }
    }
    if returns_struct {
        w(out, "    PsOut _ps_out;\n");
        for i in 0..4u32 {
            if exported_colors & (1 << i) != 0 {
                let _ = writeln!(out, "    _ps_out.oC{i} = oC{i};");
            }
        }
        if exports_depth {
            w(out, "    _ps_out.oDepth = _depth_storage.x;\n");
        }
        if writes_sample_mask {
            let _ = writeln!(out, "    _ps_out.oMask = {}u;", variant.sample_mask);
        }
        w(out, "    return _ps_out;\n");
    } else {
        w(out, "    return oC0;\n");
    }
    w(out, "}\n");
    Ok(())
}

/// Whether this variant blends fog at the end of the PS.
///
/// Either vertex fog (interpolated `in.fog.x`) or per-pixel table fog. Gates
/// the `fog_data` buffer-13 binding in both the FF and programmable PS
/// emitters.
pub const fn fog_blend_active(variant: VariantKey) -> bool {
    variant.flags.contains(VariantFlags::VERTEX_FOG) || variant.fog_table_mode != 0
}

/// Emit the end-of-PS fog blend into `target` (an lvalue such as `oC0` or `current`).
///
/// Shared by the FF (`ff.rs::emit_ps`) and programmable PS emitters so both
/// read the same slot-13 `fog_data` invariant: `fog_data[0]` = fog colour
/// RGBA, `fog_data[1]` = (start, end, density, depth-bias).
///
/// Vertex fog blends with the VS-interpolated factor `in.fog.x`. Table fog
/// (`fog_table_mode != 0`) computes the factor per-pixel: the source is the
/// unbiased NDC depth `in.fog_z` plus the RAW `D3DRS_DEPTHBIAS` (real
/// hardware fogs the post-bias fragment depth) for an orthographic
/// projection, or the eye W `1/in.position.w` for a perspective one
/// (`fog_source_w`). The Z source is
/// the dedicated `fog_z` varying, NOT `in.position.z`: Metal folds the
/// encoder `setDepthBias` into the fragment `[[position]]` depth scaled to
/// float-buffer ulps (2^exponent(z)-sized steps), which is neither the raw
/// D3D bias nor absent. `precise::exp` keeps EXP/EXP2 inside the test's
/// 48-ulp window regardless of the compiler's fast-math mode. LINEAR with
/// start == end is a step at the end: a depth below it is unfogged (f = 1)
/// and a depth at or above it fully fogged (f = 0), where the VS path fogs
/// every vertex. The signed denominator keeps reversed fog (start > end)
/// working.
pub fn write_fog_blend(out: &mut String, variant: VariantKey, target: &str) {
    if !fog_blend_active(variant) {
        return;
    }
    if variant.fog_table_mode != 0 {
        if variant.flags.contains(VariantFlags::FOG_SOURCE_W) {
            w(out, "    float fog_c = 1.0 / in.position.w;\n");
        } else {
            w(out, "    float fog_c = in.fog_z + fog_data[1].w;\n");
        }
        match variant.fog_table_mode {
            1 => {
                // D3DFOG_EXP: f = 1 / e^(d·density)
                w(
                    out,
                    "    float fog_f = saturate(precise::exp(-fog_data[1].z * fog_c));\n",
                );
            }
            2 => {
                // D3DFOG_EXP2: f = 1 / e^((d·density)²)
                w(out, "    float fog_dz = fog_data[1].z * fog_c;\n");
                w(
                    out,
                    "    float fog_f = saturate(precise::exp(-fog_dz * fog_dz));\n",
                );
            }
            _ => {
                // D3DFOG_LINEAR: f = (end - d) / (end - start)
                w(
                    out,
                    "    float fog_range = fog_data[1].y - fog_data[1].x;\n",
                );
                w(
                    out,
                    "    float fog_f = fog_range == 0.0 ? (fog_c < fog_data[1].y ? 1.0 : 0.0) : saturate((fog_data[1].y - fog_c) / fog_range);\n",
                );
            }
        }
        let _ = writeln!(
            out,
            "    {target} = float4(mix(fog_data[0].rgb, {target}.rgb, fog_f), {target}.a);"
        );
    } else {
        let _ = writeln!(
            out,
            "    {target} = float4(mix(fog_data[0].rgb, {target}.rgb, saturate(in.fog.x)), {target}.a);"
        );
    }
}

/// Append a `discard_fragment()` to the PS body for all alpha-test functions other than ALWAYS.
///
/// The reference value is read from a dedicated `alpha_ref` buffer on slot 14 —
/// see `FF_ALPHA_REF_BUFFER_SLOT` in `windows/d3d9/src/device.rs`.
fn emit_alpha_test(out: &mut String, alpha_func: u8) {
    // 0 and D3DCMP_ALWAYS (=8) both mean "no discard".
    if alpha_func == 0 || alpha_func == 8 {
        return;
    }
    let cmp = match alpha_func {
        1 => "false",              // D3DCMP_NEVER
        2 => "oC0.a < alpha_ref",  // D3DCMP_LESS
        3 => "oC0.a == alpha_ref", // D3DCMP_EQUAL
        4 => "oC0.a <= alpha_ref", // D3DCMP_LESSEQUAL
        5 => "oC0.a > alpha_ref",  // D3DCMP_GREATER
        6 => "oC0.a != alpha_ref", // D3DCMP_NOTEQUAL
        7 => "oC0.a >= alpha_ref", // D3DCMP_GREATEREQUAL
        other => {
            mtld3d_shared::log_once_warn!(target: super::LOG_TARGET, "dxso: alpha_func unhandled={other} → always-pass");
            "true"
        }
    };
    let _ = writeln!(out, "    if (!({cmp})) discard_fragment();");
}

// ── Emit context ──
// Tells the register-expression helpers whether we're in a VS or PS and how
// to map PS input registers to varying fields.

bitflags::bitflags! {
    /// Boolean predicates carried in `EmitContext`.
    ///
    /// Ephemeral per-compile state — never serialised, never hashed.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct EmitContextFlags: u8 {
        /// Stage discriminator: set for vertex shader emission, clear for pixel shader.
        ///
        /// Drives register-expression helpers' VS / PS branching.
        const IS_VERTEX = 1 << 0;
        /// PS only: SM3 vPos register (screen-space pixel coord) is declared and read.
        const PS_HAS_VPOS = 1 << 1;
        /// PS only: SM3 vFace register (front-facing as ±1.0) is declared and read.
        const PS_HAS_VFACE = 1 << 2;
        /// PS only: shader writes `oDepth` somewhere.
        ///
        /// Set → return type is the `PsOut` struct, `DepthOut` writes route to
        /// `_depth_storage`. Clear → `DepthOut` writes warn-and-sink (legacy
        /// SM2 path).
        const PS_HAS_DEPTH_OUT = 1 << 3;
        /// PS only: the per-slot LOD-bias uniform is declared and readable.
        ///
        /// Set → an implicit-LOD sample appends `bias(lod_bias[N].x)` and an
        /// explicit-gradient sample scales its derivatives by `lod_bias[N].y`.
        /// Clear → the sample sites are emitted without either, and no
        /// `lod_bias` argument exists to read.
        const PS_LOD_BIAS = 1 << 4;
        /// PS only: `vPos` reads apply the `PsDraw` scale.
        ///
        /// Set → the register is `floor(position.xy * vpos_scale.xy)` and the
        /// `ps_draw` argument exists to read. Clear → the identity form.
        const PS_VPOS_SCALE = 1 << 5;
        /// VS only: the per-slot `vs_lod` uniform is declared and readable.
        ///
        /// Set → a `texldl` samples `level(max(lod + vs_lod[N].x, vs_lod[N].y))`.
        /// Clear → it samples the level it names, and no `vs_lod` argument
        /// exists to read.
        const VS_LOD_TABLE = 1 << 6;
    }
}

struct EmitContext<'a> {
    flags: EmitContextFlags,
    /// Shader-model major.minor from the program header.
    ///
    /// Texkill emit branches on this: SM2+/SM1.4 take `inst.dst` at face
    /// value and honor its `write_mask`; SM1.0-1.3 reads the matching
    /// texcoord input by index.
    shader_major: u8,
    shader_minor: u8,
    /// PS only: the read expression of each input register `vN`, by index.
    ps_input_map: Option<&'a BTreeMap<u16, String>>,
    /// Per-sampler texture type of the texture bound to each declared slot.
    ///
    /// Picks the coord-swizzle for `texld` / `texldl` / `texldd` (`.xy` for
    /// 2D, `.xyz` for cube and 3D), and is the same map the stage's argument
    /// list is typed from, so the two cannot disagree. Both stages populate
    /// it: the PS from the live stage bindings, the VS from the kind bound at
    /// each vertex fetch slot.
    samplers: Option<&'a BTreeMap<u16, TextureType>>,
    /// PS only: bit `i` set ⇒ sampler slot `i` is bound to a depth-format texture.
    ///
    /// So `s{i}.sample(...)` returns a scalar `float` (not `float4`) and the
    /// binding must be `depth2d<float>` rather than `texture2d<float>`. The
    /// sample call sites wrap the result in `float4(...)` to keep downstream
    /// `.x/.y/.z/.w` reads typed.
    ps_depth_sampler_mask: u16,
    /// PS only: subset of `ps_depth_sampler_mask` that are "readable raw depth" FOURCC textures.
    ///
    /// INTZ/DF24/DF16: for these the sample site emits a plain `.sample()`
    /// (raw stored depth) instead of `sample_compare`.
    ps_depth_fetch_mask: u16,
    ps_raw_depth_red_mask: u16,
    ps_fetch4_mask: u16,
    ps_fetch4_alpha_mask: u16,
    /// PS only: the slots whose 2D colour samples go through [`subtexel_coord`].
    ///
    /// See `VariantKey::point_filter_mask`.
    ps_point_filter_mask: u16,
    /// PS only: bit `i` set ⇒ stage `i` has `D3DTTFF_PROJECTED`.
    ///
    /// The SM1 (`ps_1_0`..`ps_1_3`) `tex`/`texld` emit divides the texcoord
    /// by its `.w` before sampling. See `VariantKey::tt_projected_mask`.
    ps_tt_projected_mask: u8,
    /// Stack of open loop scopes.
    ///
    /// Each entry is `Some(<aL_index>)` for a `loop aL, iN` block (the index
    /// identifies which `aL_<n>` local was declared) or `None` for a `rep iN`
    /// block (no aL allocated). Pushed by Loop / Rep, popped by `EndLoop` /
    /// `EndRep`, scanned by `RegKind::Loop` reads to find the most recent
    /// enclosing `Some` entry. `RefCell` to keep `EmitContext` immutable
    /// from `translate_instruction`'s POV.
    loop_stack: RefCell<Vec<Option<usize>>>,
    /// Number of `loop` blocks emitted so far.
    ///
    /// Each open allocates a fresh `aL_<count>` local so nested `loop` blocks
    /// don't collide. Monotonic — popped frames don't reuse names.
    loop_al_count: RefCell<usize>,
    /// Parsed `Label N` / `Ret` blocks keyed by label id.
    ///
    /// `Call sN` and `CallNz` look up the body and inline-expand it. None for
    /// shaders without subroutines (subroutines map empty); the borrow saves
    /// a pointer-chase through `DxsoProgram` during instruction translation.
    subroutines: Option<&'a std::collections::BTreeMap<u32, Vec<Instruction>>>,
    /// Stack of currently-expanding label ids.
    ///
    /// `Call sN` pushes on entry, pops on return. Cycle detection: a recursive
    /// call (label already on the stack) emits a once-per-label warn and skips
    /// the expansion rather than blowing the host stack.
    expansion_stack: RefCell<Vec<u32>>,
    /// SM3 VS only: maps `(reg.kind, reg.index)` to the register's write target.
    ///
    /// Populated from the `dcl_*` declarations (see `link::VsOutputs`): an
    /// `out.<semantic>` member, or the staging local of a register several
    /// semantics share. SM2 VS uses register-kind dispatch in
    /// `register_write_target` and leaves this `None`.
    vs_output_map: Option<&'a BTreeMap<(RegKind, u16), String>>,
    /// Const-register indices defined by a `def` instruction.
    ///
    /// They exist as local variables `cN` — reads for these registers reference
    /// the local instead of the runtime buffer.
    def_consts: &'a BTreeSet<u16>,
    /// Integer-const indices defined by a `defi` instruction (baked into MSL as `int4 iN` locals).
    ///
    /// A `ConstInt` read NOT in this set is a *dynamic* integer constant: in a
    /// VS it reads the runtime `vs_i` buffer (slot 14).
    def_int_consts: &'a BTreeSet<u16>,
    /// Bool-const indices defined by a `defb` instruction (baked into MSL as `bool bN` locals).
    ///
    /// A `ConstBool` read NOT in this set is a *dynamic* boolean constant: in
    /// a VS it reads a bit of the runtime `vs_b` bitmask.
    def_bool_consts: &'a BTreeSet<u16>,
    /// VS only: bit `i` set ⇒ input register `vi` is provided by the vertex declaration.
    ///
    /// A clear bit means the declaration omits that attribute, so the VS reads
    /// `float4(0)` for it and `VertexIn` does not declare it. All-ones for PS
    /// and for fully-provided decls.
    vs_provided_mask: u16,
}

/// Init bundle for `EmitContext::ps`.
///
/// The PS construction shape doesn't fit clippy's argument-count threshold,
/// and the fields are exactly the PS-specific subset of `EmitContext`.
struct PsInit<'a> {
    major: u8,
    minor: u8,
    map: &'a BTreeMap<u16, String>,
    samplers: &'a BTreeMap<u16, TextureType>,
    depth_sampler_mask: u16,
    depth_fetch_mask: u16,
    raw_depth_red_mask: u16,
    fetch4_mask: u16,
    fetch4_alpha_mask: u16,
    point_filter_mask: u16,
    tt_projected_mask: u8,
    def_consts: &'a BTreeSet<u16>,
    def_int_consts: &'a BTreeSet<u16>,
    def_bool_consts: &'a BTreeSet<u16>,
    /// The pixel-stage predicates, already packed.
    ///
    /// Carries only the `PS_*` bits of [`EmitContextFlags`]; `IS_VERTEX` has
    /// no meaning here and the constructor never sets it.
    flags: EmitContextFlags,
    subroutines: Option<&'a std::collections::BTreeMap<u32, Vec<Instruction>>>,
}

/// Init bundle for `EmitContext::vs`, the VS-specific subset of `EmitContext`.
struct VsInit<'a> {
    major: u8,
    minor: u8,
    /// Vertex fetch slots typed by the texture kind bound to each.
    ///
    /// `None` for a shader that declares no sampler, which is every VS below
    /// `vs_3_0`. See [`bound_vs_samplers`].
    samplers: Option<&'a BTreeMap<u16, TextureType>>,
    def_consts: &'a BTreeSet<u16>,
    def_int_consts: &'a BTreeSet<u16>,
    def_bool_consts: &'a BTreeSet<u16>,
    vs_output_map: Option<&'a BTreeMap<(RegKind, u16), String>>,
    subroutines: Option<&'a std::collections::BTreeMap<u32, Vec<Instruction>>>,
    vs_provided_mask: u16,
    /// The `vs_lod` table is declared, so `texldl` reads its slot's row.
    lod_table: bool,
}

impl<'a> EmitContext<'a> {
    const fn vs(init: &VsInit<'a>) -> Self {
        Self {
            flags: if init.lod_table {
                EmitContextFlags::IS_VERTEX.union(EmitContextFlags::VS_LOD_TABLE)
            } else {
                EmitContextFlags::IS_VERTEX
            },
            shader_major: init.major,
            shader_minor: init.minor,
            ps_input_map: None,
            samplers: init.samplers,
            ps_depth_sampler_mask: 0,
            ps_depth_fetch_mask: 0,
            ps_raw_depth_red_mask: 0,
            ps_fetch4_mask: 0,
            ps_fetch4_alpha_mask: 0,
            ps_point_filter_mask: 0,
            ps_tt_projected_mask: 0,
            vs_output_map: init.vs_output_map,
            def_consts: init.def_consts,
            def_int_consts: init.def_int_consts,
            def_bool_consts: init.def_bool_consts,
            vs_provided_mask: init.vs_provided_mask,
            loop_stack: RefCell::new(Vec::new()),
            loop_al_count: RefCell::new(0),
            subroutines: init.subroutines,
            expansion_stack: RefCell::new(Vec::new()),
        }
    }

    const fn ps(init: &PsInit<'a>) -> Self {
        Self {
            flags: init.flags.difference(EmitContextFlags::IS_VERTEX),
            shader_major: init.major,
            shader_minor: init.minor,
            ps_input_map: Some(init.map),
            samplers: Some(init.samplers),
            ps_depth_sampler_mask: init.depth_sampler_mask,
            ps_depth_fetch_mask: init.depth_fetch_mask,
            ps_raw_depth_red_mask: init.raw_depth_red_mask,
            ps_fetch4_mask: init.fetch4_mask,
            ps_fetch4_alpha_mask: init.fetch4_alpha_mask,
            ps_point_filter_mask: init.point_filter_mask,
            ps_tt_projected_mask: init.tt_projected_mask,
            vs_output_map: None,
            def_consts: init.def_consts,
            def_int_consts: init.def_int_consts,
            def_bool_consts: init.def_bool_consts,
            vs_provided_mask: u16::MAX,
            loop_stack: RefCell::new(Vec::new()),
            loop_al_count: RefCell::new(0),
            subroutines: init.subroutines,
            expansion_stack: RefCell::new(Vec::new()),
        }
    }

    #[inline]
    const fn is_vertex(&self) -> bool {
        self.flags.contains(EmitContextFlags::IS_VERTEX)
    }

    /// Whether sample sites may read the per-slot LOD-bias uniform.
    ///
    /// False for every vertex shader, whose `texldl` reads the vertex LOD
    /// table instead (see [`Self::has_vs_lod_table`]).
    #[inline]
    const fn has_lod_bias(&self) -> bool {
        self.flags.contains(EmitContextFlags::PS_LOD_BIAS)
    }

    /// Whether a vertex `texldl` may read the per-slot `vs_lod` uniform.
    #[inline]
    const fn has_vs_lod_table(&self) -> bool {
        self.flags.contains(EmitContextFlags::VS_LOD_TABLE)
    }

    /// Whether VS input register `v{reg}` is backed by the vertex declaration.
    ///
    /// A register the declaration omits reads `float4(0)`. Registers ≥ 16 are
    /// outside the mask and treated as provided (no D3D9 VS declares them).
    #[inline]
    const fn vs_input_provided(&self, reg: u16) -> bool {
        reg >= 16 || (self.vs_provided_mask & (1u16 << reg)) != 0
    }

    #[inline]
    const fn ps_has_vpos(&self) -> bool {
        self.flags.contains(EmitContextFlags::PS_HAS_VPOS)
    }

    #[inline]
    const fn ps_vpos_scaled(&self) -> bool {
        self.flags.contains(EmitContextFlags::PS_VPOS_SCALE)
    }

    #[inline]
    const fn ps_has_vface(&self) -> bool {
        self.flags.contains(EmitContextFlags::PS_HAS_VFACE)
    }

    #[inline]
    const fn ps_has_depth_out(&self) -> bool {
        self.flags.contains(EmitContextFlags::PS_HAS_DEPTH_OUT)
    }

    /// True when sampler slot `idx` is bound to a depth-format texture.
    const fn is_depth_sampler(&self, idx: u16) -> bool {
        idx < 16 && (self.ps_depth_sampler_mask & (1u16 << idx)) != 0
    }

    /// True when sampler slot `idx` is a "readable raw depth" FOURCC texture (INTZ/DF24/DF16).
    ///
    /// Sample the RAW stored depth, not a shadow comparison.
    const fn is_raw_depth_sampler(&self, idx: u16) -> bool {
        idx < 16 && (self.ps_depth_fetch_mask & (1u16 << idx)) != 0
    }

    /// True when `inst` divides its coordinate by `.w` before sampling.
    ///
    /// The instruction must read a stage's `D3DTTFF_PROJECTED` flag
    /// ([`Instruction::projected_stage`], which also decides which stages a
    /// variant keeps the flag for), the stage must have the flag, and the
    /// stage must not be bound to a cube, whose direction takes no divide.
    fn is_tt_projected(&self, inst: &Instruction) -> bool {
        inst.projected_stage(self.shader_major, self.shader_minor)
            .is_some_and(|idx| {
                idx < 8
                    && (self.ps_tt_projected_mask & (1u8 << idx)) != 0
                    && !matches!(
                        self.samplers.and_then(|m| m.get(&idx)),
                        Some(TextureType::TextureCube)
                    )
            })
    }

    /// True for Shader Model 1 (`vs_1_1` / `ps_1_0`..`1_4`).
    ///
    /// Gates the legacy register/texture semantics that differ from SM2+: the
    /// read-write PS `tN` register file, the `tex`/`texcoord` opcode meanings,
    /// and the plain-`mov` address-register write.
    #[inline]
    const fn is_sm1(&self) -> bool {
        self.shader_major == 1
    }
}

// ── Instruction translation ──

fn translate_instruction(
    out: &mut String,
    inst: &Instruction,
    ctx: &EmitContext,
) -> Result<(), EmitError> {
    // Sampler sources carry only a register index (consumed directly by the
    // opcode handler — e.g. `TexLd` uses `inst.srcs[1].reg.index`), never a
    // cooked data value. Skip the generic load for them so `register_read_expr`
    // stays honest (no placeholder for a register that has no readable value).
    let srcs: Vec<String> = inst
        .srcs
        .iter()
        .enumerate()
        .map(|(index, s)| {
            if loads_source(inst, index) {
                load_src(s, ctx)
            } else {
                Ok(String::new())
            }
        })
        .collect::<Result<_, _>>()?;

    let expr = match inst.opcode {
        Opcode::Mov => srcs[0].clone(),
        Opcode::Add => format!("({} + {})", srcs[0], srcs[1]),
        Opcode::Sub => format!("({} - {})", srcs[0], srcs[1]),
        Opcode::Mul => format!("({} * {})", srcs[0], srcs[1]),
        Opcode::Mad => format!("fma({}, {}, {})", srcs[0], srcs[1], srcs[2]),
        // Plain MSL `dot()`: Apple Silicon has hardware dot-product, so
        // let the compiler use it. Cross-shader bit-invariance is not
        // achievable in general (per-shader matrices and vertex inputs
        // genuinely differ between FF and programmable paths), so z
        // parity between different shaders is not guaranteed and the only
        // depth bias is the application's own. `[[position, invariant]]` +
        // `setPreserveInvariance(true)` at VS compile time keep the
        // clip-space position identical when the same vertex shader runs in
        // different pipelines (a depth prepass and an EQUAL-tested pass, or
        // one VS paired with different pixel shaders), which multipass
        // rendering relies on.
        Opcode::Dp3 => format!("float4(dot(({}).xyz, ({}).xyz))", srcs[0], srcs[1]),
        Opcode::Dp4 => format!("float4(dot({}, {}))", srcs[0], srcs[1]),
        // The scalar ops read the last component their source swizzle
        // selects, as D3D does: a `vs_1_x` source with no replicate swizzle
        // (`rcp r0, c0`) reads `.w`. SM2+ requires a replicate swizzle, so
        // there every component is that one.
        Opcode::Rcp => format!("float4(mtld3d_rcp(({}).w))", srcs[0]),
        Opcode::Rsq => format!("float4(mtld3d_rsq(abs(({}).w)))", srcs[0]),
        Opcode::Min => format!("min({}, {})", srcs[0], srcs[1]),
        Opcode::Max => format!("max({}, {})", srcs[0], srcs[1]),
        Opcode::Frc => format!("fract({})", srcs[0]),
        // D3D9: lrp dst, s0, s1, s2 → dst = s0*s1 + (1-s0)*s2 = mix(s2, s1, s0)
        Opcode::Lrp => format!("mix({}, {}, {})", srcs[2], srcs[1], srcs[0]),
        // D3D9 `nrm` scales EVERY written component (incl. w) by
        // 1/length(src.xyz): dst = src * rsqrt(dot(src.xyz, src.xyz)). The
        // write-mask is applied by store_dst (so `nrm r.xyz` leaves w intact).
        // A zero-length source comes back unchanged instead of as the NaN of
        // 0 * inf: D3D9 hardware never produces a NaN or inf from `nrm`.
        Opcode::Nrm => format!(
            "((dot(({s}).xyz, ({s}).xyz) == 0.0) ? ({s}) \
             : (({s}) * rsqrt(dot(({s}).xyz, ({s}).xyz))))",
            s = srcs[0]
        ),
        Opcode::Abs => format!("abs({})", srcs[0]),
        // D3D9: abs(src0) to the power of src1. MSL's `pow(0, 0)` is 1, also
        // under fast math, so it needs no finite `log` of zero.
        Opcode::Pow => format!("float4(pow(abs(({}).x), ({}).x))", srcs[0], srcs[1]),
        // `vs_1_1` expp exposes four distinct results. Partial precision is
        // allowed for the exponentials, but Metal can provide full precision.
        Opcode::ExpP if ctx.is_vertex() && ctx.is_sm1() => {
            let scalar = format!("({}).w", srcs[0]);
            format!(
                "float4(exp2(floor({scalar})), {scalar} - floor({scalar}), \
                 exp2({scalar}), 1.0)"
            )
        }
        // SM2+ expp is the partial-precision twin of exp and broadcasts 2^x.
        Opcode::Exp | Opcode::ExpP => format!("float4(exp2(({}).w))", srcs[0]),
        // Modern hardware runs the partial-precision logp at full precision.
        Opcode::Log | Opcode::LogP => format!("float4(mtld3d_log(abs(({}).w)))", srcs[0]),
        Opcode::Crs => format!("float4(cross(({}).xyz, ({}).xyz), 0.0)", srcs[0], srcs[1]),
        Opcode::Sgn => format!("sign({})", srcs[0]),
        // D3D9: dp2add dst, s0, s1, s2 — dst.* = (s0.x*s1.x + s0.y*s1.y) + s2.x.
        // Lowered to a 4-wide broadcast so the standard `store_dst`
        // write-mask path applies cleanly.
        Opcode::Dp2Add => format!(
            "float4(dot(({s0}).xy, ({s1}).xy) + ({s2}).x)",
            s0 = srcs[0],
            s1 = srcs[1],
            s2 = srcs[2]
        ),
        // SM3 screen-space derivatives. Metal's `dfdx` / `dfdy` match
        // D3D9 semantics: per-component partial derivative across the
        // 2x2 pixel quad.
        Opcode::Dsx => format!("dfdx({})", srcs[0]),
        Opcode::Dsy => format!("dfdy({})", srcs[0]),
        // D3D9 lit src — fixed-function lighting coefficients:
        //   dst.x = 1
        //   dst.y = max(src.x, 0)
        //   dst.z = (src.x > 0 && src.y > 0) ? pow(src.y, power) : 0
        //   dst.w = 1
        // where power is src.w clamped to +-127.9961, the D3D9 exponent
        // range. Gating on src.y keeps `pow(0, w)` out of the result: it is
        // 1 for w = 0 and +inf for a negative w, where D3D9 gives 0.
        Opcode::Lit => format!(
            "float4(1.0, max(({s}).x, 0.0), \
             ((({s}).x > 0.0) && (({s}).y > 0.0)) \
             ? pow(({s}).y, clamp(({s}).w, -127.9961, 127.9961)) : 0.0, \
             1.0)",
            s = srcs[0]
        ),
        // D3D9 dst src0, src1 — distance vector for attenuation:
        //   dst.x = 1
        //   dst.y = src0.y * src1.y
        //   dst.z = src0.z
        //   dst.w = src1.w
        Opcode::Dst => format!(
            "float4(1.0, ({s0}).y * ({s1}).y, ({s0}).z, ({s1}).w)",
            s0 = srcs[0],
            s1 = srcs[1]
        ),
        // `cnd dst, src0, src1, src2` — conditional move (D3D9 ps_1_x).
        // ps_1_4 compares every component (`src0 > 0.5 ? src1 : src2`
        // per-lane); ps_1_1..1_3 test only the scalar `.x` lane and broadcast.
        // A ps_1_1..1_3 *co-issued* `cnd` whose dst is not alpha-only bypasses
        // the compare entirely and selects src1 (per the D3D9 ps_1_1..1_3
        // co-issued-`cnd` rule).
        Opcode::Cnd => {
            let (s0, s1, s2) = (&srcs[0], &srcs[1], &srcs[2]);
            if ctx.shader_major == 1 && ctx.shader_minor >= 4 {
                format!("select({s2}, {s1}, {s0} > float4(0.5))")
            } else {
                let alpha_only = inst.dst.as_ref().is_some_and(|d| d.write_mask.0 == 0b1000);
                if inst.flags.contains(InstrFlags::COISSUE) && !alpha_only {
                    s1.clone()
                } else {
                    format!("select({s2}, {s1}, ({s0}).x > 0.5)")
                }
            }
        }
        // D3D9: `sincos dst, src` — dst.x = cos(src.x), dst.y = sin(src.x).
        // The destination write_mask filters which lanes actually land via
        // `store_dst` (typically .xy). The SM2 three-source variant carries
        // approximation-coefficient registers in srcs[1..2] which are used
        // by hardware that lacks native sincos — Metal has both, so we
        // ignore them and emit the precise builtins.
        Opcode::SinCos => format!("float4(cos(({s}).x), sin(({s}).x), 0.0, 0.0)", s = srcs[0]),
        Opcode::M4x4 => emit_matmul(&srcs[0], &inst.srcs[1], 4, 4, ctx)?,
        Opcode::M4x3 => emit_matmul(&srcs[0], &inst.srcs[1], 4, 3, ctx)?,
        Opcode::M3x4 => emit_matmul(&srcs[0], &inst.srcs[1], 3, 4, ctx)?,
        Opcode::M3x3 => emit_matmul(&srcs[0], &inst.srcs[1], 3, 3, ctx)?,
        Opcode::M3x2 => emit_matmul(&srcs[0], &inst.srcs[1], 3, 2, ctx)?,
        // D3D9: `cmp dst, s0, s1, s2` — per-component `(s0 >= 0) ? s1 : s2`.
        // MSL `select(a, b, cond)` is `cond ? b : a`, so the arg order is
        // (s2, s1, cond). The float4 comparison yields bool4 which `select`
        // applies componentwise.
        Opcode::Cmp => format!(
            "select({s2}, {s1}, {s0} >= float4(0.0))",
            s0 = srcs[0],
            s1 = srcs[1],
            s2 = srcs[2]
        ),
        // D3D9: `slt dst, s0, s1` — componentwise `(s0 < s1) ? 1 : 0`.
        // `step(edge, x)` returns `x >= edge ? 1 : 0`, so `1 - step(s1, s0)`
        // gives the strict-less-than semantics.
        Opcode::Slt => format!("(float4(1.0) - step({}, {}))", srcs[1], srcs[0]),
        // D3D9: `sge dst, s0, s1` — componentwise `(s0 >= s1) ? 1 : 0`.
        // That's exactly `step(s1, s0)`.
        Opcode::Sge => format!("step({}, {})", srcs[1], srcs[0]),
        // ps_1_0..1_3 `texcoord tN`: copy iterated texcoord set N into the
        // register as colour data, (u, v, w, 1) with u, v and w clamped to
        // [0,1]. The set index is the dst register number (no source
        // operand).
        // ps_1_4 `texcrd rN, tM`: copy texcoord set M into rN, NOT clamped.
        Opcode::TexCoord => {
            let dst = inst.dst.as_ref().ok_or_else(|| {
                EmitError::UnsupportedInstruction("texcoord/texcrd missing dst".into())
            })?;
            if ctx.shader_minor >= 4 {
                srcs[0].clone()
            } else {
                format!("float4(saturate(in.texcoord{}).xyz, 1.0)", dst.reg.index)
            }
        }
        Opcode::TexLd if ctx.is_sm1() => {
            // SM1 reuses opcode 66 with different operand semantics from SM2
            // `texld`: the sampler index is the DESTINATION register number,
            // not a separate operand.
            //   ps_1_0..1_3 `tex tN`     → sample stage N at the coord already
            //                              in tN (dst), write back to tN.
            //   ps_1_4      `texld rN,s` → sample stage N at coord `s`, write rN.
            let dst = inst.dst.as_ref().ok_or_else(|| {
                EmitError::UnsupportedInstruction("SM1 tex/texld missing dst".into())
            })?;
            let sampler_idx = dst.reg.index;
            let coord = if ctx.shader_minor >= 4 {
                // ps_1_4 projects via the explicit DZ/DW source modifiers, not
                // the texture-stage TTFF flags — never apply the implicit divide.
                srcs[0].clone()
            } else {
                // ps_1_0..1_3 read the texcoord from register tN. When the stage
                // has D3DTTFF_PROJECTED, D3D9 applies an implicit per-pixel
                // projective divide (coord ÷ its `.w`, the divisor the FF VS
                // stashed there) before sampling. A `.w` of 0 samples the
                // origin (matching the FF PS path + the reference's divisor-0
                // → black).
                let raw = register_read_expr(dst.reg, ctx)?;
                if ctx.is_tt_projected(inst) {
                    format!(
                        "((({raw}).w != 0.0) ? float4(({raw}).xyz / ({raw}).w, 1.0) \
                         : float4(0.0, 0.0, 0.0, 1.0))"
                    )
                } else {
                    raw
                }
            };
            sample_or_compare(ctx, sampler_idx, &coord, None, None)
        }
        Opcode::TexLd => {
            // SM2/SM3 `texld dst, coord, sampler` — srcs[1] is the sampler
            // register ref. The coord swizzle depends on the dimensionality of
            // the texture bound to the slot: 2D → `.xy` (float2), Cube/3D →
            // `.xyz` (float3, both a 3D coord and a cube direction vector).
            let sampler = &inst.srcs[1];
            // `texldp` (D3DSI_TEXLD_PROJECT) divides the coordinate by its `.w`
            // before sampling. The divisor is always `.w` for SM2+ (unlike the
            // fixed-function projective divide whose divisor depends on the
            // texcoord count). The downstream swizzle in `sample_or_compare`
            // then takes `.xy` / `.xyz` of the already-projected coordinate.
            let coord = if inst.flags.contains(InstrFlags::TEX_PROJECTED) {
                let coord = &srcs[0];
                format!("(({coord}) / ({coord}).w)")
            } else {
                srcs[0].clone()
            };
            let instruction_bias = inst
                .flags
                .contains(InstrFlags::TEX_BIASED)
                .then(|| format!("({}).w", srcs[0]));
            sample_with_result_swizzle(ctx, sampler, &coord, None, instruction_bias.as_deref())
        }
        // SM3 texldl — sample with explicit LOD in coord.w.
        // `s.sample(samp, coord, level(lod))` is the MSL form. Under the LOD
        // table (the pixel `lod_bias` or the vertex `vs_lod`) the level counts
        // from the texture's LOD, carries the game's bias, and is clamped by
        // the stage's finest level, all in the slot's row because Metal
        // applies no sampler clamp to an explicit level.
        Opcode::TexLdL => {
            let sampler = &inst.srcs[1];
            let idx = sampler.reg.index;
            let suffix = if ctx.has_lod_bias() {
                format!(
                    ", level(max(({coord}).w + lod_bias[{idx}].z, lod_bias[{idx}].w))",
                    coord = srcs[0]
                )
            } else if ctx.has_vs_lod_table() {
                format!(
                    ", level(max(({coord}).w + vs_lod[{idx}].x, vs_lod[{idx}].y))",
                    coord = srcs[0]
                )
            } else {
                format!(", level(({coord}).w)", coord = srcs[0])
            };
            sample_with_result_swizzle(ctx, sampler, &srcs[0], Some(&suffix), None)
        }
        // SM3 texldd — sample with explicit gradients in srcs[2]/srcs[3].
        // 2D samplers use `gradient2d(ddx.xy, ddy.xy)`. The swizzle
        // helper picks `.xy` for 2D and `.xyz` for 3D / cube — Metal
        // has matching `gradientcube` / `gradient3d` overloads.
        Opcode::TexLdD => {
            let sampler = &inst.srcs[1];
            let sampler_idx = sampler.reg.index;
            // A sampler LOD bias shifts the selected mip by `bias`, and the
            // LOD a gradient sample computes is the log2 of the derivative
            // magnitude, so scaling both derivatives by `exp2(bias)` shifts it
            // by exactly the same amount. MSL takes one LOD option per sample
            // call, so this is how the bias reaches a `gradient*` sample.
            let scale = if ctx.has_lod_bias() {
                format!(" * lod_bias[{sampler_idx}].y")
            } else {
                String::new()
            };
            let gradient = match ctx.samplers.and_then(|m| m.get(&sampler_idx)) {
                Some(TextureType::TextureCube) => format!(
                    "gradientcube(({ddx}).xyz{scale}, ({ddy}).xyz{scale})",
                    ddx = srcs[2],
                    ddy = srcs[3]
                ),
                Some(TextureType::Texture3D) => format!(
                    "gradient3d(({ddx}).xyz{scale}, ({ddy}).xyz{scale})",
                    ddx = srcs[2],
                    ddy = srcs[3]
                ),
                _ => format!(
                    "gradient2d(({ddx}).xy{scale}, ({ddy}).xy{scale})",
                    ddx = srcs[2],
                    ddy = srcs[3]
                ),
            };
            let suffix = format!(", {gradient}");
            sample_with_result_swizzle(ctx, sampler, &srcs[0], Some(&suffix), None)
        }
        Opcode::TexKill => {
            // D3D9 texkill encodes its single operand in DST-form (write
            // mask in token bits 16-19), not SRC-form (swizzle in bits
            // 16-23). The parser routes it through `decode_dst` because
            // `Opcode::has_destination()` lists TexKill, so `inst.srcs`
            // is empty here.
            //
            // Semantics by shader model:
            //   SM2+ / SM1.4 → read dst register directly, honor write_mask.
            //   SM1.0-1.3    → read pixel texcoord N (= dst.id.num); always .xyz.
            let dst = inst.dst.as_ref().ok_or_else(|| {
                EmitError::UnsupportedInstruction("texkill missing dst operand".into())
            })?;
            let load = if ctx.shader_major >= 2 || (ctx.shader_major == 1 && ctx.shader_minor == 4)
            {
                load_src(
                    &SrcOperand {
                        reg: dst.reg,
                        swizzle: Swizzle::IDENTITY,
                        modifier: SrcModifier::None,
                        rel_addr: None,
                    },
                    ctx,
                )?
            } else {
                format!("in.texcoord{}", dst.reg.index)
            };
            let mask = if ctx.shader_major >= 2 {
                let chars = write_mask_chars(dst.write_mask);
                if chars.is_empty() {
                    return Ok(());
                }
                chars
            } else {
                String::from("xyz")
            };
            let _ = writeln!(
                out,
                "    if (any(({load}).{mask} < 0.0)) discard_fragment();"
            );
            return Ok(());
        }
        // ── SM1 (ps_1_x) legacy texture-addressing ops ──
        // These ride the read-write `t[]` register file. The conformance
        // suite exercises texbem/texcoord/texkill; the rest are the full
        // DX8-era bump/environment-mapping family, lowered best-effort to MSL
        // (the suite does not test them). Each carries its D3D9 formula inline.

        // `texbem tN, tM` perturbs stage N's texcoord by the 2×2 bump matrix
        // applied to the signed du/dv in tM (a previously-sampled bump map),
        // then samples stage N. `texbeml` additionally modulates rgb by the
        // luminance `tM.z * lscale + loffset`. Matrix/luminance come from the
        // per-stage bump-env uniform (buffer 12).
        Opcode::TexBem | Opcode::TexBemL => {
            let dst = inst
                .dst
                .as_ref()
                .ok_or_else(|| EmitError::UnsupportedInstruction("texbem missing dst".into()))?;
            let n = dst.reg.index;
            let coord = register_read_expr(dst.reg, ctx)?;
            let bump = &srcs[0];
            let (m00, m01, m10, m11) = bump_matrix_exprs(n);
            // Base texcoord (`tN`). The displacement moves `.xy` alone, and `.z`
            // and `.w` stay the stage's own, so a cube or volume destination
            // samples at its own third coordinate. When stage N has
            // D3DTTFF_PROJECTED the FF VS stashed the projective divisor in `.w`,
            // so divide `.xyz` by it before perturbing (a `.w` of 0 reads the
            // origin), matching the implicit divide the plain `tex`/`texld` path
            // applies; the divided coordinate's `.w` is 1.
            let (bx, by, bz, bw) = if ctx.is_tt_projected(inst) {
                let divided =
                    |c: char| format!("((({coord}).w != 0.0) ? ({coord}).{c} / ({coord}).w : 0.0)");
                (
                    divided('x'),
                    divided('y'),
                    divided('z'),
                    String::from("1.0"),
                )
            } else {
                (
                    format!("({coord}).x"),
                    format!("({coord}).y"),
                    format!("({coord}).z"),
                    format!("({coord}).w"),
                )
            };
            let u = format!("{bx} + {m00} * ({bump}).x + {m10} * ({bump}).y");
            let v = format!("{by} + {m01} * ({bump}).x + {m11} * ({bump}).y");
            let coord4 = format!("float4({u}, {v}, {bz}, {bw})");
            let sampled = sample_or_compare(ctx, n, &coord4, None, None);
            store_dst(out, *dst, &sampled, ctx, None)?;
            if matches!(inst.opcode, Opcode::TexBemL) {
                let target = register_write_target(dst.reg, ctx);
                let (lscale, loffset) = bump_lum_exprs(n);
                let lum = format!("saturate(({bump}).z * {lscale} + {loffset})");
                let _ = writeln!(
                    out,
                    "    {target} = float4({target}.rgb * {lum}, {target}.a);"
                );
            }
            return Ok(());
        }
        // `bem rN, src0, src1` (ps_1_4) — apply the 2×2 bump matrix to src1 and
        // add src0, writing the .xy result (no sampling). Stage = dst number.
        Opcode::Bem => {
            let dst = inst
                .dst
                .as_ref()
                .ok_or_else(|| EmitError::UnsupportedInstruction("bem missing dst".into()))?;
            let (m00, m01, m10, m11) = bump_matrix_exprs(dst.reg.index);
            let x = format!(
                "({s0}).x + {m00} * ({s1}).x + {m10} * ({s1}).y",
                s0 = srcs[0],
                s1 = srcs[1]
            );
            let y = format!(
                "({s0}).y + {m01} * ({s1}).x + {m11} * ({s1}).y",
                s0 = srcs[0],
                s1 = srcs[1]
            );
            format!("float4({x}, {y}, 0.0, 0.0)")
        }
        // 3×2 / 3×3 matrix-multiply texture addressing. Each `pad` computes one
        // row (a 3-component dot of the register's iterated texcoord with the
        // source) and stashes it in the register's .x; the closing
        // `tex`/`m3x3`/`spec` reads the prior rows from the preceding
        // registers' .x and assembles the sample coordinate.
        Opcode::TexM3x2Pad | Opcode::TexM3x3Pad => {
            let dst = inst.dst.as_ref().ok_or_else(|| {
                EmitError::UnsupportedInstruction("texm3xNpad missing dst".into())
            })?;
            let coord = register_read_expr(dst.reg, ctx)?;
            format!(
                "float4(dot(({coord}).xyz, ({s}).xyz), 0.0, 0.0, 0.0)",
                s = srcs[0]
            )
        }
        // `texm3x2tex tM, src` — second row v = dot(coord_m, src); u = the pad
        // result in t[M-1].x; sample stage M at (u, v).
        Opcode::TexM3x2Tex => {
            let dst = inst.dst.as_ref().ok_or_else(|| {
                EmitError::UnsupportedInstruction("texm3x2tex missing dst".into())
            })?;
            let m = dst.reg.index;
            let coord = register_read_expr(dst.reg, ctx)?;
            let v = format!("dot(({coord}).xyz, ({s}).xyz)", s = srcs[0]);
            let u = format!("t[{}].x", m.saturating_sub(1));
            let coord4 = format!("float4({u}, {v}, 0.0, 0.0)");
            sample_or_compare(ctx, m, &coord4, None, None)
        }
        // `texm3x2depth tM, src` (ps_1_3) — z = pad result (t[M-1].x),
        // w = dot(coord_m, src); write fragment depth = z / w, and 1.0 (the
        // far plane) when w is zero.
        Opcode::TexM3x2Depth => {
            let dst = inst.dst.as_ref().ok_or_else(|| {
                EmitError::UnsupportedInstruction("texm3x2depth missing dst".into())
            })?;
            let m = dst.reg.index;
            let coord = register_read_expr(dst.reg, ctx)?;
            let w = format!("dot(({coord}).xyz, ({s}).xyz)", s = srcs[0]);
            let z = format!("t[{}].x", m.saturating_sub(1));
            let _ = writeln!(
                out,
                "    _depth_storage = float4(({w}) != 0.0 ? saturate(({z}) / ({w})) : 1.0);"
            );
            return Ok(());
        }
        // `texm3x3 / texm3x3tex / texm3x3spec / texm3x3vspec tM, src[, eye]` —
        // assemble the 3-vector normal (u, v, w) from the two preceding pads
        // plus this row's dot. `m3x3` writes it; `tex` samples stage M with it;
        // `spec`/`vspec` reflect an eye vector about it and sample (cube map).
        Opcode::TexM3x3Tex | Opcode::TexM3x3 | Opcode::TexM3x3Spec | Opcode::TexM3x3VSpec => {
            let dst = inst
                .dst
                .as_ref()
                .ok_or_else(|| EmitError::UnsupportedInstruction("texm3x3* missing dst".into()))?;
            let m = dst.reg.index;
            let coord = register_read_expr(dst.reg, ctx)?;
            let u = format!("t[{}].x", m.saturating_sub(2));
            let v = format!("t[{}].x", m.saturating_sub(1));
            let w = format!("dot(({coord}).xyz, ({s}).xyz)", s = srcs[0]);
            let normal = format!("float3({u}, {v}, {w})");
            match inst.opcode {
                Opcode::TexM3x3 => format!("float4({normal}, 1.0)"),
                Opcode::TexM3x3Tex => {
                    let coord4 = format!("float4({normal}, 0.0)");
                    sample_or_compare(ctx, m, &coord4, None, None)
                }
                _ => {
                    let eye = if matches!(inst.opcode, Opcode::TexM3x3Spec) {
                        format!("({e}).xyz", e = srcs[1])
                    } else {
                        // vspec: eye vector from the .w of the three iterated
                        // texture coordinates. The two pad registers already
                        // hold their dot products, so read the interpolants.
                        format!(
                            "float3(in.texcoord{a}.w, in.texcoord{b}.w, in.texcoord{m}.w)",
                            a = m.saturating_sub(2),
                            b = m.saturating_sub(1)
                        )
                    };
                    let refl = format!(
                        "(2.0 * dot({normal}, {eye}) / dot({normal}, {normal}) * {normal} - {eye})"
                    );
                    let coord4 = format!("float4({refl}, 0.0)");
                    sample_or_compare(ctx, m, &coord4, None, None)
                }
            }
        }
        // `texreg2{ar,gb,rgb} tN, tM` — sample stage N using components of the
        // source register as coordinates: ar = (alpha, red), gb = (green,
        // blue), rgb = (red, green, blue) as a 3D coord.
        Opcode::TexReg2Ar => {
            let dst = inst
                .dst
                .as_ref()
                .ok_or_else(|| EmitError::UnsupportedInstruction("texreg2ar missing dst".into()))?;
            let coord4 = format!("float4(({s}).w, ({s}).x, 0.0, 0.0)", s = srcs[0]);
            sample_or_compare(ctx, dst.reg.index, &coord4, None, None)
        }
        Opcode::TexReg2Gb => {
            let dst = inst
                .dst
                .as_ref()
                .ok_or_else(|| EmitError::UnsupportedInstruction("texreg2gb missing dst".into()))?;
            let coord4 = format!("float4(({s}).y, ({s}).z, 0.0, 0.0)", s = srcs[0]);
            sample_or_compare(ctx, dst.reg.index, &coord4, None, None)
        }
        Opcode::TexReg2Rgb => {
            let dst = inst.dst.as_ref().ok_or_else(|| {
                EmitError::UnsupportedInstruction("texreg2rgb missing dst".into())
            })?;
            let coord4 = format!("float4(({s}).xyz, 0.0)", s = srcs[0]);
            sample_or_compare(ctx, dst.reg.index, &coord4, None, None)
        }
        // `texdp3 tN, src` — 3-component dot product, broadcast to all lanes.
        Opcode::TexDp3 => {
            let dst = inst
                .dst
                .as_ref()
                .ok_or_else(|| EmitError::UnsupportedInstruction("texdp3 missing dst".into()))?;
            let coord = register_read_expr(dst.reg, ctx)?;
            format!("float4(dot(({coord}).xyz, ({s}).xyz))", s = srcs[0])
        }
        // `texdp3tex tN, src` — 3-component dot u, then sample stage N as a 1D
        // texture at (u, 0).
        Opcode::TexDp3Tex => {
            let dst = inst
                .dst
                .as_ref()
                .ok_or_else(|| EmitError::UnsupportedInstruction("texdp3tex missing dst".into()))?;
            let coord = register_read_expr(dst.reg, ctx)?;
            let u = format!("dot(({coord}).xyz, ({s}).xyz)", s = srcs[0]);
            let coord4 = format!("float4({u}, 0.0, 0.0, 0.0)");
            sample_or_compare(ctx, dst.reg.index, &coord4, None, None)
        }
        // `texdepth rN` (ps_1_4) — interpret r.x as z, r.y as w; write fragment
        // depth = z / w. Per the D3D9 `texdepth` reference behavior, the
        // divisor is clamped to at most 1.0 *before* the divide and the
        // result rides through a [0,1] clamp; there is no special case for
        // `r.y == 0` — `saturate` turns the resulting ±inf into 1.0 / 0.0, which
        // is the observed D3D9 behaviour. MSL `saturate` == `clamp(.,0,1)`.
        Opcode::TexDepth => {
            let dst = inst
                .dst
                .as_ref()
                .ok_or_else(|| EmitError::UnsupportedInstruction("texdepth missing dst".into()))?;
            let src = register_read_expr(dst.reg, ctx)?;
            let _ = writeln!(
                out,
                "    _depth_storage = float4(saturate(({src}).x / min(({src}).y, 1.0)));"
            );
            return Ok(());
        }
        // Nop has no semantic effect; Ret outside subroutines is invalid
        // in Metal but the parser already strips ret from subroutine bodies,
        // so a stray ret in the main stream emits nothing.
        Opcode::Nop | Opcode::Ret => return Ok(()),
        // SM2.x / SM3 conditional control flow.
        // `if src` is true when src.x is nonzero per the D3D9 spec.
        // No dst, srcs[0] holds the condition operand.
        Opcode::If => {
            let _ = writeln!(out, "    if (({}).x != 0.0) {{", srcs[0]);
            return Ok(());
        }
        // `ifc_<cmp> s0, s1` — comparison flavour rides in the
        // instruction-token control bits, decoded by the parser into
        // `inst.cmp_func`. Always present here; default to `==` if a
        // future bytecode arrives without one (logged by the parser
        // path that produced None).
        Opcode::Ifc => {
            let op_str = inst.cmp_func.map_or("==", super::ir::CmpFunc::op);
            let _ = writeln!(
                out,
                "    if (({}).x {} ({}).x) {{",
                srcs[0], op_str, srcs[1]
            );
            return Ok(());
        }
        Opcode::Else => {
            w(out, "    } else {\n");
            return Ok(());
        }
        Opcode::EndIf => {
            w(out, "    }\n");
            return Ok(());
        }
        // SM2.x / SM3 `loop aL, iN` — iN.x = iteration count,
        // iN.y = initial aL value, iN.z = step. Allocate a fresh
        // `aL_<n>` local so nested loops don't collide; the loop
        // stack tracks the index so RegKind::Loop reads inside the
        // body resolve to the right name.
        Opcode::Loop => {
            let counter_idx = {
                let mut count = ctx.loop_al_count.borrow_mut();
                let idx = *count;
                *count += 1;
                idx
            };
            ctx.loop_stack.borrow_mut().push(Some(counter_idx));
            // iN is in srcs[1] for `loop aL, iN`. srcs[0] is the
            // aL register reference (a `RegKind::Loop` operand the
            // parser materializes); we don't need its expression
            // since aL is locally named.
            let counter = &srcs[1];
            let _ = writeln!(
                out,
                "    for (int aL_{counter_idx} = ({counter}).y, _aL_step_{counter_idx} = ({counter}).z, _aL_end_{counter_idx} = ({counter}).x; \
                 _aL_end_{counter_idx}-- > 0; aL_{counter_idx} += _aL_step_{counter_idx}) {{"
            );
            return Ok(());
        }
        // `rep iN` — iterate iN.x times. No aL allocated.
        Opcode::Rep => {
            ctx.loop_stack.borrow_mut().push(None);
            let depth = ctx.loop_stack.borrow().len() - 1;
            let _ = writeln!(
                out,
                "    for (int _rep_{depth} = 0; _rep_{depth} < ({c}).x; ++_rep_{depth}) {{",
                c = srcs[0]
            );
            return Ok(());
        }
        Opcode::EndLoop | Opcode::EndRep => {
            ctx.loop_stack.borrow_mut().pop();
            w(out, "    }\n");
            return Ok(());
        }
        Opcode::Break => {
            w(out, "    break;\n");
            return Ok(());
        }
        Opcode::BreakC => {
            let op_str = inst.cmp_func.map_or("==", super::ir::CmpFunc::op);
            let _ = writeln!(
                out,
                "    if (({}).x {} ({}).x) break;",
                srcs[0], op_str, srcs[1]
            );
            return Ok(());
        }
        // SM3 `setp_<cmp> p0, s0, s1` — componentwise predicate set.
        // Bypass `store_dst`: p0 is bool4, the standard write-mask
        // path expects float4 lvalues. The destination write mask and an
        // instruction predicate narrow the write the same way they do for
        // a float destination. `inst.cmp_func` is decoded by the parser;
        // default to `==` if absent.
        Opcode::SetP => {
            let op_str = inst.cmp_func.map_or("==", super::ir::CmpFunc::op);
            let cmp = format!("({} {} {})", srcs[0], op_str, srcs[1]);
            let mask = inst.dst.map_or(WriteMask::ALL, |d| d.write_mask);
            let (target, value) = if mask == WriteMask::ALL {
                ("p0".to_string(), cmp)
            } else {
                let chars = write_mask_chars(mask);
                (format!("p0.{chars}"), format!("{cmp}.{chars}"))
            };
            if let Some(pred) = inst.predicate.as_ref() {
                let predicate = predicate_mask_expr(pred, mask);
                let _ = writeln!(
                    out,
                    "    {target} = select({target}, {value}, {predicate});"
                );
            } else {
                let _ = writeln!(out, "    {target} = {value};");
            }
            return Ok(());
        }
        // `breakp p0.comp` consumes a regular predicate source. The generic
        // source load above applies its required replicate swizzle and
        // optional Boolean negation before this scalar test.
        Opcode::BreakP => {
            let pred = srcs.first().ok_or_else(|| {
                EmitError::UnsupportedInstruction("breakp without predicate operand".into())
            })?;
            let _ = writeln!(out, "    if (({pred}).x != 0.0) break;");
            return Ok(());
        }
        // `call sN` — inline-expand the labelled subroutine. The
        // src operand carries the label index in `reg.index`. The
        // expansion stack rejects cycles with a once-per-label warn.
        Opcode::Call => {
            let label_id = u32::from(inst.srcs[0].reg.index);
            expand_subroutine(out, label_id, ctx)?;
            return Ok(());
        }
        // `callnz sN, src` — Call gated on `src.x != 0`. src0 is the
        // label, src1 is the condition.
        Opcode::CallNz => {
            let label_id = u32::from(inst.srcs[0].reg.index);
            let _ = writeln!(out, "    if (({}).x != 0.0) {{", srcs[1]);
            expand_subroutine(out, label_id, ctx)?;
            w(out, "    }\n");
            return Ok(());
        }
        Opcode::MovA => {
            // `mova a0, src` writes the VS-local int4 address register. See
            // `write_address_register` for why this bypasses `store_dst`.
            let Some(dst) = inst.dst else {
                return Err(EmitError::UnsupportedInstruction(
                    "MovA without dst".to_string(),
                ));
            };
            write_address_register(
                out,
                dst,
                &srcs[0],
                /* use_floor */ false,
                inst.predicate.as_ref(),
            );
            return Ok(());
        }
        op => return Err(EmitError::UnsupportedInstruction(format!("{op:?}"))),
    };

    if let Some(dst) = inst.dst {
        // vs_1_1 writes the address register with a plain `mov a0, …`
        // (the `mova` opcode arrived in SM2). Route any VS write to
        // `RegKind::Addr` through the int4 `a` register, bypassing the
        // float `store_dst` path the same way the `MovA` arm does.
        if dst.reg.kind == RegKind::Addr && ctx.is_vertex() {
            write_address_register(out, dst, &expr, /* use_floor */ true, None);
            return Ok(());
        }
        // Predicated execution keeps each destination component whose
        // corresponding swizzled predicate component is false. The destination
        // write mask narrows both the value and predicate vectors together.
        store_dst(out, dst, &expr, ctx, inst.predicate.as_ref())?;
    }
    Ok(())
}

/// Inline-expand a subroutine body at a `Call` / `CallNz` site.
///
/// Cycle detection: if the label is already on the expansion stack,
/// warn once and skip. Missing labels (call to an undefined id)
/// also warn-and-skip rather than failing the emit — best-effort
/// translation, surface the issue.
fn expand_subroutine(out: &mut String, label: u32, ctx: &EmitContext) -> Result<(), EmitError> {
    let Some(subs) = ctx.subroutines else {
        mtld3d_shared::log_once_warn_by!(
            target: super::LOG_TARGET,
            key: u64::from(label),
            "dxso: call sN with no subroutine map → skipped (label {label})"
        );
        return Ok(());
    };
    let Some(body) = subs.get(&label) else {
        mtld3d_shared::log_once_warn_by!(
            target: super::LOG_TARGET,
            key: u64::from(label),
            "dxso: call to undefined subroutine label {label} → skipped"
        );
        return Ok(());
    };
    {
        let stack = ctx.expansion_stack.borrow();
        if stack.contains(&label) {
            drop(stack);
            mtld3d_shared::log_once_warn_by!(
                target: super::LOG_TARGET,
                key: u64::from(label),
                "dxso: recursive call detected at label {label} → expansion skipped"
            );
            return Ok(());
        }
    }
    ctx.expansion_stack.borrow_mut().push(label);
    for sub_inst in body {
        translate_instruction(out, sub_inst, ctx)?;
    }
    ctx.expansion_stack.borrow_mut().pop();
    Ok(())
}

// ── Matrix multiply ──
// m*x* dst, s0, c_base: expands to `rows` dot products across `cols`-wide
// vectors. `mat_start` is the first matrix row; subsequent rows are at
// index+1..index+rows-1.

fn emit_matmul(
    row_expr: &str,
    mat_start: &SrcOperand,
    cols: u8,
    rows: u8,
    ctx: &EmitContext,
) -> Result<String, EmitError> {
    let mut components = Vec::with_capacity(rows as usize);
    for i in 0..rows {
        let mat_row = SrcOperand {
            reg: Register {
                kind: mat_start.reg.kind,
                index: mat_start.reg.index + u16::from(i),
            },
            ..*mat_start
        };
        let mat_expr = load_src(&mat_row, ctx)?;
        let inner = if cols == 3 {
            format!("dot(({row_expr}).xyz, ({mat_expr}).xyz)")
        } else {
            format!("dot({row_expr}, {mat_expr})")
        };
        components.push(inner);
    }
    // Pad to float4 so the expression type matches dst. Unused lanes are 0.
    while components.len() < 4 {
        components.push("0.0".to_string());
    }
    Ok(format!(
        "float4({}, {}, {}, {})",
        components[0], components[1], components[2], components[3]
    ))
}

// ── Source operand expression ──

/// Resolve the innermost open `loop aL, iN` frame to the index `n` of its `aL_<n>` local.
///
/// Returns `None` when there is no enclosing `loop` (an `aL` reference inside
/// only `rep iN` blocks, or outside any loop) — malformed bytecode the caller
/// handles by warning and falling back.
fn current_loop_al(ctx: &EmitContext) -> Option<usize> {
    ctx.loop_stack.borrow().iter().rev().find_map(|f| *f)
}

/// Whether source operand `index` of `inst` has a value to load before the opcode's arm runs.
///
/// A sampler names a binding, not a value. The `aL` operand of `loop aL,
/// iN` names the counter that the `Loop` arm itself declares, so no loop
/// frame holds it yet.
fn loads_source(inst: &Instruction, index: usize) -> bool {
    let operand = &inst.srcs[index];
    !(operand.reg.kind == RegKind::Sampler || (inst.opcode == Opcode::Loop && index == 0))
}

/// The scalar int a relative operand adds to its register number.
fn relative_index_expr(rel: RelativeAddr, ctx: &EmitContext) -> Result<String, EmitError> {
    Ok(match rel.reg.kind {
        // `a0` — scalar-sourced from the first swizzle component.
        RegKind::Addr => {
            let rel_component = b"xyzw"[rel.swizzle.0[0] as usize] as char;
            format!("a.{rel_component}")
        }
        // `aL` — the int loop counter of the innermost enclosing loop.
        RegKind::Loop => current_loop_al(ctx).map_or_else(
            || {
                mtld3d_shared::log_once_warn!(target: super::LOG_TARGET,
                    "dxso: [aL + N] outside a loop scope → indexes from 0"
                );
                "0".to_string()
            },
            |idx| format!("aL_{idx}"),
        ),
        other => {
            return Err(EmitError::UnsupportedRegisterKind(format!(
                "rel_addr using unsupported register {other:?}"
            )));
        }
    })
}

fn load_src(src: &SrcOperand, ctx: &EmitContext) -> Result<String, EmitError> {
    let base = if let Some(rel) = src.rel_addr {
        // Relative addressing: `c[<index> + N]`. D3D9 allows this only on the
        // constant buffer. The dynamic index is either the address register
        // (`c[a0.<swiz> + N]`, SM1/SM2) or the loop counter inside a
        // `loop aL, iN` block (`c[aL + N]`, SM2+); both resolve to a scalar
        // int. Anything else is not something the parser should produce — if
        // it ever does, fail loudly rather than emit garbage.
        if src.reg.kind != RegKind::Const {
            return Err(EmitError::UnsupportedRegisterKind(format!(
                "rel_addr on non-const register {:?}",
                src.reg.kind
            )));
        }
        let rel_index = relative_index_expr(rel, ctx)?;
        let buf = if ctx.is_vertex() { "vs_c" } else { "ps_c" };
        if ctx.def_consts.is_empty() {
            format!("{buf}[{rel_index} + {}]", src.reg.index)
        } else {
            // `def`-declared constants live in scalar locals, invisible to the
            // uniform buffer; the helper overlays them onto the dynamic index.
            format!("mtld3d_const_rel({rel_index} + {}, {buf})", src.reg.index)
        }
    } else {
        register_read_expr(src.reg, ctx)?
    };
    let swizzled = apply_swizzle(&base, src.swizzle);
    let modified = apply_src_modifier(&swizzled, src.modifier);
    Ok(modified)
}

fn register_read_expr(reg: Register, ctx: &EmitContext) -> Result<String, EmitError> {
    Ok(match reg.kind {
        RegKind::Temp => format!("r[{}]", reg.index),
        RegKind::Const => {
            if ctx.def_consts.contains(&reg.index) {
                // `def` constants are already clamped at their definition for
                // ps_1_x (see `emit_ps_function`), so the read is the bare local.
                format!("c{}", reg.index)
            } else if !ctx.is_vertex() && ctx.is_sm1() {
                // ps_1_x clamps float constant register reads to [-1, 1] (the
                // fixed-point hardware range). The backing buffer holds the raw
                // value, so clamp at the read.
                format!("clamp(ps_c[{}], -1.0, 1.0)", reg.index)
            } else {
                let buf = if ctx.is_vertex() { "vs_c" } else { "ps_c" };
                format!("{buf}[{}]", reg.index)
            }
        }
        RegKind::Input => {
            if ctx.is_vertex() {
                if ctx.vs_input_provided(reg.index) {
                    format!("in.v{}", reg.index)
                } else {
                    // The vertex declaration omits this input — D3D9 reads zero.
                    "float4(0.0)".to_owned()
                }
            } else {
                // An input no `dcl` names reads colour `N`, which
                // `DxsoProgram::reads_color_input` counts as a colour read.
                ctx.ps_input_map
                    .and_then(|m| m.get(&reg.index))
                    .cloned()
                    .unwrap_or_else(|| format!("in.color{}", reg.index))
            }
        }
        // Direct named constants we allow reading back (rare — mostly for
        // instructions that reference their own dst as a src, e.g. Cmp).
        RegKind::ColorOut => format!("oC{}", reg.index),
        // Reg type 3 is context-dependent in DXSO: VS `a0` address
        // register, PS `tN` texture-coordinate input register (SM1.x/SM2.0).
        // For VS it widens from int4 → float4 so the standard swizzle /
        // modifier pipeline keeps working; most uses go through the
        // `rel_addr` path above. For PS it is implicitly bound to the Nth
        // texcoord varying — PS SM2 never writes to `tN`, so we only need
        // the read path here.
        RegKind::Addr => {
            if ctx.is_vertex() {
                "float4(a)".to_string()
            } else if ctx.is_sm1() {
                // SM1 PS: read-write `tN` register backed by the `t[]` array
                // (seeded from the texcoord varyings in `emit_ps_function`).
                format!("t[{}]", reg.index)
            } else {
                format!("in.texcoord{}", reg.index)
            }
        }
        // `aL` reads inside a `loop aL, iN` block — scan back through
        // the open scopes for the most recent Loop frame (a `Some`
        // entry) and use its `aL_<n>` local. Reads outside any loop,
        // or inside only `rep` blocks (which have no aL), warn and
        // return zero so the surface stays diagnosable.
        RegKind::Loop => current_loop_al(ctx).map_or_else(
            || {
                mtld3d_shared::log_once_warn!(target: super::LOG_TARGET,
                    "dxso: aL read outside a loop scope → returns float4(0)"
                );
                "float4(0)".to_string()
            },
            |idx| format!("float4(aL_{idx})"),
        ),
        // `iN` integer-constant reads. A `defi`-declared constant is a baked
        // `int4 iN` local; a dynamic one (fed by Set*ShaderConstantI) reads
        // the stage's runtime file (`vs_i` / `ps_i`). Cast to float4 so the
        // standard swizzle / modifier pipeline applies.
        RegKind::ConstInt => {
            if ctx.def_int_consts.contains(&reg.index) {
                format!("float4(i{})", reg.index)
            } else if ctx.is_vertex() {
                format!("float4(vs_i[{}])", reg.index)
            } else {
                format!("float4(ps_i[{}])", reg.index)
            }
        }
        // `bN` boolean-constant reads. A `defb`-declared constant is a baked
        // `bool bN` local; a dynamic one (fed by Set*ShaderConstantB) reads
        // bit N of the stage's runtime bitmask (`vs_b` / `ps_b`). Both widen to
        // float4 so `if`'s `.x != 0.0` test and the `!` modifier apply
        // unchanged.
        RegKind::ConstBool => {
            if ctx.def_bool_consts.contains(&reg.index) {
                format!("float4(float(b{}))", reg.index)
            } else if ctx.is_vertex() {
                format!("float4(float((vs_b >> {}u) & 1u))", reg.index)
            } else {
                format!("float4(float((ps_b >> {}u) & 1u))", reg.index)
            }
        }
        // `p0` is stored as bool4, while ordinary source operands flow through
        // the float4 swizzle and modifier pipeline. Flow-control instructions
        // consume one replicated component after those operations.
        RegKind::Predicate => "float4(p0)".to_string(),
        // Label register reads only land here as the operand of
        // `Call sN` / `CallNz` — the emit arm pulls `reg.index`
        // directly off the parsed `SrcOperand` rather than this
        // string, so the placeholder is never used. Emitting one
        // keeps `load_src` from failing on the label argument.
        RegKind::Label => format!("/* label {} */", reg.index),
        // SM3 PS dedicated registers. Reg index disambiguates:
        //   0 = vPos  → screen-space pixel coord (`v_pos` is the
        //               [[position]] fragment-function arg).
        //   1 = vFace → ±1.0 float (`v_face` is computed from
        //               `front_facing` in the function prologue).
        // The reads only land here when a matching `dcl_*` was seen
        // by `emit_ps_function` (the bool flags gate emission of the
        // corresponding fragment-function arg). A read without a
        // declaration would compile-fail; warn-and-zero so the
        // surface is at least diagnosable.
        RegKind::MiscType => match reg.index {
            // vPos = the `[[position]]` from the `Varyings` (`in.position`).
            // D3D9 vPos is the INTEGER pixel coord (so `frc(vPos)` is 0 at a
            // pixel), but Metal `[[position]]` is the pixel CENTRE (x+0.5) —
            // subtract 0.5 to match D3D9. Into a target rasterized below the
            // reported resolution the centre is first scaled into the
            // reported space and floored, which keeps the integer contract
            // and lands on the reported pixel the render pixel's centre is in.
            0 if ctx.ps_vpos_scaled() => {
                "float4(floor(in.position.xy * ps_draw.vpos_scale.xy), in.position.zw)".to_string()
            }
            0 if ctx.ps_has_vpos() => "(in.position - 0.5)".to_string(),
            1 if ctx.ps_has_vface() => "float4(v_face)".to_string(),
            other => {
                mtld3d_shared::log_once_warn_by!(
                    target: super::LOG_TARGET,
                    key: u64::from(other),
                    "dxso: PS3 MiscType reg {other} read without matching dcl → returns float4(0)"
                );
                "float4(0.0)".to_string()
            }
        },
        kind => return Err(EmitError::UnsupportedRegisterKind(format!("{kind:?}"))),
    })
}

fn apply_swizzle(base: &str, swiz: Swizzle) -> String {
    if swiz == Swizzle::IDENTITY {
        return base.to_string();
    }
    let chars: String = swiz
        .0
        .iter()
        .map(|&c| b"xyzw"[c as usize] as char)
        .collect();
    format!("({base}).{chars}")
}

fn apply_src_modifier(expr: &str, m: SrcModifier) -> String {
    match m {
        SrcModifier::None => expr.to_string(),
        SrcModifier::Neg => format!("(-{expr})"),
        SrcModifier::Bias => format!("({expr} - 0.5)"),
        SrcModifier::BiasNeg => format!("-({expr} - 0.5)"),
        SrcModifier::Sign => format!("(2.0 * {expr} - 1.0)"),
        SrcModifier::SignNeg => format!("(1.0 - 2.0 * {expr})"),
        SrcModifier::Comp => format!("(1.0 - {expr})"),
        SrcModifier::X2 => format!("(2.0 * {expr})"),
        SrcModifier::X2Neg => format!("(-2.0 * {expr})"),
        SrcModifier::Abs => format!("abs({expr})"),
        SrcModifier::AbsNeg => format!("(-abs({expr}))"),
        // Dz/Dw: perspective divide for `tex2Dproj` (HLSL) / `texldp`
        // (DXSO). FXC encodes the projective form as `texld` with this
        // modifier on the coord source; divide the whole coord vector
        // by `.z` (Dz) or `.w` (Dw) before sampling. Required for
        // projective shadow sampling (e.g. CSM foliage receivers) and
        // any other projective texture op.
        SrcModifier::Dz | SrcModifier::Dw => {
            let component = if matches!(m, SrcModifier::Dz) {
                'z'
            } else {
                'w'
            };
            format!("({expr} / ({expr}).{component})")
        }
        SrcModifier::Not => {
            // Logical NOT — for float operands the D3D9 semantic is
            // component-wise "non-zero → false, zero → true". MSL
            // `bool4(v)` evaluates each lane as non-zero; `!bool4(v)`
            // negates; cast back to float4 keeps downstream `.xyzw`
            // reads typed. Instruction predicate operands are handled
            // separately by `predicate_mask_expr` and never reach this arm.
            format!("float4(!bool4({expr}))")
        }
    }
}

// ── Destination storage ──

/// Write the VS int4 address register `a`.
///
/// Rounds and conditionally writes each selected address-register component.
///
/// Shared by `mova` (SM2+) and a plain `mov a0, …` (`vs_1_1`, which predates
/// `mova`). Bypasses `store_dst`'s `saturate()` / float-swizzle path because
/// neither applies to the int4 `a`.
fn write_address_register(
    out: &mut String,
    dst: DstOperand,
    value: &str,
    use_floor: bool,
    predicate: Option<&SrcOperand>,
) {
    // D3D9: `mova` (SM2+) rounds the float to the nearest integer; a plain
    // `mov` to the address register (vs_1_1, which has no `mova`) FLOORS it
    // (mova -2.4 → -2, but mov -2.4 → -3).
    let conv = if use_floor { "floor" } else { "round" };
    let rounded = format!("int4({conv}({value}))");
    let mask = dst.write_mask;
    let (target, value) = if mask == WriteMask::ALL {
        ("a".to_string(), rounded)
    } else {
        let chars = write_mask_chars(mask);
        (format!("a.{chars}"), format!("({rounded}).{chars}"))
    };
    if let Some(pred) = predicate {
        let predicate = predicate_mask_expr(pred, mask);
        let _ = writeln!(
            out,
            "    {target} = select({target}, {value}, {predicate});"
        );
    } else {
        let _ = writeln!(out, "    {target} = {value};");
    }
}

fn store_dst(
    out: &mut String,
    dst: DstOperand,
    value: &str,
    ctx: &EmitContext,
    predicate: Option<&SrcOperand>,
) -> Result<(), EmitError> {
    // PS 1.x result shift modifier (`_x2`/`_x4`/`_x8`, `_d2`/`_d4`/`_d8`):
    // multiply the result by 2^shift_scale, applied before `_sat`. The field
    // is zero for every SM2+ shader, so SM2/SM3 emit is unchanged.
    let scaled = if dst.shift_scale == 0 {
        value.to_string()
    } else {
        format!(
            "({value} * {})",
            fmt_float(2.0_f32.powi(i32::from(dst.shift_scale)))
        )
    };
    let value = if dst.mods.contains(DstMods::SATURATE) {
        format!("saturate({scaled})")
    } else {
        scaled
    };
    let mask = dst.write_mask;
    let Some(rel) = dst.rel_addr else {
        let target = register_write_target(dst.reg, ctx);
        store_lanes(out, target, value, mask, predicate);
        return Ok(());
    };
    // `o[aL + N]`: the outputs are members and locals, not an array, so the
    // index picks one of the declared ones. D3D9 leaves a write past them
    // undefined, and here it goes nowhere.
    let index = relative_index_expr(rel, ctx)?;
    let _ = writeln!(out, "    {{\n    float4 _indexed = {value};");
    let _ = writeln!(out, "    switch ({index} + {}) {{", dst.reg.index);
    let targets = ctx.vs_output_map.into_iter().flatten();
    for ((_, number), target) in targets.filter(|((kind, _), _)| *kind == dst.reg.kind) {
        let _ = writeln!(out, "    case {number}:");
        store_lanes(out, target.clone(), "_indexed".to_owned(), mask, predicate);
        w(out, "    break;\n");
    }
    w(out, "    default: break;\n    }\n    }\n");
    Ok(())
}

/// Assign the lanes `mask` names of `value` to `target`, where the predicate holds if there is one.
fn store_lanes(
    out: &mut String,
    target: String,
    value: String,
    mask: WriteMask,
    predicate: Option<&SrcOperand>,
) {
    let (target, value) = if mask == WriteMask::ALL {
        (target, value)
    } else {
        let chars = write_mask_chars(mask);
        (format!("{target}.{chars}"), format!("({value}).{chars}"))
    };
    if let Some(pred) = predicate {
        let predicate = predicate_mask_expr(pred, mask);
        let _ = writeln!(
            out,
            "    {target} = select({target}, {value}, {predicate});"
        );
    } else {
        let _ = writeln!(out, "    {target} = {value};");
    }
}

/// Build the Boolean vector controlling a predicated destination store.
///
/// The destination write mask selects the predicate swizzle components that
/// correspond to the components being stored. A replicate swizzle repeats its
/// selected lane, while `Not` inverts each selected component independently.
fn predicate_mask_expr(pred: &SrcOperand, mask: WriteMask) -> String {
    let mut chars = String::new();
    for component in 0..4 {
        if mask.covers(component) {
            let selected = pred.swizzle.0[component as usize];
            chars.push(b"xyzw"[selected as usize] as char);
        }
    }
    let base = if chars == "xyzw" {
        "p0".to_string()
    } else {
        format!("p0.{chars}")
    };
    if pred.modifier == SrcModifier::Not {
        format!("!({base})")
    } else {
        base
    }
}

fn register_write_target(reg: Register, ctx: &EmitContext) -> String {
    // SM3 VS: the dcl semantic is the source of truth for any
    // output-flavor write, regardless of which output reg kind the
    // compiler picked. Consult the dcl-derived map first; fall through
    // to SM2 register-kind defaults only when the map is absent (SM2)
    // or has no entry (a missing-dcl bug — sink-and-warn).
    if let Some(map) = ctx.vs_output_map
        && link::is_output_kind(reg.kind)
    {
        return map.get(&(reg.kind, reg.index)).map_or_else(
            || {
                mtld3d_shared::log_once_warn_by!(
                    target: super::LOG_TARGET,
                    key: u64::from(reg.index),
                    "dxso: VS3 output {:?}[{}] written without matching dcl → write sunk",
                    reg.kind,
                    reg.index
                );
                "_rastout_discard".to_string()
            },
            std::clone::Clone::clone,
        );
    }

    match reg.kind {
        RegKind::Temp => format!("r[{}]", reg.index),
        RegKind::RastOut => match reg.index {
            0 => "out.position".to_string(),
            1 => "out.fog".to_string(),
            // SM2 `oPts` — point-size output. Routed through the
            // float4 `_psize_storage` local so `store_dst`'s
            // write_mask path stays uniform; .x is extracted to the
            // scalar `out.point_size` field at return.
            2 => "_psize_storage".to_string(),
            other => {
                mtld3d_shared::log_once_warn!(target: super::LOG_TARGET,
                    "dxso: RastOut index {other} dropped (write sunk to scratch local)"
                );
                "_rastout_discard".to_string()
            }
        },
        RegKind::AttrOut => format!("out.color{}", reg.index),
        RegKind::TexcoordOut => format!("out.texcoord{}", reg.index),
        // SM1 PS `tN` write target — the read-write texcoord/sample register
        // (`tex`/`texcoord`/`texbem` results). VS address-register writes are
        // intercepted before `store_dst` (see `translate_instruction`), so
        // this arm is only reached for SM1 pixel shaders.
        RegKind::Addr => format!("t[{}]", reg.index),
        RegKind::ColorOut => format!("oC{}", reg.index),
        RegKind::DepthOut => {
            if ctx.ps_has_depth_out() {
                "_depth_storage".to_string()
            } else {
                mtld3d_shared::log_once_warn!(target: super::LOG_TARGET,
                    "dxso: DepthOut write hit a PS without a depth-out scan flag → write sunk"
                );
                "/* oDepth */".to_string()
            }
        }
        // SM3 predicate register `p0`. SetP bypasses `store_dst`
        // (p0 is bool4, write-mask path expects float4), so a write
        // here only fires for unusual bytecode; warn rather than
        // emit garbage.
        RegKind::Predicate => {
            mtld3d_shared::log_once_warn!(target: super::LOG_TARGET,
                "dxso: Predicate (p0) dst hit `store_dst` — only setp should write p0; check parser"
            );
            "/* p0 */".to_string()
        }
        other => {
            mtld3d_shared::log_once_warn!(target: super::LOG_TARGET, "dxso: unsupported dst RegKind={other:?} → write discarded");
            format!("/* unsupported reg {other:?} */")
        }
    }
}

/// Picks the coord swizzle for a sample call based on the bound texture's type.
///
/// 2D → `xy`, Cube / 3D → `xyz`. Shared by the plain `texld`, `texldl`, and
/// `texldd` translations so future texture-dimensionality work has one site
/// to update.
fn sampler_coord_swizzle(ctx: &EmitContext, sampler_idx: u16) -> &'static str {
    match ctx.samplers.and_then(|m| m.get(&sampler_idx)) {
        Some(TextureType::TextureCube | TextureType::Texture3D) => "xyz",
        _ => "xy",
    }
}

/// True for SM1 texture ops that issue a `sample` call.
///
/// So the destination register's stage needs an implicit sampler binding. SM1
/// bytecode has no `dcl_<dim> sN`; the sampler bound to a stage is implicit
/// (stage N → sampler N). Excludes the pad / dot-only / depth-only ops.
const fn sm1_op_samples(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::TexLd
            | Opcode::TexBem
            | Opcode::TexBemL
            | Opcode::TexM3x2Tex
            | Opcode::TexM3x3Tex
            | Opcode::TexM3x3Spec
            | Opcode::TexM3x3VSpec
            | Opcode::TexReg2Ar
            | Opcode::TexReg2Gb
            | Opcode::TexReg2Rgb
            | Opcode::TexDp3Tex
    )
}

/// Emit a sampling expression honouring D3D9's hardware shadow filter:
///
/// * Color slot → `s.sample(samp, coord.<sw>[, suffix])` returning float4.
/// * Depth slot → `s.sample_compare(samp, coord.xy, saturate(coord.z)[, suffix])`
///   returning a single PCF result; broadcast to `float4(...)` so the
///   register stays a `float4` for downstream `.xyzw` reads.
///
/// The D3D9 shadow-mapping idiom is `tex2D(s, float3(uv, z_ref))` against
/// a depth-format texture: hardware returns "is `z_ref` ≤ stored depth?"
/// as a 0..1 PCF value. Metal exposes the same primitive as
/// `depth2d<float>::sample_compare(sampler, coord, ref)`, gated on the
/// sampler's `compareFunction` being non-`Never` — that bit is set on
/// the bind side via the encoder's `is_compare` sampler-key flag.
///
/// The reference is `saturate`d to `[0, 1]`. D3D9 authors `z_ref` for a D24
/// UNORM depth target, but Apple Silicon has no UNORM depth format — every
/// depth texture is promoted to `Depth32Float` (`format.rs`), which does
/// not clamp the comparison reference the way fixed-point UNORM does. A
/// `z_ref` slightly past 1.0 (routine at shadow-cascade edges) would then
/// read as fully occluded.
///
/// `suffix` is the trailing `, level(...)` (texldl) or `, gradientNN(...)`
/// (texldd) text; `instruction_bias` is the `texldb` coordinate `.w`.
/// `sample_compare` accepts the explicit-LOD suffixes unchanged; depth
/// samples ignore the instruction bias and pin the stage's finest level.
fn sample_or_compare(
    ctx: &EmitContext,
    sampler_idx: u16,
    coord_expr: &str,
    suffix: Option<&str>,
    instruction_bias: Option<&str>,
) -> String {
    let coord_swizzle = sampler_coord_swizzle(ctx, sampler_idx);
    let suffix_str = suffix.unwrap_or("");
    if sampler_idx < 16 && ctx.ps_fetch4_mask & (1 << sampler_idx) != 0 {
        return fetch4_sample(
            sampler_idx,
            &format!("({coord_expr}).xy"),
            ctx.is_depth_sampler(sampler_idx),
            ctx.ps_fetch4_alpha_mask & (1 << sampler_idx) != 0,
        );
    }
    if ctx.is_raw_depth_sampler(sampler_idx) {
        // INTZ/DF24/DF16 read normalized depth through `.sample()` instead of
        // a shadow comparison. INTZ broadcasts it; DF formats fill GBA as 0,0,1.
        // The projective `.q` divide, if any,
        // was already folded into `coord_expr` by the texldp caller. Pin the
        // stage's finest level (`pinned_depth_level`) for the same
        // discard-derivative reason as the compare path; texldl/texldd
        // override via their suffix.
        let default_level = pinned_depth_level(ctx, sampler_idx);
        let lod_suffix = if suffix_str.is_empty() {
            default_level.as_str()
        } else {
            suffix_str
        };
        let fill = if ctx.ps_raw_depth_red_mask & (1 << sampler_idx) != 0 {
            ", 0.0, 0.0, 1.0"
        } else {
            ""
        };
        return format!(
            "float4(s{sampler_idx}.sample(samp{sampler_idx}, ({coord_expr}).xy{lod_suffix}){fill})"
        );
    }
    if ctx.is_depth_sampler(sampler_idx) {
        // Plain `texld` against a depth sampler has no explicit LOD
        // suffix; Metal would then use implicit gradients to pick the
        // mip level. Cascade shadow maps have no mips, and implicit
        // gradients in a 2×2 quad where a neighbour ran
        // `discard_fragment` are *undefined* per the Metal spec —
        // exactly the case for alpha-cut foliage shadow receivers.
        // Pin the stage's finest level (`pinned_depth_level`, level 0
        // unless the stage clamps) to eliminate the discard-driven
        // derivative dependency. `texldl` / `texldd` already pass their own
        // suffix and override this default.
        let default_level = pinned_depth_level(ctx, sampler_idx);
        let lod_suffix = if suffix_str.is_empty() {
            default_level.as_str()
        } else {
            suffix_str
        };
        format!(
            "float4(s{sampler_idx}.sample_compare(samp{sampler_idx}, ({coord_expr}).xy, saturate(({coord_expr}).z){lod_suffix}))"
        )
    } else {
        // `D3DSAMP_MIPMAPLODBIAS` shifts the mip the hardware selects. MSL
        // accepts exactly one LOD option per call, so a suffixed sample keeps
        // its own: `texldl` carries the bias in its level expression and
        // `texldd` folds the shift into its gradients at the call site.
        let bias = if suffix_str.is_empty() {
            match (instruction_bias, ctx.has_lod_bias()) {
                (Some(instruction), true) => {
                    format!(", bias({instruction} + lod_bias[{sampler_idx}].x)")
                }
                (Some(instruction), false) => format!(", bias({instruction})"),
                (None, true) => format!(", bias(lod_bias[{sampler_idx}].x)"),
                (None, false) => String::new(),
            }
        } else {
            String::new()
        };
        let coord = format!("({coord_expr}).{coord_swizzle}");
        let coord = if coord_swizzle == "xy"
            && sampler_idx < 16
            && ctx.ps_point_filter_mask & (1 << sampler_idx) != 0
        {
            subtexel_coord(sampler_idx, &coord)
        } else {
            coord
        };
        format!("s{sampler_idx}.sample(samp{sampler_idx}, {coord}{suffix_str}{bias})")
    }
}

/// The `level(...)` suffix of a depth sample that names no level of its own.
///
/// Depth samples pin a level instead of computing one (see
/// [`sample_or_compare`]). D3D9 samples the stage's finest level there, the
/// slot row's `.w` under the LOD table, which is below 0 for a slot with no
/// clamp.
fn pinned_depth_level(ctx: &EmitContext, sampler_idx: u16) -> String {
    if ctx.has_lod_bias() {
        format!(", level(max(lod_bias[{sampler_idx}].w, 0.0))")
    } else {
        ", level(0)".to_string()
    }
}

/// Sample a programmable SM2+ texture and apply the sampler operand's result swizzle.
///
/// D3D9 applies this swizzle after lookup and before destination saturation and
/// masking. `translate_instruction` passes this expression to `store_dst`, so
/// those later operations retain their required order.
fn sample_with_result_swizzle(
    ctx: &EmitContext,
    sampler: &SrcOperand,
    coord_expr: &str,
    suffix: Option<&str>,
    instruction_bias: Option<&str>,
) -> String {
    let texture_result =
        sample_or_compare(ctx, sampler.reg.index, coord_expr, suffix, instruction_bias);
    apply_swizzle(&texture_result, sampler.swizzle)
}

fn write_mask_chars(m: WriteMask) -> String {
    let mut s = String::new();
    for i in 0..4 {
        if m.covers(i) {
            s.push(b"xyzw"[i as usize] as char);
        }
    }
    s
}

fn fmt_float(v: f32) -> String {
    // Special IEEE values need their MSL macro spellings — Rust's `{}` prints
    // `NaN` / `inf` / `-inf`, none of which are valid MSL float literals
    // (`NaN` would even get a spurious `.0` appended below). `metal_stdlib`
    // provides `NAN` and `INFINITY`.
    if v.is_nan() {
        return "NAN".to_string();
    }
    if v.is_infinite() {
        return if v < 0.0 {
            "-INFINITY".to_string()
        } else {
            "INFINITY".to_string()
        };
    }
    // Always emit with a decimal point so the literal parses as float in MSL.
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

#[cfg(test)]
#[cfg(target_os = "macos")]
mod tests;
