//! What a parsed program reads of the per-draw state its variants key on.
//!
//! A pixel variant collects state from the whole device: every bound stage's
//! texture kind and filter, every colour attachment, the depth attachment, the
//! shade mode. A program reads only part of it, so two draws that differ in
//! the rest compile the same MSL. [`ProgramReads`] records that part once per
//! program and narrows each draw's key to it, so those draws share one
//! library.

use mtld3d_types::{D3DCMP_GREATEREQUAL, D3DCMP_NEVER};

use super::{
    air,
    emit::{VariantFlags, VariantKey, VsSamplerKinds, declared_ps_samplers, explicit_lod_samplers},
    ir::{DxsoProgram, ShaderType},
};

/// Sampler slots a D3D9 pixel shader can declare, `s0` to `s15`.
///
/// Also the texture stages a draw captures (`draw_data::STAGE_COUNT`); a
/// declared slot past it keys nothing.
pub const SAMPLER_SLOTS: usize = 16;

/// The parts of a draw's state a parsed program reads, computed once per program.
///
/// Copied out of the encoder's per-program map once per stage of a draw, so
/// it stays a few bytes wide.
#[derive(Clone, Copy, Default)]
pub struct ProgramReads {
    /// Bit `i` set when the program declares sampler `s<i>`.
    sampler_mask: u16,
    /// Declared slots the program samples at an explicit level (`texldl`).
    explicit_lod_mask: u16,
    /// [`VariantKey::color_out_mask`] bits the program can read.
    ///
    /// The colour outputs it writes, and in bits 4..7 the linear flags of the
    /// outputs it can export: the written ones and `oC0`, which every pixel
    /// shader exports.
    color_out_keep: u8,
    /// Stages whose `D3DTTFF_PROJECTED` flag an instruction reads.
    projected_mask: u8,
    /// Variant flags whose only reader the program lacks.
    unread_flags: VariantFlags,
    /// The [`VariantKey::multisampled`] this shader keys: 1 where its AIR depends on it.
    multisampled_keep: u8,
    /// The same with flat colours, which are those of a corner.
    flat_multisampled_keep: u8,
}

impl ProgramReads {
    /// Collect what `program` reads, pixel or vertex.
    ///
    /// The sampler slots come from [`declared_ps_samplers`], the source the
    /// emitter builds the function signature from, so the bind side cannot
    /// drift from it. A `vs_3_0` reports its vertex fetch slots `s0` to `s3`
    /// there too. The pixel facts are empty for a vertex shader.
    #[must_use]
    pub fn of(program: &DxsoProgram) -> Self {
        let sampler_mask = declared_ps_samplers(program)
            .keys()
            .filter(|slot| usize::from(**slot) < SAMPLER_SLOTS)
            .fold(0, |mask, slot| mask | (1u16 << slot));
        let written = program.color_out_mask();
        let mut unread_flags = VariantFlags::empty();
        unread_flags.set(
            VariantFlags::NO_DEPTH_ATTACHMENT,
            program.shader_type != ShaderType::Pixel || !program.writes_depth(),
        );
        unread_flags.set(VariantFlags::FLAT_SHADE, !program.reads_color_input());
        Self {
            sampler_mask,
            explicit_lod_mask: explicit_lod_samplers(program) & sampler_mask,
            color_out_keep: written | ((written | 1) << 4),
            projected_mask: program.projected_stage_mask(),
            unread_flags,
            multisampled_keep: u8::from(air::reads_covered_inputs(program, false)),
            flat_multisampled_keep: u8::from(air::reads_covered_inputs(program, true)),
        }
    }

    /// What the fixed-function pixel shader of a cascade sampling `sampled_stage_mask` reads.
    ///
    /// It declares a sampler for each sampled stage alone, projects by its own
    /// key rather than the variant, writes `oC0` and no depth. Its colour
    /// inputs and their shade mode stay keyed. Its emitter reads no colour
    /// output mask: it always writes `oC0` alone, and its sRGB encode follows
    /// `SRGB_WRITE`, which the draw clears when render target 0 takes the
    /// write through its attachment view. `limits_colors` is
    /// [`air::limits_colors`] of its key.
    #[must_use]
    pub fn fixed_function(sampled_stage_mask: u16, limits_colors: bool) -> Self {
        Self {
            sampler_mask: sampled_stage_mask,
            explicit_lod_mask: 0,
            color_out_keep: 0,
            projected_mask: 0,
            unread_flags: VariantFlags::NO_DEPTH_ATTACHMENT,
            multisampled_keep: u8::from(limits_colors),
            flat_multisampled_keep: 0,
        }
    }

    /// Slots this program declares a sampler for but `bound_mask` leaves unbound.
    #[must_use]
    pub const fn unbound(self, bound_mask: u16) -> u16 {
        self.sampler_mask & !bound_mask
    }

    /// Every slot this program declares a sampler for.
    ///
    /// The draw path binds a texture and a sampler only inside this mask: a
    /// stage the game bound a texture to that the program declares no sampler
    /// for is a binding no draw reads.
    #[must_use]
    pub const fn sampler_mask(self) -> u16 {
        self.sampler_mask
    }

    /// Declared slots the program samples at an explicit level (`texldl`).
    ///
    /// Metal ignores sampler LOD clamps there, so the stage's clamp reaches
    /// these samples through the LOD table only.
    #[must_use]
    pub const fn explicit_lod_mask(self) -> u16 {
        self.explicit_lod_mask
    }

    /// `variant` with every field this pixel shader cannot read cleared.
    ///
    /// Each field keeps the bits some emitted line depends on:
    ///
    /// - The sampler masks keep the declared slots, the only ones with a
    ///   sample site. A Fetch4 slot gathers before any raw-depth read, so it
    ///   drops the raw-depth bits.
    /// - `tt_projected_mask` keeps the stages an instruction projects, less
    ///   the slots bound to a cube, which take no divide.
    /// - `color_out_mask` keeps the outputs the program writes and the linear
    ///   flags of the outputs it exports.
    /// - `NO_DEPTH_ATTACHMENT` stays only for a program that writes depth, and
    ///   `FLAT_SHADE` only for one that reads a colour input.
    /// - `fog_mode` keeps whether vertex fog is on: every pixel shader blends
    ///   the interpolated vertex factor whatever formula, or specular alpha,
    ///   the vertex stage took it from.
    /// - `multisampled` stays only for a shader whose AIR depends on it, which
    ///   flat colours do not make it do.
    /// - `alpha_func` keeps the tests that can discard: `D3DCMP_ALWAYS` and a
    ///   value outside `D3DCMPFUNC` pass every fragment and key as no test.
    ///
    /// Every other field reaches the emitted text whatever the program, or is
    /// held canonical where the variant is built. The result emits the same
    /// MSL as `variant`, apart from a `[[flat]]` qualifier on a colour input
    /// the program never reads and a test that passes every fragment.
    #[must_use]
    #[inline]
    pub const fn narrow_ps_variant(self, variant: VariantKey) -> VariantKey {
        let declared = self.sampler_mask;
        let fetch4 = variant.fetch4_mask & declared;
        let cube = variant.cube_sampler_mask & !variant.volume_sampler_mask;
        let multisampled_keep = if variant.flags.contains(VariantFlags::FLAT_SHADE) {
            self.flat_multisampled_keep
        } else {
            self.multisampled_keep
        };
        VariantKey {
            alpha_func: keyed_alpha_func(variant.alpha_func),
            fog_mode: if variant.fog_mode == 0 { 0 } else { 1 },
            depth_sampler_mask: variant.depth_sampler_mask & declared,
            depth_fetch_mask: variant.depth_fetch_mask & declared & !fetch4,
            fetch4_mask: fetch4,
            fetch4_alpha_mask: variant.fetch4_alpha_mask & fetch4,
            raw_depth_red_mask: variant.raw_depth_red_mask & declared & !fetch4,
            volume_sampler_mask: variant.volume_sampler_mask & declared,
            cube_sampler_mask: variant.cube_sampler_mask & declared,
            point_filter_mask: variant.point_filter_mask & declared,
            tt_projected_mask: variant.tt_projected_mask
                & self.projected_mask
                & !cube.to_le_bytes()[0],
            color_out_mask: variant.color_out_mask & self.color_out_keep,
            flags: variant.flags.difference(self.unread_flags),
            multisampled: variant.multisampled & multisampled_keep,
            ..variant
        }
    }

    /// `kinds` without the texture kinds of vertex slots this vertex shader does not declare.
    ///
    /// The vertex emitter types only the declared slots and the draw binds
    /// only those, so the kind bound at any other slot cannot change the
    /// library.
    #[must_use]
    #[inline]
    pub const fn narrow_vs_kinds(self, kinds: VsSamplerKinds) -> VsSamplerKinds {
        let slots = (1u16 << VsSamplerKinds::SLOT_COUNT) - 1;
        let declared = (self.sampler_mask & slots).to_le_bytes()[0];
        VsSamplerKinds {
            volume_mask: kinds.volume_mask & declared,
            cube_mask: kinds.cube_mask & declared,
            lod_table: kinds.lod_table,
        }
    }
}

/// The `D3DRS_ALPHAFUNC` value a pixel variant keys on, 0 for no alpha test.
///
/// `D3DCMP_NEVER` to `D3DCMP_GREATEREQUAL` each compile a test of their own.
/// `D3DCMP_ALWAYS` discards nothing, as a disabled test does, and both pixel
/// emitters pass every fragment for a value outside `D3DCMPFUNC`, so all of
/// those key as 0, the variant without a test.
const fn keyed_alpha_func(func: u8) -> u8 {
    const NEVER: u8 = D3DCMP_NEVER.to_le_bytes()[0];
    const GREATER_EQUAL: u8 = D3DCMP_GREATEREQUAL.to_le_bytes()[0];
    match func {
        NEVER..=GREATER_EQUAL => func,
        _ => 0,
    }
}

#[cfg(test)]
mod tests;
