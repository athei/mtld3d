//! Tag tables of the shader key types, for the records of the shader cache.
//!
//! [`crate::tagged`] has the encoding and the rules for a tag. Every writer
//! destructures its whole struct and every reader builds it from a full
//! literal, so a field added to a key does not compile until it has a tag
//! here. Its default has to mean what the shader did before the field
//! existed; the stored flag bits follow the same rules as the tags.

use crate::{
    dxso::{
        DISABLED_STAGE, FfPsKey, FfStage, FfStageFlags, FfVsFlags, FfVsKey, MAX_BLENDED_MATRICES,
        MAX_LINKED_INPUTS, SUPPLIED_FOG, VariantFlags, VariantKey, VsSamplerKinds,
        decl_passthrough_code,
    },
    tagged::{FieldReader, FieldWriter},
    vs_draw::MAX_CLIP_PLANES,
};

/// Tags of [`VsSamplerKinds`].
mod sampler_kinds {
    pub const VOLUME_MASK: u8 = 1;
    pub const CUBE_MASK: u8 = 2;
    pub const LOD_TABLE: u8 = 3;
}

/// Tags of [`VariantKey`]; `VERTEX_FOG` and `MULTISAMPLED` are those of a flag each.
mod variant {
    pub const ALPHA_FUNC: u8 = 1;
    pub const VERTEX_FOG: u8 = 2;
    pub const FOG_TABLE_MODE: u8 = 3;
    pub const LINKED_INPUT_MASK: u8 = 4;
    pub const DEPTH_SAMPLER_MASK: u8 = 5;
    pub const DEPTH_FETCH_MASK: u8 = 6;
    pub const FETCH4_MASK: u8 = 7;
    pub const FETCH4_ALPHA_MASK: u8 = 8;
    pub const RAW_DEPTH_RED_MASK: u8 = 9;
    pub const VOLUME_SAMPLER_MASK: u8 = 10;
    pub const CUBE_SAMPLER_MASK: u8 = 11;
    pub const POINT_FILTER_MASK: u8 = 12;
    pub const TT_PROJECTED_MASK: u8 = 13;
    pub const COLOR_OUT_MASK: u8 = 14;
    pub const SAMPLE_MASK: u8 = 15;
    pub const FLAGS: u8 = 16;
    pub const MULTISAMPLED: u8 = 17;
}

/// Tags of [`FfVsKey`]; its `reserved` byte is padding and has none.
mod fixed_vertex {
    pub const FLAGS: u8 = 1;
    pub const INPUT_TEX_COORD_COUNT: u8 = 2;
    pub const TEX_COORD_COUNT: u8 = 3;
    pub const LIGHT_ACTIVE_MASK: u8 = 4;
    pub const LIGHT_DIRECTIONAL_MASK: u8 = 5;
    pub const LIGHT_SPOT_MASK: u8 = 6;
    pub const DIFFUSE_SOURCE: u8 = 7;
    pub const AMBIENT_SOURCE: u8 = 8;
    pub const SPECULAR_SOURCE: u8 = 9;
    pub const EMISSIVE_SOURCE: u8 = 10;
    pub const FOG_MODE: u8 = 11;
    pub const TCI: u8 = 12;
    pub const PASSTHROUGH: u8 = 13;
    pub const TEX_COORD_DIMS: u8 = 14;
    pub const TT_FLAGS: u8 = 15;
    pub const VERTEX_BLEND_COUNT: u8 = 16;
    pub const DECLARED_WEIGHTS_COUNT: u8 = 17;
    pub const CLIP_PLANE_COUNT: u8 = 18;
}

/// Tags of [`FfPsKey`].
mod fixed_pixel {
    pub const STAGES: u8 = 1;
    pub const SPECULAR_ADD: u8 = 2;
    pub const TT_PROJECTED_MASK: u8 = 3;
}

/// Tags of [`FfStage`].
mod stage {
    pub const COLOR_OP: u8 = 1;
    pub const COLOR_ARG1: u8 = 2;
    pub const COLOR_ARG2: u8 = 3;
    pub const ALPHA_OP: u8 = 4;
    pub const ALPHA_ARG1: u8 = 5;
    pub const ALPHA_ARG2: u8 = 6;
    pub const FLAGS: u8 = 7;
}

/// Texture stages, and texture coordinate sets, of the fixed-function pipeline.
const STAGES: u8 = 8;
/// Components of a texture coordinate at most.
const COMPONENTS: u8 = 4;
/// Vertex texture slots as a mask.
const VERTEX_SAMPLER_SLOTS: u8 = (1 << VsSamplerKinds::SLOT_COUNT) - 1;

pub fn write_sampler_kinds(fields: &mut FieldWriter<'_>, kinds: VsSamplerKinds) {
    let VsSamplerKinds {
        volume_mask,
        cube_mask,
        lod_table,
    } = kinds;
    fields.scalar(sampler_kinds::VOLUME_MASK, volume_mask, 0);
    fields.scalar(sampler_kinds::CUBE_MASK, cube_mask, 0);
    fields.scalar(sampler_kinds::LOD_TABLE, lod_table, false);
}

/// Read what [`write_sampler_kinds`] wrote; `None` for a slot that does not exist or has two kinds.
pub fn read_sampler_kinds(fields: &mut FieldReader<'_>) -> Option<VsSamplerKinds> {
    let kinds = VsSamplerKinds {
        volume_mask: fields.scalar(sampler_kinds::VOLUME_MASK, 0)?,
        cube_mask: fields.scalar(sampler_kinds::CUBE_MASK, 0)?,
        lod_table: fields.scalar(sampler_kinds::LOD_TABLE, false)?,
    };
    let valid = (kinds.volume_mask | kinds.cube_mask) & !VERTEX_SAMPLER_SLOTS == 0
        && kinds.volume_mask & kinds.cube_mask == 0;
    valid.then_some(kinds)
}

pub fn write_variant(fields: &mut FieldWriter<'_>, key: VariantKey) {
    let VariantKey {
        alpha_func,
        fog_table_mode,
        linked_input_mask,
        depth_sampler_mask,
        depth_fetch_mask,
        fetch4_mask,
        fetch4_alpha_mask,
        raw_depth_red_mask,
        volume_sampler_mask,
        cube_sampler_mask,
        point_filter_mask,
        tt_projected_mask,
        color_out_mask,
        sample_mask,
        flags,
    } = key;
    let [stored_flags, _] = flags.bits().to_le_bytes();
    fields.scalar(variant::ALPHA_FUNC, alpha_func, 0);
    fields.scalar(
        variant::VERTEX_FOG,
        flags.contains(VariantFlags::VERTEX_FOG),
        false,
    );
    fields.scalar(variant::FOG_TABLE_MODE, fog_table_mode, 0);
    fields.scalar(variant::LINKED_INPUT_MASK, linked_input_mask, 0);
    fields.scalar(variant::DEPTH_SAMPLER_MASK, depth_sampler_mask, 0);
    fields.scalar(variant::DEPTH_FETCH_MASK, depth_fetch_mask, 0);
    fields.scalar(variant::FETCH4_MASK, fetch4_mask, 0);
    fields.scalar(variant::FETCH4_ALPHA_MASK, fetch4_alpha_mask, 0);
    fields.scalar(variant::RAW_DEPTH_RED_MASK, raw_depth_red_mask, 0);
    fields.scalar(variant::VOLUME_SAMPLER_MASK, volume_sampler_mask, 0);
    fields.scalar(variant::CUBE_SAMPLER_MASK, cube_sampler_mask, 0);
    fields.scalar(variant::POINT_FILTER_MASK, point_filter_mask, 0);
    fields.scalar(variant::TT_PROJECTED_MASK, tt_projected_mask, 0);
    fields.scalar(variant::COLOR_OUT_MASK, color_out_mask, 0);
    fields.scalar(variant::SAMPLE_MASK, sample_mask, 0);
    fields.scalar(variant::FLAGS, stored_flags, 0);
    fields.scalar(
        variant::MULTISAMPLED,
        flags.contains(VariantFlags::MULTISAMPLED),
        false,
    );
}

/// Read what [`write_variant`] wrote; `None` for an unknown flag or a value no draw produces.
pub fn read_variant(fields: &mut FieldReader<'_>) -> Option<VariantKey> {
    let alpha_func = fields.scalar(variant::ALPHA_FUNC, 0)?;
    let has_vertex_fog = fields.scalar(variant::VERTEX_FOG, false)?;
    let mut key = VariantKey {
        alpha_func,
        fog_table_mode: fields.scalar(variant::FOG_TABLE_MODE, 0)?,
        linked_input_mask: fields.scalar(variant::LINKED_INPUT_MASK, 0)?,
        depth_sampler_mask: fields.scalar(variant::DEPTH_SAMPLER_MASK, 0)?,
        depth_fetch_mask: fields.scalar(variant::DEPTH_FETCH_MASK, 0)?,
        fetch4_mask: fields.scalar(variant::FETCH4_MASK, 0)?,
        fetch4_alpha_mask: fields.scalar(variant::FETCH4_ALPHA_MASK, 0)?,
        raw_depth_red_mask: fields.scalar(variant::RAW_DEPTH_RED_MASK, 0)?,
        volume_sampler_mask: fields.scalar(variant::VOLUME_SAMPLER_MASK, 0)?,
        cube_sampler_mask: fields.scalar(variant::CUBE_SAMPLER_MASK, 0)?,
        point_filter_mask: fields.scalar(variant::POINT_FILTER_MASK, 0)?,
        tt_projected_mask: fields.scalar(variant::TT_PROJECTED_MASK, 0)?,
        color_out_mask: fields.scalar(variant::COLOR_OUT_MASK, 0)?,
        sample_mask: fields.scalar(variant::SAMPLE_MASK, 0)?,
        flags: VariantFlags::from_bits(fields.scalar(variant::FLAGS, 0_u8)?.into())?,
    };
    key.flags.set(VariantFlags::VERTEX_FOG, has_vertex_fog);
    key.flags.set(
        VariantFlags::MULTISAMPLED,
        fields.scalar(variant::MULTISAMPLED, false)?,
    );
    Some(key)
}

pub fn write_fixed_vertex(fields: &mut FieldWriter<'_>, key: &FfVsKey) {
    let FfVsKey {
        flags,
        input_tex_coord_count,
        tex_coord_count,
        light_active_mask,
        light_directional_mask,
        light_spot_mask,
        diffuse_source,
        ambient_source,
        specular_source,
        emissive_source,
        fog_mode,
        tci,
        passthrough,
        tex_coord_dims,
        tt_flags,
        vertex_blend_count,
        declared_weights_count,
        clip_plane_count,
        reserved: _,
    } = key;
    fields.scalar(fixed_vertex::FLAGS, flags.bits(), 0);
    for (tag, value) in [
        (fixed_vertex::INPUT_TEX_COORD_COUNT, input_tex_coord_count),
        (fixed_vertex::TEX_COORD_COUNT, tex_coord_count),
        (fixed_vertex::LIGHT_ACTIVE_MASK, light_active_mask),
        (fixed_vertex::LIGHT_DIRECTIONAL_MASK, light_directional_mask),
        (fixed_vertex::LIGHT_SPOT_MASK, light_spot_mask),
        (fixed_vertex::DIFFUSE_SOURCE, diffuse_source),
        (fixed_vertex::AMBIENT_SOURCE, ambient_source),
        (fixed_vertex::SPECULAR_SOURCE, specular_source),
        (fixed_vertex::EMISSIVE_SOURCE, emissive_source),
        (fixed_vertex::FOG_MODE, fog_mode),
    ] {
        fields.scalar(tag, *value, 0);
    }
    write_bytes(fields, fixed_vertex::TCI, tci);
    write_bytes(fields, fixed_vertex::PASSTHROUGH, passthrough);
    write_bytes(fields, fixed_vertex::TEX_COORD_DIMS, tex_coord_dims);
    write_bytes(fields, fixed_vertex::TT_FLAGS, tt_flags);
    fields.scalar(fixed_vertex::VERTEX_BLEND_COUNT, *vertex_blend_count, 0);
    fields.scalar(
        fixed_vertex::DECLARED_WEIGHTS_COUNT,
        *declared_weights_count,
        0,
    );
    fields.scalar(fixed_vertex::CLIP_PLANE_COUNT, *clip_plane_count, 0);
}

/// Read what [`write_fixed_vertex`] wrote; `None` for an unknown flag or a value past its range.
///
/// The emitters rely on these ranges. The AIR emitter refuses some of the keys
/// outside them, the MSL emitter refuses none.
pub fn read_fixed_vertex(fields: &mut FieldReader<'_>) -> Option<FfVsKey> {
    let key = FfVsKey {
        flags: FfVsFlags::from_bits(fields.scalar(fixed_vertex::FLAGS, 0)?)?,
        input_tex_coord_count: fields.scalar(fixed_vertex::INPUT_TEX_COORD_COUNT, 0)?,
        tex_coord_count: fields.scalar(fixed_vertex::TEX_COORD_COUNT, 0)?,
        light_active_mask: fields.scalar(fixed_vertex::LIGHT_ACTIVE_MASK, 0)?,
        light_directional_mask: fields.scalar(fixed_vertex::LIGHT_DIRECTIONAL_MASK, 0)?,
        light_spot_mask: fields.scalar(fixed_vertex::LIGHT_SPOT_MASK, 0)?,
        diffuse_source: fields.scalar(fixed_vertex::DIFFUSE_SOURCE, 0)?,
        ambient_source: fields.scalar(fixed_vertex::AMBIENT_SOURCE, 0)?,
        specular_source: fields.scalar(fixed_vertex::SPECULAR_SOURCE, 0)?,
        emissive_source: fields.scalar(fixed_vertex::EMISSIVE_SOURCE, 0)?,
        fog_mode: fields.scalar(fixed_vertex::FOG_MODE, 0)?,
        tci: read_bytes(fields, fixed_vertex::TCI)?,
        passthrough: read_bytes::<MAX_LINKED_INPUTS>(fields, fixed_vertex::PASSTHROUGH)?,
        tex_coord_dims: read_bytes(fields, fixed_vertex::TEX_COORD_DIMS)?,
        tt_flags: read_bytes(fields, fixed_vertex::TT_FLAGS)?,
        vertex_blend_count: fields.scalar(fixed_vertex::VERTEX_BLEND_COUNT, 0)?,
        declared_weights_count: fields.scalar(fixed_vertex::DECLARED_WEIGHTS_COUNT, 0)?,
        clip_plane_count: fields.scalar(fixed_vertex::CLIP_PLANE_COUNT, 0)?,
        reserved: 0,
    };
    let valid = key.input_tex_coord_count <= STAGES
        && key.tex_coord_count <= STAGES
        && (0..key.tci.len()).all(|stage| key.tci_set(stage) < STAGES)
        && key.fog_mode <= SUPPLIED_FOG
        && key.vertex_blend_count <= MAX_BLENDED_MATRICES
        && key.declared_weights_count <= MAX_BLENDED_MATRICES
        && usize::from(key.clip_plane_count) <= MAX_CLIP_PLANES
        && key.tex_coord_dims.iter().all(|&dim| dim <= COMPONENTS)
        && is_passthrough_list(key.passthrough);
    valid.then_some(key)
}

/// Whether `list` is one a declaration gives: codes that pass through, each once, then zeros.
///
/// A repeated code would declare its varying twice.
fn is_passthrough_list(list: [u8; MAX_LINKED_INPUTS]) -> bool {
    let end = list.iter().position(|&code| code == 0);
    let (codes, rest) = list.split_at(end.unwrap_or(list.len()));
    rest.iter().all(|&code| code == 0)
        && codes.iter().enumerate().all(|(index, &code)| {
            decl_passthrough_code(code >> 4, code & 0xF) == Some(code)
                && !codes[..index].contains(&code)
        })
}

pub fn write_fixed_pixel(fields: &mut FieldWriter<'_>, key: &FfPsKey) {
    let FfPsKey {
        stages,
        specular_add,
        tt_projected_mask,
    } = key;
    fields.array(fixed_pixel::STAGES, stages, |fields, tag, stage| {
        fields.nested(tag, |fields| write_stage(fields, *stage));
    });
    fields.scalar(fixed_pixel::SPECULAR_ADD, *specular_add, false);
    fields.scalar(fixed_pixel::TT_PROJECTED_MASK, *tt_projected_mask, 0);
}

/// Read what [`write_fixed_pixel`] wrote; `None` for stage flags no draw produces.
pub fn read_fixed_pixel(fields: &mut FieldReader<'_>) -> Option<FfPsKey> {
    Some(FfPsKey {
        stages: fields.array(fixed_pixel::STAGES, DISABLED_STAGE, |fields, tag| {
            fields.nested(tag, read_stage)
        })?,
        specular_add: fields.scalar(fixed_pixel::SPECULAR_ADD, false)?,
        tt_projected_mask: fields.scalar(fixed_pixel::TT_PROJECTED_MASK, 0)?,
    })
}

fn write_stage(fields: &mut FieldWriter<'_>, stage: FfStage) {
    let FfStage {
        color_op,
        color_arg1,
        color_arg2,
        alpha_op,
        alpha_arg1,
        alpha_arg2,
        flags,
    } = stage;
    fields.scalar(stage::COLOR_OP, color_op, DISABLED_STAGE.color_op);
    fields.scalar(stage::COLOR_ARG1, color_arg1, 0);
    fields.scalar(stage::COLOR_ARG2, color_arg2, 0);
    fields.scalar(stage::ALPHA_OP, alpha_op, 0);
    fields.scalar(stage::ALPHA_ARG1, alpha_arg1, 0);
    fields.scalar(stage::ALPHA_ARG2, alpha_arg2, 0);
    fields.scalar(stage::FLAGS, flags.bits(), 0);
}

fn read_stage(fields: &mut FieldReader<'_>) -> Option<FfStage> {
    let stage = FfStage {
        color_op: fields.scalar(stage::COLOR_OP, DISABLED_STAGE.color_op)?,
        color_arg1: fields.scalar(stage::COLOR_ARG1, 0)?,
        color_arg2: fields.scalar(stage::COLOR_ARG2, 0)?,
        alpha_op: fields.scalar(stage::ALPHA_OP, 0)?,
        alpha_arg1: fields.scalar(stage::ALPHA_ARG1, 0)?,
        alpha_arg2: fields.scalar(stage::ALPHA_ARG2, 0)?,
        flags: FfStageFlags::from_bits(fields.scalar(stage::FLAGS, 0)?)?,
    };
    FfStageFlags::is_canonical(stage.flags.bits()).then_some(stage)
}

fn write_bytes(fields: &mut FieldWriter<'_>, tag: u8, bytes: &[u8]) {
    fields.array(tag, bytes, |fields, tag, byte| fields.scalar(tag, *byte, 0));
}

fn read_bytes<const N: usize>(fields: &mut FieldReader<'_>, tag: u8) -> Option<[u8; N]> {
    fields.array(tag, 0, |fields, tag| fields.scalar(tag, 0))
}

#[cfg(test)]
mod tests;
