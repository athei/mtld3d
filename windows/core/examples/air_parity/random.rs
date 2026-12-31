//! Random keys of the fixed-function pipeline, the same on every run.
//!
//! Every key is one the state code can build. The numbers of each option come
//! up about equally often, so a few thousand keys have every pair of options.

use mtld3d_core::dxso::{
    FfPsKey, FfStage, FfStageFlags, FfStageResult, FfVsFlags, FfVsKey, VariantFlags, VariantKey,
    decl_passthrough_code, op_reads_arg0, tci_entry,
};
use mtld3d_types::{
    D3DTA_ALPHAREPLICATE, D3DTA_COMPLEMENT, D3DTA_CONSTANT, D3DTOP_DISABLE, D3DTOP_LERP,
};

use super::{fixed::narrow, scene::Random};

/// Texture stages of the pipeline, and coordinate sets of a vertex.
const STAGES: usize = 8;
/// The count of a texture transform with the projected flag, as a key holds it.
const PROJECTED: u8 = 0x10;
/// Usages of a declaration.
const USAGES: u8 = 14;

/// `count` keys of each stage.
pub fn keys(count: usize) -> (Vec<FfVsKey>, Vec<(FfPsKey, VariantKey)>) {
    let mut random = Random::new(1);
    let vertex = (0..count).map(|_| vertex_key(&mut random)).collect();
    let pixel = (0..count).map(|_| pixel_key(&mut random)).collect();
    (vertex, pixel)
}

/// A number below `limit`.
fn below(random: &mut Random, limit: u8) -> u8 {
    u8::try_from(random.next() % u16::from(limit)).expect("below a byte")
}

/// True once in `of` times.
fn once_in(random: &mut Random, of: u8) -> bool {
    below(random, of) == 0
}

fn vertex_key(random: &mut Random) -> FfVsKey {
    let has_rhw = once_in(random, 8);
    let sets = below(random, 9);
    let is_fogged = !has_rhw && !once_in(random, 3);
    let fog_mode = if is_fogged {
        1 + below(random, 4)
    } else {
        4 * below(random, 2)
    };
    let mut key = FfVsKey {
        flags: FfVsFlags::empty(),
        input_tex_coord_count: sets,
        tex_coord_count: sets + below(random, 9 - sets),
        light_active_mask: 0,
        light_directional_mask: 0,
        light_spot_mask: 0,
        diffuse_source: 0,
        ambient_source: 0,
        specular_source: 0,
        emissive_source: 0,
        fog_mode,
        tci: std::array::from_fn(|_| {
            let mode = below(random, 6);
            tci_entry(mode, below(random, 8))
        }),
        passthrough: [0; _],
        tex_coord_dims: [0; 8],
        tt_flags: std::array::from_fn(|_| {
            let count = [0, 2, 3, 4][usize::from(below(random, 4))];
            count | (PROJECTED * below(random, 2))
        }),
        vertex_blend_count: 0,
        declared_weights_count: 0,
        clip_plane_count: 0,
        reserved: 0,
    };
    for dimension in &mut key.tex_coord_dims[..usize::from(sets)] {
        *dimension = 1 + below(random, 4);
    }
    for flag in [
        FfVsFlags::HAS_NORMAL,
        FfVsFlags::HAS_COLOR0,
        FfVsFlags::HAS_COLOR1,
        FfVsFlags::HAS_PSIZE,
    ] {
        key.flags.set(flag, below(random, 3) != 0);
    }
    if has_rhw {
        key.flags |= FfVsFlags::HAS_RHW;
        pass_through(random, &mut key);
    } else {
        light(random, &mut key);
        transform(random, &mut key);
    }
    key
}

/// Give a pre-transformed key elements for a pixel shader to read.
fn pass_through(random: &mut Random, key: &mut FfVsKey) {
    let count = usize::from(below(random, 5));
    let mut passed = Vec::new();
    while passed.len() < count {
        let usage = below(random, USAGES);
        let index = below(random, 3);
        passed.extend(decl_passthrough_code(usage, index).filter(|code| !passed.contains(code)));
    }
    key.passthrough[..count].copy_from_slice(&passed);
}

fn light(random: &mut Random, key: &mut FfVsKey) {
    for flag in [
        FfVsFlags::COLOR_VERTEX,
        FfVsFlags::SPECULAR_ENABLE,
        FfVsFlags::LOCAL_VIEWER,
        FfVsFlags::NORMALIZE_NORMALS,
        FfVsFlags::POINT_SCALE,
    ] {
        key.flags.set(flag, below(random, 2) != 0);
    }
    let is_ranged = (1..=3).contains(&key.fog_mode) && once_in(random, 2);
    key.flags.set(FfVsFlags::RANGE_FOG, is_ranged);
    if once_in(random, 4) {
        return;
    }
    key.flags |= FfVsFlags::LIGHTING_ENABLED;
    let lights = below(random, 9);
    key.light_active_mask = u8::MAX.checked_shr(u32::from(8 - lights)).unwrap_or(0);
    key.light_directional_mask = below(random, u8::MAX) & key.light_active_mask;
    let placed = key.light_active_mask & !key.light_directional_mask;
    key.light_spot_mask = below(random, u8::MAX) & placed;
    for source in [
        &mut key.diffuse_source,
        &mut key.ambient_source,
        &mut key.specular_source,
        &mut key.emissive_source,
    ] {
        *source = below(random, 3);
    }
}

fn transform(random: &mut Random, key: &mut FfVsKey) {
    key.clip_plane_count = below(random, 7);
    if once_in(random, 2) {
        return;
    }
    let is_indexed = once_in(random, 2);
    let first = if is_indexed { 1 } else { 2 };
    key.vertex_blend_count = first + below(random, 5 - first);
    key.declared_weights_count = below(random, key.vertex_blend_count);
    if key.vertex_blend_count > 1 {
        key.declared_weights_count = key.declared_weights_count.max(1);
    }
    key.flags.set(FfVsFlags::VERTEX_BLEND_INDEXED, is_indexed);
    let has_indices = is_indexed || once_in(random, 2);
    key.flags.set(FfVsFlags::DECLARED_INDICES, has_indices);
}

fn pixel_key(random: &mut Random) -> (FfPsKey, VariantKey) {
    let disabled = FfStage {
        color_op: narrow(D3DTOP_DISABLE),
        ..FfStage::default()
    };
    let mut stages = [disabled; STAGES];
    let count = below(random, 9);
    for stage in &mut stages[..usize::from(count)] {
        *stage = texture_stage(random);
    }
    let active = u8::MAX.checked_shr(u32::from(8 - count)).unwrap_or(0);
    let variant = variant(random);
    // The MSL emitter divides the coordinate of a cube, which D3D9 does not.
    let is_flat = !variant.cube_sampler_mask.to_le_bytes()[0];
    let key = FfPsKey {
        stages,
        specular_add: once_in(random, 2),
        tt_projected_mask: below(random, u8::MAX) & active & is_flat,
    };
    (key, variant)
}

fn texture_stage(random: &mut Random) -> FfStage {
    let mut argument = |_| {
        let mut argument = below(random, narrow(D3DTA_CONSTANT) + 1);
        for modifier in [D3DTA_COMPLEMENT, D3DTA_ALPHAREPLICATE] {
            if below(random, 4) == 0 {
                argument |= narrow(modifier);
            }
        }
        argument
    };
    let arguments: [u8; 6] = std::array::from_fn(&mut argument);
    let [
        color_arg0,
        color_arg1,
        color_arg2,
        alpha_arg0,
        alpha_arg1,
        alpha_arg2,
    ] = arguments;
    let operations = narrow(D3DTOP_LERP);
    let mut stage = FfStage {
        color_op: 2 + below(random, operations - 1),
        color_arg1,
        color_arg2,
        alpha_op: 1 + below(random, operations),
        alpha_arg1,
        alpha_arg2,
        flags: FfStageFlags::empty(),
    };
    if op_reads_arg0(stage.color_op.into()) {
        stage.set_color_arg0(color_arg0);
    }
    if op_reads_arg0(stage.alpha_op.into()) {
        stage.set_alpha_arg0(alpha_arg0);
    }
    stage
        .flags
        .set(FfStageFlags::HAS_TEXTURE, below(random, 4) != 0);
    if once_in(random, 4) {
        stage.set_result(FfStageResult::Temp);
    }
    stage
}

fn variant(random: &mut Random) -> VariantKey {
    let mut key = VariantKey {
        alpha_func: below(random, 2) * below(random, 8),
        ..VariantKey::default()
    };
    match below(random, 4) {
        0 => key.flags.insert(VariantFlags::VERTEX_FOG),
        1 => {
            key.fog_table_mode = 1 + below(random, 3);
            let reads_w = once_in(random, 2);
            key.flags.set(VariantFlags::FOG_SOURCE_W, reads_w);
        }
        _ => {}
    }
    for slot in (0..STAGES).map(|slot| 1 << slot) {
        match below(random, 8) {
            0 => key.volume_sampler_mask |= slot,
            1 => key.cube_sampler_mask |= slot,
            2 => key.depth_sampler_mask |= slot,
            3 => {
                key.depth_sampler_mask |= slot;
                key.depth_fetch_mask |= slot;
                key.raw_depth_red_mask |= slot * u16::from(below(random, 2));
            }
            _ => {}
        }
        // Only a 2D texture is gathered.
        let solid = key.volume_sampler_mask | key.cube_sampler_mask;
        if once_in(random, 4) && solid & slot == 0 {
            key.fetch4_mask |= slot;
            key.fetch4_alpha_mask |= slot * u16::from(below(random, 2));
        }
        if once_in(random, 4) {
            key.point_filter_mask |= slot;
        }
    }
    for flag in [
        VariantFlags::FLAT_SHADE,
        VariantFlags::SRGB_WRITE,
        VariantFlags::POINT_SPRITE,
        VariantFlags::LOD_BIAS,
        VariantFlags::SAMPLE_MASK,
    ] {
        key.flags.set(flag, once_in(random, 4));
    }
    if key.flags.contains(VariantFlags::SAMPLE_MASK) {
        // A target of one sample shows a pixel only with the first one.
        key.sample_mask = 1 | below(random, u8::MAX);
    }
    key
}
