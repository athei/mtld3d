use mtld3d_types::{
    D3DDECLTYPE_D3DCOLOR, D3DDECLTYPE_FLOAT2, D3DDECLTYPE_FLOAT3, D3DFMT_A8R8G8B8, D3DFMT_DXT1,
    D3DFMT_R5G6B5, D3DFMT_V8U8, D3DPOOL_MANAGED, D3DPOOL_SYSTEMMEM, D3DRS_LIGHTING,
    D3DRTYPE_SURFACE, D3DRTYPE_VOLUME, D3DSBT_PIXELSTATE, D3DSBT_VERTEXSTATE,
    D3DSWAPEFFECT_DISCARD, D3DTEXF_POINT, D3DTSS_COLOROP, D3DUSAGE_DYNAMIC,
};

use super::*;

/// `D3DVSD_STREAM(n)`.
const fn stream(n: u32) -> u32 {
    (D3DVSD_TOKEN_STREAM << D3DVSD_TOKENTYPESHIFT) | n
}

/// `D3DVSD_REG(register, type)`.
const fn reg(register: u32, ty: u32) -> u32 {
    (D3DVSD_TOKEN_STREAMDATA << D3DVSD_TOKENTYPESHIFT) | (ty << 16) | register
}

/// `D3DVSD_SKIP(dwords)`.
const fn skip(dwords: u32) -> u32 {
    (D3DVSD_TOKEN_STREAMDATA << D3DVSD_TOKENTYPESHIFT) | D3DVSD_DATALOADTYPE_SKIP | (dwords << 16)
}

/// `D3DVSD_CONST(register, count)`.
const fn constant(register: u32, count: u32) -> u32 {
    (D3DVSD_TOKEN_CONSTMEM << D3DVSD_TOKENTYPESHIFT) | (count << 25) | register
}

const VSDT_FLOAT2: u32 = 1;
const VSDT_FLOAT3: u32 = 2;
const VSDT_D3DCOLOR: u32 = 4;

#[test]
fn render_states_d3d9_dropped_are_kept_or_mapped() {
    assert_eq!(render_state(D3DRS_LIGHTING), RenderState8::Shared);
    assert_eq!(render_state(D3DRS8_LINEPATTERN), RenderState8::Kept);
    assert_eq!(render_state(D3DRS8_ZVISIBLE), RenderState8::Kept);
    assert_eq!(render_state(D3DRS8_EDGEANTIALIAS), RenderState8::Kept);
    assert_eq!(render_state(D3DRS8_PATCHSEGMENTS), RenderState8::Kept);
    assert_eq!(render_state(D3DRS8_ZBIAS), RenderState8::ZBias);
    assert_eq!(
        render_state(D3DRS8_SOFTWAREVERTEXPROCESSING),
        RenderState8::SoftwareVertexProcessing
    );
}

#[test]
fn zbias_draws_nearer_one_16_bit_depth_unit_a_step() {
    assert_eq!(
        f32::from_bits(zbias_depth_bias(0)).to_bits(),
        0.0_f32.to_bits()
    );
    assert_eq!(zbias_depth_bias(1), (-1.0_f32 / 65536.0).to_bits());
    assert_eq!(zbias_depth_bias(16), (-16.0_f32 / 65536.0).to_bits());
}

#[test]
fn addressing_and_filtering_stage_states_are_sampler_states() {
    assert_eq!(sampler_state(D3DTSS8_ADDRESSU), Some(D3DSAMP_ADDRESSU));
    assert_eq!(sampler_state(D3DTSS8_ADDRESSV), Some(D3DSAMP_ADDRESSV));
    assert_eq!(sampler_state(D3DTSS8_ADDRESSW), Some(D3DSAMP_ADDRESSW));
    assert_eq!(
        sampler_state(D3DTSS8_BORDERCOLOR),
        Some(D3DSAMP_BORDERCOLOR)
    );
    assert_eq!(sampler_state(D3DTSS8_MAGFILTER), Some(D3DSAMP_MAGFILTER));
    assert_eq!(sampler_state(D3DTSS8_MINFILTER), Some(D3DSAMP_MINFILTER));
    assert_eq!(sampler_state(D3DTSS8_MIPFILTER), Some(D3DSAMP_MIPFILTER));
    assert_eq!(
        sampler_state(D3DTSS8_MIPMAPLODBIAS),
        Some(D3DSAMP_MIPMAPLODBIAS)
    );
    assert_eq!(
        sampler_state(D3DTSS8_MAXMIPLEVEL),
        Some(D3DSAMP_MAXMIPLEVEL)
    );
    assert_eq!(
        sampler_state(D3DTSS8_MAXANISOTROPY),
        Some(D3DSAMP_MAXANISOTROPY)
    );
    assert_eq!(sampler_state(D3DTSS_COLOROP), None);
}

#[test]
fn cubic_filters_filter_linearly() {
    assert_eq!(
        sampler_value(D3DSAMP_MAGFILTER, D3DTEXF8_FLATCUBIC),
        D3DTEXF_LINEAR
    );
    assert_eq!(
        sampler_value(D3DSAMP_MINFILTER, D3DTEXF8_GAUSSIANCUBIC),
        D3DTEXF_LINEAR
    );
    assert_eq!(
        sampler_value(D3DSAMP_MIPFILTER, D3DTEXF_POINT),
        D3DTEXF_POINT
    );
    // An address mode of the same number is not a filter.
    assert_eq!(
        sampler_value(D3DSAMP_ADDRESSU, D3DTEXF8_FLATCUBIC),
        D3DTEXF8_FLATCUBIC
    );
}

fn pp8(windowed: u32, swap_effect: u32, interval: u32) -> D3DPRESENT_PARAMETERS8 {
    D3DPRESENT_PARAMETERS8 {
        back_buffer_width: 640,
        back_buffer_height: 480,
        back_buffer_format: D3DFMT_R5G6B5,
        back_buffer_count: 1,
        multi_sample_type: 0,
        swap_effect,
        device_window: 0x1234,
        windowed,
        enable_auto_depth_stencil: 1,
        auto_depth_stencil_format: 80,
        flags: 0,
        full_screen_refresh_rate_in_hz: 60,
        full_screen_presentation_interval: interval,
    }
}

#[test]
fn a_windowed_device_presents_at_once_unless_copy_vsync() {
    let pp = present_parameters_9(&pp8(1, D3DSWAPEFFECT_DISCARD, D3DPRESENT_INTERVAL_ONE));
    assert_eq!(pp.presentation_interval, D3DPRESENT_INTERVAL_IMMEDIATE);
    assert_eq!(pp.swap_effect, D3DSWAPEFFECT_DISCARD);
    assert_eq!(pp.device_window, 0x1234);
    assert_eq!(pp.multi_sample_quality, 0);

    let pp = present_parameters_9(&pp8(1, D3DSWAPEFFECT_COPY_VSYNC, 0));
    assert_eq!(pp.swap_effect, D3DSWAPEFFECT_COPY);
    assert_eq!(pp.presentation_interval, D3DPRESENT_INTERVAL_ONE);
}

#[test]
fn a_full_screen_device_presents_at_its_interval() {
    let pp = present_parameters_9(&pp8(
        0,
        D3DSWAPEFFECT_DISCARD,
        D3DPRESENT_INTERVAL_IMMEDIATE,
    ));
    assert_eq!(pp.presentation_interval, D3DPRESENT_INTERVAL_IMMEDIATE);
    assert_eq!(pp.full_screen_refresh_rate_in_hz, 60);
}

#[test]
fn only_the_back_buffer_count_is_written_back() {
    let mut pp = pp8(1, D3DSWAPEFFECT_DISCARD, 0);
    let mut pp9 = present_parameters_9(&pp);
    pp9.back_buffer_width = 800;
    pp9.back_buffer_height = 600;
    pp9.back_buffer_format = D3DFMT_A8R8G8B8;
    pp9.back_buffer_count = 2;
    report_present_parameters(&mut pp, &pp9);
    assert_eq!(
        (
            pp.back_buffer_width,
            pp.back_buffer_height,
            pp.back_buffer_format,
            pp.back_buffer_count
        ),
        (640, 480, D3DFMT_R5G6B5, 2)
    );
}

#[test]
fn a_description_carries_its_size_in_bytes() {
    let d = D3DSURFACE_DESC {
        format: D3DFMT_A8R8G8B8,
        resource_type: D3DRTYPE_SURFACE,
        usage: 0,
        pool: D3DPOOL_MANAGED,
        multi_sample_type: 0,
        multi_sample_quality: 0,
        width: 64,
        height: 32,
    };
    let d8 = surface_desc8(&d);
    assert_eq!(d8.size, 64 * 32 * 4);
    assert_eq!((d8.width, d8.height, d8.pool), (64, 32, D3DPOOL_MANAGED));

    let dxt = D3DSURFACE_DESC {
        format: D3DFMT_DXT1,
        ..d
    };
    assert_eq!(surface_desc8(&dxt).size, (64 / 4) * (32 / 4) * 8);

    let v = D3DVOLUME_DESC {
        format: D3DFMT_A8R8G8B8,
        resource_type: D3DRTYPE_VOLUME,
        usage: 0,
        pool: D3DPOOL_MANAGED,
        width: 8,
        height: 8,
        depth: 4,
    };
    assert_eq!(volume_desc8(&v).size, 8 * 8 * 4 * 4);
}

#[test]
fn caps_report_no_shader_d3d8_cannot_create() {
    // SAFETY: `D3DCAPS9` is plain data, for which all-zero bytes are valid.
    let mut c: D3DCAPS9 = unsafe { core::mem::zeroed() };
    c.vertex_shader_version = d3dvs_version(3, 0);
    c.pixel_shader_version = d3dps_version(3, 0);
    c.max_texture_width = 4096;
    c.pixel_shader_1x_max_value = 8.0;
    let c8 = caps8(&c);
    assert_eq!(c8.vertex_shader_version, d3dvs_version(1, 1));
    assert_eq!(c8.pixel_shader_version, d3dps_version(1, 4));
    assert_eq!(c8.max_texture_width, 4096);
    assert_eq!(c8.max_pixel_shader_value.to_bits(), 8.0_f32.to_bits());
}

#[test]
fn a_declaration_becomes_elements_by_register() {
    let tokens = [
        stream(0),
        reg(0, VSDT_FLOAT3),
        reg(5, VSDT_D3DCOLOR),
        skip(1),
        reg(7, VSDT_FLOAT2),
        stream(1),
        reg(3, VSDT_FLOAT3),
        D3DVSD_END,
    ];
    let d = declaration9(&tokens).expect("translates");
    assert_eq!(d.registers, [0, 5, 7, 3]);
    let shape: Vec<_> = d
        .elements
        .iter()
        .map(|e| (e.stream, e.offset, e.type_, e.usage, e.usage_index))
        .collect();
    assert_eq!(
        shape,
        [
            (0, 0, D3DDECLTYPE_FLOAT3, D3DDECLUSAGE_POSITION, 0),
            (0, 12, D3DDECLTYPE_D3DCOLOR, D3DDECLUSAGE_COLOR, 0),
            (0, 20, D3DDECLTYPE_FLOAT2, D3DDECLUSAGE_TEXCOORD, 0),
            (1, 0, D3DDECLTYPE_FLOAT3, D3DDECLUSAGE_NORMAL, 0),
            (0xFF, 0, D3DDECL_END.type_, 0, 0),
        ]
    );
}

#[test]
fn a_declaration_carries_its_constants() {
    let one = 1.0_f32.to_bits();
    let tokens = [
        constant(4, 2),
        one,
        0,
        0,
        one,
        0,
        one,
        0,
        one,
        stream(0),
        reg(0, 2),
        D3DVSD_END,
    ];
    let d = declaration9(&tokens).expect("translates");
    assert_eq!(
        d.constants,
        [DeclConstants {
            register: 4,
            values: vec![one, 0, 0, one, 0, one, 0, one]
        }]
    );
    assert_eq!(d.registers, [0]);
    assert_eq!(
        token_count(|i| tokens[i], declaration_token_step),
        Some(tokens.len())
    );
}

#[test]
fn a_tessellator_declaration_or_a_missing_end_is_refused() {
    let tess = (D3DVSD_TOKEN_STREAM << D3DVSD_TOKENTYPESHIFT) | D3DVSD_STREAMTESSMASK;
    assert_eq!(
        declaration9(&[tess, D3DVSD_END]),
        Err(DeclarationError::Unsupported(tess))
    );
    assert_eq!(
        declaration9(&[stream(0), reg(0, 2)]),
        Err(DeclarationError::Unterminated)
    );
    assert_eq!(
        declaration9(&[reg(20, 2), D3DVSD_END]),
        Err(DeclarationError::Unsupported(reg(20, 2)))
    );
}

#[test]
fn a_vertex_program_gains_a_dcl_for_each_input() {
    // vs.1.0; mov oPos, v0; a two-token comment; end.
    let program = [
        0xFFFE_0100,
        0x0000_0001,
        0xC00F_0000,
        0x90E4_0000,
        0x0002_FFFE,
        7,
        8,
        0xFFFF,
    ];
    assert_eq!(
        token_count(|i| program[i], shader_token_step),
        Some(program.len())
    );
    let out = vertex_program9(&program, &[0, 5]);
    assert_eq!(
        out,
        [
            0xFFFE_0101,
            31,
            0x8000_0000,
            0x900F_0000,
            31,
            0x8000_000A,
            0x900F_0005,
            0x0000_0001,
            0xC00F_0000,
            0x90E4_0000,
            0x0002_FFFE,
            7,
            8,
            0xFFFF,
        ]
    );
}

#[test]
fn a_stream_with_no_end_has_no_count() {
    assert_eq!(token_count(|_| 0, shader_token_step), None);
}

#[test]
fn only_d3d8_shader_versions_validate() {
    assert!(validates(&[0xFFFE_0101, 0xFFFF], 0xFFFE_0000));
    assert!(validates(&[0xFFFF_0104, 0xFFFF], 0xFFFF_0000));
    assert!(!validates(&[0xFFFE_0200, 0xFFFF], 0xFFFE_0000));
    assert!(!validates(&[0xFFFF_0101, 0xFFFF], 0xFFFE_0000));
    assert!(!validates(&[0xFFFE_0101, 0], 0xFFFE_0000));
    assert!(!validates(&[], 0xFFFE_0000));
}

#[test]
fn handles_start_above_their_base_and_reuse_freed_slots() {
    let mut ps = HandleTable::new();
    assert_eq!(ps.insert('a'), 1);
    assert_eq!(ps.insert('b'), 2);
    assert_eq!(ps.get(0), None);
    assert_eq!(ps.remove(1), Some('a'));
    assert_eq!(ps.get(1), None);
    assert_eq!(ps.insert('c'), 1);
    assert_eq!(ps.get(2), Some(&'b'));

    let mut vs = HandleTable::above_fvf_codes();
    let h = vs.insert(());
    assert_eq!(h, D3D8_VS_HIGHEST_FVF + 1);
    assert!(is_vertex_shader_handle(h));
    assert!(!is_vertex_shader_handle(0x0000_0142));
    assert_eq!(vs.get(0x0000_0142), None);
    assert_eq!(vs.drain().count(), 1);
}

#[test]
fn copy_rects_takes_the_d3d9_call_of_its_pools() {
    assert_eq!(
        copy_route(D3DPOOL_SYSTEMMEM, D3DPOOL_DEFAULT),
        CopyRoute::Upload
    );
    assert_eq!(
        copy_route(D3DPOOL_DEFAULT, D3DPOOL_DEFAULT),
        CopyRoute::Blit
    );
    assert_eq!(
        copy_route(D3DPOOL_DEFAULT, D3DPOOL_SYSTEMMEM),
        CopyRoute::ReadBack
    );
    assert_eq!(
        copy_route(D3DPOOL_MANAGED, D3DPOOL_SYSTEMMEM),
        CopyRoute::Locked
    );
    assert_eq!(
        copy_route(D3DPOOL_MANAGED, D3DPOOL_DEFAULT),
        CopyRoute::StagedUpload
    );
}

#[test]
fn copy_rects_reads_back_a_format_no_render_target_takes_through_a_lock() {
    assert_eq!(
        read_back_route(D3DUSAGE_RENDERTARGET, false, D3DFMT_X8R8G8B8),
        ReadBackRoute::RenderTarget
    );
    assert_eq!(
        read_back_route(D3DUSAGE_RENDERTARGET, true, D3DFMT_X8R8G8B8),
        ReadBackRoute::ThroughRenderTarget
    );
    assert_eq!(
        read_back_route(0, false, D3DFMT_A8R8G8B8),
        ReadBackRoute::ThroughRenderTarget
    );
    assert_eq!(
        read_back_route(0, false, D3DFMT_DXT1),
        ReadBackRoute::Locked
    );
    assert_eq!(
        read_back_route(D3DUSAGE_DYNAMIC, false, D3DFMT_V8U8),
        ReadBackRoute::Locked
    );
}

#[test]
fn rect_span_counts_texel_rows_and_block_rows() {
    assert_eq!(rect_span(D3DFMT_A8R8G8B8, 10, 3), Some((40, 3)));
    assert_eq!(rect_span(D3DFMT_R5G6B5, 7, 2), Some((14, 2)));
    // DXT1: 8-byte 4x4 blocks; a partial block is a whole one.
    assert_eq!(rect_span(D3DFMT_DXT1, 6, 5), Some((16, 2)));
}

/// An ATI2 rectangle's blocks sit a stored block row apart in a whole lock.
#[test]
fn whole_lock_block_walk_steps_by_stored_block_rows() {
    use mtld3d_types::D3DFMT_ATI2;

    // 8x8: two 16-byte blocks a row, 32 bytes, where the lock's pitch is 8.
    assert_eq!(
        whole_lock_block_walk(D3DFMT_ATI2, [0, 0, 8, 8], 8, 8),
        Some((0, 32))
    );
    assert_eq!(
        whole_lock_block_walk(D3DFMT_ATI2, [4, 4, 8, 8], 8, 8),
        Some((48, 32))
    );
    // A 6x10 surface stores two blocks a row; a rect may end off the grid at
    // the surface's own edge.
    assert_eq!(
        whole_lock_block_walk(D3DFMT_ATI2, [4, 8, 6, 10], 6, 10),
        Some((80, 32))
    );
    // A right or bottom edge off the grid inside the surface would copy texels
    // outside the rect.
    for rect in [[4, 0, 6, 4], [0, 4, 4, 6], [0, 0, 6, 8]] {
        assert_eq!(
            whole_lock_block_walk(D3DFMT_ATI2, rect, 8, 8),
            None,
            "{rect:?}"
        );
    }
    assert_eq!(
        whole_lock_block_walk(D3DFMT_ATI2, [0, 4, 4, 6], 6, 10),
        None,
        "a bottom edge off the grid above the surface's"
    );
    // Off the block grid at the top left, or outside the surface.
    for rect in [
        [2, 0, 6, 4],
        [0, 2, 4, 6],
        [4, 4, 12, 8],
        [-4, 0, 4, 4],
        [4, 0, 4, 4],
    ] {
        assert_eq!(
            whole_lock_block_walk(D3DFMT_ATI2, rect, 8, 8),
            None,
            "{rect:?}"
        );
    }
}

#[test]
fn shadow_starts_at_d3d8_defaults() {
    let shadow = Shadow::new();
    assert_eq!(shadow.get(&ShadowSlot::VertexShader), 0);
    assert_eq!(
        shadow.get(&kept_slot(D3DRS8_PATCHSEGMENTS).expect("kept")),
        1.0_f32.to_bits()
    );
    assert_eq!(shadow.get(&kept_slot(D3DRS8_ZBIAS).expect("kept")), 0);
    assert!(kept_slot(D3DRS_LIGHTING).is_none());
}

#[test]
fn shadow_block_of_type_holds_its_half() {
    let mut current = Shadow::new();
    current.set(&ShadowSlot::VertexShader, 0x142);
    current.set(&ShadowSlot::PixelShader, 3);
    let pixel = ShadowBlock::of_type(D3DSBT_PIXELSTATE, &current);
    let mut after = Shadow::new();
    pixel.apply(&mut after);
    assert_eq!(after.get(&ShadowSlot::PixelShader), 3);
    assert_eq!(after.get(&ShadowSlot::VertexShader), 0);
    let vertex = ShadowBlock::of_type(D3DSBT_VERTEXSTATE, &current);
    vertex.apply(&mut after);
    assert_eq!(after.get(&ShadowSlot::VertexShader), 0x142);
}

#[test]
fn recorded_shadow_block_applies_only_what_was_set() {
    let mut block = ShadowBlock::recording();
    block.record(&ShadowSlot::BaseVertex, 7);
    let mut current = Shadow::new();
    current.set(&ShadowSlot::PixelShader, 2);
    block.apply(&mut current);
    assert_eq!(current.get(&ShadowSlot::BaseVertex), 7);
    assert_eq!(current.get(&ShadowSlot::PixelShader), 2);
    current.set(&ShadowSlot::BaseVertex, 9);
    block.capture(&current);
    let mut fresh = Shadow::new();
    block.apply(&mut fresh);
    assert_eq!(fresh.get(&ShadowSlot::BaseVertex), 9);
    assert_eq!(fresh.get(&ShadowSlot::PixelShader), 0);
}

#[test]
fn caps_run_compares_the_version_alone() {
    let vs_1_1 = [0xFFFE_0101, 0xFFFF];
    assert!(caps_run(&vs_1_1, 0xFFFE_0101));
    assert!(caps_run(&vs_1_1, 0xFFFE_0102));
    assert!(caps_run(&vs_1_1, 0xFFFE_0808));
    assert!(!caps_run(&vs_1_1, 0xFFFE_0100));
    assert!(!caps_run(&[], 0xFFFE_0808));
}

#[test]
fn a_multisampled_back_buffer_is_not_asked_lockable() {
    let mut pp = pp8(1, D3DSWAPEFFECT_DISCARD, 0);
    pp.flags = D3DPRESENTFLAG_LOCKABLE_BACKBUFFER | 0x2;
    assert_eq!(present_parameters_9(&pp).flags, pp.flags);
    pp.multi_sample_type = 4;
    assert_eq!(present_parameters_9(&pp).flags, 0x2);
}

#[test]
fn fixed_function_takes_only_a_three_float_normal() {
    // D3DVSD_STREAM(0), position FLOAT3 in v0, normal of `ty` in v3, D3DVSD_END.
    let declaration = |ty: u32| {
        [
            0x2000_0000,
            0x4002_0000,
            0x4000_0003 | (ty << 16),
            D3DVSD_END,
        ]
    };
    let draws = |ty| declaration9(&declaration(ty)).map(|d| d.fixed_function_draws());
    assert_eq!(draws(2), Ok(true));
    assert_eq!(draws(1), Ok(false));
    assert_eq!(draws(3), Ok(false));
    assert_eq!(draws(4), Ok(false));
}

#[test]
fn caps_carry_only_the_flags_d3d8_defines() {
    // SAFETY: `D3DCAPS9` is plain data, for which all-zero bytes are valid.
    let mut c: D3DCAPS9 = unsafe { core::mem::zeroed() };
    c.raster_caps = 0x0400_0001; // DEPTHBIAS | DITHER
    c.src_blend_caps = 0x3FFF; // through BLENDFACTOR
    c.stencil_caps = 0x1FF; // through TWOSIDED
    c.caps2 = 0x6002_0000; // FULLSCREENGAMMA, DYNAMICTEXTURES, CANAUTOGENMIPMAP
    let c8 = caps8(&c);
    assert_eq!(c8.raster_caps, 0x4001); // ZBIAS | DITHER
    assert_eq!(c8.src_blend_caps, 0x1FFF);
    assert_eq!(c8.stencil_caps, 0xFF);
    assert_eq!(c8.caps2, 0x200A_0000); // CANRENDERWINDOWED, which D3D9 does not have
}

#[test]
fn a_display_takes_its_own_format_or_its_alpha_form() {
    assert!(display_takes_back_buffer(D3DFMT_X8R8G8B8, D3DFMT_A8R8G8B8));
    assert!(display_takes_back_buffer(D3DFMT_X1R5G5B5, D3DFMT_A1R5G5B5));
    assert!(display_takes_back_buffer(D3DFMT_R5G6B5, D3DFMT_R5G6B5));
    assert!(!display_takes_back_buffer(D3DFMT_R5G6B5, 0));
    assert!(!display_takes_back_buffer(D3DFMT_R5G6B5, D3DFMT_X8R8G8B8));
    assert!(!display_takes_back_buffer(D3DFMT_X8R8G8B8, D3DFMT_A1R5G5B5));
}

#[test]
fn a_lock_rect_must_lie_inside_the_surface_and_be_non_empty() {
    assert!(lock_rect_fits([0, 0, 128, 128], 128, 128));
    assert!(lock_rect_fits([60, 60, 68, 68], 128, 128));
    for rect in [
        [60, 60, 60, 68],
        [60, 60, 68, 60],
        [68, 60, 60, 68],
        [60, 68, 68, 60],
        [-8, 60, 0, 68],
        [60, -8, 68, 0],
        [60, 60, 136, 68],
        [60, 60, 68, 136],
        [136, 60, 144, 68],
    ] {
        assert!(!lock_rect_fits(rect, 128, 128), "{rect:?}");
    }
}

/// vs.1.1: `dp4 oPos.x, v4, c0` through `dp4 oPos.w, v0, c3`, which reads `v0` and `v4`.
const READS_V0_V4: [u32; 18] = [
    0xFFFE_0101,
    0x0000_0009,
    0xC001_0000,
    0x90E4_0004,
    0xA0E4_0000,
    0x0000_0009,
    0xC002_0000,
    0x90E4_0000,
    0xA0E4_0001,
    0x0000_0009,
    0xC004_0000,
    0x90E4_0000,
    0xA0E4_0002,
    0x0000_0009,
    0xC008_0000,
    0x90E4_0000,
    0xA0E4_0003,
    0x0000_FFFF,
];

#[test]
fn a_program_reading_an_undeclared_input_names_it() {
    assert_eq!(undeclared_inputs(&READS_V0_V4, &[0, 4]), 0, "both declared");
    assert_eq!(
        undeclared_inputs(&READS_V0_V4, &[0, 4, 7]),
        0,
        "an extra one is no fault"
    );
    assert_eq!(
        undeclared_inputs(&READS_V0_V4, &[0, 3]),
        1 << 4,
        "v4 left out"
    );
    assert_eq!(undeclared_inputs(&READS_V0_V4, &[]), 1 | (1 << 4));
}

#[test]
fn only_source_operands_count_as_reads() {
    // vs.1.1: `def c0` whose first value has the bits of a `v3` source
    // parameter, then `mov oPos, c0`. A literal is no read.
    let program = [
        0xFFFE_0101,
        0x0000_0051,
        0xA00F_0000,
        0x9000_0003,
        0,
        0,
        0x3F80_0000,
        0x0000_0001,
        0xC00F_0000,
        0xA0E4_0000,
        0x0000_FFFF,
    ];
    assert_eq!(undeclared_inputs(&program, &[]), 0);
}
