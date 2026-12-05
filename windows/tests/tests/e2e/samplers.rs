//! Sampler states: addressing modes, filtering, and get/set round-trips.

use mtld3d_tests::{
    Harness, Rgba8, RhwTexturedVertex, Texture, TexturedVertex, VolumeVertex, assert_pixel_approx,
    assert_pixel_eq, render_scale_is_identity,
};
use mtld3d_types::{
    D3DBLEND_SRCALPHA, D3DBLEND_ZERO, D3DFMT_A8R8G8B8, D3DFMT_X8R8G8B8, D3DFVF_DIFFUSE,
    D3DFVF_TEX1, D3DFVF_XYZ, D3DFVF_XYZRHW, D3DPT_TRIANGLELIST, D3DPT_TRIANGLESTRIP,
    D3DRS_ALPHABLENDENABLE, D3DRS_DESTBLEND, D3DRS_SRCBLEND, D3DSAMP_ADDRESSU, D3DSAMP_ADDRESSV,
    D3DSAMP_BORDERCOLOR, D3DSAMP_MAGFILTER, D3DSAMP_MAXANISOTROPY, D3DSAMP_MAXMIPLEVEL,
    D3DSAMP_MINFILTER, D3DSAMP_MIPFILTER, D3DSAMP_MIPMAPLODBIAS, D3DSAMP_SRGBTEXTURE,
    D3DTA_TEXTURE, D3DTADDRESS_BORDER, D3DTADDRESS_CLAMP, D3DTADDRESS_WRAP, D3DTEXF_ANISOTROPIC,
    D3DTEXF_GAUSSIANQUAD, D3DTEXF_LINEAR, D3DTEXF_NONE, D3DTEXF_POINT, D3DTEXF_PYRAMIDALQUAD,
    D3DTOP_SELECTARG1, D3DTSS_ALPHAARG1, D3DTSS_ALPHAOP,
};

use super::{
    render_target::read_back,
    shaders::{PS_COLOR_PASSTHROUGH, centered_triangle},
};

const BLACK: u32 = 0xFF00_0000;
const YELLOW: u32 = 0xFFFF_FF00;

// Pixel (400,60) on a 640×480 target with UVs spanning 0..2 samples u≈1.25,
// v≈0.25 — where CLAMP (→ column 1) and WRAP (→ column 0) hit different texels,
// and u>1 selects the border under BORDER addressing.
const PROBE_X: u32 = 400;
const PROBE_Y: u32 = 60;

/// The side of the sheet the texel-edge quads are cut from, in texels.
const EDGE_SHEET_TEXELS: u16 = 256;

/// The unit the texel-edge expectations count coordinates in: 1/3072 texel.
///
/// 3072 is a multiple of 256, 1024 and 384, so the texel edges, both shifts
/// below them and D3D's 1/256-texel step are all whole numbers of units.
const EDGE_UNITS: u16 = 3072;

/// The texel-edge quads as `(x, y, width, height, s, t)`, one texel to a pixel.
///
/// Pixel `(x, y)` is a quad's top-left corner and texel `(s, t)` the texel
/// there. Every quad keeps a texel of the sheet on each side, so neither a
/// shift below an edge nor a mirrored run reads past the sheet.
const EDGE_QUADS: [(u16, u16, u16, u16, u16, u16); 4] = [
    (2, 1, 39, 16, 1, 237),
    (10, 20, 48, 16, 152, 198),
    (40, 40, 8, 16, 238, 156),
    (50, 40, 8, 16, 237, 67),
];

/// How far below the texel edges the edge-axis coordinate sits, in [`EDGE_UNITS`].
const EDGE_SHIFTS: [(u16, &str); 3] = [
    (0, "on the edges"),
    (3, "1/1024 texel below the edges"),
    (8, "1/384 texel below the edges"),
];

/// Columns between the texel-edge quads of two shifts.
const EDGE_SHIFT_STRIDE: u16 = 64;

#[test]
fn fetch4_gathers_and_restores_latched_sampler_state() {
    use mtld3d_types::{
        D3DFMT_A8, D3DFMT_L8, D3DSBT_ALL, D3DSBT_PIXELSTATE, D3DSBT_VERTEXSTATE, FETCH4_DISABLE,
        FETCH4_ENABLE,
    };

    let h = Harness::new();
    let luminance = h.create_texture(2, 2, 1, 0, D3DFMT_L8, 0);
    luminance
        .lock_rect(0, 0)
        .write_u8_rect(2, 2, &[0x10, 0x20, 0x30, 0x40]);
    arm_texture(&h, &luminance, D3DTADDRESS_CLAMP, D3DTEXF_POINT);
    let mut quad = uv_quad(1.0);
    for vertex in &mut quad {
        vertex.u = 0.125;
        vertex.v = 0.125;
    }
    let sample = || {
        h.render_once(BLACK, |d| {
            assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
        });
        h.read_pixel(160, 120)
    };
    let set_bias = |value| {
        assert_eq!(h.set_sampler_state(0, D3DSAMP_MIPMAPLODBIAS, value), 0);
        assert_eq!(h.sampler_state(0, D3DSAMP_MIPMAPLODBIAS), value);
    };
    // Paravirtual Metal omits luminance G/B replication. Ordinary controls
    // check stored red and alpha; gather assertions still check every lane.
    assert_eq!(sample() & 0xffff_0000, 0xff10_0000);
    set_bias(FETCH4_ENABLE);
    assert_eq!(sample(), 0x1020_3040, "fixed-function gather ordering");
    let shader = h.create_pixel_shader(&PS_SAMPLE_TEXTURE);
    assert_eq!(h.set_pixel_shader(&shader), 0);
    assert_eq!(sample(), 0x1020_3040, "programmable gather ordering");
    set_bias(0.0f32.to_bits());
    assert_eq!(sample(), 0x1020_3040, "numeric bias preserves Fetch4");
    for kind in [D3DSBT_ALL, D3DSBT_PIXELSTATE, D3DSBT_VERTEXSTATE] {
        let block = h.create_state_block(kind);
        set_bias(FETCH4_DISABLE);
        assert_eq!(sample() & 0xffff_0000, 0xff10_0000);
        assert_eq!(block.apply(), 0);
        if kind == D3DSBT_VERTEXSTATE {
            assert_eq!(
                sample() & 0xffff_0000,
                0xff10_0000,
                "stateblock type {kind}"
            );
        } else {
            assert_eq!(sample(), 0x1020_3040, "stateblock type {kind}");
        }
        set_bias(FETCH4_ENABLE);
        set_bias(0.0f32.to_bits());
    }
    assert_eq!(h.begin_state_block(), 0);
    assert_eq!(
        h.set_sampler_state(0, D3DSAMP_MIPMAPLODBIAS, FETCH4_DISABLE),
        0
    );
    let recorded = h.end_state_block();
    assert_eq!(recorded.capture(), 0);
    set_bias(FETCH4_DISABLE);
    assert_eq!(recorded.apply(), 0);
    assert_eq!(
        sample(),
        0x1020_3040,
        "recorded Capture keeps the command latch"
    );
    let alpha = h.create_texture(2, 2, 1, 0, D3DFMT_A8, 0);
    alpha
        .lock_rect(0, 0)
        .write_u8_rect(2, 2, &[0x10, 0x20, 0x30, 0x40]);
    assert_eq!(h.set_texture(0, &alpha), 0);
    assert_eq!(sample(), 0x1020_3040, "A8 gathers the stored alpha channel");
    let colour = rgbw_2x2(&h);
    assert_eq!(h.set_texture(0, &colour), 0);
    assert_eq!(sample(), 0xffff_0000, "multichannel textures ignore Fetch4");
    let mut high_slot_code = PS_SAMPLE_TEXTURE;
    high_slot_code[3] |= 7;
    high_slot_code[10] |= 7;
    let high_slot_shader = h.create_pixel_shader(&high_slot_code);
    assert_eq!(h.set_pixel_shader(&high_slot_shader), 0);
    assert_eq!(h.set_texture(7, &alpha), 0);
    assert_eq!(
        h.set_sampler_state(7, D3DSAMP_MIPMAPLODBIAS, FETCH4_ENABLE),
        0
    );
    assert_eq!(
        sample(),
        0x1020_3040,
        "sampler seven gathers alpha independently"
    );
}

#[test]
fn fetch4_recorded_numeric_bias_leaves_the_latch_out_across_capture() {
    // A recorded numeric MIPMAPLODBIAS holds no Fetch4 latch, and a Capture
    // keeps it out: refreshing the bias cannot add the latch to the block.
    use mtld3d_types::{D3DFMT_L8, FETCH4_DISABLE, FETCH4_ENABLE};

    let h = Harness::new();
    let luminance = h.create_texture(2, 2, 1, 0, D3DFMT_L8, 0);
    luminance
        .lock_rect(0, 0)
        .write_u8_rect(2, 2, &[0x10, 0x20, 0x30, 0x40]);
    arm_texture(&h, &luminance, D3DTADDRESS_CLAMP, D3DTEXF_POINT);
    let mut quad = uv_quad(1.0);
    for vertex in &mut quad {
        vertex.u = 0.125;
        vertex.v = 0.125;
    }
    let sample = || {
        h.render_once(BLACK, |d| {
            assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
        });
        h.read_pixel(160, 120)
    };
    let bias = 0.0f32.to_bits();
    assert_eq!(h.begin_state_block(), 0);
    assert_eq!(h.set_sampler_state(0, D3DSAMP_MIPMAPLODBIAS, bias), 0);
    let recorded = h.end_state_block();
    assert_eq!(
        h.set_sampler_state(0, D3DSAMP_MIPMAPLODBIAS, FETCH4_ENABLE),
        0
    );
    assert_eq!(h.set_sampler_state(0, D3DSAMP_MIPMAPLODBIAS, bias), 0);
    assert_eq!(sample(), 0x1020_3040, "latched gather before Capture");
    assert_eq!(recorded.capture(), 0);
    assert_eq!(
        h.set_sampler_state(0, D3DSAMP_MIPMAPLODBIAS, FETCH4_DISABLE),
        0
    );
    assert_eq!(recorded.apply(), 0);
    assert_eq!(h.sampler_state(0, D3DSAMP_MIPMAPLODBIAS), bias);
    assert_eq!(
        sample() & 0xffff_0000,
        0xff10_0000,
        "Apply of the numeric bias leaves the cleared latch alone"
    );
}

#[test]
fn fetch4_ignores_single_slice_volume_textures() {
    use mtld3d_types::{D3DFMT_L16, D3DPOOL_MANAGED, FETCH4_DISABLE, FETCH4_ENABLE};

    let h = Harness::new();
    let (hr, volume) = h.try_create_volume_texture([2, 2, 1], 1, 0, D3DFMT_L16, D3DPOOL_MANAGED);
    assert_eq!(hr, 0);
    let volume = volume.expect("single-slice volume");
    volume.write_u16(0, &[0x1010, 0x2020, 0x3030, 0x4040]);
    assert_eq!(h.set_volume_texture(0, &volume), 0);
    h.select_texture_stage(0);
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1), 0);
    let mut quad = uv_quad(1.0);
    for vertex in &mut quad {
        vertex.u = 0.125;
        vertex.v = 0.125;
    }
    let shader = h.create_pixel_shader(&PS_SAMPLE_TEXTURE);
    for programmable in [false, true] {
        if programmable {
            assert_eq!(h.set_pixel_shader(&shader), 0);
        }
        for command in [FETCH4_DISABLE, FETCH4_ENABLE] {
            assert_eq!(h.set_sampler_state(0, D3DSAMP_MIPMAPLODBIAS, command), 0);
            h.render_once(BLACK, |d| {
                assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
            });
            // Ignore unrelated luminance G/B view swizzles. An erroneous
            // gather changes red and alpha too: 0x10203040 masks to 0x10200000.
            assert_eq!(
                h.read_pixel(160, 120) & 0xffff_0000,
                0xff10_0000,
                "volume sampling: programmable={programmable}, command={command:#x}"
            );
        }
    }
}

#[test]
fn fetch4_depth_formats_keep_raw_and_comparison_channels_distinct() {
    use mtld3d_types::{
        D3DCLEAR_ZBUFFER, D3DFMT_D24S8, D3DFMT_DF16, D3DFMT_DF24, D3DFMT_INTZ, D3DPOOL_DEFAULT,
        D3DRS_ZENABLE, D3DUSAGE_DEPTHSTENCIL, FETCH4_DISABLE, FETCH4_ENABLE,
    };

    let h = Harness::new();
    let shader = h.create_pixel_shader(&PS_SAMPLE_TEXTURE);
    assert_eq!(h.set_pixel_shader(&shader), 0);
    let quad = uv_quad(1.0);
    for (format, ordinary, gathered) in [
        (D3DFMT_DF16, 0xff40_0000, 0x4040_4040),
        (D3DFMT_DF24, 0xff40_0000, 0x4040_4040),
        (D3DFMT_INTZ, 0x4040_4040, 0x4040_4040),
        (D3DFMT_D24S8, 0xffff_ffff, 0xffff_ffff),
    ] {
        let texture = h.create_texture(640, 480, 1, D3DUSAGE_DEPTHSTENCIL, format, D3DPOOL_DEFAULT);
        let surface = texture.surface_level(0);
        assert_eq!(h.clear_texture(0), 0);
        assert_eq!(h.set_depth_stencil_surface(&surface), 0);
        assert_eq!(h.clear(D3DCLEAR_ZBUFFER, 0, 0.25, 0), 0);
        assert_eq!(h.clear_depth_stencil_surface(), 0);
        assert_eq!(h.set_render_state(D3DRS_ZENABLE, 0), 0);
        arm_texture(&h, &texture, D3DTADDRESS_CLAMP, D3DTEXF_POINT);
        for (command, expected) in [(FETCH4_DISABLE, ordinary), (FETCH4_ENABLE, gathered)] {
            assert_eq!(h.set_sampler_state(0, D3DSAMP_MIPMAPLODBIAS, command), 0);
            h.render_once(BLACK, |d| {
                assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
            });
            assert_pixel_approx(
                h.read_pixel(160, 120),
                expected,
                1,
                "depth sampling channels",
            );
        }
    }
}

/// A 2×2 texture: (0,0)=red (1,0)=green (0,1)=blue (1,1)=white.
fn rgbw_2x2(h: &Harness) -> Texture<'_> {
    let tex = h.create_texture(2, 2, 1, 0, D3DFMT_A8R8G8B8, 0);
    tex.lock_rect(0, 0)
        .write_u32(&[0xFFFF_0000, 0xFF00_FF00, 0xFF00_00FF, 0xFFFF_FFFF]);
    tex
}

/// A full-backbuffer quad whose UVs span `0..uv_max` in both axes.
const fn uv_quad(uv_max: f32) -> [TexturedVertex; 6] {
    const W: u32 = 0xFFFF_FFFF;
    let m = uv_max;
    [
        TexturedVertex {
            x: -1.0,
            y: 1.0,
            z: 0.5,
            color: W,
            u: 0.0,
            v: 0.0,
        },
        TexturedVertex {
            x: 1.0,
            y: 1.0,
            z: 0.5,
            color: W,
            u: m,
            v: 0.0,
        },
        TexturedVertex {
            x: -1.0,
            y: -1.0,
            z: 0.5,
            color: W,
            u: 0.0,
            v: m,
        },
        TexturedVertex {
            x: 1.0,
            y: 1.0,
            z: 0.5,
            color: W,
            u: m,
            v: 0.0,
        },
        TexturedVertex {
            x: 1.0,
            y: -1.0,
            z: 0.5,
            color: W,
            u: m,
            v: m,
        },
        TexturedVertex {
            x: -1.0,
            y: -1.0,
            z: 0.5,
            color: W,
            u: 0.0,
            v: m,
        },
    ]
}

fn arm_texture(h: &Harness, tex: &Texture<'_>, address: u32, filter: u32) {
    assert_eq!(h.set_texture(0, tex), 0, "SetTexture");
    h.select_texture_stage(0);
    assert_eq!(h.set_sampler_state(0, D3DSAMP_MINFILTER, filter), 0);
    assert_eq!(h.set_sampler_state(0, D3DSAMP_MAGFILTER, filter), 0);
    assert_eq!(h.set_sampler_state(0, D3DSAMP_ADDRESSU, address), 0);
    assert_eq!(h.set_sampler_state(0, D3DSAMP_ADDRESSV, address), 0);
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1),
        0,
        "SetFVF"
    );
}

#[test]
fn sampler_state_round_trips() {
    let h = Harness::new();
    for (state, value) in [
        (D3DSAMP_ADDRESSU, D3DTADDRESS_WRAP),
        (D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP),
        (D3DSAMP_MINFILTER, D3DTEXF_LINEAR),
        (D3DSAMP_MAGFILTER, D3DTEXF_POINT),
        (D3DSAMP_MIPFILTER, D3DTEXF_LINEAR),
        (D3DSAMP_MAXANISOTROPY, 8),
        (D3DSAMP_BORDERCOLOR, 0xFFFF_FF00),
    ] {
        assert_eq!(
            h.set_sampler_state(0, state, value),
            0,
            "SetSamplerState {state}"
        );
        assert_eq!(
            h.sampler_state(0, state),
            value,
            "GetSamplerState {state} round-trip"
        );
    }
}

#[test]
fn clamp_and_wrap_addressing_differ() {
    // Sampling beyond u,v = 1 must depend on the addressing mode.
    let h = Harness::new();
    let tex = rgbw_2x2(&h);
    let quad = uv_quad(2.0);

    arm_texture(&h, &tex, D3DTADDRESS_CLAMP, D3DTEXF_POINT);
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    let clamp = h.read_pixel(PROBE_X, PROBE_Y);

    arm_texture(&h, &tex, D3DTADDRESS_WRAP, D3DTEXF_POINT);
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    let wrap = h.read_pixel(PROBE_X, PROBE_Y);

    assert_ne!(
        clamp, wrap,
        "CLAMP and WRAP must sample differently past the unit square"
    );
}

#[test]
fn white_border_colour_reads_as_white() {
    // Opaque white is one of Metal's three border presets, so BORDER
    // addressing with D3DSAMP_BORDERCOLOR = 0xFFFFFFFF reads white past the
    // unit square (the classic shadow-map border: outside the light frustum
    // counts as lit).
    let h = Harness::new();
    if h.device_caps().texture_address_caps & mtld3d_types::AddressCaps::BORDER.bits() == 0 {
        // The device cannot create border-colour samplers (virtualized CI
        // devices); the cap is stripped and a title would not use BORDER.
        return;
    }
    let tex = rgbw_2x2(&h);
    let quad = uv_quad(2.0);

    arm_texture(&h, &tex, D3DTADDRESS_BORDER, D3DTEXF_POINT);
    assert_eq!(
        h.set_sampler_state(0, D3DSAMP_BORDERCOLOR, 0xFFFF_FFFF),
        0,
        "border colour stored"
    );
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });

    let px = Rgba8::from_pixel(h.read_pixel(PROBE_X, PROBE_Y));
    assert!(
        px.r > 215 && px.g > 215 && px.b > 215,
        "border is Metal's opaque-white preset, got {px:?}",
    );
}

#[test]
fn non_preset_border_colour_falls_back_to_black() {
    // Metal samplers support only preset border colours (transparent / opaque
    // black / white), not an arbitrary D3DSAMP_BORDERCOLOR. BORDER addressing is
    // applied (out-of-range texels read as the border, distinct from CLAMP's
    // edge texel) but a colour outside the presets falls back to opaque black.
    // Pinned as a Metal limitation; D3DSAMP_BORDERCOLOR still round-trips above.
    let h = Harness::new();
    if h.device_caps().texture_address_caps & mtld3d_types::AddressCaps::BORDER.bits() == 0 {
        // The device cannot create border-colour samplers (virtualized CI
        // devices); the cap is stripped and a title would not use BORDER.
        return;
    }
    let tex = rgbw_2x2(&h);
    let quad = uv_quad(2.0);

    arm_texture(&h, &tex, D3DTADDRESS_BORDER, D3DTEXF_POINT);
    assert_eq!(
        h.set_sampler_state(0, D3DSAMP_BORDERCOLOR, YELLOW),
        0,
        "border colour stored"
    );
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });

    let px = Rgba8::from_pixel(h.read_pixel(PROBE_X, PROBE_Y));
    assert!(
        px.r < 40 && px.g < 40 && px.b < 40,
        "non-preset border colour falls back to Metal's opaque-black preset, got {px:?}",
    );
}

#[test]
fn point_and_linear_filtering_differ() {
    // At a texel boundary, point picks one texel; linear blends neighbours.
    let h = Harness::new();
    let tex = rgbw_2x2(&h);
    let quad = uv_quad(1.0);

    arm_texture(&h, &tex, D3DTADDRESS_CLAMP, D3DTEXF_POINT);
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    let point = h.read_pixel(320, 240); // dead centre — texel boundary

    arm_texture(&h, &tex, D3DTADDRESS_CLAMP, D3DTEXF_LINEAR);
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    let linear = h.read_pixel(320, 240);

    assert_ne!(
        point, linear,
        "LINEAR must blend where POINT snaps to a texel"
    );
}

/// A point-sampled sprite drawn texel for pixel picks the same texel on both triangles.
///
/// Edges in `u`, `u` increasing to the right: every column samples a texel's
/// left edge. Float interpolation alone lands a hair below the edge on one
/// triangle, which shows as a seam one texel out along the quad's diagonal.
#[test]
fn a_point_sampled_quad_on_texel_edges_has_no_diagonal_seam() {
    assert_point_samples_round_as_d3d(&TexelEdges::U);
}

/// As above with edges in `v`: every row samples a texel's top edge.
#[test]
fn a_point_sampled_quad_on_texel_edges_in_v_has_no_diagonal_seam() {
    assert_point_samples_round_as_d3d(&TexelEdges::V);
}

/// As above with `u` decreasing to the right, the quad mirrored.
#[test]
fn a_mirrored_point_sampled_quad_on_texel_edges_has_no_diagonal_seam() {
    assert_point_samples_round_as_d3d(&TexelEdges::MirroredU);
}

/// Which coordinate of the point-sampled quads sits on texel edges, and which way it runs.
enum TexelEdges {
    /// Every column samples a texel edge, `u` increasing to the right.
    U,
    /// Every row samples a texel edge, `v` increasing downwards.
    V,
    /// Every column samples a texel edge, `u` decreasing to the right.
    MirroredU,
}

/// Point-sampled quads drawn texel for pixel pick the texel D3D's rounding picks.
///
/// Pre-transformed quads with `D3DTEXF_POINT`, one texel to a pixel, cut from
/// a sheet, as a 2D game draws its text. D3D9's pixel centres are the whole
/// pixel coordinates, so a quad whose sides lie on whole pixels in one
/// direction has every pixel sample on a texel edge in that direction; in the
/// other direction its sides sit half a pixel off, so its pixels sample texel
/// middles. D3D rounds the scaled coordinate to the nearest 1/256 texel and
/// takes the integer part as the texel, so both triangles of a quad agree.
/// Each quad is drawn on the edges and with its edge-axis coordinate 1/1024
/// and 1/384 texel below them, which brackets the half step at 1/512: the
/// first still reads the texel above the edge, the second the one below. The
/// set is drawn through the fixed-function stage and through
/// `PS_SAMPLE_TEXTURE` and read back whole; every expected texel is that rule
/// applied to the coordinate the quad's vertices interpolate to at the pixel.
fn assert_point_samples_round_as_d3d(edges: &TexelEdges) {
    /// Mismatches listed in the failure message; the count covers all of them.
    const LISTED: usize = 32;
    if !render_scale_is_identity() {
        // Every pixel probes a texel boundary, which only the identity scale keeps.
        return;
    }
    let h = Harness::new();
    // Texel (x, y) carries x in red and y in green.
    let side = usize::from(EDGE_SHEET_TEXELS);
    let texels: Vec<u32> = (0..side * side)
        .map(|i| {
            let (x, y) = (
                u32::try_from(i % side).expect("a texel column fits u32"),
                u32::try_from(i / side).expect("a texel row fits u32"),
            );
            0xFF00_0000 | x << 16 | y << 8
        })
        .collect();
    let tex = h.create_texture(
        u32::from(EDGE_SHEET_TEXELS),
        u32::from(EDGE_SHEET_TEXELS),
        1,
        0,
        D3DFMT_A8R8G8B8,
        0,
    );
    tex.lock_rect(0, 0).write_u32_rect(side, side, &texels);
    arm_texture(&h, &tex, D3DTADDRESS_CLAMP, D3DTEXF_POINT);
    assert_eq!(
        h.set_fvf(D3DFVF_XYZRHW | D3DFVF_DIFFUSE | D3DFVF_TEX1),
        0,
        "SetFVF"
    );
    let shader = h.create_pixel_shader(&PS_SAMPLE_TEXTURE);
    let mut wrong = Vec::new();
    for (path, programmable) in [("fixed-function", false), ("ps_3_0", true)] {
        if programmable {
            assert_eq!(h.set_pixel_shader(&shader), 0, "SetPixelShader");
        }
        h.render_once(BLACK, |d| {
            for (origin, (shift, _)) in (0..).step_by(EDGE_SHIFT_STRIDE.into()).zip(EDGE_SHIFTS) {
                for quad in EDGE_QUADS {
                    let strip = texel_edge_quad(edges, quad, origin, shift);
                    assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &strip), 0);
                }
            }
        });
        let rt = h.render_target(0);
        let (hr, desc) = rt.desc();
        assert_eq!(hr, 0, "GetDesc");
        let pixels = read_back(&h, &rt, (desc.width, desc.height), D3DFMT_A8R8G8B8);
        for (origin, (shift, label)) in (0..).step_by(EDGE_SHIFT_STRIDE.into()).zip(EDGE_SHIFTS) {
            for quad in EDGE_QUADS {
                for (x, y, want) in texel_edge_expectations(edges, quad, origin, shift) {
                    let index = usize::try_from(y * desc.width + x).expect("index fits usize");
                    let got = pixels[index] & 0x00FF_FFFF;
                    if got != want {
                        wrong.push(format!(
                            "{path}, {label}, ({x}, {y}): {got:#08x}, not {want:#08x}"
                        ));
                    }
                }
            }
        }
    }
    assert_eq!(h.clear_pixel_shader(), 0, "SetPixelShader(null)");
    assert!(
        wrong.is_empty(),
        "{} pixels off the texel D3D's rounding picks:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(LISTED)].join("\n")
    );
}

/// The triangle strip of an [`EDGE_QUADS`] entry moved `origin` columns right.
///
/// On the `edges` axis the quad's sides lie on whole pixels and its texture
/// coordinate on texel edges, `shift` units of [`EDGE_UNITS`] below them. On
/// the other axis its sides sit half a pixel past whole pixels, so its
/// samples land on texel middles.
fn texel_edge_quad(
    edges: &TexelEdges,
    (x, y, width, height, s, t): (u16, u16, u16, u16, u16, u16),
    origin: u16,
    shift: u16,
) -> [RhwTexturedVertex; 4] {
    let sheet = f32::from(EDGE_SHEET_TEXELS);
    let plain = |texel: u16| f32::from(texel) / sheet;
    let on_edge =
        |texel: u16| (f32::from(texel) - f32::from(shift) / f32::from(EDGE_UNITS)) / sheet;
    let (px, py) = (f32::from(x + origin), f32::from(y));
    let (x0, y0, u0, u1, v0, v1) = match edges {
        TexelEdges::U => (
            px,
            py + 0.5,
            on_edge(s),
            on_edge(s + width),
            plain(t),
            plain(t + height),
        ),
        TexelEdges::MirroredU => (
            px,
            py + 0.5,
            on_edge(s + width),
            on_edge(s),
            plain(t),
            plain(t + height),
        ),
        TexelEdges::V => (
            px + 0.5,
            py,
            plain(s),
            plain(s + width),
            on_edge(t),
            on_edge(t + height),
        ),
    };
    let (x1, y1) = (x0 + f32::from(width), y0 + f32::from(height));
    let corner = |x: f32, y: f32, u: f32, v: f32| RhwTexturedVertex {
        x,
        y,
        z: 0.5,
        rhw: 1.0,
        color: 0xFFFF_FFFF,
        u,
        v,
    };
    [
        corner(x0, y0, u0, v0),
        corner(x1, y0, u1, v0),
        corner(x0, y1, u0, v1),
        corner(x1, y1, u1, v1),
    ]
}

/// Every pixel [`texel_edge_quad`] covers, with the texel D3D's point sample picks there.
///
/// Each item is `(x, y, texel)`, the texel as the sheet stores it (column in
/// red, row in green). The coordinate at a pixel centre is the one the quad's
/// vertices interpolate to, counted in [`EDGE_UNITS`]; the texel is
/// [`d3d_point_texel`] of it on each axis.
fn texel_edge_expectations(
    edges: &TexelEdges,
    (left, top, width, height, col, row): (u16, u16, u16, u16, u16, u16),
    origin: u16,
    shift: u16,
) -> impl Iterator<Item = (u32, u32, u32)> {
    let units = u32::from(EDGE_UNITS);
    let shift = u32::from(shift);
    let (left, top) = (u32::from(left + origin), u32::from(top));
    let (width, col, row) = (u32::from(width), u32::from(col), u32::from(row));
    let on_edge = move |texel: u32| texel * units - shift;
    let middle = move |texel: u32| texel * units + units / 2;
    (0..u32::from(height)).flat_map(move |j| {
        (0..width).map(move |i| {
            let (px, py, u_units, v_units) = match edges {
                TexelEdges::U => (left + i, top + 1 + j, on_edge(col + i), middle(row + j)),
                TexelEdges::MirroredU => (
                    left + i,
                    top + 1 + j,
                    on_edge(col + width - i),
                    middle(row + j),
                ),
                TexelEdges::V => (left + 1 + i, top + j, middle(col + i), on_edge(row + j)),
            };
            (
                px,
                py,
                d3d_point_texel(u_units) << 16 | d3d_point_texel(v_units) << 8,
            )
        })
    })
}

/// The texel a D3D point sample picks at a coordinate of `units` [`EDGE_UNITS`].
///
/// D3D's rule: the coordinate rounds to the nearest 1/256 texel (no
/// coordinate these tests draw is a tie), and its integer part is the texel.
fn d3d_point_texel(units: u32) -> u32 {
    /// D3D's sub-texel steps per texel.
    const STEPS: u32 = 256;
    let step = u32::from(EDGE_UNITS) / STEPS;
    (units + step / 2) / step / STEPS
}

/// A `D3DSAMP_MINFILTER` DWORD wider than the four bits the sampler key packs.
///
/// Its low nibble is `D3DTEXF_POINT`, so a key that kept only the nibble would
/// hand this state the POINT sampler while the translation reads LINEAR.
const WIDE_FILTER: u32 = 0x11;

/// A `D3DSAMP_ADDRESSU` DWORD wider than those four bits.
///
/// Low nibble `D3DTADDRESS_CLAMP`, the same shape as [`WIDE_FILTER`].
const WIDE_ADDRESS: u32 = 0x13;

#[test]
fn a_filter_above_the_key_width_samples_as_linear() {
    // `SetSamplerState` takes a DWORD and stores it, so the filter states are
    // game input. Every value above `D3DTEXF_LINEAR`, named or not, filters
    // linearly, however many samplers the device has already built: the state
    // that shares its low nibble must not hand over its sampler.
    let h = Harness::new();
    let tex = rgbw_2x2(&h);
    let quad = uv_quad(1.0);

    arm_texture(&h, &tex, D3DTADDRESS_CLAMP, D3DTEXF_LINEAR);
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    let linear = h.read_pixel(320, 240); // dead centre, a texel boundary

    // Build the POINT sampler last. Its key is what a filter of 0x11 would
    // compute from the low nibble, so this is the object the next draw would
    // reuse.
    arm_texture(&h, &tex, D3DTADDRESS_CLAMP, D3DTEXF_POINT);
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    let point = h.read_pixel(320, 240);
    assert_ne!(point, linear, "POINT and LINEAR must differ here");

    arm_texture(&h, &tex, D3DTADDRESS_CLAMP, WIDE_FILTER);
    assert_eq!(
        h.sampler_state(0, D3DSAMP_MINFILTER),
        WIDE_FILTER,
        "MINFILTER round-trip"
    );
    assert_eq!(
        h.sampler_state(0, D3DSAMP_MAGFILTER),
        WIDE_FILTER,
        "MAGFILTER round-trip"
    );
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });

    assert_eq!(
        h.read_pixel(320, 240),
        linear,
        "a filter above D3DTEXF_LINEAR samples as LINEAR"
    );
}

#[test]
fn quad_filters_sample_as_linear() {
    // The pyramidal and Gaussian quad filters have no Metal sampler; like
    // every filter above LINEAR they filter linearly, for the min and mag
    // filters and for the mip filter.
    let h = Harness::new();
    {
        let tex = rgbw_2x2(&h);
        let quad = uv_quad(1.0);
        let draw = |filter: u32| {
            arm_texture(&h, &tex, D3DTADDRESS_CLAMP, filter);
            h.render_once(BLACK, |d| {
                assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
            });
            h.read_pixel(320, 240) // dead centre, a texel boundary
        };
        let linear = draw(D3DTEXF_LINEAR);
        assert_ne!(
            draw(D3DTEXF_POINT),
            linear,
            "POINT and LINEAR must differ here"
        );
        assert_eq!(
            draw(D3DTEXF_PYRAMIDALQUAD),
            linear,
            "PYRAMIDALQUAD min and mag filter"
        );
        assert_eq!(
            draw(D3DTEXF_GAUSSIANQUAD),
            linear,
            "GAUSSIANQUAD min and mag filter"
        );
    }

    // A mip filter that filters selects levels: MAXMIPLEVEL 3 moves the
    // sample to level 3, where an unmipmapped sampler would read level 0.
    let tex = mip_tinted_texture(&h);
    arm_mip_tinted(&h, &tex);
    assert_eq!(
        h.set_sampler_state(0, D3DSAMP_MIPFILTER, D3DTEXF_GAUSSIANQUAD),
        0,
        "SetSamplerState(MIPFILTER)"
    );
    assert_eq!(
        sample_at_max_mip_level(&h, 3),
        MIP_TINTS[3],
        "a GAUSSIANQUAD mip filter mipmaps like LINEAR"
    );
}

#[test]
fn an_address_mode_above_the_key_width_reads_the_d3d9_default() {
    // Same contract on the addressing states: 0x13 names no D3DTADDRESS_*,
    // so it reads as the default WRAP rather than as the CLAMP its low
    // nibble spells and whose sampler the cache already holds.
    let h = Harness::new();
    let tex = rgbw_2x2(&h);
    let quad = uv_quad(2.0);

    arm_texture(&h, &tex, D3DTADDRESS_WRAP, D3DTEXF_POINT);
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    let wrap = h.read_pixel(PROBE_X, PROBE_Y);

    arm_texture(&h, &tex, D3DTADDRESS_CLAMP, D3DTEXF_POINT);
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    let clamp = h.read_pixel(PROBE_X, PROBE_Y);
    assert_ne!(
        wrap, clamp,
        "WRAP and CLAMP must differ past the unit square"
    );

    arm_texture(&h, &tex, WIDE_ADDRESS, D3DTEXF_POINT);
    assert_eq!(
        h.sampler_state(0, D3DSAMP_ADDRESSU),
        WIDE_ADDRESS,
        "ADDRESSU round-trip"
    );
    assert_eq!(
        h.sampler_state(0, D3DSAMP_ADDRESSV),
        WIDE_ADDRESS,
        "ADDRESSV round-trip"
    );
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });

    assert_eq!(
        h.read_pixel(PROBE_X, PROBE_Y),
        wrap,
        "an address mode outside D3DTADDRESS_* samples as the default WRAP"
    );
}

/// `D3DSAMP_SRGBTEXTURE=1` decodes the sampled texel from sRGB to linear.
///
/// A mid-gray 0x80 texel (0.502 sRGB-encoded) decodes to linear ~0.216
/// (0x37). Source-engine games gate their whole gamma-correct pipeline on
/// this decode — without it Half-Life 2 drops to an untested shader-gamma
/// fallback that renders its lightmaps black. The state must also take
/// effect on a mid-scene flip over an unchanged texture bind: the decode
/// lives in which texture view is bound, so the flip has to re-emit the
/// bind, not just the sampler.
#[test]
fn srgbtexture_decodes_on_sample() {
    let h = Harness::new();
    let tex = h.create_texture(1, 1, 1, 0, D3DFMT_A8R8G8B8, 0);
    tex.lock_rect(0, 0).write_u32(&[0xFF80_8080]);
    let quad = uv_quad(1.0);

    arm_texture(&h, &tex, D3DTADDRESS_CLAMP, D3DTEXF_POINT);
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    assert_pixel_eq(
        h.read_pixel(320, 240),
        0xFF80_8080,
        "SRGBTEXTURE=0 must return the raw texel",
    );

    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
        assert_eq!(d.set_sampler_state(0, D3DSAMP_SRGBTEXTURE, 1), 0);
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    assert_pixel_approx(
        h.read_pixel(320, 240),
        0xFF37_3737,
        2,
        "mid-scene SRGBTEXTURE=1 flip must decode 0x80 to linear ~0x37",
    );
    assert_eq!(h.set_sampler_state(0, D3DSAMP_SRGBTEXTURE, 0), 0);
}

/// The sRGB twin view of an X8R8G8B8 texture keeps the alpha=1 swizzle.
///
/// The texel's X byte is 0, so a twin view that dropped the swizzle samples
/// alpha 0 and the SRCALPHA/ZERO blend turns the quad black; a missing
/// decode returns the raw 0xBB instead of linear ~0x7F.
#[test]
fn srgbtexture_x8_twin_keeps_alpha_swizzle() {
    let h = Harness::new();
    if h.device_is_paravirtual() {
        // The paravirtual device samples a swizzle view through the base
        // texture's lanes, so the lane this format fills by swizzle reads the
        // stored byte there.
        return;
    }
    let tex = h.create_texture(1, 1, 1, 0, D3DFMT_X8R8G8B8, 0);
    tex.lock_rect(0, 0).write_u32(&[0x00BB_BBBB]);
    let quad = uv_quad(1.0);

    arm_texture(&h, &tex, D3DTADDRESS_CLAMP, D3DTEXF_POINT);
    assert_eq!(h.set_sampler_state(0, D3DSAMP_SRGBTEXTURE, 1), 0);
    assert_eq!(
        h.set_texture_stage_state(0, D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
        0
    );
    assert_eq!(
        h.set_texture_stage_state(0, D3DTSS_ALPHAARG1, D3DTA_TEXTURE),
        0
    );
    assert_eq!(h.set_render_state(D3DRS_ALPHABLENDENABLE, 1), 0);
    assert_eq!(h.set_render_state(D3DRS_SRCBLEND, D3DBLEND_SRCALPHA), 0);
    assert_eq!(h.set_render_state(D3DRS_DESTBLEND, D3DBLEND_ZERO), 0);
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    assert_pixel_approx(
        h.read_pixel(320, 240),
        0xFF7F_7F7F,
        2,
        "X8R8G8B8 with SRGBTEXTURE=1 must decode 0xBB to ~0x7F at full alpha",
    );
}

/// `ps_3_0 { dcl_2d s0; dcl_texcoord0 v0; texld r0, v0, s0; mov oC0, r0; }`
///
/// Token layout as in `render_target.rs`: bit 31 set, register type split
/// across bits `[30:28]` and `[12:11]`, `0xE4` the `.xyzw` swizzle and `0xF`
/// the write mask. `texld` computes its own LOD, so the sampler bias applies.
#[rustfmt::skip]
pub const PS_SAMPLE_TEXTURE: [u32; 15] = [
    0xFFFF_0300,                                        // ps_3_0
    0x0200_001F, 0x9000_0000, 0xA00F_0800,              // dcl_2d s0
    0x0200_001F, 0x8000_0005, 0x900F_0000,              // dcl_texcoord0 v0
    0x0300_0042, 0x800F_0000, 0x90E4_0000, 0xA0E4_0800, // texld r0, v0, s0
    0x0200_0001, 0x800F_0800, 0x80E4_0000,              // mov oC0, r0
    0x0000_FFFF,                                        // end
];

/// `ps_3_0` sampling with the instruction bias supplied in `c0.x`.
///
/// The texture coordinate and its derivatives stay unchanged while
/// `mov r1.w, c0.x` varies the `.w` consumed by `texldb`.
#[rustfmt::skip]
const PS_SAMPLE_TEXTURE_BIASED: [u32; 21] = [
    0xFFFF_0300,                                        // ps_3_0
    0x0200_001F, 0x9000_0000, 0xA00F_0800,              // dcl_2d s0
    0x0200_001F, 0x8000_0005, 0x900F_0000,              // dcl_texcoord0 v0
    0x0200_0001, 0x800F_0001, 0x90E4_0000,              // mov r1, v0
    0x0200_0001, 0x8008_0001, 0xA000_0000,              // mov r1.w, c0.x
    0x0302_0042, 0x800F_0000, 0x80E4_0001, 0xA0E4_0800, // texldb r0, r1, s0
    0x0200_0001, 0x800F_0800, 0x80E4_0000,              // mov oC0, r0
    0x0000_FFFF,                                        // end
];

/// `ps_3_0` sampling at the explicit LOD in `c0.x` through `texldl`.
///
/// As [`PS_SAMPLE_TEXTURE_BIASED`], with `texldl` reading `.w` as the level.
#[rustfmt::skip]
const PS_SAMPLE_TEXTURE_LOD: [u32; 21] = [
    0xFFFF_0300,                                        // ps_3_0
    0x0200_001F, 0x9000_0000, 0xA00F_0800,              // dcl_2d s0
    0x0200_001F, 0x8000_0005, 0x900F_0000,              // dcl_texcoord0 v0
    0x0200_0001, 0x800F_0001, 0x90E4_0000,              // mov r1, v0
    0x0200_0001, 0x8008_0001, 0xA000_0000,              // mov r1.w, c0.x
    0x0300_005F, 0x800F_0000, 0x80E4_0001, 0xA0E4_0800, // texldl r0, r1, s0
    0x0200_0001, 0x800F_0800, 0x80E4_0000,              // mov oC0, r0
    0x0000_FFFF,                                        // end
];

/// Base dimension of the mip-tinted texture, and the pixel span it is drawn at.
const MIP_TEX_DIM: u32 = 64;

/// One flat colour per mip level of a `MIP_TEX_DIM` chain (64 → 1, 7 levels).
const MIP_TINTS: [u32; 7] = [
    0xFFFF_0000, // 0: red
    0xFF00_FF00, // 1: green
    0xFF00_00FF, // 2: blue
    0xFFFF_FF00, // 3: yellow
    0xFFFF_00FF, // 4: magenta
    0xFF00_FFFF, // 5: cyan
    0xFFFF_FFFF, // 6: white
];

/// A full mip chain whose every level is a different solid colour.
///
/// Reading back the drawn pixel therefore names the level the sampler picked.
fn mip_tinted_texture(h: &Harness) -> Texture<'_> {
    mip_tinted_texture_in(h, 0)
}

/// [`mip_tinted_texture`] created in `pool`.
fn mip_tinted_texture_in(h: &Harness, pool: u32) -> Texture<'_> {
    let tex = h.create_texture(MIP_TEX_DIM, MIP_TEX_DIM, 0, 0, D3DFMT_A8R8G8B8, pool);
    assert_eq!(
        usize::try_from(tex.level_count()).expect("level count fits usize"),
        MIP_TINTS.len(),
        "64x64 full mip chain"
    );
    for (level, &tint) in MIP_TINTS.iter().enumerate() {
        let level = u32::try_from(level).expect("level fits u32");
        let dim = usize::try_from(MIP_TEX_DIM >> level).expect("mip dim fits usize");
        tex.lock_rect(level, 0).write_u32(&vec![tint; dim * dim]);
    }
    tex
}

/// A quad covering exactly `MIP_TEX_DIM` backbuffer pixels in both axes.
///
/// One texel per pixel puts the implicit LOD at 0, so the level the sampler
/// picks is the bias, and nothing else.
fn texel_to_pixel_quad() -> [TexturedVertex; 6] {
    const W: u32 = 0xFFFF_FFFF;
    let dim = f32::from(u16::try_from(MIP_TEX_DIM).expect("mip texture dim fits u16"));
    let x1 = 2.0f32.mul_add(dim / 640.0, -1.0);
    let y1 = 2.0f32.mul_add(-dim / 480.0, 1.0);
    let corner = |x: f32, y: f32, u: f32, v: f32| TexturedVertex {
        x,
        y,
        z: 0.5,
        color: W,
        u,
        v,
    };
    [
        corner(-1.0, 1.0, 0.0, 0.0),
        corner(x1, 1.0, 1.0, 0.0),
        corner(-1.0, y1, 0.0, 1.0),
        corner(x1, 1.0, 1.0, 0.0),
        corner(x1, y1, 1.0, 1.0),
        corner(-1.0, y1, 0.0, 1.0),
    ]
}

/// Draw the mip-tinted quad at `bias` and read the colour back.
fn sample_at_bias(h: &Harness, bias: f32) -> u32 {
    assert_eq!(
        h.set_sampler_state(0, D3DSAMP_MIPMAPLODBIAS, bias.to_bits()),
        0,
        "SetSamplerState(MIPMAPLODBIAS)"
    );
    assert_eq!(
        h.sampler_state(0, D3DSAMP_MIPMAPLODBIAS),
        bias.to_bits(),
        "MIPMAPLODBIAS round-trip"
    );
    let quad = texel_to_pixel_quad();
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    h.read_pixel(MIP_TEX_DIM / 2, MIP_TEX_DIM / 2)
}

fn arm_mip_tinted(h: &Harness, tex: &Texture<'_>) {
    assert_eq!(h.set_texture(0, tex), 0, "SetTexture");
    arm_point_mip_sampler(h);
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1),
        0,
        "SetFVF"
    );
}

/// Route stage 0's texture to the output and point-sample it, mip levels included.
fn arm_point_mip_sampler(h: &Harness) {
    h.select_texture_stage(0);
    for (state, value) in [
        (D3DSAMP_MINFILTER, D3DTEXF_POINT),
        (D3DSAMP_MAGFILTER, D3DTEXF_POINT),
        (D3DSAMP_MIPFILTER, D3DTEXF_POINT),
        (D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP),
        (D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP),
    ] {
        assert_eq!(h.set_sampler_state(0, state, value), 0, "sampler {state}");
    }
}

#[test]
fn mipmap_lod_bias_shifts_the_sampled_mip() {
    // The fixed-function cascade samples through the bias: at one texel per
    // pixel the implicit LOD is 0, so a bias of 2 must move the sample two
    // levels coarser and read that level's tint instead.
    let h = Harness::new();
    let tex = mip_tinted_texture(&h);
    arm_mip_tinted(&h, &tex);

    let unbiased = sample_at_bias(&h, 0.0);
    let biased = sample_at_bias(&h, 2.0);

    assert_eq!(unbiased, MIP_TINTS[0], "no bias samples the base level");
    assert_eq!(biased, MIP_TINTS[2], "a +2 bias samples two levels coarser");
    assert_ne!(unbiased, biased, "the bias must change the sampled mip");
}

/// Draw the mip-tinted quad under `level` as the finest mip and read it back.
fn sample_at_max_mip_level(h: &Harness, level: u32) -> u32 {
    assert_eq!(
        h.set_sampler_state(0, D3DSAMP_MAXMIPLEVEL, level),
        0,
        "SetSamplerState(MAXMIPLEVEL)"
    );
    assert_eq!(
        h.sampler_state(0, D3DSAMP_MAXMIPLEVEL),
        level,
        "MAXMIPLEVEL round-trip"
    );
    let quad = texel_to_pixel_quad();
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    h.read_pixel(MIP_TEX_DIM / 2, MIP_TEX_DIM / 2)
}

#[test]
fn out_of_range_max_mip_level_samples_the_smallest_level() {
    let h = Harness::new();
    let tex = mip_tinted_texture(&h);
    arm_mip_tinted(&h, &tex);

    // In range: the sampler may pick nothing finer than level 3, so the
    // one-texel-per-pixel quad reads that level's tint instead of the base.
    assert_eq!(
        sample_at_max_mip_level(&h, 3),
        MIP_TINTS[3],
        "MAXMIPLEVEL 3 pins the sample to level 3"
    );

    // `SetSamplerState` takes a DWORD, and a level deeper than any D3D9
    // texture has selects the smallest one the texture carries.
    assert_eq!(
        sample_at_max_mip_level(&h, 0x0001_0000),
        MIP_TINTS[MIP_TINTS.len() - 1],
        "an out-of-range MAXMIPLEVEL samples the smallest level"
    );
}

/// [`texel_to_pixel_quad`] squeezed to `width` backbuffer pixels across.
///
/// The quad keeps one texel per pixel down and maps `MIP_TEX_DIM` texels onto
/// `width` pixels across, so its footprint is anisotropic: an isotropic sample
/// takes the level of the longer axis, log2(`MIP_TEX_DIM` / `width`).
fn squeezed_quad(width: u32) -> [TexturedVertex; 6] {
    let scale = f32::from(u16::try_from(width).expect("width fits u16"))
        / f32::from(u16::try_from(MIP_TEX_DIM).expect("mip texture dim fits u16"));
    texel_to_pixel_quad().map(|v| TexturedVertex {
        x: (v.x + 1.0).mul_add(scale, -1.0),
        ..v
    })
}

#[test]
fn max_anisotropy_needs_an_anisotropic_filter() {
    // D3D9 filters anisotropically only through D3DTEXF_ANISOTROPIC: a stage
    // whose filters are LINEAR samples isotropically whatever MAXANISOTROPY
    // holds. 64 texels over 8 pixels across and 64 down is an 8:1 footprint,
    // where the isotropic level is 3 and an anisotropic sample reads finer.
    const WIDTH: u32 = 8;
    let h = Harness::new();
    let tex = mip_tinted_texture(&h);
    arm_mip_tinted(&h, &tex);
    let quad = squeezed_quad(WIDTH);
    let draw = |min: u32, mag: u32| {
        for (state, value) in [
            (D3DSAMP_MINFILTER, min),
            (D3DSAMP_MAGFILTER, mag),
            (D3DSAMP_MAXANISOTROPY, 16),
        ] {
            assert_eq!(h.set_sampler_state(0, state, value), 0, "sampler {state}");
        }
        h.render_once(BLACK, |d| {
            assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
        });
        h.read_pixel(WIDTH / 2, MIP_TEX_DIM / 2)
    };

    // The control first: a GPU that ignores the sampler's anisotropy (the
    // paravirtual device may) reads the isotropic level either way, and cannot
    // tell the two cases apart.
    if draw(D3DTEXF_ANISOTROPIC, D3DTEXF_LINEAR) == MIP_TINTS[3] {
        eprintln!(
            "max_anisotropy_needs_an_anisotropic_filter: the GPU samples an ANISOTROPIC min \
             filter at the isotropic level, so anisotropy is not observable here; skipped"
        );
        return;
    }
    assert_eq!(
        draw(D3DTEXF_LINEAR, D3DTEXF_LINEAR),
        MIP_TINTS[3],
        "LINEAR filters with MAXANISOTROPY 16 sample the isotropic level"
    );
    assert_ne!(
        draw(D3DTEXF_LINEAR, D3DTEXF_ANISOTROPIC),
        MIP_TINTS[3],
        "an ANISOTROPIC mag filter turns anisotropy on as well"
    );
}

/// [`texel_to_pixel_quad`] moved `dx` backbuffer pixels to the right.
fn texel_to_pixel_quad_at(dx: u32) -> [TexturedVertex; 6] {
    let shift = 2.0 * f32::from(u16::try_from(dx).expect("shift fits u16")) / 640.0;
    texel_to_pixel_quad().map(|v| TexturedVertex {
        x: v.x + shift,
        ..v
    })
}

/// How far right of the first draw the second draw of a `SetLOD` case lands.
const SET_LOD_RIGHT: u32 = 2 * MIP_TEX_DIM;

/// Pin that `SetLOD` on a bound texture reaches the next draw of the same frame.
///
/// `SetLOD` on a managed texture raises the most detailed level the sampler
/// may use, like `D3DSAMP_MAXMIPLEVEL` does for the stage. It is texture
/// state, not device state, so nothing but the texture changes when it is
/// called on a texture already bound: two draws of one frame around it, with
/// no other call between them, must sample the old level and then the new
/// one. `left` and `right` draw the bound mip-tinted texture one texel per
/// pixel at the target's left edge and `SET_LOD_RIGHT` pixels to its right,
/// and `set_lod` is the texture's `SetLOD`.
fn assert_set_lod_reaches_the_next_draw<V>(
    h: &Harness,
    left: &[V],
    right: &[V],
    set_lod: impl Fn(u32) -> u32,
    case: &str,
) {
    let centre = MIP_TEX_DIM / 2;

    // Control: a LOD set before the frame applies to its draw.
    assert_eq!(set_lod(2), 0, "{case}: SetLOD(2) returns the previous LOD");
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, left), 0);
    });
    assert_eq!(
        h.read_pixel(centre, centre),
        MIP_TINTS[2],
        "{case}: a LOD set before the frame pins its draw to level 2"
    );
    assert_eq!(set_lod(0), 2, "{case}: SetLOD(0) returns the previous LOD");

    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, left), 0);
        assert_eq!(set_lod(2), 0, "{case}: SetLOD(2) returns the previous LOD");
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, right), 0);
    });
    assert_eq!(
        h.read_pixel(centre, centre),
        MIP_TINTS[0],
        "{case}: the draw before SetLOD samples the base level"
    );
    assert_eq!(
        h.read_pixel(SET_LOD_RIGHT + centre, centre),
        MIP_TINTS[2],
        "{case}: the draw after SetLOD on the bound texture samples level 2"
    );
    assert_eq!(set_lod(0), 2, "{case}: SetLOD(0) restores the base level");
}

#[test]
fn set_lod_on_a_bound_texture_reaches_the_next_draw_of_the_frame() {
    use mtld3d_types::D3DPOOL_MANAGED;

    let h = Harness::new();
    let tex = mip_tinted_texture_in(&h, D3DPOOL_MANAGED);
    arm_mip_tinted(&h, &tex);
    let (left, right) = (texel_to_pixel_quad(), texel_to_pixel_quad_at(SET_LOD_RIGHT));
    assert_set_lod_reaches_the_next_draw(&h, &left, &right, |lod| tex.set_lod(lod), "mip on");

    // With mipmapping off the stage samples the most detailed level the texture
    // allows, so the LOD alone picks the level.
    assert_eq!(h.set_sampler_state(0, D3DSAMP_MIPFILTER, D3DTEXF_NONE), 0);
    assert_set_lod_reaches_the_next_draw(&h, &left, &right, |lod| tex.set_lod(lod), "mip off");
}

/// Sampler writes of the stored value between draws leave every draw of the frame right.
///
/// A write of the value a stage already holds marks nothing. A new value
/// still reaches the next draw of the same frame, and a texture write reaches
/// the draw after a same-value sampler write, since the texture marks the
/// stage bindings itself.
#[test]
fn same_value_sampler_writes_between_draws_leave_every_draw_right() {
    use mtld3d_types::D3DPOOL_MANAGED;

    const GREY: u32 = 0xFF80_8080;
    let h = Harness::new();
    let tex = mip_tinted_texture_in(&h, D3DPOOL_MANAGED);
    arm_mip_tinted(&h, &tex);
    let (left, right) = (texel_to_pixel_quad(), texel_to_pixel_quad_at(SET_LOD_RIGHT));
    let centre = MIP_TEX_DIM / 2;
    assert_eq!(h.set_sampler_state(0, D3DSAMP_MAXMIPLEVEL, 0), 0);

    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &left), 0);
        for level in [0, 2, 2] {
            assert_eq!(
                d.set_sampler_state(0, D3DSAMP_MAXMIPLEVEL, level),
                0,
                "SetSamplerState(MAXMIPLEVEL, {level})"
            );
        }
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &right), 0);
    });
    assert_eq!(
        h.read_pixel(centre, centre),
        MIP_TINTS[0],
        "the draw before the new value samples the base level"
    );
    assert_eq!(
        h.read_pixel(SET_LOD_RIGHT + centre, centre),
        MIP_TINTS[2],
        "the draw after the new value samples level 2"
    );

    let side = usize::try_from(MIP_TEX_DIM >> 2).expect("mip dim fits usize");
    tex.lock_rect(2, 0).write_u32(&vec![GREY; side * side]);
    assert_eq!(h.set_sampler_state(0, D3DSAMP_MAXMIPLEVEL, 2), 0);
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &left), 0);
    });
    assert_eq!(
        h.read_pixel(centre, centre),
        GREY,
        "a texture write reaches the draw after a same-value sampler write"
    );
}

/// A same-value sampler write re-attaches a bound texture that another device took over.
///
/// The first device binds a managed texture and draws. Inside that frame a
/// second device binds the same texture and draws, which moves the texture
/// onto the second device, and the base level is then rewritten. The first
/// device's encoder still holds the texture it uploaded before the move, so
/// only its stage walk, which brings the texture back and uploads the new
/// level, lets its next draw see the write. A sampler write of the stored
/// value must leave that walk armed; the draw before it is not checked, since
/// an upload scheduled in a frame runs at its head.
#[test]
fn same_value_sampler_write_keeps_a_texture_another_device_took_over() {
    use mtld3d_types::D3DPOOL_MANAGED;

    const GREY: u32 = 0xFF80_8080;
    let first = Harness::new();
    let second = Harness::new();
    let tex = mip_tinted_texture_in(&first, D3DPOOL_MANAGED);
    arm_mip_tinted(&first, &tex);
    arm_mip_tinted(&second, &tex);
    let (left, right) = (texel_to_pixel_quad(), texel_to_pixel_quad_at(SET_LOD_RIGHT));
    let centre = MIP_TEX_DIM / 2;
    let side = usize::try_from(MIP_TEX_DIM).expect("mip dim fits usize");

    first.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &left), 0);
        second.render_once(BLACK, |s| {
            assert_eq!(s.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &left), 0);
        });
        tex.lock_rect(0, 0).write_u32(&vec![GREY; side * side]);
        assert_eq!(
            d.set_sampler_state(0, D3DSAMP_MAGFILTER, D3DTEXF_POINT),
            0,
            "SetSamplerState of the stored MAGFILTER"
        );
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &right), 0);
    });
    assert_eq!(
        second.read_pixel(centre, centre),
        MIP_TINTS[0],
        "the second device samples the texture it took over"
    );
    assert_eq!(
        first.read_pixel(SET_LOD_RIGHT + centre, centre),
        GREY,
        "the first device's draw after the same-value sampler write sees the write"
    );
}

#[test]
fn set_lod_on_a_bound_volume_texture_reaches_the_next_draw_of_the_frame() {
    use mtld3d_types::{D3DFVF_TEXTUREFORMAT3, D3DPOOL_MANAGED};

    // A volume texture shares `SetLOD` with the 2D one. Four slices deep, its
    // chain is as long as the 2D texture's, one tint per level; the constant
    // `w` leaves the LOD to the one-texel-per-pixel `u` and `v`.
    const DEPTH: u32 = 4;
    let h = Harness::new();
    let (hr, tex) = h.try_create_volume_texture(
        [MIP_TEX_DIM, MIP_TEX_DIM, DEPTH],
        0,
        0,
        D3DFMT_A8R8G8B8,
        D3DPOOL_MANAGED,
    );
    assert_eq!(hr, 0, "CreateVolumeTexture");
    let tex = tex.expect("created volume texture");
    assert_eq!(
        usize::try_from(tex.level_count()).expect("level count fits usize"),
        MIP_TINTS.len(),
        "64x64x4 full mip chain"
    );
    for (level, &tint) in MIP_TINTS.iter().enumerate() {
        let level = u32::try_from(level).expect("level fits u32");
        let side = usize::try_from(MIP_TEX_DIM >> level).expect("mip dim fits usize");
        let depth = usize::try_from((DEPTH >> level).max(1)).expect("mip depth fits usize");
        tex.write_u32(level, &vec![tint; side * side * depth]);
    }
    assert_eq!(h.set_volume_texture(0, &tex), 0, "SetTexture(volume)");
    arm_point_mip_sampler(&h);
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1 | (D3DFVF_TEXTUREFORMAT3 << 16)),
        0,
        "SetFVF"
    );
    let volume_quad = |dx| {
        texel_to_pixel_quad_at(dx).map(|v| VolumeVertex {
            x: v.x,
            y: v.y,
            z: v.z,
            color: v.color,
            u: v.u,
            v: v.v,
            w: 0.5,
        })
    };
    let (left, right) = (volume_quad(0), volume_quad(SET_LOD_RIGHT));
    assert_set_lod_reaches_the_next_draw(&h, &left, &right, |lod| tex.set_lod(lod), "volume");
}

#[test]
fn render_lod_bias_keeps_the_base_level_under_the_scale() {
    // Under `render.scale` the sampler derives its LOD from the render grid:
    // at a half scale a quad drawn at one texel per presented pixel covers
    // half a texel per render pixel, so the implicit LOD is 1 and the sample
    // lands one level coarser than the presented size warrants. The default
    // `render.lodBias` adds `log2(scale)` to every sampled stage, so the
    // unbiased sample reads the base level again and the game's own bias
    // still lands where it says.
    //
    // Pins its own scale (a clean half, so the LOD is exactly 1) rather than
    // inheriting the run's: at the identity there is nothing to compensate,
    // and this has to fail in the ordinary `make test` if it regresses.
    let h = Harness::with_config("render.scale=0.5");
    let tex = mip_tinted_texture(&h);
    arm_mip_tinted(&h, &tex);

    let unbiased = sample_at_bias(&h, 0.0);
    let biased = sample_at_bias(&h, 2.0);

    assert_eq!(
        unbiased, MIP_TINTS[0],
        "the compensation cancels the render grid's LOD"
    );
    assert_eq!(
        biased, MIP_TINTS[2],
        "the game's +2 bias still lands two levels coarser"
    );
}

#[test]
fn render_lod_bias_off_leaves_the_mip_to_the_render_grid() {
    // With the key off the sampler follows the render grid: at a half scale
    // the unbiased sample reads level 1, which is what the game would get at
    // that resolution natively.
    let h = Harness::with_config("render.scale=0.5;render.lodBias=false");
    let tex = mip_tinted_texture(&h);
    arm_mip_tinted(&h, &tex);

    let unbiased = sample_at_bias(&h, 0.0);
    assert_eq!(
        unbiased, MIP_TINTS[1],
        "the render grid's LOD picks level 1"
    );
}

#[test]
fn mipmap_lod_bias_shifts_a_programmable_shader_sample() {
    // Same contract through a `ps_3_0` `texld`: the bias is sampler state, not
    // a fixed-function feature, so it reaches the programmable emitter too.
    let h = Harness::new();
    let tex = mip_tinted_texture(&h);
    arm_mip_tinted(&h, &tex);
    let ps = h.create_pixel_shader(&PS_SAMPLE_TEXTURE);
    assert_eq!(h.set_pixel_shader(&ps), 0, "SetPixelShader");

    let unbiased = sample_at_bias(&h, 0.0);
    let biased = sample_at_bias(&h, 3.0);

    assert_eq!(unbiased, MIP_TINTS[0], "no bias samples the base level");
    assert_eq!(
        biased, MIP_TINTS[3],
        "a +3 bias samples three levels coarser"
    );
    assert_eq!(h.clear_pixel_shader(), 0, "SetPixelShader(null)");
}

#[test]
fn texldb_adds_instruction_and_sampler_biases() {
    let h = Harness::new();
    let tex = mip_tinted_texture(&h);
    arm_mip_tinted(&h, &tex);
    let ps = h.create_pixel_shader(&PS_SAMPLE_TEXTURE_BIASED);
    assert_eq!(h.set_pixel_shader(&ps), 0, "SetPixelShader");

    assert_eq!(
        h.set_pixel_shader_constant_f(0, &[0.0, 0.0, 0.0, 0.0]),
        0,
        "instruction bias 0"
    );
    assert_eq!(sample_at_bias(&h, 0.0), MIP_TINTS[0], "0 + 0 selects mip 0");

    assert_eq!(
        h.set_pixel_shader_constant_f(0, &[2.0, 0.0, 0.0, 0.0]),
        0,
        "instruction bias 2"
    );
    assert_eq!(sample_at_bias(&h, 0.0), MIP_TINTS[2], "2 + 0 selects mip 2");
    assert_eq!(sample_at_bias(&h, 1.0), MIP_TINTS[3], "2 + 1 selects mip 3");

    assert_eq!(h.clear_pixel_shader(), 0, "SetPixelShader(null)");
}

/// Draw the mip-tinted quad through [`PS_SAMPLE_TEXTURE_LOD`] at `lod` and read it back.
fn sample_at_explicit_lod(h: &Harness, lod: f32) -> u32 {
    assert_eq!(
        h.set_pixel_shader_constant_f(0, &[lod, 0.0, 0.0, 0.0]),
        0,
        "explicit LOD {lod}"
    );
    let quad = texel_to_pixel_quad();
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    h.read_pixel(MIP_TEX_DIM / 2, MIP_TEX_DIM / 2)
}

/// Bind [`PS_SAMPLE_TEXTURE_LOD`] over the armed mip-tinted stage.
fn arm_explicit_lod_shader(h: &Harness) {
    let ps = h.create_pixel_shader(&PS_SAMPLE_TEXTURE_LOD);
    assert_eq!(h.set_pixel_shader(&ps), 0, "SetPixelShader");
}

#[test]
fn texldl_takes_max_mip_level_as_its_finest_level() {
    // `D3DSAMP_MAXMIPLEVEL` is the finest level any sample of the stage may
    // read, and it clamps an explicit LOD rather than shifting it. A Metal
    // sampler's LOD clamp does not reach a sample at an explicit level.
    let h = Harness::new();
    let tex = mip_tinted_texture(&h);
    arm_mip_tinted(&h, &tex);
    arm_explicit_lod_shader(&h);

    assert_eq!(
        sample_at_explicit_lod(&h, 1.0),
        MIP_TINTS[1],
        "texldl samples the level it names"
    );
    assert_eq!(h.set_sampler_state(0, D3DSAMP_MAXMIPLEVEL, 3), 0);
    assert_eq!(
        sample_at_explicit_lod(&h, 1.0),
        MIP_TINTS[3],
        "MAXMIPLEVEL 3 clamps an explicit LOD of 1"
    );
    assert_eq!(
        sample_at_explicit_lod(&h, 4.0),
        MIP_TINTS[4],
        "a coarser explicit LOD is kept, not shifted"
    );
    assert_eq!(h.clear_pixel_shader(), 0, "SetPixelShader(null)");
}

#[test]
fn texldl_counts_its_lod_from_the_texture_lod() {
    // `SetLOD` makes a level the texture's most detailed one, so an explicit
    // LOD counts from it; `MAXMIPLEVEL` still clamps the result.
    use mtld3d_types::D3DPOOL_MANAGED;

    let h = Harness::new();
    let tex = mip_tinted_texture_in(&h, D3DPOOL_MANAGED);
    arm_mip_tinted(&h, &tex);
    arm_explicit_lod_shader(&h);

    assert_eq!(tex.set_lod(2), 0, "SetLOD(2) returns the previous LOD");
    assert_eq!(
        sample_at_explicit_lod(&h, 0.0),
        MIP_TINTS[2],
        "LOD 0 reads the texture's most detailed level"
    );
    assert_eq!(
        sample_at_explicit_lod(&h, 1.0),
        MIP_TINTS[3],
        "LOD 1 reads the level below it"
    );
    assert_eq!(h.set_sampler_state(0, D3DSAMP_MAXMIPLEVEL, 4), 0);
    assert_eq!(
        sample_at_explicit_lod(&h, 1.0),
        MIP_TINTS[4],
        "MAXMIPLEVEL 4 clamps level 3"
    );
    assert_eq!(
        sample_at_explicit_lod(&h, 3.0),
        MIP_TINTS[5],
        "level 5 is past the clamp"
    );
    assert_eq!(tex.set_lod(0), 2, "SetLOD(0) restores the base level");
    assert_eq!(h.clear_pixel_shader(), 0, "SetPixelShader(null)");
}

#[test]
fn texldl_adds_the_sampler_lod_bias() {
    // `D3DSAMP_MIPMAPLODBIAS` shifts an explicit LOD as it does a computed one.
    let h = Harness::new();
    let tex = mip_tinted_texture(&h);
    arm_mip_tinted(&h, &tex);
    arm_explicit_lod_shader(&h);

    for (bias, lod, level) in [(1.0_f32, 1.0, 2), (-1.0, 3.0, 2), (2.0, 0.0, 2)] {
        assert_eq!(
            h.set_sampler_state(0, D3DSAMP_MIPMAPLODBIAS, bias.to_bits()),
            0
        );
        assert_eq!(
            sample_at_explicit_lod(&h, lod),
            MIP_TINTS[level],
            "bias {bias} on LOD {lod}"
        );
    }
    assert_eq!(h.set_sampler_state(0, D3DSAMP_MIPMAPLODBIAS, 0), 0);
    assert_eq!(h.clear_pixel_shader(), 0, "SetPixelShader(null)");
}

#[test]
fn texldl_takes_the_game_bias_and_not_the_render_scale_compensation() {
    // `render.lodBias` corrects a LOD the sampler computes on the reduced
    // render grid. An explicit LOD names a level outright, so it keeps the
    // game's bias and takes none of the compensation.
    let h = Harness::with_config("render.scale=0.5");
    let tex = mip_tinted_texture(&h);
    arm_mip_tinted(&h, &tex);
    arm_explicit_lod_shader(&h);

    assert_eq!(
        sample_at_explicit_lod(&h, 1.0),
        MIP_TINTS[1],
        "the scale's compensation leaves an explicit LOD alone"
    );
    assert_eq!(
        h.set_sampler_state(0, D3DSAMP_MIPMAPLODBIAS, 1.0_f32.to_bits()),
        0
    );
    assert_eq!(
        sample_at_explicit_lod(&h, 1.0),
        MIP_TINTS[2],
        "the game's +1 bias still lands"
    );
    assert_eq!(h.clear_pixel_shader(), 0, "SetPixelShader(null)");
}

/// [`texel_to_pixel_quad`] shrunk to `size` backbuffer pixels square.
///
/// `MIP_TEX_DIM` texels map onto `size` pixels on both axes, so the implicit
/// LOD is log2(`MIP_TEX_DIM` / `size`).
fn minified_quad(size: u32) -> [TexturedVertex; 6] {
    let scale = f32::from(u16::try_from(size).expect("size fits u16"))
        / f32::from(u16::try_from(MIP_TEX_DIM).expect("mip texture dim fits u16"));
    texel_to_pixel_quad().map(|v| TexturedVertex {
        x: (v.x + 1.0).mul_add(scale, -1.0),
        y: (v.y - 1.0).mul_add(scale, 1.0),
        ..v
    })
}

#[test]
fn without_mipmapping_the_texture_lod_is_the_only_level() {
    // With `D3DSAMP_MIPFILTER` NONE D3D9 samples the texture's most detailed
    // level whatever the footprint or the shader's LOD: a minified draw does
    // not reach a coarser level, and neither does `texldl`.
    use mtld3d_types::D3DPOOL_MANAGED;
    const SIZE: u32 = 8;

    let h = Harness::new();
    let tex = mip_tinted_texture_in(&h, D3DPOOL_MANAGED);
    arm_mip_tinted(&h, &tex);
    assert_eq!(h.set_sampler_state(0, D3DSAMP_MIPFILTER, D3DTEXF_NONE), 0);
    assert_eq!(tex.set_lod(2), 0, "SetLOD(2) returns the previous LOD");

    let quad = minified_quad(SIZE);
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
    });
    assert_eq!(
        h.read_pixel(SIZE / 2, SIZE / 2),
        MIP_TINTS[2],
        "a draw minified to level 3 samples the LOD level"
    );

    arm_explicit_lod_shader(&h);
    for lod in [0.0, 4.0] {
        assert_eq!(
            sample_at_explicit_lod(&h, lod),
            MIP_TINTS[2],
            "texldl at LOD {lod} samples the LOD level"
        );
    }
    assert_eq!(tex.set_lod(0), 2, "SetLOD(0) restores the base level");
    assert_eq!(h.clear_pixel_shader(), 0, "SetPixelShader(null)");
}

/// `vs_3_0` fetching the mip-tinted texture at the explicit LOD in `c0.x`.
///
/// `dcl_position v0; dcl_2d s0; dcl_position o0; dcl_color0 o1;
/// def c4, 0.5, 0.5, 0, 0; mov r1, c4; mov r1.w, c0.x; texldl r0, r1, s0;
/// mov o0, v0; mov o1, r0;` The fetched texel becomes the vertex colour.
#[rustfmt::skip]
const VS_FETCH_AT_LOD: [u32; 36] = [
    0xFFFE_0300,                                        // vs_3_0
    0x0200_001F, 0x8000_0000, 0x900F_0000,              // dcl_position v0
    0x0200_001F, 0x9000_0000, 0xA00F_0800,              // dcl_2d s0
    0x0200_001F, 0x8000_0000, 0xE00F_0000,              // dcl_position o0
    0x0200_001F, 0x8000_000A, 0xE00F_0001,              // dcl_color0 o1
    0x0500_0051, 0xA00F_0004,                           // def c4,
    0x3F00_0000, 0x3F00_0000, 0x0000_0000, 0x0000_0000, //   0.5, 0.5, 0, 0
    0x0200_0001, 0x800F_0001, 0xA0E4_0004,              // mov r1, c4
    0x0200_0001, 0x8008_0001, 0xA000_0000,              // mov r1.w, c0.x
    0x0300_005F, 0x800F_0000, 0x80E4_0001, 0xA0E4_0800, // texldl r0, r1, s0
    0x0200_0001, 0xE00F_0000, 0x90E4_0000,              // mov o0, v0
    0x0200_0001, 0xE00F_0001, 0x80E4_0000,              // mov o1, r0
    0x0000_FFFF,                                        // end
];

/// Bind `tex` to vertex sampler 0 with point filtering on every level, under [`VS_FETCH_AT_LOD`].
fn arm_vertex_fetch_at_lod(h: &Harness, tex: &Texture<'_>) {
    use mtld3d_types::D3DVERTEXTEXTURESAMPLER0;

    assert_eq!(
        h.set_texture(D3DVERTEXTEXTURESAMPLER0, tex),
        0,
        "SetTexture(257)"
    );
    for (state, value) in [
        (D3DSAMP_MINFILTER, D3DTEXF_POINT),
        (D3DSAMP_MAGFILTER, D3DTEXF_POINT),
        (D3DSAMP_MIPFILTER, D3DTEXF_POINT),
        (D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP),
        (D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP),
    ] {
        assert_eq!(
            h.set_sampler_state(D3DVERTEXTEXTURESAMPLER0, state, value),
            0
        );
    }
    let vs = h.create_vertex_shader(&VS_FETCH_AT_LOD);
    let ps = h.create_pixel_shader(&PS_COLOR_PASSTHROUGH);
    assert_eq!(h.set_vertex_shader(&vs), 0, "SetVertexShader");
    assert_eq!(h.set_pixel_shader(&ps), 0, "SetPixelShader");
    assert_eq!(h.set_fvf(D3DFVF_XYZ), 0, "SetFVF");
}

/// Draw a triangle whose colour [`VS_FETCH_AT_LOD`] fetches at `lod`, and read it back.
fn vertex_fetch_at_lod(h: &Harness, lod: f32) -> u32 {
    assert_eq!(
        h.set_vertex_shader_constant_f(0, &[lod, 0.0, 0.0, 0.0]),
        0,
        "explicit LOD {lod}"
    );
    let tri = centered_triangle();
    h.render_once(BLACK, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), 0);
    });
    h.read_pixel(320, 280)
}

/// Undo [`arm_vertex_fetch_at_lod`]'s bindings.
fn disarm_vertex_fetch(h: &Harness) {
    assert_eq!(h.clear_vertex_shader(), 0, "SetVertexShader(null)");
    assert_eq!(h.clear_pixel_shader(), 0, "SetPixelShader(null)");
    assert_eq!(
        h.clear_texture(mtld3d_types::D3DVERTEXTEXTURESAMPLER0),
        0,
        "SetTexture(257, null)"
    );
}

#[test]
fn vertex_texldl_takes_max_mip_level_as_its_finest_level() {
    // A vertex sampler's `D3DSAMP_MAXMIPLEVEL` clamps the level a vertex
    // `texldl` names, as a pixel sampler's does.
    use mtld3d_types::D3DVERTEXTEXTURESAMPLER0;

    let h = Harness::new();
    let tex = mip_tinted_texture(&h);
    arm_vertex_fetch_at_lod(&h, &tex);

    assert_eq!(
        vertex_fetch_at_lod(&h, 1.0),
        MIP_TINTS[1],
        "texldl samples the level it names"
    );
    assert_eq!(
        h.set_sampler_state(D3DVERTEXTEXTURESAMPLER0, D3DSAMP_MAXMIPLEVEL, 3),
        0
    );
    assert_eq!(
        vertex_fetch_at_lod(&h, 1.0),
        MIP_TINTS[3],
        "MAXMIPLEVEL 3 clamps an explicit LOD of 1"
    );
    assert_eq!(
        vertex_fetch_at_lod(&h, 4.0),
        MIP_TINTS[4],
        "a coarser explicit LOD is kept, not shifted"
    );
    disarm_vertex_fetch(&h);
}

#[test]
fn vertex_texldl_counts_its_lod_from_the_texture_lod() {
    // `SetLOD` on a texture bound to a vertex sampler makes that level the
    // most detailed one, whether it was set before the bind or after it, and
    // binding a texture without a LOD drops it again.
    use mtld3d_types::{D3DPOOL_MANAGED, D3DVERTEXTEXTURESAMPLER0};

    let h = Harness::new();
    let tex = mip_tinted_texture_in(&h, D3DPOOL_MANAGED);
    assert_eq!(tex.set_lod(2), 0, "SetLOD(2) returns the previous LOD");
    arm_vertex_fetch_at_lod(&h, &tex);

    assert_eq!(
        vertex_fetch_at_lod(&h, 0.0),
        MIP_TINTS[2],
        "LOD 0 reads the texture's most detailed level"
    );
    assert_eq!(
        vertex_fetch_at_lod(&h, 1.0),
        MIP_TINTS[3],
        "LOD 1 reads the level below it"
    );
    assert_eq!(tex.set_lod(1), 2, "SetLOD(1) on the bound texture");
    assert_eq!(
        vertex_fetch_at_lod(&h, 1.0),
        MIP_TINTS[2],
        "a SetLOD after the bind reaches the next draw"
    );
    assert_eq!(
        h.set_sampler_state(D3DVERTEXTEXTURESAMPLER0, D3DSAMP_MAXMIPLEVEL, 4),
        0
    );
    assert_eq!(
        vertex_fetch_at_lod(&h, 1.0),
        MIP_TINTS[4],
        "MAXMIPLEVEL 4 clamps level 2"
    );
    assert_eq!(
        h.set_sampler_state(D3DVERTEXTEXTURESAMPLER0, D3DSAMP_MAXMIPLEVEL, 0),
        0
    );

    let plain = mip_tinted_texture(&h);
    assert_eq!(
        h.set_texture(D3DVERTEXTEXTURESAMPLER0, &plain),
        0,
        "bind a texture without a LOD"
    );
    assert_eq!(
        vertex_fetch_at_lod(&h, 1.0),
        MIP_TINTS[1],
        "the new texture counts from its level 0"
    );
    assert_eq!(tex.set_lod(0), 1, "SetLOD(0) restores the base level");
    disarm_vertex_fetch(&h);
}

#[test]
fn vertex_texldl_adds_the_sampler_lod_bias() {
    // `D3DSAMP_MIPMAPLODBIAS` on a vertex sampler shifts the level a vertex
    // `texldl` names.
    use mtld3d_types::D3DVERTEXTEXTURESAMPLER0;

    let h = Harness::new();
    let tex = mip_tinted_texture(&h);
    arm_vertex_fetch_at_lod(&h, &tex);

    for (bias, lod, level) in [(1.0_f32, 1.0, 2), (-1.0, 3.0, 2), (2.0, 0.0, 2)] {
        assert_eq!(
            h.set_sampler_state(
                D3DVERTEXTEXTURESAMPLER0,
                D3DSAMP_MIPMAPLODBIAS,
                bias.to_bits()
            ),
            0
        );
        assert_eq!(
            vertex_fetch_at_lod(&h, lod),
            MIP_TINTS[level],
            "bias {bias} on LOD {lod}"
        );
    }
    assert_eq!(
        h.set_sampler_state(D3DVERTEXTEXTURESAMPLER0, D3DSAMP_MIPMAPLODBIAS, 0),
        0
    );
    assert_eq!(
        vertex_fetch_at_lod(&h, 1.0),
        MIP_TINTS[1],
        "no bias leaves the level where texldl put it"
    );
    disarm_vertex_fetch(&h);
}

#[test]
fn vertex_texldl_without_mipmapping_samples_the_texture_lod() {
    // With the vertex sampler's `D3DSAMP_MIPFILTER` NONE, D3D9 samples the
    // texture's most detailed level whatever LOD the shader names.
    use mtld3d_types::{D3DPOOL_MANAGED, D3DVERTEXTEXTURESAMPLER0};

    let h = Harness::new();
    let tex = mip_tinted_texture_in(&h, D3DPOOL_MANAGED);
    arm_vertex_fetch_at_lod(&h, &tex);
    assert_eq!(
        h.set_sampler_state(D3DVERTEXTEXTURESAMPLER0, D3DSAMP_MIPFILTER, D3DTEXF_NONE),
        0
    );
    assert_eq!(tex.set_lod(2), 0, "SetLOD(2) returns the previous LOD");
    for lod in [0.0, 4.0] {
        assert_eq!(
            vertex_fetch_at_lod(&h, lod),
            MIP_TINTS[2],
            "texldl at LOD {lod} samples the LOD level"
        );
    }
    assert_eq!(tex.set_lod(0), 2, "SetLOD(0) restores the base level");
    disarm_vertex_fetch(&h);
}

#[test]
fn two_vertex_texldl_shaders_in_one_frame_each_run_their_own_function() {
    // Two different `texldl` vertex shaders under a vertex sampler state that
    // moves the level (a +1 bias) each compile their own function keyed for
    // the vertex LOD table. Drawn back to back in one frame, the second draw
    // must run the second shader: it reads its LOD from `c1.x`, the first
    // from `c0.x`, so each half of the target shows a different level.
    use mtld3d_tests::PosVertex;
    use mtld3d_types::D3DVERTEXTEXTURESAMPLER0;

    let h = Harness::new();
    let tex = mip_tinted_texture(&h);
    arm_vertex_fetch_at_lod(&h, &tex);
    assert_eq!(
        h.set_sampler_state(
            D3DVERTEXTEXTURESAMPLER0,
            D3DSAMP_MIPMAPLODBIAS,
            1.0_f32.to_bits()
        ),
        0
    );
    let mut from_c1 = VS_FETCH_AT_LOD;
    // `mov r1.w, c0.x` becomes `mov r1.w, c1.x`.
    from_c1[24] = 0xA000_0001;
    let first = h.create_vertex_shader(&VS_FETCH_AT_LOD);
    let second = h.create_vertex_shader(&from_c1);
    assert_eq!(
        h.set_vertex_shader_constant_f(0, &[0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]),
        0,
        "c0.x = 0, c1.x = 2"
    );
    let triangle = |dx: f32| {
        centered_triangle().map(|v| PosVertex {
            x: v.x.mul_add(0.5, dx),
            ..v
        })
    };
    let (left, right) = (triangle(-0.5), triangle(0.5));
    // The first frame builds both functions; the second draws both from
    // libraries that are already built, the path that answers a draw from
    // the previous draw's.
    for _ in 0..2 {
        h.render_once(BLACK, |d| {
            assert_eq!(d.set_vertex_shader(&first), 0, "first VS");
            assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &left), 0);
            assert_eq!(d.set_vertex_shader(&second), 0, "second VS");
            assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &right), 0);
        });
    }
    assert_eq!(
        h.read_pixel(160, 260),
        MIP_TINTS[1],
        "the first shader: LOD 0 plus the bias"
    );
    assert_eq!(
        h.read_pixel(480, 260),
        MIP_TINTS[3],
        "the second shader: LOD 2 plus the bias"
    );
    assert_eq!(
        h.set_sampler_state(D3DVERTEXTEXTURESAMPLER0, D3DSAMP_MIPMAPLODBIAS, 0),
        0
    );
    disarm_vertex_fetch(&h);
}

/// Position, diffuse and one four-component texture coordinate.
///
/// The FVF is `D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1 |
/// D3DFVF_TEXCOORDSIZE4(0)`, the shape a projective shadow-map lookup takes.
#[repr(C)]
struct ProjectiveVertex {
    x: f32,
    y: f32,
    z: f32,
    color: u32,
    coord: [f32; 4],
}

/// A projected fixed-function shadow-map stage compares `z / w` against the stored depth.
///
/// The D24S8 texture holds depth 0.5 everywhere. Each half of the target
/// draws the coordinate `(0.5, 0.5, r, 1)` scaled by `w = 4` through
/// `D3DTTFF_COUNT4 | D3DTTFF_PROJECTED` and an identity texture matrix, so
/// the comparison reads the reference `r`: 0.25 passes (white) on the left
/// and 0.75 fails (black) on the right. An undivided reference reads 1.0 and
/// 3.0 and fails on both halves.
#[test]
fn projected_shadow_map_lookup_divides_the_reference_by_w() {
    use mtld3d_types::{
        D3DFMT_D24S8, D3DPOOL_DEFAULT, D3DRS_LIGHTING, D3DRS_ZENABLE, D3DTS_TEXTURE0,
        D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_COUNT4, D3DTTFF_PROJECTED, D3DUSAGE_DYNAMIC,
    };
    const TEXCOORDSIZE4_0: u32 = 2 << 16;
    const IDENTITY: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let h = Harness::new();
    let depth = h.create_texture(4, 4, 1, D3DUSAGE_DYNAMIC, D3DFMT_D24S8, D3DPOOL_DEFAULT);
    depth
        .lock_rect(0, 0)
        .write_u32_rect(4, 4, &[0x8000_0000; 16]);
    assert_eq!(h.set_render_state(D3DRS_ZENABLE, 0), 0);
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0);
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1 | TEXCOORDSIZE4_0),
        0
    );
    h.select_texture_stage(0);
    assert_eq!(h.set_texture(0, &depth), 0);
    for (state, value) in [
        (D3DSAMP_MINFILTER, D3DTEXF_POINT),
        (D3DSAMP_MAGFILTER, D3DTEXF_POINT),
        (D3DSAMP_MIPFILTER, D3DTEXF_POINT),
    ] {
        assert_eq!(h.set_sampler_state(0, state, value), 0);
    }
    assert_eq!(h.set_transform(D3DTS_TEXTURE0, &IDENTITY), 0);
    assert_eq!(
        h.set_texture_stage_state(
            0,
            D3DTSS_TEXTURETRANSFORMFLAGS,
            D3DTTFF_COUNT4 | D3DTTFF_PROJECTED
        ),
        0
    );
    let quad = |left: f32, right: f32, reference: f32| {
        let v = |x, y| ProjectiveVertex {
            x,
            y,
            z: 0.5,
            color: 0xFFFF_FFFF,
            coord: [2.0, 2.0, reference * 4.0, 4.0],
        };
        [
            v(left, 1.0),
            v(right, 1.0),
            v(left, -1.0),
            v(right, 1.0),
            v(right, -1.0),
            v(left, -1.0),
        ]
    };
    h.render_once(YELLOW, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad(-1.0, 0.0, 0.25)),
            0
        );
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad(0.0, 1.0, 0.75)),
            0
        );
    });
    assert_pixel_eq(
        h.read_pixel(160, 240),
        0xFFFF_FFFF,
        "reference 0.25 after the divide passes against 0.5",
    );
    assert_pixel_eq(
        h.read_pixel(480, 240),
        0x0000_0000,
        "reference 0.75 after the divide fails against 0.5",
    );
}

/// A shadow-map stage samples the level `D3DSAMP_MAXMIPLEVEL` names.
///
/// A depth sample pins its level, since a shadow map's derivatives are not
/// reliable, and Metal applies no sampler clamp to a pinned level, so the
/// stage's finest level reaches the sample in the shader. The two-level D24S8
/// texture holds depth 0.25 in level 0 and 0.75 in level 1, and the reference
/// 0.5 fails against the first and passes against the second.
#[test]
fn shadow_map_lookup_samples_the_max_mip_level() {
    use mtld3d_types::{
        D3DFMT_D24S8, D3DPOOL_DEFAULT, D3DRS_LIGHTING, D3DRS_ZENABLE, D3DTS_TEXTURE0,
        D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_COUNT4, D3DTTFF_PROJECTED, D3DUSAGE_DYNAMIC,
    };
    const TEXCOORDSIZE4_0: u32 = 2 << 16;
    const IDENTITY: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let h = Harness::new();
    let depth = h.create_texture(4, 4, 2, D3DUSAGE_DYNAMIC, D3DFMT_D24S8, D3DPOOL_DEFAULT);
    depth
        .lock_rect(0, 0)
        .write_u32_rect(4, 4, &[0x4000_0000; 16]);
    depth
        .lock_rect(1, 0)
        .write_u32_rect(2, 2, &[0xC000_0000; 4]);
    assert_eq!(h.set_render_state(D3DRS_ZENABLE, 0), 0);
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0);
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1 | TEXCOORDSIZE4_0),
        0
    );
    h.select_texture_stage(0);
    assert_eq!(h.set_texture(0, &depth), 0);
    for (state, value) in [
        (D3DSAMP_MINFILTER, D3DTEXF_POINT),
        (D3DSAMP_MAGFILTER, D3DTEXF_POINT),
        (D3DSAMP_MIPFILTER, D3DTEXF_POINT),
    ] {
        assert_eq!(h.set_sampler_state(0, state, value), 0);
    }
    assert_eq!(h.set_transform(D3DTS_TEXTURE0, &IDENTITY), 0);
    assert_eq!(
        h.set_texture_stage_state(
            0,
            D3DTSS_TEXTURETRANSFORMFLAGS,
            D3DTTFF_COUNT4 | D3DTTFF_PROJECTED
        ),
        0
    );
    let v = |x, y| ProjectiveVertex {
        x,
        y,
        z: 0.5,
        color: 0xFFFF_FFFF,
        coord: [0.5, 0.5, 0.5, 1.0],
    };
    let quad = [
        v(-1.0, 1.0),
        v(1.0, 1.0),
        v(-1.0, -1.0),
        v(1.0, 1.0),
        v(1.0, -1.0),
        v(-1.0, -1.0),
    ];
    let sample = || {
        h.render_once(YELLOW, |d| {
            assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0);
        });
        h.read_pixel(320, 240)
    };
    assert_pixel_eq(
        sample(),
        0x0000_0000,
        "level 0 holds 0.25, which the reference 0.5 fails against",
    );
    assert_eq!(h.set_sampler_state(0, D3DSAMP_MAXMIPLEVEL, 1), 0);
    assert_pixel_eq(
        sample(),
        0xFFFF_FFFF,
        "MAXMIPLEVEL 1 samples level 1, which holds 0.75",
    );
}
