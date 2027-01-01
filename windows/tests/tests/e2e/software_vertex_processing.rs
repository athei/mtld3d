//! Software and mixed vertex processing devices: the 8192-row vertex float constant file.
//!
//! A software or mixed device accepts a vertex shader that reads past `c255`,
//! takes constant writes up to `c8191` and draws with them; a hardware device
//! keeps refusing both. `SetSoftwareVertexProcessing` switches only a mixed
//! device, and the mode it selects is what `MaxVertexShaderConst` reports.

use mtld3d_tests::{Harness, HarnessConfig};
use mtld3d_types::{
    D3D_OK, D3DCREATE_HARDWARE_VERTEXPROCESSING, D3DCREATE_MIXED_VERTEXPROCESSING,
    D3DCREATE_SOFTWARE_VERTEXPROCESSING, D3DERR_INVALIDCALL, D3DFVF_XYZ, D3DPT_TRIANGLELIST,
    D3DSBT_PIXELSTATE, D3DSBT_VERTEXSTATE,
};

use super::shaders::centered_triangle;

/// The register past `c255` the shaders below read, so a draw binds 301 rows (4816 bytes).
const HIGH_ROW: u32 = 300;

/// `vs_3_0 { dcl_position v0; dcl_position o0; dcl_color o1; mov o0, v0; mov o1, c300; }`
const VS3_READS_C300: [u32; 17] = [
    0xFFFE_0300,
    0x0200_001F,
    0x8000_0000,
    0x900F_0000,
    0x0200_001F,
    0x8000_0000,
    0xE00F_0000,
    0x0200_001F,
    0x8000_000A,
    0xE00F_0001,
    0x0200_0001,
    0xE00F_0000,
    0x90E4_0000,
    0x0200_0001,
    0xE00F_0001,
    0xA0E4_0000 | HIGH_ROW,
    0x0000_FFFF,
];

/// `ps_3_0 { dcl_color v0; mov oC0, v0; }`
const PS3_PASSES_COLOR: [u32; 8] = [
    0xFFFF_0300,
    0x0200_001F,
    0x8000_000A,
    0x900F_0000,
    0x0200_0001,
    0x800F_0800,
    0x90E4_0000,
    0x0000_FFFF,
];

const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];

fn harness(behavior_flags: u32) -> Harness {
    Harness::create(&HarnessConfig {
        behavior_flags,
        ..HarnessConfig::default()
    })
}

/// Draw the centred triangle with `c300` set to `color` and read its centre back.
fn draw_with_high_row(h: &Harness, color: [f32; 4]) -> u32 {
    assert_eq!(
        h.set_vertex_shader_constant_f(HIGH_ROW, &color),
        D3D_OK,
        "SetVertexShaderConstantF(c300)"
    );
    draw_and_read(h)
}

/// Draw the centred triangle with the constants as they stand and read its centre back.
fn draw_and_read(h: &Harness) -> u32 {
    let tri = centered_triangle();
    h.render_once(0xFF00_00FF, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), D3D_OK);
    });
    h.read_pixel(320, 280)
}

#[test]
fn a_software_device_draws_with_a_constant_past_c255() {
    let h = harness(D3DCREATE_SOFTWARE_VERTEXPROCESSING);
    let vs = h
        .try_create_vertex_shader(&VS3_READS_C300)
        .expect("a software device accepts a vs_3_0 reading c300");
    let ps = h.create_pixel_shader(&PS3_PASSES_COLOR);
    assert_eq!(h.set_vertex_shader(&vs), D3D_OK);
    assert_eq!(h.set_pixel_shader(&ps), D3D_OK);
    assert_eq!(h.set_fvf(D3DFVF_XYZ), D3D_OK);
    assert_eq!(
        draw_with_high_row(&h, GREEN),
        0xFF00_FF00,
        "c300 green reaches the draw"
    );
    // A changed row past c255 binds again: the draw follows it.
    assert_eq!(
        draw_with_high_row(&h, RED),
        0xFFFF_0000,
        "c300 red reaches the next draw"
    );
    assert_eq!(h.clear_vertex_shader(), D3D_OK);
    assert_eq!(h.clear_pixel_shader(), D3D_OK);
}

/// [`VS3_READS_C300`] with another constant.
///
/// The number has eleven bits; each 2048 constants past `c2047` have a
/// register type of their own, 11 to 13.
fn reading_row(row: u32) -> [u32; 17] {
    let kind = match row / 2048 {
        0 => 2,
        file => 10 + file,
    };
    let mut shader = VS3_READS_C300;
    shader[15] = 0x80E4_0000 | ((kind & 7) << 28) | ((kind >> 3) << 11) | (row % 2048);
    shader
}

#[test]
fn a_software_device_draws_with_every_register_type_of_a_constant() {
    let h = harness(D3DCREATE_SOFTWARE_VERTEXPROCESSING);
    let ps = h.create_pixel_shader(&PS3_PASSES_COLOR);
    assert_eq!(h.set_pixel_shader(&ps), D3D_OK);
    assert_eq!(h.set_fvf(D3DFVF_XYZ), D3D_OK);
    for row in [2047, 2048, 4095, 4096, 6143, 6144, 8191] {
        let vs = h
            .try_create_vertex_shader(&reading_row(row))
            .unwrap_or_else(|hr| panic!("a vs_3_0 reading c{row}: {hr:#x}"));
        assert_eq!(h.set_vertex_shader(&vs), D3D_OK);
        assert_eq!(h.set_vertex_shader_constant_f(row, &GREEN), D3D_OK);
        assert_eq!(draw_and_read(&h), 0xFF00_FF00, "c{row} reaches the draw");
        assert_eq!(h.set_vertex_shader_constant_f(row, &RED), D3D_OK);
        assert_eq!(draw_and_read(&h), 0xFFFF_0000, "c{row} changes the draw");
        assert_eq!(h.clear_vertex_shader(), D3D_OK);
    }
    assert_eq!(h.clear_pixel_shader(), D3D_OK);

    let hardware = harness(D3DCREATE_HARDWARE_VERTEXPROCESSING);
    assert_eq!(
        hardware.try_create_vertex_shader(&reading_row(2048)).err(),
        Some(D3DERR_INVALIDCALL),
        "a hardware device's file stops at c255"
    );
}

#[test]
fn a_hardware_device_refuses_a_shader_and_a_write_past_c255() {
    let h = harness(D3DCREATE_HARDWARE_VERTEXPROCESSING);
    assert_eq!(
        h.try_create_vertex_shader(&VS3_READS_C300).err(),
        Some(D3DERR_INVALIDCALL),
        "a hardware device's file stops at c255"
    );
    assert_eq!(
        h.set_vertex_shader_constant_f(HIGH_ROW, &GREEN),
        D3DERR_INVALIDCALL
    );
    assert_eq!(h.created_device_caps().max_vertex_shader_const, 256);
    assert!(!h.software_vertex_processing());
    assert_eq!(h.set_software_vertex_processing(true), D3DERR_INVALIDCALL);
    assert_eq!(h.set_software_vertex_processing(false), D3D_OK);
}

#[test]
fn a_software_device_reports_and_round_trips_its_8192_row_file() {
    let h = harness(D3DCREATE_SOFTWARE_VERTEXPROCESSING);
    assert_eq!(h.created_device_caps().max_vertex_shader_const, 8192);
    assert_eq!(
        h.device_caps().max_vertex_shader_const,
        256,
        "the adapter's caps keep the hardware file"
    );
    assert!(h.software_vertex_processing());
    assert_eq!(h.set_software_vertex_processing(false), D3DERR_INVALIDCALL);
    assert_eq!(h.set_software_vertex_processing(true), D3D_OK);

    let one = [0.0_f32; 4];
    assert_eq!(h.set_vertex_shader_constant_f(8191, &one), D3D_OK);
    assert_eq!(
        h.set_vertex_shader_constant_f(8192, &one),
        D3DERR_INVALIDCALL
    );
    assert_eq!(
        h.set_vertex_shader_constant_f(8190, &[0.0; 16]),
        D3DERR_INVALIDCALL,
        "a window running past c8191"
    );

    // A window across c255 and c256 lands in both halves of the file.
    let window: Vec<f32> = (0..24_u8).map(f32::from).collect();
    assert_eq!(h.set_vertex_shader_constant_f(253, &window), D3D_OK);
    let (hr, read) = h.get_vertex_shader_constant_f(253, 6);
    assert_eq!(hr, D3D_OK);
    assert_eq!(read, window);
    let (hr, read) = h.get_vertex_shader_constant_f(256, 3);
    assert_eq!(hr, D3D_OK);
    assert_eq!(read, window[12..]);
    let (hr, _) = h.get_vertex_shader_constant_f(8191, 2);
    assert_eq!(hr, D3DERR_INVALIDCALL);
}

#[test]
fn a_mixed_device_keeps_the_software_file_in_both_modes() {
    let h = harness(D3DCREATE_MIXED_VERTEXPROCESSING);
    assert!(
        !h.software_vertex_processing(),
        "a mixed device starts in hardware mode"
    );
    assert_eq!(h.created_device_caps().max_vertex_shader_const, 256);
    assert_eq!(h.set_vertex_shader_constant_f(8191, &GREEN), D3D_OK);
    let vs = h
        .try_create_vertex_shader(&VS3_READS_C300)
        .expect("a mixed device in hardware mode accepts a shader reading c300");
    drop(vs);

    assert_eq!(h.set_software_vertex_processing(true), D3D_OK);
    assert!(h.software_vertex_processing());
    assert_eq!(h.created_device_caps().max_vertex_shader_const, 8192);
    assert_eq!(h.set_software_vertex_processing(false), D3D_OK);
    assert!(!h.software_vertex_processing());
    assert_eq!(h.created_device_caps().max_vertex_shader_const, 256);
}

#[test]
fn a_vertex_state_block_restores_rows_past_c255() {
    let h = harness(D3DCREATE_SOFTWARE_VERTEXPROCESSING);
    let vs = h
        .try_create_vertex_shader(&VS3_READS_C300)
        .expect("a software device accepts a vs_3_0 reading c300");
    let ps = h.create_pixel_shader(&PS3_PASSES_COLOR);
    assert_eq!(h.set_vertex_shader(&vs), D3D_OK);
    assert_eq!(h.set_pixel_shader(&ps), D3D_OK);
    assert_eq!(h.set_fvf(D3DFVF_XYZ), D3D_OK);

    assert_eq!(h.set_vertex_shader_constant_f(HIGH_ROW, &GREEN), D3D_OK);
    let snapshot = h.create_state_block(D3DSBT_VERTEXSTATE);
    let pixel_only = h.create_state_block(D3DSBT_PIXELSTATE);
    assert_eq!(h.set_vertex_shader_constant_f(HIGH_ROW, &RED), D3D_OK);
    // A pixel-state block holds no vertex constants, so c300 stays red.
    assert_eq!(pixel_only.apply(), D3D_OK);
    assert_eq!(draw_and_read(&h), 0xFFFF_0000, "a pixel block leaves c300");
    assert_eq!(snapshot.apply(), D3D_OK);
    let (hr, read) = h.get_vertex_shader_constant_f(HIGH_ROW, 1);
    assert_eq!(hr, D3D_OK);
    assert_eq!(read, GREEN);
    // The restored row reaches the draw, not only the getter.
    assert_eq!(draw_and_read(&h), 0xFF00_FF00, "the snapshot's c300 draws");

    assert_eq!(h.begin_state_block(), D3D_OK);
    assert_eq!(h.set_vertex_shader_constant_f(HIGH_ROW, &RED), D3D_OK);
    let recorded = h.end_state_block();
    assert_eq!(h.set_vertex_shader_constant_f(HIGH_ROW, &GREEN), D3D_OK);
    assert_eq!(recorded.apply(), D3D_OK);
    let (_, read) = h.get_vertex_shader_constant_f(HIGH_ROW, 1);
    assert_eq!(read, RED, "the recorded write past c255 replays");
    assert_eq!(draw_and_read(&h), 0xFFFF_0000, "the recorded c300 draws");
    assert_eq!(h.set_vertex_shader_constant_f(HIGH_ROW, &GREEN), D3D_OK);
    assert_eq!(recorded.capture(), D3D_OK);
    assert_eq!(h.set_vertex_shader_constant_f(HIGH_ROW, &RED), D3D_OK);
    assert_eq!(recorded.apply(), D3D_OK);
    let (_, read) = h.get_vertex_shader_constant_f(HIGH_ROW, 1);
    assert_eq!(read, GREEN, "Capture refreshes the recorded row past c255");
}
