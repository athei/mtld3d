//! Float constants at a relative index (`c[a0.x + n]`, `c[aL + n]`).
//!
//! The row is known only when the shader runs. A row the application set to
//! zero, or never, reads zero there, and so does an index outside the file.
//!
//! Every draw covers a cell of its own and gets new constants for both stages.
//! The pixel constants are ones: what lies behind the constants of a draw is
//! no zero then, so a read past them shows.

use mtld3d_tests::{Harness, HarnessConfig, TexturedVertex};
use mtld3d_types::{
    D3D_OK, D3DCREATE_HARDWARE_VERTEXPROCESSING, D3DCREATE_SOFTWARE_VERTEXPROCESSING,
    D3DFMT_X8R8G8B8, D3DFVF_DIFFUSE, D3DFVF_TEX1, D3DFVF_XYZ, D3DPT_TRIANGLELIST,
    D3DSBT_VERTEXSTATE,
};

/// `vs_3_0` whose colour is the constant `c[a0.x]`, with `a0.x` from the texture coordinate.
///
/// `dcl_position v0; dcl_texcoord v1; dcl_position o0; dcl_color0 o1;
/// mov o0, v0; mova a0, v1; mov o1, c[a0.x + 2];`
#[rustfmt::skip]
const VS_RELATIVE: [u32; 24] = [
    0xFFFE_0300,                                        // vs_3_0
    0x0200_001F, 0x8000_0000, 0x900F_0000,              // dcl_position v0
    0x0200_001F, 0x8000_0005, 0x900F_0001,              // dcl_texcoord v1
    0x0200_001F, 0x8000_0000, 0xE00F_0000,              // dcl_position o0
    0x0200_001F, 0x8000_000A, 0xE00F_0001,              // dcl_color0 o1
    0x0200_0001, 0xE00F_0000, 0x90E4_0000,              // mov o0, v0
    0x0200_002E, 0xB00F_0000, 0x90E4_0001,              // mova a0, v1
    0x0300_0001, 0xE00F_0001, 0xA0E4_2002, 0xB000_0000, // mov o1, c[a0.x + 2]
    0x0000_FFFF,                                        // end
];

/// What [`VS_RELATIVE`] adds to its index.
const BASE: f32 = 2.0;

/// `def c4, 0, 0, 1, 1`, blue.
const DEF_C4_BLUE: [u32; 6] = [0x0500_0051, 0xA00F_0004, 0, 0, 0x3F80_0000, 0x3F80_0000];

/// [`VS_RELATIVE`] with the constant `c3` for its colour.
#[rustfmt::skip]
const VS_FIXED: [u32; 17] = [
    0xFFFE_0300,                           // vs_3_0
    0x0200_001F, 0x8000_0000, 0x900F_0000, // dcl_position v0
    0x0200_001F, 0x8000_0000, 0xE00F_0000, // dcl_position o0
    0x0200_001F, 0x8000_000A, 0xE00F_0001, // dcl_color0 o1
    0x0200_0001, 0xE00F_0000, 0x90E4_0000, // mov o0, v0
    0x0200_0001, 0xE00F_0001, 0xA0E4_0003, // mov o1, c3
    0x0000_FFFF,                           // end
];

/// `ps_3_0` that returns the colour of the vertices and binds every pixel constant.
///
/// `dcl_color0 v0; defi i0, 1, 18, 1, 0; loop aL, i0; mov r0, c[aL + 2]; endloop; mov oC0, v0`
#[rustfmt::skip]
const PS_COLOR: [u32; 22] = [
    0xFFFF_0300,                                        // ps_3_0
    0x0200_001F, 0x8000_000A, 0x900F_0000,              // dcl_color0 v0
    0x0500_0030, 0xF00F_0000, 1, 18, 1, 0,              // defi i0, 1, 18, 1, 0
    0x0200_001B, 0xF0E4_0800, 0xF0E4_0000,              // loop aL, i0
    0x0300_0001, 0x800F_0000, 0xA0E4_2002, 0xF000_0800, // mov r0, c[aL + 2]
    0x0000_001D,                                        // endloop
    0x0200_0001, 0x800F_0800, 0x90E4_0000,              // mov oC0, v0
    0x0000_FFFF,                                        // end
];

/// `ps_3_0` that returns the constant `c[aL + 2]` in a loop of one round that starts at `first`.
///
/// `defi i0, 1, first, 1, 0; loop aL, i0; mov r0, c[aL + 2]; endloop; mov oC0, r0`
#[rustfmt::skip]
const fn ps_relative(first: u32) -> [u32; 19] {
    [
        0xFFFF_0300,                                        // ps_3_0
        0x0500_0030, 0xF00F_0000, 1, first, 1, 0,           // defi i0, 1, first, 1, 0
        0x0200_001B, 0xF0E4_0800, 0xF0E4_0000,              // loop aL, i0
        0x0300_0001, 0x800F_0000, 0xA0E4_2002, 0xF000_0800, // mov r0, c[aL + 2]
        0x0000_001D,                                        // endloop
        0x0200_0001, 0x800F_0800, 0x80E4_0000,              // mov oC0, r0
        0x0000_FFFF,                                        // end
    ]
}

const BLACK: u32 = 0x0000_0000;
const BLUE: u32 = 0x0000_00FF;
const GREEN: u32 = 0x0000_FF00;
const RED: u32 = 0x00FF_0000;

/// Cells across and down the 640 by 480 target.
const CELLS: [u8; 2] = [8, 6];

/// A device that takes the vertices of [`draw`].
fn device(behavior_flags: u32) -> Harness {
    let h = Harness::create(&HarnessConfig {
        behavior_flags,
        ..HarnessConfig::default()
    });
    let fvf = D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1;
    assert_eq!(h.set_fvf(fvf), D3D_OK, "SetFVF");
    h
}

/// A [`device`] whose pixel shader shows the colour of the vertices.
///
/// Its pixel constants are ones.
fn harness(behavior_flags: u32) -> Harness {
    let h = device(behavior_flags);
    let ps = h.create_pixel_shader(&PS_COLOR);
    assert_eq!(h.set_pixel_shader(&ps), D3D_OK, "SetPixelShader");
    drop(ps);
    let ones = [1.0; 224 * 4];
    assert_eq!(h.set_pixel_shader_constant_f(0, &ones), D3D_OK, "ones");
    h
}

/// Set `count` vertex constants from `start` on to one colour.
fn fill(h: &Harness, start: u32, count: usize, color: u32) {
    let channel = |shift: u32| {
        if color & (0xFF << shift) == 0 {
            0.0
        } else {
            1.0
        }
    };
    let row = [channel(16), channel(8), channel(0), channel(8)];
    let rows = row.repeat(count);
    let hr = h.set_vertex_shader_constant_f(start, &rows);
    assert_eq!(hr, D3D_OK, "c{start} and {count} rows");
}

/// Cover a cell with a triangle that has `index` for its texture coordinate.
fn draw(h: &Harness, cell: u8, index: f32) {
    let ones = [1.0, 1.0, 1.0, f32::from(cell)];
    assert_eq!(h.set_pixel_shader_constant_f(0, &ones), D3D_OK, "c0");
    let [column, line] = [cell % CELLS[0], cell / CELLS[0]];
    let x = (f32::from(column) + 0.5).mul_add(2.0 / f32::from(CELLS[0]), -1.0);
    let y = (f32::from(line) + 0.5).mul_add(-2.0 / f32::from(CELLS[1]), 1.0);
    let corner = |right: f32, up: f32| TexturedVertex {
        x: x + right,
        y: y + up,
        z: 0.5,
        color: 0,
        u: index,
        v: 0.0,
    };
    let triangle = [corner(0.0, 0.15), corner(0.1, -0.15), corner(-0.1, -0.15)];
    let hr = h.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &triangle);
    assert_eq!(hr, D3D_OK, "the draw in cell {cell}");
}

fn color_of(h: &Harness, cell: u8) -> u32 {
    let [column, line] = [cell % CELLS[0], cell / CELLS[0]].map(u32::from);
    h.read_pixel(column * 80 + 40, line * 80 + 40) & 0x00FF_FFFF
}

/// Draw rows with [`VS_RELATIVE`], one per cell, and hold every cell against its colour.
fn check_rows(h: &Harness, state: &str, rows: &[(f32, u32)]) {
    h.render_once(0xFF80_8080, |d| {
        for (cell, (row, _)) in (0..).zip(rows) {
            draw(d, cell, row - BASE);
        }
    });
    for (cell, (row, expected)) in (0..).zip(rows) {
        let color = color_of(h, cell);
        assert_eq!(color, *expected, "{state}: c[{row}], not {expected:#08x}");
    }
}

/// Rows set to zero, drawn in turns with a shader that defines its row.
///
/// The constants start at zero, so the write changes nothing, and still the
/// draws have to read zero there.
#[test]
fn vertex_constants_set_to_zero_read_zero() {
    let h = harness(D3DCREATE_HARDWARE_VERTEXPROCESSING);
    let defining = [&VS_RELATIVE[..1], &DEF_C4_BLUE, &VS_RELATIVE[1..]].concat();
    let shaders = [&VS_RELATIVE[..], &defining].map(|code| h.create_vertex_shader(code));
    fill(&h, 0, 4, 0x00FF_FFFF);
    fill(&h, 4, 252, BLACK);
    let cells = || 0..CELLS[0] * CELLS[1];
    h.render_once(0xFF80_8080, |d| {
        for cell in cells() {
            let first = [1.0, 1.0, 1.0, f32::from(cell)];
            assert_eq!(d.set_vertex_shader_constant_f(0, &first), D3D_OK, "c0");
            let is_defining = cell % 2 == 1;
            let shader = &shaders[usize::from(is_defining)];
            assert_eq!(d.set_vertex_shader(shader), D3D_OK, "SetVertexShader");
            let row = if is_defining { 4 } else { 5 + cell * 5 };
            draw(d, cell, f32::from(row) - BASE);
        }
    });
    for cell in cells() {
        let expected = if cell % 2 == 1 { BLUE } else { BLACK };
        assert_eq!(color_of(&h, cell), expected, "cell {cell}");
    }
}

/// No constant at all, then four of them: every other row and every index outside is zero.
#[test]
fn rows_nobody_set_read_zero() {
    const OUTSIDE: [f32; 8] = [
        -2_147_483_648.0,
        -100_000.0,
        -1.0,
        256.0,
        257.0,
        8192.0,
        100_000.0,
        2_147_483_520.0,
    ];
    let h = harness(D3DCREATE_HARDWARE_VERTEXPROCESSING);
    let vs = h.create_vertex_shader(&VS_RELATIVE);
    assert_eq!(h.set_vertex_shader(&vs), D3D_OK, "SetVertexShader");
    let inside = [0.0, 1.0, 2.0, 3.0, 4.0, 90.0, 255.0];
    let rows = inside.into_iter().chain(OUTSIDE);
    let unset: Vec<_> = rows.clone().map(|row| (row, BLACK)).collect();
    check_rows(&h, "no row set", &unset);

    fill(&h, 0, 4, GREEN);
    let is_set = |row: f32| (0.0..4.0).contains(&row);
    let set = rows.map(|row| (row, if is_set(row) { GREEN } else { BLACK }));
    check_rows(&h, "four rows set", &set.collect::<Vec<_>>());
}

/// A base past the file of a hardware device: the sum is the register.
#[test]
fn a_base_outside_the_file_reads_the_row_of_the_sum() {
    const FAR: u16 = 1648;
    let mut code = VS_RELATIVE;
    code[21] = 0xA0E4_2000 | u32::from(FAR);
    let h = harness(D3DCREATE_HARDWARE_VERTEXPROCESSING);
    let vs = h.create_vertex_shader(&code);
    assert_eq!(h.set_vertex_shader(&vs), D3D_OK, "SetVertexShader");
    fill(&h, 0, 9, GREEN);
    let check = |state: &str, rows: &[(f32, u32)]| {
        h.render_once(0xFF80_8080, |d| {
            for (cell, (row, _)) in (0..).zip(rows) {
                draw(d, cell, row - f32::from(FAR));
            }
        });
        for (cell, (row, expected)) in (0..).zip(rows) {
            let color = color_of(&h, cell);
            assert_eq!(color, *expected, "{state}: c[{row}], not {expected:#08x}");
        }
    };
    let outside = [
        (-1.0, BLACK),
        (256.0, BLACK),
        (1648.0, BLACK),
        (8191.0, BLACK),
    ];
    let with = |more: &[(f32, u32)]| [&outside[..], more].concat();
    check(
        "nine rows set",
        &with(&[(0.0, GREEN), (8.0, GREEN), (9.0, BLACK), (255.0, BLACK)]),
    );
    fill(&h, 255, 1, RED);
    check(
        "c255 set",
        &with(&[(8.0, GREEN), (9.0, BLACK), (255.0, RED)]),
    );
}

/// A shader with a relative read in turns with one without, over new constants and a new pass.
///
/// The number of rows a relative read may take changes between them, and a new
/// pass starts without any.
#[test]
fn shaders_in_turns_keep_their_rows() {
    let h = harness(D3DCREATE_HARDWARE_VERTEXPROCESSING);
    let [relative, fixed] = [&VS_RELATIVE[..], &VS_FIXED].map(|code| h.create_vertex_shader(code));
    let back = h.render_target(0);
    let other = h.create_render_target(640, 480, D3DFMT_X8R8G8B8);
    let mut expected = Vec::new();
    let mut cells = 0..;
    h.render_once(0xFF80_8080, |d| {
        let mut read = |row: Option<f32>, color| {
            let shader = if row.is_some() { &relative } else { &fixed };
            assert_eq!(d.set_vertex_shader(shader), D3D_OK, "SetVertexShader");
            let cell = cells.next().expect("a cell");
            draw(d, cell, row.unwrap_or(BASE) - BASE);
            expected.push((cell, row, color));
        };
        fill(d, 0, 60, GREEN);
        read(Some(50.0), GREEN);
        read(None, GREEN);
        // The rows end at c3 from here on.
        fill(d, 0, 256, BLACK);
        fill(d, 0, 4, BLUE);
        read(None, BLUE);
        read(Some(50.0), BLACK);
        read(Some(3.0), BLUE);
        // The draws behind it are in a pass of their own.
        assert_eq!(d.set_render_target(0, &other), D3D_OK, "the other target");
        assert_eq!(d.clear_target(0xFF80_8080), D3D_OK, "Clear");
        assert_eq!(d.set_render_target(0, &back), D3D_OK, "the back buffer");
        read(None, BLUE);
        read(Some(3.0), BLUE);
        read(Some(50.0), BLACK);
        fill(d, 0, 60, RED);
        read(None, RED);
        read(Some(50.0), RED);
        read(Some(60.0), BLACK);
    });
    for (cell, row, expected) in expected {
        let color = color_of(&h, cell);
        assert_eq!(color, expected, "cell {cell}, row {row:?}");
    }
}

/// A state block puts zeros back over rows a draw has read.
#[test]
fn a_state_block_of_zeros_ends_the_rows() {
    let h = harness(D3DCREATE_HARDWARE_VERTEXPROCESSING);
    let vs = h.create_vertex_shader(&VS_RELATIVE);
    assert_eq!(h.set_vertex_shader(&vs), D3D_OK, "SetVertexShader");
    fill(&h, 0, 4, GREEN);
    let zeros = h.create_state_block(D3DSBT_VERTEXSTATE);
    fill(&h, 4, 252, RED);
    let rows = [3.0, 4.0, 255.0];
    check_rows(&h, "set", &[(3.0, GREEN), (4.0, RED), (255.0, RED)]);
    assert_eq!(zeros.apply(), D3D_OK, "Apply");
    let expected = [GREEN, BLACK, BLACK];
    let restored: Vec<_> = rows.into_iter().zip(expected).collect();
    check_rows(&h, "restored", &restored);
}

/// The larger file of a software device, whose rows past `c255` take another way to the draw.
#[test]
fn a_software_device_ends_its_rows() {
    let h = harness(D3DCREATE_SOFTWARE_VERTEXPROCESSING);
    let vs = h.create_vertex_shader(&VS_RELATIVE);
    assert_eq!(h.set_vertex_shader(&vs), D3D_OK, "SetVertexShader");
    fill(&h, 0, 4, GREEN);
    fill(&h, 300, 1, RED);
    let outside = [(-1.0, BLACK), (8192.0, BLACK)];
    let few = [(3.0, GREEN), (4.0, BLACK), (299.0, BLACK), (301.0, BLACK)];
    let with = |more: &[(f32, u32)]| [&few[..], &outside, more].concat();
    check_rows(&h, "c300 set", &with(&[(300.0, RED), (8191.0, BLACK)]));
    fill(&h, 8191, 1, BLUE);
    check_rows(&h, "c8191 set", &with(&[(300.0, RED), (8191.0, BLUE)]));
    fill(&h, 8191, 1, BLACK);
    fill(&h, 300, 1, BLACK);
    check_rows(
        &h,
        "both cleared",
        &with(&[(300.0, BLACK), (8191.0, BLACK)]),
    );
}

/// The pixel side: rows set to zero, and two indices outside the file of 224.
///
/// Nothing else is set past the rows the shader names.
#[test]
fn pixel_constants_set_to_zero_read_zero() {
    let h = device(D3DCREATE_HARDWARE_VERTEXPROCESSING);
    let vs = h.create_vertex_shader(&VS_FIXED);
    assert_eq!(h.set_vertex_shader(&vs), D3D_OK, "SetVertexShader");
    fill(&h, 0, 256, 0x00FF_FFFF);
    // The shader names `c0` to `c2`; a draw changes the first of them.
    let named = [1.0; 3 * 4];
    assert_eq!(h.set_pixel_shader_constant_f(0, &named), D3D_OK, "ones");
    let zeros = [0.0; 221 * 4];
    assert_eq!(h.set_pixel_shader_constant_f(3, &zeros), D3D_OK, "zeros");
    let rows = [20, 90, 223, 224, 250];
    let shaders = rows.map(|row| h.create_pixel_shader(&ps_relative(row - 2)));
    let draws = || (0..CELLS[0] * CELLS[1]).map(|cell| (cell, usize::from(cell) % rows.len()));
    h.render_once(0xFF80_8080, |d| {
        for (cell, at) in draws() {
            assert_eq!(d.set_pixel_shader(&shaders[at]), D3D_OK, "SetPixelShader");
            let number = [1.0, 1.0, 1.0, f32::from(cell)];
            assert_eq!(d.set_vertex_shader_constant_f(0, &number), D3D_OK, "c0");
            draw(d, cell, 0.0);
        }
    });
    for (cell, at) in draws() {
        let row = rows[at];
        assert_eq!(color_of(&h, cell), BLACK, "cell {cell}: c{row}");
    }
}
