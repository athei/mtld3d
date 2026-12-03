//! The render scale test that draws through `GetDC`.

use mtld3d_tests::{Harness, os::SurfaceDcGdi};
use mtld3d_types::{D3D_OK, D3DFMT_A8R8G8B8};

use crate::{
    render_scale::{BLUE, RED, backbuffer_sized_target},
    render_target::read_back,
};

/// Red as GDI's `COLORREF` (`0x00BBGGRR`) reports it.
const RED_COLORREF: u32 = 0x0000_00FF;

/// What GDI draws into such a texture through `GetDC` reaches it at `ReleaseDC`.
///
/// The level is seeded blue by a `ColorFill`; GDI paints a red block at its
/// top-left corner. GDI writes a zero alpha byte into the A8R8G8B8 texels it
/// paints, so the colour channels are what the probes compare.
#[test]
fn get_dc_drawing_into_a_back_buffer_sized_render_target_texture_reaches_it() {
    const BLOCK: u32 = 64;
    let h = Harness::new();
    let (width, height) = h.dims();
    let target = backbuffer_sized_target(&h, 1);
    let level = target.surface_level(0);
    assert_eq!(
        h.color_fill_hr(&level, BLUE),
        D3D_OK,
        "seed the whole level"
    );
    let dc = level.dc();
    dc.fill_block(BLOCK.cast_signed(), RED_COLORREF);
    assert_eq!(dc.release(), D3D_OK, "ReleaseDC");
    let pixels = read_back(&h, &level, (width, height), D3DFMT_A8R8G8B8);
    for (x, y, expected, what) in [
        (BLOCK / 2, BLOCK / 2, RED, "inside GDI's block"),
        (BLOCK * 2, BLOCK / 2, BLUE, "right of the block"),
        (width / 2, height / 2, BLUE, "far from the block"),
    ] {
        assert_eq!(
            pixels[(y * width + x) as usize] & 0x00FF_FFFF,
            expected & 0x00FF_FFFF,
            "texel ({x}, {y}): {what}"
        );
    }
}
