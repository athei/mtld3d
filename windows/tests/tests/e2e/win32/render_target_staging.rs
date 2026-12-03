//! The render target staging tests that read the drawn pixels through `GetDC`.
//!
//! `GetDC` on a drawn level, as the first CPU read and after more draws, reads
//! the pixels the passes drew, and the target still holds them after `ReleaseDC`.

use mtld3d_tests::{Harness, os::SurfaceDcGdi};
use mtld3d_types::{D3D_OK, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT, D3DUSAGE_RENDERTARGET};

use crate::{
    render_target::{draw_fill, read_back},
    render_target_staging::{GREEN, RED, SIZE, create_target, draw_into},
};

/// Green as GDI's `COLORREF` (`0x00BBGGRR`) reports it.
const GREEN_COLORREF: u32 = 0x0000_FF00;
/// Red as GDI's `COLORREF` reports it.
const RED_COLORREF: u32 = 0x0000_00FF;

/// `GetDC` on a level the GPU drew reads the drawn pixels.
///
/// What the DC hands back at its release keeps them on the GPU too.
#[test]
fn get_dc_on_a_drawn_render_target_texture_reads_the_drawn_pixels() {
    let h = Harness::new();
    let back = h.render_target(0);
    let target = create_target(&h, SIZE, SIZE);
    let level = target.surface_level(0);
    assert_eq!(h.set_render_target(0, &level), D3D_OK, "bind the target");
    draw_fill(&h, GREEN);
    assert_eq!(
        h.set_render_target(0, &back),
        D3D_OK,
        "restore the back buffer"
    );
    let dc = level.dc();
    let last = (SIZE - 1).cast_signed();
    for (x, y, what) in [(0, 0, "first texel"), (last, last, "last texel")] {
        assert_eq!(
            dc.get_pixel(x, y),
            GREEN_COLORREF,
            "the DC reads the draw's {what}"
        );
    }
    assert_eq!(dc.release(), D3D_OK, "ReleaseDC");
    let pixels = read_back(&h, &level, (SIZE, SIZE), D3DFMT_A8R8G8B8);
    assert_eq!(
        pixels[0], GREEN,
        "the target still holds the draw after ReleaseDC"
    );
}

/// `GetDC` after more draws reads the new pixels, as a lock does.
#[test]
fn get_dc_after_more_draws_reads_the_new_pixels() {
    let h = Harness::new();
    let back = h.render_target(0);
    let target = create_target(&h, SIZE, SIZE);
    let level = target.surface_level(0);
    for (color, colorref) in [(GREEN, GREEN_COLORREF), (RED, RED_COLORREF)] {
        draw_into(&h, &level, &back, color);
        let dc = level.dc();
        assert_eq!(
            dc.get_pixel(32, 32),
            colorref,
            "the DC after the {color:#010x} draw reads it"
        );
        assert_eq!(dc.release(), D3D_OK, "ReleaseDC");
    }
}

/// A cube render-target face's `GetDC` after a draw reads the drawn pixels.
#[test]
fn get_dc_on_a_drawn_render_target_cube_face_reads_the_drawn_pixels() {
    const FACE: u32 = 2;
    let h = Harness::new();
    let back = h.render_target(0);
    let cube = h.create_cube_texture_owned(
        SIZE,
        1,
        D3DUSAGE_RENDERTARGET,
        D3DFMT_A8R8G8B8,
        D3DPOOL_DEFAULT,
    );
    let face = cube.surface(FACE, 0);
    for (color, colorref) in [(GREEN, GREEN_COLORREF), (RED, RED_COLORREF)] {
        draw_into(&h, &face, &back, color);
        let dc = face.dc();
        assert_eq!(
            dc.get_pixel(32, 32),
            colorref,
            "the face's DC after the {color:#010x} draw reads it"
        );
        assert_eq!(dc.release(), D3D_OK, "ReleaseDC");
    }
}
