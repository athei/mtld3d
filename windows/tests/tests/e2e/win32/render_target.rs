//! The render target tests that read or write through `GetDC` or need a fullscreen device.

use mtld3d_tests::{
    Harness,
    os::{SurfaceDcGdi, fullscreen_harness},
};
use mtld3d_types::{
    D3D_OK, D3DERR_INVALIDCALL, D3DFMT_A8R8G8B8, D3DFMT_R5G6B5, D3DLOCK_READONLY, D3DPOOL_DEFAULT,
    D3DTEXF_NONE, D3DUSAGE_RENDERTARGET,
};

use crate::render_target::{
    BLUE, GREEN, RED, assert_rgb_close, back_buffer_sysmem, back_buffer_sysmem_texture,
    read_surface_pixel, sysmem_pixel,
};

#[test]
fn stretch_rect_into_a_texture_level_is_visible_to_get_dc() {
    // A StretchRect into a render-target texture's level writes that level's
    // Metal texture alone, while a GetDC on the level's surface builds its DIB
    // over the texture's CPU staging, so the DC has to take the read back the
    // claim on the level makes a LockRect take. The lock seeds the staging with
    // a colour the blit never writes, so a DC that skips the read back reads
    // green where the blit left red.
    const SIZE: u32 = 64;
    const TEXELS: usize = (SIZE * SIZE) as usize;
    const RED_COLORREF: u32 = 0x0000_00FF;
    let h = Harness::new();
    let src = h.create_render_target(SIZE, SIZE, D3DFMT_A8R8G8B8);
    assert_eq!(h.color_fill_hr(&src, RED), D3D_OK, "fill the source red");
    let dst = h.create_texture(
        SIZE,
        SIZE,
        1,
        D3DUSAGE_RENDERTARGET,
        D3DFMT_A8R8G8B8,
        D3DPOOL_DEFAULT,
    );
    {
        let mut locked = dst.lock_rect(0, 0);
        locked.write_u32(&[GREEN; TEXELS]);
    }
    let level = dst.surface_level(0);
    assert_eq!(
        h.stretch_rect(&src, &level, D3DTEXF_NONE),
        D3D_OK,
        "1:1 same-format StretchRect from a render target into a texture level",
    );

    let dc = level.dc();
    let last = (SIZE - 1).cast_signed();
    for (x, y, name) in [(0, 0, "first texel"), (last, last, "last texel")] {
        assert_eq!(
            dc.get_pixel(x, y),
            RED_COLORREF,
            "the DC reads the blit's {name}"
        );
    }
    assert_eq!(dc.release(), 0, "ReleaseDC");
}

#[test]
fn get_dc_on_a_default_offscreen_plain_rejects_while_it_is_locked() {
    // The plain's LockRect is recorded on the level-0 staging of the texture it
    // owns, not on the surface shell, so GetDC has to consult the texture to
    // see it. Rejected the same way a texture level's own surface is.
    const SIZE: u32 = 16;
    let sentinel = 0xdead_beef_usize as *mut core::ffi::c_void;
    let h = Harness::new();
    let plain = h.create_offscreen_plain_surface(SIZE, SIZE, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT);
    {
        let _locked = plain.lock_rect(0);
        let (hr, out) = plain.get_dc(sentinel);
        assert_eq!(
            hr, D3DERR_INVALIDCALL,
            "GetDC while the plain's LockRect is outstanding must return INVALIDCALL"
        );
        assert_eq!(
            out, sentinel,
            "a rejected GetDC must not write through the out HDC"
        );
    }
    let dc = plain.dc();
    assert_eq!(dc.release(), D3D_OK, "ReleaseDC");
}

#[test]
fn get_dc_on_a_default_offscreen_plain_round_trips_through_gdi() {
    // The classic GDI-on-a-surface case: a game draws text or an overlay into
    // a DEFAULT offscreen plain and copies the result somewhere. The plain's
    // pixels live in the level-0 staging of the texture it owns, so the DC
    // covers that store and reads the ColorFill that came before it, and what
    // GDI drew through the DC survives ReleaseDC in both directions the
    // surface can be read: a LockRect of the same staging, and a StretchRect
    // into the back buffer, which reads the level's Metal texture instead.
    //
    // GDI paints a block and every probe stays well inside its colour: under
    // a `render.scale` the "1:1" StretchRect lands in a back buffer rasterized
    // smaller and the read-back resolves it up again, and a lone pixel does
    // not survive that pair (it comes back as a blend of itself and its
    // neighbours). An interior pixel of a block does, at any scale.
    const SIZE: u32 = 64;
    const BLOCK: i32 = 32;
    const GREEN_COLORREF: u32 = 0x0000_FF00;
    const RED_COLORREF: u32 = 0x0000_00FF;
    // GDI knows no alpha: SetPixel stores the three colour bytes and leaves
    // the fourth at zero, so the pixel comes back as red with no alpha.
    const GDI_RED: u32 = 0x00FF_0000;
    let h = Harness::new();
    let plain = h.create_offscreen_plain_surface(SIZE, SIZE, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT);
    assert_eq!(
        h.color_fill_hr(&plain, GREEN),
        D3D_OK,
        "ColorFill the plain green"
    );

    let dc = plain.dc();
    assert_eq!(
        dc.get_pixel(32, 32),
        GREEN_COLORREF,
        "the DC reads the fill the plain holds",
    );
    dc.fill_block(BLOCK, RED_COLORREF);
    assert_eq!(dc.release(), D3D_OK, "ReleaseDC");

    {
        let locked = plain.lock_rect(D3DLOCK_READONLY);
        let pitch_px = locked.pitch().cast_unsigned() / 4;
        let px = locked.as_u32((pitch_px * SIZE) as usize);
        assert_eq!(
            px[(10 * pitch_px + 10) as usize],
            GDI_RED,
            "LockRect reads what GDI drew through the DC",
        );
        assert_eq!(
            px[(48 * pitch_px + 48) as usize],
            GREEN,
            "and the fill everywhere GDI left alone",
        );
    }

    let bb = h.render_target(0);
    let rect = (0, 0, SIZE.cast_signed(), SIZE.cast_signed());
    assert_eq!(
        h.stretch_rect_rects(&plain, rect, &bb, rect, D3DTEXF_NONE),
        D3D_OK,
        "1:1 StretchRect from the plain into the back buffer",
    );
    // The back buffer is X8R8G8B8, so only its three colour channels carry a
    // defined value; compare on those alone.
    assert_rgb_close(
        h.read_pixel(10, 10),
        GDI_RED,
        0,
        "GDI's block reaches the back buffer",
    );
    assert_rgb_close(
        h.read_pixel(48, 48),
        GREEN,
        0,
        "and so does the fill around it",
    );
}

#[test]
fn stretch_rect_into_a_cube_face_is_visible_to_that_face_get_dc() {
    // A StretchRect into a cube face's surface writes that face's slice of the
    // cube's Metal texture and never its CPU staging, so a GetDC on the face has
    // to read that face back. Face 0 is filled red and face 3 is blitted green:
    // a claim without a face dimension leaves face 3's staging stale, and a
    // destination slice without a face lands the blit on face 0.
    const EDGE: u32 = 64;
    const GREEN_COLORREF: u32 = 0x0000_FF00;
    const RED_COLORREF: u32 = 0x0000_00FF;
    let h = Harness::new();
    let src = h.create_render_target(EDGE, EDGE, D3DFMT_A8R8G8B8);
    assert_eq!(
        h.color_fill_hr(&src, GREEN),
        D3D_OK,
        "fill the source green"
    );
    let cube = h.create_cube_texture_owned(
        EDGE,
        1,
        D3DUSAGE_RENDERTARGET,
        D3DFMT_A8R8G8B8,
        D3DPOOL_DEFAULT,
    );
    let face0 = cube.surface(0, 0);
    let face3 = cube.surface(3, 0);
    assert_eq!(h.color_fill_hr(&face0, RED), D3D_OK, "fill face 0 red");
    assert_eq!(
        h.stretch_rect(&src, &face3, D3DTEXF_NONE),
        D3D_OK,
        "1:1 same-format StretchRect from a render target into a cube face",
    );

    let last = (EDGE - 1).cast_signed();
    let dc = face3.dc();
    for (x, y, name) in [(0, 0, "first texel"), (last, last, "last texel")] {
        assert_eq!(
            dc.get_pixel(x, y),
            GREEN_COLORREF,
            "face 3's DC reads the blit's {name}"
        );
    }
    assert_eq!(dc.release(), 0, "ReleaseDC on face 3");
    // A cube map's faces share one DC lock, so face 0 is readable only once
    // face 3's device context is gone.
    let dc = face0.dc();
    assert_eq!(
        dc.get_pixel(0, 0),
        RED_COLORREF,
        "the blit into face 3 left face 0 alone"
    );
    assert_eq!(dc.release(), 0, "ReleaseDC on face 0");
}

#[test]
fn color_fill_of_a_cube_face_reaches_that_face_alone() {
    // ColorFill on a cube face's surface runs a render pass over that face's
    // slice and leaves the face's CPU staging untouched, so the GetDC that reads
    // it back has to name the same face. Two faces are filled different colours:
    // a fill without a face writes both into face 0, and a DC without the claim
    // reads the staging neither fill reached.
    const EDGE: u32 = 32;
    const BLUE_COLORREF: u32 = 0x00FF_0000;
    const RED_COLORREF: u32 = 0x0000_00FF;
    let h = Harness::new();
    let cube = h.create_cube_texture_owned(
        EDGE,
        1,
        D3DUSAGE_RENDERTARGET,
        D3DFMT_A8R8G8B8,
        D3DPOOL_DEFAULT,
    );
    let face2 = cube.surface(2, 0);
    let face5 = cube.surface(5, 0);
    assert_eq!(h.color_fill_hr(&face2, BLUE), D3D_OK, "fill face 2 blue");
    assert_eq!(h.color_fill_hr(&face5, RED), D3D_OK, "fill face 5 red");

    let dc = face2.dc();
    assert_eq!(
        dc.get_pixel(1, 1),
        BLUE_COLORREF,
        "face 2 keeps its own fill"
    );
    assert_eq!(dc.release(), 0, "ReleaseDC on face 2");
    let dc = face5.dc();
    assert_eq!(
        dc.get_pixel(1, 1),
        RED_COLORREF,
        "face 5 keeps its own fill"
    );
    assert_eq!(dc.release(), 0, "ReleaseDC on face 5");
}

#[test]
fn get_dc_on_a_lockable_render_target_round_trips_through_the_gpu() {
    // GetDC hands out a DIB over the same CPU staging LockRect serves, so it
    // owes the surface the same coherence in both directions: the DC shows
    // what the GPU painted before it, and what GDI draws into the DC reaches
    // the colour texture at ReleaseDC.
    const GREEN_COLORREF: u32 = 0x0000_FF00;
    const RED_COLORREF: u32 = 0x0000_00FF;
    let h = Harness::new();
    let rt = h.create_lockable_render_target(64, 64, D3DFMT_A8R8G8B8);

    assert_eq!(h.color_fill_hr(&rt, GREEN), D3D_OK, "ColorFill green");
    let dc = rt.dc();
    assert_eq!(
        dc.get_pixel(32, 32),
        GREEN_COLORREF,
        "the DC reads the fill the GPU painted, not the staging under it",
    );
    assert_eq!(
        dc.set_pixel(10, 10, RED_COLORREF),
        RED_COLORREF,
        "SetPixel into the DC stores the colour it was handed",
    );
    assert_eq!(dc.release(), D3D_OK, "ReleaseDC");

    // GDI knows no alpha: SetPixel stores the three colour bytes and leaves
    // the fourth at zero, so the pixel comes back as red with no alpha.
    assert_eq!(
        read_surface_pixel(&h, &rt, 10, 10),
        0x00FF_0000,
        "what GDI drew into the DC reaches the colour texture",
    );
    assert_eq!(
        read_surface_pixel(&h, &rt, 32, 32),
        GREEN,
        "the pixels GDI left alone still hold the fill",
    );
}

#[test]
fn get_dc_on_an_odd_width_16_bit_lockable_render_target_reaches_the_last_row() {
    // A row of an odd number of 2-byte pixels is not a whole number of
    // dwords, and GDI steps a DIB by the row length rounded up to four bytes.
    // The staging the DC wraps has to carry that same stride, or every row the
    // DC reads starts two bytes late and the last one falls out of the buffer
    // entirely: its pixels read as black and GDI's own drawing into it never
    // reaches the colour texture.
    const W: u32 = 33;
    const H: u32 = 4;
    const GREEN_565: u16 = 0x07E0;
    const RED_565: u16 = 0xF800;
    const GREEN_COLORREF: u32 = 0x0000_FF00;
    const RED_COLORREF: u32 = 0x0000_00FF;
    let h = Harness::new();
    let rt = h.create_lockable_render_target(W, H, D3DFMT_R5G6B5);
    assert_eq!(h.color_fill_hr(&rt, GREEN), D3D_OK, "ColorFill green");

    let last_x = (W - 1).cast_signed();
    let last_y = (H - 1).cast_signed();
    let dc = rt.dc();
    assert_eq!(
        dc.get_pixel(last_x, last_y),
        GREEN_COLORREF,
        "the last pixel of the last row is inside the DIB the DC wraps",
    );
    assert_eq!(
        dc.set_pixel(last_x, last_y, RED_COLORREF),
        RED_COLORREF,
        "SetPixel stores full-scale channels exactly in a 5-6-5 DIB",
    );
    assert_eq!(dc.release(), D3D_OK, "ReleaseDC");

    let locked = rt.lock_rect(D3DLOCK_READONLY);
    let pitch_px = locked.pitch().cast_unsigned() as usize / 2;
    let px = locked.as_u16(pitch_px * H as usize);
    let last_row = pitch_px * (H as usize - 1);
    assert_eq!(
        px[last_row + W as usize - 1],
        RED_565,
        "what GDI drew into the last pixel reached the colour texture",
    );
    assert_eq!(
        px[last_row], GREEN_565,
        "the rest of the last row still holds the fill",
    );
    assert_eq!(px[0], GREEN_565, "so does the first row");
}

#[test]
fn a_device_context_reads_the_queued_copy() {
    let h = Harness::new();
    let bb = h.render_target(0);
    let sysmem = back_buffer_sysmem(&h);
    assert_eq!(h.clear_target(GREEN), 0, "clear green");
    assert_eq!(
        h.get_render_target_data_hr(&bb, &sysmem),
        0,
        "GetRenderTargetData"
    );
    let dc = sysmem.dc();
    assert_eq!(
        dc.get_pixel(8, 8),
        GREEN & 0x00FF_FFFF,
        "GetDC shows the copy"
    );
    assert_eq!(dc.release(), 0, "ReleaseDC");
}

#[test]
fn a_dc_held_readback_destination_is_refused() {
    // A held device context maps the destination as a lock does.
    let h = Harness::new();
    let bb = h.render_target(0);
    let sysmem = back_buffer_sysmem(&h);
    let dc = sysmem.dc();
    assert_eq!(
        h.get_render_target_data_hr(&bb, &sysmem),
        D3DERR_INVALIDCALL,
        "a DC-held destination"
    );
    assert_eq!(dc.release(), 0, "ReleaseDC");
    assert_eq!(
        h.get_render_target_data_hr(&bb, &sysmem),
        0,
        "released, it is taken"
    );
}

#[test]
fn a_device_context_on_a_texture_level_reads_the_queued_copy() {
    let h = Harness::new();
    let bb = h.render_target(0);
    let texture = back_buffer_sysmem_texture(&h);
    let level = texture.surface_level(0);
    assert_eq!(h.clear_target(GREEN), 0, "clear green");
    assert_eq!(
        h.get_render_target_data_hr(&bb, &level),
        0,
        "GetRenderTargetData"
    );
    let dc = level.dc();
    assert_eq!(
        dc.get_pixel(8, 8),
        GREEN & 0x00FF_FFFF,
        "GetDC shows the copy"
    );
    assert_eq!(dc.release(), 0, "ReleaseDC");
}

#[test]
fn a_dc_held_front_buffer_destination_is_refused() {
    // A held device context maps the destination as a lock does, a level of a
    // system-memory texture as well as a surface.
    let h = Harness::new();
    let texture = back_buffer_sysmem_texture(&h);
    for front in [back_buffer_sysmem(&h), texture.surface_level(0)] {
        let dc = front.dc();
        assert_eq!(
            h.get_front_buffer_data_hr(&front),
            D3DERR_INVALIDCALL,
            "a DC-held destination"
        );
        assert_eq!(dc.release(), 0, "ReleaseDC");
        assert_eq!(
            h.get_front_buffer_data_hr(&front),
            D3D_OK,
            "released, it is taken"
        );
    }
}

/// A fullscreen `D3DSWAPEFFECT_DISCARD` chain keeps the presented frame while the next draws.
///
/// The swap chain rotates, so a read after the next frame's clear returns the
/// presented green rather than the red being drawn.
#[test]
fn a_fullscreen_discard_front_buffer_read_returns_the_presented_frame() {
    let h = fullscreen_harness(640, 480);
    let front = back_buffer_sysmem(&h);
    assert_eq!(h.clear_target(GREEN), 0, "clear green");
    assert_eq!(h.present(), 0, "present green");
    assert_eq!(h.clear_target(RED), 0, "the next frame clears red");
    assert_eq!(h.get_front_buffer_data_hr(&front), 0, "GetFrontBufferData");
    assert_eq!(
        sysmem_pixel(&front, 8, 8) & 0x00FF_FFFF,
        GREEN & 0x00FF_FFFF,
        "the read returns the presented green, not the red being drawn"
    );
}
