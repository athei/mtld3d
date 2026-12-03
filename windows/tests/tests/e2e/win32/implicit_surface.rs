//! The implicit surface tests that need Win32: the back buffer following `WM_SIZE`, and `GetDC`.
//!
//! The render-target and depth bindings a game made, of the implicit surfaces
//! or of its own, outlive an automatic back-buffer resize, the one a
//! `WM_SIZE` of the device window starts. `GetDC` on a lockable back buffer
//! reads what the GPU drew and carries what GDI draws back.

use mtld3d_tests::{
    Harness, HarnessConfig,
    os::{HarnessWin32, SurfaceDcGdi},
};
use mtld3d_types::{
    D3D_OK, D3DCLEAR_TARGET, D3DCLEAR_ZBUFFER, D3DERR_DEVICENOTRESET, D3DERR_INVALIDCALL,
    D3DERR_NOTFOUND, D3DFMT_A8R8G8B8, D3DFMT_D24S8, D3DLOCK_READONLY,
    D3DPRESENTFLAG_LOCKABLE_BACKBUFFER, D3DPT_TRIANGLESTRIP,
};

use crate::implicit_surface::{BLUE, GREEN, RED, arm_diffuse_draws, full_quad};

const WM_SIZE: u32 = 0x0005;
#[test]
fn backbuffer_reporting_tracks_auto_resize_in_present_parameters() {
    for cache_first in [false, true] {
        let h = Harness::create(&HarnessConfig {
            back_buffer_format: D3DFMT_A8R8G8B8,
            ..HarnessConfig::default()
        });
        let mut chain = cache_first.then(|| h.implicit_swapchain());
        for (width, height) in [(320_u32, 240_u32), (800, 600)] {
            let size = isize::try_from((height << 16) | width).unwrap();
            h.send_window_message(WM_SIZE, 0, size);
            let (hr, desc) = h.back_buffer(0).desc();
            assert_eq!(hr, D3D_OK);
            assert_eq!((desc.width, desc.height), (width, height));
            let sc = chain.get_or_insert_with(|| h.implicit_swapchain());
            let (hr, pp) = sc.present_parameters();
            assert_eq!(hr, D3D_OK);
            assert_eq!(
                (pp.back_buffer_width, pp.back_buffer_height),
                (width, height)
            );
            assert_eq!(pp.back_buffer_format, D3DFMT_A8R8G8B8);
            assert_eq!(pp.device_window, h.hwnd());
        }
    }
}

#[test]
fn release_dc_on_a_lockable_backbuffer_reaches_the_back_buffer() {
    // The DC over a lockable back buffer wraps a read-back snapshot rather than
    // the back buffer's own pixels, so it owes the surface coherence in both
    // directions: it shows what the GPU painted before it, and what GDI draws
    // into it reaches the back buffer at `ReleaseDC`, with no Present in
    // between. Every coordinate here is the reported one, so the test also
    // stands under `make test SCALE=<n>`.
    const GREEN: u32 = 0xFF00_FF00;
    const RED: u32 = 0xFFFF_0000;
    const GREEN_COLORREF: u32 = 0x0000_FF00;
    const RED_COLORREF: u32 = 0x0000_00FF;
    let h = Harness::with_lockable_back_buffer();

    assert_eq!(h.clear_target(GREEN), D3D_OK, "clear the back buffer green");
    let bb = h.back_buffer(0);
    let dc = bb.dc();
    assert_eq!(
        dc.get_pixel(320, 240),
        GREEN_COLORREF,
        "the DC reads the colour the Clear painted",
    );
    dc.fill_block(64, RED_COLORREF);
    assert_eq!(dc.release(), D3D_OK, "ReleaseDC");

    // Alpha is masked off: GDI leaves the fourth byte at zero, but a
    // `render.scale` below 100% returns the frame through the MetalFX resolve,
    // which hands back an opaque one whatever the surface holds. The claim
    // here is about the colour GDI drew, not about the byte it did not write.
    assert_eq!(
        h.read_pixel(16, 16) | 0xFF00_0000,
        RED,
        "what GDI drew into the DC reaches the back buffer",
    );
    assert_eq!(
        h.read_pixel(320, 240),
        GREEN,
        "the pixels GDI left alone still hold the clear colour",
    );
}

#[test]
fn release_dc_on_a_lockable_backbuffer_resamples_under_a_render_scale() {
    // `render.scale` rasterizes the back buffer smaller than the extent `GetDC`
    // hands the DIB out at, so the write-back has to resample on the way in.
    // Pinning the key here runs that path in every test run rather than only in
    // the scaled sweep; a machine without MetalFX holds the scale at 1.0 and
    // takes the direct upload, which the same assertions cover.
    const GREEN: u32 = 0xFF00_FF00;
    const RED: u32 = 0xFFFF_0000;
    const RED_COLORREF: u32 = 0x0000_00FF;
    let h = Harness::create(&HarnessConfig {
        present_flags: D3DPRESENTFLAG_LOCKABLE_BACKBUFFER,
        config_entries: "render.scale=0.75",
        ..HarnessConfig::default()
    });

    assert_eq!(h.clear_target(GREEN), D3D_OK, "clear the back buffer green");
    let bb = h.back_buffer(0);
    let dc = bb.dc();
    dc.fill_block(64, RED_COLORREF);
    assert_eq!(dc.release(), D3D_OK, "ReleaseDC");

    // Deep inside the block on both sides of the round trip, so the linear
    // downscale and the resolve back up both read only red neighbours.
    assert_eq!(
        h.read_pixel(16, 16) | 0xFF00_0000,
        RED,
        "the write-back resamples GDI's drawing into the scaled back buffer",
    );
    assert_eq!(
        h.read_pixel(320, 240),
        GREEN,
        "the pixels GDI left alone still hold the clear colour",
    );
}

/// An `UnlockRect` with no lock under a back-buffer DC leaves the DC's page in place.
///
/// The DC wraps the read-back page a lock would map, and `UnlockRect` of a
/// surface that is not mapped while a DC is out is a no-op `D3D_OK`. What GDI
/// draws after it still reaches the back buffer at `ReleaseDC`, and a
/// `LockRect` while the DC is out is refused.
#[test]
fn back_buffer_unlock_rect_under_a_dc_keeps_what_gdi_draws() {
    const GREEN: u32 = 0xFF00_FF00;
    const RED: u32 = 0xFFFF_0000;
    const RED_COLORREF: u32 = 0x0000_00FF;
    let h = Harness::with_lockable_back_buffer();
    assert_eq!(h.clear_target(GREEN), D3D_OK, "clear the back buffer green");
    let back_buffer = h.back_buffer(0);
    let dc = back_buffer.dc();
    let (hr, bits_null) = back_buffer.lock_rect_probe(D3DLOCK_READONLY);
    assert_eq!(hr, D3DERR_INVALIDCALL, "LockRect while a GetDC is out");
    assert!(
        !bits_null,
        "a refused LockRect leaves the caller's D3DLOCKED_RECT untouched"
    );
    assert_eq!(
        back_buffer.unlock_rect(),
        D3D_OK,
        "UnlockRect of an unmapped surface under a DC is a no-op"
    );
    dc.fill_block(64, RED_COLORREF);
    assert_eq!(dc.release(), D3D_OK, "ReleaseDC");
    // Alpha is masked off as in the write-back test above: GDI leaves the
    // fourth byte at zero.
    assert_eq!(
        h.read_pixel(16, 16) | 0xFF00_0000,
        RED,
        "what GDI drew after the UnlockRect reaches the back buffer"
    );
    assert_eq!(
        h.read_pixel(320, 240),
        GREEN,
        "the pixels GDI left alone still hold the clear colour"
    );
}

// ── Bindings across an automatic back-buffer resize ──

/// A `WM_SIZE` lparam: the client height in the high word, the width in the low.
///
/// The two words fill 32 bits, which go through `i32` because an i686 lparam
/// has no more: a height past 32767 sets its sign bit there.
pub fn client_size(width: u16, height: u16) -> isize {
    let words = (u32::from(height) << 16) | u32::from(width);
    isize::try_from(words.cast_signed()).expect("an i32 fits an lparam")
}

#[test]
fn explicitly_bound_implicit_surfaces_follow_an_auto_resize() {
    // The back buffer and the implicit depth surface bound by hand are the
    // surfaces the resize replaces. The frame after the resize and the one
    // after its Present must both draw into the new pair, depth-tested
    // against the new depth surface.
    let h = Harness::with_depth();
    arm_diffuse_draws(&h);
    {
        let back_buffer = h.back_buffer(0);
        let depth = h.depth_stencil_surface().expect("implicit depth surface");
        assert_eq!(h.set_render_target(0, &back_buffer), D3D_OK);
        assert_eq!(h.set_depth_stencil_surface(&depth), D3D_OK);
    }
    let _ = h.send_window_message(WM_SIZE, 0, client_size(320, 240));
    let (hr, desc) = h.back_buffer(0).desc();
    assert_eq!(hr, D3D_OK);
    assert_eq!((desc.width, desc.height), (320, 240), "the resize took");
    let vp = h.viewport();
    assert_eq!(
        (vp.width, vp.height),
        (320, 240),
        "the viewport follows the back buffer bound as render target 0"
    );
    for (color, frame) in [
        (RED, "the frame after the resize"),
        (GREEN, "the next frame"),
    ] {
        let quad = full_quad(color);
        h.render_once(BLUE, |d| {
            assert_eq!(
                d.clear(D3DCLEAR_ZBUFFER, 0, 1.0, 0),
                D3D_OK,
                "{frame}: clear depth"
            );
            assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &quad), D3D_OK);
        });
        assert_eq!(
            h.read_pixel(160, 120),
            color,
            "{frame}: the quad reaches the back buffer"
        );
    }
}

#[test]
fn offscreen_render_target_and_depth_bindings_survive_a_mid_frame_auto_resize() {
    // A resize between a Clear and a draw of one frame flushes the frame. The
    // draw after it still goes to the render target and the depth surface the
    // game bound, not to the new back buffer.
    let h = Harness::with_depth();
    arm_diffuse_draws(&h);
    let target = h.create_render_target(64, 64, D3DFMT_A8R8G8B8);
    let depth = h.create_depth_stencil_surface(64, 64, D3DFMT_D24S8);
    assert_eq!(h.set_render_target(0, &target), D3D_OK);
    assert_eq!(h.set_depth_stencil_surface(&depth), D3D_OK);
    let quad = full_quad(GREEN);
    assert!(h.pump(), "WM_QUIT before render");
    assert_eq!(h.begin_scene(), D3D_OK);
    assert_eq!(
        h.clear(D3DCLEAR_TARGET | D3DCLEAR_ZBUFFER, BLUE, 1.0, 0),
        D3D_OK,
        "clear the target and its depth"
    );
    let _ = h.send_window_message(WM_SIZE, 0, client_size(320, 240));
    // The viewport and scissor `SetRenderTarget` gave the 64x64 target stay:
    // the resize changed the back buffer, not the target being drawn.
    let vp = h.viewport();
    assert_eq!(
        (vp.x, vp.y, vp.width, vp.height),
        (0, 0, 64, 64),
        "the viewport keeps the target's extent"
    );
    let scissor = h.scissor_rect();
    assert_eq!(
        (scissor.x1, scissor.y1, scissor.x2, scissor.y2),
        (0, 0, 64, 64),
        "the scissor keeps the target's extent"
    );
    assert_eq!(h.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &quad), D3D_OK);
    assert_eq!(h.end_scene(), D3D_OK);
    assert_eq!(h.present(), D3D_OK);
    assert_eq!(
        h.render_target(0).as_ptr(),
        target.as_ptr(),
        "the game's target is still bound"
    );
    assert_eq!(
        h.read_pixel(32, 32),
        GREEN,
        "the draw after the resize reached the target"
    );
}

#[test]
fn a_failed_auto_resize_leaves_no_destroyed_texture_bound() {
    // A back buffer Metal refuses (65535 texels a side) leaves the device
    // requiring Reset, with the old back buffer and depth texture already
    // destroyed. A Clear recorded meanwhile reaches the GPU with the flush
    // the Reset starts with, and must find no destroyed texture bound,
    // neither the default target nor the back buffer and depth surface the
    // game bound by hand.
    const OVERSIZE: u16 = 0xffff;
    let h = Harness::with_depth();
    arm_diffuse_draws(&h);
    {
        let back_buffer = h.back_buffer(0);
        let depth = h.depth_stencil_surface().expect("implicit depth surface");
        assert_eq!(h.set_render_target(0, &back_buffer), D3D_OK);
        assert_eq!(h.set_depth_stencil_surface(&depth), D3D_OK);
    }
    let _ = h.send_window_message(WM_SIZE, 0, client_size(OVERSIZE, OVERSIZE));
    assert_eq!(
        h.test_cooperative_level(),
        D3DERR_DEVICENOTRESET,
        "the refused back buffer requires Reset"
    );
    assert_eq!(
        h.clear(D3DCLEAR_TARGET | D3DCLEAR_ZBUFFER, RED, 1.0, 0),
        D3D_OK,
        "a Clear before the Reset"
    );
    assert_eq!(h.reset(640, 480), D3D_OK, "Reset rebuilds the back buffer");
    // Reset returned every state to its default, the FVF included.
    arm_diffuse_draws(&h);
    let quad = full_quad(GREEN);
    h.render_once(BLUE, |d| {
        assert_eq!(d.clear(D3DCLEAR_ZBUFFER, 0, 1.0, 0), D3D_OK);
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &quad), D3D_OK);
    });
    assert_eq!(
        h.read_pixel(320, 240),
        GREEN,
        "the device draws after the Reset"
    );
}

#[test]
fn an_unbound_depth_surface_stays_unbound_across_an_auto_resize() {
    // `SetDepthStencilSurface(NULL)` is the game's choice and the resize does
    // not undo it: no depth surface is reported, and draws in the frames
    // after the resize run without one.
    let h = Harness::with_depth();
    arm_diffuse_draws(&h);
    assert_eq!(h.clear_depth_stencil_surface(), D3D_OK, "unbind depth");
    let _ = h.send_window_message(WM_SIZE, 0, client_size(320, 240));
    let (hr, surface) = h.depth_stencil_surface_hr();
    assert_eq!(hr, D3DERR_NOTFOUND, "no depth surface after the resize");
    assert!(surface.is_none(), "a null out-pointer with NOTFOUND");
    for (color, frame) in [
        (RED, "the frame after the resize"),
        (GREEN, "the next frame"),
    ] {
        let quad = full_quad(color);
        h.render_once(BLUE, |d| {
            assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &quad), D3D_OK);
        });
        assert_eq!(h.read_pixel(160, 120), color, "{frame}: the draw lands");
    }
}
