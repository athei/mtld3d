//! The shared texture tests that open a texture a Direct3D 11 device of the same process shared.
//!
//! The last tests open a texture an extended device created shared instead:
//! its handle opens on another extended device as the same storage, and
//! names nothing once the created texture is released, even while a process
//! that inherited the handle's resource runs.
//!
//! The textures to open come from a Direct3D 11 device of the test process,
//! whose runtime shares its textures through Metal: what it draws an extended
//! device samples, locks and reads back through the texture it opened, and
//! what the extended device draws or writes lands in the same storage. A test
//! that needs one fails where no Direct3D 11 hardware device comes up or its
//! runtime does not share through Metal. Each such test makes one small shared
//! texture, of `SIZE`×`SIZE`: the runtime that creates it keeps its
//! registration with the bootstrap server for the rest of the login session,
//! so these tests keep their textures few and small. Every clear
//! the Direct3D 11 device makes has finished on the GPU before the extended
//! device reads the texture.

use core::ffi::c_void;

use mtld3d_tests::{
    Factory, Harness, HarnessConfig, PosColorVertex, SharedHandle, Surface, Texture,
    TexturedVertex,
    os::{D3d11Device, D3d11Texture, spawn_suspended_child},
};
use mtld3d_types::{
    D3D_OK, D3DCLEAR_TARGET, D3DCLEAR_ZBUFFER, D3DCMP_LESS, D3DERR_INVALIDCALL,
    D3DERR_NOTAVAILABLE, D3DFMT_A8R8G8B8, D3DFMT_D24S8, D3DFMT_L8, D3DFMT_X8R8G8B8, D3DFVF_DIFFUSE,
    D3DFVF_TEX1, D3DFVF_XYZ, D3DKMT_GLOBAL_HANDLE_MASK, D3DLOCK_READONLY, D3DPOOL_DEFAULT,
    D3DPOOL_SYSTEMMEM, D3DPT_TRIANGLELIST, D3DRS_LIGHTING, D3DRS_ZENABLE, D3DRS_ZFUNC,
    D3DSAMP_MAGFILTER, D3DSAMP_MINFILTER, D3DTA_ALPHAREPLICATE, D3DTA_DIFFUSE, D3DTA_TEXTURE,
    D3DTEXF_POINT, D3DTSS_ALPHAARG1, D3DTSS_COLORARG1, D3DUSAGE_RENDERTARGET, D3DZB_TRUE,
};

use crate::{
    d3d9ex_resources::extended,
    d3d9ex_shared_texture::{BLUE, GREEN, SIZE, UNKNOWN_HANDLE, try_create_shared, try_open},
};

const BLACK: u32 = 0xFF00_0000;
const WHITE: u32 = 0xFFFF_FFFF;
const RED: u32 = 0xFFFF_0000;

/// A slot holding a global handle that names no shared resource is an invalid call.
///
/// Both values have the shape of a global handle Wine's server hands out, so
/// the query reaches the server and finds no resource there.
#[test]
fn an_open_of_no_shared_resource_is_an_invalid_call() {
    let h = extended();
    for (stray, what) in [
        (
            UNKNOWN_HANDLE,
            "a global handle value nothing was created with",
        ),
        (0xffff_ff82, "a global handle the server never handed out"),
    ] {
        let stray = core::ptr::without_provenance_mut::<c_void>(stray);
        let (hr, texture) = try_open(&h, (SIZE, SIZE), 1, 0, D3DFMT_A8R8G8B8, stray);
        assert_eq!(
            (hr, texture.is_none()),
            (D3DERR_INVALIDCALL, true),
            "{what}"
        );
    }
    h.render_once(BLUE, |_| {});
    assert_eq!(
        h.read_pixel(1, 1),
        BLUE,
        "the device renders after the refusals"
    );
}

/// Open the `SIZE`×`SIZE` shared texture `handle` names on `h`.
fn open_shared(h: &Harness, usage: u32, format: u32, handle: *mut c_void) -> Texture<'_> {
    let (hr, texture) = try_open(h, (SIZE, SIZE), 1, usage, format, handle);
    assert_eq!(hr, D3D_OK, "an open of a shared handle");
    texture.expect("an open hands out a texture")
}

/// A Direct3D 11 hardware device whose runtime shares its textures through Metal.
fn direct3d_11() -> D3d11Device {
    let device = D3d11Device::create();
    assert!(
        device.shares_through_metal(),
        "the Direct3D 11 runtime of this process does not share its textures through Metal, so \
         no extended device can open them"
    );
    device
}

/// A shared `SIZE`×`SIZE` Direct3D 11 texture and its `GetSharedHandle` handle, as a slot value.
fn shared_texture(d3d11: &D3d11Device) -> (D3d11Texture<'_>, *mut c_void) {
    let (texture, handle) = d3d11.create_shared_texture(SIZE, SIZE);
    assert!(
        u32::try_from(handle).is_ok_and(|handle| handle & D3DKMT_GLOBAL_HANDLE_MASK != 0),
        "GetSharedHandle hands out a D3DKMT global handle, got {handle:#x}"
    );
    (texture, core::ptr::without_provenance_mut::<c_void>(handle))
}

/// The six vertices of a quad over the clip-space columns `left..right`, the whole texture on it.
fn textured_quad(left: f32, right: f32) -> [TexturedVertex; 6] {
    [
        (left, 1.0, 0.0, 0.0),
        (right, 1.0, 1.0, 0.0),
        (left, -1.0, 0.0, 1.0),
        (right, 1.0, 1.0, 0.0),
        (right, -1.0, 1.0, 1.0),
        (left, -1.0, 0.0, 1.0),
    ]
    .map(|(x, y, u, v)| TexturedVertex {
        x,
        y,
        z: 0.5,
        color: WHITE,
        u,
        v,
    })
}

/// The six vertices of an untextured quad over `left..right` at depth `z`.
fn color_quad(left: f32, right: f32, z: f32, color: u32) -> [PosColorVertex; 6] {
    [
        (left, 1.0),
        (right, 1.0),
        (left, -1.0),
        (right, 1.0),
        (right, -1.0),
        (left, -1.0),
    ]
    .map(|(x, y)| PosColorVertex { x, y, z, color })
}

/// Bind `texture` at stage 0 so a draw outputs `color_arg` of its point-sampled texels.
///
/// The output alpha is the white vertex colour's, so the back buffer's
/// unused alpha channel reads back opaque whatever alpha the texels hold.
fn bind_for_sampling(h: &Harness, texture: &Texture<'_>, color_arg: u32) {
    assert_eq!(h.set_texture(0, texture), D3D_OK, "SetTexture");
    h.select_texture_stage(0);
    assert_eq!(
        h.set_texture_stage_state(0, D3DTSS_COLORARG1, color_arg),
        D3D_OK
    );
    assert_eq!(
        h.set_texture_stage_state(0, D3DTSS_ALPHAARG1, D3DTA_DIFFUSE),
        D3D_OK
    );
    assert_eq!(
        h.set_sampler_state(0, D3DSAMP_MINFILTER, D3DTEXF_POINT),
        D3D_OK
    );
    assert_eq!(
        h.set_sampler_state(0, D3DSAMP_MAGFILTER, D3DTEXF_POINT),
        D3D_OK
    );
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), D3D_OK);
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1), D3D_OK);
}

/// Draw `texture` over the whole back buffer, its texels' `color_arg`, and read the centre.
fn sample_center_as(h: &Harness, texture: &Texture<'_>, color_arg: u32) -> u32 {
    bind_for_sampling(h, texture, color_arg);
    h.render_once(BLACK, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &textured_quad(-1.0, 1.0)),
            D3D_OK,
            "draw"
        );
    });
    h.read_pixel(320, 240)
}

/// Draw `texture` over the whole back buffer and read its centre.
fn sample_center(h: &Harness, texture: &Texture<'_>) -> u32 {
    sample_center_as(h, texture, D3DTA_TEXTURE)
}

/// The texel at `(x, y)` of a `SIZE`×`SIZE` render-target texture, read back through `h`.
fn read_back_at(h: &Harness, texture: &Texture<'_>, x: u32, y: u32) -> u32 {
    let level = texture.surface_level(0);
    let sysmem = h.create_offscreen_plain_surface(SIZE, SIZE, D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM);
    assert_eq!(
        h.get_render_target_data_hr(&level, &sysmem),
        D3D_OK,
        "GetRenderTargetData of a shared render target"
    );
    let lock = sysmem.lock_rect(D3DLOCK_READONLY);
    let row = usize::try_from(lock.pitch()).expect("positive pitch") / 4;
    let at = row * usize::try_from(y).expect("u32 fits usize") + usize::try_from(x).expect("fits");
    lock.as_u32(at + 1)[at]
}

/// The centre texel of a `SIZE`×`SIZE` render-target texture, read back through `h`.
fn read_back(h: &Harness, texture: &Texture<'_>) -> u32 {
    read_back_at(h, texture, SIZE / 2, SIZE / 2)
}

/// The centre texel of `texture`'s level 0, read through a `D3DLOCK_READONLY` `LockRect`.
fn lock_center(texture: &Texture<'_>) -> u32 {
    let lock = texture.lock_rect(0, D3DLOCK_READONLY);
    let row = usize::try_from(lock.pitch()).expect("positive pitch") / 4;
    let half = usize::try_from(SIZE / 2).expect("u32 fits usize");
    let at = row * half + half;
    lock.as_u32(at + 1)[at]
}

/// Clear `texture`, a render target of `h`, to `color`, and read it back.
fn fill(h: &Harness, texture: &Texture<'_>, color: u32) {
    let level = texture.surface_level(0);
    let back_buffer = h.render_target(0);
    assert_eq!(h.set_render_target(0, &level), D3D_OK, "bind the texture");
    assert_eq!(h.clear_target(color), D3D_OK, "clear the texture");
    assert_eq!(
        h.set_render_target(0, &back_buffer),
        D3D_OK,
        "bind the back buffer again"
    );
    assert_eq!(read_back(h, texture), color, "the device's own read-back");
}

/// A Direct3D 11 texture's global handle opens on an extended device as the same pixels.
#[test]
fn a_direct3d_11_shared_texture_opens_on_an_extended_device() {
    let h = extended();
    let d3d11 = direct3d_11();
    let (texture, handle) = shared_texture(&d3d11);
    let opened = open_shared(&h, 0, D3DFMT_A8R8G8B8, handle);

    d3d11.clear(&texture, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(sample_center(&h, &opened), RED, "what Direct3D 11 drew");
    d3d11.clear(&texture, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(
        sample_center(&h, &opened),
        BLUE,
        "its next frame, through the same open"
    );
}

/// A texture opened as a render target is drawn into and read back by the extended device too.
#[test]
fn an_opened_render_target_takes_what_either_runtime_draws() {
    let h = extended();
    let d3d11 = direct3d_11();
    let (texture, handle) = shared_texture(&d3d11);
    let opened = open_shared(&h, D3DUSAGE_RENDERTARGET, D3DFMT_A8R8G8B8, handle);

    fill(&h, &opened, GREEN);
    assert_eq!(sample_center(&h, &opened), GREEN, "what the device drew");
    d3d11.clear(&texture, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        sample_center(&h, &opened),
        RED,
        "what Direct3D 11 drew over it"
    );
    assert_eq!(read_back(&h, &opened), RED, "the same, read back");
}

/// Several opens of one handle, on one device and on another, are one storage.
///
/// The X8R8G8B8 open samples the texels Direct3D 11 wrote with zero alpha
/// as opaque, and the A8R8G8B8 open of the same storage as transparent.
#[test]
fn one_handle_opens_more_than_once() {
    let first_device = extended();
    let second_device = extended();
    let d3d11 = direct3d_11();
    let (texture, handle) = shared_texture(&d3d11);
    let first = open_shared(&first_device, 0, D3DFMT_A8R8G8B8, handle);
    let second = open_shared(&first_device, 0, D3DFMT_X8R8G8B8, handle);
    let painter = open_shared(
        &second_device,
        D3DUSAGE_RENDERTARGET,
        D3DFMT_A8R8G8B8,
        handle,
    );

    d3d11.clear(&texture, [0.0, 0.0, 1.0, 0.0]);
    assert_eq!(sample_center(&first_device, &first), BLUE, "the first open");
    assert_eq!(
        sample_center(&first_device, &second),
        BLUE,
        "the second open"
    );
    let alpha = D3DTA_TEXTURE | D3DTA_ALPHAREPLICATE;
    assert_eq!(
        sample_center_as(&first_device, &first, alpha),
        BLACK,
        "the A8R8G8B8 open samples the zero alpha Direct3D 11 wrote"
    );
    assert_eq!(
        sample_center_as(&first_device, &second, alpha),
        WHITE,
        "the X8R8G8B8 open samples it opaque"
    );
    // The read-back in `fill` has the other device's clear finished on the
    // GPU before the first device samples.
    fill(&second_device, &painter, GREEN);
    assert_eq!(
        sample_center(&first_device, &first),
        GREEN,
        "what another extended device rendered through its own open"
    );
}

/// An open released before any frame carried it leaves its device working.
#[test]
fn an_opened_texture_released_before_its_first_frame_leaves_the_device_working() {
    let h = extended();
    let d3d11 = direct3d_11();
    let (texture, handle) = shared_texture(&d3d11);
    drop(open_shared(
        &h,
        D3DUSAGE_RENDERTARGET,
        D3DFMT_A8R8G8B8,
        handle,
    ));
    h.render_once(GREEN, |_| {});
    assert_eq!(h.read_pixel(1, 1), GREEN);

    let opened = open_shared(&h, 0, D3DFMT_A8R8G8B8, handle);
    d3d11.clear(&texture, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        sample_center(&h, &opened),
        RED,
        "the handle opens again and the open sees what is drawn after it"
    );
}

/// An open at another extent than the shared texture's is an invalid call.
#[test]
fn an_open_at_another_extent_is_an_invalid_call() {
    let h = extended();
    let d3d11 = direct3d_11();
    let (texture, handle) = shared_texture(&d3d11);
    for size in [(SIZE / 2, SIZE), (SIZE, SIZE * 2)] {
        let (hr, opened) = try_open(&h, size, 1, 0, D3DFMT_A8R8G8B8, handle);
        assert_eq!(
            (hr, opened.is_none()),
            (D3DERR_INVALIDCALL, true),
            "{}x{}",
            size.0,
            size.1
        );
    }

    let opened = open_shared(&h, 0, D3DFMT_A8R8G8B8, handle);
    d3d11.clear(&texture, [0.0, 1.0, 0.0, 1.0]);
    assert_eq!(
        sample_center(&h, &opened),
        GREEN,
        "the refusals left the handle as it was"
    );
}

/// An open drawn and released in one frame keeps its storage until that frame's draw is done.
#[test]
fn a_shared_texture_drawn_and_released_in_one_frame_still_draws() {
    let h = extended();
    let d3d11 = direct3d_11();
    let (texture, handle) = shared_texture(&d3d11);
    d3d11.clear(&texture, [0.0, 1.0, 0.0, 1.0]);
    let opened = open_shared(&h, 0, D3DFMT_A8R8G8B8, handle);

    bind_for_sampling(&h, &opened, D3DTA_TEXTURE);
    h.render_once(BLACK, move |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &textured_quad(-1.0, 1.0)),
            D3D_OK,
            "draw"
        );
        assert_eq!(d.clear_texture(0), D3D_OK, "unbind the texture");
        drop(opened);
    });
    assert_eq!(
        h.read_pixel(320, 240),
        GREEN,
        "the draw before the release sampled what Direct3D 11 drew"
    );
}

/// Every `LockRect` of an opened texture reads what Direct3D 11 last drew, not only the first.
#[test]
fn a_lock_of_an_opened_texture_reads_what_direct3d_11_drew() {
    let h = extended();
    let d3d11 = direct3d_11();
    let (texture, handle) = shared_texture(&d3d11);
    let opened = open_shared(&h, 0, D3DFMT_A8R8G8B8, handle);

    d3d11.clear(&texture, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(lock_center(&opened), RED, "the first lock");
    d3d11.clear(&texture, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(
        lock_center(&opened),
        BLUE,
        "a second lock, after Direct3D 11 drew again"
    );
}

/// A partial `LockRect` write replaces the texels inside its rect and keeps Direct3D 11's outside.
///
/// The texture is drawn over the 640×480 back buffer, ten pixels by seven
/// and a half per texel, so each probe sits several pixels inside its texel.
#[test]
fn a_partial_update_keeps_direct3d_11_pixels_outside_its_rect() {
    const EDGE: u32 = SIZE / 4;
    let h = extended();
    let d3d11 = direct3d_11();
    let (texture, handle) = shared_texture(&d3d11);
    let opened = open_shared(&h, 0, D3DFMT_A8R8G8B8, handle);
    d3d11.clear(&texture, [1.0, 0.0, 0.0, 1.0]);

    let inner = SIZE - 2 * EDGE;
    let rect = [EDGE, EDGE, SIZE - EDGE, SIZE - EDGE].map(|v| i32::try_from(v).expect("fits"));
    let inner = usize::try_from(inner).expect("u32 fits usize");
    {
        let mut lock = opened.lock_rect_partial(0, &rect, 0);
        lock.write_u32_rect(inner, inner, &vec![GREEN; inner * inner]);
    }

    bind_for_sampling(&h, &opened, D3DTA_TEXTURE);
    h.render_once(BLACK, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &textured_quad(-1.0, 1.0)),
            D3D_OK,
            "draw"
        );
    });
    for (x, y, expected, what) in [
        (325, 244, GREEN, "inside the rect, the write"),
        (
            45,
            34,
            RED,
            "above and left of the rect, Direct3D 11's texels",
        ),
        (
            605,
            454,
            RED,
            "below and right of the rect, Direct3D 11's texels",
        ),
        (325, 34, RED, "above the rect, Direct3D 11's texels"),
    ] {
        assert_eq!(h.read_pixel(x, y), expected, "({x}, {y}): {what}");
    }
}

/// A write into an opened texture between two draws that sample it reaches only the second.
///
/// The write is an `UpdateSurface` of the whole level, which replaces every
/// texel and so reads nothing back: no read back flushes the frame between
/// the two draws, and the upload has to keep its place in the frame itself.
#[test]
fn an_upload_after_a_draw_that_sampled_a_shared_texture_reaches_only_later_draws() {
    let h = extended();
    let d3d11 = direct3d_11();
    let (texture, handle) = shared_texture(&d3d11);
    let opened = open_shared(&h, 0, D3DFMT_A8R8G8B8, handle);
    d3d11.clear(&texture, [1.0, 0.0, 0.0, 1.0]);
    let texels = usize::try_from(SIZE).expect("u32 fits usize");
    let source = h.create_offscreen_plain_surface(SIZE, SIZE, D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM);
    source
        .lock_rect(0)
        .write_u32_rect(texels, texels, &vec![BLUE; texels * texels]);
    let level = opened.surface_level(0);

    bind_for_sampling(&h, &opened, D3DTA_TEXTURE);
    h.render_once(BLACK, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &textured_quad(-1.0, 0.0)),
            D3D_OK,
            "draw the left half"
        );
        assert_eq!(
            d.update_surface_hr(&source, &level),
            D3D_OK,
            "UpdateSurface of the whole level"
        );
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &textured_quad(0.0, 1.0)),
            D3D_OK,
            "draw the right half"
        );
    });
    assert_eq!(
        h.read_pixel(160, 240),
        RED,
        "the draw before the write sampled what Direct3D 11 drew"
    );
    assert_eq!(
        h.read_pixel(480, 240),
        BLUE,
        "the draw after the write sampled the write"
    );
}

/// A shared render target of the back buffer's size keeps its extent at `render.scale = 0.75`.
///
/// Bound with the device's auto depth-stencil, a depth-tested draw covers
/// the texture's whole extent: the left half keeps the nearer quad, the right
/// half the farther one, out to every corner of the texture.
#[test]
fn an_opened_render_target_at_back_buffer_size_keeps_its_extent_under_render_scale() {
    let h = Harness::create(&HarnessConfig {
        width: SIZE,
        height: SIZE,
        depth_format: Some(D3DFMT_D24S8),
        config_entries: "render.scale=0.75",
        factory: Factory::Extended,
        ..HarnessConfig::default()
    });
    let d3d11 = direct3d_11();
    let (_texture, handle) = shared_texture(&d3d11);
    let opened = open_shared(&h, D3DUSAGE_RENDERTARGET, D3DFMT_A8R8G8B8, handle);
    let level = opened.surface_level(0);
    let back_buffer = h.render_target(0);

    assert_eq!(h.set_render_target(0, &level), D3D_OK, "bind the texture");
    assert_eq!(h.set_render_state(D3DRS_ZENABLE, D3DZB_TRUE), D3D_OK);
    assert_eq!(h.set_render_state(D3DRS_ZFUNC, D3DCMP_LESS), D3D_OK);
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), D3D_OK);
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE), D3D_OK);
    h.select_diffuse_stage(0);
    assert_eq!(h.begin_scene(), D3D_OK);
    assert_eq!(
        h.clear(D3DCLEAR_TARGET | D3DCLEAR_ZBUFFER, BLUE, 1.0, 0),
        D3D_OK
    );
    assert_eq!(
        h.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &color_quad(-1.0, 0.0, 0.25, RED)),
        D3D_OK,
        "the nearer quad over the left half"
    );
    assert_eq!(
        h.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &color_quad(-1.0, 1.0, 0.5, GREEN)),
        D3D_OK,
        "the farther quad over the whole texture"
    );
    assert_eq!(h.end_scene(), D3D_OK);
    assert_eq!(
        h.set_render_target(0, &back_buffer),
        D3D_OK,
        "bind the back buffer again"
    );

    let last = SIZE - 2;
    for (x, y, expected, what) in [
        (1, 1, RED, "the top-left corner"),
        (SIZE / 4, SIZE / 2, RED, "the left half"),
        (1, last, RED, "the bottom-left corner"),
        (last, 1, GREEN, "the top-right corner"),
        (3 * SIZE / 4, SIZE / 2, GREEN, "the right half"),
        (last, last, GREEN, "the bottom-right corner"),
    ] {
        assert_eq!(
            read_back_at(&h, &opened, x, y),
            expected,
            "({x}, {y}), {what}"
        );
    }
}

/// A texture created shared on an extended device; its handle, checked to be a global handle.
fn created_shared(h: &Harness, usage: u32, format: u32) -> (Texture<'_>, *mut c_void) {
    let (hr, texture, handle) = try_create_shared(h, (SIZE, SIZE), 1, usage, format);
    assert_eq!(hr, D3D_OK, "a create with a null slot");
    assert!(
        u32::try_from(handle.addr()).is_ok_and(|handle| handle & D3DKMT_GLOBAL_HANDLE_MASK != 0),
        "the create writes a D3DKMT global handle to the slot, got {handle:p}"
    );
    (texture.expect("a create hands out a texture"), handle)
}

/// A texture an extended device created shared opens on another one as the same storage.
///
/// The new texture starts transparent black, as Direct3D 9 leaves a new
/// default-pool render target, and the other device sees it so before the
/// creating device does anything else: the create waits for its clear,
/// which nothing else orders before the other device's queue.
#[test]
fn a_texture_created_shared_opens_on_another_extended_device() {
    let creator = extended();
    let other_device = extended();
    let (created, handle) = created_shared(&creator, D3DUSAGE_RENDERTARGET, D3DFMT_A8R8G8B8);
    let opened = open_shared(&other_device, 0, D3DFMT_A8R8G8B8, handle);
    assert_eq!(
        sample_center_as(&other_device, &opened, D3DTA_TEXTURE | D3DTA_ALPHAREPLICATE),
        BLACK,
        "the new texture's zero alpha"
    );

    fill(&creator, &created, GREEN);
    assert_eq!(
        sample_center(&other_device, &opened),
        GREEN,
        "what the creating device drew"
    );
    let painter = open_shared(
        &other_device,
        D3DUSAGE_RENDERTARGET,
        D3DFMT_X8R8G8B8,
        handle,
    );
    fill(&other_device, &painter, RED);
    assert_eq!(
        read_back(&creator, &created),
        RED,
        "what the opening device drew, read back by the creating one"
    );
}

/// An offscreen plain surface created shared opens on another extended device as a texture.
#[test]
fn an_offscreen_plain_surface_created_shared_opens_as_a_texture() {
    let creator = extended();
    let other_device = extended();
    let mut handle: *mut c_void = core::ptr::null_mut();
    let (hr, surface) = {
        // SAFETY: the slot holds null, a request to share, so nothing is read through it.
        let shared = unsafe { SharedHandle::to(&mut handle) };
        creator.try_create_offscreen_plain_surface_shared(
            (SIZE, SIZE),
            D3DFMT_X8R8G8B8,
            D3DPOOL_DEFAULT,
            &shared,
        )
    };
    assert_eq!(hr, D3D_OK, "a create with a null slot");
    let surface = surface.expect("a create hands out a surface");
    assert_ne!(
        handle,
        core::ptr::null_mut(),
        "the create names the surface"
    );

    assert_eq!(creator.color_fill_hr(&surface, BLUE), D3D_OK, "ColorFill");
    let lock = surface.lock_rect(D3DLOCK_READONLY);
    let row = usize::try_from(lock.pitch()).expect("positive pitch") / 4;
    let half = usize::try_from(SIZE / 2).expect("u32 fits usize");
    let at = row * half + half;
    assert_eq!(
        lock.as_u32(at + 1)[at] | 0xFF00_0000,
        BLUE,
        "the fill reached the surface"
    );
    drop(lock);
    let opened = open_shared(&other_device, 0, D3DFMT_X8R8G8B8, handle);
    assert_eq!(
        sample_center(&other_device, &opened),
        BLUE,
        "what the creating device filled"
    );
}

/// A default-pool `CreateOffscreenPlainSurface` on `h` with a slot that holds `handle`.
fn try_open_plain(h: &Harness, format: u32, handle: *mut c_void) -> (i32, Option<Surface<'_>>) {
    let mut slot = handle;
    let answer = {
        // SAFETY: on a default-pool create the slot's value is a handle, which
        // the create looks up; nothing is read through it.
        let shared = unsafe { SharedHandle::to(&mut slot) };
        h.try_create_offscreen_plain_surface_shared((SIZE, SIZE), format, D3DPOOL_DEFAULT, &shared)
    };
    assert_eq!(slot, handle, "the create leaves the slot as it was");
    answer
}

/// A default-pool offscreen plain surface whose slot holds a handle opens the shared texture.
///
/// The refusals are `CreateTexture`'s: a handle that names no resource is an
/// invalid call, and a format no shared texture opens as is not available.
#[test]
fn an_offscreen_plain_surface_opens_a_shared_texture() {
    let creator = extended();
    let other_device = extended();
    let (created, handle) = created_shared(&creator, D3DUSAGE_RENDERTARGET, D3DFMT_A8R8G8B8);
    fill(&creator, &created, GREEN);

    let (hr, opened) = try_open_plain(&other_device, D3DFMT_A8R8G8B8, handle);
    assert_eq!(hr, D3D_OK, "an open through CreateOffscreenPlainSurface");
    let opened = opened.expect("an open hands out a surface");
    let lock = opened.lock_rect(D3DLOCK_READONLY);
    let row = usize::try_from(lock.pitch()).expect("positive pitch") / 4;
    let half = usize::try_from(SIZE / 2).expect("u32 fits usize");
    let at = row * half + half;
    assert_eq!(
        lock.as_u32(at + 1)[at],
        GREEN,
        "what the creating device drew"
    );
    drop(lock);

    let unknown = core::ptr::without_provenance_mut::<c_void>(UNKNOWN_HANDLE);
    for (format, stray, expected, what) in [
        (
            D3DFMT_A8R8G8B8,
            unknown,
            D3DERR_INVALIDCALL,
            "a handle that names no resource",
        ),
        (
            D3DFMT_L8,
            handle,
            D3DERR_NOTAVAILABLE,
            "a format no shared texture opens as",
        ),
    ] {
        let (hr, surface) = try_open_plain(&other_device, format, stray);
        assert_eq!((hr, surface.is_none()), (expected, true), "{what}");
    }
    other_device.render_once(BLUE, |_| {});
    assert_eq!(
        other_device.read_pixel(1, 1),
        BLUE,
        "the device renders after the refusals"
    );
}

/// A created texture's handle names nothing once the texture's final release has run.
#[test]
fn the_handle_of_a_released_shared_texture_opens_nothing() {
    let h = extended();
    let (created, handle) = created_shared(&h, 0, D3DFMT_A8R8G8B8);
    drop(open_shared(&h, 0, D3DFMT_A8R8G8B8, handle));
    drop(created);
    let (hr, texture) = try_open(&h, (SIZE, SIZE), 1, 0, D3DFMT_A8R8G8B8, handle);
    assert_eq!(
        (hr, texture.is_none()),
        (D3DERR_INVALIDCALL, true),
        "an open after the release"
    );
    h.render_once(GREEN, |_| {});
    assert_eq!(h.read_pixel(1, 1), GREEN, "the device renders after it");
}

/// A released texture's handle opens nothing while a process created during its life runs.
///
/// Wine hands out the texture's D3DKMT resource handle as inheritable, so a
/// process created with handle inheritance while the texture lives, as every
/// `std::process::Command` child is, keeps the resource and its global handle
/// alive until it exits. The child here is a suspended copy of this
/// executable, killed before any assertion, so a failure leaves no process
/// behind.
#[test]
fn a_child_process_keeps_no_released_shared_texture_open() {
    let h = extended();
    let (created, handle) = created_shared(&h, 0, D3DFMT_A8R8G8B8);
    let mut child = spawn_suspended_child();
    drop(created);
    let (hr, texture) = try_open(&h, (SIZE, SIZE), 1, 0, D3DFMT_A8R8G8B8, handle);
    let while_the_child_runs = (hr, texture.is_none());
    drop(texture);
    child.kill().expect("kill the child");
    child.wait().expect("wait for the child");
    assert_eq!(
        while_the_child_runs,
        (D3DERR_INVALIDCALL, true),
        "an open after the release, while the child holds the resource's handle"
    );
    let (hr, texture) = try_open(&h, (SIZE, SIZE), 1, 0, D3DFMT_A8R8G8B8, handle);
    assert_eq!(
        (hr, texture.is_none()),
        (D3DERR_INVALIDCALL, true),
        "an open after the child exited"
    );
    h.render_once(GREEN, |_| {});
    assert_eq!(h.read_pixel(1, 1), GREEN, "the device renders after it");
}
