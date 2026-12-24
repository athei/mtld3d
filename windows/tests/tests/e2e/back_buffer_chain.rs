//! The back buffers of an implicit swap chain that flips.
//!
//! A swap chain that flips keeps `BackBufferCount` back buffers and a front
//! buffer. Every index is a surface of its own, and `Present` moves each
//! index's image down one index: index 0 becomes the front buffer, the front
//! buffer becomes the last index. A render target bound to an index draws into
//! that index's current image.
//!
//! A frame that draws part of back buffer 0 without clearing it shows an
//! earlier frame in the rest, on a chain that flips and on one that copies.

use mtld3d_tests::{
    Factory, Harness, HarnessConfig, Surface, assert_pixel_eq, render_scale_is_identity,
};
use mtld3d_types::{
    D3D_OK, D3DERR_INVALIDCALL, D3DFMT_A8R8G8B8, D3DFMT_X8R8G8B8, D3DMULTISAMPLE_2_SAMPLES,
    D3DMULTISAMPLE_4_SAMPLES, D3DPRESENT_PARAMETERS, D3DRECT, D3DSWAPEFFECT_DISCARD,
    D3DSWAPEFFECT_FLIPEX, D3DTEXF_LINEAR, D3DTEXF_NONE, D3DTEXF_POINT,
};

use crate::{
    implicit_surface::{
        assert_the_corner_draw, draw_corner_of_the_back_buffer, draw_over_render_target_0,
    },
    render_target::read_surface_pixel,
};

const RED: u32 = 0xFFFF_0000;
pub const GREEN: u32 = 0xFF00_FF00;
const BLUE: u32 = 0xFF00_00FF;
const GREY: u32 = 0xFF80_8080;
const BLACK: u32 = 0xFF00_0000;

/// A windowed `D3DSWAPEFFECT_DISCARD` device with `back_buffers` back buffers.
pub fn discard_chain(back_buffers: u32) -> Harness {
    Harness::create(&HarnessConfig {
        swap_effect: D3DSWAPEFFECT_DISCARD,
        back_buffer_count: back_buffers,
        ..HarnessConfig::default()
    })
}

/// An extended device with a windowed `D3DSWAPEFFECT_DISCARD` chain of two back buffers.
fn extended_discard_chain() -> Harness {
    Harness::create(&HarnessConfig {
        factory: Factory::Extended,
        swap_effect: D3DSWAPEFFECT_DISCARD,
        back_buffer_count: 2,
        ..HarnessConfig::default()
    })
}

/// `Reset` parameters for a windowed `D3DSWAPEFFECT_DISCARD` chain of two back buffers.
fn two_buffer_params(h: &Harness, width: u32, height: u32) -> D3DPRESENT_PARAMETERS {
    let mut pp = h.windowed_present_params(width, height);
    pp.swap_effect = D3DSWAPEFFECT_DISCARD;
    pp.back_buffer_count = 2;
    pp
}

/// The colour of `surface` at (8, 8), alpha forced to one for an X8 format.
pub fn colour(h: &Harness, surface: &Surface<'_>) -> u32 {
    read_surface_pixel(h, surface, 8, 8) | 0xFF00_0000
}

/// Every `Present` of a three-buffer chain moves each index's image down one index.
///
/// Index 0 is filled red and index 1 green, index 2 is the render target and
/// clears blue. After the `Present` index 0 holds green and index 1 blue; a
/// grey clear and another `Present` leave blue at index 0 and grey at index
/// 1; one more `Present` brings grey to index 0.
#[test]
fn each_present_moves_every_back_buffer_index_down_one() {
    let h = discard_chain(3);
    let back_buffers = [h.back_buffer(0), h.back_buffer(1), h.back_buffer(2)];
    assert_eq!(
        h.set_render_target(0, &back_buffers[2]),
        D3D_OK,
        "bind index 2"
    );
    assert_eq!(
        h.color_fill_hr(&back_buffers[0], RED),
        D3D_OK,
        "fill index 0"
    );
    assert_eq!(
        h.color_fill_hr(&back_buffers[1], GREEN),
        D3D_OK,
        "fill index 1"
    );
    assert_eq!(h.clear_target(BLUE), D3D_OK, "clear index 2");
    assert_eq!(h.present(), D3D_OK, "first present");
    assert_pixel_eq(
        colour(&h, &back_buffers[0]),
        GREEN,
        "index 0 after one present",
    );
    assert_pixel_eq(
        colour(&h, &back_buffers[1]),
        BLUE,
        "index 1 after one present",
    );
    assert_eq!(h.clear_target(GREY), D3D_OK, "clear index 2 grey");
    assert_eq!(h.present(), D3D_OK, "second present");
    assert_pixel_eq(
        colour(&h, &back_buffers[0]),
        BLUE,
        "index 0 after two presents",
    );
    assert_pixel_eq(
        colour(&h, &back_buffers[1]),
        GREY,
        "index 1 after two presents",
    );
    assert_eq!(h.present(), D3D_OK, "third present");
    assert_pixel_eq(
        colour(&h, &back_buffers[0]),
        GREY,
        "index 0 after three presents",
    );
}

/// A multisampled two-buffer chain moves what index 1 drew to index 0 at `Present`.
///
/// Index 1 is the render target and clears grey; after the `Present` a
/// `StretchRect` of index 0 into a single-sampled target resolves that grey.
#[test]
fn a_multisampled_chain_moves_index_one_to_index_zero() {
    let h = Harness::create(&HarnessConfig {
        swap_effect: D3DSWAPEFFECT_DISCARD,
        back_buffer_count: 2,
        multi_sample_type: D3DMULTISAMPLE_2_SAMPLES,
        ..HarnessConfig::default()
    });
    let back_buffers = [h.back_buffer(0), h.back_buffer(1)];
    assert_eq!(
        h.set_render_target(0, &back_buffers[1]),
        D3D_OK,
        "bind index 1"
    );
    assert_eq!(h.clear_target(GREY), D3D_OK, "clear index 1 grey");
    assert_eq!(h.present(), D3D_OK, "present");
    let (width, height) = h.dims();
    let resolved = h.create_render_target(width, height, D3DFMT_A8R8G8B8);
    assert_eq!(
        h.stretch_rect(&back_buffers[0], &resolved, D3DTEXF_POINT),
        D3D_OK,
        "resolve index 0"
    );
    assert_pixel_eq(
        colour(&h, &resolved),
        GREY,
        "index 0 holds what index 1 drew",
    );
}

/// Every back-buffer index is a surface of its own that pins the device while held.
///
/// Index 0 is the default render target. Each index hands back the same
/// object on every call, and each one held adds one device reference that its
/// release gives back.
#[test]
fn every_back_buffer_index_is_its_own_surface_and_pins_the_device() {
    let h = discard_chain(3);
    let before = h.device_refcount();
    let back_buffers = [h.back_buffer(0), h.back_buffer(1), h.back_buffer(2)];
    assert_eq!(
        back_buffers[0].as_ptr(),
        h.render_target(0).as_ptr(),
        "index 0 is the default render target"
    );
    assert_ne!(
        back_buffers[0].as_ptr(),
        back_buffers[1].as_ptr(),
        "indices 0 and 1"
    );
    assert_ne!(
        back_buffers[1].as_ptr(),
        back_buffers[2].as_ptr(),
        "indices 1 and 2"
    );
    assert_ne!(
        back_buffers[0].as_ptr(),
        back_buffers[2].as_ptr(),
        "indices 0 and 2"
    );
    assert_eq!(
        h.back_buffer(1).as_ptr(),
        back_buffers[1].as_ptr(),
        "index 1 hands back one object"
    );
    assert_eq!(
        h.device_refcount(),
        before + 3,
        "each held index pins the device once"
    );
    drop(back_buffers);
    assert_eq!(
        h.device_refcount(),
        before,
        "their releases give the references back"
    );
}

/// A render target bound to index 2 draws into that index's image after every `Present`.
///
/// The red clear moves to index 1 at the `Present`; the green clear after it
/// lands in index 2's new image and leaves index 1 red, and the next
/// `Present` moves it to index 1.
#[test]
fn a_render_target_bound_to_index_two_follows_that_index_across_present() {
    let h = discard_chain(3);
    let back_buffers = [h.back_buffer(0), h.back_buffer(1), h.back_buffer(2)];
    assert_eq!(
        h.set_render_target(0, &back_buffers[2]),
        D3D_OK,
        "bind index 2"
    );
    assert_eq!(h.clear_target(RED), D3D_OK, "clear red");
    assert_eq!(h.present(), D3D_OK, "first present");
    assert_eq!(
        h.render_target(0).as_ptr(),
        back_buffers[2].as_ptr(),
        "index 2 stays the render target"
    );
    assert_eq!(h.clear_target(GREEN), D3D_OK, "clear green");
    assert_pixel_eq(
        colour(&h, &back_buffers[2]),
        GREEN,
        "index 2 holds the green clear",
    );
    assert_pixel_eq(
        colour(&h, &back_buffers[1]),
        RED,
        "index 1 holds the red clear",
    );
    assert_eq!(h.present(), D3D_OK, "second present");
    assert_pixel_eq(
        colour(&h, &back_buffers[1]),
        GREEN,
        "the green clear moved to index 1",
    );
}

/// A `StretchRect` that scales between two back-buffer indices copies.
///
/// Two indices are two surfaces over two images, so D3D9 stretches between
/// them as between any two render targets.
#[test]
fn a_stretch_between_two_back_buffer_indices_copies() {
    let h = discard_chain(2);
    let back_buffers = [h.back_buffer(0), h.back_buffer(1)];
    assert_eq!(
        h.color_fill_hr(&back_buffers[1], GREEN),
        D3D_OK,
        "fill index 1"
    );
    assert_eq!(
        h.color_fill_hr(&back_buffers[0], RED),
        D3D_OK,
        "fill index 0"
    );
    let half = D3DRECT {
        x1: 0,
        y1: 0,
        x2: 32,
        y2: 32,
    };
    let whole = D3DRECT {
        x1: 0,
        y1: 0,
        x2: 64,
        y2: 64,
    };
    assert_eq!(
        h.stretch_rect_regions(
            &back_buffers[1],
            &half,
            &back_buffers[0],
            &whole,
            D3DTEXF_LINEAR
        ),
        D3D_OK,
        "stretch index 1 onto index 0"
    );
    assert_pixel_eq(
        colour(&h, &back_buffers[0]),
        GREEN,
        "index 0 holds index 1's green",
    );
    assert_pixel_eq(
        colour(&h, &back_buffers[1]),
        GREEN,
        "index 1 keeps its green",
    );
}

/// A `FLIPEX` chain of 30 back buffers keeps 30 surfaces and moves each one down at `Present`.
#[test]
fn a_flipex_chain_of_thirty_back_buffers_moves_each_index_down() {
    let h = Harness::create(&HarnessConfig {
        factory: Factory::Extended,
        ..HarnessConfig::default()
    });
    let (width, height) = h.dims();
    let mut pp = h.windowed_present_params(width, height);
    pp.swap_effect = D3DSWAPEFFECT_FLIPEX;
    pp.back_buffer_count = 30;
    assert_eq!(
        h.reset_params(&mut pp),
        D3D_OK,
        "Reset to FLIPEX with 30 back buffers"
    );
    let first = h.back_buffer(0);
    let last = h.back_buffer(29);
    assert_ne!(first.as_ptr(), last.as_ptr(), "indices 0 and 29");
    let second = h.back_buffer(1);
    assert_eq!(h.color_fill_hr(&second, BLUE), D3D_OK, "fill index 1");
    assert_eq!(h.clear_target(RED), D3D_OK, "clear index 0");
    assert_eq!(h.present(), D3D_OK, "present");
    assert_pixel_eq(colour(&h, &first), BLUE, "index 1's blue moved to index 0");
    assert_pixel_eq(
        h.read_front_pixel(8, 8) | 0xFF00_0000,
        RED,
        "the front buffer",
    );
}

/// A held back buffer at index 1 keeps its pixels across an extended device's `Reset`.
///
/// The `Reset` hands the held surface the textures it named and gives the
/// chain new ones, so the surface still reads its green fill and index 1 is a
/// new surface.
#[test]
fn a_held_back_buffer_at_index_one_keeps_its_pixels_across_an_extended_reset() {
    let h = extended_discard_chain();
    let (width, height) = h.dims();
    let held = h.back_buffer(1);
    assert_eq!(h.color_fill_hr(&held, GREEN), D3D_OK, "fill index 1");
    assert_eq!(h.clear_target(RED), D3D_OK, "clear index 0");
    let mut pp = two_buffer_params(&h, width, height);
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "Reset with index 1 held");
    assert_ne!(
        held.as_ptr(),
        h.back_buffer(1).as_ptr(),
        "index 1 is a new surface"
    );
    assert_pixel_eq(colour(&h, &held), GREEN, "the held surface keeps its fill");
}

/// A detached back buffer without a texture, bound as render target 0, follows back buffer 0.
///
/// A `Reset` to a size Metal refuses leaves the chain without buffers, so a
/// `GetBackBuffer(0)` after it names no texture; the next `Reset` detaches
/// that held surface. Bound as render target 0 it binds back buffer 0, as a
/// render target without a texture does. After a `Present` the binding names
/// the new back buffer 0: the green clear lands there, and the front buffer
/// keeps the red frame presented.
#[test]
fn a_bound_surface_without_a_texture_follows_back_buffer_zero_across_present() {
    const OVERSIZE: u32 = 0xffff;
    let h = extended_discard_chain();
    let (width, height) = h.dims();
    let mut refused = two_buffer_params(&h, OVERSIZE, OVERSIZE);
    assert_eq!(
        h.reset_params(&mut refused),
        D3DERR_INVALIDCALL,
        "a back buffer Metal refuses fails the Reset"
    );
    let detached = h.back_buffer(0);
    let mut pp = two_buffer_params(&h, width, height);
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "Reset rebuilds the chain");
    assert_ne!(
        detached.as_ptr(),
        h.back_buffer(0).as_ptr(),
        "the held surface left the chain"
    );
    assert_eq!(
        h.set_render_target(0, &detached),
        D3D_OK,
        "bind the detached surface"
    );
    assert_eq!(h.clear_target(RED), D3D_OK, "clear red");
    assert_eq!(h.present(), D3D_OK, "present");
    assert_eq!(h.clear_target(GREEN), D3D_OK, "clear green");
    let back_buffer = h.back_buffer(0);
    assert_pixel_eq(
        colour(&h, &back_buffer),
        GREEN,
        "back buffer 0 takes the green clear",
    );
    // The front-buffer read sizes its copy from render target 0, which the
    // detached surface reports at the refused size.
    assert_eq!(
        h.set_render_target(0, &back_buffer),
        D3D_OK,
        "bind back buffer 0"
    );
    assert_pixel_eq(
        h.read_front_pixel(8, 8) | 0xFF00_0000,
        RED,
        "the front buffer keeps the presented frame",
    );
}

/// A `Reset` that changes the back-buffer count rebuilds the chain at the new count.
///
/// One windowed `DISCARD` back buffer is one surface that does not flip; a
/// `Reset` to three makes three surfaces that move down at `Present`, and a
/// `Reset` back to one leaves one surface that keeps what it drew.
#[test]
fn a_reset_that_changes_the_back_buffer_count_rebuilds_the_chain() {
    let h = discard_chain(1);
    let (width, height) = h.dims();
    let mut three = h.windowed_present_params(width, height);
    three.back_buffer_count = 3;
    assert_eq!(
        h.reset_params(&mut three),
        D3D_OK,
        "Reset to three back buffers"
    );
    {
        let back_buffers = [h.back_buffer(0), h.back_buffer(1), h.back_buffer(2)];
        assert_ne!(
            back_buffers[0].as_ptr(),
            back_buffers[2].as_ptr(),
            "indices 0 and 2"
        );
        assert_eq!(
            h.color_fill_hr(&back_buffers[1], GREEN),
            D3D_OK,
            "fill index 1"
        );
        assert_eq!(h.clear_target(RED), D3D_OK, "clear index 0");
        assert_eq!(h.present(), D3D_OK, "present");
        assert_pixel_eq(
            colour(&h, &back_buffers[0]),
            GREEN,
            "index 1 moved to index 0",
        );
    }
    let mut one = h.windowed_present_params(width, height);
    one.back_buffer_count = 1;
    assert_eq!(
        h.reset_params(&mut one),
        D3D_OK,
        "Reset back to one back buffer"
    );
    assert_eq!(h.clear_target(BLUE), D3D_OK, "clear blue");
    assert_eq!(h.present(), D3D_OK, "present");
    assert_pixel_eq(
        colour(&h, &h.back_buffer(0)),
        BLUE,
        "one back buffer keeps what it drew",
    );
}

/// A partial draw with no clear keeps the presented frame on a `DISCARD` chain that copies.
///
/// The chain has one texture, so the frame after a `Present` draws over the
/// frame that was presented.
#[test]
fn a_partial_frame_without_a_clear_keeps_the_presented_frame() {
    let h = discard_chain(1);
    draw_over_render_target_0(&h, BLUE);
    assert_eq!(h.present(), D3D_OK, "present the blue frame");
    draw_corner_of_the_back_buffer(&h, RED, GREEN);
    assert_the_corner_draw(&h, GREEN, BLUE, render_scale_is_identity());
}

/// A partial draw with no clear keeps the frame its buffer last held on a chain that flips.
///
/// Two back buffers and a front buffer: the fourth frame draws into the
/// texture the first was presented from. The next frame draws into the
/// second one's.
#[test]
fn a_partial_frame_without_a_clear_keeps_the_frame_its_buffer_held() {
    let h = discard_chain(2);
    for color in [BLUE, GREY, RED] {
        draw_over_render_target_0(&h, color);
        assert_eq!(h.present(), D3D_OK, "present {color:#010x}");
    }
    for kept in [BLUE, GREY] {
        draw_corner_of_the_back_buffer(&h, RED, GREEN);
        assert_the_corner_draw(&h, GREEN, kept, render_scale_is_identity());
        assert_eq!(h.present(), D3D_OK, "present over {kept:#010x}");
    }
}

/// The first frame after creation and after a `Reset` that rebuilds the chain draws over black.
#[test]
fn a_partial_first_frame_without_a_clear_draws_over_black() {
    let h = discard_chain(1);
    draw_corner_of_the_back_buffer(&h, RED, GREEN);
    assert_the_corner_draw(&h, GREEN, BLACK, render_scale_is_identity());
    assert_eq!(h.present(), D3D_OK, "present");
    let (width, height) = h.dims();
    let mut pp = two_buffer_params(&h, width, height);
    assert_eq!(h.reset_params(&mut pp), D3D_OK, "Reset to two back buffers");
    draw_corner_of_the_back_buffer(&h, RED, GREEN);
    assert_the_corner_draw(&h, GREEN, BLACK, render_scale_is_identity());
}

/// A partial draw with no clear on a multisampled back buffer whose samples `Present` dropped.
///
/// The submission that presents a multisampled `DISCARD` back buffer drops the
/// samples it drew, so the next frame draws over black. The first frame is
/// read back and drawn again before its `Present`: the read-back stores blue
/// samples, so a load of the dropped ones could show them.
#[test]
fn a_multisampled_partial_frame_without_a_clear_draws_over_black() {
    partial_multisampled_frame(true, BLACK);
}

/// A partial draw with no clear on a multisampled back buffer that kept its samples.
///
/// The read-back stores the samples, and the submission that presents the
/// frame draws nothing, so it drops none and the next frame loads them.
#[test]
fn a_multisampled_partial_frame_without_a_clear_keeps_stored_samples() {
    partial_multisampled_frame(false, BLUE);
}

/// A blue frame read back and presented, then a corner drawn over what is left, `kept`.
///
/// `draw_after_read_back` fills the back buffer blue again between the
/// read-back and the `Present`.
fn partial_multisampled_frame(draw_after_read_back: bool, kept: u32) {
    let h = Harness::create(&HarnessConfig {
        swap_effect: D3DSWAPEFFECT_DISCARD,
        multi_sample_type: D3DMULTISAMPLE_4_SAMPLES,
        ..HarnessConfig::default()
    });
    let (width, height) = h.dims();
    let back_buffer = h.back_buffer(0);
    let resolved = h.create_render_target(width, height, D3DFMT_X8R8G8B8);
    let resolve = || {
        assert_eq!(
            h.stretch_rect(&back_buffer, &resolved, D3DTEXF_NONE),
            D3D_OK,
            "resolve the back buffer"
        );
    };
    draw_over_render_target_0(&h, BLUE);
    resolve();
    assert_pixel_eq(colour(&h, &resolved), BLUE, "the first frame");
    if draw_after_read_back {
        draw_over_render_target_0(&h, BLUE);
    }
    assert_eq!(h.present(), D3D_OK, "present the first frame");
    draw_corner_of_the_back_buffer(&h, RED, GREEN);
    resolve();
    assert_eq!(h.set_render_target(0, &resolved), D3D_OK);
    assert_the_corner_draw(&h, GREEN, kept, render_scale_is_identity());
}
