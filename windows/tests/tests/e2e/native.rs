//! The tests that need the native build: `AppKit` views, the layer's cursor, the main thread.
//!
//! A test lives here when it checks what only `libd3d9.dylib` does: the
//! refusals of what a host owns or the build leaves out, a back buffer that
//! follows its `NSView`, the `NSCursor` the layer puts over its view, the
//! threads `AppKit` work runs on, the host's Lock memory source and the
//! frame limit a host sets on a running device. The tests reach `AppKit` and
//! those exports only through `mtld3d_tests::os`. A
//! test that counts the drawables its presents acquired, reads `AppKit`'s
//! current cursor, which belongs to the process, or names a Lock memory
//! source, which a process names once, runs its workload in a child process
//! of its own. The tree is
//! declared once, in `main.rs`, so no file in it carries a platform `cfg` of
//! its own; this file declares it and holds the helpers its files share.

use mtld3d_tests::{Harness, RhwVertex};
use mtld3d_types::{
    D3D_OK, D3DCULL_NONE, D3DFVF_DIFFUSE, D3DFVF_XYZRHW, D3DPT_TRIANGLELIST, D3DRS_CULLMODE,
    D3DRS_LIGHTING,
};

use crate::device::{
    DRAWABLE_LOG_FILTER, PRESENT_OCCLUDED, PRIVATE_LOG_FILTER, run_in_private_log_child_with,
    running_as,
};

mod cursor;
mod frame_limit;
mod lifecycle;
mod lock_memory;
mod refusals;
mod shared_index_pages;
mod threads;
mod view_resize;

/// The colour [`render_checks`] clears to, as an X8R8G8B8 texel.
pub const CLEAR_COLOR: u32 = 0x00FF_0000;

/// The colour [`render_checks`] draws its triangle in, as an X8R8G8B8 texel.
pub const TRIANGLE_COLOR: u32 = 0x0000_FF00;

/// Run `workload` in a child process of its own that counts its drawables.
///
/// The child logs every drawable the presenter acquires and has the
/// presenter acquire them for its hidden windows (`debug.presentOccluded`).
/// In the child itself, `workload` runs; in the suite's process, the child is
/// started and has to pass its one test.
pub fn in_drawable_child(child: &str, workload: impl FnOnce()) {
    in_child(child, DRAWABLE_LOG_FILTER, PRESENT_OCCLUDED, workload);
}

/// Run `workload` in a child process of its own with the suite's configuration.
///
/// For a test that reads or sets `AppKit`'s current cursor, which belongs to
/// the process, so another test's cursor cannot be read as its own, for one
/// that names the process's Lock memory source, and for one that counts lines
/// of the process log.
pub fn in_plain_child(child: &str, workload: impl FnOnce()) {
    in_child(child, PRIVATE_LOG_FILTER, "", workload);
}

/// The size of the device's back buffer.
///
/// # Panics
///
/// Panics when the back buffer cannot be described.
pub fn back_buffer_size(h: &Harness) -> (u32, u32) {
    let (hr, desc) = h.back_buffer(0).desc();
    assert_eq!(hr, D3D_OK, "GetDesc of the back buffer");
    (desc.width, desc.height)
}

/// The texel of render target 0, the back buffer wherever it is read here, at (`x`, `y`).
///
/// Colour only: the back buffer is X8R8G8B8, whose unused byte reads as anything.
///
/// # Panics
///
/// Panics when a step of the read-back fails.
pub fn back_buffer_texel(h: &Harness, x: u32, y: u32) -> u32 {
    h.read_pixel(x, y) & 0x00FF_FFFF
}

/// Clear, draw and read back on a back buffer of `size`, then present.
///
/// The clear reads back at the far corner; the triangle covering the
/// top-left half reads back inside it and leaves the far corner cleared.
///
/// # Panics
///
/// Panics when a call fails or a texel reads back otherwise.
pub fn render_checks(h: &Harness, size: (u32, u32)) {
    let (width, height) = size;
    assert_eq!(back_buffer_size(h), size, "the back buffer's size");
    assert_eq!(h.clear_target(0xFF00_0000 | CLEAR_COLOR), D3D_OK, "Clear");
    assert_eq!(
        back_buffer_texel(h, width - 1, height - 1),
        CLEAR_COLOR,
        "the clear reads back at {width}x{height}"
    );
    let (w, hgt) = (pixel_coordinate(width), pixel_coordinate(height));
    let vertex = |x, y| RhwVertex {
        x,
        y,
        z: 0.5,
        rhw: 1.0,
        color: 0xFF00_0000 | TRIANGLE_COLOR,
    };
    let vertices = [vertex(0.0, 0.0), vertex(w, 0.0), vertex(0.0, hgt)];
    assert_eq!(h.set_render_state(D3DRS_CULLMODE, D3DCULL_NONE), D3D_OK);
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), D3D_OK);
    assert_eq!(h.set_fvf(D3DFVF_XYZRHW | D3DFVF_DIFFUSE), D3D_OK);
    assert_eq!(h.begin_scene(), D3D_OK, "BeginScene");
    assert_eq!(
        h.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &vertices),
        D3D_OK,
        "DrawPrimitiveUP"
    );
    assert_eq!(h.end_scene(), D3D_OK, "EndScene");
    assert_eq!(
        (
            back_buffer_texel(h, width / 4, height / 4),
            back_buffer_texel(h, width - 1, height - 1),
        ),
        (TRIANGLE_COLOR, CLEAR_COLOR),
        "a triangle reads back inside and outside at {width}x{height}"
    );
    assert_eq!(h.present(), D3D_OK, "Present at {width}x{height}");
}

/// Run `workload` here when this process is the child `child`, else start that child.
fn in_child(child: &str, filter: &str, entries: &str, workload: impl FnOnce()) {
    if running_as(child) {
        workload();
    } else {
        run_in_private_log_child_with(child, filter, entries);
    }
}

/// A pixel count as a vertex coordinate.
fn pixel_coordinate(value: u32) -> f32 {
    u16::try_from(value).map_or(f32::MAX, f32::from)
}
