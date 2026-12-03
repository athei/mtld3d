//! The additional swap chain tests that need Win32: `WM_SIZE`, an empty client area, `GetDC`.
//!
//! A window WPF presents through GDI sizes a DIB from `GetDesc` of the chain's
//! back buffer once, when the chain is created, and copies the back buffer
//! into it at the size it asked for.

use mtld3d_tests::os::{HarnessWin32, SurfaceDcGdi, WM_SIZE, set_window_pos};
use mtld3d_types::{D3D_OK, D3DFMT_A8R8G8B8, D3DLOCK_READONLY, D3DPOOL_SYSTEMMEM};

use crate::{
    additional_swap_chain::{GREEN, RED, gdi_chain_params, one_pixel_device, window_sized_chain},
    win32::implicit_surface::client_size,
};

const RED_COLORREF: u32 = 0x0000_00FF;

/// A zero request on a window with no client area makes a back buffer of eight texels a side.
#[test]
fn a_zero_request_on_a_window_with_no_client_area_makes_eight_texels() {
    let h = one_pixel_device();
    set_window_pos(h.hwnd(), 0, 0, 0, 0);
    assert_eq!(h.client_size(), (0, 0), "the window has no client area");
    let mut pp = gdi_chain_params(&h, 0, 0);
    let chain = h.additional_swapchain_params(&mut pp);
    assert_eq!(
        (pp.back_buffer_width, pp.back_buffer_height),
        (8, 8),
        "the resolved size reaches the caller"
    );
    let (hr, desc) = chain.back_buffer().desc();
    assert_eq!(hr, D3D_OK, "GetDesc on the chain's back buffer");
    assert_eq!((desc.width, desc.height), (8, 8), "the chain's size");
}

/// A `GetDC` of a lockable back buffer reads and writes the back buffer at its own size.
#[test]
fn a_lockable_back_buffer_hands_out_a_dc() {
    let h = one_pixel_device();
    let mut pp = gdi_chain_params(&h, 128, 128);
    let chain = h.additional_swapchain_params(&mut pp);
    let back_buffer = chain.back_buffer();
    assert_eq!(h.set_render_target(0, &back_buffer), D3D_OK);
    assert_eq!(h.clear_target(GREEN), D3D_OK, "clear the chain");
    {
        let dc = back_buffer.dc();
        assert_eq!(dc.get_pixel(100, 100), GREEN & 0x00FF_FFFF, "the DC reads");
        dc.fill_block(64, RED_COLORREF);
        assert_eq!(dc.release(), D3D_OK, "ReleaseDC");
    }
    let sysmem = h.create_offscreen_plain_surface(128, 128, D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM);
    assert_eq!(h.get_render_target_data_hr(&back_buffer, &sysmem), D3D_OK);
    let lock = sysmem.lock_rect(D3DLOCK_READONLY);
    assert_eq!(
        lock.as_u32(17)[16] | 0xFF00_0000,
        RED,
        "what GDI drew reached the back buffer"
    );
}

/// A device that presents through additional chains keeps its back buffer across a `WM_SIZE`.
///
/// The message runs on the window's thread, and such an application drives the
/// device from another one, so the resize has no safe moment to run in. The
/// application resizes its chains itself, and D3D9 changes a back buffer only
/// at `Reset`.
#[test]
fn a_device_with_an_additional_chain_keeps_its_back_buffer_across_a_resize() {
    let h = one_pixel_device();
    let (chain, width, height) = window_sized_chain(&h);
    let _ = h.send_window_message(WM_SIZE, 0, client_size(800, 600));
    let (hr, desc) = h.back_buffer(0).desc();
    assert_eq!(hr, D3D_OK);
    assert_eq!(
        (desc.width, desc.height),
        (1, 1),
        "the device's back buffer"
    );
    let (hr, desc) = chain.back_buffer().desc();
    assert_eq!(hr, D3D_OK);
    assert_eq!((desc.width, desc.height), (width, height), "the chain's");
}
