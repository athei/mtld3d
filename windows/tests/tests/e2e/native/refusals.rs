//! What the native build refuses: what a host owns, what it leaves out, a window that is no view.
//!
//! The host owns fullscreen, so `Windowed = FALSE` is an invalid call to
//! `CreateDevice` and `Reset`. A device window has to be an `NSView`: an
//! `NSWindow` named as one is an invalid call to `CreateDevice`,
//! `CreateAdditionalSwapChain` and `Reset`. `GetDC` is an invalid call, and
//! an extended device opens no shared texture.

use core::ffi::c_void;

use mtld3d_tests::{Harness, WindowStyle, create_window, destroy_window, os};
use mtld3d_types::{
    D3D_OK, D3DERR_INVALIDCALL, D3DERR_NOTAVAILABLE, D3DFMT_A8R8G8B8, D3DFMT_X8R8G8B8,
    D3DPOOL_SYSTEMMEM,
};

use crate::{d3d9ex_resources::extended, d3d9ex_shared_texture::try_open, device::windowed_params};

/// A value of a D3DKMT global handle's form; no resource is behind it.
const SHARED_HANDLE: usize = 0x4000_0002;
/// A value of another form, which is no such handle.
const NO_SHARED_HANDLE: usize = 0x10;

/// `CreateDevice` with `Windowed = FALSE` is an invalid call.
#[test]
fn create_device_with_windowed_false_is_an_invalid_call() {
    let h = Harness::factory_only();
    let mut fullscreen = windowed_params(0, 640, 480);
    fullscreen.windowed = 0;
    assert_eq!(h.create_device_hr(&mut fullscreen), D3DERR_INVALIDCALL);
}

/// `CreateDevice` on an `NSWindow` rather than a view is an invalid call.
#[test]
fn create_device_on_an_nswindow_is_an_invalid_call() {
    let h = Harness::factory_only();
    let window = create_window(320, 240, false, &WindowStyle::Borderless);
    let mut on_window = windowed_params(os::window_of(window), 0, 0);
    let hr = h.create_device_on_hr(&mut on_window);
    destroy_window(window);
    assert_eq!(hr, D3DERR_INVALIDCALL);
}

/// `CreateAdditionalSwapChain` on an `NSWindow` is an invalid call.
#[test]
fn create_additional_swap_chain_on_an_nswindow_is_an_invalid_call() {
    let h = Harness::new();
    let mut on_window = windowed_params(os::window_of(h.hwnd()), 0, 0);
    let (hr, chain) = h.try_additional_swapchain(&mut on_window);
    assert_eq!((hr, chain.is_none()), (D3DERR_INVALIDCALL, true));
}

/// `Reset` onto an `NSWindow` is an invalid call.
#[test]
fn reset_onto_an_nswindow_is_an_invalid_call() {
    let h = Harness::new();
    let mut on_window = windowed_params(os::window_of(h.hwnd()), 0, 0);
    assert_eq!(h.reset_params(&mut on_window), D3DERR_INVALIDCALL);
}

/// `Reset` with `Windowed = FALSE` is an invalid call, and a windowed `Reset` after it succeeds.
#[test]
fn reset_with_windowed_false_is_an_invalid_call() {
    let h = Harness::new();
    let mut fullscreen = windowed_params(h.hwnd(), 640, 480);
    fullscreen.windowed = 0;
    assert_eq!(h.reset_params(&mut fullscreen), D3DERR_INVALIDCALL);
    assert_eq!(h.reset(320, 240), D3D_OK, "the windowed Reset after it");
}

/// `GetDC` on a surface is an invalid call.
#[test]
fn get_dc_is_an_invalid_call() {
    let h = Harness::new();
    let surface = h.create_offscreen_plain_surface(16, 16, D3DFMT_X8R8G8B8, D3DPOOL_SYSTEMMEM);
    let (hr, _) = surface.get_dc(core::ptr::null_mut());
    assert_eq!(hr, D3DERR_INVALIDCALL);
}

/// An extended device opens no shared texture, and rejects a value that is no handle.
///
/// `INVALIDCALL` for the second shows that a create of this shape reaches the
/// open: the shapes that do not answer `NOTAVAILABLE` whatever the slot holds.
#[test]
fn an_extended_create_texture_opens_no_shared_texture() {
    let h = extended();
    let answer = |handle| {
        let handle = core::ptr::without_provenance_mut::<c_void>(handle);
        let (hr, texture) = try_open(&h, (64, 64), 1, 0, D3DFMT_A8R8G8B8, handle);
        (hr, texture.is_none())
    };
    assert_eq!(
        (answer(SHARED_HANDLE), answer(NO_SHARED_HANDLE)),
        ((D3DERR_NOTAVAILABLE, true), (D3DERR_INVALIDCALL, true))
    );
}
