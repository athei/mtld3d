//! What the native build refuses: what a host owns, what it leaves out, a window that is no view.
//!
//! The host owns fullscreen, so `Windowed = FALSE` is an invalid call to
//! `CreateDevice` and `Reset`; a `Reset` refused so leaves a plain device
//! owing a `Reset` and an extended one as it was. A device window has to be an `NSView`: an
//! `NSWindow` named as one is an invalid call to `CreateDevice`,
//! `CreateAdditionalSwapChain` and `Reset`. `GetDC` is an invalid call, and
//! an extended device opens no shared texture and creates none: a slot
//! holding null creates the texture unshared.

use core::ffi::c_void;

use mtld3d_tests::{
    Factory, Harness, HarnessConfig, WindowStyle, create_window, destroy_window, os,
};
use mtld3d_types::{
    D3D_OK, D3DERR_DEVICENOTRESET, D3DERR_INVALIDCALL, D3DERR_NOTAVAILABLE, D3DFMT_A8R8G8B8,
    D3DFMT_X8R8G8B8, D3DPOOL_SYSTEMMEM, D3DRS_LIGHTING, D3DUSAGE_RENDERTARGET,
};

use super::{in_drawable_child, render_checks};
use crate::{
    d3d9ex_resources::extended,
    d3d9ex_shared_texture::{try_create_shared, try_open},
    device::{await_acquired_drawables, windowed_params},
};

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

/// `Reset` with `Windowed = FALSE` on a plain device is an invalid call that leaves a `Reset` owed.
///
/// As any `Reset` refused past its parameter checks, it ends an open
/// state-block recording, returns the state to its defaults and leaves the
/// device needing a `Reset`, so
/// `Present` answers `D3DERR_DEVICENOTRESET` until a windowed one, after
/// which the device renders and presents at the new size.
#[test]
fn reset_with_windowed_false_is_an_invalid_call_that_owes_a_reset() {
    const SIZE: (u32, u32) = (320, 240);
    in_drawable_child("native-reset-windowed-false", || {
        let h = Harness::new();
        assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), D3D_OK);
        assert_eq!(h.begin_state_block(), D3D_OK, "BeginStateBlock");
        let mut fullscreen = windowed_params(h.hwnd(), 640, 480);
        fullscreen.windowed = 0;
        assert_eq!(h.reset_params(&mut fullscreen), D3DERR_INVALIDCALL);
        assert_eq!(
            h.render_state(D3DRS_LIGHTING),
            1,
            "the refused Reset returned the state to its defaults"
        );
        assert_eq!(
            h.begin_state_block(),
            D3D_OK,
            "the refused Reset ended the open recording"
        );
        drop(h.end_state_block());
        assert_eq!(
            h.present(),
            D3DERR_DEVICENOTRESET,
            "the device owes a Reset"
        );
        assert_eq!(
            h.reset(SIZE.0, SIZE.1),
            D3D_OK,
            "the windowed Reset after it"
        );
        render_checks(&h, SIZE);
        let lines = await_acquired_drawables(h.hwnd(), 1);
        assert_eq!(lines.len(), 1, "the Present acquired a drawable: {lines:?}");
    });
}

/// `Reset` with `Windowed = FALSE` on an extended device is an invalid call that changes nothing.
///
/// The state and the open state-block recording are kept, and the device
/// presents straight after it.
#[test]
fn reset_with_windowed_false_on_an_extended_device_changes_nothing() {
    let h = Harness::create(&HarnessConfig {
        factory: Factory::ExtendedDeviceEx,
        ..HarnessConfig::default()
    });
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), D3D_OK);
    assert_eq!(h.begin_state_block(), D3D_OK, "BeginStateBlock");
    let mut fullscreen = windowed_params(h.hwnd(), 640, 480);
    fullscreen.windowed = 0;
    assert_eq!(h.reset_params(&mut fullscreen), D3DERR_INVALIDCALL);
    assert_eq!(h.render_state(D3DRS_LIGHTING), 0, "the state is kept");
    assert_eq!(
        h.begin_state_block(),
        D3DERR_INVALIDCALL,
        "the recording is still open"
    );
    drop(h.end_state_block());
    assert_eq!(h.present(), D3D_OK, "the device presents straight after it");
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

/// A texture of the shape the PE build shares is created unshared, its slot left null.
#[test]
fn an_extended_create_texture_with_a_null_slot_creates_no_shared_texture() {
    let h = extended();
    for (usage, format) in [
        (0, D3DFMT_A8R8G8B8),
        (D3DUSAGE_RENDERTARGET, D3DFMT_X8R8G8B8),
    ] {
        let (hr, texture, slot) = try_create_shared(&h, (64, 64), 1, usage, format);
        assert_eq!(
            (hr, texture.is_some(), slot.is_null()),
            (D3D_OK, true, true),
            "usage {usage:#x}, format {format}"
        );
    }
}
