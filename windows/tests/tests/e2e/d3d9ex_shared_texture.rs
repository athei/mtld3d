//! Shared `D3DPOOL_DEFAULT` textures of an extended device.
//!
//! `CreateTexture` with a `pSharedHandle` on an extended device's default
//! pool opens the shared texture whose handle the slot holds. A create whose
//! arguments D3D9 refuses without a handle answers the same with one. A slot
//! holding null asks for a new shared texture: the create succeeds, and a
//! shape no shared texture has is created unshared with the slot left null.
//! An open of such a shape is not available, and a slot holding a value that
//! is no global handle is an invalid call. What a value of a global handle's shape
//! that names no resource answers depends on the build: the PE build asks
//! Wine's server, the native one opens no shared texture at all. Those tests,
//! and the ones that open a texture a Direct3D 11 device shared, sit in
//! `win32/d3d9ex_shared_texture.rs`.

use core::ffi::c_void;

use mtld3d_tests::{Harness, SharedHandle, Texture};
use mtld3d_types::{
    D3D_OK, D3DERR_INVALIDCALL, D3DERR_NOTAVAILABLE, D3DFMT_A8R8G8B8, D3DFMT_A16B16G16R16F,
    D3DFMT_D16_LOCKABLE, D3DFMT_D24S8, D3DFMT_DXT1, D3DFMT_INTZ, D3DFMT_L8, D3DFMT_X8R8G8B8,
    D3DPOOL_DEFAULT, D3DUSAGE_AUTOGENMIPMAP, D3DUSAGE_DEPTHSTENCIL, D3DUSAGE_DYNAMIC,
    D3DUSAGE_RENDERTARGET, D3DUSAGE_WRITEONLY,
};

use super::d3d9ex_resources::extended;

pub const SIZE: u32 = 64;
pub const GREEN: u32 = 0xFF00_FF00;
pub const BLUE: u32 = 0xFF00_00FF;
/// A value with a global handle's top bit that no resource was created with.
pub const UNKNOWN_HANDLE: usize = 0x7fff_fff0;

/// `CreateTexture` on `h` with a slot that holds `handle`.
pub fn try_open(
    h: &Harness,
    size: (u32, u32),
    levels: u32,
    usage: u32,
    format: u32,
    handle: *mut c_void,
) -> (i32, Option<Texture<'_>>) {
    let mut slot = handle;
    let answer = {
        // SAFETY: on a default-pool create the slot's value is a handle, which
        // the create looks up; nothing is read through it.
        let shared = unsafe { SharedHandle::to(&mut slot) };
        h.try_create_texture_shared_usage(size, levels, usage, format, D3DPOOL_DEFAULT, &shared)
    };
    assert_eq!(slot, handle, "the create leaves the slot as it was");
    answer
}

/// `CreateTexture` on `h` with a slot that holds null, and what the slot holds after it.
pub fn try_create_shared(
    h: &Harness,
    size: (u32, u32),
    levels: u32,
    usage: u32,
    format: u32,
) -> (i32, Option<Texture<'_>>, *mut c_void) {
    let mut slot: *mut c_void = core::ptr::null_mut();
    let (hr, texture) = {
        // SAFETY: the slot holds null, a request to share, so nothing is read through it.
        let shared = unsafe { SharedHandle::to(&mut slot) };
        h.try_create_texture_shared_usage(size, levels, usage, format, D3DPOOL_DEFAULT, &shared)
    };
    (hr, texture, slot)
}

/// A slot holding null creates the texture; one of a shape no shared texture has stays unnamed.
///
/// Whether a texture of a shape that shares is named depends on the build:
/// the PE build names it by a D3DKMT global handle, which
/// `win32/d3d9ex_shared_texture.rs` opens again, and the native build has
/// no D3DKMT to name it by.
#[test]
fn a_null_handle_slot_creates_the_texture() {
    let h = extended();
    for (levels, usage, format, shares, what) in [
        (
            1,
            D3DUSAGE_RENDERTARGET,
            D3DFMT_A8R8G8B8,
            true,
            "a render target",
        ),
        (1, 0, D3DFMT_X8R8G8B8, true, "a plain texture"),
        (0, 0, D3DFMT_A8R8G8B8, false, "a full mip chain"),
        (
            1,
            D3DUSAGE_DYNAMIC,
            D3DFMT_A8R8G8B8,
            false,
            "a dynamic texture",
        ),
        (1, 0, D3DFMT_L8, false, "L8"),
    ] {
        let (hr, texture, slot) = try_create_shared(&h, (SIZE, SIZE), levels, usage, format);
        assert_eq!((hr, texture.is_some()), (D3D_OK, true), "{what}");
        if !shares {
            assert!(slot.is_null(), "{what} is created unshared");
        }
    }
    h.render_once(GREEN, |_| {});
    assert_eq!(
        h.read_pixel(1, 1),
        GREEN,
        "the device renders after the creates"
    );
}

/// The shapes no shared texture has are refused before the handle is looked at.
#[test]
fn an_open_of_another_shape_is_not_available() {
    let h = extended();
    let handle = core::ptr::without_provenance_mut::<c_void>(UNKNOWN_HANDLE);
    for (levels, usage, format, what) in [
        (0, 0, D3DFMT_A8R8G8B8, "a full mip chain"),
        (3, 0, D3DFMT_A8R8G8B8, "three levels"),
        (1, D3DUSAGE_DYNAMIC, D3DFMT_A8R8G8B8, "a dynamic texture"),
        (1, 0, D3DFMT_L8, "L8"),
        (1, 0, D3DFMT_DXT1, "DXT1"),
        (
            1,
            D3DUSAGE_RENDERTARGET,
            D3DFMT_A16B16G16R16F,
            "A16B16G16R16F",
        ),
    ] {
        let (hr, texture) = try_open(&h, (SIZE, SIZE), levels, usage, format, handle);
        assert_eq!(
            (hr, texture.is_none()),
            (D3DERR_NOTAVAILABLE, true),
            "{what}"
        );
    }
}

/// A slot holding a value that is no global handle is an invalid call.
///
/// Neither value carries a global handle's top bits, so the create refuses
/// it before it looks for a shared resource.
#[test]
fn a_value_that_is_no_global_handle_is_an_invalid_call() {
    let h = extended();
    for (stray, what) in [
        (0x1f4_usize, "an NT handle value"),
        (0x3fff_fff0, "a value with neither top bit"),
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

/// A usage D3D9 refuses on a texture answers the same with a shared handle as without one.
#[test]
fn a_usage_d3d9_refuses_is_an_invalid_call_with_a_handle_too() {
    let h = extended();
    let handle = core::ptr::without_provenance_mut::<c_void>(UNKNOWN_HANDLE);
    for (usage, what) in [
        (
            D3DUSAGE_RENDERTARGET | D3DUSAGE_DEPTHSTENCIL,
            "a render target that is a depth stencil",
        ),
        (
            D3DUSAGE_DYNAMIC | D3DUSAGE_RENDERTARGET,
            "a dynamic render target",
        ),
        (D3DUSAGE_WRITEONLY, "a write-only texture"),
    ] {
        let (hr, texture) = h.try_create_texture_shared_usage(
            (SIZE, SIZE),
            1,
            usage,
            D3DFMT_A8R8G8B8,
            D3DPOOL_DEFAULT,
            &SharedHandle::NONE,
        );
        assert_eq!(
            (hr, texture.is_none()),
            (D3DERR_INVALIDCALL, true),
            "{what} without a handle"
        );
        for (slot, which) in [(core::ptr::null_mut(), "a null slot"), (handle, "a handle")] {
            let (hr, texture) = try_open(&h, (SIZE, SIZE), 1, usage, D3DFMT_A8R8G8B8, slot);
            assert_eq!(
                (hr, texture.is_none()),
                (D3DERR_INVALIDCALL, true),
                "{what} with {which}"
            );
        }
    }
}

/// A depth texture D3D9 refuses is refused alike with a handle; one it creates opens no handle.
///
/// A null slot creates the depth texture D3D9 creates, unshared, and leaves
/// the slot null.
#[test]
fn a_depth_texture_answers_as_without_a_handle_until_its_open_is_refused() {
    let h = extended();
    let handle = core::ptr::without_provenance_mut::<c_void>(UNKNOWN_HANDLE);
    for (levels, usage, format, without, with, what) in [
        (
            1,
            0,
            D3DFMT_D16_LOCKABLE,
            D3DERR_INVALIDCALL,
            D3DERR_INVALIDCALL,
            "a plain lockable depth texture",
        ),
        (
            2,
            D3DUSAGE_DEPTHSTENCIL | D3DUSAGE_AUTOGENMIPMAP,
            D3DFMT_D24S8,
            D3DERR_INVALIDCALL,
            D3DERR_INVALIDCALL,
            "a depth stencil with AUTOGENMIPMAP and two levels",
        ),
        (
            1,
            D3DUSAGE_DYNAMIC,
            D3DFMT_INTZ,
            D3DERR_INVALIDCALL,
            D3DERR_INVALIDCALL,
            "a dynamic INTZ texture",
        ),
        (
            1,
            D3DUSAGE_DEPTHSTENCIL,
            D3DFMT_D24S8,
            D3D_OK,
            D3DERR_NOTAVAILABLE,
            "a D24S8 depth stencil",
        ),
    ] {
        let (hr, texture) = h.try_create_texture_shared_usage(
            (SIZE, SIZE),
            levels,
            usage,
            format,
            D3DPOOL_DEFAULT,
            &SharedHandle::NONE,
        );
        assert_eq!(
            (hr, texture.is_none()),
            (without, without != D3D_OK),
            "{what} without a handle"
        );
        let (hr, texture, slot) = try_create_shared(&h, (SIZE, SIZE), levels, usage, format);
        assert_eq!(
            (hr, texture.is_none(), slot.is_null()),
            (without, without != D3D_OK, true),
            "{what} with a null slot"
        );
        let (hr, texture) = try_open(&h, (SIZE, SIZE), levels, usage, format, handle);
        assert_eq!(
            (hr, texture.is_none()),
            (with, true),
            "{what} with a handle"
        );
    }
}
