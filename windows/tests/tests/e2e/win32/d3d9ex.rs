//! The extended interface tests that need Win32: the export resolved by name, the adapter LUID.
//!
//! The export resolves by name and hands back an `IDirect3D9Ex`; a null out
//! slot is `D3DERR_INVALIDCALL`. The adapter has one stable non-zero LUID.

use core::ffi::{c_char, c_void};

use mtld3d_tests::Harness;
use mtld3d_types::{D3D_OK, D3DERR_INVALIDCALL, D3DSDK_VERSION, IDirect3D9Vtbl, IID_IDIRECT3D9EX};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
}

type CreateExFn = unsafe extern "system" fn(u32, *mut *mut c_void) -> i32;

#[test]
fn direct3d_create9_ex_resolves_and_creates_an_extended_interface() {
    // SAFETY: plain kernel32 call with a NUL-terminated name.
    let lib = unsafe { LoadLibraryA(c"d3d9.dll".as_ptr()) };
    assert!(!lib.is_null(), "LoadLibrary(d3d9.dll)");
    // SAFETY: `lib` is a live module handle and the name is NUL-terminated.
    let addr = unsafe { GetProcAddress(lib, c"Direct3DCreate9Ex".as_ptr()) };
    assert!(!addr.is_null(), "GetProcAddress(Direct3DCreate9Ex)");
    // SAFETY: the export has the documented `Direct3DCreate9Ex` signature.
    let create_ex: CreateExFn = unsafe { core::mem::transmute(addr) };

    let mut out: *mut c_void = core::ptr::null_mut();
    // SAFETY: the resolved export with the SDK version and a live out slot.
    let hr = unsafe { create_ex(D3DSDK_VERSION, &raw mut out) };
    assert_eq!(hr, D3D_OK, "Direct3DCreate9Ex creates an interface");
    assert!(!out.is_null(), "the out slot holds the interface");
    // SAFETY: `out` is a live interface whose first field is its vtable pointer.
    let vtbl_ptr = unsafe { *out.cast::<*const IDirect3D9Vtbl>() };
    // SAFETY: the vtable is a static the interface points to for its lifetime.
    let vtbl = unsafe { &*vtbl_ptr };
    let mut ex: *mut c_void = core::ptr::null_mut();
    // SAFETY: base vtable thunk on the live interface with a writable slot.
    let hr = unsafe { (vtbl.query_interface)(out, &IID_IDIRECT3D9EX, &raw mut ex) };
    assert_eq!(hr, D3D_OK, "the interface answers IID_IDirect3D9Ex");
    assert_eq!(ex, out, "as itself");
    // SAFETY: releases the query's reference, then the create's.
    assert_eq!(unsafe { (vtbl.release)(ex) }, 1, "one reference left");
    // SAFETY: the create's reference, the last one.
    assert_eq!(unsafe { (vtbl.release)(out) }, 0, "the interface is freed");

    // SAFETY: the resolved export; a null out slot is a documented invalid call.
    let hr = unsafe { create_ex(D3DSDK_VERSION, core::ptr::null_mut()) };
    assert_eq!(hr, D3DERR_INVALIDCALL, "a null out slot is an invalid call");

    // SAFETY: balancing the LoadLibrary above.
    assert_ne!(unsafe { FreeLibrary(lib) }, 0, "FreeLibrary(d3d9.dll)");
}

#[test]
fn the_adapter_luid_is_nonzero_and_the_same_for_every_interface() {
    let first = Harness::factory_only_extended();
    let (hr, luid) = first.adapter_luid();
    assert_eq!(hr, D3D_OK, "GetAdapterLUID");
    assert_ne!(luid, (0, 0), "a LUID names the adapter");
    assert_eq!(first.adapter_luid(), (D3D_OK, luid), "a second call agrees");
    let second = Harness::factory_only_extended();
    assert_eq!(
        second.adapter_luid(),
        (D3D_OK, luid),
        "another interface agrees"
    );
    assert_eq!(
        first.adapter_luid_null_hr(),
        D3DERR_INVALIDCALL,
        "a null out slot"
    );
}
