//! The exports of the layer's `d3d8.dll` beside `Direct3DCreate8`.
//!
//! Of D3D8's functions the native build exports `Direct3DCreate8` alone, so
//! the other exports of `d3d8.dll` are tested here, in the i686 leg.

use core::ffi::c_void;

use mtld3d_tests::deref_vtbl;
use mtld3d_types::IUnknownVtbl8;

use crate::d3d8::direct3d_create8;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleA(name: *const core::ffi::c_char) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const core::ffi::c_char) -> *mut c_void;
}

#[test]
fn d3d8_maximized_windowed_mode_shim_answers_zero() {
    // The factory loads the layer's `d3d8.dll` and checks that it is the layer's.
    let d3d = direct3d_create8();
    // SAFETY: kernel32 call with a NUL-terminated name; `direct3d_create8` loaded it.
    let module = unsafe { GetModuleHandleA(c"d3d8.dll".as_ptr()) };
    // SAFETY: kernel32 call on a loaded module with a NUL-terminated name.
    let shim =
        unsafe { GetProcAddress(module, c"Direct3D8EnableMaximizedWindowedModeShim".as_ptr()) };
    assert!(
        !shim.is_null(),
        "d3d8.dll exports Direct3D8EnableMaximizedWindowedModeShim"
    );
    // SAFETY: the export takes a `BOOL` and returns an `int`, stdcall.
    let shim = unsafe { core::mem::transmute::<*mut c_void, extern "system" fn(u32) -> i32>(shim) };
    assert_eq!(shim(1), 0, "Direct3D8EnableMaximizedWindowedModeShim");
    // SAFETY: `d3d` is a live `IDirect3D8`, whose vtable opens with `IUnknown`'s.
    let vtbl = unsafe { deref_vtbl::<IUnknownVtbl8>(d3d) };
    // SAFETY: as above; the factory's one reference is this test's.
    assert_eq!(unsafe { (vtbl.release)(d3d) }, 0);
}
