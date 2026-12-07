//! `ValidateVertexShader` and `ValidatePixelShader`, `d3d8.dll`'s exports beside `Direct3DCreate8`.
//!
//! Part of the Win32 side, so built for `d3d8.dll` alone: of D3D8's functions
//! `libd3d9.dylib` exports only `Direct3DCreate8`, which is all a native host
//! needs to run a game.

use core::ffi::c_void;

use mtld3d_core::d3d8::{caps_run, validates};
use mtld3d_shared::ValueIn;
use mtld3d_types::{D3D_OK, D3DCAPS8, E_FAIL};

use crate::{PS_VERSION_BASE, VS_VERSION_BASE, read_program};

/// `ValidateVertexShader`'s body: `D3D_OK` for a vs.1.0 or 1.1 program the caps run, else `E_FAIL`.
///
/// The declaration is not checked. A non-null `errors` gets a string from
/// the process heap, which the caller frees: empty unless the program failed
/// and `return_errors` is set, and written for a null program too.
pub extern "system" fn validate_vertex_shader(
    shader: *const u32,
    _declaration: *const u32,
    caps: *const D3DCAPS8,
    return_errors: i32,
    errors: *mut *mut c_void,
) -> i32 {
    let supported = caps_field(caps, core::mem::offset_of!(D3DCAPS8, vertex_shader_version));
    let ok = check(shader, VS_VERSION_BASE, supported);
    report(ok, "invalid vertex shader", return_errors, errors)
}

/// `ValidatePixelShader`'s body: `D3D_OK` for a ps.1.0 to 1.4 program the caps run, else `E_FAIL`.
///
/// `errors` is as [`validate_vertex_shader`]'s, except that a null program
/// fails without touching it.
pub extern "system" fn validate_pixel_shader(
    shader: *const u32,
    caps: *const D3DCAPS8,
    return_errors: i32,
    errors: *mut *mut c_void,
) -> i32 {
    if shader.is_null() {
        return E_FAIL;
    }
    let supported = caps_field(caps, core::mem::offset_of!(D3DCAPS8, pixel_shader_version));
    let ok = check(shader, PS_VERSION_BASE, supported);
    report(ok, "invalid pixel shader", return_errors, errors)
}

/// The `DWORD` at byte `offset` of an application's caps, or `None` when none were given.
const fn caps_field(caps: *const D3DCAPS8, offset: usize) -> Option<u32> {
    if caps.is_null() {
        return None;
    }
    // SAFETY: per the D3D8 ABI a non-null `caps` is a readable `D3DCAPS8`,
    // which holds a `DWORD` at each field offset; no alignment is assumed.
    unsafe { ValueIn::<u32>::read_opt(caps.cast::<u8>().wrapping_add(offset).cast()) }
}

/// Whether `shader` is a program D3D8 accepts that the device runs.
///
/// Of the kind `version_base` names, for a device with shader version
/// `supported`.
fn check(shader: *const u32, version_base: u32, supported: Option<u32>) -> bool {
    read_program(shader).is_some_and(|program| {
        validates(&program, version_base) && supported.is_none_or(|v| caps_run(&program, v))
    })
}

/// A validator's result: its `HRESULT`, and the error string written to a non-null `errors`.
fn report(ok: bool, message: &str, return_errors: i32, errors: *mut *mut c_void) -> i32 {
    if !errors.is_null() {
        let text = if ok || return_errors == 0 {
            ""
        } else {
            message
        };
        crate::com::write_out(errors, super::heap_string(text));
    }
    if ok { D3D_OK } else { E_FAIL }
}
