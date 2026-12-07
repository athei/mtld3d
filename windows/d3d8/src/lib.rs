//! `d3d8.dll`: Direct3D 8 over mtld3d's Direct3D 9.
//!
//! Every D3D8 object stands for a D3D9 object of mtld3d's own `d3d9.dll` and
//! serves its methods with that object's, translating where the two versions
//! differ (`mtld3d_core::d3d8` works out the translations). Nothing here
//! renders: drawing, resources and presentation are the D3D9 device's.

#[macro_use]
mod com;
mod api_lock;
mod device;
mod direct3d8;
mod platform;
mod resource;
mod swapchain;

use core::ffi::c_void;

use mtld3d_core::d3d8::{
    TokenStep, caps_run, declaration_token_step, shader_token_step, token_count, validates,
};
use mtld3d_shared::ValueIn;
use mtld3d_types::{D3D_OK, D3DCAPS8, E_FAIL};

/// The `log` target of every line `d3d8.dll` writes; `RUST_LOG=mtld3d::d3d8=...` scopes to it.
const LOG_TARGET: &str = "mtld3d::d3d8";

/// `Direct3DCreate8`'s body: an `IDirect3D8` over a new `IDirect3D9`.
extern "system" fn create8(sdk_version: u32) -> *mut c_void {
    let d3d9 = platform::direct3d_create9();
    if d3d9.is_null() {
        log::error!(target: LOG_TARGET, "Direct3DCreate8({sdk_version}): d3d9.dll made no IDirect3D9 → null");
        return core::ptr::null_mut();
    }
    log::info!(target: LOG_TARGET, "Direct3DCreate8({sdk_version}): interface created");
    direct3d8::Direct3D8::create(d3d9).cast::<c_void>()
}

/// The first token of every vertex shader program.
const VS_VERSION_BASE: u32 = 0xFFFE_0000;
/// The first token of every pixel shader program.
const PS_VERSION_BASE: u32 = 0xFFFF_0000;

/// `ValidateVertexShader`'s body: `D3D_OK` for a vs.1.0 or 1.1 program the caps run, else `E_FAIL`.
///
/// The declaration is not checked. A non-null `errors` gets a string from
/// the process heap, which the caller frees: empty unless the program failed
/// and `return_errors` is set, and written for a null program too.
extern "system" fn validate_vertex_shader(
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
extern "system" fn validate_pixel_shader(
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
        com::write_out(errors, platform::heap_string(text));
    }
    if ok { D3D_OK } else { E_FAIL }
}

/// Read an application's token stream, a shader program or a declaration, through its end token.
///
/// `None` for a null pointer or a stream with no end within
/// [`mtld3d_core::d3d8::MAX_TOKENS`].
fn read_tokens(tokens: *const u32, step: fn(u32) -> TokenStep) -> Option<Vec<u32>> {
    if tokens.is_null() {
        return None;
    }
    let read = |at: usize| {
        // SAFETY: the D3D8 ABI hands a token stream that runs through its end
        // token; `token_count` reads no further than that, one token at a
        // time, with no alignment assumed.
        unsafe { tokens.wrapping_add(at).read_unaligned() }
    };
    let count = token_count(read, step)?;
    Some((0..count).map(read).collect())
}

/// Read a vertex shader declaration through its `D3DVSD_END`.
fn read_declaration(tokens: *const u32) -> Option<Vec<u32>> {
    read_tokens(tokens, declaration_token_step)
}

/// Read a shader program through its end token.
fn read_program(tokens: *const u32) -> Option<Vec<u32>> {
    read_tokens(tokens, shader_token_step)
}
