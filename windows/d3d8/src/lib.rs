//! Direct3D 8 over mtld3d's Direct3D 9: `d3d8.dll`, and `Direct3DCreate8` in `libd3d9.dylib`.
//!
//! Every D3D8 object stands for a D3D9 object of mtld3d (its own `d3d9.dll`,
//! or the D3D9 device linked beside this crate, see [`create8`]) and serves
//! its methods with that object's, translating where the two versions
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

use mtld3d_core::d3d8::{TokenStep, declaration_token_step, shader_token_step, token_count};

/// The `log` target of every line this crate writes; `RUST_LOG=mtld3d::d3d8=...` scopes to it.
const LOG_TARGET: &str = "mtld3d::d3d8";

/// The first token of every vertex shader program.
const VS_VERSION_BASE: u32 = 0xFFFE_0000;
/// The first token of every pixel shader program.
const PS_VERSION_BASE: u32 = 0xFFFF_0000;

/// `Direct3DCreate8`'s body: an `IDirect3D8` over the `IDirect3D9` that `create9` makes.
///
/// `create9` returns a new `IDirect3D9` at one reference, or null: in
/// `d3d8.dll` it calls mtld3d's `d3d9.dll`, which it imports, and in
/// `libd3d9.dylib` the library's own `Direct3DCreate9`. Everything else the
/// frontend needs of D3D9, the `Reset` answer and the API lock included, it
/// asks of the D3D9 objects themselves, so `create9` is the only difference
/// between the two builds.
#[must_use]
pub fn create8(sdk_version: u32, create9: fn() -> *mut c_void) -> *mut c_void {
    let d3d9 = create9();
    if d3d9.is_null() {
        log::error!(target: LOG_TARGET, "Direct3DCreate8({sdk_version}): the D3D9 side made no IDirect3D9 → null");
        return core::ptr::null_mut();
    }
    log::info!(target: LOG_TARGET, "Direct3DCreate8({sdk_version}): interface created");
    direct3d8::Direct3D8::create(d3d9).cast::<c_void>()
}

/// The `IDirect3DDevice9` behind `device`, `None` when it is no live `IDirect3DDevice8` of ours.
///
/// # Safety
/// `device` is null or points at a live COM object.
#[must_use]
pub unsafe fn device9_of(device: *mut c_void) -> Option<*mut c_void> {
    // SAFETY: the caller's contract.
    unsafe { device::Device8::inner_of(device) }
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
