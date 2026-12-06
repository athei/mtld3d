//! Direct3D 8 over mtld3d's Direct3D 9: `d3d8.dll`, and `Direct3DCreate8` in `libd3d9.dylib`.
//!
//! Every D3D8 object stands for a D3D9 object of the [`Direct3D9Backend`] it
//! was made over (mtld3d's own `d3d9.dll`, or the D3D9 device linked beside
//! this crate) and serves its methods with that object's, translating where
//! the two versions differ (`mtld3d_core::d3d8` works out the translations).
//! Nothing here renders: drawing, resources and presentation are the D3D9
//! device's.

#[macro_use]
mod com;
mod device;
mod direct3d8;
mod platform;
mod resource;
mod swapchain;
#[cfg(windows)]
mod validate;

use core::ffi::c_void;

use mtld3d_core::d3d8::{TokenStep, declaration_token_step, shader_token_step, token_count};

/// The `log` target of every line this crate writes; `RUST_LOG=mtld3d::d3d8=...` scopes to it.
const LOG_TARGET: &str = "mtld3d::d3d8";

/// The first token of every vertex shader program.
const VS_VERSION_BASE: u32 = 0xFFFE_0000;
/// The first token of every pixel shader program.
const PS_VERSION_BASE: u32 = 0xFFFF_0000;

/// What the D3D8 frontend needs from the D3D9 it runs over.
///
/// `d3d8.dll` fills it from mtld3d's `d3d9.dll`, which it imports; the
/// native build fills it from `libd3d9.dylib`'s own functions, which link
/// this crate. Every `IDirect3D8` keeps the one it was made with.
pub struct Direct3D9Backend {
    /// A new `IDirect3D9` at one reference, or null if the D3D9 side made none.
    create9: fn() -> *mut c_void,
    /// Whether the last `Reset` of a D3D9 device was refused for the resources still held.
    ///
    /// The argument is a live device that `create9`'s interface made.
    reset_was_blocked: fn(device9: *mut c_void) -> bool,
}

impl Direct3D9Backend {
    /// A backend of these two functions, as the fields of the same names describe them.
    pub const fn new(
        create9: fn() -> *mut c_void,
        reset_was_blocked: fn(device9: *mut c_void) -> bool,
    ) -> Self {
        Self {
            create9,
            reset_was_blocked,
        }
    }

    /// A new `IDirect3D9` at one reference, or null.
    fn create9(&self) -> *mut c_void {
        (self.create9)()
    }

    /// Whether the last `Reset` of `device9`, a device of this backend, was refused.
    fn reset_was_blocked(&self, device9: *mut c_void) -> bool {
        (self.reset_was_blocked)(device9)
    }
}

/// `Direct3DCreate8`'s body: an `IDirect3D8` over a new `IDirect3D9` of `backend`.
#[must_use]
pub fn create8(sdk_version: u32, backend: &'static Direct3D9Backend) -> *mut c_void {
    let d3d9 = backend.create9();
    if d3d9.is_null() {
        log::error!(target: LOG_TARGET, "Direct3DCreate8({sdk_version}): the D3D9 side made no IDirect3D9 → null");
        return core::ptr::null_mut();
    }
    log::info!(target: LOG_TARGET, "Direct3DCreate8({sdk_version}): interface created");
    direct3d8::Direct3D8::create(d3d9, backend).cast::<c_void>()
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
