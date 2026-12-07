//! The Win32 side of `d3d8.dll`: `DllMain`, its logger, its exports and its Win32 imports.
//!
//! `d3d8.dll` imports `d3d9.dll`, so the loader has run `d3d9.dll`'s
//! `DllMain`, and through it `mtld3d.dll`'s, before this one: the unix side
//! is reachable and its log already open by the time anything here logs.
//!
//! This file is reached through a `path` attribute, so its children need one too.

use core::ffi::c_void;

use mtld3d_hookable::hookable_export;
use mtld3d_shared::{LogLineKind, Thunk, WriteLogParams};

use crate::{LOG_TARGET, create8};

#[path = "win32/validate.rs"]
mod validate;

use validate::{validate_pixel_shader, validate_vertex_shader};

const DLL_PROCESS_ATTACH: u32 = 1;
/// `GetModuleHandleExA` flag: keep the module loaded until the process ends.
const GET_MODULE_HANDLE_EX_FLAG_PIN: u32 = 1;
/// `GetModuleHandleExA` flag: the name is an address inside the module.
const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 4;

unsafe extern "system" {
    fn DisableThreadLibraryCalls(module: *mut c_void) -> i32;
    fn GetModuleHandleExA(flags: u32, module_name: *const u8, out: *mut *mut c_void) -> i32;
    fn GetProcessHeap() -> *mut c_void;
    fn HeapAlloc(heap: *mut c_void, flags: u32, bytes: usize) -> *mut c_void;
}

#[link(name = "mtld3d", kind = "raw-dylib")]
unsafe extern "C" {
    fn mtld3d_unix_call(code: u32, args: *mut c_void) -> i32;
}

#[cfg_attr(
    target_arch = "x86",
    link(name = "d3d9", kind = "raw-dylib", import_name_type = "undecorated")
)]
#[cfg_attr(not(target_arch = "x86"), link(name = "d3d9", kind = "raw-dylib"))]
unsafe extern "system" {
    fn Direct3DCreate9(sdk_version: u32) -> *mut c_void;
}

/// An `IDirect3D9` from mtld3d's own `d3d9.dll`, or null if it made none.
fn direct3d_create9() -> *mut c_void {
    // SAFETY: the factory export takes any version and returns an interface or null.
    unsafe { Direct3DCreate9(mtld3d_types::D3DSDK_VERSION) }
}

/// Keep this image loaded until the process ends, from the first device on.
///
/// A device's objects point into this image (their vtables), so an unload
/// while one lives would leave the application calling unmapped code. The pin
/// waits for a device, as `d3d9.dll`'s does, so a process that only probes
/// `Direct3DCreate8` can still unload the library.
pub fn pin_image() {
    let mut module: *mut c_void = core::ptr::null_mut();
    // SAFETY: kernel32 export; `pin_image` is code of this image, so its
    // address names the module, and `module` is a writable local.
    let ok = unsafe {
        GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            (pin_image as *const ()).cast::<u8>(),
            &raw mut module,
        )
    };
    if ok == 0 || module.is_null() {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "CreateDevice: GetModuleHandleEx could not pin d3d8.dll; a FreeLibrary while a device lives unmaps its objects' code"
        );
    }
}

/// `text` as a NUL-terminated string on the process heap.
///
/// The caller frees it with `HeapFree`. Null if the heap has no room.
fn heap_string(text: &str) -> *mut c_void {
    // SAFETY: a kernel32 export; the process heap always exists.
    let heap = unsafe { GetProcessHeap() };
    // SAFETY: a kernel32 export; a failed allocation returns null, which is checked.
    let block = unsafe { HeapAlloc(heap, 0, text.len() + 1) }.cast::<u8>();
    if !block.is_null() {
        // SAFETY: `block` holds `text.len() + 1` bytes, fresh from the heap,
        // so it overlaps nothing; a byte copy assumes no alignment.
        unsafe { core::ptr::copy_nonoverlapping(text.as_ptr(), block, text.len()) };
        // SAFETY: `text.len()` is the last of the block's bytes.
        let end = unsafe { block.add(text.len()) };
        // SAFETY: `end` is inside the block, and a byte has no alignment.
        unsafe { end.write(0) };
    }
    block.cast::<c_void>()
}

/// The logger's target: each line goes to the unix side's log as it is written.
///
/// `d3d8.dll` logs little (a device's creation, a once-per-site warning),
/// so each line is one unix call on the caller's thread and no logging
/// thread of its own is needed.
struct Sink;

impl std::io::Write for Sink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if let Ok(len) = u32::try_from(buf.len()) {
            let mut params = WriteLogParams {
                ptr: buf.as_ptr() as usize as u64,
                len,
                kind: LogLineKind::Ordinary,
            };
            // SAFETY: `params` is a live `WriteLogParams` and `CODE` its thunk;
            // the unix side reads `len` bytes at `ptr` before it returns.
            unsafe { mtld3d_unix_call(WriteLogParams::CODE, (&raw mut params).cast::<c_void>()) };
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[unsafe(export_name = "DllMain")]
pub extern "system" fn dll_main(instance: *mut c_void, reason: u32, _reserved: *mut c_void) -> i32 {
    if reason == DLL_PROCESS_ATTACH {
        mtld3d_shared::init_logger_to(Box::new(Sink));
        // SAFETY: `instance` is this module's handle, passed by the loader to
        // `DllMain` during `DLL_PROCESS_ATTACH`.
        unsafe { DisableThreadLibraryCalls(instance) };
        log::info!(target: LOG_TARGET, "d3d8.dll {} loaded", mtld3d_shared::identity::BUILD);
    }
    1
}

hookable_export! {
    /// `Direct3DCreate8`: an `IDirect3D8`.
    #[must_use]
    "Direct3DCreate8" => fn direct3d_create8(sdk_version: u32) -> *mut c_void = create8_over_d3d9_dll;
}

/// `Direct3DCreate8`'s body over mtld3d's `d3d9.dll`.
extern "system" fn create8_over_d3d9_dll(sdk_version: u32) -> *mut c_void {
    create8(sdk_version, direct3d_create9)
}

hookable_export! {
    /// `ValidateVertexShader`: whether a vertex shader is one D3D8 accepts.
    "ValidateVertexShader" => fn validate_vertex_shader_export(
        shader: *const u32,
        declaration: *const u32,
        caps: *const mtld3d_types::D3DCAPS8,
        return_errors: i32,
        errors: *mut *mut c_void,
    ) -> i32 = validate_vertex_shader;
}

hookable_export! {
    /// `ValidatePixelShader`: whether a pixel shader is one D3D8 accepts.
    "ValidatePixelShader" => fn validate_pixel_shader_export(
        shader: *const u32,
        caps: *const mtld3d_types::D3DCAPS8,
        return_errors: i32,
        errors: *mut *mut c_void,
    ) -> i32 = validate_pixel_shader;
}

hookable_export! {
    /// `DebugSetMute`: silences the debug runtime's output, of which this one has none.
    "DebugSetMute" => const fn debug_set_mute() = debug_set_mute_body;
}

hookable_export! {
    /// `Direct3D8EnableMaximizedWindowedModeShim`: an application-compatibility switch; `0`.
    #[must_use]
    "Direct3D8EnableMaximizedWindowedModeShim" => fn direct3d8_enable_maximized_windowed_mode_shim(enable: u32) -> i32 = enable_maximized_windowed_mode_shim;
}

const extern "system" fn debug_set_mute_body() {}

extern "system" fn enable_maximized_windowed_mode_shim(_enable: u32) -> i32 {
    mtld3d_shared::log_once_info!(
        target: LOG_TARGET,
        "Direct3D8EnableMaximizedWindowedModeShim: no shim to switch → 0"
    );
    0
}
