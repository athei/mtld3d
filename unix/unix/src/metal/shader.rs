use std::{
    ffi::c_void,
    ptr::{self, NonNull},
};

use mtld3d_core::shader_emit::ShaderCode;
use mtld3d_shared::{
    MetalHandle,
    mtl_handle::{MTLDeviceKind, MTLFunctionKind, MTLLibraryKind},
};
use objc2::rc::Retained;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLCompileOptions, MTLDevice, MTLFunction, MTLLanguageVersion, MTLLibrary, MTLMathMode,
};

use crate::metal::handle::{IntoRetained, ReleaseRetain};

unsafe extern "C" {
    /// Makes a dispatch data object, of a copy of the buffer when `destructor` is null.
    fn dispatch_data_create(
        buffer: *const c_void,
        size: usize,
        queue: *const c_void,
        destructor: *const c_void,
    ) -> *mut c_void;
    fn dispatch_release(object: NonNull<c_void>);
}

#[cfg(test)]
mod tests;

/// Make a library of a shader's code and resolve a single entry point.
///
/// `entry` is the function name to look up via `newFunctionWithName:` and
/// must match the function the code holds: the `vertex Varyings <entry>(...)`
/// / `fragment ... <entry>(...)` declaration of MSL, or the one function of a
/// metallib, which loads through `newLibraryWithData:`. A render pipeline can mix functions from
/// independently compiled VS and PS libraries, so each stage is its own
/// library. `label` goes on the library and the function: every function of
/// a stage has one name, so the label is what tells them apart in a capture.
///
/// MSL pinned to 2.4 so the language the emitted source is compiled against
/// does not move with the host: without the pin, Metal picks a default that
/// depends on the macOS release (≥ 3.0 on macOS 14+). Our DXSO emitter
/// doesn't use any 3.x features, so the pin is loss-free. A metallib carries
/// its language version and these options in itself.
///
/// # Errors
///
/// Returns Metal's description of what is wrong with the code, or what is
/// missing.
pub fn compile_shader_library(
    device_handle: MetalHandle<MTLDeviceKind>,
    code: &ShaderCode,
    entry: &str,
    label: &str,
    timings: &mut mtld3d_shared::perf::ShaderTimings,
) -> Result<(MetalHandle<MTLLibraryKind>, MetalHandle<MTLFunctionKind>), String> {
    timings.reset();
    let preparation = mtld3d_shared::perf::NanosSetTimer::start(&raw mut timings.preparation_ns);
    let device = device_handle.into_retained().ok_or("no device")?;
    let refused = |error: Retained<NSError>| error.to_string();
    let library = match code {
        ShaderCode::Msl(msl) => {
            let source = NSString::from_str(msl);
            let options = msl_options();
            drop(preparation);
            let _compile = mtld3d_shared::perf::NanosSetTimer::start(&raw mut timings.library_ns);
            device
                .newLibraryWithSource_options_error(&source, Some(&options))
                .map_err(refused)?
        }
        ShaderCode::Air { bytes, .. } => {
            let data = DispatchData::copy_of(bytes).ok_or("no memory for the metallib")?;
            drop(preparation);
            let _load = mtld3d_shared::perf::NanosSetTimer::start(&raw mut timings.library_ns);
            // SAFETY: `data` is a live dispatch data object, which the call borrows.
            let data = unsafe { data.0.cast().as_ref() };
            device.newLibraryWithData_error(data).map_err(refused)?
        }
    };

    let function = mtld3d_shared::perf::NanosSetTimer::start(&raw mut timings.function_ns);
    let name = NSString::from_str(entry);
    let label = NSString::from_str(label);
    library.setLabel(Some(&label));
    let resolved = library.newFunctionWithName(&name);
    drop(function);
    let func = resolved.ok_or_else(|| format!("no function {entry}"))?;
    func.setLabel(Some(&label));

    // SAFETY: `Retained::into_raw` transfers the canonical retain into the
    // typed library handle.
    let lib_handle =
        unsafe { MetalHandle::<MTLLibraryKind>::new(Retained::into_raw(library) as u64) };
    // SAFETY: `Retained::into_raw` transfers the canonical retain into the
    // typed function handle.
    let fn_handle = unsafe { MetalHandle::<MTLFunctionKind>::new(Retained::into_raw(func) as u64) };
    Ok((lib_handle, fn_handle))
}

/// The options every MSL library is compiled with.
fn msl_options() -> Retained<MTLCompileOptions> {
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version2_4);
    // Documented prerequisite for `[[position, invariant]]` to take effect.
    // It keeps the position identical across pipelines that compute it the
    // same way, such as a depth prepass and the pass that tests against it.
    options.setPreserveInvariance(true);
    // Fast for both stages. With `preserveInvariance`, Fast only adds the
    // per-op nnan, ninf, nsz, arcp and afn flags in the frontend and leaves
    // reassociation and contraction to the backend under the invariance
    // contract (the `invariance-late-*` function attributes), so
    // `[[position, invariant]]` holds and the vertex stage needs no Safe
    // mode. Pinned explicitly rather than relying on the language-version
    // default (Fast for MSL 3.1 and older, Relaxed from 3.2).
    options.setMathMode(MTLMathMode::Fast);
    options
}

/// A dispatch data object, released when dropped.
struct DispatchData(NonNull<c_void>);

impl DispatchData {
    fn copy_of(bytes: &[u8]) -> Option<Self> {
        let start = bytes.as_ptr().cast();
        // SAFETY: the pointer and length describe `bytes`, and the null destructor makes the
        // object copy them, so it does not outlive what it points to.
        let data = unsafe { dispatch_data_create(start, bytes.len(), ptr::null(), ptr::null()) };
        NonNull::new(data).map(Self)
    }
}

impl Drop for DispatchData {
    fn drop(&mut self) {
        // SAFETY: `copy_of` created the object and this is its only release.
        unsafe { dispatch_release(self.0) };
    }
}

/// Release a Metal library handle.
pub fn destroy_library(library_handle: u64) {
    // SAFETY: bulk-destroy thunk; PE side has dropped its only copy of `library_handle`.
    let handle = unsafe { MetalHandle::<MTLLibraryKind>::new(library_handle) };
    // SAFETY: just wrapped the unique canonical retain.
    unsafe { handle.release_retain() };
}

/// Release a Metal function handle (resolved from a library entry point).
pub fn destroy_function(fn_handle: u64) {
    // SAFETY: bulk-destroy thunk; PE side has dropped its only copy of `fn_handle`.
    let handle = unsafe { MetalHandle::<MTLFunctionKind>::new(fn_handle) };
    // SAFETY: just wrapped the unique canonical retain.
    unsafe { handle.release_retain() };
}
