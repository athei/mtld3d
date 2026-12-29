//! Loads metallibs and builds pipelines on the system's Metal device.

use std::{ffi::c_void, ptr};

use objc2_foundation::NSString;
use objc2_metal::{
    MTLCompileOptions, MTLCreateSystemDefaultDevice, MTLDevice, MTLLanguageVersion, MTLLibrary,
    MTLMathMode, MTLPixelFormat, MTLRenderPipelineDescriptor, MTLVertexDescriptor, MTLVertexFormat,
};

use crate::dxso::{PS_ENTRY, VS_ENTRY};

unsafe extern "C" {
    /// Copies `size` bytes into a new dispatch data object when `destructor` is null.
    fn dispatch_data_create(
        buffer: *const c_void,
        size: usize,
        queue: *const c_void,
        destructor: *const c_void,
    ) -> *mut c_void;
    fn dispatch_release(object: *mut c_void);
}

/// One stage of a pipeline, in either form.
pub enum Source<'a> {
    Air(&'a [u8]),
    Msl(&'a str),
}

/// What a pipeline is built with besides its two stages.
pub struct Targets {
    /// Bit `n` stands for `float4` vertex attribute `n`.
    pub attributes: u32,
    /// Colour targets, from slot 0.
    pub colors: usize,
}

/// Build a pipeline and fail with Metal's message when it refuses a stage or the pair.
///
/// Skips if no Metal device is available (headless / no-GPU test runner).
pub fn build(vertex: &Source<'_>, pixel: &Source<'_>, targets: &Targets) {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("no Metal device, skipping the pipeline");
        return;
    };
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version2_4);
    options.setPreserveInvariance(true);
    options.setMathMode(MTLMathMode::Fast);
    let function = |source: &Source<'_>, name: &str| {
        let library = match source {
            Source::Air(bytes) => {
                // SAFETY: the pointer and length describe `bytes`; a null destructor makes a copy.
                let data = unsafe {
                    dispatch_data_create(
                        bytes.as_ptr().cast(),
                        bytes.len(),
                        ptr::null(),
                        ptr::null(),
                    )
                };
                // SAFETY: `data` is a live dispatch data object until the release below.
                let library = device.newLibraryWithData_error(unsafe { &*data.cast() });
                // SAFETY: `data` was created above and nothing else releases it.
                unsafe { dispatch_release(data) };
                library
            }
            Source::Msl(source) => device
                .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options)),
        };
        let library = library.unwrap_or_else(|error| panic!("{name}: {error}"));
        library
            .newFunctionWithName(&NSString::from_str(name))
            .unwrap_or_else(|| panic!("{name} is missing from its library"))
    };
    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setVertexFunction(Some(&function(vertex, VS_ENTRY)));
    descriptor.setFragmentFunction(Some(&function(pixel, PS_ENTRY)));
    descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
    for slot in 0..targets.colors {
        // SAFETY: `slot` is below the eight colour attachments of a descriptor.
        let color = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(slot) };
        color.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    }
    let layout = MTLVertexDescriptor::vertexDescriptor();
    for index in (0..16).filter(|index| targets.attributes & (1 << index) != 0) {
        // SAFETY: `index` is below the 31 attributes of a descriptor.
        let attribute = unsafe { layout.attributes().objectAtIndexedSubscript(index) };
        attribute.setFormat(MTLVertexFormat::Float4);
        // SAFETY: the offset lies within the stride set below.
        unsafe { attribute.setOffset(index * 16) };
    }
    if targets.attributes != 0 {
        // SAFETY: a descriptor has 31 buffer layouts.
        let buffer = unsafe { layout.layouts().objectAtIndexedSubscript(0) };
        // SAFETY: the stride covers sixteen `float4` attributes.
        unsafe { buffer.setStride(256) };
        descriptor.setVertexDescriptor(Some(&layout));
    }
    if let Err(error) = device.newRenderPipelineStateWithDescriptor_error(&descriptor) {
        panic!("the pipeline does not build: {error}");
    }
}
