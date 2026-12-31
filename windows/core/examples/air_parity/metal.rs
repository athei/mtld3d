//! Builds pipelines from either form of a shader, draws with them and archives their native code.
//!
//! The types of Metal's objects cannot be named here, as `objc2` is no
//! dependency of this crate. What holds one is a local of a function or
//! captured by the closure it returns.

use std::{
    ffi::c_void,
    fs,
    ops::Deref,
    path::Path,
    ptr::{self, NonNull},
    rc::Rc,
};

use mtld3d_core::dxso::{PS_ENTRY, VS_ENTRY};
use objc2_foundation::{NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLBlendFactor, MTLClearColor, MTLCommandBuffer,
    MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompareFunction,
    MTLCompileOptions, MTLDepthClipMode, MTLDepthStencilDescriptor, MTLDevice, MTLLanguageVersion,
    MTLLibrary, MTLLoadAction, MTLMathMode, MTLOrigin, MTLPixelFormat, MTLPrimitiveType, MTLRegion,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLResourceOptions, MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMipFilter, MTLSize,
    MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureType,
    MTLTextureUsage, MTLVertexDescriptor, MTLVertexFormat, MTLViewport,
};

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

/// Bytes from one vertex to the next: sixteen `float4` attributes.
pub const VERTEX_BYTES: usize = 256;
/// Every vertex attribute a shader can have.
pub const ALL_ATTRIBUTES: u32 = 0x7F_FFFF;
/// The value every number of a [`Format::Numbers`] target starts with.
pub const CLEAR: f32 = -77.0;
/// Bytes of one pixel of a [`Format::Numbers`] target.
const PIXEL_BYTES: usize = 16;
/// Slots a stage has for samplers.
const SAMPLERS: usize = 16;

/// A stage as the driver gets it.
pub enum Source {
    /// A metallib.
    Air(Vec<u8>),
    Msl(String),
}

/// What the colour targets of a pipeline hold.
// Copy: a one-byte tag, part of `Layout`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// The numbers the shader returned.
    Numbers,
    /// Eight bits per channel, as games draw.
    Game,
    /// As [`Format::Game`] and added up, so that no layer hides the one below.
    Layers,
}

/// What a pipeline is built with besides its two stages.
// Copy: a few words, shared by the pipelines of every form of a shader.
#[derive(Clone, Copy)]
pub struct Layout {
    /// Bit `n` stands for `float4` vertex attribute `n`.
    pub attributes: u32,
    /// Colour targets, from slot 0.
    pub colors: usize,
    pub format: Format,
}

/// A constant buffer of one stage.
pub struct Bound {
    pub slot: usize,
    pub bytes: Vec<u8>,
    /// Where the shader's first row is.
    pub offset: usize,
}

/// A texture the shaders sample.
// Copy: a one-byte tag, compared and passed by value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Image {
    Flat,
    Cube,
    Volume,
    Depth,
}

/// The vertices of a draw and what they are drawn with.
///
/// Both stages also have a sampler at every slot that repeats, takes the
/// nearest texel and level, and passes a comparison where the reference is
/// less than the texel.
pub struct Call {
    /// Width and height of the targets.
    pub size: usize,
    /// Side of the viewport, from the top left corner.
    pub viewport: f64,
    /// The first is the vertex buffer, at slot 0.
    pub vertex: Vec<Bound>,
    pub pixel: Vec<Bound>,
    /// The textures of both stages, from slot 0.
    pub textures: Vec<Image>,
    /// Whether every vertex is a point; triangles otherwise.
    pub is_points: bool,
}

/// What came out of a draw.
pub struct Drawn {
    /// Seconds between the start and the end of the command buffer on the GPU.
    pub seconds: f64,
    /// Four numbers per pixel of each colour target, then one of the depth.
    ///
    /// Empty for other formats than [`Format::Numbers`].
    pub pixels: Vec<Vec<f32>>,
}

/// Draws with one pipeline of a set: its number, then how many instances.
pub type Draw = Box<dyn Fn(usize, usize) -> Drawn>;

/// One level of one slice of a texture.
struct Mip {
    level: usize,
    slice: usize,
    size: [usize; 3],
    texels: Vec<u8>,
}

impl Image {
    const LEVELS: usize = 3;

    /// Width, height and depth of the top level.
    const fn size(self) -> [usize; 3] {
        match self {
            Self::Flat | Self::Depth => [8, 4, 1],
            Self::Cube => [4, 4, 1],
            Self::Volume => [8, 4, 2],
        }
    }

    const fn texel_bytes(self) -> usize {
        match self {
            Self::Depth => 4,
            _ => PIXEL_BYTES,
        }
    }

    fn describe(self) -> impl Deref<Target = MTLTextureDescriptor> {
        let descriptor = MTLTextureDescriptor::new();
        descriptor.setTextureType(match self {
            Self::Flat | Self::Depth => MTLTextureType::Type2D,
            Self::Cube => MTLTextureType::TypeCube,
            Self::Volume => MTLTextureType::Type3D,
        });
        descriptor.setPixelFormat(match self {
            Self::Depth => MTLPixelFormat::Depth32Float,
            _ => MTLPixelFormat::RGBA32Float,
        });
        let [width, height, depth] = self.size();
        // SAFETY: the size is within the limits of every texture type.
        unsafe { descriptor.setWidth(width) };
        // SAFETY: as above.
        unsafe { descriptor.setHeight(height) };
        // SAFETY: only the volume is deeper than one.
        unsafe { descriptor.setDepth(depth) };
        // SAFETY: the smallest side, four, has three levels.
        unsafe { descriptor.setMipmapLevelCount(Self::LEVELS) };
        descriptor.setStorageMode(MTLStorageMode::Shared);
        descriptor
    }

    /// Every level of every slice, with another number from zero to one in every lane.
    fn mips(self) -> impl Iterator<Item = Mip> {
        let slices = if self == Self::Cube { 6 } else { 1 };
        let levels = (0..Self::LEVELS).flat_map(move |level| (0..slices).map(move |s| (level, s)));
        levels.map(move |(level, slice)| {
            let size = self.size().map(|side| (side >> level).max(1));
            let lanes = self.texel_bytes() / size_of::<f32>();
            let first = 239 * slice + 131 * level + 1;
            let numbers = (0..size.iter().product::<usize>() * lanes).map(|at| {
                let number = u16::try_from((first + at) * 149 % 509).expect("below 509");
                // Some texels are exactly zero and some exactly one, as in a mask.
                (f32::from(number) / 407.0 - 0.125).clamp(0.0, 1.0)
            });
            Mip {
                level,
                slice,
                size,
                texels: bytes(&numbers.collect::<Vec<_>>()),
            }
        })
    }
}

/// The bytes of `values`, as a buffer or a texture holds them.
pub fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Returns what makes a source the vertex or the pixel function of a descriptor.
///
/// It loads the stage as the renderer does.
pub fn loader()
-> Result<impl Fn(&MTLRenderPipelineDescriptor, bool, &Source) -> Result<(), String>, String> {
    let device = test_device!().ok_or("no Metal device")?;
    Ok(
        move |descriptor: &MTLRenderPipelineDescriptor, is_vertex: bool, source: &Source| {
            let library = match source {
                Source::Air(bytes) => {
                    let start = bytes.as_ptr().cast();
                    // SAFETY: the pointer and length describe `bytes`, which null makes a copy of.
                    let data = unsafe {
                        dispatch_data_create(start, bytes.len(), ptr::null(), ptr::null())
                    };
                    // SAFETY: `data` is a live dispatch data object until the release below.
                    let library = device.newLibraryWithData_error(unsafe { &*data.cast() });
                    // SAFETY: `data` was created above and nothing else releases it.
                    unsafe { dispatch_release(data) };
                    library
                }
                Source::Msl(source) => {
                    let options = MTLCompileOptions::new();
                    options.setLanguageVersion(MTLLanguageVersion::Version2_4);
                    options.setPreserveInvariance(true);
                    options.setMathMode(MTLMathMode::Fast);
                    let source = NSString::from_str(source);
                    device.newLibraryWithSource_options_error(&source, Some(&options))
                }
            };
            let library = library.map_err(|error| error.to_string())?;
            let name = if is_vertex { VS_ENTRY } else { PS_ENTRY };
            let function = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or("the library lacks the entry point")?;
            if is_vertex {
                descriptor.setVertexFunction(Some(&function));
            } else {
                descriptor.setFragmentFunction(Some(&function));
            }
            Ok(())
        },
    )
}

/// Set the formats of the targets and the layout of the vertices.
pub fn describe_pipeline(descriptor: &MTLRenderPipelineDescriptor, layout: Layout) {
    descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
    for slot in 0..layout.colors {
        // SAFETY: `slot` is below the eight colour attachments of a descriptor.
        let color = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(slot) };
        color.setPixelFormat(pixel_format(layout.format));
        if layout.format == Format::Layers {
            color.setBlendingEnabled(true);
            color.setSourceRGBBlendFactor(MTLBlendFactor::One);
            color.setDestinationRGBBlendFactor(MTLBlendFactor::One);
            color.setSourceAlphaBlendFactor(MTLBlendFactor::One);
            color.setDestinationAlphaBlendFactor(MTLBlendFactor::One);
        }
    }
    if layout.attributes == 0 {
        return;
    }
    let vertices = MTLVertexDescriptor::vertexDescriptor();
    for index in (0..23).filter(|index| layout.attributes & (1 << index) != 0) {
        // SAFETY: `index` is below the 31 attributes of a descriptor.
        let attribute = unsafe { vertices.attributes().objectAtIndexedSubscript(index) };
        attribute.setFormat(MTLVertexFormat::Float4);
        // The first sixteen have rows of their own; the others lie across them.
        let offset = if index < 16 {
            index * 16
        } else {
            (index - 16) * 16 + 4
        };
        // SAFETY: the offset lies within the stride set below.
        unsafe { attribute.setOffset(offset) };
    }
    // SAFETY: a descriptor has 31 buffer layouts.
    let buffer = unsafe { vertices.layouts().objectAtIndexedSubscript(0) };
    // SAFETY: the stride covers sixteen `float4` attributes.
    unsafe { buffer.setStride(VERTEX_BYTES) };
    descriptor.setVertexDescriptor(Some(&vertices));
}

const fn pixel_format(format: Format) -> MTLPixelFormat {
    match format {
        Format::Numbers => MTLPixelFormat::RGBA32Float,
        Format::Game | Format::Layers => MTLPixelFormat::BGRA8Unorm,
    }
}

/// Build a pipeline and return the file Metal archives its native code in.
///
/// `scratch` names a file this writes and removes again. Metal also leaves a
/// folder in the caches of the process, so a mode that calls this runs in
/// [`super::own_caches::run`].
pub fn archive(
    vertex: &Source,
    pixel: &Source,
    layout: Layout,
    scratch: &Path,
) -> Result<Vec<u8>, String> {
    let device = test_device!().ok_or("no Metal device")?;
    let set_stage = loader()?;
    let descriptor = MTLRenderPipelineDescriptor::new();
    set_stage(&descriptor, true, vertex)?;
    set_stage(&descriptor, false, pixel)?;
    describe_pipeline(&descriptor, layout);
    let archive = device
        .newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new())
        .map_err(|error| error.to_string())?;
    archive
        .addRenderPipelineFunctionsWithDescriptor_error(&descriptor)
        .map_err(|error| error.to_string())?;
    let path = scratch.to_str().ok_or("the scratch path is not UTF-8")?;
    let url = NSURL::fileURLWithPath(&NSString::from_str(path));
    archive
        .serializeToURL_error(&url)
        .map_err(|error| error.to_string())?;
    let bytes = fs::read(scratch).map_err(|error| error.to_string());
    fs::remove_file(scratch).map_err(|error| error.to_string())?;
    bytes
}

/// Build a pipeline per pair of stages, vertex first, and return what draws with them.
///
/// The closure takes a call, makes its buffers, textures and targets, and
/// returns the draw. Every pipeline of the set draws with the same objects.
pub fn pipelines(
    pairs: &[[&Source; 2]],
    layout: Layout,
) -> Result<impl Fn(&Call) -> Draw + use<>, String> {
    let device = test_device!().ok_or("no Metal device")?;
    let queue = device.newCommandQueue().ok_or("no command queue")?;
    let set_stage = loader()?;
    let mut pipelines = Vec::new();
    for [vertex, pixel] in pairs {
        let descriptor = MTLRenderPipelineDescriptor::new();
        set_stage(&descriptor, true, vertex)?;
        set_stage(&descriptor, false, pixel)?;
        describe_pipeline(&descriptor, layout);
        let pipeline = device.newRenderPipelineStateWithDescriptor_error(&descriptor);
        pipelines.push(pipeline.map_err(|error| error.to_string())?);
    }
    let pipelines = Rc::new(pipelines);
    let state = {
        let descriptor = MTLDepthStencilDescriptor::new();
        descriptor.setDepthWriteEnabled(true);
        descriptor.setDepthCompareFunction(MTLCompareFunction::Always);
        device
            .newDepthStencilStateWithDescriptor(&descriptor)
            .ok_or("no depth state")?
    };
    let sampler = {
        let descriptor = MTLSamplerDescriptor::new();
        descriptor.setSAddressMode(MTLSamplerAddressMode::Repeat);
        descriptor.setTAddressMode(MTLSamplerAddressMode::Repeat);
        descriptor.setRAddressMode(MTLSamplerAddressMode::Repeat);
        descriptor.setMipFilter(MTLSamplerMipFilter::Nearest);
        descriptor.setCompareFunction(MTLCompareFunction::Less);
        device
            .newSamplerStateWithDescriptor(&descriptor)
            .ok_or("no sampler")?
    };
    Ok(move |call: &Call| -> Draw {
        let size = call.size;
        let target = |format| {
            let descriptor = MTLTextureDescriptor::new();
            describe_target(&descriptor, size, format, layout.format);
            device
                .newTextureWithDescriptor(&descriptor)
                .expect("a target")
        };
        let colors: Vec<_> = (0..layout.colors)
            .map(|_| target(pixel_format(layout.format)))
            .collect();
        let depth = target(MTLPixelFormat::Depth32Float);
        let pass = MTLRenderPassDescriptor::new();
        for (slot, target) in colors.iter().enumerate() {
            // SAFETY: a pass has eight colour attachments.
            let color = unsafe { pass.colorAttachments().objectAtIndexedSubscript(slot) };
            color.setTexture(Some(target));
            color.setLoadAction(MTLLoadAction::Clear);
            color.setStoreAction(MTLStoreAction::Store);
            let clear = if layout.format == Format::Numbers {
                CLEAR.into()
            } else {
                0.0
            };
            color.setClearColor(MTLClearColor {
                red: clear,
                green: clear,
                blue: clear,
                alpha: clear,
            });
        }
        let attachment = pass.depthAttachment();
        attachment.setTexture(Some(&depth));
        attachment.setLoadAction(MTLLoadAction::Clear);
        attachment.setStoreAction(MTLStoreAction::Store);
        let buffers = |bounds: &[Bound]| -> Vec<_> {
            let buffer = |bound: &Bound| {
                let start = NonNull::from(bound.bytes.as_slice()).cast();
                let length = bound.bytes.len();
                let options = MTLResourceOptions::StorageModeShared;
                // SAFETY: the pointer and length describe `bytes`, which Metal copies.
                unsafe { device.newBufferWithBytes_length_options(start, length, options) }
                    .expect("a buffer")
            };
            bounds
                .iter()
                .map(|bound| (bound.slot, buffer(bound), bound.offset))
                .collect()
        };
        let vertex = buffers(&call.vertex);
        let pixel = buffers(&call.pixel);
        let textures: Vec<_> = call
            .textures
            .iter()
            .map(|&image| {
                let texture = device
                    .newTextureWithDescriptor(&image.describe())
                    .expect("a texture");
                for mip in image.mips() {
                    let row = mip.size[0] * image.texel_bytes();
                    let start = NonNull::from(mip.texels.as_slice()).cast();
                    // SAFETY: the texels hold every row and layer of the level.
                    unsafe {
                        texture
                            .replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                                region(mip.size),
                                mip.level,
                                mip.slice,
                                start,
                                row,
                                row * mip.size[1],
                            );
                    };
                }
                texture
            })
            .collect();
        let count = call.vertex[0].bytes.len() / VERTEX_BYTES;
        let (is_points, viewport) = (call.is_points, call.viewport);
        let (queue, state, sampler) = (queue.clone(), state.clone(), sampler.clone());
        let pipelines = Rc::clone(&pipelines);
        Box::new(move |number, instances| {
            let commands = queue.commandBuffer().expect("a command buffer");
            let encoder = commands
                .renderCommandEncoderWithDescriptor(&pass)
                .expect("an encoder");
            encoder.setRenderPipelineState(&pipelines[number]);
            encoder.setDepthStencilState(Some(&state));
            encoder.setDepthClipMode(MTLDepthClipMode::Clamp);
            encoder.setViewport(MTLViewport {
                originX: 0.0,
                originY: 0.0,
                width: viewport,
                height: viewport,
                znear: 0.0,
                zfar: 1.0,
            });
            for (slot, buffer, offset) in &vertex {
                // SAFETY: the slot is one of the 31 and the offset lies within the buffer.
                unsafe { encoder.setVertexBuffer_offset_atIndex(Some(buffer), *offset, *slot) };
            }
            for (slot, buffer, offset) in &pixel {
                // SAFETY: as above.
                unsafe { encoder.setFragmentBuffer_offset_atIndex(Some(buffer), *offset, *slot) };
            }
            for (slot, texture) in textures.iter().enumerate() {
                // SAFETY: the slot is below the 128 of a stage.
                unsafe { encoder.setFragmentTexture_atIndex(Some(texture), slot) };
                // SAFETY: as above.
                unsafe { encoder.setVertexTexture_atIndex(Some(texture), slot) };
            }
            for slot in 0..SAMPLERS {
                // SAFETY: a stage has sixteen samplers.
                unsafe { encoder.setFragmentSamplerState_atIndex(Some(&sampler), slot) };
                // SAFETY: as above.
                unsafe { encoder.setVertexSamplerState_atIndex(Some(&sampler), slot) };
            }
            let primitive = if is_points {
                MTLPrimitiveType::Point
            } else {
                MTLPrimitiveType::Triangle
            };
            // SAFETY: the vertex buffer holds `count` vertices, and no buffer steps per instance.
            unsafe {
                encoder.drawPrimitives_vertexStart_vertexCount_instanceCount(
                    primitive, 0, count, instances,
                );
            };
            encoder.endEncoding();
            commands.commit();
            commands.waitUntilCompleted();
            assert_eq!(
                commands.status(),
                MTLCommandBufferStatus::Completed,
                "{:?}",
                commands.error()
            );
            let mut pixels = Vec::new();
            if layout.format == Format::Numbers {
                let read = |target: &_, lanes: usize| {
                    let mut numbers = vec![0.0_f32; size * size * lanes];
                    let start = NonNull::from(numbers.as_mut_slice()).cast();
                    // SAFETY: `numbers` has room for every row of the target.
                    unsafe {
                        MTLTexture::getBytes_bytesPerRow_fromRegion_mipmapLevel(
                            target,
                            start,
                            size * lanes * size_of::<f32>(),
                            region([size, size, 1]),
                            0,
                        );
                    };
                    numbers
                };
                pixels.extend(colors.iter().map(|target| read(&**target, 4)));
                pixels.push(read(&*depth, 1));
            }
            Drawn {
                seconds: commands.GPUEndTime() - commands.GPUStartTime(),
                pixels,
            }
        })
    })
}

fn describe_target(
    descriptor: &MTLTextureDescriptor,
    size: usize,
    format: MTLPixelFormat,
    kind: Format,
) {
    descriptor.setPixelFormat(format);
    // SAFETY: a target is no wider than a texture may be.
    unsafe { descriptor.setWidth(size) };
    // SAFETY: as above.
    unsafe { descriptor.setHeight(size) };
    descriptor.setUsage(MTLTextureUsage::RenderTarget);
    descriptor.setStorageMode(if kind == Format::Numbers {
        MTLStorageMode::Shared
    } else {
        MTLStorageMode::Private
    });
}

const fn region([width, height, depth]: [usize; 3]) -> MTLRegion {
    MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width,
            height,
            depth,
        },
    }
}
