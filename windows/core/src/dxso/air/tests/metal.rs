//! Loads metallibs, builds pipelines and draws with them on the system's Metal device.

use std::{
    ffi::c_void,
    ptr::{self, NonNull},
    slice,
};

use objc2_foundation::{NSAutoreleasePool, NSString};
use objc2_metal::{
    MTLBuffer, MTLClearColor, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompareFunction, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLDepthClipMode, MTLDepthStencilDescriptor, MTLDevice, MTLLanguageVersion, MTLLibrary,
    MTLLoadAction, MTLMathMode, MTLOrigin, MTLPixelFormat, MTLPrimitiveType, MTLRegion,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLResourceOptions, MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMipFilter, MTLSize,
    MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureType,
    MTLTextureUsage, MTLVertexDescriptor, MTLVertexFormat,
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

/// Bytes from one vertex to the next: sixteen `float4` attributes.
pub const VERTEX_BYTES: usize = 256;

/// Attributes a vertex can have.
const ATTRIBUTES: usize = 23;

/// The float of a vertex an attribute starts at.
///
/// The first sixteen have rows of their own; the others lie across them.
pub const fn attribute_floats(index: usize) -> usize {
    if index < 16 {
        index * 4
    } else {
        (index - 16) * 4 + 1
    }
}
/// The value every pixel of a target starts with.
pub const CLEAR: f32 = -77.0;
/// Samples of a pixel with multisampling.
pub const SAMPLES: usize = 4;
/// Bytes of one pixel of a target.
const PIXEL_BYTES: usize = 16;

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

/// A constant buffer of one stage.
pub struct Bound {
    pub slot: usize,
    pub bytes: Vec<u8>,
    /// Where the shader's first row is.
    pub offset: usize,
}

/// The vertices of one draw and what they are drawn with.
///
/// Both stages also have a sampler at every slot that repeats, takes the
/// nearest texel and level, and passes a comparison where the reference is
/// less than the texel.
pub struct Draw {
    /// Width and height of the targets.
    pub size: usize,
    /// The first is the vertex buffer, at slot 0.
    ///
    /// It decides the number of vertices, [`VERTEX_BYTES`] each.
    pub vertex: Vec<Bound>,
    pub pixel: Vec<Bound>,
    /// The textures of both stages, from slot 0.
    pub textures: Vec<Image>,
    /// Whether every vertex is a point; triangles otherwise.
    pub points: bool,
}

/// Slots both stages have for samplers.
const SAMPLERS: usize = 16;

/// A test texture. All but the last two tell their position by their texels.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Image {
    /// `x`, `y`, 7 and the level.
    Flat,
    /// `x`, `y`, the face and the level.
    Cube,
    /// `x`, `y`, `z` and the level.
    Volume,
    /// `(x + 8 * y + 32 * level) / 128`.
    Depth,
    /// A 2D texture with another number from zero to one in every lane.
    Varied,
    /// As [`Self::Varied`], with numbers from minus two to two.
    Signed,
}

/// One level of one slice of a texture.
struct Mip {
    level: usize,
    slice: usize,
    size: [usize; 3],
    bytes: Vec<u8>,
}

impl Image {
    pub const ALL: [Self; 4] = [Self::Flat, Self::Cube, Self::Volume, Self::Depth];
    const LEVELS: usize = 3;

    /// Width, height and depth of the top level.
    const fn size(self) -> [usize; 3] {
        match self {
            Self::Flat | Self::Depth | Self::Varied | Self::Signed => [8, 4, 1],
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

    fn describe(self, descriptor: &MTLTextureDescriptor) {
        descriptor.setTextureType(match self {
            Self::Flat | Self::Depth | Self::Varied | Self::Signed => MTLTextureType::Type2D,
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
    }

    fn mips(self) -> Vec<Mip> {
        let slices = if self == Self::Cube { 6 } else { 1 };
        (0..Self::LEVELS)
            .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
            .map(|(level, slice)| Mip {
                level,
                slice,
                size: self.size().map(|side| (side >> level).max(1)),
                bytes: self.texels(level, slice),
            })
            .collect()
    }

    /// The texel of [`Self::Varied`] at a place of a level.
    pub fn varied_texel([x, y]: [usize; 2], level: usize) -> [f32; 4] {
        let first = 4 * (x + 8 * y + 32 * level) + 1;
        [0, 1, 2, 3].map(|lane| number((first + lane) * 149 % 509) / 509.0)
    }

    /// The texel of [`Self::Signed`] at a place of a level.
    pub fn signed_texel(place: [usize; 2], level: usize) -> [f32; 4] {
        Self::varied_texel(place, level).map(|lane| lane.mul_add(4.0, -2.0))
    }

    fn texels(self, level: usize, slice: usize) -> Vec<u8> {
        let [width, height, depth] = self.size().map(|side| (side >> level).max(1));
        let mut texels = Vec::new();
        for z in 0..depth {
            for y in 0..height {
                for x in 0..width {
                    let third = match self {
                        Self::Flat => 7,
                        Self::Cube => slice,
                        Self::Volume => z,
                        Self::Depth => {
                            texels.push(number(x + 8 * y + 32 * level) / 128.0);
                            continue;
                        }
                        Self::Varied => {
                            texels.extend(Self::varied_texel([x, y], level));
                            continue;
                        }
                        Self::Signed => {
                            texels.extend(Self::signed_texel([x, y], level));
                            continue;
                        }
                    };
                    texels.extend([x, y, third, level].map(number));
                }
            }
        }
        bytes(&texels)
    }
}

fn number(value: usize) -> f32 {
    f32::from(u16::try_from(value).expect("a small number"))
}

/// The bytes of `values`, as a buffer or a texture holds them.
pub fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Build a pipeline and fail with Metal's message when it refuses a stage or the pair.
///
/// Skips if no Metal device is available (headless / no-GPU test runner).
pub fn build(vertex: &Source<'_>, pixel: &Source<'_>, targets: &Targets) {
    run(vertex, pixel, (targets, 1), None);
}

/// Build a pipeline, draw once and return the pixels of each target, row by row.
///
/// The last target is the depth, in the first lane. `None` without a Metal
/// device.
pub fn draw(
    vertex: &Source<'_>,
    pixel: &Source<'_>,
    targets: &Targets,
    draw: &Draw,
) -> Option<Vec<Vec<[f32; 4]>>> {
    run(vertex, pixel, (targets, 1), Some(draw))
}

/// As [`draw`] with `count` samples per pixel, which are side by side in the result.
///
/// `None` also for a device without targets of that many.
pub fn draw_samples(
    vertex: &Source<'_>,
    pixel: &Source<'_>,
    targets: &Targets,
    count: usize,
    draw: &Draw,
) -> Option<Vec<Vec<[f32; 4]>>> {
    run(vertex, pixel, (targets, count), Some(draw))
}

/// Copies every sample of a target into a buffer, which Metal can do in a shader only.
const COPY_SAMPLES: &str = "#include <metal_stdlib>
    using namespace metal;
    kernel void copy(texture2d_ms<float> target [[texture(0)]], device float4 *samples [[buffer(0)]],
                     uint2 at [[thread_position_in_grid]]) {
        uint count = target.get_num_samples();
        uint first = (at.y * target.get_width() + at.x) * count;
        for (uint index = 0; index < count; ++index) {
            samples[first + index] = target.read(at, index);
        }
    }";

/// What [`build`], [`draw`] and [`draw_samples`] share.
///
/// The targets come with the number of their samples.
///
/// The types of Metal's objects cannot be named here, as `objc2` is no
/// dependency of this crate, so everything that holds one is in this function.
///
/// Metal hands out objects its caller's autorelease pool owns, and a test
/// thread has none. Without the pool here every draw of a test keeps its
/// queue, targets and textures, and several suites side by side fill the
/// memory of the GPU.
fn run(
    vertex: &Source<'_>,
    pixel: &Source<'_>,
    (targets, per_pixel): (&Targets, usize),
    draw: Option<&Draw>,
) -> Option<Vec<Vec<[f32; 4]>>> {
    // SAFETY: the pool is made and, as the first local, dropped last on this thread.
    let _pool = unsafe { NSAutoreleasePool::new() };
    let Some(device) = test_device!() else {
        eprintln!("no Metal device, skipping the pipeline");
        return None;
    };
    if !device.supportsTextureSampleCount(per_pixel) {
        eprintln!("no targets with {per_pixel} samples, skipping the draw");
        return None;
    }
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
    describe_pipeline(&descriptor, targets);
    descriptor.setRasterSampleCount(per_pixel);
    let pipeline = device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .unwrap_or_else(|error| panic!("the pipeline does not build: {error}"));
    let draw = draw?;

    let texture = |descriptor: &MTLTextureDescriptor| {
        device
            .newTextureWithDescriptor(descriptor)
            .expect("a texture")
    };
    let targets: Vec<_> = (0..targets.colors)
        .map(|_| {
            let descriptor = MTLTextureDescriptor::new();
            describe_target(&descriptor, draw.size, per_pixel);
            texture(&descriptor)
        })
        .collect();
    let pass = MTLRenderPassDescriptor::new();
    for (slot, target) in targets.iter().enumerate() {
        // SAFETY: a pass has eight colour attachments.
        let color = unsafe { pass.colorAttachments().objectAtIndexedSubscript(slot) };
        color.setTexture(Some(target));
        color.setLoadAction(MTLLoadAction::Clear);
        color.setStoreAction(MTLStoreAction::Store);
        color.setClearColor(MTLClearColor {
            red: CLEAR.into(),
            green: CLEAR.into(),
            blue: CLEAR.into(),
            alpha: CLEAR.into(),
        });
    }
    let depth = {
        let descriptor = MTLTextureDescriptor::new();
        describe_target(&descriptor, draw.size, per_pixel);
        descriptor.setPixelFormat(MTLPixelFormat::Depth32Float);
        texture(&descriptor)
    };
    let attachment = pass.depthAttachment();
    attachment.setTexture(Some(&depth));
    attachment.setLoadAction(MTLLoadAction::Clear);
    attachment.setStoreAction(MTLStoreAction::Store);
    let queue = device.newCommandQueue().expect("a queue");
    let commands = queue.commandBuffer().expect("a command buffer");
    let encoder = commands
        .renderCommandEncoderWithDescriptor(&pass)
        .expect("an encoder");
    encoder.setRenderPipelineState(&pipeline);
    let descriptor = MTLDepthStencilDescriptor::new();
    descriptor.setDepthWriteEnabled(true);
    let state = device.newDepthStencilStateWithDescriptor(&descriptor);
    encoder.setDepthStencilState(state.as_deref());
    encoder.setDepthClipMode(MTLDepthClipMode::Clamp);
    let buffer = |bound: &Bound| {
        let start = NonNull::from(bound.bytes.as_slice()).cast();
        let options = MTLResourceOptions::StorageModeShared;
        // SAFETY: the pointer and length describe `bytes`, which Metal copies.
        unsafe { device.newBufferWithBytes_length_options(start, bound.bytes.len(), options) }
            .expect("a buffer")
    };
    for bound in &draw.vertex {
        // SAFETY: the slot is one of the 31 and the offset lies within the buffer.
        unsafe {
            encoder.setVertexBuffer_offset_atIndex(Some(&buffer(bound)), bound.offset, bound.slot);
        };
    }
    for bound in &draw.pixel {
        // SAFETY: as above.
        unsafe {
            encoder.setFragmentBuffer_offset_atIndex(
                Some(&buffer(bound)),
                bound.offset,
                bound.slot,
            );
        };
    }
    for (slot, image) in draw.textures.iter().enumerate() {
        let descriptor = MTLTextureDescriptor::new();
        image.describe(&descriptor);
        let texture = texture(&descriptor);
        for mip in image.mips() {
            let [width, height, _] = mip.size;
            let row = width * image.texel_bytes();
            let start = NonNull::from(mip.bytes.as_slice()).cast();
            // SAFETY: the bytes hold every row and layer of the level.
            unsafe {
                texture.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                    region(mip.size),
                    mip.level,
                    mip.slice,
                    start,
                    row,
                    row * height,
                );
            };
        }
        // SAFETY: the slot is below the 128 of a stage.
        unsafe { encoder.setFragmentTexture_atIndex(Some(&texture), slot) };
        // SAFETY: as above.
        unsafe { encoder.setVertexTexture_atIndex(Some(&texture), slot) };
    }
    let descriptor = MTLSamplerDescriptor::new();
    descriptor.setSAddressMode(MTLSamplerAddressMode::Repeat);
    descriptor.setTAddressMode(MTLSamplerAddressMode::Repeat);
    descriptor.setRAddressMode(MTLSamplerAddressMode::Repeat);
    descriptor.setMipFilter(MTLSamplerMipFilter::Nearest);
    descriptor.setCompareFunction(MTLCompareFunction::Less);
    let sampler = device
        .newSamplerStateWithDescriptor(&descriptor)
        .expect("a sampler");
    for slot in 0..SAMPLERS {
        // SAFETY: a stage has sixteen samplers.
        unsafe { encoder.setFragmentSamplerState_atIndex(Some(&sampler), slot) };
        // SAFETY: as above.
        unsafe { encoder.setVertexSamplerState_atIndex(Some(&sampler), slot) };
    }
    let primitive = if draw.points {
        MTLPrimitiveType::Point
    } else {
        MTLPrimitiveType::Triangle
    };
    let count = draw.vertex[0].bytes.len() / VERTEX_BYTES;
    // SAFETY: the vertex buffer holds `count` vertices.
    unsafe { encoder.drawPrimitives_vertexStart_vertexCount(primitive, 0, count) };
    encoder.endEncoding();
    let copied: Vec<_> = if per_pixel > 1 {
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(COPY_SAMPLES), None)
            .expect("a library");
        let function = library.newFunctionWithName(&NSString::from_str("copy"));
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&function.expect("a function"))
            .expect("a pipeline");
        let size = draw.size * draw.size * per_pixel * PIXEL_BYTES;
        let copied = targets.iter().map(|target| {
            let copy = device
                .newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
                .expect("a buffer");
            let encoder = commands.computeCommandEncoder().expect("an encoder");
            encoder.setComputePipelineState(&pipeline);
            // SAFETY: the function reads a multisampled texture at this slot.
            unsafe { encoder.setTexture_atIndex(Some(target), 0) };
            // SAFETY: the buffer has room for every sample.
            unsafe { encoder.setBuffer_offset_atIndex(Some(&copy), 0, 0) };
            let [grid, group] = [draw.size, 1].map(|side| region([side, side, 1]).size);
            encoder.dispatchThreads_threadsPerThreadgroup(grid, group);
            encoder.endEncoding();
            copy
        });
        copied.collect()
    } else {
        Vec::new()
    };
    commands.commit();
    commands.waitUntilCompleted();
    assert_eq!(
        commands.status(),
        MTLCommandBufferStatus::Completed,
        "the draw failed: {:?}",
        commands.error()
    );

    if per_pixel > 1 {
        let read = copied.iter().map(|copy| {
            let count = draw.size * draw.size * per_pixel;
            // SAFETY: the kernel has written this many samples and nothing changes them any more.
            unsafe { slice::from_raw_parts(copy.contents().cast().as_ptr(), count) }.to_vec()
        });
        return Some(read.collect());
    }
    let read = |target: &_| {
        let mut pixels = vec![[0.0; 4]; draw.size * draw.size];
        let start = NonNull::from(pixels.as_mut_slice()).cast();
        // SAFETY: `pixels` has room for every row of the target.
        unsafe {
            MTLTexture::getBytes_bytesPerRow_fromRegion_mipmapLevel(
                target,
                start,
                draw.size * PIXEL_BYTES,
                region([draw.size, draw.size, 1]),
                0,
            );
        };
        pixels
    };
    let mut results: Vec<_> = targets.iter().map(|target| read(&**target)).collect();
    let mut depths = vec![0.0_f32; draw.size * draw.size];
    let start = NonNull::from(depths.as_mut_slice()).cast();
    // SAFETY: `depths` has room for every row of the target.
    unsafe {
        depth.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            start,
            draw.size * size_of::<f32>(),
            region([draw.size, draw.size, 1]),
            0,
        );
    };
    results.push(depths.iter().map(|&depth| [depth, 0.0, 0.0, 0.0]).collect());
    Some(results)
}

/// Set the formats of the targets and the layout of the vertices.
fn describe_pipeline(descriptor: &MTLRenderPipelineDescriptor, targets: &Targets) {
    descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
    for slot in 0..targets.colors {
        // SAFETY: `slot` is below the eight colour attachments of a descriptor.
        let color = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(slot) };
        color.setPixelFormat(MTLPixelFormat::RGBA32Float);
    }
    let layout = MTLVertexDescriptor::vertexDescriptor();
    for index in (0..ATTRIBUTES).filter(|index| targets.attributes & (1 << index) != 0) {
        // SAFETY: `index` is below the 31 attributes of a descriptor.
        let attribute = unsafe { layout.attributes().objectAtIndexedSubscript(index) };
        attribute.setFormat(MTLVertexFormat::Float4);
        // SAFETY: the offset lies within the stride set below.
        unsafe { attribute.setOffset(attribute_floats(index) * 4) };
    }
    if targets.attributes != 0 {
        // SAFETY: a descriptor has 31 buffer layouts.
        let buffer = unsafe { layout.layouts().objectAtIndexedSubscript(0) };
        // SAFETY: the stride covers every attribute.
        unsafe { buffer.setStride(VERTEX_BYTES) };
        descriptor.setVertexDescriptor(Some(&layout));
    }
}

fn describe_target(descriptor: &MTLTextureDescriptor, size: usize, per_pixel: usize) {
    descriptor.setPixelFormat(MTLPixelFormat::RGBA32Float);
    // SAFETY: the tests draw to a few pixels.
    unsafe { descriptor.setWidth(size) };
    // SAFETY: as above.
    unsafe { descriptor.setHeight(size) };
    if per_pixel > 1 {
        descriptor.setTextureType(MTLTextureType::Type2DMultisample);
        // SAFETY: every GPU draws with four samples.
        unsafe { descriptor.setSampleCount(per_pixel) };
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Private);
    } else {
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        descriptor.setStorageMode(MTLStorageMode::Shared);
    }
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
