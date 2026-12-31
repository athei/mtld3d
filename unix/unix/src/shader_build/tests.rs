//! Builds against Metal: both languages, every refusal, and depth that agrees between them.

use std::{ptr::NonNull, sync::Arc};

use mtld3d_core::{
    async_compile::bodies::LibraryOrigin,
    convert::rhw_passthrough,
    dxso::{VariantKey, VsSamplerKinds},
    ff_state::FfState,
    ids::ProgramId,
    pipeline_state::{ExtraColorAttachments, PipelineAttachFlags, PipelineRsBits, StreamLayout},
    shader_emit::{ShaderEmitter, ShaderLanguage},
};
use mtld3d_shared::{
    mtl::{
        DestroyKind, PS_FLOAT_CONST_SLOT, PixelFormat, VS_DRAW_SLOT, VS_FLOAT_CONST_SLOT,
        VS_POS_FIXUP_SLOT, VertexFormat, VertexStepFunction,
    },
    mtl_handle::MTLFunctionKind,
};
use mtld3d_types::{D3DRS_LIGHTING, MAX_STREAMS, render_state_defaults};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_metal::{
    MTLBuffer, MTLClearColor, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompareFunction, MTLDepthStencilDescriptor, MTLDevice, MTLFunction,
    MTLLibrary, MTLLoadAction, MTLOrigin, MTLPixelFormat, MTLPrimitiveType, MTLRegion,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineState, MTLResourceOptions,
    MTLSize, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};

use super::{unbuildable::unbuildable, *};
use crate::{handlers::destroy_resources_bulk, metal::handle::IntoRetained};

/// Transforms `v0` by `c0..c3`, scales and offsets it, and transforms it by `c4..c7`.
///
/// ```text
/// vs_2_0
/// dcl_position v0
/// dp4 r0.x, v0, c0
/// dp4 r0.y, v0, c1
/// dp4 r0.z, v0, c2
/// dp4 r0.w, v0, c3
/// mad r1, r0, c8, r0
/// dp4 oPos.x, r1, c4
/// dp4 oPos.y, r1, c5
/// dp4 oPos.z, r1, c6
/// dp4 oPos.w, r1, c7
/// ```
const TRANSFORM_VS: [u32; 42] = [
    0xFFFE_0200,
    0x0200_001F,
    0x8000_0000,
    0x900F_0000,
    0x0300_0009,
    0x8001_0000,
    0x90E4_0000,
    0xA0E4_0000,
    0x0300_0009,
    0x8002_0000,
    0x90E4_0000,
    0xA0E4_0001,
    0x0300_0009,
    0x8004_0000,
    0x90E4_0000,
    0xA0E4_0002,
    0x0300_0009,
    0x8008_0000,
    0x90E4_0000,
    0xA0E4_0003,
    0x0400_0004,
    0x800F_0001,
    0x80E4_0000,
    0xA0E4_0008,
    0x80E4_0000,
    0x0300_0009,
    0xC001_0000,
    0x80E4_0001,
    0xA0E4_0004,
    0x0300_0009,
    0xC002_0000,
    0x80E4_0001,
    0xA0E4_0005,
    0x0300_0009,
    0xC004_0000,
    0x80E4_0001,
    0xA0E4_0006,
    0x0300_0009,
    0xC008_0000,
    0x80E4_0001,
    0xA0E4_0007,
    0x0000_FFFF,
];

/// Transforms `v0` by `c0..c3`, then scales and offsets it by one constant after the other.
///
/// A compiler that may regroup the sum and the product combines the
/// constants first, which rounds differently.
///
/// ```text
/// vs_2_0
/// dcl_position v0
/// dp4 r0.x, v0, c0
/// dp4 r0.y, v0, c1
/// dp4 r0.z, v0, c2
/// dp4 r0.w, v0, c3
/// mul r1, r0, c8
/// mul r1, r1, c9
/// add r1, r1, c10
/// add r1, r1, c14
/// add oPos, r1, r0
/// ```
const CHAIN_VS: [u32; 41] = [
    0xFFFE_0200,
    0x0200_001F,
    0x8000_0000,
    0x900F_0000,
    0x0300_0009,
    0x8001_0000,
    0x90E4_0000,
    0xA0E4_0000,
    0x0300_0009,
    0x8002_0000,
    0x90E4_0000,
    0xA0E4_0001,
    0x0300_0009,
    0x8004_0000,
    0x90E4_0000,
    0xA0E4_0002,
    0x0300_0009,
    0x8008_0000,
    0x90E4_0000,
    0xA0E4_0003,
    0x0300_0005,
    0x800F_0001,
    0x80E4_0000,
    0xA0E4_0008,
    0x0300_0005,
    0x800F_0001,
    0x80E4_0001,
    0xA0E4_0009,
    0x0300_0002,
    0x800F_0001,
    0x80E4_0001,
    0xA0E4_000A,
    0x0300_0002,
    0x800F_0001,
    0x80E4_0001,
    0xA0E4_000E,
    0x0300_0002,
    0xC00F_0000,
    0x80E4_0001,
    0x80E4_0000,
    0x0000_FFFF,
];

/// `mov oC0, c0` in `ps_2_0`.
const COLOR_PS: [u32; 5] = [
    0xFFFF_0200,
    0x0200_0001,
    0x800F_0800,
    0xA0E4_0000,
    0x0000_FFFF,
];

/// The position all vertex shaders here read.
const POSITION: [VertexAttrDesc; 1] = [VertexAttrDesc {
    attr_index: 0,
    buffer_index: 0,
    offset: 0,
    format: VertexFormat::Float3,
}];

fn program(tokens: &[u32]) -> ShaderProgram {
    let parsed = mtld3d_core::dxso::parse(tokens).expect("a program");
    ShaderProgram {
        id: ProgramId::from_tokens(tokens),
        parsed: Arc::new(parsed),
    }
}

fn vertex_input(tokens: &[u32]) -> ShaderInput<ShaderProgram> {
    ShaderInput::Vertex {
        program: program(tokens),
        provided_input_mask: 1,
        clip_plane_count: 0,
        sampler_kinds: VsSamplerKinds::default(),
    }
}

fn pixel_input(tokens: &[u32]) -> ShaderInput<ShaderProgram> {
    ShaderInput::Pixel {
        program: program(tokens),
        variant: VariantKey::default(),
    }
}

/// The unlit fixed-function vertex shader of a position alone.
fn fixed_vertex_input() -> ShaderInput<ShaderProgram> {
    let mut states = render_state_defaults();
    states[D3DRS_LIGHTING as usize] = 0;
    let (elements, _) = mtld3d_core::convert::fvf_to_elements(mtld3d_types::D3DFVF_XYZ);
    let layout = mtld3d_core::convert::ff_vs_layout_from_elements(&elements);
    let passthrough = rhw_passthrough(&elements);
    ShaderInput::FixedVertex(FfState::new().build_vs_key(&states, layout, 0, passthrough))
}

/// A device with the table that owns the libraries built on it.
struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    bodies: BodyTable<StageLibHandles>,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        for body in self.bodies.drain_ready() {
            destroy_resources_bulk(DestroyKind::ShaderFunction, &[body.func.raw()]);
            destroy_resources_bulk(DestroyKind::ShaderLibrary, &[body.library.raw()]);
        }
    }
}

impl Gpu {
    fn new() -> Self {
        Self {
            device: crate::metal::test_device().expect("a Metal device"),
            bodies: BodyTable::new(),
        }
    }

    fn handle(&self) -> MetalHandle<MTLDeviceKind> {
        // SAFETY: `self` owns the device longer than any call that gets the handle.
        unsafe { MetalHandle::new(Retained::as_ptr(&self.device) as u64) }
    }

    fn build(
        &self,
        input: &ShaderInput<ShaderProgram>,
        emitted: &Emitted,
    ) -> StageLibrary<StageLibHandles> {
        let kind = input.kind().expect("a shader model");
        let request = LibraryRequest {
            device: self.handle(),
            reference: ShaderRecordRef::new(kind, 1),
            bodies: &self.bodies,
        };
        stage_library(
            &request,
            emitted,
            || input.emit_msl(),
            &mut ShaderTimings::new(),
        )
    }

    /// The function of `input` in `language`, which nothing may refuse.
    fn function(
        &self,
        input: &ShaderInput<ShaderProgram>,
        language: ShaderLanguage,
    ) -> MetalHandle<MTLFunctionKind> {
        let emitted = ShaderEmitter::new(language).emit(input).expect("code");
        assert_eq!(emitted.code.language(), language, "{:?}", emitted.refusal);
        self.function_of(input, &emitted)
    }

    fn function_of(
        &self,
        input: &ShaderInput<ShaderProgram>,
        emitted: &Emitted,
    ) -> MetalHandle<MTLFunctionKind> {
        let built = self.build(input, emitted);
        assert_eq!((built.refusal, built.failure), (None, None));
        built.handles.expect("a library").func
    }

    /// Build the pipeline of two functions, of which `inputs` are the shaders.
    fn pipeline(
        &self,
        functions: Functions,
        inputs: Option<[&ShaderInput<ShaderProgram>; 2]>,
    ) -> PairPipeline<MetalHandle<MTLRenderPipelineStateKind>> {
        self.pipeline_with(&POSITION, functions, inputs)
    }

    fn pipeline_with(
        &self,
        vertex_attrs: &[VertexAttrDesc],
        functions: Functions,
        inputs: Option<[&ShaderInput<ShaderProgram>; 2]>,
    ) -> PairPipeline<MetalHandle<MTLRenderPipelineStateKind>> {
        let snapshot = snapshot(functions);
        let shader = PairShaderId {
            is_programmable: true,
            hash: 1,
        };
        let request = PipelineRequest {
            device: self.handle(),
            snapshot: &snapshot,
            vertex_attrs,
            bodies: &self.bodies,
            vs: shader,
            ps: shader,
        };
        let msl = |stage: &ShaderStage| {
            let [vs, ps] = inputs?;
            StageMsl::of(match stage {
                ShaderStage::Vertex => vs,
                ShaderStage::Pixel => ps,
            })
        };
        pipeline(&request, msl, &mut PipelineTimings::new())
    }
}

/// A vertex and a pixel function.
type Functions = [MetalHandle<MTLFunctionKind>; 2];

fn snapshot([vs_fn, ps_fn]: Functions) -> PipelineSnapshot {
    let mut stream_layouts = [StreamLayout::UNUSED; MAX_STREAMS as usize];
    stream_layouts[0] = StreamLayout {
        stride: 12,
        step: VertexStepFunction::PerVertex,
        step_rate: 1,
    };
    PipelineSnapshot {
        vs_fn,
        ps_fn,
        vdecl_hash: 0,
        stream_layouts,
        color_format: PixelFormat::Bgra8Unorm,
        attach: PipelineAttachFlags::HAS_DEPTH | PipelineAttachFlags::HAS_COLOR_OUTPUT,
        rs: PipelineRsBits {
            src_blend: 2,
            dst_blend: 1,
            blend_op: 1,
            color_write_mask: 0xF,
            ..PipelineRsBits::default()
        },
        extra: ExtraColorAttachments::NONE,
        ps_color_out_mask: 1,
        sample_count: 1,
    }
}

/// The functions a built pipeline has, by the labels it is named with.
fn label(pipeline: &PairPipeline<MetalHandle<MTLRenderPipelineStateKind>>) -> String {
    let state = pipeline.pipeline.expect("a pipeline").into_retained();
    state.expect("live").label().expect("a label").to_string()
}

fn release(pipeline: &PairPipeline<MetalHandle<MTLRenderPipelineStateKind>>) {
    if let Some(pipeline) = pipeline.pipeline {
        crate::metal::destroy_render_pipeline(pipeline.raw());
    }
}

#[test]
fn native_shader_build_resets_empty_inputs_and_retains_outputs_after_pool_drain() {
    objc2::rc::autoreleasepool(|_| {
        for (source, entry) in [("", "probe"), ("invalid MSL", "")] {
            let mut timings = ShaderTimings {
                preparation_ns: u64::MAX,
                library_ns: u64::MAX,
                function_ns: u64::MAX,
            };
            assert!(
                compile_stage_library(
                    MetalHandle::NULL,
                    &ShaderCode::Msl(source.to_owned()),
                    entry,
                    "mtld3d-vs-probe",
                    &mut timings
                )
                .is_err()
            );
            assert_eq!(
                (
                    timings.preparation_ns,
                    timings.library_ns,
                    timings.function_ns
                ),
                (0, 0, 0),
                "empty input resets all phases before native compilation"
            );
        }

        let device = crate::metal::test_device().expect("Metal device for shader lifetime test");
        // SAFETY: device owns this live Metal device until the build completes.
        let device_handle = unsafe { MetalHandle::new(Retained::as_ptr(&device) as u64) };
        // Metal shares one function between equal sources, so no other test compiles this one.
        let source = "#include <metal_stdlib>\nusing namespace metal;\nvertex float4 lifetime_probe(uint id [[vertex_id]]) { return float4(float(id), 0, 0, 1); }";
        let handles = compile_stage_library(
            device_handle,
            &ShaderCode::Msl(source.to_owned()),
            "lifetime_probe",
            "mtld3d-vs-probe",
            &mut ShaderTimings::new(),
        )
        .expect("native shader build succeeds");
        // The build's inner pool has drained; only canonical output retains remain.
        let library = handles
            .library
            .into_retained()
            .expect("live library output");
        let function = handles.func.into_retained().expect("live function output");
        assert_eq!(
            library.label().expect("library label").to_string(),
            "mtld3d-vs-probe"
        );
        assert_eq!(
            function.label().expect("function label").to_string(),
            "mtld3d-vs-probe",
            "the function carries the body's label too"
        );
        assert_eq!(
            function.name().to_string(),
            "lifetime_probe",
            "the entry point keeps its name"
        );
        drop(function);
        drop(library);
        crate::handlers::destroy_resources_bulk(DestroyKind::ShaderFunction, &[handles.func.raw()]);
        crate::handlers::destroy_resources_bulk(
            DestroyKind::ShaderLibrary,
            &[handles.library.raw()],
        );
    });
}

#[test]
fn an_air_library_has_the_entry_point_and_the_label_of_its_body() {
    let gpu = Gpu::new();
    for input in [
        vertex_input(&TRANSFORM_VS),
        fixed_vertex_input(),
        pixel_input(&COLOR_PS),
    ] {
        let mut air = ShaderEmitter::new(ShaderLanguage::Air);
        let emitted = air.emit(&input).expect("AIR");
        let built = gpu.build(&input, &emitted);
        assert!(matches!(built.origin, LibraryOrigin::Compiled));
        assert_eq!(built.body, emitted.code.body());
        let function = built.handles.expect("a library").func.into_retained();
        let function = function.expect("live");
        let kind = input.kind().expect("a shader model");
        assert_eq!(function.name().to_string(), kind.entry_name());
        let label = function.label().expect("a label").to_string();
        assert_eq!(label, built.body.label(&kind.shader_stage()));
        assert!(label.contains("-air-"), "{label}");
    }
}

#[test]
fn a_metallib_metal_refuses_is_built_from_msl() {
    let gpu = Gpu::new();
    let input = pixel_input(&COLOR_PS);
    let refused = Emitted {
        code: ShaderCode::Air {
            bytes: b"MTLB, but nothing else of a library".to_vec(),
            hash: 7,
        },
        refusal: None,
    };
    let built = gpu.build(&input, &refused);
    assert!(built.handles.is_some());
    assert_eq!(built.body, BodyId::of_msl(&input.emit_msl().expect("MSL")));
    let reason = built.refusal.expect("Metal's reason");
    assert_ne!(reason, "");
    assert_eq!(built.failure, None);
}

#[test]
fn msl_metal_refuses_has_no_second_form() {
    let gpu = Gpu::new();
    let refused = Emitted {
        code: ShaderCode::Msl("no such language".to_owned()),
        refusal: None,
    };
    let built = gpu.build(&pixel_input(&COLOR_PS), &refused);
    assert!(built.handles.is_none());
    assert!(built.failure.is_some_and(|reason| !reason.is_empty()));
    assert_eq!(built.refusal, None);
}

/// Metal refuses the pair for its AIR pixel function, and the MSL form of that alone is built.
#[test]
fn a_refused_pipeline_keeps_its_air_vertex_function() {
    let gpu = Gpu::new();
    let vs = vertex_input(&TRANSFORM_VS);
    let ps = pixel_input(&COLOR_PS);
    let emitted = ShaderEmitter::new(ShaderLanguage::Air).emit(&ps);
    let refused = gpu.function_of(&ps, &unbuildable(emitted.expect("AIR")));
    for language in [ShaderLanguage::Air, ShaderLanguage::Msl] {
        let vs_fn = gpu.function(&vs, language);
        let built = gpu.pipeline([vs_fn, refused], Some([&vs, &ps]));
        assert!(built.is_fallback(), "{:?}", built.refusal);
        let vs_label = vs_fn.into_retained().expect("live").label();
        let ps_label = BodyId::of_msl(&ps.emit_msl().expect("MSL")).label(&ShaderStage::Pixel);
        assert_eq!(
            label(&built),
            format!("{} + {ps_label}", vs_label.expect("a label")),
            "only the pixel function is replaced"
        );
        release(&built);
    }
}

/// Metal refuses a vertex function without the attribute it reads, whatever it is built from.
#[test]
fn a_pipeline_without_another_form_or_refused_in_both_is_no_fallback() {
    let gpu = Gpu::new();
    let vs = vertex_input(&TRANSFORM_VS);
    let ps = pixel_input(&COLOR_PS);
    let functions = [
        gpu.function(&vs, ShaderLanguage::Air),
        gpu.function(&ps, ShaderLanguage::Air),
    ];
    for inputs in [None, Some([&vs, &ps])] {
        let built = gpu.pipeline_with(&[], functions, inputs);
        assert!(built.pipeline.is_none() && !built.is_fallback());
        assert!(built.refusal.is_some_and(|reason| !reason.is_empty()));
        assert_eq!(built.failure.is_some(), inputs.is_some(), "the MSL reason");
        assert_ne!(built.failure.as_deref(), Some(""));
    }
}

/// Side of the targets of [`draw_twice`].
const SIZE: usize = 256;

/// Draw the first pipeline with depth writes, then the second where the depth is equal.
///
/// Returns the pixels as BGRA: blue from the first pass, green from the second.
fn draw_twice(gpu: &Gpu, pipelines: [MetalHandle<MTLRenderPipelineStateKind>; 2]) -> Vec<[u8; 4]> {
    let device = &gpu.device;
    let target = |format, storage| {
        let descriptor = MTLTextureDescriptor::new();
        descriptor.setPixelFormat(format);
        // SAFETY: the size is within the limits of a texture.
        unsafe { descriptor.setWidth(SIZE) };
        // SAFETY: as above.
        unsafe { descriptor.setHeight(SIZE) };
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        descriptor.setStorageMode(storage);
        device
            .newTextureWithDescriptor(&descriptor)
            .expect("a target")
    };
    let color = target(MTLPixelFormat::BGRA8Unorm, MTLStorageMode::Shared);
    let depth = target(MTLPixelFormat::Depth32Float, MTLStorageMode::Private);
    let pass = MTLRenderPassDescriptor::new();
    // SAFETY: a pass has eight colour attachments.
    let attachment = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
    attachment.setTexture(Some(&color));
    attachment.setLoadAction(MTLLoadAction::Clear);
    attachment.setStoreAction(MTLStoreAction::Store);
    attachment.setClearColor(MTLClearColor {
        red: 0.0,
        green: 0.0,
        blue: 0.0,
        alpha: 0.0,
    });
    let attachment = pass.depthAttachment();
    attachment.setTexture(Some(&depth));
    attachment.setLoadAction(MTLLoadAction::Clear);
    attachment.setClearDepth(1.0);

    let buffer = |floats: &[f32]| -> Retained<ProtocolObject<dyn MTLBuffer>> {
        let start = NonNull::from(floats).cast();
        let options = MTLResourceOptions::StorageModeShared;
        // SAFETY: the pointer and length describe `floats`, which Metal copies.
        unsafe { device.newBufferWithBytes_length_options(start, size_of_val(floats), options) }
            .expect("a buffer")
    };
    let vertices = triangles();
    // Nearly the identity, with rows whose products all round.
    let rows: [[f32; 4]; 4] = [
        [0.913, 0.037, 0.021, 0.013],
        [-0.029, 0.887, 0.033, 0.017],
        [0.011, 0.023, 0.471, 0.193],
        [0.019, -0.031, 0.127, 1.071],
    ];
    let constants: Vec<f32> = rows.as_flattened().repeat(64);
    let vertex_buffers = [
        (0, buffer(&vertices)),
        (VS_FLOAT_CONST_SLOT, buffer(&constants)),
        (VS_DRAW_SLOT, buffer(&[0.0; 256])),
        (VS_POS_FIXUP_SLOT, buffer(&[0.0; 8])),
    ];
    let queue = device.newCommandQueue().expect("a queue");
    let commands = queue.commandBuffer().expect("a command buffer");
    let encoder = commands
        .renderCommandEncoderWithDescriptor(&pass)
        .expect("an encoder");
    for (slot, buffer) in &vertex_buffers {
        let slot = usize::try_from(*slot).expect("a slot");
        // SAFETY: the slot is one of the 31 of a stage.
        unsafe { encoder.setVertexBuffer_offset_atIndex(Some(buffer), 0, slot) };
    }
    let passes = [
        (MTLCompareFunction::Always, [0.0, 0.0, 1.0, 0.0]),
        (MTLCompareFunction::Equal, [0.0, 1.0, 0.0, 0.0]),
    ];
    for (pipeline, (compare, rgba)) in pipelines.into_iter().zip(passes) {
        let descriptor = MTLDepthStencilDescriptor::new();
        descriptor.setDepthCompareFunction(compare);
        descriptor.setDepthWriteEnabled(compare == MTLCompareFunction::Always);
        let state = device.newDepthStencilStateWithDescriptor(&descriptor);
        encoder.setDepthStencilState(Some(&state.expect("a depth state")));
        encoder.setRenderPipelineState(&pipeline.into_retained().expect("live"));
        let slot = usize::try_from(PS_FLOAT_CONST_SLOT).expect("a slot");
        let color = buffer(&rgba.repeat(256));
        // SAFETY: as above.
        unsafe { encoder.setFragmentBuffer_offset_atIndex(Some(&color), 0, slot) };
        // SAFETY: the vertex buffer holds three floats for each vertex of the draw.
        unsafe {
            encoder.drawPrimitives_vertexStart_vertexCount(
                MTLPrimitiveType::Triangle,
                0,
                vertices.len() / 3,
            );
        };
    }
    encoder.endEncoding();
    commands.commit();
    commands.waitUntilCompleted();
    assert_eq!(
        commands.status(),
        MTLCommandBufferStatus::Completed,
        "{:?}",
        commands.error()
    );
    let mut pixels = vec![[0_u8; 4]; SIZE * SIZE];
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: SIZE,
            height: SIZE,
            depth: 1,
        },
    };
    let start = NonNull::from(pixels.as_mut_slice()).cast();
    // SAFETY: `pixels` has room for every row of the target.
    unsafe { color.getBytes_bytesPerRow_fromRegion_mipmapLevel(start, SIZE * 4, region, 0) };
    pixels
}

/// A grid of small triangles, each corner at a depth of its own.
fn triangles() -> Vec<f32> {
    const CELLS: u16 = 64;
    let corner = |column: u16, row: u16| {
        let at = |cell: u16| (f32::from(cell) / f32::from(CELLS)).mul_add(0.83, -0.41);
        let depth = f32::from((column * 7 + row * 13) % 17) / 41.0 + 0.2;
        [at(column), at(row), depth]
    };
    (0..CELLS * CELLS)
        .map(|cell| (cell % CELLS, cell / CELLS))
        .flat_map(|(x, y)| [corner(x, y), corner(x + 1, y), corner(x, y + 1)])
        .flatten()
        .collect()
}

/// A pass that tests for the depth of an earlier one has to compute its positions bit by bit.
///
/// The first pass uses the AIR vertex function. The second has each mix of
/// languages a fallback can leave a pipeline with.
#[test]
fn a_vertex_shader_computes_one_position_in_both_languages() {
    let gpu = Gpu::new();
    let ps = pixel_input(&COLOR_PS);
    let languages = [ShaderLanguage::Air, ShaderLanguage::Msl];
    for vs in [
        vertex_input(&TRANSFORM_VS),
        vertex_input(&CHAIN_VS),
        fixed_vertex_input(),
    ] {
        let vertex = languages.map(|language| gpu.function(&vs, language));
        let pixel = languages.map(|language| gpu.function(&ps, language));
        let first = gpu.pipeline([vertex[0], pixel[0]], None);
        for (vs_language, vs_fn) in languages.into_iter().zip(vertex) {
            for (ps_language, ps_fn) in languages.into_iter().zip(pixel) {
                let second = gpu.pipeline([vs_fn, ps_fn], None);
                let pixels = autoreleasepool(|_| {
                    draw_twice(
                        &gpu,
                        [&first, &second].map(|p| p.pipeline.expect("mixed stages link")),
                    )
                });
                let count = |channel: usize| pixels.iter().filter(|p| p[channel] == 255).count();
                assert_eq!(
                    count(0),
                    0,
                    "pixels of the first pass left by {vs_language:?} VS and {ps_language:?} PS"
                );
                assert!(count(1) > 2000, "{} pixels drawn", count(1));
                release(&second);
            }
        }
        release(&first);
    }
}
