use std::sync::Arc;

use mtld3d_core::{
    dxso::{VariantFlags, VariantKey, VsSamplerKinds},
    pipeline_state::{
        ExtraColorAttachments, PipelineAttachFlags, PipelineRsBits, PipelineSnapshot, StreamLayout,
    },
    shader_emit::ShaderCode,
};
use mtld3d_shared::{
    VertexAttrDesc,
    mtl::{PixelFormat, VertexFormat, VertexStepFunction},
};

use super::*;

/// `mov oC0, c<register>` in `ps_2_0`, drawn with the alpha comparison `alpha_func`.
fn pixel(register: u32, alpha_func: u8) -> CacheEntry {
    CacheEntry::new(ShaderInput::Pixel {
        program: Arc::from([
            0xFFFF_0200,
            0x0200_0001,
            0x800F_0800,
            0xA0E4_0000 | register,
            0x0000_FFFF,
        ]),
        variant: VariantKey {
            alpha_func,
            ..VariantKey::DEFAULT
        },
    })
    .expect("a pixel program")
}

fn shader<'a>(entry: &'a CacheEntry, msl: &str) -> EmittedShader<'a> {
    EmittedShader {
        entry,
        emitted: Emitted {
            code: ShaderCode::Msl(msl.to_owned()),
            refusal: None,
        },
    }
}

/// The first shader of each body builds it, and the others come after every first one.
#[test]
fn the_first_shader_of_a_body_builds_it_for_the_others() {
    let entry = pixel(0, 0);
    let shaders = ["body a", "body b", "body a", "body a"].map(|msl| shader(&entry, msl));
    let order = BuildOrder::of(&shaders);
    assert_eq!(order.first, [0, 1]);
    assert_eq!(order.sharing, [2, 3]);
    let none = BuildOrder::of(&[]);
    assert!(none.first.is_empty() && none.sharing.is_empty());
}

/// A record whose program the parser refuses costs its own library, not another's.
#[test]
fn a_record_that_does_not_emit_is_left_out() {
    let refused = CacheEntry::new(ShaderInput::Pixel {
        program: Arc::from([0xFFFF_0200, 0x0000_DEAD, 0x0000_FFFF]),
        variant: VariantKey::DEFAULT,
    })
    .expect("a framed program");
    let entries = [pixel(0, 0), refused, pixel(1, 0)];
    let start = || ShaderEmitter::new(ShaderLanguage::Msl);
    let emitted = startup_work::map_with(&entries, &AtomicBool::new(false), start, emit);
    assert_eq!(emitted.len(), 3);
    let mut perf = mtld3d_core::perf::compilation::CompilationPerf::new();
    let ready = keep_emitted(MetalHandle::NULL, &entries, emitted, &mut perf);
    let keys: Vec<u64> = ready.iter().map(|shader| shader.entry.key()).collect();
    assert_eq!(keys, [entries[0].key(), entries[2].key()]);
    assert_ne!(ready[0].emitted.code.body(), ready[1].emitted.code.body());
}

/// The cache file every build has to load, written by the tests of `shader_cache`.
const STORED_FILE: &[u8] =
    include_bytes!("../../../../windows/core/src/shader_cache/fixtures/format-23.bin");

/// `dcl_position v0; mov oPos, v0` in `vs_2_0`, for a draw that supplies the attributes `provided`.
fn vertex(provided: u16) -> CacheEntry {
    CacheEntry::new(ShaderInput::Vertex {
        program: Arc::from([
            0xFFFE_0200,
            0x0200_001F,
            0x8000_0000,
            0x900F_0000,
            0x0200_0001,
            0xC00F_0000,
            0x90E4_0000,
            0x0000_FFFF,
        ]),
        provided_input_mask: provided,
        clip_plane_count: 0,
        sampler_kinds: VsSamplerKinds::default(),
    })
    .expect("a vertex program")
}

/// A `ps_3_0` the AIR emitter refuses, for its `r40`.
fn far_temporary_pixel() -> CacheEntry {
    CacheEntry::new(ShaderInput::Pixel {
        program: Arc::from([
            0xFFFF_0300,
            0x0200_0001,
            0x800F_0028,
            0xA0E4_0000,
            0x0200_0001,
            0x800F_0800,
            0x80E4_0028,
            0x0000_FFFF,
        ]),
        variant: VariantKey::DEFAULT,
    })
    .expect("a pixel program")
}

/// `dcl_normal v0; mov oC0, v0` in `ps_3_0`; `linked` says whether the vertex shader writes it.
///
/// Metal builds no pipeline of the linked form with [`vertex`], which writes no normal.
fn normal_pixel(linked: u8) -> CacheEntry {
    CacheEntry::new(ShaderInput::Pixel {
        program: Arc::from([
            0xFFFF_0300,
            0x0200_001F,
            0x8000_0003,
            0x900F_0000,
            0x0200_0001,
            0x800F_0800,
            0x90E4_0000,
            0x0000_FFFF,
        ]),
        variant: VariantKey {
            linked_input_mask: linked,
            ..VariantKey::DEFAULT
        },
    })
    .expect("a pixel program")
}

fn recipe(vs: &CacheEntry, ps: &CacheEntry) -> shader_cache::PipelineRecipe {
    let mut stream_layouts = [StreamLayout::UNUSED; mtld3d_types::MAX_STREAMS as usize];
    stream_layouts[0] = StreamLayout {
        stride: 16,
        step: VertexStepFunction::PerVertex,
        step_rate: 1,
    };
    let snapshot = PipelineSnapshot {
        vs_fn: MetalHandle::NULL,
        ps_fn: MetalHandle::NULL,
        vdecl_hash: 1,
        stream_layouts,
        color_format: PixelFormat::Bgra8Unorm,
        attach: PipelineAttachFlags::HAS_COLOR_OUTPUT,
        rs: PipelineRsBits {
            color_write_mask: 0xF,
            ..PipelineRsBits::default()
        },
        extra: ExtraColorAttachments::NONE,
        ps_color_out_mask: 1,
        sample_count: 1,
    };
    let attributes = [VertexAttrDesc {
        attr_index: 0,
        buffer_index: 0,
        offset: 0,
        format: VertexFormat::Float4,
    }];
    shader_cache::PipelineRecipe::from_snapshot(
        vs.reference(),
        ps.reference(),
        &snapshot,
        &attributes,
    )
}

/// Append a pair with its pipeline, of which the AIR emitter refuses the pixel shader.
fn append_pair(path: &std::path::Path) -> std::io::Result<()> {
    let (vs, ps) = (vertex(1), far_temporary_pixel());
    let writer = shader_cache::CacheWriter::open(path)?;
    writer.append_shader(&vs)?;
    writer.append_shader(&ps)?;
    writer.append_pipeline(&recipe(&vs, &ps))
}

/// The label Metal shows for a shader's function.
fn function_label(handles: &StageLibHandles) -> String {
    use objc2_metal::MTLFunction;

    use crate::metal::handle::IntoRetained;

    let function = handles.func.into_retained().expect("a live function");
    function.label().expect("a label").to_string()
}

/// What a launch in `language` builds of a file with `shaders` and `pipelines`.
fn warmed(
    language: ShaderLanguage,
    shaders: &[CacheEntry],
    pipelines: &[shader_cache::PipelineRecipe],
    emit: impl Fn(&mut ShaderEmitter, &CacheEntry) -> Emission + Sync,
) -> Warmed {
    use objc2::rc::Retained;

    let mut file = Vec::new();
    shader_cache::write_header(&mut file);
    shader_cache::write_bundle(&mut file, shaders, pipelines);
    let records = shader_cache::read_records(&file);
    let device = crate::metal::test_device().expect("a Metal device");
    // SAFETY: `device` stays retained until the pre-warm returned.
    let handle = unsafe { MetalHandle::new(Retained::as_ptr(&device) as u64) };
    warm(handle, &records, &AtomicBool::new(false), language, emit)
}

/// The library a pre-warm gave the record of `entry`.
fn library_of(warmed: &Warmed, entry: &CacheEntry) -> StageLibHandles {
    let mut routes = warmed.cache.libraries.iter();
    let route = routes.find(|(reference, _)| *reference == entry.reference());
    route.expect("the record has a library").1
}

/// Metal refuses the pair for its AIR pixel function, and the record's MSL takes its place.
///
/// The emission of the pixel record stands for AIR only Metal refuses: it is the
/// linked form of the shader, while the record names the one without.
#[test]
fn a_refused_pipeline_is_pre_warmed_with_the_msl_of_its_pixel_record() {
    use objc2_metal::MTLRenderPipelineState;

    use crate::metal::handle::IntoRetained;

    let (vs, ps) = (vertex(1), normal_pixel(0));
    let linked = normal_pixel(1);
    let warmed = warmed(
        ShaderLanguage::Air,
        &[vs.clone(), ps.clone()],
        &[recipe(&vs, &ps)],
        |worker, entry| emit(worker, if *entry == ps { &linked } else { entry }),
    );
    let [(_, pipeline)] = warmed.cache.pipelines.as_slice() else {
        panic!("one pipeline");
    };
    let msl = ShaderInput::parse(ps.input()).and_then(|input| input.emit_msl());
    let msl = ShaderCode::Msl(msl.expect("MSL")).body();
    let label = pipeline.into_retained().expect("live").label();
    let vertex_label = function_label(&library_of(&warmed, &vs));
    assert!(vertex_label.contains("-air-"), "{vertex_label}");
    assert_eq!(
        label.expect("a label").to_string(),
        format!("{vertex_label} + {}", msl.label(&ShaderStage::Pixel))
    );
    let pixel_label = function_label(&library_of(&warmed, &ps));
    assert!(
        pixel_label.contains("-air-"),
        "the record keeps {pixel_label}"
    );
    let summary = warmed.summary();
    assert!(
        summary.contains("0 shaders and 1 pipelines from MSL after a refusal of AIR"),
        "{summary}"
    );
    assert!(summary.contains(",    1 pipelines in "), "{summary}");
    assert!(
        summary.contains("    2 shaders total,     2 bodies)"),
        "the MSL library of the pipeline is no shader's: {summary}"
    );
}

/// Every record of a body gets its library, and the ones built from MSL are counted.
#[test]
fn records_of_one_body_share_its_library() {
    let entries = [vertex(1), vertex(3), far_temporary_pixel()];
    for (language, from_msl) in [(ShaderLanguage::Msl, false), (ShaderLanguage::Air, true)] {
        let warmed = warmed(language, &entries, &[], emit);
        let [first, second, _] = entries.each_ref().map(|entry| library_of(&warmed, entry));
        assert_eq!(first.library.raw(), second.library.raw());
        let summary = warmed.summary();
        assert!(summary.contains("1 shaders shared a library"), "{summary}");
        assert!(
            summary.contains("    3 shaders total,     2 bodies)"),
            "{summary}"
        );
        assert_eq!(
            summary.contains("1 shaders and 0 pipelines from MSL after a refusal of AIR"),
            from_msl,
            "{summary}"
        );
    }
}

/// `mov oC0, v0` in `ps_2_0`, drawn into a target with several samples per pixel or with one.
fn color_pixel(flags: VariantFlags) -> CacheEntry {
    CacheEntry::new(ShaderInput::Pixel {
        program: Arc::from([
            0xFFFF_0200,
            0x0200_001F,
            0x8000_0000,
            0x900F_0000,
            0x0200_0001,
            0x800F_0800,
            0x90E4_0000,
            0x0000_FFFF,
        ]),
        variant: VariantKey {
            flags,
            ..VariantKey::DEFAULT
        },
    })
    .expect("a pixel program")
}

/// The variant for several samples is a shader of its own in AIR, and the same one in MSL.
///
/// A record for one sample builds no other variant.
#[test]
fn the_samples_of_a_target_split_a_shader_in_air_only() {
    let (one, several) = (
        color_pixel(VariantFlags::empty()),
        color_pixel(VariantFlags::MULTISAMPLED),
    );
    assert_ne!(one.key(), several.key());
    let both = [one.clone(), several];
    for (language, is_shared) in [(ShaderLanguage::Msl, true), (ShaderLanguage::Air, false)] {
        let warmed_both = warmed(language, &both, &[], emit);
        let [first, second] = both.each_ref().map(|entry| library_of(&warmed_both, entry));
        assert_eq!(first.library.raw() == second.library.raw(), is_shared);
        let bodies = if is_shared { 1 } else { 2 };
        let summary = warmed_both.summary();
        assert!(
            summary.contains(&format!("    2 shaders total,     {bodies} bodies)")),
            "{summary}"
        );
        let alone = warmed(language, std::slice::from_ref(&one), &[], emit);
        assert_eq!(alone.cache.libraries.len(), 1);
    }
}

/// Pre-warm [`STORED_FILE`] and [`append_pair`] in `language` and return what a launch gets.
///
/// First the record key of each library with the label of its function, sorted,
/// then the number of pipelines.
fn prewarmed(language: ShaderLanguage) -> (Vec<(u64, String)>, usize) {
    use objc2::rc::Retained;

    let name = format!("mtld3d-prewarm-{}-{language:?}", std::process::id());
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&dir).expect("a directory");
    let path = dir.join("mtld3d_shaders.bin");
    std::fs::write(&path, STORED_FILE).expect("the cache file");
    append_pair(&path).expect("the pair is added");
    let device = crate::metal::test_device().expect("a Metal device");
    // SAFETY: `device` stays retained until the pre-warm and its cleanup returned.
    let handle = unsafe { MetalHandle::new(Retained::as_ptr(&device) as u64) };
    let warm = run(handle, &AtomicBool::new(false), true, language, Some(path));
    let warm = warm.expect("a readable cache");
    let mut libraries: Vec<_> = warm
        .libraries
        .iter()
        .map(|(reference, handles)| (reference.key(), function_label(handles)))
        .collect();
    libraries.sort();
    let pipelines = warm.pipelines.len();
    drop(warm);
    std::fs::remove_dir_all(&dir).expect("the directory goes");
    (libraries, pipelines)
}

/// One cache file serves both languages: the same records, libraries and pipelines.
#[test]
fn both_languages_load_the_same_cache_file() {
    let (msl, msl_pipelines) = prewarmed(ShaderLanguage::Msl);
    let (air, air_pipelines) = prewarmed(ShaderLanguage::Air);
    let keys =
        |shaders: &[(u64, String)]| -> Vec<u64> { shaders.iter().map(|(key, _)| *key).collect() };
    assert_eq!(keys(&msl), keys(&air));
    assert_eq!((msl.len(), msl_pipelines, air_pipelines), (8, 1, 1));
    let of_air = |shaders: &[(u64, String)]| {
        let labels = shaders.iter().map(|(_, label)| label);
        labels.filter(|label| label.contains("-air-")).count()
    };
    assert_eq!(of_air(&msl), 0);
    assert_eq!(of_air(&air), 7, "all but the one the emitter refuses");
}
