use std::sync::Arc;

use mtld3d_core::{
    dxso::{VariantKey, VsSamplerKinds},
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

/// Append a pair with its pipeline; the AIR emitter refuses the pixel shader for its `r40`.
fn append_pair(path: &std::path::Path) -> std::io::Result<()> {
    let vs = CacheEntry::new(ShaderInput::Vertex {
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
        provided_input_mask: 1,
        clip_plane_count: 0,
        sampler_kinds: VsSamplerKinds::default(),
    })
    .expect("a program");
    let ps = CacheEntry::new(ShaderInput::Pixel {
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
    .expect("a program");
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
    let writer = shader_cache::CacheWriter::open(path)?;
    writer.append_shader(&vs)?;
    writer.append_shader(&ps)?;
    writer.append_pipeline(&shader_cache::PipelineRecipe::from_snapshot(
        vs.reference(),
        ps.reference(),
        &snapshot,
        &attributes,
    ))
}

/// Pre-warm [`STORED_FILE`] and [`append_pair`] in `language` and return what a launch gets.
///
/// First the record key of each library with the label of its function, sorted,
/// then the number of pipelines.
fn prewarmed(language: ShaderLanguage) -> (Vec<(u64, String)>, usize) {
    use objc2::rc::Retained;
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLFunction};

    use crate::metal::handle::IntoRetained;

    let name = format!("mtld3d-prewarm-{}-{language:?}", std::process::id());
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&dir).expect("a directory");
    let path = dir.join("mtld3d_shaders.bin");
    std::fs::write(&path, STORED_FILE).expect("the cache file");
    append_pair(&path).expect("the pair is added");
    let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
    // SAFETY: `device` stays retained until the pre-warm and its cleanup returned.
    let handle = unsafe { MetalHandle::new(Retained::as_ptr(&device) as u64) };
    let warm = run(handle, &AtomicBool::new(false), true, language, Some(path));
    let warm = warm.expect("a readable cache");
    let mut libraries: Vec<_> = warm
        .libraries
        .iter()
        .map(|(reference, handles)| {
            let function = handles.func.into_retained().expect("a live function");
            let label = function.label().expect("a label").to_string();
            (reference.key(), label)
        })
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
