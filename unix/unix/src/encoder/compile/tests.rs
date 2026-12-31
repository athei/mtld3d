use std::{
    sync::{Arc, Weak, mpsc},
    thread,
    time::Duration,
};

use mtld3d_core::{
    async_compile::TicketSource, dxso::parse, passes::BackbufferContents, shader_cache::CacheLoad,
    shader_key::CachedKind,
};

use super::*;
use crate::shader_build::unbuildable::unbuildable;

const WAIT: Duration = Duration::from_secs(5);

fn retained_job() -> (QueuedJob, Weak<DxsoProgram>) {
    let tokens = [
        0xFFFF_0200,
        0x0200_0001,
        0x800F_0800,
        0xA0E4_0000,
        0x0000_FFFF,
    ];
    let program = Arc::new(parse(&tokens).expect("valid shader"));
    let weak = Arc::downgrade(&program);
    let job = QueuedJob {
        job: CompileJob::Library(LibraryJob {
            input: ShaderInput::Pixel {
                program: ShaderProgram {
                    id: ProgramId::from_tokens(&tokens),
                    parsed: program,
                },
                variant: VariantKey::default(),
            },
            reference: ShaderRecordRef::new(CachedKind::Sm2Ps, 1),
            device: MetalHandle::NULL,
            persist: false,
            cache_path: None,
        }),
        enqueued_tsc: 0,
    };
    (job, weak)
}

/// Cancellation drops queued owners while a running job retains its owner through close and join.
#[test]
fn canceled_queue_and_blocked_worker_release_distinct_job_owners() {
    let queue = Arc::new(CompileQueue::new());
    let mut tickets = TicketSource::new();
    let running_ticket = tickets.issue();
    let (running, running_owner) = retained_job();
    queue.push(running_ticket, running);
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let worker_queue = Arc::clone(&queue);
    let worker = thread::spawn(move || {
        worker_main_with(&worker_queue, |ticket, job| {
            assert_eq!(ticket, running_ticket, "only the first job may execute");
            entered_tx.send(()).expect("test is waiting for entry");
            release_rx
                .recv_timeout(WAIT)
                .expect("release blocked build");
            drop(job);
            true
        });
    });
    entered_rx
        .recv_timeout(WAIT)
        .expect("worker took first job");
    let canceled_ticket = tickets.issue();
    let (canceled, canceled_owner) = retained_job();
    queue.push(canceled_ticket, canceled);
    assert_eq!(running_owner.strong_count(), 1);
    assert_eq!(canceled_owner.strong_count(), 1);
    let (ticket, pending) = queue.take_any().expect("unstarted job can be canceled");
    assert_eq!(ticket, canceled_ticket);
    drop(pending);
    assert!(
        canceled_owner.upgrade().is_none(),
        "canceled job drops its sole owner"
    );
    assert!(queue.take_any().is_none());
    queue.close();
    assert!(
        !worker.is_finished(),
        "closing cannot end an executing build"
    );
    assert_eq!(
        running_owner.strong_count(),
        1,
        "running build still owns its input"
    );
    let (joining_tx, joining_rx) = mpsc::channel();
    let (joined_tx, joined_rx) = mpsc::channel();
    let joiner = thread::spawn(move || {
        joining_tx.send(()).expect("join starts");
        worker.join().expect("compile worker exits after release");
        joined_tx.send(()).expect("join completion observed");
    });
    joining_rx.recv_timeout(WAIT).expect("join attempt started");
    assert!(
        joined_rx.try_recv().is_err(),
        "join cannot complete before build release"
    );
    release_tx.send(()).expect("worker still awaits release");
    joined_rx
        .recv_timeout(WAIT)
        .expect("join completes after release");
    joiner.join().expect("join observer exits");
    assert!(
        running_owner.upgrade().is_none(),
        "running job drops its sole owner"
    );
    assert!(
        canceled_owner.upgrade().is_none(),
        "no canceled owner was revived"
    );
}

fn pipeline_job(sibling_of: Option<u64>) -> QueuedJob {
    let snapshot = PipelineSnapshot {
        vs_fn: MetalHandle::NULL,
        ps_fn: MetalHandle::NULL,
        vdecl_hash: 0,
        stream_layouts: [mtld3d_core::pipeline_state::StreamLayout::UNUSED;
            mtld3d_types::MAX_STREAMS as usize],
        color_format: mtld3d_shared::mtl::PixelFormat::Bgra8Unorm,
        attach: mtld3d_core::pipeline_state::PipelineAttachFlags::empty(),
        rs: mtld3d_core::pipeline_state::PipelineRsBits::default(),
        extra: mtld3d_core::pipeline_state::ExtraColorAttachments::NONE,
        ps_color_out_mask: 1,
        sample_count: 1,
    };
    let shader = PairShaderId {
        is_programmable: true,
        hash: 1,
    };
    QueuedJob {
        job: CompileJob::Pipeline(Box::new(PipelineJob {
            snapshot,
            vertex_attrs: Vec::new(),
            identity: PipelineIdentity {
                shader_refs: None,
                vs: shader,
                ps: shader,
                inputs: None,
            },
            sibling_of,
            device: MetalHandle::NULL,
            persist: false,
            cache_path: None,
        })),
        enqueued_tsc: 0,
    }
}

/// A primary pipeline starts ahead of queued libraries; a no-colour sibling queues with them.
#[test]
fn push_sends_primary_pipelines_ahead_and_siblings_with_the_libraries() {
    let queue = CompileQueue::new();
    let mut tickets = TicketSource::new();
    let library = tickets.issue();
    let sibling = tickets.issue();
    let primary = tickets.issue();
    queue.push(library, retained_job().0);
    queue.push(sibling, pipeline_job(Some(0x1000)));
    queue.push(primary, pipeline_job(None));
    let order: Vec<JobTicket> = core::iter::from_fn(|| queue.take_any())
        .map(|(ticket, _)| ticket)
        .collect();
    assert_eq!(order, [primary, library, sibling]);
}

/// The texture handle `raw`, never dereferenced since these tests submit nothing.
fn target(raw: u64) -> MetalHandle<MTLTextureKind> {
    // SAFETY: tests; an opaque attachment value that nothing dereferences.
    unsafe { MetalHandle::new(raw) }
}

/// The back buffer of [`with_encoder`]'s frame.
fn back_buffer() -> MetalHandle<MTLTextureKind> {
    target(0x1000)
}

/// The depth-stencil attachment of [`with_encoder`]'s frame.
fn depth() -> MetalHandle<MTLTextureKind> {
    target(0x2000)
}

/// Bind `color` as a 640x480 render target 0.
fn bind_color(enc: &mut FrameEncoder, color: MetalHandle<MTLTextureKind>) {
    enc.pass_state.set_color_render_target(
        color,
        640,
        480,
        mtld3d_shared::mtl::PixelFormat::Bgra8Unorm,
        mtld3d_core::render_scale::RenderScale::IDENTITY,
    );
}

/// Run `body` on an encoder in a frame whose back buffer starts with `contents`.
///
/// Skipped with a note where the host has no Metal device.
fn with_encoder(contents: BackbufferContents, body: impl FnOnce(&mut FrameEncoder)) {
    use std::sync::atomic::AtomicU64;

    use mtld3d_core::{
        config::Mtld3dConfig, gpu_caps::GpuCaps, passes::FrameReset, render_scale::RenderScale,
    };
    use mtld3d_shared::{
        clock_calibration::ClockCalibration, mtl::PixelFormat, record_handle::DeviceRecordHandle,
    };
    use objc2::rc::Retained;

    use crate::encoder_service::EncoderContext;

    let Some(device) = crate::metal::test_device() else {
        eprintln!("no Metal device, skipping");
        return;
    };
    let coherent = AtomicU64::new(0);
    let retained = AtomicU64::new(0);
    let context = EncoderContext {
        // SAFETY: `device` stays retained for the whole test; the encoder takes a retain of its own.
        device_handle: unsafe { MetalHandle::new(Retained::as_ptr(&device) as u64) },
        record_handle: DeviceRecordHandle::NULL,
        coherent_seq_ptr: core::ptr::from_ref(&coherent) as u64,
        upload_coherent_seq_ptr: 0,
        failed_submit_seq_ptr: 0,
        retained_bytes_ptr: core::ptr::from_ref(&retained) as u64,
        paced_present_seq_ptr: 0,
        largest_free_word_ptr: 0,
        guest_page_bytes_ptr: 0,
        guest_pool_bytes_ptr: 0,
        vertex_float_rows: crate::encoder_service::hardware_vertex_float_rows(),
    };
    let mut enc = crate::encoder::FrameEncoder::new(
        GpuCaps::apple_silicon_default(),
        Arc::new(Mtld3dConfig::default()),
        None,
        Arc::new(ClockCalibration::new()),
        &context,
        crate::encoder::NativeSubmitSpawner,
    )
    .expect("an encoder on the default device");
    enc.pass_state.reset_frame(&FrameReset {
        backbuffer: back_buffer(),
        backbuffer_srgb: MetalHandle::NULL,
        backbuffer_msaa: MetalHandle::NULL,
        backbuffer_msaa_srgb: MetalHandle::NULL,
        backbuffer_sample_count: 1,
        backbuffer_size: (640, 480),
        backbuffer_format: PixelFormat::Bgra8Unorm,
        backbuffer_contents: contents,
        depth_texture: depth(),
        depth_size: (640, 480),
        depth_has_stencil: true,
        render_scale: RenderScale::IDENTITY,
        continues_frame: false,
        discard_depth_stencil: false,
    });
    body(&mut enc);
    enc.shutdown_cleanup();
}

/// A draw through a `NULL` render target 0 is judged by its depth and stencil planes alone.
///
/// Its pass attaches no colour target, so the skip test answers yes once the
/// depth and stencil planes it draws into were cleared whole in this frame
/// and the one before, and no while either plane was cleared in one frame
/// only. A real render target 0 that no clear reached keeps every draw, its
/// depth planes rebuilt or not.
#[test]
fn a_null_render_target_0_is_judged_by_its_depth_and_stencil_planes() {
    with_encoder(BackbufferContents::Preserved, |enc| {
        let planes = ClearPlanes::DEPTH | ClearPlanes::STENCIL;
        enc.pass_state.set_color_render_target(
            MetalHandle::NULL,
            640,
            480,
            mtld3d_shared::mtl::PixelFormat::R8Unorm,
            mtld3d_core::render_scale::RenderScale::IDENTITY,
        );

        enc.cleared_targets.begin_frame(back_buffer());
        enc.cleared_targets.record(depth(), 0, planes);
        assert!(!enc.targets_rebuilt(planes), "both planes cleared once");
        enc.cleared_targets.begin_frame(back_buffer());
        enc.cleared_targets.record(depth(), 0, ClearPlanes::DEPTH);
        assert!(
            !enc.targets_rebuilt(planes),
            "the stencil plane cleared in one frame only"
        );
        assert!(
            enc.targets_rebuilt(ClearPlanes::DEPTH),
            "the depth plane cleared in both frames"
        );
        enc.cleared_targets.record(depth(), 0, ClearPlanes::STENCIL);
        assert!(
            enc.targets_rebuilt(planes),
            "both planes cleared in both frames"
        );

        bind_color(enc, target(0x3000));
        assert!(
            !enc.targets_rebuilt(planes),
            "a colour target no clear reached keeps the draw"
        );
    });
}

/// A draw into the back buffer is judged by the back buffer's clears under every swap effect.
#[test]
fn a_back_buffer_draw_is_judged_by_its_clears() {
    for contents in [BackbufferContents::Undefined, BackbufferContents::Preserved] {
        with_encoder(contents, |enc| {
            bind_color(enc, back_buffer());
            enc.cleared_targets.begin_frame(back_buffer());
            assert!(
                !enc.targets_rebuilt(ClearPlanes::empty()),
                "a back buffer no clear reached shows an earlier frame, so it keeps the draw"
            );
            enc.note_color_targets_cleared();
            assert!(
                !enc.targets_rebuilt(ClearPlanes::empty()),
                "cleared in one frame only"
            );
            enc.cleared_targets.begin_frame(back_buffer());
            enc.note_color_targets_cleared();
            assert!(
                enc.targets_rebuilt(ClearPlanes::empty()),
                "cleared in both frames"
            );
        });
    }
}

/// A target copied onto part of an uncleared back buffer is kept only where that buffer is.
///
/// Under the discard swap effect the copy marks nothing, so draws into the
/// target may still be left out; under `FLIP` and `COPY` they wait.
#[test]
fn a_copy_onto_an_uncleared_back_buffer_marks_its_source_unless_discarded() {
    let scratch = target(0x3000);
    for (contents, marked) in [
        (BackbufferContents::Undefined, false),
        (BackbufferContents::Preserved, true),
    ] {
        with_encoder(contents, |enc| {
            enc.cleared_targets.begin_frame(back_buffer());
            enc.note_stretch_copy(&StretchCopyTargets {
                src: scratch,
                dst: back_buffer(),
                dst_subresource: 0,
                whole_color_dst: false,
            });
            assert_eq!(enc.cleared_targets.feeds_persistent(scratch), marked);
        });
    }
}

fn program(tokens: &[u32]) -> ShaderProgram {
    ShaderProgram {
        id: ProgramId::from_tokens(tokens),
        parsed: Arc::new(parse(tokens).expect("valid shader")),
    }
}

/// `ps_3_0` that returns `c0`.
fn color_ps() -> ShaderInput<ShaderProgram> {
    ShaderInput::Pixel {
        program: program(&[
            0xFFFF_0300,
            0x0200_0001,
            0x800F_0800,
            0xA0E4_0000,
            0x0000_FFFF,
        ]),
        variant: VariantKey::default(),
    }
}

/// `ps_3_0` that returns `c0` through `r40`, a register the AIR emitter refuses.
fn far_temporary_ps() -> ShaderInput<ShaderProgram> {
    ShaderInput::Pixel {
        program: program(&[
            0xFFFF_0300,
            0x0200_0001,
            0x800F_0028,
            0xA0E4_0000,
            0x0200_0001,
            0x800F_0800,
            0x80E4_0028,
            0x0000_FFFF,
        ]),
        variant: VariantKey::default(),
    }
}

/// `vs_2_0` that returns its position.
fn position_vs() -> ShaderInput<ShaderProgram> {
    ShaderInput::Vertex {
        program: program(&[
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
        sampler_kinds: mtld3d_core::dxso::VsSamplerKinds::default(),
    }
}

/// The record `input` is stored as.
fn stored_reference(input: &ShaderInput<ShaderProgram>) -> ShaderRecordRef {
    let entry = CacheEntry::new(input.stored());
    entry.expect("a program of its stage").reference()
}

/// Build `input` as a worker does and install it; returns its function.
///
/// Its record goes to the cache file of `enc`, if that has one.
fn install(
    enc: &mut FrameEncoder,
    emitter: &mut ShaderEmitter,
    input: ShaderInput<ShaderProgram>,
    key: u64,
) -> MetalHandle<MTLFunctionKind> {
    let outcome = build(enc, emitter, input, key);
    let reference = outcome.reference;
    enc.install_library(outcome);
    enc.lib_cache[&reference].func
}

/// As [`install`], with AIR for `input` that Metal refuses in every pipeline.
fn install_unbuildable(
    enc: &mut FrameEncoder,
    emitter: &mut ShaderEmitter,
    input: ShaderInput<ShaderProgram>,
    key: u64,
) -> MetalHandle<MTLFunctionKind> {
    let air = unbuildable(emitter.emit(&input).expect("AIR"));
    let mut outcome = build(enc, emitter, input, key);
    let reference = outcome.reference;
    let request = LibraryRequest {
        device: enc.device_handle,
        reference,
        bodies: &enc.bodies,
    };
    let no_msl = || Err("the library is AIR".to_owned());
    let built = shader_build::stage_library(&request, &air, no_msl, &mut ShaderTimings::new());
    assert!(built.handles.is_some(), "{:?}", built.refusal);
    outcome.handles = built.handles;
    enc.install_library(outcome);
    enc.lib_cache[&reference].func
}

fn build(
    enc: &FrameEncoder,
    emitter: &mut ShaderEmitter,
    input: ShaderInput<ShaderProgram>,
    key: u64,
) -> LibraryOutcome {
    let job = LibraryJob {
        reference: ShaderRecordRef::new(input.kind().expect("a shader model"), key),
        input,
        device: enc.device_handle,
        persist: enc.cache_path.is_some(),
        cache_path: enc.cache_path.clone(),
    };
    build_library(job, &enc.bodies, emitter)
}

/// A pipeline built from MSL answers for the functions the draw names, and no key learns of MSL.
///
/// The first library is of a shader the AIR emitter refuses. The pipeline is
/// refused for its pixel function, of which Metal has a library but no code.
/// The cache file gets the three shaders and the recipe of the pipeline, and
/// the summary line the time of its build.
#[test]
fn a_fallback_pipeline_is_cached_under_its_air_functions_counted_and_stored() {
    with_encoder(BackbufferContents::Preserved, |enc| {
        let dir = std::env::temp_dir().join(format!("mtld3d-live-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a directory");
        let path = dir.join("mtld3d_shaders.bin");
        enc.cache_path = Some(path.clone());
        let mut emitter = ShaderEmitter::new(ShaderLanguage::Air);
        install(enc, &mut emitter, far_temporary_ps(), 1);
        let vs_fn = install(enc, &mut emitter, position_vs(), 2);
        let ps_fn = install_unbuildable(enc, &mut emitter, color_ps(), 3);

        let QueuedJob {
            job: CompileJob::Pipeline(mut job),
            ..
        } = pipeline_job(None)
        else {
            panic!("a pipeline job");
        };
        let stored = [far_temporary_ps(), position_vs(), color_ps()];
        let stored = stored.each_ref().map(stored_reference);
        job.device = enc.device_handle;
        job.persist = true;
        job.cache_path.clone_from(&enc.cache_path);
        job.identity.shader_refs = Some((stored[1], stored[2]));
        job.snapshot.vs_fn = vs_fn;
        job.snapshot.ps_fn = ps_fn;
        job.snapshot.attach = mtld3d_core::pipeline_state::PipelineAttachFlags::HAS_COLOR_OUTPUT;
        job.snapshot.rs.color_write_mask = 0xF;
        job.snapshot.stream_layouts[0] = mtld3d_core::pipeline_state::StreamLayout {
            stride: 16,
            step: mtld3d_shared::mtl::VertexStepFunction::PerVertex,
            step_rate: 1,
        };
        job.vertex_attrs = vec![VertexAttrDesc {
            attr_index: 0,
            buffer_index: 0,
            offset: 0,
            format: mtld3d_shared::mtl::VertexFormat::Float4,
        }];
        job.identity.inputs = Some(Arc::new(StageInputs {
            vs: position_vs(),
            ps: color_ps(),
        }));
        let key = pipeline_state::key_from_snapshot(&job.snapshot, &job.vertex_attrs);
        let libraries = enc.lib_cache.len();
        let mut outcome = build_pipeline(*job, &enc.bodies);
        assert!(outcome.is_fallback);
        assert!(!outcome.elapsed.is_zero(), "timed in every build");
        outcome.elapsed = Duration::from_millis(7);
        enc.install_pipeline(outcome);

        let loaded = mtld3d_core::shader_cache::load(&path);
        std::fs::remove_dir_all(&dir).expect("the directory goes");
        let Ok(CacheLoad::Current(records)) = loaded else {
            panic!("a cache file of this version");
        };
        let shaders: Vec<_> = records.shaders.iter().map(CacheEntry::reference).collect();
        assert!(shaders == stored, "{} shaders", shaders.len());
        let recipes = records.pipelines.iter();
        let recipes: Vec<_> = recipes.map(|recipe| (recipe.vs(), recipe.ps())).collect();
        assert!(
            recipes == [(stored[1], stored[2])],
            "{} recipes",
            recipes.len()
        );

        assert!(matches!(
            enc.pipeline_cache.lookup(&key),
            BuildLookup::Ready(_)
        ));
        assert_eq!(enc.lib_cache.len(), libraries, "no key for the MSL library");
        assert_eq!(
            enc.shader_cache_totals(),
            (3, 3),
            "the MSL library of the pipeline is no shader's"
        );
        let ps_key = ShaderRecordRef::new(CachedKind::Sm3Ps, 3);
        assert_eq!(enc.lib_cache[&ps_key].func, ps_fn, "still the AIR function");
        let polls = [1, u64::MAX].map(|now| enc.compile_stats.poll_drain(now, 0));
        let counted = polls.into_iter().flatten().next().expect("a quiet burst");
        let line = mtld3d_core::shader_compile_stats::format_summary(&counted, "built", 0, 0);
        assert!(
            line.contains("1 shaders and 1 pipelines from MSL after a refusal of AIR"),
            "{line}"
        );
        assert!(line.contains("   1 pipelines in    7ms, "), "{line}");
    });
}

/// A pipeline job carries both shaders under AIR alone, each under the record it is stored as.
#[test]
fn a_pipeline_job_has_the_inputs_its_fallback_needs_only_under_air() {
    use mtld3d_core::draw_data::{ProgrammablePsSource, ProgrammableVsSource, ShaderSourceFlags};

    let vertex = program(&[0xFFFE_0200, 0x0000_FFFF]);
    let pixel = program(&[0xFFFF_0300, 0x0000_FFFF]);
    let vs = ProgrammableVsSource {
        vs_id: vertex.id,
        max_const_used: 0,
        provided_input_mask: 5,
        flags: ShaderSourceFlags::empty(),
        clip_plane_count: 2,
        sampler_kinds: mtld3d_core::dxso::VsSamplerKinds::default(),
        reserved: [0; 7],
    };
    let ps = ProgrammablePsSource {
        ps_id: pixel.id,
        max_const_used: 0,
        flags: ShaderSourceFlags::empty(),
        color_out_mask: 1,
        reserved: [0; 4],
    };
    let shaders = ShaderRef {
        vs: VsSourceView::Programmable(&vs),
        ps: PsSourceView::Programmable(&ps),
        variant: VariantKey {
            alpha_func: 5,
            ..VariantKey::default()
        },
    };
    let mut programs = FxHashMap::default();
    programs.insert(vertex.id, vertex.parsed);
    let half = pipeline_identity(&programs, ShaderLanguage::Air, &shaders);
    assert!(half.inputs.is_none() && half.shader_refs.is_none());
    programs.insert(pixel.id, pixel.parsed);

    let msl = pipeline_identity(&programs, ShaderLanguage::Msl, &shaders);
    assert!(msl.inputs.is_none(), "MSL has no other form");
    let air = pipeline_identity(&programs, ShaderLanguage::Air, &shaders);
    let inputs = air.inputs.as_deref().expect("both programs are known");
    let record = |input: &ShaderInput<ShaderProgram>| {
        let kind = input.kind().expect("a shader model");
        let key = input.with_program(|program| program.id).disk_key();
        ShaderRecordRef::new(kind, key)
    };
    let expected = (record(&inputs.vs), record(&inputs.ps));
    assert_eq!(expected.0.kind(), CachedKind::Sm2Vs);
    assert_eq!(expected.1.kind(), CachedKind::Sm3Ps);
    for identity in [&msl, &air] {
        assert!(identity.shader_refs == Some(expected));
        let keys = (expected.0.key(), expected.1.key());
        assert_eq!((identity.vs.hash, identity.ps.hash), keys);
    }
}
