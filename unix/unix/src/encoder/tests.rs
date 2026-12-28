use std::sync::mpsc;

use mtld3d_core::{
    ids::BodyId,
    pipeline_state::{
        ExtraColorAttachments, PipelineAttachFlags, PipelineRsBits, PipelineSnapshot, StreamLayout,
    },
    shader_cache::ShaderRecordRef,
    shader_key::CachedKind,
};
use mtld3d_shared::{MetalHandle, mtl::PixelFormat};
use mtld3d_types::MAX_STREAMS;
use objc2::{
    rc::Retained,
    runtime::{NSObjectProtocol, ProtocolObject},
};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCreateSystemDefaultDevice, MTLDevice, MTLFunction, MTLLibrary, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState,
};

use super::{
    BufferGpuState, DepthSnapshot, DestroyKind, MipStagingBuffer, StageLibHandles, StretchScratch,
    TextureGpuState, WarmBody, WarmCache, cached_buffer_handles, destroy_resources_bulk,
    drain_source_scratch, staging_wrapped_bytes, take_released_buffer, take_source_scratch,
    take_staging_wrapper, take_uploaded_staging_wrapper,
};

struct NativeObjects {
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    function: Retained<ProtocolObject<dyn MTLFunction>>,
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
}

impl NativeObjects {
    /// Compiles a vertex function named `entry` and a pipeline that uses it.
    ///
    /// Each test passes its own `entry`. Metal returns the same `MTLFunction`
    /// object for two libraries compiled from identical source, so tests that
    /// shared one source would change each other's retain counts when they run
    /// in parallel.
    fn new(entry: &str) -> Self {
        let device = MTLCreateSystemDefaultDevice().expect("Metal device for ownership test");
        let source = NSString::from_str(&format!(
            "#include <metal_stdlib>\nusing namespace metal;\nvertex void {entry}(uint id [[vertex_id]]) {{}}",
        ));
        let library = device
            .newLibraryWithSource_options_error(&source, None)
            .expect("library");
        let function = library
            .newFunctionWithName(&NSString::from_str(entry))
            .expect("function");
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&function));
        descriptor.setRasterizationEnabled(false);
        let pipeline = device
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .expect("pipeline");
        Self {
            library,
            function,
            pipeline,
        }
    }

    fn counts(&self) -> [usize; 3] {
        [
            self.pipeline.retainCount(),
            self.function.retainCount(),
            self.library.retainCount(),
        ]
    }

    /// A payload whose two shader records route to one body, which alone owns the library.
    fn warm(&self) -> WarmCache {
        // SAFETY: each handle owns the real object's extra retain transferred by into_raw.
        let library = unsafe { MetalHandle::new(Retained::into_raw(self.library.clone()) as u64) };
        // SAFETY: this handle owns the real function's transferred extra retain.
        let func = unsafe { MetalHandle::new(Retained::into_raw(self.function.clone()) as u64) };
        // SAFETY: this handle owns the real pipeline's transferred extra retain.
        let pipeline =
            unsafe { MetalHandle::new(Retained::into_raw(self.pipeline.clone()) as u64) };
        let snapshot = PipelineSnapshot {
            vdecl_hash: 0,
            vs_fn: func,
            ps_fn: MetalHandle::NULL,
            stream_layouts: [StreamLayout::UNUSED; MAX_STREAMS as usize],
            color_format: PixelFormat::Bgra8Unorm,
            attach: PipelineAttachFlags::empty(),
            rs: PipelineRsBits::default(),
            extra: ExtraColorAttachments::NONE,
            ps_color_out_mask: 0,
            sample_count: 1,
        };
        let handles = StageLibHandles { library, func };
        WarmCache {
            libraries: vec![
                (ShaderRecordRef::new(CachedKind::Sm2Vs, 1), handles),
                (ShaderRecordRef::new(CachedKind::Sm2Vs, 2), handles),
            ],
            bodies: vec![WarmBody {
                id: BodyId::of_msl("one body"),
                len: 8,
                handles,
            }],
            pipelines: vec![(
                mtld3d_core::pipeline_state::key_from_snapshot(&snapshot, &[]),
                pipeline,
            )],
            no_color_siblings: vec![(pipeline.raw(), pipeline)],
        }
    }
}

#[test]
fn failed_prewarm_send_releases_native_payload() {
    objc2::rc::autoreleasepool(|_| {
        let objects = NativeObjects::new("failed_send_probe");
        let baseline = objects.counts();
        let (sender, receiver) = mpsc::sync_channel(1);
        drop(receiver);
        let result = sender.send(objects.warm());
        assert!(result.is_err());
        drop(result);
        assert_eq!(
            objects.counts(),
            baseline,
            "failed delivery releases all three retains"
        );
    });
}

#[test]
fn unread_prewarm_payload_releases_native_objects() {
    objc2::rc::autoreleasepool(|_| {
        let objects = NativeObjects::new("unread_payload_probe");
        let baseline = objects.counts();
        let (sender, receiver) = mpsc::sync_channel(1);
        assert!(sender.send(objects.warm()).is_ok());
        drop(receiver);
        assert_eq!(
            objects.counts(),
            baseline,
            "queued payload is still an owner"
        );
    });
}

#[test]
fn adopted_prewarm_retains_transfer_once_and_release_in_dependency_order() {
    objc2::rc::autoreleasepool(|_| {
        let objects = NativeObjects::new("adopted_prewarm_probe");
        let baseline = objects.counts();
        let mut source = objects.warm();
        let retained = objects.counts();
        let mut destination = WarmCache {
            libraries: std::mem::take(&mut source.libraries),
            bodies: std::mem::take(&mut source.bodies),
            pipelines: std::mem::take(&mut source.pipelines),
            no_color_siblings: std::mem::take(&mut source.no_color_siblings),
        };
        drop(source);
        assert_eq!(
            objects.counts(),
            retained,
            "adoption leaves the old owner empty"
        );
        assert_eq!(destination.libraries.len(), 2, "two routes over one body");
        let mut releases = Vec::new();
        destination.release_with(|kind, handles| {
            releases.push((kind, handles.to_vec()));
            destroy_resources_bulk(kind, handles);
        });
        assert_eq!(
            releases
                .iter()
                .map(|(kind, handles)| (*kind, handles.len()))
                .collect::<Vec<_>>(),
            vec![
                (DestroyKind::RenderPipeline, 1),
                (DestroyKind::ShaderFunction, 1),
                (DestroyKind::ShaderLibrary, 1),
            ]
        );
        drop(destination);
        assert_eq!(
            objects.counts(),
            baseline,
            "aliases and empty owners release nothing extra"
        );
    });
}

#[test]
fn native_shader_build_resets_empty_inputs_and_retains_outputs_after_pool_drain() {
    use mtld3d_shared::perf::ShaderTimings;

    use crate::metal::handle::IntoRetained;

    objc2::rc::autoreleasepool(|_| {
        for (source, entry) in [("", "probe"), ("invalid MSL", "")] {
            let mut timings = ShaderTimings {
                preparation_ns: u64::MAX,
                library_ns: u64::MAX,
                function_ns: u64::MAX,
            };
            assert!(
                super::compile_stage_library(
                    MetalHandle::NULL,
                    source,
                    entry,
                    "mtld3d-vs-probe",
                    &mut timings
                )
                .is_none()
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

        let device = MTLCreateSystemDefaultDevice().expect("Metal device for shader lifetime test");
        // SAFETY: device owns this live Metal device until the build completes.
        let device_handle = unsafe { MetalHandle::new(Retained::as_ptr(&device) as u64) };
        let source = "#include <metal_stdlib>\nusing namespace metal;\nvertex float4 probe(uint id [[vertex_id]]) { return float4(float(id), 0, 0, 1); }";
        let handles = super::compile_stage_library(
            device_handle,
            source,
            "probe",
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
            "probe",
            "the entry point keeps its name"
        );
        drop(function);
        drop(library);
        destroy_resources_bulk(DestroyKind::ShaderFunction, &[handles.func.raw()]);
        destroy_resources_bulk(DestroyKind::ShaderLibrary, &[handles.library.raw()]);
    });
}

#[test]
fn payload_rotation_reuses_warm_scratch_chunks_across_the_submit_thread() {
    use std::collections::BTreeSet;

    use mtld3d_core::{passes::PassState, scratch::ScratchArena};

    use super::{FramePayload, SUBMIT_PAYLOAD_CAP};

    const FRAMES: usize = 48;
    // Each frame up to the one after the last payload's creation records into a fresh
    // arena: the encoder's own, then one per payload.
    const WARM_FRAMES: usize = SUBMIT_PAYLOAD_CAP as usize + 1;
    let (work_tx, work_rx) = mpsc::sync_channel::<FramePayload>(1);
    let (return_tx, return_rx) = mpsc::channel::<FramePayload>();
    // The encoder creates a payload only when none has come back, so a later one
    // would otherwise appear whenever the submit thread first lags, and bring a cold
    // arena into a late frame. Holding the first payload until the last one exists
    // makes them all enter in the first frames. That works up to a cap of 3: the held
    // payload and the one in the channel's slot leave room for one more creation
    // before a send blocks.
    const {
        assert!(
            SUBMIT_PAYLOAD_CAP <= 3,
            "above 3, the third payload's send blocks before the held first one is released"
        );
    }
    let (release_tx, release_rx) = mpsc::channel::<()>();
    // Stands in for the submit thread: it reads a payload and hands the whole of it back.
    let submit = std::thread::spawn(move || {
        let mut hold = Some(release_rx);
        while let Ok(payload) = work_rx.recv() {
            assert!(
                payload.scratch.bytes_used() > 0,
                "the frame's snapshots rode along"
            );
            if let Some(release) = hold.take() {
                release.recv().unwrap();
            }
            if return_tx.send(payload).is_err() {
                break;
            }
        }
    });
    let mut live = ScratchArena::new();
    let mut blits = Vec::new();
    let mut pass_state = PassState::new();
    let mut pool: Vec<FramePayload> = Vec::new();
    let mut created = 0_u32;
    let mut release = Some(release_tx);
    let mut seen = BTreeSet::new();
    let snapshot = vec![0x5a_u8; 30 * 1024];
    for frame in 0..FRAMES {
        // `begin_frame`, then two snapshot decodes' worth of storage and a constant block,
        // which together need two chunks.
        live.clear();
        for _ in 0..3 {
            live.alloc(&snapshot);
        }
        let chunks = live
            .allocation_ranges()
            .map(|(address, _)| address)
            .collect::<Vec<_>>();
        assert_eq!(chunks.len(), 2);
        if frame >= WARM_FRAMES {
            assert!(
                chunks.iter().all(|address| seen.contains(address)),
                "frame {frame} recorded into a chunk no earlier frame had"
            );
        }
        seen.extend(chunks);
        // `acquire_clean_payload`: reclaim what came back, reuse, create up to the cap, wait.
        while let Ok(mut returned) = return_rx.try_recv() {
            returned.clear(&mut pass_state);
            pool.push(returned);
        }
        let mut payload = pool.pop().unwrap_or_else(|| {
            if created < SUBMIT_PAYLOAD_CAP {
                created += 1;
                FramePayload::default()
            } else {
                let mut returned = return_rx.recv().unwrap();
                returned.clear(&mut pass_state);
                returned
            }
        });
        // Released before the send: with the first payload held and another in the
        // channel's one slot, the send would wait on the submit thread.
        if created == SUBMIT_PAYLOAD_CAP
            && let Some(release) = release.take()
        {
            release.send(()).unwrap();
        }
        payload.adopt_frame_buffers(&mut live, &mut blits);
        work_tx.send(payload).unwrap();
    }
    drop(work_tx);
    submit.join().unwrap();
    while let Ok(mut returned) = return_rx.try_recv() {
        returned.clear(&mut pass_state);
        pool.push(returned);
    }
    // The encoder's arena and every payload's arena exist, each warmed to two chunks.
    let arenas = pool.iter().map(|payload| &payload.scratch).chain([&live]);
    let chunk_total = arenas.map(ScratchArena::chunk_count).sum::<u32>();
    assert_eq!(created, SUBMIT_PAYLOAD_CAP);
    assert_eq!(pool.len(), usize::try_from(created).unwrap());
    assert_eq!(chunk_total, 2 * (created + 1));
    assert_eq!(seen.len(), usize::try_from(chunk_total).unwrap());
}

/// An opaque texture handle, never dereferenced.
fn texture(raw: u64) -> MetalHandle<mtld3d_shared::mtl_handle::MTLTextureKind> {
    // SAFETY: tests; opaque values never dereferenced.
    unsafe { MetalHandle::new(raw) }
}

/// A destroyed source takes its depth snapshot and `StretchRect` scratch with it.
///
/// Both caches are keyed by the source texture's handle. A source destroyed
/// without its entries leaked a full-size Private copy per recreated depth
/// target or back buffer, and a texture Metal later created at the same
/// address was handed the old copy. Shutdown takes whatever is left.
#[test]
fn a_destroyed_source_takes_its_scratch_copies_and_leaves_the_others() {
    let mut snapshots = rustc_hash::FxHashMap::default();
    let mut scratch = rustc_hash::FxHashMap::default();
    for (source, copy) in [(0x100, 0x1100), (0x200, 0x1200)] {
        snapshots.insert(
            source,
            DepthSnapshot {
                handle: texture(copy),
                width: 64,
                height: 64,
                format: PixelFormat::Depth32Float,
                epoch: 0,
            },
        );
    }
    for (source, copy) in [(0x100, 0x2100), (0x300, 0x2300)] {
        scratch.insert(
            source,
            StretchScratch {
                handle: texture(copy),
                width: 64,
                height: 64,
                format: PixelFormat::Bgra8Unorm,
            },
        );
    }

    let taken = take_source_scratch(&mut snapshots, &mut scratch, 0x100);
    assert_eq!(
        taken.map(|copy| copy.map(MetalHandle::raw)),
        [Some(0x1100), Some(0x2100)],
        "both copies of the destroyed source are handed back for retirement"
    );
    assert_eq!(
        take_source_scratch(&mut snapshots, &mut scratch, 0x100).map(|copy| copy.is_some()),
        [false, false],
        "a texture created later at the same address finds no copy of the old one"
    );
    assert!(
        snapshots.contains_key(&0x200),
        "another source keeps its snapshot"
    );
    assert!(
        scratch.contains_key(&0x300),
        "another source keeps its scratch"
    );

    let mut rest: Vec<u64> = drain_source_scratch(&mut snapshots, &mut scratch)
        .into_iter()
        .map(MetalHandle::raw)
        .collect();
    rest.sort_unstable();
    assert_eq!(rest, [0x1200, 0x2300], "shutdown takes every copy left");
    assert!(snapshots.is_empty() && scratch.is_empty());
}

/// An opaque buffer handle, never dereferenced.
fn buffer(raw: u64) -> MetalHandle<mtld3d_shared::mtl_handle::MTLBufferKind> {
    // SAFETY: tests; opaque values never dereferenced.
    unsafe { MetalHandle::new(raw) }
}

/// A `Staged` entry whose CPU backing was released, the shape a `WRITEONLY` DEFAULT buffer reaches.
pub(super) fn staged(device_buffer: u64, last_submit_seq: u64) -> BufferGpuState {
    BufferGpuState {
        mtl_buffer: MetalHandle::NULL,
        device_buffer: buffer(device_buffer),
        is_staged: true,
        backing_ptr: 0,
        length: 4096,
        backing_generation: 0,
        last_submit_seq,
    }
}

/// A `Direct` entry wrapping a CPU backing.
fn direct(wrapper: u64) -> BufferGpuState {
    BufferGpuState {
        mtl_buffer: buffer(wrapper),
        device_buffer: MetalHandle::NULL,
        is_staged: false,
        backing_ptr: 0x10_0000,
        length: 4096,
        backing_generation: 1,
        last_submit_seq: 3,
    }
}

/// A released `Staged` buffer with no backing hands its device buffer to the retention queue.
///
/// A `D3DPOOL_DEFAULT` `D3DUSAGE_WRITEONLY` buffer drops its CPU copy after
/// its upload, so its release sends no backing through the retention intake,
/// the one path that took the entry out before; its Private device buffer
/// leaked on every release, and every DEFAULT buffer is recreated around a
/// `Reset`. The destroy waits for the later of the submission the release
/// names and the last one that used the buffer.
#[test]
fn a_released_staged_buffer_retires_its_device_buffer() {
    use mtld3d_core::ids::BufferId;

    let mut cache = rustc_hash::FxHashMap::default();
    let (released, kept, wrapped) = (
        BufferId::from_raw(1),
        BufferId::from_raw(2),
        BufferId::from_raw(3),
    );
    cache.insert(released, staged(0xD100, 7));
    cache.insert(kept, staged(0xD200, 7));
    cache.insert(wrapped, direct(0xC300));

    let entry = take_released_buffer(&mut cache, released, 5).expect("the device buffer retires");
    assert!(matches!(entry.kind, DestroyKind::Buffer));
    assert_eq!(entry.handle, 0xD100);
    assert_eq!(entry.seq, 7, "gated on the last frame that drew with it");
    assert!(entry.page_box.is_none(), "no CPU backing rides along");
    assert!(!cache.contains_key(&released));
    assert!(
        take_released_buffer(&mut cache, released, 9).is_none(),
        "a second destroy finds nothing"
    );
    assert_eq!(
        take_released_buffer(&mut cache, kept, 9).map(|entry| entry.seq),
        Some(9),
        "a release that names a later submission waits for it"
    );
    assert!(
        take_released_buffer(&mut cache, wrapped, 9).is_none(),
        "a Direct wrapper retires with its backing, not here"
    );
    assert!(cache.contains_key(&wrapped));
}

/// Shutdown collects the `Staged` device buffers as well as the `Direct` wrappers.
#[test]
fn shutdown_collects_staged_device_buffers_and_direct_wrappers() {
    use mtld3d_core::ids::BufferId;

    let mut cache = rustc_hash::FxHashMap::default();
    cache.insert(BufferId::from_raw(1), staged(0xD100, 1));
    cache.insert(BufferId::from_raw(2), direct(0xC200));
    // A staged entry whose warmup create failed holds no buffer yet.
    cache.insert(BufferId::from_raw(3), staged(0, 1));

    let mut handles = cached_buffer_handles(&cache);
    handles.sort_unstable();
    assert_eq!(handles, [0xC200, 0xD100]);
}

/// A cached level wrapper over `length` staging bytes, or an empty slot for a null `handle`.
fn wrapper(handle: u64, length: u64) -> MipStagingBuffer {
    MipStagingBuffer {
        handle: buffer(handle),
        backing_ptr: handle << 16,
        length,
        keepalive: None,
        kept_for_rewrites: false,
    }
}

/// A cached texture whose level slots are `levels`.
fn wrapped_texture(levels: Vec<MipStagingBuffer>) -> TextureGpuState {
    TextureGpuState {
        views: mtld3d_shared::texture_views::TextureViews::EMPTY,
        mip_staging_buffers: levels,
        subtexel: [0.0; 2],
    }
}

/// The wrapper gauge sums every populated level slot of every cached texture.
///
/// An empty slot (a level never uploaded, or one whose wrapper was parked)
/// adds nothing, whatever length it last recorded.
#[test]
fn the_wrapper_gauge_counts_populated_level_slots_only() {
    let mut cache = rustc_hash::FxHashMap::default();
    assert_eq!(staging_wrapped_bytes(&cache), 0);
    cache.insert(
        mtld3d_core::ids::TextureId::from_raw(1),
        wrapped_texture(vec![
            wrapper(0x10, 64 << 10),
            wrapper(0x11, 16 << 10),
            wrapper(0, 32 << 10),
        ]),
    );
    cache.insert(
        mtld3d_core::ids::TextureId::from_raw(2),
        wrapped_texture(vec![wrapper(0, 16 << 10), wrapper(0x20, 1 << 20)]),
    );
    assert_eq!(
        staging_wrapped_bytes(&cache),
        (64 << 10) + (16 << 10) + (1 << 20)
    );
}

/// Retiring a level's wrapper empties exactly that slot and hands back its keepalive.
///
/// The keepalive is the native owner of the guest pages, so it has to travel
/// with the wrapper into the retention queue rather than stay in the cache;
/// an empty slot, another level, an uncached texture and an index past the
/// texture's levels hand back nothing.
#[test]
fn taking_a_staging_wrapper_empties_its_slot_and_keeps_the_others() {
    let pages = std::sync::Arc::new(mtld3d_core::page_box::PageBox::new_zeroed(2));
    let id = mtld3d_core::ids::TextureId::from_raw(7);
    let mut cache = rustc_hash::FxHashMap::default();
    cache.insert(
        id,
        wrapped_texture(vec![
            MipStagingBuffer {
                keepalive: Some(std::sync::Arc::clone(&pages)),
                ..wrapper(0x70, 32 << 10)
            },
            wrapper(0x71, 16 << 10),
            wrapper(0, 16 << 10),
        ]),
    );

    let taken = take_staging_wrapper(&mut cache, id, 0).expect("level 0 is wrapped");
    assert_eq!(taken.handle.raw(), 0x70);
    assert!(
        taken
            .keepalive
            .as_ref()
            .is_some_and(|owner| std::sync::Arc::ptr_eq(owner, &pages)),
        "the pages' owner leaves the cache with the wrapper"
    );
    assert!(
        take_staging_wrapper(&mut cache, id, 0).is_none(),
        "the slot is empty afterwards, so a later upload creates a fresh wrapper"
    );
    assert!(
        take_staging_wrapper(&mut cache, id, 2).is_none(),
        "an empty slot"
    );
    assert!(
        take_staging_wrapper(&mut cache, id, 3).is_none(),
        "past the levels"
    );
    assert!(
        take_staging_wrapper(&mut cache, mtld3d_core::ids::TextureId::from_raw(8), 0).is_none(),
        "an uncached texture"
    );
    assert_eq!(
        staging_wrapped_bytes(&cache),
        16 << 10,
        "the other level keeps its wrapper"
    );
    drop(taken);
    assert_eq!(std::sync::Arc::strong_count(&pages), 1);
}

/// An upload retires a level's wrapper once per backing.
///
/// The first upload takes the wrapper and leaves the backing's address in
/// the slot. An upload that wraps the same backing again shows the level is
/// rewritten in place, so that wrapper stays cached through later uploads
/// instead of being created and destroyed every frame. A different backing
/// starts over, and a backing change still retires a kept wrapper.
#[test]
fn an_upload_retires_a_levels_wrapper_once_per_backing() {
    let id = mtld3d_core::ids::TextureId::from_raw(9);
    let pages = std::sync::Arc::new(mtld3d_core::page_box::PageBox::new_zeroed(2));
    let mut cache = rustc_hash::FxHashMap::default();
    cache.insert(id, wrapped_texture(vec![wrapper(0x90, 32 << 10)]));
    let slot = |cache: &rustc_hash::FxHashMap<_, TextureGpuState>| {
        let state: &TextureGpuState = &cache[&id];
        let slot = &state.mip_staging_buffers[0];
        (slot.handle.raw(), slot.backing_ptr, slot.kept_for_rewrites)
    };

    let first = take_uploaded_staging_wrapper(&mut cache, id, 0).expect("first upload");
    assert_eq!(first.handle.raw(), 0x90);
    assert_eq!(
        slot(&cache),
        (0, 0x90 << 16, false),
        "the emptied slot remembers the backing"
    );
    assert!(
        take_uploaded_staging_wrapper(&mut cache, id, 0).is_none(),
        "an empty slot has nothing to retire"
    );

    let state = cache.get_mut(&id).expect("cached");
    let prior = &state.mip_staging_buffers[0];
    let again = MipStagingBuffer::created(
        buffer(0x91),
        0x90 << 16,
        32 << 10,
        std::sync::Arc::clone(&pages),
        prior,
    );
    state.mip_staging_buffers[0] = again;
    assert_eq!(slot(&cache), (0x91, 0x90 << 16, true));
    assert!(
        take_uploaded_staging_wrapper(&mut cache, id, 0).is_none(),
        "the second wrapper over the same backing stays cached"
    );
    assert_eq!(staging_wrapped_bytes(&cache), 32 << 10);
    assert!(
        take_staging_wrapper(&mut cache, id, 0).is_some(),
        "a backing change still retires a kept wrapper"
    );

    for (prior, backing, length) in [
        (wrapper(0, 32 << 10), 0x90 << 16, 32 << 10),
        (wrapper(0x92, 32 << 10), 0x92 << 16, 32 << 10),
        (
            MipStagingBuffer {
                handle: buffer(0),
                backing_ptr: 0x90 << 16,
                length: 32 << 10,
                ..MipStagingBuffer::default()
            },
            0x90 << 16,
            16 << 10,
        ),
    ] {
        let fresh = MipStagingBuffer::created(
            buffer(0x93),
            backing,
            length,
            std::sync::Arc::clone(&pages),
            &prior,
        );
        assert!(
            !fresh.kept_for_rewrites,
            "a slot no upload emptied, a live wrapper and another length start over"
        );
    }
    drop(first);
}

/// A submission that fails on the CPU ends the frame-latency wait of a `Present` behind it.
///
/// The failed frame publishes its sequence as retired, but it was never noted
/// as submitted and never presents; the failure is what has to end the wait,
/// and it reaches the device's mailbox too.
#[test]
fn a_failed_submission_ends_the_frame_latency_wait() {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicU32, AtomicU64, Ordering},
        },
        time::Duration,
    };

    use mtld3d_shared::mtl::PresentDebugFlags;
    use objc2::{rc::Retained, runtime::ProtocolObject};
    use objc2_metal::{MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};

    use crate::metal::{
        DeviceRecord, FrameWait,
        submission::{RetirementCounter, SubmitDescription},
    };

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let queue: Retained<ProtocolObject<dyn MTLCommandQueue>> = device
        .newCommandQueue()
        .expect("a queue on the default device");
    // SAFETY: the raw address carries this retain, which the record adopts and
    // releases when it drops at the end of this test.
    let handle = unsafe { MetalHandle::new(Retained::into_raw(queue) as u64) };
    let record =
        DeviceRecord::new(handle, None, PresentDebugFlags::empty()).expect("a presenter kqueue");
    let failure = AtomicU32::new(0);
    let floor = AtomicU64::new(0);
    let draw = Arc::new(AtomicU64::new(0));
    // SAFETY: `floor` outlives every use of the signal in this test.
    let floor_counter =
        unsafe { RetirementCounter::from_address(core::ptr::from_ref(&floor) as u64) };
    record.present().frame_signal().attach(floor_counter);
    let (sender, receiver) = mpsc::channel();
    let waiter = {
        let signal = Arc::clone(record.present().frame_signal());
        let draw = Arc::clone(&draw);
        std::thread::spawn(move || {
            // SAFETY: the waiter owns a reference to the atomic it reads.
            let draw = unsafe { RetirementCounter::from_address(Arc::as_ptr(&draw) as u64) };
            let _ = sender.send(signal.wait(draw, 3, crate::metal::PACED_PRESENT_CAP));
        })
    };
    assert!(receiver.recv_timeout(Duration::from_millis(50)).is_err());
    // An upload prefix longer than the pass list fails the encode on the CPU.
    let description = SubmitDescription {
        upload_pass_count: 1,
        present_layer: MetalHandle::NULL,
        present_texture: MetalHandle::NULL,
        present_view: MetalHandle::NULL,
        submit_seq: 3,
        // SAFETY: the waiter's own reference keeps this atomic alive past the submission.
        draw_retirement: unsafe { RetirementCounter::from_address(Arc::as_ptr(&draw) as u64) },
        upload_retirement: RetirementCounter::NONE,
        failed_submission: RetirementCounter::NONE,
    };
    let (_payload, outcome) = super::execute_submit(
        Some(&record),
        &description,
        super::FramePayload::default(),
        core::ptr::from_ref(&failure) as u64,
    );
    assert_ne!(outcome.status, 0, "the submission failed");
    assert_eq!(
        receiver.recv_timeout(Duration::from_secs(5)),
        Ok(FrameWait::Ended)
    );
    waiter.join().unwrap();
    assert_eq!(
        failure.load(Ordering::Acquire),
        1,
        "the mailbox holds the failure"
    );
}

/// A grown-out fan index pattern counts in the retained bytes while it waits, and leaves them.
///
/// The retained-bytes counter is the API thread's retention-cap input and the
/// HUD's in-flight figure; a box the drain subtracts without having added it
/// wraps the counter to near `u64::MAX`. Shutdown, like a reset, drains the
/// queue without waiting for the gate, and has to subtract what it takes too.
#[test]
fn a_grown_fan_pattern_is_counted_in_the_retained_bytes_until_it_drains() {
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };

    use mtld3d_core::{
        config::Mtld3dConfig, convert::fan_pattern_bytes, gpu_caps::GpuCaps, page_box::PageBox,
    };
    use mtld3d_shared::{clock_calibration::ClockCalibration, record_handle::DeviceRecordHandle};

    use crate::encoder_service::EncoderContext;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    // Nothing is submitted, so every queued entry's sequence (0) has retired.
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
    let mut enc = super::FrameEncoder::new(
        GpuCaps::apple_silicon_default(),
        Arc::new(Mtld3dConfig::default()),
        None,
        Arc::new(ClockCalibration::new()),
        &context,
        super::NativeSubmitSpawner,
    )
    .expect("an encoder on the default device");

    assert_ne!(enc.fan_index_buffer(300), 0);
    assert_eq!(
        retained.load(Ordering::Relaxed),
        0,
        "the live pattern is not retention"
    );
    assert_ne!(enc.fan_index_buffer(1000), 0);
    assert_eq!(
        retained.load(Ordering::Relaxed),
        PageBox::padded_len(fan_pattern_bytes(300)) as u64,
        "the grown-out pattern waits in retention"
    );
    enc.drain_retired_resource_retention();
    assert_eq!(
        retained.load(Ordering::Relaxed),
        0,
        "the drain takes back exactly what was added"
    );

    assert_ne!(enc.fan_index_buffer(5000), 0);
    assert_ne!(retained.load(Ordering::Relaxed), 0);
    enc.shutdown_cleanup();
    assert_eq!(
        retained.load(Ordering::Relaxed),
        0,
        "shutdown's drain takes back what it empties"
    );
    drop(enc);
}

/// A draw whose arm fills the visibility buffer opens its pass in the next buffer, with the clear.
///
/// A query is open, a draw has counted, and the frame's buffer is full at
/// the device's size. A whole-target clear inside the open span ends the
/// counting pass and waits as pending. The next draw's arm reserves its slot
/// before its pass opens, so the full buffer ends nothing more and the pass
/// the draw opens carries the clear in the next buffer: no pass without a
/// draw sits between the two counting passes.
#[test]
fn a_draw_that_fills_the_visibility_buffer_leaves_no_pass_without_a_draw() {
    use std::sync::{Arc, atomic::AtomicU64};

    use mtld3d_core::{
        config::Mtld3dConfig,
        gpu_caps::GpuCaps,
        passes::{BackbufferContents, FrameReset},
        render_scale::RenderScale,
        visibility::{BufferNeed, VisibilityQueryCore},
    };
    use mtld3d_shared::{
        Command, clock_calibration::ClockCalibration, mtl::PrimitiveType,
        record_handle::DeviceRecordHandle,
    };

    use crate::encoder_service::EncoderContext;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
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
    let mut enc = super::FrameEncoder::new(
        GpuCaps::apple_silicon_default(),
        Arc::new(Mtld3dConfig::default()),
        None,
        Arc::new(ClockCalibration::new()),
        &context,
        super::NativeSubmitSpawner,
    )
    .expect("an encoder on the default device");
    // SAFETY: tests; an opaque attachment value, never dereferenced since nothing is submitted.
    let color = unsafe { MetalHandle::new(0x1000) };
    // SAFETY: as above.
    let depth = unsafe { MetalHandle::new(0x2000) };
    enc.pass_state.reset_frame(&FrameReset {
        backbuffer: color,
        backbuffer_srgb: MetalHandle::NULL,
        backbuffer_msaa: MetalHandle::NULL,
        backbuffer_msaa_srgb: MetalHandle::NULL,
        backbuffer_sample_count: 1,
        backbuffer_size: (640, 480),
        backbuffer_format: PixelFormat::Bgra8Unorm,
        backbuffer_contents: BackbufferContents::Undefined,
        depth_texture: depth,
        depth_size: (640, 480),
        depth_has_stencil: false,
        render_scale: RenderScale::IDENTITY,
        continues_frame: false,
        discard_depth_stencil: false,
    });
    let draw = || Command::draw_primitives(PrimitiveType::Triangle, 0, 3);

    let query = VisibilityQueryCore::new();
    let generation = query.mark_armed();
    enc.begin_visibility_query(&query, generation);
    enc.begin_render_pass_if_needed();
    enc.pass_state.emit_command(draw());
    let full = BufferNeed::Spill(enc.visibility.buffer_slots());
    while enc.visibility.buffer_need() != full {
        enc.allocate_visibility_slot()
            .expect("a slot of the frame's buffer");
    }
    let _ = enc.pass_state.clear_color(1, 2, 3, 4);
    assert!(
        enc.pass_state.pending_color_clear().is_some(),
        "the clear waits"
    );

    enc.begin_render_pass_if_needed();
    enc.pass_state.emit_command(draw());
    enc.end_current_pass("test");

    let passes = enc.pass_state.passes();
    let draws: Vec<usize> = passes
        .iter()
        .map(|pass| pass.commands().iter().filter(|c| c.is_draw()).count())
        .collect();
    assert_eq!(draws, [1, 1], "no pass without a draw: {draws:?}");
    assert_eq!(passes[0].visibility_buffer(), 0);
    assert_eq!(
        passes[1].visibility_buffer(),
        1,
        "the draw's pass counts into the next buffer"
    );
    assert!(passes[1].has_counting_visibility());
    assert!(
        matches!(
            passes[1].color_load(),
            mtld3d_core::passes::ColorLoad::Clear { .. }
        ),
        "the draw's pass carries the clear"
    );
    drop(enc);
}

/// Visibility buffers the shutdown's own intake lets go of are destroyed by that shutdown.
///
/// Twenty frames retire a visibility buffer each and no intake has run yet,
/// so the intake that finalizes the queries at shutdown frees them all and
/// queues the four past the pool's cap of sixteen for retention. That
/// intake runs before the retention queue is drained, so nothing is left in
/// it and the retained-bytes gauge reads zero again.
#[test]
fn shutdown_destroys_the_visibility_buffers_its_intake_lets_go_of() {
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };

    use mtld3d_core::{config::Mtld3dConfig, gpu_caps::GpuCaps, visibility::MIN_BUFFER_SLOTS};
    use mtld3d_shared::{clock_calibration::ClockCalibration, record_handle::DeviceRecordHandle};

    use crate::encoder_service::EncoderContext;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    // Nothing is submitted, so every frame's sequence (0) has retired.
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
    let mut enc = super::FrameEncoder::new(
        GpuCaps::apple_silicon_default(),
        Arc::new(Mtld3dConfig::default()),
        None,
        Arc::new(ClockCalibration::new()),
        &context,
        super::NativeSubmitSpawner,
    )
    .expect("an encoder on the default device");

    for _ in 0..20 {
        let buf = enc
            .provide_visibility_buffer(MIN_BUFFER_SLOTS)
            .expect("a visibility buffer on the default device");
        enc.visibility.install_first_buffer(buf);
        enc.visibility.retire_frame_buffers(0);
        enc.visibility.reset_frame();
    }
    assert!(enc.pending_resource_retention.is_empty());

    enc.shutdown_cleanup();
    assert!(
        enc.pending_resource_retention.is_empty(),
        "the buffers the intake let go of were destroyed with the rest"
    );
    assert_eq!(
        retained.load(Ordering::Relaxed),
        0,
        "shutdown takes back the bytes of the buffers it queued"
    );
    drop(enc);
}

/// The width and height of the textures the shared-texture tests create.
const SIDE: u32 = 64;

/// An encoder on `device` bound to a device record of its own, and that record.
///
/// `counters` are the coherent sequence and the retained-bytes gauge the
/// encoder reads through their addresses; the caller declares them before the
/// encoder, so they outlive it. Nothing is submitted, so every queued sequence
/// (0) has retired.
pub(super) fn encoder_with_record(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    counters: &[std::sync::atomic::AtomicU64; 2],
) -> (
    super::FrameEncoder,
    std::sync::Arc<crate::metal::DeviceRecord>,
) {
    use std::sync::Arc;

    use mtld3d_core::{config::Mtld3dConfig, gpu_caps::GpuCaps};
    use mtld3d_shared::{clock_calibration::ClockCalibration, mtl::PresentDebugFlags};

    use crate::{encoder_service::EncoderContext, metal::DeviceRecord};

    let queue = device
        .newCommandQueue()
        .expect("a queue on the default device");
    // SAFETY: the raw address carries this retain, which the record adopts and
    // releases when it drops.
    let queue = unsafe { MetalHandle::new(Retained::into_raw(queue) as u64) };
    let record =
        DeviceRecord::new(queue, None, PresentDebugFlags::empty()).expect("a presenter kqueue");
    let handle = Arc::clone(&record).into_handle();
    let context = EncoderContext {
        // SAFETY: the caller keeps `device` retained past the encoder, which takes a retain of
        // its own.
        device_handle: unsafe { MetalHandle::new(Retained::as_ptr(device) as u64) },
        record_handle: handle,
        coherent_seq_ptr: core::ptr::from_ref(&counters[0]) as u64,
        upload_coherent_seq_ptr: 0,
        failed_submit_seq_ptr: 0,
        retained_bytes_ptr: core::ptr::from_ref(&counters[1]) as u64,
        paced_present_seq_ptr: 0,
        largest_free_word_ptr: 0,
        guest_page_bytes_ptr: 0,
        guest_pool_bytes_ptr: 0,
        vertex_float_rows: crate::encoder_service::hardware_vertex_float_rows(),
    };
    let enc = super::FrameEncoder::new(
        GpuCaps::apple_silicon_default(),
        Arc::new(Mtld3dConfig::default()),
        None,
        Arc::new(ClockCalibration::new()),
        &context,
        super::NativeSubmitSpawner,
    )
    .expect("an encoder on the default device");
    // SAFETY: `handle` came from `into_handle` above and no thunk names it; the
    // encoder holds a reference of its own.
    drop(unsafe { DeviceRecord::consume(handle) });
    (enc, record)
}

/// Storage as an open files it, of `SIDE` square.
fn shared_storage(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Retained<ProtocolObject<dyn objc2_metal::MTLTexture>> {
    shared_storage_of(device, SIDE, SIDE)
}

/// Storage as an open files it: a `Private` `BGRA8Unorm` texture that can be sampled and drawn to.
fn shared_storage_of(
    device: &ProtocolObject<dyn MTLDevice>,
    width: u32,
    height: u32,
) -> Retained<ProtocolObject<dyn objc2_metal::MTLTexture>> {
    use objc2_metal::{MTLPixelFormat, MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage};

    // SAFETY: objc2 typed binding; class-method constructor returning a fresh
    // autoreleased descriptor.
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::BGRA8Unorm,
            usize::try_from(width).expect("u32 fits usize"),
            usize::try_from(height).expect("u32 fits usize"),
            false,
        )
    };
    desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget);
    desc.setStorageMode(MTLStorageMode::Private);
    device
        .newTextureWithDescriptor(&desc)
        .expect("a private texture")
}

/// The handle the encoder's cache names `texture` by.
fn raw(texture: &Retained<ProtocolObject<dyn objc2_metal::MTLTexture>>) -> u64 {
    Retained::as_ptr(texture) as u64
}

/// The creation record of an `A8R8G8B8` texture of `SIDE` square with `flags` and `usage`.
fn texture_record(
    id: u64,
    flags: mtld3d_shared::mtl::TextureCreateFlags,
    usage: mtld3d_shared::mtl::TextureUsage,
) -> mtld3d_core::encoder_records::TextureRecord {
    use mtld3d_shared::mtl::Swizzle;

    mtld3d_core::encoder_records::TextureRecord {
        id,
        pixel_format: PixelFormat::Bgra8Unorm as u32,
        d3d_format: mtld3d_types::D3DFMT_A8R8G8B8,
        width: SIDE,
        height: SIDE,
        depth: 1,
        levels: 1,
        create_flags: flags.bits(),
        usage_flags: usage.bits(),
        swizzle: [
            Swizzle::Red as u32,
            Swizzle::Green as u32,
            Swizzle::Blue as u32,
            Swizzle::Alpha as u32,
        ],
    }
}

/// A whole-level upload into the texture `texture_record(id, flags, empty)` describes.
fn upload_job(
    id: u64,
    flags: mtld3d_shared::mtl::TextureCreateFlags,
    staging: &std::sync::Arc<mtld3d_core::page_box::PageBox>,
) -> mtld3d_core::encoder_data::TextureUploadJob {
    use std::sync::Arc;

    use mtld3d_core::{
        encoder_data::{TextureInfo, TextureUploadJob},
        ids::TextureId,
        page_box::PageBoxRead,
        upload_redirty::RedirtyQueue,
    };
    use mtld3d_shared::mtl::{Swizzle, TextureUsage};
    use mtld3d_types::D3DFMT_A8R8G8B8;

    TextureUploadJob {
        info: TextureInfo {
            texture_id: TextureId::from_raw(id),
            d3d_format: D3DFMT_A8R8G8B8,
            width: SIDE,
            height: SIDE,
            depth: 1,
            levels: 1,
            pixel_format: PixelFormat::Bgra8Unorm,
            create_flags: flags,
            swizzle: [Swizzle::Red, Swizzle::Green, Swizzle::Blue, Swizzle::Alpha],
            usage_flags: TextureUsage::empty(),
        },
        staging: PageBoxRead::new(Arc::clone(staging)),
        level: 0,
        destination_slice: 0,
        staging_index: 0,
        origin_x: 0,
        origin_y: 0,
        region_w: SIDE,
        region_h: SIDE,
        src_d3d_format: D3DFMT_A8R8G8B8,
        src_pitch: SIDE * 4,
        bytes_per_pixel: 4,
        depth: 1,
        slice_pitch: SIDE * 4 * SIDE,
        redirty: Arc::new(RedirtyQueue::new()),
        release_staging: false,
        upload_generation: 1,
        snapshot_offset: None,
    }
}

/// The first texel of `texture`, read on `queue` after the work committed to it before.
fn first_texel(
    device: &ProtocolObject<dyn MTLDevice>,
    queue: &ProtocolObject<dyn objc2_metal::MTLCommandQueue>,
    texture: &ProtocolObject<dyn objc2_metal::MTLTexture>,
) -> [u8; 4] {
    use objc2_metal::{
        MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
        MTLOrigin, MTLResourceOptions, MTLSize,
    };

    const ROW: usize = 256;
    let buffer = device
        .newBufferWithLength_options(ROW, MTLResourceOptions::StorageModeShared)
        .expect("a readback buffer");
    let cmd = queue.commandBuffer().expect("a command buffer");
    let blit = cmd.blitCommandEncoder().expect("a blit encoder");
    // SAFETY: the copy reads one texel of the texture's only level into the
    // first four bytes of a `ROW`-byte buffer.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            texture,
            0,
            0,
            MTLOrigin { x: 0, y: 0, z: 0 },
            MTLSize { width: 1, height: 1, depth: 1 },
            &buffer,
            0,
            ROW,
            ROW,
        );
    }
    blit.endEncoding();
    cmd.commit();
    cmd.waitUntilCompleted();
    let mut texel = [0u8; 4];
    // SAFETY: a shared-storage buffer of `ROW` bytes, read after the command
    // buffer that fills it completed.
    unsafe {
        core::ptr::copy_nonoverlapping(
            buffer.contents().as_ptr().cast::<u8>(),
            texel.as_mut_ptr(),
            4,
        );
    }
    texel
}

/// A shared texture takes its storage from its record at each create; its destroy gives it back.
///
/// The table keeps its retain across the adoption, so the storage is still
/// there for a create after a failed one; the cache's views take retains of
/// their own, and a second use finds them. The destroy releases the table's
/// retain at once and the cache's once its retirement drains, which leaves the
/// storage with the retains it had before it was filed.
#[test]
fn a_shared_texture_is_adopted_from_the_record_and_released_by_its_destroy() {
    use std::sync::atomic::AtomicU64;

    use mtld3d_core::ids::TextureId;
    use mtld3d_shared::mtl::{TextureCreateFlags, TextureUsage};
    use objc2::rc::autoreleasepool;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, record) = encoder_with_record(&device, &counters);
    let storage = shared_storage(&device);
    let unfiled = storage.retainCount();
    record
        .shared_textures()
        .insert(0x8101, Retained::clone(&storage));
    let filed = storage.retainCount();
    assert_eq!(filed, unfiled + 1);

    let shared = texture_record(
        0x8101,
        TextureCreateFlags::SHARED,
        TextureUsage::RENDER_TARGET,
    );
    let first =
        autoreleasepool(|_| enc.get_or_create_texture_record(&shared)).expect("a valid record");
    assert_eq!(first, raw(&storage), "the texture is the filed storage");
    assert!(
        autoreleasepool(|_| record.shared_textures().storage(0x8101)).is_some(),
        "the table keeps the storage after the adoption"
    );
    let adopted = storage.retainCount();
    assert!(
        adopted > filed,
        "the cache's views hold retains of their own"
    );
    let second =
        autoreleasepool(|_| enc.get_or_create_texture_record(&shared)).expect("a valid record");
    assert_eq!(second, first, "a second use resolves to the same storage");

    autoreleasepool(|_| enc.destroy_cached_texture(TextureId::from_raw(0x8101)));
    assert!(record.shared_textures().storage(0x8101).is_none());
    assert_eq!(
        storage.retainCount(),
        adopted - 1,
        "the destroy releases the table's retain, the retirement keeps the cache's"
    );
    autoreleasepool(|_| enc.drain_retired_resource_retention());
    assert_eq!(
        storage.retainCount(),
        unfiled,
        "the drained retirement releases the cache's retains"
    );
    enc.shutdown_cleanup();
}

/// A shared create whose record holds no storage fails uncached, and the next use adopts it.
#[test]
fn a_shared_create_with_no_storage_on_its_record_fails_and_retries() {
    use std::sync::atomic::AtomicU64;

    use mtld3d_core::ids::TextureId;
    use mtld3d_shared::mtl::{TextureCreateFlags, TextureUsage};
    use objc2::rc::autoreleasepool;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, record) = encoder_with_record(&device, &counters);
    let shared = texture_record(0x8201, TextureCreateFlags::SHARED, TextureUsage::empty());

    let missing =
        autoreleasepool(|_| enc.get_or_create_texture_record(&shared)).expect("a valid record");
    assert_eq!(missing, 0, "no storage, no texture");
    assert!(
        !enc.texture_cache.contains_key(&TextureId::from_raw(0x8201)),
        "a failed create is not cached"
    );

    let storage = shared_storage(&device);
    record
        .shared_textures()
        .insert(0x8201, Retained::clone(&storage));
    let adopted =
        autoreleasepool(|_| enc.get_or_create_texture_record(&shared)).expect("a valid record");
    assert_eq!(
        adopted,
        raw(&storage),
        "the next use adopts the storage filed since"
    );
    enc.shutdown_cleanup();
}

/// A shared render target keeps what was drawn into its storage before the adoption.
///
/// A render-target texture of storage of its own is cleared at creation; a
/// shared one is not, since the runtime that created it may have drawn
/// already. The clear batch committed after both creates holds only the
/// other texture's clear.
#[test]
fn a_shared_texture_is_not_cleared_at_creation() {
    use std::sync::atomic::AtomicU64;

    use mtld3d_shared::{
        mtl::{TextureCreateFlags, TextureUsage},
        mtl_handle::MTLTextureKind,
    };
    use objc2::rc::autoreleasepool;
    use objc2_metal::{MTLClearColor, MTLCommandBuffer};

    use crate::metal::{TRANSPARENT_BLACK, clear_new_color_textures, handle::IntoRetained};

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, record) = encoder_with_record(&device, &counters);
    let queue = record.queue().into_retained().expect("the record's queue");
    let storage = shared_storage(&device);
    let level = 64.0 / 255.0;
    let drawn = MTLClearColor {
        red: level,
        green: level,
        blue: level,
        alpha: level,
    };
    // SAFETY: tests; `storage` stays retained past the clear, whose command
    // buffer retains it too.
    let storage_handle = unsafe { MetalHandle::<MTLTextureKind>::new(raw(&storage)) };
    clear_new_color_textures(record.queue(), &[storage_handle], drawn);
    record
        .shared_textures()
        .insert(0x8301, Retained::clone(&storage));
    let shared = texture_record(
        0x8301,
        TextureCreateFlags::SHARED,
        TextureUsage::RENDER_TARGET,
    );
    let plain = texture_record(
        0x8302,
        TextureCreateFlags::empty(),
        TextureUsage::RENDER_TARGET,
    );

    let shared_desc = enc.texture_desc_from_view(&super::TextureView::Record(&shared));
    assert!(
        !shared_desc
            .flags
            .contains(TextureCreateFlags::CLEAR_ON_CREATE)
    );
    let plain_desc = enc.texture_desc_from_view(&super::TextureView::Record(&plain));
    assert!(
        plain_desc
            .flags
            .contains(TextureCreateFlags::CLEAR_ON_CREATE)
    );

    let adopted =
        autoreleasepool(|_| enc.get_or_create_texture_record(&shared)).expect("a valid record");
    assert_eq!(adopted, raw(&storage));
    let plain_handle =
        autoreleasepool(|_| enc.get_or_create_texture_record(&plain)).expect("a valid record");
    assert_ne!(plain_handle, 0);
    let committed =
        autoreleasepool(|_| enc.texture_clears.commit(record.queue(), TRANSPARENT_BLACK))
            .expect("the other render target's creation clear");
    committed.waitUntilCompleted();

    assert_eq!(
        first_texel(&device, &queue, &storage),
        [64; 4],
        "what was drawn before the adoption survives it"
    );
    // SAFETY: tests; the encoder's cache holds this handle's retain until shutdown.
    let plain_texture = unsafe { MetalHandle::<MTLTextureKind>::new(plain_handle) }
        .into_retained()
        .expect("the other texture");
    assert_eq!(
        first_texel(&device, &queue, &plain_texture),
        [0; 4],
        "the other render target is cleared"
    );
    enc.shutdown_cleanup();
}

/// A depth texture a shader can sample records a creation clear, in every format it maps to.
#[test]
fn a_sampleable_depth_texture_is_cleared_at_creation() {
    use std::sync::atomic::AtomicU64;

    use mtld3d_shared::mtl::{TextureCreateFlags, TextureUsage};
    use objc2::rc::autoreleasepool;

    use crate::metal::TRANSPARENT_BLACK;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, record) = encoder_with_record(&device, &counters);
    for (id, d3d_format, pixel_format) in [
        (
            0x8401,
            mtld3d_types::D3DFMT_INTZ,
            PixelFormat::Depth32FloatStencil8,
        ),
        (0x8402, mtld3d_types::D3DFMT_DF24, PixelFormat::Depth32Float),
        (0x8403, mtld3d_types::D3DFMT_DF16, PixelFormat::Depth32Float),
    ] {
        let mut depth = texture_record(
            id,
            TextureCreateFlags::empty(),
            TextureUsage::RENDER_TARGET | TextureUsage::DEPTH_STENCIL,
        );
        depth.d3d_format = d3d_format;
        depth.pixel_format = pixel_format as u32;
        let handle =
            autoreleasepool(|_| enc.get_or_create_texture_record(&depth)).expect("a valid record");
        assert_ne!(handle, 0, "{pixel_format:?} is created");
        assert!(
            autoreleasepool(|_| enc.texture_clears.commit(record.queue(), TRANSPARENT_BLACK))
                .is_some(),
            "{pixel_format:?} records a creation clear"
        );
        autoreleasepool(|_| enc.get_or_create_texture_record(&depth)).expect("a valid record");
        assert!(
            enc.texture_clears
                .commit(record.queue(), TRANSPARENT_BLACK)
                .is_none(),
            "{pixel_format:?} is cleared once, not at each use"
        );
    }
    enc.shutdown_cleanup();
}

/// Start a frame on a 640×480 back buffer whose attachments are opaque values nothing submits.
pub(super) fn reset_test_frame(enc: &mut super::FrameEncoder) {
    use mtld3d_core::{
        passes::{BackbufferContents, FrameReset},
        render_scale::RenderScale,
    };

    // SAFETY: tests; an opaque attachment value, never dereferenced since nothing is submitted.
    let color = unsafe { MetalHandle::new(0x1000) };
    // SAFETY: as above.
    let depth = unsafe { MetalHandle::new(0x2000) };
    enc.pass_state.reset_frame(&FrameReset {
        backbuffer: color,
        backbuffer_srgb: MetalHandle::NULL,
        backbuffer_msaa: MetalHandle::NULL,
        backbuffer_msaa_srgb: MetalHandle::NULL,
        backbuffer_sample_count: 1,
        backbuffer_size: (640, 480),
        backbuffer_format: PixelFormat::Bgra8Unorm,
        backbuffer_contents: BackbufferContents::Undefined,
        depth_texture: depth,
        depth_size: (640, 480),
        depth_has_stencil: false,
        render_scale: RenderScale::IDENTITY,
        continues_frame: false,
        discard_depth_stencil: false,
    });
}

/// An upload into a shared texture a draw of the frame sampled is ordered, never renamed.
///
/// The upload ends the pass of the draw that sampled the texture and leads
/// the next pass, into the same storage, so the earlier draw reads the old
/// texels and later draws the new ones. A texture of storage of its own in
/// the same position is renamed instead, its upload leading the frame.
#[test]
fn an_upload_into_a_sampled_shared_texture_is_ordered_and_keeps_its_storage() {
    use std::sync::{Arc, atomic::AtomicU64};

    use mtld3d_core::{ids::TextureId, page_box::PageBox};
    use mtld3d_shared::{
        BlitCommand, Command,
        mtl::{PrimitiveType, TextureCreateFlags, TextureUsage},
    };
    use objc2::rc::autoreleasepool;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, record) = encoder_with_record(&device, &counters);
    reset_test_frame(&mut enc);
    let storage = shared_storage(&device);
    record
        .shared_textures()
        .insert(0x8401, Retained::clone(&storage));
    let shared = autoreleasepool(|_| {
        enc.get_or_create_texture_record(&texture_record(
            0x8401,
            TextureCreateFlags::SHARED,
            TextureUsage::empty(),
        ))
    })
    .expect("a valid record");
    assert_eq!(shared, raw(&storage));
    let plain = autoreleasepool(|_| {
        enc.get_or_create_texture_record(&texture_record(
            0x8402,
            TextureCreateFlags::empty(),
            TextureUsage::empty(),
        ))
    })
    .expect("a valid record");
    assert_ne!(plain, 0);
    let draw = || Command::draw_primitives(PrimitiveType::Triangle, 0, 3);

    enc.begin_render_pass_if_needed();
    enc.pass_state
        .emit_command(Command::set_fragment_texture(shared, 0));
    enc.pass_state
        .emit_command(Command::set_fragment_texture(plain, 1));
    enc.pass_state.emit_command(draw());
    let staging = Arc::new(PageBox::new_zeroed(
        usize::try_from(SIDE * 4 * SIDE).expect("u32 fits usize"),
    ));
    let shared_job = upload_job(0x8401, TextureCreateFlags::SHARED, &staging);
    let plain_job = upload_job(0x8402, TextureCreateFlags::empty(), &staging);
    assert!(autoreleasepool(|_| enc.emit_texture_upload::<false>(
        &super::UploadView::Owned(&shared_job)
    )));
    assert!(autoreleasepool(|_| enc.emit_texture_upload::<false>(
        &super::UploadView::Owned(&plain_job)
    )));
    enc.begin_render_pass_if_needed();
    enc.pass_state.emit_command(draw());
    enc.end_current_pass("test");

    assert_eq!(
        enc.texture_cache[&TextureId::from_raw(0x8401)]
            .views
            .linear
            .raw(),
        shared,
        "the shared texture keeps its storage"
    );
    let renamed = enc.texture_cache[&TextureId::from_raw(0x8402)]
        .views
        .linear
        .raw();
    assert_ne!(renamed, plain, "a texture of storage of its own is renamed");
    let destinations =
        |blits: &[BlitCommand]| blits.iter().map(|blit| blit.dst_handle).collect::<Vec<_>>();
    let passes = enc.pass_state.passes();
    assert_eq!(passes.len(), 2, "the upload ended the sampling draw's pass");
    assert!(passes[0].leading_blits().is_empty());
    assert_eq!(
        destinations(passes[1].leading_blits()),
        [shared],
        "the shared upload leads the pass after the sampling draw"
    );
    assert_eq!(
        destinations(&enc.frame_blit_commands),
        [renamed],
        "the renamed upload leads the frame"
    );
    enc.shutdown_cleanup();
}

/// An upload into a sampled shared texture too narrow for a blit is an ordered upload pass.
///
/// A row of one `BGRA8Unorm` texel is 4 bytes, under the 16-byte linear
/// texture alignment a blit source needs, so the upload renders into the
/// storage instead. The pass follows the pass of the draw that sampled the
/// texture rather than leading the frame, and writes the same storage.
#[test]
fn an_upload_pass_into_a_sampled_shared_texture_is_ordered_and_keeps_its_storage() {
    use std::sync::{Arc, atomic::AtomicU64};

    use mtld3d_core::{encoder_data::TextureInfo, ids::TextureId, page_box::PageBox};
    use mtld3d_shared::{
        Command,
        mtl::{PrimitiveType, TextureCreateFlags, TextureUsage},
    };
    use objc2::rc::autoreleasepool;

    const WIDTH: u32 = 1;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, record) = encoder_with_record(&device, &counters);
    assert!(
        WIDTH * 4 < enc.gpu_caps.min_linear_texture_align,
        "a row under the blit alignment"
    );
    reset_test_frame(&mut enc);
    let storage = shared_storage_of(&device, WIDTH, SIDE);
    record
        .shared_textures()
        .insert(0x8501, Retained::clone(&storage));
    let shared = autoreleasepool(|_| {
        enc.get_or_create_texture_record(&mtld3d_core::encoder_records::TextureRecord {
            width: WIDTH,
            ..texture_record(0x8501, TextureCreateFlags::SHARED, TextureUsage::empty())
        })
    })
    .expect("a valid record");
    assert_eq!(shared, raw(&storage));
    let draw = || Command::draw_primitives(PrimitiveType::Triangle, 0, 3);

    enc.begin_render_pass_if_needed();
    enc.pass_state
        .emit_command(Command::set_fragment_texture(shared, 0));
    enc.pass_state.emit_command(draw());
    let staging = Arc::new(PageBox::new_zeroed(
        usize::try_from(WIDTH * 4 * SIDE).expect("u32 fits usize"),
    ));
    let whole = upload_job(0x8501, TextureCreateFlags::SHARED, &staging);
    let job = mtld3d_core::encoder_data::TextureUploadJob {
        info: TextureInfo {
            width: WIDTH,
            ..whole.info
        },
        region_w: WIDTH,
        src_pitch: WIDTH * 4,
        slice_pitch: WIDTH * 4 * SIDE,
        ..whole
    };
    assert!(autoreleasepool(
        |_| enc.emit_texture_upload::<false>(&super::UploadView::Owned(&job))
    ));
    enc.begin_render_pass_if_needed();
    enc.pass_state.emit_command(draw());
    enc.end_current_pass("test");

    assert_eq!(
        enc.texture_cache[&TextureId::from_raw(0x8501)]
            .views
            .linear
            .raw(),
        shared,
        "the shared texture keeps its storage"
    );
    assert!(
        enc.frame_blit_commands.is_empty(),
        "no blit carries the upload"
    );
    assert_eq!(
        enc.pass_state.upload_pass_count(),
        0,
        "no upload pass leads the frame"
    );
    let targets = enc
        .pass_state
        .passes()
        .iter()
        .map(|pass| pass.color_texture().raw())
        .collect::<Vec<_>>();
    assert_eq!(
        targets,
        [0x1000, shared, 0x1000],
        "the upload pass sits between the sampling draw's pass and the next draw's"
    );
    enc.shutdown_cleanup();
}

/// Staging pages for one level of a `SIDE` square `A8R8G8B8` texture.
pub(super) fn level_pages(level: u32) -> std::sync::Arc<mtld3d_core::page_box::PageBox> {
    let side = SIDE >> level;
    std::sync::Arc::new(mtld3d_core::page_box::PageBox::new_zeroed(
        usize::try_from(side * 4 * side).expect("u32 fits usize"),
    ))
}

/// Upload the whole of one subresource of texture `id` from `pages`, creating the texture first.
///
/// `releases` is the record's answer on which the PE side drops the level's
/// staging, which only a static default-pool texture carries. Returns the
/// emitted job, which a test of the replay hands to the recovery queue.
pub(super) fn upload_level(
    enc: &mut super::FrameEncoder,
    id: u64,
    (levels, level, face): (u32, u32, Option<u32>),
    pages: &std::sync::Arc<mtld3d_core::page_box::PageBox>,
    releases: bool,
) -> mtld3d_core::encoder_data::TextureUploadJob {
    use mtld3d_core::encoder_data::{TextureInfo, TextureUploadJob};
    use mtld3d_shared::mtl::{TextureCreateFlags, TextureUsage};
    use objc2::rc::autoreleasepool;

    let flags = if face.is_some() {
        TextureCreateFlags::TYPE_CUBE
    } else {
        TextureCreateFlags::empty()
    };
    let texture = mtld3d_core::encoder_records::TextureRecord {
        levels,
        ..texture_record(id, flags, TextureUsage::empty())
    };
    let created =
        autoreleasepool(|_| enc.get_or_create_texture_record(&texture)).expect("a valid record");
    assert_ne!(created, 0);
    let side = SIDE >> level;
    let slice = face.unwrap_or(0);
    let whole = upload_job(id, flags, pages);
    let job = TextureUploadJob {
        info: TextureInfo {
            levels,
            ..whole.info
        },
        level,
        destination_slice: slice,
        staging_index: usize::try_from(slice * levels + level).expect("u32 fits usize"),
        region_w: side,
        region_h: side,
        src_pitch: side * 4,
        slice_pitch: side * 4 * side,
        release_staging: releases,
        ..whole
    };
    assert!(
        autoreleasepool(|_| enc.emit_texture_upload::<false>(&super::UploadView::Owned(&job))),
        "the upload is emitted"
    );
    job
}

/// Upload the single block of the one-level `DXT1` texture `id` from `pages`.
///
/// Its row of 8 bytes is shorter than Metal's least row pitch, and no upload
/// pass takes a compressed level, so the blit reads a padded copy.
pub(super) fn upload_block(
    enc: &mut super::FrameEncoder,
    id: u64,
    pages: &std::sync::Arc<mtld3d_core::page_box::PageBox>,
) {
    use mtld3d_core::encoder_data::{TextureInfo, TextureUploadJob};
    use mtld3d_shared::mtl::{TextureCreateFlags, TextureUsage};
    use mtld3d_types::D3DFMT_DXT1;
    use objc2::rc::autoreleasepool;

    const EDGE: u32 = 4;
    const BLOCK_BYTES: u32 = 8;

    let flags = TextureCreateFlags::empty();
    let texture = mtld3d_core::encoder_records::TextureRecord {
        pixel_format: PixelFormat::Bc1Rgba as u32,
        d3d_format: D3DFMT_DXT1,
        width: EDGE,
        height: EDGE,
        ..texture_record(id, flags, TextureUsage::empty())
    };
    let created =
        autoreleasepool(|_| enc.get_or_create_texture_record(&texture)).expect("a valid record");
    assert_ne!(created, 0);
    let whole = upload_job(id, flags, pages);
    let job = TextureUploadJob {
        info: TextureInfo {
            d3d_format: D3DFMT_DXT1,
            pixel_format: PixelFormat::Bc1Rgba,
            width: EDGE,
            height: EDGE,
            ..whole.info
        },
        region_w: EDGE,
        region_h: EDGE,
        src_d3d_format: D3DFMT_DXT1,
        src_pitch: BLOCK_BYTES,
        bytes_per_pixel: 0,
        slice_pitch: BLOCK_BYTES,
        ..whole
    };
    assert!(
        autoreleasepool(|_| enc.emit_texture_upload::<false>(&super::UploadView::Owned(&job))),
        "the upload is emitted"
    );
}

/// The wrappers texture `id` still caches and those queued for their destroy.
fn wrappers(enc: &super::FrameEncoder, id: u64) -> (usize, usize) {
    let cached = enc
        .texture_cache
        .get(&mtld3d_core::ids::TextureId::from_raw(id))
        .map_or(0, |state| {
            state
                .mip_staging_buffers
                .iter()
                .filter(|slot| !slot.handle.is_null())
                .count()
        });
    let queued = enc
        .pending_resource_retention
        .iter()
        .filter(|entry| matches!(entry.kind, super::DestroyKind::Buffer))
        .count();
    (cached, queued)
}

/// A level uploaded once caches no wrapper afterwards, whatever class its texture is.
///
/// The wrappers wait for the submission that reads them and go with it, so a
/// texture's release has none left to destroy. A level uploaded again from
/// the same pages keeps its second wrapper, so a level rewritten in place
/// every frame costs one wrapper more, not one a frame; one renamed at each
/// upload costs one wrapper per rename.
#[test]
fn an_uploaded_level_leaves_no_wrapper_for_its_textures_release() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    reset_test_frame(&mut enc);
    enc.current_submit_seq = 1;
    let mut counted = Vec::new();
    let mut settle = |enc: &mut super::FrameEncoder, class: &'static str, id: u64| {
        let (cached, queued) = wrappers(enc, id);
        counted.push((class, cached, queued));
        counters[0].store(enc.current_submit_seq, Ordering::Release);
        enc.drain_retired_resource_retention();
        assert!(enc.pending_resource_retention.is_empty());
        enc.current_submit_seq += 1;
    };

    for (class, id, releases) in [("default", 0x8601, true), ("managed", 0x8602, false)] {
        for level in 0..3 {
            upload_level(
                &mut enc,
                id,
                (3, level, None),
                &level_pages(level),
                releases,
            );
        }
        settle(&mut enc, class, id);
    }
    for face in 0..6 {
        for level in 0..3 {
            upload_level(
                &mut enc,
                0x8603,
                (3, level, Some(face)),
                &level_pages(level),
                false,
            );
        }
    }
    settle(&mut enc, "cube", 0x8603);
    let kept: Vec<_> = (0..8).map(|_| level_pages(0)).collect();
    for pages in &kept {
        upload_level(&mut enc, 0x8604, (1, 0, None), pages, false);
    }
    settle(&mut enc, "dynamic, renamed 8 times", 0x8604);
    for _ in 0..8 {
        upload_level(&mut enc, 0x8605, (1, 0, None), &kept[0], false);
    }
    settle(&mut enc, "dynamic, in place 8 times", 0x8605);

    assert_eq!(
        counted,
        [
            ("default", 0, 3),
            ("managed", 0, 3),
            ("cube", 0, 18),
            ("dynamic, renamed 8 times", 0, 8),
            ("dynamic, in place 8 times", 1, 1),
        ],
        "class, wrappers cached, wrappers queued"
    );
    enc.destroy_cached_texture(mtld3d_core::ids::TextureId::from_raw(0x8605));
    assert_eq!(
        wrappers(&enc, 0x8605),
        (0, 1),
        "the texture's destroy queues the wrapper kept for rewrites"
    );
    enc.shutdown_cleanup();
}

/// The replay of an upload whose submission aborted leaves no wrapper cached either.
///
/// The replay wraps the same pages again, which for an ordinary upload is
/// the sign of a level rewritten in place. Its wrapper goes with the
/// submission that carries the replay all the same, also when that one
/// aborts too, and when the level's wrapper was kept for rewrites.
#[test]
fn a_replayed_upload_leaves_no_wrapper_for_its_textures_release() {
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };

    use objc2::rc::autoreleasepool;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let failed = AtomicU64::new(0);
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    enc.failed_seq_ptr = core::ptr::from_ref(&failed) as u64;
    for (id, uploads, before) in [(0x8641, 1, (0, 1)), (0x8642, 2, (1, 1))] {
        let first_seq = counters[0].load(Ordering::Acquire) + 1;
        let pages = level_pages(0);
        reset_test_frame(&mut enc);
        enc.current_submit_seq = first_seq;
        for _ in 0..uploads {
            let job = upload_level(&mut enc, id, (1, 0, None), &pages, false);
            enc.pending_texture_uploads.push(id, first_seq, job);
        }
        super::retire_blit_reads(&mut enc, first_seq);
        assert_eq!(wrappers(&enc, id), before, "{uploads} uploads");
        for aborted in [first_seq, first_seq + 1] {
            failed.store(aborted, Ordering::Release);
            counters[0].store(aborted, Ordering::Release);
            enc.drain_retired_resource_retention();
            assert!(enc.pending_resource_retention.is_empty());
            reset_test_frame(&mut enc);
            enc.current_submit_seq = aborted + 1;
            autoreleasepool(|_| enc.settle_pending_uploads());
            super::retire_blit_reads(&mut enc, aborted + 1);
            assert_eq!(enc.pending_texture_uploads.len(), uploads);
            assert_eq!(
                wrappers(&enc, id),
                (0, uploads),
                "every replay's wrapper waits for submission {}",
                aborted + 1
            );
        }
        counters[0].store(first_seq + 2, Ordering::Release);
        enc.reclaim_retired_blit_retention();
        enc.settle_pending_uploads();
        enc.drain_retired_resource_retention();
        assert!(enc.pending_texture_uploads.is_empty());
        assert_eq!(wrappers(&enc, id), (0, 0));
        assert_eq!(
            Arc::strong_count(&pages),
            1,
            "nothing holds the pages past the replay"
        );
    }
    enc.shutdown_cleanup();
}

/// A wrapper outlives the submission that reads it, also when its level is uploaded again before.
///
/// The second upload reads the same pages through a wrapper of its own, so
/// the first is destroyed at its own submission and the pages stay held.
#[test]
fn a_level_uploaded_again_in_flight_keeps_the_first_wrapper_until_its_submission_retires() {
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    reset_test_frame(&mut enc);
    let pages = level_pages(0);
    enc.current_submit_seq = 1;
    upload_level(&mut enc, 0x8611, (1, 0, None), &pages, false);
    enc.drain_retired_resource_retention();
    assert_eq!(
        wrappers(&enc, 0x8611),
        (0, 1),
        "submission 1 still reads it"
    );
    let first = &enc.pending_resource_retention[0];
    let first_handle = first.handle;
    assert!(
        first
            .staging_arc
            .as_ref()
            .is_some_and(|held| Arc::ptr_eq(held, &pages)),
        "the queued wrapper holds its pages"
    );

    enc.current_submit_seq = 2;
    upload_level(&mut enc, 0x8611, (1, 0, None), &pages, false);
    enc.drain_retired_resource_retention();
    assert_eq!(wrappers(&enc, 0x8611), (1, 1));
    assert_eq!(enc.pending_resource_retention[0].handle, first_handle);
    let second = enc.texture_cache[&mtld3d_core::ids::TextureId::from_raw(0x8611)]
        .mip_staging_buffers[0]
        .handle
        .raw();
    assert_ne!(
        second, first_handle,
        "the second upload wraps the pages anew"
    );

    counters[0].store(1, Ordering::Release);
    enc.drain_retired_resource_retention();
    assert_eq!(wrappers(&enc, 0x8611), (1, 0));
    enc.shutdown_cleanup();
}

/// An evicted managed texture is uploaded again from the same pages like a new one.
///
/// The eviction drops the texture's cache entry, so nothing remembers the
/// pages and the second upload's wrappers go with their submission too.
#[test]
fn an_evicted_texture_uploads_again_without_keeping_a_wrapper() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    reset_test_frame(&mut enc);
    let pages = level_pages(0);
    for seq in 1..=2 {
        enc.current_submit_seq = seq;
        upload_level(&mut enc, 0x8621, (1, 0, None), &pages, false);
        assert_eq!(wrappers(&enc, 0x8621), (0, 1), "submission {seq}");
        enc.destroy_cached_texture(mtld3d_core::ids::TextureId::from_raw(0x8621));
        assert_eq!(
            wrappers(&enc, 0x8621),
            (0, 1),
            "the eviction queues no wrapper of its own"
        );
        counters[0].store(seq, Ordering::Release);
        enc.drain_retired_resource_retention();
        assert!(enc.pending_resource_retention.is_empty());
    }
    enc.shutdown_cleanup();
}

/// A `Reset` between an upload and its wrapper's destroy takes the wrapper and keeps the texture.
#[test]
fn a_reset_after_an_upload_destroys_its_queued_wrapper() {
    use std::sync::{Arc, atomic::AtomicU64};

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    reset_test_frame(&mut enc);
    let pages = level_pages(0);
    enc.current_submit_seq = 1;
    upload_level(&mut enc, 0x8631, (1, 0, None), &pages, false);
    assert_eq!(wrappers(&enc, 0x8631), (0, 1));
    enc.reset_cleanup(&[]);
    assert!(enc.pending_resource_retention.is_empty());
    assert_eq!(
        Arc::strong_count(&pages),
        1,
        "nothing holds the pages past the Reset"
    );
    assert!(
        enc.texture_cache
            .contains_key(&mtld3d_core::ids::TextureId::from_raw(0x8631)),
        "the texture survives"
    );

    enc.current_submit_seq = 2;
    upload_level(&mut enc, 0x8631, (1, 0, None), &pages, false);
    assert_eq!(
        wrappers(&enc, 0x8631),
        (1, 0),
        "the same pages come back, so the second wrapper stays cached"
    );
    enc.shutdown_cleanup();
}

#[test]
fn a_registered_program_reports_what_it_reads_and_an_unknown_one_nothing() {
    use std::sync::atomic::AtomicU64;

    use mtld3d_core::{
        dxso::{VariantFlags, VariantKey, parse},
        ids::ProgramId,
    };

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    // ps_2_0 { dcl t0; dcl_2d s3; texld r0, t0, s3; mov oC0, r0; }
    let tokens = [
        0xFFFF_0200,
        0x0200_001F,
        0x8000_0000,
        0xB00F_0000,
        0x0200_001F,
        0x9000_0000,
        0xA00F_0803,
        0x0300_0042,
        0x800F_0000,
        0xB0E4_0000,
        0xA0E4_0803,
        0x0200_0001,
        0x800F_0800,
        0x80E4_0000,
        0x0000_FFFF,
    ];
    let id = ProgramId::from_tokens(&tokens);
    enc.register_program(id, parse(&tokens).expect("ps_2_0"));
    let reads = enc.program_reads(id);
    assert_eq!(reads.sampler_mask(), 1 << 3);
    let unread = VariantKey {
        volume_sampler_mask: 1 << 5,
        color_out_mask: 0b0110,
        flags: VariantFlags::FLAT_SHADE | VariantFlags::NO_DEPTH_ATTACHMENT,
        ..VariantKey::DEFAULT
    };
    assert_eq!(reads.narrow_ps_variant(unread), VariantKey::DEFAULT);
    let unknown = enc.program_reads(ProgramId::from_tokens(&[0xFFFF_0200, 0x0000_FFFF]));
    assert_eq!(
        unknown.sampler_mask(),
        0,
        "an unregistered id declares no sampler"
    );
    enc.shutdown_cleanup();
}

/// A draw that stamps a stencil mask on the bound depth surface and ends its pass.
fn stamp_stencil_mask(pass_state: &mut mtld3d_core::passes::PassState) {
    use mtld3d_core::depth_stencil_state::{
        DepthStencilSnapshot, STENCIL_MASK_BITS, StencilFaceState,
    };
    use mtld3d_shared::{Command, mtl::PrimitiveType};

    let op = |value: u32| u8::try_from(value).expect("D3D9 enum fits u8");
    let state = DepthStencilSnapshot {
        stencil_enable: 1,
        front: StencilFaceState {
            func: op(mtld3d_types::D3DCMP_ALWAYS),
            fail_op: op(mtld3d_types::D3DSTENCILOP_REPLACE),
            depth_fail_op: op(mtld3d_types::D3DSTENCILOP_REPLACE),
            pass_op: op(mtld3d_types::D3DSTENCILOP_REPLACE),
        },
        write_mask: STENCIL_MASK_BITS,
        ..DepthStencilSnapshot::inert()
    };
    pass_state.note_draw_depth_stencil(
        &state,
        PipelineAttachFlags::HAS_DEPTH | PipelineAttachFlags::HAS_STENCIL,
    );
    pass_state.emit_command(Command::draw_primitives(PrimitiveType::Triangle, 0, 3));
    pass_state.end_current_pass("test");
}

/// A `Discard = TRUE` bind survives a `ColorFill` that saves and restores the depth binding.
///
/// The bind arrives as a `BindDepth` record and the fill binds its own
/// target without depth, then puts the device's binding back. A pass on the
/// restored binding still discards its written stencil at `Present`, which
/// only the surface's discard bit causes.
#[test]
fn a_discard_bind_survives_a_colour_fill_that_rebinds_depth() {
    use std::sync::atomic::AtomicU64;

    use mtld3d_core::{
        encoder_data::{BindDepthOpFlags, ColorFillTarget},
        encoder_records::BindDepthEagerRecord,
        guest_queries::QueryLeaseCache,
        passes::StoreAction,
        render_scale::RenderScale,
    };
    use mtld3d_shared::{encoder_protocol::EncoderOpcode, render_size::RenderScaleWire};

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    reset_test_frame(&mut enc);
    let flags = BindDepthOpFlags::HAS_STENCIL | BindDepthOpFlags::DISCARD;
    let bind = BindDepthEagerRecord {
        handle: 0x3000,
        width: 640,
        height: 480,
        scale: RenderScaleWire::IDENTITY,
        sample_count: 1,
        flags: u32::from(flags.bits()),
    };
    // SAFETY: `bind` is an initialized record of exactly this many bytes, and
    // aligned as the record type requires; the slice lives no longer than it.
    let payload = unsafe {
        core::slice::from_raw_parts(
            core::ptr::from_ref(&bind).cast::<u8>(),
            size_of::<BindDepthEagerRecord>(),
        )
    };
    let mut queries = QueryLeaseCache::default();
    // SAFETY: the record names an opaque handle nothing dereferences, since
    // nothing is submitted, and owns no allocation.
    let consumed = unsafe {
        super::ops::execute_command(
            &mut enc,
            &EncoderOpcode::BindDepth,
            1,
            payload,
            &mut queries,
        )
    }
    .expect("a valid depth bind");
    assert!(consumed);
    assert!(enc.pass_state.current_depth_discard(), "the bind's bit");

    enc.color_fill_target(&ColorFillTarget {
        // SAFETY: tests; an opaque attachment value nothing dereferences.
        texture: unsafe { MetalHandle::new(0x4000) },
        logical_size: (64, 64),
        texture_size: (64, 64),
        format: PixelFormat::Bgra8Unorm,
        scale: RenderScale::IDENTITY,
        subresource: (0, 0),
        rect: (0, 0, 64, 64),
        rgba: (0, 0, 0, 0),
        msaa: MetalHandle::NULL,
        msaa_srgb: MetalHandle::NULL,
        sample_count: 1,
        regenerate_mipmaps: false,
    });
    stamp_stencil_mask(&mut enc.pass_state);
    enc.pass_state.finalize_store_actions(false, true);
    let last = enc.pass_state.passes().last().expect("the stamping pass");
    assert_eq!(last.depth_texture().raw(), 0x3000, "the restored binding");
    assert_eq!(last.stencil_store(), StoreAction::DontCare);
    enc.shutdown_cleanup();
}

/// A frame presented under `D3DPRESENTFLAG_DISCARD_DEPTHSTENCIL` drops its written stencil.
///
/// The flag crosses in the sealed frame's header, and `frame_reset` carries
/// it into the pass state, whose Rule B then discards the written stencil of
/// the frame's depth surface, bound at `Present`. Without the flag the same
/// frame keeps it.
#[test]
fn a_frame_presented_under_the_discard_flag_drops_its_stencil() {
    use mtld3d_core::{
        encoder_data::{FrameData, FrameInit},
        encoder_packet::{
            FrameRecorder,
            metadata::{FrameView, MetadataStorage},
        },
        passes::{BackbufferContents, PassState, StoreAction},
        render_scale::RenderScale,
    };
    use mtld3d_shared::record_handle::DeviceRecordHandle;

    for discard in [false, true] {
        let mut frame = FrameData::new(&FrameInit {
            device_handle: MetalHandle::NULL,
            record_handle: DeviceRecordHandle::NULL,
            // SAFETY: tests; opaque attachment values nothing dereferences.
            backbuffer_handle: unsafe { MetalHandle::new(0x1000) },
            backbuffer_srgb_handle: MetalHandle::NULL,
            backbuffer_msaa_handle: MetalHandle::NULL,
            backbuffer_msaa_srgb_handle: MetalHandle::NULL,
            backbuffer_sample_count: 1,
            layer_handle: MetalHandle::NULL,
            view_handle: MetalHandle::NULL,
            backbuffer_width: 640,
            backbuffer_height: 480,
            backbuffer_format: PixelFormat::Bgra8Unorm,
            render_scale: RenderScale::IDENTITY,
            backbuffer_contents: BackbufferContents::Undefined,
            // SAFETY: as above.
            depth_texture: unsafe { MetalHandle::new(0x2000) },
            depth_has_stencil: true,
        });
        frame.set_discard_depth_stencil(discard);
        let recorder = FrameRecorder::new();
        let mut metadata = MetadataStorage::new();
        metadata
            .seal(&mut frame, &recorder)
            .expect("a sealed frame");
        // SAFETY: frame and recorder retain the initialized header and its only optional payload.
        let bytes = unsafe { metadata.as_bytes() };
        // SAFETY: the retained frame contains the initialized canonical header.
        let view = unsafe { FrameView::from_bytes(bytes) }.expect("a valid header");

        let mut pass_state = PassState::new();
        pass_state.reset_frame(&super::frame_reset(&view, false));
        stamp_stencil_mask(&mut pass_state);
        pass_state.finalize_store_actions(false, true);
        let expected = if discard {
            StoreAction::DontCare
        } else {
            StoreAction::Store
        };
        assert_eq!(
            pass_state.passes()[0].stencil_store(),
            expected,
            "discard={discard}"
        );
    }
}
