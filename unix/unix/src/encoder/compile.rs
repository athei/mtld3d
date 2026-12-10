//! Shader-library and render-pipeline builds on worker threads.
//!
//! A draw that names a library or pipeline the encoder has never built used
//! to build it on the encoder thread, which stalled the frame for the
//! length of a Metal compile. The encoder now does only the probe, the
//! content key, the warm-cache bridge and the enqueue; a pool of
//! `mtld3d-compile` threads does the MSL emission, the Metal compile or
//! pipeline build and the cache append, and the encoder installs what they
//! hand back at the top of its next frame or draw. The draws that need a
//! build still in flight are left out of the frame when that loses nothing a
//! later frame does not redraw (`mtld3d_core::async_compile::may_skip_draw`).
//! The others bind a placeholder pipeline and the encoder keeps encoding;
//! the submission waits for exactly the builds its placeholders name, and
//! swaps the real pipelines in before any pass rule reads the commands.

use std::{
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc},
    thread,
    time::{Duration, Instant},
};

use log::{Level, debug, error, log_enabled, trace, warn};
use mtld3d_core::{
    async_compile::{
        ClearPlanes, CompileLanes, DeferredPipelineId, DeferredPipelines, DeferredState, JobTicket,
        LibrarySlot, Resolution,
        bodies::{BodyTable, Claim},
        mark_kept_reads, may_skip_draw,
    },
    build_index::BuildLookup,
    draw_data::{FixedPsSource, FixedVsSource, ProgrammablePsSource, ProgrammableVsSource},
    dxso::{
        DxsoProgram, FfPsKey, FfVsKey, LOG_TARGET as MSL_TRACE_TARGET, VariantKey, VsSamplerKinds,
        emit_ps_ff_named, emit_ps_programmable_named, emit_vs_ff_named, emit_vs_programmable_named,
    },
    ids::{BodyId, ProgramId},
    perf::{
        PairShaderId,
        compilation::{Identity as CompileIdentity, Kind as CompileKind},
    },
    pipeline_state::{self, PipelineBuildInputs, PipelineKey, PipelineSnapshot},
    shader_cache::{self, PipelineRecipe, ShaderRecordRef},
    shader_compile_stats::{CompileBucket, SkipCause},
    shader_key::CachedKind,
};
use mtld3d_shared::{
    MetalHandle, VertexAttrDesc,
    mtl_handle::{MTLDeviceKind, MTLFunctionKind, MTLRenderPipelineStateKind, MTLTextureKind},
    perf::{NanosSetTimer, PipelineTimings, ShaderTimings},
    tsc::rdtsc,
};
use objc2::rc::autoreleasepool;
use rustc_hash::FxHashMap;

use super::{
    FrameEncoder, FrameEncoderFlags, LOG_TARGET, StageLibHandles, compile_stage_library,
    open_or_create_cache_file,
};
use crate::{
    draw::{PsSourceView, ShaderRef, VsSourceView},
    metal::handle::IntoRetained,
    scheduling::ThreadClass,
};

pub mod libraries;

#[cfg(test)]
mod tests;

/// Worker threads each encoder builds with.
///
/// A burst of first-seen shaders at a scene change is what they absorb; four
/// keep a burst's libraries compiling side by side while leaving cores for
/// the API, encoder and submit threads.
const COMPILE_WORKERS: usize = 4;

/// Seconds a build may stay in flight before the encoder warns that it looks stuck.
const STALLED_BUILD_SECS: u64 = 5;

/// The jobs waiting for a worker, and the workers' wake-up.
///
/// Shared by the encoder that queues and steals and the workers that pop.
/// The lock is held for a lane operation and never across a build.
pub struct CompileQueue {
    state: Mutex<QueueState>,
    ready: Condvar,
}

struct QueueState {
    lanes: CompileLanes<QueuedJob>,
    /// Workers waiting for a job; each takes the oldest urgent job next.
    idle: usize,
    /// Set once at encoder teardown; a worker that finds the lanes empty then exits.
    closed: bool,
}

impl CompileQueue {
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(QueueState {
                lanes: CompileLanes::new(),
                idle: 0,
                closed: false,
            }),
            ready: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, QueueState> {
        // Nothing panics while holding the lock (the builds run outside it),
        // and a panic aborts the process anyway, so a poisoned guard still
        // holds consistent lanes.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Queue a job nothing waits for yet; a primary pipeline goes ahead of the libraries.
    fn push(&self, ticket: JobTicket, job: QueuedJob) {
        let mut state = self.lock();
        if matches!(&job.job, CompileJob::Pipeline(pipeline) if pipeline.sibling_of.is_none()) {
            state.lanes.push_pipeline(ticket, job);
        } else {
            state.lanes.push_normal(ticket, job);
        }
        drop(state);
        self.ready.notify_one();
    }

    fn promote(&self, ticket: JobTicket) -> bool {
        self.lock().lanes.promote(ticket)
    }

    /// Take the unstarted urgent job `ticket`; `share` leaves the idle workers theirs.
    fn steal(&self, ticket: JobTicket, share: bool) -> Option<QueuedJob> {
        let mut state = self.lock();
        let idle = if share { state.idle } else { 0 };
        state.lanes.steal(ticket, idle)
    }

    /// Take the oldest unstarted urgent job; `share` leaves the idle workers theirs.
    fn steal_urgent(&self, share: bool) -> Option<(JobTicket, QueuedJob)> {
        let mut state = self.lock();
        let idle = if share { state.idle } else { 0 };
        state.lanes.steal_urgent(idle)
    }

    fn take_any(&self) -> Option<(JobTicket, QueuedJob)> {
        self.lock().lanes.pop()
    }

    /// Wake every worker to exit once the lanes are empty.
    pub fn close(&self) {
        self.lock().closed = true;
        self.ready.notify_all();
    }

    /// The next job for a worker, blocking while there is none; `None` once closed.
    fn next_for_worker(&self) -> Option<(JobTicket, QueuedJob)> {
        let mut state = self.lock();
        loop {
            if let Some(job) = state.lanes.pop() {
                return Some(job);
            }
            if state.closed {
                return None;
            }
            // Counted until this worker holds the lock again, so a job
            // queued meanwhile is left to it rather than stolen.
            state.idle += 1;
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            state.idle -= 1;
        }
    }
}

/// Start the encoder's native compile workers and retain their join handles.
///
/// The encoder closes the queue and joins these workers before device teardown.
/// Each worker claims the bodies it builds in `bodies`, the encoder's table.
pub fn spawn_workers(
    queue: &Arc<CompileQueue>,
    bodies: &Arc<BodyTable<StageLibHandles>>,
    results: &mpsc::Sender<CompileResult>,
) -> Vec<thread::JoinHandle<()>> {
    let mut started = Vec::new();
    for _ in 0..COMPILE_WORKERS {
        let queue = Arc::clone(queue);
        let bodies = Arc::clone(bodies);
        let results = results.clone();
        match crate::scheduling::spawn("mtld3d-compile", ThreadClass::Frame, move || {
            worker_main(&queue, &bodies, &results);
        }) {
            Ok(handle) => started.push(handle),
            Err(e) => {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "encoder: spawning a compile worker failed, building with fewer: {e}"
                );
            }
        }
    }
    started
}

fn worker_main(
    queue: &CompileQueue,
    bodies: &BodyTable<StageLibHandles>,
    results: &mpsc::Sender<CompileResult>,
) {
    mtld3d_shared::crumb::init();
    worker_main_with(queue, |ticket, job| {
        results.send(run_job(ticket, job, true, bodies)).is_ok()
    });
}

/// Consume the real queue while keeping job execution outside its lock.
fn worker_main_with(queue: &CompileQueue, mut execute: impl FnMut(JobTicket, QueuedJob) -> bool) {
    while let Some((ticket, job)) = queue.next_for_worker() {
        if !execute(ticket, job) {
            break;
        }
    }
}

/// One build and the moment it was queued.
struct QueuedJob {
    job: CompileJob,
    /// TSC reading at enqueue, for the enqueue-to-install latency.
    enqueued_tsc: u64,
}

enum CompileJob {
    Library(LibraryJob),
    /// Boxed: a pipeline job carries a whole snapshot, several times a library job's size.
    Pipeline(Box<PipelineJob>),
}

/// Everything a worker needs to emit, compile and persist one stage library.
struct LibraryJob {
    input: LibraryInput,
    /// The on-disk identity, under which the record is appended.
    reference: ShaderRecordRef,
    device: MetalHandle<MTLDeviceKind>,
    /// Whether to append the record to the shader cache.
    persist: bool,
    cache_path: Option<std::path::PathBuf>,
}

/// The emitter input of one library, and the index key its outcome lands under.
enum LibraryInput {
    ProgrammableVs {
        vs_id: ProgramId,
        program: Arc<DxsoProgram>,
        provided_input_mask: u16,
        clip_plane_count: u8,
        sampler_kinds: VsSamplerKinds,
    },
    FixedFunctionVs {
        key: FfVsKey,
    },
    ProgrammablePs {
        ps_id: ProgramId,
        program: Arc<DxsoProgram>,
        variant: VariantKey,
    },
    FixedFunctionPs {
        key: FfPsKey,
        variant: VariantKey,
    },
}

impl LibraryInput {
    const fn is_vertex(&self) -> bool {
        matches!(
            self,
            Self::ProgrammableVs { .. } | Self::FixedFunctionVs { .. }
        )
    }

    const fn stage(&self) -> &'static str {
        if self.is_vertex() { "VS" } else { "PS" }
    }

    const fn is_programmable(&self) -> bool {
        matches!(
            self,
            Self::ProgrammableVs { .. } | Self::ProgrammablePs { .. }
        )
    }
}

/// Everything a worker needs to build and persist one render pipeline.
struct PipelineJob {
    snapshot: PipelineSnapshot,
    vertex_attrs: Vec<VertexAttrDesc>,
    identity: PipelineIdentity,
    /// The with-colour pipeline this one is the no-colour sibling of, as a raw handle.
    sibling_of: Option<u64>,
    device: MetalHandle<MTLDeviceKind>,
    persist: bool,
    cache_path: Option<std::path::PathBuf>,
}

/// The shader identities a pipeline build records, taken from the draw's two sources.
pub struct PipelineIdentity {
    /// The two shader records the recipe names; `None` when a shader has no cache kind.
    shader_refs: Option<(ShaderRecordRef, ShaderRecordRef)>,
    vs: PairShaderId,
    ps: PairShaderId,
}

impl PipelineIdentity {
    /// The same identities, for one more job; every field is a plain value.
    const fn copied(&self) -> Self {
        Self {
            shader_refs: self.shader_refs,
            vs: self.vs,
            ps: self.ps,
        }
    }
}

/// What a deferred draw's pipeline build needs besides its two functions.
///
/// Retained from encoding through submission without borrowing shader source
/// views from the frame arena. The pipeline identity preserves the source keys
/// needed when the two compiled functions become ready.
pub struct DeferredTemplate {
    /// The draw's pipeline snapshot; its functions are filled in as its libraries land.
    snapshot: PipelineSnapshot,
    vertex_attrs: Vec<VertexAttrDesc>,
    identity: PipelineIdentity,
}

/// The draws of the submission being encoded that bound a placeholder pipeline.
///
/// Boxed on the encoder, so the draw path's encoder state keeps the layout
/// it has without it: nothing on that path touches these unless a build is
/// pending.
pub struct DeferredDraws {
    /// One record per placeholder; `resolve_deferred_draws` empties it every submission.
    pipelines: DeferredPipelines<
        MetalHandle<MTLFunctionKind>,
        MetalHandle<MTLRenderPipelineStateKind>,
        DeferredTemplate,
    >,
    /// The libraries the draw being encoded waits for, from its library resolve to its pipeline's.
    ///
    /// Always [`DeferredState::Libraries`] when set.
    libraries: Option<
        DeferredState<MetalHandle<MTLFunctionKind>, MetalHandle<MTLRenderPipelineStateKind>>,
    >,
}

impl DeferredDraws {
    pub const fn new() -> Self {
        Self {
            pipelines: DeferredPipelines::new(),
            libraries: None,
        }
    }

    /// Whether nothing of the submission being encoded is deferred.
    pub const fn is_empty(&self) -> bool {
        self.pipelines.is_empty() && self.libraries.is_none()
    }
}

/// A finished build on its way back to the encoder.
pub struct CompileResult {
    ticket: JobTicket,
    enqueued_tsc: u64,
    /// Built by a worker rather than by the encoder while it waited.
    on_worker: bool,
    outcome: Outcome,
}

enum Outcome {
    /// Boxed: with its input, timings and origin, an outcome outweighs a box many times over.
    Library(Box<LibraryOutcome>),
    /// Boxed for the same reason as [`CompileJob::Pipeline`].
    Pipeline(Box<PipelineOutcome>),
}

struct LibraryOutcome {
    input: LibraryInput,
    reference: ShaderRecordRef,
    handles: Option<StageLibHandles>,
    origin: LibraryOrigin,
    /// The body the emitted MSL hashes to; `None` when emission failed.
    body: Option<BodyId>,
    /// Whether the emitter produced MSL, the success of the emission row.
    emitted: bool,
    bucket: Option<CompileBucket>,
    /// Emission through compile, the duration the compile summary counts.
    elapsed: Duration,
    total_ns: u64,
    emit_ns: u64,
    persist_ns: u64,
    native: ShaderTimings,
    persist_error: Option<std::io::Error>,
}

/// How a library job got its library, which decides what the compile counters record.
enum LibraryOrigin {
    /// This job compiled the library.
    Compiled,
    /// Another key of the same body had built it.
    Shared,
    /// Emission or this job's compile failed.
    Failed,
    /// Another key of the same body had failed to build it.
    SharedFailure,
}

struct PipelineOutcome {
    key: PipelineKey,
    snapshot: PipelineSnapshot,
    vs: PairShaderId,
    ps: PairShaderId,
    sibling_of: Option<u64>,
    handle: Option<MetalHandle<MTLRenderPipelineStateKind>>,
    total_ns: u64,
    persist_ns: u64,
    native: PipelineTimings,
    persist_error: Option<std::io::Error>,
}

fn run_job(
    ticket: JobTicket,
    queued: QueuedJob,
    on_worker: bool,
    bodies: &BodyTable<StageLibHandles>,
) -> CompileResult {
    let QueuedJob { job, enqueued_tsc } = queued;
    let outcome = match job {
        CompileJob::Library(job) => Outcome::Library(Box::new(build_library(job, bodies))),
        CompileJob::Pipeline(job) => Outcome::Pipeline(Box::new(build_pipeline(*job))),
    };
    CompileResult {
        ticket,
        enqueued_tsc,
        on_worker,
        outcome,
    }
}

/// Emit a library job's MSL and get its library from `bodies`, building it when the body is new.
///
/// The record is appended for every key that got a library, built or
/// shared, so a later run's pre-warm finds each key on disk.
fn build_library(job: LibraryJob, bodies: &BodyTable<StageLibHandles>) -> LibraryOutcome {
    let LibraryJob {
        input,
        reference,
        device,
        persist,
        cache_path,
    } = job;
    let mut total_ns = 0;
    let mut emit_ns = 0;
    let mut persist_ns = 0;
    let mut native = ShaderTimings::new();
    let mut persist_error = None;
    let mut elapsed = Duration::ZERO;
    let mut emitted = false;
    let total_timer = NanosSetTimer::start(&raw mut total_ns);
    let entry_name = reference.kind().entry_name();
    let started = Instant::now();
    let emission = NanosSetTimer::start(&raw mut emit_ns);
    let (msl, bucket) = match &input {
        LibraryInput::ProgrammableVs {
            program,
            provided_input_mask,
            clip_plane_count,
            sampler_kinds,
            ..
        } => (
            emit_vs_programmable_named(
                program,
                entry_name,
                *provided_input_mask,
                *clip_plane_count,
                *sampler_kinds,
            )
            .map_err(|e| error!(target: LOG_TARGET, "emit_vs_programmable failed: {e:?}"))
            .ok(),
            CompileBucket::from_sm_major(program.major),
        ),
        LibraryInput::FixedFunctionVs { key } => {
            mtld3d_shared::crumb!("ffvs:emit", reference.key(), u64::from(key.tex_coord_count));
            (
                Some(emit_vs_ff_named(key, entry_name)),
                Some(CompileBucket::Ff),
            )
        }
        LibraryInput::ProgrammablePs {
            program, variant, ..
        } => (
            emit_ps_programmable_named(program, *variant, entry_name)
                .map_err(|e| error!(target: LOG_TARGET, "emit_ps_programmable failed: {e:?}"))
                .ok(),
            CompileBucket::from_sm_major(program.major),
        ),
        LibraryInput::FixedFunctionPs { key, variant } => (
            Some(emit_ps_ff_named(key, *variant, entry_name)),
            Some(CompileBucket::Ff),
        ),
    };
    drop(emission);
    let mut origin = LibraryOrigin::Failed;
    let mut body = None;
    let handles = msl.and_then(|msl| {
        emitted = true;
        let stage = input.stage();
        if log_enabled!(target: MSL_TRACE_TARGET, Level::Trace) {
            let tag = reference_tag(reference);
            trace!(target: MSL_TRACE_TARGET, "── {stage} MSL {tag} ──\n{msl}\n── /{stage} MSL {tag} ──");
        }
        let id = BodyId::of_msl(&msl);
        body = Some(id);
        let compile = |native: &mut ShaderTimings| {
            let label = id.label(&reference.kind().shader_stage());
            compile_stage_library(device, &msl, entry_name, &label, native)
        };
        // `finish` publishes the body before the record is written below, so
        // a claim waiting on it does not wait for the file too.
        let handles = match bodies.claim(id, msl.len()) {
            Claim::Ready(handles) => {
                origin = LibraryOrigin::Shared;
                handles
            }
            Claim::Failed => {
                origin = LibraryOrigin::SharedFailure;
                return None;
            }
            Claim::Build(guard) => {
                let built = compile(&mut native);
                guard.finish(built);
                let built = built?;
                origin = LibraryOrigin::Compiled;
                built
            }
            Claim::Collision => {
                let built = compile(&mut native)?;
                bodies.keep_unshared(built);
                origin = LibraryOrigin::Compiled;
                built
            }
        };
        elapsed = started.elapsed();
        if persist {
            let _persist = NanosSetTimer::start(&raw mut persist_ns);
            let retained = match &input {
                LibraryInput::ProgrammableVs {
                    program,
                    provided_input_mask,
                    clip_plane_count,
                    sampler_kinds,
                    ..
                } => Some(shader_cache::ShaderSource::vertex(
                    program,
                    *provided_input_mask,
                    *clip_plane_count,
                    *sampler_kinds,
                )),
                LibraryInput::ProgrammablePs {
                    program, variant, ..
                } => Some(shader_cache::ShaderSource::pixel(program, *variant)),
                LibraryInput::FixedFunctionVs { .. } | LibraryInput::FixedFunctionPs { .. } => {
                    None
                }
            };
            let entry =
                shader_cache::CacheEntry::new(reference.kind(), reference.key(), msl, retained);
            persist_error = open_or_create_cache_file(cache_path.as_deref())
                .and_then(|writer| writer.append_shader(&entry))
                .err();
        }
        Some(handles)
    });
    drop(total_timer);
    LibraryOutcome {
        input,
        reference,
        handles,
        origin,
        body,
        emitted,
        bucket,
        elapsed,
        total_ns,
        emit_ns,
        persist_ns,
        native,
        persist_error,
    }
}

fn build_pipeline(job: PipelineJob) -> PipelineOutcome {
    let PipelineJob {
        snapshot,
        vertex_attrs,
        identity:
            PipelineIdentity {
                shader_refs,
                vs,
                ps,
            },
        sibling_of,
        device,
        persist,
        cache_path,
    } = job;
    let mut total_ns = 0;
    let mut persist_ns = 0;
    let mut persist_error = None;
    let total = NanosSetTimer::start(&raw mut total_ns);
    let key = pipeline_state::key_from_snapshot(&snapshot, &vertex_attrs);
    // One layout per used stream, borrowed through the synchronous build.
    let vertex_layouts = pipeline_state::vertex_layouts_from_snapshot(&snapshot);
    let params = pipeline_state::description_from_snapshot(&PipelineBuildInputs {
        snapshot: &snapshot,
        vertex_attrs: &vertex_attrs,
        vertex_layouts: &vertex_layouts,
    });
    let mut native = PipelineTimings::new();
    let pipeline = autoreleasepool(|_| {
        let device = device.into_retained()?;
        crate::metal::create_render_pipeline(&device, &params, &mut native)
    });
    let status = if pipeline.is_some() {
        0
    } else {
        error!(target: LOG_TARGET, "failed to create render pipeline");
        0xC000_0001_u32.cast_signed()
    };
    debug!(
        target: LOG_TARGET,
        "encoder: live CreateRenderPipeline status={status:#x} sibling={}",
        sibling_of.is_some()
    );
    let success = pipeline.is_some();
    if success && persist {
        let _persist = NanosSetTimer::start(&raw mut persist_ns);
        if let Some((vs_ref, ps_ref)) = shader_refs {
            let recipe = PipelineRecipe::from_snapshot(vs_ref, ps_ref, &snapshot, &vertex_attrs);
            persist_error = open_or_create_cache_file(cache_path.as_deref())
                .and_then(|writer| writer.append_pipeline(&recipe))
                .err();
        } else {
            mtld3d_shared::log_once_warn_by!(
                target: LOG_TARGET,
                key: snapshot.vdecl_hash,
                "shader_cache: pipeline has an unsupported shader reference, recipe skipped"
            );
        }
    }
    drop(total);
    PipelineOutcome {
        key,
        snapshot,
        vs,
        ps,
        sibling_of,
        handle: pipeline,
        total_ns,
        persist_ns,
        native,
        persist_error,
    }
}

/// `prog 0x…` / `ff 0x…` for a shader record, the tag the trace dumps and warnings use.
fn reference_tag(reference: ShaderRecordRef) -> String {
    PairShaderId {
        is_programmable: !matches!(reference.kind(), CachedKind::FfVs | CachedKind::FfPs),
        hash: reference.key(),
    }
    .tag()
}

/// The endpoints of one `StretchRect`, for `note_stretch_copy`.
pub struct StretchCopyTargets {
    pub src: MetalHandle<MTLTextureKind>,
    pub dst: MetalHandle<MTLTextureKind>,
    /// Slice in the low half, level in the high half, as colour clears are recorded.
    pub dst_subresource: u32,
    /// The copy covers the whole of a colour destination.
    pub whole_color_dst: bool,
}

/// How the cold half of a library resolve ended on the encoder thread.
enum Begun {
    /// The warm cache already holds the library.
    Bridged(StageLibHandles),
    /// A worker is building it under this ticket, queued by this miss.
    Queued(JobTicket),
    /// A worker was already building it under this ticket.
    Pending(JobTicket),
    /// It cannot be built at all.
    Failed,
}

impl FrameEncoder {
    /// Both stages' built library handles for a draw, or `None` for the slow path.
    ///
    /// See [`libraries::StageLibraries::lookup_ready`]: a draw naming the
    /// previous draw's source records answers from the memo.
    #[inline]
    pub fn lookup_libraries(
        &mut self,
        vs: VsSourceView<'_>,
        vs_snapshot: VsSourceView<'_>,
        ps: PsSourceView<'_>,
        variant: VariantKey,
    ) -> Option<(StageLibHandles, StageLibHandles)> {
        self.libraries.lookup_ready(vs, vs_snapshot, ps, variant)
    }

    /// Resolve the VS library for a draw.
    ///
    /// Hot path: borrow-probe the source-keyed index (`libraries`),
    /// `FxHash` + exact `Eq`, no per-draw content hash,
    /// no clone. VS variants share one `MTLLibrary`, so the index key
    /// excludes `variant`. On a miss (about once per shader) the cold half
    /// computes the `disk_key`, answers from the warm cache when it can and
    /// otherwise queues the build and records the key as pending. A failure
    /// is recorded under the key, so it costs one build and its log lines
    /// however often the key is drawn. Programs register before the first
    /// draw that names them and are never removed, so a missing program is
    /// as final as a rejected one.
    #[inline]
    pub fn resolve_vs_library(&mut self, source: VsSourceView<'_>) -> Resolution<StageLibHandles> {
        match self.libraries.lookup_vs(source) {
            Some(Some(handles)) => return Resolution::Ready(*handles),
            Some(None) => return Resolution::Failed,
            None => {}
        }
        self.resolve_vs_library_miss(source)
    }

    /// The cold half of [`Self::resolve_vs_library`], out of line so a hit pays nothing for it.
    #[cold]
    #[inline(never)]
    fn resolve_vs_library_miss(&mut self, source: VsSourceView<'_>) -> Resolution<StageLibHandles> {
        let mut miss_ns = 0;
        let miss = NanosSetTimer::start(&raw mut miss_ns);
        let begun = self.begin_vs_library(source);
        let resolution = match begun {
            Begun::Bridged(handles) => {
                self.record_vs_library(source, Some(handles));
                Resolution::Ready(handles)
            }
            Begun::Failed => {
                warn!(
                    target: LOG_TARGET,
                    "encoder: VS library {} failed to build, its draws are dropped without another attempt",
                    vs_source_tag(source)
                );
                self.record_vs_library(source, None);
                Resolution::Failed
            }
            Begun::Queued(ticket) | Begun::Pending(ticket) => Resolution::Pending(ticket),
        };
        drop(miss);
        self.perf.compilation_mut().note_miss(miss_ns);
        resolution
    }

    fn record_vs_library(&mut self, source: VsSourceView<'_>, outcome: Option<StageLibHandles>) {
        self.libraries.record_vs(source, outcome);
    }

    /// Cold half of [`Self::resolve_vs_library`]: the index missed.
    ///
    /// Computes the Xxh3 `disk_key` (the only content hash, about once per
    /// shader), bridges the warm-loaded disk-keyed `lib_cache`, and queues
    /// the build otherwise. Every `VsKey` variant of a shader maps to the
    /// same `disk_key`.
    fn begin_vs_library(&mut self, source: VsSourceView<'_>) -> Begun {
        let disk_key = source.disk_key();
        let (kind, program) = match source {
            VsSourceView::Programmable(ProgrammableVsSource { vs_id, .. }) => {
                let Some(program) = self.program_cache.get(vs_id) else {
                    error!(target: LOG_TARGET, "VS {vs_id:#x} missing from program_cache");
                    return Begun::Failed;
                };
                (
                    CachedKind::from_programmable(program.major, false),
                    Some(Arc::clone(program)),
                )
            }
            VsSourceView::FixedFunction(_) => (Some(CachedKind::FfVs), None),
        };
        // A build is addressed by its cache record (`lib_cache` routes it,
        // the stage names its entry point), so a shader with no cache kind
        // is not built; the parser admits no such model today.
        let Some(kind) = kind else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "VS {disk_key:#x}: shader model has no cache kind, not compiled"
            );
            return Begun::Failed;
        };
        let reference = ShaderRecordRef::new(kind, disk_key);
        if let Some(&ticket) = self.pending_libs.get(&reference) {
            return Begun::Pending(ticket);
        }
        if let Some(&handles) = self.lib_cache.get(&reference) {
            return Begun::Bridged(handles);
        }
        let input = match (source, program) {
            (
                VsSourceView::Programmable(ProgrammableVsSource {
                    vs_id,
                    provided_input_mask,
                    clip_plane_count,
                    sampler_kinds,
                    ..
                }),
                Some(program),
            ) => LibraryInput::ProgrammableVs {
                vs_id: *vs_id,
                program,
                provided_input_mask: *provided_input_mask,
                clip_plane_count: *clip_plane_count,
                sampler_kinds: *sampler_kinds,
            },
            (VsSourceView::FixedFunction(FixedVsSource { key, .. }), _) => {
                LibraryInput::FixedFunctionVs { key: key.clone() }
            }
            (VsSourceView::Programmable(_), None) => return Begun::Failed,
        };
        Begun::Queued(self.enqueue_library(input, reference))
    }

    /// Resolve the PS library for a draw.
    ///
    /// Hot path: borrow-probe the source-keyed index. PS MSL depends on
    /// `variant`, so the key folds it in: the fixed-function index nests
    /// `FfPsKey → variant → handles` (borrow the `FfPsKey`, no clone),
    /// the programmable one uses a `(ProgramId, VariantKey)` `Copy` tuple. A miss
    /// takes the same cold half as the vertex stage.
    #[inline]
    pub fn resolve_ps_library(
        &mut self,
        source: PsSourceView<'_>,
        variant: VariantKey,
    ) -> Resolution<StageLibHandles> {
        match self.libraries.lookup_ps(source, variant) {
            Some(Some(handles)) => return Resolution::Ready(*handles),
            Some(None) => return Resolution::Failed,
            None => {}
        }
        self.resolve_ps_library_miss(source, variant)
    }

    /// The cold half of [`Self::resolve_ps_library`], out of line so a hit pays nothing for it.
    #[cold]
    #[inline(never)]
    fn resolve_ps_library_miss(
        &mut self,
        source: PsSourceView<'_>,
        variant: VariantKey,
    ) -> Resolution<StageLibHandles> {
        let mut miss_ns = 0;
        let miss = NanosSetTimer::start(&raw mut miss_ns);
        let begun = self.begin_ps_library(source, variant);
        let resolution = match begun {
            Begun::Bridged(handles) => {
                self.record_ps_library(source, variant, Some(handles));
                Resolution::Ready(handles)
            }
            Begun::Failed => {
                warn!(
                    target: LOG_TARGET,
                    "encoder: PS library {} failed to build, its draws are dropped without another attempt",
                    ps_source_tag(source, variant)
                );
                self.record_ps_library(source, variant, None);
                Resolution::Failed
            }
            Begun::Queued(ticket) | Begun::Pending(ticket) => Resolution::Pending(ticket),
        };
        drop(miss);
        self.perf.compilation_mut().note_miss(miss_ns);
        resolution
    }

    fn record_ps_library(
        &mut self,
        source: PsSourceView<'_>,
        variant: VariantKey,
        outcome: Option<StageLibHandles>,
    ) {
        self.libraries.record_ps(source, variant, outcome);
    }

    /// Cold half of [`Self::resolve_ps_library`]; the `disk_key` folds in `variant`.
    fn begin_ps_library(&mut self, source: PsSourceView<'_>, variant: VariantKey) -> Begun {
        let disk_key = source.disk_key(variant);
        let (kind, program) = match source {
            PsSourceView::Programmable(ProgrammablePsSource { ps_id, .. }) => {
                let Some(program) = self.program_cache.get(ps_id) else {
                    error!(target: LOG_TARGET, "PS {ps_id:#x} missing from program_cache");
                    return Begun::Failed;
                };
                (
                    CachedKind::from_programmable(program.major, true),
                    Some(Arc::clone(program)),
                )
            }
            PsSourceView::FixedFunction(_) => (Some(CachedKind::FfPs), None),
        };
        // See `begin_vs_library`: a library no cache kind owns would outlive
        // its device.
        let Some(kind) = kind else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "PS {disk_key:#x}: shader model has no cache kind, not compiled"
            );
            return Begun::Failed;
        };
        let reference = ShaderRecordRef::new(kind, disk_key);
        if let Some(&ticket) = self.pending_libs.get(&reference) {
            return Begun::Pending(ticket);
        }
        if let Some(&handles) = self.lib_cache.get(&reference) {
            return Begun::Bridged(handles);
        }
        let input = match (source, program) {
            (PsSourceView::Programmable(ProgrammablePsSource { ps_id, .. }), Some(program)) => {
                LibraryInput::ProgrammablePs {
                    ps_id: *ps_id,
                    program,
                    variant,
                }
            }
            (PsSourceView::FixedFunction(FixedPsSource { key, .. }), _) => {
                LibraryInput::FixedFunctionPs {
                    key: key.clone(),
                    variant,
                }
            }
            (PsSourceView::Programmable(_), None) => return Begun::Failed,
        };
        Begun::Queued(self.enqueue_library(input, reference))
    }

    fn enqueue_library(&mut self, input: LibraryInput, reference: ShaderRecordRef) -> JobTicket {
        let job = LibraryJob {
            input,
            reference,
            device: self.device_handle,
            persist: self.cache_persists(),
            cache_path: self.cache_path.clone(),
        };
        let ticket = self.enqueue(CompileJob::Library(job));
        self.pending_libs.insert(reference, ticket);
        ticket
    }

    /// Look up or queue an `MTLRenderPipelineState` for the given pipeline state snapshot.
    ///
    /// A snapshot naming a library still building answers `Ready` with a
    /// placeholder (`defer_pending_libraries`), which the draw binds as it
    /// would a pipeline.
    ///
    /// Translation from D3D9 state to Metal enums happens in
    /// `mtld3d_core::pipeline_state`; the per-field invariant test there
    /// guards against "classified Consumed but value silently dropped".
    pub fn get_or_create_pipeline(
        &mut self,
        snapshot: &PipelineSnapshot,
        vertex_attrs: &[VertexAttrDesc],
        shaders: &ShaderRef<'_>,
    ) -> Resolution<u64> {
        self.perf.bump_pipeline_memo_call();
        // The memo: a draw whose pipeline snapshot equals a recent one
        // returns the cached handle without rebuilding the `PipelineKey`
        // (its D3D→Metal translations) or probing `pipeline_cache`. It also
        // skips the no-color twin's second resolve below. A successful
        // sibling mapping is process-lifetime. Only built primaries are
        // memoised: a pending or failing snapshot goes on to
        // `resolve_pipeline`, whose cache answers pending or failed on the
        // probe. The no-color twin is resolved beside its primary and never
        // recorded, so it takes no entry.
        if let Some(handle) = self.pipeline_memo.lookup(snapshot) {
            self.perf.bump_pipeline_memo_hit();
            return Resolution::Ready(handle);
        }
        // A library still building leaves a null function in the snapshot,
        // which no memoised pipeline has: the draw binds a placeholder.
        if snapshot.vs_fn.is_null() || snapshot.ps_fn.is_null() {
            return self.defer_pending_libraries(snapshot, vertex_attrs, shaders);
        }
        let with_color = match self.resolve_pipeline(snapshot, vertex_attrs, None, |enc| {
            pipeline_identity(&enc.program_cache, shaders)
        }) {
            Resolution::Ready(handle) => handle,
            Resolution::Pending(ticket) => return Resolution::Pending(ticket),
            Resolution::Failed => return Resolution::Failed,
        };
        self.queue_no_color_sibling(snapshot, vertex_attrs, with_color, |enc| {
            pipeline_identity(&enc.program_cache, shaders)
        });
        self.pipeline_memo.record(snapshot, with_color.raw());
        Resolution::Ready(with_color.raw())
    }

    /// Queue the no-colour sibling of a built pipeline whose draws may all write no colour.
    ///
    /// Dual-build for zero-mask draws: queue the matching no-color
    /// variant up-front so pass-finalisation (Rule H) can swap to it
    /// retroactively if every draw in the pass had `mask == 0`.
    /// Rule H keeps color when there is no depth attachment. Its unused
    /// sibling would have no attachments, which Metal validation can reject.
    /// A successful sibling mapping stays valid as long as the pipeline
    /// cache, so a memo miss can reuse it without rebuilding the alternate
    /// snapshot and key. The sibling builds asynchronously and nothing
    /// waits for it: until its mapping lands (at install, or on a memo miss
    /// that finds it built), Rule H keeps the pass's color. A failed
    /// sibling leaves no mapping, and `resolve_pipeline` answers failed
    /// from its cache without another build.
    #[inline]
    fn queue_no_color_sibling(
        &mut self,
        snapshot: &PipelineSnapshot,
        vertex_attrs: &[VertexAttrDesc],
        with_color: MetalHandle<MTLRenderPipelineStateKind>,
        identity: impl FnOnce(&Self) -> PipelineIdentity,
    ) {
        if snapshot.has_depth()
            && snapshot.writes_no_color()
            && snapshot.has_color_output()
            && !self.no_color_pipeline_alt.contains_key(&with_color.raw())
        {
            // No-color twin: same identity except the attach flag (and no
            // render targets 1..3, which Rule H strips together with target
            // 0). Explicit `.clone()` because PipelineSnapshot is not Copy;
            // fires on memo misses until the sibling has a mapping.
            let mut alt = snapshot.clone();
            alt.remove_color_output();
            if let Resolution::Ready(no_color) =
                self.resolve_pipeline(&alt, vertex_attrs, Some(with_color.raw()), identity)
            {
                self.no_color_pipeline_alt
                    .insert(with_color.raw(), no_color);
            }
        }
    }

    /// Bind a placeholder for a draw whose libraries are still building.
    ///
    /// The draw's library resolve left what they wait for
    /// (`note_pending_libraries`); the answer is `Ready` with the
    /// placeholder, which the draw binds as it would a pipeline.
    #[cold]
    #[inline(never)]
    fn defer_pending_libraries(
        &mut self,
        snapshot: &PipelineSnapshot,
        vertex_attrs: &[VertexAttrDesc],
        shaders: &ShaderRef<'_>,
    ) -> Resolution<u64> {
        let Some(libraries) = self.deferred.libraries.take() else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "encoder: a draw's pipeline names no function and no library it waits for \
                 is on record; the draw is dropped"
            );
            return Resolution::Failed;
        };
        let id = self.defer_pipeline(libraries, snapshot, vertex_attrs, shaders);
        Resolution::Ready(id.placeholder())
    }

    /// Remember the libraries the draw being encoded waits for, until its pipeline resolve.
    #[cold]
    pub fn note_pending_libraries(
        &mut self,
        vs: LibrarySlot<MetalHandle<MTLFunctionKind>>,
        ps: LibrarySlot<MetalHandle<MTLFunctionKind>>,
    ) {
        debug_assert!(
            self.deferred.libraries.is_none(),
            "the previous draw's pending libraries were never taken"
        );
        self.deferred.libraries = Some(DeferredState::Libraries { vs, ps });
    }

    /// The pipeline for `snapshot`, built, failed, or queued now under a new ticket.
    ///
    /// `identity` names the job's shaders; it runs only when the pipeline
    /// has to be queued, since it hashes the sources.
    fn resolve_pipeline(
        &mut self,
        snapshot: &PipelineSnapshot,
        vertex_attrs: &[VertexAttrDesc],
        sibling_of: Option<u64>,
        identity: impl FnOnce(&Self) -> PipelineIdentity,
    ) -> Resolution<MetalHandle<MTLRenderPipelineStateKind>> {
        let key = pipeline_state::key_from_snapshot(snapshot, vertex_attrs);
        match self.pipeline_cache.lookup(&key) {
            BuildLookup::Ready(handle) => return Resolution::Ready(handle),
            BuildLookup::Failed => return Resolution::Failed,
            BuildLookup::Unknown => {}
        }
        if let Some(&ticket) = self.pending_pipelines.get(&key) {
            return Resolution::Pending(ticket);
        }
        let mut miss_ns = 0;
        let miss = NanosSetTimer::start(&raw mut miss_ns);
        let job = PipelineJob {
            snapshot: snapshot.clone(),
            vertex_attrs: vertex_attrs.to_vec(),
            identity: identity(self),
            sibling_of,
            device: self.device_handle,
            persist: self.cache_persists(),
            cache_path: self.cache_path.clone(),
        };
        let ticket = self.enqueue(CompileJob::Pipeline(Box::new(job)));
        self.pending_pipelines.insert(key, ticket);
        drop(miss);
        self.perf.compilation_mut().note_miss(miss_ns);
        Resolution::Pending(ticket)
    }

    /// Whether a build queued now appends its record to the shader cache.
    ///
    /// Only after prewarm validated the file, and never once a write has
    /// failed or the cache is off.
    const fn cache_persists(&self) -> bool {
        self.flags.contains(FrameEncoderFlags::CACHE_READY)
            && !self.flags.contains(FrameEncoderFlags::CACHE_DISABLED)
    }

    fn enqueue(&mut self, job: CompileJob) -> JobTicket {
        let ticket = self.compile_tickets.issue();
        let enqueued_tsc = rdtsc();
        self.compile_in_flight.insert(ticket, enqueued_tsc);
        self.compile_queue
            .push(ticket, QueuedJob { job, enqueued_tsc });
        let pending = self.compile_in_flight.len();
        self.perf.compilation_mut().note_pending(pending);
        ticket
    }

    /// Install every build the workers have finished, without waiting.
    ///
    /// Called at `begin_frame` and by a draw whose probe found a build in
    /// flight, before it decides, so a finished build serves the next draw
    /// that needs it and a draw whose builds are done never pays for the
    /// check. Installing is bookkeeping only; the slow work happened on the
    /// worker.
    #[inline]
    pub fn drain_compile_results(&mut self) {
        if !self.compile_in_flight.is_empty() {
            self.drain_compile_results_pending();
        }
    }

    /// Warn once when a build has been in flight for longer than any compile takes.
    ///
    /// Called at `begin_frame`, and costs nothing while no build is in
    /// flight. A compiler service that hangs would otherwise leave the draws
    /// that need its build out of every frame with only the one info line
    /// that announced the first skip.
    pub fn check_stalled_compiles(&self) {
        let Some(&oldest) = self.compile_in_flight.values().min() else {
            return;
        };
        // Calibration runs during startup. Its absence cannot prove a five-second stall.
        let Ok(Some(hz)) = self.clock.get() else {
            return;
        };
        if rdtsc().saturating_sub(oldest) > hz.saturating_mul(STALLED_BUILD_SECS) {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "encoder: a shader or pipeline build has been in flight for over \
                 {STALLED_BUILD_SECS} s; the draws that need it are left out or wait \
                 until it lands"
            );
        }
    }

    #[cold]
    #[inline(never)]
    fn drain_compile_results_pending(&mut self) {
        while let Ok(result) = self.compile_results.try_recv() {
            self.install_compile(result, false);
        }
    }

    /// Whether a draw whose build is in flight is left out of this frame.
    ///
    /// Only under `shader.asyncCompile`, never while an occlusion query
    /// counts, and only when [`Self::targets_rebuilt`] holds for the bound
    /// targets and the depth and stencil planes in `planes`, the ones the
    /// draw tests or writes.
    /// Reached only from a pending resolve, so none of it costs a draw whose
    /// builds are done. A skip is counted under `cause` and logged
    /// once; the caller drops the draw.
    ///
    /// The occlusion guard keeps a counted draw in its count. A depth-only
    /// draw left out before the query begins (a depth prepass) still makes
    /// the counted draws after it pass depth tests they would have failed,
    /// so that frame's count is high, never low: the application sees the
    /// object as more visible for one frame.
    pub fn skip_pending_draw(&mut self, planes: ClearPlanes, cause: SkipCause) -> bool {
        if !self.flags.contains(FrameEncoderFlags::ASYNC_COMPILE)
            || self.visibility.active_count() != 0
            || !self.targets_rebuilt(planes)
        {
            return false;
        }
        mtld3d_shared::log_once_info!(
            target: LOG_TARGET,
            "encoder: leaving draws out of their frame while their shader or pipeline builds \
             (shader.asyncCompile); they appear once the build lands"
        );
        self.compile_stats.record_skipped_draw(cause);
        self.perf.compilation_mut().note_skipped_draw(cause);
        true
    }

    /// Whether everything a draw into the bound targets lands in is rebuilt every frame.
    ///
    /// Each colour target the pass attaches, and the depth and stencil
    /// planes named in `planes`, has to be rebuilt every frame and read only
    /// by work that is rebuilt every frame too. A colour target is rebuilt
    /// when it is the back buffer under the discard swap effect, which
    /// starts every frame undefined, or when a whole clear reached it in
    /// this frame and the one before; a depth or stencil plane only by the
    /// clears. It is read into kept content when one of the last
    /// `FEED_MEMORY_FRAMES` copied out of it with a `StretchRect` into a
    /// target that is not rebuilt, or sampled it in a pass whose own targets
    /// are not rebuilt ([`Self::note_frame_reads`]). A read-back to system
    /// memory is not such a read ([`Self::note_copy_source`] says why).
    ///
    /// Not covered: the first frame such a kept read happens in. Its marks
    /// are made when the frame is submitted, so a draw left out of a scratch
    /// target in that frame is missing from what the read makes.
    fn targets_rebuilt(&self, planes: ClearPlanes) -> bool {
        let history = &self.cleared_targets;
        let mut color = [false; 4];
        let mut count = 0;
        for (slot, (texture, subresource)) in color
            .iter_mut()
            .zip(self.pass_state.attached_color_targets())
        {
            *slot = (self.pass_state.is_discarded_back_buffer(texture)
                || history.regenerated(texture, subresource, ClearPlanes::COLOR))
                && !history.feeds_persistent(texture);
            count += 1;
        }
        let depth_texture = self.pass_state.current_depth_texture();
        let depth_level = self.pass_state.current_depth_level();
        let plane_rebuilt = |plane| {
            history.regenerated(depth_texture, depth_level, plane)
                && !history.feeds_persistent(depth_texture)
        };
        let depth = planes
            .contains(ClearPlanes::DEPTH)
            .then(|| plane_rebuilt(ClearPlanes::DEPTH));
        let stencil = planes
            .contains(ClearPlanes::STENCIL)
            .then(|| plane_rebuilt(ClearPlanes::STENCIL));
        may_skip_draw(&color[..count], depth, stencil)
    }

    /// Mark the textures the passes of this submission read into kept targets.
    ///
    /// Called once per submission, after its last pass closed and before
    /// any pass rule removes or merges a pass, so the recorded bind-to-pass
    /// indices still name the passes they were recorded against. The pass
    /// state records every texture bind with its pass while
    /// `shader.asyncCompile` is on (one push per bind command, never per
    /// draw); `mtld3d_core::async_compile::mark_kept_reads` judges them.
    /// A frame's marks are made at its end, so a kept read protects the
    /// frames after the one it first happens in.
    pub fn note_frame_reads(&mut self) {
        mark_kept_reads(&self.pass_state, &mut self.cleared_targets);
        self.pass_state.clear_pass_reads();
    }

    /// Account a `StretchRect` from `copy.src` into `copy.dst`.
    ///
    /// A copy covering a whole colour target rebuilds it as a clear does, so
    /// it counts toward the target's two-frame streak. The source is marked
    /// as feeding kept content unless the destination is itself rebuilt
    /// every frame and read by nothing kept, since only then is a draw
    /// missing from the source gone again the next frame. A no-op unless
    /// `shader.asyncCompile` is on.
    pub fn note_stretch_copy(&mut self, copy: &StretchCopyTargets) {
        if !self.flags.contains(FrameEncoderFlags::ASYNC_COMPILE) {
            return;
        }
        let dst = self.pass_state.identity_of(copy.dst);
        if copy.whole_color_dst {
            self.cleared_targets
                .record(dst, copy.dst_subresource, ClearPlanes::COLOR);
        }
        let dst_rebuilt = (self.pass_state.is_discarded_back_buffer(dst)
            || self
                .cleared_targets
                .regenerated(dst, copy.dst_subresource, ClearPlanes::COLOR))
            && !self.cleared_targets.feeds_persistent(dst);
        if !dst_rebuilt {
            self.note_copy_source(copy.src);
        }
    }

    /// Mark `texture` as copied into content the application may keep.
    ///
    /// For the source of a `StretchRect` into a kept target. A read-back to
    /// system memory marks nothing: the mark only protects frames after the
    /// read, and a read-back repeated every frame hands the application a
    /// fresh copy each time, so a draw missing from one is missing from one
    /// frame's copy only, while marking would keep every draw into a target
    /// the application reads back each frame (a probe, a picking buffer)
    /// from ever being left out. A one-off read-back, a screenshot, sees the
    /// frame as it was drawn, skipped draws included, which is the residual
    /// of the first frame of any read.
    fn note_copy_source(&mut self, texture: MetalHandle<MTLTextureKind>) {
        if self.flags.contains(FrameEncoderFlags::ASYNC_COMPILE) {
            let identity = self.pass_state.identity_of(texture);
            self.cleared_targets.mark_feeds_persistent(identity);
        }
    }

    /// Block until the builds behind `tickets` are installed, doing the work where it can.
    ///
    /// Each queued job is moved to the urgent lane; one no worker has
    /// started yet is taken back and built on this thread, since the
    /// encoder would only sit idle waiting for it. A job a worker already
    /// runs is waited for, installing whatever else finishes meanwhile.
    pub fn wait_for_compiles(&mut self, tickets: &[JobTicket]) {
        let mut wait_ns = 0;
        let timer = NanosSetTimer::start(&raw mut wait_ns);
        let stolen = self.wait_until_installed(tickets, false);
        drop(timer);
        self.perf
            .compilation_mut()
            .note_urgent_wait(wait_ns, stolen);
    }

    /// The body of [`Self::wait_for_compiles`]; answers how many jobs this thread built itself.
    ///
    /// With `share`, the oldest urgent jobs, one per idle worker, are left
    /// to those workers rather than taken back: a submission waiting for
    /// many builds then has them built side by side. A draw waiting for its
    /// own builds takes them back first, whichever workers are idle.
    fn wait_until_installed(&mut self, tickets: &[JobTicket], share: bool) -> u64 {
        let mut stolen = 0u64;
        for &ticket in tickets {
            if self.compile_in_flight.contains_key(&ticket) {
                self.compile_queue.promote(ticket);
            }
        }
        while tickets
            .iter()
            .any(|ticket| self.compile_in_flight.contains_key(ticket))
        {
            let unstarted = tickets
                .iter()
                .find_map(|&ticket| {
                    self.compile_queue
                        .steal(ticket, share)
                        .map(|job| (ticket, job))
                })
                .or_else(|| self.compile_queue.steal_urgent(share));
            if let Some((ticket, job)) = unstarted {
                stolen += 1;
                let result = run_job(ticket, job, false, &self.bodies);
                self.install_compile(result, tickets.contains(&ticket));
                continue;
            }
            if let Ok(result) = self.compile_results.recv() {
                let waited = tickets.contains(&result.ticket);
                self.install_compile(result, waited);
            } else {
                self.abandon_lost_builds();
                break;
            }
        }
        stolen
    }

    /// Wait until no build is in flight, before a `Reset` or teardown touches the caches.
    ///
    /// `cancel_unstarted` drops the jobs no worker has started instead of
    /// building them, for a teardown whose caches no draw will read again;
    /// a `Reset` keeps its caches, so it builds them. A job a worker runs
    /// is always waited for, since its handles have to reach the cache that
    /// destroys them.
    pub fn finish_compiles(&mut self, cancel_unstarted: bool) {
        while !self.compile_in_flight.is_empty() {
            if let Some((ticket, job)) = self.compile_queue.take_any() {
                if cancel_unstarted {
                    self.compile_in_flight.remove(&ticket);
                } else {
                    let result = run_job(ticket, job, false, &self.bodies);
                    self.install_compile(result, true);
                }
                continue;
            }
            if let Ok(result) = self.compile_results.recv() {
                self.install_compile(result, false);
            } else {
                self.abandon_lost_builds();
            }
        }
    }

    /// Forget the builds lost with every compile worker, and build on the encoder from now on.
    ///
    /// The result channel only closes once no worker is left, so a job one
    /// of them had taken will never report. Its keys leave the pending maps,
    /// so they are unknown again rather than pending for good, and the skip
    /// is turned off, so the next draw that needs one queues it afresh and
    /// waits for it; with no worker to take it, that wait builds it inline
    /// on the encoder thread.
    #[cold]
    fn abandon_lost_builds(&mut self) {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "encoder: every compile worker is gone with {} build(s) in flight; \
             building on the encoder thread from now on",
            self.compile_in_flight.len()
        );
        self.compile_in_flight.clear();
        self.pending_libs.clear();
        self.pending_pipelines.clear();
        self.flags.remove(FrameEncoderFlags::ASYNC_COMPILE);
    }

    /// Record one finished build: index, owning cache, counters, and the cache latch.
    fn install_compile(&mut self, result: CompileResult, waited: bool) {
        let CompileResult {
            ticket,
            enqueued_tsc,
            on_worker,
            outcome,
        } = result;
        self.compile_in_flight.remove(&ticket);
        self.perf
            .compilation_mut()
            .note_install(enqueued_tsc, rdtsc());
        match outcome {
            Outcome::Library(outcome) => {
                if on_worker && !waited && matches!(outcome.origin, LibraryOrigin::Compiled) {
                    self.compile_stats.record_async_compile();
                }
                let function = outcome.handles.map(|handles| handles.func);
                self.install_library(*outcome);
                if !self.deferred.pipelines.is_empty() {
                    self.advance_deferred(|deferred| deferred.on_library(ticket, function));
                }
            }
            Outcome::Pipeline(outcome) => {
                let pipeline = outcome.handle;
                self.install_pipeline(*outcome);
                if !self.deferred.pipelines.is_empty() {
                    self.advance_deferred(|deferred| deferred.on_pipeline(ticket, pipeline));
                }
            }
        }
    }

    /// Bind a placeholder for a draw whose builds are pending, and answer the id it names.
    ///
    /// For a draw that may not be left out of its frame: it is encoded
    /// with the placeholder in place of its pipeline, and the submission
    /// waits for its builds and binds the real pipeline
    /// ([`Self::resolve_deferred_draws`]). The jobs it waits for move to
    /// the urgent lane now, so the workers start them ahead of the builds
    /// nothing waits for. `state` names what is still building;
    /// `snapshot` is the draw's pipeline snapshot, whose functions are
    /// filled in as the libraries land.
    #[cold]
    #[inline(never)]
    pub fn defer_pipeline(
        &mut self,
        state: DeferredState<MetalHandle<MTLFunctionKind>, MetalHandle<MTLRenderPipelineStateKind>>,
        snapshot: &PipelineSnapshot,
        vertex_attrs: &[VertexAttrDesc],
        shaders: &ShaderRef<'_>,
    ) -> DeferredPipelineId {
        let queue = &self.compile_queue;
        let program_cache = &self.program_cache;
        let promote = |ticket: &JobTicket| {
            queue.promote(*ticket);
        };
        match &state {
            DeferredState::Libraries { vs, ps } => {
                for slot in [vs, ps] {
                    if let LibrarySlot::Pending(ticket) = slot {
                        promote(ticket);
                    }
                }
            }
            DeferredState::Pipeline(ticket) => promote(ticket),
            DeferredState::Ready(_) | DeferredState::Failed => {}
        }
        let id = self.deferred.pipelines.defer(
            state,
            |template| template.snapshot == *snapshot && template.vertex_attrs == vertex_attrs,
            || DeferredTemplate {
                snapshot: snapshot.clone(),
                vertex_attrs: vertex_attrs.to_vec(),
                identity: pipeline_identity(program_cache, shaders),
            },
        );
        self.perf.compilation_mut().note_deferred_draw();
        id
    }

    /// Feed one landed build to the deferred draws and queue the pipelines it completes.
    ///
    /// `land` records the outcome. A record whose two libraries are now in
    /// gets its functions and resolves its pipeline: built, failed, or
    /// queued, in which case the job goes to the urgent lane at once, so a
    /// submission waiting on the libraries has its pipelines building
    /// before it waits on them.
    #[cold]
    #[inline(never)]
    fn advance_deferred(
        &mut self,
        land: impl FnOnce(
            &mut DeferredPipelines<
                MetalHandle<MTLFunctionKind>,
                MetalHandle<MTLRenderPipelineStateKind>,
                DeferredTemplate,
            >,
        ),
    ) {
        let mut deferred = core::mem::take(&mut self.deferred.pipelines);
        land(&mut deferred);
        deferred.advance(|template, vs, ps| {
            template.snapshot.vs_fn = vs;
            template.snapshot.ps_fn = ps;
            self.resolve_recorded_pipeline(template)
        });
        self.deferred.pipelines = deferred;
    }

    /// Resolve the pipeline of a deferred draw whose functions are both known.
    ///
    /// A pipeline queued here goes to the urgent lane at once, since the
    /// submission waits for it.
    fn resolve_recorded_pipeline(
        &mut self,
        template: &DeferredTemplate,
    ) -> DeferredState<MetalHandle<MTLFunctionKind>, MetalHandle<MTLRenderPipelineStateKind>> {
        let identity = &template.identity;
        match self.resolve_pipeline(&template.snapshot, &template.vertex_attrs, None, |_| {
            identity.copied()
        }) {
            Resolution::Ready(pipeline) => DeferredState::Ready(pipeline),
            Resolution::Pending(ticket) => {
                self.compile_queue.promote(ticket);
                DeferredState::Pipeline(ticket)
            }
            Resolution::Failed => DeferredState::Failed,
        }
    }

    /// Rebuild the pipelines lost with every compile worker, on this thread; fail the rest.
    ///
    /// Every worker is gone, and the pending maps forgot the builds they
    /// had taken (`abandon_lost_builds`). A record whose pipeline was lost
    /// has its template and both functions, so it resolves its pipeline
    /// again, which queues a job no worker takes and the wait that follows
    /// builds inline. A record whose library was lost fails: the draw's
    /// sources are gone with its frame's scratch. `retried` fails every lost
    /// record, so a build lost a second time cannot loop.
    #[cold]
    #[inline(never)]
    fn retry_lost_builds(&mut self, lost: &[JobTicket], retried: bool) {
        let mut deferred = core::mem::take(&mut self.deferred.pipelines);
        deferred.retry_lost(lost, |template| {
            if retried {
                DeferredState::Failed
            } else {
                self.resolve_recorded_pipeline(template)
            }
        });
        self.deferred.pipelines = deferred;
    }

    /// Wait for the builds this submission's placeholders name, and bind the real pipelines.
    ///
    /// Called once per submission, after its last pass closed and before
    /// anything reads the commands: the debug replay of the draw states
    /// and every pass rule see real handles only. The wait installs each
    /// library as it lands, which queues the pipelines it completes, so
    /// the stall is the slowest library plus the slowest pipeline rather
    /// than their sum over the deferred draws. A draw whose library or
    /// pipeline failed is removed with its placeholder. A pipeline that
    /// built queues its no-colour sibling, which nothing waits for, as a
    /// draw that found it built does. No record survives the call.
    #[inline]
    pub fn resolve_deferred_draws(&mut self) {
        if !self.deferred.pipelines.is_empty() {
            self.resolve_deferred_draws_pending();
        }
    }

    /// The body of [`Self::resolve_deferred_draws`], out of line for the submissions with none.
    #[cold]
    #[inline(never)]
    fn resolve_deferred_draws_pending(&mut self) {
        let mut wait_ns = 0;
        let timer = NanosSetTimer::start(&raw mut wait_ns);
        let mut stolen = 0;
        let mut retried = false;
        loop {
            let tickets = self.deferred.pipelines.pending_tickets();
            if tickets.is_empty() {
                break;
            }
            stolen += self.wait_until_installed(&tickets, true);
            // The wait returns once none of `tickets` is in flight, or when
            // every worker is gone; a ticket a record still names then went
            // with the workers and can never land.
            let lost: Vec<JobTicket> = self
                .deferred
                .pipelines
                .pending_tickets()
                .into_iter()
                .filter(|ticket| tickets.contains(ticket))
                .collect();
            if !lost.is_empty() {
                self.retry_lost_builds(&lost, retried);
                retried = true;
            }
        }
        drop(timer);
        self.perf
            .compilation_mut()
            .note_urgent_wait(wait_ns, stolen);
        let deferred = core::mem::take(&mut self.deferred.pipelines);
        deferred.for_each_ready(|template, pipeline| {
            let identity = &template.identity;
            self.queue_no_color_sibling(
                &template.snapshot,
                &template.vertex_attrs,
                pipeline,
                |_| identity.copied(),
            );
        });
        let removed = self
            .pass_state
            .resolve_pending_pipelines(|id| deferred.answer(id));
        if removed != 0 {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "draw dropped: its library or pipeline failed to build after the draw was \
                 encoded, so the submission removed it"
            );
        }
        let mut deferred = deferred;
        deferred.clear();
        self.deferred.pipelines = deferred;
    }

    fn install_library(&mut self, outcome: LibraryOutcome) {
        let LibraryOutcome {
            input,
            reference,
            handles,
            origin,
            body,
            emitted,
            bucket,
            elapsed,
            total_ns,
            emit_ns,
            persist_ns,
            native,
            persist_error,
        } = outcome;
        if let Some(error) = persist_error {
            self.disable_cache_after_write_failure(&error);
        }
        let stage = input.stage();
        let shader_stage = reference.kind().shader_stage();
        if let Some(handles) = handles {
            self.lib_cache.insert(reference, handles);
        }
        match (&origin, bucket) {
            (LibraryOrigin::Compiled, Some(bucket)) => {
                self.compile_stats.record(bucket, &shader_stage, elapsed);
            }
            (LibraryOrigin::Shared, Some(bucket)) => {
                self.compile_stats.record_shared(bucket, &shader_stage);
            }
            (LibraryOrigin::Failed | LibraryOrigin::SharedFailure, _) => {
                let body = body.map_or_else(String::new, |id| {
                    format!(" (body {})", id.label(&shader_stage))
                });
                warn!(
                    target: LOG_TARGET,
                    "encoder: {stage} library {}{body} failed to build, its draws are dropped \
                     without another attempt",
                    reference_tag(reference)
                );
            }
            (LibraryOrigin::Compiled | LibraryOrigin::Shared, None) => {}
        }
        let device = self.device_handle.raw();
        let seq = self.current_submit_seq;
        let shader = PairShaderId {
            is_programmable: input.is_programmable(),
            hash: reference.key(),
        };
        let identity = || CompileIdentity::Shader {
            device,
            stage,
            shader,
        };
        let (total_kind, emit_kind) = if input.is_vertex() {
            (CompileKind::ShaderVs, CompileKind::EmitVs)
        } else {
            (CompileKind::ShaderPs, CompileKind::EmitPs)
        };
        let success = handles.is_some();
        let cache_disabled = self.flags.contains(FrameEncoderFlags::CACHE_DISABLED);
        let perf = self.perf.compilation_mut();
        // A key served by another key's build, or by its failure, compiled
        // nothing: only its emission is a cost of its own.
        if matches!(origin, LibraryOrigin::Compiled | LibraryOrigin::Failed) {
            perf.record(total_kind, total_ns, success, seq, identity);
            perf.shader_parts(&native, success, seq, identity);
        }
        perf.record(emit_kind, emit_ns, emitted, seq, identity);
        if persist_ns != 0 {
            perf.record(
                CompileKind::CacheWrite,
                persist_ns,
                !cache_disabled,
                seq,
                identity,
            );
        }
        self.pending_libs.remove(&reference);
        match input {
            LibraryInput::FixedFunctionVs { key } => self.libraries.record_ff_vs(key, handles),
            LibraryInput::ProgrammableVs {
                vs_id,
                provided_input_mask,
                clip_plane_count,
                sampler_kinds,
                ..
            } => self.libraries.record_programmable_vs(
                (vs_id, provided_input_mask, clip_plane_count, sampler_kinds),
                handles,
            ),
            LibraryInput::FixedFunctionPs { key, variant } => {
                self.libraries.record_ff_ps(key, variant, handles);
            }
            LibraryInput::ProgrammablePs { ps_id, variant, .. } => {
                self.libraries
                    .record_programmable_ps(ps_id, variant, handles);
            }
        }
    }

    fn install_pipeline(&mut self, outcome: PipelineOutcome) {
        let PipelineOutcome {
            key,
            snapshot,
            vs,
            ps,
            sibling_of,
            handle,
            total_ns,
            persist_ns,
            native,
            persist_error,
        } = outcome;
        if let Some(error) = persist_error {
            self.disable_cache_after_write_failure(&error);
        }
        let success = handle.is_some();
        let sibling = sibling_of.is_some();
        let device = self.device_handle.raw();
        let seq = self.current_submit_seq;
        let cache_disabled = self.flags.contains(FrameEncoderFlags::CACHE_DISABLED);
        let identity = || CompileIdentity::Pipeline {
            device,
            vs,
            ps,
            snapshot: Box::new(snapshot.clone()),
            sibling,
        };
        let perf = self.perf.compilation_mut();
        perf.record(
            if sibling {
                CompileKind::Sibling
            } else {
                CompileKind::Pipeline
            },
            total_ns,
            success,
            seq,
            identity,
        );
        perf.record(
            CompileKind::PipelinePreparation,
            native.preparation_ns,
            success || native.build_ns != 0,
            seq,
            identity,
        );
        if native.build_ns != 0 {
            perf.record(
                CompileKind::PipelineBuild,
                native.build_ns,
                success,
                seq,
                identity,
            );
        }
        if persist_ns != 0 {
            perf.record(
                CompileKind::PipelineCacheWrite,
                persist_ns,
                !cache_disabled,
                seq,
                identity,
            );
        }
        if let Some(handle) = handle {
            self.compile_stats.record_pipeline();
            if let Some(primary) = sibling_of {
                self.no_color_pipeline_alt.insert(primary, handle);
            }
        } else {
            error!(target: LOG_TARGET, "encoder: CreateRenderPipeline failed");
            let consequence = if sibling {
                "its passes keep their color attachment"
            } else {
                "its draws are dropped"
            };
            warn!(
                target: LOG_TARGET,
                "encoder: render pipeline (VS {}, PS {}, sibling={sibling}) failed to build, {consequence} without another attempt",
                vs.tag(),
                ps.tag()
            );
        }
        self.pending_pipelines.remove(&key);
        self.pipeline_cache.record(key, handle);
    }

    /// Latch the shader cache off after a worker's append failed.
    fn disable_cache_after_write_failure(&mut self, error: &std::io::Error) {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "shader_cache: write mtld3d_shaders.bin failed, cache disabled: {error}"
        );
        self.flags.insert(FrameEncoderFlags::CACHE_DISABLED);
    }

    /// Remember that the colour targets the next pass attaches were cleared whole.
    pub fn note_color_targets_cleared(&mut self) {
        for (texture, subresource) in self.pass_state.attached_color_targets() {
            self.cleared_targets
                .record(texture, subresource, ClearPlanes::COLOR);
        }
    }

    /// Remember that `planes` of the bound depth-stencil attachment were cleared whole.
    pub fn note_depth_stencil_cleared(&mut self, planes: ClearPlanes) {
        self.cleared_targets.record(
            self.pass_state.current_depth_texture(),
            self.pass_state.current_depth_level(),
            planes,
        );
    }
}

/// `prog 0x…` / `ff 0x…` for a vertex-shader source, keyed as its library is.
fn vs_source_tag(source: VsSourceView<'_>) -> String {
    PairShaderId {
        is_programmable: matches!(source, VsSourceView::Programmable(_)),
        hash: source.disk_key(),
    }
    .tag()
}

/// `prog 0x…` / `ff 0x…` for a pixel-shader source and variant, keyed as its library is.
fn ps_source_tag(source: PsSourceView<'_>, variant: VariantKey) -> String {
    PairShaderId {
        is_programmable: matches!(source, PsSourceView::Programmable(_)),
        hash: source.disk_key(variant),
    }
    .tag()
}

/// The shader identities a pipeline built for `shaders` records.
///
/// Computes the two `disk_key` hashes, so it runs only when a pipeline has
/// to be built or a draw is deferred, never on a pipeline cache hit.
fn pipeline_identity(
    program_cache: &FxHashMap<ProgramId, Arc<DxsoProgram>>,
    shaders: &ShaderRef<'_>,
) -> PipelineIdentity {
    PipelineIdentity {
        shader_refs: pipeline_shader_refs(program_cache, shaders),
        vs: PairShaderId {
            is_programmable: matches!(shaders.vs, VsSourceView::Programmable(_)),
            hash: shaders.vs.disk_key(),
        },
        ps: PairShaderId {
            is_programmable: matches!(shaders.ps, PsSourceView::Programmable(_)),
            hash: shaders.ps.disk_key(shaders.variant),
        },
    }
}

fn pipeline_shader_refs(
    program_cache: &FxHashMap<ProgramId, Arc<DxsoProgram>>,
    shaders: &ShaderRef<'_>,
) -> Option<(ShaderRecordRef, ShaderRecordRef)> {
    let vs_kind = match shaders.vs {
        VsSourceView::FixedFunction(_) => CachedKind::FfVs,
        VsSourceView::Programmable(ProgrammableVsSource { vs_id, .. }) => {
            let major = program_cache.get(vs_id)?.major;
            CachedKind::from_programmable(major, false)?
        }
    };
    let ps_kind = match shaders.ps {
        PsSourceView::FixedFunction(_) => CachedKind::FfPs,
        PsSourceView::Programmable(ProgrammablePsSource { ps_id, .. }) => {
            let major = program_cache.get(ps_id)?.major;
            CachedKind::from_programmable(major, true)?
        }
    };
    Some((
        ShaderRecordRef::new(vs_kind, shaders.vs.disk_key()),
        ShaderRecordRef::new(ps_kind, shaders.ps.disk_key(shaders.variant)),
    ))
}
