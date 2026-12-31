//! Shader and render-pipeline cache prewarm thread.
//!
//! Spawned once at `CreateDevice`, reads `mtld3d_shaders.bin` at the path
//! the API side resolved (`shaderCache.dir`, or beside the host executable),
//! emits every shader record, recreates a library per distinct body however
//! many records emit it, and every render pipeline, and ships the resulting
//! device-local handles to the encoder over a dedicated one-shot completion
//! channel. The encoder blocks on that channel before draining any
//! `EncoderMessage`, so live miss-compiles cannot duplicate prewarm work.

use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::Receiver,
    },
    time::{Duration, Instant},
};

use log::{error, info};
use mtld3d_core::{
    async_compile::bodies::{BodyTable, LibraryOrigin},
    perf::compilation::{Identity as CompileIdentity, Kind as CompileKind},
    pipeline_state,
    shader_cache::{self, CacheEntry, CacheLoad, CacheRecords, ShaderRecordRef},
    shader_compile_stats::{Snapshot, format_summary},
    shader_emit::{Emitted, ShaderEmitter, ShaderLanguage, ShaderProgram, fallback::PairPipeline},
    shader_key::input::ShaderInput,
    shader_prewarm::PrewarmHandle,
    startup_work,
};
use mtld3d_shared::{
    MetalHandle,
    mtl_handle::{MTLDeviceKind, MTLRenderPipelineStateKind},
    perf::NanosSetTimer,
    shader_create::ShaderStage,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    LOG_TARGET,
    encoder::{StageLibHandles, WarmCache, library_count},
    shader_build::{self, LibraryRequest, PipelineRequest, StageMsl, record_identity},
};

/// Start prewarm for one device and return its startup barrier.
///
/// Every device owns its libraries and pipelines. The worker's result reaches
/// the encoder before frames, and an unavailable worker disables cache writes.
pub fn spawn(
    device_handle: MetalHandle<MTLDeviceKind>,
    shader_cache: bool,
    language: ShaderLanguage,
    cache_path: Option<std::path::PathBuf>,
) -> (PrewarmHandle, Receiver<Option<WarmCache>>) {
    PrewarmHandle::spawn(move |stop| run(device_handle, stop, shader_cache, language, cache_path))
}

/// The pre-warm body; `shader_cache` and `language` are `shaderCache.enable` and `shader.language`.
fn run(
    device_handle: MetalHandle<MTLDeviceKind>,
    stop: &AtomicBool,
    shader_cache: bool,
    language: ShaderLanguage,
    cache_path: Option<std::path::PathBuf>,
) -> Option<WarmCache> {
    if !shader_cache {
        info!(
            target: LOG_TARGET,
            "shader_cache: shaderCache.enable = false, skipping pre-warm"
        );
        return Some(WarmCache::empty());
    }
    let started = Instant::now();

    // The API side logged why there is no path when it resolved it.
    let Some(path) = cache_path else {
        return Some(WarmCache::empty());
    };

    let records = match shader_cache::load(&path) {
        Ok(CacheLoad::Missing) => {
            return Some(WarmCache::empty());
        }
        Ok(CacheLoad::InvalidatedVersion(header)) => {
            info!(
                target: LOG_TARGET,
                "shader_cache: cache format {} is stale, wiped mtld3d_shaders.bin",
                header.format_version,
            );
            return Some(WarmCache::empty());
        }
        Ok(CacheLoad::InvalidatedWrongMagic) => {
            info!(
                target: LOG_TARGET,
                "shader_cache: wrong magic in mtld3d_shaders.bin, wiped"
            );
            return Some(WarmCache::empty());
        }
        Ok(CacheLoad::Current(records)) => records,
        Err(e) => {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "shader_cache: opening {} failed, cache disabled: {e}",
                path.display()
            );
            return None;
        }
    };

    let warmed = warm(device_handle, &records, stop, language, emit);

    if records.needs_compaction && !stop.load(Ordering::Acquire) {
        rewrite_as_bundle(&path);
    }

    if warmed.built.library_count() > 0 {
        info!(target: LOG_TARGET, "{}", warmed.summary());
    }
    let Warmed {
        cache, emission, ..
    } = warmed;
    info!(
        target: LOG_TARGET,
        "shader_cache: pre-warmed {} render pipelines, {} no-color mappings; \
         startup {:.3}s, {:.3}s of it emitting shaders, cancelled={}",
        cache.pipelines.len(),
        cache.no_color_siblings.len(),
        started.elapsed().as_secs_f64(),
        emission.as_secs_f64(),
        stop.load(Ordering::Acquire),
    );
    Some(cache)
}

/// What a pre-warm built, and what the log says of it.
struct Warmed {
    cache: WarmCache,
    built: Snapshot,
    /// How long emitting the records took.
    emission: Duration,
}

impl Warmed {
    fn summary(&self) -> String {
        let routes = &self.cache.libraries;
        format_summary(
            &self.built,
            "pre-warmed",
            u32::try_from(routes.len()).unwrap_or(u32::MAX),
            library_count(routes.iter().map(|(_, handles)| handles)),
        )
    }
}

/// Build the libraries and pipelines of `records`; `emit` makes the code of one record.
fn warm(
    device_handle: MetalHandle<MTLDeviceKind>,
    records: &CacheRecords,
    stop: &AtomicBool,
    language: ShaderLanguage,
    emit: impl Fn(&mut ShaderEmitter, &CacheEntry) -> Emission + Sync,
) -> Warmed {
    let mut compilation = mtld3d_core::perf::compilation::CompilationPerf::new();
    let mut warmed = WarmedLibraries::new();

    let emission_started = Instant::now();
    let emitted = startup_work::map_with(
        &records.shaders,
        stop,
        || ShaderEmitter::new(language),
        emit,
    );
    let emission = emission_started.elapsed();
    let ready_shaders = keep_emitted(device_handle, &records.shaders, emitted, &mut compilation);
    let order = BuildOrder::of(&ready_shaders);
    // Native calls share only the device, the body table and immutable
    // code; all admitted calls finish before PSO work.
    let build =
        |&index: &usize| build_library(device_handle, &ready_shaders[index], &warmed.bodies);
    let mut built_libraries: Vec<(usize, LibraryBuild)> =
        startup_work::map(&order.first, stop, build)
            .into_iter()
            .map(|(position, built)| (order.first[position], built))
            .collect();
    // Every body is in the table now, so these route to it. One whose AIR
    // was refused emits its MSL again and routes to that.
    for index in &order.sharing {
        if stop.load(Ordering::Acquire) {
            break;
        }
        built_libraries.push((*index, build(index)));
    }
    for (index, built) in &built_libraries {
        warmed.add(
            device_handle,
            ready_shaders[*index].entry,
            built,
            &mut compilation,
        );
    }
    let WarmedLibraries {
        bodies,
        libraries,
        mut built,
    } = warmed;

    let mut pipelines: FxHashMap<
        mtld3d_core::pipeline_state::PipelineKey,
        MetalHandle<MTLRenderPipelineStateKind>,
    > = FxHashMap::default();
    let mut primary_candidates = Vec::new();
    let mut ready_pipelines = Vec::new();
    let mut scheduled = FxHashSet::default();

    if !stop.load(Ordering::Acquire) {
        for recipe in &records.pipelines {
            if stop.load(Ordering::Acquire) {
                break;
            }
            let Some(vs) = libraries.get(&recipe.vs()) else {
                mtld3d_shared::log_once_warn_by!(
                    target: LOG_TARGET,
                    key: recipe.disk_key(),
                    "shader_cache: pipeline recipe skipped after VS prewarm failure"
                );
                continue;
            };
            let Some(ps) = libraries.get(&recipe.ps()) else {
                mtld3d_shared::log_once_warn_by!(
                    target: LOG_TARGET,
                    key: recipe.disk_key(),
                    "shader_cache: pipeline recipe skipped after PS prewarm failure"
                );
                continue;
            };
            let snapshot = recipe.resolve(vs.func, ps.func);
            let key = pipeline_state::key_from_snapshot(&snapshot, recipe.vertex_attrs());
            // One attempt per resolved key in this startup, including failures.
            // Retained recipes remain available for a later startup or live miss.
            if scheduled.insert(key) {
                ready_pipelines.push((recipe, snapshot));
            }
        }
    }
    let entries: FxHashMap<ShaderRecordRef, &CacheEntry> = records
        .shaders
        .iter()
        .map(|entry| (entry.reference(), entry))
        .collect();
    let input = |reference: ShaderRecordRef| match language {
        ShaderLanguage::Msl => None,
        ShaderLanguage::Air => entries
            .get(&reference)
            .and_then(|entry| ShaderInput::parse(entry.input()).ok()),
    };
    let compiled = startup_work::map(&ready_pipelines, stop, |(recipe, snapshot)| {
        compile_pipeline(device_handle, recipe, snapshot, &bodies, input)
    });
    for (index, result) in compiled {
        let (recipe, snapshot) = &ready_pipelines[index];
        let PipelineCompilation {
            built: pair,
            elapsed_ns,
            timings,
            total_ns,
        } = result;
        record_pipeline(
            &mut compilation,
            &PipelineMeasurement {
                device: device_handle,
                vs: recipe.vs(),
                ps: recipe.ps(),
                snapshot,
                total_ns,
                timings: &timings,
                success: pair.pipeline.is_some(),
            },
        );
        if pair.is_fallback() {
            built.add_pipeline_fallback();
            compilation.note_pipeline_fallback();
        }
        let Some(pipeline) = pair.pipeline else {
            error!(target: LOG_TARGET, "shader_cache: pipeline prewarm failed");
            continue;
        };
        built.add_pipelines(1, elapsed_ns);
        if snapshot.has_depth() && snapshot.writes_no_color() && snapshot.has_color_output() {
            primary_candidates.push((snapshot.clone(), recipe.vertex_attrs(), pipeline.raw()));
        }
        pipelines.insert(
            pipeline_state::key_from_snapshot(snapshot, recipe.vertex_attrs()),
            pipeline,
        );
    }

    let mut no_color_siblings = Vec::new();
    for (mut snapshot, vertex_attrs, primary) in primary_candidates {
        snapshot
            .attach
            .remove(mtld3d_core::pipeline_state::PipelineAttachFlags::HAS_COLOR_OUTPUT);
        snapshot.extra = mtld3d_core::pipeline_state::ExtraColorAttachments::NONE;
        let key = pipeline_state::key_from_snapshot(&snapshot, vertex_attrs);
        if let Some(&sibling) = pipelines.get(&key) {
            no_color_siblings.push((primary, sibling));
        }
    }

    compilation.log_startup(device_handle.raw());
    Warmed {
        cache: WarmCache {
            libraries: libraries.into_iter().collect(),
            bodies,
            pipelines: pipelines.into_iter().collect(),
            no_color_siblings,
        },
        built,
        emission,
    }
}

/// The code of one record, or why it has none, and how long the emission took.
struct Emission {
    emitted: Result<Emitted, String>,
    elapsed: Duration,
}

fn emit(worker: &mut ShaderEmitter, entry: &CacheEntry) -> Emission {
    let started = Instant::now();
    let emitted = ShaderInput::parse(entry.input()).and_then(|input| worker.emit(&input));
    Emission {
        emitted,
        elapsed: started.elapsed(),
    }
}

/// A record and the code it emits.
struct EmittedShader<'a> {
    entry: &'a CacheEntry,
    emitted: Emitted,
}

/// Record every emission and keep the shaders that have one, in the order of the file.
///
/// A record that does not emit stays in the file: another build may emit it.
fn keep_emitted<'a>(
    device: MetalHandle<MTLDeviceKind>,
    entries: &'a [CacheEntry],
    emitted: Vec<(usize, Emission)>,
    compilation: &mut mtld3d_core::perf::compilation::CompilationPerf,
) -> Vec<EmittedShader<'a>> {
    let mut ready = Vec::with_capacity(emitted.len());
    for (index, Emission { emitted, elapsed }) in emitted {
        let entry = &entries[index];
        compilation.record(
            if entry.kind().is_vertex() {
                CompileKind::EmitVs
            } else {
                CompileKind::EmitPs
            },
            u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
            emitted.is_ok(),
            0,
            || identity(device, entry),
        );
        match emitted {
            Ok(emitted) => ready.push(EmittedShader { entry, emitted }),
            Err(error) => mtld3d_shared::log_once_warn_by!(
                target: LOG_TARGET,
                key: entry.key(),
                "shader_cache: {:?} {:#x} is not pre-warmed: {error}", entry.kind(), entry.key()
            ),
        }
    }
    ready
}

/// How the compile telemetry names a record.
const fn identity(device: MetalHandle<MTLDeviceKind>, entry: &CacheEntry) -> CompileIdentity {
    CompileIdentity::Prewarm {
        device: device.raw(),
        kind: entry.kind(),
        key: entry.key(),
    }
}

/// Which shaders build their body's library, and which find it built.
///
/// The first shader of each body builds it. Bodies are told apart by id and
/// length, as the body table tells them apart on a claim.
struct BuildOrder {
    first: Vec<usize>,
    /// The other shaders, which are served once every shader of `first` is done.
    sharing: Vec<usize>,
}

impl BuildOrder {
    fn of(shaders: &[EmittedShader<'_>]) -> Self {
        let mut seen = FxHashSet::default();
        let (first, sharing) = (0..shaders.len()).partition(|&index| {
            let code = &shaders[index].emitted.code;
            seen.insert((code.body(), code.len()))
        });
        Self { first, sharing }
    }
}

/// How one shader got its library, retained until the coordinator records it.
struct LibraryBuild {
    handles: Option<StageLibHandles>,
    origin: LibraryOrigin,
    /// Whether the library is MSL because the shader's AIR was refused.
    is_fallback: bool,
    timings: mtld3d_shared::perf::ShaderTimings,
    elapsed_ns: u64,
}

fn build_library(
    device: MetalHandle<MTLDeviceKind>,
    shader: &EmittedShader<'_>,
    bodies: &BodyTable<StageLibHandles>,
) -> LibraryBuild {
    let started = Instant::now();
    let mut timings = mtld3d_shared::perf::ShaderTimings::new();
    let request = LibraryRequest {
        device,
        reference: shader.entry.reference(),
        bodies,
    };
    let msl = || ShaderInput::parse(shader.entry.input()).and_then(|input| input.emit_msl());
    let built = shader_build::stage_library(&request, &shader.emitted, msl, &mut timings);
    LibraryBuild {
        is_fallback: built.is_fallback(),
        handles: built.handles,
        origin: built.origin,
        timings,
        elapsed_ns: u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
    }
}

/// The libraries built so far: their owner, the route of each record, and their count.
struct WarmedLibraries {
    bodies: BodyTable<StageLibHandles>,
    libraries: FxHashMap<ShaderRecordRef, StageLibHandles>,
    built: Snapshot,
}

impl WarmedLibraries {
    fn new() -> Self {
        Self {
            bodies: BodyTable::new(),
            libraries: FxHashMap::default(),
            built: Snapshot::new(),
        }
    }

    fn add(
        &mut self,
        device: MetalHandle<MTLDeviceKind>,
        entry: &CacheEntry,
        build: &LibraryBuild,
        compilation: &mut mtld3d_core::perf::compilation::CompilationPerf,
    ) {
        let kind = entry.kind();
        let (bucket, stage) = (kind.compile_bucket(), kind.shader_stage());
        // A shader served by another's build, or by its failure, compiled nothing.
        if matches!(
            build.origin,
            LibraryOrigin::Compiled | LibraryOrigin::Failed
        ) {
            compilation.shader_parts(&build.timings, build.handles.is_some(), 0, || {
                identity(device, entry)
            });
        }
        let Some(handles) = build.handles else {
            return;
        };
        if matches!(build.origin, LibraryOrigin::Compiled) {
            self.built.add_library(bucket, &stage, build.elapsed_ns);
        } else {
            self.built.add_shared(bucket, &stage);
        }
        if build.is_fallback {
            self.built.add_shader_fallback();
            compilation.note_shader_fallback();
        }
        self.libraries.insert(entry.reference(), handles);
    }
}

/// One native PSO result, retained until the coordinator records it.
struct PipelineCompilation {
    built: PairPipeline<MetalHandle<MTLRenderPipelineStateKind>>,
    /// The build alone, a retry from MSL included, the duration the summary line counts.
    elapsed_ns: u64,
    timings: mtld3d_shared::perf::PipelineTimings,
    total_ns: u64,
}

/// Build a recipe's pipeline; `input` finds what a record is emitted from after a refusal.
fn compile_pipeline(
    device: MetalHandle<MTLDeviceKind>,
    recipe: &shader_cache::PipelineRecipe,
    snapshot: &pipeline_state::PipelineSnapshot,
    bodies: &BodyTable<StageLibHandles>,
    input: impl Fn(ShaderRecordRef) -> Option<ShaderInput<ShaderProgram>>,
) -> PipelineCompilation {
    let mut total_ns = 0;
    let timer = NanosSetTimer::start(&raw mut total_ns);
    let mut timings = mtld3d_shared::perf::PipelineTimings::new();
    let request = PipelineRequest {
        device,
        snapshot,
        vertex_attrs: recipe.vertex_attrs(),
        bodies,
        vs: record_identity(recipe.vs()),
        ps: record_identity(recipe.ps()),
    };
    let msl = |stage: &ShaderStage| {
        let input = input(match stage {
            ShaderStage::Vertex => recipe.vs(),
            ShaderStage::Pixel => recipe.ps(),
        })?;
        StageMsl::of(&input)
    };
    let started = Instant::now();
    let built = shader_build::pipeline(&request, msl, &mut timings);
    let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    drop(timer);
    PipelineCompilation {
        built,
        elapsed_ns,
        timings,
        total_ns,
    }
}

/// Replace `path` with one Bundle containing the latest valid records.
///
/// `shader_cache::compact` rereads while holding the sidecar lock and renames a
/// temporary into place. Best-effort: any I/O failure logs once and leaves the
/// original file untouched. The next launch tries again.
fn rewrite_as_bundle(path: &Path) {
    match shader_cache::compact(path) {
        Ok(Some((records, len))) => info!(
            target: LOG_TARGET,
            "shader_cache: compacted {records} records into one Bundle ({len} bytes)"
        ),
        Ok(None) => {}
        Err(e) => mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "shader_cache: compaction of {} failed → leaving original: {e}",
            path.display()
        ),
    }
}

struct PipelineMeasurement<'a> {
    device: MetalHandle<MTLDeviceKind>,
    vs: ShaderRecordRef,
    ps: ShaderRecordRef,
    snapshot: &'a mtld3d_core::pipeline_state::PipelineSnapshot,
    total_ns: u64,
    timings: &'a mtld3d_shared::perf::PipelineTimings,
    success: bool,
}

fn record_pipeline(
    compilation: &mut mtld3d_core::perf::compilation::CompilationPerf,
    measurement: &PipelineMeasurement<'_>,
) {
    let sibling = !measurement.snapshot.has_color_output();
    let identity = || CompileIdentity::Pipeline {
        device: measurement.device.raw(),
        vs: record_identity(measurement.vs),
        ps: record_identity(measurement.ps),
        snapshot: Box::new(measurement.snapshot.clone()),
        sibling,
    };
    compilation.record(
        if sibling {
            CompileKind::Sibling
        } else {
            CompileKind::Pipeline
        },
        measurement.total_ns,
        measurement.success,
        0,
        identity,
    );
    compilation.record(
        CompileKind::PipelinePreparation,
        measurement.timings.preparation_ns,
        measurement.success || measurement.timings.build_ns != 0,
        0,
        identity,
    );
    if measurement.timings.build_ns != 0 {
        compilation.record(
            CompileKind::PipelineBuild,
            measurement.timings.build_ns,
            measurement.success,
            0,
            identity,
        );
    }
}

#[cfg(test)]
mod tests;
