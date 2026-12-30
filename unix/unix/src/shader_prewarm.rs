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
    ids::BodyId,
    perf::{
        PairShaderId,
        compilation::{Identity as CompileIdentity, Kind as CompileKind},
    },
    pipeline_state::{self, PipelineBuildInputs},
    shader_cache::{self, CacheEntry, CacheLoad, ShaderRecordRef},
    shader_compile_stats::{Snapshot, format_summary},
    shader_key::input::ShaderInput,
    shader_prewarm::PrewarmHandle,
    startup_work,
};
use mtld3d_shared::{
    MetalHandle,
    mtl_handle::{MTLDeviceKind, MTLRenderPipelineStateKind},
    perf::NanosSetTimer,
};
use objc2::rc::autoreleasepool;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    LOG_TARGET,
    encoder::{StageLibHandles, WarmBody, WarmCache, compile_stage_library},
    metal::handle::IntoRetained,
};

/// Start prewarm for one device and return its startup barrier.
///
/// Every device owns its libraries and pipelines. The worker's result reaches
/// the encoder before frames, and an unavailable worker disables cache writes.
pub fn spawn(
    device_handle: MetalHandle<MTLDeviceKind>,
    shader_cache: bool,
    cache_path: Option<std::path::PathBuf>,
) -> (PrewarmHandle, Receiver<Option<WarmCache>>) {
    PrewarmHandle::spawn(move |stop| run(device_handle, stop, shader_cache, cache_path))
}

/// The pre-warm body; `shader_cache` is the interface's `shaderCache.enable`.
fn run(
    device_handle: MetalHandle<MTLDeviceKind>,
    stop: &AtomicBool,
    shader_cache: bool,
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

    let mut compilation = mtld3d_core::perf::compilation::CompilationPerf::new();
    let mut libraries = FxHashMap::default();
    let mut built = Snapshot::new();

    let emission_started = Instant::now();
    let emitted = startup_work::map(&records.shaders, stop, emit);
    let emission = emission_started.elapsed();
    let ready_shaders = keep_emitted(device_handle, &records.shaders, emitted, &mut compilation);
    let shared = SharedBodies::of(&ready_shaders);
    // Native calls share only the device and immutable source; all admitted
    // calls finish before PSO work.
    let compiled = startup_work::map(&shared.builders, stop, |&(index, id)| {
        compile_library(device_handle, &ready_shaders[index], id)
    });
    let mut bodies = Vec::with_capacity(shared.builders.len());
    let mut body_handles = vec![None; shared.builders.len()];
    for (slot, result) in compiled {
        let (index, id) = shared.builders[slot];
        let shader = &ready_shaders[index];
        let kind = shader.entry.kind();
        let LibraryCompilation {
            handles,
            timings,
            elapsed_ns,
        } = result;
        compilation.shader_parts(&timings, handles.is_some(), 0, || {
            identity(device_handle, shader.entry)
        });
        let Some(handles) = handles else {
            continue;
        };
        built.add_library(kind.compile_bucket(), &kind.shader_stage(), elapsed_ns);
        bodies.push(WarmBody {
            id,
            len: shader.msl.len(),
            handles,
        });
        body_handles[slot] = Some(handles);
    }
    for (index, (shader, &slot)) in ready_shaders.iter().zip(&shared.body_of).enumerate() {
        let Some(handles) = body_handles[slot] else {
            continue;
        };
        if shared.builders[slot].0 != index {
            let kind = shader.entry.kind();
            built.add_shared(kind.compile_bucket(), &kind.shader_stage());
        }
        libraries.insert(shader.entry.reference(), handles);
    }

    let cached = u32::try_from(libraries.len()).unwrap_or(u32::MAX);
    let body_count = u32::try_from(bodies.len()).unwrap_or(u32::MAX);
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
    let compiled = startup_work::map(&ready_pipelines, stop, |(recipe, snapshot)| {
        compile_pipeline(device_handle, recipe, snapshot)
    });
    for (index, result) in compiled {
        let (recipe, snapshot) = &ready_pipelines[index];
        let PipelineCompilation {
            pipeline,
            timings,
            total_ns,
            success,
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
                success,
            },
        );
        if !success {
            error!(target: LOG_TARGET, "shader_cache: pipeline prewarm failed");
            continue;
        }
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

    if records.needs_compaction && !stop.load(Ordering::Acquire) {
        rewrite_as_bundle(&path);
    }

    let pipeline_count = pipelines.len();
    compilation.log_startup(device_handle.raw());
    if built.library_count() > 0 {
        built.add_pipelines(u32::try_from(pipeline_count).unwrap_or(u32::MAX));
        info!(
            target: LOG_TARGET,
            "{}",
            format_summary(&built, "pre-warmed", cached, body_count)
        );
    }
    info!(
        target: LOG_TARGET,
        "shader_cache: pre-warmed {pipeline_count} render pipelines, {} no-color mappings; \
         startup {:.3}s, {:.3}s of it emitting shaders, cancelled={}",
        no_color_siblings.len(),
        started.elapsed().as_secs_f64(),
        emission.as_secs_f64(),
        stop.load(Ordering::Acquire),
    );
    Some(WarmCache {
        libraries: libraries.into_iter().collect(),
        bodies,
        pipelines: pipelines.into_iter().collect(),
        no_color_siblings,
    })
}

/// The MSL of one record, or why it has none, and how long the emission took.
struct Emission {
    msl: Result<String, String>,
    elapsed: Duration,
}

fn emit(entry: &CacheEntry) -> Emission {
    let started = Instant::now();
    let msl = ShaderInput::parse(entry.input()).and_then(|input| input.emit_msl());
    Emission {
        msl,
        elapsed: started.elapsed(),
    }
}

/// A record and the MSL it emits.
struct EmittedShader<'a> {
    entry: &'a CacheEntry,
    msl: String,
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
    for (index, Emission { msl, elapsed }) in emitted {
        let entry = &entries[index];
        compilation.record(
            if entry.kind().is_vertex() {
                CompileKind::EmitVs
            } else {
                CompileKind::EmitPs
            },
            u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
            msl.is_ok(),
            0,
            || identity(device, entry),
        );
        match msl {
            Ok(msl) => ready.push(EmittedShader { entry, msl }),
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

/// The cached shaders grouped by the body their MSL hashes to, so each body compiles once.
///
/// Bodies are told apart by id and MSL length, as the encoder's body table
/// tells them apart on a claim.
struct SharedBodies {
    /// Per body, the index of the first shader that emits it, which builds it, and its id.
    builders: Vec<(usize, BodyId)>,
    /// Per shader, its body's index into `builders`.
    body_of: Vec<usize>,
}

impl SharedBodies {
    fn of(shaders: &[EmittedShader<'_>]) -> Self {
        let mut slots = FxHashMap::default();
        let mut builders = Vec::new();
        let body_of = shaders
            .iter()
            .enumerate()
            .map(|(index, shader)| {
                let id = BodyId::of_msl(&shader.msl);
                *slots.entry((id, shader.msl.len())).or_insert_with(|| {
                    builders.push((index, id));
                    builders.len() - 1
                })
            })
            .collect();
        Self { builders, body_of }
    }
}

/// One native shader result, retained until the coordinator records it.
struct LibraryCompilation {
    handles: Option<StageLibHandles>,
    timings: mtld3d_shared::perf::ShaderTimings,
    elapsed_ns: u64,
}

fn compile_library(
    device: MetalHandle<MTLDeviceKind>,
    shader: &EmittedShader<'_>,
    body: BodyId,
) -> LibraryCompilation {
    let kind = shader.entry.kind();
    let label = body.label(&kind.shader_stage());
    let started = Instant::now();
    let mut timings = mtld3d_shared::perf::ShaderTimings::new();
    let handles =
        compile_stage_library(device, &shader.msl, kind.entry_name(), &label, &mut timings);
    LibraryCompilation {
        handles,
        timings,
        elapsed_ns: u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
    }
}

/// One native PSO result, retained until the coordinator records it.
struct PipelineCompilation {
    pipeline: MetalHandle<MTLRenderPipelineStateKind>,
    timings: mtld3d_shared::perf::PipelineTimings,
    total_ns: u64,
    success: bool,
}

fn compile_pipeline(
    device_handle: MetalHandle<MTLDeviceKind>,
    recipe: &shader_cache::PipelineRecipe,
    snapshot: &pipeline_state::PipelineSnapshot,
) -> PipelineCompilation {
    let mut total_ns = 0;
    let timer = NanosSetTimer::start(&raw mut total_ns);
    let vertex_layouts = pipeline_state::vertex_layouts_from_snapshot(snapshot);
    let params = pipeline_state::description_from_snapshot(&PipelineBuildInputs {
        snapshot,
        vertex_attrs: recipe.vertex_attrs(),
        vertex_layouts: &vertex_layouts,
    });
    let mut timings = mtld3d_shared::perf::PipelineTimings::new();
    let pipeline = autoreleasepool(|_| {
        let device = device_handle.into_retained()?;
        crate::metal::create_render_pipeline(&device, &params, &mut timings)
    });
    if pipeline.is_none() {
        error!(target: LOG_TARGET, "failed to create render pipeline");
    }
    let success = pipeline.is_some();
    drop(timer);
    PipelineCompilation {
        pipeline: pipeline.unwrap_or(MetalHandle::NULL),
        timings,
        total_ns,
        success,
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
        vs: PairShaderId {
            is_programmable: measurement.vs.kind().is_programmable(),
            hash: measurement.vs.key(),
        },
        ps: PairShaderId {
            is_programmable: measurement.ps.kind().is_programmable(),
            hash: measurement.ps.key(),
        },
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
