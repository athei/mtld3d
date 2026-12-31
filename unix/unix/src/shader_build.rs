//! Builds shader libraries and render pipelines, from MSL where Metal refuses AIR.
//!
//! The compile workers, the encoder thread and the startup pre-warm all build
//! through here, so a refusal is handled and logged in one way. Both
//! functions hand back which form was built; the callers count it.

use log::error;
use mtld3d_core::{
    async_compile::bodies::BodyTable,
    ids::BodyId,
    perf::PairShaderId,
    pipeline_state::{self, PipelineBuildInputs, PipelineSnapshot},
    shader_cache::ShaderRecordRef,
    shader_emit::{
        Emitted, ShaderCode, ShaderProgram,
        fallback::{PairPipeline, StageLibrary, library_or_msl, pipeline_or_msl},
    },
    shader_key::{CachedKind, input::ShaderInput},
};
use mtld3d_shared::{
    MetalHandle, VertexAttrDesc,
    mtl_handle::{MTLDeviceKind, MTLRenderPipelineStateKind},
    perf::{PipelineTimings, ShaderTimings},
    shader_create::ShaderStage,
};
use objc2::rc::autoreleasepool;

use crate::{LOG_TARGET, encoder::StageLibHandles, metal::handle::IntoRetained};

/// The shader record a library is built for, and where it is built.
pub struct LibraryRequest<'a> {
    pub device: MetalHandle<MTLDeviceKind>,
    pub reference: ShaderRecordRef,
    /// The table that owns the libraries of the device.
    pub bodies: &'a BodyTable<StageLibHandles>,
}

/// Get the library of `emitted` from the body table, building it when its body is new.
///
/// `msl` emits the shader's MSL and runs only when Metal refuses its AIR.
/// `timings` are those of the last build, zero when nothing was built.
pub fn stage_library(
    request: &LibraryRequest<'_>,
    emitted: &Emitted,
    msl: impl FnOnce() -> Result<String, String>,
    timings: &mut ShaderTimings,
) -> StageLibrary<StageLibHandles> {
    let kind = request.reference.kind();
    let built = library_or_msl(request.bodies, emitted, msl, |code, body: BodyId| {
        let label = body.label(&kind.shader_stage());
        compile_stage_library(request.device, code, kind.entry_name(), &label, timings)
    });
    let label = built.body.label(&kind.shader_stage());
    if let Some(reason) = &built.refusal {
        mtld3d_shared::log_once_warn_by!(
            target: LOG_TARGET,
            key: request.reference.key(),
            "shader {kind:?} {} is built from MSL, its AIR was refused: {reason}",
            record_identity(request.reference).tag()
        );
    }
    if let Some(reason) = &built.failure {
        error!(target: LOG_TARGET, "CompileShaderLibrary failed ({label}): {reason}");
    }
    built
}

/// Compile one stage's code into a native library and entry function.
///
/// `entry` must match the function name in the code; `label` goes on the
/// library and the function (`BodyId::label`). The build has a bounded
/// autorelease pool; returned handles own canonical retains.
///
/// # Errors
///
/// Returns what Metal says about code it refuses, or what is missing.
pub fn compile_stage_library(
    device: MetalHandle<MTLDeviceKind>,
    code: &ShaderCode,
    entry: &str,
    label: &str,
    timings: &mut ShaderTimings,
) -> Result<StageLibHandles, String> {
    *timings = ShaderTimings::new();
    if code.is_empty() {
        return Err("no code".to_owned());
    }
    if entry.is_empty() {
        return Err("no entry name".to_owned());
    }
    autoreleasepool(|_| crate::metal::compile_shader_library(device, code, entry, label, timings))
        .map(|(library, func)| StageLibHandles { library, func })
}

/// The pipeline to build, and the names of its two shaders.
pub struct PipelineRequest<'a> {
    pub device: MetalHandle<MTLDeviceKind>,
    pub snapshot: &'a PipelineSnapshot,
    pub vertex_attrs: &'a [VertexAttrDesc],
    /// The table that owns the libraries of the device.
    pub bodies: &'a BodyTable<StageLibHandles>,
    pub vs: PairShaderId,
    pub ps: PairShaderId,
}

/// The MSL form of one stage of a pipeline.
pub struct StageMsl {
    kind: CachedKind,
    /// The source, or why there is none.
    msl: Result<String, String>,
}

impl StageMsl {
    /// Emit `input`; `None` for a program of an unknown shader model.
    pub fn of(input: &ShaderInput<ShaderProgram>) -> Option<Self> {
        Some(Self {
            kind: input.kind()?,
            msl: input.emit_msl(),
        })
    }
}

/// Build a pipeline, from MSL functions when Metal refuses it with AIR ones.
///
/// `msl` emits a stage's MSL, with the kind of the shader, and runs only after
/// a refusal; `None` means there is no other form, which is every pipeline
/// under `shader.language = msl`. The MSL libraries belong to the body table
/// and no shader key learns of them, so a fallback concerns this pipeline
/// alone. `timings` are those of the last build tried.
pub fn pipeline(
    request: &PipelineRequest<'_>,
    msl: impl Fn(&ShaderStage) -> Option<StageMsl>,
    timings: &mut PipelineTimings,
) -> PairPipeline<MetalHandle<MTLRenderPipelineStateKind>> {
    let PipelineRequest {
        device,
        snapshot,
        vertex_attrs,
        bodies,
        vs,
        ps,
    } = request;
    // One layout per used stream, borrowed through the synchronous builds.
    let vertex_layouts = pipeline_state::vertex_layouts_from_snapshot(snapshot);
    let built = pipeline_or_msl(
        (snapshot.vs_fn, snapshot.ps_fn),
        |stage| {
            let StageMsl { kind, msl } = msl(&stage)?;
            let shader = match stage {
                ShaderStage::Vertex => vs,
                ShaderStage::Pixel => ps,
            };
            let library = LibraryRequest {
                device: *device,
                reference: ShaderRecordRef::new(kind, shader.hash),
                bodies,
            };
            msl_library(&library, msl).map(|handles| handles.func)
        },
        |vs_fn, ps_fn| {
            let mut snapshot = (*snapshot).clone();
            snapshot.vs_fn = vs_fn;
            snapshot.ps_fn = ps_fn;
            let params = pipeline_state::description_from_snapshot(&PipelineBuildInputs {
                snapshot: &snapshot,
                vertex_attrs,
                vertex_layouts: &vertex_layouts,
            });
            autoreleasepool(|_| {
                let device = device.into_retained().ok_or("no device")?;
                crate::metal::create_render_pipeline(&device, &params, timings)
            })
        },
    );
    if let Some(reason) = &built.refusal {
        if built.is_fallback() {
            mtld3d_shared::log_once_warn_by!(
                target: LOG_TARGET,
                key: vs.hash.rotate_left(1) ^ ps.hash,
                "pipeline of VS {} and PS {} is built from MSL, its AIR was refused: {reason}",
                vs.tag(),
                ps.tag()
            );
        } else {
            let msl = built.failure.as_ref();
            let msl = msl.map_or_else(String::new, |failure| format!("; from MSL: {failure}"));
            error!(
                target: LOG_TARGET,
                "CreateRenderPipeline of VS {} and PS {} failed: {reason}{msl}",
                vs.tag(),
                ps.tag()
            );
        }
    }
    built
}

/// The MSL library of a shader whose keys use another.
fn msl_library(
    request: &LibraryRequest<'_>,
    msl: Result<String, String>,
) -> Option<StageLibHandles> {
    let msl = msl
        .map_err(|error| {
            error!(
                target: LOG_TARGET,
                "shader {} has no MSL: {error}", record_identity(request.reference).tag()
            );
        })
        .ok()?;
    let emitted = Emitted {
        code: ShaderCode::Msl(msl),
        refusal: None,
    };
    let none = || Err("MSL has no other form".to_owned());
    stage_library(request, &emitted, none, &mut ShaderTimings::new()).handles
}

/// A shader record as the telemetry names it.
#[must_use]
pub const fn record_identity(reference: ShaderRecordRef) -> PairShaderId {
    PairShaderId {
        is_programmable: reference.kind().is_programmable(),
        hash: reference.key(),
    }
}

#[cfg(test)]
pub mod unbuildable;

#[cfg(test)]
mod tests;
