//! What is built instead when AIR is refused: the same shader from MSL.
//!
//! Three things can refuse the AIR form of a shader: the emitter, Metal when
//! it loads the library, and Metal when it builds a pipeline from it. The
//! first two concern one stage, and that stage's key gets the MSL library.
//! The third concerns a pair, and only that pipeline gets MSL functions: the
//! keys of both stages keep their AIR libraries, which other pipelines use.
//! The builds are closures, so nothing here depends on Metal.

use mtld3d_shared::shader_create::ShaderStage;

use super::{Emitted, ShaderCode, ShaderLanguage};
use crate::{
    async_compile::bodies::{BodyTable, LibraryOrigin, library_for},
    ids::BodyId,
};

/// The library one shader key got, and why it is not the one asked for.
pub struct StageLibrary<H> {
    pub handles: Option<H>,
    /// How the last build tried ended.
    pub origin: LibraryOrigin,
    /// The body of the last build tried.
    pub body: BodyId,
    /// Why the shader has no AIR library although AIR was asked for.
    pub refusal: Option<String>,
    /// Why there is no library at all; `None` when there is one.
    pub failure: Option<String>,
}

impl<H> StageLibrary<H> {
    /// Whether the library is MSL because the shader's AIR was refused.
    #[must_use]
    pub const fn is_fallback(&self) -> bool {
        self.handles.is_some() && self.refusal.is_some()
    }
}

/// The library of `emitted`, or of the MSL form when its AIR library is refused.
///
/// `compile` builds the library of a body no key built yet; `msl` emits the
/// shader's MSL and runs only after a refusal. A key whose AIR body another
/// key failed to build goes to MSL without another attempt.
pub fn library_or_msl<H: Copy>(
    bodies: &BodyTable<H>,
    emitted: &Emitted,
    msl: impl FnOnce() -> Result<String, String>,
    mut compile: impl FnMut(&ShaderCode, BodyId) -> Result<H, String>,
) -> StageLibrary<H> {
    let Emitted { code, refusal } = emitted;
    let first = claim(bodies, code, &mut compile);
    if first.handles.is_some() || matches!(code.language(), ShaderLanguage::Msl) {
        return StageLibrary {
            refusal: refusal.clone(),
            ..first
        };
    }
    let refusal = first.failure;
    match msl() {
        Ok(msl) => StageLibrary {
            refusal,
            ..claim(bodies, &ShaderCode::Msl(msl), &mut compile)
        },
        Err(error) => StageLibrary {
            handles: None,
            origin: LibraryOrigin::Failed,
            body: first.body,
            refusal,
            failure: Some(error),
        },
    }
}

fn claim<H: Copy>(
    bodies: &BodyTable<H>,
    code: &ShaderCode,
    compile: &mut impl FnMut(&ShaderCode, BodyId) -> Result<H, String>,
) -> StageLibrary<H> {
    let body = code.body();
    let mut failure = None;
    let (handles, origin) = library_for(bodies, body, code.len(), || {
        compile(code, body)
            .map_err(|error| failure = Some(error))
            .ok()
    });
    if matches!(origin, LibraryOrigin::SharedFailure) {
        failure = Some("a shader with the same code was refused".to_owned());
    }
    StageLibrary {
        handles,
        origin,
        body,
        refusal: None,
        failure,
    }
}

/// The pipeline of one pair, and why it is not the one asked for.
pub struct PairPipeline<P> {
    pub pipeline: Option<P>,
    /// Why the pipeline of the functions asked for was refused; `None` when it was built.
    pub refusal: Option<String>,
    /// Why the last pair with an MSL function was refused; `None` when one was built or none tried.
    pub failure: Option<String>,
}

impl<P> PairPipeline<P> {
    /// Whether the pipeline was built from MSL after a refusal.
    #[must_use]
    pub const fn is_fallback(&self) -> bool {
        self.pipeline.is_some() && self.refusal.is_some()
    }
}

/// The pipeline of the functions `(vs, ps)`, or of their MSL forms when it is refused.
///
/// `msl` answers the function of a stage's MSL library, `None` when there is
/// none or MSL is what the pair already has. The pixel function is replaced
/// first and alone: a pipeline that keeps the AIR vertex function computes
/// the position the other AIR pipelines of that shader compute, so passes
/// that compare depth with each other still agree. Both are replaced only
/// when that is refused too. A stage that is MSL already comes back from
/// `msl` as the function it has, and no pair is built twice.
pub fn pipeline_or_msl<F: Copy + PartialEq, P>(
    (vs, ps): (F, F),
    mut msl: impl FnMut(ShaderStage) -> Option<F>,
    mut build: impl FnMut(F, F) -> Result<P, String>,
) -> PairPipeline<P> {
    let refusal = match build(vs, ps) {
        Ok(pipeline) => {
            return PairPipeline {
                pipeline: Some(pipeline),
                refusal: None,
                failure: None,
            };
        }
        Err(refusal) => refusal,
    };
    let mut failure = None;
    let mut with_msl = || {
        let pixel = msl(ShaderStage::Pixel)?;
        if pixel != ps {
            match build(vs, pixel) {
                Ok(pipeline) => return Some(pipeline),
                Err(error) => failure = Some(error),
            }
        }
        let vertex = msl(ShaderStage::Vertex)?;
        if vertex == vs {
            return None;
        }
        build(vertex, pixel)
            .map_err(|error| failure = Some(error))
            .ok()
    };
    let pipeline = with_msl();
    PairPipeline {
        failure: failure.filter(|_| pipeline.is_none()),
        pipeline,
        refusal: Some(refusal),
    }
}

#[cfg(test)]
mod tests;
