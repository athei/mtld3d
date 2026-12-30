//! Unit tests for the fallback from AIR to MSL, with builds that answer by script.
//!
//! A library is the number its build answers. A pipeline is the pair of
//! functions it was built from.

use super::*;

fn air(hash: u128) -> Emitted {
    Emitted {
        code: ShaderCode::Air {
            bytes: vec![0; 4],
            hash,
        },
        refusal: None,
    }
}

fn no_msl() -> Result<String, String> {
    panic!("no MSL is needed")
}

/// A build that takes MSL and refuses AIR, recording the bodies it was asked for.
fn refuse_air(asked: &mut Vec<BodyId>) -> impl FnMut(&ShaderCode, BodyId) -> Result<u32, String> {
    |code, body| {
        asked.push(body);
        match code {
            ShaderCode::Msl(_) => Ok(7),
            ShaderCode::Air { .. } => Err("not a metallib".to_owned()),
        }
    }
}

#[test]
fn a_library_metal_takes_is_not_replaced() {
    let bodies = BodyTable::new();
    let built = library_or_msl(&bodies, &air(1), no_msl, |_, _| Ok(3));
    assert_eq!(built.handles, Some(3));
    assert_eq!(built.body, BodyId::of_air(1));
    assert!(matches!(built.origin, LibraryOrigin::Compiled));
    assert_eq!((built.refusal, built.failure), (None, None));
}

#[test]
fn a_shader_the_emitter_refused_keeps_its_reason_beside_its_msl_library() {
    let emitted = Emitted {
        code: ShaderCode::Msl("msl".to_owned()),
        refusal: Some("no such opcode".to_owned()),
    };
    let built = library_or_msl(&BodyTable::new(), &emitted, no_msl, |_, _| Ok(3));
    assert_eq!(built.handles, Some(3));
    assert_eq!(built.body, BodyId::of_msl("msl"));
    assert_eq!(built.refusal.as_deref(), Some("no such opcode"));
}

#[test]
fn a_refused_library_is_built_from_msl_under_the_msl_body() {
    let bodies = BodyTable::new();
    let mut asked = Vec::new();
    let built = library_or_msl(
        &bodies,
        &air(1),
        || Ok("msl".to_owned()),
        refuse_air(&mut asked),
    );
    assert_eq!(built.handles, Some(7));
    assert_eq!(built.body, BodyId::of_msl("msl"));
    assert!(matches!(built.origin, LibraryOrigin::Compiled));
    assert_eq!(built.refusal.as_deref(), Some("not a metallib"));
    assert_eq!(built.failure, None);
    assert_eq!(asked, [BodyId::of_air(1), BodyId::of_msl("msl")]);
    assert_eq!(bodies.ready_count(), 1, "the MSL library is the only one");
}

/// The second key of a refused body does not ask Metal for the AIR again, and shares the MSL.
#[test]
fn a_second_key_of_a_refused_body_goes_straight_to_the_msl_library() {
    let bodies = BodyTable::new();
    let msl = || Ok("msl".to_owned());
    let mut asked = Vec::new();
    library_or_msl(&bodies, &air(1), msl, refuse_air(&mut asked));
    asked.clear();
    let second = library_or_msl(&bodies, &air(1), msl, refuse_air(&mut asked));
    assert_eq!(second.handles, Some(7));
    assert!(matches!(second.origin, LibraryOrigin::Shared));
    assert!(second.refusal.is_some(), "the second key counts as well");
    assert_eq!(asked, []);
}

#[test]
fn a_shader_refused_in_both_languages_has_both_reasons() {
    let refuse = |code: &ShaderCode, _| -> Result<u32, String> {
        Err(match code.language() {
            ShaderLanguage::Msl => "bad source".to_owned(),
            ShaderLanguage::Air => "bad bitcode".to_owned(),
        })
    };
    let bodies = BodyTable::new();
    let built = library_or_msl(&bodies, &air(1), || Ok("msl".to_owned()), refuse);
    assert_eq!(built.handles, None);
    assert!(matches!(built.origin, LibraryOrigin::Failed));
    assert_eq!(built.refusal.as_deref(), Some("bad bitcode"));
    assert_eq!(built.failure.as_deref(), Some("bad source"));

    let bodies = BodyTable::new();
    let built = library_or_msl(&bodies, &air(1), || Err("no MSL".to_owned()), refuse);
    assert_eq!(built.handles, None);
    assert_eq!(built.body, BodyId::of_air(1));
    assert_eq!(built.refusal.as_deref(), Some("bad bitcode"));
    assert_eq!(built.failure.as_deref(), Some("no MSL"));
}

#[test]
fn msl_that_was_asked_for_has_no_fallback() {
    let emitted = Emitted {
        code: ShaderCode::Msl("msl".to_owned()),
        refusal: None,
    };
    let built = library_or_msl(&BodyTable::<u32>::new(), &emitted, no_msl, |_, _| {
        Err("bad source".to_owned())
    });
    assert_eq!(built.handles, None);
    assert_eq!(built.refusal, None);
    assert_eq!(built.failure.as_deref(), Some("bad source"));
}

const AIR_VS: u32 = 1;
const AIR_PS: u32 = 2;
const MSL_VS: u32 = 11;
const MSL_PS: u32 = 12;

const fn msl_function(stage: &ShaderStage) -> u32 {
    match stage {
        ShaderStage::Vertex => MSL_VS,
        ShaderStage::Pixel => MSL_PS,
    }
}

/// A vertex and a pixel function.
type Pair = (u32, u32);

/// Build `pair` where Metal takes `accepted` alone: the pipeline, and every pair tried.
fn pipeline(pair: Pair, accepted: Option<Pair>) -> (PairPipeline<Pair>, Vec<Pair>) {
    let mut tried = Vec::new();
    let built = pipeline_or_msl(
        pair,
        |stage| Some(msl_function(&stage)),
        |vs, ps| {
            tried.push((vs, ps));
            if accepted == Some((vs, ps)) {
                Ok((vs, ps))
            } else {
                Err(format!("refused {vs} {ps}"))
            }
        },
    );
    (built, tried)
}

#[test]
fn a_pipeline_metal_takes_needs_no_msl() {
    let built = pipeline_or_msl(
        (AIR_VS, AIR_PS),
        |_| panic!("no MSL is needed"),
        |vs, ps| Ok((vs, ps)),
    );
    assert_eq!(built.pipeline, Some((AIR_VS, AIR_PS)));
    assert!(!built.is_fallback());
}

/// The vertex function stays AIR, so the position agrees with the shader's other pipelines.
#[test]
fn a_refused_pair_first_replaces_its_pixel_stage_alone() {
    let (built, tried) = pipeline((AIR_VS, AIR_PS), Some((AIR_VS, MSL_PS)));
    assert_eq!(built.pipeline, Some((AIR_VS, MSL_PS)));
    assert!(built.is_fallback());
    assert_eq!(built.refusal.as_deref(), Some("refused 1 2"));
    assert_eq!(tried, [(AIR_VS, AIR_PS), (AIR_VS, MSL_PS)]);
}

#[test]
fn a_pair_refused_with_an_msl_pixel_stage_replaces_both() {
    let (built, tried) = pipeline((AIR_VS, AIR_PS), Some((MSL_VS, MSL_PS)));
    assert_eq!(built.pipeline, Some((MSL_VS, MSL_PS)));
    assert_eq!(built.failure, None, "a pipeline was built");
    assert_eq!(
        tried,
        [(AIR_VS, AIR_PS), (AIR_VS, MSL_PS), (MSL_VS, MSL_PS)]
    );
}

/// One stage fell back when its library was built; only the other is left to replace.
#[test]
fn a_mixed_pair_replaces_only_its_air_stage() {
    let (built, tried) = pipeline((AIR_VS, MSL_PS), Some((MSL_VS, MSL_PS)));
    assert_eq!(built.pipeline, Some((MSL_VS, MSL_PS)));
    assert_eq!(tried, [(AIR_VS, MSL_PS), (MSL_VS, MSL_PS)]);

    let (built, tried) = pipeline((MSL_VS, AIR_PS), Some((MSL_VS, MSL_PS)));
    assert_eq!(built.pipeline, Some((MSL_VS, MSL_PS)));
    assert_eq!(tried, [(MSL_VS, AIR_PS), (MSL_VS, MSL_PS)]);
}

#[test]
fn a_pipeline_refused_in_every_form_fails_after_one_try_of_each() {
    let (built, tried) = pipeline((AIR_VS, AIR_PS), None);
    assert_eq!(built.pipeline, None);
    assert!(!built.is_fallback());
    assert_eq!(built.refusal.as_deref(), Some("refused 1 2"));
    assert_eq!(built.failure.as_deref(), Some("refused 11 12"));
    assert_eq!(tried.len(), 3);

    let (built, tried) = pipeline((MSL_VS, AIR_PS), None);
    assert_eq!(built.pipeline, None);
    assert_eq!(tried, [(MSL_VS, AIR_PS), (MSL_VS, MSL_PS)]);

    let (built, tried) = pipeline((MSL_VS, MSL_PS), None);
    assert_eq!(built.pipeline, None);
    assert_eq!(built.failure, None, "nothing else was tried");
    assert_eq!(tried, [(MSL_VS, MSL_PS)], "an MSL pair has no other form");
}

#[test]
fn a_stage_without_msl_leaves_the_pipeline_refused() {
    for (has_vertex, has_pixel, pairs) in [
        (false, false, vec![(AIR_VS, AIR_PS)]),
        (true, false, vec![(AIR_VS, AIR_PS)]),
        (false, true, vec![(AIR_VS, AIR_PS), (AIR_VS, MSL_PS)]),
    ] {
        let mut tried = Vec::new();
        let last = pairs.last().filter(|_| pairs.len() > 1);
        let built = pipeline_or_msl(
            (AIR_VS, AIR_PS),
            |stage| {
                let has_msl = match stage {
                    ShaderStage::Vertex => has_vertex,
                    ShaderStage::Pixel => has_pixel,
                };
                has_msl.then(|| msl_function(&stage))
            },
            |vs, ps| -> Result<(), String> {
                tried.push((vs, ps));
                Err(format!("refused {vs} {ps}"))
            },
        );
        assert_eq!(built.pipeline, None);
        let failure = last.map(|(vs, ps)| format!("refused {vs} {ps}"));
        assert_eq!(built.failure, failure, "the refusal of the last MSL pair");
        assert_eq!(tried, pairs);
    }
}
