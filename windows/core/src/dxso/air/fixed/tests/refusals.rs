//! Keys past the limits, which no draw and no cache record gives, and the largest within them.

use super::{
    super::super::{AirError, tests::disassembly::Module},
    *,
};
use crate::dxso::decl_passthrough_code;

/// The code of a tangent with a usage index.
fn tangent(index: u8) -> u8 {
    decl_passthrough_code(6, index).expect("an element that passes")
}

#[test]
fn a_key_past_the_limits_names_the_cause() {
    let mut planes = plain(FfVsFlags::empty());
    planes.clip_plane_count = 7;
    let mut matrices = plain(FfVsFlags::empty());
    matrices.vertex_blend_count = 5;
    matrices.declared_weights_count = 4;
    let mut fog = plain(FfVsFlags::HAS_COLOR1);
    fog.fog_mode = 5;
    let mut first_twice = plain(FfVsFlags::HAS_RHW);
    first_twice.passthrough[..3].copy_from_slice(&[1, 2, 1].map(tangent));
    let mut later_twice = plain(FfVsFlags::HAS_RHW);
    later_twice.passthrough[..3].copy_from_slice(&[1, 2, 2].map(tangent));
    let mut emitter = Emitter::new();
    for (key, cause) in [
        (planes, "more than six clip planes"),
        (matrices, "more than four blended matrices"),
        (fog, "an unknown fog mode"),
        (first_twice, "an element passed on twice"),
        (later_twice, "an element passed on twice"),
    ] {
        let refused = emitter.fixed_vertex(&key).map(drop).err();
        assert_eq!(refused, Some(AirError::Unsupported(cause)));
    }
}

/// A vertex in screen space can pass on eight elements, each in a varying of its own.
#[test]
fn eight_elements_are_passed_on() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set(0, [128.0, 128.0, 0.0, 0.0]);
    for index in 1_u8..16 {
        let value = f32::from(index);
        let row = [value, value + 0.25, value + 0.5, value + 0.75];
        inputs.set_attribute(index.into(), row);
    }
    inputs.set_attribute(POSITION, [64.0, 64.0, 0.5, 1.0]);
    let mut key = plain(FfVsFlags::HAS_RHW);
    key.passthrough = [1, 2, 3, 4, 5, 6, 7, 8].map(tangent);
    vertex("eight elements", &key, &inputs);
}

/// The select of the depth bias has the native code of the MSL stage only without the assumption.
#[test]
fn a_vertex_stage_does_not_assume_finite_numbers() {
    let mut emitter = Emitter::new();
    let metallib = emitter.fixed_vertex(&plain(FfVsFlags::empty()));
    let module = Module::new(metallib.expect("a stage").bytes());
    let attributes = module.function_attributes(&module.functions()[0]);
    assert!(
        attributes.contains(r#""no-infs-fp-math"="false""#),
        "{attributes}"
    );
}
