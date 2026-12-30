//! Lowers shaders and compares what they draw with their MSL twins.
//!
//! Every result is also held against D3D9: against a number in the test, or
//! against the interpreter in [`reference`]. [`scene`] has the draws and
//! [`program`] the bytecode.

use super::super::{
    AirError, Emitter, MAX_SIZE,
    tests::{
        program::{self, Program, Src, c, oc, v},
        reference,
        scene::{self, Inputs, Pixels, is_close},
    },
};
use crate::dxso::{DeclUsage, DxsoProgram, VariantKey, VsSamplerKinds};

mod flow;
mod linkage;
mod nesting;
mod opcodes;
mod products;
mod refusals;
mod registers;
mod samples;
mod sm1;
mod sm1_textures;
mod variants;

/// The properties of a draw that decide a vertex shader's variant.
type VertexKey = (u16, u8, VsSamplerKinds);

/// Every attribute, no clip planes and 2D textures.
const PLAIN: VertexKey = (
    u16::MAX,
    0,
    VsSamplerKinds {
        volume_mask: 0,
        cube_mask: 0,
        lod_table: false,
    },
);

/// Two targets, both written.
fn two_colors() -> VariantKey {
    VariantKey {
        color_out_mask: 0b11,
        ..VariantKey::default()
    }
}

/// Fail unless both shaders drew the same.
fn assert_agreement(comparison: &scene::Comparison, name: &str) {
    let result = comparison.agreement();
    assert!(result.drawn > 0, "{name}: nothing drawn");
    assert_eq!(
        (result.different, result.not_finite),
        (0, 0),
        "{name}: {:?}",
        result.examples
    );
}

/// Draw a pixel shader and its twin, hold them against each other and D3D9, and return the pixels.
///
/// `None` without a Metal device.
fn agree(
    name: &str,
    program: &DxsoProgram,
    variant: VariantKey,
    inputs: &Inputs,
) -> Option<Pixels> {
    let comparison = scene::compare_pixel(&mut Emitter::new(), program, variant, inputs);
    let comparison = comparison.unwrap_or_else(|error| panic!("{name}: {error:?}"))?;
    assert_agreement(&comparison, name);
    reference::assert_pixels(name, program, variant, inputs, &comparison.air);
    Some(comparison.air)
}

/// As [`agree`], for a vertex shader.
fn agree_vertex(
    name: &str,
    program: &DxsoProgram,
    key: VertexKey,
    inputs: &Inputs,
) -> Option<Pixels> {
    let comparison = scene::compare_vertex(&mut Emitter::new(), program, key, inputs);
    let comparison = comparison.unwrap_or_else(|error| panic!("{name}: {error:?}"))?;
    assert_agreement(&comparison, name);
    reference::assert_vertices(name, program, key, inputs, &comparison.air);
    Some(comparison.air)
}

fn assert_close(name: &str, result: [f32; 4], expected: [f32; 4]) {
    let is_equal = result.iter().zip(expected).all(|(&a, b)| is_close(a, b));
    assert!(is_equal, "{name}: {result:?}, not {expected:?}");
}

/// A `ps_3_0` prologue with texture coordinates 0 to 3 in `v0` to `v3`.
fn pixel_with_inputs() -> Program {
    (0..4).fold(Program::pixel(3), |program, index| {
        program.declare(DeclUsage::Texcoord, index, v(index).all())
    })
}
