//! Values of the fixed-function stages against numbers derived from D3D9.
//!
//! Every draw is compared with its MSL twin too, except where the two differ
//! on purpose; those tests say so.

use super::super::{
    Emitter,
    tests::{
        metal::Image,
        scene::{self, Inputs, Vertex, VertexShader, is_close},
    },
};
use crate::dxso::{
    FfPsKey, FfStage, FfStageFlags, FfStageResult, FfVsFlags, FfVsKey, VariantFlags, VariantKey,
    tci_entry,
};

mod coordinates;
mod distance;
mod lighting;
mod pixel;
mod refusals;
mod stages;
mod transform;

const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// The attribute of the position, the normal, the first colour and the first set.
const POSITION: usize = 0;
const NORMAL: usize = 1;
const COLORS: usize = 2;
const SETS: usize = 4;

/// The first row of the matrix into eye space and of the projection.
const EYE: usize = 0;
const PROJECTION: usize = 4;

/// The key of an unlit vertex with a position alone.
fn plain(flags: FfVsFlags) -> FfVsKey {
    FfVsKey {
        flags,
        input_tex_coord_count: 0,
        tex_coord_count: 0,
        light_active_mask: 0,
        light_directional_mask: 0,
        light_spot_mask: 0,
        diffuse_source: 0,
        ambient_source: 0,
        specular_source: 0,
        emissive_source: 0,
        fog_mode: 0,
        tci: [0; 8],
        passthrough: [0; _],
        tex_coord_dims: [0; 8],
        tt_flags: [0; 8],
        vertex_blend_count: 0,
        declared_weights_count: 0,
        clip_plane_count: 0,
        reserved: 0,
    }
}

/// The columns of a D3D9 matrix, which multiplies a row from the right.
fn columns(matrix: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    std::array::from_fn(|column| matrix.map(|row| row[column]))
}

/// Put a matrix into the constants, a row for each of its columns.
fn set_matrix(inputs: &mut Inputs, first: usize, matrix: [[f32; 4]; 4]) {
    for (row, column) in columns(matrix).into_iter().enumerate() {
        inputs.set(first + row, column);
    }
}

/// A move by `offset`.
fn translation(offset: [f32; 3]) -> [[f32; 4]; 4] {
    let mut matrix = IDENTITY;
    matrix[3][..3].copy_from_slice(&offset);
    matrix
}

/// A vertex at `position` that eye space keeps, projected to the centre at a depth of 0.5.
///
/// Every other constant is zero. The point is eleven pixels wide.
fn vertex_at(position: [f32; 3]) -> Inputs {
    let mut inputs = Inputs::new(1);
    for row in 0..256 {
        inputs.set(row, [0.0; 4]);
    }
    let [x, y, z] = position;
    inputs.set_attribute(POSITION, [x, y, z, 7.0]);
    set_matrix(&mut inputs, EYE, IDENTITY);
    inputs.set(PROJECTION + 2, [0.0, 0.0, 0.0, 0.5]);
    inputs.set(PROJECTION + 3, [0.0, 0.0, 0.0, 1.0]);
    inputs.fixup = [0.0, 0.0, 1.0, 1.0, 0.0];
    inputs.point = [11.0, 1.0, 64.0, 0.0];
    inputs.inverse_view = IDENTITY;
    inputs
}

/// Fail unless both stages drew the same and drew something.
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

/// What the stage of a key returns, after a comparison with its twin.
///
/// `None` without a Metal device.
fn vertex(name: &str, key: &FfVsKey, inputs: &Inputs) -> Option<Vertex> {
    let shader = VertexShader::Fixed(key);
    let comparison = scene::compare_vertex_shader(&mut Emitter::new(), &shader, true, inputs);
    assert_agreement(&comparison.expect("a stage")?, name);
    Vertex::of(key, inputs)
}

/// The key of a cascade.
fn cascade<const N: usize>(stages: [FfStage; N]) -> FfPsKey {
    let mut key = FfPsKey {
        stages: [FfStage {
            color_op: 1,
            ..FfStage::default()
        }; 8],
        specular_add: false,
        tt_projected_mask: 0,
    };
    key.stages[..N].copy_from_slice(&stages);
    key
}

/// The colour a cascade draws at the centre, after a comparison with its twin.
///
/// `None` without a Metal device.
fn color(name: &str, key: &FfPsKey, variant: VariantKey, inputs: &Inputs) -> Option<[f32; 4]> {
    pixels(name, key, variant, inputs).map(|pixels| center(&pixels))
}

/// As [`color`], with every pixel.
fn pixels(
    name: &str,
    key: &FfPsKey,
    variant: VariantKey,
    inputs: &Inputs,
) -> Option<scene::Pixels> {
    let comparison = scene::compare_fixed_pixel(&mut Emitter::new(), key, variant, inputs);
    let comparison = comparison.expect("a stage")?;
    assert_agreement(&comparison, name);
    Some(comparison.air)
}

/// The first target at the centre.
fn center(pixels: &scene::Pixels) -> [f32; 4] {
    let target = &pixels[0];
    target[target.len() / 2 + target.len().isqrt() / 2]
}

/// The sum of the products of each pair.
fn products<const N: usize>(terms: [(f32, f32); N]) -> f32 {
    terms.into_iter().map(|(a, b)| a * b).sum()
}

fn assert_close(name: &str, result: [f32; 4], expected: [f32; 4]) {
    let is_equal = result.iter().zip(expected).all(|(&a, b)| is_close(a, b));
    assert!(is_equal, "{name}: {result:?}, not {expected:?}");
}
