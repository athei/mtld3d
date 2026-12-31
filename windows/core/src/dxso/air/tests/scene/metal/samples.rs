//! Draws of triangles on Metal with several samples per pixel.

use std::fmt::Write;

use super::{
    super::{
        super::{
            image::{CLEAR, Image},
            metal::{self, Draw, Source, Targets},
        },
        Inputs, PIXEL_SIZE, PixelShader, Random, SLOTS, VERTEX_FLOATS, Varyings,
    },
    floats,
};
use crate::dxso::{
    DxsoProgram, VS_ENTRY, VariantKey,
    air::{AirError, Emitter},
};

/// An MSL vertex stage whose varyings are one in the lane of the corner's number and in the last.
fn primary_vertex_stage(varyings: &Varyings) -> String {
    let mut source = varyings.returned();
    let _ = writeln!(
        source,
        "vertex Varyings {VS_ENTRY}(constant float4 *in [[buffer(0)]], uint id [[vertex_id]]) {{\n    \
         Varyings out;\n    out.position = in[id * 16];\n    out.point_size = 1.0;\n    \
         out.fog_z = 0.0;"
    );
    for (name, _) in &varyings.0 {
        if !["position", "point_size", "fog_z"].contains(&name.as_str()) {
            let _ = writeln!(
                source,
                "    out.{name} = float4(id % 3 == 0, id % 3 == 1, id % 3 == 2, id % 3 == 0);"
            );
        }
    }
    source.push_str("    return out;\n}\n");
    source
}

/// A pixel of a triangle drawn with several samples.
pub struct Pixel {
    /// The share each corner has in the centre, below zero for a centre the triangle misses.
    pub center: [f32; 3],
    /// What the samples the triangle covers have; a pixel has at least one.
    pub samples: Vec<[f32; 4]>,
}

/// Draw a triangle whose corners have a primary colour each in every varying.
///
/// The fourth lane of a varying is as the first.
pub fn draw_primaries(
    emitter: &mut Emitter,
    shader: &PixelShader<'_>,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Vec<Pixel>, AirError> {
    const CORNERS: [[f32; 2]; 3] = [[-0.95, -0.9], [0.9, 0.97], [0.2, -0.3]];
    const W: f32 = 1.0;
    let area = |[a, b, c]: [[f32; 2]; 3]| {
        (b[0] - a[0]).mul_add(c[1] - a[1], -((c[0] - a[0]) * (b[1] - a[1])))
    };
    let air = shader.air(emitter, variant)?;
    let vertex = primary_vertex_stage(&shader.varyings(variant));
    let corners = CORNERS.map(|[x, y]| [x, y, 0.5, W]);
    let count = metal::SAMPLES;
    let drawn = draw_corners(&vertex, &Source::Air(&air), count, &corners, inputs);
    let drawn = drawn.expect("every GPU draws with four samples");
    let sides = (0..PIXEL_SIZE * PIXEL_SIZE).map(|at| [at % PIXEL_SIZE, at / PIXEL_SIZE]);
    let pixels = sides.zip(drawn.chunks(count));
    let pixels = pixels.map(|([x, y], samples)| {
        let place = |at: usize| {
            let at = u8::try_from(at).expect("a small target");
            f32::from(at).mul_add(0.125, -0.9375)
        };
        let center = [0, 1, 2].map(|corner| {
            let mut corners = CORNERS;
            corners[corner] = [place(x), -place(y)];
            area(corners) / area(CORNERS)
        });
        let samples = samples.iter().filter(|sample| sample[0] > CLEAR);
        Pixel {
            center,
            samples: samples.copied().collect(),
        }
    });
    Ok(pixels.filter(|pixel| !pixel.samples.is_empty()).collect())
}

/// The samples of the first target after a draw of triangles with these corners.
///
/// `None` for a device without targets of `count` samples.
fn draw_corners(
    vertex: &str,
    pixel: &Source<'_>,
    count: usize,
    corners: &[[f32; 4]],
    inputs: &Inputs,
) -> Option<Vec<[f32; 4]>> {
    let mut vertices = vec![0.0; corners.len() * VERTEX_FLOATS];
    for (vertex, corner) in vertices.chunks_mut(VERTEX_FLOATS).zip(corners) {
        vertex[..4].copy_from_slice(corner);
    }
    let call = Draw {
        size: PIXEL_SIZE,
        vertex: vec![floats(0, &vertices)],
        pixel: inputs.pixel_buffers(),
        textures: vec![Image::Varied; SLOTS],
        points: false,
        tile: None,
    };
    let targets = Targets {
        attributes: 0,
        colors: 1,
    };
    let drawn = metal::draw_samples(&Source::Msl(vertex), pixel, &targets, count, &call);
    drawn.into_iter().next()
}

/// The samples a shader and a twin of it draw, with the varyings in `covered` at the centroid.
///
/// The twin has Metal find that place, with `[[centroid_perspective]]`. The
/// triangles are large, about a pixel wide and smaller, and seen in
/// perspective. `count` is the number of samples per pixel, and the result is
/// `None` for a device without targets of that many.
pub fn draw_centroids(
    emitter: &mut Emitter,
    [program, twin]: [&DxsoProgram; 2],
    covered: &[&str],
    (variant, count): (VariantKey, usize),
) -> Result<Option<[Vec<[f32; 4]>; 2]>, AirError> {
    let inputs = Inputs::new(1);
    let mut random = Random::new(9);
    let mut corners = Vec::new();
    for (triangles, size) in [(3, 1.5), (60, 0.2), (400, 0.04)] {
        for _ in 0..triangles {
            let [x, y] = [0; 2].map(|_| random.between(-1.0, 1.0));
            corners.extend([0; 3].map(|_| {
                let w = random.between(0.5, 4.0);
                let [x, y] = [x, y].map(|at| (at + random.between(-size, size)) * w);
                [x, y, 0.5 * w, w]
            }));
        }
    }
    let air = PixelShader::Program(program).air(emitter, variant)?;
    let twin = PixelShader::Program(twin);
    let vertex = primary_vertex_stage(&twin.varyings(variant));
    let mut twin = twin.msl(variant);
    for name in covered {
        let member = format!("float4 {name};");
        assert!(twin.contains(&member), "{name} is no varying of the twin");
        twin = twin.replace(&member, &format!("float4 {name} [[centroid_perspective]];"));
    }
    let [Some(air), Some(twin)] = [Source::Air(&air), Source::Msl(&twin)]
        .map(|pixel| draw_corners(&vertex, &pixel, count, &corners, &inputs))
    else {
        return Ok(None);
    };
    Ok(Some([air, twin]))
}
