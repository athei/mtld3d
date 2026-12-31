//! Positions, blending, normals, clip planes and vertices in screen space.

use super::*;

/// The attributes of a blended vertex and the first row of its matrices.
const WEIGHTS: usize = 12;
const INDICES: usize = 13;
const PALETTE: usize = 95;

/// How a stage gets its coordinate, as the key numbers it.
const EYE_NORMAL: u8 = 1;
const EYE_POSITION: u8 = 2;

/// A key whose first coordinate is a vector of eye space.
fn showing(mode: u8, flags: FfVsFlags) -> FfVsKey {
    let mut key = plain(flags);
    key.tex_coord_count = 1;
    key.tci[0] = tci_entry(mode, 0);
    key
}

/// D3D9 multiplies a row with the matrices from the right and takes w as one.
#[test]
fn a_position_goes_through_both_matrices() {
    let mut inputs = vertex_at([1.0, 2.0, 3.0]);
    let eye = [
        [0.0, 2.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 4.0, 0.0],
        [10.0, 20.0, 30.0, 1.0],
    ];
    set_matrix(&mut inputs, EYE, eye);
    // The clip position has 2 z - 63 for z and z for w.
    let projection = [
        [0.0; 4],
        [0.0; 4],
        [0.0, 0.0, 2.0, 1.0],
        [0.0, 0.0, -63.0, 0.0],
    ];
    set_matrix(&mut inputs, PROJECTION, projection);
    let key = showing(EYE_POSITION, FfVsFlags::empty());
    let Some(vertex) = vertex("position", &key, &inputs) else {
        return;
    };
    assert_close("eye", vertex.get("texcoord0"), [12.0, 22.0, 42.0, 0.0]);
    let depth = 0.5;
    assert_close(
        "clip",
        vertex.get("position"),
        [depth, 1.0 / 42.0, 0.0, 0.0],
    );
    assert_close("fog", vertex.get("fog_z"), [depth; 4]);
}

/// The weights of a vertex with their last one implied, for 2 to 4 matrices.
#[test]
fn each_blend_count_implies_the_last_weight() {
    let mut inputs = vertex_at([0.0, 0.0, 5.0]);
    inputs.set_attribute(WEIGHTS, [0.5, 0.25, 0.125, 9.0]);
    inputs.set_attribute(INDICES, [3.0, 1.0, 2.0, 0.0]);
    for (bone, x) in [16.0, 160.0, 1600.0, 16000.0].into_iter().enumerate() {
        set_matrix(&mut inputs, PALETTE + 4 * bone, translation([x, 0.0, 0.0]));
    }
    let sequential = [
        (2, products([(0.5, 16.0), (0.5, 160.0)])),
        (3, products([(0.5, 16.0), (0.25, 160.0), (0.25, 1600.0)])),
        (
            4,
            products([
                (0.5, 16.0),
                (0.25, 160.0),
                (0.125, 1600.0),
                (0.125, 16000.0),
            ]),
        ),
    ];
    let indexed = [
        (1, 16000.0),
        (2, products([(0.5, 16000.0), (0.5, 160.0)])),
        (3, products([(0.5, 16000.0), (0.25, 160.0), (0.25, 1600.0)])),
        (
            4,
            products([
                (0.5, 16000.0),
                (0.25, 160.0),
                (0.125, 1600.0),
                (0.125, 16.0),
            ]),
        ),
    ];
    let has_indices = FfVsFlags::DECLARED_INDICES;
    let is_indexed = has_indices | FfVsFlags::VERTEX_BLEND_INDEXED;
    let cases = [
        (FfVsFlags::empty(), &sequential[..]),
        (has_indices, &sequential[..]),
        (is_indexed, &indexed[..]),
    ];
    for (flags, counts) in cases {
        for &(count, x) in counts {
            let mut key = showing(EYE_POSITION, flags);
            key.vertex_blend_count = count;
            key.declared_weights_count = count - 1;
            let name = format!("{flags:?} {count}");
            let Some(vertex) = vertex(&name, &key, &inputs) else {
                return;
            };
            assert_close(&name, vertex.get("texcoord0"), [x, 0.0, 5.0, 0.0]);
        }
    }
}

/// An index is a whole number of the palette, whatever format it comes in.
#[test]
fn a_matrix_index_stays_in_the_palette() {
    let mut inputs = vertex_at([0.0; 3]);
    set_matrix(&mut inputs, PALETTE, translation([1.0, 0.0, 0.0]));
    set_matrix(&mut inputs, PALETTE + 39 * 4, translation([39.0, 0.0, 0.0]));
    let mut key = showing(
        EYE_POSITION,
        FfVsFlags::DECLARED_INDICES | FfVsFlags::VERTEX_BLEND_INDEXED,
    );
    key.vertex_blend_count = 1;
    for (index, x) in [
        (0.0, 1.0),
        (39.0, 39.0),
        (38.75, 39.0),
        (200.0, 39.0),
        (-5.0, 1.0),
    ] {
        inputs.set_attribute(INDICES, [index; 4]);
        let name = format!("index {index}");
        let Some(vertex) = vertex(&name, &key, &inputs) else {
            return;
        };
        assert_close(&name, vertex.get("texcoord0"), [x, 0.0, 0.0, 0.0]);
    }
}

/// A normal goes through the inverse transpose, which keeps it at right angles to a surface.
#[test]
fn a_normal_takes_the_inverse_of_the_matrix() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set_attribute(NORMAL, [3.0, 4.0, 2.0, 0.0]);
    // Rows of the inverse of the upper block times the normal.
    let matrix = [
        [0.0, 2.0, 0.0, 0.0],
        [-4.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.0],
        [5.0, 6.0, 7.0, 1.0],
    ];
    set_matrix(&mut inputs, EYE, matrix);
    let key = showing(EYE_NORMAL, FfVsFlags::HAS_NORMAL);
    let Some(own) = vertex("normal", &key, &inputs) else {
        return;
    };
    assert_close("normal", own.get("texcoord0"), [-1.0, 1.5, 4.0, 0.0]);

    let key = showing(
        EYE_NORMAL,
        FfVsFlags::HAS_NORMAL | FfVsFlags::NORMALIZE_NORMALS,
    );
    let Some(unit) = vertex("unit normal", &key, &inputs) else {
        return;
    };
    let length = (1.0_f32 + 2.25 + 16.0).sqrt();
    assert_close(
        "unit normal",
        unit.get("texcoord0"),
        [-1.0 / length, 1.5 / length, 4.0 / length, 0.0],
    );
}

/// The inverse is the one of the whole matrix, whose last column counts too.
#[test]
fn a_projective_matrix_has_its_own_inverse() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set_attribute(NORMAL, [1.0, 2.0, 3.0, 0.0]);
    // z' = z + w and w' = z + 2 w, whose inverse has a 2 for z.
    let matrix = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0, 2.0],
    ];
    set_matrix(&mut inputs, EYE, matrix);
    // The w of eye space is 2, and the vertex stays at the centre.
    let key = showing(EYE_NORMAL, FfVsFlags::HAS_NORMAL);
    let Some(vertex) = vertex("projective", &key, &inputs) else {
        return;
    };
    assert_close("projective", vertex.get("texcoord0"), [1.0, 2.0, 6.0, 0.0]);
}

/// Every element of a matrix counts, in the inverse and in its determinant.
///
/// The first is the product of two triangular matrices with ones on their
/// diagonals, so its determinant is one and its inverse has whole numbers.
/// The others shrink and mirror.
#[test]
fn a_normal_takes_the_inverse_of_any_matrix() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set_attribute(NORMAL, [1.0, 2.0, 3.0, 0.0]);
    let full = [
        [1.0, 1.0, 2.0, -1.0],
        [2.0, 3.0, 5.0, 0.0],
        [-1.0, 0.0, 0.0, 2.0],
        [1.0, -1.0, 1.0, -5.0],
    ];
    let scale = |[x, y, z]: [f32; 3]| {
        let mut matrix = translation([1.0, 0.0, 0.0]);
        [matrix[0][0], matrix[1][1], matrix[2][2]] = [x, y, z];
        matrix
    };
    let key = showing(EYE_NORMAL, FfVsFlags::HAS_NORMAL);
    // The first lane of the position in eye space is one, and stands for w here.
    inputs.set(PROJECTION + 2, [0.5, 0.0, 0.0, 0.0]);
    inputs.set(PROJECTION + 3, [1.0, 0.0, 0.0, 0.0]);
    for (name, matrix, expected) in [
        ("full", full, [-13.0, 11.0, -1.0, 0.0]),
        ("small", scale([0.01; 3]), [100.0, 200.0, 300.0, 0.0]),
        ("mirror", scale([-2.0, 1.0, 1.0]), [-0.5, 2.0, 3.0, 0.0]),
    ] {
        set_matrix(&mut inputs, EYE, matrix);
        let Some(vertex) = vertex(name, &key, &inputs) else {
            return;
        };
        assert_close(name, vertex.get("texcoord0"), expected);
    }
}

/// The matrix of a world that scales by `scale` ahead of a turn, seen from a distance of five.
fn turned(scale: [f32; 3]) -> [[f32; 4]; 4] {
    let (sin, cos) = 0.7_f32.sin_cos();
    let (tilt_sin, tilt_cos) = 0.4_f32.sin_cos();
    let mut matrix = translation([0.0, 0.0, 5.0]);
    let turn = [
        [cos, sin * tilt_cos, sin * tilt_sin],
        [-sin, cos * tilt_cos, cos * tilt_sin],
        [0.0, -tilt_sin, tilt_cos],
    ];
    for ((row, turn), scale) in matrix.iter_mut().zip(turn).zip(scale) {
        row[..3].copy_from_slice(&turn.map(|lane| lane * scale));
    }
    matrix
}

/// A matrix has an inverse however small or flat it is, up to the range of a float.
///
/// The normal divided by the scales takes the turn. The software and the
/// reference device of D3D9 give the same numbers.
#[test]
fn a_tiny_matrix_has_an_inverse() {
    let own = [0.6, -0.5, 0.4];
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set_attribute(NORMAL, [own[0], own[1], own[2], 0.0]);
    let key = showing(EYE_NORMAL, FfVsFlags::HAS_NORMAL);
    let turn = turned([1.0; 3]);
    for scale in [
        [1.0; 3],
        [1e-3; 3],
        [9e-5; 3],
        [1e-5; 3],
        [1e-11; 3],
        [1e-12; 3],
        [1.0, 1.0, 1e-5],
        [1.0, 1e-6, 1e-6],
        [1.0, 1.0, 1e-12],
        [1.0, 1.0, 1e-30],
    ] {
        set_matrix(&mut inputs, EYE, turned(scale));
        let name = format!("{scale:?}");
        let Some(vertex) = vertex(&name, &key, &inputs) else {
            return;
        };
        let normal = vertex.get("texcoord0");
        let parts: [f32; 3] = std::array::from_fn(|row| own[row] / scale[row]);
        let expected: [f32; 3] = std::array::from_fn(|lane| {
            products([0, 1, 2].map(|row| (parts[row], turn[row][lane])))
        });
        let size = expected.map(f32::abs).into_iter().fold(0.0, f32::max);
        for (lane, expected) in normal.into_iter().zip(expected) {
            let distance = (lane - expected).abs();
            assert!(
                distance <= size * 1e-5,
                "{name}: {normal:?}, not {expected:?}"
            );
        }
    }
}

/// The normal of a determinant next to zero has no infinite lane and none without a number.
#[test]
fn a_normal_stays_in_range_next_to_a_singular_matrix() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set_attribute(NORMAL, [0.6, -0.64, 0.48, 0.0]);
    let has_normal = FfVsFlags::HAS_NORMAL;
    for step in 0..24_u8 {
        let part = f32::from(step).mul_add(-0.125, 1.0).exp2();
        let scales = [
            [3e-13 * part; 3],
            [1.0, 1.0, 3e-38 * part],
            [1.0, 2e-19 * part, 2e-19],
            [1e3, 1e3, 3e-38 * part],
        ];
        for scale in scales {
            set_matrix(&mut inputs, EYE, turned(scale));
            for flags in [has_normal, has_normal | FfVsFlags::NORMALIZE_NORMALS] {
                let Some(vertex) = Vertex::of(&showing(EYE_NORMAL, flags), &inputs) else {
                    return;
                };
                let normal = vertex.get("texcoord0");
                let is_finite = normal.into_iter().all(f32::is_finite);
                assert!(is_finite, "{scale:?}, {flags:?}: {normal:?}");
            }
        }
    }
}

/// A matrix whose determinant is zero leaves the normal as it is.
///
/// One lies in a plane, one is flat ahead of a turn, and the determinant of
/// one is below the numbers a float holds in full.
#[test]
fn a_singular_matrix_leaves_the_normal() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set_attribute(NORMAL, [1.0, 2.0, 2.0, 0.0]);
    let mut plane = IDENTITY;
    plane[0] = [0.0, 5.0, 0.0, 0.0];
    let has_normal = FfVsFlags::HAS_NORMAL;
    for (name, matrix) in [
        ("plane", plane),
        ("flat", turned([1.0, 1.0, 0.0])),
        ("tiny", turned([2e-13; 3])),
    ] {
        set_matrix(&mut inputs, EYE, matrix);
        for (flags, length) in [
            (has_normal, 1.0),
            (has_normal | FfVsFlags::NORMALIZE_NORMALS, 3.0),
        ] {
            let name = format!("{name}, {flags:?}");
            let Some(vertex) = vertex(&name, &showing(EYE_NORMAL, flags), &inputs) else {
                return;
            };
            let expected = [1.0 / length, 2.0 / length, 2.0 / length, 0.0];
            assert_close(&name, vertex.get("texcoord0"), expected);
        }
    }
}

/// The normal of a blended vertex is blended over the upper blocks of its matrices.
#[test]
fn a_blended_normal_takes_the_matrices() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set_attribute(NORMAL, [1.0, 2.0, 3.0, 0.0]);
    inputs.set_attribute(WEIGHTS, [0.25, 0.0, 0.0, 0.0]);
    let mut first = translation([9.0; 3]);
    first[0][0] = 4.0;
    set_matrix(&mut inputs, PALETTE, first);
    let mut second = translation([9.0; 3]);
    second[1] = [8.0, 0.0, 0.0, 0.0];
    set_matrix(&mut inputs, PALETTE + 4, second);
    let mut key = showing(EYE_NORMAL, FfVsFlags::HAS_NORMAL);
    key.vertex_blend_count = 2;
    key.declared_weights_count = 1;
    let Some(vertex) = vertex("blended", &key, &inputs) else {
        return;
    };
    let x = products([(0.25, 4.0), (0.75, 17.0)]);
    assert_close("blended", vertex.get("texcoord0"), [x, 0.5, 3.0, 0.0]);
}

/// Without a direction there is nothing to normalize; the twin returns no number.
#[test]
fn a_normal_of_zero_stays_zero() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set_attribute(NORMAL, [0.0; 4]);
    let key = showing(
        EYE_NORMAL,
        FfVsFlags::HAS_NORMAL | FfVsFlags::NORMALIZE_NORMALS,
    );
    let Some(vertex) = Vertex::of(&key, &inputs) else {
        return;
    };
    assert_eq!(vertex.get("texcoord0"), [0.0; 4]);
}

/// Each plane cuts by the position in world space, and only the planes the draw has.
#[test]
fn a_clip_plane_cuts_in_world_space() {
    let mut inputs = vertex_at([1.0, 2.0, 3.0]);
    inputs.inverse_view = columns(translation([10.0, 20.0, 40.0]));
    for plane in 0..6_u8 {
        // x + y - z = 11 + 22 - 43 at the vertex.
        for (distance, is_drawn) in [(10.5, true), (9.5, false)] {
            inputs.clip = [[0.0, 0.0, 0.0, 1.0]; 6];
            inputs.clip[usize::from(plane)] = [1.0, 1.0, -1.0, distance];
            for (count, is_drawn) in [(plane, true), (plane + 1, is_drawn)] {
                let mut key = plain(FfVsFlags::empty());
                key.clip_plane_count = count;
                let Some(vertex) = Vertex::of(&key, &inputs) else {
                    return;
                };
                let name = format!("plane {plane} of {count} at {distance}");
                assert_eq!(vertex.size > 0, is_drawn, "{name}");
            }
        }
    }
}

/// The bias moves no vertex across the near plane, not even one that lies on it.
#[test]
fn a_bias_leaves_a_vertex_on_the_near_plane() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set(PROJECTION + 2, [0.0; 4]);
    inputs.fixup[4] = -0.125;
    let Some(vertex) = vertex("near plane", &plain(FfVsFlags::empty()), &inputs) else {
        return;
    };
    assert_eq!(vertex.get("position"), [0.0, 1.0, 0.0, 0.0]);
}

/// A vertex in screen space has its pixel, its depth and the reciprocal of w.
#[test]
fn a_pretransformed_vertex_lands_on_its_pixel() {
    let mut inputs = vertex_at([0.0; 3]);
    // A viewport as large as the target, whose origin moves nothing on the screen.
    inputs.set(0, [128.0, 128.0, 0.0, 0.0]);
    inputs.set_attribute(POSITION, [10.0, 20.0, 0.25, 0.5]);
    inputs.set_attribute(COLORS, [0.25, 0.5, 0.75, 1.0]);
    inputs.set_attribute(COLORS + 1, [0.125, 0.0, 1.0, 0.5]);
    inputs.point[0] = 7.0;
    let key = plain(FfVsFlags::HAS_RHW | FfVsFlags::HAS_COLOR0 | FfVsFlags::HAS_COLOR1);
    let Some(vertex) = vertex("screen", &key, &inputs) else {
        return;
    };
    // The point of seven pixels has its centre at (10.5, 20.5), the centre of the pixel.
    assert_eq!((vertex.place, vertex.size), ([7, 17], 7));
    assert_close("position", vertex.get("position"), [0.25, 0.5, 0.0, 0.0]);
    assert_close("color0", vertex.get("color0"), [0.25, 0.5, 0.75, 1.0]);
    assert_close("color1", vertex.get("color1"), [0.125, 0.0, 1.0, 0.5]);
}

/// The draw decides whether a depth past the far plane is limited.
#[test]
fn a_pretransformed_depth_is_limited_where_the_draw_asks() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set(0, [128.0, 128.0, 0.0, 0.0]);
    inputs.set_attribute(POSITION, [10.0, 20.0, 1.5, 1.0]);
    let key = plain(FfVsFlags::HAS_RHW);
    for (clamp, depth) in [(1.0, 1.0), (0.0, 1.5)] {
        inputs.fixup[2] = clamp;
        let name = format!("clamp {clamp}");
        let Some(vertex) = vertex(&name, &key, &inputs) else {
            return;
        };
        assert_close(&name, vertex.get("position"), [depth, 1.0, 0.0, 0.0]);
    }
}

/// The coordinates of a pretransformed vertex take no matrix and a divisor of one.
#[test]
fn a_pretransformed_vertex_keeps_its_coordinates() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set(0, [128.0, 128.0, 0.0, 0.0]);
    inputs.set_attribute(POSITION, [64.0, 64.0, 0.25, 1.0]);
    inputs.set_attribute(SETS, [1.0, 2.0, 3.0, 4.0]);
    for (size, expected) in [
        (1, [1.0, 0.0, 0.0, 1.0]),
        (2, [1.0, 2.0, 0.0, 1.0]),
        (3, [1.0, 2.0, 3.0, 1.0]),
        (4, [1.0, 2.0, 3.0, 4.0]),
    ] {
        let mut key = plain(FfVsFlags::HAS_RHW);
        key.input_tex_coord_count = 1;
        key.tex_coord_count = 2;
        key.tex_coord_dims[0] = size;
        key.tci[1] = tci_entry(0, 1);
        key.tt_flags = [3; 8];
        let name = format!("{size} lanes");
        let Some(vertex) = vertex(&name, &key, &inputs) else {
            return;
        };
        assert_close(&name, vertex.get("texcoord0"), expected);
        assert_close(&name, vertex.get("texcoord1"), [0.0; 4]);
    }
}

/// The depth bias and the scale of the target count as in a programmable stage.
#[test]
fn a_depth_bias_moves_the_vertex() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.fixup[4] = 0.125;
    let Some(vertex) = vertex("bias", &plain(FfVsFlags::empty()), &inputs) else {
        return;
    };
    assert_close("bias", vertex.get("position"), [0.625, 1.0, 0.0, 0.0]);
    assert_close("fog", vertex.get("fog_z"), [0.5; 4]);
}

/// Passes that draw one mesh with both languages meet at the same depth, to the bit.
#[test]
fn a_position_has_the_bits_of_the_twin() {
    let mut keys = vec![plain(FfVsFlags::empty()), plain(FfVsFlags::HAS_RHW)];
    for count in 1..=4 {
        for flags in [
            FfVsFlags::empty(),
            FfVsFlags::DECLARED_INDICES | FfVsFlags::VERTEX_BLEND_INDEXED,
        ] {
            let mut key = plain(flags);
            key.vertex_blend_count = count;
            key.declared_weights_count = count - 1;
            keys.push(key);
        }
    }
    let mut emitter = Emitter::new();
    for key in &keys {
        let mut drawn = 0;
        for seed in 1..=12 {
            let mut inputs = Inputs::new(seed);
            for (vertex, position) in inputs.attributes.chunks_mut(64).enumerate() {
                let place = f32::from(u8::try_from(vertex).expect("at most 256 vertices"));
                position[INDICES * 4..][..4].copy_from_slice(&[place % 7.0; 4]);
            }
            if key.has_rhw() {
                inputs.set(0, [1.7, 2.3, -0.4, -0.6]);
            }
            let shader = VertexShader::Fixed(key);
            let comparison = scene::compare_vertex_shader(&mut emitter, &shader, false, &inputs);
            let Some(comparison) = comparison.expect("a stage") else {
                return;
            };
            let bits = |pixels: &scene::Pixels| -> Vec<_> {
                let depth = pixels.last().expect("the depth");
                depth.iter().map(|pixel| pixel[0].to_bits()).collect()
            };
            let air = bits(&comparison.air);
            drawn += air.iter().filter(|&&depth| depth != air[0]).count();
            assert!(air == bits(&comparison.msl), "{key:?}, seed {seed}");
        }
        assert!(drawn > 1000, "{key:?}: {drawn} pixels");
    }
}
