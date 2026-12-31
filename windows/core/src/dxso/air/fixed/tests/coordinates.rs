//! The coordinate of each stage: its source, its matrix and its divisor.

use super::*;

/// How a stage gets its coordinate, as the key numbers it.
const EYE_NORMAL: u8 = 1;
const EYE_POSITION: u8 = 2;
const EYE_REFLECTION: u8 = 3;
const SPHERE_MAP: u8 = 4;
/// A number D3D9 gives no meaning.
const UNDEFINED: u8 = 5;

/// The first row of the matrix of stage 0.
const TEXTURE: usize = 63;
const PROJECTED: u8 = 0x10;

/// A set of a vertex goes to each stage that names it.
#[test]
fn a_stage_reads_the_set_it_names() {
    let mut inputs = vertex_at([0.0; 3]);
    let mut key = plain(FfVsFlags::empty());
    key.input_tex_coord_count = 8;
    key.tex_coord_count = 8;
    key.tex_coord_dims = [4; 8];
    let sets = [3, 7, 0, 5, 1, 1, 6, 2];
    for (stage, set) in sets.into_iter().enumerate() {
        key.tci[stage] = tci_entry(0, set);
        let value = f32::from(set) + 1.0;
        inputs.set_attribute(SETS + usize::from(set), [value, -value, 0.5, value * 8.0]);
    }
    key.tci[7] = tci_entry(UNDEFINED, 2);
    let Some(vertex) = vertex("sets", &key, &inputs) else {
        return;
    };
    for (stage, set) in sets.into_iter().enumerate() {
        let value = f32::from(set) + 1.0;
        let name = format!("texcoord{stage}");
        assert_close(&name, vertex.get(&name), [value, -value, 0.5, value * 8.0]);
    }
}

/// A stage without its set and one past the last coordinate read zeros.
#[test]
fn a_set_the_vertex_lacks_is_zero() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set_attribute(SETS, [1.0; 4]);
    let mut key = plain(FfVsFlags::empty());
    key.input_tex_coord_count = 1;
    key.tex_coord_count = 2;
    key.tex_coord_dims[0] = 2;
    key.tci = [0, 1, 0, 0, 0, 0, 0, 0];
    key.tt_flags[1] = 4 | PROJECTED;
    set_matrix(&mut inputs, TEXTURE + 4, [[1.0; 4]; 4]);
    let Some(vertex) = vertex("sets", &key, &inputs) else {
        return;
    };
    for (name, expected) in [
        ("texcoord0", [1.0, 1.0, 0.0, 0.0]),
        ("texcoord1", [0.0; 4]),
        ("texcoord2", [0.0; 4]),
        ("texcoord15", [0.0; 4]),
    ] {
        assert_close(name, vertex.get(name), expected);
    }
}

/// The generated coordinates of a vertex at (3, 0, 4) with a normal of (0, 0, -1).
///
/// The direction from the eye is (0.6, 0, 0.8) and its reflection R is
/// (0.6, 0, -0.8). A sphere map has R.xy / m + 0.5 with
/// m = 2 |R - (0, 0, 1)| = 2 sqrt(3.6).
#[test]
fn each_generated_coordinate_comes_from_eye_space() {
    let mut inputs = vertex_at([3.0, 0.0, 4.0]);
    inputs.set_attribute(NORMAL, [0.0, 0.0, -1.0, 0.0]);
    let sphere = 0.6 / (2.0 * 3.6_f32.sqrt()) + 0.5;
    let cases = [
        (EYE_NORMAL, [0.0, 0.0, -1.0, 0.0]),
        (EYE_POSITION, [3.0, 0.0, 4.0, 0.0]),
        (EYE_REFLECTION, [0.6, 0.0, -0.8, 0.0]),
        (SPHERE_MAP, [sphere, 0.5, 0.0, 0.0]),
    ];
    let mut key = plain(FfVsFlags::HAS_NORMAL);
    key.tex_coord_count = 4;
    for (stage, (mode, _)) in cases.into_iter().enumerate() {
        key.tci[stage] = tci_entry(mode, 0);
    }
    let Some(vertex) = vertex("generated", &key, &inputs) else {
        return;
    };
    for (stage, (mode, expected)) in cases.into_iter().enumerate() {
        let coordinate = vertex.get(&format!("texcoord{stage}"));
        assert_close(&format!("mode {mode}"), coordinate, expected);
    }
}

/// Without a local viewer the reflected direction is (0, 0, 1) wherever the vertex is.
///
/// The normal is (0.6, -0.5, 0.4), so R is (-0.48, 0.4, 0.68). The twin
/// reflects the direction from the eye.
#[test]
fn a_far_viewer_reflects_the_view_axis() {
    let reflection = [-0.48, 0.4, 0.68_f32];
    let m = 2.0 * products([(-0.48, -0.48), (0.4, 0.4), (-0.32, -0.32)]).sqrt();
    let sphere = [reflection[0] / m + 0.5, reflection[1] / m + 0.5, 0.0, 0.0];
    let [x, y, z] = reflection;
    for position in [[3.0, 0.0, 4.0], [-1.0, 2.0, 0.5]] {
        let mut inputs = vertex_at(position);
        inputs.set_attribute(NORMAL, [0.6, -0.5, 0.4, 0.0]);
        let mut key = plain(FfVsFlags::HAS_NORMAL | FfVsFlags::FAR_REFLECTION);
        key.tex_coord_count = 2;
        key.tci[0] = tci_entry(EYE_REFLECTION, 0);
        key.tci[1] = tci_entry(SPHERE_MAP, 0);
        let Some(vertex) = Vertex::of(&key, &inputs) else {
            return;
        };
        let name = format!("{position:?}");
        assert_close(&name, vertex.get("texcoord0"), [x, y, z, 0.0]);
        assert_close(&name, vertex.get("texcoord1"), sphere);
    }
}

/// A reflection along the view axis lies at the centre of a sphere map; the twin has no number.
#[test]
fn a_sphere_map_has_a_centre() {
    let mut inputs = vertex_at([0.0, 0.0, 4.0]);
    for flags in [FfVsFlags::empty(), FfVsFlags::FAR_REFLECTION] {
        for normal in [Some([0.6, 0.8, 0.0, 0.0]), Some([0.0; 4]), None] {
            let mut key = plain(flags);
            key.flags.set(FfVsFlags::HAS_NORMAL, normal.is_some());
            key.tex_coord_count = 2;
            key.tci[0] = tci_entry(SPHERE_MAP, 0);
            key.tci[1] = tci_entry(EYE_REFLECTION, 0);
            inputs.set_attribute(NORMAL, normal.unwrap_or_default());
            let Some(vertex) = Vertex::of(&key, &inputs) else {
                return;
            };
            let name = format!("{flags:?}, {normal:?}");
            assert_close(&name, vertex.get("texcoord0"), [0.5, 0.5, 0.0, 0.0]);
            assert_close(&name, vertex.get("texcoord1"), [0.0, 0.0, 1.0, 0.0]);
        }
    }
}

/// A sphere map gives a set of two lanes, so the third row of the matrix moves it.
///
/// Element `ij` of the matrix, counted from one, is `10 i + j`.
/// The twin transforms a set of three lanes, whose fourth row moves it.
#[test]
fn a_sphere_map_is_transformed_as_two_lanes() {
    let mut inputs = vertex_at([3.0, 0.0, 4.0]);
    inputs.set_attribute(NORMAL, [0.0, 0.0, -1.0, 0.0]);
    let [s, t] = [0.6 / (2.0 * 3.6_f32.sqrt()) + 0.5, 0.5];
    let matrix = [
        [11.0, 12.0, 13.0, 14.0],
        [21.0, 22.0, 23.0, 24.0],
        [31.0, 32.0, 33.0, 34.0],
        [41.0, 42.0, 43.0, 44.0],
    ];
    set_matrix(&mut inputs, TEXTURE, matrix);
    let product: [f32; 4] = std::array::from_fn(|lane| {
        products([
            (s, matrix[0][lane]),
            (t, matrix[1][lane]),
            (1.0, matrix[2][lane]),
        ])
    });
    for count in [0_u8, 2, 3, 4] {
        let last = usize::from(if count == 0 { 2 } else { count });
        let mut expected = if count == 0 {
            [s, t, 0.0, 0.0]
        } else {
            product
        };
        expected[last..].fill(0.0);
        for projected in [0, PROJECTED] {
            if projected != 0 {
                expected[3] = expected[last - 1];
            }
            let mut key = plain(FfVsFlags::HAS_NORMAL);
            key.tex_coord_count = 1;
            key.tci[0] = tci_entry(SPHERE_MAP, 0);
            key.tt_flags[0] = count | projected;
            let Some(vertex) = Vertex::of(&key, &inputs) else {
                return;
            };
            let name = format!("flags {:#x}", key.tt_flags[0]);
            assert_close(&name, vertex.get("texcoord0"), expected);
        }
    }
}

/// The normal in a reflection keeps its length, as D3D9 only normalizes it on request.
#[test]
fn a_reflection_takes_the_normal_as_it_is() {
    let mut inputs = vertex_at([0.0, 0.0, 4.0]);
    inputs.set_attribute(NORMAL, [0.0, 2.0, -2.0, 0.0]);
    for (flags, expected) in [
        // E = (0, 0, 1), N.E = -2, R = E + 4 N.
        (FfVsFlags::HAS_NORMAL, [0.0, 8.0, -7.0, 0.0]),
        // N.E = -sqrt(0.5), R = E + sqrt(2) N.
        (
            FfVsFlags::HAS_NORMAL | FfVsFlags::NORMALIZE_NORMALS,
            [0.0, 1.0, 0.0, 0.0],
        ),
    ] {
        let mut key = plain(flags);
        key.tex_coord_count = 1;
        key.tci[0] = tci_entry(EYE_REFLECTION, 0);
        let name = format!("{flags:?}");
        let Some(vertex) = vertex(&name, &key, &inputs) else {
            return;
        };
        assert_close(&name, vertex.get("texcoord0"), expected);
    }
}

/// Every count of a transform for a set of every size, with and without the projection.
///
/// The set is (1, 2, 3, 4) and element `ij` of the matrix, counted from one,
/// is `10 i + j`. D3D9 adds a one after the last component of the set, so
/// the third row of the matrix moves a 2D coordinate.
#[test]
fn a_transform_extends_the_set_and_cuts_the_result() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set_attribute(SETS, [1.0, 2.0, 3.0, 4.0]);
    let matrix = [
        [11.0, 12.0, 13.0, 14.0],
        [21.0, 22.0, 23.0, 24.0],
        [31.0, 32.0, 33.0, 34.0],
        [41.0, 42.0, 43.0, 44.0],
    ];
    set_matrix(&mut inputs, TEXTURE, matrix);
    let products = [
        [32.0, 34.0, 36.0, 38.0],
        [84.0, 88.0, 92.0, 96.0],
        [187.0, 194.0, 201.0, 208.0],
        [310.0, 320.0, 330.0, 340.0],
    ];
    for (size, product) in (1_u8..).zip(products) {
        for count in [0_u8, 2, 3, 4] {
            let last = usize::from(if count == 0 { size } else { count });
            let mut expected = if count == 0 {
                [1.0, 2.0, 3.0, 4.0]
            } else {
                product
            };
            expected[last..].fill(0.0);
            for projected in [0, PROJECTED] {
                if projected != 0 {
                    expected[3] = expected[last - 1];
                }
                let mut key = plain(FfVsFlags::empty());
                key.input_tex_coord_count = 1;
                key.tex_coord_count = 1;
                key.tex_coord_dims[0] = size;
                key.tt_flags[0] = count | projected;
                let name = format!("{size} lanes, flags {:#x}", key.tt_flags[0]);
                let Some(vertex) = vertex(&name, &key, &inputs) else {
                    return;
                };
                assert_close(&name, vertex.get("texcoord0"), expected);
            }
        }
    }
}

/// The normal a vertex lacks is zero, so the matrix leaves its last row.
#[test]
fn a_missing_normal_is_zero_before_the_matrix() {
    let mut inputs = vertex_at([1.0, 2.0, 3.0]);
    set_matrix(
        &mut inputs,
        TEXTURE,
        [[2.0; 4], [4.0; 4], [8.0; 4], [16.0; 4]],
    );
    let mut key = plain(FfVsFlags::empty());
    key.tex_coord_count = 1;
    key.tci[0] = tci_entry(EYE_NORMAL, 0);
    key.tt_flags[0] = 4;
    let Some(vertex) = vertex("no normal", &key, &inputs) else {
        return;
    };
    assert_close("no normal", vertex.get("texcoord0"), [16.0; 4]);
}

/// A generated coordinate has three components, and each stage has its own matrix.
#[test]
fn a_generated_coordinate_takes_the_matrix_of_its_stage() {
    let mut inputs = vertex_at([1.0, 2.0, 3.0]);
    let mut key = plain(FfVsFlags::empty());
    key.tex_coord_count = 8;
    key.tci = [tci_entry(EYE_POSITION, 0); 8];
    key.tt_flags = [4; 8];
    let offset = |stage: u8| [f32::from(stage) * 10.0, 100.0, 1000.0];
    for stage in 0..8 {
        let first = TEXTURE + usize::from(stage) * 4;
        set_matrix(&mut inputs, first, translation(offset(stage)));
    }
    let Some(vertex) = vertex("matrices", &key, &inputs) else {
        return;
    };
    for stage in 0..8 {
        let [x, y, z] = offset(stage);
        let name = format!("texcoord{stage}");
        let expected = [x + 1.0, y + 2.0, z + 3.0, 1.0];
        assert_close(&name, vertex.get(&name), expected);
    }
}
