//! Vertex fog and the size of points.

use super::*;
use crate::dxso::decl_passthrough_code;

const FOG: usize = 8;
const POINT_SIZE: usize = 14;

/// Fog modes of the key.
const EXPONENTIAL: u8 = 1;
const EXPONENTIAL_SQUARED: u8 = 2;
const LINEAR: u8 = 3;
const SUPPLIED: u8 = 4;

/// The factor of a vertex at `position`; `None` without a Metal device.
fn factor(
    mode: u8,
    flags: FfVsFlags,
    position: [f32; 3],
    [start, end, density]: [f32; 3],
) -> Option<f32> {
    let mut inputs = vertex_at(position);
    inputs.set(FOG, [start, end, density, 0.0]);
    inputs.set_attribute(COLORS + 1, [0.0, 0.0, 0.0, 0.375]);
    let mut key = plain(flags);
    key.fog_mode = mode;
    let name = format!("fog {mode} {flags:?} at {position:?}");
    let fog = vertex(&name, &key, &inputs)?.get("fog");
    Some(fog[0])
}

/// The three equations of D3D9, with the depth and with the distance.
///
/// The vertex has a depth of 12 and a distance of 13. A negative depth counts
/// as its magnitude.
#[test]
fn each_fog_equation_reads_depth_or_distance() {
    let away = FfVsFlags::RANGE_FOG;
    let near = FfVsFlags::empty();
    let cases = [
        (LINEAR, near, 12.0, (20.0 - 12.0) / 16.0),
        (LINEAR, away, 12.0, (20.0 - 13.0) / 16.0),
        (LINEAR, near, -12.0, (20.0 - 12.0) / 16.0),
        (EXPONENTIAL, near, 12.0, (-0.1_f32 * 12.0).exp()),
        (EXPONENTIAL, away, 12.0, (-0.1_f32 * 13.0).exp()),
        (EXPONENTIAL, near, -12.0, (-0.1_f32 * 12.0).exp()),
        (EXPONENTIAL_SQUARED, near, 12.0, (-1.44_f32).exp()),
        (EXPONENTIAL_SQUARED, away, 12.0, (-1.69_f32).exp()),
    ];
    for (mode, flags, z, expected) in cases {
        let Some(fog) = factor(mode, flags, [3.0, 4.0, z], [4.0, 20.0, 0.1]) else {
            return;
        };
        let name = format!("mode {mode} {flags:?} at {z}");
        assert!(is_close(fog, expected), "{name}: {fog}, not {expected}");
    }
}

/// The factor lies between zero and one, for a range of either direction and for none.
#[test]
fn linear_fog_has_its_limits() {
    for (z, start, end, expected) in [
        (0.1, 0.2, 0.8, 1.0),
        (0.9, 0.2, 0.8, 0.0),
        (0.1, 0.8, 0.2, 0.0),
        (0.7, 0.8, 0.2, 5.0 / 6.0),
        (0.9, 0.8, 0.2, 1.0),
        (0.1, 0.5, 0.5, 0.0),
        (1.0, 0.5, 0.5, 0.0),
    ] {
        let position = [0.0, 0.0, z];
        let Some(fog) = factor(LINEAR, FfVsFlags::empty(), position, [start, end, 0.0]) else {
            return;
        };
        let name = format!("{z} from {start} to {end}");
        assert!(is_close(fog, expected), "{name}: {fog}, not {expected}");
    }
}

/// Without an equation the alpha of the specular colour is the factor, and one without it.
#[test]
fn the_specular_alpha_supplies_the_factor() {
    for (mode, flags, expected) in [
        (SUPPLIED, FfVsFlags::HAS_COLOR1, 0.375),
        (SUPPLIED, FfVsFlags::empty(), 1.0),
        (0, FfVsFlags::HAS_COLOR1, 1.0),
    ] {
        let Some(fog) = factor(mode, flags, [0.0, 0.0, 9.0], [0.0; 3]) else {
            return;
        };
        assert!(
            is_close(fog, expected),
            "mode {mode} {flags:?}: {fog}, not {expected}"
        );
    }
}

/// A pretransformed vertex keeps that factor, or one, where its declaration has a fog element.
#[test]
fn a_fog_element_leaves_a_supplied_factor() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set(0, [128.0, 128.0, 0.0, 0.0]);
    inputs.set_attribute(COLORS + 1, [0.0, 0.0, 0.0, 0.375]);
    inputs.set_attribute(15, [0.625, 0.5, 0.25, 0.125]);
    inputs.set_attribute(POSITION, [64.0, 64.0, 0.5, 1.0]);
    for (mode, colors, expected) in [
        (SUPPLIED, FfVsFlags::HAS_COLOR1, [0.375, 0.0, 0.0, 0.0]),
        (SUPPLIED, FfVsFlags::empty(), [1.0; 4]),
        (0, FfVsFlags::HAS_COLOR1, [0.625, 0.5, 0.25, 0.125]),
    ] {
        let mut key = plain(FfVsFlags::HAS_RHW | colors);
        // The code of FOG0.
        key.passthrough[0] = decl_passthrough_code(11, 0).expect("an element that passes");
        key.fog_mode = mode;
        let name = format!("fog element, mode {mode} {colors:?}");
        let Some(vertex) = vertex(&name, &key, &inputs) else {
            return;
        };
        assert_close(&name, vertex.get("fog"), expected);
    }
}

/// The size of the state or of the vertex, within its limits.
#[test]
fn a_point_has_its_size_within_the_limits() {
    let mut inputs = vertex_at([0.0; 3]);
    inputs.set_attribute(POINT_SIZE, [20.0, 0.0, 0.0, 0.0]);
    let own = FfVsFlags::HAS_PSIZE;
    for (flags, limits, scale, expected) in [
        (FfVsFlags::empty(), [1.0, 64.0], 1.0, 11),
        (own, [1.0, 64.0], 1.0, 20),
        (own, [1.0, 16.0], 1.0, 16),
        (own, [30.0, 64.0], 1.0, 30),
        // The target is twice as large as the application knows.
        (own, [1.0, 16.0], 2.0, 32),
    ] {
        inputs.point = [11.0, limits[0], limits[1], 0.0];
        inputs.fixup[3] = scale;
        let name = format!("{flags:?} in {limits:?} by {scale}");
        let Some(vertex) = vertex(&name, &plain(flags), &inputs) else {
            return;
        };
        assert_eq!(vertex.size, expected, "{name}");
    }
}

/// `size * height * sqrt(1 / (A + B d + C d^2))` at a distance of 5.
///
/// A sum that is not above zero gives the largest size.
#[test]
fn a_scaled_point_shrinks_with_distance() {
    let mut inputs = vertex_at([0.0, 3.0, 4.0]);
    inputs.set_attribute(POINT_SIZE, [0.25, 0.0, 0.0, 0.0]);
    inputs.point[0] = 0.5;
    // Half a pixel in clip space, for a viewport of 80 rows at one and a half times its size.
    inputs.fixup[1] = -1.0 / 120.0;
    inputs.fixup[3] = 1.5;
    let own = FfVsFlags::POINT_SCALE | FfVsFlags::HAS_PSIZE;
    for (flags, factors, expected) in [
        (FfVsFlags::POINT_SCALE, [4.0, 0.0, 0.0], 0.5 * 80.0 / 2.0),
        (FfVsFlags::POINT_SCALE, [0.0, 3.2, 0.0], 0.5 * 80.0 / 4.0),
        (FfVsFlags::POINT_SCALE, [0.0, 0.0, 1.0], 0.5 * 80.0 / 5.0),
        (own, [1.0, 1.0, 0.12], 0.25 * 80.0 / 3.0),
        (FfVsFlags::POINT_SCALE, [0.0, 0.0, 0.0], 64.0),
        (FfVsFlags::POINT_SCALE, [-1.0, 0.0, 0.0], 64.0),
    ] {
        inputs.point_scale = [factors[0], factors[1], factors[2], 0.0];
        let name = format!("{flags:?} with {factors:?}");
        let Some(vertex) = vertex(&name, &plain(flags), &inputs) else {
            return;
        };
        let size = f32::from(u8::try_from(vertex.size).expect("a small point"));
        let expected = expected * 1.5;
        assert!(
            (size - expected).abs() <= 1.0,
            "{name}: {size}, not {expected}"
        );
    }
}
