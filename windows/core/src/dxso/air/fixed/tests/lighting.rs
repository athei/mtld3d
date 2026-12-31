//! The colours of a vertex: its own, the material's and the lights'.

use super::*;

/// Rows of the constants.
const AMBIENT: usize = 9;
const DIFFUSE: usize = 10;
const MATERIAL_AMBIENT: usize = 11;
const SPECULAR: usize = 12;
const EMISSIVE: usize = 13;
const POWER: usize = 14;
const LIGHTS: usize = 15;

const NO_LIGHT: Light = Light {
    position: [0.0; 3],
    direction: [0.0; 3],
    diffuse: [0.0; 3],
    ambient: [0.0; 3],
    specular: [0.0; 4],
    attenuation: [1.0, 0.0, 0.0],
    range: 1000.0,
    cone: [0.0, 1.0],
    falloff: 1.0,
};

/// A light in eye space.
// Copy: a small record the tests change one number of.
#[derive(Clone, Copy)]
struct Light {
    position: [f32; 3],
    direction: [f32; 3],
    diffuse: [f32; 3],
    ambient: [f32; 3],
    specular: [f32; 4],
    attenuation: [f32; 3],
    range: f32,
    /// The cosines of half the outer and half the inner angle.
    cone: [f32; 2],
    falloff: f32,
}

/// How a light shines, as the masks of a key tell it.
// Copy: a one-byte tag.
#[derive(Clone, Copy)]
enum Kind {
    Point,
    Spot,
    Directional,
}

impl Light {
    /// Put the light into its rows, as the state code packs it.
    fn set(&self, inputs: &mut Inputs, slot: usize) {
        let first = LIGHTS + slot * 6;
        let with = |[x, y, z]: [f32; 3], w| [x, y, z, w];
        let [red, green, blue, specular_alpha] = self.specular;
        let [outer, inner] = self.cone;
        let scale = 1.0 / (inner - outer);
        inputs.set(first, with(self.position, 0.0));
        inputs.set(first + 1, with(self.direction, self.falloff));
        inputs.set(first + 2, with(self.diffuse, specular_alpha));
        inputs.set(first + 3, with(self.ambient, -outer * scale));
        inputs.set(first + 4, with(self.attenuation, self.range));
        inputs.set(first + 5, [red, green, blue, scale]);
    }
}

/// A lit key with the lights of `kinds`.
fn lit(flags: FfVsFlags, kinds: &[Kind]) -> FfVsKey {
    let mut key = plain(flags | FfVsFlags::LIGHTING_ENABLED | FfVsFlags::HAS_NORMAL);
    for (slot, kind) in kinds.iter().enumerate() {
        key.light_active_mask |= 1 << slot;
        match kind {
            Kind::Point => {}
            Kind::Spot => key.light_spot_mask |= 1 << slot,
            Kind::Directional => key.light_directional_mask |= 1 << slot,
        }
    }
    key
}

/// A vertex at (0, 0, 5) that faces the eye, with a white diffuse and ambient material.
fn facing_vertex() -> Inputs {
    let mut inputs = vertex_at([0.0, 0.0, 5.0]);
    inputs.set_attribute(NORMAL, [0.0, 0.0, -1.0, 0.0]);
    inputs.set(DIFFUSE, [1.0, 1.0, 1.0, 0.25]);
    inputs.set(MATERIAL_AMBIENT, [1.0; 4]);
    inputs
}

/// The diffuse colour under one light.
fn diffuse(name: &str, kind: Kind, light: &Light) -> [f32; 4] {
    let mut inputs = facing_vertex();
    light.set(&mut inputs, 0);
    let key = lit(FfVsFlags::empty(), &[kind]);
    vertex(name, &key, &inputs).get("color0")
}

/// Without lights the global ambient light and the emitted colour are left.
#[test]
fn ambient_light_and_emission_reach_every_vertex() {
    let mut inputs = facing_vertex();
    inputs.set(AMBIENT, [0.5, 0.25, 0.125, 9.0]);
    inputs.set(MATERIAL_AMBIENT, [0.5, 1.0, 1.0, 9.0]);
    inputs.set(EMISSIVE, [0.125, 0.5, 0.0, 9.0]);
    let expected = [0.375, 0.75, 0.125, 0.25];
    let unlit_side = lit(FfVsFlags::empty(), &[]);
    let mut without_normal = unlit_side.clone();
    without_normal.flags.remove(FfVsFlags::HAS_NORMAL);
    for key in [unlit_side, without_normal] {
        let vertex = vertex("ambient", &key, &inputs);
        assert_close("ambient", vertex.get("color0"), expected);
        assert_close("specular", vertex.get("color1"), [0.0; 4]);
    }
}

/// A directional light counts by the cosine of its angle and not behind the surface.
#[test]
fn a_directional_light_counts_by_its_angle() {
    let light = Light {
        diffuse: [1.0, 0.5, 0.25],
        ambient: [0.0, 0.0, 0.125],
        attenuation: [0.0; 3],
        range: 0.0,
        ..NO_LIGHT
    };
    for (direction, cosine) in [([0.0, 0.6, 0.8], 0.8), ([0.0, 0.6, -0.8], 0.0)] {
        let light = Light { direction, ..light };
        let color = diffuse("directional", Kind::Directional, &light);
        let expected = [
            cosine,
            0.5 * cosine,
            products([(0.25, cosine), (1.0, 0.125)]),
            0.25,
        ];
        assert_close(&format!("{direction:?}"), color, expected);
    }
}

/// A point light two units in front, weakened by `1 / (a0 + a1 d + a2 d^2)` up to its range.
#[test]
fn a_point_light_fades_with_distance() {
    let light = Light {
        position: [0.0, 0.0, 3.0],
        diffuse: [1.0, 0.5, 0.0],
        ambient: [0.0, 0.25, 0.5],
        ..NO_LIGHT
    };
    for (attenuation, range, part) in [
        ([2.0, 0.0, 0.0], 9.0, 0.5),
        ([0.0, 2.0, 0.0], 9.0, 0.25),
        ([0.0, 0.0, 2.0], 9.0, 0.125),
        ([1.0, 0.5, 0.5], 9.0, 0.25),
        ([2.0, 0.0, 0.0], 2.0, 0.5),
        ([2.0, 0.0, 0.0], 1.99, 0.0),
    ] {
        let light = Light {
            attenuation,
            range,
            ..light
        };
        let name = format!("{attenuation:?} up to {range}");
        let color = diffuse(&name, Kind::Point, &light);
        assert_close(&name, color, [part, 0.75 * part, 0.5 * part, 0.25]);
    }
}

/// A light reaches a vertex as far away as its range, and none beyond it.
///
/// A root can be a last bit above the distance, at 3.5 on an Apple M5 for one.
#[test]
fn a_light_reaches_the_end_of_its_range() {
    let mut inputs = facing_vertex();
    let key = lit(FfVsFlags::empty(), &[Kind::Point]);
    for halves in 1_u8..=64 {
        let distance = f32::from(halves) / 2.0;
        let position = [0.0, 0.0, 5.0 - distance];
        for (range, part) in [
            (distance, 1.0),
            (distance.next_down(), 0.0),
            (f32::MAX, 1.0),
            (f32::INFINITY, 1.0),
            (0.0, 0.0),
            (-distance, 0.0),
        ] {
            let light = Light {
                position,
                range,
                ambient: [1.0, 0.5, 0.25],
                ..NO_LIGHT
            };
            light.set(&mut inputs, 0);
            let color = Vertex::of(&key, &inputs).get("color0");
            let name = format!("a light at {distance} up to {range}");
            assert_close(&name, color, [part, 0.5 * part, 0.25 * part, 0.25]);
        }
    }
}

/// The end of the range is the same in the twin, and nothing is within a negative range.
#[test]
fn a_negative_range_has_no_light() {
    for (distance, range, part) in [
        (3.5, 3.5, 1.0),
        (0.0, 0.0, 1.0),
        (0.0, -2.0, 0.0),
        (2.0, -2.0, 0.0),
        (0.0, f32::MIN, 0.0),
        (2.0, f32::NEG_INFINITY, 0.0),
    ] {
        let light = Light {
            position: [0.0, 0.0, 5.0 - distance],
            range,
            ambient: [1.0, 0.5, 0.25],
            ..NO_LIGHT
        };
        let name = format!("a light at {distance} up to {range}");
        let color = diffuse(&name, Kind::Point, &light);
        assert_close(&name, color, [part, 0.5 * part, 0.25 * part, 0.25]);
    }
}

/// The direction to a point light is a unit vector whatever its distance.
#[test]
fn a_point_light_counts_by_its_angle() {
    let light = Light {
        position: [0.0, 6.0, -3.0],
        diffuse: [1.0; 3],
        ..NO_LIGHT
    };
    let color = diffuse("angle", Kind::Point, &light);
    assert_close("angle", color, [0.8, 0.8, 0.8, 0.25]);
}

/// An attenuation of zero gives all the light there is, and a black light stays black.
#[test]
fn a_light_without_attenuation_is_bright() {
    let light = Light {
        position: [0.0, 0.0, 3.0],
        diffuse: [0.001, 0.0, 0.0],
        attenuation: [0.0; 3],
        ..NO_LIGHT
    };
    let color = diffuse("bright", Kind::Point, &light);
    assert_close("bright", color, [1.0, 0.0, 0.0, 0.25]);
}

/// The penumbra lies between the inner and the outer cone, with the falloff as its power.
///
/// The light is at (0, 0, 3) and its axis turns away from the vertex.
#[test]
fn a_spot_light_has_a_cone_and_a_penumbra() {
    let light = Light {
        position: [0.0, 0.0, 3.0],
        diffuse: [1.0; 3],
        attenuation: [2.0, 0.0, 0.0],
        cone: [0.5, 0.9],
        ..NO_LIGHT
    };
    let axis = |cosine: f32| {
        [
            products([(1.0, 1.0), (cosine, -cosine)]).sqrt(),
            0.0,
            cosine,
        ]
    };
    for (cosine, falloff, part) in [
        (1.0, 1.0, 1.0),
        (0.95, 3.0, 1.0),
        (0.8, 1.0, 0.75),
        (0.8, 2.0, 0.5625),
        (0.7, 0.5, 0.5_f32.sqrt()),
        (0.45, 1.0, 0.0),
        (-0.8, 1.0, 0.0),
    ] {
        let light = Light {
            direction: axis(cosine),
            falloff,
            ..light
        };
        let name = format!("cosine {cosine}, falloff {falloff}");
        let color = diffuse(&name, Kind::Spot, &light);
        assert_close(&name, color, [part / 2.0, part / 2.0, part / 2.0, 0.25]);
    }
}

/// The light of eight slots adds up, each with the rows and the kind of its own.
#[test]
fn eight_lights_add_up() {
    let mut inputs = facing_vertex();
    inputs.set(AMBIENT, [0.0, 0.0, 0.0625, 0.0]);
    let mut kinds = [Kind::Point; 8];
    for (slot, kind) in kinds.iter_mut().enumerate() {
        let is_first = slot < 4;
        let mut light = Light {
            position: [0.0, 0.0, 3.0],
            direction: [0.0, 0.0, 1.0],
            diffuse: [if is_first { 0.0625 } else { 0.0 }, 0.03125, 0.0],
            ambient: [0.0, 0.0, 0.0625],
            cone: [0.5, 0.75],
            ..NO_LIGHT
        };
        match slot % 3 {
            0 => light.direction = [0.0; 3],
            1 => {
                *kind = Kind::Spot;
                light.position = [0.0, 0.0, 4.0];
            }
            _ => {
                *kind = Kind::Directional;
                light.position = [0.0; 3];
            }
        }
        light.set(&mut inputs, slot);
    }
    let key = lit(FfVsFlags::empty(), &kinds);
    let vertex = vertex("eight", &key, &inputs);
    assert_close("eight", vertex.get("color0"), [0.25, 0.25, 0.5625, 0.25]);
}

/// A normal longer than one gives more light than there is, which only the sum limits.
#[test]
fn a_long_normal_makes_a_light_brighter() {
    let light = Light {
        direction: [0.0, 0.0, 1.0],
        diffuse: [0.25, 0.5, 0.75],
        ..NO_LIGHT
    };
    for (normal, expected) in [
        (-2.0, [0.5, 1.0, 1.0, 0.25]),
        (-1.0, [0.25, 0.5, 0.75, 0.25]),
        (2.0, [0.0, 0.0, 0.0, 0.25]),
    ] {
        let mut inputs = facing_vertex();
        inputs.set_attribute(NORMAL, [0.0, 0.0, normal, 0.0]);
        light.set(&mut inputs, 0);
        let key = lit(FfVsFlags::empty(), &[Kind::Directional]);
        let name = format!("{normal}");
        let vertex = vertex(&name, &key, &inputs);
        assert_close(&name, vertex.get("color0"), expected);
    }
}

/// The sum is limited after the last light, and so are its parts below zero.
#[test]
fn a_lit_color_lies_between_zero_and_one() {
    let mut inputs = facing_vertex();
    inputs.set(DIFFUSE, [1.0, 1.0, 1.0, 1.5]);
    for (slot, sign) in [1.0, -1.0].into_iter().enumerate() {
        let light = Light {
            direction: [0.0, 0.0, 1.0],
            diffuse: [2.0 * sign, 2.0, -1.0],
            ..NO_LIGHT
        };
        light.set(&mut inputs, slot);
    }
    let key = lit(FfVsFlags::empty(), &[Kind::Directional; 2]);
    let vertex = vertex("limits", &key, &inputs);
    assert_close("limits", vertex.get("color0"), [0.0, 1.0, 0.0, 1.0]);
}

/// The specular colour is `light * material * cos(half angle) ^ power`.
///
/// The light shines from (0, -0.8, -0.6). A viewer far away looks along z, so
/// the half vector is (0, -0.8, -1.6) and its cosine with the normal is
/// 2 / sqrt(5). The local viewer of a vertex on the axis looks along z too;
/// the vertex at (4, 0, 3) has its viewer at (-0.8, 0, -0.6).
#[test]
fn a_highlight_takes_the_half_vector() {
    let light = Light {
        direction: [0.0, 0.8, 0.6],
        specular: [1.0, 0.5, 0.25, 0.5],
        ..NO_LIGHT
    };
    let far = 2.0 / 5.0_f32.sqrt();
    let near = 1.2 / (0.64_f32 + 0.64 + 1.44).sqrt();
    let is_local = FfVsFlags::LOCAL_VIEWER;
    for (position, flags, cosine) in [
        ([0.0, 0.0, 5.0], FfVsFlags::empty(), far),
        ([4.0, 0.0, 3.0], FfVsFlags::empty(), far),
        ([0.0, 0.0, 5.0], is_local, far),
        ([4.0, 0.0, 3.0], is_local, near),
    ] {
        for power in [0.0, 1.0, 8.0] {
            let mut inputs = facing_vertex();
            let [x, y, z] = position;
            inputs.set_attribute(POSITION, [x, y, z, 1.0]);
            inputs.set(SPECULAR, [0.5, 1.0, 1.0, 0.0]);
            inputs.set(POWER, [power, 77.0, 77.0, 77.0]);
            light.set(&mut inputs, 0);
            let key = lit(flags | FfVsFlags::SPECULAR_ENABLE, &[Kind::Directional]);
            let name = format!("{position:?} {flags:?} power {power}");
            let vertex = vertex(&name, &key, &inputs);
            let part = cosine.powf(power) / 2.0;
            let expected = [part, part, part / 2.0, 0.0];
            assert_close(&name, vertex.get("color1"), expected);
        }
    }
}

/// A light behind the surface has no highlight, and a point light fades it.
#[test]
fn a_highlight_needs_light_that_arrives() {
    let light = Light {
        position: [0.0, 0.0, 3.0],
        specular: [1.0; 4],
        attenuation: [4.0, 0.0, 0.0],
        ..NO_LIGHT
    };
    let behind = [0.0, 6.0, 7.0];
    for (position, range, expected) in [
        ([0.0, 0.0, 3.0], 9.0, 0.25),
        ([0.0, 0.0, 3.0], 1.0, 0.0),
        (behind, 9.0, 0.0),
    ] {
        let mut inputs = facing_vertex();
        inputs.set(SPECULAR, [1.0, 1.0, 1.0, 0.0]);
        inputs.set(POWER, [2.0; 4]);
        let light = Light {
            position,
            range,
            ..light
        };
        light.set(&mut inputs, 0);
        let key = lit(FfVsFlags::SPECULAR_ENABLE, &[Kind::Point]);
        let name = format!("light at {position:?} up to {range}");
        let vertex = vertex(&name, &key, &inputs);
        let expected = [expected, expected, expected, 0.0];
        assert_close(&name, vertex.get("color1"), expected);
    }
}

/// The alpha of the specular colour is the one of its source, limited, with any light or none.
#[test]
fn a_highlight_has_the_alpha_of_the_material() {
    let front = Light {
        direction: [0.0, 0.0, 1.0],
        specular: [0.5, 0.5, 0.5, 0.25],
        ..NO_LIGHT
    };
    let back = Light {
        direction: [0.0, 0.0, -1.0],
        ..front
    };
    let flags = FfVsFlags::SPECULAR_ENABLE
        | FfVsFlags::COLOR_VERTEX
        | FfVsFlags::HAS_COLOR0
        | FfVsFlags::HAS_COLOR1;
    for (light, highlight) in [(None, 0.0), (Some(front), 0.5), (Some(back), 0.0)] {
        for (source, alpha, expected) in
            [(0, 0.55, 0.55), (0, 1.5, 1.0), (1, 9.0, 0.8), (2, 9.0, 0.4)]
        {
            let mut inputs = facing_vertex();
            inputs.set(SPECULAR, [1.0, 1.0, 1.0, alpha]);
            inputs.set_attribute(COLORS, [1.0, 1.0, 1.0, 0.8]);
            inputs.set_attribute(COLORS + 1, [1.0, 1.0, 1.0, 0.4]);
            let kinds = [Kind::Directional];
            let mut key = lit(flags, &kinds[..usize::from(light.is_some())]);
            if let Some(light) = light {
                light.set(&mut inputs, 0);
            }
            key.specular_source = source;
            let name = format!("highlight {highlight}, source {source}, alpha {alpha}");
            let vertex = vertex(&name, &key, &inputs);
            let expected = [highlight, highlight, highlight, expected];
            assert_close(&name, vertex.get("color1"), expected);
        }
    }
}

/// Without the specular state the second colour is the vertex's own, or black.
#[test]
fn an_unlit_highlight_keeps_the_vertex_color() {
    let mut inputs = facing_vertex();
    inputs.set_attribute(COLORS + 1, [0.25, 0.5, 0.75, 0.125]);
    for (flags, expected) in [
        (FfVsFlags::HAS_COLOR1, [0.25, 0.5, 0.75, 0.125]),
        (FfVsFlags::empty(), [0.0; 4]),
    ] {
        let vertex = vertex("second colour", &lit(flags, &[]), &inputs);
        assert_close(&format!("{flags:?}"), vertex.get("color1"), expected);
    }
}

/// Each material colour comes from the material or from one of the vertex colours.
///
/// The ambient light is one eighth, the diffuse light and the highlight one
/// quarter.
#[test]
fn each_material_color_has_its_source() {
    let mut inputs = facing_vertex();
    let light = Light {
        direction: [0.0, 0.0, 1.0],
        diffuse: [0.25; 3],
        specular: [0.25, 0.25, 0.25, 1.0],
        ..NO_LIGHT
    };
    light.set(&mut inputs, 0);
    inputs.set(AMBIENT, [0.125; 4]);
    inputs.set(MATERIAL_AMBIENT, [0.0; 4]);
    let colors = [
        [0.5, 0.25, 0.125, 1.0],
        [0.25, 0.125, 0.5, 0.5],
        [0.125, 0.5, 0.25, 0.75],
    ];
    inputs.set_attribute(COLORS, colors[1]);
    inputs.set_attribute(COLORS + 1, colors[2]);
    for (index, row) in [DIFFUSE, MATERIAL_AMBIENT, SPECULAR, EMISSIVE]
        .into_iter()
        .enumerate()
    {
        inputs.set(row, colors[0]);
        let vertex_colors = FfVsFlags::COLOR_VERTEX | FfVsFlags::HAS_COLOR0 | FfVsFlags::HAS_COLOR1;
        for source in 0..3_u8 {
            for has_vertex_colors in [true, false] {
                let mut flags = vertex_colors | FfVsFlags::SPECULAR_ENABLE;
                flags.set(FfVsFlags::COLOR_VERTEX, has_vertex_colors);
                let mut key = lit(flags, &[Kind::Directional]);
                let sources = [
                    &mut key.diffuse_source,
                    &mut key.ambient_source,
                    &mut key.specular_source,
                    &mut key.emissive_source,
                ];
                for (other, field) in sources.into_iter().enumerate() {
                    *field = if other == index { source } else { 0 };
                }
                let name = format!("colour {index} from {source}, {has_vertex_colors}");
                let vertex = vertex(&name, &key, &inputs);
                let taken = if has_vertex_colors { source } else { 0 };
                let taken = colors[usize::from(taken)];
                let mut first = [0.0; 4];
                let mut second = [0.0; 4];
                for lane in 0..4 {
                    let part = |at: usize| match at.cmp(&index) {
                        std::cmp::Ordering::Less => colors[0][lane],
                        std::cmp::Ordering::Equal => taken[lane],
                        std::cmp::Ordering::Greater => 0.0,
                    };
                    first[lane] = products([(0.25, part(0)), (0.125, part(1)), (1.0, part(3))]);
                    second[lane] = 0.25 * part(2);
                }
                first[3] = if index == 0 { taken[3] } else { 1.0 };
                second[3] *= 4.0;
                assert_close(&name, vertex.get("color0"), first);
                assert_close(&name, vertex.get("color1"), second);
            }
        }
    }
}

/// An unlit vertex has its own colours, or white and black.
#[test]
fn an_unlit_vertex_has_its_own_colors() {
    let mut inputs = vertex_at([0.0, 0.0, 5.0]);
    inputs.set_attribute(COLORS, [0.25, 0.5, 0.75, 0.125]);
    inputs.set_attribute(COLORS + 1, [0.5, 0.25, 0.0, 1.0]);
    let both = FfVsFlags::HAS_COLOR0 | FfVsFlags::HAS_COLOR1;
    for (flags, first, second) in [
        (FfVsFlags::empty(), [1.0; 4], [0.0; 4]),
        (both, [0.25, 0.5, 0.75, 0.125], [0.5, 0.25, 0.0, 1.0]),
    ] {
        let vertex = vertex("own", &plain(flags), &inputs);
        assert_close(&format!("{flags:?}"), vertex.get("color0"), first);
        assert_close(&format!("{flags:?}"), vertex.get("color1"), second);
    }
}

/// An interpolated colour of the pipeline lies between zero and one; the twin's does not.
#[test]
fn a_vertex_color_of_floats_is_limited() {
    let mut inputs = vertex_at([0.0, 0.0, 5.0]);
    inputs.set_attribute(COLORS, [2.0, -1.0, 0.5, 3.0]);
    inputs.set_attribute(COLORS + 1, [-2.0, 0.5, 4.0, -1.0]);
    let both = FfVsFlags::HAS_COLOR0 | FfVsFlags::HAS_COLOR1;
    for (flags, is_lit) in [
        (both, false),
        (both | FfVsFlags::HAS_RHW, false),
        (both | FfVsFlags::LIGHTING_ENABLED, true),
    ] {
        if flags.contains(FfVsFlags::HAS_RHW) {
            inputs.set(0, [128.0, 128.0, 0.0, 0.0]);
            inputs.set_attribute(POSITION, [64.0, 64.0, 0.5, 1.0]);
        }
        let vertex = Vertex::of(&plain(flags), &inputs);
        let name = format!("{flags:?}");
        if !is_lit {
            assert_close(&name, vertex.get("color0"), [1.0, 0.0, 0.5, 1.0]);
        }
        assert_close(&name, vertex.get("color1"), [0.0, 0.5, 1.0, 0.0]);
        set_matrix(&mut inputs, EYE, IDENTITY);
        inputs.set_attribute(POSITION, [0.0, 0.0, 5.0, 1.0]);
    }
}

/// A highlight past the range of a float is bright, and one of a black light is black.
///
/// The twin multiplies infinity by zero.
#[test]
fn an_endless_highlight_is_white_or_black() {
    let mut inputs = facing_vertex();
    inputs.set(SPECULAR, [1.0, 1.0, 1.0, 0.0]);
    inputs.set(POWER, [-1000.0; 4]);
    // The attenuation doubles what arrives, which is past the range again.
    for (slot, specular) in [[0.5, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0]]
        .into_iter()
        .enumerate()
    {
        let light = Light {
            position: [0.0, -4.0, 2.0],
            direction: [0.0, 0.8, 0.6],
            specular,
            attenuation: [0.5, 0.0, 0.0],
            ..NO_LIGHT
        };
        light.set(&mut inputs, slot);
    }
    for kind in [Kind::Directional, Kind::Point] {
        let key = lit(FfVsFlags::SPECULAR_ENABLE, &[kind; 2]);
        let vertex = Vertex::of(&key, &inputs);
        assert_eq!(vertex.get("color1"), [1.0, 1.0, 0.0, 0.0]);
    }
}

/// Highlights far above one keep their sizes, so the larger of two decides the sign of the sum.
///
/// The cosines are 4 and 8 / sqrt(5), as the normal keeps its length of four.
/// Their 40th powers are about 1.2e24 and 1.4e22.
#[test]
fn large_highlights_keep_their_sizes() {
    let mut inputs = facing_vertex();
    inputs.set_attribute(NORMAL, [0.0, 0.0, -4.0, 0.0]);
    inputs.set(SPECULAR, [1.0; 4]);
    inputs.set(POWER, [40.0; 4]);
    for (slot, (direction, specular)) in [([0.0, 0.0, 1.0], 0.5), ([0.0, 0.8, 0.6], -1.0)]
        .into_iter()
        .enumerate()
    {
        let light = Light {
            direction,
            specular: [specular; 4],
            ..NO_LIGHT
        };
        light.set(&mut inputs, slot);
    }
    let key = lit(FfVsFlags::SPECULAR_ENABLE, &[Kind::Directional; 2]);
    let vertex = vertex("large", &key, &inputs);
    assert_eq!(vertex.get("color1"), [1.0; 4]);
}

/// Nothing arrives of an endless highlight out of range; the twin has no number.
#[test]
fn an_endless_highlight_out_of_range_is_black() {
    let mut inputs = facing_vertex();
    inputs.set(SPECULAR, [1.0, 1.0, 1.0, 0.0]);
    inputs.set(POWER, [-1000.0; 4]);
    let light = Light {
        position: [0.0, -4.0, 2.0],
        specular: [1.0; 4],
        range: 1.0,
        ..NO_LIGHT
    };
    light.set(&mut inputs, 0);
    let key = lit(FfVsFlags::SPECULAR_ENABLE, &[Kind::Point]);
    let vertex = Vertex::of(&key, &inputs);
    assert_eq!(vertex.get("color1"), [0.0; 4]);
}

/// A light opposite the viewer has no half vector, and so no highlight; the twin has no number.
#[test]
fn a_half_vector_of_zero_has_no_highlight() {
    let mut inputs = facing_vertex();
    inputs.set_attribute(NORMAL, [0.0, 0.0, 1.0, 0.0]);
    inputs.set(SPECULAR, [1.0, 1.0, 1.0, 0.0]);
    inputs.set(POWER, [0.0; 4]);
    let light = Light {
        direction: [0.0, 0.0, -1.0],
        diffuse: [0.5; 3],
        specular: [1.0; 4],
        ..NO_LIGHT
    };
    light.set(&mut inputs, 0);
    let key = lit(FfVsFlags::SPECULAR_ENABLE, &[Kind::Directional]);
    let vertex = Vertex::of(&key, &inputs);
    assert_eq!(vertex.get("color1"), [0.0; 4]);
    assert_close("diffuse", vertex.get("color0"), [0.5, 0.5, 0.5, 0.25]);
}
