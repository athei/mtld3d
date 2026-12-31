use super::{
    super::{
        super::image::Image,
        number::{Number, Row, row},
    },
    Level, Quad, Reading, Slot,
};

/// A sample of the cube by the last pixel of a quad with these directions.
fn cube_by(directions: [[f32; 4]; 4]) -> Row {
    let slot = Slot {
        image: Image::Cube,
        reading: Reading::Color,
        offset: [0.0; 2],
        bias: 0.0,
        gradient_scale: 1.0,
        level_bias: 0.0,
        finest: 0.0,
        is_projected: false,
        has_bias_table: false,
    };
    let quad = Quad {
        rows: directions.map(row),
        own: 3,
    };
    slot.sample(quad.rows[quad.own], &Level::Implicit(quad, Number::ZERO))
}

/// A sampler reads its finest level at a coordinate without a change.
///
/// The samplers of the draws have no limit, so another limit in the table of
/// levels leaves the result open.
#[test]
fn an_unchanged_coordinate_has_the_finest_level() {
    for (finest, is_known) in [(0.0, true), (-1.0, true), (1.0, false)] {
        let slot = Slot {
            image: Image::Flat,
            reading: Reading::Color,
            offset: [0.0; 2],
            bias: 0.0,
            gradient_scale: 1.0,
            level_bias: 0.0,
            finest,
            is_projected: false,
            has_bias_table: true,
        };
        let quad = Quad {
            rows: [row([0.3, 0.3, 0.0, 0.0]); 4],
            own: 0,
        };
        let texel = slot.sample(quad.rows[0], &Level::Implicit(quad, Number::ZERO));
        assert_eq!(texel[0].is_known(), is_known, "finest {finest}");
    }
}

/// The gradient of the other column is the step between the places there.
///
/// From the first pixel to the third the place moves by 1.8 texels, which is
/// nearer to the second level. The same change of the direction moves the
/// place of the last pixel by one texel.
#[test]
fn a_cube_takes_the_step_of_the_other_column() {
    let texel = cube_by([
        [-0.355, -0.243, -0.243, 0.0],
        [-0.595, -0.182, -0.182, 0.0],
        [-0.476, -0.027, -0.027, 0.0],
        [-0.694, 0.01, 0.01, 0.0],
    ]);
    assert!(texel[2].is_known(), "the face is open");
    assert!(!texel[3].is_known(), "the level is {:?}", texel[3]);
}

#[test]
fn a_cube_with_small_steps_has_its_finest_level() {
    let texel = cube_by([
        [-0.7, 0.1, 0.1, 0.0],
        [-0.71, 0.11, 0.1, 0.0],
        [-0.7, 0.1, 0.11, 0.0],
        [-0.71, 0.11, 0.11, 0.0],
    ]);
    assert_eq!(texel[3].value.to_bits(), 0.0_f64.to_bits());
    assert!(texel[3].is_known(), "the level is open");
}
