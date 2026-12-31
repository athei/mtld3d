//! Results of instructions as WARP and the reference rasterizer of Direct3D 9 draw them.

use super::{Number, Opcode, Options, Rules, compute};

/// Check the lanes of an instruction that reads one number.
fn assert_draws(opcode: Opcode, major: u8, source: f32, expected: [f32; 4]) {
    let rules = Rules {
        major,
        minor: 1,
        options: Options::empty(),
    };
    let row = [Number::from(source); 4];
    let result = compute(opcode, &[row], rules).expect("an instruction that computes");
    for (lane, (number, drawn)) in result.into_iter().zip(expected).enumerate() {
        assert!(
            number.is_tight() && number.allows(drawn),
            "{opcode:?} of {source} in model {major}, lane {lane}: {number:?}, not {drawn}"
        );
    }
}

/// The parts of the logarithm come from the exponent and the mantissa of the number.
#[test]
fn logp_of_vertex_model_1_has_its_parts() {
    for (source, expected) in [
        (10.0, [3.0, 1.25, 3.321_899_4, 1.0]),
        (-10.0, [3.0, 1.25, 3.321_899_4, 1.0]),
        (0.3, [-2.0, 1.2, -1.736_938_5, 1.0]),
        (8.0, [3.0, 1.0, 3.0, 1.0]),
        (7.999_999_5, [2.0, 1.999_999_9, 3.0, 1.0]),
        (200.0, [7.0, 1.5625, 7.643_799, 1.0]),
        (7.888_609e-31, [-100.0, 1.0, -100.0, 1.0]),
    ] {
        assert_draws(Opcode::LogP, 1, source, expected);
        assert_draws(Opcode::LogP, 2, source, [expected[2]; 4]);
    }
}

/// The logarithm of zero is the project's number, and so is the exponent.
#[test]
fn logp_of_zero_has_the_largest_negative_exponent() {
    let least = -1e19;
    assert_draws(Opcode::LogP, 1, 0.0, [least, 1.0, least, 1.0]);
    assert_draws(Opcode::LogP, 2, 0.0, [least; 4]);
}

#[test]
fn expp_of_vertex_model_1_has_its_parts() {
    for (source, expected) in [
        (0.3, [1.0, 0.3, 1.231_140_1, 1.0]),
        (-0.3, [0.5, 0.7, 0.812_240_6, 1.0]),
        (-2.5, [0.125, 0.5, 0.176_773_07, 1.0]),
        (10.0, [1024.0, 0.0, 1024.0, 1.0]),
    ] {
        assert_draws(Opcode::ExpP, 1, source, expected);
        assert_draws(Opcode::ExpP, 2, source, [expected[2]; 4]);
    }
}

/// A power a last bit too small rounds down to another address.
#[test]
fn the_power_of_the_whole_part_in_expp_is_exact() {
    let rules = Rules {
        major: 1,
        minor: 1,
        options: Options::empty(),
    };
    let power = |exponent: f32| {
        let row = [Number::from(exponent); 4];
        compute(Opcode::ExpP, &[row], rules).expect("an instruction that computes")[0]
    };
    for (exponent, whole) in [(0.0, 1.0), (2.5, 4.0), (5.0, 32.0), (-200.0, 0.0)] {
        assert_eq!(power(exponent).floor(), Some(whole), "2^{exponent}");
    }
    assert!(!power(2.5).allows(4.0_f32.next_down()));
    let denormal = power(-130.0);
    assert!(denormal.allows(0.0) && denormal.allows(2.0_f32.powi(-130)));
}
