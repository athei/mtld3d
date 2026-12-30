//! The option that makes a product with a zero factor zero.

use super::{
    program::{DP2ADD, DP3, DP4, M3X2, M3X3, M3X4, M4X3, M4X4, MAD, MOV, MUL, r},
    *,
};

/// The opcodes with products and the lanes they write.
const PRODUCTS: [(&str, u32, u32); 10] = [
    ("mul", MUL, 0b1111),
    ("mad", MAD, 0b1111),
    ("dp2add", DP2ADD, 0b1111),
    ("dp3", DP3, 0b1111),
    ("dp4", DP4, 0b1111),
    ("m4x4", M4X4, 0b1111),
    ("m4x3", M4X3, 0b0111),
    ("m3x4", M3X4, 0b1111),
    ("m3x3", M3X3, 0b0111),
    ("m3x2", M3X2, 0b0011),
];

/// Draw `dst = opcode(a, b)` with `a` in `c0` and `b` in `c1` to `c4`.
fn multiply(
    emitter: &mut Emitter,
    (opcode, mask): (u32, u32),
    [a, b]: [[f32; 4]; 2],
    is_reversed: bool,
) -> Option<[f32; 4]> {
    let mut inputs = Inputs::new(1);
    let is_matrix = matches!(opcode, M4X4 | M4X3 | M3X4 | M3X3 | M3X2);
    inputs.set(0, a);
    for row in 1..5 {
        inputs.set(row, b);
    }
    inputs.set(6, [0.0; 4]);
    let mut sources = vec![c(0).read(), c(1).read()];
    if is_reversed && !is_matrix {
        sources.reverse();
    }
    if matches!(opcode, MAD | DP2ADD) {
        sources.push(c(6).lane(0));
    }
    let program = Program::pixel(3).op(opcode, r(0).write(mask), &sources).op(
        MOV,
        oc(0).all(),
        &[r(0).read()],
    );
    let comparison =
        scene::compare_pixel(emitter, &program.parse(), VariantKey::default(), &inputs);
    Some(comparison.expect("AIR")?.air[0][0])
}

/// Metal may not remove the test because the float flags rule out infinity and NaN.
#[test]
fn zero_times_infinity_and_nan_is_zero_with_the_option() {
    let mut emitter = Emitter::new();
    emitter.set_zero_products(true);
    for (name, opcode, mask) in PRODUCTS {
        for special in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let zeros = [0.0, -0.0, 0.0, -0.0];
            for operands in [[zeros, [special; 4]], [[special; 4], zeros]] {
                for is_reversed in [false, true] {
                    let product = (opcode, mask);
                    let Some(result) = multiply(&mut emitter, product, operands, is_reversed)
                    else {
                        return;
                    };
                    let is_zero = result.iter().all(|lane| *lane == 0.0);
                    assert!(is_zero, "{name} of {operands:?}: {result:?}");
                }
            }
        }
    }
}

/// Without a zero factor the option changes nothing, an infinite result included.
#[test]
fn other_products_keep_their_value_with_the_option() {
    let mut plain = Emitter::new();
    let mut tested = Emitter::new();
    tested.set_zero_products(true);
    let rows = [[1.5, -2.0, 0.0, 3.0], [-0.5, 4.0, 2.0, 0.0]];
    for (name, opcode, mask) in PRODUCTS {
        let product = (opcode, mask);
        let Some(expected) = multiply(&mut plain, product, rows, false) else {
            return;
        };
        let result = multiply(&mut tested, product, rows, false);
        assert_close(name, result.expect("a device"), expected);
    }
    let infinite = [[f32::INFINITY; 4], [2.0; 4]];
    let result = multiply(&mut tested, (MUL, 0b1111), infinite, false);
    assert_eq!(result.map(|lanes| lanes[0].is_infinite()), Some(true));
}

/// A finite factor of the shader needs no test, so the shader stays the same.
#[test]
fn a_known_finite_factor_leaves_the_test_out() {
    let mut plain = Emitter::new();
    let mut tested = Emitter::new();
    tested.set_zero_products(true);
    let mut size = |sources: [Src; 2], modified: bool| {
        let first = if modified {
            r(1).all().saturate()
        } else {
            r(1).all()
        };
        let program = Program::pixel(3)
            .define(8, [2.0, 3.0, 4.0, 5.0])
            .op(MOV, first, &[c(0).read()])
            .op(MOV, r(2).all().saturate(), &[c(1).read()])
            .op(MUL, oc(0).all(), &sources)
            .parse();
        let variant = VariantKey::default();
        let plain = plain.pixel(&program, variant).expect("AIR").bytes().len();
        let tested = tested.pixel(&program, variant).expect("AIR").bytes().len();
        [plain, tested]
    };
    let [plain_size, tested_size] = size([r(1).read(), r(2).read()], true);
    assert_eq!(plain_size, tested_size, "both factors are saturated");
    let [plain_size, tested_size] = size([r(1).read(), r(1).read()], false);
    assert_eq!(plain_size, tested_size, "a square");
    let [plain_size, tested_size] = size([r(1).read(), r(2).read()], false);
    assert!(plain_size < tested_size, "one factor can be infinite");
}
