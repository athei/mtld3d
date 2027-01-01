//! Where `mad` is fused, and where that is left to Metal.

use super::{
    super::super::{Intrinsic, ssa::Op},
    program::{MOV, MUL, ODEPTH, TEXKILL, r},
    *,
};

/// Whether the shader an emitter translated last holds a fused operation.
fn is_fused(emitter: &Emitter) -> bool {
    let mut insts = emitter.builder.insts().iter();
    insts.any(|inst| inst.op == Op::Call && inst.aux == Intrinsic::Fma as u16)
}

/// `mad r0, v0, c0, c1` with coordinate 0 in `v0`.
fn mad_of_an_input() -> Program {
    let sources = [v(0).read(), c(0).read(), c(1).read()];
    pixel_with_inputs().op_on_copies(4, MAD, r(0).all(), &sources)
}

#[test]
fn only_a_pixel_shader_without_a_depth_leaves_mad_to_metal() {
    let mut emitter = Emitter::new();
    let color = mad_of_an_input().op(MOV, oc(0).all(), &[r(0).read()]);
    let depth = color.clone().op(MOV, ODEPTH.write(1), &[c(2).lane(0)]);
    for (name, program, expected) in [("colour", color, false), ("depth", depth, true)] {
        let result = emitter.pixel(&program.parse(), VariantKey::default());
        assert!(result.is_ok(), "{name}");
        assert_eq!(is_fused(&emitter), expected, "{name}");
    }
    let sources = [v(1).read(), c(0).read(), c(1).read()];
    let program = vertex_with_position().op(MAD, program::o(1).all(), &sources);
    let (provided, planes, kinds) = PLAIN;
    let result = emitter.vertex(&program.parse(), provided, planes, kinds);
    assert!(result.is_ok(), "a vertex shader");
    assert!(is_fused(&emitter), "a vertex shader");
}

/// A pass that tests for equal depth needs the depth another shader wrote.
///
/// The shaders use the product and the sum elsewhere, in ways that let Metal
/// combine them differently.
#[test]
fn every_shader_computes_the_same_bits_for_a_depth() {
    let mut inputs = Inputs::new(1);
    inputs.set(0, [0.123_456_7, 0.3, 0.7, 1.1]);
    inputs.set(1, [0.512_345_6, 0.1, 0.2, 0.3]);
    let product = [v(0).read(), c(0).read()];
    let uses: [(&str, Program); 4] = [
        (
            "alone",
            mad_of_an_input().op(MOV, oc(0).all(), &[c(2).read()]),
        ),
        (
            "the product too",
            mad_of_an_input()
                .op(MUL, r(1).all(), &product)
                .op(MOV, oc(0).all(), &[r(1).read()]),
        ),
        (
            "the sum in a product",
            mad_of_an_input().op(MUL, oc(0).all(), &[r(0).read(), r(0).read()]),
        ),
        (
            "the product in another sum",
            mad_of_an_input().op_on_copies(
                8,
                MAD,
                oc(0).all(),
                &[product[0], product[1], c(3).read()],
            ),
        ),
    ];
    let depths = uses.map(|(name, program)| {
        let program = program.op(MOV, ODEPTH.write(1), &[r(0).lane(0)]);
        let targets = agree(name, &program.parse(), VariantKey::default(), &inputs);
        let bits = targets[4].iter().map(|pixel| pixel[0].to_bits());
        (name, bits.collect::<Vec<_>>())
    });
    let (_, first) = &depths[0];
    for (name, depth) in &depths[1..] {
        assert_eq!(depth, first, "{name}");
    }
}

/// `texkill` ends no pixel for a sum that is exactly zero, and every one just below it.
#[test]
fn a_mad_of_exactly_zero_ends_no_pixel() {
    for (last, is_kept) in [(-0.75, true), (-0.750_000_06, false)] {
        let mut inputs = Inputs::new(1);
        inputs.set(0, [1.5; 4]);
        inputs.set(1, [0.5; 4]);
        inputs.set(2, [last; 4]);
        let sources = [c(0).read(), c(1).read(), c(2).read()];
        let program = Program::pixel(3)
            .op_on_copies(4, MAD, r(0).all(), &sources)
            .op(TEXKILL, r(0).all(), &[])
            .op(MOV, oc(0).all(), &[c(0).read()]);
        let drawing = scene::compare_pixel(
            &mut Emitter::new(),
            &program.parse(),
            VariantKey::default(),
            &inputs,
        );
        let targets = drawing.expect("AIR").air;
        let is_drawn = targets[0][0][0].to_bits() != CLEAR.to_bits();
        assert_eq!(is_drawn, is_kept, "{last}");
    }
}
