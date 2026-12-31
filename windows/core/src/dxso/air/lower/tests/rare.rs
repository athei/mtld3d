//! Valid code few shaders have, and invalid code that is translated or refused with its cause.

use super::{
    program::{
        ADD, CALLNZ, CMP, ENDREP, IFC, LABEL, LESS, MOV, MUL, REP, RET, TEXBEML, TEXKILL, TEXLD,
        TEXLDD, a, boolean, int, label, o, r, s,
    },
    *,
};
use crate::dxso::{
    TextureType,
    air::tests::{disassembly::Module, scene::VertexShader},
};

/// Two input registers can have one semantic, and each shows its value.
///
/// The extra input behind them keeps its place among those the vertex shader writes.
#[test]
fn an_extra_semantic_of_two_registers_is_one_input() {
    let program = Program::pixel(3)
        .declare(DeclUsage::Normal, 0, v(0).all())
        .declare(DeclUsage::Normal, 0, v(1).all())
        .declare(DeclUsage::Tangent, 0, v(2).all())
        .op(MOV, oc(0).all(), &[v(0).read()])
        .op(MOV, oc(1).all(), &[v(1).swizzle([3, 2, 1, 0])])
        .op(MOV, oc(2).all(), &[v(2).read()])
        .parse();
    let variant = VariantKey {
        linked_input_mask: 0b11,
        color_out_mask: 0b111,
        ..VariantKey::DEFAULT
    };
    let inputs = Inputs::new(3);
    scene::refused("has already been specified for an input register", || {
        let pixels = agree("one semantic", &program, variant, &inputs);
        let [normal, reversed, tangent] = [0, 1, 2].map(|target| pixels[target][0]);
        let [x, y, z, w] = reversed;
        assert_close("the second register", [w, z, y, x], normal);
        assert!(!is_close(normal[0], tangent[0]), "{normal:?}, {tangent:?}");
    });
}

/// A factor behind many choices and signs can still be infinite, and its product with zero is zero.
#[test]
fn a_long_way_to_an_infinite_factor_is_not_a_finite_one() {
    let mut inputs = Inputs::new(1);
    inputs.set(0, [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 2.0]);
    inputs.set(1, [0.0; 4]);
    let mut emitter = Emitter::new();
    emitter.set_zero_products(true);
    for steps in 0..8 {
        let start = pixel_with_inputs().op(MOV, r(0).all(), &[c(0).read()]);
        let program = (0..steps).fold(start, |program, step| {
            let condition = v(step % 4).read();
            program.op(
                CMP,
                r(0).all(),
                &[condition, r(0).read().negated(), r(0).read()],
            )
        });
        let program = program.op(MUL, oc(0).all(), &[r(0).read(), c(1).read()]);
        let program = program.parse();
        let variant = VariantKey::default();
        let pixels = scene::draw_pixel(&mut emitter, &program, variant, &inputs).expect("AIR");
        for pixel in &pixels[0] {
            assert_close(&format!("{steps} steps"), *pixel, [0.0; 4]);
        }
    }
}

/// Of two definitions the last counts, also in the larger file of a software device.
#[test]
fn the_last_definition_past_the_hardware_file_counts() {
    let row = [5.0, 6.0, 7.0, 8.0];
    let start = Program::vertex(3)
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .declare(DeclUsage::Position, 0, v(0).all());
    let shader = |program: Program| {
        program
            .define(300, row)
            .op(MOV, o(0).all(), &[v(0).read()])
            .op(MOV, o(1).all(), &[c(300).read()])
            .parse()
    };
    let inputs = Inputs::new(2);
    // A device for hardware shaders has 256 constants and gives no reason for the refusal.
    scene::refused("Create*Shader", || {
        let once = agree_vertex("defined once", &shader(start.clone()), PLAIN, &inputs);
        let twice = shader(start.define(300, [1.0; 4]));
        let pixels = scene::draw_vertex(
            &mut Emitter::new(),
            &VertexShader::Program(&twice, PLAIN),
            &inputs,
        );
        let pixels = pixels.expect("AIR");
        reference::assert_vertices("defined twice", &twice, PLAIN, &inputs, &pixels);
        assert!(pixels == once, "the first definition shows");
    });
}

/// `texldd` hands Metal the slope along x before the one along y.
///
/// A level comes from the longer of the two, so no draw here tells them apart.
#[test]
fn an_explicit_slope_keeps_its_axis() {
    let program = pixel_with_inputs()
        .sampler(0, TextureType::Texture2D)
        .define(10, [0.25, 0.5, 0.0, 0.0])
        .define(11, [0.75, 0.125, 0.0, 0.0])
        .op(
            TEXLDD,
            oc(0).all(),
            &[v(0).read(), s(0).read(), c(10).read(), c(11).read()],
        )
        .parse();
    let mut emitter = Emitter::new();
    let module = emitter.pixel(&program, VariantKey::default());
    let body = Module::new(module.expect("AIR").bytes()).body();
    let sample = body.iter().find(|line| line.contains("_grad"));
    let sample = sample.expect("a sample with gradients");
    let slopes = "<float 0.25, float 0.5>, <float 0.75, float 0.125>";
    assert!(sample.contains(slopes), "{sample}");
}

/// The validator of D3D9 refuses a second declaration of an input. Here it changes nothing.
#[test]
fn a_second_declaration_of_an_attribute_changes_nothing() {
    let start = Program::vertex(3)
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Position, 0, v(0).all());
    let twice = start
        .clone()
        .declare(DeclUsage::Texcoord, 1, v(0).write(0b0011));
    let [once, twice] = [start, twice].map(|program| {
        let program = program.op(MOV, o(0).all(), &[v(0).read()]).parse();
        let (mask, planes, kinds) = PLAIN;
        let mut emitter = Emitter::new();
        let metallib = emitter.vertex(&program, mask, planes, kinds);
        metallib.expect("AIR").bytes().to_vec()
    });
    assert!(once == twice, "another module");
}

/// A boolean the shader defines reads as one or zero, whatever the draw binds.
#[test]
fn a_defined_boolean_reads_as_a_number() {
    let mut inputs = Inputs::new(1);
    inputs.bools = 0b01;
    let program = Program::pixel(3)
        .define_bool(0, false)
        .define_bool(1, true)
        .op(MOV, oc(0).write(0b0011), &[boolean(0).read()])
        .op(MOV, oc(0).write(0b1100), &[boolean(1).read()])
        .parse();
    let variant = VariantKey::default();
    scene::refused("Invalid reg type", || {
        let pixels = scene::draw_pixel(&mut Emitter::new(), &program, variant, &inputs);
        let pixels = pixels.expect("AIR");
        assert_close("defb", pixels[0][0], [0.0, 0.0, 1.0, 1.0]);
    });
}

/// `texkill` tests the lanes of its mask, so one without a lane ends no pixel.
#[test]
fn texkill_without_a_lane_ends_no_pixel() {
    let mut inputs = Inputs::new(1);
    inputs.set(0, [-1.0; 4]);
    inputs.set(1, [0.25, 0.5, 0.75, 1.0]);
    let program = Program::pixel(3)
        .op(MOV, r(0).all(), &[c(0).read()])
        .op(TEXKILL, r(0).write(0), &[])
        .op(MOV, oc(0).all(), &[c(1).read()])
        .parse();
    let variant = VariantKey::default();
    scene::refused("Writemask cannot be empty", || {
        let pixels = scene::draw_pixel(&mut Emitter::new(), &program, variant, &inputs);
        for pixel in &pixels.expect("AIR")[0] {
            assert_close("texkill", *pixel, [0.25, 0.5, 0.75, 1.0]);
        }
    });
}

/// An operand that is missing or out of range is refused wherever it is read.
#[test]
fn a_damaged_operand_names_the_cause() {
    const NO_OPERAND: &str = "an instruction without an operand";
    const FAR_TEMPORARY: &str = "a temporary past r31";
    let pixel = || Program::pixel(3).sampler(0, TextureType::Texture2D);
    let zero = c(0).read();
    let far = r(99).read();
    let texture = s(0).read();
    let cases = [
        (pixel().bare(ADD, &[]), NO_OPERAND),
        (pixel().bare(IFC | LESS, &[zero]), NO_OPERAND),
        (
            pixel()
                .bare(CALLNZ, &[label(0).read()])
                .bare(RET, &[])
                .bare(LABEL, &[label(0).read()])
                .bare(RET, &[]),
            NO_OPERAND,
        ),
        (pixel().op(TEXLD, r(0).all(), &[zero]), NO_OPERAND),
        (
            pixel().op(TEXLD, r(0).all(), &[far, texture]),
            FAR_TEMPORARY,
        ),
        (pixel().op(TEXLDD, r(0).all(), &[zero, texture]), NO_OPERAND),
        (
            pixel().op(MOV, r(0).all(), &[boolean(16).read()]),
            "an integer or boolean constant past register 15",
        ),
        (
            pixel()
                .bare(REP, &[int(0).read()])
                .op(MOV, c(4).all(), &[zero])
                .bare(ENDREP, &[]),
            "a register a pixel shader cannot write",
        ),
        (Program::pixel_1(3).op(TEXBEML, a(1).all(), &[]), NO_OPERAND),
    ];
    for (at, (program, reason)) in cases.into_iter().enumerate() {
        let program = program.parse();
        let refused = Emitter::new()
            .pixel(&program, VariantKey::default())
            .map(drop);
        let cause = AirError::Unsupported(reason);
        assert_eq!(refused.err(), Some(cause), "case {at}");
    }
}
