//! Varyings between stages of either compiler, by semantic.

use super::{
    program::{ADD, MOV, P0, o},
    scene::{PixelShader, VertexShader},
    *,
};
use crate::dxso::{
    FfPsKey, FfStage, FfStageFlags, FfVsFlags, FfVsKey, VariantFlags, decl_passthrough_code,
};

/// A vertex shader that packs several semantics into its outputs.
fn packing_vertex_shader() -> Program {
    Program::vertex(3)
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Texcoord, 0, o(1).write(0b0011))
        .declare(DeclUsage::Texcoord, 1, o(1).write(0b1100))
        .declare(DeclUsage::Normal, 0, o(2).write(0b0111))
        .declare(DeclUsage::Fog, 0, o(2).write(0b1000))
        .declare(DeclUsage::Color, 2, o(3).all())
        .declare(DeclUsage::PSize, 0, o(4).write(0b0010))
        .declare(DeclUsage::Color, 0, o(4).write(0b0101))
        .declare(DeclUsage::Tangent, 11, o(5).all())
        .declare(DeclUsage::Position, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 0, v(1).all())
        .declare(DeclUsage::Texcoord, 1, v(2).all())
        .op(MOV, o(0).all(), &[v(0).read()])
        .op(MOV, o(1).all(), &[v(1).read()])
        .op(ADD, o(2).all(), &[v(1).read(), v(2).read()])
        .op(MOV, o(3).all(), &[v(2).swizzle([3, 2, 1, 0])])
        .op(MOV, o(4).all(), &[v(1).swizzle([2, 0, 3, 1])])
        .op(MOV, o(5).write(0b0101), &[v(2).read()])
}

/// A pixel shader that reads them back from other registers.
///
/// Its extra semantics are NORMAL0, COLOR2, TANGENT11 and, which the vertex
/// shader does not write, BINORMAL1.
fn reading_pixel_shader() -> Program {
    Program::pixel(3)
        .declare(DeclUsage::Normal, 0, v(4).write(0b0111))
        .declare(DeclUsage::Color, 2, v(0).all())
        .declare(DeclUsage::Tangent, 11, v(1).all())
        .declare(DeclUsage::Binormal, 1, v(2).all())
        .declare(DeclUsage::Texcoord, 1, v(3).write(0b0011))
        .declare(DeclUsage::Texcoord, 0, v(3).write(0b1100))
        .declare(DeclUsage::Color, 0, v(5).all())
        .declare(DeclUsage::Fog, 0, v(6).write(0b0001))
        .op(MOV, oc(0).all(), &[v(4).read()])
        .op(ADD, oc(1).all(), &[v(0).read(), v(2).read()])
        .op(ADD, oc(2).all(), &[v(1).read(), v(3).read()])
        .op(ADD, oc(3).all(), &[v(5).read(), v(6).lane(0)])
}

const LINKED: VariantKey = VariantKey {
    linked_input_mask: 0b0111,
    color_out_mask: 0b1111,
    ..VariantKey::DEFAULT
};

/// Draw a pair in every combination of the compilers and compare with the MSL one.
///
/// The result is the pair from AIR.
fn link(
    name: &str,
    vertex: &VertexShader<'_>,
    pixel: &PixelShader<'_>,
    variant: VariantKey,
    inputs: &Inputs,
) -> Pixels {
    let pairs = scene::draw_pairs(&mut Emitter::new(), vertex, pixel, variant, inputs);
    let [air, air_msl, msl_air, msl] = pairs.expect("AIR");
    for (pair, air) in [
        ("AIR with AIR", air.clone()),
        ("AIR with MSL", air_msl),
        ("MSL with AIR", msl_air),
    ] {
        let comparison = scene::Comparison {
            air,
            msl: msl.clone(),
        };
        assert_agreement(&comparison, &format!("{name}: {pair}"));
    }
    air
}

#[test]
fn stages_of_either_compiler_link_by_semantic() {
    let writing = packing_vertex_shader().parse();
    let reading = reading_pixel_shader().parse();
    let vertex = VertexShader::Program(&writing, PLAIN);
    let pixel = PixelShader::Program(&reading);
    link("programs", &vertex, &pixel, LINKED, &Inputs::new(3));

    let mut inputs = Inputs::new(3);
    inputs.set_attribute(1, [0.25, 0.5, -0.75, 2.0]);
    inputs.set_attribute(2, [3.0, -1.5, 0.125, 1.0]);
    let pixels = link("flat programs", &vertex, &pixel, LINKED, &inputs);
    let fed = reference::fed_by(&writing, PLAIN, &inputs);
    reference::assert_fed_pixels("programs", &reading, LINKED, &inputs, (&fed, &pixels));
}

/// A key with every varying of the pipeline, fogged and lit by one point light.
fn full_vertex_key() -> FfVsKey {
    FfVsKey {
        flags: FfVsFlags::HAS_NORMAL
            | FfVsFlags::HAS_COLOR0
            | FfVsFlags::HAS_COLOR1
            | FfVsFlags::LIGHTING_ENABLED
            | FfVsFlags::COLOR_VERTEX
            | FfVsFlags::SPECULAR_ENABLE,
        input_tex_coord_count: 2,
        tex_coord_count: 3,
        light_active_mask: 1,
        light_directional_mask: 0,
        light_spot_mask: 0,
        diffuse_source: 1,
        ambient_source: 0,
        specular_source: 2,
        emissive_source: 1,
        fog_mode: 1,
        tci: [0, 1, 2 << 4, 0, 0, 0, 0, 0],
        passthrough: [0; _],
        tex_coord_dims: [2, 4, 0, 0, 0, 0, 0, 0],
        tt_flags: [0, 3, 0, 0, 0, 0, 0, 0],
        vertex_blend_count: 0,
        declared_weights_count: 0,
        clip_plane_count: 0,
        reserved: 0,
    }
}

/// A key of three textured stages with the specular add.
fn full_pixel_key() -> FfPsKey {
    let modulate = FfStage {
        color_op: 4,
        color_arg1: 2,
        color_arg2: 1,
        alpha_op: 4,
        alpha_arg1: 2,
        alpha_arg2: 0,
        flags: FfStageFlags::HAS_TEXTURE,
    };
    let mut stages = [FfStage {
        color_op: 1,
        ..FfStage::default()
    }; 8];
    stages[..3].fill(modulate);
    FfPsKey {
        stages,
        specular_add: true,
        tt_projected_mask: 0b10,
    }
}

/// Inputs whose first eight constants are matrices that keep a position.
fn identity_inputs(seed: u64) -> Inputs {
    let mut inputs = Inputs::new(seed);
    for row in 0..8 {
        inputs.set(
            row,
            std::array::from_fn(|lane| f32::from(u8::from(lane == row % 4))),
        );
    }
    inputs
}

/// A stage of the fixed-function pipeline draws with one of its own and with a program.
#[test]
fn fixed_stages_link_with_programs_and_each_other() {
    let writing = packing_vertex_shader().parse();
    let reading = reading_pixel_shader().parse();
    let program_vertex = VertexShader::Program(&writing, PLAIN);
    let program_pixel = PixelShader::Program(&reading);
    let vertex_key = full_vertex_key();
    let pixel_key = full_pixel_key();
    let vertex = VertexShader::Fixed(&vertex_key);
    let pixel = PixelShader::Fixed(&pixel_key);
    let fogged = VariantKey {
        flags: VariantFlags::VERTEX_FOG,
        ..VariantKey::DEFAULT
    };
    let unlinked = VariantKey {
        linked_input_mask: 0,
        ..LINKED
    };
    for seed in 1..=4 {
        let inputs = identity_inputs(seed);
        link("both fixed", &vertex, &pixel, fogged, &inputs);
        link("program first", &program_vertex, &pixel, fogged, &inputs);
        link("program last", &vertex, &program_pixel, unlinked, &inputs);
    }
}

/// The numbers a stage of the fixed-function pipeline hands on and takes, without light or fog.
#[test]
fn fixed_stages_hand_on_the_attributes() {
    let mut vertex_key = full_vertex_key();
    vertex_key.flags = FfVsFlags::HAS_COLOR0 | FfVsFlags::HAS_COLOR1;
    vertex_key.light_active_mask = 0;
    vertex_key.fog_mode = 0;
    vertex_key.tex_coord_count = 2;
    vertex_key.tci = [0, 1, 0, 0, 0, 0, 0, 0];
    vertex_key.tex_coord_dims = [4; 8];
    vertex_key.tt_flags = [0; 8];
    // Both colours, added.
    let mut pixel_key = full_pixel_key();
    pixel_key.stages[0] = FfStage {
        color_op: 2,
        color_arg1: 0,
        alpha_op: 2,
        alpha_arg1: 0,
        ..FfStage::default()
    };
    pixel_key.stages[1] = pixel_key.stages[3];
    pixel_key.tt_projected_mask = 0;
    let mut inputs = identity_inputs(3);
    let (diffuse, specular) = ([0.5, 0.25, 0.125, 0.75], [0.25, 0.5, 0.5, 0.0]);
    let sets = [[0.25, 0.5, -0.75, 2.0], [3.0, -1.5, 0.125, 1.0]];
    // The corners have a `w` a fixed vertex ignores. Four times as far out they
    // cover the target all the same, at a depth of a half.
    inputs.set(4, [4.0, 0.0, 0.0, 0.0]);
    inputs.set(5, [0.0, 4.0, 0.0, 0.0]);
    inputs.set(6, [0.0, 0.0, 0.0, 0.5]);
    for (index, value) in [(2, diffuse), (3, specular), (4, sets[0]), (5, sets[1])] {
        inputs.set_attribute(index, value);
    }
    let (vertex, pixel) = (
        VertexShader::Fixed(&vertex_key),
        PixelShader::Fixed(&pixel_key),
    );
    let writing = packing_vertex_shader().parse();
    let reading = reading_pixel_shader().parse();
    let unlinked = VariantKey {
        linked_input_mask: 0,
        ..LINKED
    };

    let program = PixelShader::Program(&reading);
    let pixels = link("into a program", &vertex, &program, unlinked, &inputs);
    // The variant says that nothing feeds the others, and they read zero.
    let fed = reference::Fed::flat(&[
        ("normal0", [0.0; 4]),
        ("color2", [0.0; 4]),
        ("tangent11", [0.0; 4]),
        ("binormal1", [0.0; 4]),
        ("color0", diffuse),
        ("texcoord0", sets[0]),
        ("texcoord1", sets[1]),
        ("fog", [1.0; 4]),
    ]);
    reference::assert_fed_pixels("handed on", &reading, unlinked, &inputs, (&fed, &pixels));

    let drawn = |pixels: &Pixels| {
        let mut drawn = pixels[0].iter().filter(|pixel| pixel[3] >= 0.0);
        *drawn.next().expect("a drawn pixel")
    };
    let plain = VariantKey::DEFAULT;
    let pixels = link("both fixed", &vertex, &pixel, plain, &inputs);
    assert_close("both fixed", drawn(&pixels), [0.75, 0.75, 0.625, 0.75]);
    // The program returns lanes z and w of its first input as red and blue. The
    // lanes it leaves out are one, and its second colour is zero.
    inputs.set_attribute(1, [0.0, 0.0, 0.375, 0.625]);
    let program = VertexShader::Program(&writing, PLAIN);
    let pixels = link("from a program", &program, &pixel, plain, &inputs);
    assert_close("from a program", drawn(&pixels), [0.375, 1.0, 0.625, 1.0]);
}

/// What a pretransformed vertex passes on reaches the inputs of a program by semantic.
///
/// The key names TANGENT11, BINORMAL3, NORMAL0, COLOR2 and FOG0; the program
/// reads all but the second, in another order.
#[test]
fn a_pretransformed_vertex_feeds_the_semantics_of_a_program() {
    let mut key = full_vertex_key();
    key.flags = FfVsFlags::HAS_RHW | FfVsFlags::HAS_COLOR0;
    key.light_active_mask = 0;
    key.fog_mode = 0;
    // The usages as a declaration numbers them.
    let elements = [(6, 11), (7, 3), (3, 0), (10, 2), (11, 0)];
    for (code, (usage, index)) in key.passthrough.iter_mut().zip(elements) {
        *code = decl_passthrough_code(usage, index).expect("an element that passes");
    }
    let program = reading_pixel_shader().parse();
    let vertex = VertexShader::Fixed(&key);
    let pixel = PixelShader::Program(&program);
    for seed in 1..=2 {
        let mut inputs = Inputs::new(seed);
        // A viewport of two pixels around the corners that cover the target.
        inputs.set(0, [2.0, 2.0, -1.0, -1.0]);
        for index in 1..16 {
            inputs.set_attribute(index, inputs.attribute(0, index));
        }
        // The twin lets a colour outside zero to one through.
        inputs.set_attribute(2, [0.75, 0.5, 0.125, 1.0]);
        let pixels = link("passed on", &vertex, &pixel, LINKED, &inputs);
        // Each element has an attribute of its own from the fifteenth on, but
        // the second lies across the position. The first texture coordinate
        // has two lanes; what the others hold is open.
        let passed = [
            ("tangent11", 15),
            ("normal0", 17),
            ("color2", 18),
            ("fog", 19),
            ("color0", 2),
            ("texcoord1", 5),
        ];
        let passed = passed.map(|(name, index)| (name, inputs.attribute(0, index)));
        let fed = reference::Fed::flat(&passed);
        let of_draw = (&fed, &pixels);
        reference::assert_fed_pixels("passed on", &program, LINKED, &inputs, of_draw);
    }
}

/// The variant says which of its extra semantics the vertex shader writes.
#[test]
fn an_input_the_vertex_shader_does_not_write_reads_zero() {
    let program = reading_pixel_shader().parse();
    for linked_input_mask in [0b0000, 0b0101, 0b1010, 0b1111] {
        let variant = VariantKey {
            linked_input_mask,
            ..LINKED
        };
        let name = format!("linked {linked_input_mask:b}");
        agree(&name, &program, variant, &Inputs::new(4));
    }
}

/// A declaration that names no lane stands for all four.
#[test]
fn a_declaration_without_a_mask_has_every_lane() {
    let program = Program::pixel(3)
        .declare(DeclUsage::Texcoord, 0, v(0).write(0))
        .declare(DeclUsage::Texcoord, 1, v(1).all())
        .op(MOV, oc(0).all(), &[v(0).read()])
        .parse();
    let mut inputs = Inputs::new(3);
    let value = [0.25, 0.5, 0.75, 2.0];
    inputs.set_coordinate(0, value);
    let pixels = agree("no mask", &program, VariantKey::DEFAULT, &inputs);
    assert_close("no mask", pixels[0][0], value);
    let program = Program::vertex(3)
        .declare(DeclUsage::Position, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 0, v(1).all())
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Texcoord, 0, o(1).write(0))
        .op(MOV, o(0).all(), &[v(0).read()])
        .op(MOV, o(1).all(), &[v(1).read()])
        .parse();
    agree_vertex("no mask", &program, PLAIN, &Inputs::new(3));
}

/// A pixel shader has eight inputs outside the fixed varyings; a ninth reads zero.
#[test]
fn a_ninth_extra_input_reads_zero() {
    let start = (0..9).fold(Program::pixel(3), |program, at| {
        program.declare(DeclUsage::Binormal, at, v(at).all())
    });
    let program = start
        .op(MOV, oc(0).all(), &[v(7).read()])
        .op(MOV, oc(1).all(), &[v(8).read()])
        .parse();
    let variant = VariantKey {
        linked_input_mask: u8::MAX,
        color_out_mask: 0b11,
        ..VariantKey::DEFAULT
    };
    let pixels = agree("nine extras", &program, variant, &Inputs::new(3));
    assert_eq!(pixels[1][0].map(f32::to_bits), [0; 4]);
    assert_ne!(pixels[0][0].map(f32::to_bits), [0; 4]);
}

/// A vertex shader can give every lane of twelve registers a semantic of its own.
#[test]
fn a_semantic_per_lane_reaches_the_pixel_shader() {
    const USAGES: [DeclUsage; 3] = [DeclUsage::Normal, DeclUsage::Tangent, DeclUsage::Binormal];
    let semantic = |number: usize| {
        let index = u32::try_from(number % 16).expect("a small number");
        (USAGES[number / 16], index)
    };
    let lane = |number: usize| 1 << (number % 4);
    let register = |number: usize| u32::try_from(number / 4).expect("a small number");
    let vertex = (0..48)
        .fold(Program::vertex(3), |program, number| {
            let (usage, index) = semantic(number);
            program.declare(usage, index, o(register(number)).write(lane(number)))
        })
        .declare(DeclUsage::Position, 0, o(12).all())
        .declare(DeclUsage::Position, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 0, v(1).all())
        .op(MOV, o(12).all(), &[v(0).read()]);
    let vertex = (0..12)
        .fold(vertex, |program, index| {
            program.op(ADD, o(index).all(), &[v(1).read(), c(index).read()])
        })
        .parse();
    let variant = VariantKey {
        linked_input_mask: 0b1111,
        color_out_mask: 0b1111,
        ..VariantKey::DEFAULT
    };
    for first in (0..48).step_by(4) {
        let pixel = (0..4).fold(Program::pixel(3), |program, at| {
            let (usage, index) = semantic(first + at);
            let input = v(u32::try_from(at).expect("a small number"));
            program.declare(usage, index, input.write(1))
        });
        let pixel = (0..4)
            .fold(pixel, |program, at| {
                program.op(MOV, oc(at).all(), &[v(at).lane(0)])
            })
            .parse();
        let name = format!("semantics from {first}");
        let vertex = VertexShader::Program(&vertex, PLAIN);
        let pixel = PixelShader::Program(&pixel);
        link(&name, &vertex, &pixel, variant, &Inputs::new(5));
    }
}

#[test]
fn shared_and_moved_outputs_reach_their_members() {
    let program = packing_vertex_shader().parse();
    for seed in 1..5 {
        agree_vertex("packed", &program, PLAIN, &Inputs::new(seed));
    }
    let start = Program::vertex(3)
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Position, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 0, v(1).all())
        .op(MOV, o(0).all(), &[v(0).read()]);
    let source = [v(1).read()];
    for (name, program) in [
        (
            "two semantics on one lane",
            start
                .clone()
                .declare(DeclUsage::Color, 0, o(1).all())
                .declare(DeclUsage::Texcoord, 2, o(1).all())
                .op(MOV, o(1).write(0b0110), &source),
        ),
        (
            "a shared register nothing writes",
            start
                .clone()
                .declare(DeclUsage::Fog, 0, o(1).write(1))
                .declare(DeclUsage::PSize, 0, o(1).write(2))
                .declare(DeclUsage::Color, 0, o(1).write(4))
                .declare(DeclUsage::Normal, 0, o(1).write(8)),
        ),
        (
            "shared fog a predicate leaves alone",
            start
                .clone()
                .declare(DeclUsage::Fog, 0, o(1).write(1))
                .declare(DeclUsage::Normal, 0, o(1).write(6))
                .op_if(P0.read(), MOV, o(1).write(0b0111), &source),
        ),
        (
            "fog in the last lane",
            start
                .clone()
                .declare(DeclUsage::Fog, 0, o(3).write(0b1000))
                .op(MOV, o(3).all(), &source),
        ),
        (
            "fog in a lane without a write",
            start
                .clone()
                .declare(DeclUsage::Color, 1, o(2).all())
                .declare(DeclUsage::Fog, 0, o(3).write(0b1000))
                .op(MOV, o(2).all(), &source)
                .op(MOV, o(3).write(0b0111), &source),
        ),
        (
            "colours past one",
            start
                .clone()
                .declare(DeclUsage::Color, 0, o(1).all())
                .declare(DeclUsage::Color, 1, o(2).all())
                .op(ADD, o(1).all(), &[v(1).read(), v(1).read()])
                .op(MOV, o(2).all(), &[v(1).read().negated()]),
        ),
        (
            "an output without a declaration",
            start.op(MOV, o(7).all(), &source),
        ),
    ] {
        for seed in 1..3 {
            agree_vertex(name, &program.parse(), PLAIN, &Inputs::new(seed));
        }
    }
}

#[test]
fn inputs_of_model_3_follow_their_declarations() {
    let start = Program::pixel(3);
    for (name, program) in [
        (
            "lanes outside the declaration",
            start
                .clone()
                .declare(DeclUsage::Texcoord, 4, v(0).write(0b0011))
                .op(MOV, oc(0).all(), &[v(0).read()]),
        ),
        (
            "a shared input",
            start
                .clone()
                .declare(DeclUsage::Texcoord, 4, v(0).write(0b0010))
                .declare(DeclUsage::Color, 1, v(0).write(0b1010))
                .op(MOV, oc(0).all(), &[v(0).read()]),
        ),
        (
            "the semantics of the raster",
            start
                .clone()
                .declare(DeclUsage::Position, 1, v(0).all())
                .declare(DeclUsage::PSize, 0, v(1).all())
                .declare(DeclUsage::Fog, 0, v(2).all())
                .op(MOV, oc(0).all(), &[v(0).read()])
                .op(ADD, oc(1).all(), &[v(1).read(), v(2).read()]),
        ),
        (
            "an input without a declaration",
            start.op(ADD, oc(0).all(), &[v(0).read(), v(1).read()]),
        ),
    ] {
        let variant = VariantKey {
            color_out_mask: 0b11,
            ..VariantKey::default()
        };
        agree(name, &program.parse(), variant, &Inputs::new(2));
    }
}
