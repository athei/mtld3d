//! Varyings between stages of either compiler, by semantic.

use super::{
    program::{ADD, MOV, P0, o},
    scene::{PixelShader, VertexShader},
    *,
};
use crate::dxso::{FfPsKey, FfStage, FfStageFlags, FfVsFlags, FfVsKey, decl_passthrough_code};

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
/// False without a Metal device.
fn link(
    name: &str,
    vertex: &VertexShader<'_>,
    pixel: &PixelShader<'_>,
    variant: VariantKey,
    inputs: &Inputs,
) -> bool {
    let pairs = scene::draw_pairs(&mut Emitter::new(), vertex, pixel, variant, inputs);
    let Some([air, air_msl, msl_air, msl]) = pairs.expect("AIR") else {
        return false;
    };
    for (pair, air) in [
        ("AIR with AIR", air),
        ("AIR with MSL", air_msl),
        ("MSL with AIR", msl_air),
    ] {
        let comparison = scene::Comparison {
            air,
            msl: msl.clone(),
        };
        assert_agreement(&comparison, &format!("{name}: {pair}"));
    }
    true
}

#[test]
fn stages_of_either_compiler_link_by_semantic() {
    let vertex = packing_vertex_shader().parse();
    let pixel = reading_pixel_shader().parse();
    let vertex = VertexShader::Program(&vertex, PLAIN);
    let pixel = PixelShader::Program(&pixel);
    link("programs", &vertex, &pixel, LINKED, &Inputs::new(3));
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
        fog_mode: 1,
        ..VariantKey::DEFAULT
    };
    let unlinked = VariantKey {
        linked_input_mask: 0,
        ..LINKED
    };
    for seed in 1..=4 {
        let inputs = identity_inputs(seed);
        if !(link("both fixed", &vertex, &pixel, fogged, &inputs)
            && link("program first", &program_vertex, &pixel, fogged, &inputs)
            && link("program last", &vertex, &program_pixel, unlinked, &inputs))
        {
            return;
        }
    }
}

/// What a pretransformed vertex passes on reaches the inputs of a program by semantic.
///
/// The key names TANGENT11, NORMAL0, COLOR2 and FOG0; the program reads them
/// in another order.
#[test]
fn a_pretransformed_vertex_feeds_the_semantics_of_a_program() {
    let mut key = full_vertex_key();
    key.flags = FfVsFlags::HAS_RHW | FfVsFlags::HAS_COLOR0;
    key.light_active_mask = 0;
    key.fog_mode = 0;
    // The usages as a declaration numbers them.
    let elements = [(6, 11), (3, 0), (10, 2), (11, 0)];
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
        // The twin lets a colour outside zero to one through.
        inputs.set_attribute(2, [0.75, 0.5, 0.125, 1.0]);
        if !link("passed on", &vertex, &pixel, LINKED, &inputs) {
            return;
        }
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
        if agree(&name, &program, variant, &Inputs::new(4)).is_none() {
            return;
        }
    }
}

/// A vertex shader can give every lane of eleven registers a semantic of its own.
#[test]
fn a_semantic_per_lane_reaches_the_pixel_shader() {
    const USAGES: [DeclUsage; 3] = [DeclUsage::Normal, DeclUsage::Tangent, DeclUsage::Binormal];
    let semantic = |number: usize| {
        let index = u32::try_from(number % 16).expect("a small number");
        (USAGES[number / 16], index)
    };
    let lane = |number: usize| 1 << (number % 4);
    let register = |number: usize| u32::try_from(1 + number / 4).expect("a small number");
    let vertex = (0..44)
        .fold(Program::vertex(3), |program, number| {
            let (usage, index) = semantic(number);
            program.declare(usage, index, o(register(number)).write(lane(number)))
        })
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Position, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 0, v(1).all())
        .op(MOV, o(0).all(), &[v(0).read()]);
    let vertex = (1..12)
        .fold(vertex, |program, index| {
            program.op(ADD, o(index).all(), &[v(1).read(), c(index).read()])
        })
        .parse();
    let variant = VariantKey {
        linked_input_mask: 0b1111,
        color_out_mask: 0b1111,
        ..VariantKey::DEFAULT
    };
    for first in (0..44).step_by(4) {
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
        if !link(&name, &vertex, &pixel, variant, &Inputs::new(5)) {
            return;
        }
    }
}

#[test]
fn shared_and_moved_outputs_reach_their_members() {
    let program = packing_vertex_shader().parse();
    for seed in 1..5 {
        if agree_vertex("packed", &program, PLAIN, &Inputs::new(seed)).is_none() {
            return;
        }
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
            if agree_vertex(name, &program.parse(), PLAIN, &Inputs::new(seed)).is_none() {
                return;
            }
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
        if agree(name, &program.parse(), variant, &Inputs::new(2)).is_none() {
            return;
        }
    }
}
