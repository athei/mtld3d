//! Varyings between stages of either compiler, by semantic.

use super::{
    program::{ADD, MOV, P0, o},
    *,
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
        .declare(DeclUsage::Tangent, 3, o(5).all())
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
/// Its extra semantics are NORMAL0, COLOR2, TANGENT3 and, which the vertex
/// shader does not write, BINORMAL1.
fn reading_pixel_shader() -> Program {
    Program::pixel(3)
        .declare(DeclUsage::Normal, 0, v(4).write(0b0111))
        .declare(DeclUsage::Color, 2, v(0).all())
        .declare(DeclUsage::Tangent, 3, v(1).all())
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

#[test]
fn stages_of_either_compiler_link_by_semantic() {
    let vertex = packing_vertex_shader().parse();
    let pixel = reading_pixel_shader().parse();
    let inputs = Inputs::new(3);
    let pairs = scene::draw_pairs(&mut Emitter::new(), &vertex, &pixel, LINKED, &inputs);
    let Some([air, air_msl, msl_air, msl]) = pairs.expect("AIR") else {
        return;
    };
    for (name, air) in [
        ("AIR with AIR", air),
        ("AIR with MSL", air_msl),
        ("MSL with AIR", msl_air),
    ] {
        let comparison = scene::Comparison {
            air,
            msl: msl.clone(),
        };
        assert_agreement(&comparison, name);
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
