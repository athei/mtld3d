//! Every semantic of model 3, by its usage and its index.
//!
//! The random shaders have a few of them, and what reads the declarations is
//! code the emitter and the interpreter share. A device reads the bytecode by
//! itself, so a semantic taken for another one shows there.

use super::{
    super::{
        program::{ADD, MOV, Program, c, o, oc, v},
        scene::{self, Inputs},
    },
    assert_pixels, assert_vertices,
};
use crate::dxso::{DeclUsage, VariantKey, VsSamplerKinds, air::Emitter};

const USAGES: [DeclUsage; 14] = [
    DeclUsage::Position,
    DeclUsage::BlendWeight,
    DeclUsage::BlendIndices,
    DeclUsage::Normal,
    DeclUsage::PSize,
    DeclUsage::Texcoord,
    DeclUsage::Tangent,
    DeclUsage::Binormal,
    DeclUsage::TessFactor,
    DeclUsage::PositionT,
    DeclUsage::Color,
    DeclUsage::Fog,
    DeclUsage::Depth,
    DeclUsage::Sample,
];
/// Indices of a usage.
const INDICES: u32 = 16;
/// Semantics of one shader.
const TOGETHER: usize = 4;

/// Groups of semantics of one usage that are neither the position nor the size of a point.
///
/// Both have a meaning of their own, and a pixel shader cannot read them.
fn groups() -> Vec<Vec<(DeclUsage, u32)>> {
    let of_usage = |usage| {
        let has_own_meaning = matches!(usage, DeclUsage::Position | DeclUsage::PSize);
        let all: Vec<_> = (u32::from(has_own_meaning)..INDICES)
            .map(|index| (usage, index))
            .collect();
        // D3D9 refuses the first transformed position, so it stays alone.
        let (alone, others) = all.split_at(usize::from(usage == DeclUsage::PositionT));
        let groups = alone.chunks(1).chain(others.chunks(TOGETHER));
        groups.map(<[_]>::to_vec).collect::<Vec<_>>()
    };
    USAGES.into_iter().flat_map(of_usage).collect()
}

/// What D3D9 says to a vertex shader that returns these semantics.
const fn refusal(group: &[(DeclUsage, u32)]) -> Option<&'static str> {
    match group {
        [(DeclUsage::TessFactor, _), ..] => Some("'tessfactor'"),
        [(DeclUsage::PositionT, 0), ..] => Some("positiont0"),
        [(DeclUsage::Sample, _), ..] => Some("'sample'"),
        _ => None,
    }
}

#[test]
fn a_pixel_shader_reads_every_semantic() {
    let variant = VariantKey {
        color_out_mask: 0xF,
        linked_input_mask: 0xF,
        ..VariantKey::DEFAULT
    };
    let inputs = Inputs::new(11);
    let mut emitter = Emitter::new();
    for group in groups() {
        let numbered = || (0..).zip(&group);
        let program = numbered().fold(Program::pixel(3), |program, (register, &(usage, index))| {
            program.declare(usage, index, v(register).all())
        });
        let program = (0..4).fold(program, |program, target| {
            let register = target % u32::try_from(group.len()).expect("a few");
            program.op(MOV, oc(target).all(), &[v(register).read()])
        });
        let program = program.parse();
        let name = format!("{group:?}");
        scene::refused(refusal(&group), || {
            let pixels = scene::draw_pixel(&mut emitter, &program, variant, &inputs);
            let pixels = pixels.unwrap_or_else(|error| panic!("{name}: {error:?}"));
            assert_pixels(&name, &program, variant, &inputs, &pixels);
        });
    }
}

#[test]
fn a_vertex_shader_reads_and_returns_every_semantic() {
    let key = (u16::MAX, 0, VsSamplerKinds::default());
    let inputs = Inputs::points(12);
    for group in groups() {
        let program = Program::vertex(3)
            .declare(DeclUsage::Position, 0, v(0).all())
            .declare(DeclUsage::Position, 0, o(0).all())
            .op(MOV, o(0).all(), &[v(0).read()]);
        let program = (1..)
            .zip(&group)
            .fold(program, |program, (at, &(usage, index))| {
                program
                    .declare(usage, index, v(at).all())
                    .declare(usage, index, o(at).all())
                    .op(ADD, o(at).all(), &[v(at).read(), c(at).read()])
            });
        let program = program.parse();
        let name = format!("{group:?}");
        scene::refused(refusal(&group), || {
            let result = scene::compare_vertex(&mut Emitter::new(), &program, key, &inputs);
            let drawn = result.unwrap_or_else(|error| panic!("{name}: {error:?}"));
            assert_vertices(&name, &program, key, &inputs, &drawn.air);
        });
    }
}
