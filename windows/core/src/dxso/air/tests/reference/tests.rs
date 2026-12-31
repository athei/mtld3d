//! That the judge finds what it is told to find.

use super::{
    super::{
        program::{ADD, MOV, Program, c, o, v},
        scene::varying_name,
    },
    *,
};

/// A shader that returns a sum as its first coordinate, with the state of its draw.
const KEY: (u16, u8, VsSamplerKinds) = (
    u16::MAX,
    0,
    VsSamplerKinds {
        volume_mask: 0,
        cube_mask: 0,
        lod_table: false,
    },
);

/// The points of the shader with what it returns, and with `change` in one lane of one vertex.
fn drawn(change: f32) -> Judgement {
    const CHANGED: usize = 40;
    let program = Program::vertex(3)
        .declare(DeclUsage::Position, 0, v(0).all())
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .op(MOV, o(0).all(), &[v(0).read()])
        .op(ADD, o(1).all(), &[v(0).read(), c(0).read()])
        .parse();
    let inputs = Inputs::points(1);
    let varyings = VertexShader::Program(&program, KEY).varyings();
    let sum = varying_name(Semantic::new(DeclUsage::Texcoord, 0));
    let sum = varyings.shown().position(|name| name == sum);
    let constant = inputs.constant(0).expect("a constant");
    let pixels = points(&program, KEY, &inputs, &|vertex, number| {
        if Some(number) != sum {
            return [APART; 4];
        }
        let position = inputs.attribute(vertex, 0);
        let mut row = std::array::from_fn(|lane| position[lane] + constant[lane]);
        if vertex == CHANGED {
            row[2] += change;
        }
        row
    });
    let call = Call {
        program: &program,
        inputs: &inputs,
        options: Options::empty(),
    };
    call.judge_vertices(KEY, &pixels)
}

#[test]
fn the_judge_accepts_what_the_shader_returns_and_no_other_number() {
    let right = drawn(0.0);
    assert!(right.failures.is_empty(), "{:?}", right.texts());
    assert!(right.judged > 0);
    let wrong = drawn(0.01);
    let outputs: Vec<_> = wrong
        .failures
        .iter()
        .map(|failure| &failure.output)
        .collect();
    assert_eq!(outputs, ["texcoord0 lane 2"]);
}
