//! Random vertex shaders and their draws.

use super::{
    super::super::{
        program::{MOV, Program, o, od, ot, r, raster, v},
        scene::{Inputs, POINTS, Random},
    },
    Profile, SLOTS, Writer, body, definitions, inputs,
};
use crate::dxso::{DeclUsage, TextureType, VsSamplerKinds};

/// A vertex shader and its draw.
pub struct VertexShader {
    pub program: Program,
    pub key: (u16, u8, VsSamplerKinds),
    pub inputs: Inputs,
}

pub fn vertex(profile: Profile, seed: u64) -> VertexShader {
    let mut random = Random::new(seed);
    let random = &mut random;
    let mut inputs = inputs(seed, random);
    place_vertices(&mut inputs, random);
    let mut program = profile.header().declare(DeclUsage::Position, 0, v(0).all());
    for index in 1..8 {
        program = program.declare(DeclUsage::Texcoord, index - 1, v(index).all());
    }
    let mut kinds = VsSamplerKinds {
        volume_mask: 0,
        cube_mask: 0,
        lod_table: random.below(2) == 0,
    };
    if profile == Profile::Vs3 {
        for slot in 0..SLOTS {
            let kind = match random.below(4) {
                0 => {
                    kinds.volume_mask |= 1 << slot;
                    TextureType::Texture3D
                }
                1 => {
                    kinds.cube_mask |= 1 << slot;
                    TextureType::TextureCube
                }
                _ => TextureType::Texture2D,
            };
            program = program.sampler(u32::try_from(slot).expect("a slot"), kind);
        }
        program = output_declarations(program);
    }
    program = definitions(program, profile, random);
    let position = if profile == Profile::Vs3 {
        o(0)
    } else {
        raster(0)
    };
    let body = body(profile, random, |writer| {
        writer.op(MOV, position.all(), &[v(0).read()]);
        if profile == Profile::Vs3 {
            writer.outputs_of_model_3();
        } else {
            writer.outputs_of_model_2();
        }
    });
    let planes = if random.below(3) == 0 {
        u8::try_from(random.below(3)).expect("two bits")
    } else {
        0
    };
    // Some draws provide no attribute for an input.
    let provided = if random.below(4) == 0 {
        0b0111_1011
    } else {
        u16::MAX
    };
    VertexShader {
        program: program.append(&body),
        key: (provided, planes, kinds),
        inputs,
    }
}

/// Give each vertex eight by eight pixels of its own, whatever size the shader names.
fn place_vertices(inputs: &mut Inputs, random: &mut Random) {
    let columns = POINTS.isqrt();
    let half =
        |cell: usize| (f32::from(u16::try_from(cell).expect("a small number")) + 0.5) / 8.0 - 1.0;
    inputs.point = [8.0, 8.0, 8.0, 0.0];
    // The fixup is one the draw makes, and the scale would enlarge the points.
    inputs.fixup[3] = 1.0;
    let [right, up, ..] = inputs.fixup;
    for vertex in 0..POINTS {
        let w = [1.0, 2.0, 0.5][random.below(3)];
        let place = [
            (half(vertex % columns) - right) * w,
            (-half(vertex / columns) - up) * w,
            random.between(0.05, 0.9) * w,
            w,
        ];
        let first = vertex * inputs.attributes.len() / POINTS;
        inputs.attributes[first..][..4].copy_from_slice(&place);
    }
}

/// Outputs of `vs_3_0`: some share a register, some are outside the fixed varyings.
fn output_declarations(program: Program) -> Program {
    program
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .declare(DeclUsage::Texcoord, 1, o(2).write(0b0011))
        .declare(DeclUsage::Texcoord, 12, o(2).write(0b1100))
        .declare(DeclUsage::Color, 0, o(3).all())
        .declare(DeclUsage::Color, 1, o(4).all())
        .declare(DeclUsage::Normal, 0, o(5).write(0b0111))
        .declare(DeclUsage::Fog, 0, o(5).write(0b1000))
        .declare(DeclUsage::Tangent, 11, o(6).all())
        .declare(DeclUsage::PSize, 0, o(7).all())
        .declare(DeclUsage::Position, 1, o(8).all())
}

impl Writer<'_> {
    fn outputs_of_model_3(&mut self) {
        self.op(MOV, o(1).all(), &[r(0).read()]);
        for (output, temp) in [(2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (8, 0)] {
            // An output the shader leaves out keeps its first value.
            if !self.one_in(6) {
                let mask = self.mask();
                let dst = o(output).write(mask);
                let dst = if self.one_in(4) { dst.saturate() } else { dst };
                self.maybe_predicated(MOV, dst, &[r(temp).read()]);
            }
        }
        if self.one_in(2) {
            self.op(MOV, o(7).all(), &[r(1).lane(2)]);
        }
    }

    fn outputs_of_model_2(&mut self) {
        self.op(MOV, ot(0).all(), &[r(0).read()]);
        let outputs = [ot(3), ot(7), od(0), od(1), ot(1), ot(2)];
        for (index, output) in (1..).zip(outputs) {
            if !self.one_in(6) {
                // vs_1_1 leaves no gap in a texture coordinate.
                let mask = if self.profile == Profile::Vs1 && index != 3 && index != 4 {
                    self.pick(&[0b0001, 0b0011, 0b0111, 0b1111])
                } else {
                    self.mask()
                };
                self.op(MOV, output.write(mask), &[r(index).read()]);
            }
        }
        // The fog factor and the size of a point have one lane, named by a full mask.
        for output in [1, 2] {
            if self.one_in(2) {
                let lane = self.index(4);
                self.op(MOV, raster(output).all(), &[r(output).lane(lane)]);
            }
        }
    }
}
