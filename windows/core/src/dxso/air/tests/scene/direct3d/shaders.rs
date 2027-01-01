//! The other stage of a draw on a device, written in the bytecode of D3D9.

use std::collections::BTreeMap;

use mtld3d_types::{D3DDECL_END, D3DDECLMETHOD_DEFAULT, D3DDECLTYPE_FLOAT4, D3DVERTEXELEMENT9};

use super::{
    super::{
        super::{
            image::{attribute_floats, number},
            program::{
                ADD, CMP, Dst, MAD, MOV, Program, Reg, VFACE, a, c, o, oc, od, ot, r, raster, v,
            },
        },
        APART, COLORS, Inputs, PIXEL_SIZE, Varyings, cover, varying_name,
    },
    Targets,
    device::instructions,
};
use crate::dxso::{DeclUsage, Declaration, DxsoProgram, RegKind, TextureType, link::Semantic};

/// Floats of a vertex of the scenes.
pub const VERTEX_FLOATS: usize = 64;
/// Rows of a vertex that feed varyings, after the position.
const ROWS: usize = 15;
/// The constant of a stage here that holds zero, one and minus one.
const NUMBERS: u32 = 20;
/// The constants that make the coordinate of a sprite of a position: a factor and a summand.
const SPRITE: [u32; 2] = [21, 22];

/// A vertex stage with the vertices it reads.
pub struct Placed {
    pub shader: Vec<u32>,
    pub elements: Vec<D3DVERTEXELEMENT9>,
    pub vertices: Vec<f32>,
}

/// A pixel stage that shows a varying per target.
pub struct Stage {
    pub shader: Vec<u32>,
    /// Per target the name and the lanes that say something.
    shown: Vec<(String, u8)>,
}

/// A stage that measures what the rasterizer gives.
pub struct Measured {
    pub stage: Stage,
    pub program: DxsoProgram,
}

impl Stage {
    /// Add what the targets hold to a table by the names of the varyings.
    pub fn name(&self, targets: Targets, table: &mut BTreeMap<String, Vec<[f32; 4]>>) {
        for ((name, lanes), pixels) in self.shown.iter().zip(targets) {
            let rows = table
                .entry(name.clone())
                .or_insert_with(|| vec![[APART; 4]; pixels.len()]);
            for (row, pixel) in rows.iter_mut().zip(pixels) {
                for lane in (0..4).filter(|lane| lanes & (1 << lane) != 0) {
                    row[lane] = pixel[lane];
                }
            }
        }
    }
}

/// An element of a `float4` that starts at a float of the vertex.
fn element(float: usize, usage: DeclUsage, index: u8) -> D3DVERTEXELEMENT9 {
    D3DVERTEXELEMENT9 {
        stream: 0,
        offset: u16::try_from(float * 4).expect("a small vertex"),
        type_: D3DDECLTYPE_FLOAT4,
        method: D3DDECLMETHOD_DEFAULT,
        usage: usage as u8,
        usage_index: index,
    }
}

/// The vertex stage of a pixel shader, with the numbers the Metal scene has.
///
/// An input the varyings do not carry is zero, as the project has it. The
/// outputs of model 3 lie in registers as the inputs do, since the reference
/// rasterizer loses its device over other layouts.
///
/// A point sprite is two triangles whose vertices are the one of the point. Its
/// texture coordinates go from zero to one over the target.
pub fn feeding(
    program: &DxsoProgram,
    varyings: &Varyings,
    inputs: &Inputs,
    is_sprite: bool,
) -> Placed {
    let place = |name: &str| varyings.0.iter().position(|(member, _)| member == name);
    let source = |name: &str| {
        let Some(number) = place(name) else {
            return [c(NUMBERS).read(), c(NUMBERS).read()];
        };
        let row = u32::try_from(1 + number % ROWS).expect("a register");
        let offset = u32::try_from(number / ROWS).expect("a register");
        [v(row).read(), c(offset).read()]
    };
    let major = if program.major < 3 { 2 } else { 3 };
    let mut shader = Program::vertex(major).declare(DeclUsage::Position, 0, v(0).all());
    for row in 1..=u32::try_from(ROWS).expect("a register") {
        shader = shader.declare(DeclUsage::Texcoord, row - 1, v(row).all());
    }
    for (index, offset) in (0..4).zip([0.25, 1.25, 2.25, 3.25]) {
        shader = shader.define(index, [offset; 4]);
    }
    shader = shader.define(NUMBERS, [0.0; 4]);
    // D3D9 has the centre of a pixel at its first corner, so the vertices are off by it.
    let half = 1.0 / number(PIXEL_SIZE);
    if is_sprite {
        let middle = half.mul_add(0.5, 0.5);
        shader = shader
            .define(SPRITE[0], [0.5, -0.5, 0.0, 0.0])
            .define(SPRITE[1], [middle, middle, 0.0, 0.0])
            .op(MOV, r(0).all(), &[c(SPRITE[0]).read()]);
    }
    let sprite = [v(0).read(), r(0).read(), c(SPRITE[1]).read()];
    // The place within the point replaces the eight coordinates of the fixed-function pipeline.
    let is_replaced = |name: &str| {
        let index = name.strip_prefix("texcoord").map(str::parse::<u32>);
        is_sprite && index.is_some_and(|index| index.is_ok_and(|index| index < 8))
    };
    let fed = |shader: Program, name: &str, to: Dst| {
        if is_replaced(name) {
            shader.op(MAD, to, &sprite)
        } else {
            shader.op(ADD, to, &source(name))
        }
    };
    if major == 3 {
        shader = shader.declare(DeclUsage::Position, 0, o(0).all());
        // Several inputs can have one semantic, which one output has to feed.
        let mut outputs: Vec<(Semantic, u16, u8)> = Vec::new();
        for (semantic, register, lanes) in semantics(program, RegKind::Input) {
            match outputs.iter_mut().find(|output| output.0 == semantic) {
                Some((.., all)) => *all |= lanes,
                None => outputs.push((semantic, register, lanes)),
            }
        }
        for &(semantic, register, lanes) in &outputs {
            let to = o(u32::from(register) + 1).write(lanes.into());
            shader = shader.declare(semantic.usage(), semantic.index().into(), to);
        }
        shader = shader.op(MOV, o(0).all(), &[v(0).read()]);
        for (semantic, register, lanes) in outputs {
            let to = o(u32::from(register) + 1).write(lanes.into());
            shader = fed(shader, &varying_name(semantic), to);
        }
    } else {
        shader = shader.op(MOV, raster(0).all(), &[v(0).read()]);
        for index in 0..8 {
            shader = fed(shader, &format!("texcoord{index}"), ot(index).all());
        }
        for index in 0..2 {
            shader = fed(shader, &format!("color{index}"), od(index).all());
        }
    }
    let mut elements = vec![element(0, DeclUsage::Position, 0)];
    elements.extend((1..=ROWS).map(|row| {
        let index = u8::try_from(row - 1).expect("an index");
        element(row * 4, DeclUsage::Texcoord, index)
    }));
    elements.push(D3DDECL_END);
    let mut vertices = cover(inputs, false);
    if is_sprite {
        let point = cover(inputs, true);
        for vertex in vertices.chunks_mut(VERTEX_FLOATS) {
            let place = [vertex[0] / vertex[3], vertex[1] / vertex[3]];
            vertex.copy_from_slice(&point);
            vertex[..2].copy_from_slice(&place);
        }
    }
    for vertex in vertices.chunks_mut(VERTEX_FLOATS) {
        let w = vertex[3];
        vertex[0] = half.mul_add(-w, vertex[0]);
        vertex[1] = half.mul_add(w, vertex[1]);
    }
    Placed {
        shader: shader.tokens(),
        elements,
        vertices,
    }
}

/// The declared semantics of the registers of a kind, with the register and the lanes.
fn semantics(program: &DxsoProgram, kind: RegKind) -> impl Iterator<Item = (Semantic, u16, u8)> {
    program
        .declarations
        .iter()
        .filter_map(move |declaration| match declaration {
            Declaration::Semantic {
                usage,
                usage_index,
                reg,
                mask,
                ..
            } if reg.kind == kind => {
                let lanes = (0..4).filter(|&lane| mask.covers(lane));
                let lanes = lanes.fold(0, |all, lane| all | 1 << lane);
                Some((Semantic::new(*usage, *usage_index), reg.index, lanes))
            }
            _ => None,
        })
}

/// The pixel stages that show the varyings a shader of a major version can read.
///
/// The last one shows the face, which takes model 3.
pub fn measuring(major: u8, varyings: &Varyings) -> Vec<Measured> {
    let model = if major < 3 { 2 } else { 3 };
    let names = varyings.shown().filter(|name| {
        if model == 3 {
            !["position", "fog_z"].contains(name)
        } else {
            let mut named = (0..8).map(|index| format!("texcoord{index}"));
            named.any(|other| other == *name) || ["color0", "color1"].contains(name)
        }
    });
    let names: Vec<_> = names.map(|name| (name.to_owned(), 0xF)).collect();
    let stages = names.chunks(COLORS).map(|names| {
        let mut program = Program::pixel(model);
        let mut registers = Vec::new();
        for (register, (name, _)) in (0..).zip(names) {
            let (usage, index) = split(name);
            let register = register_of(model, usage, index, register);
            program = declared(program, model, (usage, index), register, 0xF);
            registers.push((register, 0xF));
        }
        (show(program, &registers), names.to_vec())
    });
    let numbers = [1, 2].map(|lane| c(NUMBERS).lane(lane));
    let face = Program::pixel(3)
        .declare_raster(VFACE)
        .define(NUMBERS, [0.0, 1.0, -1.0, 0.0])
        .op(CMP, oc(0).all(), &[VFACE.read(), numbers[0], numbers[1]]);
    let face = (1..4).fold(face, |face, target| {
        face.op(MOV, oc(target).all(), &[numbers[0]])
    });
    stages
        .chain([(face, vec![("face".to_owned(), 0xF)])])
        .map(|(program, shown)| Measured {
            stage: Stage {
                shader: program.tokens(),
                shown,
            },
            program: program.parse(),
        })
        .collect()
}

/// The register a varying has in a pixel stage, `next` for model 3.
const fn register_of(model: u32, usage: DeclUsage, index: u32, next: u32) -> Reg {
    match usage {
        _ if model == 3 => v(next),
        DeclUsage::Color => v(index),
        _ => a(index),
    }
}

/// Declare an input of a pixel stage, which has a semantic from model 3 on.
fn declared(
    program: Program,
    model: u32,
    (usage, index): (DeclUsage, u32),
    register: Reg,
    lanes: u8,
) -> Program {
    if model == 3 {
        program.declare(usage, index, register.write(lanes.into()))
    } else {
        program.declare(DeclUsage::Position, 0, register.all())
    }
}

/// Write registers to the targets, zero in the lanes they have not.
fn show(program: Program, registers: &[(Reg, u8)]) -> Program {
    let zero = c(NUMBERS).read();
    let program = program.define(NUMBERS, [0.0; 4]);
    (0..4).fold(program, |program, target| {
        let to = |lanes: u8| oc(target).write(lanes.into());
        let shown = registers.get(usize::try_from(target).expect("a target"));
        match shown {
            Some(&(register, 0xF)) => program.op(MOV, to(0xF), &[register.read()]),
            Some(&(register, lanes)) => {
                program
                    .op(MOV, to(0xF & !lanes), &[zero])
                    .op(MOV, to(lanes), &[register.read()])
            }
            None => program.op(MOV, to(0xF), &[zero]),
        }
    })
}

/// The usage and the index of a varying by its name.
fn split(name: &str) -> (DeclUsage, u32) {
    let digits = name.trim_start_matches(char::is_alphabetic);
    let usage = super::reference::usage(name.trim_end_matches(char::is_numeric));
    (usage, digits.parse().unwrap_or(0))
}

/// The pixel stages that show the outputs of a vertex shader.
///
/// A lane no instruction writes is undefined, so the stages leave it out.
pub fn showing(program: &DxsoProgram) -> Vec<Stage> {
    let model = if program.major < 3 { 2 } else { 3 };
    let written = |kind: RegKind, index: u16| {
        let bodies = std::iter::once(&program.instructions).chain(program.subroutines.values());
        bodies
            .flatten()
            .filter_map(|instruction| instruction.dst)
            .filter(|dst| {
                // A relative index may name any output.
                dst.reg.kind == kind && (dst.reg.index == index || dst.rel_addr.is_some())
            })
            .flat_map(|dst| (0..4).filter(move |&lane| dst.write_mask.covers(lane)))
            .fold(0_u8, |all, lane| all | 1 << lane)
    };
    let outputs: Vec<(String, u16, u8, u8)> = if model == 3 {
        semantics(program, RegKind::TexcoordOut)
            .filter(|(semantic, ..)| {
                let semantic = (semantic.usage(), semantic.index());
                semantic != (DeclUsage::Position, 0) && semantic.0 != DeclUsage::PSize
            })
            .map(|(semantic, register, lanes)| {
                let is_written = written(RegKind::TexcoordOut, register) & lanes;
                (varying_name(semantic), register, lanes, is_written)
            })
            .collect()
    } else {
        let coordinates = (0..8).map(|index| ("texcoord", RegKind::TexcoordOut, index));
        let colors = (0..2).map(|index| ("color", RegKind::AttrOut, index));
        coordinates
            .chain(colors)
            .map(|(name, kind, index)| {
                let lanes = written(kind, index);
                (format!("{name}{index}"), index, 0xF, lanes)
            })
            .filter(|(.., lanes)| *lanes != 0)
            .collect()
    };
    outputs
        .chunks(COLORS)
        .map(|outputs| {
            let mut program = Program::pixel(model);
            let mut registers = Vec::new();
            for (name, output, lanes, _) in outputs {
                let (usage, index) = split(name);
                // Semantics that share an output share the input.
                let first = outputs.iter().position(|(_, other, ..)| other == output);
                let next = u32::try_from(first.unwrap_or_default()).expect("a register");
                let register = register_of(model, usage, index, next);
                program = declared(program, model, (usage, index), register, *lanes);
                registers.push((register, *lanes));
            }
            Stage {
                shader: show(program, &registers).tokens(),
                shown: outputs
                    .iter()
                    .map(|(name, .., lanes)| (name.clone(), *lanes))
                    .collect(),
            }
        })
        .collect()
}

/// A vertex shader that puts vertex `n` onto pixel `n`, whatever its position is.
///
/// A last `mov` writes the position from an input the shader does not have.
/// `None` where there is none, or no whole position.
pub fn placed(program: &DxsoProgram, inputs: &Inputs) -> Option<Placed> {
    let declared: Vec<_> = semantics(program, RegKind::Input).collect();
    let is_read = |register: u16| {
        let bodies = std::iter::once(&program.instructions).chain(program.subroutines.values());
        let mut operands = bodies.flatten().flat_map(|instruction| &instruction.srcs);
        operands.any(|operand| (operand.reg.kind, operand.reg.index) == (RegKind::Input, register))
    };
    let register = (0..16)
        .filter(|&register| !is_read(register))
        .find(|register| declared.iter().all(|(_, index, _)| index != register))?;
    let has = |semantic: Semantic| declared.iter().any(|(other, ..)| *other == semantic);
    let usage = DeclUsage::Texcoord;
    let index = (0..16_u8)
        .rev()
        .find(|&index| !has(Semantic::new(usage, index.into())))?;
    let position = if program.major < 3 {
        raster(0)
    } else {
        let mut outputs = semantics(program, RegKind::TexcoordOut);
        let is_position = |semantic: Semantic| semantic == Semantic::new(DeclUsage::Position, 0);
        let (_, output, lanes) = outputs.find(|(semantic, ..)| is_position(*semantic))?;
        if lanes != 0xF {
            return None;
        }
        o(output.into())
    };
    let input = v(register.into());
    let of_model = || Program::vertex(program.major.into());
    let declaration = of_model()
        .declare(usage, index.into(), input.all())
        .tokens();
    let place = of_model().op(MOV, position.all(), &[input.read()]).tokens();
    let inner = |tokens: &[u32]| tokens[1..tokens.len() - 1].to_vec();
    let tokens: &[u32] = program.bytecode();
    let end = end_of_main(tokens, program.major);
    let shader = [
        tokens[..1].to_vec(),
        inner(&declaration),
        tokens[1..end].to_vec(),
        inner(&place),
        tokens[end..].to_vec(),
    ];

    let mut elements: Vec<_> = declared
        .iter()
        .map(|(semantic, register, _)| {
            let float = attribute_floats((*register).into());
            element(float, semantic.usage(), semantic.index())
        })
        .collect();
    elements.push(element(VERTEX_FLOATS, usage, index));
    elements.push(D3DDECL_END);
    let side = number(PIXEL_SIZE);
    let vertices = inputs.attributes.chunks(VERTEX_FLOATS).enumerate();
    let vertices = vertices.flat_map(|(at, vertex)| {
        let cell = [at % PIXEL_SIZE, at / PIXEL_SIZE];
        let [x, y] = cell.map(|cell| (number(cell) + 0.25) * 2.0 / side - 1.0);
        vertex.iter().copied().chain([x, -y, 0.5, 1.0])
    });
    Some(Placed {
        shader: shader.concat(),
        elements,
        vertices: vertices.collect(),
    })
}

/// The bytecode with its samplers declared as the kinds of the bound textures.
///
/// D3D9 asks for a texture of the declared kind and leaves another one open.
/// The project follows the bound one, so this is the shader it means.
pub fn declared_as_bound(tokens: &[u32], bound: &dyn Fn(u16) -> TextureType) -> Vec<u32> {
    const DCL: u32 = 31;
    const KIND: u32 = 0xF << 27;
    /// The number of a register, and the bits that make it a sampler.
    const REGISTER: u32 = 0x7FF;
    const FILE: u32 = 0x7000_1800;
    const SAMPLER: u32 = 0x2000_0800;
    let mut result = tokens.to_vec();
    let is_model_1 = (tokens[0] >> 8) & 0xFF == 1;
    let ranges = if is_model_1 {
        Vec::new()
    } else {
        instructions(tokens)
    };
    for range in ranges
        .iter()
        .filter(|range| tokens[range.start] & 0xFFFF == DCL)
    {
        let register = tokens[range.start + 2];
        if register & FILE != SAMPLER {
            continue;
        }
        let kind = match bound(u16::try_from(register & REGISTER).expect("a slot")) {
            TextureType::TextureCube => 3,
            TextureType::Texture3D => 4,
            TextureType::Texture2D | TextureType::Unknown => 2,
        };
        let token = &mut result[range.start + 1];
        *token = *token & !KIND | kind << 27;
    }
    result
}

/// Where the main code ends: at the first `ret` or at the end token.
fn end_of_main(tokens: &[u32], major: u8) -> usize {
    const RET: u32 = 28;
    const END: u32 = 0xFFFF;
    let last = tokens.iter().rposition(|&token| token == END);
    let last = last.expect("the end of the shader");
    if major < 2 {
        return last;
    }
    let mut at = 1;
    while at < last && tokens[at] & 0xFFFF != RET {
        at += 1 + usize::try_from((tokens[at] >> 24) & 0xF).expect("a length");
    }
    at.min(last)
}
