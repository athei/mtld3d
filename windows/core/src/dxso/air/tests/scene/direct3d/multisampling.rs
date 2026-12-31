//! Where a pixel of several samples takes its inputs.
//!
//! The centre of a pixel may lie outside the triangle that covers one of its
//! samples. An input taken there leaves the range of the three vertices.
//! D3D9 takes the colours from `ps_2_0` on and an input with `_centroid` at a
//! covered place instead. It does not say which one, so only the range counts.
//! The stages of the fixed function take their colours at the centre.

use mtld3d_types::{
    D3DDECL_END, D3DDECLMETHOD_DEFAULT, D3DDECLTYPE_FLOAT4, D3DRS_TEXTUREFACTOR, D3DTA_COMPLEMENT,
    D3DTA_CURRENT, D3DTA_DIFFUSE, D3DTA_SPECULAR, D3DTA_TFACTOR, D3DTOP_DISABLE, D3DTOP_MODULATE4X,
    D3DTOP_SUBTRACT, D3DTSS_ALPHAARG1, D3DTSS_ALPHAARG2, D3DTSS_ALPHAOP, D3DTSS_COLORARG1,
    D3DTSS_COLORARG2, D3DTSS_COLOROP, D3DVERTEXELEMENT9,
};

use super::{
    super::{
        super::program::{
            ADD, Dst, MOV, MUL, Program, SUB, Src, a, c, o, oc, od, ot, r, raster, v,
        },
        Inputs, PIXEL_SIZE,
    },
    Call, Devices, Draw, Image, SLOTS, number,
};
use crate::dxso::DeclUsage;

/// Floats of a vertex: its position and its share of the three vertices.
const FLOATS: usize = 8;
/// Pixels of a side of the square around a triangle.
const CELL: usize = 4;

/// Sixteen triangles without an edge along the pixels, with shares between two numbers.
fn triangles([low, high]: [f32; 2]) -> Vec<f32> {
    const CORNERS: [[f32; 2]; 3] = [[0.15, 0.35], [3.6, 1.2], [1.3, 3.75]];
    let cells = PIXEL_SIZE / CELL;
    let mut vertices = Vec::new();
    for cell in 0..cells * cells {
        for (number_of, corner) in CORNERS.iter().enumerate() {
            let turned = [corner[0], corner[1], corner[0]];
            let first = [cell % cells, cell / cells].map(|at| number(at * CELL));
            let shift = number(cell * (number_of + 3) % 7) / 14.0;
            let [x, y] = [0, 1].map(|axis| {
                let place = turned[axis + cell % 2].mul_add(0.85, shift);
                (first[axis] + place) * 2.0 / number(PIXEL_SIZE) - 1.0
            });
            let mut share = [low; 4];
            share[number_of] = high;
            vertices.extend([x, -y, 0.5, 1.0]);
            vertices.extend(share);
        }
    }
    vertices
}

/// A vertex shader that returns the share as every colour and as a coordinate.
fn vertex(major: u32) -> Program {
    let start = Program::vertex(major)
        .declare(DeclUsage::Position, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 0, v(1).all());
    let (start, results) = if major == 3 {
        let start = start
            .declare(DeclUsage::Position, 0, o(0).all())
            .declare(DeclUsage::Color, 0, o(1).all())
            .declare(DeclUsage::Texcoord, 0, o(2).all());
        (start.op(MOV, o(0).all(), &[v(0).read()]), vec![o(1), o(2)])
    } else {
        let start = start.op(MOV, raster(0).all(), &[v(0).read()]);
        (start, vec![od(0), od(1), ot(0)])
    };
    results.into_iter().fold(start, |program, to| {
        program.op(MOV, to.all(), &[v(1).read()])
    })
}

/// Shaders that draw sixteen times what an input is above one and below zero.
fn outside(start: &Program, input: Src) -> [Program; 2] {
    let first: Dst = r(0).all();
    let start = start.clone().define(0, [1.0; 4]).define(1, [16.0; 4]);
    let above = [input, c(0).read().negated()];
    [
        start.clone().op(ADD, first, &above),
        start.op(MOV, first, &[input.negated()]),
    ]
    .map(|program| {
        program
            .op(MUL, first, &[r(0).read(), c(1).read()])
            .op(MOV, oc(0).all(), &[r(0).read()])
    })
}

/// As [`outside`], for a model without so large a constant.
fn outside_in_model_1(minor: u32, input: Src) -> [Program; 2] {
    const TIMES_4: u32 = 2;
    let start = Program::pixel_1(minor)
        .define(0, [1.0; 4])
        .define(1, [0.0; 4]);
    let first: Dst = r(0).all().shift(TIMES_4);
    [[input, c(0).read()], [c(1).read(), input]].map(|operands| {
        let program = start.clone().op(SUB, first, &operands);
        program.op(MOV, first, &[r(0).read()])
    })
}

/// As [`outside`], by the stages of the fixed function, for a factor that is the largest colour.
///
/// The smallest is what the factor leaves of one.
fn outside_in_stages(argument: u32, factor: u8) -> [Vec<Call>; 2] {
    let rest = D3DTA_TFACTOR | D3DTA_COMPLEMENT;
    [[argument, D3DTA_TFACTOR], [rest, argument]].map(|operands| {
        let larger = (D3DTOP_MODULATE4X, [D3DTA_CURRENT, D3DTA_TFACTOR]);
        let last = (D3DTOP_DISABLE, [D3DTA_CURRENT; 2]);
        let stages = [(D3DTOP_SUBTRACT, operands), larger, larger, last];
        let calls = (0..)
            .zip(stages)
            .flat_map(|(stage, (operation, [first, second]))| {
                [
                    (D3DTSS_COLOROP, operation),
                    (D3DTSS_COLORARG1, first),
                    (D3DTSS_COLORARG2, second),
                    (D3DTSS_ALPHAOP, operation),
                    (D3DTSS_ALPHAARG1, first),
                    (D3DTSS_ALPHAARG2, second),
                ]
                .map(|(state, value)| Call::Stage(stage, state, value))
            });
        let factor = u32::from_ne_bytes([factor; 4]);
        std::iter::once(Call::Render(D3DRS_TEXTUREFACTOR, factor))
            .chain(calls)
            .collect()
    })
}

/// The two draws that show what of an input is above and what is below its vertices.
struct Case {
    /// The model of the vertex shader.
    major: u32,
    range: [f32; 2],
    /// The shader of a draw, or none for the fixed function, and its states.
    draws: [(Option<Vec<u32>>, Vec<Call>); 2],
}

impl Case {
    fn of_shaders(major: u32, shaders: &[Program; 2]) -> Self {
        let draws = shaders.each_ref();
        Self {
            major,
            range: [0.0, 1.0],
            draws: draws.map(|shader| (Some(shader.tokens()), Vec::new())),
        }
    }

    fn of_stages(argument: u32, factor: u8) -> Self {
        let high = f32::from(factor) / 255.0;
        Self {
            major: 2,
            range: [1.0 - high, high],
            draws: outside_in_stages(argument, factor).map(|calls| (None, calls)),
        }
    }
}

/// Whether an input leaves the range of its vertices, on WARP and on the reference rasterizer.
fn leaves(devices: &Devices, case: &Case) -> [bool; 2] {
    let element = |offset: u16, usage: DeclUsage| D3DVERTEXELEMENT9 {
        stream: 0,
        offset,
        type_: D3DDECLTYPE_FLOAT4,
        method: D3DDECLMETHOD_DEFAULT,
        usage: usage as u8,
        usage_index: 0,
    };
    let vertex = vertex(case.major).tokens();
    let vertices = triangles(case.range);
    let inputs = Inputs::new(1);
    let warp = devices.warp.as_ref().expect("both devices");
    [warp, &devices.reference].map(|device| {
        case.draws.iter().any(|(shader, calls)| {
            let draw = Draw {
                vertex: Some(&vertex),
                pixel: shader.as_deref(),
                elements: &[
                    element(0, DeclUsage::Position),
                    element(16, DeclUsage::Texcoord),
                    D3DDECL_END,
                ],
                vertices: &vertices,
                stride: FLOATS,
                is_points: false,
                tile: None,
                targets: 1,
                images: [Some(Image::Varied); SLOTS],
                inputs: &inputs,
                calls: &[calls],
                has_depth: false,
            };
            device.accept(&draw).expect("valid shaders");
            let pixels = device.draw_multisampled(&draw).expect("a draw");
            pixels.iter().flatten().any(|&lane| lane > 4)
        })
    })
}

#[test]
fn inputs_come_from_the_centre_or_from_a_covered_place() {
    let devices = Devices::new();
    let old = |to: Dst| Program::pixel(2).declare(DeclUsage::Position, 0, to);
    let new = |usage, to: Dst| Program::pixel(3).declare(usage, 0, to);
    let cases = [
        ("v0 of ps_1_1", 1, outside_in_model_1(1, v(0).read()), true),
        ("v1 of ps_1_4", 1, outside_in_model_1(4, v(1).read()), true),
        (
            "v0 of ps_2_0",
            2,
            outside(&old(v(0).all()), v(0).read()),
            false,
        ),
        (
            "v1 of ps_2_0",
            2,
            outside(&old(v(1).all()), v(1).read()),
            false,
        ),
        (
            "t0 of ps_2_0",
            2,
            outside(&old(a(0).all()), a(0).read()),
            true,
        ),
        (
            "t0 of ps_2_0, centroid",
            2,
            outside(&old(a(0).all().centroid()), a(0).read()),
            false,
        ),
        (
            "color of ps_3_0",
            3,
            outside(&new(DeclUsage::Color, v(1).all()), v(1).read()),
            false,
        ),
        (
            "texcoord of ps_3_0",
            3,
            outside(&new(DeclUsage::Texcoord, v(2).all()), v(2).read()),
            true,
        ),
        (
            "texcoord of ps_3_0, centroid",
            3,
            outside(
                &new(DeclUsage::Texcoord, v(2).all().centroid()),
                v(2).read(),
            ),
            false,
        ),
    ];
    let mut wrong = Vec::new();
    let shaders = cases.map(|(name, model, shaders, expected)| {
        (name, Case::of_shaders(model.max(2), &shaders), expected)
    });
    // The stages read a colour at the centre, limited to what a colour can be.
    let stages = [
        ("diffuse", Case::of_stages(D3DTA_DIFFUSE, 255), false),
        ("specular", Case::of_stages(D3DTA_SPECULAR, 255), false),
        ("diffuse to 3/4", Case::of_stages(D3DTA_DIFFUSE, 191), true),
        (
            "specular to 3/4",
            Case::of_stages(D3DTA_SPECULAR, 191),
            true,
        ),
    ];
    for (name, case, expected) in shaders.into_iter().chain(stages) {
        let [warp, reference] = leaves(&devices, &case);
        println!("{name}: outside on WARP {warp}, on REF {reference}, by the text {expected}");
        if warp == reference && warp != expected {
            wrong.push(name);
        }
    }
    assert!(
        wrong.is_empty(),
        "both devices differ from the text: {wrong:?}"
    );
}
