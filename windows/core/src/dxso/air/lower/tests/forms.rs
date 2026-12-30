//! Comparisons of an attribute with its negative and its absolute value.
//!
//! Metal compiles many of them wrong, those of the MSL twins too. So the
//! tests compute what D3D9 gives from the attributes of every vertex.

use super::{
    program::{
        EQUAL, GREATER, GREATER_EQUAL, LESS, LESS_EQUAL, MAX, MIN, MOV, NOT_EQUAL, P0, SETP, ot, r,
        raster,
    },
    *,
};
use crate::dxso::{air::tests::metal::Source, emit_vs_programmable_with};

/// Points along each side of the target, one per vertex.
const SIDE: usize = 16;
/// Pixels along each side of a point.
const SIZE: usize = scene::POINT_FIELD / SIDE;
/// Floats of a vertex.
const STRIDE: usize = 64;

/// Four lanes of a register.
type Row = [f32; 4];
/// A source modifier and what it makes of a number.
type Form = (u32, fn(f32) -> f32);
/// The bits of a comparison and whether it holds.
type Comparison = (u32, fn(&f32, &f32) -> bool);

/// Attributes that give every vertex a point of its own.
fn points() -> Inputs {
    let mut inputs = Inputs::new(1);
    inputs.point = [8.0, 8.0, 8.0, 0.0];
    let vertices = inputs.attributes.chunks_mut(STRIDE);
    for (number, vertex) in (0..256_u16).zip(vertices) {
        let [x, y] = [number % 16, number / 16].map(|at| (f32::from(at) + 0.5) / 8.0 - 1.0);
        vertex[..4].copy_from_slice(&[x, y, 0.5, 1.0]);
    }
    inputs
}

/// Draw `program` and check the first texture coordinates of every vertex.
///
/// `expected` computes them from the attributes. False without a Metal device.
fn check<const COUNT: usize>(
    name: &str,
    program: &DxsoProgram,
    inputs: &Inputs,
    expected: impl Fn(&[Row]) -> [Row; COUNT],
) -> bool {
    let (mask, planes, kinds) = PLAIN;
    let mut emitter = Emitter::new();
    let module = emitter.vertex(program, mask, planes, kinds).expect("AIR");
    let twin = emit_vs_programmable_with(program, mask, planes, kinds).expect("MSL");
    let source = Source::Air(module.bytes());
    let Some(pixels) = scene::draw_vertex(&source, &twin, kinds, inputs) else {
        return false;
    };
    let members = scene::varyings(&twin);
    let shown = members.iter().filter(|(member, _)| *member != "point_size");
    let shown: Vec<_> = shown.map(|(member, _)| *member).collect();
    let positions: [usize; COUNT] = std::array::from_fn(|index| {
        let coordinate = format!("texcoord{index}");
        let at = shown.iter().position(|member| *member == coordinate);
        at.expect("the twin returns the coordinate")
    });
    let vertices = inputs.attributes.chunks(STRIDE).enumerate();
    for (number, vertex) in vertices.take(SIDE * SIDE) {
        // The first vertex is at the bottom left.
        let line = (SIDE - 1 - number / SIDE) * SIZE + SIZE / 2;
        let start = line * scene::POINT_FIELD + number % SIDE * SIZE;
        let results = positions.map(|at| pixels[at % 4][start + at / 4]);
        let expected = expected(vertex.as_chunks().0);
        assert_eq!(results, expected, "{name}, vertex {number}");
    }
    true
}

/// `max` and `min` of an attribute and its negative, a case whose result changed between draws.
#[test]
fn the_size_of_an_attribute_is_the_same_in_every_draw() {
    const DRAWS: usize = 8;
    let inputs = points();
    let negative = r(0).swizzle([1, 1, 2, 3]).negated();
    for (opcode, choose) in [(MAX, f32::max as fn(f32, f32) -> f32), (MIN, f32::min)] {
        let start = Program::vertex(1).declare(DeclUsage::Position, 0, v(0).all());
        let program = (1..6)
            .fold(start, |program, index| {
                program.declare(DeclUsage::Texcoord, index, v(index).all())
            })
            .op(MOV, r(0).all(), &[v(1).read()])
            .op(MOV, r(3).all(), &[v(4).swizzle([3, 0, 2, 3])])
            .op(opcode, r(2).all(), &[r(0).read(), negative])
            .op(MOV, raster(0).all(), &[v(0).read()])
            .op(MOV, ot(0).all(), &[r(2).read()])
            .op(MOV, ot(1).all(), &[r(3).read()])
            .op(MOV, ot(2).all(), &[v(5).read()])
            .parse();
        let expected = |vertex: &[Row]| {
            let [x, y, z, w] = vertex[1];
            let other = vertex[4];
            let sizes = [choose(x, -y), choose(y, -y), choose(z, -z), choose(w, -w)];
            [sizes, [3, 0, 2, 3].map(|lane| other[lane]), vertex[5]]
        };
        for draw in 0..DRAWS {
            if !check(
                &format!("opcode {opcode}, draw {draw}"),
                &program,
                &inputs,
                expected,
            ) {
                return;
            }
        }
    }
}

/// Every comparison of every two forms chooses between other attributes, or the value itself.
#[test]
fn forms_of_an_attribute_compare_as_their_values() {
    const FORMS: [Form; 4] = [(0, |x| x), (1, |x| -x), (11, f32::abs), (12, |x| -x.abs())];
    const COMPARISONS: [Comparison; 6] = [
        (GREATER, f32::gt),
        (EQUAL, f32::eq),
        (GREATER_EQUAL, f32::ge),
        (LESS, f32::lt),
        (NOT_EQUAL, f32::ne),
        (LESS_EQUAL, f32::le),
    ];
    /// Per result, the register and the first lane of what is compared, and of both choices.
    const RESULTS: [[(u32, u32); 3]; 4] = [
        [(1, 0), (2, 3), (3, 1)],
        [(2, 1), (4, 0), (2, 1)],
        [(3, 2), (1, 2), (4, 3)],
        [(2, 3), (3, 0), (2, 3)],
    ];
    let lanes = |first: u32| [0, 1, 2, 3].map(|lane| (lane * 3 + first) % 4);
    let inputs = points();
    let pairs = (0..16).map(|at| [at / 4, at % 4]).filter(|[a, b]| a != b);
    let pairs = pairs.map(|pair| pair.map(|at| FORMS[at]));
    let cases = pairs.flat_map(|pair| COMPARISONS.map(|comparison| (pair, comparison)));
    for ([(first, form), (second, other)], (compare, holds)) in cases {
        let start = Program::vertex(2).declare(DeclUsage::Position, 0, v(0).all());
        let start = (1..5).fold(start, |program, index| {
            program.declare(DeclUsage::Texcoord, index, v(index).all())
        });
        let start = start.op(MOV, raster(0).all(), &[v(0).read()]);
        let program = (0..).zip(RESULTS).fold(start, |program, (at, operands)| {
            let [x, no, yes] = operands.map(|(index, first)| v(index).swizzle(lanes(first)));
            let operands = [first, second].map(|modifier| x.modifier(modifier));
            program
                .op(MOV, r(at).all(), &[no])
                .op(SETP | compare, P0.all(), &operands)
                .op_if(P0.read(), MOV, r(at).all(), &[yes])
                .op(MOV, ot(at).all(), &[r(at).read()])
        });
        let expected = |vertex: &[Row]| {
            RESULTS.map(|operands| {
                let [x, no, yes] = operands.map(|(index, first)| {
                    lanes(first).map(|lane| vertex[index as usize][lane as usize])
                });
                [0, 1, 2, 3].map(|lane| {
                    let is_chosen = holds(&form(x[lane]), &other(x[lane]));
                    if is_chosen { yes[lane] } else { no[lane] }
                })
            })
        };
        let name = format!("comparison {compare:x} of modifiers {first} and {second}");
        if !check(&name, &program.parse(), &inputs, expected) {
            return;
        }
    }
}
