//! Comparisons of an attribute or a texel with its negative and its absolute value.
//!
//! Metal compiles many of them wrong, those of the MSL twins too. So the
//! tests compute what D3D9 gives from the value of every vertex or pixel.

use super::{
    program::{
        ADD, ELSE, ENDIF, EQUAL, GREATER, GREATER_EQUAL, IFC, LESS, LESS_EQUAL, MAX, MIN, MOV,
        NOT_EQUAL, P0, Reg, SETP, TEXLD, ot, r, raster, s,
    },
    *,
};
use crate::dxso::{
    TextureType,
    air::tests::metal::{CLEAR, Source},
    emit_vs_programmable_with,
};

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
/// Code that writes a form of [`VALUE`] to [`MADE`].
type Make = fn(Program) -> Program;

const COMPARISONS: [Comparison; 6] = [
    (GREATER, f32::gt),
    (EQUAL, f32::eq),
    (GREATER_EQUAL, f32::ge),
    (LESS, f32::lt),
    (NOT_EQUAL, f32::ne),
    (LESS_EQUAL, f32::le),
];

/// The modifier of an absolute value.
const ABSOLUTE: u32 = 11;

/// The value whose forms are compared, and what code makes of it.
const VALUE: Reg = r(1);
const MADE: Reg = r(2);
/// What the comparison chooses if it holds and if not, and its result.
const YES: Reg = r(3);
const NO: Reg = r(4);
const RESULT: Reg = r(5);
/// A register for the code under test, and one of zeros.
const DIFFERENCE: Reg = r(6);
const ZERO: Reg = c(9);

/// Ways to make the absolute value of [`VALUE`] by a condition.
const SIZES: [(&str, Make); 7] = [
    ("x < 0 ? -x : x", |p| {
        let p = p.op(MOV, MADE.all(), &[VALUE.read()]);
        p.op(SETP | LESS, P0.all(), &[VALUE.read(), ZERO.read()])
            .op_if(P0.read(), MOV, MADE.all(), &[VALUE.read().negated()])
    }),
    ("x >= 0 ? x : -x", |p| {
        let p = p.op(MOV, MADE.all(), &[VALUE.read().negated()]);
        p.op(SETP | GREATER_EQUAL, P0.all(), &[VALUE.read(), ZERO.read()])
            .op_if(P0.read(), MOV, MADE.all(), &[VALUE.read()])
    }),
    ("0 < -x ? -x : x", |p| {
        let p = p.op(MOV, MADE.all(), &[VALUE.read()]);
        let negative = VALUE.read().negated();
        p.op(SETP | LESS, P0.all(), &[ZERO.read(), negative]).op_if(
            P0.read(),
            MOV,
            MADE.all(),
            &[negative],
        )
    }),
    ("x >= -x ? x : -x", |p| {
        let negative = VALUE.read().negated();
        let p = p.op(MOV, MADE.all(), &[negative]);
        p.op(SETP | GREATER_EQUAL, P0.all(), &[VALUE.read(), negative])
            .op_if(P0.read(), MOV, MADE.all(), &[VALUE.read()])
    }),
    ("an if", |p| {
        let p = p.op(MOV, MADE.all(), &[VALUE.read()]);
        (0..4).fold(p, |p, lane| {
            p.bare(IFC | LESS, &[VALUE.lane(lane), ZERO.lane(0)])
                .op(MOV, MADE.write(1 << lane), &[VALUE.read().negated()])
                .bare(ENDIF, &[])
        })
    }),
    ("an if with an else", |p| {
        (0..4).fold(p, |p, lane| {
            p.bare(IFC | GREATER_EQUAL, &[VALUE.lane(lane), ZERO.lane(0)])
                .op(MOV, MADE.write(1 << lane), &[VALUE.read()])
                .bare(ELSE, &[])
                .op(MOV, MADE.write(1 << lane), &[VALUE.read().negated()])
                .bare(ENDIF, &[])
        })
    }),
    ("both sides of an if", |p| {
        let size = VALUE.read().modifier(ABSOLUTE);
        p.bare(IFC | GREATER, &[YES.lane(0), ZERO.lane(0)])
            .op(MOV, MADE.all(), &[size])
            .bare(ELSE, &[])
            .op(MOV, MADE.all(), &[size])
            .bare(ENDIF, &[])
    }),
];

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

/// Choose [`YES`] or [`NO`] by a comparison of two operands.
fn choose(program: Program, compare: u32, operands: &[Src; 2]) -> Program {
    program
        .op(MOV, RESULT.all(), &[NO.read()])
        .op(SETP | compare, P0.all(), operands)
        .op_if(P0.read(), MOV, RESULT.all(), &[YES.read()])
}

/// Draw `body` over an attribute of a vertex shader and a texel of a pixel shader.
///
/// An attribute has either sign; a texel is positive. `holds` says from the value whether the result is [`YES`]. False without a
/// Metal device.
fn check_value(name: &str, body: impl Fn(Program) -> Program, holds: impl Fn(f32) -> bool) -> bool {
    let pick = |x: Row, yes: Row, no: Row| {
        [0, 1, 2, 3].map(|lane| if holds(x[lane]) { yes[lane] } else { no[lane] })
    };
    let start = Program::vertex(2)
        .define(9, [0.0; 4])
        .declare(DeclUsage::Position, 0, v(0).all());
    let start = (1..4)
        .fold(start, |program, index| {
            program.declare(DeclUsage::Texcoord, index, v(index).all())
        })
        .op(MOV, raster(0).all(), &[v(0).read()])
        .op(MOV, VALUE.all(), &[v(1).read()])
        .op(MOV, YES.all(), &[v(2).read()])
        .op(MOV, NO.all(), &[v(3).read()]);
    let program = body(start).op(MOV, ot(0).all(), &[RESULT.read()]).parse();
    let expected = |vertex: &[Row]| [pick(vertex[1], vertex[2], vertex[3])];
    let of_vertex = format!("{name} of an attribute");
    if !check(&of_vertex, &program, &points(), expected) {
        return false;
    }

    let start = pixel_with_inputs()
        .define(9, [0.0; 4])
        .sampler(0, TextureType::Texture2D)
        .op(TEXLD, VALUE.all(), &[v(1).read(), s(0).read()])
        .op(MOV, YES.all(), &[v(2).read()])
        .op(MOV, NO.all(), &[v(3).read()]);
    let given = [VALUE, YES, NO];
    let given = (0..).zip(given).fold(start.clone(), |program, (at, reg)| {
        program.op(MOV, oc(at).all(), &[reg.read()])
    });
    let program = body(start).op(MOV, oc(0).all(), &[RESULT.read()]);
    let results = [&given, &program].map(|program| {
        let variant = VariantKey {
            color_out_mask: 0b111,
            ..VariantKey::DEFAULT
        };
        let inputs = Inputs::new(3);
        let result = scene::compare_pixel(&mut Emitter::new(), &program.parse(), variant, &inputs);
        result.expect("AIR").map(|comparison| comparison.air)
    });
    let [Some(given), Some(drawn)] = results else {
        return false;
    };
    let mut judged = 0;
    for (at, &x) in given[0].iter().enumerate() {
        if x[0].to_bits() == CLEAR.to_bits() {
            continue;
        }
        judged += 1;
        let expected = pick(x, given[1][at], given[2][at]);
        assert_eq!(drawn[0][at], expected, "{name} of a texel, pixel {at}");
    }
    assert!(judged > 99, "{name}: {judged} pixels");
    true
}

/// An absolute value that a condition chooses compares with the value as one.
#[test]
fn a_chosen_size_compares_with_the_value() {
    let of_size = [(0, 0), (1, 0), (0, 1)];
    for (made, make) in SIZES {
        for (compare, holds) in COMPARISONS {
            for (of_value, of_made) in of_size {
                for is_swapped in [false, true] {
                    let sign = |modifier: u32| if modifier == 0 { 1.0 } else { -1.0 };
                    let body = |program| {
                        let value = VALUE.read().modifier(of_value);
                        let size = MADE.read().modifier(of_made);
                        let [a, b] = [value, size];
                        let operands = if is_swapped { [b, a] } else { [a, b] };
                        choose(make(program), compare, &operands)
                    };
                    let name = format!(
                        "{made}, comparison {compare:x} of {of_value} {of_made} {is_swapped}"
                    );
                    let is_drawn = check_value(&name, body, |x| {
                        let [a, b] = [x * sign(of_value), x.abs() * sign(of_made)];
                        if is_swapped {
                            holds(&b, &a)
                        } else {
                            holds(&a, &b)
                        }
                    });
                    if !is_drawn {
                        return;
                    }
                }
            }
        }
    }
}

/// The sum of two forms, or its negative, compares with zero as a number.
#[test]
fn a_difference_of_forms_compares_with_zero() {
    const FORMS: [Form; 4] = [(0, |x| x), (1, |x| -x), (11, f32::abs), (12, |x| -x.abs())];
    let pairs = [[0, 3], [2, 1], [3, 0], [1, 2], [0, 2], [1, 3]];
    for [(first, form), (second, other)] in pairs.map(|pair| pair.map(|at| FORMS[at])) {
        for (compare, holds) in COMPARISONS {
            for (is_negated, is_swapped) in [(false, false), (false, true), (true, false)] {
                let body = |program: Program| {
                    let operands = [first, second].map(|form| VALUE.read().modifier(form));
                    let program = program.op(ADD, DIFFERENCE.all(), &operands);
                    let difference = DIFFERENCE.read().modifier(is_negated.into());
                    let operands = if is_swapped {
                        [ZERO.read(), difference]
                    } else {
                        [difference, ZERO.read()]
                    };
                    choose(program, compare, &operands)
                };
                let name = format!(
                    "comparison {compare:x} of {first} + {second}, {is_negated} {is_swapped}"
                );
                let is_drawn = check_value(&name, body, |x| {
                    let sum = form(x) + other(x);
                    let sum = if is_negated { -sum } else { sum };
                    if is_swapped {
                        holds(&0.0, &sum)
                    } else {
                        holds(&sum, &0.0)
                    }
                });
                if !is_drawn {
                    return;
                }
            }
        }
    }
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
