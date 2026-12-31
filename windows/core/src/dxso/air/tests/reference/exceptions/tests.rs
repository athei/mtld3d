use std::collections::BTreeSet;

use super::{
    super::{
        super::program::{
            BREAK, CALLNZ, DSX, Dst, ENDREP, GREATER, LABEL, LIT, MOV, P0, Program, REP, RET, SETP,
            Src, TEXBEM, TEXBEML, TEXLD, TEXLDL, TEXM3X3PAD, TEXM3X3SPEC, a, c, int, label, o, oc,
            r, s, v,
        },
        Options,
        arithmetic::compute,
    },
    *,
};
use crate::dxso::DeclUsage;

const RULES: Rules = Rules {
    major: 3,
    minor: 0,
    options: Options::EXCEPTIONS,
};

/// The exceptions that open an instruction of a program.
fn opening(program: &Program) -> Vec<&'static str> {
    let program = program.parse();
    let rules = Rules {
        major: program.major,
        minor: program.minor,
        ..RULES
    };
    let holds = |exception: &&Exception| match exception.reach {
        Reach::Instruction(holds) => instructions(&program).any(|next| holds(next, rules)),
        _ => false,
    };
    TABLE
        .iter()
        .filter(holds)
        .map(|exception| exception.name)
        .collect()
}

fn not_drawn(program: &Program, inputs: &Inputs) -> Option<&'static str> {
    of_shader(&program.parse(), inputs).map(|exception| exception.name)
}

#[test]
fn every_exception_has_a_name_of_its_own_and_a_reason() {
    let names: BTreeSet<_> = TABLE.iter().map(|exception| exception.name).collect();
    assert_eq!(names.len(), TABLE.len());
    let is_said = |exception: &Exception| exception.why.ends_with('.');
    assert!(TABLE.iter().all(is_said));
}

#[test]
fn an_exception_opens_the_instructions_it_is_about() {
    let one = |opcode: u32, sources: &[Src]| Program::vertex(3).op(opcode, r(0).all(), sources);
    let lanes = [1, 0, 2, 3];
    let turned = [0, 1, 2, 2];
    let coordinate = |swizzle| {
        Program::pixel(3).op(
            TEXLD | 1 << 16,
            r(0).all(),
            &[v(0).swizzle(swizzle), s(0).read()],
        )
    };
    let texture = |opcode: u32| {
        let to: Dst = a(1).all();
        Program::pixel_1(1).op(opcode, to, &[a(0).read()])
    };
    let reflection = Program::pixel_1(1)
        .op(TEXM3X3PAD, a(1).all(), &[a(0).read()])
        .op(TEXM3X3PAD, a(2).all(), &[a(0).read()])
        .op(TEXM3X3SPEC, a(3).all(), &[a(0).read(), c(0).read()]);
    let cases = [
        (one(LIT, &[c(0).read()]), None),
        (
            one(LIT, &[c(0).swizzle(lanes)]),
            Some("swizzle-of-lit-and-dst"),
        ),
        (one(TEXLDL, &[c(0).swizzle(lanes), s(0).read()]), None),
        (
            one(TEXLDL, &[c(0).swizzle(turned), s(0).read()]),
            Some("last-lane-of-a-coordinate"),
        ),
        (
            one(TEXLDL, &[c(0).read(), s(0).swizzle(lanes)]),
            Some("swizzle-of-a-vertex-sampler"),
        ),
        (coordinate(lanes), None),
        (coordinate(turned), Some("last-lane-of-a-coordinate")),
        (texture(TEXBEM), Some("luminance-in-model-1")),
        (texture(TEXBEML), Some("luminance-in-model-1")),
        (reflection, Some("reflection-without-length")),
    ];
    for (number, (program, expected)) in cases.iter().enumerate() {
        let expected: Vec<_> = expected.iter().copied().collect();
        assert_eq!(opening(program), expected, "case {number}");
    }
}

#[test]
fn an_exception_opens_the_largest_numbers_alone() {
    let operand = [0.0, 2.0, 0.0, 0.0].map(Number::exact);
    let rows = [operand; 2];
    let is_open = |opcode| {
        compute(opcode, &rows, RULES)
            .expect("a computation")
            .map(|lane| !lane.is_known())
    };
    assert_eq!(is_open(Opcode::Rcp), [true; 4]);
    assert_eq!(is_open(Opcode::Log), [true; 4]);
    assert_eq!(is_open(Opcode::Pow), [true; 4]);
    assert_eq!(is_open(Opcode::Add), [false; 4]);
    let others = Rules {
        options: Options::empty(),
        ..RULES
    };
    let kept = compute(Opcode::Rcp, &rows, others).expect("a computation");
    assert!(kept.iter().all(|lane| lane.is_known()));
}

#[test]
fn an_exception_leaves_out_the_shaders_it_is_about() {
    let inputs = Inputs::new(1);
    let subroutine = |body: u32| {
        Program::pixel(3)
            .declare(DeclUsage::Texcoord, 0, v(0).all())
            .op(SETP | GREATER, P0.all(), &[v(0).read(), c(0).read()])
            .bare(CALLNZ, &[label(0).read(), P0.lane(0)])
            .op(MOV, oc(0).all(), &[c(0).read()])
            .bare(RET, &[])
            .bare(LABEL, &[label(0).read()])
            .op(body, r(0).all(), &[v(0).read()])
            .bare(RET, &[])
    };
    let slope = Some("slope-in-a-call-by-predicate");
    assert_eq!(not_drawn(&subroutine(DSX), &inputs), slope);
    assert_eq!(not_drawn(&subroutine(MOV), &inputs), None);

    let counted = |count| {
        Program::vertex(3)
            .define_int(0, [count, 0, 0, 0])
            .bare(REP, &[int(0).read()])
            .op(MOV, o(0).all(), &[c(0).read()])
            .bare(ENDREP, &[])
    };
    assert_eq!(not_drawn(&counted(255), &inputs), None);
    assert_eq!(not_drawn(&counted(-1), &inputs), Some("loop-count"));

    let relative = Program::vertex(3).op(MOV, o(0).all(), &[v(0).counted()]);
    assert_eq!(not_drawn(&relative, &inputs), Some("relative-input"));
}

#[test]
fn an_exception_leaves_out_what_the_devices_crash_over() {
    let inputs = Inputs::new(1);
    let left = |behind: Program| {
        let start = Program::pixel(3)
            .bare(REP, &[int(0).read()])
            .bare(BREAK, &[]);
        start.append(&behind).bare(ENDREP, &[])
    };
    let write = |program: Program| program.op(MOV, oc(0).all(), &[c(0).read()]);
    let nothing = left(Program::pixel(3));
    assert_eq!(not_drawn(&nothing, &inputs), None);
    let something = left(write(Program::pixel(3)));
    assert_eq!(not_drawn(&something, &inputs), Some("code-behind-a-break"));

    let choose = |program: Program| program.op_if(P0.read(), MOV, oc(0).all(), &[c(0).read()]);
    let written = Program::pixel(3).op(SETP | GREATER, P0.all(), &[c(0).read(), c(1).read()]);
    assert_eq!(not_drawn(&choose(written), &inputs), None);
    let unwritten = choose(Program::pixel(3));
    assert_eq!(
        not_drawn(&unwritten, &inputs),
        Some("predicate-nothing-writes")
    );
}
