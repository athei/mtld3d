use std::collections::BTreeSet;

use super::{
    super::{
        super::program::{
            BEM, BREAK, CALL, CALLNZ, DST, DSX, Dst, ENDREP, GREATER, LABEL, LIT, MOV, P0, Program,
            REP, RET, Reg, SETP, Src, TEXBEM, TEXBEML, TEXLD, TEXLDL, a, boolean, c, int, label, o,
            oc, r, s, v,
        },
        Options,
        arithmetic::{Rules, compute},
    },
    *,
};
use crate::dxso::DeclUsage;

const RULES: Rules = Rules {
    major: 3,
    minor: 0,
    options: Options::EXCEPTIONS,
};

/// The exceptions about an instruction of a program.
fn about(program: &Program) -> Vec<&'static str> {
    let program = program.parse();
    let holds = |exception: &&Exception| match exception.reach {
        Reach::Instruction(holds) => instructions(&program).any(holds),
        Reach::Habit(holds) => instructions(&program).any(holds),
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
    let bumped =
        |to: Reg, first: Src| Program::pixel_1(4).op(BEM, to.write(3), &[first, r(1).read()]);
    let of_model_1 = Program::pixel_1(4).op(
        TEXLD,
        r(0).all(),
        &[a(0).swizzle([0, 1, 3, 3]).modifier(10)],
    );
    let cases = [
        (one(LIT, &[c(0).read()]), Some("swizzle-of-lit-and-dst")),
        (one(DST, &[c(0).read(), c(0).read()]), None),
        (
            one(DST, &[c(0).read(), c(0).swizzle(lanes)]),
            Some("swizzle-of-lit-and-dst"),
        ),
        (one(TEXLDL, &[c(0).swizzle(lanes), s(0).read()]), None),
        (
            one(TEXLDL, &[c(0).swizzle(turned), s(0).read()]),
            Some("last-lane-of-a-coordinate"),
        ),
        (one(TEXLDL, &[c(0).read(), s(0).swizzle(lanes)]), None),
        (
            one(TEXLDL, &[c(0).swizzle(turned), s(0).swizzle(lanes)]),
            Some("swizzle-of-a-vertex-sampler"),
        ),
        (coordinate(lanes), None),
        (coordinate(turned), Some("last-lane-of-a-coordinate")),
        (of_model_1, None),
        (texture(TEXBEM), Some("matrix-of-texbem")),
        (bumped(r(1), r(1).swizzle(lanes)), Some("operands-of-bem")),
        (bumped(r(1), r(1).read()), None),
        (bumped(r(3), r(1).swizzle(lanes)), None),
        (texture(TEXBEML), Some("luminance-in-model-1")),
    ];
    for (number, (program, expected)) in cases.iter().enumerate() {
        let expected: Vec<_> = expected.iter().copied().collect();
        assert_eq!(about(program), expected, "case {number}");
        let of_both = [
            "luminance-in-model-1",
            "operands-of-bem",
            "swizzle-of-a-vertex-sampler",
        ];
        let is_of_warp = expected.iter().any(|name| !of_both.contains(name));
        assert_eq!(misleads_warp(&program.parse()), is_of_warp, "case {number}");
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
    // 1e18 is a number like any other, and so is a power of or to something else than zero.
    let of = |opcode, operands: [[f64; 4]; 2]| {
        let rows = operands.map(|row| row.map(Number::exact));
        let result = compute(opcode, &rows, RULES).expect("a computation");
        result.map(Number::is_known)
    };
    let large = [[1e9; 4], [1e9; 4]];
    assert_eq!(of(Opcode::Mul, large), [true; 4]);
    for [base, exponent] in [[2.0, 3.0], [0.0, 2.0], [2.0, 0.0]] {
        assert_eq!(of(Opcode::Pow, [[base; 4], [exponent; 4]]), [true; 4]);
        let light = [1.0, base, 0.0, exponent];
        assert_eq!(of(Opcode::Lit, [light; 2]), [true; 4]);
    }
    let light = [1.0, 0.0, 0.0, 0.0];
    assert_eq!(of(Opcode::Lit, [light; 2]), [true, true, false, true]);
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
    let subroutine = |body: u32, call: u32, operands: &[Src]| {
        Program::pixel(3)
            .declare(DeclUsage::Texcoord, 0, v(0).all())
            .op(SETP | GREATER, P0.all(), &[v(0).read(), c(0).read()])
            .bare(call, operands)
            .op(MOV, oc(0).all(), &[c(0).read()])
            .bare(RET, &[])
            .bare(LABEL, &[label(0).read()])
            .op(body, r(0).all(), &[v(0).read()])
            .bare(RET, &[])
    };
    let slope = Some("slope-in-a-call-by-predicate");
    let by_predicate = [label(0).read(), P0.lane(0)];
    let by_constant = [label(0).read(), boolean(0).read()];
    for (program, expected) in [
        (subroutine(DSX, CALLNZ, &by_predicate), slope),
        (subroutine(MOV, CALLNZ, &by_predicate), None),
        (subroutine(DSX, CALLNZ, &by_constant), None),
        (subroutine(DSX, CALL, &by_predicate[..1]), None),
    ] {
        assert_eq!(not_drawn(&program, &inputs), expected);
    }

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
    assert!(crashes_warp(&relative.parse()));
    let declared = |registers: &[u32]| {
        let registers = registers.iter();
        let start = registers.fold(Program::pixel(3), |program, &at| {
            program.declare(DeclUsage::Texcoord, at, v(at).all())
        });
        start.op(MOV, oc(0).all(), &[v(0).counted()]).parse()
    };
    assert!(!crashes_warp(&declared(&[0, 1])));
    assert!(crashes_warp(&declared(&[0, 2])));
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
