//! Shaders without a translation, and bytecode no compiler writes.

use super::{
    program::{
        ADD, AL, BEM, BREAK, BREAKC, BREAKP, CALL, CALLNZ, CMP, CND, DSX, DSY, ELSE, ENDIF,
        ENDLOOP, ENDREP, IF, IFC, LABEL, LESS, LOOP, MAD, MOV, MOVA, MUL, NRM, ODEPTH, P0, PAIRED,
        REP, RET, Reg, SETP, TEXBEM, TEXBEML, TEXCOORD, TEXDEPTH, TEXKILL, TEXLD, TEXLDD, TEXLDL,
        TEXM3X2DEPTH, TEXM3X2PAD, TEXM3X2TEX, TEXM3X3PAD, TEXM3X3SPEC, TEXM3X3TEX, TEXM3X3VSPEC, a,
        boolean, int, label, o, od, r, raster, s,
    },
    scene::Random,
    *,
};
use crate::dxso::{DeclUsage, DxsoError, TextureType, VariantFlags, parse};

fn refusal(program: &Program) -> Option<AirError> {
    let mut emitter = Emitter::new();
    let program = program.parse();
    let (mask, planes, kinds) = PLAIN;
    if program.shader_type == crate::dxso::ShaderType::Vertex {
        emitter.vertex(&program, mask, planes, kinds).err()
    } else {
        emitter.pixel(&program, VariantKey::default()).err()
    }
}

/// A subroutine has a label, whatever register with a number a token names instead.
///
/// The constants past `c2047` have numbers no label has. The parser refuses
/// them, so no emitter looks one up, also not for the writes of a loop.
#[test]
fn a_call_names_a_label() {
    let condition = boolean(0).read();
    let in_a_loop = |opcode: u32, sources: &[Src]| {
        Program::vertex(3)
            .bare(LOOP, &[AL.read(), int(0).read()])
            .bare(opcode, sources)
            .bare(ENDLOOP, &[])
            .bare(RET, &[])
    };
    for name in [label(1), c(1), c(2048), c(4096), c(8191), r(1)] {
        let named = name.read();
        let is_label = named.reads(label(1));
        let expected = (!is_label).then_some(DxsoError::InvalidLabel);
        for program in [
            in_a_loop(CALL, &[named]),
            in_a_loop(CALLNZ, &[named, condition]),
            in_a_loop(CALL, &[label(1).read()]).bare(LABEL, &[named]),
        ] {
            assert_eq!(parse(&program.tokens()).err(), expected);
        }
    }
    let program = in_a_loop(CALL, &[]);
    assert_eq!(
        parse(&program.tokens()).err(),
        Some(DxsoError::InvalidLabel)
    );
}

/// The stage has places for sixteen registers that several semantics share.
#[test]
fn a_seventeenth_shared_output_is_refused() {
    let shared = |program: Program, register: Reg| {
        program
            .declare(DeclUsage::Texcoord, 0, register.write(0b0011))
            .declare(DeclUsage::Texcoord, 1, register.write(0b1100))
    };
    let sixteen = (0..16).map(o).fold(Program::vertex(3), shared);
    assert_eq!(refusal(&sixteen), None);
    let cause = AirError::Unsupported("more than 16 shared output registers");
    assert_eq!(refusal(&shared(sixteen, od(0))), Some(cause));
}

#[test]
fn a_shader_without_a_translation_names_the_cause() {
    let pixel = || Program::pixel(3);
    let vertex = || Program::vertex(3);
    let zero = c(0).read();
    let cases = [
        (
            pixel().op(BEM, r(0).all(), &[zero, zero]),
            "an opcode of another shader model",
        ),
        (
            pixel().op(ADD, r(0).all(), &[zero]),
            "an instruction without an operand",
        ),
        (
            pixel().op(MOV, r(32).all(), &[zero]),
            "a temporary past r31",
        ),
        (
            pixel().op(MOV, r(0).all(), &[r(99).read()]),
            "a temporary past r31",
        ),
        (
            pixel().op(MOV, oc(4).all(), &[zero]),
            "a register a pixel shader cannot write",
        ),
        (
            Program::pixel(2).op(MOV, a(0).all(), &[zero]),
            "a register a pixel shader cannot write",
        ),
        (
            pixel().op(MOV, c(4).all(), &[zero]),
            "a register a pixel shader cannot write",
        ),
        (
            pixel().op(MOV, r(0).all(), &[o(0).read()]),
            "a register a pixel shader cannot read",
        ),
        (
            pixel().op(MOV, r(0).all(), &[v(5).read()]),
            "an input without a declaration",
        ),
        (
            vertex().op(MOV, r(0).all(), &[v(16).read()]),
            "an input without a declaration",
        ),
        (
            pixel().declare(DeclUsage::Texcoord, 0, v(16).all()),
            "an input past v15",
        ),
        (
            vertex().declare(DeclUsage::Texcoord, 0, v(99).all()),
            "an input past v15",
        ),
        (
            vertex().declare(DeclUsage::Texcoord, 0, o(16).all()),
            "an output past register 15",
        ),
        (
            vertex().op(MOV, c(0).all(), &[zero]),
            "a register a vertex shader cannot write",
        ),
        (
            Program::vertex(2).op(MOV, od(2).all(), &[zero]),
            "a register a vertex shader cannot write",
        ),
        (
            vertex().op(MOV, r(0).all(), &[o(0).read()]),
            "a register a vertex shader cannot read",
        ),
        (
            vertex().op(TEXKILL, r(0).all(), &[]),
            "texkill in a vertex shader",
        ),
        (
            vertex().op(DSX, r(0).all(), &[zero]),
            "a derivative in a vertex shader",
        ),
        (
            vertex().op(DSY, r(0).all(), &[zero]),
            "a derivative in a vertex shader",
        ),
        (
            vertex().op(MOVA, r(0).all(), &[zero]),
            "mova to another register than a0",
        ),
        (
            pixel().op(MOV, r(0).all(), &[int(16).read()]),
            "an integer or boolean constant past register 15",
        ),
        (
            pixel().op(MOV, r(0).all(), &[r(0).relative(AL, 0)]),
            "relative addressing outside the constants and the inputs",
        ),
        (
            vertex().op(MOV, r(0).all(), &[c(0).relative(r(0), 0)]),
            "relative addressing by neither a0 nor aL",
        ),
        (
            pixel().op(TEXLD, r(0).all(), &[zero, s(0).read()]),
            "a sampler without a declaration",
        ),
        (
            pixel().sampler(16, TextureType::Texture2D),
            "a sampler past s15",
        ),
        (
            (0..49).fold(vertex(), |program, at| {
                let lane = o(1 + at / 4).write(1 << (at % 4));
                let usages = [
                    DeclUsage::Sample,
                    DeclUsage::Depth,
                    DeclUsage::TessFactor,
                    DeclUsage::Normal,
                ];
                program.declare(usages[at as usize / 16], at % 16, lane)
            }),
            "more than 48 extra output semantics",
        ),
    ];
    for (program, reason) in cases {
        assert_eq!(refusal(&program), Some(AirError::Unsupported(reason)));
    }
}

/// What no `ps_1_x` can say, and rows of a matrix that are not there.
#[test]
fn a_damaged_shader_of_model_1_names_the_cause() {
    const OTHER_MODEL: &str = "an opcode of another shader model";
    const NO_ROWS: &str = "a matrix without its first rows";
    const NO_STAGE: &str = "a bump environment past stage 7";
    const NO_REGISTER: &str = "a texture register past t15";
    const NO_OPERAND: &str = "an instruction without an operand";
    let pixel = || Program::pixel_1(3);
    let (zero, t0) = (c(0).read(), a(0).read());
    let cases = [
        (pixel().op(TEXLDL, r(0).all(), &[zero, zero]), OTHER_MODEL),
        (
            Program::vertex(1).op(TEXBEM, r(0).all(), &[zero]),
            OTHER_MODEL,
        ),
        (
            pixel().bare(IF, &[boolean(0).read()]).bare(ENDIF, &[]),
            "flow control in ps_1_x",
        ),
        (
            pixel().op(MOV, r(0).all(), &[c(0).relative_in_model_1()]),
            "relative addressing outside the constants and the inputs",
        ),
        (pixel().op(MOV, r(0).all(), &[a(16).read()]), NO_REGISTER),
        (pixel().op(TEXKILL, a(16).all(), &[]), NO_REGISTER),
        (pixel().op(TEXCOORD, a(16).all(), &[]), NO_REGISTER),
        (pixel().op(TEXLD, a(16).all(), &[]), "a sampler past s15"),
        (
            pixel().op(MOV, a(16).all(), &[zero]),
            "a register a pixel shader cannot write",
        ),
        (pixel().op(TEXBEM, a(8).all(), &[t0]), NO_STAGE),
        (pixel().op(TEXBEML, a(15).all(), &[t0]), NO_STAGE),
        (
            Program::pixel_1(4).op(BEM, r(9).all(), &[zero, zero]),
            NO_STAGE,
        ),
        (pixel().op(TEXM3X2TEX, a(0).all(), &[t0]), NO_ROWS),
        (pixel().op(TEXM3X2TEX, a(1).all(), &[t0]), NO_ROWS),
        (pixel().op(TEXM3X2DEPTH, a(0).all(), &[t0]), NO_ROWS),
        (
            pixel()
                .op(TEXM3X3PAD, a(1).all(), &[t0])
                .op(TEXM3X3TEX, a(2).all(), &[t0]),
            NO_ROWS,
        ),
        (
            pixel()
                .op(TEXM3X3PAD, a(0).all(), &[t0])
                .op(TEXM3X3VSPEC, a(1).all(), &[t0]),
            NO_ROWS,
        ),
        (
            pixel()
                .op(TEXM3X3PAD, a(1).all(), &[t0])
                .op(TEXM3X3PAD, a(2).all(), &[t0])
                .op(TEXM3X3SPEC, a(3).all(), &[t0]),
            NO_OPERAND,
        ),
        (pixel().op(TEXBEM, a(1).all(), &[]), NO_OPERAND),
        (pixel().bare(TEXDEPTH, &[]), NO_OPERAND),
        (Program::pixel_1(4).op(TEXLD, r(0).all(), &[]), NO_OPERAND),
    ];
    for (at, (program, reason)) in cases.into_iter().enumerate() {
        let result = refusal(&program);
        assert_eq!(result, Some(AirError::Unsupported(reason)), "case {at}");
    }
}

#[test]
fn a_shader_needs_the_stage_it_is_for_and_a_draw_metal_can_do() {
    let mut emitter = Emitter::new();
    let pixel = Program::pixel(3).parse();
    let vertex = Program::vertex(3).parse();
    let kinds = VsSamplerKinds::default();
    let refused = |result: Result<_, AirError>| result.err();
    assert_eq!(
        refused(emitter.vertex(&pixel, 0, 0, kinds).map(drop)),
        Some(AirError::Unsupported("a pixel shader as vertex stage"))
    );
    assert_eq!(
        refused(emitter.pixel(&vertex, VariantKey::default()).map(drop)),
        Some(AirError::Unsupported("a vertex shader as pixel stage"))
    );
    assert_eq!(
        refused(emitter.vertex(&vertex, 0, 7, kinds).map(drop)),
        Some(AirError::Unsupported("more than six clip planes"))
    );
    let program = Program::pixel(3)
        .sampler(0, TextureType::TextureCube)
        .op(TEXLD, r(0).all(), &[c(0).read(), s(0).read()])
        .parse();
    let variant = VariantKey {
        cube_sampler_mask: 1,
        fetch4_mask: 1,
        ..VariantKey::default()
    };
    assert_eq!(
        refused(emitter.pixel(&program, variant).map(drop)),
        Some(AirError::Unsupported("fetch4 on a cube or a volume"))
    );
}

/// Flow instructions that do not match, or that no shader model has, name the cause.
#[test]
fn blocks_that_do_not_match_are_errors() {
    const NO_IF: &str = "an else or endif without an if";
    const NO_LOOP: &str = "the end of a loop without its start";
    const OPEN: &str = "a block without its end";
    const DEEP: &str = "blocks nested deeper than a shader model allows";
    const NOT_RELATIVE: &str = "relative addressing outside the constants and the inputs";
    let shader = || Program::pixel(3).define_bool(1, true);
    let [zero, count] = [c(0).read(), int(0).read()];
    let given = [boolean(0).read()];
    let known = [boolean(1).read()];
    let counter = [AL.read(), count];
    let [first, second] = [label(0), label(1)].map(Reg::read);
    let nested = |opcode, sources: &[Src], depth| {
        (0..depth).fold(shader(), |program, _| program.bare(opcode, sources))
    };
    let calls = (0..5).fold(
        shader().bare(CALL, &[first]).bare(RET, &[]),
        |program, at| {
            program
                .bare(LABEL, &[label(at).read()])
                .bare(CALL, &[label(at + 1).read()])
                .bare(RET, &[])
        },
    );
    let recursion = |start: Program| {
        start
            .bare(RET, &[])
            .bare(LABEL, &[first])
            .bare(CALL, &[second])
            .bare(RET, &[])
            .bare(LABEL, &[second])
            .bare(CALLNZ, &[first, given[0]])
            .bare(RET, &[])
    };
    let cases = [
        (shader().bare(ELSE, &[]), NO_IF),
        (shader().bare(ENDIF, &[]), NO_IF),
        (shader().bare(ENDLOOP, &[]), NO_LOOP),
        (shader().bare(ENDREP, &[]), NO_LOOP),
        (shader().bare(IF, &given), OPEN),
        (shader().bare(IF, &known), OPEN),
        (shader().bare(IF, &given).bare(ELSE, &[]), OPEN),
        (shader().bare(REP, &[count]), OPEN),
        (
            shader().bare(IF, &given).bare(ELSE, &[]).bare(ELSE, &[]),
            NO_IF,
        ),
        (
            shader().bare(IF, &known).bare(ELSE, &[]).bare(ELSE, &[]),
            NO_IF,
        ),
        (shader().bare(IF, &given).bare(ENDLOOP, &[]), NO_LOOP),
        (shader().bare(REP, &[count]).bare(ENDIF, &[]), NO_IF),
        (shader().bare(REP, &[count]).bare(ELSE, &[]), NO_IF),
        (shader().bare(REP, &[count]).bare(ENDLOOP, &[]), NO_LOOP),
        (shader().bare(LOOP, &counter).bare(ENDREP, &[]), NO_LOOP),
        (
            shader()
                .bare(REP, &[count])
                .bare(IF, &given)
                .bare(ENDREP, &[])
                .bare(ENDIF, &[]),
            NO_LOOP,
        ),
        (shader().bare(BREAK, &[]), "a break outside a loop"),
        (
            shader().bare(IF, &given).bare(BREAKC | LESS, &[zero, zero]),
            "a break outside a loop",
        ),
        (
            shader()
                .bare(REP, &[count])
                .bare(ENDREP, &[])
                .bare(BREAKP, &[P0.lane(0)]),
            "a break outside a loop",
        ),
        (
            shader().bare(REP, &[zero]),
            "a loop without an integer constant",
        ),
        (
            shader().bare(LOOP, &[AL.read(), zero]),
            "a loop without an integer constant",
        ),
        (
            shader().bare(REP, &[count.negated()]),
            "a loop without an integer constant",
        ),
        (
            shader().bare(LOOP, &[AL.read(), int(0).relative(AL, 0)]),
            "a loop without an integer constant",
        ),
        (
            shader().bare(REP, &[int(16).read()]),
            "an integer or boolean constant past register 15",
        ),
        (
            shader().bare(IF, &[boolean(16).read()]),
            "an integer or boolean constant past register 15",
        ),
        (
            shader().bare(IF, &[boolean(0).relative(AL, 0)]),
            NOT_RELATIVE,
        ),
        (shader().bare(IF, &[P0.relative(AL, 0)]), NOT_RELATIVE),
        (shader().bare(IF, &[r(0).relative(AL, 0)]), NOT_RELATIVE),
        (
            shader()
                .bare(REP, &[count])
                .bare(BREAKP, &[P0.relative(AL, 0)]),
            NOT_RELATIVE,
        ),
        (
            shader().op_if(P0.relative(AL, 0), MOV, r(0).all(), &[zero]),
            NOT_RELATIVE,
        ),
        (shader().bare(IF, &[]), "an instruction without an operand"),
        (
            shader().bare(CALL, &[first]),
            "a call of a subroutine that is not there",
        ),
        (
            shader()
                .bare(CALL, &[first])
                .bare(RET, &[])
                .bare(LABEL, &[first])
                .bare(IF, &given)
                .bare(RET, &[]),
            OPEN,
        ),
        (
            shader()
                .bare(IF, &given)
                .bare(CALL, &[first])
                .bare(RET, &[])
                .bare(LABEL, &[first])
                .bare(ENDIF, &[])
                .bare(RET, &[]),
            NO_IF,
        ),
        (
            recursion(shader().bare(CALL, &[first])),
            "a subroutine that calls itself",
        ),
        (
            recursion(
                shader()
                    .bare(REP, &[count])
                    .bare(CALL, &[first])
                    .bare(ENDREP, &[]),
            ),
            "a subroutine that calls itself",
        ),
        (calls, DEEP),
        (nested(REP, &[count], 5), DEEP),
        (nested(LOOP, &counter, 5), DEEP),
        (nested(IF, &given, 5000), DEEP),
        (nested(IF, &known, 5000), DEEP),
        (
            shader().op_if(P0.read(), IF, r(0).all(), &given),
            "a predicate on flow control",
        ),
    ];
    for (at, (program, reason)) in cases.into_iter().enumerate() {
        let result = refusal(&program);
        assert_eq!(result, Some(AirError::Unsupported(reason)), "case {at}");
    }
}

/// Calls that expand to far more code than any shader has stop at a limit.
///
/// Four levels of a hundred calls each, with an addition or nothing at the end.
#[test]
fn calls_that_multiply_are_an_error() {
    let calls = |program: Program, to: u32| {
        (0..100).fold(program, |program, _| {
            program.bare(CALL, &[label(to).read()])
        })
    };
    let start = calls(Program::pixel(3), 0).bare(RET, &[]);
    let start = (0..3).fold(start, |program, at| {
        calls(program.bare(LABEL, &[label(at).read()]), at + 1).bare(RET, &[])
    });
    let expanded = |last: fn(Program) -> Program| {
        last(start.clone().bare(LABEL, &[label(3).read()])).bare(RET, &[])
    };
    let add = |program: Program| program.op(ADD, r(0).all(), &[r(0).read(), c(0).read()]);
    assert_eq!(refusal(&expanded(add)), Some(AirError::TooLarge));
    assert_eq!(
        refusal(&expanded(|program| program)),
        Some(AirError::TooLarge)
    );
}

/// A loop looks for its writes in the subroutines before it runs them, and no deeper.
#[test]
fn calls_nested_too_deep_in_a_loop_are_an_error() {
    let start = Program::pixel(3)
        .bare(REP, &[int(0).read()])
        .bare(CALL, &[label(0).read()])
        .bare(ENDREP, &[])
        .bare(RET, &[]);
    let nested = |depth: u32| {
        let program = (0..depth).fold(start.clone(), |program, at| {
            program
                .bare(LABEL, &[label(at).read()])
                .bare(CALL, &[label(at + 1).read()])
                .bare(RET, &[])
        });
        program
            .bare(LABEL, &[label(depth).read()])
            .op(MOV, r(0).all(), &[c(0).read()])
            .bare(RET, &[])
    };
    let deep = AirError::Unsupported("blocks nested deeper than a shader model allows");
    assert_eq!(refusal(&nested(3)), None);
    assert_eq!(refusal(&nested(4)), Some(deep));
}

/// Every way out of a loop keeps the lanes the loop writes, and both counts stop the lowering.
///
/// One long loop has them pending, a row of loops has them in finished phis.
#[test]
fn a_loop_with_too_many_ways_out_is_an_error() {
    let leaves = [r(0).lane(0), c(1).lane(0)];
    for (loops, breaks) in [(1, 4000), (200, 20)] {
        let program = (0..loops).fold(Program::pixel(3), |program, _| {
            let program = program.bare(REP, &[int(0).read()]);
            let program = (0..32).fold(program, |program, at| {
                program.op(ADD, r(at).all(), &[r(at).read(), c(0).read()])
            });
            let left = |program: Program, _| program.bare(BREAKC | LESS, &leaves);
            (0..breaks).fold(program, left).bare(ENDREP, &[])
        });
        let mut emitter = Emitter::new();
        let result = emitter.pixel(&program.parse(), VariantKey::default());
        assert_eq!(result.err(), Some(AirError::TooLarge));
        let size = emitter.builder.size() + emitter.flow.size();
        assert!(size < MAX_SIZE + 10_000, "{loops} loops: {size}");
    }
}

/// The limits leave room for the longest shaders real programs have.
#[test]
fn a_long_shader_is_not_an_error() {
    let add = |program: Program, _| program.op(ADD, r(0).all(), &[r(0).read(), c(0).read()]);
    assert_eq!(refusal(&(0..4096).fold(Program::pixel(3), add)), None);
}

/// Shaders close to the size limit whose operands take the most code each.
///
/// Every operand is `-|x|` with a swizzle of its own, every result is
/// saturated and written under a predicate.
#[test]
fn a_shader_up_to_the_size_limit_is_not_an_error() {
    let source = |at: u32| {
        let lanes = [at, at + 1, at + 2, at + 3].map(|lane| lane % 4);
        r(at % 3).swizzle(lanes).modifier(12)
    };
    let sources = |opcode: u32, at: u32| match opcode {
        NRM => vec![source(at + 1)],
        TEXLDD => vec![source(at), s(0).read(), source(at + 1), source(at + 2)],
        _ => vec![source(at), source(at + 1), source(at + 2)],
    };
    let start = (0..3).fold(pixel_with_inputs(), |program, at| {
        program.op(MOV, r(at).all(), &[v(at).read()])
    });
    let start = start.sampler(0, TextureType::Texture3D).op(
        SETP | LESS,
        P0.all(),
        &[v(0).read(), v(1).read()],
    );
    for (opcode, count) in [(MAD, 13_000), (CMP, 10_800), (NRM, 9000), (TEXLDD, 7600)] {
        let long = |count: u32| {
            (0..count).fold(start.clone(), |program, at| {
                let dst = r(at % 3).all().saturate();
                program.op_if(P0.read(), opcode, dst, &sources(opcode, at))
            })
        };
        let end =
            |program: Program| program.op(MAD, oc(0).all(), &[0, 1, 2].map(|at| r(at).read()));
        let mut emitter = Emitter::new();
        let result = emitter.pixel(&end(long(count)).parse(), VariantKey::default());
        assert!(result.is_ok(), "opcode {opcode}");
        let size = emitter.builder.size();
        assert!(size > MAX_SIZE / 10 * 9, "opcode {opcode}: {size}");
        let result = refusal(&end(long(count / 8 * 9)));
        assert_eq!(result, Some(AirError::TooLarge), "opcode {opcode}");
    }
}

/// 56 blocks can be open, as many as all kinds of a shader model add up to.
#[test]
fn the_deepest_nesting_is_not_an_error() {
    let given = [boolean(0).read()];
    let nested = |depth: usize| {
        let program = (0..depth).fold(Program::pixel(3), |program, _| program.bare(IF, &given));
        (0..depth).fold(program, |program, _| program.bare(ENDIF, &[]))
    };
    assert_eq!(refusal(&nested(56)), None);
    let deep = AirError::Unsupported("blocks nested deeper than a shader model allows");
    assert_eq!(refusal(&nested(57)), Some(deep));
}

/// Flow instructions in any order give a module or an error.
#[test]
fn shuffled_flow_does_not_panic() {
    let count = int(0).read();
    let condition = boolean(0).read();
    let zero = c(0).read();
    let target = |random: &mut Random| label(u32::from(random.below(3) == 0)).read();
    let mut random = Random::new(5);
    let mut emitter = Emitter::new();
    let mut modules = 0;
    for _ in 0..40_000 {
        let mut program = Program::pixel(3)
            .define_bool(1, true)
            .define_int(1, [3, 1, -1, 0]);
        let mut open = Vec::new();
        for _ in 0..random.below(24) {
            program = match random.below(16) {
                0 => {
                    open.push(ENDIF);
                    program.bare(IF, &[condition])
                }
                1 => {
                    open.push(ENDIF);
                    program.bare(IFC | LESS, &[r(1).read(), zero])
                }
                2 => {
                    open.push(ENDIF);
                    program.bare(IF, &[boolean(1).read()])
                }
                3 => {
                    open.push(ENDREP);
                    program.bare(REP, &[count])
                }
                4 => {
                    open.push(ENDLOOP);
                    program.bare(LOOP, &[AL.read(), int(1).read()])
                }
                5 => program.bare(ELSE, &[]),
                6 => program.bare(BREAK, &[]),
                7 => program.bare(BREAKC | LESS, &[r(0).read(), zero]),
                8 => program.bare(CALL, &[target(&mut random)]),
                9 => program.bare(CALLNZ, &[target(&mut random), condition]),
                10 => program.bare(RET, &[]).bare(LABEL, &[target(&mut random)]),
                11 => program.bare(RET, &[]),
                12 => program.op(ADD, r(0).write(3), &[r(1).read(), AL.lane(0)]),
                13 => program.op(SETP | LESS, P0.all(), &[r(0).read(), zero]),
                _ => match open.pop() {
                    Some(end) => program.bare(end, &[]),
                    None => program.op(ADD, r(1).all(), &[r(0).read(), zero]),
                },
            };
        }
        for end in open.into_iter().rev() {
            program = program.bare(end, &[]);
        }
        let result = emitter.pixel(&program.parse(), VariantKey::default());
        modules += usize::from(result.is_ok());
    }
    assert!(modules > 4000, "only {modules} modules");
}

/// An emitter that refused a shader still translates the next one.
#[test]
fn a_refusal_leaves_the_emitter_usable() {
    let good = Program::pixel(3)
        .op(MOV, oc(0).all(), &[c(0).read()])
        .parse();
    let bad = Program::pixel(3)
        .op(MOV, r(0).all(), &[c(1).read()])
        .bare(REP, &[int(0).read()])
        .bare(IFC | LESS, &[c(1).read(), c(2).read()])
        .op(ADD, r(0).all(), &[r(0).read(), c(1).read()])
        .bare(ENDREP, &[])
        .parse();
    let variant = VariantKey::default();
    let expected = Emitter::new()
        .pixel(&good, variant)
        .expect("AIR")
        .bytes()
        .to_vec();
    let mut emitter = Emitter::new();
    assert!(emitter.pixel(&bad, variant).is_err());
    assert_eq!(
        emitter.pixel(&good, variant).expect("AIR").bytes(),
        expected
    );
}

#[test]
fn a_shader_past_the_size_limit_is_an_error() {
    let mut program = Program::pixel(3);
    for _ in 0..40_000 {
        program = program.op(ADD, r(0).all(), &[r(0).swizzle([1, 2, 3, 0]), c(1).read()]);
        program = program.op(MUL, r(0).all(), &[r(0).read(), r(0).swizzle([3, 0, 1, 2])]);
    }
    assert_eq!(refusal(&program), Some(AirError::TooLarge));
}

/// Damaged tokens give a module or an error, whatever they say.
#[test]
fn damaged_bytecode_does_not_panic() {
    let shaders = [
        pixel_with_inputs()
            .sampler(1, TextureType::Texture2D)
            .define(3, [0.0, 1.0, f32::INFINITY, f32::NAN])
            .op(SETP | (1 << 16), P0.all(), &[c(0).read(), v(0).read()])
            .op_if(P0.read(), MOV, r(0).all(), &[c(3).read()])
            .op(TEXLD, r(1).all(), &[v(1).read(), s(1).read()])
            .op(TEXKILL, r(1).all(), &[])
            .op(program::M4X4, r(2).all(), &[r(1).read(), c(2).read()])
            .op(MOV, ODEPTH.write(1), &[r(2).read()])
            .op(MUL, oc(0).all(), &[r(2).read(), r(1).read()]),
        Program::vertex(3)
            .declare(DeclUsage::Position, 0, o(0).all())
            .declare(DeclUsage::Fog, 0, o(1).write(1))
            .declare(DeclUsage::Normal, 0, o(1).write(6))
            .declare(DeclUsage::Position, 0, v(0).all())
            .define(5, [1.0; 4])
            .op(MOVA, a(0).all(), &[v(0).read()])
            .op(MOV, o(0).all(), &[c(4).relative(a(0), 0)])
            .op(program::NRM, o(1).all(), &[v(0).read()]),
        pixel_with_inputs()
            .define_int(1, [3, 1, -1, 0])
            .bare(REP, &[int(0).read()])
            .bare(LOOP, &[AL.read(), int(1).read()])
            .op(ADD, r(0).all(), &[r(0).read(), c(2).relative(AL, 0)])
            .bare(BREAKC | LESS, &[r(0).read(), v(0).read()])
            .bare(ENDLOOP, &[])
            .bare(IF, &[boolean(0).read()])
            .bare(CALL, &[label(0).read()])
            .bare(BREAK, &[])
            .bare(ELSE, &[])
            .op(MOV, oc(0).all(), &[r(0).read()])
            .bare(ENDIF, &[])
            .bare(ENDREP, &[])
            .bare(RET, &[])
            .bare(LABEL, &[label(0).read()])
            .op(MUL, r(0).all(), &[r(0).read(), v(1).read()])
            .bare(RET, &[]),
        Program::vertex(2)
            .declare(DeclUsage::Position, 0, v(0).all())
            .op(MOV, raster(0).all(), &[v(0).read()])
            .op(program::LIT, od(0).all(), &[v(0).read()]),
        Program::pixel_1(3)
            .define(1, [0.5; 4])
            .op(TEXLD, a(0).all(), &[])
            .op(TEXBEML, a(1).all(), &[a(0).read()])
            .op(TEXM3X2PAD, a(2).all(), &[a(0).read()])
            .op(TEXM3X2DEPTH, a(3).all(), &[a(0).read()])
            .op(TEXKILL, a(1).all(), &[])
            .op(MOV, r(0).write(0b0111), &[a(1).read()])
            .op(
                CND | PAIRED,
                r(0).write(0b1000),
                &[r(0).lane(3), c(1).read(), c(0).read()],
            ),
        Program::pixel_1(1)
            .op(TEXCOORD, a(0).all(), &[])
            .op(TEXM3X3PAD, a(1).all(), &[a(0).read()])
            .op(TEXM3X3PAD, a(2).all(), &[a(0).read()])
            .op(TEXM3X3SPEC, a(3).all(), &[a(0).read(), c(0).read()])
            .op(MUL, r(0).all(), &[a(3).read(), v(0).read()]),
        Program::pixel_1(4)
            .op(TEXCOORD, r(1).write(0b0111), &[a(0).read()])
            .op(TEXLD, r(2).all(), &[a(1).read().modifier(10)])
            .op(BEM, r(1).write(0b0011), &[r(1).read(), r(2).read()])
            .bare(program::PHASE, &[])
            .op(TEXLD, r(3).all(), &[r(1).read()])
            .op(TEXDEPTH, r(1).all(), &[])
            .op(MOV, r(0).all(), &[r(3).read()]),
        Program::vertex(1)
            .declare(DeclUsage::Position, 0, v(0).all())
            .op(MOV, a(0).write(1), &[v(0).read()])
            .op(MOV, raster(0).all(), &[c(4).relative_in_model_1()])
            .op(program::EXPP, od(0).all(), &[v(0).read()]),
    ];
    let mut random = Random::new(11);
    let mut emitter = Emitter::new();
    let mut modules = 0;
    for tokens in shaders.map(|shader| shader.tokens()) {
        for round in 0..20_000 {
            emitter.set_zero_products(round % 2 == 0);
            let mut damaged = tokens.clone();
            for _ in 0..=random.below(3) {
                let at = 1 + random.below(tokens.len() - 1);
                damaged[at] ^= 1 << random.below(32);
            }
            let Ok(program) = parse(&damaged) else {
                continue;
            };
            let mask = |random: &mut Random| u16::try_from(random.below(1 << 16)).expect("16 bits");
            let byte = |random: &mut Random| u8::try_from(random.below(256)).expect("8 bits");
            let variant = VariantKey {
                alpha_func: byte(&mut random) % 12,
                fog_table_mode: byte(&mut random) % 6,
                linked_input_mask: byte(&mut random),
                depth_sampler_mask: mask(&mut random),
                depth_fetch_mask: mask(&mut random),
                fetch4_mask: mask(&mut random),
                color_out_mask: byte(&mut random),
                tt_projected_mask: byte(&mut random),
                cube_sampler_mask: mask(&mut random),
                flags: VariantFlags::from_bits_retain(mask(&mut random)),
                ..VariantKey::default()
            };
            let kinds = VsSamplerKinds::default();
            let planes = byte(&mut random) % 9;
            let provided = mask(&mut random);
            modules += usize::from(emitter.pixel(&program, variant).is_ok());
            modules += usize::from(emitter.vertex(&program, provided, planes, kinds).is_ok());
        }
    }
    assert!(modules > 10_000, "only {modules} modules");
}
