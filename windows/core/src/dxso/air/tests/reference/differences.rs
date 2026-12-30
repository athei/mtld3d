//! Where the emitted shaders are known to differ from D3D9.
//!
//! Every entry holds as long as the difference is there. It fails once the
//! emitter follows D3D9, and says what to remove then.
//!
//! The last test is of an opcode the sources of D3D9 disagree on.

use super::{
    super::{
        program::{
            ABS, ADD, AL, BIASED, BREAKC, BREAKP, CALLNZ, DSY, ENDIF, ENDLOOP, ENDREP, GREATER,
            GREATER_EQUAL, IFC, LABEL, LESS, LESS_EQUAL, LOOP, MOV, MOVA, NRM, P0, POW, Program,
            RCP, REP, RET, RSQ, SETP, TEXKILL, TEXLD, TEXLDD, TEXLDL, a, c, int, label, o, oc, r,
            s, v,
        },
        scene::{self, Inputs, VertexShader},
    },
    Call, Judgement, Options,
};
use crate::dxso::{DeclUsage, TextureType, VariantFlags, VariantKey, VsSamplerKinds, air::Emitter};

/// A constant above zero, with which `texkill` keeps a pixel.
const KEPT: usize = 26;
/// A constant whose first three lanes are zero.
const FLAT: usize = 27;

/// Draw a pixel shader of model 3 and judge it.
fn judge(name: &str, program: &Program, options: Options) -> Judgement {
    let mut inputs = Inputs::new(3);
    inputs.set(KEPT, [1.0; 4]);
    inputs.set(FLAT, [0.0, 0.0, 0.0, 0.75]);
    judge_draw(name, program, options, (VariantKey::default(), &inputs))
}

/// Draw a pixel shader under a variant with inputs of its own and judge it.
fn judge_draw(
    name: &str,
    program: &Program,
    options: Options,
    (variant, inputs): (VariantKey, &Inputs),
) -> Judgement {
    let program = program.parse();
    let pixels = scene::draw_pixel(&mut Emitter::new(), &program, variant, inputs);
    let pixels = pixels.unwrap_or_else(|error| panic!("{name}: {error:?}"));
    let call = Call {
        program: &program,
        inputs,
        options,
    };
    call.judge_pixels(variant, &pixels)
}

/// Fail once a shader draws what D3D9 defines.
fn assert_differs(name: &str, program: &Program, options: Options) {
    assert_wrong(name, &judge(name, program, options));
}

fn assert_wrong(name: &str, judgement: &Judgement) {
    assert!(
        !judgement.failures.is_empty(),
        "{name} follows D3D9 now, so remove this entry and what names it"
    );
}

fn start() -> Program {
    Program::pixel(3)
        .declare(DeclUsage::Texcoord, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 1, v(1).all())
        .op(MOV, r(0).all(), &[c(0).read()])
}

/// D3D9 permits a sample of an input in any branch, so its level is the same there.
#[test]
fn a_sample_of_an_input_has_its_level_in_a_branch() {
    let program = start()
        .sampler(0, TextureType::Texture2D)
        .bare(IFC | LESS, &[v(0).lane(0), v(1).lane(1)])
        .op(TEXLD, r(0).all(), &[v(1).read(), s(0).read()])
        .bare(ENDIF, &[])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    assert_differs("texld in a branch", &program, Options::INPUT_GRADIENTS);
}

/// D3D9 permits `dsy` of an input there too.
///
/// Metal's compiler often computes it before the branch, where it is right.
/// The `texkill` keeps it inside.
#[test]
fn an_input_has_its_derivatives_in_a_branch() {
    let program = start()
        .op(MOV, r(1).all(), &[v(0).read()])
        .bare(IFC | LESS, &[r(1).lane(0), v(1).lane(1)])
        .op(MOV, r(2).all(), &[c(26).read()])
        .op(TEXKILL, r(2).all(), &[])
        .op(DSY, r(0).all(), &[v(1).read()])
        .bare(ENDIF, &[])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    assert_differs("dsy in a branch", &program, Options::INPUT_GRADIENTS);
}

/// A predicate controls an instruction per lane, so `texkill` tests the lanes it selects.
#[test]
fn a_predicate_limits_the_lanes_texkill_tests() {
    let program = start()
        .op(SETP | LESS, P0.all(), &[c(0).read(), c(0).read()])
        .op_if(P0.read(), TEXKILL, v(1).all(), &[])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    assert_differs("texkill under a predicate", &program, Options::empty());
}

/// Zero to the power of minus zero is one, as `exp(-0 * log(0))`.
///
/// Metal's `pow` gives the largest number for some negated exponents. It always
/// does for this constant, and for a few inputs, which the long run finds.
#[test]
fn a_known_power_of_zero_by_minus_zero_is_one() {
    let program = start()
        .define(1, [0.0; 4])
        .op(POW, r(0).all(), &[c(1).lane(0), c(1).lane(1).negated()])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    assert_differs("pow of constants", &program, Options::empty());
}

/// A loop with a count from `defi` whose rounds are all the same keeps its result.
///
/// Metal's compiler gives zero where the absolute value of a sample is right.
/// It needs all of this: the count, more than one round, the `breakp` and the
/// `texkill`. With this entry go `ROUNDS` of the generator and what adds to it.
#[test]
fn a_loop_of_equal_rounds_keeps_its_result() {
    let program = Program::pixel_2_x()
        .declare(DeclUsage::Color, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 0, a(0).all())
        .declare(DeclUsage::Texcoord, 1, a(1).all())
        .declare(DeclUsage::Texcoord, 2, a(2).all())
        .declare(DeclUsage::Texcoord, 3, a(3).all())
        .sampler(1, TextureType::Texture3D)
        .sampler(3, TextureType::Texture2D)
        .define_int(4, [2, 1, 1, 0])
        .op(MOV, r(0).all(), &[a(1).read()])
        .op(MOV, r(3).all(), &[a(3).read()])
        .op(MOV, r(4).all(), &[a(2).lane(0)])
        .op(MOV, r(6).all(), &[a(0).read()])
        .op(
            SETP | GREATER_EQUAL,
            P0.all(),
            &[r(6).read(), c(27).lane(3)],
        )
        .op(TEXKILL, r(3).all(), &[])
        .bare(CALLNZ, &[label(1).read(), P0.lane(0)])
        .op(SETP | LESS_EQUAL, P0.all(), &[c(12).read(), v(0).read()])
        .bare(REP, &[int(4).read()])
        .op(ABS, r(0).all(), &[r(3).read()])
        .bare(BREAKP, &[P0.lane(0)])
        .bare(ENDREP, &[])
        .op(MOV, oc(0).all(), &[r(0).lane(0)])
        .bare(RET, &[])
        .bare(LABEL, &[label(1).read()])
        .op(TEXLD | BIASED, r(3).all(), &[a(3).read(), s(3).read()])
        .bare(IFC | GREATER, &[a(0).lane(0).negated(), r(4).lane(0)])
        .op(
            TEXLDD,
            r(3).all(),
            &[a(2).lane(0), s(1).read(), a(3).lane(0), a(2).lane(0)],
        )
        .bare(ENDIF, &[])
        .bare(RET, &[]);
    let variant = VariantKey {
        depth_sampler_mask: 1 << 3,
        flags: VariantFlags::POINT_SPRITE,
        ..VariantKey::default()
    };
    let mut inputs = Inputs::new(2);
    inputs.set(12, [0.5, 0.036, 0.126, 2.0]);
    inputs.set(27, [0.0, -0.0, 1.0, -1.0]);
    let name = "a loop of equal rounds";
    let judgement = judge_draw(name, &program, Options::empty(), (variant, &inputs));
    assert_wrong(name, &judgement);
}

/// A number below zero is not above its negated absolute value.
///
/// It is equal to it, but next to the two loops Metal's compiler says it is
/// above. Then the third lane of `r3` is written, and an output is left out.
#[test]
fn a_number_is_not_above_its_negated_absolute_value() {
    const NEGATED_ABSOLUTE: u32 = 12;
    let itself = r(3).swizzle([0, 1, 3, 3]).modifier(NEGATED_ABSOLUTE);
    let program = Program::vertex(3)
        .declare(DeclUsage::Position, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 1, v(2).all())
        .declare(DeclUsage::Texcoord, 2, v(3).all())
        .declare(DeclUsage::Texcoord, 3, v(4).all())
        .declare(DeclUsage::Texcoord, 5, v(6).all())
        .declare(DeclUsage::Texcoord, 6, v(7).all())
        .sampler(0, TextureType::Texture3D)
        .sampler(1, TextureType::TextureCube)
        .sampler(3, TextureType::Texture2D)
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Position, 1, o(8).all())
        .op(MOV, r(0).all(), &[v(6).read()])
        .op(MOV, r(1).all(), &[v(7).read()])
        .op(MOV, r(2).all(), &[v(2).read()])
        .op(MOV, r(3).all(), &[v(2).swizzle([2, 0, 1, 3])])
        .op(MOV, r(7).all(), &[v(3).read()])
        .op(SETP | GREATER, P0.all(), &[v(2).lane(3), itself])
        .op(MOVA, a(0).all(), &[c(4).read()])
        .op_if(P0.read(), TEXLDL, r(0).all(), &[r(2).read(), s(0).lane(1)])
        .op_if(P0.lane(2), RCP, r(3).all(), &[v(2).lane(3)])
        .op(
            RSQ,
            r(3).write(0b1011),
            &[c(11).relative(a(0), 1).swizzled([2; 4])],
        )
        .op_if(P0.read(), TEXLDL, r(1).all(), &[r(0).read(), s(1).read()])
        .bare(LOOP, &[AL.read(), int(1).read()])
        .bare(BREAKC | GREATER, &[r(1).lane(0), r(0).lane(0)])
        .bare(ENDLOOP, &[])
        .op(
            SETP | GREATER_EQUAL,
            P0.all(),
            &[v(4).read(), r(3).swizzle([3, 3, 3, 2])],
        )
        .bare(REP, &[int(0).read()])
        .op(
            TEXLDL,
            r(0).all(),
            &[r(3).swizzle([2, 0, 3, 1]), s(3).swizzle([3, 3, 1, 3])],
        )
        .bare(ENDREP, &[])
        .op(ADD, r(0).all(), &[r(0).read(), r(7).read()])
        .op(MOV, o(0).all(), &[v(0).read()])
        .op_if(P0.read(), MOV, o(8).all(), &[r(0).read()])
        .bare(RET, &[])
        .parse();
    let kinds = VsSamplerKinds {
        volume_mask: 1 << 0,
        cube_mask: 1 << 1,
        lod_table: false,
    };
    let key = (u16::MAX, 0, kinds);
    let mut inputs = Inputs::new(1);
    inputs.set(4, [0.0; 4]);
    inputs.set(11, [0.0, 0.0, 0.5, 0.0]);
    inputs.ints[0] = [0, 1, 1, 0];
    inputs.ints[1] = [2, 2, 3, 0];
    for (index, value) in [
        (0, [0.0, 0.0, 0.5, 1.0]),
        (2, [-1.25, -2.0, 2.0, -1.6]),
        (3, [-2.0, 1.0, -0.95, 0.5]),
        (4, [-1.0, 1.75, -1.0, -1.4]),
        (6, [0.5, 1.9, -1.0, -1.9]),
        (7, [1.4, -0.63, -1.3, -0.23]),
    ] {
        inputs.set_attribute(index, value);
    }
    let shader = VertexShader::Program(&program, key);
    let pixels = scene::draw_vertex(&mut Emitter::new(), &shader, &inputs);
    let call = Call {
        program: &program,
        inputs: &inputs,
        options: Options::empty(),
    };
    let judgement = call.judge_vertices(key, &pixels.expect("a shader the emitter takes"));
    assert_wrong("x > -|x| next to loops", &judgement);
}

/// `nrm` of three zeros keeps the last lane or multiplies it by the largest number.
#[test]
fn nrm_without_a_length_gives_the_last_lane_one_of_two_values() {
    let index = u32::try_from(FLAT).expect("a constant");
    let uniform = start().op(NRM, r(0).all(), &[c(index).read()]);
    let known = start()
        .define(1, [0.0, 0.0, 0.0, -0.5])
        .op(NRM, r(0).all(), &[c(1).read()]);
    for (name, program) in [("uniform", uniform), ("known", known)] {
        let program = program.op(MOV, oc(0).all(), &[r(0).read()]);
        let judgements = [Options::empty(), Options::LARGEST_LENGTH]
            .map(|options| judge(name, &program, options));
        let [kept, enlarged] = judgements;
        // One of them fails, so neither expects just anything.
        assert!(
            kept.failures.is_empty() != enlarged.failures.is_empty(),
            "nrm, {name}: {:?} {:?}",
            kept.texts(),
            enlarged.texts()
        );
    }
}
