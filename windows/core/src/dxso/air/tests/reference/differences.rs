//! Where the emitted shaders are known to differ from D3D9.
//!
//! Every entry holds as long as the difference is there. It fails once the
//! emitter follows D3D9, and says what to remove then.
//!
//! The last test is of an opcode the sources of D3D9 disagree on.

use super::{
    super::{
        program::{
            DSY, ENDIF, IFC, LESS, MOV, NRM, P0, POW, Program, SETP, TEXKILL, TEXLD, c, oc, r, s, v,
        },
        scene::{self, Inputs},
    },
    Call, Judgement, Options,
};
use crate::dxso::{DeclUsage, TextureType, VariantKey, air::Emitter};

/// A constant above zero, with which `texkill` keeps a pixel.
const KEPT: usize = 26;
/// A constant whose first three lanes are zero.
const FLAT: usize = 27;

/// Draw a pixel shader of model 3 and judge it. `None` without a Metal device.
fn judge(name: &str, program: &Program, options: Options) -> Option<Judgement> {
    let program = program.parse();
    let mut inputs = Inputs::new(3);
    inputs.set(KEPT, [1.0; 4]);
    inputs.set(FLAT, [0.0, 0.0, 0.0, 0.75]);
    let variant = VariantKey::default();
    let pixels = scene::draw_pixel(&mut Emitter::new(), &program, variant, &inputs);
    let pixels = pixels.unwrap_or_else(|error| panic!("{name}: {error:?}"))?;
    let call = Call {
        program: &program,
        inputs: &inputs,
        options,
    };
    call.judge_pixels(variant, &pixels)
}

/// Fail once a shader draws what D3D9 defines.
fn assert_differs(name: &str, program: &Program, options: Options) {
    if let Some(judgement) = judge(name, program, options) {
        assert!(
            !judgement.failures.is_empty(),
            "{name} follows D3D9 now, so remove this entry and what names it"
        );
    }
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
        let [Some(kept), Some(enlarged)] = judgements else {
            return;
        };
        // One of them fails, so neither expects just anything.
        assert!(
            kept.failures.is_empty() != enlarged.failures.is_empty(),
            "nrm, {name}: {:?} {:?}",
            kept.texts(),
            enlarged.texts()
        );
    }
}
