//! Where the emitted shaders are known to differ from D3D9.
//!
//! Every test here fails until the emitter follows. Remove the `ignore` with
//! the fix.

use super::{
    super::{
        program::{DSY, ENDIF, IFC, LESS, MOV, P0, Program, SETP, TEXKILL, TEXLD, c, oc, r, s, v},
        scene::{self, Inputs},
    },
    Call, Options,
};
use crate::dxso::{DeclUsage, TextureType, VariantKey, air::Emitter};

/// A constant above zero, with which `texkill` keeps a pixel.
const KEPT: usize = 26;

/// Draw a pixel shader of model 3 and hold it against all of D3D9's rules.
fn check(name: &str, program: &Program) {
    let program = program.parse();
    let mut inputs = Inputs::new(3);
    inputs.set(KEPT, [1.0; 4]);
    let variant = VariantKey::default();
    let pixels = scene::draw_pixel(&mut Emitter::new(), &program, variant, &inputs);
    let Some(pixels) = pixels.unwrap_or_else(|error| panic!("{name}: {error:?}")) else {
        return;
    };
    let call = Call {
        program: &program,
        inputs: &inputs,
        options: Options::INPUT_GRADIENTS,
    };
    let judgement = call.judge_pixels(variant, &pixels);
    judgement.expect("the device that drew").assert(name);
}

fn start() -> Program {
    Program::pixel(3)
        .declare(DeclUsage::Texcoord, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 1, v(1).all())
        .op(MOV, r(0).all(), &[c(0).read()])
}

/// D3D9 permits a sample of an input in any branch, so its level is the same there.
#[test]
#[ignore = "known difference: derivatives in a branch the neighbours skip"]
fn a_sample_of_an_input_has_its_level_in_a_branch() {
    let program = start()
        .sampler(0, TextureType::Texture2D)
        .bare(IFC | LESS, &[v(0).lane(0), v(1).lane(1)])
        .op(TEXLD, r(0).all(), &[v(1).read(), s(0).read()])
        .bare(ENDIF, &[])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    check("texld", &program);
}

/// D3D9 permits `dsy` of an input there too.
///
/// Metal's compiler often computes it before the branch, where it is right.
/// The `texkill` keeps it inside.
#[test]
#[ignore = "known difference: derivatives in a branch the neighbours skip"]
fn an_input_has_its_derivatives_in_a_branch() {
    let program = start()
        .op(MOV, r(1).all(), &[v(0).read()])
        .bare(IFC | LESS, &[r(1).lane(0), v(1).lane(1)])
        .op(MOV, r(2).all(), &[c(26).read()])
        .op(TEXKILL, r(2).all(), &[])
        .op(DSY, r(0).all(), &[v(1).read()])
        .bare(ENDIF, &[])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    check("dsy", &program);
}

/// A predicate controls an instruction per lane, so `texkill` tests the lanes it selects.
#[test]
#[ignore = "known difference: texkill ignores its predicate"]
fn a_predicate_limits_the_lanes_texkill_tests() {
    let program = start()
        .op(SETP | LESS, P0.all(), &[c(0).read(), c(0).read()])
        .op_if(P0.read(), TEXKILL, v(1).all(), &[])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    check("texkill", &program);
}
