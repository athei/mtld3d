//! Where the emitted shaders are known to differ from D3D9.
//!
//! The first test looks at the stage: each sample it lists takes no derivative
//! (`air.dfd*`) and names no gradient (`_grad`), so its level is Metal's. The
//! test fails once one does. A right level that comes about in another way goes
//! unnoticed.
//!
//! The last test is of an opcode the sources of D3D9 disagree on.

use super::{
    super::{
        disassembly::Module,
        program::{BIASED, ENDIF, IFC, LESS, MOV, NRM, PROJECTED, Program, TEXLD, c, oc, r, s, v},
        scene::{self, Inputs},
    },
    Call, Judgement, Options,
};
use crate::dxso::{DeclUsage, TextureType, VariantFlags, VariantKey, air::Emitter};

/// A constant whose first three lanes are zero.
const FLAT: u32 = 27;

/// Draw a pixel shader and judge it.
fn judge(name: &str, program: &Program, variant: VariantKey, options: Options) -> Judgement {
    let mut inputs = Inputs::new(3);
    let flat = usize::try_from(FLAT).expect("a constant");
    inputs.set(flat, [0.0, 0.0, 0.0, 0.75]);
    let program = program.parse();
    let pixels = scene::draw_pixel(&mut Emitter::new(), &program, variant, &inputs);
    let pixels = pixels.unwrap_or_else(|error| panic!("{name}: {error:?}"));
    let call = Call {
        program: &program,
        inputs: &inputs,
        options,
    };
    call.judge_pixels(variant, &pixels)
}

/// D3D9 permits a sample of an input in any branch, so its level is the same there.
///
/// The emitter keeps to that for a 2D texture without a bias. The interpreter
/// leaves the others open, each of which has a case here. Their level is
/// Metal's, which does not define it: it can come out right, as that of the
/// cube does on an Apple M1, so the stage tells whether it was asked for.
#[test]
fn every_sample_of_an_input_has_its_level_in_a_branch() {
    let biased = VariantKey {
        flags: VariantFlags::LOD_BIAS,
        ..VariantKey::default()
    };
    let cube = VariantKey {
        cube_sampler_mask: 1,
        ..VariantKey::default()
    };
    let volume = VariantKey {
        volume_sampler_mask: 1,
        ..VariantKey::default()
    };
    let flat = VariantKey::default();
    let (plain, other) = ([0, 1, 2, 3], [0, 1, 3, 2]);
    for (name, opcode, swizzle, variant) in [
        ("a cube", TEXLD, plain, cube),
        ("a volume", TEXLD, plain, volume),
        ("texldb", TEXLD | BIASED, plain, flat),
        ("a bias of the sampler", TEXLD, plain, biased),
        ("texldp by another lane", TEXLD | PROJECTED, other, flat),
    ] {
        let kind = match name {
            "a cube" => TextureType::TextureCube,
            "a volume" => TextureType::Texture3D,
            _ => TextureType::Texture2D,
        };
        let program = Program::pixel(3)
            .declare(DeclUsage::Texcoord, 0, v(0).all())
            .declare(DeclUsage::Texcoord, 1, v(1).all())
            .sampler(0, kind)
            .op(MOV, r(0).all(), &[c(0).read()])
            .bare(IFC | LESS, &[v(0).lane(0), v(1).lane(1)])
            .op(opcode, r(0).all(), &[v(1).swizzle(swizzle), s(0).read()])
            .bare(ENDIF, &[])
            .op(MOV, oc(0).all(), &[r(0).read()]);
        let judgement = judge(name, &program, variant, Options::empty());
        let texts = judgement.texts();
        assert!(texts.is_empty(), "{name}: {texts:?}");
        let mut emitter = Emitter::new();
        let stage = emitter.pixel(&program.parse(), variant).expect("AIR");
        let body = Module::new(stage.bytes()).body();
        let has_slopes = body
            .iter()
            .any(|line| line.contains("air.dfd") || line.contains("_grad"));
        assert!(
            !has_slopes,
            "{name} in a branch has the slopes of the quad now, so the interpreter can judge it"
        );
    }
}

/// `nrm` of three zeros keeps the last lane or multiplies it by the largest number.
#[test]
fn nrm_without_a_length_gives_the_last_lane_one_of_two_values() {
    let uniform = Program::pixel(3).op(NRM, r(0).all(), &[c(FLAT).read()]);
    let known =
        Program::pixel(3)
            .define(1, [0.0, 0.0, 0.0, -0.5])
            .op(NRM, r(0).all(), &[c(1).read()]);
    for (name, program) in [("uniform", uniform), ("known", known)] {
        let program = program.op(MOV, oc(0).all(), &[r(0).read()]);
        let judgements = [Options::empty(), Options::LARGEST_LENGTH]
            .map(|options| judge(name, &program, VariantKey::default(), options));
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
