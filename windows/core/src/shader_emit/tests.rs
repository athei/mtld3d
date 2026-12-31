//! Unit tests for the emission of a shader from its inputs.

use super::*;
use crate::dxso::VariantKey;

const PS_TOKENS: [u32; 5] = [
    0xFFFF_0200,
    0x0200_0001,
    0x800F_0800,
    0xA0E4_0000,
    0x0000_FFFF,
];

fn stored(tokens: &[u32]) -> ShaderInput<Arc<[u32]>> {
    ShaderInput::Pixel {
        program: Arc::from(tokens),
        variant: VariantKey {
            alpha_func: 5,
            ..VariantKey::DEFAULT
        },
    }
}

#[test]
fn a_parsed_input_keeps_its_program_and_emits_its_variant() {
    let stored = stored(&PS_TOKENS);
    let parsed = ShaderInput::parse(&stored).expect("a program");
    let id = parsed.program().expect("a programmable shader").id;
    assert_eq!(id, ProgramId::from_tokens(&PS_TOKENS));
    assert_eq!(parsed.stored(), stored);
    let ShaderInput::Pixel { program, variant } = &parsed else {
        panic!("the stage changed");
    };
    assert_eq!(
        parsed.emit_msl().expect("MSL"),
        emit_ps_programmable(&program.parsed, *variant).expect("MSL")
    );
}

#[test]
fn tokens_the_parser_rejects_are_an_error_with_its_reason() {
    let refused = ShaderInput::parse(&stored(&[0xFFFF_0200, 0x0000_DEAD, 0x0000_FFFF]));
    let error = refused.err().expect("no such instruction");
    assert!(error.starts_with("DXSO parse: "), "{error}");
}

/// Emit `stored` in `language`, with the emitter's refusal.
fn emitted(language: ShaderLanguage, stored: &ShaderInput<Arc<[u32]>>) -> Emitted {
    let input = ShaderInput::parse(stored).expect("a program");
    ShaderEmitter::new(language)
        .emit(&input)
        .expect("a shader with MSL")
}

#[test]
fn an_emitter_writes_the_language_it_was_made_for() {
    let stored = stored(&PS_TOKENS);
    let msl = emitted(ShaderLanguage::Msl, &stored);
    let ShaderCode::Msl(text) = &msl.code else {
        panic!("AIR from an MSL emitter");
    };
    assert_eq!(msl.code.body(), BodyId::of_msl(text));
    assert_eq!(msl.code.len(), text.len());
    let air = emitted(ShaderLanguage::Air, &stored);
    let ShaderCode::Air { bytes, hash } = &air.code else {
        panic!("MSL from an AIR emitter");
    };
    assert!(bytes.starts_with(b"MTLB"));
    assert_eq!(air.code.body(), BodyId::of_air(*hash));
    assert_eq!(air.code.len(), bytes.len());
    assert_eq!((msl.refusal, air.refusal), (None, None));
}

/// One emitter serves every shader of its thread, so nothing of one may show in the next.
#[test]
fn a_reused_emitter_writes_what_a_new_one_writes() {
    let first = ShaderInput::parse(&stored(&PS_TOKENS)).expect("a program");
    let mut other = PS_TOKENS;
    other[3] |= 9;
    let second = ShaderInput::parse(&stored(&other)).expect("a program");
    let mut reused = ShaderEmitter::new(ShaderLanguage::Air);
    let before = reused.emit(&first).expect("AIR").code.body();
    let between = reused.emit(&second).expect("AIR").code.body();
    let after = reused.emit(&first).expect("AIR").code.body();
    assert_eq!(before, after);
    assert_ne!(before, between);
}

/// `texld r0, t0, s0; mov oC0, r0` in `ps_2_0` without the declaration of `s0`.
const UNDECLARED_SAMPLER: [u32; 11] = [
    0xFFFF_0200,
    0x0200_001F,
    0x8000_0000,
    0xB00F_0000,
    0x0300_0042,
    0x800F_0000,
    0xB0E4_0000,
    0xA0E4_0800,
    0x0200_0001,
    0x800F_0800,
    0x80E4_0000,
];

#[test]
fn a_shader_the_air_emitter_refuses_comes_back_as_msl_with_the_reason() {
    let mut tokens = UNDECLARED_SAMPLER.to_vec();
    tokens.push(0x0000_FFFF);
    let stored = stored(&tokens);
    let air = emitted(ShaderLanguage::Air, &stored);
    let msl = emitted(ShaderLanguage::Msl, &stored);
    assert_eq!(air.code.language(), ShaderLanguage::Msl);
    assert_eq!(air.code.body(), msl.code.body(), "the MSL asked for by key");
    let refusal = air.refusal.expect("the emitter's reason");
    assert!(
        refusal.contains("a sampler without a declaration"),
        "{refusal}"
    );
    assert_eq!(msl.refusal, None, "MSL that was asked for is no fallback");
}
