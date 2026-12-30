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
