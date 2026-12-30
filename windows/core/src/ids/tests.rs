//! Unit tests for the identifier newtypes.

use super::*;

#[test]
fn body_id_is_the_xxh3_of_the_text_as_given() {
    let msl = "fragment float4 mtld3d_entry() { return float4(1.0); }\n";
    assert_eq!(BodyId::of_msl(msl), BodyId::of_msl(msl));
    assert_eq!(
        format!("{:x}", BodyId::of_msl(msl)),
        format!("{:x}", xxh3_128(msl.as_bytes()))
    );
    assert_ne!(
        BodyId::of_msl(msl),
        BodyId::of_msl(&msl.replace("1.0", "0.5"))
    );
    // No normalization of its own: whitespace is part of the body.
    assert_ne!(BodyId::of_msl(msl), BodyId::of_msl(msl.trim_end()));
}

#[test]
fn a_body_label_names_its_stage_its_language_and_its_hash() {
    let body = BodyId::of_msl("vertex void mtld3d_vs() {}\n");
    let id = format!("{:032x}", xxh3_128(b"vertex void mtld3d_vs() {}\n"));
    assert_eq!(body.label(&ShaderStage::Vertex), format!("mtld3d-vs-{id}"));
    assert_eq!(body.label(&ShaderStage::Pixel), format!("mtld3d-ps-{id}"));
    assert_eq!(
        BodyId::of_air(0xab).label(&ShaderStage::Pixel),
        "mtld3d-ps-air-000000000000000000000000000000ab",
        "a short hash keeps its width"
    );
}

/// The body table must not answer one language with the library of the other.
#[test]
fn an_msl_body_and_an_air_body_with_one_hash_are_two_bodies() {
    let msl = BodyId::of_msl("body");
    let air = BodyId::of_air(xxh3_128(b"body"));
    assert_eq!(format!("{msl:x}"), format!("{air:x}"), "the hashes agree");
    assert_ne!(msl, air);
}
