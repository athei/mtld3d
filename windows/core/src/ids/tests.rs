//! Unit tests for the identifier newtypes.

use super::*;

#[test]
fn body_id_is_the_xxh3_of_the_text_as_given() {
    let msl = "fragment float4 mtld3d_entry() { return float4(1.0); }\n";
    assert_eq!(BodyId::of_msl(msl), BodyId::of_msl(msl));
    assert_eq!(
        format!("{:x}", BodyId::of_msl(msl)),
        format!("{:x}", xxh3_64(msl.as_bytes()))
    );
    assert_ne!(
        BodyId::of_msl(msl),
        BodyId::of_msl(&msl.replace("1.0", "0.5"))
    );
    // No normalization of its own: whitespace is part of the body.
    assert_ne!(BodyId::of_msl(msl), BodyId::of_msl(msl.trim_end()));
}

#[test]
fn a_body_label_names_its_stage_and_its_id_in_sixteen_digits() {
    let body = BodyId::of_msl("vertex void mtld3d_vs() {}\n");
    let id = format!("{:016x}", xxh3_64(b"vertex void mtld3d_vs() {}\n"));
    assert_eq!(body.label(&ShaderStage::Vertex), format!("mtld3d-vs-{id}"));
    assert_eq!(body.label(&ShaderStage::Pixel), format!("mtld3d-ps-{id}"));
    let small = BodyId(0xab);
    assert_eq!(
        small.label(&ShaderStage::Pixel),
        "mtld3d-ps-00000000000000ab",
        "a short id keeps its width"
    );
}
