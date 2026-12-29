use super::*;

/// The hash of a container around `bitcode`.
fn hash(stage: &Stage, attributes: u32, bitcode: &[u8]) -> u128 {
    let mut out = vec![0; overhead() + bitcode.len()];
    let start = bitcode_offset(attributes);
    out[start..start + bitcode.len()].copy_from_slice(bitcode);
    finish(stage, attributes, &mut out, bitcode.len()).hash
}

#[test]
fn the_hash_covers_everything_that_reaches_the_compiler() {
    let bitcode = [7; 64];
    let first = hash(&Stage::Vertex, 0b1, &bitcode);
    assert_eq!(first, hash(&Stage::Vertex, 0b1, &bitcode));
    assert_ne!(first, hash(&Stage::Pixel, 0b1, &bitcode));
    assert_ne!(first, hash(&Stage::Vertex, 0b10, &bitcode));
    assert_ne!(first, hash(&Stage::Vertex, 0b11, &bitcode));
    assert_ne!(first, hash(&Stage::Vertex, 0b1, &[8; 64]));
}

#[test]
fn the_hash_covers_the_length_of_the_bitcode() {
    // Both lengths pad to the same file size with the same zero bytes.
    let bitcode = [0; 64];
    assert_ne!(
        hash(&Stage::Pixel, 0, &bitcode[..52]),
        hash(&Stage::Pixel, 0, &bitcode[..56])
    );
}

#[test]
fn an_earlier_use_of_the_buffer_leaves_no_trace() {
    let mut out = vec![0xAA; overhead() + 64];
    let start = bitcode_offset(0b1);
    out[start..start + 60].fill(7);
    let reused = finish(&Stage::Vertex, 0b1, &mut out, 60).hash;
    assert_eq!(reused, hash(&Stage::Vertex, 0b1, &[7; 60]));
}
