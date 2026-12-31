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

/// AIR 2.8 and Metal 2.4 as Apple's file states them, two bytes a number.
#[test]
fn the_version_tag_reads_as_apples() {
    let mut out = vec![0; overhead() + 64];
    let len = finish(&Stage::Pixel, 0, &mut out, 64).len;
    let tag = b"VERS\x08\x00\x02\x00\x08\x00\x02\x00\x04\x00";
    assert!(out[..len].windows(tag.len()).any(|bytes| bytes == tag));
}

/// The lengths in front of the metadata lists, read through the header's offsets.
#[test]
fn a_metadata_length_counts_its_own_four_bytes() {
    // Apple's file for a vertex function with attributes 0, 3 and 10 holds
    // the list in 43 bytes and the empty private one in 8.
    let attributes = 1 | 1 << 3 | 1 << 10;
    let mut out = vec![0; overhead() + 64];
    let len = finish(&Stage::Vertex, attributes, &mut out, 64).len;
    assert!(len <= out.len());
    let word = |at: usize| u32::from_le_bytes(out[at..at + 4].try_into().expect("a word"));
    // The low halves of the 64-bit offset and size of the two metadata parts.
    let [public, public_size] = [40, 48].map(word);
    let [private, private_size] = [56, 64].map(word);
    assert_eq!([public_size, private_size], [43, 8]);
    assert_eq!(word(public as usize), 43);
    assert_eq!(word(private as usize), 8);
}
