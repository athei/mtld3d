use super::*;

/// `Segment` source: one aligned word, then eight bits past it.
const DRAFT: Draft = {
    let mut bytes = [0; DRAFT_BYTES];
    let mut writer = BitWriter::new(&mut bytes);
    writer.push(0x1122_3344, 32);
    writer.push(0xAB, 8);
    let end = writer.finish();
    Draft::new(&bytes, end)
};

#[test]
fn vbr_splits_values_into_continued_chunks() {
    let mut out = [0_u8; 12];
    let mut writer = BitWriter::new(&mut out);
    writer.vbr(31, 6);
    writer.vbr(32, 6);
    writer.vbr(1 << 40, 6);
    writer.align32();
    assert_eq!(writer.position(), 12);
    assert_eq!(
        out,
        [
            0x1F, 0x18, 0x80, 0x20, 0x08, 0x82, 0x20, 0x08, 0x06, 0, 0, 0
        ]
    );
}

#[test]
fn packed_vbr6_equals_the_general_form() {
    for value in [0, 1, 31, 32, 1023, 1024, 32_767, 32_768, 0xF_FFFF, u32::MAX] {
        let mut general = [0_u8; 8];
        let mut writer = BitWriter::new(&mut general);
        writer.vbr(u64::from(value), 6);
        writer.align32();
        let mut packed = [0_u8; 8];
        let mut writer = BitWriter::new(&mut packed);
        writer.push_packed(&Packed::vbr6(value));
        writer.align32();
        assert_eq!(general, packed, "{value}");
    }
}

#[test]
fn nested_blocks_carry_their_word_counts() {
    let mut out = [0_u8; 24];
    let mut writer = BitWriter::new(&mut out);
    let outer = writer.enter_block(8, 3);
    let inner = writer.enter_block(17, 4);
    writer.record(2, &[]);
    writer.end_block(&inner);
    writer.end_block(&outer);
    assert_eq!(writer.position(), 24);
    assert_eq!(
        out,
        [
            0x21, 0x0C, 0, 0, 4, 0, 0, 0, 0x89, 0x20, 0, 0, 1, 0, 0, 0, 0x23, 0, 0, 0, 0, 0, 0, 0
        ]
    );
}

#[test]
fn a_push_across_the_accumulator_keeps_every_bit() {
    let mut out = [0_u8; 24];
    let mut writer = BitWriter::new(&mut out);
    writer.push(1, 1);
    writer.push(u64::MAX, 64);
    writer.push(0, 63);
    writer.push(u64::MAX, 64);
    assert_eq!(writer.position(), 24);
    assert_eq!(&out[..8], &[0xFF; 8]);
    assert_eq!(&out[8..16], &[1, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(&out[16..], &[0xFF; 8]);
}

#[test]
fn a_segment_resumes_at_its_last_bit() {
    static SEGMENT: Segment<{ DRAFT.len() }> = DRAFT.trim();
    let mut out = [0_u8; 8];
    let mut writer = BitWriter::new(&mut out);
    writer.copy(&SEGMENT);
    writer.push(0xCD, 8);
    writer.align32();
    assert_eq!(out, [0x44, 0x33, 0x22, 0x11, 0xAB, 0xCD, 0, 0]);
}
