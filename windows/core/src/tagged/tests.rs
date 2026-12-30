//! Unit tests for the tagged fields: what each kind writes, and what a reader refuses.

use super::*;

/// The bytes of one field.
fn field(tag: u8, payload: &[u8]) -> Vec<u8> {
    let len = u32::try_from(payload.len()).expect("a test payload is short");
    let mut bytes = vec![tag];
    bytes.extend_from_slice(&len.to_le_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

fn written(write: impl FnOnce(&mut FieldWriter<'_>)) -> Vec<u8> {
    let mut bytes = Vec::new();
    write(&mut FieldWriter::new(&mut bytes));
    bytes
}

#[test]
fn a_scalar_is_its_tag_its_length_and_its_little_endian_bytes() {
    assert_eq!(
        written(|fields| {
            fields.scalar(1, 0xABu8, 0);
            fields.scalar(2, 0x1234u16, 0);
            fields.scalar(3, 0x1234_5678u32, 0);
            fields.scalar(4, 0x1122_3344_5566_7788u64, 0);
            fields.scalar(5, true, false);
        }),
        [
            field(1, &[0xAB]),
            field(2, &[0x34, 0x12]),
            field(3, &[0x78, 0x56, 0x34, 0x12]),
            field(4, &[0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11]),
            field(5, &[1]),
        ]
        .concat()
    );
}

#[test]
fn a_value_at_its_default_writes_nothing_and_reads_as_the_default() {
    let bytes = written(|fields| {
        fields.scalar(1, 7u8, 7);
        fields.nested(2, |fields| fields.scalar(1, 0u8, 0));
        fields.array(3, &[0u8; 4], |fields, tag, value| {
            fields.scalar(tag, *value, 0);
        });
    });
    assert!(bytes.is_empty(), "{bytes:?}");
    let read = FieldReader::read_all(&bytes, |fields| {
        Some((
            fields.scalar(1, 7u8)?,
            fields.nested(2, |fields| fields.scalar(1, 0u8))?,
            fields.array::<u8, 4>(3, 9, |fields, tag| fields.scalar(tag, 0))?,
        ))
    });
    assert_eq!(read, Some((7, 0, [0; 4])));
}

#[test]
fn a_required_field_is_written_at_any_value_and_missed_when_absent() {
    let bytes = written(|fields| fields.required(1, 0u8));
    assert_eq!(bytes, field(1, &[0]));
    let read = |bytes| FieldReader::read_all(bytes, |fields| fields.required::<u8>(1));
    assert_eq!(read(bytes.as_slice()), Some(0));
    assert_eq!(read(&[]), None);
}

#[test]
fn a_payload_is_written_even_when_empty() {
    let bytes = written(|fields| fields.payload(1, |_| {}));
    assert_eq!(bytes, field(1, &[]));
    let read = |bytes| FieldReader::read_all(bytes, |fields| fields.payload(1).map(<[u8]>::len));
    assert_eq!(read(bytes.as_slice()), Some(0));
    assert_eq!(read(&[]), None);
}

#[test]
fn an_array_writes_its_elements_under_their_index_and_can_grow() {
    let bytes = written(|fields| {
        fields.array(4, &[0u8, 5, 0, 6], |fields, tag, value| {
            fields.scalar(tag, *value, 0);
        });
    });
    assert_eq!(
        bytes,
        field(4, &[field(1, &[5]), field(3, &[6])].concat()),
        "elements at their default are left out"
    );
    let longer = FieldReader::read_all(&bytes, |fields| {
        fields.array::<u8, 6>(4, 0, |fields, tag| fields.scalar(tag, 0))
    });
    assert_eq!(longer, Some([0, 5, 0, 6, 0, 0]));
    let shorter = FieldReader::read_all(&bytes, |fields| {
        fields.array::<u8, 3>(4, 0, |fields, tag| fields.scalar(tag, 0))
    });
    assert_eq!(
        shorter, None,
        "an element past the end is a field left over"
    );
}

#[test]
fn a_list_reads_as_many_elements_as_were_written_up_to_its_limit() {
    let bytes = written(|fields| {
        fields.array(2, &[0u8, 8], |fields, tag, value| {
            fields.required(tag, *value);
        });
    });
    let read = |max| {
        FieldReader::read_all(&bytes, |fields| {
            fields.list(2, max, FieldReader::required::<u8>)
        })
    };
    assert_eq!(read(4), Some(vec![0, 8]));
    assert_eq!(read(2), Some(vec![0, 8]), "as many as the limit");
    assert_eq!(read(1), None, "one element more than the limit");
}

#[test]
fn a_reader_refuses_a_field_it_does_not_ask_for() {
    let read = |bytes: &[u8]| {
        FieldReader::read_all(bytes, |fields| {
            Some((fields.scalar(1, 0u8)?, fields.scalar(3, 0u8)?))
        })
    };
    let (one, two, three) = (field(1, &[1]), field(2, &[2]), field(3, &[3]));
    assert_eq!(read(&[one.clone(), three.clone()].concat()), Some((1, 3)));
    for (what, bytes) in [
        ("retired tag", [one.clone(), two, three.clone()].concat()),
        ("unknown tag", [one.clone(), field(9, &[9])].concat()),
        ("repeated tag", [one.clone(), one.clone()].concat()),
        ("wrong order", [three, one].concat()),
    ] {
        assert_eq!(read(&bytes), None, "{what}");
    }
}

#[test]
fn a_reader_refuses_a_payload_of_another_width_or_an_invalid_bool() {
    assert_eq!(
        FieldReader::read_all(&field(1, &[1, 0]), |fields| fields.scalar(1, 0u8)),
        None
    );
    assert_eq!(
        FieldReader::read_all(&field(1, &[1]), |fields| fields.scalar(1, 0u16)),
        None
    );
    assert_eq!(
        FieldReader::read_all(&field(1, &[2]), |fields| fields.scalar(1, false)),
        None
    );
}

#[test]
fn a_reader_refuses_every_truncation_of_a_record() {
    let bytes = field(1, &field(2, &[1, 2, 3, 4]));
    let read = |bytes| {
        FieldReader::read_all(bytes, |fields| {
            fields.nested(1, |fields| fields.required::<u32>(2))
        })
    };
    assert_eq!(read(bytes.as_slice()), Some(0x0403_0201));
    for len in 0..bytes.len() {
        assert_eq!(read(&bytes[..len]), None, "{len} bytes");
    }
    // Raw bytes have no width that would show the missing end.
    let bytes = field(1, &[1, 2, 3]);
    for len in 0..bytes.len() {
        let read = FieldReader::read_all(&bytes[..len], |fields| fields.payload(1));
        assert_eq!(read, None, "{len} bytes of a raw payload");
    }
}
