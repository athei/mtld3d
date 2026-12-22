use super::*;

/// Offsets inside the synthetic image.
const NT: usize = 0x40;
const DESCRIPTORS: usize = 0x200;
const SHARED_TABLE: usize = 0x300;
const NAME_TABLE: usize = 0x340;
const ADDRESS_TABLE: usize = 0x380;
const DLL_NAME: usize = 0x3c0;
const FIRST_NAME: usize = 0x3e0;
const SECOND_NAME: usize = 0x400;
const IMAGE_SIZE: usize = 0x440;

/// What the loader leaves in a resolved thunk: an address far outside the image.
const RESOLVED: usize = 0x7fff_0000_0000;

fn put(image: &mut [u8], at: usize, bytes: &[u8]) {
    image[at..at + bytes.len()].copy_from_slice(bytes);
}

fn put_rva(image: &mut [u8], at: usize, rva: usize) {
    let rva = u32::try_from(rva).expect("offset inside the synthetic image");
    put(image, at, &rva.to_le_bytes());
}

fn put_descriptor(image: &mut [u8], index: usize, names: usize, addresses: usize) {
    let at = DESCRIPTORS + index * IMPORT_DESCRIPTOR_SIZE;
    put_rva(image, at, names);
    put_rva(image, at + 12, DLL_NAME);
    put_rva(image, at + 16, addresses);
}

/// A mapped PE32+ image that imports from `USER32.dll`.
///
/// The first descriptor shares one array between names and addresses, already
/// resolved. The second, when `separate` is set, imports `Second` through a
/// name table of its own.
fn image(separate: bool) -> Vec<u8> {
    let mut image = vec![0; IMAGE_SIZE];
    put(&mut image, 0, b"MZ");
    put_rva(&mut image, E_LFANEW_OFFSET, NT);
    put(&mut image, NT, b"PE\0\0");
    let optional = NT + 4 + FILE_HEADER_SIZE;
    put(&mut image, optional, &PE32PLUS_MAGIC.to_le_bytes());
    put_rva(
        &mut image,
        optional + PE32PLUS_DATA_DIRECTORY_OFFSET + IMPORT_DIRECTORY * 8,
        DESCRIPTORS,
    );
    put(&mut image, DLL_NAME, b"USER32.dll\0");
    put(&mut image, FIRST_NAME + 2, b"First\0");
    put(&mut image, SECOND_NAME + 2, b"Second\0");
    put_descriptor(&mut image, 0, SHARED_TABLE, SHARED_TABLE);
    put(&mut image, SHARED_TABLE, &RESOLVED.to_le_bytes());
    if separate {
        put_descriptor(&mut image, 1, NAME_TABLE, ADDRESS_TABLE);
        put(&mut image, NAME_TABLE, &SECOND_NAME.to_le_bytes());
        put(&mut image, ADDRESS_TABLE, &RESOLVED.to_le_bytes());
    }
    image
}

fn slot_offset(image: &[u8], dll: Option<&[u8]>, func: &[u8]) -> Option<usize> {
    // SAFETY: `image` is laid out as a mapped PE image and outlives the value.
    let mapped = unsafe { MappedImage::new(image.as_ptr()) };
    mapped
        .import_slot(dll, func)
        .map(|slot| slot.addr() - image.as_ptr().addr())
}

#[test]
fn a_descriptor_without_a_name_table_of_its_own_is_skipped() {
    let mut image = image(false);
    put_descriptor(&mut image, 1, 0, ADDRESS_TABLE);
    put(&mut image, ADDRESS_TABLE, &RESOLVED.to_le_bytes());
    assert_eq!(slot_offset(&image, Some(b"user32.dll"), b"First"), None);
    assert_eq!(slot_offset(&image, None, b"First"), None);
}

#[test]
fn the_search_goes_on_past_a_shared_table() {
    let image = image(true);
    assert_eq!(
        slot_offset(&image, Some(b"user32.dll"), b"Second"),
        Some(ADDRESS_TABLE)
    );
    assert_eq!(slot_offset(&image, None, b"Second"), Some(ADDRESS_TABLE));
}
