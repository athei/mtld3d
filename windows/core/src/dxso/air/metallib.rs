//! The metallib container around one bitcode module.
//!
//! The file is a header, a list with one function entry, that function's
//! public and private metadata, and the wrapped bitcode. Every size before
//! the bitcode follows from the vertex attributes alone, so a caller writes
//! the bitcode at [`bitcode_offset`] first and [`finish`] fills in the rest
//! around it without moving a byte.

use xxhash_rust::xxh3::xxh3_128;

use super::{
    super::{PS_ENTRY, VS_ENTRY},
    signature::Stage,
};

/// Bytes of the file header, which the function list follows.
const HEADER_BYTES: usize = 88;
/// Bytes of a tag's name and its 16-bit length.
const TAG_BYTES: usize = 6;
/// Bytes of the tag that closes a list, which has no length.
const END_BYTES: usize = 4;
/// Bytes of a list's 32-bit length.
const LENGTH_BYTES: usize = 4;
/// Bytes of the header in front of the bitcode magic.
const WRAPPER_BYTES: usize = 20;
/// Bytes of an entry name with its terminator.
const NAME_BYTES: usize = VS_ENTRY.len() + 1;
/// Bytes of the function entry: its length, six tags with a payload, and the end tag.
const ENTRY_BYTES: usize =
    LENGTH_BYTES + 6 * TAG_BYTES + NAME_BYTES + 1 + 32 + 8 + 24 + 8 + END_BYTES;
/// Type code of a `float4` attribute.
const FLOAT4: u8 = 6;
/// Bit of an attribute's index that marks it as used.
const ATTRIBUTE_ACTIVE: u16 = 0x8000;
/// Alignment of the wrapped bitcode's length.
const BITCODE_ALIGN: usize = 16;

const _: () = assert!(VS_ENTRY.len() == PS_ENTRY.len());

/// Where the bitcode of a module with these vertex attributes starts.
///
/// Bit `n` of `attributes` stands for attribute `n`.
#[must_use]
pub fn bitcode_offset(attributes: u32) -> usize {
    metadata_offset() + metadata_bytes(attributes) + LENGTH_BYTES + END_BYTES + WRAPPER_BYTES
}

/// Upper bound of the bytes a container adds to its bitcode.
#[must_use]
pub fn overhead() -> usize {
    bitcode_offset(u32::MAX) + BITCODE_ALIGN
}

/// What [`finish`] made of a buffer.
pub struct File {
    /// Bytes of the file.
    pub len: usize,
    /// The hash of the file, as its `HASH` tag holds it.
    pub hash: u128,
}

/// Write everything around the bitcode, which takes `len` bytes from [`bitcode_offset`].
///
/// Metal keys its on-disk cache of compiled shaders by the `HASH` tag and
/// never checks it against the content. Two functions with one tag therefore
/// share compiled code, and the second one draws with the first one's shader
/// in every later process too. So the tag is the 128-bit xxh3 of the whole
/// file, written with a zero tag: the entry with the stage and the name, the
/// attribute tags and the bitcode, each behind its length. A shorter hash, or
/// one over fewer parts, is not enough. The 32-byte field holds it twice.
#[must_use]
pub fn finish(stage: &Stage, attributes: u32, out: &mut [u8], len: usize) -> File {
    let start = bitcode_offset(attributes);
    let wrapped = (WRAPPER_BYTES + len).next_multiple_of(BITCODE_ALIGN);
    let total = start - WRAPPER_BYTES + wrapped;
    out[start + len..total].fill(0);

    let mut file = Cursor { out, at: 0 };
    file.bytes(b"MTLB\x01\x80\x02\x00\x09\x00\x00\x81\x1a\x00\x00\x00");
    file.size(total);
    file.size(HEADER_BYTES);
    file.size(ENTRY_BYTES);
    file.size(metadata_offset());
    file.size(metadata_bytes(attributes));
    file.size(metadata_offset() + metadata_bytes(attributes));
    file.size(LENGTH_BYTES + END_BYTES);
    file.size(start - WRAPPER_BYTES);
    file.size(wrapped);

    file.length(1);
    file.length(ENTRY_BYTES);
    file.tag(*b"NAME", NAME_BYTES);
    let (name, kind) = match stage {
        Stage::Vertex => (VS_ENTRY, 0),
        Stage::Pixel => (PS_ENTRY, 1),
    };
    file.bytes(name.as_bytes());
    file.bytes(&[0]);
    file.tag(*b"TYPE", 1);
    file.bytes(&[kind]);
    file.tag(*b"HASH", 32);
    let tag = file.at;
    file.bytes(&[0; 32]);
    file.tag(*b"MDSZ", 8);
    file.size(wrapped);
    file.tag(*b"OFFT", 24);
    file.bytes(&[0; 24]);
    file.tag(*b"VERS", 8);
    file.bytes(&[2, 0, 8, 0, 2, 0, 4, 0]);
    file.bytes(b"ENDTENDT");

    file.length(metadata_bytes(attributes) - LENGTH_BYTES);
    if attributes != 0 {
        attribute_tags(&mut file, attributes);
    }
    file.bytes(b"ENDT");
    file.length(END_BYTES);
    file.bytes(b"ENDT");

    file.bytes(&0x0B17_C0DE_u32.to_le_bytes());
    file.length(0);
    file.length(WRAPPER_BYTES);
    file.length(len);
    file.bytes(&u32::MAX.to_le_bytes());
    debug_assert_eq!(file.at, start);

    let hash = xxh3_128(&out[..total]);
    let halves = &mut out[tag..tag + 32];
    halves[..16].copy_from_slice(&hash.to_le_bytes());
    halves[16..].copy_from_slice(&hash.to_le_bytes());
    File { len: total, hash }
}

/// Where the public metadata starts: past the function list and its end tag.
const fn metadata_offset() -> usize {
    HEADER_BYTES + LENGTH_BYTES + ENTRY_BYTES + END_BYTES
}

/// Bytes of the public metadata, its length included.
fn metadata_bytes(attributes: u32) -> usize {
    LENGTH_BYTES
        + END_BYTES
        + payloads(attributes).map_or(0, |(names, types)| 2 * TAG_BYTES + names + types)
}

/// Payload bytes of the attribute name and type tags; `None` without attributes.
///
/// Metal refuses a function whose attribute tags hold an empty list.
fn payloads(attributes: u32) -> Option<(usize, usize)> {
    let count = attributes.count_ones() as usize;
    let two_digits = (attributes >> 10).count_ones() as usize;
    // Per name a `v`, one or two digits, the terminator and the index.
    (count != 0).then_some((2 + 5 * count + two_digits, 2 + count))
}

/// Write the names `v<n>` and the types of the attributes.
fn attribute_tags(file: &mut Cursor<'_>, attributes: u32) {
    let Some((names, types)) = payloads(attributes) else {
        return;
    };
    let count = attributes.count_ones().to_le_bytes();
    file.tag(*b"VATT", names);
    file.bytes(&count[..2]);
    for index in (0_u16..32).filter(|index| attributes & (1 << index) != 0) {
        let [low, _] = index.to_le_bytes();
        file.bytes(b"v");
        if low >= 10 {
            file.bytes(&[b'0' + low / 10]);
        }
        file.bytes(&[b'0' + low % 10, 0]);
        file.bytes(&(index | ATTRIBUTE_ACTIVE).to_le_bytes());
    }
    file.tag(*b"VATY", types);
    file.bytes(&count[..2]);
    for _ in 0..attributes.count_ones() {
        file.bytes(&[FLOAT4]);
    }
}

/// Writes the parts of the file in order.
struct Cursor<'a> {
    out: &'a mut [u8],
    at: usize,
}

impl Cursor<'_> {
    fn bytes(&mut self, bytes: &[u8]) {
        let end = self.at + bytes.len();
        self.out[self.at..end].copy_from_slice(bytes);
        self.at = end;
    }

    /// A 64-bit size or offset.
    fn size(&mut self, value: usize) {
        self.bytes(&(value as u64).to_le_bytes());
    }

    /// A 32-bit count or length.
    fn length(&mut self, value: usize) {
        self.bytes(&(value as u64).to_le_bytes()[..4]);
    }

    fn tag(&mut self, name: [u8; 4], payload: usize) {
        self.bytes(&name);
        self.bytes(&(payload as u64).to_le_bytes()[..2]);
    }
}

#[cfg(test)]
mod tests;
