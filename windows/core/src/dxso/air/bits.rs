//! The LLVM bitstream: bit fields, variable-width integers, blocks and records.
//!
//! [`BitWriter`] fills a byte slice from a 64-bit accumulator, one whole store
//! at a time. Every method is `const`, so the same code builds the constant
//! module parts at compile time and the rest of a module at run time. A write
//! past the end of the slice panics; callers size the slice first.

/// Abbreviation id of `END_BLOCK` in every block.
const END_BLOCK: u64 = 0;
/// Abbreviation id of `ENTER_SUBBLOCK` in every block.
const ENTER_SUBBLOCK: u64 = 1;
/// Abbreviation id of `DEFINE_ABBREV` in every block.
const DEFINE_ABBREV: u64 = 2;
/// Abbreviation id of a record written without an abbreviation.
const UNABBREV_RECORD: u64 = 3;

/// Room a [`Draft`] has for one constant segment.
pub const DRAFT_BYTES: usize = 8192;

/// A length or position as the ids and operands of a bitstream hold it.
#[must_use]
pub const fn count(len: usize) -> u32 {
    let bytes = (len as u64).to_le_bytes();
    debug_assert!((len as u64) >> 32 == 0);
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// One operand of an abbreviation definition.
pub enum Operand {
    /// A value the definition holds, which records using it do not write.
    Literal(u64),
    /// A field of the given width.
    Fixed(u64),
    /// A variable-width integer with chunks of the given width.
    Vbr(u64),
    /// A counted list; the next operand is its element.
    Array,
    /// A counted, 32-bit aligned run of bytes.
    Blob,
}

/// A run of at most 64 bits, joined in a register before one push.
pub struct Packed {
    value: u64,
    bits: u32,
}

impl Packed {
    /// The low `bits` bits of `value`, whose higher bits are zero.
    #[must_use]
    pub const fn new(value: u64, bits: u32) -> Self {
        Self { value, bits }
    }

    /// `value` as a VBR6 integer, at most 42 bits.
    #[must_use]
    pub const fn vbr6(value: u32) -> Self {
        let value = value as u64;
        if value < 32 {
            return Self::new(value, 6);
        }
        if value < 1024 {
            return Self::new((value & 31) | 32 | ((value >> 5) << 6), 12);
        }
        let mut rest = value;
        let mut packed = Self::new(0, 0);
        while rest >= 32 {
            packed = packed.then(&Self::new((rest & 31) | 32, 6));
            rest >>= 5;
        }
        packed.then(&Self::new(rest, 6))
    }

    /// Whether `next` fits behind these bits.
    #[must_use]
    pub const fn has_room_for(&self, next: &Self) -> bool {
        self.bits < 64 && self.bits + next.bits <= 64
    }

    /// These bits followed by those of `next`; the sum stays within 64.
    #[must_use]
    pub const fn then(&self, next: &Self) -> Self {
        debug_assert!(self.has_room_for(next));
        Self::new(
            self.value | (next.value << self.bits),
            self.bits + next.bits,
        )
    }
}

/// An open block: where its word count goes and the width to return to.
pub struct Block {
    length_at: usize,
    outer_width: u32,
}

/// Where a writer stopped: its whole words, and the bits past them.
pub struct End {
    len: usize,
    tail: u64,
    tail_bits: u32,
    width: u32,
}

/// A segment under construction, in a buffer larger than its content.
pub struct Draft {
    bytes: [u8; DRAFT_BYTES],
    end: End,
}

impl Draft {
    /// The buffer a writer filled and where it stopped.
    #[must_use]
    pub const fn new(bytes: &[u8; DRAFT_BYTES], end: End) -> Self {
        Self { bytes: *bytes, end }
    }

    /// Bytes the finished segment stores.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end.len
    }

    /// The segment without the unused room; `N` is [`Draft::len`].
    #[must_use]
    pub const fn trim<const N: usize>(&self) -> Segment<N> {
        assert!(N == self.end.len);
        let mut bytes = [0; N];
        let mut at = 0;
        while at < N {
            bytes[at] = self.bytes[at];
            at += 1;
        }
        Segment {
            bytes,
            tail: self.end.tail,
            tail_bits: self.end.tail_bits,
            width: self.end.width,
        }
    }
}

/// A constant piece of a module that starts on a word and ends on any bit.
pub struct Segment<const N: usize> {
    bytes: [u8; N],
    tail: u64,
    tail_bits: u32,
    /// Width of an abbreviation id where the segment stops.
    width: u32,
}

/// Writes a bitstream into a byte slice.
pub struct BitWriter<'a> {
    out: &'a mut [u8],
    /// Bytes stored so far.
    len: usize,
    /// Bits not stored yet, from the low end.
    acc: u64,
    /// Count of bits in `acc`, always below 64.
    used: u32,
    /// Width of an abbreviation id in the current block.
    width: u32,
}

impl<'a> BitWriter<'a> {
    /// A writer at the start of `out`, outside every block.
    #[must_use]
    pub const fn new(out: &'a mut [u8]) -> Self {
        Self {
            out,
            len: 0,
            acc: 0,
            used: 0,
            width: 2,
        }
    }

    /// A writer for the content of a block whose abbreviation ids take `width` bits.
    #[must_use]
    pub const fn inside(out: &'a mut [u8], width: u32) -> Self {
        let mut writer = Self::new(out);
        writer.width = width;
        writer
    }

    /// Append the low `bits` bits of `value`, whose higher bits are zero.
    pub const fn push(&mut self, value: u64, bits: u32) {
        debug_assert!(bits <= 64 && (bits == 64 || value >> bits == 0));
        self.acc |= value << self.used;
        let total = self.used + bits;
        if total < 64 {
            self.used = total;
            return;
        }
        self.store(self.acc.to_le_bytes());
        // Two shifts, since `used` is zero when a whole word was pushed.
        self.acc = (value >> 1) >> (63 - self.used);
        self.used = total - 64;
    }

    /// Append a packed run of bits.
    pub const fn push_packed(&mut self, packed: &Packed) {
        self.push(packed.value, packed.bits);
    }

    /// Append `value` as a variable-width integer with chunks of `width` bits.
    pub const fn vbr(&mut self, value: u64, width: u32) {
        let more = 1 << (width - 1);
        let mut rest = value;
        while rest >= more {
            self.push((rest & (more - 1)) | more, width);
            rest >>= width - 1;
        }
        self.push(rest, width);
    }

    /// Append an abbreviation id at the current block's width.
    pub const fn abbreviation(&mut self, id: u64) {
        self.push(id, self.width);
    }

    /// Fill with zero bits up to the next 32-bit boundary.
    pub const fn align32(&mut self) {
        let bytes = self.acc.to_le_bytes();
        if self.used > 32 {
            self.store(bytes);
        } else if self.used > 0 {
            self.store([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        self.acc = 0;
        self.used = 0;
    }

    /// Bytes stored; the whole position on a 32-bit boundary.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.len
    }

    /// Append bytes on a 32-bit boundary and fill up to the next one.
    pub const fn bytes(&mut self, bytes: &[u8]) {
        self.align32();
        let (_, rest) = self.out.split_at_mut(self.len);
        let (to, _) = rest.split_at_mut(bytes.len());
        to.copy_from_slice(bytes);
        self.len += bytes.len();
        while !self.len.is_multiple_of(4) {
            self.store([0]);
        }
    }

    /// Append a constant segment on a 32-bit boundary.
    pub const fn copy<const N: usize>(&mut self, segment: &Segment<N>) {
        debug_assert!(self.used == 0);
        self.store(segment.bytes);
        self.acc = segment.tail;
        self.used = segment.tail_bits;
        self.width = segment.width;
    }

    /// Open block `id`, whose abbreviation ids take `width` bits.
    pub const fn enter_block(&mut self, id: u64, width: u32) -> Block {
        self.abbreviation(ENTER_SUBBLOCK);
        self.vbr(id, 8);
        self.vbr(width as u64, 4);
        self.align32();
        let block = Block {
            length_at: self.len,
            outer_width: self.width,
        };
        self.store([0; 4]);
        self.width = width;
        block
    }

    /// Close `block` and write its word count.
    pub const fn end_block(&mut self, block: &Block) {
        self.abbreviation(END_BLOCK);
        self.align32();
        let words = (self.len - block.length_at - 4) / 4;
        let bytes = words.to_le_bytes();
        self.patch(block.length_at, [bytes[0], bytes[1], bytes[2], bytes[3]]);
        self.width = block.outer_width;
    }

    /// Append a record without an abbreviation.
    pub const fn record(&mut self, code: u64, operands: &[u64]) {
        self.begin_record(code, operands.len());
        let mut at = 0;
        while at < operands.len() {
            self.vbr(operands[at], 6);
            at += 1;
        }
    }

    /// Append the head of an unabbreviated record; `count` VBR6 operands follow.
    pub const fn begin_record(&mut self, code: u64, count: usize) {
        self.abbreviation(UNABBREV_RECORD);
        self.vbr(code, 6);
        self.vbr(count as u64, 6);
    }

    /// Append an abbreviation definition.
    pub const fn define_abbreviation(&mut self, operands: &[Operand]) {
        self.begin_abbreviation(operands.len());
        self.operands(operands);
    }

    /// Append the head of an abbreviation definition; `count` operands follow.
    pub const fn begin_abbreviation(&mut self, count: usize) {
        self.abbreviation(DEFINE_ABBREV);
        self.vbr(count as u64, 5);
    }

    /// Append operands of an abbreviation definition.
    pub const fn operands(&mut self, operands: &[Operand]) {
        let mut at = 0;
        while at < operands.len() {
            match operands[at] {
                Operand::Literal(value) => {
                    self.push(1, 1);
                    self.vbr(value, 8);
                }
                Operand::Fixed(width) => {
                    self.push(1 << 1, 4);
                    self.vbr(width, 5);
                }
                Operand::Vbr(width) => {
                    self.push(2 << 1, 4);
                    self.vbr(width, 5);
                }
                Operand::Array => self.push(3 << 1, 4),
                Operand::Blob => self.push(5 << 1, 4),
            }
            at += 1;
        }
    }

    /// Replace four stored bytes at `at`.
    pub const fn patch(&mut self, at: usize, bytes: [u8; 4]) {
        let (_, rest) = self.out.split_at_mut(at);
        let (to, _) = rest.split_at_mut(4);
        to.copy_from_slice(&bytes);
    }

    /// Stop on any bit; only whole 32-bit words count as stored.
    #[must_use]
    pub const fn finish(mut self) -> End {
        if self.used >= 32 {
            let bytes = self.acc.to_le_bytes();
            self.store([bytes[0], bytes[1], bytes[2], bytes[3]]);
            self.acc >>= 32;
            self.used -= 32;
        }
        End {
            len: self.len,
            tail: self.acc,
            tail_bits: self.used,
            width: self.width,
        }
    }

    /// Store bytes at the end; the accumulator is the caller's concern.
    const fn store<const N: usize>(&mut self, bytes: [u8; N]) {
        let (_, rest) = self.out.split_at_mut(self.len);
        let (to, _) = rest.split_at_mut(N);
        to.copy_from_slice(&bytes);
        self.len += N;
    }
}

#[cfg(test)]
mod tests;
