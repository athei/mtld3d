//! Reads the bitcode back out of a metallib, abbreviations included.

use std::collections::BTreeMap;

/// One record of the bitstream.
#[derive(Debug)]
pub struct Record {
    /// Id of the block that holds it.
    pub block: u64,
    pub code: u64,
    pub operands: Vec<u64>,
    pub blob: Vec<u8>,
}

/// One operand of an abbreviation.
#[derive(Clone, Copy)]
enum Operand {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Array,
    Blob,
}

struct Reader<'a> {
    bytes: &'a [u8],
    /// Position in bits.
    at: usize,
    records: Vec<Record>,
    /// Abbreviations the block info gives each block.
    shared: BTreeMap<u64, Vec<Vec<Operand>>>,
}

/// The records of the module in `metallib`, in order.
pub fn read(metallib: &[u8]) -> Vec<Record> {
    let start = metallib
        .windows(4)
        .position(|magic| magic == b"BC\xC0\xDE")
        .expect("bitcode magic");
    let wrapper = &metallib[start - 20..start];
    assert_eq!(wrapper[..4], 0x0B17_C0DE_u32.to_le_bytes());
    let len = u32::from_le_bytes(wrapper[12..16].try_into().expect("a word"));
    let mut reader = Reader {
        bytes: &metallib[start..start + len as usize],
        at: 32,
        records: Vec::new(),
        shared: BTreeMap::new(),
    };
    while reader.at < reader.bytes.len() * 8 {
        assert_eq!(reader.fixed(2), 1, "only blocks at the top level");
        reader.block();
    }
    reader.records
}

/// The names of the functions a module declares or defines, in order.
pub fn functions(records: &[Record]) -> Vec<String> {
    let names = &records.last().expect("a string table").blob;
    records
        .iter()
        .filter(|record| record.block == 8 && record.code == 8)
        .map(|record| {
            let [start, len] = [0, 1].map(|at| usize::try_from(record.operands[at]).expect("size"));
            String::from_utf8(names[start..start + len].to_vec()).expect("a name")
        })
        .collect()
}

/// Number of instructions with a record code.
pub fn count(records: &[Record], code: u64) -> usize {
    records
        .iter()
        .filter(|record| record.block == 12 && record.code == code)
        .count()
}

impl Reader<'_> {
    fn fixed(&mut self, bits: u32) -> u64 {
        let mut value = 0;
        for bit in 0..bits {
            let byte = self.bytes[self.at / 8];
            value |= u64::from(byte >> (self.at % 8) & 1) << bit;
            self.at += 1;
        }
        value
    }

    fn vbr(&mut self, bits: u32) -> u64 {
        let more = 1 << (bits - 1);
        let mut value = 0;
        let mut shift = 0;
        loop {
            let chunk = self.fixed(bits);
            value |= (chunk & (more - 1)) << shift;
            shift += bits - 1;
            if chunk & more == 0 {
                return value;
            }
        }
    }

    fn align(&mut self) {
        self.at = self.at.next_multiple_of(32);
    }

    /// Read a block whose entry abbreviation is consumed already.
    fn block(&mut self) {
        let id = self.vbr(8);
        let width = u32::try_from(self.vbr(4)).expect("a width");
        self.align();
        let words = usize::try_from(self.fixed(32)).expect("a length");
        let end = self.at + words * 32;
        let mut abbreviations = self.shared.get(&id).cloned().unwrap_or_default();
        let mut described = None;
        loop {
            match self.fixed(width) {
                0 => break,
                1 => self.block(),
                2 => {
                    let abbreviation = self.abbreviation();
                    match described {
                        Some(block) if id == 0 => {
                            self.shared.entry(block).or_default().push(abbreviation);
                        }
                        _ => abbreviations.push(abbreviation),
                    }
                }
                3 => {
                    let code = self.vbr(6);
                    let len = self.vbr(6);
                    let operands: Vec<_> = (0..len).map(|_| self.vbr(6)).collect();
                    if id == 0 && code == 1 {
                        described = Some(operands[0]);
                    }
                    self.records.push(Record {
                        block: id,
                        code,
                        operands,
                        blob: Vec::new(),
                    });
                }
                abbreviation => {
                    let at = usize::try_from(abbreviation).expect("an id") - 4;
                    let abbreviation = abbreviations[at].clone();
                    self.record(id, &abbreviation);
                }
            }
        }
        self.align();
        assert_eq!(self.at, end, "block {id} has another length");
    }

    fn abbreviation(&mut self) -> Vec<Operand> {
        let len = self.vbr(5);
        (0..len)
            .map(|_| {
                if self.fixed(1) == 1 {
                    return Operand::Literal(self.vbr(8));
                }
                let encoding = self.fixed(3);
                match encoding {
                    1 | 2 => {
                        let width = u32::try_from(self.vbr(5)).expect("a width");
                        if encoding == 1 {
                            Operand::Fixed(width)
                        } else {
                            Operand::Vbr(width)
                        }
                    }
                    3 => Operand::Array,
                    5 => Operand::Blob,
                    _ => panic!("encoding {encoding} is not in use"),
                }
            })
            .collect()
    }

    fn scalar(&mut self, operand: Operand) -> u64 {
        match operand {
            Operand::Literal(value) => value,
            Operand::Fixed(width) => self.fixed(width),
            Operand::Vbr(width) => self.vbr(width),
            Operand::Array | Operand::Blob => panic!("a list is no scalar"),
        }
    }

    fn record(&mut self, block: u64, abbreviation: &[Operand]) {
        let mut values = Vec::new();
        let mut blob = Vec::new();
        let mut operands = abbreviation.iter();
        while let Some(&operand) = operands.next() {
            match operand {
                Operand::Array => {
                    let len = self.vbr(6);
                    let element = *operands.next().expect("an element");
                    for _ in 0..len {
                        let value = self.scalar(element);
                        values.push(value);
                    }
                }
                Operand::Blob => {
                    let len = usize::try_from(self.vbr(6)).expect("a length");
                    self.align();
                    blob = self.bytes[self.at / 8..][..len].to_vec();
                    self.at += len * 8;
                    self.align();
                }
                _ => {
                    let value = self.scalar(operand);
                    values.push(value);
                }
            }
        }
        self.records.push(Record {
            block,
            code: values.remove(0),
            operands: values,
            blob,
        });
    }
}
