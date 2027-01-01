//! Writes the bytecode of the tests.

use std::ops::Range;

use crate::dxso::{DeclUsage, DxsoProgram, TextureType, parse};

pub const NOP: u32 = 0;
pub const MOV: u32 = 1;
pub const ADD: u32 = 2;
pub const SUB: u32 = 3;
pub const MAD: u32 = 4;
pub const MUL: u32 = 5;
pub const RCP: u32 = 6;
pub const RSQ: u32 = 7;
pub const DP3: u32 = 8;
pub const DP4: u32 = 9;
pub const MIN: u32 = 10;
pub const MAX: u32 = 11;
pub const SLT: u32 = 12;
pub const SGE: u32 = 13;
pub const EXP: u32 = 14;
pub const LOG: u32 = 15;
pub const LIT: u32 = 16;
pub const DST: u32 = 17;
pub const LRP: u32 = 18;
pub const FRC: u32 = 19;
pub const M4X4: u32 = 20;
pub const M4X3: u32 = 21;
pub const M3X4: u32 = 22;
pub const M3X3: u32 = 23;
pub const M3X2: u32 = 24;
pub const CALL: u32 = 25;
pub const CALLNZ: u32 = 26;
pub const LOOP: u32 = 27;
pub const RET: u32 = 28;
pub const ENDLOOP: u32 = 29;
pub const LABEL: u32 = 30;
pub const DCL: u32 = 31;
pub const POW: u32 = 32;
pub const CRS: u32 = 33;
pub const SGN: u32 = 34;
pub const ABS: u32 = 35;
pub const NRM: u32 = 36;
pub const SINCOS: u32 = 37;
pub const REP: u32 = 38;
pub const ENDREP: u32 = 39;
pub const IF: u32 = 40;
pub const IFC: u32 = 41;
pub const ELSE: u32 = 42;
pub const ENDIF: u32 = 43;
pub const BREAK: u32 = 44;
pub const BREAKC: u32 = 45;
pub const MOVA: u32 = 46;
pub const DEFB: u32 = 47;
pub const DEFI: u32 = 48;
pub const TEXCOORD: u32 = 64;
pub const TEXKILL: u32 = 65;
pub const TEXLD: u32 = 66;
pub const TEXBEM: u32 = 67;
pub const TEXBEML: u32 = 68;
pub const TEXREG2AR: u32 = 69;
pub const TEXREG2GB: u32 = 70;
pub const TEXM3X2PAD: u32 = 71;
pub const TEXM3X2TEX: u32 = 72;
pub const TEXM3X3PAD: u32 = 73;
pub const TEXM3X3TEX: u32 = 74;
pub const TEXM3X3SPEC: u32 = 76;
pub const TEXM3X3VSPEC: u32 = 77;
pub const EXPP: u32 = 78;
pub const LOGP: u32 = 79;
pub const CND: u32 = 80;
pub const DEF: u32 = 81;
pub const TEXREG2RGB: u32 = 82;
pub const TEXDP3TEX: u32 = 83;
pub const TEXM3X2DEPTH: u32 = 84;
pub const TEXDP3: u32 = 85;
pub const TEXM3X3: u32 = 86;
pub const TEXDEPTH: u32 = 87;
pub const CMP: u32 = 88;
pub const BEM: u32 = 89;
pub const DP2ADD: u32 = 90;
pub const DSX: u32 = 91;
pub const DSY: u32 = 92;
pub const TEXLDD: u32 = 93;
pub const SETP: u32 = 94;
pub const TEXLDL: u32 = 95;
pub const BREAKP: u32 = 96;
pub const PHASE: u32 = 0xFFFD;

/// What `ifc`, `breakc` and `setp` compare for, as bits 16 to 23 of their token.
pub const GREATER: u32 = 1 << 16;
pub const EQUAL: u32 = 2 << 16;
pub const GREATER_EQUAL: u32 = 3 << 16;
pub const LESS: u32 = 4 << 16;
pub const NOT_EQUAL: u32 = 5 << 16;
pub const LESS_EQUAL: u32 = 6 << 16;
/// The number of the source modifier that negates a condition.
pub const NOT: u32 = 13;
/// Controls of an instruction, in bits 16 to 23 of its token.
pub const PROJECTED: u32 = 1 << 16;
pub const BIASED: u32 = 2 << 16;
/// The bit of the second instruction of a pair.
pub const PAIRED: u32 = 1 << 30;
/// The bit of an instruction with a predicate.
const PREDICATED: u32 = 1 << 28;

/// The bit every operand token has.
const OPERAND: u32 = 1 << 31;
const RELATIVE: u32 = 1 << 13;
const IDENTITY: u32 = 0xE4 << 16;
const ALL_LANES: u32 = 0xF << 16;
const MODIFIER: u32 = 0xF << 24;
/// Which lane each lane of a source reads.
const SWIZZLE: u32 = 0xFF << 16;
/// The kind of a register, above and below the swizzle and the modifier.
const KIND: u32 = 0x7000_1800;
const INDEX: u32 = 0x7FF;

/// A register: the bits an operand token names it with.
// Copy: one token, named by several operands of a test.
#[derive(Clone, Copy)]
pub struct Reg(u32);

const fn reg(kind: u32, index: u32) -> Reg {
    Reg(OPERAND | ((kind & 7) << 28) | ((kind >> 3) << 11) | index)
}

pub const fn r(index: u32) -> Reg {
    reg(0, index)
}
pub const fn v(index: u32) -> Reg {
    reg(1, index)
}
/// A float constant; from `c2048` on each 2048 have a register type of their own.
pub const fn c(index: u32) -> Reg {
    match index / 2048 {
        0 => reg(2, index),
        file => reg(10 + file, index % 2048),
    }
}
/// The address register, or in a pixel shader texture coordinate `index`.
pub const fn a(index: u32) -> Reg {
    reg(3, index)
}
/// The position, the fog factor and the point size of `vs_2_0`.
pub const fn raster(index: u32) -> Reg {
    reg(4, index)
}
/// A colour of `vs_2_0`.
pub const fn od(index: u32) -> Reg {
    reg(5, index)
}
/// A texture coordinate of `vs_2_0`.
pub const fn ot(index: u32) -> Reg {
    reg(6, index)
}
pub const fn int(index: u32) -> Reg {
    reg(7, index)
}
pub const fn oc(index: u32) -> Reg {
    reg(8, index)
}
pub const ODEPTH: Reg = reg(9, 0);
pub const fn s(index: u32) -> Reg {
    reg(10, index)
}
/// An output of `vs_3_0`, by the number a texture coordinate of `vs_2_0` has.
pub const fn o(index: u32) -> Reg {
    reg(6, index)
}
pub const fn boolean(index: u32) -> Reg {
    reg(14, index)
}
pub const AL: Reg = reg(15, 0);
pub const VPOS: Reg = reg(17, 0);
pub const VFACE: Reg = reg(17, 1);
/// A subroutine.
pub const fn label(index: u32) -> Reg {
    reg(18, index)
}
pub const P0: Reg = reg(19, 0);

/// A destination operand and the token of its relative index.
// Copy: two tokens, used in several programs of a test.
#[derive(Clone, Copy)]
pub struct Dst(u32, Option<u32>);

/// A source operand and the token of its relative index.
// Copy: two tokens, used in several programs of a test.
#[derive(Clone, Copy)]
pub struct Src(u32, Option<u32>);

impl Reg {
    /// Write the lanes of `mask`.
    pub const fn write(self, mask: u32) -> Dst {
        Dst(self.0 | (mask << 16), None)
    }

    pub const fn all(self) -> Dst {
        Dst(self.0 | ALL_LANES, None)
    }

    pub const fn read(self) -> Src {
        Src(self.0 | IDENTITY, None)
    }

    pub const fn swizzle(self, [x, y, z, w]: [u32; 4]) -> Src {
        Src(self.0 | ((x | (y << 2) | (z << 4) | (w << 6)) << 16), None)
    }

    /// Lane `lane` in all four.
    pub const fn lane(self, lane: u32) -> Src {
        self.swizzle([lane; 4])
    }

    /// Lane `lane` of `index` plus this register.
    pub const fn relative(self, index: Self, lane: u32) -> Src {
        let Src(token, _) = self.read();
        let Src(index, _) = index.lane(lane);
        Src(token | RELATIVE, Some(index))
    }

    /// The loop counter plus this register; D3D9 allows the counter no swizzle.
    pub const fn counted(self) -> Src {
        let Src(token, _) = self.read();
        let Src(index, _) = AL.read();
        Src(token | RELATIVE, Some(index))
    }

    /// The first address lane plus this register, which model 1 does not name.
    pub const fn relative_in_model_1(self) -> Src {
        let Src(token, _) = self.read();
        Src(token | RELATIVE, None)
    }
}

impl Dst {
    /// Whether the operand names a register.
    pub const fn writes(self, Reg(register): Reg) -> bool {
        self.0 & (KIND | INDEX) == register & (KIND | INDEX)
    }

    pub const fn saturate(self) -> Self {
        Self(self.0 | (1 << 20), self.1)
    }

    /// `_pp`, a hint that fewer bits are enough.
    pub const fn partial(self) -> Self {
        Self(self.0 | (1 << 21), self.1)
    }

    /// `_centroid`, which moves an input only in a pixel with several samples.
    pub const fn centroid(self) -> Self {
        Self(self.0 | (1 << 22), self.1)
    }

    /// Multiply by a power of two, from its four bits.
    pub const fn shift(self, bits: u32) -> Self {
        Self(self.0 | (bits << 24), self.1)
    }

    /// The loop counter plus the register, which D3D9 allows for an output.
    pub const fn counted(self) -> Self {
        let Src(index, _) = AL.read();
        Self(self.0 | RELATIVE, Some(index))
    }

    /// Lane `lane` of `index` plus the register.
    pub const fn relative(self, index: Reg, lane: u32) -> Self {
        let Src(index, _) = index.lane(lane);
        Self(self.0 | RELATIVE, Some(index))
    }
}

impl Src {
    /// The same register with another swizzle.
    pub const fn swizzled(self, [x, y, z, w]: [u32; 4]) -> Self {
        let lanes = (x | (y << 2) | (z << 4) | (w << 6)) << 16;
        Self((self.0 & !(0xFF << 16)) | lanes, self.1)
    }

    /// Whether the operand names a register without a relative index.
    pub const fn reads(self, Reg(register): Reg) -> bool {
        self.0 & (KIND | INDEX) == register & (KIND | INDEX)
    }

    /// Whether the operand is a constant with four numbers, maybe a relative one.
    pub const fn is_constant(self) -> bool {
        let Reg(constant) = c(0);
        self.0 & KIND == constant & KIND
    }

    /// Apply a source modifier by its number.
    pub const fn modifier(self, number: u32) -> Self {
        Self(self.0 | (number << 24), self.1)
    }

    pub const fn negated(self) -> Self {
        self.modifier(1)
    }

    /// The operand without its source modifier.
    pub const fn unmodified(self) -> Self {
        Self(self.0 & !MODIFIER, self.1)
    }

    pub const fn is_modified(self) -> bool {
        self.0 & MODIFIER != 0
    }
}

/// A shader under construction.
// Clone: tests continue one prologue in several ways.
#[derive(Clone)]
pub struct Program(Vec<u32>);

impl Program {
    /// `vs_1_1`, `vs_2_0` or `vs_3_0`.
    pub fn vertex(major: u32) -> Self {
        let minor = u32::from(major == 1);
        Self(vec![0xFFFE_0000 | (major << 8) | minor])
    }

    /// `vs_2_x`, which has predicates.
    pub fn vertex_2_x() -> Self {
        Self(vec![0xFFFE_0201])
    }

    pub fn pixel(major: u32) -> Self {
        Self(vec![0xFFFF_0000 | (major << 8)])
    }

    /// `ps_2_x`, whose tokens say version 2.1.
    pub fn pixel_2_x() -> Self {
        Self(vec![0xFFFF_0201])
    }

    /// `ps_1_0` to `ps_1_4`.
    pub fn pixel_1(minor: u32) -> Self {
        Self(vec![0xFFFF_0100 | minor])
    }

    /// `dcl_usage`, for the lanes `register` writes.
    pub fn declare(self, usage: DeclUsage, index: u32, Dst(register, _): Dst) -> Self {
        let usage = 0x8000_0000 | u32::from(usage as u8) | (index << 16);
        self.definition(DCL, &[usage, register])
    }

    /// Declare a register without a semantic, `vPos` or `vFace`.
    ///
    /// The position has only two lanes.
    pub fn declare_raster(self, register: Reg) -> Self {
        let Dst(position, _) = VPOS.all();
        let Dst(token, _) = register.all();
        let mask = if token == position { 0b0011 } else { 0b1111 };
        self.declare(DeclUsage::Position, 0, register.write(mask))
    }

    pub fn sampler(self, slot: u32, kind: TextureType) -> Self {
        let kind = match kind {
            TextureType::Unknown => 0,
            TextureType::Texture2D => 2,
            TextureType::TextureCube => 3,
            TextureType::Texture3D => 4,
        };
        let Dst(register, _) = s(slot).all();
        let kind = 0x8000_0000 | (kind << 27);
        self.definition(DCL, &[kind, register])
    }

    pub fn define(self, index: u32, value: [f32; 4]) -> Self {
        let Dst(register, _) = c(index).all();
        let [x, y, z, w] = value.map(f32::to_bits);
        self.definition(DEF, &[register, x, y, z, w])
    }

    pub fn define_int(self, index: u32, value: [i32; 4]) -> Self {
        let Dst(register, _) = int(index).all();
        let [x, y, z, w] = value.map(i32::cast_unsigned);
        self.definition(DEFI, &[register, x, y, z, w])
    }

    pub fn define_bool(self, index: u32, value: bool) -> Self {
        let Dst(register, _) = boolean(index).all();
        self.definition(DEFB, &[register, value.into()])
    }

    /// Add a declaration or a definition, whose operands are not all registers.
    ///
    /// D3D9 wants all of them ahead of the instructions, so it goes there.
    fn definition(mut self, opcode: u32, operands: &[u32]) -> Self {
        let is_definition =
            |range: &Range<usize>| matches!(self.0[range.start] & 0xFFFF, DCL | DEF | DEFI | DEFB);
        let ranges = self.ranges().into_iter();
        let last = ranges.take_while(is_definition).last();
        let at = last.map_or(1, |range| range.end);
        let token = opcode | self.length(operands.len());
        self.0.splice(
            at..at,
            std::iter::once(token).chain(operands.iter().copied()),
        );
        self
    }

    /// The bits of an instruction that say how long it is, which model 1 leaves out.
    fn length(&self, operands: usize) -> u32 {
        let count = if self.is_model_1() { 0 } else { operands };
        u32::try_from(count).expect("a short instruction") << 24
    }

    /// Add an instruction; `opcode` includes its control bits.
    pub fn op(self, opcode: u32, dst: Dst, sources: &[Src]) -> Self {
        let first: Vec<_> = std::iter::once(dst.0).chain(dst.1).collect();
        self.instruction(opcode, &first, sources)
    }

    /// Add an instruction that reads copies of its constants and inputs.
    ///
    /// D3D9 lets an instruction read one constant and one input, however often,
    /// and any temporaries. The copies are in the temporaries from `first` on.
    pub fn op_on_copies(self, first: u32, opcode: u32, dst: Dst, sources: &[Src]) -> Self {
        let rows = match opcode {
            M4X4 | M3X4 => 4,
            M4X3 | M3X3 => 3,
            M3X2 => 2,
            _ => 1,
        };
        let mut program = self;
        let mut next = first;
        let mut copies = Vec::new();
        for (at, &source) in sources.iter().enumerate() {
            let Src(token, index) = source;
            let form = token & (SWIZZLE | MODIFIER);
            let Src(plain, _) = Reg(token & !(SWIZZLE | MODIFIER)).read();
            let is_copied =
                index.is_none() && [v(0), c(0)].iter().any(|of| of.0 & KIND == token & KIND);
            if !is_copied {
                copies.push(source);
                continue;
            }
            copies.push(Src(r(next).0 | form, None));
            for row in 0..if at == 1 { rows } else { 1 } {
                program = program.op(MOV, r(next).all(), &[Src(plain + row, None)]);
                next += 1;
            }
        }
        program.op(opcode, dst, &copies)
    }

    /// Add an instruction that runs in the lanes where `predicate` holds.
    pub fn op_if(self, predicate: Src, opcode: u32, dst: Dst, sources: &[Src]) -> Self {
        let Src(token, index) = predicate;
        let first: Vec<_> = std::iter::once(dst.0)
            .chain(dst.1)
            .chain([token])
            .chain(index)
            .collect();
        self.instruction(opcode | PREDICATED, &first, sources)
    }

    /// Add an instruction without a destination.
    pub fn bare(self, opcode: u32, sources: &[Src]) -> Self {
        self.instruction(opcode, &[], sources)
    }

    /// Add the instructions of another program behind these.
    pub fn append(mut self, other: &Self) -> Self {
        self.0.extend(&other.0[1..]);
        self
    }

    const fn is_model_1(&self) -> bool {
        (self.0.as_slice()[0] >> 8) & 0xFF == 1
    }

    /// Where each instruction lies in the tokens.
    ///
    /// The instructions of model 1 do not say how long they are. There every
    /// token with the bit of an operand belongs to the one before, and a
    /// declaration or a definition has the length of its kind.
    fn ranges(&self) -> Vec<Range<usize>> {
        let mut next = 1;
        let ranges = std::iter::from_fn(|| {
            let token = *self.0.get(next)?;
            let start = next;
            let operands = self.0[start + 1..].iter();
            next += 1 + match token {
                DCL => 2,
                DEF => 5,
                _ if self.is_model_1() => {
                    operands.take_while(|&&token| token & OPERAND != 0).count()
                }
                _ => usize::try_from((token >> 24) & 0xF).expect("a length"),
            };
            Some(start..next)
        });
        ranges.collect()
    }

    /// The opcodes of a program, declarations among them.
    pub fn instructions(&self) -> Vec<u32> {
        let ranges = self.ranges().into_iter();
        ranges.map(|range| self.0[range.start] & 0xFFFF).collect()
    }

    /// Whether an instruction runs together with the one before.
    pub fn is_second_of_pair(&self, at: usize) -> bool {
        let range = self.ranges().into_iter().nth(at);
        range.is_some_and(|range| self.0[range.start] & PAIRED != 0)
    }

    /// The number of the first operand of an instruction, for a call that of its label.
    pub fn first_number(&self, at: usize) -> Option<u32> {
        let range = self.ranges().into_iter().nth(at)?;
        self.0[range].get(1).map(|operand| operand & INDEX)
    }

    /// The program without some of its [`Self::instructions`].
    pub fn without(&self, removed: &[usize]) -> Self {
        let ranges = self.ranges().into_iter().enumerate();
        let kept = ranges.filter(|(at, _)| !removed.contains(at));
        let kept = kept.flat_map(|(_, range)| self.0[range].iter().copied());
        Self(self.0[..1].iter().copied().chain(kept).collect())
    }

    fn instruction(mut self, opcode: u32, first: &[u32], sources: &[Src]) -> Self {
        let sources = sources
            .iter()
            .flat_map(|&Src(token, index)| std::iter::once(token).chain(index));
        let operands: Vec<_> = first.iter().copied().chain(sources).collect();
        self.0.push(opcode | self.length(operands.len()));
        self.0.extend(operands);
        self
    }

    pub fn tokens(&self) -> Vec<u32> {
        let mut tokens = self.0.clone();
        tokens.push(0x0000_FFFF);
        tokens
    }

    pub fn parse(&self) -> DxsoProgram {
        parse(&self.tokens()).expect("a valid program")
    }
}
