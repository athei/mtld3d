//! The function under construction: flat records of single-assignment values.
//!
//! A value is the index of the record that produces it, constants and
//! arguments included. Records have a fixed size and live in one buffer, and
//! an equal constant is stored once, so building a function moves a few words
//! per operation. Everything is kept from one function to the next: after the
//! buffers have grown to the largest shader, building one allocates nothing.

use std::hash::Hasher;

use rustc_hash::FxHasher;

use super::{
    bits::count,
    signature::{Argument, Output, Stage},
    template::Ty,
};

/// Operand slot of a record that names no value.
pub const NONE: u32 = u32::MAX;
/// Position of the lane numbers 0 to 3, the `i64` constants every function starts with.
pub const LANE_NUMBERS: u32 = 0;
/// Position of the poison vectors a vector is built from, by [`poison_vector`].
const POISON_VECTORS: u32 = 4;
/// Position of the undefined result struct the outputs are put into.
pub const UNDEF_OUTPUTS: u32 = 7;
/// Position of the poison array the clip distances are put into.
pub const POISON_CLIP_DISTANCES: u32 = 8;

/// Slots a new sharing table has; a power of two.
const FIRST_SLOTS: usize = 1024;

/// A value of the function under construction.
// Copy: a record index, passed and stored by value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value(u32);

impl Value {
    /// Position of the record that produces the value.
    #[must_use]
    pub const fn count(self) -> u32 {
        self.0
    }
}

/// What a record does. The operand fields each uses are listed with it.
// Copy: a one-byte tag read out of a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Op {
    /// A scalar constant: bits in `a`.
    Constant,
    /// The zero of a vector type.
    Zero,
    /// An undefined value.
    Undef,
    /// A poison value.
    Poison,
    /// A vector of constants: a scalar constant per lane from `a`.
    ConstantVector,
    /// An argument: its position in `a`.
    Argument,
    /// A vector: a value per lane from `a`.
    Vector,
    /// An array of clip distances: `b` values from `a` in the operand list.
    ClipDistances,
    /// The end of the function, which returns the outputs.
    Return,
}

/// One record.
// Clone, Copy: the fixed leading records are copied into every new function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inst {
    pub op: Op,
    pub ty: Ty,
    pub aux: u16,
    pub args: [u32; 4],
}

impl Inst {
    /// A record without operands.
    const fn new(op: Op, ty: Ty) -> Self {
        Self::with(op, ty, 0, [NONE; 4])
    }

    const fn with(op: Op, ty: Ty, aux: u16, args: [u32; 4]) -> Self {
        Self { op, ty, aux, args }
    }

    const fn constant(ty: Ty, bits: u32) -> Self {
        Self::with(Op::Constant, ty, 0, [bits, NONE, NONE, NONE])
    }

    /// Whether the record is a constant, which a function lists ahead of its body.
    #[must_use]
    pub const fn is_constant(&self) -> bool {
        matches!(
            self.op,
            Op::Constant | Op::Zero | Op::Undef | Op::Poison | Op::ConstantVector
        )
    }

    fn hash(&self) -> u64 {
        let head = u32::from(self.op as u8)
            | (u32::from(self.ty as u8) << 8)
            | (u32::from(self.aux) << 16);
        let [a, b, c, d] = self.args;
        let mut hasher = FxHasher::default();
        hasher.write_u64(u64::from(head) | (u64::from(a) << 32));
        hasher.write_u64(u64::from(b) | (u64::from(c) << 32));
        hasher.write_u32(d);
        hasher.finish()
    }
}

/// The records every function starts with, at the positions named above.
const PRELUDE: [Inst; 9] = [
    Inst::constant(Ty::I64, 0),
    Inst::constant(Ty::I64, 1),
    Inst::constant(Ty::I64, 2),
    Inst::constant(Ty::I64, 3),
    Inst::new(Op::Poison, Ty::V2F32),
    Inst::new(Op::Poison, Ty::V3F32),
    Inst::new(Op::Poison, Ty::V4F32),
    Inst::new(Op::Undef, Ty::Outputs),
    Inst::new(Op::Poison, Ty::ClipDistances),
];

/// Lanes of a vector type and the type of one; `None` for any other type.
#[must_use]
pub const fn lanes(ty: Ty) -> Option<(usize, Ty)> {
    match ty {
        Ty::V2F32 => Some((2, Ty::F32)),
        Ty::V3F32 => Some((3, Ty::F32)),
        Ty::V4F32 => Some((4, Ty::F32)),
        _ => None,
    }
}

/// Position of the poison value a vector of type `ty` starts from.
#[must_use]
pub const fn poison_vector(ty: Ty) -> u32 {
    let at = match ty {
        Ty::V2F32 => 0,
        Ty::V3F32 => 1,
        _ => 2,
    };
    POISON_VECTORS + at
}

/// Where a record was found or belongs.
enum Lookup {
    Found(u32),
    Free(usize),
}

/// A slot of the sharing table: a record, valid in one generation.
// Clone: `vec!` fills a new table by cloning one empty slot.
#[derive(Clone)]
struct Slot {
    generation: u32,
    index: u32,
}

/// Finds an equal record by open addressing over positions.
struct SharingTable {
    slots: Vec<Slot>,
    generation: u32,
    used: usize,
}

impl SharingTable {
    fn new() -> Self {
        Self {
            slots: vec![
                Slot {
                    generation: 0,
                    index: 0
                };
                FIRST_SLOTS
            ],
            generation: 0,
            used: 0,
        }
    }

    /// Empty the table by moving to the next generation.
    fn clear(&mut self) {
        self.used = 0;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            for slot in &mut self.slots {
                slot.generation = 0;
            }
            self.generation = 1;
        }
    }

    fn first_slot(&self, inst: &Inst) -> usize {
        let mask = self.slots.len() - 1;
        usize::try_from(inst.hash() & mask as u64).unwrap_or(0)
    }

    fn find(&self, insts: &[Inst], inst: &Inst) -> Lookup {
        let mask = self.slots.len() - 1;
        let mut at = self.first_slot(inst);
        loop {
            let slot = &self.slots[at];
            if slot.generation != self.generation {
                return Lookup::Free(at);
            }
            if insts[slot.index as usize] == *inst {
                return Lookup::Found(slot.index);
            }
            at = (at + 1) & mask;
        }
    }

    /// Fill the free slot `at`; the table stays at most half full.
    fn insert(&mut self, insts: &[Inst], at: usize, index: u32) {
        self.slots[at] = Slot {
            generation: self.generation,
            index,
        };
        self.used += 1;
        if self.used * 2 > self.slots.len() {
            self.grow(insts);
        }
    }

    #[cold]
    fn grow(&mut self, insts: &[Inst]) {
        let empty = Slot {
            generation: self.generation.wrapping_sub(1),
            index: 0,
        };
        let size = self.slots.len() * 2;
        let old = std::mem::replace(&mut self.slots, vec![empty; size]);
        for slot in old {
            if slot.generation == self.generation
                && let Lookup::Free(at) = self.find(insts, &insts[slot.index as usize])
            {
                self.slots[at] = slot;
            }
        }
    }
}

/// Builds one function.
///
/// Arguments come first, in the order of the signature. The function ends
/// with [`FunctionBuilder::ret`], after its outputs are set in the order of the
/// result struct.
pub struct FunctionBuilder {
    stage: Stage,
    insts: Vec<Inst>,
    /// Operands of the records with a variable number of them.
    operands: Vec<u32>,
    /// Positions of the constant records.
    constants: Vec<u32>,
    arguments: Vec<(Argument, u32)>,
    outputs: Vec<(Output, u32)>,
    /// Bit `n` stands for vertex attribute `n`.
    attributes: u32,
    /// Length of the clip distance array.
    clip_distances: u32,
    shared: SharingTable,
}

impl Default for FunctionBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl FunctionBuilder {
    /// An empty builder; [`FunctionBuilder::begin`] starts a function.
    #[must_use]
    pub fn new() -> Self {
        Self {
            stage: Stage::Vertex,
            insts: Vec::new(),
            operands: Vec::new(),
            constants: Vec::new(),
            arguments: Vec::new(),
            outputs: Vec::new(),
            attributes: 0,
            clip_distances: 0,
            shared: SharingTable::new(),
        }
    }

    /// Find the records the result needs, in one pass from the end.
    ///
    /// `numbers` gets one entry per record: zero for a record nothing needs.
    pub fn mark(&self, numbers: &mut Vec<u32>) {
        numbers.clear();
        numbers.resize(self.insts.len(), 0);
        for (at, inst) in self.insts.iter().enumerate().rev() {
            if inst.op == Op::Return {
                numbers[at] = 1;
            }
            if numbers[at] != 0 {
                self.mark_operands(inst, numbers);
            }
        }
    }

    /// Drop the last function and start one for `stage`.
    pub fn begin(&mut self, stage: Stage) {
        self.stage = stage;
        self.insts.clear();
        self.insts.extend_from_slice(&PRELUDE);
        self.operands.clear();
        self.constants.clear();
        self.constants.extend(0_u32..9);
        self.arguments.clear();
        self.outputs.clear();
        self.attributes = 0;
        self.clip_distances = 0;
        self.shared.clear();
    }

    /// The stage of the function.
    #[must_use]
    pub const fn stage(&self) -> &Stage {
        &self.stage
    }

    /// The records.
    #[must_use]
    pub const fn insts(&self) -> &[Inst] {
        self.insts.as_slice()
    }

    /// The operands the records list.
    #[must_use]
    pub const fn operands(&self) -> &[u32] {
        self.operands.as_slice()
    }

    /// The positions of the constant records.
    #[must_use]
    pub const fn constants(&self) -> &[u32] {
        self.constants.as_slice()
    }

    /// The arguments and the positions of their records.
    #[must_use]
    pub const fn arguments(&self) -> &[(Argument, u32)] {
        self.arguments.as_slice()
    }

    /// The outputs and the positions of their values.
    #[must_use]
    pub const fn outputs(&self) -> &[(Output, u32)] {
        self.outputs.as_slice()
    }

    /// The vertex attributes among the arguments, one bit each.
    #[must_use]
    pub const fn attributes(&self) -> u32 {
        self.attributes
    }

    /// The number of clip distances.
    #[must_use]
    pub const fn clip_distances(&self) -> u32 {
        self.clip_distances
    }

    /// Add an argument to the end of the signature.
    pub fn argument(&mut self, argument: Argument) -> Value {
        if let Argument::Attribute(location) = argument {
            self.attributes |= 1 << location;
        }
        let at = count(self.arguments.len());
        let value = self.push(Inst::with(
            Op::Argument,
            argument.ty(),
            0,
            [at, NONE, NONE, NONE],
        ));
        self.arguments.push((argument, value.0));
        value
    }

    /// Add an output to the end of the result struct.
    pub fn output(&mut self, output: Output, value: Value) {
        debug_assert_eq!(output.ty(), self.ty(value));
        self.outputs.push((output, value.0));
    }

    /// The type of a value.
    #[must_use]
    pub fn ty(&self, value: Value) -> Ty {
        self.insts[value.0 as usize].ty
    }

    /// A `float` constant.
    pub fn f32(&mut self, value: f32) -> Value {
        self.constant(Ty::F32, value.to_bits())
    }

    /// An `i32` constant.
    pub fn i32(&mut self, value: i32) -> Value {
        self.constant(Ty::I32, value.cast_unsigned())
    }

    /// A vector of two to four `float`s.
    pub fn vector(&mut self, parts: &[Value]) -> Value {
        let ty = match parts.len() {
            2 => Ty::V2F32,
            3 => Ty::V3F32,
            _ => Ty::V4F32,
        };
        let mut args = [NONE; 4];
        let mut is_constant = true;
        let mut bits = 0;
        for (arg, part) in args.iter_mut().zip(parts) {
            let inst = &self.insts[part.0 as usize];
            is_constant &= inst.op == Op::Constant;
            bits |= inst.args[0];
            *arg = part.0;
        }
        if !is_constant {
            return self.share(Inst::with(Op::Vector, ty, 0, args));
        }
        if bits == 0 {
            return self.share(Inst::new(Op::Zero, ty));
        }
        self.share(Inst::with(Op::ConstantVector, ty, 0, args))
    }

    /// The array of clip distances, one to six `float`s.
    pub fn clip_distance_array(&mut self, distances: &[Value]) -> Value {
        let start = count(self.operands.len());
        self.operands.extend(distances.iter().map(|value| value.0));
        self.clip_distances = count(distances.len());
        self.push(Inst::with(
            Op::ClipDistances,
            Ty::ClipDistances,
            0,
            [start, self.clip_distances, NONE, NONE],
        ))
    }

    /// End the function by returning its outputs.
    pub fn ret(&mut self) {
        self.push(Inst::new(Op::Return, Ty::Void));
    }

    fn mark_operands(&self, inst: &Inst, numbers: &mut [u32]) {
        let mut mark = |at: u32| numbers[at as usize] = 1;
        match inst.op {
            Op::Vector => {
                mark(poison_vector(inst.ty));
                for (lane, &part) in (LANE_NUMBERS..).zip(&inst.args) {
                    if part != NONE {
                        mark(part);
                        mark(lane);
                    }
                }
            }
            Op::ClipDistances => {
                mark(POISON_CLIP_DISTANCES);
                let [start, len, ..] = inst.args;
                for &value in &self.operands[start as usize..][..len as usize] {
                    mark(value);
                }
            }
            Op::Return => {
                if self.outputs.len() > 1 {
                    mark(UNDEF_OUTPUTS);
                }
                for &(_, value) in &self.outputs {
                    mark(value);
                }
            }
            _ => {}
        }
    }

    fn constant(&mut self, ty: Ty, bits: u32) -> Value {
        self.share(Inst::constant(ty, bits))
    }

    /// The value of an equal record, or a new one.
    fn share(&mut self, inst: Inst) -> Value {
        match self.shared.find(&self.insts, &inst) {
            Lookup::Found(index) => Value(index),
            Lookup::Free(at) => {
                let is_constant = inst.is_constant();
                let value = self.push(inst);
                if is_constant {
                    self.constants.push(value.0);
                }
                self.shared.insert(&self.insts, at, value.0);
                value
            }
        }
    }

    fn push(&mut self, inst: Inst) -> Value {
        let at = count(self.insts.len());
        self.insts.push(inst);
        Value(at)
    }
}
