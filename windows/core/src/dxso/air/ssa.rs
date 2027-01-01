//! The function under construction: flat records of single-assignment values.
//!
//! A value is the index of the record that produces it, constants and
//! arguments included. Records have a fixed size and live in one buffer, and
//! an equal constant, operation or read is stored once, so building a function
//! moves a few words per operation. Operations on constants fold as they are
//! built, to what the GPU computes: IEEE results with denormal operands read
//! as zero. The exception is D3D9's rule that zero times anything is zero. An
//! operation with one neutral operand folds under the assumptions of the float
//! flags: no NaN, no infinity, no signed zero. The buffers are kept from one
//! function to the next: once they have grown to the largest shader, building
//! one allocates nothing.

use std::{cmp::Ordering, hash::Hasher, ops::Range};

use rustc_hash::FxHasher;

use super::{
    bits::count,
    signature::{Argument, Output, Stage},
    template::{Effects, INTRINSICS, Intrinsic, Ty},
};

/// Operand slot of a record that names no value.
pub const NONE: u32 = u32::MAX;
/// Position of the lane numbers 0 to 3, the `i64` constants every function starts with.
pub const LANE_NUMBERS: u32 = 0;
/// Position of the poison vectors a vector is built from, by [`poison_vector`].
const POISON_VECTORS: u32 = 4;
/// Position of the undefined result struct the outputs are put into.
pub const UNDEF_OUTPUTS: u32 = 9;
/// Position of the poison array the clip distances are put into.
pub const POISON_CLIP_DISTANCES: u32 = 10;

/// The bits of a true `i1` constant.
const TRUE: u32 = u32::MAX;
/// The flag of an integer addition that does not wrap.
const NO_SIGNED_WRAP: u8 = 2;
/// In [`Inst::aux`] of a branch: it goes back to the start of a loop.
const GOES_BACK: u16 = 1;
/// A mark of [`FunctionBuilder::differs_by_round`]: the value may change from round to round.
const CHANGES: u32 = 2;

/// Records the questions about the range of a value follow from one to the next.
const RANGE_STEPS: u8 = 4;

/// Slots a new sharing table has; a power of two.
const FIRST_SLOTS: usize = 1024;

/// A value of the function under construction.
// Copy: a record index, passed and stored by value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value(u32);

/// A block of the function: a label that ends the block before it.
// Copy: a block index, passed and stored by value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockId(u32);

/// A float operation on two operands, by its number in bitcode.
// Copy: a one-byte tag passed by value and stored in records.
#[derive(Clone, Copy)]
#[repr(u8)]
enum FloatOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 4,
}

/// An integer operation on two operands, by its number in bitcode.
// Copy: a one-byte tag passed by value and stored in records.
#[derive(Clone, Copy)]
#[repr(u8)]
enum IntOp {
    Add = 0,
    ShiftLeft = 7,
    ShiftRight = 8,
    And = 10,
    Or = 11,
    Xor = 12,
}

/// How two `float`s compare, by its number in bitcode.
///
/// The `Unordered` ones and `NotEqual` also hold when an operand is not a
/// number, as the inverse of a comparison has to. Bitcode has two more, which
/// are left out: an equality that holds for such an operand and an inequality
/// that does not. Metal compiles them to the plain ones under the float flags.
// Copy: a one-byte tag passed by value and stored in records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FloatCompare {
    Equal = 1,
    Greater = 2,
    GreaterEqual = 3,
    Less = 4,
    LessEqual = 5,
    UnorderedGreater = 10,
    UnorderedGreaterEqual = 11,
    UnorderedLess = 12,
    UnorderedLessEqual = 13,
    NotEqual = 14,
}

impl FloatCompare {
    /// The bits of the number, one per outcome; the inverse has all the others.
    const OUTCOMES: u16 = 0b1111;

    /// The number of the comparison of a value with zero that holds where `holds` does.
    ///
    /// Zero stands for never and [`Self::OUTCOMES`] for always. Metal has no
    /// comparison that holds, or fails, for no number only, and those
    /// [`FloatCompare`] leaves out: there the numbers decide.
    fn with_zero(holds: impl Fn(f32) -> bool) -> u16 {
        const LEFT_OUT: [(u16, u16); 4] = [
            (6, FloatCompare::NotEqual as u16),
            (7, FloatCompare::OUTCOMES),
            (8, 0),
            (9, FloatCompare::Equal as u16),
        ];
        let outcomes = [(1, 0.0), (2, 1.0), (4, -1.0), (8, f32::NAN)];
        let held = outcomes.into_iter().filter(|&(_, value)| holds(value));
        let number = held.fold(0, |number, (outcome, _)| number | outcome);
        let mut plain = LEFT_OUT
            .into_iter()
            .filter(|&(left_out, _)| left_out == number);
        plain.next().map_or(number, |(_, plain)| plain)
    }

    fn holds(self, a: f32, b: f32) -> bool {
        u16::from(self as u8) & Self::outcome(a, b) != 0
    }

    /// The bit of the number for how two values compare.
    fn outcome(a: f32, b: f32) -> u16 {
        match a.partial_cmp(&b) {
            Some(Ordering::Equal) => 1,
            Some(Ordering::Greater) => 2,
            Some(Ordering::Less) => 4,
            None => 8,
        }
    }
}

/// A value as a form of another: that one, its negative, its absolute value or the negative of it.
///
/// Metal compiles a comparison of two forms of one value wrong, as well as
/// the `max` and `min` of them. The result can be that of the other sign, for
/// all vertices or pixels or for some that change from draw to draw, whether
/// or not the shader uses the value elsewhere. The instructions around it
/// decide whether it is. So [`FunctionBuilder`] does not emit
///
/// - a comparison of two forms, or of the sum or difference of two with
///   zero: it compares the value with zero.
/// - `max` or `min` of two forms: one of the forms is the result.
/// - a choice between two forms by the sign of the value, or between two that
///   are the same, as a select or by an `if`: it is a form itself.
///
/// It knows a form by the records that make it. Not covered are a value that
/// is computed twice from other operands, as `x - y` and `y - x`, sums of a
/// form with another value, as `x + y` and `|x| + y`, a zero that comes from
/// a constant buffer, and a form that the rounds of a loop choose.
// Clone, Copy: three words, read out of records and passed by value.
// PartialEq: both sides of an `if` can make the same form.
#[derive(Clone, Copy, PartialEq)]
struct Signed {
    base: Value,
    is_absolute: bool,
    is_negative: bool,
}

impl Signed {
    /// The form of a number.
    const fn of(self, base: f32) -> f32 {
        let size = if self.is_absolute { base.abs() } else { base };
        if self.is_negative { -size } else { size }
    }

    /// The form with this sign for each of the numbers one and minus one.
    const fn with_signs(base: Value, [of_positive, of_negative]: [f32; 2]) -> Self {
        Self {
            base,
            is_absolute: of_positive.is_sign_negative() == of_negative.is_sign_negative(),
            is_negative: of_positive.is_sign_negative(),
        }
    }
}

/// A form of the sum or the difference of two forms of one value.
struct Combined {
    form: Signed,
    operands: [Signed; 2],
    is_sum: bool,
}

impl Combined {
    /// The result for a number.
    fn of(&self, base: f32) -> f32 {
        let [a, b] = self.operands.map(|operand| operand.of(base));
        self.form.of(if self.is_sum { a + b } else { a - b })
    }
}

/// How two integers compare, by its number in bitcode.
// Copy: a one-byte tag passed by value and stored in records.
#[derive(Clone, Copy)]
#[repr(u8)]
pub enum IntCompare {
    Equal = 32,
    NotEqual = 33,
    /// The first is smaller, both without a sign: a negative number is above every other.
    Below = 36,
}

/// The level of detail of a sample.
pub enum Lod {
    /// From the derivatives of the coordinate.
    Implicit,
    /// From the derivatives, plus a `float`.
    Bias(Value),
    /// A `float`.
    Level(Value),
    /// From two given derivatives, vectors like the coordinate.
    Gradient(Value, Value),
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
    /// `aux` of `a` and `b`, both `float`.
    FloatBinary,
    /// The negative of the `float` `a`.
    Negate,
    /// Whether the `float`s `a` and `b` compare as `aux`.
    FloatCompare,
    /// The low byte of `aux` of `a` and `b`, with the flags in its high byte.
    IntBinary,
    /// Whether the integers `a` and `b` compare as `aux`.
    IntCompare,
    /// The `i32` `a` as an `i64`.
    SignExtend,
    /// The bits of the `float` `a` as an `i32`, or those of an `i32` as a `float`.
    Bitcast,
    /// `b` where the `i1` `a` is true, or `c`.
    Select,
    /// Lane `aux` of the vector `a`.
    Extract,
    /// A vector: a value per lane from `a`.
    Vector,
    /// The first member of the struct `a`.
    FirstMember,
    /// The address `b`, `c` and `d` select within what `a` points to.
    Element,
    /// The value at the address `a`.
    Load,
    /// A call of intrinsic `aux` with up to four arguments from `a`.
    Call,
    /// A call of intrinsic `aux` with `b` arguments from `a` in the operand list.
    CallList,
    /// An array of clip distances: `b` values from `a` in the operand list.
    ClipDistances,
    /// One of `b` values, by the block control came from: pairs from `a` in the operand list.
    Phi,
    /// The start of block `a`.
    Block,
    /// A jump to block `a`.
    Branch,
    /// A jump to block `b` where the `i1` `a` is true, or to `c`.
    BranchIf,
    /// The end of the fragment, or of its effects.
    Discard,
    /// The end of the function, which returns the outputs.
    Return,
}

impl Op {
    /// Whether the record stands without a use of its value.
    const fn has_effect(self) -> bool {
        matches!(
            self,
            Self::Block | Self::Branch | Self::BranchIf | Self::Discard | Self::Return
        )
    }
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

    /// Whether the record is the end of a loop.
    const fn goes_back(&self) -> bool {
        matches!(self.op, Op::BranchIf) && self.aux == GOES_BACK
    }

    /// The values a record with up to four of them names.
    #[must_use]
    pub fn values(&self) -> &[u32] {
        let len = self.args.iter().take_while(|&&arg| arg != NONE).count();
        &self.args[..len]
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
const PRELUDE: [Inst; 11] = [
    Inst::constant(Ty::I64, 0),
    Inst::constant(Ty::I64, 1),
    Inst::constant(Ty::I64, 2),
    Inst::constant(Ty::I64, 3),
    Inst::new(Op::Poison, Ty::V2F32),
    Inst::new(Op::Poison, Ty::V3F32),
    Inst::new(Op::Poison, Ty::V4F32),
    Inst::new(Op::Poison, Ty::V3I1),
    Inst::new(Op::Poison, Ty::V4I1),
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
        Ty::V2I32 => Some((2, Ty::I32)),
        Ty::V3I32 => Some((3, Ty::I32)),
        Ty::V4I32 => Some((4, Ty::I32)),
        Ty::V3I1 => Some((3, Ty::I1)),
        Ty::V4I1 => Some((4, Ty::I1)),
        _ => None,
    }
}

/// Position of the poison value a vector of type `ty` starts from.
#[must_use]
pub const fn poison_vector(ty: Ty) -> u32 {
    let at = match ty {
        Ty::V2F32 => 0,
        Ty::V3F32 => 1,
        Ty::V4F32 => 2,
        Ty::V3I1 => 3,
        _ => 4,
    };
    POISON_VECTORS + at
}

/// The arguments of a texture intrinsic, gathered before they enter the operand list.
struct ArgumentList {
    values: [Value; Self::MAX],
    len: usize,
}

impl ArgumentList {
    /// One more than the longest call, a depth comparison with gradients, takes.
    const MAX: usize = 12;

    fn new<const N: usize>(first: [Value; N]) -> Self {
        let mut list = Self {
            values: [Value(0); Self::MAX],
            len: 0,
        };
        for value in first {
            list.push(value);
        }
        list
    }

    const fn push(&mut self, value: Value) {
        self.values[self.len] = value;
        self.len += 1;
    }
}

/// What an address of type `ty` points to; `None` for a struct or another type.
const fn pointee(ty: Ty) -> Option<Ty> {
    match ty {
        Ty::F32Ptr => Some(Ty::F32),
        Ty::V2F32Ptr => Some(Ty::V2F32),
        Ty::V4F32Ptr => Some(Ty::V4F32),
        Ty::I32Ptr => Some(Ty::I32),
        Ty::V4I32Ptr => Some(Ty::V4I32),
        _ => None,
    }
}

/// Where a record was found or belongs.
enum Lookup {
    /// An equal record: its slot, its position and its block.
    Found(usize, u32, u32),
    /// The slot a new record goes to.
    Free(usize),
}

/// What the builder knows of a block.
struct Block {
    /// The place among the blocks of the function, from zero for the entry.
    position: u32,
    /// The block every path to this one runs through last.
    dominator: u32,
    /// Whether every path to the current block runs through this one.
    is_visible: bool,
}

/// A slot of the sharing table: a record, valid in one generation.
// Clone: `vec!` fills a new table by cloning one empty slot.
#[derive(Clone)]
struct Slot {
    generation: u32,
    index: u32,
    block: u32,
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
                    index: 0,
                    block: 0,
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
                return Lookup::Found(at, slot.index, slot.block);
            }
            at = (at + 1) & mask;
        }
    }

    /// Fill the free slot `at`; the table stays at most half full.
    fn insert(&mut self, insts: &[Inst], at: usize, (index, block): (u32, u32)) {
        self.slots[at] = Slot {
            generation: self.generation,
            index,
            block,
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
            block: 0,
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

/// What [`FunctionBuilder::mark`] finds besides the records themselves.
pub struct Reach {
    /// The intrinsics the marked records call, one bit each.
    pub calls: u64,
}

impl Reach {
    /// What the function does to the world around it.
    #[must_use]
    pub const fn effects(&self) -> Effects {
        Effects::of(self.calls)
    }
}

/// Builds one function.
///
/// Arguments come first, in the order of the signature. Code goes to the
/// entry block until [`FunctionBuilder::start_block`] opens another one, after
/// a branch ended the last. The function ends with [`FunctionBuilder::ret`],
/// after its outputs are set in the order of the result struct.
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
    blocks: Vec<Block>,
    /// Blocks started so far.
    started: u32,
    /// The block code goes to.
    current: u32,
    /// Whether a phi names a value defined after it, as the ones of a loop do.
    names_later_values: bool,
    /// Whether the function may assume that no value is infinite or not a number.
    is_finite: bool,
    /// Per record, whether its value may differ from pixel to pixel; empty unless tracked.
    variation: Vec<bool>,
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
            blocks: Vec::new(),
            started: 0,
            current: 0,
            names_later_values: false,
            is_finite: true,
            variation: Vec::new(),
            shared: SharingTable::new(),
        }
    }

    /// Find the records the result and the effects need, in one pass from the end.
    ///
    /// `numbers` gets one entry per record: zero for a record nothing needs.
    /// `later` holds the values the pass is already past when the phi of a
    /// loop names them, until their operands are marked too.
    ///
    /// A loop that gives the same in every round runs once from here on. A loop
    /// inside one that stays is left alone: the outer phis may still ask for
    /// its values.
    pub fn mark(&mut self, numbers: &mut Vec<u32>, later: &mut Vec<u32>) -> Reach {
        numbers.clear();
        numbers.resize(self.insts.len(), 0);
        later.clear();
        let mut reach = Reach { calls: 0 };
        let mut end = self.insts.len();
        while self.names_later_values {
            let Some(last) = self.insts[..end].iter().rposition(Inst::goes_back) else {
                break;
            };
            self.mark_range(last + 1..end, numbers, later, &mut reach);
            end = last + 1;
            if let Some(first) = self.run_once(last, numbers) {
                self.mark_range(first..end, numbers, later, &mut reach);
                end = first;
            }
        }
        self.mark_range(0..end, numbers, later, &mut reach);
        reach
    }

    /// Mark what the records of `range` need, and the operands of a phi the pass is past.
    fn mark_range(
        &self,
        range: Range<usize>,
        numbers: &mut [u32],
        later: &mut Vec<u32>,
        reach: &mut Reach,
    ) {
        for at in range.rev() {
            if self.insts[at].op.has_effect() {
                numbers[at] = 1;
            }
            if numbers[at] == 0 {
                continue;
            }
            let mut marked = at;
            loop {
                let inst = &self.insts[marked];
                match inst.op {
                    Op::Call | Op::CallList => reach.calls |= 1 << inst.aux,
                    Op::Discard => reach.calls |= 1 << Intrinsic::Discard as u8,
                    _ => {}
                }
                self.for_each_operand(inst, |operand| {
                    let number = &mut numbers[operand as usize];
                    if *number == 0 && operand as usize > at {
                        later.push(operand);
                    }
                    *number = 1;
                });
                let Some(next) = later.pop() else {
                    break;
                };
                marked = next as usize;
            }
        }
    }

    /// Let the loop that ends at record `last` run once if no round changes what the code needs.
    ///
    /// Metal drops such a loop itself. If a `break` in it varies, values from
    /// before the loop can then be wrong behind it.
    ///
    /// `numbers` is as in [`FunctionBuilder::mark`], which is past everything
    /// behind the loop. The result is the first record of a loop that stays.
    fn run_once(&mut self, last: usize, numbers: &mut [u32]) -> Option<usize> {
        let [_, body, exit, _] = self.insts[last].args;
        let starts = |inst: &Inst| inst.op == Op::Block && inst.args[0] == body;
        let first = self.insts[..last].iter().rposition(starts)?;
        if self.differs_by_round(first, last, numbers) {
            return Some(first);
        }
        self.insts[last] = Inst::with(Op::Branch, Ty::Void, 0, [exit, NONE, NONE, NONE]);
        let phis = self.insts[first + 1..last].iter_mut();
        for phi in phis.take_while(|inst| inst.op == Op::Phi) {
            phi.args[1] = 2;
        }
        None
    }

    /// Whether the code behind the loop from record `first` to `last` can tell its rounds apart.
    ///
    /// Every phi in the loop counts as different in every round.
    fn differs_by_round(&self, first: usize, last: usize, numbers: &mut [u32]) -> bool {
        let mut differs = self.exits_differ(first, last, numbers);
        for at in first..last {
            let inst = &self.insts[at];
            let mut changes = inst.op == Op::Phi;
            self.for_each_operand(inst, |operand| {
                changes |= numbers[operand as usize] & CHANGES != 0;
            });
            differs |= inst.op == Op::Discard || (changes && numbers[at] != 0);
            if changes {
                numbers[at] |= CHANGES;
            }
        }
        for number in &mut numbers[first..last] {
            *number &= !CHANGES;
        }
        differs
    }

    /// Whether a value the code needs depends on the way out of a loop, once a round has begun.
    fn exits_differ(&self, first: usize, last: usize, numbers: &[u32]) -> bool {
        let before = self.listed(&self.insts[first + 1])[1];
        let mut phis = (last + 2..self.insts.len()).take_while(|&at| self.insts[at].op == Op::Phi);
        phis.any(|at| {
            let sources = self.listed(&self.insts[at]).as_chunks().0.iter();
            let mut inside = sources.filter(|&&[_, block]| block != before);
            let one = inside.next().map(|&[value, _]| value);
            numbers[at] != 0 && inside.any(|&[value, _]| Some(value) != one)
        })
    }

    /// Drop the last function and start one for `stage`.
    pub fn begin(&mut self, stage: Stage) {
        self.stage = stage;
        self.insts.clear();
        self.insts.extend_from_slice(&PRELUDE);
        self.operands.clear();
        self.constants.clear();
        self.constants.extend(0..count(PRELUDE.len()));
        self.arguments.clear();
        self.outputs.clear();
        self.attributes = 0;
        self.clip_distances = 0;
        self.blocks.clear();
        self.blocks.push(Block {
            position: 0,
            dominator: 0,
            is_visible: true,
        });
        self.started = 1;
        self.current = 0;
        self.names_later_values = false;
        self.is_finite = true;
        self.variation.clear();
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

    /// What the function takes in memory: its records and the operands they list.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.insts.len() + self.operands.len()
    }

    /// The operands the records list.
    #[must_use]
    pub const fn operands(&self) -> &[u32] {
        self.operands.as_slice()
    }

    /// The entries of the operand list that belong to a record.
    #[must_use]
    pub fn listed(&self, inst: &Inst) -> &[u32] {
        let [start, len, ..] = inst.args;
        &self.operands[start as usize..][..len as usize]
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

    /// The number of blocks.
    #[must_use]
    pub const fn block_count(&self) -> u32 {
        self.started
    }

    /// The position of a block a record names.
    #[must_use]
    pub fn block_position(&self, block: u32) -> u32 {
        let position = self.blocks[block as usize].position;
        debug_assert!(position != 0 || block == 0, "a named block never started");
        position
    }

    /// Whether a phi names a value defined after it.
    #[must_use]
    pub const fn names_later_values(&self) -> bool {
        self.names_later_values
    }

    /// Whether the function may assume that no value is infinite or not a number.
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        self.is_finite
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

    /// Note from here on which values may differ from pixel to pixel.
    ///
    /// Every argument has to be there already.
    pub fn track_variation(&mut self) {
        self.variation.clear();
        for at in 0..self.insts.len() {
            self.variation.push(self.finds_variation(&self.insts[at]));
        }
    }

    /// Whether a value may differ from pixel to pixel; always, unless that is tracked.
    #[must_use]
    pub fn varies(&self, value: Value) -> bool {
        let varies = self.variation.get(value.0 as usize);
        varies.copied().unwrap_or(true)
    }

    /// Say that every pixel takes the same source of a phi, and that the sources do not vary.
    pub fn set_uniform(&mut self, phi: Value) {
        if let Some(varies) = self.variation.get_mut(phi.0 as usize) {
            *varies = false;
        }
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

    /// An `i64` constant, the type addresses are computed in.
    pub fn i64(&mut self, value: u32) -> Value {
        debug_assert!(value < 1 << 31, "constants are encoded as signed");
        // The function starts with the lane numbers, outside the sharing table.
        if value < POISON_VECTORS {
            return Value(LANE_NUMBERS + value);
        }
        self.constant(Ty::I64, value)
    }

    /// An `i1` constant.
    pub fn bool(&mut self, value: bool) -> Value {
        self.constant(Ty::I1, if value { TRUE } else { 0 })
    }

    /// The number of an `i32` constant.
    #[must_use]
    pub fn known_int(&self, value: Value) -> Option<i32> {
        self.bits(value).map(u32::cast_signed)
    }

    /// Whether an `i1` constant is true.
    #[must_use]
    pub fn known_bool(&self, value: Value) -> Option<bool> {
        self.bits(value).map(|bits| bits != 0)
    }

    /// `a + b`.
    pub fn fadd(&mut self, a: Value, b: Value) -> Value {
        if let (Some(a), Some(b)) = (self.float(a), self.float(b)) {
            return self.f32(a + b);
        }
        if self.float(a) == Some(0.0) {
            return b;
        }
        if self.float(b) == Some(0.0) {
            return a;
        }
        if let Some(b) = self.negated(b) {
            return self.fsub(a, b);
        }
        if let Some(a) = self.negated(a) {
            return self.fsub(b, a);
        }
        let (a, b) = self.ordered(a, b);
        self.float_binary(FloatOp::Add, a, b)
    }

    /// `a - b`.
    pub fn fsub(&mut self, a: Value, b: Value) -> Value {
        if let (Some(a), Some(b)) = (self.float(a), self.float(b)) {
            return self.f32(a - b);
        }
        if a == b {
            return self.f32(0.0);
        }
        if self.float(b) == Some(0.0) {
            return a;
        }
        if self.float(a) == Some(0.0) {
            return self.fneg(b);
        }
        if let Some(b) = self.negated(b) {
            return self.fadd(a, b);
        }
        self.float_binary(FloatOp::Sub, a, b)
    }

    /// `a * b`, where a constant zero gives zero.
    ///
    /// D3D9 defines zero times anything as zero, so this also holds for a
    /// factor that is infinite or not a number.
    pub fn fmul(&mut self, a: Value, b: Value) -> Value {
        for (constant, other) in [(a, b), (b, a)] {
            match self.float(constant) {
                Some(0.0) => return self.f32(0.0),
                Some(1.0) => return other,
                Some(-1.0) => return self.fneg(other),
                _ => {}
            }
        }
        if let (Some(a), Some(b)) = (self.float(a), self.float(b)) {
            return self.f32(a * b);
        }
        let (a, b) = self.ordered(a, b);
        self.float_binary(FloatOp::Mul, a, b)
    }

    /// `a / b`.
    pub fn fdiv(&mut self, a: Value, b: Value) -> Value {
        if let (Some(a), Some(b)) = (self.float(a), self.float(b)) {
            return self.f32(a / b);
        }
        if self.float(b) == Some(1.0) || self.float(a) == Some(0.0) {
            return a;
        }
        self.float_binary(FloatOp::Div, a, b)
    }

    /// `-value`.
    pub fn fneg(&mut self, value: Value) -> Value {
        if let Some(value) = self.float(value) {
            return self.f32(-value);
        }
        if let Some(value) = self.negated(value) {
            return value;
        }
        self.share(Inst::with(
            Op::Negate,
            Ty::F32,
            0,
            [value.0, NONE, NONE, NONE],
        ))
    }

    /// Whether two `float`s compare as `compare`.
    ///
    /// Of two signed forms of one value, the value is compared with zero. So it
    /// is for the difference of two and zero, where an infinite value counts
    /// as a number, though its difference is none.
    pub fn fcmp(&mut self, compare: FloatCompare, a: Value, b: Value) -> Value {
        if let (Some(a), Some(b)) = (self.float(a), self.float(b)) {
            return self.bool(compare.holds(a, b));
        }
        if let Some(forms) = self.forms(a, b) {
            let [first, second] = forms;
            return self.compare_base(first.base, |base| {
                compare.holds(first.of(base), second.of(base))
            });
        }
        if self.float(b) == Some(0.0)
            && let Some(combined) = self.combined(a)
        {
            return self.compare_base(combined.form.base, |base| {
                compare.holds(combined.of(base), 0.0)
            });
        }
        if self.float(a) == Some(0.0)
            && let Some(combined) = self.combined(b)
        {
            return self.compare_base(combined.form.base, |base| {
                compare.holds(0.0, combined.of(base))
            });
        }
        self.compare(u16::from(compare as u8), a, b)
    }

    /// The comparison of `base` with zero that holds where `holds` does.
    fn compare_base(&mut self, base: Value, holds: impl Fn(f32) -> bool) -> Value {
        let outcomes = FloatCompare::with_zero(holds);
        if matches!(outcomes, 0 | FloatCompare::OUTCOMES) {
            return self.bool(outcomes != 0);
        }
        let zero = self.f32(0.0);
        self.compare(outcomes, base, zero)
    }

    /// Whether the outcome of comparing two `float`s is one of `outcomes`.
    fn compare(&mut self, outcomes: u16, a: Value, b: Value) -> Value {
        self.share(Inst::with(
            Op::FloatCompare,
            Ty::I1,
            outcomes,
            [a.0, b.0, NONE, NONE],
        ))
    }

    /// Whether two integers of one type compare as `compare`.
    pub fn icmp(&mut self, compare: IntCompare, a: Value, b: Value) -> Value {
        if let (Some(a), Some(b)) = (self.bits(a), self.bits(b)) {
            return self.bool(match compare {
                IntCompare::Equal => a == b,
                IntCompare::NotEqual => a != b,
                IntCompare::Below => a < b,
            });
        }
        let (a, b) = match compare {
            IntCompare::Equal | IntCompare::NotEqual => self.ordered(a, b),
            IntCompare::Below => (a, b),
        };
        self.share(Inst::with(
            Op::IntCompare,
            Ty::I1,
            u16::from(compare as u8),
            [a.0, b.0, NONE, NONE],
        ))
    }

    /// `a + b` of two `i32`s whose sum does not overflow.
    pub fn add(&mut self, a: Value, b: Value) -> Value {
        if self.bits(a) == Some(0) {
            return b;
        }
        if self.bits(b) == Some(0) {
            return a;
        }
        let (a, b) = self.ordered(a, b);
        self.int_binary(IntOp::Add, NO_SIGNED_WRAP, a, b)
    }

    /// `a + b` of two `i32`s, which wraps where the sum overflows.
    pub fn add_wrapping(&mut self, a: Value, b: Value) -> Value {
        for (constant, other) in [(a, b), (b, a)] {
            if self.bits(constant) == Some(0) {
                return other;
            }
        }
        let (a, b) = self.ordered(a, b);
        self.int_binary(IntOp::Add, 0, a, b)
    }

    /// `a & b` of two `i32`s or two `i1`s.
    pub fn and(&mut self, a: Value, b: Value) -> Value {
        for (constant, other) in [(a, b), (b, a)] {
            match self.bits(constant) {
                Some(0) => return constant,
                Some(u32::MAX) => return other,
                _ => {}
            }
        }
        let (a, b) = self.ordered(a, b);
        self.int_binary(IntOp::And, 0, a, b)
    }

    /// `a | b` of two `i32`s or two `i1`s.
    pub fn or(&mut self, a: Value, b: Value) -> Value {
        for (constant, other) in [(a, b), (b, a)] {
            match self.bits(constant) {
                Some(0) => return other,
                Some(u32::MAX) => return constant,
                _ => {}
            }
        }
        let (a, b) = self.ordered(a, b);
        self.int_binary(IntOp::Or, 0, a, b)
    }

    /// `a ^ b` of two `i32`s or two `i1`s.
    pub fn xor(&mut self, a: Value, b: Value) -> Value {
        for (constant, other) in [(a, b), (b, a)] {
            if self.bits(constant) == Some(0) {
                return other;
            }
        }
        let (a, b) = self.ordered(a, b);
        self.int_binary(IntOp::Xor, 0, a, b)
    }

    /// `a << b` of two `i32`s.
    pub fn shift_left(&mut self, a: Value, b: Value) -> Value {
        if self.bits(b) == Some(0) {
            return a;
        }
        self.int_binary(IntOp::ShiftLeft, 0, a, b)
    }

    /// `a >> b` of two `i32`s, filling with zeros.
    pub fn shift_right(&mut self, a: Value, b: Value) -> Value {
        if self.bits(b) == Some(0) {
            return a;
        }
        self.int_binary(IntOp::ShiftRight, 0, a, b)
    }

    /// The inverse of an `i1`; of a `float` comparison, the inverse comparison.
    pub fn not(&mut self, value: Value) -> Value {
        let inst = &self.insts[value.0 as usize];
        if inst.op == Op::FloatCompare {
            let inverse = Inst::with(
                Op::FloatCompare,
                Ty::I1,
                inst.aux ^ FloatCompare::OUTCOMES,
                inst.args,
            );
            return self.share(inverse);
        }
        // The constant of an exclusive or is its second operand.
        if inst.op == Op::IntBinary && inst.aux == IntOp::Xor as u16 {
            let [source, flipped, ..] = inst.args;
            if self.bits(Value(flipped)) == Some(TRUE) {
                return Value(source);
            }
        }
        let all = self.bool(true);
        self.xor(value, all)
    }

    /// The `i32` `value` as an `i64`.
    pub fn sign_extend(&mut self, value: Value) -> Value {
        if let Some(bits) = self.bits(value)
            && bits.cast_signed() >= 0
        {
            return self.i64(bits);
        }
        self.share(Inst::with(
            Op::SignExtend,
            Ty::I64,
            0,
            [value.0, NONE, NONE, NONE],
        ))
    }

    /// The `i32` with the bits of a `float`, or the `float` with those of an `i32`.
    pub fn bitcast(&mut self, value: Value) -> Value {
        debug_assert!(matches!(self.ty(value), Ty::F32 | Ty::I32));
        let ty = if self.ty(value) == Ty::F32 {
            Ty::I32
        } else {
            Ty::F32
        };
        if let Some(bits) = self.bits(value) {
            return self.constant(ty, bits);
        }
        self.share(Inst::with(Op::Bitcast, ty, 0, [value.0, NONE, NONE, NONE]))
    }

    /// `a` where the `i1` `condition` is true, or `b`.
    ///
    /// A choice between two signed forms of a value by its sign is a form too.
    pub fn select(&mut self, condition: Value, a: Value, b: Value) -> Value {
        if a == b {
            return a;
        }
        match self.bits(condition) {
            Some(0) => return b,
            Some(_) => return a,
            None => {}
        }
        if let Some(form) = self.chosen_form(condition, a, b) {
            return self.form(form);
        }
        self.share(Inst::with(
            Op::Select,
            self.ty(a),
            0,
            [condition.0, a.0, b.0, NONE],
        ))
    }

    /// Lane `lane` of a vector.
    ///
    /// # Panics
    /// When `vector` is not a vector.
    pub fn extract(&mut self, vector: Value, lane: u8) -> Value {
        let inst = &self.insts[vector.0 as usize];
        let (_, ty) = lanes(inst.ty).expect("only a vector has lanes");
        match inst.op {
            Op::Vector | Op::ConstantVector => return Value(inst.args[usize::from(lane)]),
            Op::Zero => return self.constant(ty, 0),
            _ => {}
        }
        self.share(Inst::with(
            Op::Extract,
            ty,
            u16::from(lane),
            [vector.0, NONE, NONE, NONE],
        ))
    }

    /// Call an intrinsic that computes a value from up to four arguments.
    ///
    /// [`FunctionBuilder::discard`] ends the fragment instead; as a value the
    /// call would be dropped.
    ///
    /// The larger or the smaller of two signed forms of a value is a form too.
    pub fn call(&mut self, intrinsic: Intrinsic, arguments: &[Value]) -> Value {
        debug_assert!(arguments.len() <= 4);
        debug_assert!(intrinsic != Intrinsic::Discard, "a discard has no value");
        if let Some(value) = self.fold_call(intrinsic, arguments) {
            return self.f32(value);
        }
        if let (Intrinsic::Dfdx | Intrinsic::Dfdy, &[value]) = (intrinsic, arguments)
            && !self.varies(value)
        {
            // Metal can read the number of a neighbour that never computes it.
            return self.f32(0.0);
        }
        if let (Intrinsic::ClampInt, &[value, low, high]) = (intrinsic, arguments)
            && let [Some(value), Some(low), Some(high)] =
                [value, low, high].map(|value| self.known_int(value))
        {
            return self.i32(value.max(low).min(high));
        }
        if let (Intrinsic::Abs, &[value]) = (intrinsic, arguments) {
            let base = self.signed(value).base;
            if base != value {
                return self.call(Intrinsic::Abs, &[base]);
            }
        }
        if let (Intrinsic::Max | Intrinsic::Min, &[a, b]) = (intrinsic, arguments)
            && let Some(forms) = self.forms(a, b)
        {
            return self.extreme(intrinsic, [a, b], forms);
        }
        if let (Intrinsic::Fma | Intrinsic::MulAdd, &[a, b, c]) = (intrinsic, arguments) {
            if self.float(c) == Some(0.0) {
                return self.fmul(a, b);
            }
            let is_neutral = |value| {
                self.float(value)
                    .is_some_and(|value| matches!(value, 0.0 | 1.0 | -1.0))
            };
            if is_neutral(a) || is_neutral(b) {
                let product = self.fmul(a, b);
                return self.fadd(product, c);
            }
        }
        let mut args = [NONE; 4];
        for (arg, argument) in args.iter_mut().zip(arguments) {
            *arg = argument.0;
        }
        self.share(Inst::with(
            Op::Call,
            INTRINSICS[intrinsic as usize].result,
            u16::from(intrinsic as u8),
            args,
        ))
    }

    /// Sample a colour texture at a vector coordinate; the result is a `float4`.
    pub fn sample(
        &mut self,
        texture: Value,
        sampler: Value,
        coordinate: Value,
        lod: &Lod,
    ) -> Value {
        let (implicit, gradient, offset) = match self.ty(texture) {
            Ty::TextureCube => (Intrinsic::SampleCube, Intrinsic::GradientCube, None),
            Ty::Texture3d => (Intrinsic::Sample3d, Intrinsic::Gradient3d, Some(Ty::V3I32)),
            _ => (Intrinsic::Sample2d, Intrinsic::Gradient2d, Some(Ty::V2I32)),
        };
        let mut call = ArgumentList::new([texture, sampler, coordinate]);
        self.finish_sample(&mut call, (implicit, gradient), offset, lod)
    }

    /// Sample a depth texture, or compare it with `reference`; the result is a `float`.
    pub fn sample_depth(
        &mut self,
        texture: Value,
        sampler: Value,
        coordinate: Value,
        reference: Option<Value>,
        lod: &Lod,
    ) -> Value {
        let format = self.i32(1);
        let mut call = ArgumentList::new([texture, sampler, format, coordinate]);
        let intrinsics = reference.map_or(
            (Intrinsic::SampleDepth, Intrinsic::GradientDepth),
            |reference| {
                call.push(reference);
                (Intrinsic::CompareDepth, Intrinsic::CompareGradientDepth)
            },
        );
        self.finish_sample(&mut call, intrinsics, Some(Ty::V2I32), lod)
    }

    /// Gather one component of the four texels around a coordinate, as a `float4`.
    ///
    /// A depth texture has one component, so `component` is ignored for it.
    pub fn gather(
        &mut self,
        texture: Value,
        sampler: Value,
        coordinate: Value,
        component: u8,
    ) -> Value {
        let is_depth = self.ty(texture) == Ty::Depth2d;
        let mut call = ArgumentList::new([texture, sampler]);
        if is_depth {
            call.push(self.i32(1));
        }
        call.push(coordinate);
        call.push(self.bool(true));
        call.push(self.zero(Ty::V2I32));
        if !is_depth {
            call.push(self.i32(i32::from(component)));
        }
        call.push(self.i32(0));
        let intrinsic = if is_depth {
            Intrinsic::GatherDepth
        } else {
            Intrinsic::Gather2d
        };
        self.call_list(intrinsic, &call)
    }

    /// Width and height of the top level of a 2D texture, as `i32`s.
    pub fn texture_size(&mut self, texture: Value) -> [Value; 2] {
        let level = self.i32(0);
        let intrinsics = if self.ty(texture) == Ty::Depth2d {
            [Intrinsic::WidthDepth, Intrinsic::HeightDepth]
        } else {
            [Intrinsic::Width2d, Intrinsic::Height2d]
        };
        intrinsics.map(|intrinsic| self.call(intrinsic, &[texture, level]))
    }

    /// The derivative of a lane of a vector along `axis`, `Dfdx` or `Dfdy`.
    ///
    /// With a `divisor`, a lane too, it is that of the quotient. No other
    /// code shares the records, so they go away with the last use of the result.
    /// That of a constant is zero.
    pub fn slope(
        &mut self,
        axis: Intrinsic,
        lane: (Value, u8),
        divisor: Option<(Value, u8)>,
    ) -> Value {
        let mut value = self.unshared_lane(lane);
        if let Some(divisor) = divisor {
            let divisor = self.unshared_lane(divisor);
            value = self.push(Inst::with(
                Op::FloatBinary,
                Ty::F32,
                FloatOp::Div as u16,
                [value.0, divisor.0, NONE, NONE],
            ));
        } else if let Some(slope) = self.fold_call(axis, &[value]) {
            return self.f32(slope);
        }
        self.push(Inst::with(
            Op::Call,
            Ty::F32,
            u16::from(axis as u8),
            [value.0, NONE, NONE, NONE],
        ))
    }

    /// A lane of a vector in a record of its own, unless it needs none.
    fn unshared_lane(&mut self, (vector, lane): (Value, u8)) -> Value {
        match self.insts[vector.0 as usize].op {
            Op::Vector | Op::ConstantVector | Op::Zero => self.extract(vector, lane),
            _ => self.push(Inst::with(
                Op::Extract,
                Ty::F32,
                u16::from(lane),
                [vector.0, NONE, NONE, NONE],
            )),
        }
    }

    /// End the fragment, as MSL's `discard_fragment()` does.
    pub fn discard(&mut self) {
        self.push(Inst::new(Op::Discard, Ty::Void));
    }

    /// The address `indices` select within what `pointer` points to.
    ///
    /// The element of a buffer takes one `i64`. A struct takes the `i64` zero
    /// and an `i32` for the member, and a row of an array member an `i64` more.
    pub fn element(&mut self, pointer: Value, indices: &[Value]) -> Value {
        if let &[index] = indices
            && self.bits(index) == Some(0)
        {
            return pointer;
        }
        let ty = match self.ty(pointer) {
            Ty::PosFixupPtr => Ty::F32Ptr,
            Ty::VsDrawPtr | Ty::PsDrawPtr => Ty::V4F32Ptr,
            ty => ty,
        };
        let mut args = [pointer.0, NONE, NONE, NONE];
        for (arg, index) in args[1..].iter_mut().zip(indices) {
            *arg = index.0;
        }
        self.share(Inst::with(Op::Element, ty, 0, args))
    }

    /// The value at an address. Buffers are constant, so equal reads are one.
    ///
    /// # Panics
    /// When `pointer` is not the address of a scalar or a vector.
    pub fn load(&mut self, pointer: Value) -> Value {
        let ty = pointee(self.ty(pointer)).expect("only an address can be read");
        self.share(Inst::with(Op::Load, ty, 0, [pointer.0, NONE, NONE, NONE]))
    }

    /// A block every path to which runs through `dominator`.
    ///
    /// Code in it can use the values of `dominator` and of the blocks that
    /// dominate that one in turn.
    pub fn block(&mut self, dominator: BlockId) -> BlockId {
        let block = BlockId(count(self.blocks.len()));
        self.blocks.push(Block {
            position: 0,
            dominator: dominator.0,
            is_visible: false,
        });
        block
    }

    /// The block code goes to.
    #[must_use]
    pub const fn current_block(&self) -> BlockId {
        BlockId(self.current)
    }

    /// Continue in `block`, after a branch ended the block before.
    pub fn start_block(&mut self, block: BlockId) {
        let dominator = self.blocks[block.0 as usize].dominator;
        self.leave_to(dominator);
        let started = &mut self.blocks[block.0 as usize];
        started.position = self.started;
        started.is_visible = true;
        self.started += 1;
        self.current = block.0;
        self.push(Inst::with(
            Op::Block,
            Ty::Void,
            0,
            [block.0, NONE, NONE, NONE],
        ));
    }

    /// Continue in `target`.
    pub fn br(&mut self, target: BlockId) {
        self.push(Inst::with(
            Op::Branch,
            Ty::Void,
            0,
            [target.0, NONE, NONE, NONE],
        ));
    }

    /// Continue in `then` where the `i1` `condition` is true, or in `otherwise`.
    pub fn br_if(&mut self, condition: Value, then: BlockId, otherwise: BlockId) {
        self.push(Inst::with(
            Op::BranchIf,
            Ty::Void,
            0,
            [condition.0, then.0, otherwise.0, NONE],
        ));
    }

    /// End a loop: go back to `body` where the `i1` `condition` is true, or on to `exit`.
    ///
    /// `body` starts with a phi whose first source is from before the loop,
    /// and `exit` starts next.
    pub fn br_back(&mut self, condition: Value, body: BlockId, exit: BlockId) {
        let targets = [condition.0, body.0, exit.0, NONE];
        self.push(Inst::with(Op::BranchIf, Ty::Void, GOES_BACK, targets));
    }

    /// One of `sources` values of type `ty`, by the block control came from.
    ///
    /// Phis come first in their block. [`FunctionBuilder::set_source`] gives
    /// each value, which a loop defines only later.
    pub fn phi(&mut self, ty: Ty, sources: u32) -> Value {
        let args = self.list((0..sources * 2).map(|_| 0));
        self.push(Inst::with(Op::Phi, ty, 0, args))
    }

    /// Set source `at` of a phi: the value it takes when control comes from `block`.
    pub fn set_source(&mut self, phi: Value, at: u32, value: Value, block: BlockId) {
        debug_assert_eq!(self.ty(value), self.ty(phi));
        self.names_later_values |= value.0 > phi.0;
        let first = (self.insts[phi.0 as usize].args[0] + at * 2) as usize;
        self.operands[first] = value.0;
        self.operands[first + 1] = block.0;
    }

    /// Keep only the first `sources` sources of a phi, for a block control comes to from fewer.
    pub fn keep_sources(&mut self, phi: Value, sources: u32) {
        self.insts[phi.0 as usize].args[1] = sources * 2;
    }

    /// Whether a `float` is finite for every input.
    ///
    /// `false` where that takes more than a few steps to see.
    #[must_use]
    pub fn is_known_finite(&self, value: Value) -> bool {
        self.is_finite_within(value, RANGE_STEPS)
    }

    fn is_finite_within(&self, value: Value, steps: u8) -> bool {
        let Some(steps) = steps.checked_sub(1) else {
            return false;
        };
        let inst = &self.insts[value.0 as usize];
        let is_finite = |value| self.is_finite_within(Value(value), steps);
        match inst.op {
            Op::Constant => self.float(value).is_some_and(f32::is_finite),
            Op::Negate => is_finite(inst.args[0]),
            Op::Select => is_finite(inst.args[1]) && is_finite(inst.args[2]),
            Op::Call => {
                let is = |intrinsic: Intrinsic| inst.aux == u16::from(intrinsic as u8);
                is(Intrinsic::Saturate)
                    || is(Intrinsic::FloatFromInt)
                    || is(Intrinsic::FloatFromUint)
                    || (is(Intrinsic::Abs) && is_finite(inst.args[0]))
            }
            _ => false,
        }
    }

    /// `value` limited to the range from zero to one, itself where it cannot leave that.
    pub fn saturate(&mut self, value: Value) -> Value {
        if self.is_saturated_within(value, RANGE_STEPS) {
            value
        } else {
            self.call(Intrinsic::Saturate, &[value])
        }
    }

    /// Whether a `float` is from zero to one for every input, as far as `steps` records show.
    fn is_saturated_within(&self, value: Value, steps: u8) -> bool {
        let Some(steps) = steps.checked_sub(1) else {
            return false;
        };
        let inst = &self.insts[value.0 as usize];
        let is_saturated = |value| self.is_saturated_within(Value(value), steps);
        match inst.op {
            Op::Constant => self
                .float(value)
                .is_some_and(|value| (0.0..=1.0).contains(&value)),
            Op::Select => is_saturated(inst.args[1]) && is_saturated(inst.args[2]),
            Op::FloatBinary if inst.aux == FloatOp::Mul as u16 => {
                is_saturated(inst.args[0]) && is_saturated(inst.args[1])
            }
            Op::Call => inst.aux == u16::from(Intrinsic::Saturate as u8),
            _ => false,
        }
    }

    /// Stop assuming that no value is infinite or not a number.
    ///
    /// The AIR library's `select` is compiled without the assumption, and
    /// inlining it takes it from the caller. A function whose MSL calls
    /// `select` needs this for the same native code.
    pub const fn allow_non_finite(&mut self) {
        self.is_finite = false;
    }

    /// A vector of two to four `float`s, or of three or four `i1`s.
    pub fn vector(&mut self, parts: &[Value]) -> Value {
        let is_float = self.ty(parts[0]) == Ty::F32;
        debug_assert!(
            matches!((parts.len(), is_float), (2, true) | (3 | 4, _)),
            "no vector has these parts"
        );
        let ty = match (parts.len(), is_float) {
            (2, _) => Ty::V2F32,
            (3, true) => Ty::V3F32,
            (_, true) => Ty::V4F32,
            (3, false) => Ty::V3I1,
            (_, false) => Ty::V4I1,
        };
        if let Some(whole) = self.whole_vector(ty, parts) {
            return whole;
        }
        let mut args = [NONE; 4];
        let mut is_constant = true;
        let mut bits = 0;
        for (arg, part) in args.iter_mut().zip(parts) {
            let inst = &self.insts[part.0 as usize];
            is_constant &= inst.op == Op::Constant;
            bits |= inst.args[0];
            *arg = part.0;
        }
        if !is_constant || (bits != 0 && !is_float) {
            return self.share(Inst::with(Op::Vector, ty, 0, args));
        }
        if bits == 0 {
            return self.zero(ty);
        }
        self.share(Inst::with(Op::ConstantVector, ty, 0, args))
    }

    /// The array of clip distances, one to six `float`s.
    pub fn clip_distance_array(&mut self, distances: &[Value]) -> Value {
        let len = count(distances.len());
        debug_assert!(
            self.clip_distances == 0 || self.clip_distances == len,
            "a function has one length of clip distances"
        );
        self.clip_distances = len;
        let args = self.list(distances.iter().map(|value| value.0));
        self.push(Inst::with(Op::ClipDistances, Ty::ClipDistances, 0, args))
    }

    /// End the function by returning its outputs.
    pub fn ret(&mut self) {
        self.push(Inst::new(Op::Return, Ty::Void));
    }

    /// Call `visit` with the position of every record `inst` names.
    fn for_each_operand(&self, inst: &Inst, mut visit: impl FnMut(u32)) {
        let args = &inst.args;
        match inst.op {
            Op::Constant
            | Op::Zero
            | Op::Undef
            | Op::Poison
            | Op::ConstantVector
            | Op::Argument
            | Op::Block
            | Op::Branch
            | Op::Discard => {}
            Op::Negate
            | Op::SignExtend
            | Op::Bitcast
            | Op::FirstMember
            | Op::Load
            | Op::BranchIf => {
                visit(args[0]);
            }
            Op::FloatBinary | Op::FloatCompare | Op::IntBinary | Op::IntCompare => {
                visit(args[0]);
                visit(args[1]);
            }
            Op::Extract => {
                visit(args[0]);
                visit(LANE_NUMBERS + u32::from(inst.aux));
            }
            Op::Select | Op::Element | Op::Call => {
                for &arg in inst.values() {
                    visit(arg);
                }
            }
            Op::Vector => {
                visit(poison_vector(inst.ty));
                for (lane, &part) in (LANE_NUMBERS..).zip(inst.values()) {
                    visit(part);
                    visit(lane);
                }
            }
            Op::CallList | Op::ClipDistances => {
                if inst.op == Op::ClipDistances {
                    visit(POISON_CLIP_DISTANCES);
                }
                for &arg in self.listed(inst) {
                    visit(arg);
                }
            }
            Op::Phi => {
                for &[value, _] in self.listed(inst).as_chunks().0 {
                    // A source nobody set names the first record, an `i64`.
                    debug_assert_eq!(self.ty(Value(value)), inst.ty, "a phi source is not set");
                    visit(value);
                }
            }
            Op::Return => {
                if self.outputs.len() > 1 {
                    visit(UNDEF_OUTPUTS);
                }
                for &(_, value) in &self.outputs {
                    visit(value);
                }
            }
        }
    }

    /// The vector whose lanes `parts` are, in order and complete.
    fn whole_vector(&self, ty: Ty, parts: &[Value]) -> Option<Value> {
        let source = self.insts[parts[0].0 as usize].args[0];
        let is_whole = (0_u16..).zip(parts).all(|(lane, part)| {
            let inst = &self.insts[part.0 as usize];
            inst.op == Op::Extract && inst.aux == lane && inst.args[0] == source
        });
        (is_whole && self.insts[source as usize].ty == ty).then_some(Value(source))
    }

    fn zero(&mut self, ty: Ty) -> Value {
        self.share(Inst::new(Op::Zero, ty))
    }

    /// Add what follows the coordinate of a sample, call it and take the texel.
    fn finish_sample(
        &mut self,
        call: &mut ArgumentList,
        (implicit, gradient): (Intrinsic, Intrinsic),
        offset: Option<Ty>,
        lod: &Lod,
    ) -> Value {
        let no_clamp = self.f32(0.0);
        if let Lod::Gradient(x, y) = *lod {
            call.push(x);
            call.push(y);
            call.push(no_clamp);
        }
        if let Some(ty) = offset {
            call.push(self.bool(true));
            call.push(self.zero(ty));
        }
        let level = match *lod {
            Lod::Gradient(..) => None,
            Lod::Implicit => Some((false, no_clamp)),
            Lod::Bias(bias) => Some((false, bias)),
            Lod::Level(level) => Some((true, level)),
        };
        if let Some((is_level, level)) = level {
            call.push(self.bool(is_level));
            call.push(level);
            call.push(no_clamp);
        }
        call.push(self.i32(0));
        self.call_list(if level.is_some() { implicit } else { gradient }, call)
    }

    /// Call a texture intrinsic and take the texel out of its result.
    fn call_list(&mut self, intrinsic: Intrinsic, call: &ArgumentList) -> Value {
        let args = self.list(call.values[..call.len].iter().map(|value| value.0));
        let ty = INTRINSICS[intrinsic as usize].result;
        let result = self.push(Inst::with(
            Op::CallList,
            ty,
            u16::from(intrinsic as u8),
            args,
        ));
        let texel = if ty == Ty::SampledDepth {
            Ty::F32
        } else {
            Ty::V4F32
        };
        self.push(Inst::with(
            Op::FirstMember,
            texel,
            0,
            [result.0, NONE, NONE, NONE],
        ))
    }

    /// Append to the operand list; returns the fields that name the entries.
    fn list(&mut self, operands: impl IntoIterator<Item = u32>) -> [u32; 4] {
        let start = self.operands.len();
        self.operands.extend(operands);
        [count(start), count(self.operands.len() - start), NONE, NONE]
    }

    /// The bits of a scalar constant.
    fn bits(&self, value: Value) -> Option<u32> {
        let inst = &self.insts[value.0 as usize];
        (inst.op == Op::Constant).then_some(inst.args[0])
    }

    /// The value of a `float` constant as an operation reads it: a denormal is zero.
    fn float(&self, value: Value) -> Option<f32> {
        let value = f32::from_bits(self.bits(value)?);
        Some(if value.is_subnormal() {
            0.0_f32.copysign(value)
        } else {
            value
        })
    }

    /// Two operands that can trade places, in one order: a constant last, else by position.
    fn ordered(&self, a: Value, b: Value) -> (Value, Value) {
        let key = |value: Value| (self.bits(value).is_some(), value.0);
        if key(b) < key(a) { (b, a) } else { (a, b) }
    }

    /// The operand of a negation.
    fn negated(&self, value: Value) -> Option<Value> {
        let inst = &self.insts[value.0 as usize];
        (inst.op == Op::Negate).then_some(Value(inst.args[0]))
    }

    /// What a value is a form of.
    fn signed(&self, value: Value) -> Signed {
        let negated = self.negated(value);
        let positive = negated.unwrap_or(value);
        let inst = &self.insts[positive.0 as usize];
        let is_absolute = inst.op == Op::Call && inst.aux == Intrinsic::Abs as u16;
        Signed {
            base: if is_absolute {
                Value(inst.args[0])
            } else {
                positive
            },
            is_absolute,
            is_negative: negated.is_some(),
        }
    }

    /// The forms two different values are of one other; `None` if they have nothing in common.
    fn forms(&self, a: Value, b: Value) -> Option<[Signed; 2]> {
        let forms = [a, b].map(|value| self.signed(value));
        (a != b && forms[0].base == forms[1].base).then_some(forms)
    }

    /// What a sum or a difference of two forms of one value is made of.
    ///
    /// The base of the form is that value, not the sum.
    fn combined(&self, value: Value) -> Option<Combined> {
        let form = self.signed(value);
        let inst = &self.insts[form.base.0 as usize];
        let is_sum = inst.aux == FloatOp::Add as u16;
        if inst.op != Op::FloatBinary || !(is_sum || inst.aux == FloatOp::Sub as u16) {
            return None;
        }
        let operands = self.forms(Value(inst.args[0]), Value(inst.args[1]))?;
        let base = operands[0].base;
        Some(Combined {
            form: Signed { base, ..form },
            operands,
            is_sum,
        })
    }

    /// Whether [`FunctionBuilder::select`] returns a form of a value for these operands.
    #[must_use]
    pub fn is_form(&self, condition: Value, a: Value, b: Value) -> bool {
        self.chosen_form(condition, a, b).is_some()
    }

    /// The form `a` where `condition` is true and `b` elsewhere are together.
    ///
    /// Both are forms of one value, and are the same or the condition compares
    /// one with zero.
    fn chosen_form(&self, condition: Value, a: Value, b: Value) -> Option<Signed> {
        let [first, second] = self.forms(a, b)?;
        if first == second {
            return Some(first);
        }
        let inst = &self.insts[condition.0 as usize];
        if inst.op != Op::FloatCompare {
            return None;
        }
        let [left, right] = [Value(inst.args[0]), Value(inst.args[1])];
        let is_zero = |value| self.float(value) == Some(0.0);
        let tested = if is_zero(right) {
            self.signed(left)
        } else if is_zero(left) {
            self.signed(right)
        } else {
            return None;
        };
        if tested.base != first.base {
            return None;
        }
        let signs = [1.0, -1.0].map(|base| {
            let [left, right] = if is_zero(right) {
                [tested.of(base), 0.0]
            } else {
                [0.0, tested.of(base)]
            };
            let is_first = inst.aux & FloatCompare::outcome(left, right) != 0;
            if is_first { first } else { second }.of(base)
        });
        Some(Signed::with_signs(first.base, signs))
    }

    /// The value of a form.
    fn form(&mut self, form: Signed) -> Value {
        let size = if form.is_absolute {
            self.call(Intrinsic::Abs, &[form.base])
        } else {
            form.base
        };
        if form.is_negative {
            self.fneg(size)
        } else {
            size
        }
    }

    /// The larger of two forms of a value for `Max`, else the smaller.
    fn extreme(&mut self, intrinsic: Intrinsic, [a, b]: [Value; 2], forms: [Signed; 2]) -> Value {
        let is_max = intrinsic == Intrinsic::Max;
        let [first, second] = forms;
        let is_larger =
            |a: Signed, b: Signed| [1.0, -1.0].iter().all(|&base| a.of(base) >= b.of(base));
        if is_larger(first, second) {
            return if is_max { a } else { b };
        }
        if is_larger(second, first) {
            return if is_max { b } else { a };
        }
        let size = self.call(Intrinsic::Abs, &[first.base]);
        if is_max { size } else { self.fneg(size) }
    }

    fn float_binary(&mut self, op: FloatOp, a: Value, b: Value) -> Value {
        self.share(Inst::with(
            Op::FloatBinary,
            Ty::F32,
            u16::from(op as u8),
            [a.0, b.0, NONE, NONE],
        ))
    }

    fn int_binary(&mut self, op: IntOp, flags: u8, a: Value, b: Value) -> Value {
        if let (Some(a_bits), Some(b_bits)) = (self.bits(a), self.bits(b)) {
            let bits = match op {
                IntOp::Add => a_bits.wrapping_add(b_bits),
                IntOp::ShiftLeft => a_bits.checked_shl(b_bits).unwrap_or(0),
                IntOp::ShiftRight => a_bits.checked_shr(b_bits).unwrap_or(0),
                IntOp::And => a_bits & b_bits,
                IntOp::Or => a_bits | b_bits,
                IntOp::Xor => a_bits ^ b_bits,
            };
            return self.constant(self.ty(a), bits);
        }
        self.share(Inst::with(
            Op::IntBinary,
            self.ty(a),
            u16::from_le_bytes([op as u8, flags]),
            [a.0, b.0, NONE, NONE],
        ))
    }

    /// The constant result of a call with constant arguments; `None` where the GPU approximates.
    fn fold_call(&self, intrinsic: Intrinsic, arguments: &[Value]) -> Option<f32> {
        let mut values = [0.0; 3];
        for (value, &argument) in values.iter_mut().zip(arguments) {
            *value = self.float(argument)?;
        }
        let [a, b, c] = values;
        match intrinsic {
            Intrinsic::Saturate if a.is_nan() => Some(0.0),
            Intrinsic::Saturate => Some(a.clamp(0.0, 1.0)),
            Intrinsic::Abs => Some(a.abs()),
            Intrinsic::Floor => Some(a.floor()),
            Intrinsic::Max => Some(a.max(b)),
            Intrinsic::Min => Some(a.min(b)),
            // Zero times anything is zero, as in `fmul`.
            Intrinsic::Fma | Intrinsic::MulAdd if a == 0.0 || b == 0.0 => Some(c),
            Intrinsic::Fma | Intrinsic::MulAdd => Some(a.mul_add(b, c)),
            Intrinsic::Dfdx | Intrinsic::Dfdy => Some(0.0),
            _ => None,
        }
    }

    /// Whether the value of a record differs where one of its operands or its argument does.
    ///
    /// The sources of a phi are not set yet, and which one it takes depends on
    /// a condition, so it counts as different until
    /// [`FunctionBuilder::set_uniform`] says otherwise.
    fn finds_variation(&self, inst: &Inst) -> bool {
        match inst.op {
            Op::Phi => true,
            Op::Argument => {
                let (argument, _) = &self.arguments[inst.args[0] as usize];
                !matches!(
                    argument,
                    Argument::Buffer(_) | Argument::Texture(..) | Argument::Sampler(_)
                )
            }
            _ => {
                let mut varies = false;
                self.for_each_operand(inst, |operand| varies |= self.variation[operand as usize]);
                varies
            }
        }
    }

    /// Hide the blocks between the current one and `dominator`, the next one's.
    ///
    /// The dominator of the next block is one of those of the current block,
    /// as blocks nest, so every block is hidden once.
    fn leave_to(&mut self, dominator: u32) {
        debug_assert!(
            self.blocks[dominator as usize].is_visible,
            "a block starts where its dominator does not reach"
        );
        let mut at = self.current;
        while at != dominator && at != 0 {
            let block = &mut self.blocks[at as usize];
            block.is_visible = false;
            at = block.dominator;
        }
    }

    fn constant(&mut self, ty: Ty, bits: u32) -> Value {
        self.share(Inst::constant(ty, bits))
    }

    /// The value of an equal record the current block sees, or of a new one.
    fn share(&mut self, inst: Inst) -> Value {
        let is_constant = inst.is_constant();
        let at = match self.shared.find(&self.insts, &inst) {
            Lookup::Found(at, index, block) => {
                if is_constant || self.blocks[block as usize].is_visible {
                    return Value(index);
                }
                at
            }
            Lookup::Free(at) => at,
        };
        let value = self.push(inst);
        if is_constant {
            self.constants.push(value.0);
        }
        self.shared.insert(&self.insts, at, (value.0, self.current));
        value
    }

    fn push(&mut self, inst: Inst) -> Value {
        let at = count(self.insts.len());
        if !self.variation.is_empty() {
            self.variation.push(self.finds_variation(&inst));
        }
        self.insts.push(inst);
        Value(at)
    }
}

#[cfg(test)]
#[cfg(target_os = "macos")]
mod tests;
