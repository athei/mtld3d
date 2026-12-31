//! Encodes one function and its metadata around the constant module parts.
//!
//! The order of the blocks is the constant parts' order: attributes, types,
//! module constants, function records, metadata, the body, the string table.
//! Value ids start with the module constants, which are the same in every
//! module, then the functions, the arguments, the function's constants and its
//! instructions.

use std::ops::Range;

use super::{
    super::link::Semantic,
    bits::{BitWriter, Packed, count},
    signature::{Middle, Node, Parameter, Stage, fixed_name},
    ssa::{
        FunctionBuilder, Inst, LANE_NUMBERS, Op, POISON_CLIP_DISTANCES, Reach, UNDEF_OUTPUTS,
        lanes, poison_vector,
    },
    template::{
        self, ABBREV_FLOAT, ABBREV_INTEGER, ABBREV_NODE, ABBREV_SETTYPE, FIRST_ARGUMENT_GROUP,
        FIXED_CONSTANTS, FIXED_METADATA, Intrinsic, MAX_FIXED_INT, NARROW, Tag, Text, Ty, WIDE,
        metadata_id, node_operand,
    },
};

/// Room for the constant parts and everything else written once per module.
const BASE_BYTES: usize = template::FIXED_BYTES + 1024;
/// Room for one argument or output: its type, attributes, name and node.
const SIGNATURE_BYTES: usize = 128;
/// Room for one record: at most four insertions of 76 bits each.
const INST_BYTES: usize = 40;
/// Room for one listed operand.
const OPERAND_BYTES: usize = 8;

/// The numbers of the sign extension and of the reading of bits among the casts.
const SIGN_EXTEND: u64 = 2;
const BITCAST: u64 = 11;

/// Upper bound of the bytes [`encode`] writes for a function.
#[must_use]
pub const fn capacity(function: &FunctionBuilder) -> usize {
    BASE_BYTES
        + (function.arguments().len() + function.outputs().len()) * SIGNATURE_BYTES
        + function.insts().len() * INST_BYTES
        + function.operands().len() * OPERAND_BYTES
}

/// Write the module of `function` and return its length.
///
/// `numbers` and `reach` are what marking the function gave: an entry per
/// record, zero for one nothing needs, and room for the value id of the others.
#[must_use]
pub fn encode(
    function: &FunctionBuilder,
    reach: &Reach,
    numbers: &mut [u32],
    out: &mut [u8],
) -> usize {
    let mut encoder = Encoder {
        function,
        numbers,
        writer: BitWriter::new(out),
        next: 0,
        reach,
        callees: [0; Intrinsic::ALL.len()],
    };
    encoder.module();
    encoder.writer.position()
}

/// The state of one encoding.
struct Encoder<'a> {
    function: &'a FunctionBuilder,
    numbers: &'a mut [u32],
    writer: BitWriter<'a>,
    /// Id of the next value.
    next: u32,
    reach: &'a Reach,
    /// Value id of each declared intrinsic.
    callees: [u32; Intrinsic::ALL.len()],
}

impl Encoder<'_> {
    fn module(&mut self) {
        self.writer.copy(&template::HEAD);
        self.attributes();
        self.types();
        self.module_constants();
        self.functions();
        self.metadata();
        self.body();
        self.writer.end_block(&template::MODULE);
        self.writer.copy(&template::STRTAB);
        self.writer.align32();
    }

    /// The groups of the arguments and the attribute list of the entry function.
    fn attributes(&mut self) {
        let mut group = FIRST_ARGUMENT_GROUP;
        for (at, (argument, _)) in (1..).zip(self.function.arguments()) {
            let (abbreviation, reference) = match argument.parameter() {
                Parameter::Plain => continue,
                Parameter::Pointer => (template::GROUP_POINTER, None),
                Parameter::Reference(align, size) => {
                    (template::GROUP_REFERENCE, Some((align, size)))
                }
                Parameter::Sampler => (template::GROUP_SAMPLER, None),
            };
            let head = Packed::new(abbreviation, NARROW)
                .then(&Packed::vbr6(group))
                .then(&Packed::vbr6(at));
            self.writer.push_packed(&head);
            if let Some((align, size)) = reference {
                self.writer
                    .push_packed(&Packed::vbr6(align).then(&Packed::vbr6(size)));
            }
            group += 1;
        }
        self.writer.end_block(&template::GROUPS);

        let lists = self.writer.enter_block(template::PARAMATTR_BLOCK, NARROW);
        self.writer.copy(&template::ATTRIBUTE_LISTS_BODY);
        let groups = self.reach.effects().groups(self.function.is_finite());
        let count = groups.len() + (group - FIRST_ARGUMENT_GROUP) as usize;
        self.writer
            .begin_record(template::ATTRIBUTE_LIST_ENTRY, count);
        for group in groups.into_iter().chain(FIRST_ARGUMENT_GROUP..group) {
            self.writer.push_packed(&Packed::vbr6(group));
        }
        self.writer.end_block(&lists);
    }

    /// The type table, which ends with the types of the signature.
    fn types(&mut self) {
        let types = self.writer.enter_block(template::TYPE_BLOCK, WIDE);
        self.writer.copy(&template::TYPES_BODY);
        let distances = self.function.clip_distances().max(1);
        self.writer.record(
            template::TYPE_ARRAY,
            &[u64::from(distances), Ty::F32 as u64],
        );
        let outputs = self.function.outputs();
        self.writer
            .begin_record(template::TYPE_STRUCT, 1 + outputs.len());
        self.writer.vbr(1, 6);
        for (output, _) in outputs {
            self.type_operand(output.ty());
        }
        let arguments = self.function.arguments();
        self.writer
            .begin_record(template::TYPE_FUNCTION, 2 + arguments.len());
        self.writer.vbr(0, 6);
        self.type_operand(self.result_type());
        for (argument, _) in arguments {
            self.type_operand(argument.ty());
        }
        self.writer
            .record(template::TYPE_POINTER, &[Ty::Entry as u64, 0]);
        self.writer.end_block(&types);
    }

    const fn type_operand(&mut self, ty: Ty) {
        self.writer.push_packed(&Packed::vbr6(ty as u32));
    }

    /// The bare type of a single output, or the struct of all of them.
    const fn result_type(&self) -> Ty {
        match self.function.outputs() {
            [] => Ty::Void,
            [(output, _)] => output.ty(),
            _ => Ty::Outputs,
        }
    }

    /// The constants metadata names, extended to the index of the last argument.
    fn module_constants(&mut self) {
        let constants = self.writer.enter_block(template::CONSTANTS_BLOCK, WIDE);
        self.writer.copy(&template::CONSTANTS_BODY);
        for value in self.extra_ints() {
            self.writer.push_packed(&template::int_record(value));
        }
        self.writer.end_block(&constants);
    }

    /// The argument indices past the fixed `i32` constants.
    fn extra_ints(&self) -> Range<u32> {
        let first = MAX_FIXED_INT + 1;
        first..count(self.function.arguments().len()).max(first)
    }

    /// The value id of the entry function.
    fn entry_id(&self) -> u32 {
        let extra = self.extra_ints();
        FIXED_CONSTANTS + (extra.end - extra.start)
    }

    /// The records of the entry function, the first past the constants, and of the calls.
    fn functions(&mut self) {
        self.next = self.entry_id();
        self.writer.push_packed(match self.function.stage() {
            Stage::Vertex => &template::VERTEX_FUNCTION,
            Stage::Pixel => &template::PIXEL_FUNCTION,
        });
        self.next += 1;
        let mut calls = self.reach.calls;
        while calls != 0 {
            let at = calls.trailing_zeros() as usize;
            calls &= calls - 1;
            self.writer
                .push_packed(&template::INTRINSICS[at].declaration);
            self.callees[at] = self.take_id();
        }
    }

    /// The nodes that bind the signature to the pipeline.
    fn metadata(&mut self) {
        let function = self.function;
        let entry = self.entry_id();
        let block = self.writer.enter_block(template::METADATA_BLOCK, WIDE);
        self.writer.copy(&template::METADATA_BODY);
        let mut ids = Ids {
            name: FIXED_METADATA,
            ints: FIXED_METADATA,
        };
        for (output, _) in function.outputs() {
            self.name(&output.node(0), &mut ids.ints);
        }
        for (argument, _) in function.arguments() {
            self.name(&argument.node(), &mut ids.ints);
        }
        let extra = self.extra_ints();
        for constant in FIXED_CONSTANTS..FIXED_CONSTANTS + (extra.end - extra.start) {
            self.writer.push_packed(&template::int_value(constant));
        }

        let outputs = ids.ints + (extra.end - extra.start);
        for (output, _) in function.outputs() {
            let node = output.node(function.clip_distances());
            self.node(None, &node, false, &mut ids);
        }
        let output_list = outputs + count(function.outputs().len());
        self.list(outputs..output_list);

        let inputs = output_list + 1;
        for (at, (argument, value)) in (0..).zip(function.arguments()) {
            let is_unused = self.numbers[*value as usize] == 0;
            self.node(Some(at), &argument.node(), is_unused, &mut ids);
        }
        let input_list = inputs + count(function.arguments().len());
        self.list(inputs..input_list);

        let value = input_list + 1;
        self.writer.record(
            template::METADATA_VALUE,
            &[Ty::EntryPtr as u64, u64::from(entry)],
        );
        self.writer.abbreviation(ABBREV_NODE);
        self.writer.vbr(3, 6);
        for id in [value, output_list, input_list] {
            self.writer.push_packed(&node_operand(id));
        }
        let list = match function.stage() {
            Stage::Vertex => "air.vertex",
            Stage::Pixel => "air.fragment",
        };
        template::write_text(&mut self.writer, template::METADATA_NAME, list);
        self.writer
            .record(template::METADATA_NAMED_NODE, &[u64::from(value + 1)]);
        self.writer.end_block(&block);
    }

    /// Write the string of a varying outside the fixed set and count it in `next`.
    fn name(&mut self, node: &Node, next: &mut u32) {
        if let Middle::Name(semantic) = node.middle
            && fixed_name(semantic).is_none()
        {
            let name = VaryingName::new(semantic);
            let name = name.as_bytes();
            self.writer
                .begin_record(template::METADATA_STRING, name.len());
            for &byte in name {
                self.writer.push_packed(&Packed::vbr6(u32::from(byte)));
            }
            *next += 1;
        }
    }

    /// Write a node: the argument index, the operands, and a mark on an unused argument.
    fn node(&mut self, argument: Option<u32>, node: &Node, is_unused: bool, ids: &mut Ids) {
        let middle = match node.middle {
            Middle::None => None,
            Middle::Int(value) => Some(metadata_id(&Tag::Int(value))),
            Middle::Name(semantic) => Some(fixed_name(semantic).unwrap_or_else(|| {
                ids.name += 1;
                ids.name - 1
            })),
        };
        let operands = node.before.count()
            + node.after.count()
            + u32::from(argument.is_some())
            + u32::from(middle.is_some())
            + u32::from(is_unused);
        self.writer.abbreviation(ABBREV_NODE);
        self.writer.push_packed(&Packed::vbr6(operands));
        if let Some(at) = argument {
            let id = if at <= MAX_FIXED_INT {
                metadata_id(&Tag::Int(at))
            } else {
                ids.ints + (at - MAX_FIXED_INT - 1)
            };
            self.writer.push_packed(&node_operand(id));
        }
        node.before.write(&mut self.writer);
        if let Some(id) = middle {
            self.writer.push_packed(&node_operand(id));
        }
        node.after.write(&mut self.writer);
        if is_unused {
            self.writer
                .push_packed(&const { node_operand(metadata_id(&Tag::Text(Text::ArgUnused))) });
        }
    }

    /// Write a node listing consecutive ids.
    fn list(&mut self, ids: Range<u32>) {
        self.writer.abbreviation(ABBREV_NODE);
        self.writer.push_packed(&Packed::vbr6(ids.end - ids.start));
        for id in ids {
            self.writer.push_packed(&node_operand(id));
        }
    }

    /// The function: its constants, then its instructions.
    fn body(&mut self) {
        let function = self.function;
        let body = self.writer.enter_block(template::FUNCTION_BLOCK, WIDE);
        self.writer
            .record(template::INST_BLOCKS, &[u64::from(function.block_count())]);
        for (_, value) in function.arguments() {
            self.define(*value);
        }
        self.constants();
        if function.names_later_values() {
            self.number_insts();
        }
        for (at, inst) in (0..).zip(function.insts()) {
            if self.numbers[at as usize] != 0 {
                self.inst(at, inst);
            }
        }
        self.writer.end_block(&body);
    }

    /// Number every instruction ahead of writing it, for phis that name later ones.
    fn number_insts(&mut self) {
        let mut next = self.next;
        for (inst, number) in self.function.insts().iter().zip(&mut *self.numbers) {
            let values = match inst.op {
                _ if *number == 0 || inst.is_constant() || inst.op == Op::Argument => continue,
                Op::Vector => lanes(inst.ty).map_or(0, |(lanes, _)| count(lanes)),
                Op::ClipDistances => inst.args[1],
                _ => u32::from(inst.ty != Ty::Void),
            };
            if values != 0 {
                next += values;
                *number = next - 1;
            }
        }
    }

    /// The constants the function needs, in the order it first named them.
    fn constants(&mut self) {
        let function = self.function;
        let block = self.writer.enter_block(template::CONSTANTS_BLOCK, WIDE);
        let mut current = Ty::Void;
        for &at in function.constants() {
            if self.numbers[at as usize] == 0 {
                continue;
            }
            let inst = &function.insts()[at as usize];
            if inst.ty != current {
                current = inst.ty;
                self.writer.push_packed(
                    &Packed::new(ABBREV_SETTYPE, WIDE).then(&Packed::vbr6(current as u32)),
                );
            }
            self.constant(inst);
            self.define(at);
        }
        self.writer.end_block(&block);
    }

    fn constant(&mut self, inst: &Inst) {
        match inst.op {
            Op::Constant if inst.ty == Ty::F32 => {
                let bits = Packed::new(u64::from(inst.args[0]), 32);
                self.writer
                    .push_packed(&Packed::new(ABBREV_FLOAT, WIDE).then(&bits));
            }
            Op::Constant => {
                let value = i64::from(inst.args[0].cast_signed());
                self.writer.abbreviation(ABBREV_INTEGER);
                self.writer.vbr(signed(value), 6);
            }
            Op::Undef => self.writer.record(template::CONSTANT_UNDEF, &[]),
            Op::Poison => self.writer.record(template::CONSTANT_POISON, &[]),
            Op::ConstantVector => {
                let lanes = lanes(inst.ty).map_or(0, |(lanes, _)| lanes);
                self.writer.begin_record(template::CONSTANT_DATA, lanes);
                for &lane in &inst.args[..lanes] {
                    let bits = self.function.insts()[lane as usize].args[0];
                    self.writer.push_packed(&Packed::vbr6(bits));
                }
            }
            _ => self.writer.record(template::CONSTANT_NULL, &[]),
        }
    }

    /// Write a record and give it its value id.
    fn inst(&mut self, at: u32, inst: &Inst) {
        let [a, b, c, _] = inst.args;
        let aux = u64::from(inst.aux);
        match inst.op {
            // These have their ids already.
            Op::Constant
            | Op::Zero
            | Op::Undef
            | Op::Poison
            | Op::ConstantVector
            | Op::Argument
            // The branch before a block ended the last one.
            | Op::Block => return,
            Op::Vector => {
                let mut vector = self.numbers[poison_vector(inst.ty) as usize];
                for (lane, &part) in (LANE_NUMBERS..).zip(inst.values()) {
                    vector = self.insert_element(vector, part, lane);
                }
                self.numbers[at as usize] = vector;
                return;
            }
            Op::ClipDistances => {
                let mut array = self.numbers[POISON_CLIP_DISTANCES as usize];
                for (member, &value) in (0..).zip(self.function.listed(inst)) {
                    array = self.insert_value(array, value, member);
                }
                self.numbers[at as usize] = array;
                return;
            }
            Op::Branch => return self.branch(a, None),
            Op::BranchIf => return self.branch(b, Some((c, a))),
            Op::Discard => return self.call(Intrinsic::Discard as usize, &[]),
            Op::Return => return self.ret(),
            Op::FloatBinary => {
                let record = self
                    .binary(template::ABBREV_BINARY, a, b)
                    .then(&Packed::new(aux, 3));
                self.writer.push_packed(&record);
            }
            Op::FloatCompare => {
                let record = self
                    .binary(template::ABBREV_COMPARE, a, b)
                    .then(&Packed::new(aux, 4));
                self.writer.push_packed(&record);
            }
            Op::Negate => self.unary(template::ABBREV_NEGATE, a),
            Op::FirstMember => self.unary(template::ABBREV_EXTRACT_VALUE, a),
            Op::Extract => {
                let lane = LANE_NUMBERS + u32::from(inst.aux);
                let record = self.binary(template::ABBREV_EXTRACT_ELEMENT, a, lane);
                self.writer.push_packed(&record);
            }
            Op::IntBinary => {
                let [op, flags] = inst.aux.to_le_bytes();
                let operands = [self.distance(a), self.distance(b), op.into(), flags.into()];
                let len = if flags == 0 { 3 } else { 4 };
                self.writer.record(template::INST_BINARY, &operands[..len]);
            }
            Op::IntCompare => self.writer.record(
                template::INST_COMPARE,
                &[self.distance(a), self.distance(b), aux],
            ),
            Op::SignExtend => self.writer.record(
                template::INST_CAST,
                &[self.distance(a), Ty::I64 as u64, SIGN_EXTEND],
            ),
            Op::Bitcast => self.writer.record(
                template::INST_CAST,
                &[self.distance(a), inst.ty as u64, BITCAST],
            ),
            Op::Select if inst.ty == Ty::F32 => {
                let record = self.binary(template::ABBREV_SELECT, b, c);
                self.writer.push_packed(&record);
                self.writer.push_packed(&self.operand(a));
            }
            Op::Select => self.writer.record(
                template::INST_SELECT,
                &[self.distance(b), self.distance(c), self.distance(a)],
            ),
            Op::Element => self.element(inst),
            Op::Load => {
                let head = Packed::new(template::ABBREV_LOAD, WIDE)
                    .then(&self.operand(a))
                    .then(&Packed::vbr6(inst.ty as u32))
                    .then(&Packed::new(alignment(inst.ty), 4));
                self.writer.push_packed(&head);
            }
            Op::Call => self.call(usize::from(inst.aux), inst.values()),
            Op::CallList => self.call(usize::from(inst.aux), self.function.listed(inst)),
            Op::Phi => self.phi(inst),
        }
        self.define(at);
    }

    /// An abbreviated record of one operand.
    const fn unary(&mut self, abbreviation: u64, a: u32) {
        let record = Packed::new(abbreviation, WIDE).then(&self.operand(a));
        self.writer.push_packed(&record);
    }

    /// The head of an abbreviated record with two operands.
    const fn binary(&self, abbreviation: u64, a: u32, b: u32) -> Packed {
        Packed::new(abbreviation, WIDE)
            .then(&self.operand(a))
            .then(&self.operand(b))
    }

    fn element(&mut self, inst: &Inst) {
        let operands = inst.values();
        let source = match self.function.insts()[inst.args[0] as usize].ty {
            Ty::F32Ptr => Ty::F32,
            Ty::V2F32Ptr => Ty::V2F32,
            Ty::I32Ptr => Ty::I32,
            Ty::V4I32Ptr => Ty::V4I32,
            Ty::PosFixupPtr => Ty::PosFixup,
            Ty::VsDrawPtr => Ty::VsDraw,
            Ty::PsDrawPtr => Ty::PsDraw,
            _ => Ty::V4F32,
        };
        let head = Packed::new(template::ABBREV_ELEMENT, WIDE)
            .then(&Packed::vbr6(source as u32))
            .then(&Packed::vbr6(count(operands.len())));
        self.writer.push_packed(&head);
        for &arg in operands {
            self.writer.push_packed(&self.operand(arg));
        }
    }

    /// Call the intrinsic at `at`.
    fn call(&mut self, at: usize, arguments: &[u32]) {
        let head = template::INTRINSICS[at]
            .call
            .then(&Packed::vbr6(self.next - self.callees[at]));
        self.writer.push_packed(&head);
        self.writer
            .push_packed(&Packed::vbr6(count(arguments.len())));
        for &argument in arguments {
            self.writer.push_packed(&self.operand(argument));
        }
    }

    /// Jump to `then`, or to another block where a condition does not hold.
    fn branch(&mut self, then: u32, otherwise: Option<(u32, u32)>) {
        let position = |block| u64::from(self.function.block_position(block));
        match otherwise {
            None => self.writer.record(template::INST_BRANCH, &[position(then)]),
            Some((block, condition)) => {
                let operands = [position(then), position(block), self.distance(condition)];
                self.writer.record(template::INST_BRANCH, &operands);
            }
        }
    }

    fn phi(&mut self, inst: &Inst) {
        let sources = self.function.listed(inst);
        self.writer
            .begin_record(template::INST_PHI, 1 + sources.len());
        self.type_operand(inst.ty);
        for &[value, block] in sources.as_chunks().0 {
            let distance = i64::from(self.next) - i64::from(self.numbers[value as usize]);
            self.writer.vbr(signed(distance), 6);
            self.writer
                .push_packed(&Packed::vbr6(self.function.block_position(block)));
        }
    }

    /// Return the outputs: nothing, one bare value, or the struct of all of them.
    fn ret(&mut self) {
        let value = match self.function.outputs() {
            [] => return self.writer.record(template::INST_RETURN, &[]),
            [(_, value)] => self.numbers[*value as usize],
            outputs => {
                let mut result = self.numbers[UNDEF_OUTPUTS as usize];
                for (member, (_, value)) in (0..).zip(outputs) {
                    result = self.insert_value(result, *value, member);
                }
                result
            }
        };
        self.writer
            .record(template::INST_RETURN, &[u64::from(self.next - value)]);
    }

    const fn insert_element(&mut self, vector: u32, part: u32, lane: u32) -> u32 {
        let head = Packed::new(template::ABBREV_INSERT_ELEMENT, WIDE)
            .then(&Packed::vbr6(self.next - vector))
            .then(&self.operand(part));
        self.writer.push_packed(&head);
        self.writer.push_packed(&self.operand(lane));
        self.take_id()
    }

    const fn insert_value(&mut self, aggregate: u32, part: u32, member: u32) -> u32 {
        let head = Packed::new(template::ABBREV_INSERT_VALUE, WIDE)
            .then(&Packed::vbr6(self.next - aggregate))
            .then(&self.operand(part));
        self.writer.push_packed(&head);
        self.writer.push_packed(&Packed::vbr6(member));
        self.take_id()
    }

    /// The same distance as an operand of an unabbreviated record.
    const fn distance(&self, at: u32) -> u64 {
        (self.next - self.numbers[at as usize]) as u64
    }

    /// An operand: the distance from the next value back to the operand's.
    const fn operand(&self, at: u32) -> Packed {
        Packed::vbr6(self.next - self.numbers[at as usize])
    }

    /// Give the record at `at` the next value id.
    const fn define(&mut self, at: u32) {
        self.numbers[at as usize] = self.take_id();
    }

    const fn take_id(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }
}

/// A signed value as bitcode stores it: the sign goes to the lowest bit.
const fn signed(value: i64) -> u64 {
    (value.unsigned_abs() << 1) | (value < 0) as u64
}

/// The alignment of a value in a buffer: one more than its power of two.
const fn alignment(ty: Ty) -> u64 {
    match ty {
        Ty::F32 | Ty::I32 => 3,
        Ty::V2F32 => 4,
        _ => 5,
    }
}

/// Metadata ids handed out while the nodes are written.
struct Ids {
    /// The next name outside the fixed set.
    name: u32,
    /// The first `i32` past the fixed ones.
    ints: u32,
}

/// The name MSL gives a `float4` member: `generated(7normal0Dv4_f)`.
struct VaryingName {
    bytes: [u8; Self::MAX],
    len: usize,
}

impl VaryingName {
    /// Longer than the longest usage name with everything around it.
    const MAX: usize = 40;

    fn new(semantic: Semantic) -> Self {
        let usage = semantic.usage_name().as_bytes();
        let index = semantic.index();
        let mut name = Self {
            bytes: [0; Self::MAX],
            len: 0,
        };
        let member = usage.len() + if index < 10 { 1 } else { 2 };
        name.append(b"generated(");
        name.number(member.to_le_bytes()[0]);
        name.append(usage);
        name.number(index);
        name.append(b"Dv4_f)");
        name
    }

    fn append(&mut self, bytes: &[u8]) {
        self.bytes[self.len..][..bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
    }

    /// Append a number below one hundred.
    fn number(&mut self, value: u8) {
        if value >= 10 {
            self.append(&[b'0' + value / 10]);
        }
        self.append(&[b'0' + value % 10]);
    }

    fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}
