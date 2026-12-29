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
        FunctionBuilder, Inst, LANE_NUMBERS, Op, POISON_CLIP_DISTANCES, UNDEF_OUTPUTS, lanes,
        poison_vector,
    },
    template::{
        self, ABBREV_FLOAT, ABBREV_INTEGER, ABBREV_NODE, ABBREV_SETTYPE, ENTRY_GROUPS,
        FIRST_ARGUMENT_GROUP, FIXED_CONSTANTS, FIXED_METADATA, MAX_FIXED_INT, NARROW, Tag, Text,
        Ty, WIDE, metadata_id, node_operand,
    },
};

/// Room for the constant parts and everything written once per module.
const BASE_BYTES: usize = 8192;
/// Room for one argument or output: its type, attributes, name and node.
const SIGNATURE_BYTES: usize = 128;
/// Room for one record: at most four insertions of 64 bits each.
const INST_BYTES: usize = 32;
/// Room for one listed operand.
const OPERAND_BYTES: usize = 8;

/// Record code of the block count of a function body.
const DECLARE_BLOCKS: u64 = 1;
/// Record code of a return.
const RETURN: u64 = 10;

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
/// `numbers` has an entry per record: zero for a record nothing needs, and
/// room for the value id of every other one.
#[must_use]
pub fn encode(function: &FunctionBuilder, numbers: &mut [u32], out: &mut [u8]) -> usize {
    let mut encoder = Encoder {
        function,
        numbers,
        writer: BitWriter::new(out),
        next: 0,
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
        let count = ENTRY_GROUPS.len() + (group - FIRST_ARGUMENT_GROUP) as usize;
        self.writer
            .begin_record(template::ATTRIBUTE_LIST_ENTRY, count);
        for group in ENTRY_GROUPS.into_iter().chain(FIRST_ARGUMENT_GROUP..group) {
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

    /// The records of the entry function, which takes the first id past the constants.
    fn functions(&mut self) {
        let extra = self.extra_ints();
        self.next = FIXED_CONSTANTS + (extra.end - extra.start);
        self.writer.push_packed(match self.function.stage() {
            Stage::Vertex => &template::VERTEX_FUNCTION,
            Stage::Pixel => &template::PIXEL_FUNCTION,
        });
        self.next += 1;
    }

    /// The nodes that bind the signature to the pipeline.
    fn metadata(&mut self) {
        let function = self.function;
        let entry = self.next - 1;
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
        self.writer.record(DECLARE_BLOCKS, &[1]);
        for (_, value) in function.arguments() {
            self.define(*value);
        }
        self.constants();
        for (at, inst) in (0..).zip(function.insts()) {
            if self.numbers[at as usize] != 0 {
                self.inst(at, inst);
            }
        }
        self.writer.end_block(&body);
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
                // The sign goes to the lowest bit, as bitcode stores integers.
                let value = i64::from(inst.args[0].cast_signed());
                let bits = (value.unsigned_abs() << 1) | u64::from(value < 0);
                self.writer.abbreviation(ABBREV_INTEGER);
                self.writer.vbr(bits, 6);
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

    fn inst(&mut self, at: u32, inst: &Inst) {
        match inst.op {
            Op::Vector => {
                let mut vector = self.numbers[poison_vector(inst.ty) as usize];
                let lanes = lanes(inst.ty).map_or(0, |(lanes, _)| lanes);
                for (lane, &part) in (LANE_NUMBERS..).zip(&inst.args[..lanes]) {
                    vector = self.insert_element(vector, part, lane);
                }
                self.numbers[at as usize] = vector;
            }
            Op::ClipDistances => {
                let [start, len, ..] = inst.args;
                let values = &self.function.operands()[start as usize..][..len as usize];
                let mut array = self.numbers[POISON_CLIP_DISTANCES as usize];
                for (member, &value) in (0..).zip(values) {
                    array = self.insert_value(array, value, member);
                }
                self.numbers[at as usize] = array;
            }
            Op::Return => self.ret(),
            // Arguments and constants have their ids already.
            _ => {}
        }
    }

    /// Return the outputs: nothing, one bare value, or the struct of all of them.
    fn ret(&mut self) {
        let value = match self.function.outputs() {
            [] => return self.writer.record(RETURN, &[]),
            [(_, value)] => self.numbers[*value as usize],
            outputs => {
                let mut result = self.numbers[UNDEF_OUTPUTS as usize];
                for (member, (_, value)) in (0..).zip(outputs) {
                    result = self.insert_value(result, *value, member);
                }
                result
            }
        };
        self.writer.record(RETURN, &[u64::from(self.next - value)]);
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
