//! Runs a shader by the rules of D3D9.
//!
//! It works on the parsed program, which it nests into blocks, and shares
//! nothing with the emitter behind that. Pixels run in quads, side by side,
//! because a derivative is the difference between neighbours; a vertex runs
//! alone. Every number has a bound ([`super::number`]). Where the bound leaves
//! a branch open, everything the branch may write is unknown behind it.
//!
//! Registers are kept by kind and number, the same for every model. What only
//! the pixel shaders of model 1 have is in [`stages`].

use std::{collections::BTreeMap, iter::Peekable, slice::Iter};

use stages::Stages;

use super::{
    super::image::Image,
    arithmetic::{self, Options, Rules, compute, integers, matrix_rows},
    exceptions,
    number::{Number, Row, Truth, ZERO_ROW},
    textures::{Level, Quad, Slot},
};
use crate::dxso::{
    DxsoProgram, RegKind, ShaderType,
    ir::{
        DstMods, DstOperand, InstrFlags, Instruction, Register, RelativeAddr, SrcModifier,
        SrcOperand,
    },
    opcode::Opcode,
};

mod stages;

/// Constants of a hardware vertex shader, and of one with a register past them.
const FILES: [i32; 2] = [256, 8192];

/// The pixels of a quad, one bit each: right is bit 0, down is bit 1.
type Mask = u8;

/// Registers by kind and number.
pub type Registers = BTreeMap<(RegKind, u16), Row>;

/// What a shader reads besides its registers.
pub struct Constants<'a> {
    /// The rows of the constant buffer, also outside the file.
    pub float: &'a dyn Fn(i32) -> Row,
    pub int: [[i32; 4]; 16],
    /// Bit `n` is `bn`.
    pub bool: u32,
    /// The sampler slots with the textures bound to them.
    pub slots: &'a dyn Fn(u16) -> Slot,
    /// Per stage of model 1: the bump matrix, then luminance scale and offset.
    pub bump: [[f32; 4]; 16],
}

/// One pixel or vertex.
pub struct Thread {
    /// The inputs and what the shader wrote; a register nothing wrote reads zero.
    ///
    /// D3D9 forbids such a read, and zero is what the project gives.
    pub registers: Registers,
    predicate: Option<[Truth; 4]>,
    pub fate: Fate,
    /// The texture stages, in a pixel shader of model 1.
    stages: Option<Stages>,
    /// The register the last instruction wrote and what it held before.
    replaced: Option<Replaced>,
}

type Replaced = ((RegKind, u16), Row);

bitflags::bitflags! {
    /// What sets a pixel apart from its neighbours.
    // Copy: one byte, tested for every instruction.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub struct Fate: u8 {
        const KILLED = 1 << 0;
        /// It may have been killed: a number that is not known decides.
        const OPEN = 1 << 1;
        /// A neighbour belongs to another triangle, so its registers are not the ones shown.
        const APART = 1 << 2;
    }
}

impl Thread {
    pub const fn new(registers: Registers) -> Self {
        Self {
            registers,
            predicate: None,
            fate: Fate::empty(),
            stages: None,
            replaced: None,
        }
    }

    /// Swap a register with a former value of it.
    fn exchange(&mut self, (register, row): &mut Replaced) {
        let current = self.registers.entry(*register).or_insert(ZERO_ROW);
        std::mem::swap(current, row);
    }

    /// Make unknown the lanes a write to an output may change that nobody knows the number of.
    fn forget_outputs(&mut self, dst: DstOperand) {
        let registers = self.registers.iter_mut();
        for (_, row) in registers.filter(|((kind, _), _)| *kind == dst.reg.kind) {
            for (lane, number) in (0..).zip(row) {
                if dst.write_mask.covers(lane) {
                    *number = Number::UNKNOWN;
                }
            }
        }
    }

    const fn is_killed(&self) -> bool {
        self.fate.contains(Fate::KILLED)
    }

    /// Whether the shader keeps the pixel.
    pub const fn survives(&self) -> Truth {
        if self.is_killed() {
            Truth::No
        } else if self.fate.contains(Fate::OPEN) {
            Truth::Open
        } else {
            Truth::Yes
        }
    }
}

/// A piece of a shader.
enum Statement<'a> {
    Plain(&'a Instruction),
    If {
        condition: &'a Instruction,
        yes: Vec<Self>,
        no: Vec<Self>,
    },
    Loop {
        start: &'a Instruction,
        body: Vec<Self>,
    },
    Break(&'a Instruction),
    Call(&'a Instruction),
}

/// A shader as nested blocks.
pub struct Shader<'a> {
    main: Vec<Statement<'a>>,
    subroutines: BTreeMap<u32, Vec<Statement<'a>>>,
    /// The constants the shader defines; the last definition of one counts.
    float: BTreeMap<i32, Row>,
    int: BTreeMap<u16, [i32; 4]>,
    bool: BTreeMap<u16, bool>,
    /// The rows of the constant file.
    file: i32,
    kind: ShaderType,
}

type Tokens<'a> = Peekable<Iter<'a, Instruction>>;

fn block<'a>(tokens: &mut Tokens<'a>) -> Vec<Statement<'a>> {
    let ends = |instruction: &&Instruction| {
        matches!(
            instruction.opcode,
            Opcode::Else | Opcode::EndIf | Opcode::EndLoop | Opcode::EndRep
        )
    };
    let mut statements = Vec::new();
    while let Some(instruction) = tokens.next_if(|next| !ends(next)) {
        statements.push(match instruction.opcode {
            Opcode::If | Opcode::Ifc => {
                let yes = block(tokens);
                let has_else = tokens.next().expect("the end of an if").opcode == Opcode::Else;
                let no = if has_else { block(tokens) } else { Vec::new() };
                if has_else {
                    tokens.next().expect("the end of an else");
                }
                Statement::If {
                    condition: instruction,
                    yes,
                    no,
                }
            }
            Opcode::Loop | Opcode::Rep => {
                let body = block(tokens);
                tokens.next().expect("the end of a loop");
                Statement::Loop {
                    start: instruction,
                    body,
                }
            }
            Opcode::Break | Opcode::BreakC | Opcode::BreakP => Statement::Break(instruction),
            Opcode::Call | Opcode::CallNz => Statement::Call(instruction),
            _ => Statement::Plain(instruction),
        });
    }
    statements
}

fn whole(instructions: &[Instruction]) -> Vec<Statement<'_>> {
    let mut tokens = instructions.iter().peekable();
    let statements = block(&mut tokens);
    assert!(tokens.next().is_none(), "a block ends that never began");
    statements
}

impl<'a> Shader<'a> {
    pub fn new(program: &'a DxsoProgram) -> Self {
        let last = |index: u16| i32::from(index);
        let is_large = program
            .max_float_register()
            .is_some_and(|index| last(index) >= FILES[0]);
        let subroutines = program.subroutines.iter();
        let float = program.def_constants.iter();
        let int = program.def_int_constants.iter();
        let bool = program.def_bool_constants.iter();
        Self {
            main: whole(&program.instructions),
            subroutines: subroutines
                .map(|(&label, body)| (label, whole(body)))
                .collect(),
            float: float
                .map(|definition| {
                    let row = super::number::row(definition.value);
                    (last(definition.reg.index), row)
                })
                .collect(),
            int: int
                .map(|definition| (definition.reg.index, definition.value))
                .collect(),
            bool: bool
                .map(|definition| (definition.reg.index, definition.value))
                .collect(),
            file: FILES[usize::from(is_large)],
            kind: program.shader_type,
        }
    }

    /// Run one vertex, or the four pixels of a quad.
    ///
    /// Returns the instructions it took, or `None` past the limit, where
    /// nothing is known about the result.
    pub fn run(
        &self,
        constants: &Constants<'_>,
        rules: Rules,
        threads: &mut [Thread],
    ) -> Option<usize> {
        if self.kind == ShaderType::Pixel && rules.major == 1 {
            for thread in &mut *threads {
                thread.stages = Some(Stages::new(&thread.registers));
            }
        }
        let mut machine = Machine {
            shader: self,
            constants,
            rules,
            threads,
            counters: Vec::new(),
            loops: vec![Round::default()],
            steps: 0,
        };
        let all = machine.all();
        machine.run(&self.main, all);
        (machine.steps < MOST_STEPS).then_some(machine.steps)
    }
}

/// Instructions after which a run ends.
const MOST_STEPS: usize = 20_000;

struct Machine<'a> {
    shader: &'a Shader<'a>,
    constants: &'a Constants<'a>,
    rules: Rules,
    threads: &'a mut [Thread],
    /// `aL` of the loops around the statement, the innermost last.
    counters: Vec<i32>,
    /// The shader itself and the loops around the statement, the innermost last.
    loops: Vec<Round>,
    steps: usize,
}

/// The pixels that do not run the rest of a loop.
#[derive(Default)]
struct Round {
    left: Mask,
    /// Those that left it or not.
    lost: Mask,
}

const fn has(mask: Mask, index: usize) -> bool {
    mask & (1 << index) != 0
}

impl<'a> Machine<'a> {
    fn all(&self) -> Mask {
        if self.threads.len() == 1 { 1 } else { 0b1111 }
    }

    /// The pixels of `mask` that go on; a killed one does, for its neighbours.
    fn live(&self, mask: Mask) -> Mask {
        let round = self.loops.last().expect("the round of the shader");
        mask & !(round.left | round.lost)
    }

    fn innermost(&mut self) -> &mut Round {
        self.loops.last_mut().expect("the round of the shader")
    }

    fn run(&mut self, statements: &[Statement<'_>], mask: Mask) {
        for statement in statements {
            let live = self.live(mask);
            if live == 0 || self.steps >= MOST_STEPS {
                return;
            }
            self.steps += 1;
            match statement {
                Statement::Plain(instruction) => self.execute(instruction, live),
                Statement::If { condition, yes, no } => {
                    let [holds, open] = self.holds(condition, live);
                    self.run(yes, holds);
                    self.run(no, live & !holds & !open);
                    self.forget(yes, open, false);
                    self.forget(no, open, false);
                }
                Statement::Loop { start, body } => self.repeat(start, body, live),
                Statement::Break(instruction) => {
                    let [leaves, open] = self.holds(instruction, live);
                    let round = self.innermost();
                    round.left |= leaves;
                    round.lost |= open;
                }
                Statement::Call(instruction) => {
                    let [holds, open] = self.holds(instruction, live);
                    let body = self.subroutine(instruction);
                    self.run(body, holds);
                    self.forget(body, open, false);
                }
            }
        }
    }

    fn subroutine(&self, call: &Instruction) -> &'a [Statement<'a>] {
        &self.shader.subroutines[&call.srcs[0].reg.index.into()]
    }

    /// Make unknown what `statements` may change in pixels that run them or not.
    ///
    /// A `break` counts unless it belongs to a loop among the statements.
    fn forget(&mut self, statements: &[Statement<'_>], mask: Mask, is_in_loop: bool) {
        if mask == 0 {
            return;
        }
        for statement in statements {
            match statement {
                Statement::Plain(instruction) => self.forget_result(instruction, mask),
                Statement::If { yes, no, .. } => {
                    self.forget(yes, mask, is_in_loop);
                    self.forget(no, mask, is_in_loop);
                }
                Statement::Loop { body, .. } => self.forget(body, mask, true),
                Statement::Break(_) if is_in_loop => {}
                Statement::Break(_) => self.innermost().lost |= mask,
                Statement::Call(instruction) => {
                    let body = self.subroutine(instruction);
                    self.forget(body, mask, is_in_loop);
                }
            }
        }
    }

    fn forget_result(&mut self, instruction: &Instruction, mask: Mask) {
        let Some(dst) = instruction.dst else {
            return;
        };
        if dst.rel_addr.is_some() {
            for index in (0..self.threads.len()).filter(|&index| has(mask, index)) {
                self.threads[index].forget_outputs(dst);
            }
            return;
        }
        let threads = self.threads.iter_mut().enumerate();
        for (_, thread) in threads.filter(|&(index, _)| has(mask, index)) {
            if instruction.opcode == Opcode::TexKill {
                thread.fate |= Fate::OPEN;
                continue;
            }
            let lanes = (0..4_u8).filter(|&lane| dst.write_mask.covers(lane));
            if instruction.opcode == Opcode::SetP {
                let predicate = thread.predicate.get_or_insert([Truth::No; 4]);
                lanes.for_each(|lane| predicate[usize::from(lane)] = Truth::Open);
            } else {
                let name = (dst.reg.kind, dst.reg.index);
                let register = thread.registers.entry(name).or_insert(ZERO_ROW);
                lanes.for_each(|lane| register[usize::from(lane)] = Number::UNKNOWN);
            }
        }
    }

    /// Run the body of a loop as often as its integer constant says.
    ///
    /// D3D9 allows counts from 0 to 255 and leaves others open; the project
    /// limits them to that range.
    fn repeat(&mut self, start: &Instruction, body: &[Statement<'_>], mask: Mask) {
        let count = start
            .srcs
            .iter()
            .find(|src| src.reg.kind == RegKind::ConstInt);
        let [count, first, step, _] = self.int(count.expect("the count of a loop").reg.index);
        let is_counted = start.opcode == Opcode::Loop;
        self.loops.push(Round::default());
        if is_counted {
            self.counters.push(first);
        }
        for _ in 0..count.clamp(0, 255) {
            if self.live(mask) == 0 {
                break;
            }
            self.run(body, mask);
            if is_counted {
                *self.counters.last_mut().expect("the counter of the loop") += step;
            }
        }
        if is_counted {
            self.counters.pop();
        }
        let round = self.loops.pop().expect("the round of the loop");
        self.forget(body, round.lost, true);
    }

    /// The pixels where the condition of a branch holds, and those where it is open.
    fn holds(&self, instruction: &Instruction, mask: Mask) -> [Mask; 2] {
        let truth = |index: usize| -> Truth {
            // The condition of a call comes after its label.
            let condition = match instruction.opcode {
                Opcode::Call | Opcode::Break => return Truth::Yes,
                Opcode::CallNz => &instruction.srcs[1],
                _ => &instruction.srcs[0],
            };
            if let Some(function) = instruction.cmp_func {
                let [a, b] = [0, 1].map(|at| self.read(index, &instruction.srcs[at])[3]);
                return arithmetic::compare(function, a, b);
            }
            self.condition(index, condition)
        };
        let [mut holds, mut open] = [0, 0];
        for index in (0..self.threads.len()).filter(|&index| has(mask, index)) {
            match truth(index) {
                Truth::Yes => holds |= 1 << index,
                Truth::No => {}
                Truth::Open => open |= 1 << index,
            }
        }
        [holds, open]
    }

    /// A boolean constant or a lane of the predicate, negated where the operand says so.
    fn condition(&self, index: usize, operand: &SrcOperand) -> Truth {
        if operand.reg.kind == RegKind::Predicate {
            return self.predicate(index, operand)[3];
        }
        let value = self.bool(operand.reg.index);
        Truth::from(value != (operand.modifier == SrcModifier::Not))
    }

    fn predicate(&self, index: usize, operand: &SrcOperand) -> [Truth; 4] {
        // Before a `setp` the register is undefined; the project has it false.
        let lanes = self.threads[index].predicate.unwrap_or([Truth::No; 4]);
        operand.swizzle.0.map(|lane| {
            let truth = lanes[usize::from(lane)];
            if operand.modifier == SrcModifier::Not {
                truth.not()
            } else {
                truth
            }
        })
    }

    fn int(&self, index: u16) -> [i32; 4] {
        let defined = self.shader.int.get(&index).copied();
        defined.unwrap_or_else(|| self.constants.int[usize::from(index)])
    }

    fn bool(&self, index: u16) -> bool {
        let defined = self.shader.bool.get(&index).copied();
        defined.unwrap_or(self.constants.bool & (1 << index) != 0)
    }

    /// A row of the constant file under the definitions of the shader.
    ///
    /// D3D9 leaves an index outside the file open. A shader without
    /// definitions reads on in the buffer. With them the project keeps the
    /// index inside the file, where it reads the buffer, not a definition.
    fn float(&self, index: i32) -> Row {
        if let Some(defined) = self.shader.float.get(&index) {
            return *defined;
        }
        let is_open = self.rules.options.contains(Options::EXCEPTIONS);
        if is_open && !(0..self.shader.file).contains(&index) {
            // See `constant-outside-the-file`.
            return [Number::UNKNOWN; 4];
        }
        let is_limited = !self.shader.float.is_empty();
        let limited = index.clamp(0, self.shader.file - 1);
        (self.constants.float)(if is_limited { limited } else { index })
    }

    /// The innermost loop's counter; zero outside a loop, where D3D9 forbids to read it.
    fn counter(&self) -> i32 {
        self.counters.last().copied().unwrap_or(0)
    }

    /// What a relative index adds to the number of a register, if it is known.
    fn distance(&self, thread: &Thread, relative: RelativeAddr) -> Option<i32> {
        if relative.reg.kind == RegKind::Loop {
            return Some(self.counter());
        }
        let name = (relative.reg.kind, relative.reg.index);
        let address = thread.registers.get(&name);
        let lane = usize::from(relative.swizzle.0[0]);
        whole_number(address.map_or(Number::ZERO, |row| row[lane]))
    }

    /// The four lanes of an operand, `offset` registers further on.
    fn read_row(&self, index: usize, operand: &SrcOperand, offset: i32) -> Row {
        let Register {
            kind,
            index: number,
        } = operand.reg;
        let thread = &self.threads[index];
        let mut at = Some(i32::from(number) + offset);
        if let Some(relative) = operand.rel_addr {
            let distance = self.distance(thread, relative);
            at = at.zip(distance).map(|(at, distance)| at + distance);
        }
        let Some(at) = at else {
            return [Number::UNKNOWN; 4];
        };
        let row = match kind {
            // The range of a constant of ps_1_x is -1 to 1.
            RegKind::Const if thread.stages.is_some() => {
                self.float(at).map(|lane| lane.clamp(-1.0, 1.0))
            }
            RegKind::Const => self.float(at),
            RegKind::ConstInt => integers(self.int(number)),
            RegKind::ConstBool => [Truth::from(self.bool(number)).number(); 4],
            RegKind::Loop => integers([self.counter(); 4]),
            RegKind::Predicate => self.predicate(index, operand).map(Truth::number),
            _ => {
                let at = u16::try_from(at).ok();
                let row = at.and_then(|at| thread.registers.get(&(kind, at)));
                row.copied().unwrap_or(ZERO_ROW)
            }
        };
        if kind == RegKind::Predicate {
            // Its swizzle is part of the truth above.
            return row;
        }
        modified(
            operand.modifier,
            operand.swizzle.0.map(|lane| row[usize::from(lane)]),
        )
    }

    fn read(&self, index: usize, operand: &SrcOperand) -> Row {
        self.read_row(index, operand, 0)
    }

    /// The operands of a computation, a matrix as its rows.
    fn operands(&self, index: usize, instruction: &Instruction) -> Vec<Row> {
        let rows = matrix_rows(instruction.opcode);
        let mut operands = Vec::with_capacity(5);
        for (at, operand) in instruction.srcs.iter().enumerate() {
            let count = if at == 1 { rows.max(1) } else { 1 };
            for offset in (0..).take(count) {
                operands.push(self.read_row(index, operand, offset));
            }
        }
        operands
    }

    /// Run an instruction that is no flow control.
    ///
    /// The second instruction of a pair runs together with the first, so it
    /// reads what the registers held before both.
    fn execute(&mut self, instruction: &Instruction, live: Mask) {
        let is_second = instruction.flags.contains(InstrFlags::COISSUE);
        let threads = self.threads.iter_mut();
        let mut first: Vec<_> = threads
            .map(|thread| thread.replaced.take().filter(|_| is_second))
            .collect();
        match instruction.opcode {
            Opcode::Nop | Opcode::Ret => return,
            Opcode::TexKill => return self.kill(instruction, live),
            Opcode::SetP => return self.set_predicate(instruction, live),
            opcode if stages::is_partial(opcode) => return self.prepare(instruction, live),
            _ => {}
        }
        self.exchange(&mut first);
        // Every pixel reads before any of them writes, as they run in step.
        let results: [_; 4] = std::array::from_fn(|index| {
            let is_live = index < self.threads.len() && has(live, index);
            is_live.then(|| self.result(index, instruction, live))
        });
        self.exchange(&mut first);
        let dst = instruction.dst.expect("a destination");
        for (index, result) in results.into_iter().enumerate() {
            if let Some(result) = result {
                self.write(index, instruction, dst, result);
            }
        }
    }

    /// Swap registers of the pixels with former values of them.
    fn exchange(&mut self, replaced: &mut [Option<Replaced>]) {
        for (thread, replaced) in self.threads.iter_mut().zip(replaced) {
            if let Some(replaced) = replaced {
                thread.exchange(replaced);
            }
        }
    }

    fn result(&self, index: usize, instruction: &Instruction, live: Mask) -> Row {
        let opcode = instruction.opcode;
        let has_exceptions = self.rules.options.contains(Options::EXCEPTIONS);
        if has_exceptions && exceptions::opens(instruction) {
            return [Number::UNKNOWN; 4];
        }
        if self.threads[index].stages.is_some() && stages::is_addressing(opcode) {
            return self.address(index, instruction, live);
        }
        if matches!(opcode, Opcode::TexLd | Opcode::TexLdL | Opcode::TexLdD) {
            return self.sample(index, instruction, live);
        }
        if matches!(opcode, Opcode::Dsx | Opcode::Dsy) {
            let operand = &instruction.srcs[0];
            let is_shared = live == self.all() || is_input(operand);
            let [x, y] = self.quad(index, operand, is_shared, false).gradient();
            return if opcode == Opcode::Dsx { x } else { y };
        }
        let operands = self.operands(index, instruction);
        // In a pixel shader these are the texture registers.
        let is_address = self.shader.kind == ShaderType::Vertex
            && instruction
                .dst
                .is_some_and(|dst| dst.reg.kind == RegKind::Addr);
        if opcode == Opcode::MovA {
            return operands[0].map(round);
        }
        if opcode == Opcode::Mov && is_address && self.rules.major < 3 {
            return operands[0].map(|lane| lane.floor().map_or(Number::UNKNOWN, Number::exact));
        }
        compute(opcode, &operands, self.rules)
            .unwrap_or_else(|| panic!("{opcode:?} computes nothing"))
    }

    /// Write the lanes the mask and the predicate name.
    ///
    /// The shift of model 1 multiplies by a power of two before the limit to
    /// zero to one.
    fn write(&mut self, index: usize, instruction: &Instruction, dst: DstOperand, result: Row) {
        let factor = Number::exact(f64::from(dst.shift_scale).exp2());
        let result = if dst.shift_scale == 0 {
            result
        } else {
            result.map(|lane| lane * factor)
        };
        let result = arithmetic::saturated(result, dst.mods.contains(DstMods::SATURATE));
        let lanes = self.predicated(index, instruction);
        let mut number = dst.reg.index;
        if let Some(relative) = dst.rel_addr {
            let Some(distance) = self.distance(&self.threads[index], relative) else {
                return self.threads[index].forget_outputs(dst);
            };
            // Past the declared outputs D3D9 leaves the write open; the project drops it.
            let Ok(at) = u16::try_from(i32::from(number) + distance) else {
                return;
            };
            number = at;
        }
        let thread = &mut self.threads[index];
        let name = (dst.reg.kind, number);
        let register = thread.registers.entry(name).or_insert(ZERO_ROW);
        thread.replaced = Some((name, *register));
        for lane in 0..4_u8 {
            let at = usize::from(lane);
            if dst.write_mask.covers(lane) {
                register[at] = lanes[at].choose(result[at], register[at]);
            }
        }
    }

    /// The lanes an instruction works on.
    fn predicated(&self, index: usize, instruction: &Instruction) -> [Truth; 4] {
        let predicate = instruction.predicate.as_ref();
        let predicate = predicate.filter(|_| instruction.flags.contains(InstrFlags::PREDICATED));
        predicate.map_or([Truth::Yes; 4], |operand| self.predicate(index, operand))
    }

    fn set_predicate(&mut self, instruction: &Instruction, live: Mask) {
        let function = instruction.cmp_func.expect("a comparison");
        let dst = instruction.dst.expect("the predicate");
        for index in (0..self.threads.len()).filter(|&index| has(live, index)) {
            let [a, b] = [0, 1].map(|at| self.read(index, &instruction.srcs[at]));
            let lanes = self.predicated(index, instruction);
            let mut predicate = self.threads[index].predicate.unwrap_or([Truth::No; 4]);
            for lane in (0..4_u8).filter(|&lane| dst.write_mask.covers(lane)) {
                let at = usize::from(lane);
                let holds = arithmetic::compare(function, a[at], b[at]);
                let [yes, no] = [lanes[at], lanes[at].not()];
                predicate[at] = yes.and(holds).or(no.and(predicate[at]));
            }
            self.threads[index].predicate = Some(predicate);
        }
    }

    /// End the pixels with a negative lane.
    ///
    /// The reference names the first three lanes, which is what model 1 tests;
    /// hardware tests every lane the operand names from model 2 on. Up to
    /// `ps_1_3` the operand stands for its coordinate, whatever the register
    /// holds. The pixel goes on for the derivatives of its neighbours.
    fn kill(&mut self, instruction: &Instruction, live: Mask) {
        let dst = instruction.dst.expect("the tested register");
        for index in (0..self.threads.len()).filter(|&index| has(live, index)) {
            let lanes = self.predicated(index, instruction);
            let thread = &mut self.threads[index];
            let row = thread.registers.get(&(dst.reg.kind, dst.reg.index));
            let row = match &thread.stages {
                Some(stages) if self.rules.minor < 4 => stages.coordinate(dst.reg.index),
                _ => row.copied().unwrap_or(ZERO_ROW),
            };
            let tested = if thread.stages.is_some() { 3 } else { 4 };
            let negative = (0..tested)
                .filter(|&lane| dst.write_mask.covers(lane))
                .map(usize::from)
                .map(|lane| lanes[lane].and(row[lane].less(Number::ZERO)))
                .fold(Truth::No, Truth::or);
            match negative {
                Truth::Yes => thread.fate |= Fate::KILLED,
                Truth::Open if !thread.is_killed() => thread.fate |= Fate::OPEN,
                Truth::No | Truth::Open => {}
            }
        }
    }

    /// What an operand is in the pixels of the quad.
    ///
    /// The neighbours count where they run the same instruction. An input, which
    /// no pixel can change, has its derivatives in any branch: D3D9 permits
    /// `dsx`, `dsy` and every sample of one anywhere. `is_shared` says that
    /// either is so. A projected operand is divided by its last lane first.
    fn quad(
        &self,
        index: usize,
        operand: &SrcOperand,
        is_shared: bool,
        is_projected: bool,
    ) -> Quad {
        self.across(index, is_shared, |index| {
            let row = self.read(index, operand);
            if is_projected { projected(row) } else { row }
        })
    }

    /// What `read` gives for the pixels of the quad, if they all have it.
    fn across(&self, index: usize, is_shared: bool, read: impl Fn(usize) -> Row) -> Quad {
        let is_known = is_shared && self.has_neighbours();
        Quad {
            rows: std::array::from_fn(|index| {
                if is_known {
                    read(index)
                } else {
                    [Number::UNKNOWN; 4]
                }
            }),
            own: index,
        }
    }

    fn sample(&self, index: usize, instruction: &Instruction, live: Mask) -> Row {
        let [coordinate, sampler, ..] = instruction.srcs[..] else {
            panic!("a sample without a sampler");
        };
        let slot = (self.constants.slots)(sampler.reg.index);
        let mut place = self.read(index, &coordinate);
        let has = |flag| instruction.flags.contains(flag);
        let level = match instruction.opcode {
            Opcode::TexLdL => Level::Explicit(place[3]),
            Opcode::TexLdD => {
                let [x, y] = [2, 3].map(|at| self.read(index, &instruction.srcs[at]));
                Level::Gradient([x, y])
            }
            _ => {
                let is_projected = has(InstrFlags::TEX_PROJECTED);
                let is_biased = has(InstrFlags::TEX_BIASED);
                // D3D9 permits a sample of an input in a branch the neighbours
                // skip. The emitter leaves the level of a cube, of a volume,
                // with a bias or with a divisor other than the last lane to
                // Metal, which does not define it there.
                let has_level = !matches!(slot.image, Image::Cube | Image::Volume)
                    && !is_biased
                    && !slot.has_bias_table
                    && (!is_projected || coordinate.swizzle.0[3] == 3);
                let is_shared = live == self.all() || has_level && is_input(&coordinate);
                let quad = self.quad(index, &coordinate, is_shared, is_projected);
                let bias = if is_biased { place[3] } else { Number::ZERO };
                Level::Implicit(quad, bias)
            }
        };
        if has(InstrFlags::TEX_PROJECTED) {
            place = projected(place);
        }
        let texel = slot.sample(place, &level);
        sampler.swizzle.0.map(|lane| texel[usize::from(lane)])
    }
}

/// Whether an operand is an input by its number, which no pixel can change.
const fn is_input(operand: &SrcOperand) -> bool {
    matches!(operand.reg.kind, RegKind::Input | RegKind::Addr) && operand.rel_addr.is_none()
}

/// A coordinate divided by its last lane.
fn projected(row: Row) -> Row {
    row.map(|lane| lane / row[3])
}

/// An address lane as an index, if it is known.
fn whole_number(number: Number) -> Option<i32> {
    // The sum's mantissa ends with the whole number in two's complement.
    const SHIFT: f64 = 6_755_399_441_055_744.0;
    // Far more than any file has, and small enough to add to.
    let whole = number.floor()?.clamp(-1e6, 1e6);
    let [a, b, c, d, ..] = (whole + SHIFT).to_le_bytes();
    Some(i32::from_le_bytes([a, b, c, d]))
}

/// The nearest whole number; D3D9 does not say which one of two equally near ones.
fn round(value: Number) -> Number {
    let nearest = (value + Number::exact(0.5)).widened(1e-6);
    nearest.floor().map_or(Number::UNKNOWN, Number::exact)
}

/// An operand under its source modifier.
///
/// From model 2 on only the negation and, in model 3, the absolute value are
/// valid; the others scale and shift the colours of model 1.
fn modified(modifier: SrcModifier, row: Row) -> Row {
    let [half, one, two] = [0.5, 1.0, 2.0].map(Number::exact);
    let divided = |lane: usize| {
        let divisor = row[lane];
        row.map(|value| divisor.is_zero().choose(one, value / divisor))
    };
    match modifier {
        SrcModifier::None | SrcModifier::Not => row,
        SrcModifier::Neg => row.map(|value| -value),
        SrcModifier::Bias => row.map(|value| value - half),
        SrcModifier::BiasNeg => row.map(|value| half - value),
        SrcModifier::Sign => row.map(|value| value * two - one),
        SrcModifier::SignNeg => row.map(|value| one - value * two),
        SrcModifier::Comp => row.map(|value| one - value),
        SrcModifier::X2 => row.map(|value| value * two),
        SrcModifier::X2Neg => row.map(|value| -(value * two)),
        // A quotient by zero is one. D3D9 leaves the lanes behind the second
        // open; the project divides them too.
        SrcModifier::Dz => divided(2),
        SrcModifier::Dw => divided(3),
        SrcModifier::Abs => row.map(Number::abs),
        SrcModifier::AbsNeg => row.map(|value| -value.abs()),
    }
}
