//! Flow control: the blocks of `if`, loops and calls, and the phis where their paths meet.
//!
//! The registers hold values, so a block that a condition skips changes them
//! for the code behind it. An open block therefore keeps a list of the
//! registers written in it, each with its lanes from before. `else` puts them
//! back, and `endif` gives a phi to every lane that is not the same on both
//! sides. A loop needs its phis before its body is lowered, so a scan of the
//! body finds the lanes it writes.
//!
//! Code no draw reaches, behind a `break` or on the side of a constant
//! condition that never holds, is not lowered. Its blocks still have to match.

use super::{
    super::{
        super::{
            ir::{Instruction, RegKind, SrcModifier, SrcOperand},
            opcode::Opcode,
        },
        AirError, BlockId, FloatCompare, IntCompare, Intrinsic, Value,
        bits::count,
    },
    ADDRESS, Interface, Lanes, Lowering, MISSING_OPERAND, NOT_RELATIVE, PREDICATE, REGISTERS,
    Source, comparison, lanes, operand,
};

/// Loops inside each other that a shader model allows.
const MAX_LOOPS: usize = 4;
/// Calls inside each other that a shader model allows.
const MAX_CALLS: usize = 4;
/// Open blocks a shader model allows: 24 static and 24 dynamic conditions, loops and calls.
const MAX_FRAMES: usize = 24 + 24 + MAX_LOOPS + MAX_CALLS;
/// Rounds of a loop, the most an integer constant of D3D9 can ask for.
const MAX_ROUNDS: i32 = 255;
/// Instructions the lowering visits, with the repeated visits of loops and calls.
///
/// The longest shader has 32768. The limit stops calls of calls that would
/// expand to an endless one.
const MAX_STEPS: u32 = 1 << 20;
/// Words with a bit per label; an operand token names one of 2048.
const LABEL_WORDS: usize = 2048 / 64;

const NOT_CLOSED: AirError = AirError::Unsupported("a block without its end");
const NO_IF: AirError = AirError::Unsupported("an else or endif without an if");
const NO_LOOP: AirError = AirError::Unsupported("the end of a loop without its start");
const NOT_IN_LOOP: AirError = AirError::Unsupported("a break outside a loop");
const TOO_DEEP: AirError = AirError::Unsupported("blocks nested deeper than a shader model allows");
const NO_COUNT: AirError = AirError::Unsupported("a loop without an integer constant");
const NO_LABEL: AirError = AirError::Unsupported("a call of a subroutine that is not there");
const RECURSION: AirError = AirError::Unsupported("a subroutine that calls itself");
const PREDICATED: AirError = AirError::Unsupported("a predicate on flow control");

/// The open blocks of the shader, in buffers that are kept from one shader to the next.
pub struct Flow {
    frames: Vec<Frame>,
    /// The registers the open blocks changed, those of an inner block behind those of an outer one.
    changes: Vec<Change>,
    /// The lanes the open loops write.
    loop_lanes: Vec<LoopLane>,
    /// For every way out of an open loop, the value of each of the loop's lanes and its block.
    exits: Vec<(Value, BlockId)>,
    steps: u32,
    /// Whether a draw can reach the current instruction.
    is_live: bool,
}

/// An open block.
struct Frame {
    kind: Kind,
    /// Where its entries among the changes start.
    changes: usize,
    /// The registers that have an entry, or need none, one bit each.
    written: u128,
    /// Whether pixels of a quad may differ in how they run it.
    is_divergent: bool,
}

enum Kind {
    /// The first side of a condition known only to the GPU.
    If {
        from: BlockId,
        /// The block for the other side, which is behind the `if` when it has no `else`.
        otherwise: BlockId,
        condition: Value,
    },
    /// The second side; `then` is the end of the first one and the block behind both.
    Else {
        then: Option<(BlockId, BlockId)>,
        condition: Value,
    },
    /// The first side of a constant condition or of an `if` no draw reaches.
    KnownIf {
        runs_else: bool,
    },
    /// The second side; `is_reached` says whether the end of the first one is.
    KnownElse {
        is_reached: bool,
    },
    Loop {
        end: Opcode,
        /// `None` for a loop that never runs.
        rounds: Option<Rounds>,
        /// Whether a draw reaches the loop.
        is_reached: bool,
    },
    Call(u32),
}

/// The blocks and the counters of a loop.
struct Rounds {
    /// The first block of the body, which has the phis.
    body: BlockId,
    exit: BlockId,
    /// Where its lanes and its exits start.
    lanes: usize,
    exits: usize,
    count: Value,
    /// The number of the round, from zero; see [`Lowering::first_round`].
    index: Value,
    /// `aL` and what it grows by in every round.
    counter: Option<[Value; 2]>,
    /// Whether some pixels of a quad may leave the loop before others.
    leaves_unevenly: bool,
}

/// A register an open block wrote.
struct Change {
    register: usize,
    /// Its lanes at the start of the block.
    before: Lanes,
    /// Its lanes at the end of the other side of the `if`.
    other: Lanes,
}

/// A lane a loop writes.
struct LoopLane {
    register: usize,
    lane: usize,
    /// Its value at the start of each round.
    phi: Value,
}

impl Flow {
    pub const fn new() -> Self {
        Self {
            frames: Vec::new(),
            changes: Vec::new(),
            loop_lanes: Vec::new(),
            exits: Vec::new(),
            steps: 0,
            is_live: true,
        }
    }

    /// Forget the last shader.
    fn begin(&mut self) {
        self.frames.clear();
        self.changes.clear();
        self.loop_lanes.clear();
        self.exits.clear();
        self.steps = 0;
        self.is_live = true;
    }

    /// The operands the phis behind the open loops will list.
    pub const fn size(&self) -> usize {
        self.exits.len() * 2
    }

    const fn step(&mut self) -> Result<(), AirError> {
        self.steps += 1;
        if self.steps > MAX_STEPS {
            return Err(AirError::TooLarge);
        }
        Ok(())
    }

    /// Whether some pixels of a quad may not reach the current instruction.
    pub fn is_divergent(&self) -> bool {
        self.frames.last().is_some_and(|frame| frame.is_divergent)
    }

    /// Open a block; `varies` says whether pixels may differ in how they run it.
    fn open(&mut self, kind: Kind, varies: bool) -> Result<(), AirError> {
        let is_divergent = varies || self.is_divergent();
        if self.frames.len() == MAX_FRAMES {
            return Err(TOO_DEEP);
        }
        // A loop changes only registers the block around it has entries for.
        let written = if matches!(kind, Kind::Loop { .. }) {
            u128::MAX
        } else {
            0
        };
        self.frames.push(Frame {
            kind,
            changes: self.changes.len(),
            written,
            is_divergent,
        });
        Ok(())
    }

    /// Close the innermost block and give its changes to the one around it.
    fn close(&mut self) {
        let Some(closed) = self.frames.pop() else {
            return;
        };
        let mut kept = closed.changes;
        if let Some(outer) = self.frames.last_mut() {
            for at in closed.changes..self.changes.len() {
                let Change {
                    register, before, ..
                } = self.changes[at];
                let bit = 1 << register;
                if outer.written & bit == 0 {
                    outer.written |= bit;
                    self.changes[kept] = Change {
                        register,
                        before,
                        other: before,
                    };
                    kept += 1;
                }
            }
        }
        self.changes.truncate(kept);
    }

    /// `aL` of the innermost `loop`; a `rep` has none.
    pub fn counter(&self) -> Option<Value> {
        self.frames
            .iter()
            .rev()
            .find_map(|frame| match &frame.kind {
                Kind::Loop {
                    rounds: Some(rounds),
                    ..
                } => rounds.counter.map(|[counter, _]| counter),
                _ => None,
            })
    }
}

/// Whether an opcode is one of [`Lowering::flow`].
const fn is_flow(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::If
            | Opcode::Ifc
            | Opcode::Else
            | Opcode::EndIf
            | Opcode::Loop
            | Opcode::Rep
            | Opcode::EndLoop
            | Opcode::EndRep
            | Opcode::Break
            | Opcode::BreakC
            | Opcode::BreakP
            | Opcode::Call
            | Opcode::CallNz
    )
}

impl<'a> Lowering<'a> {
    /// Translate the shader.
    pub fn body(&mut self) -> Result<(), AirError> {
        self.flow.begin();
        self.instructions(&self.program.instructions)?;
        if self.flow.frames.is_empty() {
            Ok(())
        } else {
            Err(NOT_CLOSED)
        }
    }

    /// Translate the instructions of the main part or of a subroutine.
    fn instructions(&mut self, body: &'a [Instruction]) -> Result<(), AirError> {
        for (at, inst) in body.iter().enumerate() {
            self.flow.step()?;
            if is_flow(inst.opcode) {
                self.flow(inst, &body[at + 1..])?;
            } else if self.flow.is_live {
                self.instruction(inst)?;
            } else {
                // The fog factor counts as written wherever the write is.
                self.target(inst);
            }
            self.check_size()?;
        }
        Ok(())
    }

    /// Translate a flow instruction; `rest` is the code behind it.
    fn flow(&mut self, inst: &'a Instruction, rest: &'a [Instruction]) -> Result<(), AirError> {
        if inst.predicate.is_some() {
            return Err(PREDICATED);
        }
        match inst.opcode {
            Opcode::If | Opcode::Ifc => {
                let condition = self.condition(inst)?;
                self.open_if(condition)
            }
            Opcode::Else => self.open_else(),
            Opcode::EndIf => self.close_if(),
            Opcode::Loop | Opcode::Rep => self.open_loop(inst, rest),
            Opcode::EndLoop | Opcode::EndRep => self.close_loop(inst.opcode),
            Opcode::Call => self.call(inst),
            Opcode::CallNz => {
                let condition = self.condition(inst)?;
                self.open_if(condition)?;
                self.call(inst)?;
                self.close_if()
            }
            _ => self.leave_loop(inst),
        }
    }

    /// The `i1` a flow instruction tests, true for one that always acts.
    fn condition(&mut self, inst: &Instruction) -> Result<Value, AirError> {
        if !self.flow.is_live {
            return Ok(self.builder.bool(false));
        }
        match inst.opcode {
            Opcode::Ifc | Opcode::BreakC => {
                let [a, ..] = self.read(inst, 0, 1)?;
                let [b, ..] = self.read(inst, 1, 1)?;
                Ok(self.builder.fcmp(comparison(inst.cmp_func), a, b))
            }
            Opcode::If | Opcode::BreakP => self.is_set(operand(inst, 0)?),
            Opcode::CallNz => self.is_set(operand(inst, 1)?),
            _ => Ok(self.builder.bool(true)),
        }
    }

    /// Whether the first lane of an operand is not zero.
    fn is_set(&mut self, operand: &SrcOperand) -> Result<Value, AirError> {
        let is_flag = matches!(operand.reg.kind, RegKind::ConstBool | RegKind::Predicate);
        if is_flag && operand.rel_addr.is_some() {
            return Err(NOT_RELATIVE);
        }
        let condition = match (operand.reg.kind, operand.modifier) {
            (RegKind::ConstBool, SrcModifier::None | SrcModifier::Not) => {
                self.constants.condition(self.builder, operand.reg.index)?
            }
            (RegKind::Predicate, SrcModifier::None | SrcModifier::Not) => {
                self.registers[PREDICATE][usize::from(operand.swizzle.0[0])]
            }
            _ => {
                let [value, ..] = self.read_operand(operand, 1)?;
                return Ok(self.builder.fcmp(FloatCompare::NotEqual, value, self.zero));
            }
        };
        Ok(if operand.modifier == SrcModifier::Not {
            self.builder.not(condition)
        } else {
            condition
        })
    }

    /// Remember a register the innermost block is about to write.
    pub fn touch(&mut self, register: usize) {
        let Some(frame) = self.flow.frames.last_mut() else {
            return;
        };
        let bit = 1 << register;
        if frame.written & bit == 0 {
            frame.written |= bit;
            let before = self.registers[register];
            self.flow.changes.push(Change {
                register,
                before,
                other: before,
            });
        }
    }

    fn open_if(&mut self, condition: Value) -> Result<(), AirError> {
        if !self.flow.is_live {
            return self.flow.open(Kind::KnownIf { runs_else: false }, false);
        }
        if let Some(holds) = self.builder.known_bool(condition) {
            self.flow.is_live = holds;
            return self.flow.open(Kind::KnownIf { runs_else: !holds }, false);
        }
        let from = self.builder.current_block();
        let [then, otherwise] = [self.builder.block(from), self.builder.block(from)];
        self.builder.br_if(condition, then, otherwise);
        self.builder.start_block(then);
        let varies = self.builder.varies(condition);
        let kind = Kind::If {
            from,
            otherwise,
            condition,
        };
        self.flow.open(kind, varies)
    }

    fn open_else(&mut self) -> Result<(), AirError> {
        let is_live = self.flow.is_live;
        let frame = self.flow.frames.last_mut().ok_or(NO_IF)?;
        match frame.kind {
            Kind::KnownIf { runs_else } => {
                frame.kind = Kind::KnownElse {
                    is_reached: is_live,
                };
                self.flow.is_live = runs_else;
            }
            Kind::If {
                from,
                otherwise,
                condition,
            } => {
                let then = is_live.then(|| {
                    let end = self.builder.block(from);
                    let last = self.builder.current_block();
                    self.builder.br(end);
                    (last, end)
                });
                frame.kind = Kind::Else { then, condition };
                for change in &mut self.flow.changes[frame.changes..] {
                    let register = &mut self.registers[change.register];
                    change.other = *register;
                    *register = change.before;
                }
                self.builder.start_block(otherwise);
                self.flow.is_live = true;
            }
            _ => return Err(NO_IF),
        }
        Ok(())
    }

    fn close_if(&mut self) -> Result<(), AirError> {
        let is_live = self.flow.is_live;
        let frame = self.flow.frames.last().ok_or(NO_IF)?;
        let changes = frame.changes;
        match frame.kind {
            Kind::KnownIf { runs_else } => self.flow.is_live |= runs_else,
            Kind::KnownElse { is_reached } => self.flow.is_live |= is_reached,
            Kind::If {
                from,
                otherwise,
                condition,
            } => self.meet(changes, otherwise, from, |[then, before]| {
                (condition, then, before)
            }),
            Kind::Else {
                then: Some((last, end)),
                condition,
            } => self.meet(changes, end, last, |[otherwise, then]| {
                (condition, then, otherwise)
            }),
            Kind::Else { then: None, .. } => self.flow.is_live = is_live,
            Kind::Loop { .. } | Kind::Call(_) => return Err(NO_IF),
        }
        self.flow.close();
        Ok(())
    }

    /// Continue in `end`, where the current side and the one that ends in `other` meet.
    ///
    /// `select` gives the operands of a select in place of the value of the
    /// current side and that of the other. One that is a form of a value
    /// replaces the phi; it follows the phis, which start the block.
    fn meet(
        &mut self,
        changes: usize,
        end: BlockId,
        other: BlockId,
        select: impl Fn([Value; 2]) -> (Value, Value, Value),
    ) {
        let last = self.builder.current_block();
        if self.flow.is_live {
            self.builder.br(end);
        }
        self.builder.start_block(end);
        let is_divergent = self.flow.is_divergent();
        let mut has_forms = false;
        for change in &self.flow.changes[changes..] {
            let register = &mut self.registers[change.register];
            if !self.flow.is_live {
                *register = change.other;
                continue;
            }
            for (value, &other_value) in register.iter_mut().zip(&change.other) {
                if *value != other_value {
                    let (condition, a, b) = select([*value, other_value]);
                    if self.builder.is_form(condition, a, b) {
                        has_forms = true;
                        continue;
                    }
                    let ty = self.builder.ty(*value);
                    let phi = self.builder.phi(ty, 2);
                    self.builder.set_source(phi, 0, *value, last);
                    self.builder.set_source(phi, 1, other_value, other);
                    let mut sources = [*value, other_value].into_iter();
                    if !is_divergent && !sources.any(|source| self.builder.varies(source)) {
                        self.builder.set_uniform(phi);
                    }
                    *value = phi;
                }
            }
        }
        if has_forms {
            self.meet_forms(changes, select);
        }
        self.flow.is_live = true;
    }

    /// Replace the values that [`Self::meet`] left without a phi.
    fn meet_forms(&mut self, changes: usize, select: impl Fn([Value; 2]) -> (Value, Value, Value)) {
        for change in &self.flow.changes[changes..] {
            let register = &mut self.registers[change.register];
            for (value, &other) in register.iter_mut().zip(&change.other) {
                let (condition, a, b) = select([*value, other]);
                if self.builder.is_form(condition, a, b) {
                    *value = self.builder.select(condition, a, b);
                }
            }
        }
    }

    /// `rep` and `loop`: a test for a first round, then a body that ends with one for the next.
    ///
    /// The count is the first lane of an integer constant, at most
    /// [`MAX_ROUNDS`]; `aL` starts at the second and grows by the third.
    ///
    /// Apple's compiler writes loops in this form too.
    fn open_loop(&mut self, inst: &Instruction, rest: &'a [Instruction]) -> Result<(), AirError> {
        let loops = self.flow.frames.iter();
        let loops = loops.filter(|frame| matches!(frame.kind, Kind::Loop { .. }));
        if loops.count() == MAX_LOOPS {
            return Err(TOO_DEEP);
        }
        let is_reached = self.flow.is_live;
        let (end, at) = if inst.opcode == Opcode::Loop {
            (Opcode::EndLoop, 1)
        } else {
            (Opcode::EndRep, 0)
        };
        let mut rounds = None;
        if is_reached {
            let [count, first, step] = self.loop_constant(operand(inst, at)?)?;
            let [least, most] = [0, MAX_ROUNDS].map(|bound| self.builder.i32(bound));
            let count = self
                .builder
                .call(Intrinsic::ClampInt, &[count, least, most]);
            let has_counter = inst.opcode == Opcode::Loop;
            if self.builder.known_int(count) != Some(0) {
                let counter = has_counter.then_some([first, step]);
                rounds = Some(self.start_rounds(count, counter, rest)?);
            }
            self.flow.is_live = rounds.is_some();
        }
        let leaves_unevenly = rounds.as_ref().is_some_and(|rounds| rounds.leaves_unevenly);
        let kind = Kind::Loop {
            end,
            rounds,
            is_reached,
        };
        self.flow.open(kind, leaves_unevenly)
    }

    /// The first three lanes of the integer constant of a loop.
    fn loop_constant(&mut self, operand: &SrcOperand) -> Result<[Value; 3], AirError> {
        if operand.reg.kind != RegKind::ConstInt
            || operand.rel_addr.is_some()
            || operand.modifier != SrcModifier::None
        {
            return Err(NO_COUNT);
        }
        let source = self.constants.int(self.builder, operand.reg.index)?;
        let [x, y, z, _] = operand.swizzle.0;
        let mut result = [self.zero; 3];
        for (value, lane) in result.iter_mut().zip([x, y, z]) {
            *value = match source {
                Source::Ints(ints) => ints[usize::from(lane)],
                Source::IntVector(vector) => self.builder.extract(vector, lane),
                _ => return Err(NO_COUNT),
            };
        }
        Ok(result)
    }

    /// Start the first round of a loop.
    fn start_rounds(
        &mut self,
        count: Value,
        counter: Option<[Value; 2]>,
        body: &'a [Instruction],
    ) -> Result<Rounds, AirError> {
        let mut written = [0; REGISTERS];
        let leaves_unevenly = self.find_writes(body, &mut written, &mut [0; LABEL_WORDS], 0)?;
        let from = self.builder.current_block();
        let [body, exit] = [self.builder.block(from), self.builder.block(from)];
        let is_guarded = self.builder.known_int(count).is_none();
        let zero = self.builder.i32(0);
        if is_guarded {
            let has_rounds = self.builder.icmp(IntCompare::NotEqual, count, zero);
            self.builder.br_if(has_rounds, body, exit);
        } else {
            self.builder.br(body);
        }
        self.builder.start_block(body);
        let [lanes_start, exits] = [self.flow.loop_lanes.len(), self.flow.exits.len()];
        for (register, mask) in written.into_iter().enumerate() {
            if mask == 0 {
                continue;
            }
            self.touch(register);
            for lane in lanes(mask) {
                let lane = usize::from(lane);
                let before = self.registers[register][lane];
                if is_guarded {
                    self.flow.exits.push((before, from));
                }
                let phi = self.start_phi(before, from);
                self.registers[register][lane] = phi;
                self.flow.loop_lanes.push(LoopLane {
                    register,
                    lane,
                    phi,
                });
            }
        }
        let first_round = if is_guarded || written[ADDRESS] != 0 {
            self.first_round
        } else {
            zero
        };
        let index = self.start_phi(first_round, from);
        let counter = counter.map(|[first, step]| [self.start_phi(first, from), step]);
        Ok(Rounds {
            body,
            exit,
            lanes: lanes_start,
            exits,
            count,
            index,
            counter,
            leaves_unevenly,
        })
    }

    /// A phi of a loop with the value it has in the first round.
    fn start_phi(&mut self, first: Value, from: BlockId) -> Value {
        let phi = self.builder.phi(self.builder.ty(first), 2);
        self.builder.set_source(phi, 0, first, from);
        phi
    }

    /// Give a phi of a loop its value in the next round, or none if there is no next round.
    fn finish_phi(&mut self, phi: Value, next: Value) {
        if self.flow.is_live {
            let last = self.builder.current_block();
            self.builder.set_source(phi, 1, next, last);
        } else {
            self.builder.keep_sources(phi, 1);
        }
    }

    fn close_loop(&mut self, opcode: Opcode) -> Result<(), AirError> {
        let frame = self.flow.frames.last_mut().ok_or(NO_LOOP)?;
        let Kind::Loop {
            end,
            rounds,
            is_reached,
        } = &mut frame.kind
        else {
            return Err(NO_LOOP);
        };
        if *end != opcode {
            return Err(NO_LOOP);
        }
        let (rounds, is_reached) = (rounds.take(), *is_reached);
        if let Some(rounds) = rounds {
            self.finish_rounds(&rounds);
        }
        self.flow.is_live = is_reached;
        self.flow.close();
        Ok(())
    }

    /// Go back to the body or on, and behind the loop merge every way out of it.
    ///
    /// Metal drops a loop when no code behind it uses what its rounds compute.
    /// If a `break` in it varies, the values around the loop can then be wrong,
    /// whatever the count is. Whether code behind it does is not known yet, so
    /// such a loop stays. None of the recorded shaders has one.
    fn finish_rounds(&mut self, rounds: &Rounds) {
        let one = self.builder.i32(1);
        let next_index = self.builder.add(rounds.index, one);
        self.finish_phi(rounds.index, next_index);
        if let Some([counter, step]) = rounds.counter {
            let next = self.builder.add_wrapping(counter, step);
            self.finish_phi(counter, next);
        }
        for at in rounds.lanes..self.flow.loop_lanes.len() {
            let LoopLane {
                register,
                lane,
                phi,
            } = self.flow.loop_lanes[at];
            self.finish_phi(phi, self.registers[register][lane]);
        }
        if self.flow.is_live {
            self.leave(rounds.lanes);
            let has_more = (self.builder).icmp(IntCompare::NotEqual, next_index, rounds.count);
            self.builder.br_if(has_more, rounds.body, rounds.exit);
        }
        self.builder.start_block(rounds.exit);
        let written = &self.flow.loop_lanes[rounds.lanes..];
        for (at, lane) in written.iter().enumerate() {
            let exits = self.flow.exits.iter().skip(rounds.exits + at);
            let mut exits = exits.step_by(written.len()).copied();
            let result = &mut self.registers[lane.register][lane.lane];
            let sources = count(exits.len());
            let Some((first, block)) = exits.next() else {
                continue;
            };
            *result = first;
            if exits.clone().all(|(value, _)| value == first) {
                continue;
            }
            let phi = self.builder.phi(self.builder.ty(first), sources);
            self.builder.set_source(phi, 0, first, block);
            for (source, (value, block)) in (1..).zip(exits) {
                self.builder.set_source(phi, source, value, block);
            }
            *result = phi;
        }
        self.flow.loop_lanes.truncate(rounds.lanes);
        self.flow.exits.truncate(rounds.exits);
    }

    /// Remember what the lanes of the innermost loop hold on a way out of it.
    fn leave(&mut self, first_lane: usize) {
        let from = self.builder.current_block();
        for lane in &self.flow.loop_lanes[first_lane..] {
            let value = self.registers[lane.register][lane.lane];
            self.flow.exits.push((value, from));
        }
    }

    /// `break`, `breakc` and `breakp`: go behind the innermost loop.
    fn leave_loop(&mut self, inst: &Instruction) -> Result<(), AirError> {
        let mut frames = self.flow.frames.iter().rev();
        let rounds = frames.find_map(|frame| match &frame.kind {
            Kind::Loop { rounds, .. } => Some(rounds),
            _ => None,
        });
        let rounds = rounds.ok_or(NOT_IN_LOOP)?;
        let Some((first, exit)) = rounds.as_ref().map(|rounds| (rounds.lanes, rounds.exit)) else {
            return Ok(());
        };
        let condition = self.condition(inst)?;
        let known = self.builder.known_bool(condition);
        if known == Some(false) {
            return Ok(());
        }
        self.leave(first);
        if known == Some(true) {
            self.builder.br(exit);
            self.flow.is_live = false;
        } else {
            let next = self.builder.block(self.builder.current_block());
            self.builder.br_if(condition, exit, next);
            self.builder.start_block(next);
        }
        Ok(())
    }

    /// Translate a subroutine in place of its call.
    fn call(&mut self, inst: &Instruction) -> Result<(), AirError> {
        let label = label(inst)?;
        let program = self.program;
        let body = program.subroutines.get(&label).ok_or(NO_LABEL)?;
        let mut calls = 0;
        for frame in &self.flow.frames {
            if let Kind::Call(active) = frame.kind {
                if active == label {
                    return Err(RECURSION);
                }
                calls += 1;
            }
        }
        if calls == MAX_CALLS {
            return Err(TOO_DEEP);
        }
        self.flow.open(Kind::Call(label), false)?;
        self.instructions(body)?;
        let frame = self.flow.frames.last();
        if !frame.is_some_and(|frame| matches!(frame.kind, Kind::Call(_))) {
            return Err(NOT_CLOSED);
        }
        self.flow.close();
        Ok(())
    }

    /// The lanes the code up to the end of its loop, or a whole subroutine, writes.
    ///
    /// `seen` has a bit per subroutine that is in already. The result says
    /// whether a `break` may end the loop for some pixels only. One that
    /// compares constants does not, unless it is in an `if` of anything else.
    /// One in a subroutine always counts: it may stand for several calls, each
    /// under another condition and in this loop or an inner one.
    fn find_writes(
        &mut self,
        body: &'a [Instruction],
        written: &mut [u8; REGISTERS],
        seen: &mut [u64; LABEL_WORDS],
        calls: usize,
    ) -> Result<bool, AirError> {
        let mut inner = 0;
        // Open blocks from the first `if` on whose condition may vary.
        let mut uneven: usize = 0;
        let mut leaves_unevenly = false;
        for inst in body {
            self.flow.step()?;
            match inst.opcode {
                Opcode::Loop | Opcode::Rep => inner += 1,
                Opcode::EndLoop | Opcode::EndRep if inner == 0 => break,
                Opcode::EndLoop | Opcode::EndRep => inner -= 1,
                Opcode::Break | Opcode::BreakC | Opcode::BreakP if inner == 0 => {
                    leaves_unevenly |= calls > 0 || uneven > 0 || !compares_constants(inst);
                }
                Opcode::If | Opcode::Ifc if uneven > 0 || !compares_constants(inst) => uneven += 1,
                Opcode::EndIf => uneven = uneven.saturating_sub(1),
                Opcode::Call | Opcode::CallNz => {
                    let label = label(inst)?;
                    let word = &mut seen[label as usize / 64];
                    let bit = 1 << (label % 64);
                    let program = self.program;
                    if *word & bit == 0
                        && let Some(body) = program.subroutines.get(&label)
                    {
                        if calls == MAX_CALLS {
                            return Err(TOO_DEEP);
                        }
                        *word |= bit;
                        leaves_unevenly |= self.find_writes(body, written, seen, calls + 1)?;
                    }
                }
                _ => {
                    if let Some((register, mask)) = self.target(inst) {
                        written[register] |= mask;
                    }
                }
            }
        }
        Ok(leaves_unevenly)
    }

    /// The register and the lanes an instruction writes, also under a predicate.
    ///
    /// `None` for one that writes nothing or that the lowering refuses.
    fn target(&mut self, inst: &Instruction) -> Option<(usize, u8)> {
        let dst = inst.dst.filter(|_| inst.opcode != Opcode::TexKill);
        if inst.opcode == Opcode::SetP {
            return Some((PREDICATE, dst.map_or(0b1111, |dst| dst.write_mask.0)));
        }
        let dst = dst?;
        let mask = dst.write_mask.0;
        if dst.reg.kind == RegKind::Addr && matches!(self.interface, Interface::Vertex(_)) {
            return Some((ADDRESS, mask));
        }
        let place = self.place(dst.reg, mask).ok()??;
        Some((place, mask))
    }
}

/// Whether a flow instruction has a condition, and one of constants of the draw alone.
fn compares_constants(inst: &Instruction) -> bool {
    let is_constant = |src: &SrcOperand| {
        let is_file = matches!(
            src.reg.kind,
            RegKind::Const | RegKind::ConstInt | RegKind::ConstBool
        );
        is_file && src.rel_addr.is_none()
    };
    !inst.srcs.is_empty() && inst.srcs.iter().all(is_constant)
}

/// The subroutine a call names.
fn label(inst: &Instruction) -> Result<u32, AirError> {
    let name = inst.srcs.first().ok_or(MISSING_OPERAND)?;
    Ok(name.reg.index.into())
}

#[cfg(test)]
mod tests;
