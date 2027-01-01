//! Lowers a D3D9 shader to single-assignment records.
//!
//! One forward pass translates the parsed instructions. Every register lane
//! holds the [`Value`] written last, so masks, swizzles and partial writes
//! cost no record, and a lane nothing wrote holds the value D3D9 gives it.
//! What a stage reads and returns is in [`mod@vertex`] and [`mod@pixel`], the opcodes
//! are in [`alu`] and [`sample`], flow control is in [`mod@flow`], the constant
//! files are in [`constants`], what only `ps_1_x` has is in [`sm1`], and the
//! derivatives of the inputs are in [`slopes`].
//!
//! A shader this module cannot translate is an error that names the cause.
//! That includes bytecode no compiler writes, such as a register past the end
//! of its file.

mod alu;
mod constants;
mod flow;
mod linkage;
mod pixel;
mod sample;
mod slopes;
mod sm1;
mod vertex;

use constants::{Constants, Overlay};
pub use flow::Flow;
pub use pixel::{lower as pixel, reads_covered_inputs};
use slopes::{Candidates, Slopes};
use sm1::ModelOne;
pub use vertex::lower as vertex;

use super::{
    super::{
        ir::{
            CmpFunc, DstMods, DstOperand, DxsoProgram, Instruction, RegKind, Register,
            RelativeAddr, SrcModifier, SrcOperand, Swizzle, WriteMask,
        },
        opcode::Opcode,
    },
    AirError, FloatCompare, FunctionBuilder, IntCompare, Intrinsic, MAX_SIZE, Options, Value,
    parts::{Lanes, XYZ, discard_where, lanes},
    pixel_stage::COLORS,
    sampling::Samplers,
};
use crate::dxso::LOG_TARGET;

/// Temporary registers of a stage.
const TEMPS: usize = 32;
/// Registers of the input file, and of each other small file.
const FILE: usize = 16;
/// Places for what a stage returns, behind the temporaries.
const OUTPUTS: usize = vertex::PLACES;

/// The address register, behind the outputs, whose lanes are `i32`s.
const ADDRESS: usize = TEMPS + OUTPUTS;
/// The predicate register, whose lanes are `i1`s.
const PREDICATE: usize = ADDRESS + 1;
/// Everything an instruction can write.
const REGISTERS: usize = PREDICATE + 1;

const MISSING_OPERAND: AirError = AirError::Unsupported("an instruction without an operand");
const NOT_RELATIVE: AirError =
    AirError::Unsupported("relative addressing outside the constants and the inputs");

/// What an emitter gives to the lowering of a shader.
pub struct Workspace<'a> {
    pub builder: &'a mut FunctionBuilder,
    pub flow: &'a mut Flow,
    pub options: Options,
}

/// The state of one lowering: what every register lane holds.
struct Lowering<'a> {
    builder: &'a mut FunctionBuilder,
    flow: &'a mut Flow,
    program: &'a DxsoProgram,
    /// The temporaries, the places of the outputs, then the address and the predicate register.
    registers: [Lanes; REGISTERS],
    /// Per input register and lane, a vector that has the value in the same lane.
    inputs: [Option<Lanes>; FILE],
    constants: Constants<'a>,
    samplers: Samplers,
    interface: Interface,
    /// Only for a pixel shader of model 1.
    model_one: Option<ModelOne>,
    options: Options,
    zero: Value,
    /// The number of the first round of a loop Metal must not unroll.
    ///
    /// Always zero, but made by [`hidden_zero`] in a shader with such a loop.
    /// Those are the loops whose count the draw gives, and the ones that write
    /// the address register.
    first_round: Value,
    /// The derivatives a block with a varying condition may need.
    slopes: Slopes,
}

/// The registers only one stage has.
enum Interface {
    Vertex(vertex::Outputs),
    Pixel(pixel::Inputs),
}

/// The value of a register before its swizzle.
enum Source {
    /// A vector.
    Vector(Value),
    /// A vector whose lanes count as -1 to 1.
    Clamped(Value),
    /// Per lane, a vector that has the value in the same lane.
    Vectors(Lanes),
    /// Four `float`s.
    Floats(Lanes),
    /// One `float` in every lane.
    Splat(Value),
    /// A row the shader defines.
    Row([f32; 4]),
    /// An `i32` vector read as `float`s.
    IntVector(Value),
    /// Four `i32`s read as `float`s.
    Ints(Lanes),
    /// Four `i1`s read as one or zero.
    Conditions(Lanes),
    /// A row of the constant file at an index only the GPU knows.
    Relative(Overlay),
    /// The input register whose number is this `i32`.
    RelativeInput(Value),
    /// The position of the pixel, from the centre the rasterizer gives.
    PixelPosition { center: Value, scale: Option<Value> },
}

/// Source operand `at` of an instruction.
fn operand(inst: &Instruction, at: usize) -> Result<&SrcOperand, AirError> {
    inst.srcs.get(at).ok_or(MISSING_OPERAND)
}

/// The comparison a `setp` names, where a NaN operand makes only `ne` hold.
const fn comparison(function: Option<CmpFunc>) -> FloatCompare {
    match function {
        Some(CmpFunc::Gt) => FloatCompare::Greater,
        Some(CmpFunc::Eq) | None => FloatCompare::Equal,
        Some(CmpFunc::Ge) => FloatCompare::GreaterEqual,
        Some(CmpFunc::Lt) => FloatCompare::Less,
        Some(CmpFunc::Ne) => FloatCompare::NotEqual,
        Some(CmpFunc::Le) => FloatCompare::LessEqual,
    }
}

/// What the signature depends on, collected before the first instruction.
struct Usage {
    /// Bit `kind` stands for a register kind an instruction reads.
    ///
    /// An integer or boolean constant the shader defines does not count.
    reads: u32,
    /// Bit `kind` stands for a register kind an instruction writes.
    writes: u32,
    /// The colour outputs written, one bit each.
    colors: u8,
    /// The highest float constant named.
    highest_constant: u16,
    /// Whether an instruction opens a block or calls a subroutine.
    has_flow: bool,
    /// The loops whose number of rounds the draw gives.
    counted_loops: usize,
    /// The loops whose number of rounds the shader defines.
    defined_loops: usize,
    /// The derivatives the instructions inside a block take.
    candidates: Candidates,
}

impl Usage {
    fn of(program: &DxsoProgram) -> Self {
        let mut usage = Self {
            reads: 0,
            writes: 0,
            colors: 0,
            highest_constant: 0,
            has_flow: false,
            counted_loops: 0,
            defined_loops: 0,
            candidates: Candidates::default(),
        };
        for def in &program.def_constants {
            usage.highest_constant = usage.highest_constant.max(def.reg.index);
        }
        // A call may be inside a block, so every subroutine counts as inside.
        let mut depth = 0_i32;
        let main = program.instructions.iter().map(|inst| (0, inst));
        let subroutines = program.subroutines.values().flatten();
        for (outer, inst) in main.chain(subroutines.map(|inst| (1, inst))) {
            match inst.opcode {
                Opcode::TexLd | Opcode::Dsx | Opcode::Dsy if depth + outer > 0 => {
                    usage.candidates.add(inst, program.major);
                }
                _ => {}
            }
            match inst.opcode {
                Opcode::If | Opcode::Ifc | Opcode::Loop | Opcode::Rep => depth += 1,
                Opcode::EndIf | Opcode::EndLoop | Opcode::EndRep => depth -= 1,
                _ => {}
            }
            match inst.opcode {
                Opcode::TexDepth | Opcode::TexM3x2Depth => {
                    usage.writes |= 1 << RegKind::DepthOut as u32;
                }
                Opcode::If
                | Opcode::Ifc
                | Opcode::Loop
                | Opcode::Rep
                | Opcode::Call
                | Opcode::CallNz => usage.has_flow = true,
                _ => {}
            }
            if let Some(dst) = &inst.dst {
                usage.writes |= 1 << dst.reg.kind as u32;
                if dst.reg.kind == RegKind::ColorOut {
                    usage.colors |= 1_u8.checked_shl(dst.reg.index.into()).unwrap_or(0);
                }
            }
            for (at, src) in inst.srcs.iter().enumerate() {
                let index = src.reg.index;
                let is_defined = match src.reg.kind {
                    RegKind::Const => {
                        let last = index
                            + if at == 1 {
                                matrix_rows(inst.opcode) - 1
                            } else {
                                0
                            };
                        usage.highest_constant = usage.highest_constant.max(last);
                        false
                    }
                    RegKind::ConstInt => {
                        let mut defs = program.def_int_constants.iter();
                        defs.any(|def| def.reg.index == index)
                    }
                    RegKind::ConstBool => {
                        let mut defs = program.def_bool_constants.iter();
                        defs.any(|def| def.reg.index == index)
                    }
                    _ => false,
                };
                let is_count = src.reg.kind == RegKind::ConstInt
                    && matches!(inst.opcode, Opcode::Loop | Opcode::Rep);
                if is_defined {
                    usage.defined_loops += usize::from(is_count);
                    continue;
                }
                usage.counted_loops += usize::from(is_count);
                usage.reads |= 1 << src.reg.kind as u32;
            }
        }
        usage
    }

    const fn reads(&self, kind: RegKind) -> bool {
        self.reads & (1 << kind as u32) != 0
    }

    const fn writes(&self, kind: RegKind) -> bool {
        self.writes & (1 << kind as u32) != 0
    }

    /// Whether a loop may start at [`hidden_zero`].
    ///
    /// Where the address register is written is not known here. A zero that
    /// no loop needs leaves no code behind.
    const fn hides_rounds(&self) -> bool {
        self.counted_loops > 0 || (self.defined_loops > 0 && self.writes(RegKind::Addr))
    }
}

/// Rows the second operand of an opcode spans.
const fn matrix_rows(opcode: Opcode) -> u16 {
    match opcode {
        Opcode::M4x4 | Opcode::M3x4 => 4,
        Opcode::M4x3 | Opcode::M3x3 => 3,
        Opcode::M3x2 => 2,
        _ => 1,
    }
}

/// The `i32` zero as a value Metal computes for every vertex or pixel.
///
/// `factor` keeps the `float` input, which is not negative, from zero to one
/// half, so the conversion always cuts it to zero. Metal does not see that.
///
/// Metal's compiler crashes on some loops of a count only the GPU knows that
/// compute with constants alone. A loop that counts from this zero depends on
/// the vertex or the pixel.
///
/// It also unrolls loops of a count it knows, and gets some wrong that move the
/// address register and read constants through it.
fn hidden_zero(builder: &mut FunctionBuilder, input: Value, factor: f32) -> Value {
    let factor = builder.f32(factor);
    let share = builder.fmul(input, factor);
    builder.call(Intrinsic::IntFromFloat, &[share])
}

impl<'a> Lowering<'a> {
    fn new(
        workspace: Workspace<'a>,
        program: &'a DxsoProgram,
        constants: Constants<'a>,
        samplers: Samplers,
        interface: Interface,
    ) -> Self {
        let Workspace {
            builder,
            flow,
            options,
        } = workspace;
        let zero = builder.f32(0.0);
        let origin = builder.i32(0);
        let no = builder.bool(false);
        let mut registers = [[zero; 4]; REGISTERS];
        registers[ADDRESS] = [origin; 4];
        registers[PREDICATE] = [no; 4];
        Self {
            builder,
            flow,
            program,
            registers,
            inputs: [None; FILE],
            constants,
            samplers,
            interface,
            model_one: None,
            options,
            zero,
            first_round: origin,
            slopes: Slopes::NONE,
        }
    }

    /// Stop at a function of any length instead of filling the memory.
    const fn check_size(&self) -> Result<(), AirError> {
        if self.builder.size() + self.flow.size() > MAX_SIZE {
            return Err(AirError::TooLarge);
        }
        Ok(())
    }

    fn instruction(&mut self, inst: &Instruction) -> Result<(), AirError> {
        let mut predicate = inst.predicate.iter();
        if predicate.any(|predicate| predicate.rel_addr.is_some()) {
            return Err(NOT_RELATIVE);
        }
        if self.model_one.is_some() {
            return self.instruction_of_model_1(inst);
        }
        let mask = inst.dst.map_or(0, |dst| dst.write_mask.0);
        let value = match inst.opcode {
            Opcode::Nop | Opcode::Ret => return Ok(()),
            Opcode::TexKill => return self.kill(inst),
            Opcode::SetP => return self.set_predicate(inst),
            Opcode::MovA => return self.set_address(inst),
            Opcode::TexLd | Opcode::TexLdL | Opcode::TexLdD => self.sample(inst, mask)?,
            _ => self.arithmetic(inst, mask)?,
        };
        let dst = inst.dst.ok_or(MISSING_OPERAND)?;
        if dst.reg.kind == RegKind::Addr && matches!(self.interface, Interface::Vertex(_)) {
            // A `mov` to the address register rounds down, where `mova` takes
            // the nearest integer.
            self.store_address(mask, value, Intrinsic::Floor, None);
            return Ok(());
        }
        self.store(dst, value, inst.predicate.as_ref())
    }

    /// The lanes `needed` names of source operand `at`; the others hold no meaning.
    fn read(&mut self, inst: &Instruction, at: usize, needed: u8) -> Result<Lanes, AirError> {
        self.read_operand(operand(inst, at)?, needed)
    }

    fn read_operand(&mut self, operand: &SrcOperand, needed: u8) -> Result<Lanes, AirError> {
        let source = self.source(operand.reg, operand.rel_addr)?;
        let Swizzle(swizzle) = operand.swizzle;
        let mut value = [self.zero; 4];
        for lane in lanes(needed) {
            value[usize::from(lane)] = self.lane(&source, swizzle[usize::from(lane)]);
        }
        let divisor = match operand.modifier {
            SrcModifier::None => return Ok(value),
            SrcModifier::Dz => self.lane(&source, swizzle[2]),
            SrcModifier::Dw => self.lane(&source, swizzle[3]),
            _ => self.zero,
        };
        for lane in lanes(needed) {
            let lane = &mut value[usize::from(lane)];
            *lane = self.modify(*lane, operand.modifier, divisor);
        }
        Ok(value)
    }

    /// The register `reg` names, or for a relative operand the row at its index.
    fn source(&mut self, reg: Register, rel: Option<RelativeAddr>) -> Result<Source, AirError> {
        let index = usize::from(reg.index);
        if let Some(rel) = rel {
            if self.model_one.is_some() {
                return Err(NOT_RELATIVE);
            }
            let offset = match reg.kind {
                RegKind::Const | RegKind::Input => self.offset(rel)?,
                _ => return Err(NOT_RELATIVE),
            };
            if reg.kind == RegKind::Const {
                return Ok(self.constants.relative(self.builder, offset, reg.index));
            }
            let base = self.builder.i32(reg.index.into());
            return Ok(Source::RelativeInput(
                self.builder.add_wrapping(offset, base),
            ));
        }
        match (reg.kind, &self.interface) {
            (RegKind::Temp, _) if index < TEMPS => Ok(Source::Floats(self.registers[index])),
            (RegKind::Temp, _) => Err(AirError::Unsupported("a temporary past r31")),
            (RegKind::Const, _) => Ok(self.constants.float(self.builder, reg.index)),
            (RegKind::ConstInt, _) => self.constants.int(self.builder, reg.index),
            (RegKind::ConstBool, _) => self.constants.bool(self.builder, reg.index),
            (RegKind::Predicate, _) => Ok(Source::Conditions(self.registers[PREDICATE])),
            (RegKind::Input, _) => {
                let input = self.inputs.get(index).copied();
                match (input, &self.interface) {
                    (Some(Some(vectors)), _) => Ok(Source::Vectors(vectors)),
                    // No vertex declaration fills a register without a semantic.
                    (Some(None), Interface::Vertex(_)) => Ok(Source::Splat(self.zero)),
                    _ => Err(AirError::Unsupported("an input without a declaration")),
                }
            }
            (RegKind::Loop, _) => {
                let counter = self.loop_counter();
                Ok(Source::Ints([counter; 4]))
            }
            (RegKind::Addr, Interface::Vertex(_)) => Ok(Source::Ints(self.registers[ADDRESS])),
            (_, Interface::Pixel(inputs)) => match reg.kind {
                RegKind::ColorOut if index < COLORS => {
                    Ok(Source::Floats(self.registers[TEMPS + index]))
                }
                RegKind::Addr => self.texture_register(index),
                _ => inputs.source(reg, self.zero),
            },
            _ => Err(AirError::Unsupported(
                "a register a vertex shader cannot read",
            )),
        }
    }

    /// The `i32` a relative operand adds to its register number.
    fn offset(&mut self, rel: RelativeAddr) -> Result<Value, AirError> {
        match rel.reg.kind {
            RegKind::Addr => Ok(self.registers[ADDRESS][usize::from(rel.swizzle.0[0])]),
            RegKind::Loop => Ok(self.loop_counter()),
            _ => Err(AirError::Unsupported(
                "relative addressing by neither a0 nor aL",
            )),
        }
    }

    /// `aL`, an `i32`; zero outside a `loop`.
    fn loop_counter(&mut self) -> Value {
        self.flow.counter().unwrap_or_else(|| {
            mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                "air: aL read outside a loop, it reads zero"
            );
            self.builder.i32(0)
        })
    }

    /// Lane `lane` of the input register whose number is `index`, zero past the file.
    fn relative_input(&mut self, index: Value, lane: u8) -> Value {
        let mut value = self.zero;
        for (number, input) in (0..).zip(self.inputs) {
            let Some(vectors) = input else {
                continue;
            };
            let input = self.builder.extract(vectors[usize::from(lane)], lane);
            let number = self.builder.i32(number);
            let is_named = self.builder.icmp(IntCompare::Equal, index, number);
            value = self.builder.select(is_named, input, value);
        }
        value
    }

    /// Lane `lane` of a register as a `float`.
    fn lane(&mut self, source: &Source, lane: u8) -> Value {
        let at = usize::from(lane);
        match source {
            Source::Vector(vector) => self.builder.extract(*vector, lane),
            Source::Clamped(vector) => {
                let value = self.builder.extract(*vector, lane);
                let [low, high] = [-1.0, 1.0].map(|bound| self.builder.f32(bound));
                self.builder.call(Intrinsic::Clamp, &[value, low, high])
            }
            Source::Vectors(vectors) => self.builder.extract(vectors[at], lane),
            Source::Floats(values) => values[at],
            Source::Splat(value) => *value,
            Source::Row(row) => self.builder.f32(row[at]),
            Source::IntVector(vector) => {
                let int = self.builder.extract(*vector, lane);
                self.builder.call(Intrinsic::FloatFromInt, &[int])
            }
            Source::Ints(ints) => self.builder.call(Intrinsic::FloatFromInt, &[ints[at]]),
            Source::Conditions(conditions) => self.truth(conditions[at]),
            Source::RelativeInput(index) => self.relative_input(*index, lane),
            Source::Relative(overlay) => self.constants.lane(self.builder, overlay, lane),
            Source::PixelPosition { center, scale } => {
                let center = self.builder.extract(*center, lane);
                match scale {
                    // Into a scaled target, the pixel of the size the
                    // application asked for that the centre falls in.
                    Some(scale) if lane < 2 => {
                        let scale = self.builder.extract(*scale, lane);
                        let position = self.builder.fmul(center, scale);
                        self.builder.call(Intrinsic::Floor, &[position])
                    }
                    Some(_) => center,
                    // D3D9 counts whole pixels.
                    None => self.add_constant(center, -0.5),
                }
            }
        }
    }

    fn add_constant(&mut self, value: Value, addend: f32) -> Value {
        let addend = self.builder.f32(addend);
        self.builder.fadd(value, addend)
    }

    fn scale(&mut self, value: Value, factor: f32) -> Value {
        let factor = self.builder.f32(factor);
        self.builder.fmul(value, factor)
    }

    /// One where a condition holds, else zero.
    fn truth(&mut self, condition: Value) -> Value {
        let one = self.builder.f32(1.0);
        self.builder.select(condition, one, self.zero)
    }

    /// Apply a source modifier; `divisor` is the lane `_dz` or `_dw` divides by.
    ///
    /// Their quotient by zero counts as one.
    fn modify(&mut self, value: Value, modifier: SrcModifier, divisor: Value) -> Value {
        let builder = &mut *self.builder;
        match modifier {
            SrcModifier::None => value,
            SrcModifier::Neg => builder.fneg(value),
            SrcModifier::Bias => self.add_constant(value, -0.5),
            SrcModifier::BiasNeg => {
                let half = builder.f32(0.5);
                builder.fsub(half, value)
            }
            SrcModifier::Sign => {
                let [two, minus_one] = [2.0, -1.0].map(|value| builder.f32(value));
                builder.call(Intrinsic::MulAdd, &[value, two, minus_one])
            }
            SrcModifier::SignNeg => {
                let [minus_two, one] = [-2.0, 1.0].map(|value| builder.f32(value));
                builder.call(Intrinsic::MulAdd, &[value, minus_two, one])
            }
            SrcModifier::Comp => {
                let one = builder.f32(1.0);
                builder.fsub(one, value)
            }
            SrcModifier::X2 => self.scale(value, 2.0),
            SrcModifier::X2Neg => self.scale(value, -2.0),
            SrcModifier::Dz | SrcModifier::Dw => {
                let is_zero = builder.fcmp(FloatCompare::Equal, divisor, self.zero);
                let quotient = builder.fdiv(value, divisor);
                let one = builder.f32(1.0);
                builder.select(is_zero, one, quotient)
            }
            SrcModifier::Abs => builder.call(Intrinsic::Abs, &[value]),
            SrcModifier::AbsNeg => {
                let value = builder.call(Intrinsic::Abs, &[value]);
                builder.fneg(value)
            }
            SrcModifier::Not => {
                let is_zero = builder.fcmp(FloatCompare::NotEqual, value, self.zero);
                let is_zero = builder.not(is_zero);
                self.truth(is_zero)
            }
        }
    }

    /// Write the lanes of the mask, under the predicate if the instruction has one.
    fn store(
        &mut self,
        dst: DstOperand,
        value: Lanes,
        predicate: Option<&SrcOperand>,
    ) -> Result<(), AirError> {
        if let Some(rel) = dst.rel_addr {
            return self.store_indexed(dst, rel, value, predicate);
        }
        let mask = dst.write_mask.0;
        let Some(place) = self.place(dst.reg, mask)? else {
            return Ok(());
        };
        self.touch(place);
        self.start_write(place);
        for lane in lanes(mask) {
            let at = usize::from(lane);
            let new = self.shaped(dst, value[at]);
            let old = self.registers[place][at];
            self.registers[place][at] = self.choose(predicate, lane, new, old);
        }
        Ok(())
    }

    /// A lane of a result under the shift and the limit of its destination.
    fn shaped(&mut self, dst: DstOperand, mut value: Value) -> Value {
        if dst.shift_scale != 0 {
            value = self.scale(value, 2.0_f32.powi(dst.shift_scale.into()));
        }
        if dst.mods.contains(DstMods::SATURATE) {
            value = self.builder.call(Intrinsic::Saturate, &[value]);
        }
        value
    }

    /// As [`Self::store`], to the output whose number is that of `dst` plus an index.
    ///
    /// Each declared output takes the value where the index names it. D3D9
    /// leaves a write past them undefined, and here it goes nowhere.
    fn store_indexed(
        &mut self,
        dst: DstOperand,
        rel: RelativeAddr,
        mut value: Lanes,
        predicate: Option<&SrcOperand>,
    ) -> Result<(), AirError> {
        let mask = dst.write_mask.0;
        let offset = self.offset(rel)?;
        let base = self.builder.i32(dst.reg.index.into());
        let index = self.builder.add_wrapping(offset, base);
        for lane in lanes(mask) {
            let lane = &mut value[usize::from(lane)];
            *lane = self.shaped(dst, *lane);
        }
        for (number, place) in (0..).zip(self.indexed_places(dst)) {
            let Some(place) = place else {
                continue;
            };
            let number = self.builder.i32(number);
            let is_named = self.builder.icmp(IntCompare::Equal, index, number);
            self.touch(place);
            for lane in lanes(mask) {
                let at = usize::from(lane);
                let old = self.registers[place][at];
                let new = self.choose(predicate, lane, value[at], old);
                self.registers[place][at] = self.builder.select(is_named, new, old);
            }
        }
        Ok(())
    }

    /// Per number of an output, where a write with a relative index may go.
    fn indexed_places(&mut self, dst: DstOperand) -> [Option<usize>; FILE] {
        match &mut self.interface {
            Interface::Vertex(outputs) => outputs
                .indexed_places(dst.reg.kind, dst.write_mask.0)
                .map(|place| place.map(|place| TEMPS + place)),
            // Only `vs_3_0` has such a destination.
            Interface::Pixel(_) => [None; FILE],
        }
    }

    /// Where a write to `reg` goes; `None` for one that has no effect.
    fn place(&mut self, reg: Register, mask: u8) -> Result<Option<usize>, AirError> {
        let index = usize::from(reg.index);
        if reg.kind == RegKind::Temp {
            return if index < TEMPS {
                Ok(Some(index))
            } else {
                Err(AirError::Unsupported("a temporary past r31"))
            };
        }
        let output = match &mut self.interface {
            Interface::Vertex(outputs) => outputs.place(reg, mask)?,
            Interface::Pixel(_) => Some(pixel::place(reg, self.model_one.is_some())?),
        };
        Ok(output.map(|output| TEMPS + output))
    }

    /// `new` where the predicate of the lane holds or there is none, else `old`.
    fn choose(
        &mut self,
        predicate: Option<&SrcOperand>,
        lane: u8,
        new: Value,
        old: Value,
    ) -> Value {
        let Some(predicate) = predicate else {
            return new;
        };
        let condition = self.predicate_lane(predicate, lane);
        self.builder.allow_non_finite();
        self.builder.select(condition, new, old)
    }

    /// Whether the predicate lets an instruction work on a lane.
    fn predicate_lane(&mut self, predicate: &SrcOperand, lane: u8) -> Value {
        let selected = predicate.swizzle.0[usize::from(lane)];
        let condition = self.registers[PREDICATE][usize::from(selected)];
        if predicate.modifier == SrcModifier::Not {
            self.builder.not(condition)
        } else {
            condition
        }
    }

    fn set_predicate(&mut self, inst: &Instruction) -> Result<(), AirError> {
        let WriteMask(mask) = inst.dst.map_or(WriteMask::ALL, |dst| dst.write_mask);
        let a = self.read(inst, 0, mask)?;
        let b = self.read(inst, 1, mask)?;
        let compare = comparison(inst.cmp_func);
        // The register gates its own update, so every lane sees the old one.
        let old = self.registers[PREDICATE];
        let mut result = old;
        for lane in lanes(mask) {
            let at = usize::from(lane);
            let holds = self.builder.fcmp(compare, a[at], b[at]);
            result[at] = self.choose(inst.predicate.as_ref(), lane, holds, old[at]);
        }
        self.touch(PREDICATE);
        self.registers[PREDICATE] = result;
        Ok(())
    }

    fn set_address(&mut self, inst: &Instruction) -> Result<(), AirError> {
        let dst = inst.dst.as_ref().ok_or(MISSING_OPERAND)?;
        let is_vertex = matches!(self.interface, Interface::Vertex(_));
        if !is_vertex || dst.reg.kind != RegKind::Addr {
            return Err(AirError::Unsupported("mova to another register than a0"));
        }
        let mask = dst.write_mask.0;
        let value = self.read(inst, 0, mask)?;
        self.store_address(mask, value, Intrinsic::Round, inst.predicate.as_ref());
        Ok(())
    }

    fn store_address(
        &mut self,
        mask: u8,
        value: Lanes,
        round: Intrinsic,
        predicate: Option<&SrcOperand>,
    ) {
        self.touch(ADDRESS);
        for lane in lanes(mask) {
            let at = usize::from(lane);
            let whole = self.builder.call(round, &[value[at]]);
            let whole = self.builder.call(Intrinsic::IntFromFloat, &[whole]);
            let old = self.registers[ADDRESS][at];
            self.registers[ADDRESS][at] = self.choose(predicate, lane, whole, old);
        }
    }

    /// `texkill`: end the fragment where a lane of the mask is negative.
    ///
    /// The operand has the form of a destination, and a predicate leaves out
    /// the lanes it does not hold for. Model 1 tests the first three lanes
    /// whatever the mask.
    fn kill(&mut self, inst: &Instruction) -> Result<(), AirError> {
        let dst = inst.dst.as_ref().ok_or(MISSING_OPERAND)?;
        if matches!(self.interface, Interface::Vertex(_)) {
            return Err(AirError::Unsupported("texkill in a vertex shader"));
        }
        let mask = if self.model_one.is_some() {
            XYZ
        } else {
            dst.write_mask.0
        };
        let source = self.killing_register(dst.reg)?;
        let mut below = [self.zero; 4];
        let mut len = 0;
        for lane in lanes(mask) {
            let value = self.lane(&source, lane);
            let mut kills = self.builder.fcmp(FloatCompare::Less, value, self.zero);
            if let Some(predicate) = &inst.predicate {
                let is_tested = self.predicate_lane(predicate, lane);
                kills = self.builder.and(is_tested, kills);
            }
            below[len] = kills;
            len += 1;
        }
        let condition = match below[..len] {
            [] => return Ok(()),
            [one] => one,
            [a, b] => self.builder.or(a, b),
            [_, _, _] => {
                let vector = self.builder.vector(&below[..3]);
                self.builder.call(Intrinsic::Any3, &[vector])
            }
            _ => {
                let vector = self.builder.vector(&below);
                self.builder.call(Intrinsic::Any4, &[vector])
            }
        };
        discard_where(self.builder, condition);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
