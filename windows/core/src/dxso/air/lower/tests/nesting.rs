//! Random shaders with blocks in blocks, against an interpreter of the bytecode.
//!
//! The twin is not the judge here. Metal can draw a loop wrongly, in either
//! compiler's shader, when it computes a sum from constants alone. The values
//! here therefore all start from the pixel. D3D9 has `aL` only as an index.

use super::{
    program::{
        ADD, AL, BREAK, BREAKC, BREAKP, CALL, ELSE, ENDIF, ENDLOOP, ENDREP, FRC, IF, IFC, LABEL,
        LOOP, MAX, MIN, MOV, MUL, NOT, P0, REP, RET, Reg, SETP, SUB, boolean, int, label, r,
    },
    scene::Random,
    *,
};
use crate::dxso::{
    RegKind,
    air::tests::metal::CLEAR,
    ir::{CmpFunc, Instruction, SrcModifier, SrcOperand},
    opcode::Opcode,
};

/// The integer constants a shader does not define.
const INTS: [[i32; 4]; 2] = [[2, 1, 1, 0], [4, -1, 2, 0]];
/// The constant `aL` counts from, with rows of quarters around it.
const ROWS: u32 = 30;
/// The boolean constants, one bit each.
const BOOLS: u32 = 0b01;

/// Writes shaders with blocks in blocks from random numbers.
///
/// Every value is a multiple of a quarter, so no operation rounds.
struct Generator {
    random: Random,
    /// Statements left.
    budget: usize,
    /// Open loops, and those of them with a counter.
    loops: usize,
    counters: usize,
}

impl Generator {
    fn register(&mut self) -> Reg {
        r(u32::try_from(self.random.below(4)).expect("small"))
    }

    fn source(&mut self) -> Src {
        let lane = |random: &mut Random| u32::try_from(random.below(4)).expect("a lane");
        let swizzle = std::array::from_fn(|_| lane(&mut self.random));
        match self.random.below(6) {
            0 | 1 => r(5).swizzle(swizzle),
            2 => r(6).swizzle(swizzle).negated(),
            3 => self.register().swizzle(swizzle).negated(),
            _ => self.register().swizzle(swizzle),
        }
    }

    fn comparison(&mut self) -> u32 {
        u32::try_from(1 + self.random.below(6)).expect("small") << 16
    }

    fn block(&mut self, mut program: Program, depth: usize) -> Program {
        for _ in 0..=self.random.below(5) {
            if self.budget == 0 {
                break;
            }
            self.budget -= 1;
            program = self.statement(program, depth);
        }
        program
    }

    fn statement(&mut self, program: Program, depth: usize) -> Program {
        let mask = u32::try_from(1 + self.random.below(15)).expect("a mask");
        let [x, y] = [self.source(), self.source()];
        let comparison = self.comparison();
        if self.counters > 0 && self.random.below(6) == 0 {
            let row = c(ROWS).relative(AL, 0);
            return program.op(
                ADD,
                self.register().write(mask),
                &[row, r(5 + mask % 2).read()],
            );
        }
        match self.random.below(16) {
            0..=2 if depth < 5 => {
                let program = match self.random.below(4) {
                    0 => program.bare(IF, &[boolean(u32::from(depth.is_multiple_of(2))).read()]),
                    1 => program.bare(IF, &[P0.lane(mask % 4)]),
                    _ => program.bare(IFC | comparison, &[x, y]),
                };
                let mut program = self.block(program, depth + 1);
                if self.random.below(3) > 0 {
                    program = self.block(program.bare(ELSE, &[]), depth + 1);
                }
                program.bare(ENDIF, &[])
            }
            3 if self.loops < 3 => {
                let program = program.bare(REP, &[int(1 + mask % 3).read()]);
                self.loops += 1;
                let program = self.block(program, depth + 1);
                self.loops -= 1;
                program.bare(ENDREP, &[])
            }
            4 | 5 if self.loops < 3 => {
                let program = program.bare(LOOP, &[AL.read(), int(1 + mask % 3).read()]);
                self.loops += 1;
                self.counters += 1;
                let program = self.block(program, depth + 1);
                self.loops -= 1;
                self.counters -= 1;
                program.bare(ENDLOOP, &[])
            }
            6 if self.loops > 0 => program.bare(BREAKC | comparison, &[x, y]),
            7 if self.loops > 0 => program.bare(BREAKP, &[P0.lane(mask % 4).modifier(NOT)]),
            8 if self.loops > 0 && depth > 1 => program.bare(BREAK, &[]),
            9 if depth < 5 && self.loops < 2 => program.bare(CALL, &[label(0).read()]),
            10 => program.op(SETP | comparison, P0.write(mask), &[x, y]),
            11 => program.op_if(P0.read(), MOV, self.register().write(mask), &[x]),
            12 => program.op(MOV, oc(1).write(mask), &[x]),
            13 => program.op(MIN, self.register().write(mask), &[x, y]),
            14 => program.op(MAX, self.register().write(mask), &[x, y]),
            _ => program.op(ADD, self.register().write(mask), &[x, y]),
        }
    }

    fn shader(&mut self) -> Program {
        let program = pixel_with_inputs()
            .define(4, [0.25, -0.5, 1.0, 0.0])
            .define(5, [0.75, 2.0, -1.0, 0.5])
            .define(6, [4.0, 0.25, 64.0, -64.0])
            .define_int(3, [3, 2, -1, 0]);
        // The first two registers are the inputs in quarters.
        let program = (0..2).fold(program, |program, at| {
            program
                .op(MUL, r(at).all(), &[v(at).read(), c(6).lane(0)])
                .op(FRC, r(4).all(), &[r(at).read()])
                .op(SUB, r(at).all(), &[r(at).read(), r(4).read()])
                .op(MUL, r(at).all(), &[r(at).read(), c(6).lane(1)])
        });
        let program = (0..2).fold(program, |program, at| {
            program.op(MOV, r(5 + at).all(), &[r(at).read()])
        });
        self.budget = 40;
        let mut program = program;
        while self.budget > 0 {
            program = self.block(program, 0);
        }
        // Sums can grow in nested loops, which the clamp ends.
        let program = (0..2).fold(program, |program, at| {
            program
                .op(ADD, r(4).all(), &[r(at).read(), r(at + 2).read()])
                .op(MIN, r(4).all(), &[r(4).read(), c(6).lane(2)])
                .op(MAX, r(4).all(), &[r(4).read(), c(6).lane(3)])
                .op(ADD, oc(at).all(), &[r(4).read(), oc(1).read()])
        });
        let program = (0..2).fold(program, |program, at| {
            program.op(MOV, oc(2 + at).all(), &[v(at).read()])
        });
        let program = program.bare(RET, &[]).bare(LABEL, &[label(0).read()]);
        self.budget = 6;
        // The subroutine makes no call: depth 5 allows none.
        let program = self.block(program, 5);
        program.bare(RET, &[])
    }
}

/// The row `counter` behind the first of [`ROWS`].
fn row(counter: i32) -> [f32; 4] {
    let number = f32::from(i16::try_from(counter).expect("small"));
    [0.25 * number, 1.0 - number, 0.5, -0.75 * number]
}

/// One pixel of a shader as D3D9 defines it.
struct Interpreter<'a> {
    program: &'a DxsoProgram,
    inputs: [[f32; 4]; 2],
    temps: [[f32; 4]; 7],
    colors: [[f32; 4]; 4],
    predicate: [bool; 4],
}

/// A loop an [`Interpreter`] is in.
struct Round {
    /// The instruction behind the start of the loop.
    body: usize,
    left: i32,
    /// `aL` and its step.
    counter: Option<[i32; 2]>,
}

/// The `else` or the end that belongs to the block or side starting at `at`.
fn partner(body: &[Instruction], at: usize) -> usize {
    let mut depth = 0;
    for (number, inst) in body.iter().enumerate().skip(at + 1) {
        match inst.opcode {
            Opcode::If | Opcode::Ifc | Opcode::Rep | Opcode::Loop => depth += 1,
            Opcode::Else | Opcode::EndIf | Opcode::EndRep | Opcode::EndLoop if depth == 0 => {
                return number;
            }
            Opcode::EndIf | Opcode::EndRep | Opcode::EndLoop => depth -= 1,
            _ => {}
        }
    }
    panic!("a block without its end");
}

impl Interpreter<'_> {
    fn read(&self, operand: &SrcOperand, rounds: &[Round]) -> [f32; 4] {
        let index = usize::from(operand.reg.index);
        let register = match operand.reg.kind {
            RegKind::Temp => self.temps[index],
            RegKind::Input => self.inputs[index],
            RegKind::ColorOut => self.colors[index],
            RegKind::Const if operand.rel_addr.is_some() => {
                let counter = rounds.iter().rev().find_map(|round| round.counter);
                let [counter, _] = counter.expect("a counter");
                return row(counter);
            }
            RegKind::Const => {
                let mut defs = self.program.def_constants.iter();
                defs.find(|def| usize::from(def.reg.index) == index)
                    .expect("a definition")
                    .value
            }
            RegKind::ConstBool => [f32::from(u8::from(BOOLS & (1 << index) != 0)); 4],
            RegKind::Predicate => self.predicate.map(|holds| f32::from(u8::from(holds))),
            kind => panic!("no value for {kind:?}"),
        };
        operand.swizzle.0.map(|lane| {
            let value = register[usize::from(lane)];
            match operand.modifier {
                SrcModifier::Neg => -value,
                SrcModifier::Not => 1.0 - value,
                _ => value,
            }
        })
    }

    fn holds(&self, inst: &Instruction, rounds: &[Round]) -> bool {
        let [a, ..] = self.read(&inst.srcs[0], rounds);
        match inst.opcode {
            Opcode::If | Opcode::BreakP => a > 0.0,
            Opcode::Break => true,
            _ => compare(inst.cmp_func, a, self.read(&inst.srcs[1], rounds)[0]),
        }
    }

    fn run(&mut self, body: &[Instruction]) {
        let mut rounds: Vec<Round> = Vec::new();
        let mut at = 0;
        while let Some(inst) = body.get(at) {
            at = match inst.opcode {
                Opcode::EndIf => at,
                Opcode::If | Opcode::Ifc if self.holds(inst, &rounds) => at,
                Opcode::If | Opcode::Ifc | Opcode::Else => partner(body, at),
                Opcode::Rep | Opcode::Loop => {
                    let constant = inst.srcs.last().expect("a constant").reg.index;
                    let mut defs = self.program.def_int_constants.iter();
                    let defined = defs.find(|def| def.reg.index == constant);
                    let [count, first, step, _] =
                        defined.map_or_else(|| INTS[usize::from(constant) - 1], |def| def.value);
                    let counter = (inst.opcode == Opcode::Loop).then_some([first, step]);
                    rounds.push(Round {
                        body: at,
                        left: count,
                        counter,
                    });
                    at
                }
                Opcode::EndRep | Opcode::EndLoop => {
                    let round = rounds.last_mut().expect("a loop");
                    round.left -= 1;
                    if let Some([counter, step]) = &mut round.counter {
                        *counter += *step;
                    }
                    if round.left > 0 {
                        round.body
                    } else {
                        rounds.pop();
                        at
                    }
                }
                Opcode::Break | Opcode::BreakC | Opcode::BreakP => {
                    if inst.opcode == Opcode::Break || self.holds(inst, &rounds) {
                        partner(body, rounds.pop().expect("a loop").body)
                    } else {
                        at
                    }
                }
                Opcode::Call => {
                    let program = self.program;
                    self.run(&program.subroutines[&u32::from(inst.srcs[0].reg.index)]);
                    at
                }
                _ => {
                    self.compute(inst, &rounds);
                    at
                }
            } + 1;
        }
    }

    fn compute(&mut self, inst: &Instruction, rounds: &[Round]) {
        let operands: Vec<_> = inst.srcs.iter().map(|src| self.read(src, rounds)).collect();
        let dst = inst.dst.expect("a destination");
        let old = self.predicate;
        for lane in (0..4).filter(|lane| dst.write_mask.0 & (1 << lane) != 0) {
            if inst.predicate.is_some() && !old[lane] {
                continue;
            }
            let a = operands[0][lane];
            let b = operands.get(1).map_or(0.0, |operand| operand[lane]);
            let value = match inst.opcode {
                Opcode::Mov => a,
                Opcode::Add => a + b,
                Opcode::Sub => a - b,
                Opcode::Mul => a * b,
                Opcode::Min => a.min(b),
                Opcode::Max => a.max(b),
                Opcode::Frc => a - a.floor(),
                Opcode::SetP => {
                    self.predicate[lane] = compare(inst.cmp_func, a, b);
                    continue;
                }
                opcode => panic!("no result for {opcode:?}"),
            };
            let index = usize::from(dst.reg.index);
            if dst.reg.kind == RegKind::Temp {
                self.temps[index][lane] = value;
            } else {
                self.colors[index][lane] = value;
            }
        }
    }
}

fn compare(function: Option<CmpFunc>, a: f32, b: f32) -> bool {
    let order = a.partial_cmp(&b).expect("numbers");
    match function.expect("a comparison") {
        CmpFunc::Gt => order.is_gt(),
        CmpFunc::Eq => order.is_eq(),
        CmpFunc::Ge => order.is_ge(),
        CmpFunc::Lt => order.is_lt(),
        CmpFunc::Ne => order.is_ne(),
        CmpFunc::Le => order.is_le(),
    }
}

#[test]
fn random_nesting_gives_what_the_bytecode_says() {
    let mut generator = Generator {
        random: Random::new(77),
        budget: 0,
        loops: 0,
        counters: 0,
    };
    let variant = VariantKey {
        color_out_mask: 0b1111,
        ..VariantKey::default()
    };
    let mut inputs = Inputs::new(323);
    inputs.bools = BOOLS;
    inputs.ints[1..3].copy_from_slice(&INTS);
    for counter in -8..8 {
        let first = i32::try_from(ROWS).expect("small");
        inputs.set(
            usize::try_from(first + counter).expect("a row"),
            row(counter),
        );
    }
    let mut varied = 0;
    for number in 0..200 {
        let program = generator.shader().parse();
        let comparison = scene::compare_pixel(&mut Emitter::new(), &program, variant, &inputs);
        let Some(comparison) = comparison.expect("AIR") else {
            return;
        };
        let [first, second, v0, v1, _] = &comparison.air[..] else {
            panic!("four colours and the depth");
        };
        let mut results = Vec::new();
        for pixel in 0..first.len() {
            if v0[pixel][0].to_bits() == CLEAR.to_bits() {
                continue;
            }
            let mut interpreter = Interpreter {
                program: &program,
                inputs: [v0[pixel], v1[pixel]],
                temps: [[0.0; 4]; 7],
                colors: [[0.0; 4]; 4],
                predicate: [false; 4],
            };
            interpreter.run(&program.instructions);
            let name = format!("shader {number}, pixel {pixel}");
            assert_close(&name, first[pixel], interpreter.colors[0]);
            assert_close(&name, second[pixel], interpreter.colors[1]);
            results.push(first[pixel].map(f32::to_bits));
        }
        results.sort_unstable();
        results.dedup();
        varied += usize::from(results.len() > 8);
    }
    assert!(varied > 130, "only {varied} shaders differ between pixels");
}
