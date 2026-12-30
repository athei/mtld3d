//! Writes random shaders the validator of D3D9 accepts, and the draws for them.
//!
//! The same seed gives the same shader on every run. Every register is
//! written before it is read, an instruction reads as few constants and
//! inputs as its model allows, and flow control nests no deeper than D3D9
//! permits. Relative indices stay inside the file.
//!
//! Two kinds of shader are left out because Metal itself, not the emitter,
//! gets them wrong:
//!
//! - A loop with a count from `defi` whose body depends on constants alone.
//!   Metal's compiler evaluates it and returns a wrong result. Every such
//!   loop here adds an input to a register.
//! - A texture coordinate made from a derivative. The derivative of a
//!   constant is zero, but a sample there changes from run to run. The
//!   registers derivatives flow into ([`DERIVED`]) are never a coordinate.

use super::super::{
    program::{
        ABS, ADD, AL, BIASED, BREAK, BREAKC, BREAKP, CALL, CALLNZ, CMP, CRS, DP2ADD, DP3, DP4, DST,
        DSX, DSY, Dst, ELSE, ENDIF, ENDLOOP, ENDREP, EXP, EXPP, FRC, IF, IFC, LABEL, LIT, LOG,
        LOGP, LOOP, LRP, M3X2, M3X3, M3X4, M4X3, M4X4, MAD, MAX, MIN, MOV, MOVA, MUL, NOP, NOT,
        NRM, ODEPTH, P0, POW, PROJECTED, Program, RCP, REP, RET, RSQ, Reg, SETP, SGE, SGN, SINCOS,
        SLT, SUB, Src, TEXKILL, TEXLD, TEXLDD, TEXLDL, VFACE, VPOS, a, boolean, c, int, label, o,
        oc, od, ot, r, raster, s, v,
    },
    scene::{Inputs, POINTS, Random},
};
use crate::dxso::{DeclUsage, TextureType, VariantFlags, VariantKey, VsSamplerKinds};

mod legacy;

/// The profile of a shader.
// Copy: a tag, tested for every operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Vs1,
    Ps11,
    Ps12,
    Ps13,
    Ps14,
    Vs2,
    Vs3,
    Ps2,
    Ps2X,
    Ps3,
}

/// Temporary registers a shader uses.
const TEMPS: usize = 7;
/// The temporaries derivatives flow into, and what is computed from them.
///
/// One is left as a destination when two are operands.
const DERIVED: [u32; 3] = [4, 5, 6];
/// The first constant a relative operand is counted from.
const RELATIVE: usize = 4;
/// Constants an operand names or reaches.
const CONSTANTS: usize = 24;
/// The constant with a value above zero in every lane.
const POSITIVE: u32 = 26;
/// The constant with zero, minus zero, one and minus one.
const SIGNED: u32 = 27;
/// The constant with both infinities.
const INFINITE: u32 = 28;
/// The first of the two constants `sincos` takes before model 3.
const SERIES: u32 = 29;
/// Subroutines of a shader. Each calls only those behind it.
const SUBROUTINES: usize = 3;
/// Sampler slots a shader declares.
const SLOTS: usize = 4;

/// The operands and the destination an opcode asks for.
// Copy: a tag, part of the table below.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    /// This many operands of any kind.
    Lanes(usize),
    /// Operands of one lane each.
    Scalars(usize),
    /// A vector and as many rows.
    Matrix(u32),
    Sum,
    Cross,
    Length,
    Angle,
    Sign,
}

/// Which profiles have an opcode.
// Copy: a tag, part of the table below.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Both,
    Vertex,
    Pixel,
}

/// The opcodes that compute.
const COMPUTING: [(u32, Form, Stage); 35] = [
    (MOV, Form::Lanes(1), Stage::Both),
    (ADD, Form::Lanes(2), Stage::Both),
    (SUB, Form::Lanes(2), Stage::Both),
    (MUL, Form::Lanes(2), Stage::Both),
    (MAD, Form::Lanes(3), Stage::Both),
    (LRP, Form::Lanes(3), Stage::Both),
    (MIN, Form::Lanes(2), Stage::Both),
    (MAX, Form::Lanes(2), Stage::Both),
    (FRC, Form::Lanes(1), Stage::Both),
    (FRC, Form::Lanes(1), Stage::Both),
    (ABS, Form::Lanes(1), Stage::Both),
    (DP3, Form::Lanes(2), Stage::Both),
    (DP4, Form::Lanes(2), Stage::Both),
    (SLT, Form::Lanes(2), Stage::Vertex),
    (SGE, Form::Lanes(2), Stage::Vertex),
    (LIT, Form::Lanes(1), Stage::Vertex),
    (DST, Form::Lanes(2), Stage::Vertex),
    (SGN, Form::Sign, Stage::Vertex),
    (EXPP, Form::Scalars(1), Stage::Vertex),
    (LOGP, Form::Scalars(1), Stage::Vertex),
    (CMP, Form::Lanes(3), Stage::Pixel),
    (DP2ADD, Form::Sum, Stage::Pixel),
    (RCP, Form::Scalars(1), Stage::Both),
    (RSQ, Form::Scalars(1), Stage::Both),
    (EXP, Form::Scalars(1), Stage::Both),
    (LOG, Form::Scalars(1), Stage::Both),
    (POW, Form::Scalars(2), Stage::Both),
    (M4X4, Form::Matrix(0b1111), Stage::Both),
    (M4X3, Form::Matrix(0b0111), Stage::Both),
    (M3X4, Form::Matrix(0b1111), Stage::Both),
    (M3X3, Form::Matrix(0b0111), Stage::Both),
    (M3X2, Form::Matrix(0b0011), Stage::Both),
    (CRS, Form::Cross, Stage::Both),
    (NRM, Form::Length, Stage::Both),
    (SINCOS, Form::Angle, Stage::Both),
];

/// Opcodes a vertex shader has only from model 2 on.
const LATER: [u32; 7] = [ABS, SGN, LRP, POW, CRS, NRM, SINCOS];

/// The swizzles every model has besides a replicated lane.
const PLAIN_SWIZZLES: [[u32; 4]; 4] = [[0, 1, 2, 3], [1, 2, 0, 3], [2, 0, 1, 3], [3, 2, 1, 0]];

impl Profile {
    pub const ALL: [Self; 10] = [
        Self::Vs1,
        Self::Ps11,
        Self::Ps12,
        Self::Ps13,
        Self::Ps14,
        Self::Vs2,
        Self::Vs3,
        Self::Ps2,
        Self::Ps2X,
        Self::Ps3,
    ];

    pub const fn is_vertex(self) -> bool {
        matches!(self, Self::Vs1 | Self::Vs2 | Self::Vs3)
    }

    const fn is_model_3(self) -> bool {
        matches!(self, Self::Vs3 | Self::Ps3)
    }

    /// Whether there are branches on constants, loops and subroutines.
    const fn has_flow(self) -> bool {
        matches!(self, Self::Vs2 | Self::Vs3 | Self::Ps2X | Self::Ps3)
    }

    /// The minor version of a pixel shader of model 1.
    const fn legacy(self) -> Option<u32> {
        match self {
            Self::Ps11 => Some(1),
            Self::Ps12 => Some(2),
            Self::Ps13 => Some(3),
            Self::Ps14 => Some(4),
            _ => None,
        }
    }

    /// Whether the profile has an opcode that computes.
    fn has(self, opcode: u32, stage: Stage) -> bool {
        let other = if self.is_vertex() {
            Stage::Pixel
        } else {
            Stage::Vertex
        };
        stage != other && !(self == Self::Vs1 && LATER.contains(&opcode))
    }

    /// Whether there is a predicate, and branches on numbers.
    const fn has_predicate(self) -> bool {
        matches!(self, Self::Vs3 | Self::Ps2X | Self::Ps3)
    }

    /// Every opcode the generator writes for the profile, without its control bits.
    pub fn opcodes(self) -> Vec<u32> {
        if let Some(minor) = self.legacy() {
            return legacy::opcodes(minor);
        }
        let computing = COMPUTING.into_iter();
        let computing = computing.filter(|&(opcode, _, stage)| self.has(opcode, stage));
        let mut all: Vec<_> = computing.map(|(opcode, ..)| opcode).collect();
        let mut add = |has: bool, opcodes: &[u32]| {
            if has {
                all.extend(opcodes);
            }
        };
        add(true, &[NOP]);
        add(self.is_vertex() && self != Self::Vs1, &[MOVA]);
        add(!self.is_vertex(), &[TEXLD, TEXKILL]);
        add(self.is_model_3(), &[TEXLDL]);
        add(!self.is_vertex() && self.has_flow(), &[TEXLDD, DSX, DSY]);
        add(
            self.has_flow(),
            &[IF, ELSE, ENDIF, REP, ENDREP, CALL, CALLNZ, LABEL, RET],
        );
        add(self.has_flow() && self != Self::Ps2X, &[LOOP, ENDLOOP]);
        add(self.has_predicate(), &[SETP, IFC, BREAK, BREAKC, BREAKP]);
        all
    }

    fn header(self) -> Program {
        if let Some(minor) = self.legacy() {
            return Program::pixel_1(minor);
        }
        match self {
            Self::Vs1 => Program::vertex(1),
            Self::Vs2 => Program::vertex(2),
            Self::Vs3 => Program::vertex(3),
            Self::Ps2 => Program::pixel(2),
            Self::Ps2X => Program::pixel_2_x(),
            _ => Program::pixel(3),
        }
    }
}

/// The constants and inputs an instruction reads, of which it may name only a few.
#[derive(Default)]
struct Ports {
    constants: Vec<u32>,
    inputs: Vec<u32>,
    /// Whether an operand is relative, which takes the port of the constants.
    relative: bool,
    /// Whether an operand is one of [`DERIVED`].
    derived: bool,
}

struct Writer<'a> {
    profile: Profile,
    random: &'a mut Random,
    program: Program,
    /// The loops around the statement, and whether the innermost has a counter.
    loops: usize,
    is_counted: bool,
    /// The blocks around the statement.
    depth: usize,
    /// Whether all pixels of a triangle run the statement.
    is_uniform: bool,
    /// The subroutines a call may name start here.
    callable: usize,
    /// Whether the shader may still end pixels.
    can_kill: bool,
}

impl Writer<'_> {
    fn one_in(&mut self, count: usize) -> bool {
        self.random.below(count) == 0
    }

    fn index(&mut self, end: usize) -> u32 {
        u32::try_from(self.random.below(end)).expect("a small number")
    }

    fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.random.below(choices.len())]
    }

    fn change(&mut self, change: impl FnOnce(Program) -> Program) {
        let program = std::mem::replace(&mut self.program, self.profile.header());
        self.program = change(program);
    }

    fn op(&mut self, opcode: u32, dst: Dst, sources: &[Src]) {
        self.change(|program| program.op(opcode, dst, sources));
    }

    fn bare(&mut self, opcode: u32, sources: &[Src]) {
        self.change(|program| program.bare(opcode, sources));
    }

    /// Add an instruction, sometimes under the predicate.
    fn maybe_predicated(&mut self, opcode: u32, dst: Dst, sources: &[Src]) {
        if self.profile.has_predicate() && self.one_in(5) {
            let predicate = self.predicate();
            self.change(|program| program.op_if(predicate, opcode, dst, sources));
        } else {
            self.op(opcode, dst, sources);
        }
    }

    /// The predicate as it is or replicated, maybe negated.
    fn predicate(&mut self) -> Src {
        let lane = self.index(8);
        let predicate = if lane < 4 { P0.lane(lane) } else { P0.read() };
        if self.one_in(3) {
            predicate.modifier(NOT)
        } else {
            predicate
        }
    }

    /// A register to read: a temporary, a constant or an input, maybe a relative one.
    fn register(&mut self, ports: &mut Ports) -> Src {
        // An index of an input or a constant within the loop or by address.
        let has_address = self.profile.is_vertex();
        match self.random.below(12) {
            0..5 => {
                let index = self.index(TEMPS);
                ports.derived |= DERIVED.contains(&index);
                r(index).read()
            }
            5..9 => {
                let most = if self.profile.is_vertex() || self.profile.is_model_3() {
                    1
                } else {
                    2
                };
                if ports.constants.len() == most || ports.relative {
                    if ports.constants.is_empty() {
                        return r(self.index(4)).read();
                    }
                    return c(self.pick(&ports.constants)).read();
                }
                let is_relative = has_address && ports.constants.is_empty() && self.one_in(3);
                if is_relative {
                    ports.relative = true;
                    let base = u32::try_from(RELATIVE + self.random.below(12)).expect("a constant");
                    return if self.profile == Profile::Vs1 {
                        c(base).relative_in_model_1()
                    } else if self.is_counted && self.one_in(2) {
                        c(base).relative(AL, 0)
                    } else {
                        let lane = self.index(4);
                        c(base).relative(a(0), lane)
                    };
                }
                let index = if self.one_in(8) {
                    SIGNED
                } else {
                    self.index(CONSTANTS)
                };
                ports.constants.push(index);
                c(index).read()
            }
            _ => {
                if self.is_counted
                    && self.profile.is_model_3()
                    && ports.inputs.is_empty()
                    && self.one_in(2)
                {
                    // The counter ends below the eight inputs.
                    ports.inputs.push(0);
                    return v(0).relative(AL, 0);
                }
                let index = ports.inputs.first().copied();
                let index = index.unwrap_or_else(|| self.index(self.inputs()));
                ports.inputs = vec![index];
                self.input(index).read()
            }
        }
    }

    /// The inputs a shader declares.
    const fn inputs(&self) -> usize {
        match self.profile {
            Profile::Ps2 | Profile::Ps2X => 6,
            _ => 8,
        }
    }

    const fn input(&self, index: u32) -> Reg {
        match self.profile {
            // Two colours and texture coordinates.
            Profile::Ps2 | Profile::Ps2X if index >= 2 => a(index - 2),
            _ => v(index),
        }
    }

    fn swizzle(&mut self) -> [u32; 4] {
        if self.profile == Profile::Ps2 || self.one_in(3) {
            return if self.one_in(2) {
                [self.index(4); 4]
            } else {
                self.pick(&PLAIN_SWIZZLES)
            };
        }
        [(); 4].map(|()| self.index(4))
    }

    /// A sign, and in model 3 an absolute value.
    fn modified(&mut self, source: Src) -> Src {
        const ABSOLUTE: u32 = 11;
        const NEGATED_ABSOLUTE: u32 = 12;
        match self.random.below(10) {
            0..3 => source.negated(),
            3 if self.profile.is_model_3() => source.modifier(ABSOLUTE),
            4 if self.profile.is_model_3() => source.modifier(NEGATED_ABSOLUTE),
            _ => source,
        }
    }

    fn vector(&mut self, ports: &mut Ports) -> Src {
        let swizzle = self.swizzle();
        let source = self.register(ports).swizzled(swizzle);
        self.modified(source)
    }

    fn scalar(&mut self, ports: &mut Ports) -> Src {
        let lane = self.index(4);
        let source = self.register(ports).swizzled([lane; 4]);
        self.modified(source)
    }

    /// A temporary to write, one of the derived ones if an operand is.
    fn target(&mut self, ports: &Ports) -> u32 {
        if ports.derived {
            self.pick(&DERIVED)
        } else {
            self.index(TEMPS)
        }
    }

    fn mask(&mut self) -> u32 {
        if self.one_in(2) {
            0b1111
        } else {
            1 + self.index(15)
        }
    }

    /// The destination of a computation, sometimes limited to zero to one.
    fn destination(&mut self, target: u32, mask: u32) -> Dst {
        let dst = r(target).write(mask);
        // Vertex shaders have the modifier from model 3 on.
        let has_limit = !matches!(self.profile, Profile::Vs1 | Profile::Vs2);
        let is_saturated = has_limit && self.one_in(6);
        let dst = if is_saturated { dst.saturate() } else { dst };
        // The hint asks for less, so a result of full precision is right.
        if !self.profile.is_vertex() && self.one_in(6) {
            dst.partial()
        } else {
            dst
        }
    }

    fn compute(&mut self) {
        let (opcode, form, stage) = self.pick(&COMPUTING);
        if !self.profile.has(opcode, stage) {
            return self.compute();
        }
        let mut ports = Ports::default();
        match form {
            Form::Lanes(count) => {
                let mut sources: Vec<_> = (0..count).map(|_| self.vector(&mut ports)).collect();
                // These pass infinity on or compare it, which D3D9 defines.
                let is_order = matches!(opcode, MIN | MAX | SLT | SGE | CMP);
                if is_order && ports.constants.is_empty() && !ports.relative && self.one_in(6) {
                    let lane = self.index(2);
                    sources[0] = c(INFINITE).lane(lane);
                }
                let target = self.target(&ports);
                let mask = if opcode == FRC && self.profile == Profile::Vs1 {
                    // vs_1_1 has the fraction of the first two lanes only.
                    self.pick(&[0b0010, 0b0011])
                } else {
                    self.mask()
                };
                let dst = if opcode == FRC {
                    r(target).write(mask)
                } else {
                    self.destination(target, mask)
                };
                self.maybe_predicated(opcode, dst, &sources);
            }
            Form::Scalars(count) => {
                let sources: Vec<_> = (0..count).map(|_| self.scalar(&mut ports)).collect();
                let target = self.target(&ports);
                // The destination of `pow` is none of its operands.
                let target = if opcode == POW {
                    Self::free(target, &sources)
                } else {
                    target
                };
                let mask = self.mask();
                let dst = self.destination(target, mask);
                self.maybe_predicated(opcode, dst, &sources);
            }
            Form::Matrix(mask) => {
                // The rows take the port of the constants.
                ports.relative = true;
                let vector = self.vector(&mut ports);
                let rows = c(self.index(CONSTANTS - 4)).read();
                let target = self.target(&ports);
                let target = Self::free(target, &[vector]);
                self.op(opcode, r(target).write(mask), &[vector, rows]);
            }
            Form::Sum => {
                let sources = [
                    self.vector(&mut ports),
                    self.vector(&mut ports),
                    self.scalar(&mut ports),
                ];
                let target = self.target(&ports);
                let mask = self.mask();
                let dst = self.destination(target, mask);
                self.maybe_predicated(opcode, dst, &sources);
            }
            Form::Cross => {
                let sources = [(); 2].map(|()| self.register(&mut ports));
                let sources = sources.map(|source| self.modified(source));
                let target = self.target(&ports);
                let target = Self::free(target, &sources);
                let mask = 1 + self.index(7);
                let dst = self.destination(target, mask);
                self.maybe_predicated(opcode, dst, &sources);
            }
            Form::Length => {
                let source = self.vector(&mut ports);
                let target = self.target(&ports);
                let target = Self::free(target, &[source]);
                let mask = self.pick(&[0b0111, 0b1111]);
                let dst = self.destination(target, mask);
                self.maybe_predicated(opcode, dst, &[source]);
            }
            Form::Angle => self.angle(),
            Form::Sign => {
                let source = self.vector(&mut ports);
                let mask = self.mask();
                let target = self.index(4);
                // The last two operands are scratch registers, undefined afterwards.
                let [x, y, _] = DERIVED.map(r);
                self.op(opcode, r(target).write(mask), &[source, x.read(), y.read()]);
                self.start_registers(&DERIVED[..2]);
            }
        }
    }

    /// `target`, or a neighbour of it that is no operand.
    fn free(target: u32, sources: &[Src]) -> u32 {
        let class = if DERIVED.contains(&target) {
            DERIVED.to_vec()
        } else {
            vec![0, 1, 2, 3]
        };
        let is_free = |index: &u32| !sources.iter().any(|source| source.reads(r(*index)));
        let mut choices = std::iter::once(target).chain(class).chain(DERIVED);
        choices
            .find(is_free)
            .expect("fewer operands than registers")
    }

    /// `sincos` of an angle within half a turn.
    fn angle(&mut self) {
        let lane = self.index(4);
        // The constants and `frc` are within the range.
        let source = if self.one_in(2) {
            c(self.index(CONSTANTS)).lane(lane)
        } else {
            let source = self.index(4);
            self.op(FRC, r(source).write(1 << lane), &[r(source).lane(lane)]);
            r(source).lane(lane)
        };
        let target = self.index(4);
        let target = Self::free(target, &[source]);
        let mask = self.pick(&[0b01, 0b10, 0b11]);
        let mut sources = vec![source];
        if !self.profile.is_model_3() {
            sources.extend([c(SERIES).read(), c(SERIES + 1).read()]);
        }
        self.op(SINCOS, r(target).write(mask), &sources);
        if !self.profile.is_model_3() {
            // Model 2 leaves the first three lanes undefined that it does not write.
            let input = self.index(self.inputs());
            let input = self.input(input).read();
            self.op(MOV, r(target).write(0b0111 & !mask), &[input]);
        }
    }

    /// A place to sample: an input, or a register no derivative reaches.
    fn coordinate(&mut self, needs_input: bool) -> Src {
        let register = if needs_input || self.one_in(2) {
            // The first two inputs of model 2 are colours.
            let first = if self.profile.is_model_3() { 0 } else { 2 };
            let index = first + self.random.below(self.inputs() - first);
            self.input(u32::try_from(index).expect("an input"))
        } else {
            r(self.index(4))
        };
        if self.profile.is_model_3() {
            let swizzle = self.swizzle();
            let source = register.swizzle(swizzle);
            return if self.one_in(4) {
                source.negated()
            } else {
                source
            };
        }
        register.read()
    }

    fn sample(&mut self) {
        let sampler = s(self.index(SLOTS));
        let is_model_3 = self.profile.is_model_3();
        let sampler = if is_model_3 && self.one_in(2) {
            sampler.swizzle(self.swizzle())
        } else {
            sampler.read()
        };
        // A register other pixels may not have needs a sample without derivatives.
        let needs_input = !self.is_uniform;
        let is_vertex = self.profile.is_vertex();
        let target = self.index(TEMPS);
        let mask = if is_model_3 { self.mask() } else { 0b1111 };
        let dst = r(target).write(mask);
        match self.random.below(6) {
            0..2 if is_model_3 => {
                let place = self.coordinate(false);
                self.maybe_predicated(TEXLDL, dst, &[place, sampler]);
            }
            _ if is_vertex => {
                let place = self.coordinate(false);
                self.op(TEXLDL, dst, &[place, sampler]);
            }
            2..4 if self.profile != Profile::Ps2 => {
                let place = self.coordinate(false);
                let gradients = [(); 2].map(|()| self.coordinate(false));
                self.op(TEXLDD, dst, &[place, sampler, gradients[0], gradients[1]]);
            }
            form => {
                let place = self.coordinate(needs_input);
                let control = [0, PROJECTED, BIASED][form % 3];
                self.op(TEXLD | control, dst, &[place, sampler]);
            }
        }
    }

    fn derive(&mut self) {
        let opcode = self.pick(&[DSX, DSY]);
        let source = if self.is_uniform && self.one_in(2) {
            let index = self.index(4);
            r(index).swizzle(self.swizzle())
        } else {
            let index = self.index(self.inputs());
            self.input(index).swizzle(self.swizzle())
        };
        let target = self.pick(&DERIVED);
        let mask = self.mask();
        self.op(opcode, r(target).write(mask), &[source]);
    }

    /// End some pixels by one lane that changes over the target.
    fn kill(&mut self) {
        self.can_kill = false;
        let lane = self.index(4);
        let index = self.index(self.inputs());
        let input = self.input(index).lane(lane);
        self.op(MOV, r(3).all(), &[c(POSITIVE).read()]);
        self.op(MOV, r(3).write(1 << lane), &[input]);
        self.op(TEXKILL, r(3).all(), &[]);
    }

    /// The two sides of a comparison, in every lane or in one.
    fn compared(&mut self, is_scalar: bool) -> [Src; 2] {
        let mut ports = Ports::default();
        if self.profile == Profile::Ps3 && is_scalar && self.one_in(6) {
            // Only its sign counts.
            return [VFACE.lane(0), c(SIGNED).lane(0)];
        }
        [(); 2].map(|()| {
            if is_scalar {
                self.scalar(&mut ports)
            } else {
                self.vector(&mut ports)
            }
        })
    }

    /// One of the six comparisons, as the bits of an instruction.
    fn comparison(&mut self) -> u32 {
        (1 + self.index(6)) << 16
    }

    fn set_predicate(&mut self) {
        let opcode = SETP | self.comparison();
        let sources = self.compared(false);
        let mask = self.mask();
        self.maybe_predicated(opcode, P0.write(mask), &sources);
    }

    /// Set lanes of the address to small numbers from an input or a constant.
    fn set_address(&mut self) {
        let is_first_model = self.profile == Profile::Vs1;
        let lane = if is_first_model {
            [self.index(4); 4]
        } else {
            self.swizzle()
        };
        let source = if self.one_in(2) {
            let index = 1 + self.index(7);
            v(index).swizzle(lane)
        } else {
            c(self.index(CONSTANTS)).swizzle(lane)
        };
        if is_first_model {
            return self.op(MOV, a(0).write(0b0001), &[source]);
        }
        let mask = self.mask();
        self.maybe_predicated(MOVA, a(0).write(mask), &[source]);
    }

    fn static_condition(&mut self) -> Src {
        let condition = boolean(self.index(6)).read();
        if self.one_in(3) {
            condition.modifier(NOT)
        } else {
            condition
        }
    }

    fn lane_of_predicate(&mut self) -> Src {
        let lane = self.index(4);
        let predicate = P0.lane(lane);
        if self.one_in(2) {
            predicate.modifier(NOT)
        } else {
            predicate
        }
    }

    /// Statements that only some pixels may run.
    fn block(&mut self, count: usize, is_uniform: bool) {
        let before = (self.is_uniform, self.depth);
        self.is_uniform &= is_uniform;
        self.depth += 1;
        for _ in 0..count {
            self.statement();
        }
        (self.is_uniform, self.depth) = before;
    }

    fn branch(&mut self) {
        let kind = if self.profile.has_predicate() {
            self.random.below(3)
        } else {
            0
        };
        match kind {
            0 => {
                let condition = self.static_condition();
                self.bare(IF, &[condition]);
            }
            1 => {
                let opcode = IFC | self.comparison();
                let sources = self.compared(true);
                self.bare(opcode, &sources);
            }
            _ => {
                let condition = self.lane_of_predicate();
                self.bare(IF, &[condition]);
            }
        }
        let count = 1 + self.random.below(3);
        self.block(count, kind == 0);
        if self.one_in(2) {
            self.bare(ELSE, &[]);
            let count = 1 + self.random.below(3);
            self.block(count, kind == 0);
        }
        self.bare(ENDIF, &[]);
    }

    /// A loop with a constant count, with or without a counter.
    fn repeat(&mut self) {
        // ps_2_x has no counter.
        let is_counted = self.profile != Profile::Ps2X && self.one_in(2);
        let index = self.index(6);
        let count = int(index).read();
        if is_counted {
            self.bare(LOOP, &[AL.read(), count]);
        } else {
            self.bare(REP, &[count]);
        }
        let before = (self.loops, self.is_counted);
        self.loops += 1;
        // The counter of an outer loop is hidden only by another counter.
        self.is_counted |= is_counted;
        let input = self.index(self.inputs());
        let input = self.input(input).read();
        let target = self.index(4);
        self.op(ADD, r(target).all(), &[r(target).read(), input]);
        let can_break = self.profile.has_predicate() && self.one_in(2);
        let count = 1 + self.random.below(3);
        self.block(count, !can_break);
        if can_break {
            self.leave();
            let count = self.random.below(2);
            self.block(count, false);
        }
        (self.loops, self.is_counted) = before;
        self.bare(if is_counted { ENDLOOP } else { ENDREP }, &[]);
    }

    /// Leave the innermost loop in one of the three ways.
    fn leave(&mut self) {
        match self.random.below(3) {
            0 => {
                let opcode = BREAKC | self.comparison();
                let sources = self.compared(true);
                self.bare(opcode, &sources);
            }
            1 => {
                let condition = self.lane_of_predicate();
                self.bare(BREAKP, &[condition]);
            }
            _ => {
                let opcode = IFC | self.comparison();
                let sources = self.compared(true);
                self.bare(opcode, &sources);
                self.compute();
                self.bare(BREAK, &[]);
                self.bare(ENDIF, &[]);
            }
        }
    }

    fn call(&mut self) {
        let index = self.callable + self.random.below(SUBROUTINES - self.callable);
        let target = label(u32::try_from(index).expect("a label")).read();
        match self.random.below(3) {
            0 => self.bare(CALL, &[target]),
            1 if self.profile.has_predicate() => {
                let condition = self.lane_of_predicate();
                self.bare(CALLNZ, &[target, condition]);
            }
            _ => {
                let condition = self.static_condition();
                self.bare(CALLNZ, &[target, condition]);
            }
        }
    }

    fn statement(&mut self) {
        let is_pixel = !self.profile.is_vertex();
        // Main code nests two loops and a subroutine one, three deep at most.
        let most_loops = if self.callable == 0 { 2 } else { 1 };
        match self.random.below(26) {
            0..2 if self.profile.has_flow() && self.depth < 3 => self.branch(),
            2..4 if self.profile.has_flow() && self.loops < most_loops => self.repeat(),
            4 if self.profile.has_flow() && self.callable < SUBROUTINES && self.depth < 3 => {
                self.call();
            }
            5..8 if is_pixel || self.profile == Profile::Vs3 => self.sample(),
            8..10 if self.profile.has_predicate() => self.set_predicate(),
            10..12 if !is_pixel => self.set_address(),
            10..12 if self.profile != Profile::Ps2 => self.derive(),
            12 => self.bare(NOP, &[]),
            13 if is_pixel && self.can_kill && (self.depth > 0 || !self.profile.has_flow()) => {
                self.kill();
            }
            _ => self.compute(),
        }
    }

    /// Give registers a first value.
    fn start_registers(&mut self, registers: &[u32]) {
        for &register in registers {
            let index = self.index(self.inputs());
            let input = self.input(index).swizzle(self.swizzle());
            self.op(MOV, r(register).all(), &[input]);
        }
    }

    /// The subroutines, each a label, some statements and a return.
    fn subroutines(&mut self) -> Program {
        let mut all = self.profile.header();
        for index in 0..SUBROUTINES {
            let main = std::mem::replace(&mut self.program, self.profile.header());
            self.callable = index + 1;
            self.bare(
                LABEL,
                &[label(u32::try_from(index).expect("a label")).read()],
            );
            let count = 1 + self.random.below(3);
            self.block(count, false);
            self.bare(RET, &[]);
            all = all.append(&std::mem::replace(&mut self.program, main));
        }
        self.callable = 0;
        all
    }
}

/// The definitions of a shader: the ones it needs and some of the constants.
fn definitions(mut program: Program, profile: Profile, random: &mut Random) -> Program {
    if !profile.is_model_3() {
        // The coefficients of the reference for `sincos`.
        program = program
            .define(
                SERIES,
                [
                    -1.550_099_2e-6,
                    -2.170_139e-5,
                    0.002_604_166_7,
                    0.000_260_416_68,
                ],
            )
            .define(SERIES + 1, [-0.020_833_334, -0.125, 1.0, 0.5]);
    }
    if random.below(2) == 0 {
        for index in 0..CONSTANTS {
            if random.below(5) == 0 {
                let row = [(); 4].map(|()| random.operand());
                program = program.define(u32::try_from(index).expect("a constant"), row);
            }
        }
    }
    if profile.has_flow() {
        let counts = counts(random);
        for index in 3..6 {
            program = program
                .define_int(index, counts[random.below(4)])
                .define_bool(index, random.below(2) == 0);
        }
    }
    program
}

/// Counts of loops; the counter stays at the numbers of the eight inputs.
fn counts(random: &mut Random) -> [[i32; 4]; 4] {
    let small = i32::from(random.next() % 3);
    [
        [1 + small, 1, 1, 0],
        [2, small, 3, 0],
        [3, 6, -2, 0],
        [0, 1, 1, 0],
    ]
}

/// The inputs of the scene with constants for the generated shaders.
fn inputs(set: u64, random: &mut Random) -> Inputs {
    let mut inputs = Inputs::new(set);
    let counts = counts(random);
    for (index, count) in inputs.ints.iter_mut().enumerate() {
        *count = counts[index % 4];
    }
    let row = |index: u32| usize::try_from(index).expect("a constant");
    inputs.set(row(POSITIVE), [1.0, 0.5, 2.0, 0.25]);
    inputs.set(row(SIGNED), [0.0, -0.0, 1.0, -1.0]);
    inputs.set(row(INFINITE), [f32::INFINITY, f32::NEG_INFINITY, 1.0, 0.0]);
    inputs
}

fn writer(profile: Profile, random: &mut Random) -> Writer<'_> {
    Writer {
        profile,
        random,
        program: profile.header(),
        loops: 0,
        is_counted: false,
        depth: 0,
        is_uniform: true,
        callable: 0,
        can_kill: true,
    }
}

/// The body of a shader around `finish`, which writes the outputs.
fn body(profile: Profile, random: &mut Random, finish: impl Fn(&mut Writer<'_>)) -> Program {
    let mut writer = writer(profile, random);
    let all: Vec<u32> = (0..).take(TEMPS).collect();
    writer.start_registers(&all);
    if profile.has_predicate() {
        let opcode = SETP | writer.comparison();
        let sources = writer.compared(false);
        writer.op(opcode, P0.all(), &sources);
    }
    if profile == Profile::Vs1 {
        writer.op(MOV, a(0).write(0b0001), &[v(1).lane(0)]);
    } else if profile.is_vertex() {
        writer.op(MOVA, a(0).all(), &[v(1).read()]);
    }
    let count = 8 + writer.random.below(12);
    for _ in 0..count {
        writer.statement();
    }
    finish(&mut writer);
    if !profile.has_flow() {
        return writer.program;
    }
    writer.bare(RET, &[]);
    let subroutines = writer.subroutines();
    writer.program.append(&subroutines)
}

/// A pixel shader and its draw.
pub struct PixelShader {
    pub program: Program,
    /// The set of attributes, the same for the same number.
    pub set: u64,
    pub variant: VariantKey,
    pub inputs: Inputs,
}

/// Sets of attributes of the generated pixel shaders, few enough to read back once.
const INPUT_SETS: u64 = 4;

pub fn pixel(profile: Profile, seed: u64) -> PixelShader {
    if let Some(minor) = profile.legacy() {
        return legacy::pixel(profile, minor, seed);
    }
    let mut random = Random::new(seed);
    let random = &mut random;
    let set = 1 + seed % INPUT_SETS;
    let inputs = inputs(set, random);
    let mut variant = VariantKey::default();
    let mut program = profile.header();
    let has_position = profile == Profile::Ps3 && random.below(2) == 0;
    if profile == Profile::Ps3 {
        // Two of the registers hold a semantic of their own each, one holds two.
        program = program
            .declare(DeclUsage::Texcoord, 0, v(0).all())
            .declare(DeclUsage::Texcoord, 1, v(1).all().centroid())
            .declare(DeclUsage::Color, 0, v(2).all())
            .declare(DeclUsage::Color, 1, v(3).all())
            .declare(DeclUsage::Texcoord, 3, v(4).write(0b0011))
            .declare(DeclUsage::Texcoord, 9, v(4).write(0b1100))
            .declare(DeclUsage::Normal, 0, v(5).all())
            .declare(DeclUsage::Tangent, 1, v(6).all())
            .declare(DeclUsage::Fog, 0, v(7).all())
            .declare_raster(VFACE);
        if has_position {
            program = program.declare_raster(VPOS);
        }
        variant.linked_input_mask = u8::try_from(random.below(4)).expect("two bits");
    } else {
        for index in 0..2 {
            program = program.declare(DeclUsage::Position, 0, v(index).all());
        }
        for index in 0..4 {
            let input = a(index).all();
            let input = if index == 1 { input.centroid() } else { input };
            program = program.declare(DeclUsage::Position, 0, input);
        }
    }
    program = pixel_samplers(program, &mut variant, random);
    program = definitions(program, profile, random);
    let targets = 1 + random.below(4);
    let writes_depth = random.below(4) == 0;
    let body = body(profile, random, |writer| {
        if has_position && writer.one_in(2) {
            let dst = r(1).all();
            writer.op(
                MAD,
                dst,
                &[VPOS.swizzle([0, 1, 0, 1]), c(POSITIVE).lane(1), r(1).read()],
            );
        }
        // The registers no target shows count through another one.
        writer.op(ADD, r(0).all(), &[r(0).read(), r(2).read()]);
        writer.op(ADD, r(1).all(), &[r(1).read(), r(3).read()]);
        let shown = [0, 1, 4, 5].map(r);
        for (index, shown) in (0..).zip(shown).take(targets) {
            if profile == Profile::Ps3 && writer.one_in(3) {
                writer.op(MOV, oc(index).write(0b0101), &[shown.read()]);
                writer.maybe_saturated_rest(oc(index).write(0b1010), shown);
            } else {
                writer.op(MOV, oc(index).all(), &[shown.read()]);
            }
        }
        if writes_depth {
            writer.op(MOV, r(3).all().saturate(), &[r(3).read()]);
            let lane = writer.index(4);
            writer.op(MOV, ODEPTH.write(1), &[r(3).lane(lane)]);
        }
    });
    choose_features(&mut variant, has_position, random);
    PixelShader {
        program: program.append(&body),
        set,
        variant,
        inputs,
    }
}

impl Writer<'_> {
    /// `mov` of a register into the rest of an output, sometimes with a limit.
    fn maybe_saturated_rest(&mut self, dst: Dst, source: Reg) {
        let dst = if self.one_in(2) { dst.saturate() } else { dst };
        self.op(MOV, dst, &[source.read()]);
    }
}

/// Declare the samplers and bind a kind of texture to each.
fn pixel_samplers(mut program: Program, variant: &mut VariantKey, random: &mut Random) -> Program {
    for slot in 0..SLOTS {
        let kind = bind_texture(slot, variant, random);
        program = program.sampler(u32::try_from(slot).expect("a slot"), kind);
    }
    program
}

/// Bind a kind of texture to a slot; returns the type a declaration names.
fn bind_texture(slot: usize, variant: &mut VariantKey, random: &mut Random) -> TextureType {
    let bit = 1 << slot;
    match random.below(10) {
        0..2 => {
            variant.cube_sampler_mask |= bit;
            return TextureType::TextureCube;
        }
        2..4 => {
            variant.volume_sampler_mask |= bit;
            return TextureType::Texture3D;
        }
        4 => variant.point_filter_mask |= bit,
        5 => variant.depth_sampler_mask |= bit,
        6 => {
            variant.depth_sampler_mask |= bit;
            variant.depth_fetch_mask |= bit;
            variant.raw_depth_red_mask |= bit * (random.next() % 2);
        }
        7 => {
            variant.fetch4_mask |= bit;
            variant.fetch4_alpha_mask |= bit * (random.next() % 2);
        }
        _ => {}
    }
    TextureType::Texture2D
}

/// The fixed work of the draw: tests, fog, targets and flags.
fn choose_features(variant: &mut VariantKey, has_position: bool, random: &mut Random) {
    let mut chance = |count: usize| random.below(count) == 0;
    for (flag, is_set) in [
        (VariantFlags::FLAT_SHADE, chance(5)),
        (VariantFlags::SRGB_WRITE, chance(5)),
        (VariantFlags::POINT_SPRITE, chance(8)),
        (VariantFlags::NO_DEPTH_ATTACHMENT, chance(5)),
        (VariantFlags::LOD_BIAS, chance(3)),
        (VariantFlags::SAMPLE_MASK, chance(8)),
        (VariantFlags::VPOS_SCALE, has_position && chance(3)),
        (VariantFlags::FOG_SOURCE_W, chance(2)),
    ] {
        variant.flags.set(flag, is_set);
    }
    let small = |random: &mut Random, end| u8::try_from(random.below(end)).expect("a small number");
    if random.below(3) == 0 {
        variant.alpha_func = 2 + small(random, 7);
    }
    match random.below(6) {
        0 => variant.fog_mode = 1,
        1 | 2 => variant.fog_table_mode = 1 + small(random, 3),
        _ => {}
    }
    variant.color_out_mask = if random.below(2) == 0 {
        0b1111
    } else {
        small(random, 256)
    };
    variant.sample_mask = 1 + 2 * small(random, 8);
}

/// A vertex shader and its draw.
pub struct VertexShader {
    pub program: Program,
    pub key: (u16, u8, VsSamplerKinds),
    pub inputs: Inputs,
}

pub fn vertex(profile: Profile, seed: u64) -> VertexShader {
    let mut random = Random::new(seed);
    let random = &mut random;
    let mut inputs = inputs(seed, random);
    place_vertices(&mut inputs, random);
    let mut program = profile.header().declare(DeclUsage::Position, 0, v(0).all());
    for index in 1..8 {
        program = program.declare(DeclUsage::Texcoord, index - 1, v(index).all());
    }
    let mut kinds = VsSamplerKinds {
        volume_mask: 0,
        cube_mask: 0,
        lod_table: random.below(2) == 0,
    };
    if profile == Profile::Vs3 {
        for slot in 0..SLOTS {
            let kind = match random.below(4) {
                0 => {
                    kinds.volume_mask |= 1 << slot;
                    TextureType::Texture3D
                }
                1 => {
                    kinds.cube_mask |= 1 << slot;
                    TextureType::TextureCube
                }
                _ => TextureType::Texture2D,
            };
            program = program.sampler(u32::try_from(slot).expect("a slot"), kind);
        }
        program = output_declarations(program);
    }
    program = definitions(program, profile, random);
    let position = if profile == Profile::Vs3 {
        o(0)
    } else {
        raster(0)
    };
    let body = body(profile, random, |writer| {
        writer.op(MOV, position.all(), &[v(0).read()]);
        if profile == Profile::Vs3 {
            writer.outputs_of_model_3();
        } else {
            writer.outputs_of_model_2();
        }
    });
    let planes = if random.below(3) == 0 {
        u8::try_from(random.below(3)).expect("two bits")
    } else {
        0
    };
    // Some draws provide no attribute for an input.
    let provided = if random.below(4) == 0 {
        0b0111_1011
    } else {
        u16::MAX
    };
    VertexShader {
        program: program.append(&body),
        key: (provided, planes, kinds),
        inputs,
    }
}

/// Give each vertex eight by eight pixels of its own, whatever size the shader names.
fn place_vertices(inputs: &mut Inputs, random: &mut Random) {
    let columns = POINTS.isqrt();
    let half =
        |cell: usize| (f32::from(u16::try_from(cell).expect("a small number")) + 0.5) / 8.0 - 1.0;
    inputs.point = [8.0, 8.0, 8.0, 0.0];
    // The fixup is one the draw makes, and the scale would enlarge the points.
    inputs.fixup[3] = 1.0;
    let [right, up, ..] = inputs.fixup;
    for vertex in 0..POINTS {
        let w = [1.0, 2.0, 0.5][random.below(3)];
        let place = [
            (half(vertex % columns) - right) * w,
            (-half(vertex / columns) - up) * w,
            random.between(0.05, 0.9) * w,
            w,
        ];
        let first = vertex * inputs.attributes.len() / POINTS;
        inputs.attributes[first..][..4].copy_from_slice(&place);
    }
}

/// Outputs of `vs_3_0`: some share a register, some are outside the fixed varyings.
fn output_declarations(program: Program) -> Program {
    program
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .declare(DeclUsage::Texcoord, 1, o(2).write(0b0011))
        .declare(DeclUsage::Texcoord, 12, o(2).write(0b1100))
        .declare(DeclUsage::Color, 0, o(3).all())
        .declare(DeclUsage::Color, 1, o(4).all())
        .declare(DeclUsage::Normal, 0, o(5).write(0b0111))
        .declare(DeclUsage::Fog, 0, o(5).write(0b1000))
        .declare(DeclUsage::Tangent, 11, o(6).all())
        .declare(DeclUsage::PSize, 0, o(7).write(0b0001))
        .declare(DeclUsage::Position, 1, o(8).all())
}

impl Writer<'_> {
    fn outputs_of_model_3(&mut self) {
        for (output, temp) in [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (8, 0)] {
            // An output the shader leaves out keeps its first value.
            if !self.one_in(6) {
                let mask = self.mask();
                let dst = o(output).write(mask);
                let dst = if self.one_in(4) { dst.saturate() } else { dst };
                self.maybe_predicated(MOV, dst, &[r(temp).read()]);
            }
        }
        if self.one_in(2) {
            self.op(MOV, o(7).write(0b0001), &[r(1).lane(2)]);
        }
    }

    fn outputs_of_model_2(&mut self) {
        let outputs = [ot(0), ot(3), ot(7), od(0), od(1), ot(1), ot(2)];
        for (index, output) in outputs.into_iter().enumerate() {
            if !self.one_in(6) {
                let mask = self.mask();
                let temp = u32::try_from(index % TEMPS).expect("a temporary");
                self.op(MOV, output.write(mask), &[r(temp).read()]);
            }
        }
        // The fog factor and the size of a point have one lane.
        for output in [1, 2] {
            if self.one_in(2) {
                let lane = self.index(4);
                self.op(MOV, raster(output).write(0b0001), &[r(output).lane(lane)]);
            }
        }
    }
}
