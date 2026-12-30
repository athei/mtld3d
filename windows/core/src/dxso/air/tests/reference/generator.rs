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
//! - A loop with a count from `defi` whose rounds are all the same, as its
//!   body depends on constants alone or gives its registers the same values
//!   each time. Metal's compiler evaluates it and returns a wrong result.
//!   Every loop here adds an input to [`ROUNDS`], which the first output shows.
//!   That includes the loops with a count from an integer constant: next to
//!   one Metal can get a comparison of a number with itself wrong.
//!   [`differences`] has a shader of either kind.
//! - A texture coordinate made from a derivative. The derivative of a
//!   constant is zero, but a sample there changes from run to run. The
//!   registers derivatives flow into ([`DERIVED`]) are never a coordinate.
//!
//! [`differences`]: super::differences

pub use pixel::{PixelShader, pixel};
pub use vertex::{VertexShader, vertex};

use super::super::{
    program::{
        ABS, ADD, BREAK, BREAKC, BREAKP, CALL, CALLNZ, CMP, CRS, DP2ADD, DP3, DP4, DST, DSX, DSY,
        Dst, ELSE, ENDIF, ENDLOOP, ENDREP, EXP, EXPP, FRC, IF, IFC, LABEL, LIT, LOG, LOGP, LOOP,
        LRP, M3X2, M3X3, M3X4, M4X3, M4X4, MAD, MAX, MIN, MOV, MOVA, MUL, NOP, NOT, NRM, P0, POW,
        Program, RCP, REP, RET, RSQ, SETP, SGE, SGN, SINCOS, SLT, SUB, Src, TEXKILL, TEXLD, TEXLDD,
        TEXLDL, a, r, v,
    },
    scene::{Inputs, Random},
};

mod computation;
mod flow;
mod legacy;
mod operands;
mod pixel;
mod sampling;
mod vertex;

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
/// The temporary every loop adds an input to, past the ones of the other instructions.
///
/// It is there because of a fault of Metal, not for D3D9: its compiler returns
/// a wrong result for a loop whose rounds are all the same. With the input no
/// two rounds are, whatever the rest of the body does.
pub const ROUNDS: u32 = 7;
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
const COMPUTING: [(u32, Form, Stage); 34] = [
    (MOV, Form::Lanes(1), Stage::Both),
    (ADD, Form::Lanes(2), Stage::Both),
    (SUB, Form::Lanes(2), Stage::Both),
    (MUL, Form::Lanes(2), Stage::Both),
    (MAD, Form::Lanes(3), Stage::Both),
    (LRP, Form::Lanes(3), Stage::Both),
    (MIN, Form::Lanes(2), Stage::Both),
    (MAX, Form::Lanes(2), Stage::Both),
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
            self.predicated(opcode, dst, sources);
        } else {
            self.op(opcode, dst, sources);
        }
    }

    /// Add an instruction under the predicate.
    fn predicated(&mut self, opcode: u32, dst: Dst, sources: &[Src]) {
        let predicate = self.predicate();
        self.change(|program| program.op_if(predicate, opcode, dst, sources));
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
            // Of two definitions of a constant the last one counts.
            for _ in 0..[0, 0, 0, 0, 0, 0, 0, 0, 1, 2][random.below(10)] {
                let row = [(); 4].map(|()| random.operand());
                program = program.define(u32::try_from(index).expect("a constant"), row);
            }
        }
    }
    if profile.has_flow() {
        let counts = counts(random);
        for index in 3..6 {
            for _ in 0..[1, 1, 1, 2][random.below(4)] {
                program = program
                    .define_int(index, counts[random.below(COUNTS)])
                    .define_bool(index, random.below(2) == 0);
            }
        }
    }
    program
}

/// The counts [`counts`] gives.
const COUNTS: usize = 6;

/// Counts of loops; the counter stays at the numbers of the eight inputs.
///
/// A loop with a count of zero or less has no round.
fn counts(random: &mut Random) -> [[i32; 4]; COUNTS] {
    let small = i32::from(random.next() % 3);
    [
        [1 + small, 1, 1, 0],
        [0, 1, 1, 0],
        [2, small, 3, 0],
        [12, 5, 0, 0],
        [3, 6, -2, 0],
        [-1 - small, 2, 1, 0],
    ]
}

/// The inputs of the scene with constants for the generated shaders.
fn inputs(set: u64, random: &mut Random) -> Inputs {
    let mut inputs = Inputs::new(set);
    let counts = counts(random);
    // The shaders define the constants behind the first three.
    let first = random.below(COUNTS);
    for (index, count) in inputs.ints.iter_mut().enumerate() {
        *count = counts[(first + index) % COUNTS];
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
    if profile.has_flow() {
        writer.start_registers(&[ROUNDS]);
    }
    if profile == Profile::Vs1 {
        writer.op(MOV, a(0).write(0b0001), &[v(1).lane(0)]);
    } else if profile.is_vertex() {
        writer.op(MOVA, a(0).all(), &[v(1).read()]);
    }
    if profile.has_predicate() {
        let opcode = SETP | writer.comparison();
        let sources = writer.compared(false);
        writer.op(opcode, P0.all(), &sources);
    }
    let count = 8 + writer.random.below(12);
    for _ in 0..count {
        writer.statement();
    }
    if profile.has_flow() {
        writer.op(ADD, r(0).all(), &[r(0).read(), r(ROUNDS).read()]);
    }
    finish(&mut writer);
    if !profile.has_flow() {
        return writer.program;
    }
    writer.bare(RET, &[]);
    let subroutines = writer.subroutines();
    writer.program.append(&subroutines)
}
