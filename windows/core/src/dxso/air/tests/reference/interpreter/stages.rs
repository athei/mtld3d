//! What only a pixel shader of model 1 has: texture stages and pairs.
//!
//! Up to `ps_1_3` a texture instruction works on the coordinate of its
//! destination's number, and the destination is a texture register, which
//! starts as that coordinate. `ps_1_4` names the coordinate instead.

use super::{
    super::{
        arithmetic::Options,
        number::{Number, Row, Truth, ZERO_ROW, dot_by, xyz},
        textures::Level,
    },
    Fate, Machine, Mask, Registers, has,
};
use crate::dxso::{RegKind, ir::Instruction, opcode::Opcode};

/// Texture coordinates of a pixel.
const COORDINATES: u16 = 8;
/// The coordinate of a projected stage whose divisor is zero.
///
/// D3D9 does not define that quotient; the project samples the origin.
const ORIGIN: Row = [Number::ZERO, Number::ZERO, Number::ZERO, Number::ONE];

/// What a pixel has besides its registers.
pub struct Stages {
    /// The interpolated coordinates, whatever the texture registers hold.
    coordinates: Vec<Row>,
    /// The products of the matrix rows before the last one.
    products: [Number; COORDINATES as usize],
}

impl Stages {
    /// The stages of a pixel whose registers are the inputs.
    pub fn new(registers: &Registers) -> Self {
        let coordinate = |index| registers.get(&(RegKind::Addr, index)).copied();
        Self {
            coordinates: (0..COORDINATES)
                .map(|index| coordinate(index).unwrap_or(ZERO_ROW))
                .collect(),
            products: [Number::ZERO; COORDINATES as usize],
        }
    }

    pub fn coordinate(&self, index: u16) -> Row {
        self.coordinates[usize::from(index)]
    }
}

/// Whether an instruction leaves something else than a register behind.
pub const fn is_partial(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::TexM3x2Pad | Opcode::TexM3x3Pad | Opcode::TexM3x2Depth | Opcode::TexDepth
    )
}

/// Whether an instruction works on a stage and writes a register.
pub const fn is_addressing(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::TexCoord
            | Opcode::TexLd
            | Opcode::TexBem
            | Opcode::TexBemL
            | Opcode::Bem
            | Opcode::TexReg2Ar
            | Opcode::TexReg2Gb
            | Opcode::TexReg2Rgb
            | Opcode::TexDp3
            | Opcode::TexDp3Tex
            | Opcode::TexM3x2Tex
            | Opcode::TexM3x3
            | Opcode::TexM3x3Tex
            | Opcode::TexM3x3Spec
            | Opcode::TexM3x3VSpec
    )
}

/// The number of the stage: the one of the destination.
fn stage_of(instruction: &Instruction) -> u16 {
    instruction.dst.expect("a destination").reg.index
}

/// The depth of `texm3x2depth` and `texdepth`: one for the divisor zero.
///
/// D3D9 leaves a quotient outside zero to one open; the depth buffer limits it.
fn quotient(z: Number, w: Number) -> Number {
    w.is_zero().choose(Number::ONE, z / w)
}

/// The eye mirrored at a normal of any length.
fn reflected(normal: [Number; 3], eye: [Number; 3], keeps_zero: bool) -> Row {
    let twice = Number::exact(2.0) * dot_by(normal, eye, keeps_zero);
    let factor = twice / dot_by(normal, normal, keeps_zero);
    let [x, y, z] = [0, 1, 2].map(|lane| factor * normal[lane] - eye[lane]);
    [x, y, z, Number::ZERO]
}

impl Machine<'_> {
    const fn keeps_zero(&self) -> bool {
        self.rules.options.contains(Options::KEEPS_ZERO)
    }

    /// Whether the shader is `ps_1_4`.
    const fn names_coordinates(&self) -> bool {
        self.rules.minor >= 4
    }

    fn stages(&self, index: usize) -> &Stages {
        let stages = self.threads[index].stages.as_ref();
        stages.expect("a pixel of model 1")
    }

    /// The coordinate of the stage times the first operand, one row of a matrix.
    fn product(&self, index: usize, instruction: &Instruction) -> Number {
        let coordinate = self.stages(index).coordinate(stage_of(instruction));
        let operand = self.read(index, &instruction.srcs[0]);
        dot_by(xyz(coordinate), xyz(operand), self.keeps_zero())
    }

    /// The product of the row `before` this one.
    fn earlier(&self, index: usize, instruction: &Instruction, before: u16) -> Number {
        let stage = stage_of(instruction) - before;
        self.stages(index).products[usize::from(stage)]
    }

    /// Run an instruction that prepares a later one or replaces the depth.
    pub fn prepare(&mut self, instruction: &Instruction, live: Mask) {
        let stage = stage_of(instruction);
        for index in (0..self.threads.len()).filter(|&index| has(live, index)) {
            let depth = match instruction.opcode {
                Opcode::TexDepth => {
                    let row = self.threads[index].registers.get(&(RegKind::Temp, stage));
                    let [z, w, ..] = row.copied().unwrap_or(ZERO_ROW);
                    // The reference divides by the register, whose range it
                    // leaves to the hardware. Hardware limits it to one here.
                    quotient(z, w.min(Number::ONE))
                }
                Opcode::TexM3x2Depth => {
                    let w = self.product(index, instruction);
                    quotient(self.earlier(index, instruction, 1), w)
                }
                _ => {
                    let product = self.product(index, instruction);
                    let stages = self.threads[index].stages.as_mut();
                    let products = &mut stages.expect("a pixel of model 1").products;
                    products[usize::from(stage)] = product;
                    continue;
                }
            };
            let registers = &mut self.threads[index].registers;
            registers.insert((RegKind::DepthOut, 0), [depth; 4]);
        }
    }

    /// The result of an instruction that works on a stage.
    pub fn address(&self, index: usize, instruction: &Instruction, live: Mask) -> Row {
        let read = |at: usize| self.read(index, &instruction.srcs[at]);
        let stage = stage_of(instruction);
        match instruction.opcode {
            Opcode::TexCoord if self.names_coordinates() => read(0),
            Opcode::TexCoord => {
                let coordinate = self.stages(index).coordinate(stage);
                let [x, y, z] = xyz(coordinate).map(Number::saturate);
                [x, y, z, Number::ONE]
            }
            Opcode::TexDp3 => [self.product(index, instruction); 4],
            Opcode::Bem => self.moved(stage, read(0), read(1)),
            Opcode::TexM3x3 => self.place(index, instruction, true),
            _ => {
                let slot = (self.constants.slots)(stage);
                let sample = |is_divided| {
                    let place = |index| self.place(index, instruction, is_divided);
                    let quad = self.across(index, live == self.all(), place);
                    slot.sample(place(index), &Level::Implicit(quad, Number::ZERO))
                };
                let mut texel = sample(true);
                // See `reflection-without-length`.
                let is_reflection = matches!(
                    instruction.opcode,
                    Opcode::TexM3x3Spec | Opcode::TexM3x3VSpec
                );
                if is_reflection && self.rules.options.contains(Options::EXCEPTIONS) {
                    let mut others = sample(false).into_iter();
                    texel = texel.map(|lane| {
                        let other = others.next().expect("four lanes");
                        Truth::Open.choose(lane, other)
                    });
                }
                if instruction.opcode != Opcode::TexBemL {
                    return texel;
                }
                let [scale, offset, ..] = self.bump(stage, 1);
                let [_, _, luminance, _] = read(0);
                let factor = luminance.times(scale, self.keeps_zero()) + offset;
                texel.map(|lane| lane * factor)
            }
        }
    }

    /// A row of the bump environment of a stage: the matrix, then scale and offset.
    fn bump(&self, stage: u16, row: usize) -> Row {
        self.constants.bump[usize::from(stage) * 2 + row].map(Number::from)
    }

    /// A coordinate plus the first two lanes of `offset` times the matrix of the stage.
    fn moved(&self, stage: u16, mut coordinate: Row, offset: Row) -> Row {
        let matrix = self.bump(stage, 0);
        let times = |a: Number, b: Number| a.times(b, self.keeps_zero());
        // The matrix comes as 00, 01, 10 and 11; its first number names the
        // lane of the offset.
        for (lane, value) in coordinate.iter_mut().enumerate().take(2) {
            *value = *value + times(matrix[lane], offset[0]) + times(matrix[2 + lane], offset[1]);
        }
        coordinate
    }

    /// Where an instruction samples, or the vector `texm3x3` returns.
    ///
    /// A reflection comes as the text has it if it `is_divided`, or as long as
    /// the devices leave it.
    fn place(&self, index: usize, instruction: &Instruction, is_divided: bool) -> Row {
        let zero = Number::ZERO;
        let operand = |at: usize| {
            let operand = instruction.srcs.get(at);
            operand.map_or(ZERO_ROW, |operand| self.read(index, operand))
        };
        let [red, green, blue, alpha] = operand(0);
        match instruction.opcode {
            Opcode::TexLd if self.names_coordinates() => operand(0),
            Opcode::TexLd => self.projected(index, stage_of(instruction)),
            Opcode::TexBem | Opcode::TexBemL => {
                let stage = stage_of(instruction);
                self.moved(stage, self.projected(index, stage), operand(0))
            }
            Opcode::TexReg2Ar => [alpha, red, zero, zero],
            Opcode::TexReg2Gb => [green, blue, zero, zero],
            Opcode::TexReg2Rgb => [red, green, blue, zero],
            Opcode::TexDp3Tex => [self.product(index, instruction), zero, zero, zero],
            Opcode::TexM3x2Tex => {
                let first = self.earlier(index, instruction, 1);
                [first, self.product(index, instruction), zero, zero]
            }
            opcode => {
                let normal = [
                    self.earlier(index, instruction, 2),
                    self.earlier(index, instruction, 1),
                    self.product(index, instruction),
                ];
                let eye = match opcode {
                    Opcode::TexM3x3Spec => xyz(operand(1)),
                    Opcode::TexM3x3VSpec => [2, 1, 0].map(|before| {
                        let stage = stage_of(instruction) - before;
                        self.stages(index).coordinate(stage)[3]
                    }),
                    _ => {
                        let [x, y, z] = normal;
                        return [x, y, z, Number::ONE];
                    }
                };
                let [x, y, z, w] = reflected(normal, eye, self.keeps_zero());
                if is_divided {
                    return [x, y, z, w];
                }
                let square = dot_by(normal, normal, self.keeps_zero());
                [x * square, y * square, z * square, w]
            }
        }
    }

    /// The coordinate of a stage, divided by its last lane where the state asks for it.
    ///
    /// A direction into a cube has no use for the division.
    fn projected(&self, index: usize, stage: u16) -> Row {
        let coordinate = self.stages(index).coordinate(stage);
        if !(self.constants.slots)(stage).is_projected {
            return coordinate;
        }
        let divisor = coordinate[3];
        let mut lane = 0;
        coordinate.map(|value| {
            lane += 1;
            divisor.is_zero().choose(ORIGIN[lane - 1], value / divisor)
        })
    }

    /// Whether the neighbours of a pixel tell how its numbers change.
    pub fn has_neighbours(&self) -> bool {
        // After its end a pixel gives its neighbours nothing to rely on.
        self.threads.len() == 4
            && self
                .threads
                .iter()
                .all(|thread| thread.fate == Fate::empty())
    }
}
