//! What only a pixel shader of model 1 has: texture registers, texture instructions and pairs.
//!
//! A texture register starts as the interpolated texture coordinate of its
//! number. A texture instruction works on that coordinate, whatever the
//! register holds by then, and samples the stage of its destination.

use super::{
    super::{
        super::{
            ir::{DstOperand, InstrFlags, Instruction, Register},
            opcode::Opcode,
        },
        AirError, FloatCompare, Intrinsic, Value,
    },
    FILE, Interface, Lanes, Lowering, MISSING_OPERAND, Source, TEMPS, XYZ, lanes, load_row, pixel,
};

/// Stages that have a bump environment.
const BUMP_STAGES: u16 = 8;

/// The state of a pixel shader of model 1.
pub struct ModelOne {
    /// Whether the shader is `ps_1_4`, which names its coordinates.
    names_coordinates: bool,
    /// Stages whose coordinate a sample divides by its last lane, one bit each.
    projected: u16,
    /// The bump environment, two rows per stage: the matrix, then scale and offset.
    bump: Option<Value>,
    /// Texture registers an instruction wrote, one bit each.
    written: u16,
    /// The register the last instruction wrote and what it held before.
    last_write: Option<(usize, Lanes)>,
}

/// Whether a texture instruction samples the stage of its destination.
pub const fn samples(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::TexLd
            | Opcode::TexBem
            | Opcode::TexBemL
            | Opcode::TexReg2Ar
            | Opcode::TexReg2Gb
            | Opcode::TexReg2Rgb
            | Opcode::TexM3x2Tex
            | Opcode::TexM3x3Tex
            | Opcode::TexM3x3Spec
            | Opcode::TexM3x3VSpec
            | Opcode::TexDp3Tex
    )
}

impl ModelOne {
    pub const fn new(minor: u8, projected: u16, bump: Option<Value>) -> Self {
        Self {
            names_coordinates: minor >= 4,
            projected,
            bump,
            written: 0,
            last_write: None,
        }
    }

    /// Whether texture register `index` holds something else than its coordinate.
    const fn is_written(&self, index: usize) -> bool {
        index < FILE && self.written & (1 << index) != 0
    }
}

impl Lowering<'_> {
    /// Translate an instruction of a pixel shader of model 1.
    ///
    /// The second instruction of a pair runs together with the first, so it
    /// reads what the registers held before both.
    pub fn instruction_of_model_1(&mut self, inst: &Instruction) -> Result<(), AirError> {
        let model = self.model_one.as_mut();
        let mut pair = model
            .and_then(|model| model.last_write.take())
            .filter(|_| inst.flags.contains(InstrFlags::COISSUE));
        if inst.opcode == Opcode::Nop {
            return Ok(());
        }
        let dst = inst.dst.ok_or(MISSING_OPERAND)?;
        match inst.opcode {
            Opcode::TexKill => return self.kill(inst),
            Opcode::TexDepth => return self.divide_for_depth(dst),
            Opcode::TexM3x2Depth => return self.transform_for_depth(inst, dst),
            _ => {}
        }
        if let Some((register, before)) = &mut pair {
            std::mem::swap(&mut self.registers[*register], before);
        }
        let value = self.texture_instruction(inst, dst)?;
        if let Some((register, after)) = pair {
            self.registers[register] = after;
        }
        self.store(dst, value, inst.predicate.as_ref())
    }

    /// Prepare the texture register at `place` for a write and remember what the write replaces.
    pub fn start_write(&mut self, place: usize, mask: u8) {
        let Some(model) = &mut self.model_one else {
            return;
        };
        let first = TEMPS + pixel::TEXTURES;
        let index = place.wrapping_sub(first);
        let is_first_write = index < FILE && !model.is_written(index);
        if is_first_write {
            model.written |= 1 << index;
        }
        if is_first_write
            && mask != 0b1111
            && let Interface::Pixel(inputs) = &self.interface
        {
            let coordinate = inputs.coordinates[index];
            self.registers[place] = [0, 1, 2, 3].map(|lane| self.builder.extract(coordinate, lane));
        }
        if let Some(model) = &mut self.model_one {
            model.last_write = Some((place, self.registers[place]));
        }
    }

    /// The value of a texture register: its coordinate, or what an instruction wrote.
    pub fn texture_register(&self, index: usize) -> Result<Source, AirError> {
        let model = self.model_one.as_ref();
        if model.is_some_and(|model| model.is_written(index)) {
            let place = TEMPS + pixel::TEXTURES + index;
            return Ok(Source::Floats(self.registers[place]));
        }
        self.coordinate(index).map(Source::Vector)
    }

    /// The register `texkill` tests: up to `ps_1_3` the coordinate of its number.
    pub fn killing_register(&mut self, reg: Register) -> Result<Source, AirError> {
        let model = self.model_one.as_ref();
        if model.is_some_and(|model| !model.names_coordinates) {
            return self.coordinate(reg.index.into()).map(Source::Vector);
        }
        self.source(reg, None)
    }

    /// Interpolated texture coordinate `index`.
    fn coordinate(&self, index: usize) -> Result<Value, AirError> {
        let coordinate = match &self.interface {
            Interface::Pixel(inputs) => inputs.coordinates.get(index).copied(),
            Interface::Vertex(_) => None,
        };
        coordinate.ok_or(AirError::Unsupported("a texture register past t15"))
    }

    /// The lanes `mask` names of texture coordinate `index`.
    fn coordinate_lanes(&mut self, index: u16, mask: u8) -> Result<Lanes, AirError> {
        let coordinate = self.coordinate(index.into())?;
        let mut result = [self.zero; 4];
        for lane in lanes(mask) {
            result[usize::from(lane)] = self.builder.extract(coordinate, lane);
        }
        Ok(result)
    }

    /// The result of an instruction in the lanes `dst` names.
    fn texture_instruction(
        &mut self,
        inst: &Instruction,
        dst: DstOperand,
    ) -> Result<Lanes, AirError> {
        let mask = dst.write_mask.0;
        let stage = dst.reg.index;
        let model = self.model_one.as_ref();
        let names_coordinates = model.is_some_and(|model| model.names_coordinates);
        let zero = self.zero;
        let coordinate = match inst.opcode {
            Opcode::TexCoord if names_coordinates => return self.read(inst, 0, mask),
            Opcode::TexCoord => {
                let mut value = self.coordinate_lanes(stage, mask & XYZ)?;
                for lane in lanes(mask & XYZ) {
                    let lane = &mut value[usize::from(lane)];
                    *lane = self.builder.call(Intrinsic::Saturate, &[*lane]);
                }
                value[3] = self.builder.f32(1.0);
                return Ok(value);
            }
            Opcode::TexLd if names_coordinates => self.read(inst, 0, 0b1111)?,
            Opcode::TexLd => self.stage_coordinate(stage)?,
            Opcode::TexBem => self.bumped_coordinate(inst, stage)?,
            Opcode::TexBemL => {
                let coordinate = self.bumped_coordinate(inst, stage)?;
                let color = self.look_up(stage, &coordinate, mask)?;
                return self.apply_luminance(inst, stage, color);
            }
            Opcode::Bem => {
                let [x, y, ..] = self.read(inst, 0, 0b0011)?;
                let offset = self.read(inst, 1, 0b0011)?;
                let [x, y] = self.bump(stage, [x, y], offset)?;
                return Ok([x, y, zero, zero]);
            }
            Opcode::TexReg2Ar => {
                let [x, _, _, w] = self.read(inst, 0, 0b1001)?;
                [w, x, zero, zero]
            }
            Opcode::TexReg2Gb => {
                let [_, y, z, _] = self.read(inst, 0, 0b0110)?;
                [y, z, zero, zero]
            }
            Opcode::TexReg2Rgb => self.read(inst, 0, XYZ)?,
            Opcode::TexDp3 => return Ok([self.matrix_row(inst, stage)?; 4]),
            Opcode::TexM3x2Pad | Opcode::TexM3x3Pad => {
                return Ok([self.matrix_row(inst, stage)?, zero, zero, zero]);
            }
            Opcode::TexDp3Tex => [self.matrix_row(inst, stage)?, zero, zero, zero],
            Opcode::TexM3x2Tex => {
                let first = self.earlier_row(stage, 1)?;
                [first, self.matrix_row(inst, stage)?, zero, zero]
            }
            Opcode::TexM3x3Tex => self.transformed(inst, stage)?,
            Opcode::TexM3x3 => {
                let [x, y, z, _] = self.transformed(inst, stage)?;
                return Ok([x, y, z, self.builder.f32(1.0)]);
            }
            Opcode::TexM3x3Spec => {
                let normal = self.transformed(inst, stage)?;
                let eye = self.read(inst, 1, XYZ)?;
                self.reflect(normal, eye)
            }
            Opcode::TexM3x3VSpec => {
                let normal = self.transformed(inst, stage)?;
                let mut eye = [zero; 4];
                for (lane, stage) in eye.iter_mut().zip(stage - 2..=stage) {
                    [.., *lane] = self.coordinate_lanes(stage, 0b1000)?;
                }
                self.reflect(normal, eye)
            }
            _ => return self.arithmetic(inst, mask),
        };
        self.look_up(stage, &coordinate, mask)
    }

    /// The coordinate of a stage as a sample takes it.
    ///
    /// A projected one is divided by its last lane, and is zero where that is zero.
    fn stage_coordinate(&mut self, stage: u16) -> Result<Lanes, AirError> {
        let model = self.model_one.as_ref();
        let projected = model.map_or(0, |model| model.projected);
        let mut coordinate = self.coordinate_lanes(stage, 0b1111)?;
        if usize::from(stage) < FILE && projected & (1 << stage) != 0 {
            let [.., divisor] = coordinate;
            let is_zero = self.builder.fcmp(FloatCompare::Equal, divisor, self.zero);
            for lane in &mut coordinate[..3] {
                let quotient = self.builder.fdiv(*lane, divisor);
                *lane = self.builder.select(is_zero, self.zero, quotient);
            }
        }
        Ok(coordinate)
    }

    /// The coordinate of a stage moved by the first two lanes of the operand.
    fn bumped_coordinate(&mut self, inst: &Instruction, stage: u16) -> Result<Lanes, AirError> {
        let [x, y, z, w] = self.stage_coordinate(stage)?;
        let offset = self.read(inst, 0, 0b0011)?;
        let [x, y] = self.bump(stage, [x, y], offset)?;
        Ok([x, y, z, w])
    }

    /// `base` plus `offset` times the bump matrix of a stage.
    fn bump(
        &mut self,
        stage: u16,
        base: [Value; 2],
        [x, y, ..]: Lanes,
    ) -> Result<[Value; 2], AirError> {
        let matrix = self.bump_row(stage, 0)?;
        let mut result = base;
        for (at, value) in (0_u8..).zip(&mut result) {
            for (factor, lane) in [(x, at), (y, at + 2)] {
                let weight = self.builder.extract(matrix, lane);
                *value = self
                    .builder
                    .call(Intrinsic::MulAdd, &[weight, factor, *value]);
            }
        }
        Ok(result)
    }

    /// Row `row` of the bump environment of a stage.
    fn bump_row(&mut self, stage: u16, row: u16) -> Result<Value, AirError> {
        let model = self.model_one.as_ref();
        let bump = model
            .and_then(|model| model.bump)
            .filter(|_| stage < BUMP_STAGES)
            .ok_or(AirError::Unsupported("a bump environment past stage 7"))?;
        Ok(load_row(self.builder, bump, stage * 2 + row))
    }

    /// Multiply a colour by the luminance in the third lane of the operand.
    fn apply_luminance(
        &mut self,
        inst: &Instruction,
        stage: u16,
        color: Lanes,
    ) -> Result<Lanes, AirError> {
        let [_, _, luminance, _] = self.read(inst, 0, 0b0100)?;
        let row = self.bump_row(stage, 1)?;
        let [scale, offset] = [0, 1].map(|lane| self.builder.extract(row, lane));
        let factor = self
            .builder
            .call(Intrinsic::MulAdd, &[luminance, scale, offset]);
        Ok(color.map(|lane| self.builder.fmul(lane, factor)))
    }

    /// The row a matrix instruction computes: the coordinate of its stage times the operand.
    fn matrix_row(&mut self, inst: &Instruction, stage: u16) -> Result<Value, AirError> {
        let coordinate = self.coordinate_lanes(stage, XYZ)?;
        let vector = self.read(inst, 0, XYZ)?;
        Ok(self.dot(coordinate, vector, XYZ))
    }

    /// The row the instruction `distance` stages before computed.
    fn earlier_row(&self, stage: u16, distance: u16) -> Result<Value, AirError> {
        let index = stage.checked_sub(distance).map(usize::from);
        let model = self.model_one.as_ref();
        index
            .filter(|&index| model.is_some_and(|model| model.is_written(index)))
            .map(|index| self.registers[TEMPS + pixel::TEXTURES + index][0])
            .ok_or(AirError::Unsupported("a matrix without its first rows"))
    }

    /// The operand times a matrix of three rows.
    fn transformed(&mut self, inst: &Instruction, stage: u16) -> Result<Lanes, AirError> {
        let [x, y] = [self.earlier_row(stage, 2)?, self.earlier_row(stage, 1)?];
        Ok([x, y, self.matrix_row(inst, stage)?, self.zero])
    }

    /// The direction to the eye mirrored at a normal of any length.
    fn reflect(&mut self, normal: Lanes, eye: Lanes) -> Lanes {
        let along = self.dot(normal, eye, XYZ);
        let square = self.dot(normal, normal, XYZ);
        let twice = self.builder.fadd(along, along);
        let scale = self.builder.fdiv(twice, square);
        let mut result = [self.zero; 4];
        for lane in 0..3 {
            let back = self.builder.fneg(eye[lane]);
            result[lane] = self
                .builder
                .call(Intrinsic::MulAdd, &[scale, normal[lane], back]);
        }
        result
    }

    /// `texdepth`: the first lane by the second, which counts as one at most.
    fn divide_for_depth(&mut self, dst: DstOperand) -> Result<(), AirError> {
        let source = self.source(dst.reg, None)?;
        let [depth, divisor] = [0, 1].map(|lane| self.lane(&source, lane));
        let one = self.builder.f32(1.0);
        let divisor = self.builder.call(Intrinsic::Min, &[divisor, one]);
        self.store_depth(depth, divisor);
        Ok(())
    }

    /// `texm3x2depth`: the first row of the matrix by the second.
    fn transform_for_depth(&mut self, inst: &Instruction, dst: DstOperand) -> Result<(), AirError> {
        let depth = self.earlier_row(dst.reg.index, 1)?;
        let divisor = self.matrix_row(inst, dst.reg.index)?;
        self.store_depth(depth, divisor);
        Ok(())
    }

    /// Replace the depth by a quotient within its range, one for the divisor zero.
    fn store_depth(&mut self, depth: Value, divisor: Value) {
        let one = self.builder.f32(1.0);
        let is_zero = self.builder.fcmp(FloatCompare::Equal, divisor, self.zero);
        let quotient = self.builder.fdiv(depth, divisor);
        let quotient = self.builder.call(Intrinsic::Saturate, &[quotient]);
        let depth = self.builder.select(is_zero, one, quotient);
        self.registers[TEMPS + pixel::DEPTH][0] = depth;
    }
}
