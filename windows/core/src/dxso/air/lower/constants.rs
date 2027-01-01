//! The constant files: rows of buffers, with the rows the shader defines on top.

use mtld3d_types::MAX_PIXEL_SHADER_CONST;

use super::{
    super::{
        super::ir::{DefConstant, DxsoProgram, ShaderType},
        AirError, FunctionBuilder, IntCompare, Intrinsic, Value,
        parts::load_row,
    },
    FILE, Source,
};

/// Registers whose definition a table finds; a search finds the others.
const INDEXED: usize = 256;

/// The buffers of a stage's constants.
pub struct Buffers {
    pub float: Value,
    pub int: Option<Value>,
    pub bool: Option<Value>,
    /// How many rows of the float buffer of a vertex shader are bound.
    pub rows: Option<Value>,
}

/// The constant files of one shader.
pub struct Constants<'a> {
    program: &'a DxsoProgram,
    buffers: Buffers,
    /// Per register, the position of its last definition, counted from one.
    definitions: [u32; INDEXED],
    /// How many rows of the float buffer are bound, an `i32`; the rows past them are zero.
    ///
    /// `None` in a vertex shader without a relative read.
    rows: Option<Value>,
    /// Whether every constant counts as -1 to 1, as in a pixel shader of model 1.
    is_clamped: bool,
}

/// A row of the float file at an index only the GPU knows.
pub struct Overlay {
    /// The register number, an `i32`.
    index: Value,
    /// Whether the register is one of the rows bound.
    is_bound: Value,
    /// The row of the buffer, or its first one.
    row: Value,
}

impl<'a> Constants<'a> {
    pub fn new(builder: &mut FunctionBuilder, program: &'a DxsoProgram, buffers: Buffers) -> Self {
        let mut definitions = [0; INDEXED];
        for (position, def) in (1..).zip(&program.def_constants) {
            if let Some(entry) = definitions.get_mut(usize::from(def.reg.index)) {
                *entry = position;
            }
        }
        let rows = match program.shader_type {
            ShaderType::Vertex => buffers.rows.map(|rows| builder.load(rows)),
            // A draw binds the whole file for a pixel shader with such a read.
            ShaderType::Pixel => Some(builder.i32(MAX_PIXEL_SHADER_CONST.cast_signed())),
        };
        Self {
            program,
            buffers,
            definitions,
            rows,
            is_clamped: program.shader_type == ShaderType::Pixel && program.major < 2,
        }
    }

    /// The definition of float register `index`; the last one counts.
    fn definition(&self, index: u16) -> Option<&DefConstant> {
        let defs = &self.program.def_constants;
        match self.definitions.get(usize::from(index)) {
            Some(0) => None,
            Some(&position) => defs.get(usize::try_from(position).ok()? - 1),
            None => defs.iter().rfind(|def| def.reg.index == index),
        }
    }

    /// Float register `index`.
    pub fn float(&self, builder: &mut FunctionBuilder, index: u16) -> Source {
        if let Some(def) = self.definition(index) {
            return Source::Row(if self.is_clamped {
                def.value.map(|lane| lane.clamp(-1.0, 1.0))
            } else {
                def.value
            });
        }
        let row = load_row(builder, self.buffers.float, index);
        if self.is_clamped {
            Source::Clamped(row)
        } else {
            Source::Vector(row)
        }
    }

    /// The float register `offset` past register `base`.
    ///
    /// A row past the ones bound is zero, and so is a register outside the
    /// file, as on Windows: without a sign an index below zero is above every
    /// row. The load goes to the first row then, which is always bound.
    ///
    /// The shader computes the offset, so the sum can be past the largest `i32`.
    pub fn relative(
        &self,
        builder: &mut FunctionBuilder,
        offset: Value,
        base: u16,
    ) -> Result<Source, AirError> {
        let rows = self.rows.ok_or(AirError::Unsupported(
            "a relative constant without the number of rows",
        ))?;
        let base = builder.i32(base.into());
        let index = builder.add_wrapping(offset, base);
        let is_bound = builder.icmp(IntCompare::Below, index, rows);
        let first = builder.i32(0);
        let row = builder.select(is_bound, index, first);
        let row = builder.sign_extend(row);
        let address = builder.element(self.buffers.float, &[row]);
        Ok(Source::Relative(Overlay {
            index,
            is_bound,
            row: builder.load(address),
        }))
    }

    /// Lane `lane` of a relative read: the definition of the register, or the buffer.
    pub fn lane(&self, builder: &mut FunctionBuilder, overlay: &Overlay, lane: u8) -> Value {
        let value = builder.extract(overlay.row, lane);
        let zero = builder.f32(0.0);
        let mut value = builder.select(overlay.is_bound, value, zero);
        for def in &self.program.def_constants {
            let register = builder.i32(def.reg.index.into());
            let is_defined = builder.icmp(IntCompare::Equal, overlay.index, register);
            let defined = builder.f32(def.value[usize::from(lane)]);
            value = builder.select(is_defined, defined, value);
        }
        value
    }

    /// Integer register `index`.
    pub fn int(&self, builder: &mut FunctionBuilder, index: u16) -> Result<Source, AirError> {
        let mut defs = self.program.def_int_constants.iter();
        if let Some(def) = defs.rfind(|def| def.reg.index == index) {
            return Ok(Source::Ints(def.value.map(|value| builder.i32(value))));
        }
        let buffer = file(self.buffers.int, index)?;
        Ok(Source::IntVector(load_row(builder, buffer, index)))
    }

    /// Whether boolean register `index` is true, an `i1`.
    pub fn condition(&self, builder: &mut FunctionBuilder, index: u16) -> Result<Value, AirError> {
        let mut defs = self.program.def_bool_constants.iter();
        if let Some(def) = defs.rfind(|def| def.reg.index == index) {
            return Ok(builder.bool(def.value));
        }
        let bits = self.booleans(builder, index)?;
        let bit = builder.i32(1 << index);
        let bit = builder.and(bits, bit);
        let zero = builder.i32(0);
        Ok(builder.icmp(IntCompare::NotEqual, bit, zero))
    }

    /// The boolean registers, one bit each, for a register inside the file.
    fn booleans(&self, builder: &mut FunctionBuilder, index: u16) -> Result<Value, AirError> {
        let buffer = file(self.buffers.bool, index)?;
        Ok(builder.load(buffer))
    }

    /// Boolean register `index`, one or zero in every lane.
    pub fn bool(&self, builder: &mut FunctionBuilder, index: u16) -> Result<Source, AirError> {
        let mut defs = self.program.def_bool_constants.iter();
        if let Some(def) = defs.rfind(|def| def.reg.index == index) {
            let value = if def.value { 1.0 } else { 0.0 };
            return Ok(Source::Splat(builder.f32(value)));
        }
        let bits = self.booleans(builder, index)?;
        let position = builder.i32(index.into());
        let bit = builder.shift_right(bits, position);
        let one = builder.i32(1);
        let bit = builder.and(bit, one);
        let value = builder.call(Intrinsic::FloatFromUint, &[bit]);
        Ok(Source::Splat(value))
    }
}

/// The buffer of a small constant file, for a register inside the file.
fn file(buffer: Option<Value>, index: u16) -> Result<Value, AirError> {
    buffer
        .filter(|_| usize::from(index) < FILE)
        .ok_or(AirError::Unsupported(
            "an integer or boolean constant past register 15",
        ))
}
