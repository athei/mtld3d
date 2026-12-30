//! The constant files: rows of buffers, with the rows the shader defines on top.

use mtld3d_types::{MAX_SOFTWARE_VERTEX_SHADER_CONST, MAX_VERTEX_SHADER_CONST};

use super::{
    super::{
        super::ir::{DefConstant, DxsoProgram, ShaderType},
        AirError, FunctionBuilder, IntCompare, Intrinsic, Value,
    },
    FILE, Source, Usage, load_row,
};

/// Registers whose definition a table finds; a search finds the others.
const INDEXED: usize = 256;

/// The buffers of a stage's constants.
pub struct Buffers {
    pub float: Value,
    pub int: Option<Value>,
    pub bool: Option<Value>,
}

/// The constant files of one shader.
pub struct Constants<'a> {
    program: &'a DxsoProgram,
    buffers: Buffers,
    /// Per register, the position of its last definition, counted from one.
    definitions: [u32; INDEXED],
    /// The last register a relative read reaches in the buffer.
    last_row: u32,
}

/// A row of the float file at an index only the GPU knows.
pub struct Overlay {
    /// The register number, an `i32`.
    index: Value,
    /// The row of the buffer.
    row: Value,
}

impl<'a> Constants<'a> {
    pub fn new(program: &'a DxsoProgram, usage: &Usage, buffers: Buffers) -> Self {
        let mut definitions = [0; INDEXED];
        for (position, def) in (1..).zip(&program.def_constants) {
            if let Some(entry) = definitions.get_mut(usize::from(def.reg.index)) {
                *entry = position;
            }
        }
        // Only a software device takes a vertex shader that names a register
        // past the hardware file, and its file is larger.
        let is_software = program.shader_type == ShaderType::Vertex
            && u32::from(usage.highest_constant) >= MAX_VERTEX_SHADER_CONST;
        let rows = if is_software {
            MAX_SOFTWARE_VERTEX_SHADER_CONST
        } else {
            MAX_VERTEX_SHADER_CONST
        };
        Self {
            program,
            buffers,
            definitions,
            last_row: rows - 1,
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
        self.definition(index).map_or_else(
            || Source::Vector(load_row(builder, self.buffers.float, index)),
            |def| Source::Row(def.value),
        )
    }

    /// The float register `offset` past register `base`.
    ///
    /// An index outside the file stays inside the buffer in a shader that
    /// defines constants. Without definitions the MSL emitter reads the buffer
    /// at any index, and so does this.
    pub fn relative(&self, builder: &mut FunctionBuilder, offset: Value, base: u16) -> Source {
        let base = builder.i32(base.into());
        let index = builder.add(offset, base);
        let row = if self.program.def_constants.is_empty() {
            index
        } else {
            let first = builder.i32(0);
            let last = builder.i32(self.last_row.cast_signed());
            builder.call(Intrinsic::ClampInt, &[index, first, last])
        };
        let row = builder.sign_extend(row);
        let address = builder.element(self.buffers.float, &[row]);
        let row = builder.load(address);
        Source::Relative(Overlay { index, row })
    }

    /// Lane `lane` of a relative read: the definition of the register, or the buffer.
    pub fn lane(&self, builder: &mut FunctionBuilder, overlay: &Overlay, lane: u8) -> Value {
        let mut value = builder.extract(overlay.row, lane);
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

    /// Boolean register `index`, one or zero in every lane.
    pub fn bool(&self, builder: &mut FunctionBuilder, index: u16) -> Result<Source, AirError> {
        let mut defs = self.program.def_bool_constants.iter();
        if let Some(def) = defs.rfind(|def| def.reg.index == index) {
            let value = if def.value { 1.0 } else { 0.0 };
            return Ok(Source::Splat(builder.f32(value)));
        }
        let buffer = file(self.buffers.bool, index)?;
        let bits = builder.load(buffer);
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
