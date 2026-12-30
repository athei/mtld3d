//! The constant files: rows of buffers, with the rows the shader defines on top.

use mtld3d_types::{MAX_SOFTWARE_VERTEX_SHADER_CONST, MAX_VERTEX_SHADER_CONST};

use super::{
    super::{
        super::ir::{DefConstant, DxsoProgram, ShaderType},
        AirError, FunctionBuilder, IntCompare, Intrinsic, Ty, Value,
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
    /// Whether every constant counts as -1 to 1, as in a pixel shader of model 1.
    is_clamped: bool,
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
    /// An index outside the file stays inside the buffer in a shader that
    /// defines constants. Without definitions the MSL emitter reads the buffer
    /// at any index, and so does this.
    pub fn relative(&self, builder: &mut FunctionBuilder, offset: Value, base: u16) -> Source {
        let (index, address) = self.address(builder, offset, base);
        let row = builder.load(address);
        Source::Relative(Overlay { index, row })
    }

    /// As [`Constants::relative`], for code in a loop.
    ///
    /// The definitions are on one side of a branch and the buffer on the
    /// other. Where the two meet in a `select`, Metal gives a wrong sum of the
    /// rows a loop reads if nothing in it depends on the vertex or the pixel.
    /// The same code in MSL does it too.
    pub fn relative_in_loop(
        &self,
        builder: &mut FunctionBuilder,
        offset: Value,
        base: u16,
    ) -> Source {
        if self.program.def_constants.is_empty() {
            return self.relative(builder, offset, base);
        }
        let (index, address) = self.address(builder, offset, base);
        let mut is_defined = builder.bool(false);
        let mut defined = [builder.f32(0.0); 4];
        for def in &self.program.def_constants {
            let register = builder.i32(def.reg.index.into());
            let is_this = builder.icmp(IntCompare::Equal, index, register);
            is_defined = builder.or(is_defined, is_this);
            for (value, lane) in defined.iter_mut().zip(def.value) {
                let lane = builder.f32(lane);
                *value = builder.select(is_this, lane, *value);
            }
        }
        let from = builder.current_block();
        let [read, end] = [builder.block(from), builder.block(from)];
        builder.br_if(is_defined, end, read);
        builder.start_block(read);
        let row = builder.load(address);
        let row = [0, 1, 2, 3].map(|lane| builder.extract(row, lane));
        builder.br(end);
        builder.start_block(end);
        let mut lanes = defined;
        for (value, row) in lanes.iter_mut().zip(row) {
            let phi = builder.phi(Ty::F32, 2);
            builder.set_source(phi, 0, *value, from);
            builder.set_source(phi, 1, row, read);
            *value = phi;
        }
        Source::Floats(lanes)
    }

    /// The number of the float register `offset` past `base`, and the address of its row.
    ///
    /// The shader computes the offset, so the sum can be past the largest `i32`.
    fn address(&self, builder: &mut FunctionBuilder, offset: Value, base: u16) -> (Value, Value) {
        let base = builder.i32(base.into());
        let index = builder.add_wrapping(offset, base);
        let row = if self.program.def_constants.is_empty() {
            index
        } else {
            let first = builder.i32(0);
            let last = builder.i32(self.last_row.cast_signed());
            builder.call(Intrinsic::ClampInt, &[index, first, last])
        };
        let row = builder.sign_extend(row);
        (index, builder.element(self.buffers.float, &[row]))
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
