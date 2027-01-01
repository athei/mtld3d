//! What D3D9 does before and after a shader, from its registers to the target.
//!
//! [`Inputs`] stands for the state of the device. Both halves work on the
//! registers alone, so the fixed-function pipeline ends in [`blend`] and
//! [`Placed`] too.

use super::{
    super::scene::{IS_MICROSOFT, Inputs},
    interpreter::Registers,
    number::{Number, Row, Truth, ZERO_ROW, dot, each, row},
};
use crate::dxso::{
    DeclUsage, Declaration, DxsoProgram, RegKind, VariantFlags, VariantKey,
    ir::{Register, WriteMask},
};

/// The numbers the rasterizer gives a pixel.
pub struct Raster {
    pub fog: Number,
    /// The depth without a bias.
    pub depth: Number,
    /// One divided by `w`.
    pub inverse_w: Number,
}

/// What a pixel leaves in its targets.
pub struct Shaded {
    pub is_kept: Truth,
    /// `None` for a target the shader does not write.
    pub colors: [Option<Row>; 4],
}

/// Test the alpha, blend the fog and encode the colours of a pixel shader.
///
/// `written` has a bit for every colour the shader names. A pixel shader has
/// to write the first one; D3D9 leaves open what a target gets otherwise, and
/// the project writes the zero of the register.
pub fn blend(
    mut colors: [Row; 4],
    written: u8,
    variant: VariantKey,
    raster: &Raster,
    inputs: &Inputs,
) -> Shaded {
    let is_kept = passes(
        variant.alpha_func.into(),
        colors[0][3],
        inputs.alpha_reference.into(),
    );
    if let Some(factor) = fog_factor(variant, raster, inputs) {
        colors[0] = fogged(colors[0], row(inputs.fog[0]), factor);
    }
    let exported = (written & variant.color_out_mask) | 1;
    let is_encoded = variant.flags.contains(VariantFlags::SRGB_WRITE);
    let mut target = 0;
    let colors = colors.map(|color| {
        let bit = 1 << target;
        target += 1;
        let is_linear = variant.color_out_mask & (bit << 4) != 0;
        (exported & bit != 0).then(|| {
            if is_encoded && !is_linear {
                encoded(color)
            } else {
                color
            }
        })
    });
    Shaded { is_kept, colors }
}

/// `factor` of a colour and the rest of the fog; the alpha stays.
pub fn fogged(color: Row, fog: Row, factor: Number) -> Row {
    // D3D9: f * colour + (1 - f) * fog colour.
    let [x, y, z, _] = each(color, fog, |color, fog| {
        factor * color + (Number::ONE - factor) * fog
    });
    [x, y, z, color[3]]
}

/// The alpha test, by the number of `D3DCMPFUNC`; zero is no test.
pub fn passes(function: u32, alpha: Number, reference: Number) -> Truth {
    match function {
        1 => Truth::No,
        2 => alpha.less(reference),
        3 => alpha.equal(reference),
        4 => alpha.less_equal(reference),
        5 => reference.less(alpha),
        6 => alpha.equal(reference).not(),
        7 => reference.less_equal(alpha),
        _ => Truth::Yes,
    }
}

/// How much of the colour fog leaves, if there is fog.
fn fog_factor(variant: VariantKey, raster: &Raster, inputs: &Inputs) -> Option<Number> {
    if variant.fog_table_mode == 0 {
        return variant
            .flags
            .contains(VariantFlags::VERTEX_FOG)
            .then(|| raster.fog.saturate());
    }
    let [start, end, density, bias] = inputs.fog[1].map(Number::from);
    let depth = if variant.flags.contains(VariantFlags::FOG_SOURCE_W) {
        Number::ONE / raster.inverse_w
    } else {
        // Hardware fogs the depth after its bias.
        raster.depth + bias
    };
    let mode = variant.fog_table_mode.into();
    Some(fog_at(mode, [start, end, density], depth))
}

/// How much of the colour fog leaves at a depth, by the number of `D3DFOGMODE`.
pub fn fog_at(mode: u32, [start, end, density]: [Number; 3], depth: Number) -> Number {
    match mode {
        1 => (-(density * depth)).exp().saturate(),
        2 => {
            let distance = density * depth;
            (-(distance * distance)).exp().saturate()
        }
        _ => {
            let range = end - start;
            if range.is_zero() == Truth::Yes {
                // D3D9 divides by zero here; hardware has a step at the end.
                depth.less(end).number()
            } else {
                ((end - depth) / range).saturate()
            }
        }
    }
}

/// The sRGB encoding of the first three lanes.
pub fn encoded([x, y, z, w]: Row) -> Row {
    let [x, y, z] = [x, y, z].map(|value| {
        let curve = |value: Number| {
            let exponent = Number::exact(1.0 / 2.4);
            (value.log2() * exponent).exp2() * Number::exact(1.055) - Number::exact(0.055)
        };
        let is_dark = value.less_equal(Number::exact(0.003_130_8));
        is_dark.choose(value * Number::exact(12.92), curve(value))
    });
    [x, y, z, w]
}

/// The first lane a mask names.
fn first_lane(mask: WriteMask) -> usize {
    (0..4).find(|&lane| mask.covers(lane)).unwrap_or(0).into()
}

/// The register a vertex shader of model 2 uses for a semantic.
fn fixed_output(usage: DeclUsage, index: u16) -> Option<Register> {
    let register = |kind, index| Some(Register { kind, index });
    match (usage, index) {
        (DeclUsage::Position, 0) => register(RegKind::RastOut, 0),
        (DeclUsage::Fog, 0) => register(RegKind::RastOut, 1),
        (DeclUsage::PSize, 0) => register(RegKind::RastOut, 2),
        (DeclUsage::Color, 0 | 1) => register(RegKind::AttrOut, index),
        (DeclUsage::Texcoord, 0..8) => register(RegKind::TexcoordOut, index),
        _ => None,
    }
}

/// The outputs of a vertex shader by semantic.
pub struct Outputs<'a> {
    program: &'a DxsoProgram,
}

/// The semantics of an output register, with the lanes each one has.
///
/// No assembler writes a declaration without a lane. D3D9 does not say what
/// one means, and the project takes it for all four.
fn semantics(program: &DxsoProgram) -> impl Iterator<Item = (DeclUsage, u16, Register, WriteMask)> {
    program
        .declarations
        .iter()
        .filter_map(|declaration| match *declaration {
            Declaration::Semantic {
                usage,
                usage_index,
                reg,
                mask,
                ..
            } => {
                let is_output = matches!(
                    reg.kind,
                    RegKind::Output | RegKind::RastOut | RegKind::AttrOut | RegKind::TexcoordOut
                );
                let index = u16::try_from(usage_index).expect("a small index");
                let names_none = (0..4).all(|lane| !mask.covers(lane));
                let mask = if names_none { WriteMask::ALL } else { mask };
                is_output.then_some((usage, index, reg, mask))
            }
            Declaration::Sampler { .. } => None,
        })
}

impl<'a> Outputs<'a> {
    pub const fn new(program: &'a DxsoProgram) -> Self {
        Self { program }
    }

    /// The register and the lanes of a semantic.
    fn place(&self, usage: DeclUsage, index: u16) -> Option<(Register, WriteMask)> {
        if self.program.major < 3 {
            return fixed_output(usage, index).map(|register| (register, WriteMask::ALL));
        }
        semantics(self.program)
            .find(|&(other, number, ..)| other == usage && number == index)
            .map(|(_, _, register, mask)| (register, mask))
    }

    /// What a lane of an output holds before the shader writes it.
    ///
    /// D3D9 has a white first colour and black for the rest; the size of a
    /// point comes from the render state, and without fog the factor is one.
    /// The devices of Microsoft have nothing there, see `unwritten-lanes`.
    fn preset(usage: DeclUsage, index: u16, inputs: &Inputs) -> Number {
        match (usage, index) {
            (DeclUsage::PSize, 0) => inputs.point[0].into(),
            _ if IS_MICROSOFT => Number::UNKNOWN,
            (DeclUsage::Color | DeclUsage::Fog, 0) => Number::ONE,
            _ => Number::ZERO,
        }
    }

    /// Fill the output registers with what they hold before the shader runs.
    pub fn prepare(&self, registers: &mut Registers, inputs: &Inputs) {
        let mut set = |register: Register, mask: WriteMask, value: Number| {
            let key = (register.kind, register.index);
            let row = registers.entry(key).or_insert(ZERO_ROW);
            for (lane, number) in (0..).zip(row) {
                if mask.covers(lane) {
                    *number = value;
                }
            }
        };
        if self.program.major < 3 {
            for (usage, index) in [
                (DeclUsage::Color, 0),
                (DeclUsage::Fog, 0),
                (DeclUsage::PSize, 0),
            ] {
                let register = fixed_output(usage, index).expect("a fixed register");
                set(register, WriteMask::ALL, Self::preset(usage, index, inputs));
            }
            return;
        }
        // The first semantic of a lane counts, so it is set last.
        let all: Vec<_> = semantics(self.program).collect();
        for &(usage, index, register, mask) in all.iter().rev() {
            set(register, mask, Self::preset(usage, index, inputs));
        }
    }

    /// The lanes of a semantic after the shader; the others keep what D3D9 presets.
    pub fn read(
        &self,
        registers: &Registers,
        (usage, index): (DeclUsage, u16),
        inputs: &Inputs,
    ) -> Option<Row> {
        let (register, mask) = self.place(usage, index)?;
        let row = registers.get(&(register.kind, register.index));
        let row = row.copied().unwrap_or(ZERO_ROW);
        let mut lane = 0;
        Some(row.map(|value| {
            lane += 1;
            let is_named = mask.covers(lane - 1);
            if is_named {
                value
            } else {
                Self::preset(usage, index, inputs)
            }
        }))
    }

    /// A semantic of one number, in the first lane its declaration names.
    fn scalar(&self, registers: &Registers, usage: DeclUsage) -> Option<Number> {
        let (register, mask) = self.place(usage, 0)?;
        let row = registers.get(&(register.kind, register.index));
        Some(row.map_or(Number::ZERO, |row| row[first_lane(mask)]))
    }

    /// Whether an instruction of the shader names the fog output, or may by a relative index.
    fn writes_fog(&self) -> bool {
        let Some((register, mask)) = self.place(DeclUsage::Fog, 0) else {
            return false;
        };
        let lane = u8::try_from(first_lane(mask)).expect("a lane");
        self.program.all_instructions().any(|instruction| {
            instruction.dst.is_some_and(|dst| {
                let is_indexed = dst.rel_addr.is_some() && dst.reg.kind == register.kind;
                (dst.reg == register || is_indexed) && dst.write_mask.covers(lane)
            })
        })
    }

    /// The colours: D3D9 limits them to zero to one before model 3.
    pub fn color(&self, registers: &Registers, index: u16, inputs: &Inputs) -> Row {
        let preset = if index == 0 {
            [Number::ONE; 4]
        } else {
            ZERO_ROW
        };
        let color = self.read(registers, (DeclUsage::Color, index), inputs);
        let color = color.unwrap_or(preset);
        if self.program.major < 3 {
            color.map(Number::saturate)
        } else {
            color
        }
    }

    /// The fog factor.
    ///
    /// Without a fog output D3D9 takes the alpha of the second colour, where
    /// an application puts a factor of its own.
    pub fn fog(&self, registers: &Registers, inputs: &Inputs) -> Number {
        if self.writes_fog() {
            let factor = self.scalar(registers, DeclUsage::Fog);
            return factor.unwrap_or(Number::ONE);
        }
        self.color(registers, 1, inputs)[3]
    }

    /// The size of a point before the render state limits it.
    pub fn point_size(&self, registers: &Registers, inputs: &Inputs) -> Number {
        let size = self.scalar(registers, DeclUsage::PSize);
        size.unwrap_or_else(|| inputs.point[0].into())
    }
}

/// A vertex on its way to the rasterizer.
pub struct Placed {
    pub position: Row,
    pub fog_depth: Number,
    pub size: Number,
    /// Whether the clip planes leave the vertex.
    pub is_kept: Truth,
}

impl Placed {
    /// Move and test a vertex as the state of the draw asks for.
    ///
    /// The fixup of [`Inputs`] stands for the half pixel between the centres
    /// of D3D9 and Metal, the scale of the target and the depth bias.
    pub fn new(position: Row, size: Number, planes: u8, inputs: &Inputs) -> Self {
        let [x, y, z, w] = position;
        let [right, up, _, scale, bias] = inputs.fixup.map(Number::from);
        // D3D9 clips the position the shader returns.
        let is_kept = inputs.clip[..usize::from(planes)]
            .iter()
            .map(|&plane| Number::ZERO.less_equal(dot(position, row(plane))))
            .fold(Truth::Yes, Truth::and);
        // The bias keeps a vertex between the planes it was between.
        let is_inside = Number::ZERO.less_equal(z).and(z.less_equal(w));
        let biased = z + bias * w;
        let limited = biased.max(Number::ZERO).min(w);
        let [smallest, largest] = [inputs.point[1], inputs.point[2]].map(Number::from);
        // Limits that are the same give every point their size, also one that is not known.
        let size = if smallest.equal(largest) == Truth::Yes {
            largest
        } else {
            size.max(smallest).min(largest)
        };
        Self {
            position: [
                x + right * w,
                y + up * w,
                is_inside.choose(limited, biased),
                w,
            ],
            fog_depth: z / w,
            size: size * scale,
            is_kept,
        }
    }
}
