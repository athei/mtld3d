//! Draws a shader and its MSL twin with the same inputs and compares the pixels.
//!
//! The other stage of both draws is one MSL function made from the varyings
//! the shader has, so a shader also has to link with a stage it does not
//! share a compiler with. A pixel shader gets varyings that change over two
//! triangles, one of each winding. A vertex shader runs once per point: the
//! pixels of a point show everything the shader returned for it.

use std::{collections::BTreeMap, fmt::Write};

use mtld3d_shared::mtl::{
    PS_ALPHA_REF_SLOT, PS_BOOL_CONST_SLOT, PS_BUMP_ENV_SLOT, PS_DRAW_SLOT, PS_FLOAT_CONST_SLOT,
    PS_FOG_SLOT, PS_INT_CONST_SLOT, PS_LOD_BIAS_SLOT, PS_SUBTEXEL_SLOT, VS_BOOL_CONST_SLOT,
    VS_DRAW_SLOT, VS_FLOAT_CONST_SLOT, VS_INT_CONST_SLOT, VS_LOD_SLOT, VS_POS_FIXUP_SLOT,
};

use super::{
    differences,
    metal::{
        self, Bound, CLEAR, Draw, Image, Source, Targets, VERTEX_BYTES, attribute_floats, bytes,
    },
};
use crate::{
    dxso::{
        DeclUsage, Declaration, DxsoProgram, FfPsKey, FfVsKey, MAX_LINKED_INPUTS, PS_ENTRY,
        RegKind, ShaderType, TextureType, VS_ENTRY, VariantFlags, VariantKey, VsSamplerKinds,
        air::{AirError, Emitter},
        bound_sampler_type, emit_ps_ff, emit_ps_programmable, emit_vs_ff,
        emit_vs_programmable_with,
        link::{Semantic, passthrough_extras},
    },
    sampler_state::EXPLICIT_LOD_OPEN,
};

/// Rows in front of the first constant, for a relative index below zero.
const LEAD: usize = 1024;
/// Rows from the first constant on.
const ROWS: usize = 2048;
/// Sampler slots of a stage.
const SLOTS: usize = 16;
/// Colour targets, all a D3D9 pixel shader can write.
pub const COLORS: usize = 4;
/// Width of the targets of a pixel shader.
pub const PIXEL_SIZE: usize = 16;
/// Width of the targets of a vertex shader.
pub const POINT_FIELD: usize = 128;
/// Vertices a vertex shader runs for.
pub const POINTS: usize = 256;
/// Columns of a point, each of which shows other varyings.
pub const COLUMNS: usize = 8;
/// Floats of a vertex.
const VERTEX_FLOATS: usize = VERTEX_BYTES / 4;

/// A vertex shader with the properties of its draw.
pub enum VertexShader<'a> {
    /// A program with the attributes the declaration provides and its clip planes.
    Program(&'a DxsoProgram, (u16, u8, VsSamplerKinds)),
    Fixed(&'a FfVsKey),
}

/// A pixel shader.
pub enum PixelShader<'a> {
    Program(&'a DxsoProgram),
    Fixed(&'a FfPsKey),
}

impl VertexShader<'_> {
    fn air(&self, emitter: &mut Emitter) -> Result<Vec<u8>, AirError> {
        let result = match *self {
            Self::Program(program, (provided, planes, kinds)) => {
                emitter.vertex(program, provided, planes, kinds)
            }
            Self::Fixed(key) => emitter.fixed_vertex(key),
        };
        result.map(|air| air.bytes().to_vec())
    }

    /// The MSL twin, with what only AIR does.
    fn msl(&self) -> String {
        match *self {
            Self::Program(program, (provided, planes, kinds)) => {
                let twin = emit_vs_programmable_with(program, provided, planes, kinds)
                    .expect("the MSL twin");
                if program.major > 1 {
                    return twin;
                }
                let opcodes = program.instructions.iter().map(|inst| inst.opcode);
                differences::split_logarithms(&twin, opcodes)
            }
            Self::Fixed(key) => emit_vs_ff(key),
        }
    }

    /// The vertex attributes the draw feeds, one bit each.
    ///
    /// They are the elements of the vertex the shader reads by its
    /// declarations, so a stage that asks for another one has no pipeline.
    pub fn attributes(&self) -> u32 {
        let key = match *self {
            Self::Program(program, (provided, ..)) => {
                let inputs = program.declarations.iter().filter_map(|declaration| {
                    let Declaration::Semantic { reg, .. } = declaration else {
                        return None;
                    };
                    (reg.kind == RegKind::Input).then_some(reg.index)
                });
                return inputs.fold(0, |mask, index| mask | 1 << index) & u32::from(provided);
            }
            Self::Fixed(key) => key,
        };
        let is_blended = key.vertex_blend_count > 0 && !key.has_rhw();
        let single = [
            (0, true),
            (1, key.has_normal() && !key.has_rhw()),
            (2, key.has_color0()),
            (3, key.has_color1()),
            (12, is_blended && key.declared_weights_count > 0),
            (13, is_blended && key.declared_indices()),
            (14, key.has_psize()),
        ];
        let single = single.into_iter().filter(|(_, is_fed)| *is_fed);
        let sets = (4..).take(key.input_tex_coord_count.into());
        let passed = key.passthrough.iter().take_while(|&&code| code != 0);
        let passed = (15..).zip(passed).map(|(index, _)| index);
        let indices = single.map(|(index, _)| index).chain(sets).chain(passed);
        indices.fold(0, |mask, index: u32| mask | 1 << index)
    }

    /// The varyings the stage returns.
    ///
    /// The semantics outside the fixed ones come in the order of their numbers.
    pub fn varyings(&self) -> Varyings {
        let mut extras = match *self {
            Self::Program(program, _) => extra_semantics(program),
            Self::Fixed(key) => passthrough_extras(key.passthrough),
        };
        extras.sort_by_key(|semantic| (semantic.usage() as u8, semantic.index()));
        Varyings::new(&extras, false)
    }

    const fn kinds(&self) -> Option<VsSamplerKinds> {
        match self {
            Self::Program(_, (_, _, kinds)) => Some(*kinds),
            Self::Fixed(_) => None,
        }
    }
}

impl PixelShader<'_> {
    fn air(&self, emitter: &mut Emitter, variant: VariantKey) -> Result<Vec<u8>, AirError> {
        let result = match *self {
            Self::Program(program) => emitter.pixel(program, variant),
            Self::Fixed(key) => emitter.fixed_pixel(key, variant),
        };
        result.map(|air| air.bytes().to_vec())
    }

    /// The varyings the stage reads under a variant.
    pub fn varyings(&self, variant: VariantKey) -> Varyings {
        let mut extras = match *self {
            Self::Program(program) => extra_semantics(program),
            Self::Fixed(_) => Vec::new(),
        };
        let mut bits =
            (0..MAX_LINKED_INPUTS).map(|bit| variant.linked_input_mask & (1 << bit) != 0);
        extras.retain(|_| bits.next().unwrap_or(false));
        Varyings::new(&extras, variant.flags.contains(VariantFlags::FLAT_SHADE))
    }

    /// The MSL twin, with what only AIR does.
    fn msl(&self, variant: VariantKey) -> String {
        match *self {
            Self::Program(program) => {
                let twin = emit_ps_programmable(program, variant).expect("the MSL twin");
                if program.major > 1 {
                    return twin;
                }
                differences::limit_last_color(&twin)
            }
            Self::Fixed(key) => differences::change_stages(&emit_ps_ff(key, variant)),
        }
    }
}

/// The members of the struct that goes from the vertex to the pixel stage.
///
/// The fixed ones are in every stage; the others are the semantics a shader of
/// model 3 declares besides. A name links the two stages.
pub struct Varyings(Vec<(String, String)>);

impl Varyings {
    fn new(extras: &[Semantic], is_flat: bool) -> Self {
        let float4 = |name: String| {
            let member = format!("float4 {name};");
            (name, member)
        };
        let whole = |name: &str, member: &str| (name.to_owned(), member.to_owned());
        let flat = if is_flat { " [[flat]]" } else { "" };
        let mut members = vec![
            whole("position", "float4 position [[position, invariant]];"),
            whole("position1", "float4 position1;"),
        ];
        members.extend((0..16).map(|index| float4(format!("texcoord{index}"))));
        members.extend((0..2).map(|index| {
            let name = format!("color{index}");
            let member = format!("float4 {name}{flat};");
            (name, member)
        }));
        members.push(whole("fog", "float4 fog;"));
        members.push(whole("fog_z", "float fog_z [[center_no_perspective]];"));
        members.push(whole("point_size", "float point_size [[point_size]];"));
        members.extend(extras.iter().map(|extra| float4(varying_name(*extra))));
        Self(members)
    }

    /// The members of a stage of a test that returns its first two texture coordinates.
    ///
    /// The stage declares them itself, in this order and with these names.
    pub fn of_two_coordinates() -> Self {
        let mut all = Self::new(&[], false);
        let names = ["position", "point_size", "texcoord0", "texcoord1"];
        all.0.retain(|(name, _)| names.contains(&name.as_str()));
        all
    }

    /// The members a pixel stage can read.
    fn readable(&self) -> impl Iterator<Item = &(String, String)> {
        self.0.iter().filter(|(name, _)| name != "point_size")
    }

    /// The start of a vertex stage that returns them.
    pub fn returned(&self) -> String {
        struct_of(self.0.iter())
    }

    /// The start of a pixel stage that reads them.
    pub fn read(&self) -> String {
        struct_of(self.readable())
    }

    /// The names a point shows, four per column.
    pub fn shown(&self) -> impl Iterator<Item = &str> {
        self.readable().map(|(name, _)| name.as_str())
    }
}

/// The member that carries a semantic.
pub fn varying_name(semantic: Semantic) -> String {
    match (semantic.usage(), semantic.index()) {
        (DeclUsage::Fog, 0) => "fog".to_owned(),
        (_, index) => format!("{}{index}", semantic.usage_name()),
    }
}

/// The semantics of a model 3 shader outside the fixed members, by their first declaration.
///
/// They are the outputs of a vertex and the inputs of a pixel shader.
fn extra_semantics(program: &DxsoProgram) -> Vec<Semantic> {
    let mut extras = Vec::new();
    if program.major < 3 {
        return extras;
    }
    let is_pixel = program.shader_type == ShaderType::Pixel;
    for declaration in &program.declarations {
        let Declaration::Semantic {
            usage,
            usage_index,
            reg,
            ..
        } = declaration
        else {
            continue;
        };
        let is_fixed = matches!(
            (usage, usage_index),
            (DeclUsage::Texcoord, _)
                | (DeclUsage::Color | DeclUsage::Position, 0 | 1)
                | (DeclUsage::Fog | DeclUsage::PSize, 0)
        );
        // A vertex shader names its inputs the same way.
        let is_varying = (reg.kind == RegKind::Input) == is_pixel && reg.kind != RegKind::MiscType;
        let semantic = Semantic::new(*usage, *usage_index);
        if is_varying && !is_fixed && !extras.contains(&semantic) {
            extras.push(semantic);
        }
    }
    extras
}

/// A generator of the same numbers on every run.
pub struct Random(u64);

impl Random {
    pub const fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u16 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        u16::try_from((self.0 >> 24) & 0xFFFF).expect("16 bits")
    }

    /// A whole number below `end`, which is at most 65536.
    pub fn below(&mut self, end: usize) -> usize {
        usize::from(self.next()) % end
    }

    /// A number from `low` to `high`.
    pub fn between(&mut self, low: f32, high: f32) -> f32 {
        (f32::from(self.next()) / 65536.0).mul_add(high - low, low)
    }

    /// Mostly a number from -2 to 2, now and then one that shaders test for.
    pub fn operand(&mut self) -> f32 {
        const NOTABLE: [f32; 5] = [0.0, 1.0, -1.0, 0.5, 2.0];
        match self.next() % 24 {
            at @ 0..5 => NOTABLE[usize::from(at)],
            _ => self.between(-2.0, 2.0),
        }
    }

    fn row(&mut self) -> [f32; 4] {
        std::array::from_fn(|_| self.operand())
    }

    /// The bias and the finest level of an explicit level, a row of each kind the renderer makes.
    ///
    /// They are the open row, a bias without a limit, a floor that decides
    /// alone, and both.
    fn explicit_level(&mut self) -> [f32; 2] {
        let [_, unlimited] = EXPLICIT_LOD_OPEN;
        match self.next() % 4 {
            0 => EXPLICIT_LOD_OPEN,
            1 => [self.level(), unlimited],
            2 => [unlimited, self.level()],
            _ => [self.level(), self.level()],
        }
    }

    /// A mip level of the test textures.
    fn level(&mut self) -> f32 {
        f32::from(self.next() % 3)
    }
}

/// What a shader reads besides its varyings and textures.
pub struct Inputs {
    /// The float constants, from [`LEAD`] rows below the first.
    constants: Vec<[f32; 4]>,
    pub ints: [[i32; 4]; SLOTS],
    pub bools: u32,
    pub alpha_reference: f32,
    /// The fog colour, then start, end, density and depth bias.
    pub fog: [[f32; 4]; 2],
    /// Per sampler of the pixel stage: bias, gradient scale, level bias, finest level.
    pub lod_bias: [[f32; 4]; SLOTS],
    /// Per sampler of the vertex stage: level bias, finest level.
    pub vertex_lod: [[f32; 2]; SLOTS],
    pub subtexel: [[f32; 2]; SLOTS],
    /// What the position of a pixel is multiplied by where the variant asks for it.
    pub position_scale: [f32; 2],
    /// Size without an output, smallest and largest.
    pub point: [f32; 4],
    /// The factors a point size shrinks with by distance.
    pub point_scale: [f32; 4],
    pub inverse_view: [[f32; 4]; 4],
    pub clip: [[f32; 4]; 6],
    /// Half a pixel, the depth clamp, the scale of the target and the depth bias.
    pub fixup: [f32; 5],
    /// What a pixel shader reads from a 2D texture without a comparison.
    pub image: Image,
    /// The attributes of a vertex shader, or what the varyings of a pixel shader come from.
    pub attributes: Vec<f32>,
    /// Per stage of model 1: the bump matrix, then luminance scale and offset.
    pub bump: [[f32; 4]; 16],
}

impl Inputs {
    pub fn new(seed: u64) -> Self {
        Self::scaled(seed, 1.0)
    }

    /// The inputs of a seed with every float constant multiplied by `scale`.
    pub fn scaled(seed: u64, scale: f32) -> Self {
        let mut random = Random::new(seed);
        let mut row = || random.row().map(|value| value * scale);
        let constants = (0..LEAD + ROWS).map(|_| row()).collect();
        Self {
            constants,
            ints: std::array::from_fn(|_| {
                std::array::from_fn(|_| i32::from(random.next() % 16) - 8)
            }),
            bools: random.next().into(),
            alpha_reference: random.between(0.2, 0.8),
            fog: [random.row(), [0.2, 1.2, 0.7, 0.05]],
            lod_bias: std::array::from_fn(|_| {
                let scale = [0.5, 1.0, 2.0, 4.0][usize::from(random.next() % 4)];
                let bias = random.level();
                let [level_bias, finest] = random.explicit_level();
                [bias, scale, level_bias, finest]
            }),
            vertex_lod: std::array::from_fn(|_| random.explicit_level()),
            subtexel: std::array::from_fn(|_| [random.between(0.0, 0.1), random.between(0.0, 0.1)]),
            position_scale: [1.5, 2.25],
            point: [11.0, 8.0, 16.0, 0.0],
            clip: std::array::from_fn(|_| random.row()),
            image: Image::Varied,
            attributes: (0..POINTS * VERTEX_FLOATS)
                .map(|_| random.operand())
                .collect(),
            bump: std::array::from_fn(|_| random.row()),
            point_scale: [
                random.between(0.1, 1.0),
                random.between(0.0, 1.0),
                0.125,
                0.0,
            ],
            inverse_view: std::array::from_fn(|_| random.row()),
            fixup: [0.01, -0.02, 1.0, 1.25, 0.03],
        }
    }

    /// As [`Self::new`], with a point of its own for every vertex.
    pub fn points(seed: u64) -> Self {
        let mut inputs = Self::new(seed);
        inputs.point = [8.0, 8.0, 8.0, 0.0];
        let vertices = inputs.attributes.chunks_mut(VERTEX_FLOATS);
        for (number, vertex) in (0..256_u16).zip(vertices) {
            let [x, y] = [number % 16, number / 16].map(|at| (f32::from(at) + 0.5) / 8.0 - 1.0);
            vertex[..4].copy_from_slice(&[x, y, 0.5, 1.0]);
        }
        inputs
    }

    /// The first sixteen attributes of every vertex.
    pub fn vertices(&self) -> impl Iterator<Item = &[[f32; 4]]> {
        let vertices = self.attributes.chunks(VERTEX_FLOATS);
        vertices.map(|vertex| vertex.as_chunks().0)
    }

    /// Set a float constant.
    pub fn set(&mut self, index: usize, value: [f32; 4]) {
        self.constants[LEAD + index] = value;
    }

    /// Give an attribute of a vertex shader one value in every vertex.
    ///
    /// The ones past the sixteenth share their numbers with lower ones.
    pub fn set_attribute(&mut self, index: usize, value: [f32; 4]) {
        let first = attribute_floats(index);
        for vertex in self.attributes.chunks_mut(VERTEX_FLOATS) {
            vertex[first..][..4].copy_from_slice(&value);
        }
    }

    /// Give a texture coordinate of a pixel shader one value on the whole target.
    ///
    /// The two colours are coordinates 1 and 2 plus one.
    pub fn set_coordinate(&mut self, index: usize, value: [f32; 4]) {
        for vertex in self.attributes.chunks_mut(VERTEX_FLOATS) {
            vertex[(3 + index) * 4..][..4].copy_from_slice(&value.map(|lane| lane - 0.25));
        }
    }

    /// Give a colour of a pixel shader one value on the whole target.
    ///
    /// The colours share their numbers with texture coordinates 1 and 2,
    /// which are smaller by one: the same place of a repeated texture.
    pub fn set_color(&mut self, index: usize, value: [f32; 4]) {
        self.set_coordinate(1 + index, value.map(|lane| lane - 1.0));
    }

    /// Give the fog varying of a pixel shader one factor, as [`Self::set_color`] does.
    pub fn set_fog(&mut self, factor: f32) {
        self.set_coordinate(3, [factor - 1.0; 4]);
    }

    /// A row of the constant buffer, counted from the first constant.
    ///
    /// `None` outside the buffer of the scene.
    pub fn constant(&self, index: i32) -> Option<[f32; 4]> {
        let lead = i32::try_from(LEAD).expect("a small number");
        let row = usize::try_from(index.checked_add(lead)?).ok()?;
        self.constants.get(row).copied()
    }

    /// An attribute of one vertex of a vertex shader.
    pub fn attribute(&self, vertex: usize, index: usize) -> [f32; 4] {
        let first = vertex * VERTEX_FLOATS + attribute_floats(index);
        std::array::from_fn(|lane| self.attributes[first + lane])
    }

    fn constants(&self, slot: u32) -> Bound {
        Bound {
            slot: at(slot),
            bytes: bytes(self.constants.as_flattened()),
            offset: LEAD * 16,
        }
    }

    fn ints(&self, slot: u32) -> Bound {
        let ints = self.ints.as_flattened().iter();
        Bound {
            slot: at(slot),
            bytes: ints.flat_map(|int| int.to_le_bytes()).collect(),
            offset: 0,
        }
    }

    fn bools(&self, slot: u32) -> Bound {
        Bound {
            slot: at(slot),
            bytes: self.bools.to_le_bytes().to_vec(),
            offset: 0,
        }
    }

    pub fn pixel_buffers(&self) -> Vec<Bound> {
        vec![
            self.constants(PS_FLOAT_CONST_SLOT),
            self.ints(PS_INT_CONST_SLOT),
            self.bools(PS_BOOL_CONST_SLOT),
            floats(PS_ALPHA_REF_SLOT, &[self.alpha_reference]),
            floats(PS_FOG_SLOT, self.fog.as_flattened()),
            floats(PS_LOD_BIAS_SLOT, self.lod_bias.as_flattened()),
            floats(PS_BUMP_ENV_SLOT, self.bump.as_flattened()),
            floats(PS_SUBTEXEL_SLOT, self.subtexel.as_flattened()),
            floats(
                PS_DRAW_SLOT,
                &[self.position_scale[0], self.position_scale[1], 0.0, 0.0],
            ),
        ]
    }

    pub fn vertex_buffers(&self) -> Vec<Bound> {
        let mut draw = self.point.to_vec();
        draw.extend(self.point_scale);
        draw.extend(self.inverse_view.as_flattened());
        draw.extend(self.clip.as_flattened());
        vec![
            floats(0, &self.attributes),
            self.constants(VS_FLOAT_CONST_SLOT),
            self.ints(VS_INT_CONST_SLOT),
            self.bools(VS_BOOL_CONST_SLOT),
            floats(VS_LOD_SLOT, self.vertex_lod.as_flattened()),
            floats(VS_POS_FIXUP_SLOT, &self.fixup),
            floats(VS_DRAW_SLOT, &draw),
        ]
    }
}

fn at(slot: u32) -> usize {
    usize::try_from(slot).expect("a slot")
}

pub fn floats(slot: u32, values: &[f32]) -> Bound {
    Bound {
        slot: at(slot),
        bytes: bytes(values),
        offset: 0,
    }
}

/// The pixels of a draw per target, row by row; the last target is the depth.
pub type Pixels = Vec<Vec<[f32; 4]>>;

/// The pixels of a shader and of its twin.
pub struct Comparison {
    pub air: Pixels,
    pub msl: Pixels,
}

/// How many numbers of a [`Comparison`] agree.
#[derive(Default)]
pub struct Agreement {
    /// Pixels either shader wrote.
    pub drawn: usize,
    /// The same bits, or no number in both.
    pub equal: usize,
    /// Apart by less than the rounding of a few operations.
    pub close: usize,
    /// Not finite in the twin, and another value in the AIR shader.
    pub not_finite: usize,
    pub different: usize,
    /// Target, pixel, lane and both numbers of the first that differ.
    pub examples: Vec<(usize, usize, usize, f32, f32)>,
}

impl Comparison {
    pub fn agreement(&self) -> Agreement {
        const EXAMPLES: usize = 4;
        let mut result = Agreement::default();
        let is_drawn = |pixel: &[f32; 4]| pixel.map(f32::to_bits) != [CLEAR.to_bits(); 4];
        for (target, (air, msl)) in self.air.iter().zip(&self.msl).enumerate() {
            for (at, (a, b)) in air.iter().zip(msl).enumerate() {
                if target == 0 {
                    result.drawn += usize::from(is_drawn(a) || is_drawn(b));
                }
                for (lane, (&a, &b)) in a.iter().zip(b).enumerate() {
                    if a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan() {
                        result.equal += 1;
                    } else if is_close(a, b) {
                        result.close += 1;
                    } else if !b.is_finite() {
                        result.not_finite += 1;
                    } else {
                        result.different += 1;
                        if result.examples.len() < EXAMPLES {
                            result.examples.push((target, at, lane, a, b));
                        }
                    }
                }
            }
        }
        result
    }
}

/// Whether two numbers differ by no more than the rounding of a few operations.
///
/// Nothing is close to infinity but itself.
pub fn is_close(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits()
        || a.is_finite()
            && b.is_finite()
            && (a - b).abs() <= 1e-5_f32.max(1e-4 * a.abs().max(b.abs()))
}

/// The start of a stage's source with its varyings.
fn struct_of<'a>(members: impl Iterator<Item = &'a (String, String)>) -> String {
    let mut source =
        String::from("#include <metal_stdlib>\nusing namespace metal;\nstruct Varyings {\n");
    for (_, member) in members {
        let _ = writeln!(source, "    {member}");
    }
    source.push_str("};\n");
    source
}

/// An MSL vertex stage that gives every varying numbers of its own.
fn feeding_vertex_stage(varyings: &Varyings) -> String {
    let mut source = varyings.returned();
    let _ = writeln!(
        source,
        "vertex Varyings {VS_ENTRY}(constant float4 *in [[buffer(0)]], uint id [[vertex_id]]) {{\n    \
         Varyings out;\n    in += id * 16;\n    out.position = in[0];\n    out.point_size = {PIXEL_SIZE}.0;\n    \
         out.fog_z = in[1].x;"
    );
    for (number, (name, _)) in varyings.0.iter().enumerate() {
        if !["position", "point_size", "fog_z"].contains(&name.as_str()) {
            let row = 1 + number % 15;
            let offset = number / 15;
            let _ = writeln!(source, "    out.{name} = in[{row}] + {offset}.25;");
        }
    }
    source.push_str("    return out;\n}\n");
    source
}

/// The colours of an MSL pixel stage that returns four vectors.
const OUT: &str = "struct Out { float4 a [[color(0)]]; float4 b [[color(1)]]; float4 c [[color(2)]]; \
                   float4 d [[color(3)]]; };\n";

/// An MSL pixel stage that shows every varying, four per column of a point.
pub fn showing_pixel_stage(varyings: &Varyings) -> String {
    let mut source = varyings.read();
    let _ = writeln!(
        source,
        "{OUT}fragment Out {PS_ENTRY}(Varyings in [[stage_in]]) {{\n    float4 all[{}] = {{}};",
        COLUMNS * COLORS
    );
    for (number, name) in varyings.shown().enumerate() {
        assert!(number < COLUMNS * COLORS, "too many varyings to show");
        let value = match name {
            "position" => "float4(in.position.zw, 0, 0)".to_owned(),
            "fog_z" => "float4(in.fog_z)".to_owned(),
            name => format!("in.{name}"),
        };
        let _ = writeln!(source, "    all[{number}] = {value};");
    }
    let _ = writeln!(
        source,
        "    uint first = uint(in.position.x) % {COLUMNS} * {COLORS};\n    return Out{{ all[first], \
         all[first + 1], all[first + 2], all[first + 3] }};\n}}"
    );
    source
}

/// What the rasterizer gives each pixel of the scene, by the names of the varyings.
///
/// `face` is one for a triangle that faces the camera and minus one for the
/// others, `spot` the place within a point.
pub struct Probe(BTreeMap<String, Vec<[f32; 4]>>);

impl Probe {
    /// Draw the scene of a pixel shader with a stage that shows its inputs.
    pub fn of(varyings: &Varyings, is_point: bool, inputs: &Inputs) -> Self {
        let special = if is_point { "spot" } else { "face" };
        let names: Vec<_> = varyings.shown().chain([special]).collect();
        let vertex = feeding_vertex_stage(varyings);
        let mut result = BTreeMap::new();
        for names in names.chunks(COLORS) {
            let value = |index: usize| match names.get(index).copied() {
                None => "0".to_owned(),
                Some("fog_z") => "float4(in.fog_z)".to_owned(),
                Some("spot") => "float4(spot, 0, 0)".to_owned(),
                Some("face") => "float4(face ? 1 : -1)".to_owned(),
                Some(name) => format!("in.{name}"),
            };
            let argument = if is_point {
                "float2 spot [[point_coord]]"
            } else {
                "bool face [[front_facing]]"
            };
            let mut source = varyings.read();
            let _ = writeln!(
                source,
                "{OUT}fragment Out {PS_ENTRY}(Varyings in [[stage_in]], {argument}) {{\n    return \
                 Out{{ {}, {}, {}, {} }};\n}}",
                value(0),
                value(1),
                value(2),
                value(3)
            );
            let call = pixel_call(is_point, VariantKey::DEFAULT, inputs);
            let targets = Targets {
                attributes: 0,
                colors: COLORS,
            };
            let shown = metal::draw(
                &Source::Msl(&vertex),
                &Source::Msl(&source),
                &targets,
                &call,
            );
            for (name, pixels) in names.iter().zip(shown) {
                result.insert((*name).to_owned(), pixels);
            }
        }
        Self(result)
    }

    /// The value of a varying at a pixel.
    pub fn get(&self, name: &str, at: usize) -> Option<[f32; 4]> {
        self.0.get(name).map(|pixels| pixels[at])
    }
}

/// Two triangles of opposite winding that cover the target, or one point that does.
fn cover(inputs: &Inputs, is_point: bool) -> Vec<f32> {
    let corners: &[[f32; 4]] = if is_point {
        &[[0.0, 0.0, 0.25, 1.0]]
    } else {
        &[
            [-1.0, -1.0, 0.1, 1.0],
            [-1.0, 1.0, 0.9, 2.0],
            [1.0, 1.0, 0.4, 0.5],
            [-1.0, -1.0, 0.2, 1.0],
            [1.0, -1.0, 0.8, 3.0],
            [1.0, 1.0, 0.3, 1.5],
        ]
    };
    let mut vertices = inputs.attributes[..corners.len() * VERTEX_FLOATS].to_vec();
    for (vertex, &[x, y, z, w]) in vertices.chunks_mut(VERTEX_FLOATS).zip(corners) {
        vertex[..4].copy_from_slice(&[x * w, y * w, z * w, w]);
    }
    vertices
}

/// The test texture for what a slot binds.
pub const fn image(kind: TextureType) -> Image {
    match kind {
        TextureType::TextureCube => Image::Cube,
        TextureType::Texture3D => Image::Volume,
        TextureType::Texture2D | TextureType::Unknown => Image::Varied,
    }
}

/// Draw a pixel shader and its twin under `variant`.
pub fn compare_pixel(
    emitter: &mut Emitter,
    program: &DxsoProgram,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Comparison, AirError> {
    compare_pixel_with(emitter, [program; 2], variant, inputs)
}

/// As [`compare_pixel`], with a twin made from the second shader.
///
/// It says the same as the first in instructions the MSL emitter has.
pub fn compare_pixel_with(
    emitter: &mut Emitter,
    [program, twin]: [&DxsoProgram; 2],
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Comparison, AirError> {
    let twin = PixelShader::Program(twin);
    compare_pixel_shader(
        emitter,
        [&PixelShader::Program(program), &twin],
        variant,
        inputs,
    )
}

/// As [`compare_pixel`], for a key of the fixed-function pipeline.
pub fn compare_fixed_pixel(
    emitter: &mut Emitter,
    key: &FfPsKey,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Comparison, AirError> {
    compare_pixel_shader(emitter, [&PixelShader::Fixed(key); 2], variant, inputs)
}

fn compare_pixel_shader(
    emitter: &mut Emitter,
    [shader, twin]: [&PixelShader<'_>; 2],
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Comparison, AirError> {
    let air = shader.air(emitter, variant)?;
    let msl = twin.msl(variant);
    let draw = |pixel: &Source<'_>, shader: &PixelShader<'_>| {
        draw_pixel_source(pixel, &shader.varyings(variant), variant, inputs)
    };
    let air = draw(&Source::Air(&air), shader);
    let msl = draw(&Source::Msl(&msl), twin);
    Ok(Comparison { air, msl })
}

/// The draw of a pixel shader under a variant.
fn pixel_call(is_point: bool, variant: VariantKey, inputs: &Inputs) -> Draw {
    let textures = (0..16).map(|slot| {
        if variant.depth_sampler_mask & (1 << slot) == 0 {
            match image(bound_sampler_type(variant, slot)) {
                Image::Varied => inputs.image,
                other => other,
            }
        } else {
            Image::Depth
        }
    });
    Draw {
        size: PIXEL_SIZE,
        vertex: vec![floats(0, &cover(inputs, is_point))],
        pixel: inputs.pixel_buffers(),
        textures: textures.collect(),
        points: is_point,
        tile: None,
    }
}

/// Draw one pixel stage that reads these varyings.
fn draw_pixel_source(
    pixel: &Source<'_>,
    varyings: &Varyings,
    variant: VariantKey,
    inputs: &Inputs,
) -> Pixels {
    let vertex = feeding_vertex_stage(varyings);
    let is_point = variant.flags.contains(VariantFlags::POINT_SPRITE);
    let targets = Targets {
        attributes: 0,
        colors: COLORS,
    };
    let call = pixel_call(is_point, variant, inputs);
    metal::draw(&Source::Msl(&vertex), pixel, &targets, &call)
}

/// Draw the AIR stage of a pixel shader alone.
pub fn draw_pixel(
    emitter: &mut Emitter,
    program: &DxsoProgram,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Pixels, AirError> {
    let shader = PixelShader::Program(program);
    let air = shader.air(emitter, variant)?;
    let varyings = shader.varyings(variant);
    Ok(draw_pixel_source(
        &Source::Air(&air),
        &varyings,
        variant,
        inputs,
    ))
}

/// Draw a vertex shader and its twin for a draw with these properties.
pub fn compare_vertex(
    emitter: &mut Emitter,
    program: &DxsoProgram,
    key: (u16, u8, VsSamplerKinds),
    inputs: &Inputs,
) -> Result<Comparison, AirError> {
    compare_vertex_shader(emitter, &VertexShader::Program(program, key), true, inputs)
}

/// As [`compare_vertex`], for any shader, and with the vertices as points or as triangles.
///
/// The depth of a triangle depends on every bit of its three positions.
pub fn compare_vertex_shader(
    emitter: &mut Emitter,
    shader: &VertexShader<'_>,
    is_point: bool,
    inputs: &Inputs,
) -> Result<Comparison, AirError> {
    let air = shader.air(emitter)?;
    let twin = shader.msl();
    let draw = |vertex: &Source<'_>| draw_vertices(vertex, shader, is_point, inputs);
    let air = draw(&Source::Air(&air));
    let msl = draw(&Source::Msl(&twin));
    Ok(Comparison { air, msl })
}

/// Draw the AIR stage of a vertex shader alone, with the vertices as points.
pub fn draw_vertex(
    emitter: &mut Emitter,
    shader: &VertexShader<'_>,
    inputs: &Inputs,
) -> Result<Pixels, AirError> {
    let air = shader.air(emitter)?;
    Ok(draw_vertices(&Source::Air(&air), shader, true, inputs))
}

/// The first texture coordinates a vertex shader returns for each vertex of [`Inputs::points`].
///
/// The outer list has one entry per coordinate.
pub fn coordinates(program: &DxsoProgram, inputs: &Inputs, count: usize) -> Vec<Vec<[f32; 4]>> {
    let shader = VertexShader::Program(program, (u16::MAX, 0, VsSamplerKinds::default()));
    let air = shader.air(&mut Emitter::new()).expect("AIR");
    coordinates_of(&Source::Air(&air), &shader.varyings(), inputs, count)
}

/// As [`coordinates`], for a vertex stage that returns `varyings` and samples nothing.
pub fn coordinates_of(
    vertex: &Source<'_>,
    varyings: &Varyings,
    inputs: &Inputs,
    count: usize,
) -> Vec<Vec<[f32; 4]>> {
    /// Points along each side of the target, and pixels along each side of a point.
    const SIDE: usize = 16;
    const SIZE: usize = POINT_FIELD / SIDE;
    let pixels = metal::draw(
        vertex,
        &Source::Msl(&showing_pixel_stage(varyings)),
        &showing_targets(u16::MAX.into()),
        &vertex_call(VsSamplerKinds::default(), true, inputs),
    );
    let shown: Vec<_> = varyings.shown().collect();
    let results = (0..count).map(|index| {
        let coordinate = format!("texcoord{index}");
        let at = shown.iter().position(|member| *member == coordinate);
        let at = at.expect("the shader returns the coordinate");
        let vertices = (0..SIDE * SIDE).map(|number| {
            // The first vertex is at the bottom left.
            let line = (SIDE - 1 - number / SIDE) * SIZE + SIZE / 2;
            pixels[at % COLORS][line * POINT_FIELD + number % SIDE * SIZE + at / COLORS]
        });
        vertices.collect()
    });
    results.collect()
}

/// Draw a vertex stage that returns the varyings of `shader`.
fn draw_vertices(
    vertex: &Source<'_>,
    shader: &VertexShader<'_>,
    points: bool,
    inputs: &Inputs,
) -> Pixels {
    let pixel = showing_pixel_stage(&shader.varyings());
    let call = vertex_call(shader.kinds().unwrap_or_default(), points, inputs);
    let targets = showing_targets(shader.attributes());
    metal::draw(vertex, &Source::Msl(&pixel), &targets, &call)
}

/// The draw of a vertex shader.
fn vertex_call(kinds: VsSamplerKinds, points: bool, inputs: &Inputs) -> Draw {
    Draw {
        size: POINT_FIELD,
        vertex: inputs.vertex_buffers(),
        pixel: Vec::new(),
        textures: (0..16).map(|slot| image(kinds.kind(slot))).collect(),
        points,
        tile: None,
    }
}

/// The targets that show the varyings of a vertex shader with some of the attributes.
const fn showing_targets(attributes: u32) -> Targets {
    Targets {
        attributes,
        colors: COLORS,
    }
}

/// What one vertex of a fixed-function key returns, by the names of the MSL twin.
///
/// Every vertex has the same attributes, so the draw shows one point.
pub struct Vertex {
    varyings: Vec<(String, [f32; 4])>,
    /// The column and the row of the first pixel of the point.
    pub place: [usize; 2],
    /// Width of the point in pixels; zero where a clip plane or the target cuts it off.
    pub size: usize,
}

impl Vertex {
    /// Run the AIR stage of a key.
    pub fn of(key: &FfVsKey, inputs: &Inputs) -> Self {
        let shader = VertexShader::Fixed(key);
        let pixels =
            draw_vertex(&mut Emitter::new(), &shader, inputs).expect("the key has a stage");
        let is_drawn = |at: &usize| pixels[0][*at].map(f32::to_bits) != [CLEAR.to_bits(); 4];
        let drawn: Vec<_> = (0..pixels[0].len()).filter(is_drawn).collect();
        let row = |at: Option<&usize>| at.map_or(0, |at| at / POINT_FIELD);
        let place = [
            drawn.first().map_or(0, |at| at % POINT_FIELD),
            row(drawn.first()),
        ];
        let size = if drawn.is_empty() {
            0
        } else {
            row(drawn.last()) + 1 - place[1]
        };
        let varyings = shader.varyings();
        let varyings = varyings.shown().enumerate().filter_map(|(number, name)| {
            let column = number / COLORS;
            let at = drawn.iter().find(|at| *at % COLUMNS == column)?;
            Some((name.to_owned(), pixels[number % COLORS][*at]))
        });
        Self {
            varyings: varyings.collect(),
            place,
            size,
        }
    }

    /// A varying; the position has only its last two lanes, first.
    pub fn get(&self, name: &str) -> [f32; 4] {
        let found = self.varyings.iter().find(|(member, _)| member == name);
        found.unwrap_or_else(|| panic!("no {name}")).1
    }
}

/// Draw a vertex and a pixel shader together, each from either compiler.
///
/// The results are AIR with AIR, AIR with MSL, MSL with AIR and MSL with MSL,
/// vertex stage first. Attribute 0 holds the corners of the target.
pub fn draw_pairs(
    emitter: &mut Emitter,
    vertex: &VertexShader<'_>,
    pixel: &PixelShader<'_>,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<[Pixels; 4], AirError> {
    let air_vertex = vertex.air(emitter)?;
    let air_pixel = pixel.air(emitter, variant)?;
    let msl_vertex = vertex.msl();
    let msl_pixel = pixel.msl(variant);
    let mut buffers = inputs.vertex_buffers();
    buffers[0] = floats(0, &cover(inputs, false));
    let call = Draw {
        size: PIXEL_SIZE,
        vertex: buffers,
        pixel: inputs.pixel_buffers(),
        textures: vec![Image::Varied; SLOTS],
        points: false,
        tile: None,
    };
    let targets = Targets {
        attributes: vertex.attributes(),
        colors: COLORS,
    };
    let vertices = [Source::Air(&air_vertex), Source::Msl(&msl_vertex)];
    let pixels = [Source::Air(&air_pixel), Source::Msl(&msl_pixel)];
    let pairs = [[0, 0], [0, 1], [1, 0], [1, 1]];
    Ok(
        pairs
            .map(|[vertex, pixel]| metal::draw(&vertices[vertex], &pixels[pixel], &targets, &call)),
    )
}
