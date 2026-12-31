//! Draws a shader and its MSL twin with the same inputs and compares the pixels.
//!
//! The other stage of both draws is one MSL function made from the varyings
//! the twin declares, so a shader also has to link with a stage it does not
//! share a compiler with. A pixel shader gets varyings that change over two
//! triangles, one of each winding. A vertex shader runs once per point: the
//! pixels of a point show everything the shader returned for it.

use std::fmt::Write;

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
        DxsoProgram, FfPsKey, FfVsKey, PS_ENTRY, TextureType, VS_ENTRY, VariantFlags, VariantKey,
        VsSamplerKinds,
        air::{AirError, Emitter},
        bound_sampler_type, emit_ps_ff, emit_ps_programmable, emit_vs_ff,
        emit_vs_programmable_with,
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
const COLORS: usize = 4;
/// Width of the targets of a pixel shader.
const PIXEL_SIZE: usize = 16;
/// Width of the targets of a vertex shader.
pub const POINT_FIELD: usize = 128;
/// Vertices a vertex shader runs for.
const POINTS: usize = 256;
/// Columns of a point, each of which shows other varyings.
const COLUMNS: usize = 8;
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
            Self::Fixed(key) => {
                differences::change_vertices(&emit_vs_ff(key), key.far_reflection())
            }
        }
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

/// A generator of the same numbers on every run.
pub struct Random(u64);

impl Random {
    pub const fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u16 {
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
    fn between(&mut self, low: f32, high: f32) -> f32 {
        (f32::from(self.next()) / 65536.0).mul_add(high - low, low)
    }

    /// Mostly a number from -2 to 2, now and then one that shaders test for.
    fn operand(&mut self) -> f32 {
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

    fn pixel_buffers(&self) -> Vec<Bound> {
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

    fn vertex_buffers(&self) -> Vec<Bound> {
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

fn floats(slot: u32, values: &[f32]) -> Bound {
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

/// The vertex attributes an MSL source declares, which are the ones its draws feed.
fn attributes(source: &str) -> u32 {
    let numbers = source.split("[[attribute(").skip(1);
    let numbers = numbers.map(|rest| rest.split(')').next().expect("a number"));
    numbers.fold(0, |mask, number| {
        mask | 1 << number.parse::<u32>().expect("a number")
    })
}

/// The member declarations of the varyings in an MSL source, name first.
pub fn varyings(source: &str) -> Vec<(&str, &str)> {
    let start = source.find("struct Varyings {").expect("the varyings");
    let body = &source[start..];
    let body = &body[..body.find("};").expect("the end of the struct")];
    let members = body.lines().skip(1).map(str::trim);
    members
        .filter(|member| !member.contains("clip_distance"))
        .map(|member| {
            let name = member.split([' ', ';']).nth(1).expect("a name");
            (name, member)
        })
        .collect()
}

/// An MSL vertex stage that gives every varying of `twin` numbers of its own.
fn feeding_vertex_stage(twin: &str) -> String {
    let mut source =
        String::from("#include <metal_stdlib>\nusing namespace metal;\nstruct Varyings {\n");
    let members = varyings(twin);
    for (_, member) in &members {
        let _ = writeln!(source, "    {member}");
    }
    let _ = writeln!(
        source,
        "}};\nvertex Varyings {VS_ENTRY}(constant float4 *in [[buffer(0)]], uint id [[vertex_id]]) {{\n    \
         Varyings out;\n    in += id * 16;\n    out.position = in[0];\n    out.point_size = {PIXEL_SIZE}.0;\n    \
         out.fog_z = in[1].x;"
    );
    for (number, (name, _)) in members.iter().enumerate() {
        if !["position", "point_size", "fog_z"].contains(name) {
            let row = 1 + number % 15;
            let offset = number / 15;
            let _ = writeln!(source, "    out.{name} = in[{row}] + {offset}.25;");
        }
    }
    source.push_str("    return out;\n}\n");
    source
}

/// An MSL pixel stage that shows every varying of `twin`, four per column of a point.
fn showing_pixel_stage(twin: &str) -> String {
    let members = varyings(twin);
    let members = members.iter().filter(|(name, _)| *name != "point_size");
    let mut source =
        String::from("#include <metal_stdlib>\nusing namespace metal;\nstruct Varyings {\n");
    for (_, member) in members.clone() {
        let _ = writeln!(source, "    {member}");
    }
    let _ = writeln!(
        source,
        "}};\nstruct Colors {{ float4 c[4]; }};\nstruct Out {{ float4 a [[color(0)]]; float4 b \
         [[color(1)]]; float4 c [[color(2)]]; float4 d [[color(3)]]; }};\nfragment Out \
         {PS_ENTRY}(Varyings in [[stage_in]]) {{\n    float4 all[{}] = {{}};",
        COLUMNS * COLORS
    );
    for (number, (name, _)) in members.enumerate() {
        assert!(number < COLUMNS * COLORS, "too many varyings to show");
        let value = match *name {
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
const fn image(kind: TextureType) -> Image {
    match kind {
        TextureType::TextureCube => Image::Cube,
        TextureType::Texture3D => Image::Volume,
        TextureType::Texture2D | TextureType::Unknown => Image::Varied,
    }
}

/// Draw a pixel shader and its twin under `variant`.
///
/// `None` without a Metal device.
pub fn compare_pixel(
    emitter: &mut Emitter,
    program: &DxsoProgram,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Option<Comparison>, AirError> {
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
) -> Result<Option<Comparison>, AirError> {
    let air = PixelShader::Program(program).air(emitter, variant)?;
    let twin = PixelShader::Program(twin).msl(variant);
    Ok(compare_pixel_sources(&air, &twin, variant, inputs))
}

/// As [`compare_pixel`], for a key of the fixed-function pipeline.
pub fn compare_fixed_pixel(
    emitter: &mut Emitter,
    key: &FfPsKey,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Option<Comparison>, AirError> {
    let shader = PixelShader::Fixed(key);
    let air = shader.air(emitter, variant)?;
    let twin = shader.msl(variant);
    Ok(compare_pixel_sources(&air, &twin, variant, inputs))
}

/// An MSL vertex stage whose varyings are one in the lane of the corner's number and in the last.
fn primary_vertex_stage(twin: &str) -> String {
    let mut source =
        String::from("#include <metal_stdlib>\nusing namespace metal;\nstruct Varyings {\n");
    let members = varyings(twin);
    for (_, member) in &members {
        let _ = writeln!(source, "    {member}");
    }
    let _ = writeln!(
        source,
        "}};\nvertex Varyings {VS_ENTRY}(constant float4 *in [[buffer(0)]], uint id [[vertex_id]]) {{\n    \
         Varyings out;\n    out.position = in[id * 16];\n    out.point_size = 1.0;\n    out.fog_z = 0.0;"
    );
    for (name, _) in &members {
        if !["position", "point_size", "fog_z"].contains(name) {
            let _ = writeln!(
                source,
                "    out.{name} = float4(id % 3 == 0, id % 3 == 1, id % 3 == 2, id % 3 == 0);"
            );
        }
    }
    source.push_str("    return out;\n}\n");
    source
}

/// A pixel of a triangle drawn with several samples.
pub struct Pixel {
    /// The share each corner has in the centre, below zero for a centre the triangle misses.
    pub center: [f32; 3],
    /// What the samples the triangle covers have; a pixel has at least one.
    pub samples: Vec<[f32; 4]>,
}

/// Draw a triangle whose corners have a primary colour each in every varying.
///
/// The fourth lane of a varying is as the first.
///
/// `None` without a Metal device.
pub fn draw_primaries(
    emitter: &mut Emitter,
    shader: &PixelShader<'_>,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Option<Vec<Pixel>>, AirError> {
    const CORNERS: [[f32; 2]; 3] = [[-0.95, -0.9], [0.9, 0.97], [0.2, -0.3]];
    const W: f32 = 1.0;
    let area = |[a, b, c]: [[f32; 2]; 3]| {
        (b[0] - a[0]).mul_add(c[1] - a[1], -((c[0] - a[0]) * (b[1] - a[1])))
    };
    let air = shader.air(emitter, variant)?;
    let vertex = primary_vertex_stage(&shader.msl(variant));
    let corners = CORNERS.map(|[x, y]| [x, y, 0.5, W]);
    let count = metal::SAMPLES;
    let Some(drawn) = draw_corners(&vertex, &Source::Air(&air), count, &corners, inputs) else {
        return Ok(None);
    };
    let sides = (0..PIXEL_SIZE * PIXEL_SIZE).map(|at| [at % PIXEL_SIZE, at / PIXEL_SIZE]);
    let pixels = sides.zip(drawn.chunks(count));
    let pixels = pixels.map(|([x, y], samples)| {
        let place = |at: usize| {
            let at = u8::try_from(at).expect("a small target");
            f32::from(at).mul_add(0.125, -0.9375)
        };
        let center = [0, 1, 2].map(|corner| {
            let mut corners = CORNERS;
            corners[corner] = [place(x), -place(y)];
            area(corners) / area(CORNERS)
        });
        let samples = samples.iter().filter(|sample| sample[0] > CLEAR);
        Pixel {
            center,
            samples: samples.copied().collect(),
        }
    });
    Ok(Some(
        pixels.filter(|pixel| !pixel.samples.is_empty()).collect(),
    ))
}

/// The samples of the first target after a draw of triangles with these corners.
fn draw_corners(
    vertex: &str,
    pixel: &Source<'_>,
    count: usize,
    corners: &[[f32; 4]],
    inputs: &Inputs,
) -> Option<Vec<[f32; 4]>> {
    let mut vertices = vec![0.0; corners.len() * VERTEX_FLOATS];
    for (vertex, corner) in vertices.chunks_mut(VERTEX_FLOATS).zip(corners) {
        vertex[..4].copy_from_slice(corner);
    }
    let call = Draw {
        size: PIXEL_SIZE,
        vertex: vec![floats(0, &vertices)],
        pixel: inputs.pixel_buffers(),
        textures: vec![Image::Varied; SLOTS],
        points: false,
    };
    let targets = Targets {
        attributes: 0,
        colors: 1,
    };
    let drawn = metal::draw_samples(&Source::Msl(vertex), pixel, &targets, count, &call)?;
    drawn.into_iter().next()
}

/// The samples a shader and a twin of it draw, with the varyings in `covered` at the centroid.
///
/// The twin has Metal find that place, with `[[centroid_perspective]]`. The
/// triangles are large, about a pixel wide and smaller, and seen in
/// perspective. `count` is the number of samples per pixel.
pub fn draw_centroids(
    emitter: &mut Emitter,
    [program, twin]: [&DxsoProgram; 2],
    covered: &[&str],
    (variant, count): (VariantKey, usize),
) -> Result<Option<[Vec<[f32; 4]>; 2]>, AirError> {
    let inputs = Inputs::new(1);
    let mut random = Random::new(9);
    let mut corners = Vec::new();
    for (triangles, size) in [(3, 1.5), (60, 0.2), (400, 0.04)] {
        for _ in 0..triangles {
            let [x, y] = [0; 2].map(|_| random.between(-1.0, 1.0));
            corners.extend([0; 3].map(|_| {
                let w = random.between(0.5, 4.0);
                let [x, y] = [x, y].map(|at| (at + random.between(-size, size)) * w);
                [x, y, 0.5 * w, w]
            }));
        }
    }
    let air = PixelShader::Program(program).air(emitter, variant)?;
    let mut twin = PixelShader::Program(twin).msl(variant);
    let vertex = primary_vertex_stage(&twin);
    for name in covered {
        let member = format!("float4 {name};");
        assert!(twin.contains(&member), "{name} is no varying of the twin");
        twin = twin.replace(&member, &format!("float4 {name} [[centroid_perspective]];"));
    }
    let [Some(air), Some(twin)] = [Source::Air(&air), Source::Msl(&twin)]
        .map(|pixel| draw_corners(&vertex, &pixel, count, &corners, &inputs))
    else {
        return Ok(None);
    };
    Ok(Some([air, twin]))
}

fn compare_pixel_sources(
    air: &[u8],
    twin: &str,
    variant: VariantKey,
    inputs: &Inputs,
) -> Option<Comparison> {
    let vertex = feeding_vertex_stage(twin);
    let is_point = variant.flags.contains(VariantFlags::POINT_SPRITE);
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
    let call = Draw {
        size: PIXEL_SIZE,
        vertex: vec![floats(0, &cover(inputs, is_point))],
        pixel: inputs.pixel_buffers(),
        textures: textures.collect(),
        points: is_point,
    };
    let targets = Targets {
        attributes: 0,
        colors: COLORS,
    };
    let draw = |pixel: &Source<'_>| metal::draw(&Source::Msl(&vertex), pixel, &targets, &call);
    let air = draw(&Source::Air(air));
    let msl = draw(&Source::Msl(twin));
    air.zip(msl).map(|(air, msl)| Comparison { air, msl })
}

/// Draw a vertex shader and its twin for a draw with these properties.
///
/// `None` without a Metal device.
pub fn compare_vertex(
    emitter: &mut Emitter,
    program: &DxsoProgram,
    key: (u16, u8, VsSamplerKinds),
    inputs: &Inputs,
) -> Result<Option<Comparison>, AirError> {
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
) -> Result<Option<Comparison>, AirError> {
    let air = shader.air(emitter)?;
    let twin = shader.msl();
    let kinds = shader.kinds().unwrap_or_default();
    let draw = |vertex: &Source<'_>| draw_vertices(vertex, &twin, kinds, is_point, inputs);
    let air = draw(&Source::Air(&air));
    let msl = draw(&Source::Msl(&twin));
    Ok(air.zip(msl).map(|(air, msl)| Comparison { air, msl }))
}

/// Draw a vertex stage that returns the varyings of `twin`.
///
/// `None` without a Metal device.
pub fn draw_vertex(
    vertex: &Source<'_>,
    twin: &str,
    kinds: VsSamplerKinds,
    inputs: &Inputs,
) -> Option<Pixels> {
    draw_vertices(vertex, twin, kinds, true, inputs)
}

/// The first texture coordinates a vertex shader returns for each vertex of [`Inputs::points`].
///
/// The outer list has one entry per coordinate. `None` without a Metal device.
pub fn coordinates(
    program: &DxsoProgram,
    inputs: &Inputs,
    count: usize,
) -> Option<Vec<Vec<[f32; 4]>>> {
    let kinds = VsSamplerKinds::default();
    let mut emitter = Emitter::new();
    let module = emitter.vertex(program, u16::MAX, 0, kinds).expect("AIR");
    let twin = emit_vs_programmable_with(program, u16::MAX, 0, kinds).expect("MSL");
    coordinates_of(&Source::Air(module.bytes()), &twin, inputs, count)
}

/// As [`coordinates`], for a vertex stage that returns the varyings of `twin`.
pub fn coordinates_of(
    vertex: &Source<'_>,
    twin: &str,
    inputs: &Inputs,
    count: usize,
) -> Option<Vec<Vec<[f32; 4]>>> {
    /// Points along each side of the target, and pixels along each side of a point.
    const SIDE: usize = 16;
    const SIZE: usize = POINT_FIELD / SIDE;
    let pixels = draw_vertex(vertex, twin, VsSamplerKinds::default(), inputs)?;
    let members = varyings(twin);
    let shown = members.iter().filter(|(member, _)| *member != "point_size");
    let shown: Vec<_> = shown.map(|(member, _)| *member).collect();
    let results = (0..count).map(|index| {
        let coordinate = format!("texcoord{index}");
        let at = shown.iter().position(|member| *member == coordinate);
        let at = at.expect("the twin returns the coordinate");
        let vertices = (0..SIDE * SIDE).map(|number| {
            // The first vertex is at the bottom left.
            let line = (SIDE - 1 - number / SIDE) * SIZE + SIZE / 2;
            pixels[at % COLORS][line * POINT_FIELD + number % SIDE * SIZE + at / COLORS]
        });
        vertices.collect()
    });
    Some(results.collect())
}

fn draw_vertices(
    vertex: &Source<'_>,
    twin: &str,
    kinds: VsSamplerKinds,
    points: bool,
    inputs: &Inputs,
) -> Option<Pixels> {
    let pixel = showing_pixel_stage(twin);
    let call = Draw {
        size: POINT_FIELD,
        vertex: inputs.vertex_buffers(),
        pixel: Vec::new(),
        textures: (0..16).map(|slot| image(kinds.kind(slot))).collect(),
        points,
    };
    let targets = Targets {
        attributes: attributes(twin),
        colors: COLORS,
    };
    metal::draw(vertex, &Source::Msl(&pixel), &targets, &call)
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
    /// Run the AIR stage of a key; `None` without a Metal device.
    pub fn of(key: &FfVsKey, inputs: &Inputs) -> Option<Self> {
        let shader = VertexShader::Fixed(key);
        let air = shader
            .air(&mut Emitter::new())
            .expect("the key has a stage");
        let twin = shader.msl();
        let pixels = draw_vertex(&Source::Air(&air), &twin, VsSamplerKinds::default(), inputs)?;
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
        let names = varyings(&twin).into_iter().map(|(name, _)| name);
        let names = names.filter(|name| *name != "point_size").enumerate();
        let varyings = names.filter_map(|(number, name)| {
            let column = number / COLORS;
            let at = drawn.iter().find(|at| *at % COLUMNS == column)?;
            Some((name.to_owned(), pixels[number % COLORS][*at]))
        });
        Some(Self {
            varyings: varyings.collect(),
            place,
            size,
        })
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
) -> Result<Option<[Pixels; 4]>, AirError> {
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
    };
    let targets = Targets {
        attributes: attributes(&msl_vertex),
        colors: COLORS,
    };
    let vertices = [Source::Air(&air_vertex), Source::Msl(&msl_vertex)];
    let pixels = [Source::Air(&air_pixel), Source::Msl(&msl_pixel)];
    let mut results = Vec::new();
    for vertex in &vertices {
        for pixel in &pixels {
            results.extend(metal::draw(vertex, pixel, &targets, &call));
        }
    }
    Ok(results.try_into().ok())
}
