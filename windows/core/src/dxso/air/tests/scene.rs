//! Draws a shader and its MSL twin with the same inputs and compares the pixels.
//!
//! The other stage of both draws is one MSL function made from the varyings
//! the shader has, so a shader also has to link with a stage it does not
//! share a compiler with. A pixel shader gets varyings that change over two
//! triangles, one of each winding. A vertex shader runs once per point: the
//! pixels of a point show everything the shader returned for it.

use std::collections::BTreeMap;

use mtld3d_types::MAX_VERTEX_SHADER_CONST;

use super::image::{CLEAR, Image, VERTEX_BYTES, attribute_floats};
use crate::{
    dxso::{
        DeclUsage, Declaration, DxsoProgram, FfPsKey, FfVsKey, MAX_LINKED_INPUTS, RegKind,
        ShaderType, TextureType, VariantFlags, VariantKey, VsSamplerKinds,
        air::{AirError, Emitter},
        link::{Semantic, passthrough_extras},
    },
    sampler_state::EXPLICIT_LOD_OPEN,
};

#[cfg(windows)]
#[path = "scene/direct3d.rs"]
mod draws;
#[cfg(target_os = "macos")]
#[path = "scene/metal.rs"]
mod draws;

#[cfg(windows)]
pub use draws::{Devices, Draw, draw_pixel_in_hardware, eight_bits};
pub use draws::{
    IS_MICROSOFT, compare_pixel, compare_pixel_with, compare_vertex, coordinates, draw_pixel,
    draw_vertex, drawable_key, drawable_variant, limits_depth, refused,
};
#[cfg(target_os = "macos")]
pub use draws::{
    Pixel, Vertex, compare_fixed_pixel, compare_vertex_shader, coordinates_of, draw_centroids,
    draw_pairs, draw_pixel as draw_pixel_in_hardware, draw_primaries, floats, showing_pixel_stage,
};

/// The number in a lane the devices of a draw do not agree on, or do not show.
///
/// It is a NaN no shader makes.
pub const APART: f32 = f32::from_bits(0x7FC0_DEAD);

/// Whether a lane holds [`APART`].
pub const fn is_apart(lane: f32) -> bool {
    lane.to_bits() == APART.to_bits()
}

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
    /// How many of them a vertex shader has, those of a hardware device or more.
    ///
    /// A relative index past them finds zero.
    pub rows: u32,
    pub ints: [[i32; 4]; SLOTS],
    pub bools: u32,
    /// What the alpha test compares with, a value of eight bits as in D3D9.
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
            rows: MAX_VERTEX_SHADER_CONST,
            ints: std::array::from_fn(|_| {
                std::array::from_fn(|_| i32::from(random.next() % 16) - 8)
            }),
            bools: random.next().into(),
            alpha_reference: (random.between(0.2, 0.8) * 255.0).round() / 255.0,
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

    /// Set a float constant; one past the buffer makes it larger.
    pub fn set(&mut self, index: usize, value: [f32; 4]) {
        let row = LEAD + index;
        if row >= self.constants.len() {
            self.constants.resize(row + 1, [0.0; 4]);
        }
        self.constants[row] = value;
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
/// Nothing is close to infinity but itself, and everything to [`APART`].
pub fn is_close(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits()
        || is_apart(a)
        || is_apart(b)
        || a.is_finite()
            && b.is_finite()
            && (a - b).abs() <= 1e-5_f32.max(1e-4 * a.abs().max(b.abs()))
}

/// What the rasterizer gives each pixel of the scene, by the names of the varyings.
///
/// `face` is one for a triangle that faces the camera and minus one for the
/// others, `spot` the place within a point.
pub struct Probe(BTreeMap<String, Vec<[f32; 4]>>);

impl Probe {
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
