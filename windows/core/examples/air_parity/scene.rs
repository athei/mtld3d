//! What a shader and its twin are drawn with, and how their pixels compare.
//!
//! The other stage is one MSL function made from the varyings the twin
//! declares, so an AIR shader also links with a stage of the other compiler.
//! The inputs are the same numbers on every run.

use std::fmt::Write;

use mtld3d_core::{
    dxso::{
        PS_ENTRY, TextureType, VS_ENTRY, VariantFlags, VariantKey, VsSamplerKinds,
        bound_sampler_type,
    },
    sampler_state::EXPLICIT_LOD_OPEN,
};
use mtld3d_shared::mtl::{
    PS_ALPHA_REF_SLOT, PS_BOOL_CONST_SLOT, PS_BUMP_ENV_SLOT, PS_DRAW_SLOT, PS_FLOAT_CONST_SLOT,
    PS_FOG_SLOT, PS_INT_CONST_SLOT, PS_LOD_BIAS_SLOT, PS_SUBTEXEL_SLOT, VS_BOOL_CONST_SLOT,
    VS_CONST_ROWS_SLOT, VS_DRAW_SLOT, VS_FLOAT_CONST_SLOT, VS_INT_CONST_SLOT, VS_LOD_SLOT,
    VS_POS_FIXUP_SLOT,
};

use super::metal::{Bound, CLEAR, Call, Image, VERTEX_BYTES, bytes};

/// Rows in front of the first constant, for a relative index below zero.
const LEAD: usize = 1024;
/// Rows from the first constant on.
const ROWS: usize = 2048;
/// Sampler slots of a stage.
const SLOTS: usize = 16;
/// Colour targets, all a D3D9 pixel shader can write.
pub const COLORS: usize = 4;
/// Vertices there are attributes for.
const POINTS: usize = 256;
/// Columns of a point, each of which shows other varyings.
const COLUMNS: usize = 8;
/// Width of the targets that show a vertex shader: a point per 8 pixels each way.
pub const POINT_FIELD: usize = 128;
/// Floats of a vertex.
const VERTEX_FLOATS: usize = VERTEX_BYTES / 4;

/// What [`feeding_vertex_stage`] adds to an attribute for a colour of the texture stages.
const COLOR_OFFSET: f32 = 1.25;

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

    /// As [`Random::operand`], but mostly zero or one.
    fn switch(&mut self) -> f32 {
        match self.next() % 8 {
            0..3 => 0.0,
            3..6 => 1.0,
            _ => self.operand(),
        }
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

/// What a shader reads besides its textures.
pub struct Inputs {
    /// The float constants, from [`LEAD`] rows below the first.
    constants: Vec<[f32; 4]>,
    ints: [[i32; 4]; SLOTS],
    bools: u32,
    alpha_reference: f32,
    /// The fog colour, then start, end, density and depth bias.
    fog: [[f32; 4]; 2],
    /// Per sampler of the pixel stage: bias, gradient scale, level bias, finest level.
    lod_bias: [[f32; 4]; SLOTS],
    /// Per sampler of the vertex stage: level bias, finest level.
    vertex_lod: [[f32; 2]; SLOTS],
    subtexel: [[f32; 2]; SLOTS],
    /// Size without an output, smallest and largest.
    point: [f32; 4],
    /// The factors a point size shrinks with by distance.
    point_scale: [f32; 4],
    inverse_view: [[f32; 4]; 4],
    clip: [[f32; 4]; 6],
    /// The attributes of a vertex shader, or what the varyings of a pixel shader come from.
    attributes: Vec<f32>,
    /// Per stage of model 1: the bump matrix, then luminance scale and offset.
    bump: [[f32; 4]; SLOTS],
}

impl Inputs {
    /// The inputs of a seed.
    ///
    /// Every float constant is multiplied by `constants` and every attribute
    /// by `attributes`. With an even seed most of both are zero or one, which
    /// is what shaders compare the switches among their constants with.
    pub fn new(seed: u64, constants: f32, attributes: f32) -> Self {
        let mut random = Random::new(seed);
        let draw = if seed.is_multiple_of(2) {
            Random::switch
        } else {
            Random::operand
        };
        Self {
            constants: (0..LEAD + ROWS)
                .map(|_| std::array::from_fn(|_| draw(&mut random) * constants))
                .collect(),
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
            point: [11.0, 8.0, 16.0, 0.0],
            clip: std::array::from_fn(|_| random.row()),
            attributes: (0..POINTS * VERTEX_FLOATS)
                .map(|_| draw(&mut random) * attributes)
                .collect(),
            bump: std::array::from_fn(|_| random.row()),
            point_scale: [
                random.between(0.1, 1.0),
                random.between(0.0, 1.0),
                random.between(0.0, 1.0),
                0.0,
            ],
            inverse_view: std::array::from_fn(|_| random.row()),
        }
    }

    /// Give the attributes and the lights the ranges they have in a fixed-function draw.
    ///
    /// Colours lie between zero and one and a matrix index is no small number.
    /// The MSL emitter lets a colour outside that range through, which
    /// D3D9 does not. The falloff of a spot light is above zero, as the
    /// renderer uploads it.
    pub fn fit_vertex_format(&mut self) {
        const COLORS: std::ops::Range<usize> = 8..16;
        const INDICES: std::ops::Range<usize> = 52..56;
        /// The first row with a falloff, in its last lane, and the rows of a light.
        const FALLOFF: usize = LEAD + 16;
        const LIGHT: usize = 6;
        const LIGHTS: usize = 8;
        for row in self.constants[FALLOFF..]
            .iter_mut()
            .step_by(LIGHT)
            .take(LIGHTS)
        {
            row[3] = row[3].max(1e-6);
        }
        for vertex in self.attributes.chunks_mut(VERTEX_FLOATS) {
            for color in &mut vertex[COLORS] {
                *color = color.abs().fract();
            }
            for index in &mut vertex[INDICES] {
                *index = (index.abs() * 20.0).round();
            }
        }
    }

    /// Give the constants and the colours the range they have in the texture stages.
    ///
    /// Both lie between zero and one there: the constants are packed colours,
    /// and every vertex stage in front limits its colours.
    pub fn fit_texture_stages(&mut self) {
        const COLORS: std::ops::Range<usize> = 16..24;
        for constant in self.constants.as_flattened_mut() {
            *constant = constant.abs().fract();
        }
        for vertex in self.attributes.chunks_mut(VERTEX_FLOATS) {
            for color in &mut vertex[COLORS] {
                *color = color.abs().fract() - COLOR_OFFSET;
            }
        }
    }

    fn constants(&self, slot: u32) -> Bound {
        Bound {
            offset: LEAD * 16,
            ..floats(slot, self.constants.as_flattened())
        }
    }

    fn ints(&self, slot: u32) -> Bound {
        let ints = self.ints.as_flattened().iter();
        Bound {
            bytes: ints.flat_map(|int| int.to_le_bytes()).collect(),
            ..floats(slot, &[])
        }
    }

    fn bools(&self, slot: u32) -> Bound {
        Bound {
            bytes: self.bools.to_le_bytes().to_vec(),
            ..floats(slot, &[])
        }
    }

    /// How many rows of the vertex constants a relative index reaches: all of them.
    fn rows(slot: u32) -> Bound {
        let rows = u32::try_from(ROWS).expect("a small number");
        Bound {
            bytes: rows.to_le_bytes().to_vec(),
            ..floats(slot, &[])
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
            floats(PS_DRAW_SLOT, &[1.5, 2.25, 0.0, 0.0]),
        ]
    }

    /// The buffers of a vertex shader, for `vertices` vertices that each come `times` in a row.
    fn vertex_buffers(&self, vertices: usize, times: usize) -> Vec<Bound> {
        let mut draw = self.point.to_vec();
        draw.extend(self.point_scale);
        draw.extend(self.inverse_view.as_flattened());
        draw.extend(self.clip.as_flattened());
        let mut attributes = Vec::new();
        for vertex in self.attributes.chunks(VERTEX_FLOATS).cycle().take(vertices) {
            attributes.extend(vertex.repeat(times));
        }
        vec![
            floats(0, &attributes),
            self.constants(VS_FLOAT_CONST_SLOT),
            self.ints(VS_INT_CONST_SLOT),
            self.bools(VS_BOOL_CONST_SLOT),
            Self::rows(VS_CONST_ROWS_SLOT),
            floats(VS_LOD_SLOT, self.vertex_lod.as_flattened()),
            floats(VS_POS_FIXUP_SLOT, &[0.01, -0.02, 1.0, 1.25, 0.03]),
            floats(VS_DRAW_SLOT, &draw),
        ]
    }

    /// Two triangles of opposite winding that cover the target, or one point.
    fn cover(&self, is_point: bool) -> Vec<f32> {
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
        let mut vertices = self.attributes[..corners.len() * VERTEX_FLOATS].to_vec();
        for (vertex, &[x, y, z, w]) in vertices.chunks_mut(VERTEX_FLOATS).zip(corners) {
            vertex[..4].copy_from_slice(&[x * w, y * w, z * w, w]);
        }
        vertices
    }

    /// A draw that covers targets of `size` with a pixel shader.
    pub fn pixel_call(&self, variant: VariantKey, size: usize) -> Call {
        let is_points = is_point_sprite(variant);
        Call {
            size,
            viewport: super::stats::count(size),
            vertex: vec![floats(0, &self.cover(is_points))],
            pixel: self.pixel_buffers(),
            textures: (0..16)
                .map(|slot| {
                    if variant.depth_sampler_mask & (1 << slot) == 0 {
                        image(bound_sampler_type(variant, slot))
                    } else {
                        Image::Depth
                    }
                })
                .collect(),
            is_points,
        }
    }

    /// A draw of [`POINTS`] points that shows a vertex shader in a [`POINT_FIELD`].
    pub fn point_call(&self, kinds: VsSamplerKinds) -> Call {
        Call {
            is_points: true,
            vertex: self.vertex_buffers(POINTS, 1),
            ..self.vertex_call(kinds, POINT_FIELD, 0)
        }
    }

    /// A draw of triangles whose corners are one point, which the GPU drops after the shader.
    pub fn vertex_call(&self, kinds: VsSamplerKinds, size: usize, triangles: usize) -> Call {
        Call {
            size,
            viewport: super::stats::count(size),
            vertex: self.vertex_buffers(triangles, 3),
            pixel: Vec::new(),
            textures: (0..16).map(|slot| image(kinds.kind(slot))).collect(),
            is_points: false,
        }
    }
}

pub const fn is_point_sprite(variant: VariantKey) -> bool {
    variant.flags.contains(VariantFlags::POINT_SPRITE)
}

fn floats(slot: u32, values: &[f32]) -> Bound {
    Bound {
        slot: usize::try_from(slot).expect("a slot"),
        bytes: bytes(values),
        offset: 0,
    }
}

/// The test texture for what a slot binds.
const fn image(kind: TextureType) -> Image {
    match kind {
        TextureType::TextureCube => Image::Cube,
        TextureType::Texture3D => Image::Volume,
        TextureType::Texture2D | TextureType::Unknown => Image::Flat,
    }
}

/// How many numbers of a shader and its twin agree.
#[derive(Default)]
pub struct Agreement {
    /// Pixels either shader wrote.
    pub drawn: usize,
    /// The same bits, or no number in both.
    pub equal: usize,
    /// Apart by less than the rounding of a few operations.
    pub close: usize,
    /// Apart, and equal or close once the AIR shader leaves an overflow infinite.
    ///
    /// D3D9 leaves the value of such a power open, and the finite one is chosen.
    pub bounded: usize,
    /// Not finite in the twin, and another value in the AIR shader.
    ///
    /// The largest number counts too: it is what a varying that is no number
    /// becomes between the stages.
    pub not_finite: usize,
    pub different: usize,
    /// Pixels that show the position of a vertex and differ in a bit of its depth or w.
    pub positions: usize,
    /// The first number that differs, in the AIR shader and in the twin.
    pub example: Option<[f32; 2]>,
}

impl Agreement {
    /// Add the targets of one more draw of both shaders.
    ///
    /// `infinite` is the AIR shader with infinite powers.
    pub fn add(&mut self, air: &[Vec<f32>], msl: &[Vec<f32>], infinite: &[Vec<f32>]) {
        let is_drawn = |pixel: &[f32]| pixel.iter().any(|lane| lane.to_bits() != CLEAR.to_bits());
        let first = air[0].chunks(4).zip(msl[0].chunks(4));
        self.drawn += first.filter(|(a, b)| is_drawn(a) || is_drawn(b)).count();
        let infinite = infinite.iter().flatten();
        let both = air.iter().flatten().zip(msl.iter().flatten());
        for ((&a, &b), &infinite) in both.zip(infinite) {
            if is_equal(a, b) {
                self.equal += 1;
            } else if is_close(a, b) {
                self.close += 1;
            } else if is_equal(infinite, b) || is_close(infinite, b) {
                self.bounded += 1;
            } else if !b.is_finite() || b.to_bits() == f32::MAX.to_bits() {
                self.not_finite += 1;
            } else {
                self.different += 1;
                self.example.get_or_insert([a, b]);
            }
        }
    }

    /// Count the pixels of a point draw whose positions differ in a bit.
    ///
    /// Depth passes can mix the two languages, so the position has to be the same.
    pub fn add_positions(&mut self, air: &[f32], msl: &[f32]) {
        let pixels = air.chunks(4).zip(msl.chunks(4)).step_by(COLUMNS);
        let differs = |a: &[f32], b: &[f32]| a.iter().zip(b).any(|(&a, &b)| !is_equal(a, b));
        self.positions += pixels.filter(|(a, b)| differs(a, b)).count();
    }
}

/// Whether two numbers have the same bits, or are both no number.
const fn is_equal(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()
}

/// Whether two numbers are within 1e-5, or within 1e-4 of the larger one.
///
/// Nothing is close to infinity.
fn is_close(a: f32, b: f32) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-5_f32.max(1e-4 * a.abs().max(b.abs()))
}

/// The member declarations of the varyings in an MSL source, name first.
fn varyings(source: &str) -> Vec<(&str, &str)> {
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
///
/// Its points are as wide as the target of `size`, up to what Metal draws.
pub fn feeding_vertex_stage(twin: &str, size: usize) -> String {
    vertex_stage(twin, size, |number| {
        format!("in[{}] + {}.25", 1 + number % 15, number / 15)
    })
}

/// An MSL vertex stage that gives every varying of `twin` its position.
pub fn plain_vertex_stage(twin: &str) -> String {
    vertex_stage(twin, 1, |_| "in[0]".to_owned())
}

/// A vertex stage with the varyings of `twin`; `value` has the number of the varying.
fn vertex_stage(twin: &str, size: usize, value: impl Fn(usize) -> String) -> String {
    let mut source = String::from(HEADER);
    let members = varyings(twin);
    for (_, member) in &members {
        let _ = writeln!(source, "    {member}");
    }
    let _ = writeln!(
        source,
        "}};\nvertex Varyings {VS_ENTRY}(constant float4 *in [[buffer(0)]], uint id [[vertex_id]]) {{\n    \
         Varyings out;\n    in += id * 16;\n    out.position = in[0];\n    out.point_size = {}.0;\n    \
         out.fog_z = in[1].x;",
        size.min(511)
    );
    for (number, (name, _)) in members.iter().enumerate() {
        if !["position", "point_size", "fog_z"].contains(name) {
            let _ = writeln!(source, "    out.{name} = {};", value(number));
        }
    }
    source.push_str("    return out;\n}\n");
    source
}

/// An MSL pixel stage that shows every varying of `twin`, four per column of a point.
pub fn showing_pixel_stage(twin: &str) -> String {
    let members = varyings(twin);
    let members = members.iter().filter(|(name, _)| *name != "point_size");
    let mut source = String::from(HEADER);
    for (_, member) in members.clone() {
        let _ = writeln!(source, "    {member}");
    }
    let _ = writeln!(
        source,
        "}};\nstruct Out {{ float4 a [[color(0)]]; float4 b [[color(1)]]; float4 c [[color(2)]]; \
         float4 d [[color(3)]]; }};\nfragment Out {PS_ENTRY}(Varyings in [[stage_in]]) {{\n    \
         float4 all[{}] = {{}};",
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

/// A pixel stage that reads nothing and writes `colors` constant colours.
pub fn plain_pixel_stage(colors: usize) -> String {
    let mut source =
        String::from("#include <metal_stdlib>\nusing namespace metal;\nstruct Out {\n");
    for color in 0..colors {
        let _ = writeln!(source, "    float4 c{color} [[color({color})]];");
    }
    let values = vec!["float4(0.01)"; colors].join(", ");
    let _ = writeln!(
        source,
        "}};\nfragment Out {PS_ENTRY}() {{ return Out{{ {values} }}; }}"
    );
    source
}

/// The start of every generated stage, up to the members of its varyings.
const HEADER: &str = "#include <metal_stdlib>\nusing namespace metal;\nstruct Varyings {\n";
