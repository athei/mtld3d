//! The draws of the scenes on Metal, by AIR and by its MSL twin.

use std::{collections::BTreeMap, fmt::Write, sync::LazyLock};

use mtld3d_shared::mtl::{
    PS_ALPHA_REF_SLOT, PS_BOOL_CONST_SLOT, PS_BUMP_ENV_SLOT, PS_DRAW_SLOT, PS_FLOAT_CONST_SLOT,
    PS_FOG_SLOT, PS_INT_CONST_SLOT, PS_LOD_BIAS_SLOT, PS_SUBTEXEL_SLOT, VS_BOOL_CONST_SLOT,
    VS_CONST_ROWS_SLOT, VS_DRAW_SLOT, VS_FLOAT_CONST_SLOT, VS_INT_CONST_SLOT, VS_LOD_SLOT,
    VS_POS_FIXUP_SLOT,
};
pub use samples::{Pixel, draw_centroids, draw_primaries};

use super::{
    super::{
        differences,
        image::{CLEAR, Image, VERTEX_BYTES, bytes},
        metal::{self, Bound, Draw, Source, Targets},
    },
    COLORS, COLUMNS, Comparison, Inputs, LEAD, PIXEL_SIZE, POINT_FIELD, PixelShader, Pixels, Probe,
    SLOTS, Varyings, VertexShader, cover, image,
};
use crate::dxso::{
    DxsoProgram, FfPsKey, FfVsKey, PS_ENTRY, VS_ENTRY, VariantFlags, VariantKey, VsSamplerKinds,
    air::{AirError, Emitter},
    bound_sampler_type, emit_ps_ff, emit_ps_programmable, emit_vs_ff, emit_vs_programmable_with,
};

#[path = "metal/samples.rs"]
mod samples;

/// Whether the devices of Microsoft draw, with their exceptions and their rounding.
pub const IS_MICROSOFT: bool = false;

/// Whether a point with a depth outside the viewport is drawn, as every draw here asks for.
///
/// The paravirtual device of GitHub's runners ignores `MTLDepthClipMode::Clamp`
/// under Metal's validation layer and clips the point, which the `Paravirtual:
/// depth clip mode clamp` rows of `.github/workflows/probe-metal.yml` measure.
/// The static keeps a fact of the machine, found by drawing such points once.
pub fn limits_depth() -> bool {
    static LIMITS: LazyLock<bool> = LazyLock::new(|| {
        /// One point per pixel, in front of the viewport and behind it.
        const DEPTHS: [f32; 2] = [-0.5, 1.5];
        let vertex = format!(
            "#include <metal_stdlib>\nusing namespace metal;\nstruct Point {{ float4 position \
             [[position]]; float size [[point_size]]; }};\nvertex Point {VS_ENTRY}(constant float4 \
             *in [[buffer(0)]], uint id [[vertex_id]]) {{\n    return Point{{ in[id * {}], 1 \
             }};\n}}",
            VERTEX_BYTES / 16
        );
        let pixel = format!("fragment float4 {PS_ENTRY}() {{\n    return 1;\n}}");
        let mut vertices = vec![0.0; DEPTHS.len() * VERTEX_BYTES / 4];
        for ((vertex, x), depth) in vertices
            .chunks_mut(VERTEX_BYTES / 4)
            .zip([-0.5, 0.5])
            .zip(DEPTHS)
        {
            vertex[..4].copy_from_slice(&[x, 0.5, depth, 1.0]);
        }
        let targets = Targets {
            attributes: 0,
            colors: 1,
        };
        let call = Draw {
            size: DEPTHS.len(),
            vertex: vec![floats(0, &vertices)],
            pixel: Vec::new(),
            textures: Vec::new(),
            points: true,
            tile: None,
        };
        let pixels = metal::draw(&Source::Msl(&vertex), &Source::Msl(&pixel), &targets, &call);
        let is_drawn = |pixel: &[f32; 4]| pixel[0].to_bits() != CLEAR.to_bits();
        let limits = pixels[0][..DEPTHS.len()].iter().all(is_drawn);
        if !limits {
            println!("the device clips a depth it is to limit: such points have to be missing");
        }
        limits
    });
    *LIMITS
}

/// Draw what D3D9 has no such shader for.
///
/// With a text the devices on Windows have to refuse the shader with it.
pub fn refused<'a>(_: impl Into<Option<&'a str>>, draw: impl FnOnce()) {
    draw();
}

/// The part of a variant the device can draw: all of it.
pub const fn drawable_variant(variant: VariantKey) -> VariantKey {
    variant
}

/// The part of the state of a vertex shader the device can draw: all of it.
pub const fn drawable_key(key: (u16, u8, VsSamplerKinds)) -> (u16, u8, VsSamplerKinds) {
    key
}

impl VertexShader<'_> {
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
                differences::change_vertices_of_model_one(&twin, opcodes)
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

impl Varyings {
    /// The start of a vertex stage that returns them.
    pub fn returned(&self) -> String {
        struct_of(self.0.iter())
    }

    /// The start of a pixel stage that reads them.
    pub fn read(&self) -> String {
        struct_of(self.readable())
    }
}

impl Inputs {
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

    fn rows(&self, slot: u32) -> Bound {
        Bound {
            slot: at(slot),
            bytes: self.rows.to_le_bytes().to_vec(),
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
            self.rows(VS_CONST_ROWS_SLOT),
            floats(VS_LOD_SLOT, self.vertex_lod.as_flattened()),
            floats(VS_POS_FIXUP_SLOT, &self.fixup),
            floats(VS_DRAW_SLOT, &draw),
        ]
    }
}

impl Probe {
    /// Draw the scene of a pixel shader with a stage that shows its inputs.
    pub fn of(program: &DxsoProgram, variant: VariantKey, inputs: &Inputs) -> Self {
        let is_point = variant.flags.contains(VariantFlags::POINT_SPRITE);
        let varyings = &PixelShader::Program(program).varyings(variant);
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
