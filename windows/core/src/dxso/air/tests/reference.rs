//! Holds what a shader drew on the GPU against an interpreter of D3D9.
//!
//! The interpreter reads the bytecode and the state of the draw, and knows
//! nothing of the emitters. It computes with a bound on the rounding of a
//! GPU ([`number`]), and what the bound or D3D9 leaves open is not judged.
//! [`arithmetic`] has the opcodes, [`interpreter`] the flow and the registers,
//! [`textures`] the samples and [`epilogue`] the fixed work of both stages.
//!
//! [`generator`] writes random valid shaders, and the tests run them through
//! both. A failure names its seed. `a_single_seed` draws that seed alone.
//!
//! [`fixed`] does the same for the fixed-function pipeline, from random states
//! of a device.

use arithmetic::{Options, Rules};
use epilogue::{Outputs, Placed, Raster, blend};
use interpreter::{Constants, Fate, Registers, Shader, Thread};
use mtld3d_types::MAX_PIXEL_SHADER_CONST;
use number::{Number, Row, Truth, ZERO_ROW, row};
use rustc_hash::FxHashMap;
use textures::{Reading, Slot};

use super::{
    image::{CLEAR, Image},
    scene::{
        APART, COLORS, COLUMNS, IS_MICROSOFT, Inputs, PIXEL_SIZE, POINT_FIELD, POINTS, Pixels,
        Probe, VertexShader, image, is_apart, limits_depth, varying_name,
    },
};
use crate::dxso::{
    DeclUsage, Declaration, DxsoProgram, RegKind, ShaderType, VariantFlags, VariantKey,
    VsSamplerKinds, bound_sampler_type, link::Semantic,
};

#[cfg(windows)]
mod acceptance;
mod arithmetic;
mod differences;
mod epilogue;
pub mod exceptions;
pub mod fixed;
mod generator;
mod interpreter;
mod listing;
mod number;
mod random;
mod semantics;
mod shrink;
mod textures;

/// The level of a sampler without a limit or a bias.
const OPEN_LEVEL: [f32; 4] = [0.0, 1.0, 0.0, 0.0];

/// The part of a pixel around the edge of a point in which its coverage is open.
const POINT_EDGE: f64 = 0.07;

/// A shader with the state of its draw.
pub struct Call<'a> {
    pub program: &'a DxsoProgram,
    pub inputs: &'a Inputs,
    pub options: Options,
}

/// Where a number of a draw is.
pub struct Place {
    /// The target and the lane, or the varying and the lane.
    pub output: String,
    /// The pixel or the vertex.
    pub spot: String,
}

/// The first number of an output that differs.
#[derive(Debug)]
pub struct Failure {
    pub output: String,
    pub text: String,
}

/// How the numbers of a draw compare with the interpreter.
#[derive(Default)]
pub struct Judgement {
    /// Numbers within a tight bound, and pixels that are drawn or left as they have to be.
    pub judged: usize,
    /// Numbers and pixels that are open.
    pub open: usize,
    /// Numbers the devices of Windows do not agree on, or do not show.
    pub apart: usize,
    /// What differs, the first first, and at most once per output.
    pub failures: Vec<Failure>,
}

impl Judgement {
    fn number(&mut self, place: impl FnOnce() -> Place, expected: Number, result: f32) {
        if is_apart(result) {
            return;
        }
        let expected = if IS_MICROSOFT {
            // Only WARP is held against the bound, and the other device may be this far off.
            expected.widened(2e-4 * expected.value.abs().max(0.01))
        } else {
            expected
        };
        if !expected.allows(result) {
            let Number { value, error } = expected;
            self.fail(
                place(),
                &format!("{result:?}, not {value:?} within {error:.1e}"),
            );
        } else if expected.is_tight() {
            self.judged += 1;
        } else {
            self.open += 1;
        }
    }

    fn row(&mut self, place: &impl Fn() -> Place, expected: Row, result: [f32; 4]) {
        if is_clear(result) && expected.iter().any(|lane| !lane.allows(CLEAR)) {
            return self.fail(coverage(place()), &format!("not drawn, not {expected:?}"));
        }
        for (lane, (expected, result)) in expected.into_iter().zip(result).enumerate() {
            self.apart += usize::from(is_apart(result));
            let place = || {
                let Place { output, spot } = place();
                let output = format!("{output} lane {lane}");
                Place { output, spot }
            };
            self.number(place, expected, result);
        }
    }

    /// Fail unless a pixel of a target kept the value of the clear.
    fn left_alone(&mut self, place: &impl Fn() -> Place, result: [f32; 4]) {
        if is_clear(result) {
            self.judged += 1;
        } else if result.into_iter().any(is_apart) {
            self.apart += 1;
        } else {
            self.fail(
                coverage(place()),
                &format!("{result:?} in a pixel to leave alone"),
            );
        }
    }

    fn fail(&mut self, Place { output, spot }: Place, difference: &str) {
        if self.failures.iter().all(|failure| failure.output != output) {
            let text = format!("{output} of {spot}: {difference}");
            self.failures.push(Failure { output, text });
        }
    }

    pub fn texts(&self) -> Vec<&str> {
        let failures = self.failures.iter();
        failures.map(|failure| failure.text.as_str()).collect()
    }

    /// Whether at least one number in four has a tight bound.
    pub const fn says_enough(&self) -> bool {
        self.judged * 3 >= self.open
    }

    /// Fail unless every number is within its bound and at least one in four has a tight one.
    pub fn assert(&self, name: &str) {
        assert!(self.failures.is_empty(), "{name}: {:#?}", self.texts());
        let Self {
            judged,
            open,
            apart,
            ..
        } = self;
        // On Windows more is open, and the job there counts what is judged.
        let is_enough = IS_MICROSOFT || self.says_enough();
        assert!(is_enough, "{name}: {judged} judged, {open} open");
        note(name, *judged, *apart);
    }
}

/// The output a pixel differs in that is drawn or not against the rules.
fn coverage(Place { output, spot }: Place) -> Place {
    let output = format!("{output} coverage");
    Place { output, spot }
}

impl Call<'_> {
    const fn rules(&self) -> Rules {
        let exceptions = if IS_MICROSOFT {
            Options::EXCEPTIONS
        } else {
            Options::empty()
        };
        Rules {
            major: self.program.major,
            minor: self.program.minor,
            options: self.options.union(exceptions),
        }
    }

    fn constant(&self, index: i32) -> Row {
        self.inputs
            .constant(index)
            .map_or([Number::UNKNOWN; 4], row)
    }

    fn run(&self, shader: &Shader<'_>, slots: &dyn Fn(u16) -> Slot, threads: &mut [Thread]) {
        let constants = Constants {
            float: &|index| self.constant(index),
            rows: match self.program.shader_type {
                ShaderType::Vertex => self.inputs.rows,
                ShaderType::Pixel => MAX_PIXEL_SHADER_CONST,
            },
            int: self.inputs.ints,
            bool: self.inputs.bools,
            slots,
            bump: self.inputs.bump,
        };
        let steps = shader.run(&constants, self.rules(), threads);
        assert!(steps.is_some(), "the interpreter ran out of steps");
    }

    /// Judge the pixels of a shader under a variant.
    pub fn judge_pixels(&self, variant: VariantKey, pixels: &Pixels) -> Judgement {
        let probe = Probe::of(self.program, variant, self.inputs);
        self.judge_fed_pixels(variant, &Fed::Triangle(&probe), pixels)
    }

    fn judge_fed_pixels(&self, variant: VariantKey, fed: &Fed<'_>, pixels: &Pixels) -> Judgement {
        let shader = Shader::new(self.program);
        let written = self.program.color_out_mask();
        let slots = |slot| pixel_slot(slot, variant, self.inputs);
        let mut judgement = Judgement::default();
        for corner in (0..PIXEL_SIZE * PIXEL_SIZE)
            .filter(|at| [at % PIXEL_SIZE, at / PIXEL_SIZE].map(|lane| lane % 2) == [0; 2])
        {
            let places = [0, 1, PIXEL_SIZE, PIXEL_SIZE + 1].map(|step| corner + step);
            let mut threads = places.map(|at| self.pixel_thread(variant, fed, at));
            let face = |at| fed.get("face", at).map(|face| Number::ZERO.less(face[0]));
            if places.iter().any(|&at| face(at) != face(corner)) {
                for thread in &mut threads {
                    thread.fate |= Fate::APART;
                }
            }
            self.run(&shader, &slots, &mut threads);
            for (at, thread) in places.into_iter().zip(&threads) {
                self.judge_pixel(
                    &mut judgement,
                    (variant, written),
                    fed,
                    (at, thread),
                    pixels,
                );
            }
        }
        judgement
    }

    fn judge_pixel(
        &self,
        judgement: &mut Judgement,
        (variant, written): (VariantKey, u8),
        fed: &Fed<'_>,
        (at, thread): (usize, &Thread),
        pixels: &Pixels,
    ) {
        // Where the triangles of a vertex stage lie is not known here.
        let is_missed = matches!(fed, Fed::Flat(_))
            && pixels[..COLORS].iter().all(|target| is_clear(target[at]));
        if is_missed {
            judgement.open += 4;
            return;
        }
        let register = |kind, index| thread.registers.get(&(kind, index)).copied();
        // The colour of model 1 is its first temporary.
        let output = if self.program.major < 2 {
            RegKind::Temp
        } else {
            RegKind::ColorOut
        };
        let mut colors = [0, 1, 2, 3].map(|index| register(output, index).unwrap_or(ZERO_ROW));
        if self.program.major < 2 {
            // The text names no limit of the final colour of model 1. Both of Microsoft's
            // devices have one, in front of the alpha test, the fog and the blending.
            colors[0] = colors[0].map(Number::saturate);
        }
        let [_, _, z, w] = fed.get("position", at).expect("the position");
        let raster = Raster {
            fog: fed.get("fog", at).expect("the fog")[0],
            depth: fed.get("fog_z", at).expect("the depth of the fog")[0],
            inverse_w: w,
        };
        let shaded = blend(colors, written, variant, &raster, self.inputs);
        let is_sampled =
            !variant.flags.contains(VariantFlags::SAMPLE_MASK) || variant.sample_mask & 1 != 0;
        let survives = thread.survives().and(Truth::from(is_sampled));
        let is_kept = match shaded.is_kept.and(survives) {
            // Drawn or not, both are right. What is drawn has the colours of the shader.
            Truth::Open if is_clear(pixels[0][at]) => {
                judgement.open += 5;
                return;
            }
            Truth::Open => Truth::Yes,
            known => known,
        };
        let place = |output: String| Place {
            output,
            spot: format!("pixel {}, {}", at % PIXEL_SIZE, at / PIXEL_SIZE),
        };
        let place_of = |target: usize| place(format!("target {target}"));
        for (target, color) in shaded.colors.into_iter().enumerate() {
            let result = pixels[target][at];
            match color.filter(|_| is_kept == Truth::Yes) {
                Some(color) => judgement.row(&|| place_of(target), color, result),
                None => judgement.left_alone(&|| place_of(target), result),
            }
        }
        let has_depth = !variant.flags.contains(VariantFlags::NO_DEPTH_ATTACHMENT);
        let depth = register(RegKind::DepthOut, 0)
            .filter(|_| has_depth)
            .map_or(z, |row| row[0]);
        // The depth buffer starts at one and holds nothing outside zero to one.
        let depth = if is_kept == Truth::Yes {
            depth.saturate()
        } else {
            Number::ONE
        };
        judgement.number(|| place("depth".to_owned()), depth, pixels[4][at][0]);
    }

    /// What the first vertex returns, by the names of the varyings.
    fn first_vertex(&self, (provided, planes, kinds): (u16, u8, VsSamplerKinds)) -> Fed<'static> {
        let shader = VertexShader::Program(self.program, (provided, planes, kinds));
        let varyings = shader.varyings();
        let names: Vec<_> = varyings.shown().collect();
        let mut thread = [self.vertex_thread(provided, 0)];
        let slots = |slot| vertex_slot(slot, kinds, self.inputs);
        self.run(&Shader::new(self.program), &slots, &mut thread);
        let vertex = self.returned(planes, &thread[0], &names);
        let varyings = names.into_iter().map(str::to_owned).zip(vertex.varyings);
        // The position is the one varying that differs between the vertices.
        Fed::Flat(varyings.filter(|(name, _)| name != "position").collect())
    }

    /// The inputs of a pixel as the declarations of its shader lay them out.
    fn pixel_thread(&self, variant: VariantKey, fed: &Fed<'_>, at: usize) -> Thread {
        let spot = fed.get("spot", at);
        let varying = |semantic: Semantic| -> Row {
            let is_sprite = semantic.usage() == DeclUsage::Texcoord && semantic.index() < 8;
            // A point sprite has the place within the point as every coordinate
            // of the fixed-function pipeline. The other lanes are zero.
            let shown = spot.filter(|_| is_sprite);
            let shown = shown.or_else(|| fed.get(&varying_name(semantic), at));
            // An input no vertex output feeds is open; the project gives zero.
            // The size of a point is no input at all.
            shown.unwrap_or(ZERO_ROW)
        };
        let mut registers = Registers::new();
        let color = |index: u16| Semantic::new(DeclUsage::Color, index.into());
        // Before model 3 the number of a register is its semantic. Model 3
        // requires a declaration; without one the project reads the same colour.
        for index in 0..2 {
            registers.insert((RegKind::Input, index), varying(color(index)));
        }
        if self.program.major < 3 {
            for index in 0..8 {
                let coordinate = Semantic::new(DeclUsage::Texcoord, index.into());
                registers.insert((RegKind::Addr, index), varying(coordinate));
            }
        } else {
            self.declared_inputs(&varying, &mut registers);
            let [x, y, ..] = fed.get("position", at).expect("the position");
            registers.insert(
                (RegKind::MiscType, 0),
                pixel_position([x, y], variant, self.inputs),
            );
            // Only a triangle has a face; its sign alone counts, and the
            // project gives one or minus one.
            let face = fed.get("face", at).unwrap_or([Number::UNKNOWN; 4]);
            registers.insert((RegKind::MiscType, 1), face);
        }
        if IS_MICROSOFT {
            // What no instruction writes is undefined, see `unwritten-lanes`.
            for index in 0..4 {
                registers.insert((RegKind::ColorOut, index), [Number::UNKNOWN; 4]);
            }
        }
        Thread::new(registers)
    }

    /// Fill the inputs of model 3, which a semantic each or several share.
    ///
    /// A lane no declaration names is open. The project reads the semantic of
    /// the register there, or the first one of several.
    fn declared_inputs(&self, varying: &dyn Fn(Semantic) -> Row, registers: &mut Registers) {
        let inputs: Vec<_> = self
            .program
            .declarations
            .iter()
            .filter_map(|declaration| match declaration {
                Declaration::Semantic {
                    usage,
                    usage_index,
                    reg,
                    mask,
                    ..
                } => (reg.kind == RegKind::Input).then(|| {
                    (
                        reg.index,
                        *mask,
                        varying(Semantic::new(*usage, *usage_index)),
                    )
                }),
                Declaration::Sampler { .. } => None,
            })
            .collect();
        for &(register, ..) in &inputs {
            let shared: Vec<_> = inputs.iter().filter(|input| input.0 == register).collect();
            let mut lane = 0;
            let value = [(); 4].map(|()| {
                let covers = shared.iter().find(|(_, mask, _)| mask.covers(lane));
                let (.., row) = covers.unwrap_or(&shared[0]);
                lane += 1;
                row[usize::from(lane - 1)]
            });
            registers.insert((RegKind::Input, register), value);
        }
    }

    /// Judge the points of a vertex shader.
    ///
    /// The key has the attributes a draw provides, its clip planes and the
    /// textures.
    pub fn judge_vertices(
        &self,
        (provided, planes, kinds): (u16, u8, VsSamplerKinds),
        pixels: &Pixels,
    ) -> Judgement {
        let varyings = VertexShader::Program(self.program, (provided, planes, kinds)).varyings();
        let names: Vec<_> = varyings.shown().collect();
        let vertices = self.vertices((provided, planes, kinds));
        let mut judgement = Judgement::default();
        for (at, owner) in owners(&vertices).into_iter().enumerate() {
            let place = |output: &str, vertex: &str| Place {
                output: output.to_owned(),
                spot: format!("{vertex} at {}, {}", at % POINT_FIELD, at / POINT_FIELD),
            };
            let first = at % POINT_FIELD % COLUMNS * COLORS;
            for (target, pixels) in pixels[..COLORS].iter().enumerate() {
                let number = first + target;
                match owner {
                    // The devices show no points, and what lies between is not theirs.
                    Owner::Nothing | Owner::Open if IS_MICROSOFT => {}
                    Owner::Vertex(_) if IS_MICROSOFT && number >= names.len() => {}
                    Owner::Nothing => {
                        judgement.left_alone(&|| place("the points", "no vertex"), pixels[at]);
                    }
                    Owner::Open => judgement.open += 1,
                    Owner::Vertex(vertex) => {
                        let varying = vertices[vertex].varyings.get(number);
                        let name = names.get(number).copied().unwrap_or("nothing");
                        let place = || place(name, &format!("vertex {vertex}"));
                        judgement.row(&place, varying.copied().unwrap_or(ZERO_ROW), pixels[at]);
                    }
                }
            }
        }
        judgement
    }

    /// What the interpreter says about every vertex.
    fn vertices(&self, (provided, planes, kinds): (u16, u8, VsSamplerKinds)) -> Vec<Vertex> {
        let shader = Shader::new(self.program);
        let varyings = VertexShader::Program(self.program, (provided, planes, kinds)).varyings();
        let names: Vec<_> = varyings.shown().collect();
        let slots = |slot| vertex_slot(slot, kinds, self.inputs);
        (0..POINTS)
            .map(|vertex| {
                let mut thread = [self.vertex_thread(provided, vertex)];
                self.run(&shader, &slots, &mut thread);
                self.returned(planes, &thread[0], &names)
            })
            .collect()
    }

    fn vertex_thread(&self, provided: u16, vertex: usize) -> Thread {
        let mut registers = Registers::new();
        // The renderer gives register n attribute n. D3D9 leaves an element
        // the vertex declaration has not open; the project reads zero.
        for index in (0..16).filter(|index| provided & (1 << index) != 0) {
            let attribute = self.inputs.attribute(vertex, index.into());
            registers.insert((RegKind::Input, index), row(attribute));
        }
        Outputs::new(self.program).prepare(&mut registers, self.inputs);
        Thread::new(registers)
    }

    /// What the fixed work makes of the outputs of a vertex shader.
    fn returned(&self, planes: u8, thread: &Thread, names: &[&str]) -> Vertex {
        let outputs = Outputs::new(self.program);
        let registers = &thread.registers;
        let read = |usage, index| outputs.read(registers, (usage, index), self.inputs);
        let position = read(DeclUsage::Position, 0).unwrap_or(ZERO_ROW);
        let size = outputs.point_size(registers, self.inputs);
        let placed = Placed::new(position, size, planes, self.inputs);
        let [.., z, w] = placed.position;
        let is_in_range =
            |depth: Number| Number::ZERO.less(depth).and(depth.less(Number::ONE)) == Truth::Yes;
        let varying = |name: &str| match name {
            "position" => {
                // A depth outside the viewport is limited to it.
                let depth = z / w;
                let depth = if is_in_range(depth) {
                    depth
                } else {
                    Number::UNKNOWN
                };
                [depth, Number::ONE / w, Number::ZERO, Number::ZERO]
            }
            // Only the first lane carries the factor.
            "fog" => {
                let [y, z, w] = [Number::UNKNOWN; 3];
                [outputs.fog(registers, self.inputs), y, z, w]
            }
            "fog_z" => [placed.fog_depth; 4],
            "color0" => outputs.color(registers, 0, self.inputs),
            "color1" => outputs.color(registers, 1, self.inputs),
            name => {
                let digits = name.trim_start_matches(char::is_alphabetic);
                let index = digits.parse().expect("the number of a semantic");
                let usage = usage(name.trim_end_matches(char::is_numeric));
                read(usage, index).unwrap_or(ZERO_ROW)
            }
        };
        let varyings = names.iter().map(|name| varying(name).map(carried));
        Vertex {
            varyings: varyings.collect(),
            placed,
        }
    }
}

/// What the rasterizer gives the pixels.
pub enum Fed<'a> {
    /// The triangles or the point of the scene, by what they were read back as.
    Triangle(&'a Probe),
    /// Triangles whose vertices return the same varyings; one not named is open.
    Flat(FxHashMap<String, Row>),
}

impl Fed<'_> {
    pub fn flat(varyings: &[(&str, [f32; 4])]) -> Self {
        let varyings = varyings.iter().copied();
        Self::Flat(
            varyings
                .map(|(name, value)| (name.to_owned(), row(value)))
                .collect(),
        )
    }

    /// A varying by its name, or `face` or `spot`, at a pixel.
    fn get(&self, name: &str, at: usize) -> Option<Row> {
        match self {
            Self::Triangle(probe) => probe.get(name, at).map(|shown| {
                let [_, _, z, w] = interpolated(shown);
                match (name, shown.map(Number::from)) {
                    // The rasterizer names the centre of the pixel.
                    ("position", [x, y, ..]) => [x, y, z, w],
                    ("face", exact) => exact,
                    _ => interpolated(shown),
                }
            }),
            Self::Flat(_) if ["face", "spot"].contains(&name) => None,
            Self::Flat(varyings) => {
                Some(varyings.get(name).copied().unwrap_or([Number::UNKNOWN; 4]))
            }
        }
    }
}

/// Whether nothing was drawn to a pixel.
fn is_clear(pixel: [f32; 4]) -> bool {
    pixel.map(f32::to_bits) == [CLEAR.to_bits(); 4]
}

/// The usage of a semantic by the name of its varying.
pub fn usage(name: &str) -> DeclUsage {
    let usages = [
        DeclUsage::Position,
        DeclUsage::BlendWeight,
        DeclUsage::BlendIndices,
        DeclUsage::Normal,
        DeclUsage::PSize,
        DeclUsage::Texcoord,
        DeclUsage::Tangent,
        DeclUsage::Binormal,
        DeclUsage::TessFactor,
        DeclUsage::PositionT,
        DeclUsage::Color,
        DeclUsage::Fog,
        DeclUsage::Depth,
        DeclUsage::Sample,
    ];
    let name_of = |usage: DeclUsage| Semantic::new(usage, 0).usage_name();
    let found = usages.into_iter().find(|usage| name_of(*usage) == name);
    found.unwrap_or_else(|| panic!("no usage {name}"))
}

/// A number the rasterizer computes the same way for every stage, but for a last bit.
fn interpolated(values: [f32; 4]) -> Row {
    values.map(|value| Number::from(value).widened(f64::from(value).abs().mul_add(4e-7, 1e-7)))
}

/// A number on its way through the rasterizer, which divides by `w` and multiplies again.
const fn carried(number: Number) -> Number {
    number.widened(number.value.abs() * 1e-6)
}

/// `vPos`: the pixel from the left and from the top, in the pixels the application sees.
///
/// The other two lanes are undefined.
fn pixel_position(center: [Number; 2], variant: VariantKey, inputs: &Inputs) -> Row {
    let is_scaled = variant.flags.contains(VariantFlags::VPOS_SCALE);
    let mut lanes = center
        .into_iter()
        .zip(inputs.position_scale)
        .map(|(center, scale)| {
            if is_scaled {
                let place = center * scale.into();
                place.floor().map_or(Number::UNKNOWN, Number::exact)
            } else {
                center - Number::exact(0.5)
            }
        });
    [(); 4].map(|()| lanes.next().unwrap_or(Number::UNKNOWN))
}

/// What the draw of a pixel shader binds to a slot.
fn pixel_slot(slot: u16, variant: VariantKey, inputs: &Inputs) -> Slot {
    let at = usize::from(slot);
    let has = |mask: u16| mask & (1 << slot) != 0;
    let is_depth = has(variant.depth_sampler_mask);
    let image = if is_depth {
        Image::Depth
    } else {
        match image(bound_sampler_type(variant, slot)) {
            Image::Varied => inputs.image,
            other => other,
        }
    };
    let reading = if has(variant.fetch4_mask) {
        // A depth texture has one lane.
        let is_alpha = !is_depth && has(variant.fetch4_alpha_mask);
        Reading::Four {
            lane: if is_alpha { 3 } else { 0 },
        }
    } else if is_depth && !has(variant.depth_fetch_mask) {
        Reading::Compare
    } else if is_depth && has(variant.raw_depth_red_mask) {
        Reading::RedDepth
    } else if is_depth {
        Reading::Depth
    } else {
        Reading::Color
    };
    let is_moved = has(variant.point_filter_mask) && matches!(image, Image::Varied | Image::Signed);
    let has_table = variant.flags.contains(VariantFlags::LOD_BIAS);
    let [bias, gradient_scale, level_bias, finest] = if has_table {
        inputs.lod_bias[at]
    } else {
        OPEN_LEVEL
    };
    Slot {
        image,
        reading,
        offset: if is_moved {
            inputs.subtexel[at]
        } else {
            [0.0; 2]
        },
        bias,
        gradient_scale,
        level_bias,
        finest,
        is_projected: image != Image::Cube && has(variant.tt_projected_mask.into()),
        has_bias_table: has_table,
    }
}

/// What the draw of a vertex shader binds to a slot.
fn vertex_slot(slot: u16, kinds: VsSamplerKinds, inputs: &Inputs) -> Slot {
    let at = usize::from(slot);
    let [bias, gradient_scale, ..] = OPEN_LEVEL;
    let [level_bias, finest] = if kinds.lod_table {
        inputs.vertex_lod[at]
    } else {
        [0.0; 2]
    };
    Slot {
        image: image(kinds.kind(slot)),
        reading: Reading::Color,
        offset: [0.0; 2],
        bias,
        gradient_scale,
        level_bias,
        finest,
        is_projected: false,
        has_bias_table: false,
    }
}

/// What the interpreter says about one vertex.
struct Vertex {
    placed: Placed,
    varyings: Vec<Row>,
}

/// What covers a pixel of the scene of a vertex shader.
// Copy: a word and a tag, one per pixel.
#[derive(Clone, Copy)]
enum Owner {
    Nothing,
    Vertex(usize),
    Open,
}

/// The point each pixel belongs to: of several the last one.
fn owners(vertices: &[Vertex]) -> Vec<Owner> {
    let mut owners = vec![Owner::Nothing; POINT_FIELD * POINT_FIELD];
    for (index, vertex) in vertices.iter().enumerate() {
        let Some(covered) = covered(&vertex.placed) else {
            owners.fill(Owner::Open);
            continue;
        };
        for (column, line, is_certain) in covered {
            owners[line * POINT_FIELD + column] = if is_certain {
                Owner::Vertex(index)
            } else {
                Owner::Open
            };
        }
    }
    owners
}

/// The pixels of a scene of points that shows a row per vertex and varying.
///
/// The interpreter places the points. A pixel it leaves open has [`APART`],
/// as has the depth.
pub fn points(
    program: &DxsoProgram,
    key: (u16, u8, VsSamplerKinds),
    inputs: &Inputs,
    shown: &dyn Fn(usize, usize) -> [f32; 4],
) -> Pixels {
    let call = Call {
        program,
        inputs,
        options: Options::empty(),
    };
    let owners = owners(&call.vertices(key));
    let target = |target: usize| {
        let owners = owners.iter().enumerate();
        let pixels = owners.map(|(at, owner)| match *owner {
            Owner::Nothing => [CLEAR; 4],
            Owner::Open => [APART; 4],
            Owner::Vertex(vertex) => shown(vertex, at % POINT_FIELD % COLUMNS * COLORS + target),
        });
        pixels.collect()
    };
    let mut pixels: Pixels = (0..COLORS).map(target).collect();
    pixels.push(vec![[APART; 4]; POINT_FIELD * POINT_FIELD]);
    pixels
}

/// The pixels a point covers, certainly or perhaps; `None` where nothing is known.
fn covered(placed: &Placed) -> Option<Vec<(usize, usize, bool)>> {
    let [x, y, z, w] = placed.position;
    if placed.is_kept == Truth::No || w.less(Number::ZERO) == Truth::Yes {
        return Some(Vec::new());
    }
    let is_far = |lane: Number| lane.is_zero() == Truth::No;
    if w.is_zero() == Truth::Yes && (is_far(x) || is_far(y)) {
        // It lies in no finite place.
        return Some(Vec::new());
    }
    // The draw asks for a depth limited to the viewport; a device that clips
    // by it instead has to leave out every such point.
    let is_between = match Number::ZERO.less_equal(z).and(z.less_equal(w)) {
        Truth::No | Truth::Open if limits_depth() => Truth::Yes,
        is_between => is_between,
    };
    if is_between == Truth::No {
        return Some(Vec::new());
    }
    let side = f64::from(u16::try_from(POINT_FIELD).expect("a small target"));
    let half = placed.size * Number::exact(0.5);
    let centers = [x, -y].map(|lane| (lane / w + Number::ONE) * Number::exact(side / 2.0));
    if !half.is_known() || centers.iter().any(|center| !center.is_known()) {
        return None;
    }
    // Hardware may leave out a point whose centre is outside the target.
    let is_inside = centers.iter().all(|center| {
        Number::ZERO
            .less(*center)
            .and(center.less(Number::exact(side)))
            == Truth::Yes
    });
    let is_certain = is_inside && placed.is_kept.and(is_between) == Truth::Yes;
    // The pixels along one axis whose centres lie within the point.
    let along = |center: Number| -> Vec<(usize, bool)> {
        let reach = |pixel: usize| {
            let middle = f64::from(u16::try_from(pixel).expect("a small target")) + 0.5;
            let distance = (Number::exact(middle) - center).abs().widened(POINT_EDGE);
            distance.less(half)
        };
        (0..POINT_FIELD)
            .map(|pixel| (pixel, reach(pixel)))
            .filter(|(_, reach)| *reach != Truth::No)
            .map(|(pixel, reach)| (pixel, reach == Truth::Yes))
            .collect()
    };
    let [columns, lines] = centers.map(along);
    let pairs = lines.iter().flat_map(|&(line, is_line)| {
        let columns = columns.iter();
        columns.map(move |&(column, is_column)| (column, line, is_column && is_line && is_certain))
    });
    Some(pairs.collect())
}

/// Say on Windows how many numbers of a draw the devices judged and how many they leave apart.
///
/// The job there counts the lines.
pub fn note(name: &str, judged: usize, apart: usize) {
    if IS_MICROSOFT {
        let word = if judged > 0 { "COMPARED" } else { "NOT JUDGED" };
        println!("{word}: {name}: {judged} judged, {apart} apart");
    }
}

/// Fail unless the pixels are what D3D9 defines for a pixel shader.
pub fn assert_pixels(
    name: &str,
    program: &DxsoProgram,
    variant: VariantKey,
    inputs: &Inputs,
    pixels: &Pixels,
) {
    assert_eq!(program.shader_type, ShaderType::Pixel, "{name}");
    let call = Call {
        program,
        inputs,
        options: Options::empty(),
    };
    call.judge_pixels(variant, pixels).assert(name);
}

/// As [`assert_pixels`], for the points of a vertex shader.
pub fn assert_vertices(
    name: &str,
    program: &DxsoProgram,
    key: (u16, u8, VsSamplerKinds),
    inputs: &Inputs,
    pixels: &Pixels,
) {
    assert_eq!(program.shader_type, ShaderType::Vertex, "{name}");
    let call = Call {
        program,
        inputs,
        options: Options::empty(),
    };
    call.judge_vertices(key, pixels).assert(name);
}

/// As [`assert_pixels`], for pixels that get what `fed` says.
pub fn assert_fed_pixels(
    name: &str,
    program: &DxsoProgram,
    variant: VariantKey,
    inputs: &Inputs,
    (fed, pixels): (&Fed<'_>, &Pixels),
) {
    let call = Call {
        program,
        inputs,
        options: Options::empty(),
    };
    call.judge_fed_pixels(variant, fed, pixels).assert(name);
}

/// What a vertex shader feeds the pixels if only the position differs between the vertices.
pub fn fed_by(
    program: &DxsoProgram,
    key: (u16, u8, VsSamplerKinds),
    inputs: &Inputs,
) -> Fed<'static> {
    let call = Call {
        program,
        inputs,
        options: Options::empty(),
    };
    call.first_vertex(key)
}

#[cfg(test)]
mod tests;
