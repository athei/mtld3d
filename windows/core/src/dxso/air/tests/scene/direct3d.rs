//! The draws of the scenes on the two devices of Microsoft, for Windows.
//!
//! WARP answers as the hardware device and the reference rasterizer as the
//! reference device. Both draw the bytecode the emitter reads, and a lane is
//! only of use where they agree: the others hold [`APART`]. So the tests that
//! hold AIR against the interpreter and against fixed numbers on macOS hold
//! D3D9 itself against them here, and a wrong expectation fails.
//!
//! The devices know nothing of what the renderer adds to a shader, so a draw
//! with such a state has [`APART`] in every lane. The same holds for the depth
//! and for the shaders the table of exceptions keeps off the devices.

use std::{
    collections::BTreeMap,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};

pub use device::Draw;
use device::{Answer, Device, REFUSED};
use mtld3d_types::{
    D3DRS_ALPHAFUNC, D3DRS_ALPHAREF, D3DRS_ALPHATESTENABLE, MAX_SOFTWARE_VERTEX_SHADER_CONST,
    MAX_VERTEX_SHADER_CONST,
};
use shaders::{
    Measured, Placed, VERTEX_FLOATS, declared_as_bound, feeding, measuring, placed, showing,
};

use super::{
    super::{
        image::{CLEAR, Image, number},
        reference::{
            self,
            exceptions::{crashes_warp, misleads_warp, of_shader},
            fixed::calls::Call,
        },
    },
    APART, COLORS, Comparison, Inputs, PIXEL_SIZE, PixelShader, Pixels, Probe, SLOTS, VertexShader,
    image,
};
use crate::dxso::{
    Declaration, DxsoProgram, RegKind, ShaderType, VariantFlags, VariantKey, VsSamplerKinds,
    air::{AirError, Emitter},
    bound_sampler_type,
};

#[path = "direct3d/device.rs"]
mod device;
#[path = "direct3d/multisampling.rs"]
mod multisampling;
#[path = "direct3d/shaders.rs"]
mod shaders;

/// Whether the devices of Microsoft draw, with their exceptions and their rounding.
pub const IS_MICROSOFT: bool = true;

/// Whether a point with a depth outside the viewport is drawn.
///
/// No device draws the points here: the interpreter places them, and shows each.
pub const fn limits_depth() -> bool {
    true
}

/// Pixels of a target, and vertices of a draw of points, each of which has one.
const PLACES: usize = PIXEL_SIZE * PIXEL_SIZE;

/// Why a draw is left out whose state D3D9 keeps apart from the shader.
const OUTSIDE: &str = "a state D3D9 has outside the shader";

/// The targets of a draw, a list of pixels each.
type Targets = Vec<Vec<[f32; 4]>>;

/// The nearest value of eight bits to a number from zero to one.
pub fn eight_bits(lane: f32) -> u8 {
    let levels = (lane.clamp(0.0, 1.0) * 255.0).round();
    (0..=u8::MAX)
        .find(|&level| f32::from(level).total_cmp(&levels).is_eq())
        .unwrap_or(0)
}

/// The part of a variant the devices can draw.
pub fn drawable_variant(variant: VariantKey) -> VariantKey {
    VariantKey {
        alpha_func: variant.alpha_func,
        cube_sampler_mask: variant.cube_sampler_mask,
        volume_sampler_mask: variant.volume_sampler_mask,
        linked_input_mask: variant.linked_input_mask,
        color_out_mask: variant.color_out_mask & 0xF,
        flags: variant.flags & VariantFlags::NO_DEPTH_ATTACHMENT,
        ..VariantKey::DEFAULT
    }
}

/// The part of the state of a vertex shader the devices can draw.
pub const fn drawable_key((_, _, kinds): (u16, u8, VsSamplerKinds)) -> (u16, u8, VsSamplerKinds) {
    let kinds = VsSamplerKinds {
        lod_table: false,
        ..kinds
    };
    (u16::MAX, 0, kinds)
}

/// Draw what D3D9 has no such shader for, and fail unless a device refuses it with this text.
///
/// Every other shader a device refuses fails its test, so a test with one that
/// goes beyond D3D9 on purpose says so here. Without a text this only draws.
pub fn refused<'a>(part: impl Into<Option<&'a str>>, draw: impl FnOnce()) {
    let Some(part) = part.into() else {
        return draw();
    };
    let Err(payload) = catch_unwind(AssertUnwindSafe(draw)) else {
        panic!("the devices take a shader that was to be refused for: {part}");
    };
    let text = payload.downcast_ref::<String>().map_or("", String::as_str);
    if !text.starts_with(REFUSED) || !text.contains(part) {
        resume_unwind(payload);
    }
}

/// The pixels of a shader as both results of a comparison.
pub fn compare_pixel(
    emitter: &mut Emitter,
    program: &DxsoProgram,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Comparison, AirError> {
    let devices = Devices::of(program, inputs, true);
    let air = draw_pixel_on(&devices, emitter, program, variant, inputs)?;
    let msl = air.clone();
    Ok(Comparison { air, msl })
}

/// As [`compare_pixel`]; the second shader is for the MSL emitter alone.
pub fn compare_pixel_with(
    emitter: &mut Emitter,
    [program, _]: [&DxsoProgram; 2],
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Comparison, AirError> {
    compare_pixel(emitter, program, variant, inputs)
}

/// Draw a pixel shader; `Err` for one the emitter refuses, as on macOS.
pub fn draw_pixel(
    emitter: &mut Emitter,
    program: &DxsoProgram,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Pixels, AirError> {
    let devices = Devices::of(program, inputs, false);
    draw_pixel_on(&devices, emitter, program, variant, inputs)
}

/// As [`draw_pixel`], on WARP alone, which answers as the hardware device.
///
/// It is for a draw the reference rasterizer has a habit of its own in.
pub fn draw_pixel_in_hardware(
    emitter: &mut Emitter,
    program: &DxsoProgram,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Pixels, AirError> {
    draw_pixel_on(&Devices::hardware(), emitter, program, variant, inputs)
}

fn draw_pixel_on(
    devices: &Devices,
    emitter: &mut Emitter,
    program: &DxsoProgram,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Pixels, AirError> {
    PixelShader::Program(program).air(emitter, variant)?;
    let mut pixels = pixels_of(devices, program, variant, inputs).unwrap_or_else(|reason| {
        println!("NOT DRAWN: {reason}");
        vec![vec![[APART; 4]; PLACES]; COLORS]
    });
    pixels.push(vec![[APART; 4]; PLACES]);
    Ok(pixels)
}

fn pixels_of(
    devices: &Devices,
    program: &DxsoProgram,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Targets, &'static str> {
    let written = program.color_out_mask() & (variant.color_out_mask | 1);
    let varyings = PixelShader::Program(program).varyings(variant);
    let is_sprite = variant.flags.contains(VariantFlags::POINT_SPRITE);
    let feed = feeding(program, &varyings, inputs, is_sprite);
    let bound = |slot| bound_sampler_type(variant, slot);
    let shader = declared_as_bound(program.bytecode(), &bound);
    let images = std::array::from_fn(|slot| {
        let slot = u16::try_from(slot).expect("a slot");
        Some(match image(bound(slot)) {
            Image::Varied => inputs.image,
            other => other,
        })
    });
    // The reference rasterizer crashes over a colour without a target, so every
    // colour of the shader has one.
    let targets = (0..COLORS).filter(|index| program.color_out_mask() >> index != 0);
    let targets = targets.fold(1, |all, index| all | 1 << index);
    let alpha_test = [
        Call::Render(D3DRS_ALPHATESTENABLE, (variant.alpha_func != 0).into()),
        Call::Render(D3DRS_ALPHAFUNC, variant.alpha_func.max(1).into()),
        Call::Render(D3DRS_ALPHAREF, eight_bits(inputs.alpha_reference).into()),
    ];
    let draw = Draw {
        vertex: Some(&feed.shader),
        pixel: Some(&shader),
        elements: &feed.elements,
        vertices: &feed.vertices,
        stride: VERTEX_FLOATS,
        is_points: false,
        tile: None,
        targets,
        images,
        inputs,
        calls: &[&alpha_test],
        has_depth: false,
    };
    // Refusals of shaders whose state is not drawn count too.
    devices.accept(&draw);
    // A sprite is drawn as triangles.
    let as_triangles = VariantKey {
        flags: variant.flags - VariantFlags::POINT_SPRITE,
        ..variant
    };
    if drawable_variant(variant) != as_triangles {
        return Err(OUTSIDE);
    }
    if let Some(exception) = of_shader(program, inputs) {
        return Err(exception.name);
    }
    let mut targets = devices.draw(&draw);
    let hidden = targets.iter_mut().enumerate();
    for (_, target) in hidden.filter(|(index, _)| written & (1 << index) == 0) {
        target.fill([CLEAR; 4]);
    }
    Ok(targets)
}

/// The points of a vertex shader as both results of a comparison.
pub fn compare_vertex(
    emitter: &mut Emitter,
    program: &DxsoProgram,
    key: (u16, u8, VsSamplerKinds),
    inputs: &Inputs,
) -> Result<Comparison, AirError> {
    let devices = Devices::of(program, inputs, true);
    let air = draw_vertex_on(&devices, emitter, (program, key), inputs)?;
    let msl = air.clone();
    Ok(Comparison { air, msl })
}

/// Draw a vertex shader; `Err` for one the emitter refuses, as on macOS.
///
/// The devices have a pixel per vertex. The interpreter says where the points
/// of the scene lie, so the position is not under test.
pub fn draw_vertex(
    emitter: &mut Emitter,
    shader: &VertexShader<'_>,
    inputs: &Inputs,
) -> Result<Pixels, AirError> {
    let &VertexShader::Program(program, key) = shader else {
        panic!("fixed::draw_vertex draws the fixed-function pipeline");
    };
    let devices = Devices::of(program, inputs, false);
    draw_vertex_on(&devices, emitter, (program, key), inputs)
}

fn draw_vertex_on(
    devices: &Devices,
    emitter: &mut Emitter,
    (program, key): (&DxsoProgram, (u16, u8, VsSamplerKinds)),
    inputs: &Inputs,
) -> Result<Pixels, AirError> {
    let shader = VertexShader::Program(program, key);
    shader.air(emitter)?;
    let shown = varyings_of(devices, program, key, inputs).unwrap_or_else(|reason| {
        println!("NOT DRAWN: {reason}");
        BTreeMap::new()
    });
    let varyings = shader.varyings();
    let names: Vec<_> = varyings.shown().collect();
    Ok(reference::points(
        program,
        key,
        inputs,
        &|vertex, number| {
            names.get(number).map_or([0.0; 4], |name| {
                shown.get(*name).map_or([APART; 4], |rows| rows[vertex])
            })
        },
    ))
}

/// The first texture coordinates a vertex shader returns for each vertex of [`Inputs::points`].
///
/// The outer list has one entry per coordinate.
pub fn coordinates(program: &DxsoProgram, inputs: &Inputs, count: usize) -> Vec<Vec<[f32; 4]>> {
    let key = (u16::MAX, 0, VsSamplerKinds::default());
    let devices = Devices::of(program, inputs, true);
    let mut shown = varyings_of(&devices, program, key, inputs).unwrap_or_else(|reason| {
        println!("NOT DRAWN: {reason}");
        BTreeMap::new()
    });
    let results = (0..count).map(|index| {
        let rows = shown.remove(&format!("texcoord{index}"));
        rows.unwrap_or_else(|| vec![[APART; 4]; PLACES])
    });
    results.collect()
}

/// What a vertex shader returns for every vertex, by the names of the varyings.
fn varyings_of(
    devices: &Devices,
    program: &DxsoProgram,
    key: (u16, u8, VsSamplerKinds),
    inputs: &Inputs,
) -> Result<BTreeMap<String, Vec<[f32; 4]>>, &'static str> {
    let (provided, _, kinds) = key;
    let Placed {
        shader,
        elements,
        vertices,
    } = placed(program, inputs).ok_or("no place for the position of the scene")?;
    let shader = declared_as_bound(&shader, &|slot| kinds.kind(slot));
    let is_missing = |declaration: &Declaration| {
        matches!(declaration, Declaration::Semantic { reg, .. }
            if reg.kind == RegKind::Input && provided & (1 << reg.index) == 0)
    };
    let is_plain = !kinds.lod_table && !program.declarations.iter().any(is_missing);
    let exception = of_shader(program, inputs);
    let mut result = BTreeMap::new();
    for stage in showing(program) {
        let draw = Draw {
            vertex: Some(&shader),
            pixel: Some(&stage.shader),
            elements: &elements,
            vertices: &vertices,
            stride: VERTEX_FLOATS + 4,
            is_points: true,
            tile: None,
            targets: 0xF,
            images: std::array::from_fn(|slot| {
                let slot = u16::try_from(slot).expect("a slot");
                Some(image(kinds.kind(slot)))
            }),
            inputs,
            calls: &[],
            has_depth: false,
        };
        devices.accept(&draw);
        if !is_plain {
            return Err(OUTSIDE);
        }
        if let Some(exception) = exception {
            return Err(exception.name);
        }
        stage.name(devices.draw(&draw), &mut result);
    }
    Ok(result)
}

impl Probe {
    /// Measure what the pixels of a shader get.
    ///
    /// A varying the devices do not show is [`APART`].
    pub fn of(program: &DxsoProgram, variant: VariantKey, inputs: &Inputs) -> Self {
        let varyings = PixelShader::Program(program).varyings(variant);
        let mut result: BTreeMap<_, _> = varyings
            .shown()
            .map(|name| (name.to_owned(), vec![[APART; 4]; PLACES]))
            .collect();
        let is_sprite = variant.flags.contains(VariantFlags::POINT_SPRITE);
        let devices = Devices::new();
        for Measured { stage, program } in measuring(program.major, &varyings) {
            let feed = feeding(&program, &varyings, inputs, is_sprite);
            let draw = Draw {
                vertex: Some(&feed.shader),
                pixel: Some(&stage.shader),
                elements: &feed.elements,
                vertices: &feed.vertices,
                stride: VERTEX_FLOATS,
                is_points: false,
                tile: None,
                targets: 0xF,
                images: [Some(Image::Varied); SLOTS],
                inputs,
                calls: &[],
                has_depth: false,
            };
            devices.accept(&draw);
            stage.name(devices.draw(&draw), &mut result);
        }
        // The emitters see the centre of a pixel at half a pixel.
        let centers = (0..PLACES).map(|at| {
            let [x, y] = [at % PIXEL_SIZE, at / PIXEL_SIZE].map(number);
            [x + 0.5, y + 0.5, APART, APART]
        });
        result.insert("position".to_owned(), centers.collect());
        if is_sprite {
            // The two triangles of a sprite are as large as the target.
            let size = number(PIXEL_SIZE);
            let spots = (0..PLACES).map(|at| {
                let [x, y] = [at % PIXEL_SIZE, at / PIXEL_SIZE].map(number);
                [(x + 0.5) / size, (y + 0.5) / size, 0.0, 0.0]
            });
            result.insert("spot".to_owned(), spots.collect());
        }
        Self(result)
    }
}

/// WARP and the reference rasterizer.
pub struct Devices {
    /// `None` for a shader only the other one can draw, or where it is the other one.
    warp: Option<Device>,
    /// The other device, WARP itself where it draws alone.
    reference: Device,
}

impl Devices {
    /// Both devices. Without the second nothing can be judged, so its absence fails the test.
    pub fn new() -> Self {
        Self::with_targets(PIXEL_SIZE)
    }

    /// As [`Self::new`], with targets of another width and height.
    pub fn with_targets(side: usize) -> Self {
        Self::with_constants(side, MAX_VERTEX_SHADER_CONST)
    }

    /// As [`Self::with_targets`], with `rows` float constants for a vertex shader.
    fn with_constants(side: usize, rows: u32) -> Self {
        let reference = Device::reference(side, rows);
        let reference = reference
            .unwrap_or_else(|error| panic!("this Windows has no reference rasterizer: {error}"));
        Self {
            warp: Some(Device::warp(side, rows)),
            reference,
        }
    }

    /// WARP without the reference rasterizer.
    fn hardware() -> Self {
        Self {
            warp: None,
            reference: Device::warp(PIXEL_SIZE, MAX_VERTEX_SHADER_CONST),
        }
    }

    /// The devices that judge a shader, one that is `written` for its instructions or a random one.
    ///
    /// A vertex shader that names a constant past `c255` runs in software, where
    /// D3D9 has such constants, and so does one with more rows than `c0` to `c255`.
    fn of(program: &DxsoProgram, inputs: &Inputs, is_written: bool) -> Self {
        let named = program.max_float_register();
        let is_large = program.shader_type == ShaderType::Vertex
            && (inputs.rows > MAX_VERTEX_SHADER_CONST
                || named.is_some_and(|index| u32::from(index) >= MAX_VERTEX_SHADER_CONST));
        let rows = if is_large {
            MAX_SOFTWARE_VERTEX_SHADER_CONST
        } else {
            MAX_VERTEX_SHADER_CONST
        };
        let devices = Self::with_constants(PIXEL_SIZE, rows);
        let is_left_out = crashes_warp(program) || is_written && misleads_warp(program);
        let warp = devices.warp.filter(|_| !is_left_out);
        Self { warp, ..devices }
    }

    fn all(&self) -> impl Iterator<Item = &Device> {
        self.warp.iter().chain(std::iter::once(&self.reference))
    }

    /// Fail with the reason unless both devices take a shader.
    pub fn accept_shader(&self, is_vertex: bool, tokens: &[u32]) -> Result<(), String> {
        for device in self.all() {
            device.accept_shader(is_vertex, tokens)?;
        }
        Ok(())
    }

    /// Fail the test unless both devices take the shaders of a draw.
    pub fn accept(&self, draw: &Draw<'_>) {
        for device in self.all() {
            if let Err(reason) = device.accept(draw) {
                panic!("{reason}");
            }
        }
    }

    /// The targets, with [`APART`] in the lanes the devices do not agree on.
    ///
    /// A device that fails to draw a shader it took fails the test.
    pub fn draw(&self, draw: &Draw<'_>) -> Targets {
        self.draw_within(draw, 0.0)
    }

    /// As [`Self::draw`], with the numbers of WARP where the other device is no farther off.
    pub fn draw_within(&self, draw: &Draw<'_>, distance: f32) -> Targets {
        let drawn = |device: &Device| {
            let Answer(targets) = device.draw(draw).unwrap_or_else(|error| panic!("{error}"));
            targets
        };
        let other = drawn(&self.reference);
        let Some(warp) = &self.warp else {
            return other;
        };
        let mut result = drawn(warp);
        let [mut count, mut different] = [0; 2];
        let lanes = result.iter_mut().flatten().flatten();
        for (lane, other) in lanes.zip(other.iter().flatten().flatten()) {
            count += 1;
            let is_near = (*lane - *other).abs() <= distance;
            if !is_near && !is_same(*lane, *other) {
                *lane = APART;
                different += 1;
            }
        }
        if different > 0 {
            println!("DIFFERENT: {different} of {count} numbers of a draw");
        }
        result
    }
}

/// Whether two devices give the same number, but for the rounding of a few operations.
fn is_same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits()
        || a.is_nan() && b.is_nan()
        || a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4 * a.abs().max(b.abs()).max(0.01)
}
