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

use std::collections::BTreeMap;

use device::{Answer, Device, Draw};
use shaders::{
    Measured, Placed, VERTEX_FLOATS, declared_as_bound, feeding, measuring, placed, showing,
};

use super::{
    super::{
        image::{CLEAR, Image, number},
        reference::{self, exceptions::of_shader},
    },
    APART, COLORS, Comparison, Inputs, PIXEL_SIZE, PixelShader, Pixels, Probe, SLOTS, VertexShader,
    image,
};
use crate::dxso::{
    Declaration, DxsoProgram, RegKind, VariantFlags, VariantKey, VsSamplerKinds,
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

/// Pixels of a target, and vertices of a draw of points, each of which has one.
const PLACES: usize = PIXEL_SIZE * PIXEL_SIZE;

/// The targets of a draw, a list of pixels each.
type Targets = Vec<Vec<[f32; 4]>>;

/// The part of a variant the devices can draw.
pub fn drawable_variant(variant: VariantKey) -> VariantKey {
    VariantKey {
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

/// The pixels of a shader as both results of a comparison.
pub fn compare_pixel(
    emitter: &mut Emitter,
    program: &DxsoProgram,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Comparison, AirError> {
    let air = draw_pixel(emitter, program, variant, inputs)?;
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
    PixelShader::Program(program).air(emitter, variant)?;
    let mut pixels = pixels_of(program, variant, inputs).unwrap_or_else(|reason| {
        println!("NOT DRAWN: {reason}");
        vec![vec![[APART; 4]; PLACES]; COLORS]
    });
    pixels.push(vec![[APART; 4]; PLACES]);
    Ok(pixels)
}

fn pixels_of(
    program: &DxsoProgram,
    variant: VariantKey,
    inputs: &Inputs,
) -> Result<Targets, String> {
    let written = program.color_out_mask() & (variant.color_out_mask | 1);
    let varyings = PixelShader::Program(program).varyings(variant);
    let is_sprite = variant.flags.contains(VariantFlags::POINT_SPRITE);
    let feed = feeding(program, &varyings, inputs, is_sprite);
    let bound = |slot| bound_sampler_type(variant, slot);
    let shader = declared_as_bound(program.bytecode(), &bound);
    let images = std::array::from_fn(|slot| {
        let slot = u16::try_from(slot).expect("a slot");
        match image(bound(slot)) {
            Image::Varied => inputs.image,
            other => other,
        }
    });
    // The reference rasterizer crashes over a colour without a target, so every
    // colour of the shader has one.
    let targets = (0..COLORS).filter(|index| program.color_out_mask() >> index != 0);
    let targets = targets.fold(1, |all, index| all | 1 << index);
    let draw = Draw {
        vertex: &feed.shader,
        pixel: &shader,
        elements: &feed.elements,
        vertices: &feed.vertices,
        stride: VERTEX_FLOATS,
        is_points: false,
        targets,
        images,
        inputs,
    };
    // Refusals of shaders whose state is not drawn count too.
    let devices = Devices::new();
    devices.accept(&draw)?;
    // A sprite is drawn as triangles.
    let as_triangles = VariantKey {
        flags: variant.flags - VariantFlags::POINT_SPRITE,
        ..variant
    };
    if drawable_variant(variant) != as_triangles {
        return Err("a state D3D9 has outside the shader".to_owned());
    }
    if let Some(exception) = of_shader(program, inputs) {
        return Err(exception.name.to_owned());
    }
    let mut targets = devices.draw(&draw)?;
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
    let air = draw_vertex(emitter, &VertexShader::Program(program, key), inputs)?;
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
    shader.air(emitter)?;
    let &VertexShader::Program(program, key) = shader else {
        panic!("the fixed-function pipeline is not drawn here");
    };
    let shown = varyings_of(program, key, inputs).unwrap_or_else(|reason| {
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
    let mut shown = varyings_of(program, key, inputs).unwrap_or_else(|reason| {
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
    program: &DxsoProgram,
    key: (u16, u8, VsSamplerKinds),
    inputs: &Inputs,
) -> Result<BTreeMap<String, Vec<[f32; 4]>>, String> {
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
    let devices = Devices::new();
    let mut result = BTreeMap::new();
    for stage in showing(program) {
        let draw = Draw {
            vertex: &shader,
            pixel: &stage.shader,
            elements: &elements,
            vertices: &vertices,
            stride: VERTEX_FLOATS + 4,
            is_points: true,
            targets: 0xF,
            images: std::array::from_fn(|slot| {
                image(kinds.kind(u16::try_from(slot).expect("a slot")))
            }),
            inputs,
        };
        devices.accept(&draw)?;
        if !is_plain {
            return Err("a state D3D9 has outside the shader".to_owned());
        }
        if let Some(exception) = exception {
            return Err(exception.name.to_owned());
        }
        stage.name(devices.draw(&draw)?, &mut result);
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
        let devices = Devices::new();
        for Measured { stage, program } in measuring(program.major, &varyings) {
            let feed = feeding(&program, &varyings, inputs, false);
            let draw = Draw {
                vertex: &feed.shader,
                pixel: &stage.shader,
                elements: &feed.elements,
                vertices: &feed.vertices,
                stride: VERTEX_FLOATS,
                is_points: false,
                targets: 0xF,
                images: [Image::Varied; SLOTS],
                inputs,
            };
            match devices.accept(&draw).and_then(|()| devices.draw(&draw)) {
                Ok(targets) => stage.name(targets, &mut result),
                Err(reason) => println!("NOT MEASURED: {reason}"),
            }
        }
        // The emitters see the centre of a pixel at half a pixel.
        let centers = (0..PLACES).map(|at| {
            let [x, y] = [at % PIXEL_SIZE, at / PIXEL_SIZE].map(number);
            [x + 0.5, y + 0.5, APART, APART]
        });
        result.insert("position".to_owned(), centers.collect());
        Self(result)
    }
}

/// WARP and the reference rasterizer.
pub struct Devices {
    warp: Device,
    /// `None` where the Windows has none; every lane is [`APART`] then.
    reference: Option<Device>,
}

impl Devices {
    pub fn new() -> Self {
        let reference = Device::reference();
        if let Err(error) = &reference {
            println!("::warning::no reference rasterizer, nothing is judged: {error}");
        }
        Self {
            warp: Device::warp(),
            reference: reference.ok(),
        }
    }

    /// Fail with the reason unless both devices take a shader.
    pub fn accept_shader(&self, is_vertex: bool, tokens: &[u32]) -> Result<(), String> {
        for device in std::iter::once(&self.warp).chain(&self.reference) {
            device.accept_shader(is_vertex, tokens)?;
        }
        Ok(())
    }

    /// Fail with the reason unless both devices take the shaders of a draw.
    fn accept(&self, draw: &Draw<'_>) -> Result<(), String> {
        for device in std::iter::once(&self.warp).chain(&self.reference) {
            device.accept(draw)?;
        }
        Ok(())
    }

    /// The targets, with [`APART`] in the lanes the devices do not agree on.
    fn draw(&self, draw: &Draw<'_>) -> Result<Targets, String> {
        let Answer(mut result) = self.warp.draw(draw)?;
        let Some(reference) = &self.reference else {
            return Ok(vec![vec![[APART; 4]; PLACES]; COLORS]);
        };
        let Answer(other) = reference.draw(draw)?;
        let lanes = result.iter_mut().flatten().flatten();
        for (lane, other) in lanes.zip(other.iter().flatten().flatten()) {
            if !is_same(*lane, *other) {
                *lane = APART;
            }
        }
        Ok(result)
    }
}

/// Whether two devices give the same number, but for the rounding of a few operations.
fn is_same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits()
        || a.is_nan() && b.is_nan()
        || a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4 * a.abs().max(b.abs()).max(0.01)
}
