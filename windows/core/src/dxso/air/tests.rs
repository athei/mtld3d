use metal::{Source, Targets};

use super::*;
use crate::dxso::{
    DeclUsage, VariantKey, emit_ps_programmable, emit_vs_programmable, link::Semantic, parse,
};

mod metal;

/// `vs_2_0`: `dcl_position v0; mov oPos, v0; mov oD0, v0`.
const VERTEX_SHADER: [u32; 11] = [
    0xFFFE_0200,
    0x0200_001F,
    0x8000_0000,
    0x900F_0000,
    0x0200_0001,
    0xC00F_0000,
    0x90E4_0000,
    0x0200_0001,
    0xD00F_0000,
    0x90E4_0000,
    0x0000_FFFF,
];

/// `ps_2_0`: `dcl v0; mov oC0, v0`.
const PIXEL_SHADER: [u32; 8] = [
    0xFFFF_0200,
    0x0200_001F,
    0x8000_0000,
    0x900F_0000,
    0x0200_0001,
    0x800F_0800,
    0x90E4_0000,
    0x0000_FFFF,
];

/// The varyings every vertex stage writes and every pixel stage declares, in order.
fn fixed_varyings() -> impl Iterator<Item = Semantic> {
    std::iter::once(Semantic::new(DeclUsage::Position, 1))
        .chain((0..16).map(|index| Semantic::new(DeclUsage::Texcoord, index)))
        .chain((0..2).map(|index| Semantic::new(DeclUsage::Color, index)))
        .chain(std::iter::once(Semantic::new(DeclUsage::Fog, 0)))
}

/// Add the arguments every pixel stage has; returns the first colour.
fn fixed_pixel_arguments(builder: &mut FunctionBuilder) -> Value {
    let mut color = builder.argument(Argument::Position);
    for semantic in fixed_varyings() {
        let value = builder.argument(Argument::Varying(semantic));
        if semantic == Semantic::new(DeclUsage::Color, 0) {
            color = value;
        }
    }
    builder.argument(Argument::FogZ);
    color
}

/// Set the outputs every vertex stage has, all of them from attribute 0.
fn fixed_vertex_outputs(builder: &mut FunctionBuilder, position: Value) {
    let zero = builder.f32(0.0);
    let one = builder.f32(1.0);
    builder.output(Output::Position, position);
    for semantic in fixed_varyings() {
        builder.output(Output::Varying(semantic), position);
    }
    builder.output(Output::FogZ, zero);
    builder.output(Output::PointSize, one);
}

/// A vertex stage that writes attribute 0 to every fixed output.
fn vertex(emitter: &mut Emitter) -> Vec<u8> {
    let builder = emitter.begin(Stage::Vertex);
    let position = builder.argument(Argument::Attribute(0));
    fixed_vertex_outputs(builder, position);
    builder.ret();
    emitter.finish().expect("vertex module").bytes().to_vec()
}

/// A pixel stage that returns the first colour.
fn pixel(emitter: &mut Emitter) -> Vec<u8> {
    let builder = emitter.begin(Stage::Pixel);
    let color = fixed_pixel_arguments(builder);
    builder.output(Output::Color(0), color);
    builder.ret();
    emitter.finish().expect("pixel module").bytes().to_vec()
}

#[test]
fn metal_accepts_minimal_stages() {
    let mut emitter = Emitter::new();
    let vertex = vertex(&mut emitter);
    let pixel = pixel(&mut emitter);
    let vertex_msl = emit_vs_programmable(&parse(&VERTEX_SHADER).expect("vertex shader"))
        .expect("vertex source");
    let pixel_msl = emit_ps_programmable(
        &parse(&PIXEL_SHADER).expect("pixel shader"),
        VariantKey::default(),
    )
    .expect("pixel source");

    let targets = Targets {
        attributes: 1,
        colors: 1,
    };
    for (vertex, pixel) in [
        (Source::Air(&vertex), Source::Air(&pixel)),
        (Source::Air(&vertex), Source::Msl(&pixel_msl)),
        (Source::Msl(&vertex_msl), Source::Air(&pixel)),
    ] {
        metal::build(&vertex, &pixel, &targets);
    }
}

#[test]
fn metal_accepts_every_argument_and_output() {
    let extras = [
        Semantic::new(DeclUsage::Normal, 0),
        Semantic::new(DeclUsage::BlendWeight, 15),
    ];
    let mut emitter = Emitter::new();

    let builder = emitter.begin(Stage::Vertex);
    let position = builder.argument(Argument::Attribute(0));
    for location in 1..16 {
        builder.argument(Argument::Attribute(location));
    }
    for buffer in [
        Buffer::VsFloat,
        Buffer::PosFixup,
        Buffer::VsDraw,
        Buffer::VsInt,
        Buffer::VsBool,
        Buffer::VsLod,
    ] {
        builder.argument(Argument::Buffer(buffer));
    }
    let kinds = [
        TextureKind::Color2d,
        TextureKind::Cube,
        TextureKind::Volume,
        TextureKind::Depth2d,
    ];
    for (slot, kind) in (0..).zip(kinds) {
        builder.argument(Argument::Texture(kind, slot));
        builder.argument(Argument::Sampler(slot));
    }
    fixed_vertex_outputs(builder, position);
    for semantic in extras {
        builder.output(Output::Varying(semantic), position);
    }
    let one = builder.f32(1.0);
    let distances = builder.clip_distance_array(&[one; 6]);
    builder.output(Output::ClipDistances, distances);
    builder.ret();
    let vertex = emitter.finish().expect("vertex module").bytes().to_vec();

    let builder = emitter.begin(Stage::Pixel);
    let color = fixed_pixel_arguments(builder);
    let normal = builder.argument(Argument::Varying(extras[0]));
    let weight = builder.argument(Argument::FlatVarying(extras[1]));
    builder.argument(Argument::PointCoord);
    for buffer in [
        Buffer::PsFloat,
        Buffer::AlphaRef,
        Buffer::Fog,
        Buffer::BumpEnv,
        Buffer::LodBias,
        Buffer::Subtexel,
        Buffer::PsDraw,
        Buffer::PsInt,
        Buffer::PsBool,
    ] {
        builder.argument(Argument::Buffer(buffer));
    }
    for slot in 0..16 {
        builder.argument(Argument::Texture(TextureKind::Color2d, slot));
        builder.argument(Argument::Sampler(slot));
    }
    builder.argument(Argument::FrontFacing);
    let half = builder.f32(0.5);
    let blend = builder.vector(&[half, half, half, half]);
    for (slot, value) in (0..).zip([color, normal, weight, blend]) {
        builder.output(Output::Color(slot), value);
    }
    builder.output(Output::Depth, half);
    let mask = builder.i32(-1);
    builder.output(Output::SampleMask, mask);
    builder.ret();
    let pixel = emitter.finish().expect("pixel module").bytes().to_vec();

    metal::build(
        &Source::Air(&vertex),
        &Source::Air(&pixel),
        &Targets {
            attributes: 0xFFFF,
            colors: 4,
        },
    );
}

#[test]
fn metal_accepts_a_stage_with_one_or_no_output() {
    let mut emitter = Emitter::new();
    let vertex = vertex(&mut emitter);
    let targets = Targets {
        attributes: 1,
        colors: 0,
    };

    let builder = emitter.begin(Stage::Pixel);
    fixed_pixel_arguments(builder);
    builder.ret();
    let pixel = emitter.finish().expect("pixel module").bytes().to_vec();
    metal::build(&Source::Air(&vertex), &Source::Air(&pixel), &targets);

    let builder = emitter.begin(Stage::Pixel);
    fixed_pixel_arguments(builder);
    let depth = builder.f32(0.5);
    builder.output(Output::Depth, depth);
    builder.ret();
    let pixel = emitter.finish().expect("pixel module").bytes().to_vec();
    metal::build(&Source::Air(&vertex), &Source::Air(&pixel), &targets);
}

/// The `HASH` tag of a vertex module and the hash its caller gets.
///
/// The module declares `attributes` attributes and writes `depth` to `fog_z`.
fn vertex_tag(emitter: &mut Emitter, attributes: u8, depth: f32) -> ([u8; 32], u128) {
    let builder = emitter.begin(Stage::Vertex);
    let position = builder.argument(Argument::Attribute(0));
    for location in 1..attributes {
        builder.argument(Argument::Attribute(location));
    }
    let depth = builder.f32(depth);
    builder.output(Output::Position, position);
    builder.output(Output::FogZ, depth);
    builder.ret();
    let metallib = emitter.finish().expect("vertex module");
    let bytes = metallib.bytes();
    let tag = bytes
        .windows(4)
        .position(|name| name == b"HASH")
        .expect("hash tag");
    let tag = bytes[tag + 6..][..32].try_into().expect("32 bytes");
    (tag, metallib.hash())
}

#[test]
fn the_hash_tag_tells_modules_apart() {
    let mut emitter = Emitter::new();
    let first = vertex_tag(&mut emitter, 1, 0.5);
    let other_body = vertex_tag(&mut emitter, 1, 0.25);
    let other_attributes = vertex_tag(&mut emitter, 2, 0.5);
    assert_ne!(first, other_body);
    assert_ne!(first, other_attributes);
    assert_eq!(first, vertex_tag(&mut emitter, 1, 0.5));
    let (tag, hash) = first;
    assert_eq!(tag[..16], hash.to_le_bytes());
    assert_eq!(tag[16..], hash.to_le_bytes());
}

#[test]
fn an_emission_depends_on_its_input_alone() {
    let mut emitter = Emitter::new();
    let first = [vertex(&mut emitter), pixel(&mut emitter)];
    let again = [vertex(&mut emitter), pixel(&mut emitter)];
    assert_eq!(first, again);
    assert_eq!(first[0], vertex(&mut Emitter::new()));
}
