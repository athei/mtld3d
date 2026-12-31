//! Random pixel shaders of model 2 and 3, and the draws of all.

use super::{
    super::super::{
        program::{ADD, Dst, MAD, MOV, ODEPTH, Program, Reg, VFACE, VPOS, a, c, oc, r, v},
        scene::{Inputs, Random},
    },
    POSITIVE, Profile, SLOTS, Writer, body, definitions, inputs, legacy,
};
use crate::dxso::{DeclUsage, TextureType, VariantFlags, VariantKey};

/// A pixel shader and its draw.
pub struct PixelShader {
    pub program: Program,
    /// The set of attributes, the same for the same number.
    pub set: u64,
    pub variant: VariantKey,
    pub inputs: Inputs,
}

/// Sets of attributes of the generated pixel shaders, few enough to read back once.
pub const INPUT_SETS: u64 = 4;

pub fn pixel(profile: Profile, seed: u64) -> PixelShader {
    if let Some(minor) = profile.legacy() {
        return legacy::pixel(profile, minor, seed);
    }
    let mut random = Random::new(seed);
    let random = &mut random;
    let set = 1 + seed % INPUT_SETS;
    let inputs = inputs(set, random);
    let mut variant = VariantKey::default();
    let mut program = profile.header();
    let has_position = profile == Profile::Ps3 && random.below(2) == 0;
    if profile == Profile::Ps3 {
        // Two of the registers hold a semantic of their own each, one holds two.
        program = program
            .declare(DeclUsage::Texcoord, 0, v(0).all())
            .declare(DeclUsage::Texcoord, 1, v(1).all().centroid())
            .declare(DeclUsage::Color, 0, v(2).all())
            .declare(DeclUsage::Color, 1, v(3).all())
            .declare(DeclUsage::Texcoord, 3, v(4).write(0b0011))
            .declare(DeclUsage::Texcoord, 9, v(4).write(0b1100))
            .declare(DeclUsage::Normal, 0, v(5).all())
            .declare(DeclUsage::Tangent, 1, v(6).all())
            .declare(DeclUsage::Fog, 0, v(7).all())
            .declare_raster(VFACE);
        if has_position {
            program = program.declare_raster(VPOS);
        }
        variant.linked_input_mask = u8::try_from(random.below(4)).expect("two bits");
    } else {
        for index in 0..2 {
            program = program.declare(DeclUsage::Position, 0, v(index).all());
        }
        for index in 0..4 {
            let input = a(index).all();
            let input = if index == 1 { input.centroid() } else { input };
            program = program.declare(DeclUsage::Position, 0, input);
        }
    }
    program = pixel_samplers(program, &mut variant, random);
    program = definitions(program, profile, random);
    let targets = 1 + random.below(4);
    let writes_depth = random.below(4) == 0;
    let body = body(profile, random, |writer| {
        if has_position && writer.one_in(2) {
            let dst = r(1).all();
            writer.op(
                MAD,
                dst,
                &[VPOS.swizzle([0, 1, 0, 1]), c(POSITIVE).lane(1), r(1).read()],
            );
        }
        // The registers no target shows count through another one.
        writer.op(ADD, r(0).all(), &[r(0).read(), r(2).read()]);
        writer.op(ADD, r(1).all(), &[r(1).read(), r(3).read()]);
        let shown = [0, 1, 4, 5].map(r);
        for (index, shown) in (0..).zip(shown).take(targets) {
            if profile == Profile::Ps3 && writer.one_in(3) {
                writer.op(MOV, oc(index).write(0b0101), &[shown.read()]);
                writer.maybe_saturated_rest(oc(index).write(0b1010), shown);
            } else {
                writer.op(MOV, oc(index).all(), &[shown.read()]);
            }
            if profile == Profile::Ps3 && writer.one_in(3) {
                let mask = writer.mask();
                writer.maybe_predicated(MOV, oc(index).write(mask), &[r(6).read()]);
            }
        }
        if writes_depth {
            writer.op(MOV, r(3).all().saturate(), &[r(3).read()]);
            let lane = writer.index(4);
            writer.op(MOV, ODEPTH.all(), &[r(3).lane(lane)]);
            if profile == Profile::Ps3 && writer.one_in(2) {
                // One lane of the predicate decides about the one of the depth.
                let predicate = writer.lane_of_predicate();
                let source = r(3).lane(writer.index(4));
                writer.change(|program| program.op_if(predicate, MOV, ODEPTH.all(), &[source]));
            }
        }
    });
    choose_features(&mut variant, has_position, random);
    PixelShader {
        program: program.append(&body),
        set,
        variant,
        inputs,
    }
}

impl Writer<'_> {
    /// `mov` of a register into the rest of an output, sometimes with a limit.
    fn maybe_saturated_rest(&mut self, dst: Dst, source: Reg) {
        let dst = if self.one_in(2) { dst.saturate() } else { dst };
        self.op(MOV, dst, &[source.read()]);
    }
}

/// Declare the samplers and bind a kind of texture to each.
fn pixel_samplers(mut program: Program, variant: &mut VariantKey, random: &mut Random) -> Program {
    for slot in 0..SLOTS {
        let kind = bind_texture(slot, variant, random);
        program = program.sampler(u32::try_from(slot).expect("a slot"), kind);
    }
    program
}

/// Bind a kind of texture to a slot; returns the type a declaration names.
pub fn bind_texture(slot: usize, variant: &mut VariantKey, random: &mut Random) -> TextureType {
    let bit = 1 << slot;
    match random.below(10) {
        0..2 => {
            variant.cube_sampler_mask |= bit;
            return TextureType::TextureCube;
        }
        2..4 => {
            variant.volume_sampler_mask |= bit;
            return TextureType::Texture3D;
        }
        4 => variant.point_filter_mask |= bit,
        5 => variant.depth_sampler_mask |= bit,
        6 => {
            variant.depth_sampler_mask |= bit;
            variant.depth_fetch_mask |= bit;
            variant.raw_depth_red_mask |= bit * (random.next() % 2);
        }
        7 => {
            variant.fetch4_mask |= bit;
            variant.fetch4_alpha_mask |= bit * (random.next() % 2);
        }
        _ => {}
    }
    TextureType::Texture2D
}

/// The fixed work of the draw: tests, fog, targets and flags.
pub fn choose_features(variant: &mut VariantKey, has_position: bool, random: &mut Random) {
    let mut chance = |count: usize| random.below(count) == 0;
    for (flag, is_set) in [
        (VariantFlags::FLAT_SHADE, chance(5)),
        (VariantFlags::SRGB_WRITE, chance(5)),
        (VariantFlags::POINT_SPRITE, chance(8)),
        (VariantFlags::NO_DEPTH_ATTACHMENT, chance(5)),
        (VariantFlags::LOD_BIAS, chance(3)),
        (VariantFlags::SAMPLE_MASK, chance(8)),
        (VariantFlags::VPOS_SCALE, has_position && chance(3)),
        (VariantFlags::FOG_SOURCE_W, chance(2)),
    ] {
        variant.flags.set(flag, is_set);
    }
    let small = |random: &mut Random, end| u8::try_from(random.below(end)).expect("a small number");
    if random.below(3) == 0 {
        variant.alpha_func = 2 + small(random, 7);
    }
    match random.below(6) {
        0 => variant.flags.insert(VariantFlags::VERTEX_FOG),
        1 | 2 => variant.fog_table_mode = 1 + small(random, 3),
        _ => {}
    }
    variant.color_out_mask = if random.below(2) == 0 {
        0b1111
    } else {
        small(random, 256)
    };
    variant.sample_mask = 1 + 2 * small(random, 8);
}
