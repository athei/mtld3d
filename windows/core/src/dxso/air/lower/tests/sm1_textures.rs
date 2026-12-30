//! The texture instructions of `ps_1_x`.
//!
//! The expected numbers are what D3D9 defines, not what the twin draws.

use mtld3d_shared::mtl::PS_BUMP_ENV_SLOT;

use super::{
    program::{
        BEM, CND, MOV, PHASE, PROJECTED, TEXBEM, TEXBEML, TEXCOORD, TEXDEPTH, TEXDP3, TEXDP3TEX,
        TEXKILL, TEXLD, TEXM3X2DEPTH, TEXM3X2PAD, TEXM3X2TEX, TEXM3X3, TEXM3X3PAD, TEXM3X3SPEC,
        TEXM3X3TEX, TEXM3X3VSPEC, TEXREG2AR, TEXREG2GB, TEXREG2RGB, a, r, s,
    },
    *,
};
use crate::dxso::{
    TextureType, VariantFlags,
    air::tests::{
        disassembly::Module,
        metal::{CLEAR, Image},
    },
};

const RGB: u32 = 0b0111;
/// The source modifier that gives twice the distance from one half.
const SIGNED: u32 = 4;
const BY_W: u32 = 10;

/// The texel of the 2D test texture a coordinate selects.
fn texel(u: f32, v: f32) -> [f32; 4] {
    Image::varied_texel([place(u, 8), place(v, 4)], 0)
}

/// What the volume test texture tells about a coordinate: the texel's place.
fn volume_texel(u: f32, v: f32, w: f32) -> [f32; 4] {
    let lanes = [place(u, 8), place(v, 4), place(w, 2), 0];
    lanes.map(|lane| f32::from(u8::try_from(lane).expect("a small number")))
}

/// The texel of `size` a repeated coordinate selects.
fn place(coordinate: f32, size: u8) -> usize {
    let size = f32::from(size);
    let at = (coordinate - coordinate.floor()) * size;
    (0..8_u8)
        .rfind(|&step| f32::from(step) <= at)
        .expect("a texel")
        .into()
}

fn inputs(coordinates: &[[f32; 4]]) -> Inputs {
    let mut inputs = Inputs::new(1);
    for (index, &coordinate) in coordinates.iter().enumerate() {
        inputs.set_coordinate(index, coordinate);
    }
    inputs
}

fn volume(slot: u8) -> VariantKey {
    VariantKey {
        volume_sampler_mask: 1 << slot,
        ..VariantKey::default()
    }
}

/// The result of a texture register as the colour.
fn shown(program: Program, index: u32) -> Program {
    program.op(MOV, r(0).all(), &[a(index).read()])
}

/// The first pixel, equal in both shaders; `None` without a Metal device.
fn drawn(name: &str, program: &Program, variant: VariantKey, inputs: &Inputs) -> Option<[f32; 4]> {
    let targets = agree(name, &program.parse(), variant, inputs)?;
    Some(targets[0][0])
}

/// Draw a sample of stage 0 and judge it by a `ps_2_0` shader that samples the same.
fn sampled(
    name: &str,
    program: &Program,
    variant: VariantKey,
    inputs: &Inputs,
) -> Option<[f32; 4]> {
    let is_projected = variant.tt_projected_mask != 0 && program.parse().minor < 4;
    let control = if is_projected { PROJECTED } else { 0 };
    let equal = Program::pixel(2)
        .declare(DeclUsage::Position, 0, a(0).all())
        .sampler(0, TextureType::Texture2D)
        .op(TEXLD | control, r(0).all(), &[a(0).read(), s(0).read()])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    let targets = agree(name, &program.parse(), variant, inputs)?;
    reference::assert_pixels(name, &equal.parse(), variant, inputs, &targets);
    Some(targets[0][0])
}

/// The pixels of the AIR shader, whatever the twin draws.
fn pixels(name: &str, program: &Program, variant: VariantKey, inputs: &Inputs) -> Option<Pixels> {
    let comparison = scene::compare_pixel(&mut Emitter::new(), &program.parse(), variant, inputs);
    let comparison = comparison.unwrap_or_else(|error| panic!("{name}: {error:?}"))?;
    Some(comparison.air)
}

#[test]
fn tex_samples_the_stage_of_its_register() {
    let coordinates = [[0.3125, 0.375, 0.75, 1.0], [0.6875, 0.875, 0.75, 1.0]];
    let inputs = inputs(&coordinates);
    for minor in 1..=3 {
        let program = shown(Program::pixel_1(minor).op(TEXLD, a(1).all(), &[]), 1);
        let variant = VariantKey::default();
        let Some(color) = drawn("tex", &program, variant, &inputs) else {
            return;
        };
        assert_close("tex", color, texel(0.6875, 0.875));
        let Some(color) = drawn("tex of a volume", &program, volume(1), &inputs) else {
            return;
        };
        assert_close("tex of a volume", color, [5.0, 3.0, 1.0, 0.0]);
    }
}

/// A write to some lanes of a sampled register keeps the texel in the others.
#[test]
fn a_partial_write_keeps_the_texel() {
    let mut inputs = inputs(&[[0.3125, 0.375, 0.75, 0.875]]);
    inputs.set(0, [0.25, 0.5, 0.75, 0.0625]);
    let [red, green, blue, alpha] = texel(0.3125, 0.375);
    for (mask, expected) in [
        (RGB, [0.25, 0.5, 0.75, alpha]),
        (0b1000, [red, green, blue, 0.0625]),
    ] {
        for minor in 1..=3 {
            let program = Program::pixel_1(minor).op(TEXLD, a(0).all(), &[]).op(
                MOV,
                a(0).write(mask),
                &[c(0).read()],
            );
            let program = shown(program, 0);
            let Some(color) = drawn("partial", &program, VariantKey::default(), &inputs) else {
                return;
            };
            assert_close("partial", color, expected);
        }
    }
}

/// `texld` of `ps_1_4` samples the stage of its destination at any register.
#[test]
fn texld_samples_at_the_register_it_names() {
    let inputs = inputs(&[[0.3125, 0.375, 0.75, 1.0], [1.25, 1.75, 0.0, 2.0]]);
    let program = Program::pixel_1(4).op(TEXLD, r(0).all(), &[a(0).read()]);
    let variant = VariantKey::default();
    let Some(color) = drawn("texld", &program, variant, &inputs) else {
        return;
    };
    assert_close("texld", color, texel(0.3125, 0.375));

    let program = Program::pixel_1(4).op(
        TEXLD,
        r(0).all(),
        &[a(1).swizzle([0, 1, 3, 3]).modifier(BY_W)],
    );
    let Some(color) = drawn("texld _dw", &program, variant, &inputs) else {
        return;
    };
    assert_close("texld _dw", color, texel(0.625, 0.875));

    let program = Program::pixel_1(4)
        .op(TEXLD, r(1).all(), &[a(0).read()])
        .bare(PHASE, &[])
        .op(TEXLD, r(2).all(), &[r(1).read()])
        .op(MOV, r(0).all(), &[r(2).read()]);
    let Some(color) = drawn("dependent texld", &program, volume(2), &inputs) else {
        return;
    };
    let [x, y, z, _] = texel(0.3125, 0.375);
    assert_close("dependent texld", color, volume_texel(x, y, z));
}

/// `D3DTTFF_PROJECTED` divides by the last lane up to `ps_1_3`, and not for a cube.
#[test]
fn a_projected_stage_divides_its_coordinate() {
    let coordinates = [
        [0.75, 0.25, 0.5, 2.0],
        [0.75, 0.25, 0.5, 2.0],
        [0.75, 0.25, 0.5, 0.0],
        [0.75, 0.25, 0.5, -2.0],
    ];
    let inputs = inputs(&coordinates);
    let projected = VariantKey {
        tt_projected_mask: 0b1111,
        ..VariantKey::default()
    };
    let tex = |index| shown(Program::pixel_1(1).op(TEXLD, a(index).all(), &[]), index);
    let in_volume = VariantKey {
        volume_sampler_mask: 0b010,
        ..projected
    };
    let in_cube = VariantKey {
        cube_sampler_mask: 0b1000,
        ..projected
    };
    for (name, program, variant, expected) in [
        ("2D", tex(0), projected, texel(0.375, 0.125)),
        (
            "other stage",
            tex(1),
            VariantKey {
                tt_projected_mask: 1,
                ..projected
            },
            texel(0.75, 0.25),
        ),
        (
            "volume",
            tex(1),
            in_volume,
            volume_texel(0.375, 0.125, 0.25),
        ),
        ("zero", tex(2), projected, texel(0.0, 0.0)),
        ("cube", tex(3), in_cube, [0.0, 1.0, 0.0, 0.0]),
        (
            "ps_1_4",
            Program::pixel_1(4).op(TEXLD, r(0).all(), &[a(0).read()]),
            projected,
            texel(0.75, 0.25),
        ),
    ] {
        let Some(color) = drawn(name, &program, variant, &inputs) else {
            return;
        };
        assert_close(name, color, expected);
    }
}

/// A depth texture compares with the third lane, which a projection divides too.
#[test]
fn a_depth_texture_compares() {
    for coordinate in [[0.3125, 0.375, 0.05, 1.0], [0.625, 0.75, 1.9, 2.0]] {
        for projected in [0, 1] {
            let variant = VariantKey {
                depth_sampler_mask: 1,
                tt_projected_mask: projected,
                ..VariantKey::default()
            };
            let program = shown(Program::pixel_1(1).op(TEXLD, a(0).all(), &[]), 0);
            if sampled("tex", &program, variant, &inputs(&[coordinate])).is_none() {
                return;
            }
            let program = Program::pixel_1(4).op(TEXLD, r(0).all(), &[a(0).read()]);
            if sampled("texld", &program, variant, &inputs(&[coordinate])).is_none() {
                return;
            }
        }
    }
}

/// A sample has what the renderer adds to every sample of its slot.
#[test]
fn a_sample_has_the_state_of_its_slot() {
    let plain = VariantKey::default();
    let biased = VariantKey {
        flags: VariantFlags::LOD_BIAS,
        ..plain
    };
    let gathered = VariantKey {
        fetch4_mask: 0b1,
        fetch4_alpha_mask: 0b1,
        ..plain
    };
    let points = VariantKey {
        point_filter_mask: 0b1,
        ..plain
    };
    let of_depth = |variant| VariantKey {
        depth_sampler_mask: 0b1,
        ..variant
    };
    let tex = shown(Program::pixel_1(1).op(TEXLD, a(0).all(), &[]), 0);
    let texld = Program::pixel_1(4).op(TEXLD, r(0).all(), &[a(0).read()]);
    let first = |variant, seed| {
        let result = sampled("state", &tex, variant, &Inputs::new(seed))?;
        sampled("state", &texld, variant, &Inputs::new(seed))?;
        Some(result)
    };
    for (name, variant, other) in [
        ("bias", biased, plain),
        ("bias of a depth", of_depth(biased), plain),
        ("fetch4", gathered, plain),
        ("points", points, plain),
    ] {
        let mut is_other = false;
        for seed in 1..5 {
            let (Some(result), Some(other)) = (first(variant, seed), first(other, seed)) else {
                return;
            };
            is_other |= result.map(f32::to_bits) != other.map(f32::to_bits);
        }
        assert!(is_other, "{name}: the state changes nothing");
    }
}

/// `texcoord` limits the coordinate and has alpha one, `texcrd` copies it.
#[test]
fn a_coordinate_as_colour() {
    let mut inputs = inputs(&[[1.5, -0.5, 0.25, 0.5]]);
    inputs.set(0, [0.125; 4]);
    let variant = VariantKey {
        tt_projected_mask: 1,
        ..VariantKey::default()
    };
    for minor in 1..=3 {
        let program = shown(Program::pixel_1(minor).op(TEXCOORD, a(0).all(), &[]), 0);
        let Some(color) = drawn("texcoord", &program, variant, &inputs) else {
            return;
        };
        assert_close("texcoord", color, [1.0, 0.0, 0.25, 1.0]);
    }
    let program = Program::pixel_1(4).op(MOV, r(0).all(), &[c(0).read()]).op(
        TEXCOORD,
        r(0).write(RGB),
        &[a(0).read()],
    );
    let Some(color) = drawn("texcrd", &program, variant, &inputs) else {
        return;
    };
    assert_close("texcrd", color, [1.5, -0.5, 0.25, 0.125]);
}

/// `texkill` tests three lanes: of the coordinate, or in `ps_1_4` of the register.
#[test]
fn texkill_tests_the_first_three_lanes() {
    for (coordinate, is_drawn) in [
        ([0.25, 0.25, 0.25, 0.25], true),
        ([0.0, 0.0, 0.0, 0.0], true),
        ([-0.25, 0.25, 0.25, 0.25], false),
        ([0.25, -0.25, 0.25, 0.25], false),
        ([0.25, 0.25, -0.25, 0.25], false),
        ([0.25, 0.25, 0.25, -0.25], true),
    ] {
        let inputs = inputs(&[coordinate]);
        let finish = |program: Program| program.op(MOV, r(0).all(), &[c(0).read()]);
        for (name, program) in [
            (
                "coordinate",
                Program::pixel_1(1).op(TEXKILL, a(0).all(), &[]),
            ),
            (
                "coordinate behind a sample",
                Program::pixel_1(3)
                    .op(TEXLD, a(0).all(), &[])
                    .op(TEXKILL, a(0).all(), &[]),
            ),
            (
                "register",
                Program::pixel_1(4)
                    .op(TEXCOORD, r(1).write(RGB), &[a(0).read()])
                    .bare(PHASE, &[])
                    .op(TEXKILL, r(1).all(), &[]),
            ),
            (
                "coordinate in ps_1_4",
                Program::pixel_1(4).op(TEXKILL, a(0).all(), &[]),
            ),
        ] {
            let variant = VariantKey::default();
            let Some(targets) = pixels(name, &finish(program), variant, &inputs) else {
                return;
            };
            let result = targets[0][0][3].to_bits() != CLEAR.to_bits();
            assert_eq!(result, is_drawn, "{name}: {coordinate:?}");
        }
    }
}

/// The bump environment of stage 1 or 2, with other numbers everywhere else.
fn with_bump(mut inputs: Inputs, stage: usize) -> Inputs {
    inputs.bump = [[9.0; 4]; 16];
    inputs.bump[stage * 2] = [0.25, 0.25, 1.0, 0.5];
    inputs.bump[stage * 2 + 1] = [2.0, 0.75, 9.0, 9.0];
    inputs
}

/// The matrix moves the coordinate by (0.375, 0.25), and a projection leaves the move alone.
#[test]
fn texbem_moves_the_coordinate() {
    let program = shown(
        Program::pixel_1(1)
            .op(TEXCOORD, a(0).all(), &[])
            .op(TEXBEM, a(1).all(), &[a(0).read()]),
        1,
    );
    let offset = [0.5, 0.25, 0.5, 1.0];
    for (name, coordinate, projected) in [
        ("texbem", [0.0625, 0.125, 0.0, 1.0], 0),
        ("texbem not projected", [0.0625, 0.125, 0.0, 2.0], 0),
        ("texbem projected", [0.125, 0.25, 0.0, 2.0], 0b10),
    ] {
        let variant = VariantKey {
            tt_projected_mask: projected,
            ..VariantKey::default()
        };
        let inputs = with_bump(inputs(&[offset, coordinate]), 1);
        let Some(color) = drawn(name, &program, variant, &inputs) else {
            return;
        };
        assert_close(name, color, texel(0.4375, 0.375));
    }
}

/// Every stage up to the last has a matrix.
#[test]
fn texbem_takes_the_matrix_of_its_stage() {
    for stage in 1..8 {
        let program = shown(
            Program::pixel_1(1).op(TEXCOORD, a(0).all(), &[]).op(
                TEXBEM,
                a(stage).all(),
                &[a(0).read()],
            ),
            stage,
        );
        let stage = stage as usize;
        let mut inputs = with_bump(inputs(&[[0.5, 0.25, 0.5, 1.0]]), stage);
        inputs.set_coordinate(stage, [0.0625, 0.125, 0.0, 1.0]);
        let name = format!("stage {stage}");
        let Some(color) = drawn(&name, &program, VariantKey::default(), &inputs) else {
            return;
        };
        assert_close(&name, color, texel(0.4375, 0.375));
    }
}

/// A draw without a bump environment binds no buffer for it.
#[test]
fn only_a_bump_instruction_reads_the_bump_environment() {
    let slot = format!("!\"air.location_index\", i32 {PS_BUMP_ENV_SLOT},");
    for (opcode, is_read) in [(TEXBEM, true), (TEXBEML, true), (TEXREG2AR, false)] {
        let program =
            Program::pixel_1(1)
                .op(TEXLD, a(0).all(), &[])
                .op(opcode, a(1).all(), &[a(0).read()]);
        let mut emitter = Emitter::new();
        let module = emitter.pixel(&program.parse(), VariantKey::default());
        let module = Module::new(module.expect("AIR").bytes());
        let signature = module.signature("air.fragment");
        let has_buffer = signature.iter().any(|node| node.contains(&slot));
        assert_eq!(has_buffer, is_read, "opcode {opcode}");
    }
}

/// The divisor zero gives the coordinate zero, which the matrix still moves.
#[test]
fn texbem_moves_a_coordinate_projected_by_zero() {
    let program = shown(
        Program::pixel_1(1)
            .op(TEXCOORD, a(0).all(), &[])
            .op(TEXBEM, a(1).all(), &[a(0).read()]),
        1,
    );
    let variant = VariantKey {
        tt_projected_mask: 0b10,
        ..VariantKey::default()
    };
    let coordinates = [[0.625, 0.375, 0.0, 1.0], [0.75, 0.5, 0.0, 0.0]];
    let inputs = with_bump(inputs(&coordinates), 1);
    let Some(color) = drawn("texbem", &program, variant, &inputs) else {
        return;
    };
    assert_close("texbem", color, texel(0.531_25, 0.343_75));
}

/// All four lanes have the luminance, which has no limit.
#[test]
fn texbeml_scales_by_the_luminance() {
    let program = shown(
        Program::pixel_1(1)
            .op(TEXCOORD, a(0).all(), &[])
            .op(TEXBEML, a(1).all(), &[a(0).read()]),
        1,
    );
    let coordinates = [[0.5, 0.25, 0.5, 1.0], [0.0625, 0.125, 0.0, 1.0]];
    let inputs = with_bump(inputs(&coordinates), 1);
    let variant = VariantKey::default();
    let Some(targets) = pixels("texbeml", &program, variant, &inputs) else {
        return;
    };
    let expected = texel(0.4375, 0.375).map(|lane| lane * 1.75);
    assert_close("texbeml", targets[0][0], expected);
}

/// `bem` adds the moved lanes to its first operand, with the matrix of its destination.
#[test]
fn bem_computes_a_coordinate() {
    let mut inputs = with_bump(inputs(&[[0.5, 0.25, 0.0, 1.0]]), 2);
    inputs.set(0, [0.0625, 0.125, 0.75, 1.0]);
    let program = Program::pixel_1(4)
        .op(TEXCOORD, r(1).write(RGB), &[a(0).read()])
        .op(MOV, r(2).all(), &[c(0).read()])
        .op(BEM, r(2).write(0b0011), &[c(0).read(), r(1).read()])
        .op(MOV, r(0).all(), &[r(2).read()]);
    let Some(color) = drawn("bem", &program, VariantKey::default(), &inputs) else {
        return;
    };
    assert_close("bem", color, [0.4375, 0.375, 0.75, 1.0]);
}

#[test]
fn a_colour_as_coordinate() {
    let inputs = inputs(&[[0.3125, 0.375, 0.0, 1.0], [0.0; 4]]);
    let [red, green, blue, alpha] = texel(0.3125, 0.375);
    let program = |minor, opcode, source| {
        shown(
            Program::pixel_1(minor)
                .op(TEXLD, a(0).all(), &[])
                .op(opcode, a(1).all(), &[source]),
            1,
        )
    };
    let source = a(0).read();
    let plain = VariantKey::default();
    let twice = |lane: f32| lane.mul_add(2.0, -1.0);
    for (name, program, variant, expected) in [
        (
            "texreg2ar",
            program(1, TEXREG2AR, source),
            plain,
            texel(alpha, red),
        ),
        (
            "texreg2gb",
            program(1, TEXREG2GB, source),
            plain,
            texel(green, blue),
        ),
        (
            "texreg2gb _bx2",
            program(3, TEXREG2GB, source.modifier(SIGNED)),
            plain,
            texel(twice(green), twice(blue)),
        ),
        (
            "texreg2rgb",
            program(2, TEXREG2RGB, source),
            volume(1),
            volume_texel(red, green, blue),
        ),
    ] {
        let Some(color) = drawn(name, &program, variant, &inputs) else {
            return;
        };
        assert_close(name, color, expected);
    }
}

/// A vector and three rows of a matrix, in the coordinates 0 to 3.
///
/// The products are 0.4375, 0.875 and 0.625.
const MATRIX: [[f32; 4]; 4] = [
    [0.5, 0.25, 0.75, 1.0],
    [0.5, 0.0, 0.25, 0.75],
    [0.25, 0.0, 1.0, -0.5],
    [0.75, 1.0, 0.0, 1.0],
];

/// Load the vector, then apply `opcodes` to stages 1 and up.
fn transformed(minor: u32, opcodes: &[u32], more: &[Src]) -> Program {
    let start = Program::pixel_1(minor).op(TEXCOORD, a(0).all(), &[]);
    let last = opcodes.len();
    (1..).zip(opcodes).fold(start, |program, (stage, &opcode)| {
        let mut sources = vec![a(0).read()];
        if stage as usize == last {
            sources.extend(more);
        }
        program.op(opcode, a(stage).all(), &sources)
    })
}

#[test]
fn a_matrix_makes_the_coordinate() {
    let mut inputs = inputs(&MATRIX);
    let (u, v, w) = (0.4375, 0.875, 0.625);
    let plain = VariantKey::default();
    let two = shown(transformed(1, &[TEXM3X2PAD, TEXM3X2TEX], &[]), 2);
    let three = shown(
        transformed(1, &[TEXM3X3PAD, TEXM3X3PAD, TEXM3X3TEX], &[]),
        3,
    );
    let only = shown(transformed(2, &[TEXM3X3PAD, TEXM3X3PAD, TEXM3X3], &[]), 3);
    let cube = VariantKey {
        cube_sampler_mask: 0b1000,
        ..plain
    };
    for (name, program, variant, expected) in [
        ("texm3x2tex", &two, plain, texel(u, v)),
        ("texm3x3tex", &three, volume(3), volume_texel(u, v, w)),
        // Face 2 looks along y: x / y = 0.5 and z / y = 0.714.
        ("texm3x3tex of a cube", &three, cube, [3.0, 3.0, 2.0, 0.0]),
        ("texm3x3", &only, plain, [u, v, w, 1.0]),
        (
            "texdp3",
            &shown(transformed(2, &[TEXDP3], &[]), 1),
            plain,
            [u; 4],
        ),
        (
            "texdp3tex",
            &shown(transformed(2, &[TEXDP3TEX], &[]), 1),
            plain,
            texel(u, 0.0),
        ),
    ] {
        let Some(color) = drawn(name, program, variant, &inputs) else {
            return;
        };
        assert_close(name, color, expected);
    }
    inputs.set_coordinate(0, [0.75, 0.625, 0.875, 1.0]);
    let signed = shown(
        Program::pixel_1(1)
            .op(TEXCOORD, a(0).all(), &[])
            .op(TEXM3X2PAD, a(1).all(), &[a(0).read().modifier(SIGNED)])
            .op(TEXM3X2TEX, a(2).all(), &[a(0).read().modifier(SIGNED)]),
        2,
    );
    let Some(color) = drawn("_bx2", &signed, plain, &inputs) else {
        return;
    };
    assert_close("_bx2", color, texel(u, v));
}

/// A product past the largest number stays infinite through the choice of `cnd`.
#[test]
fn cnd_chooses_an_infinite_product() {
    let mut inputs = inputs(&[[1.0; 4], [3e38; 4]]);
    inputs.set(0, [0.25, 0.5, 0.75, 1.0]);
    let program = |alpha: Src| {
        Program::pixel_1(2)
            .op(TEXCOORD, a(0).all(), &[])
            .op(TEXDP3, a(1).all(), &[a(0).read()])
            .op(MOV, r(0).all(), &[alpha])
            .op(CND, r(0).all(), &[r(0).lane(3), a(1).read(), c(0).read()])
    };
    let variant = VariantKey::default();
    let mut emitter = Emitter::new();
    let metallib = emitter.pixel(&program(c(0).lane(3)).parse(), variant);
    let module = Module::new(metallib.expect("a stage").bytes());
    let attributes = module.function_attributes(&module.functions()[0]);
    assert!(
        attributes.contains(r#""no-infs-fp-math"="false""#),
        "{attributes}"
    );
    for (alpha, expected) in [
        (c(0).lane(3), [f32::INFINITY; 4]),
        (c(0).lane(0), [0.25, 0.5, 0.75, 1.0]),
    ] {
        let Some(targets) = pixels("cnd", &program(alpha), variant, &inputs) else {
            return;
        };
        assert_eq!(targets[0][0], expected);
    }
}

/// The reflection of the eye at the normal (0.4375, 0.875, 0.625), which has no unit length.
#[test]
fn a_matrix_reflects_the_eye() {
    let mut inputs = inputs(&MATRIX);
    inputs.set(0, [0.75, -0.5, 1.0, 0.0]);
    let reflected = |eye: [f32; 3]| {
        let normal = [0.4375_f32, 0.875, 0.625];
        let along: f32 = normal.iter().zip(eye).map(|(n, e)| n * e).sum();
        let square: f32 = normal.iter().map(|n| n * n).sum();
        let [x, y, z] = [0, 1, 2].map(|at| (2.0 * along / square).mul_add(normal[at], -eye[at]));
        volume_texel(x, y, z)
    };
    let pads = [TEXM3X3PAD, TEXM3X3PAD];
    let spec = transformed(1, &[pads[0], pads[1], TEXM3X3SPEC], &[c(0).read()]);
    let vspec = transformed(1, &[pads[0], pads[1], TEXM3X3VSPEC], &[]);
    for (name, program, expected) in [
        ("texm3x3spec", spec, reflected([0.75, -0.5, 1.0])),
        ("texm3x3vspec", vspec, reflected([0.75, -0.5, 1.0])),
    ] {
        let Some(color) = drawn(name, &shown(program, 3), volume(3), &inputs) else {
            return;
        };
        assert_close(name, color, expected);
    }
    inputs.set(0, [-0.25, 1.0, 0.5, 0.0]);
    let spec = transformed(1, &[pads[0], pads[1], TEXM3X3SPEC], &[c(0).read()]);
    let Some(color) = drawn("other eye", &shown(spec, 3), volume(3), &inputs) else {
        return;
    };
    assert_close("other eye", color, reflected([-0.25, 1.0, 0.5]));
}

/// The depth is the quotient of the two rows from zero to one, and one for the divisor zero.
#[test]
fn texm3x2depth_replaces_the_depth() {
    let program =
        transformed(3, &[TEXM3X2PAD, TEXM3X2DEPTH], &[]).op(MOV, r(0).all(), &[c(0).read()]);
    for (first, second, expected) in [
        (0.25, 0.5, 0.5),
        (0.25, 2.0, 0.125),
        (0.75, 0.5, 1.0),
        (-0.25, 0.5, 0.0),
        (-0.25, -0.5, 0.5),
        (0.25, 0.0, 1.0),
        (-0.25, 0.0, 1.0),
    ] {
        let inputs = inputs(&[
            [1.0, 0.0, 0.0, 0.0],
            [first, 9.0, 9.0, 9.0],
            [second, 9.0, 9.0, 9.0],
        ]);
        let name = format!("{first} by {second}");
        let Some(targets) = pixels(&name, &program, VariantKey::default(), &inputs) else {
            return;
        };
        let depth = targets[4][0][0];
        assert!(is_close(depth, expected), "{name}: {depth}, not {expected}");
    }
}

/// The divisor counts as one at most.
#[test]
fn texdepth_replaces_the_depth() {
    let program = Program::pixel_1(4)
        .op(TEXCOORD, r(5).write(RGB), &[a(0).read()])
        .bare(PHASE, &[])
        .op(TEXDEPTH, r(5).all(), &[])
        .op(MOV, r(0).all(), &[c(0).read()]);
    for (first, second, expected) in [
        (0.25, 0.5, 0.5),
        (0.25, 2.0, 0.25),
        (0.75, 0.5, 1.0),
        (-0.25, 0.5, 0.0),
        (0.25, 0.0, 1.0),
        (0.0, 0.0, 1.0),
        (-0.25, 0.0, 1.0),
    ] {
        let inputs = inputs(&[[first, second, 9.0, 9.0]]);
        let name = format!("{first} by {second}");
        let Some(targets) = pixels(&name, &program, VariantKey::default(), &inputs) else {
            return;
        };
        let depth = targets[4][0][0];
        assert!(is_close(depth, expected), "{name}: {depth}, not {expected}");
    }
}
