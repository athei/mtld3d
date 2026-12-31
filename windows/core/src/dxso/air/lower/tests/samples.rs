//! Every form of a sample with every kind of texture and variant.

use super::{
    program::{BIASED, MOV, PROJECTED, TEXLD, TEXLDD, TEXLDL, o, oc, r, s, v},
    *,
};
use crate::dxso::{TextureType, VariantFlags};

/// The slot the shaders sample; not the first, so a wrong slot shows.
const SLOT: u32 = 3;
const BIT: u16 = 1 << SLOT;

/// The sample forms with the operands that follow the sampler.
fn forms() -> [(&'static str, u32, Vec<Src>); 5] {
    [
        ("texld", TEXLD, vec![]),
        ("texldp", TEXLD | PROJECTED, vec![]),
        ("texldb", TEXLD | BIASED, vec![]),
        ("texldl", TEXLDL, vec![]),
        (
            "texldd",
            TEXLDD,
            vec![v(1).read(), v(2).swizzle([1, 0, 2, 3])],
        ),
    ]
}

/// What the variant says about the slot.
fn bindings() -> [(&'static str, VariantKey); 13] {
    let key = VariantKey::default();
    let depth = VariantKey {
        depth_sampler_mask: BIT,
        ..key
    };
    [
        ("2D", key),
        (
            "cube",
            VariantKey {
                cube_sampler_mask: BIT,
                ..key
            },
        ),
        (
            "volume",
            VariantKey {
                volume_sampler_mask: BIT,
                ..key
            },
        ),
        (
            "point",
            VariantKey {
                point_filter_mask: BIT,
                ..key
            },
        ),
        (
            "point cube",
            VariantKey {
                cube_sampler_mask: BIT,
                point_filter_mask: BIT,
                ..key
            },
        ),
        (
            "point elsewhere",
            VariantKey {
                point_filter_mask: BIT << 1,
                ..key
            },
        ),
        ("compare", depth),
        (
            "raw depth",
            VariantKey {
                depth_fetch_mask: BIT,
                ..depth
            },
        ),
        (
            "raw red depth",
            VariantKey {
                depth_fetch_mask: BIT,
                raw_depth_red_mask: BIT,
                ..depth
            },
        ),
        (
            "fetch4",
            VariantKey {
                fetch4_mask: BIT,
                ..key
            },
        ),
        (
            "fetch4 alpha",
            VariantKey {
                fetch4_mask: BIT,
                fetch4_alpha_mask: BIT,
                ..key
            },
        ),
        (
            "fetch4 depth",
            VariantKey {
                fetch4_mask: BIT,
                fetch4_alpha_mask: BIT,
                depth_fetch_mask: BIT,
                ..depth
            },
        ),
        (
            "depth over cube",
            VariantKey {
                cube_sampler_mask: BIT,
                volume_sampler_mask: BIT,
                ..depth
            },
        ),
    ]
}

fn sampling(opcode: u32, sampler: Src, more: &[Src]) -> Program {
    let sources: Vec<_> = [v(0).swizzle([1, 0, 2, 3]), sampler]
        .into_iter()
        .chain(more.iter().copied())
        .collect();
    let program = pixel_with_inputs().sampler(SLOT, TextureType::Texture2D);
    let program = if more.is_empty() {
        program.op(opcode, r(0).all(), &sources)
    } else {
        program.op_on_copies(4, opcode, r(0).all(), &sources)
    };
    program.op(MOV, oc(0).all(), &[r(0).read()])
}

/// The twin of `texldd` does not compile where the key names a depth texture and a cube.
fn has_twin(opcode: u32, variant: VariantKey) -> bool {
    opcode != TEXLDD || variant.depth_sampler_mask & variant.cube_sampler_mask == 0
}

#[test]
fn every_sample_form_reads_every_kind_of_texture() {
    for (binding, variant) in bindings() {
        for flags in [VariantFlags::empty(), VariantFlags::LOD_BIAS] {
            let forms = forms().into_iter();
            for (form, opcode, more) in forms.filter(|form| has_twin(form.1, variant)) {
                let name = format!("{form} {binding} {flags:?}");
                let program = sampling(opcode, s(SLOT).read(), &more).parse();
                let variant = VariantKey { flags, ..variant };
                for seed in 1..3 {
                    agree(&name, &program, variant, &Inputs::new(seed));
                }
            }
        }
    }
}

#[test]
fn a_sample_result_goes_through_the_swizzle_of_the_sampler() {
    let sampler = s(SLOT).swizzle([2, 3, 0, 1]);
    for (binding, variant) in bindings() {
        let name = format!("swizzle {binding}");
        let program = sampling(TEXLD, sampler, &[]).parse();
        agree(&name, &program, variant, &Inputs::new(4));
    }
    let program = pixel_with_inputs()
        .sampler(SLOT, TextureType::Texture2D)
        .op(TEXLD, r(0).write(0b1010), &[v(0).read(), sampler])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    agree(
        "masked",
        &program.parse(),
        VariantKey::default(),
        &Inputs::new(4),
    );
}

#[test]
fn a_shader_samples_all_sixteen_slots_and_reads_the_whole_file() {
    let mut program = pixel_with_inputs();
    for slot in 0..16 {
        program = program.sampler(slot, TextureType::Texture2D);
    }
    for slot in 0..16 {
        program = program
            .op(TEXLD, r(1).all(), &[v(slot % 4).read(), s(slot).read()])
            .op(
                program::MAD,
                r(0).all(),
                &[r(1).read(), c(slot).read(), r(0).read()],
            );
    }
    program = program.op(MOV, r(2).all(), &[c(223).read()]);
    for index in 16..224 {
        program = program.op(
            program::MAD,
            r(0).all(),
            &[r(0).swizzle([1, 2, 3, 0]), r(2).lane(0), c(index).read()],
        );
    }
    let program = program.op(MOV, oc(0).all(), &[r(0).read()]);
    let variant = VariantKey {
        cube_sampler_mask: 0b0000_0000_1001_0010,
        volume_sampler_mask: 0b0100_0001_0000_0100,
        depth_sampler_mask: 0b1000_0010_0000_1000,
        depth_fetch_mask: 0b1000_0000_0000_0000,
        ..VariantKey::default()
    };
    let mut inputs = Inputs::new(1);
    inputs.set(223, [0.5; 4]);
    agree("sixteen samplers", &program.parse(), variant, &inputs);
}

/// `ps_2_0` samples the texture coordinates by number.
#[test]
fn model_2_reads_the_coordinates_without_a_semantic() {
    let program = Program::pixel(2)
        .declare(DeclUsage::Position, 0, program::a(0).all())
        .declare(DeclUsage::Position, 0, program::a(5).all())
        .declare(DeclUsage::Position, 0, v(0).all())
        .declare(DeclUsage::Position, 0, v(1).all())
        .sampler(0, TextureType::Texture2D)
        .op(TEXLD, r(0).all(), &[program::a(5).read(), s(0).read()])
        .op_on_copies(
            4,
            program::MAD,
            r(0).all(),
            &[r(0).read(), program::a(0).read(), v(1).read()],
        )
        .op(program::ADD, r(0).all(), &[r(0).read(), v(0).read()])
        .op(MOV, oc(0).all(), &[r(0).read()]);
    agree(
        "ps_2_0",
        &program.parse(),
        VariantKey::default(),
        &Inputs::new(6),
    );
}

/// A draw without vertex textures binds no table for them.
#[test]
fn a_vertex_shader_without_a_sampler_has_no_level_table() {
    let program = Program::vertex(3)
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Position, 0, v(0).all())
        .op(MOV, o(0).all(), &[v(0).read()])
        .parse();
    let mut emitter = Emitter::new();
    let mut module = |lod_table| {
        let kinds = VsSamplerKinds {
            lod_table,
            ..PLAIN.2
        };
        let module = emitter.vertex(&program, u16::MAX, 0, kinds);
        module.expect("AIR").bytes().to_vec()
    };
    assert!(module(true) == module(false), "the table is an argument");
}

#[test]
fn a_vertex_shader_samples_at_the_level_it_names() {
    let program = Program::vertex(3)
        .declare(DeclUsage::Position, 0, o(0).all())
        .declare(DeclUsage::Texcoord, 0, o(1).all())
        .declare(DeclUsage::Texcoord, 1, o(2).all())
        .declare(DeclUsage::Position, 0, v(0).all())
        .declare(DeclUsage::Texcoord, 0, v(1).all())
        .sampler(1, TextureType::Texture2D)
        .sampler(2, TextureType::TextureCube)
        .op(MOV, o(0).all(), &[v(0).read()])
        .op(TEXLDL, o(1).all(), &[v(1).read(), s(1).read()])
        .op(
            TEXLDL,
            o(2).all(),
            &[v(1).swizzle([3, 1, 0, 2]), s(2).swizzle([3, 0, 1, 2])],
        );
    for lod_table in [false, true] {
        for (volume_mask, cube_mask) in [(0, 0), (0b0010, 0b0100), (0b0100, 0b0010)] {
            let kinds = VsSamplerKinds {
                volume_mask,
                cube_mask,
                lod_table,
            };
            let name = format!("{kinds:?}");
            let key = (u16::MAX, 0, kinds);
            for seed in 1..3 {
                agree_vertex(&name, &program.parse(), key, &Inputs::new(seed));
            }
        }
    }
}
