//! Unit tests for the shader record encoding and the key hashed from it.

use super::*;
use crate::tagged::FieldWriter;

const TOKENS: [u32; 2] = [0xFFFE_0300, 0x0000_FFFF];

/// The bytes of one field.
fn field(tag: u8, payload: &[u8]) -> Vec<u8> {
    let len = u32::try_from(payload.len()).expect("a test payload is short");
    let mut bytes = vec![tag];
    bytes.extend_from_slice(&len.to_le_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

fn record(input: &ShaderInput<&[u8]>) -> Vec<u8> {
    let mut bytes = Vec::new();
    input.write(&mut FieldWriter::new(&mut bytes), |program, out| {
        out.extend_from_slice(program);
    });
    bytes
}

fn fixed_vertex() -> FfVsKey {
    let mut key = FieldReader::read_all(&[], read_fixed_vertex).expect("a default key");
    key.fog_mode = 3;
    key
}

fn fixed_pixel() -> FfPsKey {
    let mut key = FieldReader::read_all(&[], read_fixed_pixel).expect("a default key");
    key.specular_add = true;
    key
}

const VARIANT: VariantKey = VariantKey {
    alpha_func: 5,
    ..VariantKey::DEFAULT
};

#[test]
fn a_record_keeps_its_tags() {
    let program = [1u8, 2, 3, 4];
    let vertex = ShaderInput::Vertex {
        program: program.as_slice(),
        provided_input_mask: 0x8001,
        clip_plane_count: 6,
        sampler_kinds: VsSamplerKinds {
            volume_mask: 1,
            cube_mask: 0,
            lod_table: false,
        },
    };
    let pixel = ShaderInput::Pixel {
        program: program.as_slice(),
        variant: VARIANT,
    };
    let fixed_pixel = ShaderInput::FixedPixel {
        key: fixed_pixel(),
        variant: VARIANT,
    };
    for (kind, input, bytes) in [
        (
            CachedKind::Sm3Vs,
            vertex,
            [
                field(1, &program),
                field(2, &[0x01, 0x80]),
                field(3, &[6]),
                field(4, &field(1, &[1])),
            ]
            .concat(),
        ),
        (
            CachedKind::Sm3Ps,
            pixel,
            [field(1, &program), field(5, &field(1, &[5]))].concat(),
        ),
        (
            CachedKind::FfVs,
            ShaderInput::FixedVertex(fixed_vertex()),
            field(6, &field(11, &[3])),
        ),
        (
            CachedKind::FfPs,
            fixed_pixel,
            [field(5, &field(1, &[5])), field(7, &field(2, &[1]))].concat(),
        ),
    ] {
        assert_eq!(record(&input), bytes, "{kind:?}");
        assert_eq!(ShaderInput::read(kind, &bytes), Some(input), "{kind:?}");
    }
}

#[test]
fn a_record_of_another_stage_or_with_too_many_planes_is_refused() {
    let vertex = record(&ShaderInput::FixedVertex(fixed_vertex()));
    assert!(ShaderInput::read(CachedKind::FfPs, &vertex).is_none());
    let planes = [field(1, &[]), field(3, &[7])].concat();
    assert!(ShaderInput::read(CachedKind::Sm3Vs, &planes).is_none());
}

/// A new field at its default is not in the hashed bytes, so these numbers outlive it.
#[test]
fn the_keys_of_known_shaders_stay() {
    let program = ProgramId::from_tokens(&TOKENS);
    let keys = [
        ShaderInput::Vertex {
            program,
            provided_input_mask: 0x000F,
            clip_plane_count: 1,
            sampler_kinds: VsSamplerKinds::default(),
        }
        .disk_key(),
        ShaderInput::Pixel {
            program,
            variant: VARIANT,
        }
        .disk_key(),
        ShaderInput::FixedVertex(fixed_vertex()).disk_key(),
        ShaderInput::FixedPixel {
            key: fixed_pixel(),
            variant: VARIANT,
        }
        .disk_key(),
    ];
    assert_eq!(
        keys,
        [
            0x2810_5a60_9181_35d4,
            0x3d00_26ed_e7fa_4c7d,
            0x33e4_59f8_e060_55c2,
            0xf390_4d96_37cc_1f86,
        ]
    );
}

#[test]
fn the_key_hashes_the_record_with_the_id_in_place_of_the_program() {
    let program = ProgramId::from_tokens(&TOKENS);
    let input = ShaderInput::Pixel {
        program,
        variant: VARIANT,
    };
    let bytes = [
        field(1, &program.raw().to_le_bytes()),
        field(5, &field(1, &[5])),
    ]
    .concat();
    assert_eq!(input.disk_key(), xxh3_64(&bytes));
}
