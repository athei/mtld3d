//! Unit tests for the tag tables of the shader keys.
//!
//! Each table has a key with every field at a value of its own, and the
//! numbers and bytes that key is stored as. A tag that is reused, moved or
//! renumbered changes them, and every cache on disk with it.

use super::*;
use crate::dxso::air;

/// The bytes of one field.
fn field(tag: u8, payload: &[u8]) -> Vec<u8> {
    let len = u32::try_from(payload.len()).expect("a test payload is short");
    let mut bytes = vec![tag];
    bytes.extend_from_slice(&len.to_le_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

/// The fields `payloads` under ascending tags from 1.
fn numbered(payloads: &[&[u8]]) -> Vec<u8> {
    (1..)
        .zip(payloads)
        .flat_map(|(tag, payload)| field(tag, payload))
        .collect()
}

fn written(write: impl FnOnce(&mut FieldWriter<'_>)) -> Vec<u8> {
    let mut bytes = Vec::new();
    write(&mut FieldWriter::new(&mut bytes));
    bytes
}

/// A stage as the key builder makes it for a texture modulated with the diffuse colour.
const STAGE: FfStage = FfStage {
    color_op: 4,
    color_arg1: 2,
    color_arg2: 3,
    alpha_op: 5,
    alpha_arg1: 6,
    alpha_arg2: 7,
    flags: FfStageFlags::HAS_TEXTURE,
};

fn fixed_vertex_key() -> FfVsKey {
    FfVsKey {
        flags: FfVsFlags::HAS_NORMAL | FfVsFlags::RANGE_FOG,
        input_tex_coord_count: 2,
        tex_coord_count: 3,
        light_active_mask: 0x0F,
        light_directional_mask: 0x05,
        light_spot_mask: 0x06,
        diffuse_source: 7,
        ambient_source: 8,
        specular_source: 9,
        emissive_source: 10,
        fog_mode: 4,
        tci: [0x10, 0x01, 0, 0, 0, 0, 0, 0x07],
        passthrough: [0x61, 0, 0, 0, 0, 0, 0, 0],
        tex_coord_dims: [0, 4, 0, 0, 0, 0, 0, 0],
        tt_flags: [0, 0, 0x13, 0, 0, 0, 0, 0],
        vertex_blend_count: 4,
        declared_weights_count: 1,
        clip_plane_count: 6,
        reserved: 0,
    }
}

/// A fixed-function vertex key at every default.
fn empty_fixed_vertex_key() -> FfVsKey {
    FieldReader::read_all(&[], read_fixed_vertex).expect("an empty record is a valid key")
}

#[test]
fn the_sampler_kinds_keep_their_tags() {
    let kinds = VsSamplerKinds {
        volume_mask: 0b0101,
        cube_mask: 0b1010,
        lod_table: true,
    };
    let bytes = written(|fields| write_sampler_kinds(fields, kinds));
    assert_eq!(bytes, numbered(&[&[0b0101], &[0b1010], &[1]]));
    assert_eq!(
        FieldReader::read_all(&bytes, read_sampler_kinds),
        Some(kinds)
    );
}

#[test]
fn the_variant_keeps_its_tags() {
    let key = VariantKey {
        alpha_func: 1,
        fog_mode: 2,
        fog_table_mode: 3,
        linked_input_mask: 4,
        depth_sampler_mask: 0x0105,
        depth_fetch_mask: 0x0106,
        fetch4_mask: 0x0107,
        fetch4_alpha_mask: 0x0108,
        raw_depth_red_mask: 0x0109,
        volume_sampler_mask: 0x010A,
        cube_sampler_mask: 0x010B,
        point_filter_mask: 0x010C,
        tt_projected_mask: 13,
        color_out_mask: 14,
        sample_mask: 15,
        flags: VariantFlags::all(),
        multisampled: 1,
        reserved: 0,
    };
    let bytes = written(|fields| write_variant(fields, key));
    assert_eq!(
        bytes,
        numbered(&[
            &[1],
            &[2],
            &[3],
            &[4],
            &[5, 1],
            &[6, 1],
            &[7, 1],
            &[8, 1],
            &[9, 1],
            &[10, 1],
            &[11, 1],
            &[12, 1],
            &[13],
            &[14],
            &[15],
            &[VariantFlags::all().bits()],
            &[1],
        ])
    );
    assert_eq!(FieldReader::read_all(&bytes, read_variant), Some(key));
}

#[test]
fn the_fixed_vertex_key_keeps_its_tags() {
    let key = fixed_vertex_key();
    let bytes = written(|fields| write_fixed_vertex(fields, &key));
    assert_eq!(
        bytes,
        numbered(&[
            &[0x01, 0x80],
            &[2],
            &[3],
            &[0x0F],
            &[0x05],
            &[0x06],
            &[7],
            &[8],
            &[9],
            &[10],
            &[4],
            &[field(0, &[0x10]), field(1, &[0x01]), field(7, &[0x07])].concat(),
            &field(0, &[0x61]),
            &field(1, &[4]),
            &field(2, &[0x13]),
            &[4],
            &[1],
            &[6],
        ])
    );
    assert_eq!(FieldReader::read_all(&bytes, read_fixed_vertex), Some(key));
}

#[test]
fn the_fixed_pixel_key_and_its_stage_keep_their_tags() {
    let mut stages = [DISABLED_STAGE; 8];
    stages[1] = STAGE;
    let key = FfPsKey {
        stages,
        specular_add: true,
        tt_projected_mask: 0x81,
    };
    let bytes = written(|fields| write_fixed_pixel(fields, &key));
    let stage = numbered(&[&[4], &[2], &[3], &[5], &[6], &[7], &[1]]);
    assert_eq!(
        bytes,
        numbered(&[&field(1, &stage), &[1], &[0x81]]),
        "a disabled stage is not stored"
    );
    assert_eq!(FieldReader::read_all(&bytes, read_fixed_pixel), Some(key));
}

/// The bits are stored as they are, so a moved bit reads as another flag.
#[test]
fn the_stored_flag_bits_stay() {
    let vertex: Vec<_> = FfVsFlags::all()
        .iter_names()
        .map(|(name, flag)| (name, flag.bits()))
        .collect();
    assert_eq!(
        vertex,
        [
            ("HAS_NORMAL", 1 << 0),
            ("HAS_COLOR0", 1 << 1),
            ("HAS_COLOR1", 1 << 2),
            ("LIGHTING_ENABLED", 1 << 3),
            ("HAS_RHW", 1 << 4),
            ("COLOR_VERTEX", 1 << 5),
            ("SPECULAR_ENABLE", 1 << 6),
            ("VERTEX_BLEND_INDEXED", 1 << 7),
            ("DECLARED_INDICES", 1 << 8),
            ("LOCAL_VIEWER", 1 << 9),
            ("FAR_REFLECTION", 1 << 10),
            ("NORMALIZE_NORMALS", 1 << 12),
            ("HAS_PSIZE", 1 << 13),
            ("POINT_SCALE", 1 << 14),
            ("RANGE_FOG", 1 << 15),
        ]
    );
    let variant: Vec<_> = VariantFlags::all()
        .iter_names()
        .map(|(name, flag)| (name, flag.bits()))
        .collect();
    assert_eq!(
        variant,
        [
            ("FOG_SOURCE_W", 1 << 0),
            ("FLAT_SHADE", 1 << 1),
            ("SRGB_WRITE", 1 << 2),
            ("POINT_SPRITE", 1 << 3),
            ("NO_DEPTH_ATTACHMENT", 1 << 4),
            ("LOD_BIAS", 1 << 5),
            ("VPOS_SCALE", 1 << 7),
            ("SAMPLE_MASK", 1 << 6),
        ]
    );
    let stage: Vec<_> = FfStageFlags::all()
        .iter_names()
        .map(|(name, flag)| (name, flag.bits()))
        .collect();
    assert_eq!(
        stage,
        [
            ("HAS_TEXTURE", 1 << 0),
            ("RESULT_TEMP", 1 << 1),
            ("COLOR_ARG0", 0b111 << 2),
            ("ALPHA_ARG0", 0b111 << 5),
        ]
    );
}

/// A record of a build that lacks a field reads with the default, and stores as it did.
#[test]
fn a_key_without_a_field_reads_with_its_default() {
    let mut key = fixed_vertex_key();
    key.clip_plane_count = 0;
    let mut bytes = written(|fields| write_fixed_vertex(fields, &fixed_vertex_key()));
    bytes.truncate(bytes.len() - field(18, &[6]).len());
    let read = FieldReader::read_all(&bytes, read_fixed_vertex).expect("the shorter record reads");
    assert_eq!(read, key);
    assert_eq!(written(|fields| write_fixed_vertex(fields, &read)), bytes);

    assert_eq!(
        FieldReader::read_all(&[], read_variant),
        Some(VariantKey::DEFAULT)
    );
    assert_eq!(
        FieldReader::read_all(&[], read_fixed_pixel).map(|key| key.stages),
        Some([DISABLED_STAGE; 8])
    );
}

#[test]
fn an_unknown_tag_or_flag_refuses_the_key() {
    let read_vertex = |bytes: &[u8]| FieldReader::read_all(bytes, read_fixed_vertex);
    assert!(read_vertex(&field(19, &[1])).is_none(), "unknown tag");
    assert!(
        read_vertex(&field(1, &[0, 0x08])).is_none(),
        "the free flag bit 11"
    );
    let read_pixel = |bytes: &[u8]| FieldReader::read_all(bytes, read_variant);
    assert!(read_pixel(&field(17, &[1])).is_some());
    assert!(read_pixel(&field(17, &[2])).is_none(), "one or several");
    assert!(read_pixel(&field(18, &[1])).is_none(), "unknown tag");
    let stage = |flags| field(1, &field(0, &field(7, &[flags])));
    assert!(FieldReader::read_all(&stage(0b11), read_fixed_pixel).is_some());
    assert!(
        FieldReader::read_all(&stage(0b0001_1100), read_fixed_pixel).is_none(),
        "an ARG0 selector no source has"
    );
}

/// The largest keys the reader accepts have AIR, so its limits are not above the emitter's.
#[test]
fn a_key_at_every_limit_reads_and_has_air() {
    let mut transformed = empty_fixed_vertex_key();
    transformed.flags = FfVsFlags::HAS_COLOR1;
    transformed.input_tex_coord_count = 8;
    transformed.tex_coord_count = 8;
    transformed.fog_mode = 4;
    transformed.tci = [7; 8];
    transformed.tex_coord_dims = [4; 8];
    transformed.vertex_blend_count = 4;
    transformed.declared_weights_count = 4;
    transformed.clip_plane_count = 6;
    let mut pretransformed = empty_fixed_vertex_key();
    pretransformed.flags = FfVsFlags::HAS_RHW;
    pretransformed.fog_mode = 4;
    pretransformed.passthrough = [0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0xB0];
    let mut emitter = air::Emitter::new();
    for key in [transformed, pretransformed] {
        let bytes = written(|fields| write_fixed_vertex(fields, &key));
        let read = FieldReader::read_all(&bytes, read_fixed_vertex);
        assert_eq!(read.as_ref(), Some(&key));
        assert_eq!(emitter.fixed_vertex(&key).map(drop), Ok(()), "{key:?}");
    }
}

/// The emitters rely on these ranges, so a key past one must not reach them.
#[test]
fn a_value_past_its_range_refuses_the_key() {
    type Edit = fn(&mut FfVsKey);
    let edits: [(&str, Edit); 12] = [
        ("fog mode", |key| key.fog_mode = 5),
        ("input coordinates", |key| key.input_tex_coord_count = 9),
        ("coordinates", |key| key.tex_coord_count = 9),
        ("coordinate set", |key| key.tci[3] = 0x08),
        ("blended matrices", |key| key.vertex_blend_count = 5),
        ("weights", |key| key.declared_weights_count = 5),
        ("clip planes", |key| key.clip_plane_count = 7),
        ("components of a set", |key| key.tex_coord_dims[7] = 5),
        ("element passed twice", |key| {
            key.passthrough[..3].copy_from_slice(&[0x61, 0x62, 0x61]);
        }),
        ("element that does not pass", |key| {
            key.passthrough[0] = 0x53;
        }),
        ("usage no declaration has", |key| key.passthrough[0] = 0xE1),
        ("element past the end", |key| key.passthrough[1] = 0x61),
    ];
    for (what, edit) in edits {
        let mut key = empty_fixed_vertex_key();
        edit(&mut key);
        let bytes = written(|fields| write_fixed_vertex(fields, &key));
        assert_eq!(
            FieldReader::read_all(&bytes, read_fixed_vertex),
            None,
            "{what}"
        );
    }
    for (volume_mask, cube_mask) in [(0x10, 0), (0, 0x10), (1, 1)] {
        let kinds = VsSamplerKinds {
            volume_mask,
            cube_mask,
            lod_table: false,
        };
        let bytes = written(|fields| write_sampler_kinds(fields, kinds));
        assert_eq!(FieldReader::read_all(&bytes, read_sampler_kinds), None);
    }
}
