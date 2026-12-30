//! Unit tests for the tag tables of a pipeline recipe and for the states it refuses.

use super::*;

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

fn encoded(recipe: &PipelineRecipe) -> Vec<u8> {
    let mut bytes = Vec::new();
    recipe.encode(&mut bytes);
    bytes
}

const VS: ShaderRecordRef = ShaderRecordRef::new(CachedKind::Sm3Vs, 0x0102_0304_0506_0708);
const PS: ShaderRecordRef = ShaderRecordRef::new(CachedKind::Sm2Ps, 9);

/// A colour pipeline with every field that has a default at it.
fn plain_recipe() -> PipelineRecipe {
    let mut stream_layouts = [StreamLayout::UNUSED; MAX_STREAMS as usize];
    stream_layouts[0].stride = 12;
    PipelineRecipe {
        vs: VS,
        ps: PS,
        snapshot: PipelineSnapshot {
            vs_fn: MetalHandle::NULL,
            ps_fn: MetalHandle::NULL,
            vdecl_hash: 0,
            stream_layouts,
            color_format: PixelFormat::Bgra8Unorm,
            attach: PipelineAttachFlags::HAS_COLOR_OUTPUT,
            rs: PipelineRsBits::default(),
            extra: ExtraColorAttachments::NONE,
            ps_color_out_mask: 0,
            sample_count: 1,
        },
        vertex_attrs: vec![VertexAttrDesc {
            attr_index: 0,
            buffer_index: 0,
            offset: 0,
            format: VertexFormat::Float3,
        }],
    }
}

/// Every field at a value of its own.
fn full_recipe() -> PipelineRecipe {
    let mut recipe = plain_recipe();
    let snapshot = &mut recipe.snapshot;
    snapshot.vdecl_hash = 0x1234;
    snapshot.stream_layouts[15] = StreamLayout {
        stride: 32,
        step: VertexStepFunction::PerInstance,
        step_rate: 7,
    };
    snapshot.color_format = PixelFormat::Rgba16Float;
    snapshot.attach = PipelineAttachFlags::all();
    snapshot.rs = PipelineRsBits {
        flags: PipelineRsFlags::all(),
        src_blend: 2,
        dst_blend: 3,
        blend_op: 4,
        src_blend_alpha: 5,
        dst_blend_alpha: 6,
        blend_op_alpha: 7,
        color_write_mask: 8,
        color_write_mask_ext: [0, 9, 10],
    };
    snapshot.extra = ExtraColorAttachments {
        formats: [
            PixelFormat::Rgba16Float,
            PixelFormat::Bgra8Unorm,
            PixelFormat::R32Float,
        ],
        present_mask: 0b101,
        has_alpha_mask: 0b001,
    };
    snapshot.ps_color_out_mask = 0b1011;
    snapshot.sample_count = 4;
    recipe.vertex_attrs.push(VertexAttrDesc {
        attr_index: 14,
        buffer_index: 15,
        offset: 16,
        format: VertexFormat::Float4,
    });
    recipe
}

#[test]
fn a_recipe_keeps_its_tags() {
    let word = |value: u32| value.to_le_bytes();
    let recipe = full_recipe();
    let vs = numbered(&[&[CachedKind::Sm3Vs as u8], &VS.key.to_le_bytes()]);
    let ps = numbered(&[&[CachedKind::Sm2Ps as u8], &PS.key.to_le_bytes()]);
    let layouts = [
        field(0, &field(1, &word(12))),
        field(
            15,
            &numbered(&[
                &word(32),
                &word(VertexStepFunction::PerInstance as u32),
                &word(7),
            ]),
        ),
    ]
    .concat();
    let render_states = numbered(&[
        &[PipelineRsFlags::all().bits()],
        &[2],
        &[3],
        &[4],
        &[5],
        &[6],
        &[7],
        &[8],
        &[field(1, &[9]), field(2, &[10])].concat(),
    ]);
    let formats = [
        field(0, &word(PixelFormat::Rgba16Float as u32)),
        field(2, &word(PixelFormat::R32Float as u32)),
    ]
    .concat();
    let extra = numbered(&[&formats, &[0b101], &[0b001]]);
    let attributes = [
        field(0, &field(4, &word(VertexFormat::Float3 as u32))),
        field(
            1,
            &numbered(&[
                &word(14),
                &word(15),
                &word(16),
                &word(VertexFormat::Float4 as u32),
            ]),
        ),
    ]
    .concat();
    let expected = numbered(&[
        &vs,
        &ps,
        &0x1234u64.to_le_bytes(),
        &layouts,
        &word(PixelFormat::Rgba16Float as u32),
        &[PipelineAttachFlags::all().bits()],
        &render_states,
        &extra,
        &[0b1011],
        &[4],
        &attributes,
    ]);
    assert_eq!(encoded(&recipe), expected);
    assert!(PipelineRecipe::decode(&expected).is_some_and(|read| read == recipe));
}

/// A recipe of a build that lacks these fields reads with the default, and keeps its key.
#[test]
fn a_field_at_its_default_is_not_stored() {
    let recipe = plain_recipe();
    let bytes = encoded(&recipe);
    let mut tags = Vec::new();
    let mut rest = bytes.as_slice();
    while let [tag, a, b, c, d, tail @ ..] = rest {
        tags.push(*tag);
        rest = &tail[u32::from_le_bytes([*a, *b, *c, *d]) as usize..];
    }
    assert_eq!(tags, [1, 2, 4, 6, 11]);
    assert!(PipelineRecipe::decode(&bytes).is_some_and(|read| read == recipe));
    assert_eq!(recipe.disk_key(), 0x8f4a_a5ab_8481_fd5c);
}

/// The bits are stored as they are, so a moved bit reads as another flag.
#[test]
fn the_stored_flag_bits_stay() {
    let attach: Vec<_> = PipelineAttachFlags::all()
        .iter_names()
        .map(|(name, flag)| (name, flag.bits()))
        .collect();
    assert_eq!(
        attach,
        [
            ("HAS_DEPTH", 1 << 0),
            ("HAS_STENCIL", 1 << 1),
            ("HAS_COLOR_OUTPUT", 1 << 2),
            ("COLOR_HAS_ALPHA", 1 << 3),
        ]
    );
    let states: Vec<_> = PipelineRsFlags::all()
        .iter_names()
        .map(|(name, flag)| (name, flag.bits()))
        .collect();
    assert_eq!(
        states,
        [
            ("BLEND_ENABLE", 1 << 0),
            ("SEPARATE_ALPHA_BLEND", 1 << 1),
            ("ALPHA_TO_COVERAGE", 1 << 2),
        ]
    );
}

#[test]
fn a_torn_recipe_or_an_unknown_tag_is_refused() {
    let recipe = full_recipe();
    let valid = encoded(&recipe);
    for length in 0..valid.len() {
        // A recipe cut between two fields reads with their defaults, under another key.
        let cut = PipelineRecipe::decode(&valid[..length]);
        assert!(
            cut.is_none_or(|cut| cut.disk_key() != recipe.disk_key()),
            "{length}"
        );
    }
    let newer = [valid, field(12, &[1])].concat();
    assert!(PipelineRecipe::decode(&newer).is_none());
}

#[test]
fn a_state_no_pipeline_is_built_from_is_refused() {
    type Edit = fn(&mut PipelineRecipe);
    let edits: [(&str, Edit); 12] = [
        ("a pixel shader as VS", |recipe| recipe.vs = PS),
        ("a vertex shader as PS", |recipe| recipe.ps = VS),
        ("no attachment", |recipe| {
            recipe.snapshot.attach = PipelineAttachFlags::empty();
        }),
        ("no samples", |recipe| recipe.snapshot.sample_count = 0),
        ("a fifth colour output", |recipe| {
            recipe.snapshot.ps_color_out_mask = 0x10;
        }),
        ("a colour write mask", |recipe| {
            recipe.snapshot.rs.color_write_mask = 0x10;
        }),
        ("an extra colour write mask", |recipe| {
            recipe.snapshot.rs.color_write_mask_ext[2] = 0x10;
        }),
        ("a fourth extra target", |recipe| {
            recipe.snapshot.extra.present_mask = 0x08;
        }),
        ("alpha of an absent target", |recipe| {
            recipe.snapshot.extra.has_alpha_mask = 1;
        }),
        ("an attribute slot", |recipe| {
            recipe.vertex_attrs[0].attr_index = VERTEX_ATTRIBUTE_SLOTS;
        }),
        ("an attribute without a format", |recipe| {
            recipe.vertex_attrs[0].format = VertexFormat::Invalid;
        }),
        ("an attribute of an unused stream", |recipe| {
            recipe.vertex_attrs[0].buffer_index = 1;
        }),
    ];
    for (what, edit) in edits {
        let mut recipe = plain_recipe();
        edit(&mut recipe);
        assert!(
            PipelineRecipe::decode(&encoded(&recipe)).is_none(),
            "{what}"
        );
    }
}

/// A pass without colour, and one whose only colour is an extra target, are built.
#[test]
fn a_recipe_with_one_kind_of_attachment_is_kept() {
    let mut depth_only = plain_recipe();
    depth_only.snapshot.attach = PipelineAttachFlags::HAS_DEPTH;
    let mut extra_only = plain_recipe();
    extra_only.snapshot.attach = PipelineAttachFlags::empty();
    extra_only.snapshot.extra.present_mask = 1;
    for recipe in [depth_only, extra_only] {
        assert!(PipelineRecipe::decode(&encoded(&recipe)).is_some_and(|read| read == recipe));
    }
}

#[test]
fn coverage_pipeline_recipe_preserves_enable_state() {
    let mut recipe = plain_recipe();
    recipe.snapshot.sample_count = 4;
    recipe
        .snapshot
        .rs
        .flags
        .insert(PipelineRsFlags::ALPHA_TO_COVERAGE);
    let decoded = PipelineRecipe::decode(&encoded(&recipe)).expect("coverage recipe");
    assert!(
        decoded
            .snapshot
            .rs
            .alpha_to_coverage(decoded.snapshot.sample_count)
    );
}

#[test]
fn resolved_recipe_keys_like_the_live_draw_it_recorded() {
    let recorded = full_recipe();
    // SAFETY: tests; opaque values never dereferenced.
    let vs_fn = unsafe { MetalHandle::new(0x10) };
    // SAFETY: tests; opaque values never dereferenced.
    let ps_fn = unsafe { MetalHandle::new(0x20) };
    let live = recorded.resolve(vs_fn, ps_fn);
    let recipe = PipelineRecipe::from_snapshot(VS, PS, &live, recorded.vertex_attrs());
    let decoded = PipelineRecipe::decode(&encoded(&recipe)).expect("decode recipe");
    assert_eq!(
        crate::pipeline_state::key_from_snapshot(
            &decoded.resolve(vs_fn, ps_fn),
            decoded.vertex_attrs()
        ),
        crate::pipeline_state::key_from_snapshot(&live, recorded.vertex_attrs())
    );
}

/// What a pipeline does not read of an absent target does not make a second recipe.
#[test]
fn a_captured_snapshot_drops_the_state_of_absent_targets() {
    let mut live = plain_recipe().resolve(MetalHandle::NULL, MetalHandle::NULL);
    live.extra.formats[1] = PixelFormat::R32Float;
    live.extra.has_alpha_mask = 0b010;
    live.sample_count = 0;
    let recipe = PipelineRecipe::from_snapshot(VS, PS, &live, plain_recipe().vertex_attrs());
    assert!(recipe == plain_recipe());
}

#[test]
fn the_state_key_ignores_the_shader_records() {
    let recipe = full_recipe();
    let mut other = full_recipe();
    other.vs.key ^= 1;
    other.ps.key ^= 1;
    assert_ne!(recipe.disk_key(), other.disk_key());
    assert_eq!(recipe.state_key(), other.state_key());
    other.snapshot.vdecl_hash ^= 1;
    assert_ne!(recipe.state_key(), other.state_key());
}
