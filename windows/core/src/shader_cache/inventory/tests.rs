//! Unit tests for the shader-body and pipeline-key counts.
//!
//! The body tests run the fixed-function emitters, so they hold for the MSL a
//! cache record really carries. The count tests build recipes that differ in
//! one input each and pin which rows read them as one pipeline.

use mtld3d_shared::mtl::VertexFormat;
use mtld3d_types::{
    D3DBLEND_INVSRCALPHA, D3DBLEND_SRCALPHA, D3DTA_TFACTOR, D3DTOP_DISABLE, D3DTOP_SELECTARG1,
    MAX_STREAMS,
};

use super::*;
use crate::{
    dxso::{
        FfPsKey, FfStage, FfVsFlags, FfVsKey, MAX_LINKED_INPUTS, VariantKey, emit_ps_ff_named,
        emit_ps_programmable_named, emit_vs_ff_named, parse,
    },
    ids::ProgramId,
    pipeline_state::{ExtraColorAttachments, PipelineAttachFlags, PipelineRsBits, StreamLayout},
};

const VS: ShaderRecordRef = ShaderRecordRef::new(CachedKind::Sm2Vs, 1);
const PS: ShaderRecordRef = ShaderRecordRef::new(CachedKind::Sm2Ps, 2);
/// A second pixel shader record holding the same body as [`PS`].
const PS_TWIN: ShaderRecordRef = ShaderRecordRef::new(CachedKind::Sm2Ps, 3);

fn narrow(value: u32) -> u8 {
    u8::try_from(value).expect("D3D9 enum value fits u8")
}

fn ff_vs_key(clip_plane_count: u8) -> FfVsKey {
    FfVsKey {
        flags: FfVsFlags::HAS_COLOR0,
        input_tex_coord_count: 0,
        tex_coord_count: 0,
        light_active_mask: 0,
        light_directional_mask: 0,
        light_spot_mask: 0,
        diffuse_source: 0,
        ambient_source: 0,
        specular_source: 0,
        emissive_source: 0,
        fog_mode: 0,
        tci: [0; 8],
        passthrough: [0; MAX_LINKED_INPUTS],
        tex_coord_dims: [0; 8],
        tt_flags: [0; 8],
        vertex_blend_count: 0,
        declared_weights_count: 0,
        clip_plane_count,
        reserved: 0,
    }
}

fn ff_ps_key(first_stage: FfStage) -> FfPsKey {
    let disabled = FfStage {
        color_op: narrow(D3DTOP_DISABLE),
        ..FfStage::default()
    };
    let mut stages = [disabled; 8];
    stages[0] = first_stage;
    FfPsKey {
        stages,
        specular_add: false,
        tt_projected_mask: 0,
    }
}

#[test]
fn msl_body_id_reads_one_emitted_shader_as_one_body_and_two_as_two() {
    let vs = |clip_planes: u8| {
        let kind = CachedKind::FfVs;
        let msl = emit_vs_ff_named(&ff_vs_key(clip_planes), kind.entry_name());
        msl_body_id(kind, &msl)
    };
    let a = vs(0);
    let b = vs(0);
    assert!(a.entry_found && b.entry_found);
    assert_eq!(a.id, b.id, "one VS emitted twice");
    assert_ne!(a.id, vs(1).id, "two VS keys");

    let tfactor = FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_TFACTOR),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_TFACTOR),
        ..FfStage::default()
    };
    let disabled = FfStage {
        color_op: narrow(D3DTOP_DISABLE),
        ..FfStage::default()
    };
    let ps = |stage: FfStage| {
        let kind = CachedKind::FfPs;
        let msl = emit_ps_ff_named(&ff_ps_key(stage), VariantKey::default(), kind.entry_name());
        msl_body_id(kind, &msl)
    };
    let a = ps(tfactor);
    let b = ps(tfactor);
    assert!(a.entry_found && b.entry_found);
    assert_eq!(a.id, b.id, "one PS emitted twice");
    assert_ne!(a.id, ps(disabled).id, "two PS keys");
}

#[test]
fn msl_body_id_hashes_the_text_as_stored_and_reports_a_missing_entry_point() {
    let msl = "fragment float4 mtld3d_ps() { return float4(1.0); }\n";
    let body = msl_body_id(CachedKind::Sm2Ps, msl);
    assert!(body.entry_found);
    assert_eq!(body.id, BodyId::of_msl(msl));
    let vertex = msl_body_id(CachedKind::Sm2Vs, msl);
    assert!(
        !vertex.entry_found,
        "a pixel entry point in a vertex record"
    );
    assert_eq!(vertex.id, body.id, "the kind does not enter the id");
}

/// Two `ps_2_0` streams that differ only by a comment token: two programs, one body.
///
/// `mov oC0, c0`, the second with a one-word comment ahead of the
/// instruction. The parser skips comments and the program id hashes every
/// token, so the keys differ and the text does not.
#[test]
fn programs_that_differ_only_by_a_comment_emit_one_body() {
    const MOV_OC0_C0: [u32; 3] = [
        (1) | (2 << 24),
        (1 << 11) | (0xF << 16),
        (2 << 28) | (0xE4 << 16),
    ];
    let plain: Vec<u32> = [&[0xFFFF_0200][..], &MOV_OC0_C0, &[0x0000_FFFF]].concat();
    let commented: Vec<u32> = [
        &[0xFFFF_0200, 0x0001_FFFE, 0x1234_5678][..],
        &MOV_OC0_C0,
        &[0x0000_FFFF],
    ]
    .concat();
    assert_ne!(
        ProgramId::from_tokens(&plain),
        ProgramId::from_tokens(&commented),
        "the comment is part of the program id"
    );
    let kind = CachedKind::Sm2Ps;
    let body = |tokens: &[u32]| {
        let program = parse(tokens).expect("the stream parses");
        let msl = emit_ps_programmable_named(&program, VariantKey::default(), kind.entry_name())
            .expect("the program emits");
        msl_body_id(kind, &msl)
    };
    let (a, b) = (body(&plain), body(&commented));
    assert!(a.entry_found && b.entry_found);
    assert_eq!(a.id, b.id, "the comment leaves the MSL unchanged");
}

/// A colour-and-depth pipeline over one stream of two attributes, with blending off.
fn snapshot() -> PipelineSnapshot {
    let mut stream_layouts = [StreamLayout::UNUSED; MAX_STREAMS as usize];
    stream_layouts[0] = StreamLayout {
        stride: 20,
        step: VertexStepFunction::PerVertex,
        step_rate: 1,
    };
    PipelineSnapshot {
        vs_fn: MetalHandle::NULL,
        ps_fn: MetalHandle::NULL,
        vdecl_hash: 0x1234,
        stream_layouts,
        color_format: PixelFormat::Bgra8Unorm,
        attach: PipelineAttachFlags::HAS_COLOR_OUTPUT | PipelineAttachFlags::HAS_DEPTH,
        rs: PipelineRsBits {
            src_blend: narrow(D3DBLEND_ONE),
            dst_blend: narrow(D3DBLEND_ZERO),
            blend_op: narrow(D3DBLENDOP_ADD),
            color_write_mask: 0x0F,
            ..PipelineRsBits::default()
        },
        extra: ExtraColorAttachments::NONE,
        ps_color_out_mask: 1,
        sample_count: 1,
    }
}

fn attrs() -> Vec<VertexAttrDesc> {
    vec![
        VertexAttrDesc {
            attr_index: 0,
            buffer_index: 0,
            offset: 0,
            format: VertexFormat::Float3,
        },
        VertexAttrDesc {
            attr_index: 1,
            buffer_index: 0,
            offset: 12,
            format: VertexFormat::Float2,
        },
    ]
}

fn recipe(
    ps: ShaderRecordRef,
    snapshot: &PipelineSnapshot,
    attrs: &[VertexAttrDesc],
) -> PipelineRecipe {
    PipelineRecipe::from_snapshot(VS, ps, snapshot, attrs)
}

/// [`PS`] and [`PS_TWIN`] hold one body.
fn body_of(reference: ShaderRecordRef) -> BodyId {
    match reference {
        VS => BodyId::of_msl("vs"),
        PS | PS_TWIN => BodyId::of_msl("ps"),
        _ => panic!("no shader record {:x}", reference.key()),
    }
}

/// The baseline key count, then the count and rewrites under each rule in [`PipelineRule::ALL`].
fn counts(recipes: &[PipelineRecipe]) -> (usize, [(usize, usize); 4]) {
    let baseline = count_pipeline_keys(recipes, body_of, None);
    assert_eq!(baseline.rewritten, 0);
    let ruled = PipelineRule::ALL.map(|rule| {
        let count = count_pipeline_keys(recipes, body_of, Some(&rule));
        (count.distinct, count.rewritten)
    });
    (baseline.distinct, ruled)
}

#[test]
fn recipes_whose_shaders_share_a_body_count_once_by_body() {
    let recipes = [
        recipe(PS, &snapshot(), &attrs()),
        recipe(PS_TWIN, &snapshot(), &attrs()),
    ];
    assert_eq!(count_recipes_by_body(&recipes, body_of), 1);
    let by_record = count_pipeline_keys(&recipes, |reference| reference, None);
    assert_eq!(by_record.distinct, 2, "two records build two pipelines");
    assert_eq!(counts(&recipes).0, 1, "one body builds one pipeline");
}

#[test]
fn pipeline_keys_merge_recipes_that_differ_only_in_declaration_identity() {
    // An FVF draw and a declaration draw that resolve to the same attributes.
    let mut declaration = snapshot();
    declaration.vdecl_hash = 0x0152;
    let recipes = [
        recipe(PS, &snapshot(), &attrs()),
        recipe(PS, &declaration, &attrs()),
    ];
    assert_eq!(count_recipes_by_body(&recipes, body_of), 2);
    assert_eq!(counts(&recipes), (1, [(1, 0); 4]));
}

#[test]
fn attribute_order_rule_merges_reordered_attributes_only() {
    let mut reordered = attrs();
    reordered.reverse();
    let recipes = [
        recipe(PS, &snapshot(), &attrs()),
        recipe(PS, &snapshot(), &reordered),
    ];
    assert_eq!(counts(&recipes), (2, [(2, 0), (2, 0), (1, 1), (2, 0)]));
}

#[test]
fn identity_blend_rule_merges_identity_blending_on_a_unorm_target_only() {
    let mut identity = snapshot();
    identity.rs.flags.insert(PipelineRsFlags::BLEND_ENABLE);
    let recipes = [
        recipe(PS, &snapshot(), &attrs()),
        recipe(PS, &identity, &attrs()),
    ];
    assert_eq!(counts(&recipes), (2, [(1, 1), (2, 0), (2, 0), (2, 0)]));

    let mut float = snapshot();
    float.color_format = PixelFormat::Rgba16Float;
    let mut float_identity = identity;
    float_identity.color_format = PixelFormat::Rgba16Float;
    let recipes = [
        recipe(PS, &float, &attrs()),
        recipe(PS, &float_identity, &attrs()),
    ];
    assert_eq!(counts(&recipes).1[0], (2, 0));
}

#[test]
fn colour_write_rule_merges_blending_into_a_masked_target() {
    let mut masked = snapshot();
    masked.rs.color_write_mask = 0;
    let mut blended = masked.clone();
    blended.rs.flags.insert(PipelineRsFlags::BLEND_ENABLE);
    blended.rs.src_blend = narrow(D3DBLEND_SRCALPHA);
    blended.rs.dst_blend = narrow(D3DBLEND_INVSRCALPHA);
    let recipes = [
        recipe(PS, &masked, &attrs()),
        recipe(PS, &blended, &attrs()),
    ];
    assert_eq!(counts(&recipes), (2, [(2, 0), (1, 1), (2, 0), (2, 0)]));
}

#[test]
fn instancing_rule_reads_a_per_instance_stream_as_constant() {
    let mut instanced = snapshot();
    instanced.stream_layouts[1] = StreamLayout {
        stride: 16,
        step: VertexStepFunction::PerInstance,
        step_rate: 1,
    };
    let mut constant = snapshot();
    constant.stream_layouts[1] = StreamLayout {
        stride: 16,
        step: VertexStepFunction::Constant,
        step_rate: 0,
    };
    let mut with_stream = attrs();
    with_stream.push(VertexAttrDesc {
        attr_index: 2,
        buffer_index: 1,
        offset: 0,
        format: VertexFormat::Float4,
    });
    let recipes = [
        recipe(PS, &instanced, &with_stream),
        recipe(PS, &constant, &with_stream),
    ];
    assert_eq!(counts(&recipes), (2, [(2, 0), (2, 0), (2, 0), (1, 1)]));
}
