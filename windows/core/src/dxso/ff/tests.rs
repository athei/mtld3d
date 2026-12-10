//! Unit tests for the FF MSL emitter.
//!
//! These assert the presence of key fragments in the generated source —
//! they do NOT invoke a Metal compiler.

use mtld3d_shared::mtl::{PS_LOD_BIAS_SLOT, PS_SUBTEXEL_SLOT, VS_POS_FIXUP_SLOT};
use mtld3d_types::{
    D3DCMP_ALWAYS, D3DCMP_GREATER, D3DDECLUSAGE_BINORMAL, D3DDECLUSAGE_FOG, D3DDECLUSAGE_NORMAL,
    D3DFOG_LINEAR, D3DMCS_COLOR1, D3DMCS_COLOR2, D3DMCS_MATERIAL, D3DTA_ALPHAREPLICATE,
    D3DTA_CURRENT, D3DTA_DIFFUSE, D3DTA_SPECULAR, D3DTA_TEXTURE, D3DTOP_DISABLE, D3DTOP_MODULATE,
    D3DTOP_SELECTARG1,
};
use rustc_hash::FxHashSet;

use super::{
    FfPsKey, FfStage, FfStageFlags, FfVsFlags, FfVsKey, MAX_VERTEX_BLEND_MATRIX_INDEX,
    emit_ps_ff_named, emit_vs_ff_named,
};
use crate::dxso::{
    decl_passthrough_code,
    emit::{DEFAULT_PS_ENTRY, DEFAULT_VS_ENTRY, VariantFlags, VariantKey},
    tci_entry,
};

/// D3D enum constant at the key's narrow width.
fn narrow(v: u32) -> u8 {
    u8::try_from(v).expect("D3D9 fixed-function enum value ≤ u8::MAX")
}

fn emit_pair_for_tests(vs_key: &FfVsKey, ps_key: &FfPsKey, variant: VariantKey) -> String {
    let vs = emit_vs_ff_named(vs_key, DEFAULT_VS_ENTRY);
    let ps = emit_ps_ff_named(ps_key, variant, DEFAULT_PS_ENTRY);
    format!("{vs}\n{ps}")
}

fn stage_disable() -> FfStage {
    FfStage {
        color_op: narrow(D3DTOP_DISABLE),
        ..FfStage::default()
    }
}

fn default_vs_key() -> FfVsKey {
    FfVsKey {
        reserved: 0,
        flags: FfVsFlags::HAS_COLOR0 | FfVsFlags::COLOR_VERTEX,
        input_tex_coord_count: 0,
        tex_coord_count: 0,
        light_active_mask: 0,
        light_directional_mask: 0,
        light_spot_mask: 0,
        // D3D9 spec defaults for the four material-source render states.
        diffuse_source: narrow(D3DMCS_COLOR1),
        ambient_source: narrow(D3DMCS_MATERIAL),
        specular_source: narrow(D3DMCS_COLOR2),
        emissive_source: narrow(D3DMCS_MATERIAL),
        fog_mode: 0,
        tci: [0; 8],
        tex_coord_dims: [0; 8],
        tt_flags: [0; 8],
        vertex_blend_count: 0,
        declared_weights_count: 0,
        clip_plane_count: 0,
        passthrough: [0; 8],
    }
}

fn default_ps_key() -> FfPsKey {
    FfPsKey {
        stages: [stage_disable(); 8],
        specular_add: false,
        tt_projected_mask: 0,
    }
}

#[test]
fn premultiplied_blend_reads_unmodified_texture_alpha_for_both_channels() {
    use mtld3d_types::{D3DTA_COMPLEMENT, D3DTA_TFACTOR, D3DTOP_BLENDTEXTUREALPHAPM};

    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: narrow(D3DTOP_BLENDTEXTUREALPHAPM),
        color_arg1: narrow(D3DTA_DIFFUSE | D3DTA_COMPLEMENT | D3DTA_ALPHAREPLICATE),
        color_arg2: narrow(D3DTA_TFACTOR),
        alpha_op: narrow(D3DTOP_BLENDTEXTUREALPHAPM),
        alpha_arg1: narrow(D3DTA_DIFFUSE),
        alpha_arg2: narrow(D3DTA_CURRENT),
        flags: FfStageFlags::HAS_TEXTURE,
    };
    assert_eq!(ps.sampled_stage_mask(), 1);
    assert_eq!(
        ps.constant_rows(),
        1,
        "the stage reads only the texture factor"
    );
    let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(
        msl.contains("float4 t0 = s0.sample(samp0, in.texcoord0.xy);"),
        "{msl}"
    );
    assert!(
        msl.contains("saturate((1.0 - in.color0.aaaa) + ps_c[0] * (1.0 - t0.a))"),
        "{msl}"
    );
    assert!(
        msl.contains("saturate(in.color0 + current * (1.0 - t0.a))"),
        "{msl}"
    );

    ps.stages[0].flags.remove(FfStageFlags::HAS_TEXTURE);
    assert_eq!(ps.sampled_stage_mask(), 0);
    let missing = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(!missing.contains("[[texture(0)]]"), "{missing}");
    assert!(
        missing.contains("saturate((1.0 - in.color0.aaaa) + ps_c[0])"),
        "{missing}"
    );
    assert!(
        missing.contains("saturate(in.color0 + current)"),
        "{missing}"
    );

    ps.stages[0].color_arg1 = narrow(D3DTA_TEXTURE | D3DTA_COMPLEMENT);
    let explicit_missing = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(
        explicit_missing.contains("current = float4((current).rgb,"),
        "{explicit_missing}"
    );
}

#[test]
fn implicit_texture_alpha_blend_without_a_texture_selects_arg2() {
    use mtld3d_types::{D3DTA_TFACTOR, D3DTOP_BLENDTEXTUREALPHA};

    // No argument names the texture, so the stage keeps its operation and
    // reads the missing texture's alpha as zero: the result is arg2, for the
    // colour and the alpha operation alike.
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: narrow(D3DTOP_BLENDTEXTUREALPHA),
        color_arg1: narrow(D3DTA_DIFFUSE),
        color_arg2: narrow(D3DTA_TFACTOR),
        alpha_op: narrow(D3DTOP_BLENDTEXTUREALPHA),
        alpha_arg1: narrow(D3DTA_DIFFUSE),
        alpha_arg2: narrow(D3DTA_TFACTOR),
        flags: FfStageFlags::empty(),
    };
    assert_eq!(ps.sampled_stage_mask(), 0);
    let missing = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(!missing.contains("[[texture(0)]]"), "{missing}");
    assert!(
        missing.contains("current = float4((ps_c[0]).rgb, (ps_c[0]).a);"),
        "{missing}"
    );
    assert!(!missing.contains("current.a"), "{missing}");

    // With a texture bound the same stage weighs by the sampled alpha.
    ps.stages[0].flags.insert(FfStageFlags::HAS_TEXTURE);
    let bound = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(
        bound.contains("(in.color0 * t0.a + ps_c[0] * (1.0 - t0.a))"),
        "{bound}"
    );
}

#[test]
fn emits_two_step_wv_then_proj() {
    let vs = default_vs_key();
    let ps = default_ps_key();
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    // Two-step `Proj · (WV · pos)` decomposition. Step 1: WV · pos at
    // vs_c[0..3] → `pos_view`. Step 2: Proj · pos_view at vs_c[4..7]
    // → out.position. Plain MSL `dot()` — hardware dot-product on
    // Apple Silicon. The two-step shape is what's load-bearing here;
    // pre-multiplying WVP CPU-side would give a different FP-rounding
    // shape than any programmable shader.
    assert!(msl.contains("float4 pos_view = float4("), "{msl}");
    assert!(msl.contains("dot(pos, vs_c[0])"), "{msl}");
    assert!(msl.contains("dot(pos, vs_c[3])"), "{msl}");
    assert!(msl.contains("dot(pos_view, vs_c[4])"), "{msl}");
    assert!(msl.contains("dot(pos_view, vs_c[7])"), "{msl}");
    assert!(msl.contains("out.position"), "{msl}");
}

#[test]
fn emits_diffuse_color_identity_when_no_lighting() {
    let vs = default_vs_key();
    let ps = default_ps_key();
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    // D3DCOLOR is bound as MTLVertexFormat::UChar4Normalized_BGRA, which does
    // the BGRA→RGBA swizzle at vertex-fetch time — the shader reads `.xyzw`
    // directly without a compensating `.zyxw`.
    assert!(msl.contains("out.color0 = in.v2;"), "{msl}");
    assert!(!msl.contains("in.v2.zyxw"), "{msl}");
}

#[test]
fn emits_one_directional_light() {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.light_active_mask = 1;
    vs.light_directional_mask = 1; // D3DLIGHT_DIRECTIONAL slot 0

    let ps = default_ps_key();
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    // The eye normal uses the D3D9 normal matrix, the upper-left block of the
    // full 4x4 inverse of WV, built from generalised cross products of the
    // WV columns (`vs_c[0..3]`), and is NOT renormalized when
    // D3DRS_NORMALIZENORMALS is clear (the default) — a non-unit model normal
    // scales the lighting.
    assert!(msl.contains("static inline float4 mtld3d_cross4("), "{msl}");
    assert!(
        msl.contains("float4 nadj0 = -mtld3d_cross4(vs_c[1], vs_c[2], vs_c[3]);"),
        "{msl}"
    );
    assert!(
        msl.contains("float4 nadj1 = mtld3d_cross4(vs_c[2], vs_c[3], vs_c[0]);"),
        "{msl}"
    );
    assert!(
        msl.contains("float4 nadj2 = -mtld3d_cross4(vs_c[3], vs_c[0], vs_c[1]);"),
        "{msl}"
    );
    // The inverse rows are applied to the model normal as-is; only the
    // singular fallback reads the transposed components.
    assert!(
        msl.contains("dot(nadj0.xyz, in.v1.xyz), dot(nadj1.xyz, in.v1.xyz), dot(nadj2.xyz, in.v1.xyz)) / nwvdet"),
        "{msl}"
    );
    assert!(!msl.contains("n = normalize(n)"), "{msl}");
    assert!(msl.contains("ndotl"), "{msl}");
    assert!(msl.contains("saturate(float4(diffuseAccum.rgb, "), "{msl}");
    // Per-light ambient contribution must be modulated by material ambient —
    // without it, saturate clips highlight detail into flat softness.
    assert!(msl.contains("atten * (vs_c["), "{msl}");
    // The alpha is the material diffuse alpha, clamped with the colour.
    assert!(
        msl.contains("out.color0 = saturate(float4(diffuseAccum.rgb, in.v2.a));"),
        "{msl}"
    );
}

/// The lit diffuse alpha is clamped to [0, 1] like the colour it travels with.
///
/// A material diffuse alpha outside the range reached the pixel stage as it
/// was, where a modulate read it unclamped.
#[test]
fn lit_diffuse_alpha_is_clamped() {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.flags.set(FfVsFlags::HAS_COLOR0, false);
    vs.light_active_mask = 1;
    vs.light_directional_mask = 1;
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(
        msl.contains("out.color0 = saturate(float4(diffuseAccum.rgb, vs_c[10].a));"),
        "{msl}"
    );
    assert!(!msl.contains("lit.a"), "{msl}");
}

/// The specular term needs a positive N.H as well as a positive N.L.
///
/// With a material power of zero, `pow(0, 0)` is one, so a gate on N.L
/// alone lit the side of a surface turned away from the viewer.
#[test]
fn specular_term_is_gated_on_a_positive_half_angle() {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.flags.set(FfVsFlags::SPECULAR_ENABLE, true);
    vs.light_active_mask = 1;
    vs.light_directional_mask = 1;
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(
        msl.contains(
            "float specFactor = (ndotl > 0.0 && ndoth > 0.0) ? pow(ndoth, mat_power) : 0.0;"
        ),
        "{msl}"
    );
}

/// A lit draw with specular lighting off passes the vertex specular colour through to `color1`.
///
/// Lighting computes no specular term then, so a `D3DTA_SPECULAR` argument or
/// a pixel shader reading `v1` sees the vertex colour as on the unlit path,
/// and zero for a vertex without one.
#[test]
fn specular_disabled_passes_vertex_specular_and_emits_no_pow() {
    for color1 in [false, true] {
        let mut vs = default_vs_key();
        vs.flags.set(FfVsFlags::HAS_NORMAL, true);
        vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
        vs.flags.set(FfVsFlags::HAS_COLOR1, color1);
        vs.light_active_mask = 1;
        vs.light_directional_mask = 1;
        // specular_enable is false in the default key.
        let msl = emit_pair_for_tests(&vs, &default_ps_key(), VariantKey::default());
        let expected = if color1 {
            "out.color1 = in.v3;"
        } else {
            "out.color1 = float4(0.0);"
        };
        assert!(msl.contains(expected), "{msl}");
        assert!(!msl.contains("specAccum"), "{msl}");
        assert!(!msl.contains("pow(ndoth"), "{msl}");
    }
}

#[test]
fn specular_enabled_emits_blinn_phong_pow() {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.light_active_mask = 1;
    vs.light_directional_mask = 1;
    vs.flags.set(FfVsFlags::SPECULAR_ENABLE, true);
    let msl = emit_pair_for_tests(&vs, &default_ps_key(), VariantKey::default());
    assert!(msl.contains("pow(ndoth, mat_power)"), "{msl}");
    // The specular colour keeps its alpha: the sum of the lights' specular
    // terms, alpha included, weighted by the material specular source.
    assert!(msl.contains("float4 specAccum = float4(0.0);"), "{msl}");
    assert!(
        msl.contains("out.color1 = saturate(specAccum * vs_c[12]);"),
        "{msl}"
    );
    assert!(!msl.contains("saturate(specAccum), 0.0"), "{msl}");
}

#[test]
fn specular_term_reads_light_specular_row() {
    // The specular weight is lightSpecular × matSpecular — the light's
    // dedicated specular row at base+5 (slot 0 → vs_c[20]), not its
    // diffuse row at base+2.
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.flags.set(FfVsFlags::SPECULAR_ENABLE, true);
    vs.light_active_mask = 1;
    vs.light_directional_mask = 1;
    let msl = emit_pair_for_tests(&vs, &default_ps_key(), VariantKey::default());
    assert!(
        msl.contains("specAccum += atten * specFactor * float4(vs_c[20].rgb, vs_c[17].w);"),
        "{msl}"
    );
}

#[test]
fn local_viewer_flag_selects_view_vector_model() {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.flags.set(FfVsFlags::SPECULAR_ENABLE, true);
    vs.light_active_mask = 1;
    vs.light_directional_mask = 1;

    // LOCAL_VIEWER clear → constant infinite-viewer direction.
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(msl.contains("float3 V = float3(0.0, 0.0, -1.0);"), "{msl}");
    assert!(!msl.contains("normalize(-posEye)"), "{msl}");

    // LOCAL_VIEWER set → per-vertex direction to the eye.
    vs.flags.set(FfVsFlags::LOCAL_VIEWER, true);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(msl.contains("float3 V = normalize(-posEye);"), "{msl}");
}

#[test]
fn spot_light_emits_cone_factor() {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.light_active_mask = 1;
    vs.light_spot_mask = 1;
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    // Slot 0 rows: direction 16, ambient 18, attenuation 19, specular 20.
    assert!(msl.contains("float rho = dot(-L, vs_c[16].xyz);"), "{msl}");
    assert!(
        msl.contains("pow(saturate(rho * vs_c[20].w + vs_c[18].w), vs_c[16].w)"),
        "{msl}"
    );
    // Spot keeps the POINT distance attenuation + range cutoff.
    assert!(msl.contains("atten_k"), "{msl}");
}

#[test]
fn directional_and_point_lights_emit_no_cone_factor() {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.light_active_mask = 0b11;
    vs.light_directional_mask = 0b01; // slot 0 directional, slot 1 point
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(!msl.contains("rho"), "{msl}");
}

#[test]
fn the_light_vector_is_declared_only_where_it_is_read() {
    // `L` has three readers: the diffuse N.L term and the specular
    // half-angle, both of which need a vertex normal, and the spot cone
    // factor. A light with none of them would declare a local nothing reads.
    for normal in [false, true] {
        for specular in [false, true] {
            for (directional, spot) in [(true, false), (false, false), (false, true)] {
                let mut vs = default_vs_key();
                vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
                vs.flags.set(FfVsFlags::HAS_NORMAL, normal);
                vs.flags.set(FfVsFlags::SPECULAR_ENABLE, specular);
                vs.light_active_mask = 1;
                vs.light_directional_mask = u8::from(directional);
                vs.light_spot_mask = u8::from(spot);
                let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
                let case = format!(
                    "normal={normal} specular={specular} directional={directional} spot={spot}\n{msl}"
                );

                assert_eq!(
                    msl.matches("float3 L = ").count(),
                    usize::from(normal || spot),
                    "{case}"
                );
                // Each reader appears exactly under the condition that emits
                // it, so a declaration is present wherever one is read.
                assert_eq!(msl.contains("dot(n, L)"), normal, "{case}");
                assert_eq!(
                    msl.contains("normalize(L + V)"),
                    normal && specular,
                    "{case}"
                );
                assert_eq!(msl.contains("dot(-L,"), spot, "{case}");
                // Slot 0's ambient row is 18; its term reads no light vector
                // and applies to every light, and the POINT / SPOT distance
                // attenuation keeps its own use of `toL`.
                assert!(msl.contains("diffuseAccum += atten * (vs_c[18]"), "{case}");
                assert_eq!(
                    msl.contains("float dist = length(toL);"),
                    !directional,
                    "{case}"
                );
            }
        }
    }
}

#[test]
fn the_eye_space_position_is_declared_only_where_it_is_read() {
    // `posEye` has three kinds of reader: the vertex-to-light vector of a
    // POINT or SPOT light, the local-viewer `V`, which also needs a normal
    // and specular, and the texgen modes that read camera-space position or
    // a reflection vector. A key with none of them would declare a local
    // nothing reads; a key with one that lost the declaration would not
    // compile, so every combination is swept.
    for bits in 0u8..16 {
        let lighting = bits & 1 != 0;
        let normal = bits & 2 != 0;
        let specular = bits & 4 != 0;
        let local_viewer = bits & 8 != 0;
        // (active, directional, spot) masks: no light, directional, point, spot.
        for (light_active, directional, spot) in [(0, 0, 0), (1, 1, 0), (1, 0, 0), (1, 0, 1)] {
            // TCI modes: passthru, CAMERASPACENORMAL, CAMERASPACEPOSITION,
            // CAMERASPACEREFLECTIONVECTOR, SPHEREMAP.
            for tci in 0u8..=4 {
                for blend in [0u8, 1] {
                    let mut vs = default_vs_key();
                    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, lighting);
                    vs.flags.set(FfVsFlags::HAS_NORMAL, normal);
                    vs.flags.set(FfVsFlags::SPECULAR_ENABLE, specular);
                    vs.flags.set(FfVsFlags::LOCAL_VIEWER, local_viewer);
                    vs.light_active_mask = light_active;
                    vs.light_directional_mask = directional;
                    vs.light_spot_mask = spot;
                    vs.tex_coord_count = 1;
                    vs.input_tex_coord_count = 1;
                    vs.tci[0] = tci_entry(tci, 0);
                    vs.vertex_blend_count = blend;
                    vs.declared_weights_count = blend;
                    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
                    let case = format!(
                        "lighting={lighting} normal={normal} specular={specular} local_viewer={local_viewer} light={light_active}/{directional}/{spot} tci={tci} blend={blend}\n{msl}"
                    );

                    // Modes 3 and 4 reflect the eye direction, about a zero
                    // normal where the vertex has none, so both read the
                    // eye-space position either way.
                    let texgen_reads = matches!(tci, 2..=4);
                    let light_vector_reads = lighting && light_active != 0 && directional == 0;
                    // The specular view vector is read by the half-angle
                    // inside the per-light block, so it needs an active slot
                    // as much as it needs a normal.
                    let lit_specular = lighting && normal && specular && light_active != 0;
                    let local_viewer_reads = lit_specular && local_viewer;
                    let reads = texgen_reads || light_vector_reads || local_viewer_reads;

                    assert_eq!(
                        msl.matches("float3 posEye = ").count(),
                        usize::from(reads),
                        "{case}"
                    );
                    // Each reader appears exactly under the condition that
                    // emits it, so a declaration is present wherever one is
                    // read and the name never occurs undeclared.
                    assert_eq!(msl.contains(" - posEye;"), light_vector_reads, "{case}");
                    assert_eq!(
                        msl.contains("normalize(-posEye)"),
                        local_viewer_reads,
                        "{case}"
                    );
                    assert_eq!(msl.contains("float4(posEye, 0.0)"), tci == 2, "{case}");
                    assert_eq!(
                        msl.contains("normalize(posEye)"),
                        tci == 3 || tci == 4,
                        "{case}"
                    );
                    assert_eq!(msl.contains("posEye"), reads, "{case}");
                    // The blended path has its own declaration site, and the
                    // infinite-viewer `V` is the term that must not move with
                    // the declaration.
                    assert_eq!(
                        msl.contains("float3 posEye = pos_view.xyz;"),
                        reads && blend != 0,
                        "{case}"
                    );
                    assert_eq!(
                        msl.contains("float3 V = float3(0.0, 0.0, -1.0);"),
                        lit_specular && !local_viewer,
                        "{case}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_eye_space_normal_is_declared_only_where_it_is_read() {
    // `n` has two kinds of reader, both of which need a vertex normal: the
    // diffuse N.L term and the specular half-angle, which sit inside the
    // per-light block, and the CAMERASPACENORMAL, CAMERASPACEREFLECTIONVECTOR
    // and SPHEREMAP texgen modes, which read the same value. A key with no
    // reader would declare a local nothing reads; a key with one that lost
    // the declaration would not compile, so every combination is swept.
    for bits in 0u8..32 {
        let lighting = bits & 1 != 0;
        let normal = bits & 2 != 0;
        let specular = bits & 4 != 0;
        let local_viewer = bits & 8 != 0;
        let normalize_normals = bits & 16 != 0;
        // (active, directional, spot) masks: no light, directional, point, spot.
        for (light_active, directional, spot) in [(0, 0, 0), (1, 1, 0), (1, 0, 0), (1, 0, 1)] {
            // TCI modes: passthru, CAMERASPACENORMAL, CAMERASPACEPOSITION,
            // CAMERASPACEREFLECTIONVECTOR, SPHEREMAP.
            for tci in 0u8..=4 {
                for blend in [0u8, 1] {
                    let mut vs = default_vs_key();
                    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, lighting);
                    vs.flags.set(FfVsFlags::HAS_NORMAL, normal);
                    vs.flags.set(FfVsFlags::SPECULAR_ENABLE, specular);
                    vs.flags.set(FfVsFlags::LOCAL_VIEWER, local_viewer);
                    vs.flags
                        .set(FfVsFlags::NORMALIZE_NORMALS, normalize_normals);
                    vs.light_active_mask = light_active;
                    vs.light_directional_mask = directional;
                    vs.light_spot_mask = spot;
                    vs.tex_coord_count = 1;
                    vs.input_tex_coord_count = 1;
                    vs.tci[0] = tci_entry(tci, 0);
                    vs.vertex_blend_count = blend;
                    vs.declared_weights_count = blend;
                    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
                    let case = format!(
                        "lighting={lighting} normal={normal} specular={specular} local_viewer={local_viewer} normalize={normalize_normals} light={light_active}/{directional}/{spot} tci={tci} blend={blend}\n{msl}"
                    );

                    // Every texgen mode has a normal-less arm that reads a
                    // zero normal in place of `n`, and the lighting terms live inside the
                    // per-light block, so an enabled lighting branch with no
                    // active slot reads nothing either.
                    let texgen_reads = normal && matches!(tci, 1 | 3 | 4);
                    let lit_reads = lighting && normal && light_active != 0;
                    let reads = texgen_reads || lit_reads;

                    assert_eq!(
                        msl.matches("float3 n = ").count(),
                        usize::from(reads),
                        "{case}"
                    );
                    // Each reader appears exactly under the condition that
                    // emits it, so a declaration is present wherever one is
                    // read and the name never occurs undeclared.
                    assert_eq!(msl.contains("dot(n, L)"), lit_reads, "{case}");
                    assert_eq!(msl.contains("dot(n, H)"), lit_reads && specular, "{case}");
                    assert_eq!(
                        msl.contains("reflect(E_tci, n)"),
                        normal && (tci == 3 || tci == 4),
                        "{case}"
                    );
                    assert_eq!(msl.contains("float4(n, 0.0)"), normal && tci == 1, "{case}");
                    // The name is a single letter, so it is counted as a
                    // token rather than as a substring: no token at all is
                    // what says the shader neither declares nor reads it.
                    let tokens = msl
                        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .filter(|t| *t == "n")
                        .count();
                    assert_eq!(tokens > 0, reads, "{case}");
                    // The terms that must not move with the declaration: the
                    // renormalization rides with it whenever NORMALIZENORMALS
                    // is set, lit or not, blended or not, and the
                    // normal-less texgen arms do not.
                    assert_eq!(
                        msl.contains("    n = normalize(n);"),
                        reads && normalize_normals,
                        "{case}"
                    );
                    assert_eq!(
                        msl.contains("float3 R_tci = E_tci;"),
                        (tci == 3 || tci == 4) && !normal,
                        "{case}"
                    );
                    // Passthru reads the zero-dimension set as zero too.
                    assert_eq!(
                        msl.contains("float4 raw0 = float4(0.0);"),
                        tci == 0 || (tci == 1 && !normal),
                        "{case}"
                    );
                    assert!(!msl.contains("n_texgen"), "{case}");
                }
            }
        }
    }
}

/// Identifier tokens of one emitted MSL statement, with their byte offsets.
///
/// A numeric literal is consumed whole, so the `u` of `4u` and the `e` of
/// `1e-30` never read as an identifier.
fn msl_identifiers(stmt: &str) -> Vec<(usize, &str)> {
    let bytes = stmt.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            tokens.push((start, &stmt[start..i]));
        } else if bytes[i].is_ascii_digit() {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.') {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    tokens
}

/// Byte offset of the target of a plain `name... = value;` assignment.
///
/// The target is written, not read. A compound assignment (`+=`, `*=`) and a
/// comparison read their left-hand side, so neither is one of these. `tokens`
/// are the statement's own [`msl_identifiers`].
fn plain_write_target(stmt: &str, tokens: &[(usize, &str)]) -> Option<usize> {
    let bytes = stmt.as_bytes();
    let eq = stmt.find('=')?;
    if eq == 0
        || matches!(
            bytes[eq - 1],
            b'+' | b'-' | b'*' | b'/' | b'<' | b'>' | b'!' | b'='
        )
        || bytes.get(eq + 1) == Some(&b'=')
    {
        return None;
    }
    // No token spans an `=`, so the tokens that start ahead of it are the
    // tokens of the text ahead of it.
    let &(offset, _) = tokens.first().filter(|&&(offset, _)| offset < eq)?;
    (offset == 0).then_some(0)
}

/// Name and byte offset of the local an emitted statement declares.
///
/// `None` when the statement declares nothing. A statement that does declare
/// something in a shape this does not understand panics instead of being
/// skipped, so an emitted shape the parser has not been taught fails the
/// sweep rather than disappearing from it. `tokens` are the statement's own
/// [`msl_identifiers`].
fn declared_local<'a>(stmt: &'a str, tokens: &[(usize, &'a str)]) -> Option<(usize, &'a str)> {
    const ADDRESS_SPACES: [&str; 4] = ["constant", "device", "thread", "threadgroup"];
    const STATEMENT_HEADS: [&str; 8] = [
        "return", "if", "else", "for", "while", "do", "break", "continue",
    ];
    const TYPES: [&str; 21] = [
        "bool", "float", "float2", "float3", "float4", "float2x2", "float3x3", "float4x4", "half",
        "half2", "half3", "half4", "int", "int2", "int3", "int4", "uint", "uint2", "uint3",
        "uint4", "Varyings",
    ];
    let &(first_offset, first) = tokens.first()?;
    if first_offset != 0 || STATEMENT_HEADS.contains(&first) {
        return None;
    }
    let type_index = usize::from(ADDRESS_SPACES.contains(&first));
    let &(type_offset, type_name) = tokens.get(type_index)?;
    let &(name_offset, name) = tokens.get(type_index + 1)?;
    // A declaration separates its type from its name by whitespace and at
    // most a pointer or reference marker. A `.`, an operator or a bracket
    // there means some other statement.
    let gap = &stmt[type_offset + type_name.len()..name_offset];
    if gap.is_empty() || !gap.chars().all(|c| c == ' ' || c == '*' || c == '&') {
        return None;
    }
    assert!(TYPES.contains(&type_name), "unknown local type: `{stmt}`");
    let tail = stmt[name_offset + name.len()..].trim_start();
    assert!(
        tail == ";" || tail.starts_with('='),
        "unknown declaration shape: `{stmt}`"
    );
    Some((name_offset, name))
}

/// What one pass over the text of an emitted function finds.
struct LocalScan<'a> {
    /// Every name some statement of the whole text names as an identifier of its own.
    ///
    /// A declaration counts, and a field of something else does not, which is
    /// the identifier rule the unread-local parser uses.
    read: FxHashSet<&'a str>,
    /// Locals the entry point declares and no later statement reads.
    ///
    /// In the order their scopes end.
    unread: Vec<String>,
}

/// Locals the emitted vertex or fragment function declares and no later statement reads.
fn unread_locals(msl: &str) -> Vec<String> {
    scan_locals(msl).unread
}

/// The names an emitted function reads, and the locals it declares and never reads.
///
/// Each line is tokenised once and its tokens answer both, except that a line
/// holding a one-line block is tokenised once more per `{` or `}` segment. The
/// parser reads this emitter's own regular output, not general MSL. It
/// understands one statement per line; `{` and `}` alone on a line as the
/// block delimiters, plus a one-line block whose body declares nothing, which
/// covers an `if (...) { ... }` and the `return FfPsOut { ... };` of the
/// sample-masked fragment function; a declaration
/// `[<address space>] <type> [*]<name>[ = <value>];` whose value may run on
/// over the following lines until one ends in a semicolon; and a plain
/// assignment, whose target is a write. Every other occurrence of a name as an
/// identifier not preceded by `.` is a read, so a `.w` swizzle cannot stand in
/// for a local called `w`. Each block is a scope of its own, so one per-light
/// block's `L` is not satisfied by the next block's use of the name. Anything
/// else that looks like a declaration panics, and so does a body that does not
/// parse to its closing brace. The search for unread locals skips everything
/// ahead of the entry point, which is where the structs, the shared helpers and
/// the fragment output struct live; the reads cover the whole text.
fn scan_locals(msl: &str) -> LocalScan<'_> {
    let mut read = FxHashSet::default();
    let mut scopes: Vec<Vec<(&str, bool)>> = Vec::new();
    let mut in_signature = false;
    let mut continued = false;
    let mut body_done = false;
    let mut declarations = 0usize;
    let mut unread = Vec::new();
    for line in msl.lines() {
        let stmt = line.trim();
        let tokens = msl_identifiers(stmt);
        let field = |offset: usize| offset > 0 && stmt.as_bytes()[offset - 1] == b'.';
        read.extend(
            tokens
                .iter()
                .filter(|&&(offset, _)| !field(offset))
                .map(|&(_, token)| token),
        );
        if body_done {
            continue;
        }
        if scopes.is_empty() {
            // Everything ahead of the entry point's own body: the input
            // struct, the varyings, the shared per-draw uniform, the
            // normal-matrix helpers and the fragment output struct.
            if stmt.starts_with("vertex ") || stmt.starts_with("fragment ") {
                in_signature = true;
            } else if in_signature && stmt == ") {" {
                in_signature = false;
                scopes.push(Vec::new());
            }
            continue;
        }
        if stmt == "{" {
            scopes.push(Vec::new());
            continue;
        }
        if stmt == "}" {
            let scope = scopes.pop().expect("an open scope for every closing brace");
            unread.extend(
                scope
                    .iter()
                    .filter(|(_, read)| !read)
                    .map(|(name, _)| (*name).to_string()),
            );
            body_done = scopes.is_empty();
            continue;
        }
        let declared = if continued {
            None
        } else if stmt.contains('{') || stmt.contains('}') {
            // A one-line block keeps its body in the enclosing scope, which
            // holds only while that body declares nothing.
            for segment in stmt.split(['{', '}']) {
                let segment = segment.trim();
                assert!(
                    declared_local(segment, &msl_identifiers(segment)).is_none(),
                    "a declaration inside a one-line block is not understood: `{stmt}`"
                );
            }
            None
        } else {
            declared_local(stmt, &tokens)
        };
        let write_target = if declared.is_some() {
            None
        } else {
            plain_write_target(stmt, &tokens)
        };
        for &(offset, token) in &tokens {
            if Some(offset) == declared.map(|(at, _)| at) || Some(offset) == write_target {
                continue;
            }
            if field(offset) {
                continue;
            }
            if let Some(decl) = scopes
                .iter_mut()
                .rev()
                .flat_map(|scope| scope.iter_mut().rev())
                .find(|(name, _)| *name == token)
            {
                decl.1 = true;
            }
        }
        if let Some((_, name)) = declared {
            declarations += 1;
            scopes
                .last_mut()
                .expect("an open scope")
                .push((name, false));
        }
        continued = !stmt.ends_with(';') && !stmt.ends_with('}');
    }
    assert!(
        scopes.is_empty() && declarations > 0,
        "the function body did not parse to its closing brace:\n{msl}"
    );
    LocalScan { read, unread }
}

#[test]
fn no_vertex_shader_local_is_declared_unread() {
    // A local nothing reads is a Metal compiler warning per shader, and the
    // signal that an emitter branch writes something no branch consumes. The
    // declaration and its readers sit under separate conditions in `emit_vs`,
    // so the check is a sweep of the key bits that gate either: lighting with
    // its normal, specular, viewer and renormalization flags, the light type
    // and active masks, every TCI mode, vertex blending in its three index
    // and weight shapes, and, on a handful of bases, the fog modes, the point
    // size, the clip planes, the texture transform and the pre-transformed
    // path. Whatever a future branch declares is covered by name.
    let mut reported: Vec<(String, String)> = Vec::new();
    let mut check = |vs: &FfVsKey| {
        for local in unread_locals(&emit_vs_ff_named(vs, DEFAULT_VS_ENTRY)) {
            if !reported.iter().any(|(name, _)| *name == local) {
                reported.push((local, format!("{vs:?}")));
            }
        }
    };

    for bits in 0u8..32 {
        // (active, directional, spot) masks: no light, directional, point,
        // spot, and two slots of different types at once.
        for (light_active, directional, spot) in
            [(0, 0, 0), (1, 1, 0), (1, 0, 0), (1, 0, 1), (3, 1, 2)]
        {
            // TCI modes: passthru, CAMERASPACENORMAL, CAMERASPACEPOSITION,
            // CAMERASPACEREFLECTIONVECTOR, SPHEREMAP.
            for tci in 0u8..=4 {
                // Vertex blend: off, one and two sequential matrices, the
                // weightless indexed single matrix (D3DVBF_0WEIGHTS), and
                // three indexed matrices.
                for (blend, weights, blend_flags) in [
                    (0, 0, FfVsFlags::empty()),
                    (1, 1, FfVsFlags::empty()),
                    (2, 2, FfVsFlags::empty()),
                    (
                        1,
                        0,
                        FfVsFlags::VERTEX_BLEND_INDEXED | FfVsFlags::DECLARED_INDICES,
                    ),
                    (
                        3,
                        3,
                        FfVsFlags::VERTEX_BLEND_INDEXED | FfVsFlags::DECLARED_INDICES,
                    ),
                ] {
                    let mut vs = default_vs_key();
                    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, bits & 1 != 0);
                    vs.flags.set(FfVsFlags::HAS_NORMAL, bits & 2 != 0);
                    vs.flags.set(FfVsFlags::SPECULAR_ENABLE, bits & 4 != 0);
                    vs.flags.set(FfVsFlags::LOCAL_VIEWER, bits & 8 != 0);
                    vs.flags.set(FfVsFlags::NORMALIZE_NORMALS, bits & 16 != 0);
                    vs.flags.insert(blend_flags);
                    vs.light_active_mask = light_active;
                    vs.light_directional_mask = directional;
                    vs.light_spot_mask = spot;
                    vs.tex_coord_count = 1;
                    vs.input_tex_coord_count = 1;
                    vs.tex_coord_dims[0] = 2;
                    vs.tci[0] = tci_entry(tci, 0);
                    vs.vertex_blend_count = blend;
                    vs.declared_weights_count = weights;
                    check(&vs);
                }
            }
        }
    }

    // The key bits that gate a local outside the lighting and texgen product
    // above, swept on each of four bases rather than multiplied into it.
    let mut bases = Vec::new();
    for (normal, lighting, blend, rhw) in [
        (true, false, 0, false),
        (true, true, 0, false),
        (true, true, 2, false),
        (false, false, 0, true),
    ] {
        let mut vs = default_vs_key();
        vs.flags.set(FfVsFlags::HAS_NORMAL, normal);
        vs.flags.set(FfVsFlags::LIGHTING_ENABLED, lighting);
        vs.flags.set(FfVsFlags::HAS_RHW, rhw);
        vs.flags.set(FfVsFlags::SPECULAR_ENABLE, lighting);
        vs.light_active_mask = u8::from(lighting);
        vs.vertex_blend_count = blend;
        vs.declared_weights_count = blend;
        bases.push(vs);
    }
    for base in &bases {
        for fog_mode in 0u8..=4 {
            for range_fog in [false, true] {
                for color1 in [false, true] {
                    let mut vs = base.clone();
                    vs.fog_mode = fog_mode;
                    vs.flags.set(FfVsFlags::RANGE_FOG, range_fog);
                    vs.flags.set(FfVsFlags::HAS_COLOR1, color1);
                    check(&vs);
                }
            }
        }
        for psize in [false, true] {
            for point_scale in [false, true] {
                let mut vs = base.clone();
                vs.flags.set(FfVsFlags::HAS_PSIZE, psize);
                vs.flags.set(FfVsFlags::POINT_SCALE, point_scale);
                check(&vs);
            }
        }
        for planes in 0..=6 {
            let mut vs = base.clone();
            vs.clip_plane_count = planes;
            check(&vs);
        }
        // Texture transform: disabled, COUNT1..COUNT4 and the projected
        // forms, over each input dimension and each TCI mode.
        for tt in [0u8, 1, 2, 3, 4, 0x12, 0x13, 0x14] {
            for dim in 0u8..=4 {
                for tci in 0u8..=4 {
                    let mut vs = base.clone();
                    vs.tex_coord_count = 1;
                    vs.input_tex_coord_count = 1;
                    vs.tex_coord_dims[0] = dim;
                    vs.tci[0] = tci_entry(tci, 0);
                    vs.tt_flags[0] = tt;
                    check(&vs);
                }
            }
        }
    }

    let report = reported
        .iter()
        .map(|(local, key)| format!("  {local} at {key}"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        reported.is_empty(),
        "locals declared without a reader, each with one key that declares it:\n{report}"
    );
}

#[test]
fn the_unread_local_parser_scopes_declarations_reads_and_writes() {
    // The sweep above is only as honest as its parser, so the rules are
    // pinned on a function written for the purpose: `kept` is read in a
    // nested block and on a run-on initializer, `run_on` after it, the inner
    // `shadowed` satisfies itself and not the outer one, `sibling` is named
    // only in the block after its own, `written` is only ever an assignment
    // target, and `w` appears only as another name's swizzle. The four
    // nothing reads are what it must report, in the order their scopes end.
    let msl = concat!(
        "#include <metal_stdlib>\n",
        "vertex Varyings vs_main(\n",
        "    VertexIn in [[stage_in]],\n",
        "    constant float4 &pos_fixup [[buffer(20)]]\n",
        ") {\n",
        "    Varyings out;\n",
        "    float kept = pos_fixup.x;\n",
        "    float w = 1.0;\n",
        "    float written;\n",
        "    float shadowed = pos_fixup.y;\n",
        "    float3 run_on = float3(\n",
        "        kept, kept, kept);\n",
        "    {\n",
        "        float sibling = pos_fixup.z;\n",
        "        out.color0 = float4(kept + pos_fixup.w);\n",
        "    }\n",
        "    {\n",
        "        float shadowed = pos_fixup.w;\n",
        "        out.color1 = float4(sibling + shadowed);\n",
        "    }\n",
        "    written = 1.0;\n",
        "    out.position = float4(run_on, 1.0);\n",
        "    return out;\n",
        "}\n",
    );
    assert_eq!(unread_locals(msl), ["sibling", "w", "written", "shadowed"]);
}

/// The pixel twin of the vertex sweep, shared by the five sweeps of the fragment emitter.
///
/// The fragment function declares the temporary register, one texture sample
/// per stage that reads one, the cascade result, the fog terms and the
/// point-sprite stage-in copy, each under a condition of its own, and a local
/// nothing reads is a Metal compiler warning per shader. The sweeps cover what
/// gates any of them: every operation in the colour role and in the alpha role
/// against every argument pair, the result register, texture presence, the
/// cascade's length and its DISABLE terminator, the variant bits the emitter
/// branches on, and the bump-environment stages. Whatever a future branch
/// declares is covered by name.
///
/// Both checks read the emitted text and nothing else, so a key whose text an
/// earlier key of the same sweep already produced is not checked again.
struct PsLocalSweep {
    /// Each unread local once, with the first key that declares it.
    reported: Vec<(String, String)>,
    /// The emitted texts already checked.
    checked: FxHashSet<String>,
}

impl PsLocalSweep {
    fn new() -> Self {
        Self {
            reported: Vec::new(),
            checked: FxHashSet::default(),
        }
    }

    fn check(&mut self, ps: &FfPsKey, variant: VariantKey) {
        let msl = emit_ps_ff_named(ps, variant, DEFAULT_PS_ENTRY);
        assert_eq!(
            (ps.sampled_stage_mask(), ps.reads_temp()),
            text_sampled_stages_and_temp(ps),
            "the key's sampled stages and temporary reader differ from the text's for {ps:?}:\n{msl}"
        );
        assert_canonical_emits_the_same(ps, variant, &msl);
        if self.checked.contains(&msl) {
            return;
        }
        let scan = scan_locals(&msl);
        // The complement of the sweep, and the half Metal would refuse: a
        // local the function reads has to be declared, so a sample or a write
        // the emitter drops cannot take a reader with it.
        for name in ["temp", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"] {
            assert!(
                !scan.read.contains(name) || msl.contains(&format!("float4 {name} = ")),
                "`{name}` is read and never declared for {ps:?} with {variant:?}:\n{msl}"
            );
        }
        for local in scan.unread {
            if !self.reported.iter().any(|(name, _)| *name == local) {
                self.reported
                    .push((local, format!("{ps:?} with {variant:?}")));
            }
        }
        self.checked.insert(msl);
    }

    fn assert_none_unread(&self) {
        let report = self
            .reported
            .iter()
            .map(|(local, key)| format!("  {local} at {key}"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            self.reported.is_empty(),
            "locals declared without a reader, each with one key that declares it:\n{report}"
        );
    }
}

/// Does an emitted stage expression read the local called `name`?
///
/// The identifier itself: a longer name that merely contains it is not a read,
/// and neither is a field of something else.
fn names_local(expr: &str, name: &str) -> bool {
    let bytes = expr.as_bytes();
    let boundary = |b: u8| !(b.is_ascii_alphanumeric() || b == b'_');
    expr.match_indices(name).any(|(at, _)| {
        let before = at == 0 || (boundary(bytes[at - 1]) && bytes[at - 1] != b'.');
        let end = at + name.len();
        before && (end == bytes.len() || boundary(bytes[end]))
    })
}

/// The oracle for [`FfPsKey::sampled_stage_mask`] and `reads_temp`, read off the emitted text.
///
/// A stage with expressions samples when one of them names its texture local,
/// unless it writes a temporary nothing reads. A bump-environment stage, which
/// has no expressions, samples when it has a texture and the next stage
/// samples. The temporary is read when any expression names it.
fn text_sampled_stages_and_temp(ps: &FfPsKey) -> (u16, bool) {
    use super::{FfStageResult, StageAlpha, stage_expressions};
    let active = ps.active_stages();
    let exprs: Vec<Option<(String, StageAlpha)>> = active
        .iter()
        .enumerate()
        .map(|(i, stage)| (!stage.is_bump_env()).then(|| stage_expressions(*stage, i)))
        .collect();
    let alpha_names =
        |alpha: &StageAlpha, name: &str| matches!(alpha, StageAlpha::Op(e) if names_local(e, name));
    let reads_temp = exprs
        .iter()
        .flatten()
        .any(|(color, alpha)| names_local(color, "temp") || alpha_names(alpha, "temp"));
    let mut mask = 0u16;
    for (i, (stage, expressions)) in active.iter().zip(&exprs).enumerate().rev() {
        let samples = match expressions {
            None => stage.has_texture() && mask & (1u16 << (i + 1)) != 0,
            Some(_) if stage.result() == FfStageResult::Temp && !reads_temp => false,
            Some((color, alpha)) => {
                let texture = format!("t{i}");
                names_local(color, &texture) || alpha_names(alpha, &texture)
            }
        };
        if samples {
            mask |= 1u16 << i;
        }
    }
    (mask, reads_temp)
}

/// The highest `ps_c` row the emitted text reads, plus one.
fn constant_rows_read(msl: &str) -> u8 {
    msl.match_indices("ps_c[")
        .map(|(at, open)| {
            let digits: String = msl[at + open.len()..]
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            digits.parse::<u8>().expect("a ps_c row is a literal") + 1
        })
        .max()
        .unwrap_or(0)
}

/// The canonical form of `ps` emits `msl`, is its own canonical form, and binds every row it reads.
fn assert_canonical_emits_the_same(ps: &FfPsKey, variant: VariantKey, msl: &str) {
    let canonical = ps.canonical();
    assert_eq!(
        emit_ps_ff_named(&canonical, variant, DEFAULT_PS_ENTRY),
        msl,
        "the canonical key {canonical:?} emits other text than {ps:?}"
    );
    assert_eq!(canonical.canonical(), canonical, "{ps:?}");
    assert!(
        canonical.constant_rows() >= constant_rows_read(msl),
        "{canonical:?} binds {} constant rows and the text reads more:\n{msl}",
        canonical.constant_rows()
    );
    assert_eq!(
        canonical.sampled_stage_mask(),
        ps.sampled_stage_mask(),
        "{ps:?}"
    );
}

/// Every D3D9 texture operation, plus an undefined code for the fallback arm.
///
/// `D3DTOP_PREMODULATE` and the undefined code reach the emitter's arg1 fallback.
fn ps_sweep_ops() -> Vec<u8> {
    (1u32..=26)
        .chain(std::iter::once(200))
        .map(narrow)
        .collect()
}

/// Every argument selector, plus a modifier on the texture and on the temporary.
///
/// The modifiers wrap the expression that names the local.
fn ps_sweep_args() -> Vec<u8> {
    use mtld3d_types::{D3DTA_COMPLEMENT, D3DTA_CONSTANT, D3DTA_TEMP, D3DTA_TFACTOR};
    [
        D3DTA_DIFFUSE,
        D3DTA_CURRENT,
        D3DTA_TEXTURE,
        D3DTA_TFACTOR,
        D3DTA_SPECULAR,
        D3DTA_TEMP,
        D3DTA_CONSTANT,
        D3DTA_TEXTURE | D3DTA_ALPHAREPLICATE,
        D3DTA_TEMP | D3DTA_COMPLEMENT,
    ]
    .map(narrow)
    .to_vec()
}

fn stage_flags(texture: bool, temp_result: bool) -> FfStageFlags {
    let mut flags = FfStageFlags::empty();
    flags.set(FfStageFlags::HAS_TEXTURE, texture);
    flags.set(FfStageFlags::RESULT_TEMP, temp_result);
    flags
}

#[test]
fn no_pixel_shader_local_is_declared_unread_in_one_stage() {
    // Every operation against every argument pair, in the colour role and in
    // the alpha role, with each result register and with and without a bound
    // texture.
    let mut sweep = PsLocalSweep::new();
    let ops = ps_sweep_ops();
    let args = ps_sweep_args();
    for &op in &ops {
        for &arg1 in &args {
            for &arg2 in &args {
                for temp_result in [false, true] {
                    for texture in [false, true] {
                        let flags = stage_flags(texture, temp_result);
                        let mut ps = default_ps_key();
                        ps.stages[0] = FfStage {
                            color_op: op,
                            color_arg1: arg1,
                            color_arg2: arg2,
                            alpha_op: narrow(D3DTOP_MODULATE),
                            alpha_arg1: narrow(D3DTA_DIFFUSE),
                            alpha_arg2: narrow(D3DTA_CURRENT),
                            flags,
                        };
                        sweep.check(&ps, VariantKey::default());
                        ps.stages[0] = FfStage {
                            color_op: narrow(D3DTOP_MODULATE),
                            color_arg1: narrow(D3DTA_DIFFUSE),
                            color_arg2: narrow(D3DTA_CURRENT),
                            alpha_op: op,
                            alpha_arg1: arg1,
                            alpha_arg2: arg2,
                            flags,
                        };
                        sweep.check(&ps, VariantKey::default());
                    }
                }
            }
        }
    }
    sweep.assert_none_unread();
}

#[test]
fn no_pixel_shader_local_is_declared_unread_across_the_temporary_register() {
    // Two stages over the temporary register: a writer whose result is CURRENT
    // or TEMP, a reader whose operation and arguments decide whether the
    // temporary is read at all, and a stage behind a DISABLE that reads both
    // the temporary and a texture from where the cascade has already ended.
    use mtld3d_types::D3DTA_TEMP;

    let mut sweep = PsLocalSweep::new();
    let ops = ps_sweep_ops();
    let args = ps_sweep_args();
    for &op in &ops {
        for &arg in &args {
            for writer_temp in [false, true] {
                for reader_temp in [false, true] {
                    for texture in [false, true] {
                        for trailing in [false, true] {
                            let mut ps = default_ps_key();
                            ps.stages[0] = FfStage {
                                color_op: narrow(D3DTOP_MODULATE),
                                color_arg1: narrow(D3DTA_TEXTURE),
                                color_arg2: narrow(D3DTA_CURRENT),
                                alpha_op: narrow(D3DTOP_SELECTARG1),
                                alpha_arg1: narrow(D3DTA_TEXTURE),
                                alpha_arg2: narrow(D3DTA_CURRENT),
                                flags: stage_flags(texture, writer_temp),
                            };
                            ps.stages[1] = FfStage {
                                color_op: op,
                                color_arg1: arg,
                                color_arg2: narrow(D3DTA_TEMP),
                                alpha_op: op,
                                alpha_arg1: narrow(D3DTA_TEMP),
                                alpha_arg2: arg,
                                flags: stage_flags(texture, reader_temp),
                            };
                            if trailing {
                                ps.stages[3] = FfStage {
                                    color_op: narrow(D3DTOP_MODULATE),
                                    color_arg1: narrow(D3DTA_TEMP),
                                    color_arg2: narrow(D3DTA_TEXTURE),
                                    alpha_op: narrow(D3DTOP_SELECTARG1),
                                    alpha_arg1: narrow(D3DTA_TEMP),
                                    alpha_arg2: narrow(D3DTA_TEXTURE),
                                    flags: stage_flags(true, false),
                                };
                            }
                            sweep.check(&ps, VariantKey::default());
                        }
                    }
                }
            }
        }
    }
    sweep.assert_none_unread();
}

#[test]
fn no_pixel_shader_local_is_declared_unread_at_any_cascade_length() {
    // Every cascade length, each stage sampling a texture, with the result
    // register on CURRENT and on TEMP and with the last stage reading the
    // temporary.
    use mtld3d_types::D3DTA_TEMP;

    let mut sweep = PsLocalSweep::new();
    for count in 1usize..=8 {
        for temp_result in [false, true] {
            for last_reads_temp in [false, true] {
                let mut ps = default_ps_key();
                for stage in ps.stages.iter_mut().take(count) {
                    *stage = FfStage {
                        color_op: narrow(D3DTOP_MODULATE),
                        color_arg1: narrow(D3DTA_TEXTURE),
                        color_arg2: narrow(D3DTA_CURRENT),
                        alpha_op: narrow(D3DTOP_MODULATE),
                        alpha_arg1: narrow(D3DTA_TEXTURE),
                        alpha_arg2: narrow(D3DTA_CURRENT),
                        flags: stage_flags(true, temp_result),
                    };
                }
                if last_reads_temp {
                    ps.stages[count - 1].color_arg2 = narrow(D3DTA_TEMP);
                }
                sweep.check(&ps, VariantKey::default());
            }
        }
    }
    sweep.assert_none_unread();
}

#[test]
fn no_pixel_shader_local_is_declared_unread_under_any_variant_bit() {
    // The variant bits, swept on bases that differ in what the cascade itself
    // declares: no stage at all, a textured stage that reads its texture, one
    // that selects the other argument instead, one writing only the temporary,
    // and a DOTPRODUCT3 stage, whose colour operation supplies the alpha.
    use mtld3d_types::{D3DTOP_DOTPRODUCT3, D3DTOP_SELECTARG2};

    let mut sweep = PsLocalSweep::new();
    let mut bases = vec![default_ps_key()];
    for (color_op, color_arg2, temp_result) in [
        (D3DTOP_MODULATE, D3DTA_CURRENT, false),
        (D3DTOP_SELECTARG2, D3DTA_CURRENT, false),
        (D3DTOP_MODULATE, D3DTA_CURRENT, true),
        (D3DTOP_DOTPRODUCT3, D3DTA_DIFFUSE, false),
    ] {
        let mut ps = default_ps_key();
        ps.stages[0] = FfStage {
            color_op: narrow(color_op),
            color_arg1: narrow(D3DTA_TEXTURE),
            color_arg2: narrow(color_arg2),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_TEXTURE),
            alpha_arg2: narrow(D3DTA_CURRENT),
            flags: stage_flags(true, temp_result),
        };
        bases.push(ps);
    }
    let sampler_masks = [
        (0u16, 0u16, 0u16, 0u16, 0u16, 0u16, 0u16),
        (0b1, 0, 0, 0, 0, 0, 0),
        (0b1, 0b1, 0, 0, 0b1, 0, 0),
        (0b1, 0, 0b1, 0, 0, 0, 0),
        (0, 0, 0b1, 0b1, 0, 0, 0),
        (0, 0, 0, 0, 0, 0b1, 0),
        (0, 0, 0, 0, 0, 0, 0b1),
    ];
    for base in &bases {
        for specular_add in [false, true] {
            for tt_projected_mask in [0u8, 0b1] {
                let mut ps = base.clone();
                ps.specular_add = specular_add;
                ps.tt_projected_mask = tt_projected_mask;
                // 0 and D3DCMP_ALWAYS emit no discard; 9 is undefined and
                // takes the always-pass fallback.
                for alpha_func in 0u8..=9 {
                    sweep.check(
                        &ps,
                        VariantKey {
                            alpha_func,
                            ..VariantKey::default()
                        },
                    );
                }
                for fog_mode in 0u8..=4 {
                    for fog_table_mode in 0u8..=3 {
                        for source_w in [false, true] {
                            let mut flags = VariantFlags::empty();
                            flags.set(VariantFlags::FOG_SOURCE_W, source_w);
                            sweep.check(
                                &ps,
                                VariantKey {
                                    fog_mode,
                                    fog_table_mode,
                                    flags,
                                    ..VariantKey::default()
                                },
                            );
                        }
                    }
                }
                for flags in [
                    VariantFlags::FLAT_SHADE,
                    VariantFlags::SRGB_WRITE,
                    VariantFlags::POINT_SPRITE,
                    VariantFlags::NO_DEPTH_ATTACHMENT,
                    VariantFlags::LOD_BIAS,
                    VariantFlags::SAMPLE_MASK,
                    VariantFlags::VPOS_SCALE,
                    VariantFlags::all(),
                ] {
                    sweep.check(
                        &ps,
                        VariantKey {
                            flags,
                            sample_mask: 0b11,
                            ..VariantKey::default()
                        },
                    );
                }
                for (depth, depth_fetch, fetch4, fetch4_alpha, raw_red, volume, cube) in
                    sampler_masks
                {
                    sweep.check(
                        &ps,
                        VariantKey {
                            depth_sampler_mask: depth,
                            depth_fetch_mask: depth_fetch,
                            fetch4_mask: fetch4,
                            fetch4_alpha_mask: fetch4_alpha,
                            raw_depth_red_mask: raw_red,
                            volume_sampler_mask: volume,
                            cube_sampler_mask: cube,
                            ..VariantKey::default()
                        },
                    );
                }
            }
        }
    }
    sweep.assert_none_unread();
}

#[test]
fn no_pixel_shader_local_is_declared_unread_around_a_bump_stage() {
    // Bump-environment pairs: a bump stage with and without a texture and
    // with each argument pair, ahead of every operation on a next stage that
    // has or lacks a texture and writes CURRENT or TEMP, then a third stage
    // that ends the cascade, reads the temporary or is a bump stage itself.
    // The next stage's sample kind and projection vary, since each declares
    // its own coordinate locals.
    use mtld3d_types::{D3DTA_CONSTANT, D3DTA_TEMP};

    let mut sweep = PsLocalSweep::new();
    let ops = ps_sweep_ops();
    let bump_ops = [
        narrow(mtld3d_types::D3DTOP_BUMPENVMAP),
        narrow(mtld3d_types::D3DTOP_BUMPENVMAPLUMINANCE),
    ];
    let bump_args = [
        (narrow(D3DTA_TEXTURE), narrow(D3DTA_CURRENT)),
        (narrow(D3DTA_DIFFUSE), narrow(D3DTA_CURRENT)),
        (narrow(D3DTA_TEMP), narrow(D3DTA_CONSTANT)),
    ];
    let reads_temp_and_texture = FfStage {
        color_op: narrow(D3DTOP_MODULATE),
        color_arg1: narrow(D3DTA_TEMP),
        color_arg2: narrow(D3DTA_TEXTURE),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_TEMP),
        alpha_arg2: narrow(D3DTA_TEXTURE),
        flags: stage_flags(true, false),
    };
    let third_stages = [
        stage_disable(),
        reads_temp_and_texture,
        FfStage {
            color_op: bump_ops[1],
            color_arg1: narrow(D3DTA_TEXTURE),
            color_arg2: narrow(D3DTA_CURRENT),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_TEXTURE),
            alpha_arg2: narrow(D3DTA_CURRENT),
            flags: stage_flags(true, false),
        },
    ];
    let sample_kinds = [
        VariantKey::default(),
        VariantKey {
            cube_sampler_mask: 0b10,
            ..VariantKey::default()
        },
        VariantKey {
            depth_sampler_mask: 0b10,
            ..VariantKey::default()
        },
        VariantKey {
            depth_sampler_mask: 0b10,
            depth_fetch_mask: 0b10,
            raw_depth_red_mask: 0b10,
            ..VariantKey::default()
        },
        VariantKey {
            fetch4_mask: 0b10,
            ..VariantKey::default()
        },
        VariantKey {
            flags: VariantFlags::LOD_BIAS | VariantFlags::POINT_SPRITE,
            ..VariantKey::default()
        },
    ];
    for &bump_op in &bump_ops {
        for &(bump_arg1, bump_arg2) in &bump_args {
            for bump_texture in [false, true] {
                for &op in &ops {
                    for next_texture in [false, true] {
                        for next_temp in [false, true] {
                            for third in &third_stages {
                                let mut ps = default_ps_key();
                                ps.stages[0] = FfStage {
                                    color_op: bump_op,
                                    color_arg1: bump_arg1,
                                    color_arg2: bump_arg2,
                                    alpha_op: narrow(D3DTOP_SELECTARG1),
                                    alpha_arg1: narrow(D3DTA_TEMP),
                                    alpha_arg2: narrow(D3DTA_CURRENT),
                                    flags: stage_flags(bump_texture, false),
                                };
                                ps.stages[1] = FfStage {
                                    color_op: op,
                                    color_arg1: narrow(D3DTA_TEXTURE),
                                    color_arg2: narrow(D3DTA_CURRENT),
                                    alpha_op: op,
                                    alpha_arg1: narrow(D3DTA_TEXTURE),
                                    alpha_arg2: narrow(D3DTA_TEMP),
                                    flags: stage_flags(next_texture, next_temp),
                                };
                                ps.stages[2] = *third;
                                ps.stages[3] = reads_temp_and_texture;
                                for projected in [0u8, 0b10] {
                                    ps.tt_projected_mask = projected;
                                    for &variant in &sample_kinds {
                                        sweep.check(&ps, variant);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    sweep.assert_none_unread();
}

#[test]
fn fog_mode_4_sources_factor_from_specular_alpha() {
    // fog_mode 4 (vertex+table fog both D3DFOG_NONE) reads the COLOR1/specular
    // alpha as the per-vertex fog factor.
    let mut vs = default_vs_key();
    vs.flags.insert(FfVsFlags::HAS_COLOR1);
    vs.fog_mode = 4;
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(
        msl.contains("out.fog = float4(in.v3.w, 0.0, 0.0, 0.0);"),
        "fog_mode 4 must read the specular alpha:\n{msl}"
    );
    // No declared specular ⇒ default oFog = 1.0 (unfogged).
    let mut vs_no_spec = default_vs_key();
    vs_no_spec.fog_mode = 4;
    let msl_no_spec = emit_vs_ff_named(&vs_no_spec, DEFAULT_VS_ENTRY);
    assert!(
        msl_no_spec.contains("out.fog = float4(1.0);"),
        "fog_mode 4 without specular must default to unfogged:\n{msl_no_spec}"
    );
}

#[test]
fn ps_specular_add_emitted_before_fog_when_enabled() {
    let mut ps = default_ps_key();
    ps.specular_add = true;
    let variant = VariantKey {
        fog_mode: 3,
        ..VariantKey::default()
    };
    let msl = emit_ps_ff_named(&ps, variant, DEFAULT_PS_ENTRY);
    let add = msl
        .find("current = float4(saturate(current.rgb + in.color1.rgb), current.a);")
        .expect("specular add missing");
    let fog = msl.find("mix(fog_data[0].rgb").expect("fog blend missing");
    assert!(add < fog, "specular add must precede the fog blend:\n{msl}");
}

#[test]
fn ps_specular_add_absent_when_disabled() {
    let msl = emit_ps_ff_named(&default_ps_key(), VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(!msl.contains("in.color1"), "{msl}");
}

#[test]
fn d3dta_specular_resolves_to_color1() {
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_SPECULAR),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_DIFFUSE),
        ..FfStage::default()
    };
    let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(msl.contains("in.color1"), "{msl}");
}

#[test]
fn d3dta_specular_alpha_replicate_broadcasts() {
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_SPECULAR | D3DTA_ALPHAREPLICATE),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_DIFFUSE),
        ..FfStage::default()
    };
    let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(msl.contains("in.color1.aaaa"), "{msl}");
}

#[test]
fn unlit_missing_color0_defaults_to_white() {
    // A missing DIFFUSE stream reads opaque white (the D3D9 default for
    // an absent COLOR0), not the material diffuse constant.
    let mut vs = default_vs_key();
    vs.flags.remove(FfVsFlags::HAS_COLOR0);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(msl.contains("out.color0 = float4(1.0);"), "{msl}");
    assert!(!msl.contains("out.color0 = vs_c[10];"), "{msl}");
}

#[test]
fn unlit_color1_passes_through_vertex_specular() {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_COLOR1, true);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(msl.contains("out.color1 = in.v3;"), "{msl}");
}

#[test]
fn rhw_color1_passes_through_vertex_specular() {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_RHW, true);
    vs.flags.set(FfVsFlags::HAS_COLOR1, true);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(msl.contains("out.color1 = in.v3;"), "{msl}");
}

#[test]
fn diffuse_material_source_color1_reads_vertex_color() {
    // WoW writes DIFFUSEMATERIALSOURCE = MCS_COLOR1 (1) with COLORVERTEX = TRUE.
    // The lit modulator must become `in.v2` instead of `vs_c[10]` (the BGRA
    // swizzle happens at vertex-fetch via UChar4Normalized_BGRA). The diffuse
    // material constant lives at row 10 of the VS constant buffer (see the
    // layout in `ff.rs`).
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.light_active_mask = 1;
    vs.light_directional_mask = 1; // D3DLIGHT_DIRECTIONAL slot 0
    vs.diffuse_source = 1; // MCS_COLOR1
    vs.flags.set(FfVsFlags::COLOR_VERTEX, true);

    let msl = emit_pair_for_tests(&vs, &default_ps_key(), VariantKey::default());
    assert!(msl.contains("* in.v2"), "{msl}");
    assert!(!msl.contains("in.v2.zyxw"), "{msl}");
    assert!(!msl.contains("* vs_c[10]"), "{msl}");
}

#[test]
fn material_source_ignored_when_color_vertex_false() {
    // COLORVERTEX = FALSE: material-source selectors are ignored; always read
    // from the material constant. VS constant-buffer rows: vs_c[9] = global
    // ambient, vs_c[10] = material.diffuse, vs_c[11] = material.ambient.
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.light_active_mask = 1;
    vs.light_directional_mask = 1;
    vs.diffuse_source = 1;
    vs.ambient_source = 1;
    vs.flags.set(FfVsFlags::COLOR_VERTEX, false);

    let msl = emit_pair_for_tests(&vs, &default_ps_key(), VariantKey::default());
    assert!(msl.contains("vs_c[9] * vs_c[11]"), "{msl}");
    assert!(msl.contains("* vs_c[10]"), "{msl}");
}

#[test]
fn emits_texture_sample_and_modulate() {
    let mut vs = default_vs_key();
    vs.tex_coord_count = 1;
    vs.input_tex_coord_count = 1;
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: narrow(D3DTOP_MODULATE),
        color_arg1: narrow(D3DTA_TEXTURE),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_MODULATE),
        alpha_arg1: narrow(D3DTA_TEXTURE),
        alpha_arg2: narrow(D3DTA_CURRENT),
        flags: FfStageFlags::HAS_TEXTURE,
    };
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    assert!(msl.contains("texture2d<float> s0 [[texture(0)]]"), "{msl}");
    assert!(msl.contains("sampler samp0 [[sampler(0)]]"), "{msl}");
    assert!(
        msl.contains("float4 t0 = s0.sample(samp0, in.texcoord0.xy);"),
        "{msl}"
    );
    assert!(msl.contains("(t0 * current)"), "{msl}");
}

#[test]
fn depth_sampler_mask_emits_depth2d_and_sample_compare() {
    // A depth-format texture bound to an FF stage (sampleable shadow map) must
    // emit `depth2d<float>` + `sample_compare`, not `texture2d` + plain sample:
    // binding a `Depth32Float` texture to a `texture2d` slot, or using a
    // comparison sampler without `sample_compare`, both fail Metal validation.
    let mut vs = default_vs_key();
    vs.tex_coord_count = 1;
    vs.input_tex_coord_count = 1;
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: 2,   // SELECTARG1
        color_arg1: 2, // TEXTURE
        color_arg2: 1, // CURRENT
        alpha_op: 2,
        alpha_arg1: 2,
        alpha_arg2: 1,
        flags: FfStageFlags::HAS_TEXTURE,
    };

    // Colour variant (mask 0): plain texture2d + sample.
    let plain = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    assert!(
        plain.contains("texture2d<float> s0 [[texture(0)]]"),
        "{plain}"
    );
    assert!(
        plain.contains("float4 t0 = s0.sample(samp0, in.texcoord0.xy);"),
        "{plain}"
    );

    // Depth-bound variant (slot 0 set): depth2d + sample_compare.
    let depth = emit_pair_for_tests(
        &vs,
        &ps,
        VariantKey {
            depth_sampler_mask: 0b1,
            depth_fetch_mask: 0,
            fetch4_mask: 0,
            fetch4_alpha_mask: 0,
            raw_depth_red_mask: 0,
            ..VariantKey::default()
        },
    );
    assert!(
        depth.contains("depth2d<float> s0 [[texture(0)]]"),
        "{depth}"
    );
    assert!(
        depth.contains(
            "float4 t0 = float4(s0.sample_compare(samp0, in.texcoord0.xy, saturate(in.texcoord0.z), level(0)));"
        ),
        "{depth}"
    );
    assert!(
        !depth.contains("texture2d<float> s0"),
        "depth slot must not also emit texture2d: {depth}"
    );
}

/// A projected depth-compare stage divides both the coordinate and the reference by `.w`.
///
/// `D3DTTFF_PROJECTED` on a shadow-map stage asks for the projective lookup
/// the colour, Fetch4 and raw-depth branches already perform, so the
/// comparison reads `xy / w` against `z / w` with the same zero-`w` guard.
#[test]
fn projected_depth_compare_divides_coordinate_and_reference_by_w() {
    let mut vs = default_vs_key();
    vs.tex_coord_count = 1;
    vs.input_tex_coord_count = 1;
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_TEXTURE),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_TEXTURE),
        alpha_arg2: narrow(D3DTA_CURRENT),
        flags: FfStageFlags::HAS_TEXTURE,
    };
    ps.tt_projected_mask = 0b1;
    let depth = VariantKey {
        depth_sampler_mask: 0b1,
        ..VariantKey::default()
    };
    let msl = emit_pair_for_tests(&vs, &ps, depth);
    assert!(
        msl.contains(
            "float3 proj0 = in.texcoord0.w != 0.0 ? in.texcoord0.xyz / in.texcoord0.w : float3(0.0);"
        ),
        "{msl}"
    );
    assert!(
        msl.contains(
            "float4 t0 = float4(s0.sample_compare(samp0, proj0.xy, saturate(proj0.z), level(0)));"
        ),
        "{msl}"
    );
    assert!(!msl.contains("in.texcoord0.xy,"), "{msl}");
}

#[test]
fn volume_sampler_mask_emits_texture3d_and_xyz_sample() {
    // A volume (3D) texture bound to an FF stage must emit `texture3d<float>`
    // and sample with the texcoord's `.xyz` — the backing MTLTexture is
    // `MTLTextureType3D`, and binding it to a `texture2d` slot fails Metal's
    // type-check and samples black.
    let mut vs = default_vs_key();
    vs.tex_coord_count = 1;
    vs.input_tex_coord_count = 1;
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: 2,   // SELECTARG1
        color_arg1: 2, // TEXTURE
        color_arg2: 1, // CURRENT
        alpha_op: 2,
        alpha_arg1: 2,
        alpha_arg2: 1,
        flags: FfStageFlags::HAS_TEXTURE,
    };

    let volume = emit_pair_for_tests(
        &vs,
        &ps,
        VariantKey {
            volume_sampler_mask: 0b1,
            cube_sampler_mask: 0,
            ..VariantKey::default()
        },
    );
    assert!(
        volume.contains("texture3d<float> s0 [[texture(0)]]"),
        "{volume}"
    );
    assert!(
        volume.contains("float4 t0 = s0.sample(samp0, in.texcoord0.xyz);"),
        "{volume}"
    );
    assert!(
        !volume.contains("texture2d<float> s0"),
        "volume slot must not also emit texture2d: {volume}"
    );

    // Projected volume stage divides the full .xyz by .w.
    let mut ps_proj = ps;
    ps_proj.tt_projected_mask = 0b1;
    let projected = emit_pair_for_tests(
        &vs,
        &ps_proj,
        VariantKey {
            volume_sampler_mask: 0b1,
            cube_sampler_mask: 0,
            ..VariantKey::default()
        },
    );
    assert!(
        projected.contains(
            "float4 t0 = s0.sample(samp0, (in.texcoord0.w != 0.0 ? in.texcoord0.xyz / in.texcoord0.w : float3(0.0)));"
        ),
        "{projected}"
    );
}

#[test]
fn cube_sampler_mask_emits_texturecube_and_xyz_sample() {
    let mut vs = default_vs_key();
    vs.tex_coord_count = 1;
    vs.input_tex_coord_count = 1;
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: 2,
        color_arg1: 2,
        color_arg2: 1,
        alpha_op: 2,
        alpha_arg1: 2,
        alpha_arg2: 1,
        flags: FfStageFlags::HAS_TEXTURE,
    };

    let cube = emit_pair_for_tests(
        &vs,
        &ps,
        VariantKey {
            cube_sampler_mask: 1,
            ..VariantKey::default()
        },
    );
    assert!(
        cube.contains("texturecube<float> s0 [[texture(0)]]"),
        "{cube}"
    );
    assert!(
        cube.contains("float4 t0 = s0.sample(samp0, in.texcoord0.xyz);"),
        "{cube}"
    );
    assert!(!cube.contains("texture2d<float> s0"), "{cube}");
}

#[test]
fn point_filter_mask_moves_only_point_stages_onto_the_sub_texel_grid() {
    let mut vs = default_vs_key();
    vs.tex_coord_count = 2;
    vs.input_tex_coord_count = 2;
    let mut ps = default_ps_key();
    let stage = FfStage {
        color_op: 2,
        color_arg1: 2,
        color_arg2: 1,
        alpha_op: 2,
        alpha_arg1: 2,
        alpha_arg2: 1,
        flags: FfStageFlags::HAS_TEXTURE,
    };
    ps.stages[0] = stage;
    ps.stages[1] = stage;
    let msl = emit_pair_for_tests(
        &vs,
        &ps,
        VariantKey {
            point_filter_mask: 0b01,
            ..VariantKey::default()
        },
    );
    assert!(
        msl.contains("float4 t0 = s0.sample(samp0, (in.texcoord0.xy + subtexel[0]));"),
        "the point stage moves onto the grid:\n{msl}"
    );
    assert!(
        msl.contains("s1.sample(samp1, in.texcoord1.xy)"),
        "the linear stage samples its coordinate as given:\n{msl}"
    );
    let cube = emit_pair_for_tests(
        &vs,
        &ps,
        VariantKey {
            point_filter_mask: 0b01,
            cube_sampler_mask: 0b01,
            ..VariantKey::default()
        },
    );
    assert!(
        cube.contains("float4 t0 = s0.sample(samp0, in.texcoord0.xyz);"),
        "a point-filtered cube keeps its coordinate:\n{cube}"
    );
}

#[test]
fn only_a_point_filtered_variant_declares_the_sub_texel_table() {
    let vs = default_vs_key();
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: 2,
        color_arg1: 2,
        color_arg2: 1,
        alpha_op: 2,
        alpha_arg1: 2,
        alpha_arg2: 1,
        flags: FfStageFlags::HAS_TEXTURE,
    };
    let plain = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    assert!(!plain.contains("subtexel"), "{plain}");
    let point = emit_pair_for_tests(
        &vs,
        &ps,
        VariantKey {
            point_filter_mask: 0b01,
            ..VariantKey::default()
        },
    );
    assert!(
        point.contains(&format!(
            "constant float2 *subtexel [[buffer({PS_SUBTEXEL_SLOT})]]"
        )),
        "{point}"
    );
}

#[test]
fn emits_alpha_test_discard() {
    let vs = default_vs_key();
    let ps = default_ps_key();
    let variant = VariantKey {
        linked_input_mask: 0,
        alpha_func: narrow(D3DCMP_GREATER),
        fog_mode: 0,
        fog_table_mode: 0,
        depth_sampler_mask: 0,
        depth_fetch_mask: 0,
        fetch4_mask: 0,
        fetch4_alpha_mask: 0,
        raw_depth_red_mask: 0,
        sample_mask: 0,
        volume_sampler_mask: 0,
        cube_sampler_mask: 0,
        point_filter_mask: 0,
        tt_projected_mask: 0,
        color_out_mask: 0,
        flags: VariantFlags::empty(),
    };
    let msl = emit_pair_for_tests(&vs, &ps, variant);
    assert!(
        msl.contains("if (!(oC0.a > alpha_ref)) discard_fragment();"),
        "{msl}"
    );
    assert!(
        msl.contains("constant float &alpha_ref [[buffer(14)]]"),
        "{msl}"
    );
}

#[test]
fn emits_fog_blend_on_buffer_13_when_enabled() {
    let mut vs = default_vs_key();
    vs.fog_mode = narrow(D3DFOG_LINEAR);
    let ps = default_ps_key();
    let variant = VariantKey {
        linked_input_mask: 0,
        alpha_func: 0,
        fog_mode: 3,
        fog_table_mode: 0,
        depth_sampler_mask: 0,
        depth_fetch_mask: 0,
        fetch4_mask: 0,
        fetch4_alpha_mask: 0,
        raw_depth_red_mask: 0,
        sample_mask: 0,
        volume_sampler_mask: 0,
        cube_sampler_mask: 0,
        point_filter_mask: 0,
        tt_projected_mask: 0,
        color_out_mask: 0,
        flags: VariantFlags::empty(),
    };
    let msl = emit_pair_for_tests(&vs, &ps, variant);
    assert!(
        msl.contains("constant float4 *fog_data [[buffer(13)]]"),
        "fog data must bind on slot 13: {msl}"
    );
    assert!(
        msl.contains("mix(fog_data[0].rgb, oC0.rgb, saturate(in.fog.x))"),
        "PS must blend fog with fog_data[0]: {msl}"
    );
    // Fog color binds on its own buffer, and the PS constant buffer holds only
    // row 0 (texture factor) — nothing may index `ps_c[1]`.
    assert!(
        !msl.contains("ps_c[1]"),
        "fog color moved off ps_c — no reference should remain: {msl}"
    );
}

#[test]
fn omits_fog_blend_when_disabled() {
    let vs = default_vs_key();
    let ps = default_ps_key();
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    assert!(!msl.contains("fog_data"), "{msl}");
    assert!(!msl.contains("in.fog.x"), "{msl}");
}

#[test]
fn table_fog_computes_per_pixel_factor() {
    let vs = default_vs_key();
    let ps = default_ps_key();

    // LINEAR, orthographic projection: source = pixel depth + DEPTHBIAS.
    let linear_z = emit_pair_for_tests(
        &vs,
        &ps,
        VariantKey {
            fog_table_mode: 3,
            ..VariantKey::default()
        },
    );
    assert!(
        linear_z.contains("float fog_c = in.fog_z + fog_data[1].w;"),
        "{linear_z}"
    );
    assert!(
        linear_z.contains(
            "float fog_f = fog_range == 0.0 ? (fog_c < fog_data[1].y ? 1.0 : 0.0) : saturate((fog_data[1].y - fog_c) / fog_range);"
        ),
        "{linear_z}"
    );
    assert!(
        linear_z.contains("mix(fog_data[0].rgb, oC0.rgb, fog_f)"),
        "{linear_z}"
    );
    assert!(
        !linear_z.contains("in.fog.x"),
        "table fog must ignore the vertex factor: {linear_z}"
    );

    // EXP, perspective projection: source = eye W.
    let exp_w = emit_pair_for_tests(
        &vs,
        &ps,
        VariantKey {
            fog_table_mode: 1,
            flags: VariantFlags::FOG_SOURCE_W,
            ..VariantKey::default()
        },
    );
    assert!(
        exp_w.contains("float fog_c = 1.0 / in.position.w;"),
        "{exp_w}"
    );
    assert!(
        exp_w.contains("float fog_f = saturate(precise::exp(-fog_data[1].z * fog_c));"),
        "{exp_w}"
    );

    // EXP2 squares the density-scaled distance.
    let exp2 = emit_pair_for_tests(
        &vs,
        &ps,
        VariantKey {
            fog_table_mode: 2,
            flags: VariantFlags::FOG_SOURCE_W,
            ..VariantKey::default()
        },
    );
    assert!(
        exp2.contains("float fog_f = saturate(precise::exp(-fog_dz * fog_dz));"),
        "{exp2}"
    );
}

#[test]
fn omits_alpha_test_when_always() {
    let vs = default_vs_key();
    let ps = default_ps_key();
    let variant = VariantKey {
        linked_input_mask: 0,
        alpha_func: narrow(D3DCMP_ALWAYS),
        fog_mode: 0,
        fog_table_mode: 0,
        depth_sampler_mask: 0,
        depth_fetch_mask: 0,
        fetch4_mask: 0,
        fetch4_alpha_mask: 0,
        raw_depth_red_mask: 0,
        sample_mask: 0,
        volume_sampler_mask: 0,
        cube_sampler_mask: 0,
        point_filter_mask: 0,
        tt_projected_mask: 0,
        color_out_mask: 0,
        flags: VariantFlags::empty(),
    };
    let msl = emit_pair_for_tests(&vs, &ps, variant);
    assert!(!msl.contains("discard_fragment()"), "{msl}");
}

#[test]
fn rhw_skips_wvp_transform_and_lighting() {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_RHW, true);
    vs.tex_coord_count = 1;
    vs.input_tex_coord_count = 1;
    let ps = default_ps_key();
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    // XYZRHW path uses viewport slot at vs_c[0].xy, not WVP transform.
    assert!(
        !msl.contains("dot(pos, vs_c[0])"),
        "RHW path must not emit WVP transform: {msl}"
    );
    assert!(msl.contains("vs_c[0].xy"), "{msl}");
    assert!(msl.contains("ndc_x"), "{msl}");
    assert!(msl.contains("ndc_y"), "{msl}");
    // Texcoord still passed through.
    assert!(msl.contains("out.texcoord0"), "{msl}");
    // Lighting code must not be emitted.
    assert!(!msl.contains("ndotl"), "{msl}");
    assert!(!msl.contains("normalize(float3(dot("), "{msl}");
}

#[test]
fn multi_stage_modulate() {
    let mut vs = default_vs_key();
    vs.tex_coord_count = 2;
    vs.input_tex_coord_count = 2;
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: 2,   // SELECTARG1
        color_arg1: 2, // TEXTURE
        color_arg2: 1, // CURRENT
        alpha_op: 2,
        alpha_arg1: 2,
        alpha_arg2: 1,
        flags: FfStageFlags::HAS_TEXTURE,
    };
    ps.stages[1] = FfStage {
        color_op: 4,   // MODULATE
        color_arg1: 2, // TEXTURE
        color_arg2: 1, // CURRENT (stage 0's output)
        alpha_op: 4,
        alpha_arg1: 2,
        alpha_arg2: 1,
        flags: FfStageFlags::HAS_TEXTURE,
    };
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    assert!(msl.contains("s0.sample(samp0, in.texcoord0.xy)"), "{msl}");
    assert!(msl.contains("s1.sample(samp1, in.texcoord1.xy)"), "{msl}");
    assert!(msl.contains("(t1 * current)"), "{msl}");
}

#[test]
fn stops_at_first_disabled_stage() {
    let vs = default_vs_key();
    let mut ps = default_ps_key();
    // Stage 0 ADD; stage 1 disabled; stage 2 would be MODULATE but must be ignored.
    ps.stages[0] = FfStage {
        color_op: 7,   // ADD
        color_arg1: 0, // DIFFUSE
        color_arg2: 1, // CURRENT
        alpha_op: 2,   // SELECTARG1
        alpha_arg1: 0,
        alpha_arg2: 1,
        flags: FfStageFlags::empty(),
    };
    ps.stages[1] = stage_disable();
    ps.stages[2] = FfStage {
        color_op: 4, // MODULATE
        color_arg1: 2,
        color_arg2: 1,
        alpha_op: 4,
        alpha_arg1: 2,
        alpha_arg2: 1,
        flags: FfStageFlags::HAS_TEXTURE,
    };
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    // Stage 2 must not emit a texture sample because iteration stopped at stage 1.
    assert!(!msl.contains("s2.sample"), "{msl}");
    assert!(!msl.contains("t2"), "{msl}");
}

#[test]
fn a_texture_sample_and_a_temporary_nothing_reads_are_not_emitted() {
    use mtld3d_types::{D3DTA_TEMP, D3DTOP_BLENDTEXTUREALPHA, D3DTOP_SELECTARG2};

    // Stage 0 has a texture bound and selects the other argument, so the
    // sample would have no reader; stage 1 writes the temporary and nothing
    // reads it, so the register and the write are dead.
    let vs = default_vs_key();
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: narrow(D3DTOP_SELECTARG2),
        color_arg1: narrow(D3DTA_TEXTURE),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_SELECTARG2),
        alpha_arg1: narrow(D3DTA_TEXTURE),
        alpha_arg2: narrow(D3DTA_CURRENT),
        flags: FfStageFlags::HAS_TEXTURE,
    };
    ps.stages[1] = FfStage {
        color_op: narrow(D3DTOP_MODULATE),
        color_arg1: narrow(D3DTA_DIFFUSE),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_DIFFUSE),
        alpha_arg2: narrow(D3DTA_CURRENT),
        flags: FfStageFlags::RESULT_TEMP,
    };
    let dropped = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    assert!(!dropped.contains("float4 t0 ="), "{dropped}");
    assert!(!dropped.contains("s0.sample"), "{dropped}");
    assert!(!dropped.contains("temp"), "{dropped}");
    // The texture and sampler arguments follow the sampled stages, the set the
    // encoder binds, so an unsampled texture is not declared either.
    assert_eq!(ps.sampled_stage_mask(), 0);
    assert!(!dropped.contains("[[texture(0)]]"), "{dropped}");
    assert!(!dropped.contains("[[sampler(0)]]"), "{dropped}");
    assert!(
        dropped.contains("current = float4((current).rgb, (current).a);"),
        "{dropped}"
    );

    // A reader for each brings both back: stage 0 selects the texture and
    // stage 2 reads the temporary stage 1 writes.
    ps.stages[0].color_op = narrow(D3DTOP_SELECTARG1);
    ps.stages[0].alpha_op = narrow(D3DTOP_SELECTARG1);
    ps.stages[2] = FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_TEMP),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_TEMP),
        alpha_arg2: narrow(D3DTA_CURRENT),
        flags: FfStageFlags::empty(),
    };
    let read = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    assert!(
        read.contains("float4 t0 = s0.sample(samp0, in.texcoord0.xy);"),
        "{read}"
    );
    assert!(read.contains("float4 temp = float4(0.0);"), "{read}");
    assert!(
        read.contains("temp = float4(((in.color0 * current)).rgb, (in.color0).a);"),
        "{read}"
    );

    // The texture's alpha is a reader too, even where no argument names it:
    // BLENDTEXTUREALPHA weighs its arguments by it.
    ps.stages[0].color_op = narrow(D3DTOP_BLENDTEXTUREALPHA);
    ps.stages[0].color_arg1 = narrow(D3DTA_DIFFUSE);
    ps.stages[0].alpha_op = narrow(D3DTOP_SELECTARG2);
    ps.stages[0].alpha_arg1 = narrow(D3DTA_DIFFUSE);
    let implicit = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    assert!(
        implicit.contains("float4 t0 = s0.sample(samp0, in.texcoord0.xy);"),
        "{implicit}"
    );
    assert!(
        implicit.contains("(in.color0 * t0.a + current * (1.0 - t0.a))"),
        "{implicit}"
    );
}

#[test]
fn tci_passthru_honours_coord_index_override() {
    // D3DTSS_TEXCOORDINDEX[stage=0] = 2 means "stage 0 reads input coord set 2"
    // with passthru mode. The VS output slot 0 must wire to in.v6 (= input
    // texcoord 2), not in.v4. Requires at least 3 input texcoord attributes
    // declared (v4..v6) since we read coord-set 2.
    let mut vs = default_vs_key();
    vs.tex_coord_count = 1;
    vs.input_tex_coord_count = 3;
    vs.tci[0] = tci_entry(0, 2);
    vs.tex_coord_dims[2] = 2; // coord-set 2 is FLOAT2
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: 4,
        color_arg1: 2,
        color_arg2: 1,
        alpha_op: 4,
        alpha_arg1: 2,
        alpha_arg2: 1,
        flags: FfStageFlags::HAS_TEXTURE,
    };
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    assert!(
        msl.contains("float4 raw0 = float4(in.v6.xy, 0.0, 0.0);"),
        "{msl}"
    );
    assert!(msl.contains("out.texcoord0 = raw0;"), "{msl}");
    // PS still samples slot 0 (stage-aligned varying).
    assert!(msl.contains("s0.sample(samp0, in.texcoord0.xy)"), "{msl}");
}

#[test]
fn tci_cameraspacereflection_emits_reflection_vector() {
    // D3DTSS_TEXCOORDINDEX[stage=0] = 0x30000 (TCI_CAMERASPACEREFLECTION).
    // D3D9 defines R = 2 (E.N) N - E with E the unit vector from the vertex
    // to the eye. `posEye` is the vertex in camera space, so
    // I = normalize(posEye) = -E and R = I - 2 (I.N) N = reflect(I, N).
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.tex_coord_count = 1;
    vs.tci[0] = tci_entry(3, 0);
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: 4,
        color_arg1: 2,
        color_arg2: 1,
        alpha_op: 4,
        alpha_arg1: 2,
        alpha_arg2: 1,
        flags: FfStageFlags::HAS_TEXTURE,
    };
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    // Eye-space normal + position must be declared although lighting is
    // disabled in the default key: the normal through the D3D9 normal
    // matrix, as lighting reads it, and not renormalized while
    // NORMALIZENORMALS is clear.
    assert_eq!(msl.matches("float3 n = (abs(nwvdet)").count(), 1, "{msl}");
    assert!(!msl.contains("normalize(n"), "{msl}");
    assert_eq!(msl.matches("float3 posEye =").count(), 1, "{msl}");
    assert!(
        msl.contains(concat!(
            "    float4 raw0;\n",
            "    {\n",
            "        float3 E_tci = normalize(posEye);\n",
            "        float3 R_tci = reflect(E_tci, n);\n",
            "        raw0 = float4(R_tci, 0.0);\n",
            "    }\n",
            "    out.texcoord0 = raw0;\n",
        )),
        "{msl}"
    );
    // The mirrored form, which feeds the eye-to-vertex direction into the
    // vertex-to-eye formula, is the negated vector.
    assert!(!msl.contains("dot(n, E_tci)"), "{msl}");
    // Passthru from a bogus input v4 must NOT be emitted at slot 0.
    assert!(!msl.contains("in.v4"), "{msl}");
}

#[test]
fn tci_cameraspacereflection_vertex_blended_reads_the_blended_locals() {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.vertex_blend_count = 1;
    vs.declared_weights_count = 1;
    vs.tex_coord_count = 1;
    vs.tci[0] = tci_entry(3, 0);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert_eq!(
        msl.matches("    float3 posEye = pos_view.xyz;\n").count(),
        1,
        "{msl}"
    );
    // The blended normal keeps its magnitude without NORMALIZENORMALS.
    assert_eq!(msl.matches("    float3 n = n_blend;\n").count(), 1, "{msl}");
    assert!(!msl.contains("n = normalize(n)"), "{msl}");
    assert!(
        msl.contains(concat!(
            "        float3 E_tci = normalize(posEye);\n",
            "        float3 R_tci = reflect(E_tci, n);\n",
            "        raw0 = float4(R_tci, 0.0);\n",
        )),
        "{msl}"
    );
    assert!(!msl.contains("dot(n, E_tci)"), "{msl}");
}

/// Texgen reads the normal lighting reads, through the D3D9 normal matrix, lit or unlit.
///
/// CAMERASPACENORMAL, CAMERASPACEREFLECTIONVECTOR and SPHEREMAP take the
/// eye-space normal from the upper-left block of inverse(WV), the one the
/// lighting terms use, so a non-uniform world scale tilts it the same way for
/// both; the plain 3x3 of WV would tilt it the other way. It is renormalized
/// only under NORMALIZENORMALS, whether or not lighting is on.
#[test]
fn texgen_reads_the_lighting_normal_lit_or_unlit() {
    for lighting in [false, true] {
        for tci in [1u8, 3, 4] {
            for normalize in [false, true] {
                let mut vs = default_vs_key();
                vs.flags.set(FfVsFlags::HAS_NORMAL, true);
                vs.flags.set(FfVsFlags::LIGHTING_ENABLED, lighting);
                vs.flags.set(FfVsFlags::NORMALIZE_NORMALS, normalize);
                vs.light_active_mask = u8::from(lighting);
                vs.light_directional_mask = u8::from(lighting);
                vs.tex_coord_count = 1;
                vs.tci[0] = tci_entry(tci, 0);
                let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
                let case = format!("lighting={lighting} tci={tci} normalize={normalize}\n{msl}");
                assert!(
                    msl.contains("static inline float4 mtld3d_cross4("),
                    "{case}"
                );
                assert_eq!(
                    msl.matches("    float3 n = (abs(nwvdet) > 1e-12)\n")
                        .count(),
                    1,
                    "{case}"
                );
                assert!(!msl.contains("dot(in.v1.xyz, vs_c[0].xyz)"), "{case}");
                assert_eq!(msl.contains("    n = normalize(n);\n"), normalize, "{case}");
                assert!(!msl.contains("normalize(float3(dot(in.v1"), "{case}");
            }
        }
    }
}

/// CAMERASPACENORMAL and CAMERASPACEREFLECTIONVECTOR generate from a zero normal without one.
///
/// The vertex's own coordinate set is not read: the normal is zero, so the
/// camera-space normal is (0, 0, 0) and the reflection vector is the unit
/// eye-to-vertex direction, as the sphere map already reads it.
#[test]
fn normal_less_texgen_reads_a_zero_normal() {
    for (mode, raw) in [
        (1, "float4 raw0 = float4(0.0);"),
        (3, "float3 R_tci = E_tci;"),
    ] {
        let mut vs = default_vs_key();
        vs.tex_coord_count = 1;
        vs.input_tex_coord_count = 1;
        vs.tci[0] = tci_entry(mode, 0);
        vs.tex_coord_dims[0] = 2;
        // has_normal = false in default key.
        let msl = emit_pair_for_tests(&vs, &default_ps_key(), VariantKey::default());
        assert!(msl.contains(raw), "mode {mode}\n{msl}");
        assert!(!msl.contains("in.v4"), "mode {mode}\n{msl}");
        assert!(msl.contains("out.texcoord0 = raw0;"), "mode {mode}\n{msl}");
    }
}

#[test]
fn point_light_applies_range_cutoff() {
    // Point light contribution must be zeroed beyond the light's range —
    // `atten *= step(dist, atten_k.w)` per D3D9 spec.
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.light_active_mask = 1;
    vs.light_directional_mask = 0; // D3DLIGHT_POINT slot 0
    let msl = emit_pair_for_tests(&vs, &default_ps_key(), VariantKey::default());
    assert!(msl.contains("atten *= step(dist, atten_k.w);"), "{msl}");
    // atten_k must be declared as float4 so .w is available.
    assert!(msl.contains("float4 atten_k = vs_c["), "{msl}");
}

#[test]
fn ttff_count2_emits_texture_matrix_mul() {
    // D3DTSS_TEXTURETRANSFORMFLAGS = D3DTTFF_COUNT2 (2) on stage 0 with a
    // FLOAT2 coordinate (n=2). The VS pads the first unbacked component
    // (index 2) to 1.0, multiplies by the transposed texture matrix at
    // vs_c[63..66], and keeps 2 components (COUNT2).
    let mut vs = default_vs_key();
    vs.tex_coord_count = 1;
    vs.input_tex_coord_count = 1;
    vs.tex_coord_dims[0] = 2;
    vs.tt_flags[0] = 2;
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: 4,
        color_arg1: 2,
        color_arg2: 1,
        alpha_op: 4,
        alpha_arg1: 2,
        alpha_arg2: 1,
        flags: FfStageFlags::HAS_TEXTURE,
    };
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    // First unbacked component (index n=2) padded to 1.0 before the matmul.
    assert!(msl.contains("raw0[2] = 1.0;"), "{msl}");
    // 4×dot against consecutive matrix rows at vs_c[63..66].
    assert!(msl.contains("dot(raw0, vs_c[63])"), "{msl}");
    assert!(msl.contains("dot(raw0, vs_c[66])"), "{msl}");
    // COUNT2 keeps two components, zeroing the rest (non-projected).
    assert!(
        msl.contains("out.texcoord0 = float4(r0.x, r0.y, 0.0, 0.0);"),
        "{msl}"
    );
}

#[test]
fn ttff_disable_skips_matrix_mul() {
    // Without TTFF set the VS passes the raw coordinate through — no matrix
    // multiplication and no component padding.
    let mut vs = default_vs_key();
    vs.tex_coord_count = 1;
    vs.input_tex_coord_count = 1;
    vs.tex_coord_dims[0] = 2;
    // tt_flags[0] = 0 by default (D3DTTFF_DISABLE).
    let ps = default_ps_key();
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    assert!(!msl.contains("vs_c[63]"), "{msl}");
    assert!(!msl.contains("raw0[2] = 1.0;"), "{msl}");
    assert!(msl.contains("out.texcoord0 = raw0;"), "{msl}");
}

#[test]
fn active_stage_without_input_texcoords_does_not_reference_v4() {
    // FVF=XYZ|DIFFUSE with texture stage 0 active produces
    // `input_tex_coord_count = 0, tex_coord_count = 1`. The VS must emit an
    // output varying so the PS can sample, but must NOT declare `v4` as an
    // attribute or read `in.v4` — the MTLVertexDescriptor built from the
    // FVF has no slot 4, and Metal rejects the pipeline with
    // "Vertex attribute v4(4) is missing from the vertex descriptor".
    let mut vs = default_vs_key();
    vs.input_tex_coord_count = 0;
    vs.tex_coord_count = 1;
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: 4, // MODULATE
        color_arg1: 2,
        color_arg2: 1,
        alpha_op: 4,
        alpha_arg1: 2,
        alpha_arg2: 1,
        flags: FfStageFlags::HAS_TEXTURE,
    };
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    assert!(
        !msl.contains("v4 [[attribute(4)]]"),
        "VS must not declare v4 when input_tex_coord_count = 0: {msl}"
    );
    assert!(
        !msl.contains("in.v4"),
        "VS must not read in.v4 when it's not declared: {msl}"
    );
    // Stage 0's varying still exists — it must carry the zero fallback.
    assert!(msl.contains("float4 raw0 = float4(0.0);"), "{msl}");
    assert!(msl.contains("out.texcoord0 = raw0;"), "{msl}");
}

#[test]
fn tci_cameraspaceposition_reuses_lighting_poseye() {
    // When lighting is enabled the lighting branch already declares `posEye`;
    // the TCI pre-scan must NOT redeclare it (would be a duplicate-variable
    // compile error in Metal).
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.light_active_mask = 1;
    vs.light_directional_mask = 1;
    vs.tex_coord_count = 1;
    vs.tci[0] = tci_entry(2, 0); // CAMERASPACEPOSITION
    let ps = default_ps_key();
    let msl = emit_pair_for_tests(&vs, &ps, VariantKey::default());
    let pos_eye_decls = msl.matches("float3 posEye =").count();
    assert_eq!(pos_eye_decls, 1, "posEye declared exactly once: {msl}");
    assert!(msl.contains("float4 raw0 = float4(posEye, 0.0);"), "{msl}");
    assert!(msl.contains("out.texcoord0 = raw0;"), "{msl}");
}

#[test]
fn eye_space_locals_are_declared_once_for_every_lighting_normal_and_tci_mix() {
    // `posEye` and `n` each have two possible declaration sites, the texgen
    // pre-scan and the lighting branch, and the two sites own them under
    // different conditions: lighting declares either whenever one of its own
    // terms reads it, which the two lights below always do. A second
    // declaration of either is a Metal compile error, a missing one an
    // undeclared identifier, so every combination pins the count of both.
    for blended in [false, true] {
        for lighting in [false, true] {
            for normal in [false, true] {
                for mode in 0..=4u8 {
                    let mut vs = default_vs_key();
                    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, lighting);
                    vs.flags.set(FfVsFlags::HAS_NORMAL, normal);
                    // One directional and one point light: the point light
                    // consumes `posEye`, both consume `n`.
                    vs.light_active_mask = 0b11;
                    vs.light_directional_mask = 0b01;
                    if blended {
                        vs.vertex_blend_count = 1;
                        vs.declared_weights_count = 1;
                    }
                    vs.tex_coord_count = 1;
                    vs.tci[0] = tci_entry(mode, 0);
                    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
                    let case = format!(
                        "blended={blended} lighting={lighting} normal={normal} tci={mode}\n{msl}"
                    );

                    let pos_eye_decls = msl.matches("float3 posEye =").count();
                    let normal_decls = msl.matches("float3 n =").count();
                    // A normal-less CAMERASPACEREFLECTIONVECTOR stage
                    // reflects about a zero normal, which still reads the
                    // eye-space position.
                    let wants_pos_eye = lighting || matches!(mode, 2..=4);
                    // A normal-less texgen stage generates from a zero
                    // normal, so it reads no eye normal.
                    let wants_normal = normal && (lighting || matches!(mode, 1 | 3 | 4));
                    assert_eq!(pos_eye_decls, usize::from(wants_pos_eye), "{case}");
                    assert_eq!(normal_decls, usize::from(wants_normal), "{case}");

                    // Every consumer has its declaration, and the eye normal
                    // is declared only where one reads it.
                    let pos_eye_uses = msl.matches("posEye").count() - pos_eye_decls;
                    let normal_uses = msl.matches("dot(n, ").count()
                        + msl.matches("reflect(E_tci, n)").count()
                        + msl.matches("float4(n, 0.0)").count();
                    assert!(pos_eye_uses == 0 || pos_eye_decls == 1, "{case}");
                    assert_eq!(normal_decls, usize::from(normal_uses > 0), "{case}");

                    // The texgen source each mode resolves to.
                    let raw = match mode {
                        1 if normal => "float4 raw0 = float4(n, 0.0);",
                        2 => "float4 raw0 = float4(posEye, 0.0);",
                        3 => "raw0 = float4(R_tci, 0.0);",
                        4 => "raw0 = float4(R_tci.xy / m_tci + 0.5, 0.0, 0.0);",
                        _ => "float4 raw0 = float4(0.0);",
                    };
                    assert!(msl.contains(raw), "{case}");
                    // The reflection vector reflects the view direction about
                    // the vertex normal, and about a zero normal when the
                    // vertex has none.
                    if mode == 3 {
                        let reflection = if normal {
                            "float3 R_tci = reflect(E_tci, n);"
                        } else {
                            "float3 R_tci = E_tci;"
                        };
                        assert!(msl.contains(reflection), "{case}");
                    }
                    // The sphere map reflects about the vertex normal, and
                    // about a zero normal when the vertex has none.
                    if mode == 4 {
                        let reflection = if normal {
                            "float3 R_tci = reflect(E_tci, n);"
                        } else {
                            "float3 R_tci = E_tci;"
                        };
                        assert!(msl.contains(reflection), "{case}");
                    }
                    // Lighting without a normal keeps its position-dependent
                    // ambient term and drops the N.L term.
                    if lighting {
                        assert!(
                            msl.contains("float3 toL = vs_c[21].xyz - posEye;"),
                            "{case}"
                        );
                        assert_eq!(msl.contains("float ndotl ="), normal, "{case}");
                    }
                }
            }
        }
    }
}

#[test]
fn tci_spheremap_emits_sphere_map_of_the_reflection_vector() {
    // D3DTSS_TEXCOORDINDEX = 0x40000 (TCI_SPHEREMAP). With lighting off the
    // pre-scan hoists both eye-space locals, and the stage emits
    // R = reflect(normalize(posEye), n), m = 2 * |R + (0, 0, -1)| and the
    // coordinate (R.x / m + 0.5, R.y / m + 0.5, 0, 0). The normal is the one
    // lighting reads, through the D3D9 normal matrix and not renormalized
    // while NORMALIZENORMALS is clear.
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.tex_coord_count = 1;
    vs.input_tex_coord_count = 1;
    vs.tex_coord_dims[0] = 2;
    vs.tci[0] = tci_entry(4, 0);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert_eq!(msl.matches("float3 n = (abs(nwvdet)").count(), 1, "{msl}");
    assert!(!msl.contains("normalize(n"), "{msl}");
    assert_eq!(msl.matches("float3 posEye =").count(), 1, "{msl}");
    for line in [
        "        float3 E_tci = normalize(posEye);\n",
        "        float3 R_tci = reflect(E_tci, n);\n",
        "        float m_tci = 2.0 * length(R_tci - float3(0.0, 0.0, 1.0));\n",
        "        raw0 = float4(R_tci.xy / m_tci + 0.5, 0.0, 0.0);\n",
        "    out.texcoord0 = raw0;\n",
    ] {
        assert!(msl.contains(line), "missing {line:?}: {msl}");
    }
    // The declared input coordinate is not what the stage reads.
    assert!(!msl.contains("in.v4"), "{msl}");
}

#[test]
fn tci_spheremap_without_normal_reflects_about_a_zero_normal() {
    // A vertex without a normal reads a zero normal, so the reflection vector
    // is the view direction itself: the stage still generates coordinates,
    // needs no `n`, and does not fall back to the input coordinate.
    let mut vs = default_vs_key();
    vs.tex_coord_count = 1;
    vs.input_tex_coord_count = 1;
    vs.tex_coord_dims[0] = 2;
    vs.tci[0] = tci_entry(4, 0);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert_eq!(msl.matches("float3 posEye =").count(), 1, "{msl}");
    assert!(!msl.contains("float3 n ="), "{msl}");
    assert!(msl.contains("        float3 R_tci = E_tci;\n"), "{msl}");
    assert!(
        msl.contains("raw0 = float4(R_tci.xy / m_tci + 0.5, 0.0, 0.0);"),
        "{msl}"
    );
    assert!(!msl.contains("in.v4"), "{msl}");
}

#[test]
fn tci_spheremap_lit_reuses_the_lighting_locals() {
    // With lighting on and a normal the lighting branch owns both locals; the
    // sphere map reads them and the pre-scan hoists neither.
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.light_active_mask = 1;
    vs.light_directional_mask = 1;
    vs.tex_coord_count = 1;
    vs.tci[0] = tci_entry(4, 0);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert_eq!(msl.matches("float3 posEye =").count(), 1, "{msl}");
    assert_eq!(msl.matches("float3 n =").count(), 1, "{msl}");
    assert!(!msl.contains("float3 n = normalize("), "{msl}");
    assert!(msl.contains("float3 R_tci = reflect(E_tci, n);"), "{msl}");
}

#[test]
fn tci_spheremap_vertex_blended_reads_the_blended_locals() {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.vertex_blend_count = 1;
    vs.declared_weights_count = 1;
    vs.tex_coord_count = 1;
    vs.tci[0] = tci_entry(4, 0);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert_eq!(
        msl.matches("    float3 posEye = pos_view.xyz;\n").count(),
        1,
        "{msl}"
    );
    // The blended normal keeps its magnitude without NORMALIZENORMALS.
    assert_eq!(msl.matches("    float3 n = n_blend;\n").count(), 1, "{msl}");
    assert!(!msl.contains("n = normalize(n)"), "{msl}");
    assert!(msl.contains("float3 R_tci = reflect(E_tci, n);"), "{msl}");
}

#[test]
fn tci_spheremap_texture_transform_applies_to_the_generated_coordinate() {
    // The generated coordinate has dimension 3, so D3DTTFF_COUNT2 pads
    // component 3 to 1.0 and multiplies (u, v, 0, 1) by the stage matrix,
    // after the sphere map has been computed.
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.tex_coord_count = 1;
    vs.tci[0] = tci_entry(4, 0);
    vs.tt_flags[0] = 2;
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    let generated = msl
        .find("raw0 = float4(R_tci.xy / m_tci + 0.5, 0.0, 0.0);")
        .unwrap_or_else(|| panic!("no generated coordinate: {msl}"));
    let pad = msl
        .find("    raw0[3] = 1.0;\n")
        .unwrap_or_else(|| panic!("no pad: {msl}"));
    let mul = msl
        .find("    float4 r0 = float4(dot(raw0, vs_c[63]), dot(raw0, vs_c[64]), dot(raw0, vs_c[65]), dot(raw0, vs_c[66]));\n")
        .unwrap_or_else(|| panic!("no matrix multiply: {msl}"));
    assert!(generated < pad && pad < mul, "{msl}");
    assert!(
        msl.contains("    out.texcoord0 = float4(r0.x, r0.y, 0.0, 0.0);\n"),
        "{msl}"
    );
}

#[test]
fn tci_mode_above_spheremap_passes_the_input_coordinate_through() {
    // Modes 5 and up are undefined; the stage reads its input coordinate and
    // hoists nothing.
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.tex_coord_count = 1;
    vs.input_tex_coord_count = 1;
    vs.tex_coord_dims[0] = 2;
    vs.tci[0] = tci_entry(5, 0);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(
        msl.contains("float4 raw0 = float4(in.v4.xy, 0.0, 0.0);"),
        "{msl}"
    );
    assert!(!msl.contains("posEye"), "{msl}");
    assert!(!msl.contains("R_tci"), "{msl}");
}

#[test]
fn tci_spheremap_on_xyzrhw_passes_the_input_coordinate_through() {
    // Pre-transformed vertices have no eye space, so every texgen mode reads
    // the declared coordinate.
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_RHW, true);
    vs.tex_coord_count = 1;
    vs.input_tex_coord_count = 1;
    vs.tex_coord_dims[0] = 2;
    vs.tci[0] = tci_entry(4, 0);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(msl.contains("out.texcoord0 = float4(("), "{msl}");
    assert!(msl.contains("in.v4"), "{msl}");
    assert!(!msl.contains("R_tci"), "{msl}");
}

#[test]
fn emit_vs_ff_tex_coord_count_8_rhw_does_not_panic() {
    // Guards the `for i in 0..vs.tex_coord_count` loop that indexes the
    // per-stage `[u8; 8]` arrays (tci etc.): the construction-side
    // clamp caps tex_coord_count at 8, so every slot must be walked fully
    // without an out-of-bounds panic.
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_RHW, true);
    vs.input_tex_coord_count = 8;
    vs.tex_coord_count = 8;
    let ps = default_ps_key();
    // Exercise every slot so any future OOB shows up here.
    let _ = emit_pair_for_tests(&vs, &ps, VariantKey::default());
}

#[test]
fn emit_vs_ff_tex_coord_count_8_non_rhw_does_not_panic() {
    // Same invariant for the non-XYZRHW branch (the per-stage texcoord loop and
    // the TCI pre-scan over the active stages in `emit_vs`).
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_RHW, false);
    vs.input_tex_coord_count = 8;
    vs.tex_coord_count = 8;
    let ps = default_ps_key();
    let _ = emit_pair_for_tests(&vs, &ps, VariantKey::default());
}

#[test]
fn vertex_blend_sequential_2_weight_emits_implicit_last_weight_and_palette_reads() {
    // D3DVBF_2WEIGHTS → vertex_blend_count = 3 (2 explicit + 1 implicit).
    // Sequential mode reads palette[0..2] directly from vs_c[95 + i*4].
    // The blended normal is accumulated for a reader, so the key lights the
    // draw from one slot.
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    vs.flags.set(FfVsFlags::LIGHTING_ENABLED, true);
    vs.light_active_mask = 1;
    vs.vertex_blend_count = 3;
    vs.flags.set(FfVsFlags::VERTEX_BLEND_INDEXED, false);
    vs.declared_weights_count = 2;
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    // VertexIn slot for blend_weight (slot 12) — no blend_indices slot in
    // sequential mode (declared_indices is false).
    assert!(
        msl.contains("float4 blend_weight [[attribute(12)]]"),
        "{msl}"
    );
    assert!(
        !msl.contains("blend_indices"),
        "no indices in sequential: {msl}"
    );
    // Two explicit weight iterations + implicit last weight.
    assert!(msl.contains("in.blend_weight[0]"), "{msl}");
    assert!(msl.contains("in.blend_weight[1]"), "{msl}");
    assert!(msl.contains("weight_sum = 0.0"), "{msl}");
    assert!(
        msl.contains("1.0 - weight_sum"),
        "implicit last weight: {msl}"
    );
    // Palette reads at vs_c + 95 + idx * 4.
    assert!(msl.contains("vs_c + 95 + idx * 4u"), "{msl}");
    // Sequential idx assignment for explicit slots and implicit last.
    assert!(msl.contains("uint idx = 0u"), "{msl}");
    assert!(msl.contains("uint idx = 1u"), "{msl}");
    assert!(msl.contains("uint idx = 2u"), "implicit last idx: {msl}");
    // Normal blended via top-3x3 (m[i].xyz) into n_blend.
    assert!(msl.contains("n_blend"), "{msl}");
    assert!(msl.contains("dot(in.v1.xyz, m[0].xyz)"), "{msl}");
}

#[test]
fn vertex_blend_indexed_3_weight_reads_blend_indices() {
    // D3DVBF_3WEIGHTS → vertex_blend_count = 4 (3 explicit + 1 implicit).
    // Indexed mode reads per-vertex BLENDINDICES instead of sequential
    // matrix indices.
    let mut vs = default_vs_key();
    vs.vertex_blend_count = 4;
    vs.flags.set(FfVsFlags::VERTEX_BLEND_INDEXED, true);
    vs.declared_weights_count = 3;
    vs.flags.set(FfVsFlags::DECLARED_INDICES, true);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(
        msl.contains("float4 blend_weight [[attribute(12)]]"),
        "{msl}"
    );
    assert!(
        msl.contains("float4 blend_indices [[attribute(13)]]"),
        "{msl}"
    );
    // Three explicit + one implicit indexed reads, each clamped to the
    // advertised palette index: D3D9 leaves a higher BLENDINDICES value
    // undefined and the constant block carries no rows past it.
    for i in 0..4 {
        assert!(
            msl.contains(&format!(
                "uint(clamp(rint(in.blend_indices[{i}]), 0.0, {MAX_VERTEX_BLEND_MATRIX_INDEX}.0))"
            )),
            "indexed mode reads a clamped blend_indices[{i}]: {msl}"
        );
    }
}

#[test]
fn vertex_blend_indexed_only_0_weights_single_matrix() {
    // D3DVBF_0WEIGHTS + INDEXED → vertex_blend_count = 1.
    // Single-bone path: no weight loop, single matrix at blend_indices[0],
    // implicit weight = 1.0 (no `weight_sum`).
    let mut vs = default_vs_key();
    vs.vertex_blend_count = 1;
    vs.flags.set(FfVsFlags::VERTEX_BLEND_INDEXED, true);
    vs.declared_weights_count = 0;
    vs.flags.set(FfVsFlags::DECLARED_INDICES, true);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    // No BLENDWEIGHT slot needed.
    assert!(!msl.contains("blend_weight"), "{msl}");
    assert!(
        msl.contains("float4 blend_indices [[attribute(13)]]"),
        "{msl}"
    );
    // No accumulator weight sum — single-matrix shortcut path.
    assert!(
        !msl.contains("weight_sum"),
        "single matrix has no weight_sum: {msl}"
    );
    assert!(
        msl.contains(&format!(
            "uint(clamp(rint(in.blend_indices[0]), 0.0, {MAX_VERTEX_BLEND_MATRIX_INDEX}.0))"
        )),
        "{msl}"
    );
}

#[test]
fn vertex_blend_off_emits_unchanged_position_math() {
    // When vertex_blend_count = 0 the non-blending math must be exactly the
    // plain position decomposition with no blend paths, so meshes without
    // blending render identically.
    let vs = default_vs_key();
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(
        msl.contains("float4 pos_view = float4(dot(pos, vs_c[0]), dot(pos, vs_c[1]), dot(pos, vs_c[2]), dot(pos, vs_c[3]));"),
        "non-blending path unchanged: {msl}"
    );
    assert!(!msl.contains("blend_weight"), "{msl}");
    assert!(!msl.contains("blend_indices"), "{msl}");
    assert!(!msl.contains("n_blend"), "{msl}");
}

#[test]
fn xyzrhw_emits_half_pixel_offset_window_to_ndc() {
    // Pre-transformed (XYZRHW) verts map window coords → NDC with the Y-flip
    // plus a half-pixel rasterization fixup. D3D9's window→NDC mapping is
    // shifted half a pixel from Metal's, so without the offset on-boundary
    // geometry lands one pixel up-left of the D3D9 reference. Half a pixel is
    // `1/vp` in NDC (NDC spans 2.0 across `vp` pixels); the fixup moves +right
    // (`+ 1.0 / vp.x`) and +down (`- 1.0 / vp.y`, since Metal NDC is +y-up),
    // folded into ndc_x/ndc_y before the `* w` divide.
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_RHW, true);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    // Base window→NDC mapping still present.
    assert!(msl.contains("* 2.0 - 1.0"), "{msl}");
    assert!(
        msl.contains("1.0 - ((in.v0.y - vp_origin.y) / vp.y) * 2.0"),
        "{msl}"
    );
    // Half-pixel offset folded into the projected position.
    assert!(
        msl.contains("* 2.0 - 1.0 + 1.0 / vp.x"),
        "ndc_x must carry the +half-pixel-right offset:\n{msl}"
    );
    assert!(
        msl.contains("* 2.0 - 1.0 / vp.y"),
        "ndc_y must carry the +half-pixel-down offset:\n{msl}"
    );
}

#[test]
fn rhw_emits_pos_fixup_selected_depth_clamp() {
    // The XYZRHW epilogue realizes the D3D9 depth-clamp rule in the shader:
    // `pos_fixup.z != 0` (set per-draw when the depth test is inactive)
    // clamps clip-space z to [0, w]. Shader-side because the hosted runner's
    // paravirtual GPU ignores encoder-level `MTLDepthClipMode::Clamp` under
    // the validation layer (probe-metal.yml's `Paravirtual: depth clip mode
    // clamp` rows), and AFTER the `fog_z` write so table fog keeps reading
    // unclamped depth.
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_RHW, true);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    let clamp =
        "if (pos_fixup.z != 0.0) { out.position.z = clamp(out.position.z, 0.0, out.position.w); }";
    assert!(
        msl.contains(clamp),
        "RHW epilogue must carry the pos_fixup.z-selected depth clamp:\n{msl}"
    );
    let fog_z = msl.find("out.fog_z =").expect("RHW epilogue writes fog_z");
    let clamp_at = msl.find(clamp).expect("checked above");
    assert!(
        fog_z < clamp_at,
        "fog_z must be written from the unclamped position:\n{msl}"
    );
    // `D3DRS_DEPTHBIAS` lands between the two: after `fog_z`, because the
    // table-fog source adds the raw bias itself, and ahead of the clamp.
    let bias = "float _depth_biased = _pos.z + pos_fixup.depth_bias * _pos.w;";
    let bias_at = msl.find(bias).expect("RHW epilogue applies the depth bias");
    assert!(
        fog_z < bias_at && bias_at < clamp_at,
        "the depth bias sits between fog_z and the clamp:\n{msl}"
    );
    // The regular (non-RHW) transform path clips like every other draw and
    // must not grow the clamp.
    let msl_plain = emit_vs_ff_named(&default_vs_key(), DEFAULT_VS_ENTRY);
    assert!(
        !msl_plain.contains("pos_fixup.z != 0.0"),
        "non-RHW FF VS must not emit the depth clamp:\n{msl_plain}"
    );
    // It applies the same depth bias line, byte-identical to the
    // programmable emitter's, after its own `fog_z`.
    let plain_bias = msl_plain.find(bias).expect("FF VS applies the depth bias");
    let plain_fog_z = msl_plain.find("out.fog_z =").expect("FF VS writes fog_z");
    assert!(
        plain_fog_z < plain_bias,
        "fog_z must read the unbiased depth:\n{msl_plain}"
    );
}

#[test]
fn ff_transform_emits_half_pixel_pos_fixup() {
    // The FF transformed-position path (non-XYZRHW) declares the buffer-13
    // `pos_fixup` uniform and shifts clip-space position half a pixel
    // right/down so on-boundary geometry matches the D3D9 window→NDC
    // reference.
    let vs = default_vs_key();
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(
        msl.contains(&format!(
            "constant PosFixup &pos_fixup [[buffer({VS_POS_FIXUP_SLOT})]]"
        )),
        "FF VS must declare the pos_fixup uniform at its slot:\n{msl}"
    );
    assert!(
        msl.contains("out.position.x += pos_fixup.x * out.position.w;")
            && msl.contains("out.position.y += pos_fixup.y * out.position.w;"),
        "FF transform must apply the half-pixel pos_fixup epilogue:\n{msl}"
    );
}

#[test]
fn ff_point_size_converts_the_clamped_size_to_render_pixels() {
    // D3D9 states every point size in the resolution it reports, so the
    // POINTSIZE_MIN/MAX clamp runs there and the result converts once, by
    // `pos_fixup.w`, into the render pixels `[[point_size]]` is measured in.
    let mut vs = default_vs_key();
    for flags in [
        vs.flags,
        vs.flags | FfVsFlags::HAS_PSIZE,
        vs.flags | FfVsFlags::HAS_RHW,
    ] {
        vs.flags = flags;
        let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
        assert!(
            msl.contains(
                "out.point_size = clamp(psize, vs_draw.point.y, vs_draw.point.z) * pos_fixup.w;"
            ),
            "FF VS must convert the clamped point size to render pixels:\n{msl}"
        );
    }
}

#[test]
fn ff_point_scale_measures_the_viewport_height_in_reported_pixels() {
    // The attenuation factor is `Vh * Si / sqrt(A + B*De + C*De^2)` with `Vh`
    // the viewport height D3D9 reports. `pos_fixup.y` carries the reciprocal
    // of the height in the bound target's own space, so dividing by
    // `pos_fixup.w` takes it back to the reported one and the epilogue's
    // single conversion stays the only one.
    let mut vs = default_vs_key();
    vs.flags |= FfVsFlags::POINT_SCALE;
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(
        msl.contains("psize *= ((-1.0 / pos_fixup.y) / pos_fixup.w) / sqrt(max("),
        "FF point scale must read the viewport height in reported pixels:\n{msl}"
    );
}

#[test]
fn lod_bias_variant_biases_the_fixed_function_sample() {
    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_TEXTURE),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_TEXTURE),
        flags: FfStageFlags::HAS_TEXTURE,
        ..FfStage::default()
    };

    let plain = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(
        !plain.contains("lod_bias"),
        "an unbiased scene keeps the shader it had:\n{plain}"
    );

    let variant = VariantKey {
        flags: VariantFlags::LOD_BIAS,
        ..VariantKey::default()
    };
    let biased = emit_ps_ff_named(&ps, variant, DEFAULT_PS_ENTRY);
    assert!(
        biased.contains(&format!(
            "constant float4 *lod_bias [[buffer({PS_LOD_BIAS_SLOT})]]"
        )),
        "the biased variant takes the per-slot bias table:\n{biased}"
    );
    assert!(
        biased.contains("s0.sample(samp0, in.texcoord0.xy, bias(lod_bias[0].x))"),
        "stage 0 samples with its own slot's bias:\n{biased}"
    );

    let depth = emit_ps_ff_named(
        &ps,
        VariantKey {
            depth_sampler_mask: 1,
            flags: VariantFlags::LOD_BIAS,
            ..VariantKey::default()
        },
        DEFAULT_PS_ENTRY,
    );
    assert!(
        depth.contains("level(max(lod_bias[0].w, 0.0))"),
        "a depth stage samples its finest level from the table:\n{depth}"
    );
}

#[test]
fn ff_ps_writes_the_sample_mask_when_the_variant_carries_one() {
    // The fixed-function pixel pipeline returns one colour, so the struct
    // exists only to carry the `[[sample_mask]]` output Metal needs for
    // `D3DRS_MULTISAMPLEMASK`.
    let vs = default_vs_key();
    let ps = default_ps_key();
    let variant = VariantKey {
        sample_mask: 0b0001,
        flags: VariantFlags::SAMPLE_MASK,
        ..VariantKey::default()
    };
    let msl = emit_pair_for_tests(&vs, &ps, variant);
    assert!(
        msl.contains("uint oMask [[sample_mask]];"),
        "the FF PS output struct must declare the mask:\n{msl}"
    );
    assert!(
        msl.contains("return FfPsOut { oC0, 1u };"),
        "and write the variant's value:\n{msl}"
    );
}

#[test]
fn ff_ps_returns_a_bare_colour_without_a_sample_mask() {
    let msl = emit_pair_for_tests(&default_vs_key(), &default_ps_key(), VariantKey::default());
    assert!(!msl.contains("sample_mask"), "{msl}");
    assert!(msl.contains("    return oC0;"), "{msl}");
}

#[test]
fn range_fog_changes_only_the_vertex_distance_expression() {
    for mode in 1..=3 {
        for blends in [0, 2] {
            let mut key = default_vs_key();
            key.fog_mode = mode;
            key.vertex_blend_count = blends;
            key.declared_weights_count = u8::from(blends != 0);
            let ordinary = emit_vs_ff_named(&key, DEFAULT_VS_ENTRY);
            // The eye depth of the blended position when the vertex blends,
            // which without blending is the row-2 dot of the single matrix.
            assert!(
                ordinary.contains("float eyeZ = abs(pos_view.z);"),
                "{ordinary}"
            );
            assert!(!ordinary.contains("abs(dot(pos"), "{ordinary}");
            assert!(!ordinary.contains("length(pos_view.xyz)"));
            key.flags.insert(FfVsFlags::RANGE_FOG);
            let range = emit_vs_ff_named(&key, DEFAULT_VS_ENTRY);
            assert!(range.contains("float eyeZ = length(pos_view.xyz);"));
            assert_eq!(
                range.replace("length(pos_view.xyz)", "abs(pos_view.z)"),
                ordinary,
                "ordinary fog keeps the same source and range changes only distance"
            );
        }
    }
}

#[test]
fn dotproduct3_supplies_the_whole_stage_result() {
    use mtld3d_types::{D3DTA_COMPLEMENT, D3DTA_TFACTOR, D3DTOP_DOTPRODUCT3};

    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: narrow(D3DTOP_DOTPRODUCT3),
        color_arg1: narrow(D3DTA_DIFFUSE | D3DTA_ALPHAREPLICATE | D3DTA_COMPLEMENT),
        color_arg2: narrow(D3DTA_TFACTOR),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_DIFFUSE),
        ..FfStage::default()
    };
    let expected = "    current = float4(saturate(4.0 * dot(((1.0 - in.color0.aaaa)).rgb - 0.5, (ps_c[0]).rgb - 0.5)));";
    let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(msl.lines().any(|line| line == expected), "{msl}");
    // The separate alpha operation cannot affect a DOTPRODUCT3 color stage.
    ps.stages[0].alpha_op = narrow(D3DTOP_MODULATE);
    ps.stages[0].alpha_arg1 = narrow(D3DTA_TFACTOR);
    assert_eq!(
        msl,
        emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY)
    );
}

#[test]
fn modulate_keeps_separate_color_and_alpha_arguments() {
    use mtld3d_types::D3DTA_TFACTOR;

    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: narrow(D3DTOP_MODULATE),
        color_arg1: narrow(D3DTA_TEXTURE),
        color_arg2: narrow(D3DTA_DIFFUSE),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_TFACTOR),
        flags: FfStageFlags::HAS_TEXTURE,
        ..FfStage::default()
    };
    let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    let expected = "    current = float4(((t0 * in.color0)).rgb, (ps_c[0]).a);";
    assert!(msl.lines().any(|line| line == expected), "{msl}");
}

#[test]
fn dotproduct3_unbound_color_keeps_independent_alpha() {
    use mtld3d_types::{D3DTA_TFACTOR, D3DTOP_DOTPRODUCT3};

    let mut ps = default_ps_key();
    ps.stages[0] = FfStage {
        color_op: narrow(D3DTOP_DOTPRODUCT3),
        color_arg1: narrow(D3DTA_TEXTURE),
        color_arg2: narrow(D3DTA_DIFFUSE),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_TFACTOR),
        ..FfStage::default()
    };
    let fallback = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    ps.stages[0].color_op = narrow(D3DTOP_SELECTARG1);
    ps.stages[0].color_arg1 = narrow(D3DTA_CURRENT);
    assert_eq!(
        fallback,
        emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY)
    );
    assert!(fallback.contains("current = float4((current).rgb, (ps_c[0]).a);"));
}

#[test]
fn premultiplied_alpha_follows_effective_dotproduct3_color() {
    use mtld3d_types::{D3DTA_TFACTOR, D3DTOP_BLENDTEXTUREALPHAPM, D3DTOP_DOTPRODUCT3};

    for has_texture in [false, true] {
        let mut ps = default_ps_key();
        ps.stages[0] = FfStage {
            color_op: narrow(D3DTOP_DOTPRODUCT3),
            color_arg1: narrow(D3DTA_DIFFUSE),
            color_arg2: narrow(D3DTA_TFACTOR),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_DIFFUSE),
            alpha_arg2: narrow(D3DTA_TFACTOR),
            flags: if has_texture {
                FfStageFlags::HAS_TEXTURE
            } else {
                FfStageFlags::empty()
            },
        };
        let dot = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
        ps.stages[0].alpha_op = narrow(D3DTOP_BLENDTEXTUREALPHAPM);
        assert_eq!(
            dot,
            emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY)
        );

        // A missing explicit color argument falls back before DOT3 can
        // override alpha, leaving the independent PM operation effective.
        ps.stages[0].flags.remove(FfStageFlags::HAS_TEXTURE);
        ps.stages[0].color_arg1 = narrow(D3DTA_TEXTURE);
        let fallback = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
        assert!(
            fallback
                .contains("current = float4((current).rgb, (saturate(in.color0 + ps_c[0])).a);")
        );
        ps.stages[0].color_op = narrow(D3DTOP_SELECTARG1);
        ps.stages[0].color_arg1 = narrow(D3DTA_CURRENT);
        assert_eq!(
            fallback,
            emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY)
        );
    }
}

#[test]
fn temp_register_keeps_both_old_channels_until_whole_result_assignment() {
    use mtld3d_types::{D3DTA_COMPLEMENT, D3DTA_TEMP, D3DTA_TFACTOR};

    use super::FfStageResult;
    let mut stages = [stage_disable(); 8];
    for stage in &mut stages[..3] {
        stage.color_op = narrow(D3DTOP_SELECTARG1);
        stage.alpha_op = narrow(D3DTOP_SELECTARG1);
    }
    stages[0].color_arg1 = narrow(D3DTA_TFACTOR);
    stages[0].alpha_arg1 = narrow(D3DTA_TFACTOR);
    stages[0].set_result(FfStageResult::Temp);
    stages[1].color_arg1 = narrow(D3DTA_TEMP | D3DTA_ALPHAREPLICATE);
    stages[1].alpha_arg1 = narrow(D3DTA_TEMP | D3DTA_COMPLEMENT);
    stages[1].set_result(FfStageResult::Temp);
    stages[2].color_arg1 = narrow(D3DTA_TEMP);
    stages[2].alpha_arg1 = narrow(D3DTA_CURRENT);
    let key = FfPsKey {
        stages,
        specular_add: false,
        tt_projected_mask: 0,
    };
    let msl = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert_eq!(msl.matches("float4 temp = float4(0.0);").count(), 1);
    assert!(msl.contains("temp = float4((temp.aaaa).rgb, ((1.0 - temp)).a);"));
    assert!(msl.contains("current = float4((temp).rgb, (current).a);"));
    assert!(msl.contains("float4 oC0 = current;"));
    assert!(!msl.contains("temp.rgb ="));
    assert!(!msl.contains("temp.a ="));
}

#[test]
fn unused_temp_operands_and_disabled_stages_emit_no_register() {
    use mtld3d_types::D3DTA_TEMP;

    use super::FfStageResult;
    let mut stages = [stage_disable(); 8];
    stages[0] = FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_CURRENT),
        color_arg2: narrow(D3DTA_TEMP),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_DIFFUSE),
        alpha_arg2: narrow(D3DTA_TEMP),
        flags: FfStageFlags::empty(),
    };
    stages[1].set_result(FfStageResult::Temp);
    stages[2] = stages[0];
    stages[2].color_arg1 = narrow(D3DTA_TEMP);
    let mut key = FfPsKey {
        stages,
        specular_add: false,
        tt_projected_mask: 0,
    };
    assert!(
        !emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY).contains("float4 temp")
    );
    // The unbound-texture fallback replaces this whole color expression.
    key.stages[0].color_op = narrow(D3DTOP_MODULATE);
    key.stages[0].color_arg1 = narrow(D3DTA_TEXTURE);
    assert!(
        !emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY).contains("float4 temp")
    );
    key.stages[0].flags.insert(FfStageFlags::HAS_TEXTURE);
    assert!(
        emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY).contains("float4 temp")
    );
}

#[test]
fn packed_stage_preserves_legacy_current_hash_stream_and_key_sizes() {
    use std::hash::{Hash, Hasher};

    use super::FfStageResult;
    #[derive(Hash)]
    struct LegacyStage {
        color_op: u8,
        color_arg1: u8,
        color_arg2: u8,
        alpha_op: u8,
        alpha_arg1: u8,
        alpha_arg2: u8,
        has_texture: bool,
    }
    #[derive(Hash)]
    struct LegacyKey {
        stages: [LegacyStage; 8],
        specular_add: bool,
        tt_projected_mask: u8,
    }
    #[derive(Default)]
    struct HashWrites(Vec<u8>);
    impl Hasher for HashWrites {
        fn finish(&self) -> u64 {
            0
        }
        fn write(&mut self, bytes: &[u8]) {
            self.0.extend_from_slice(bytes);
        }
    }
    fn writes(value: &impl Hash) -> Vec<u8> {
        let mut h = HashWrites::default();
        value.hash(&mut h);
        h.0
    }
    assert_eq!(size_of::<FfStage>(), 7);
    assert_eq!(size_of::<FfPsKey>(), 58);
    assert_eq!(align_of::<FfPsKey>(), 1);
    for mask in 0u8..=u8::MAX {
        let stages = std::array::from_fn(|i| FfStage {
            color_op: narrow(D3DTOP_MODULATE),
            color_arg1: narrow(D3DTA_TEXTURE),
            color_arg2: narrow(D3DTA_DIFFUSE),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_CURRENT),
            alpha_arg2: narrow(D3DTA_TEXTURE),
            flags: if mask & (1 << i) != 0 {
                FfStageFlags::HAS_TEXTURE
            } else {
                FfStageFlags::empty()
            },
        });
        let mut key = FfPsKey {
            stages,
            specular_add: mask & 1 != 0,
            tt_projected_mask: mask,
        };
        let legacy = LegacyKey {
            stages: key.stages.each_ref().map(|s| LegacyStage {
                color_op: s.color_op,
                color_arg1: s.color_arg1,
                color_arg2: s.color_arg2,
                alpha_op: s.alpha_op,
                alpha_arg1: s.alpha_arg1,
                alpha_arg2: s.alpha_arg2,
                has_texture: s.has_texture(),
            }),
            specular_add: key.specular_add,
            tt_projected_mask: key.tt_projected_mask,
        };
        assert_eq!(writes(&key), writes(&legacy), "CURRENT stream, mask {mask}");
        assert_eq!(
            crate::shader_key::ff_key_hash(&key),
            crate::shader_key::ff_key_hash(&legacy)
        );
        let current = key.clone();
        key.stages[0].set_result(FfStageResult::Temp);
        assert_ne!(key, current);
        assert_ne!(writes(&key), writes(&current));
        assert_ne!(
            crate::shader_key::ff_key_hash(&key),
            crate::shader_key::ff_key_hash(&current)
        );
        assert_eq!(key.stages[0].has_texture(), mask & 1 != 0);
    }
}

#[test]
fn temp_detection_tracks_effective_dotproduct3_alpha_consumption() {
    use mtld3d_types::{D3DTA_TEMP, D3DTA_TFACTOR, D3DTOP_DOTPRODUCT3};

    use super::FfStageResult;
    let mut key = default_ps_key();
    key.stages[0] = FfStage {
        color_op: narrow(D3DTOP_DOTPRODUCT3),
        color_arg1: narrow(D3DTA_DIFFUSE),
        color_arg2: narrow(D3DTA_TFACTOR),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_TEMP),
        ..FfStage::default()
    };
    let current = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(
        !current.contains("float4 temp"),
        "effective DOT3 ignores TEMP alpha input"
    );
    // A write to the temporary is emitted where something reads it, so the
    // reader here is a second DOT3 stage, which reads the register whole and
    // therefore leaves the split below to the stage under test.
    key.stages[0].set_result(FfStageResult::Temp);
    key.stages[1] = FfStage {
        color_op: narrow(D3DTOP_DOTPRODUCT3),
        color_arg1: narrow(D3DTA_TEMP),
        color_arg2: narrow(D3DTA_DIFFUSE),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_DIFFUSE),
        ..FfStage::default()
    };
    let temp = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(temp.contains("float4 temp = float4(0.0);"));
    assert!(temp.contains("temp = float4(saturate(4.0 * dot("));
    assert!(
        !temp.contains("(temp).a"),
        "ignored alpha op must not split the DOT3 write"
    );
    key.stages[1] = stage_disable();
    key.stages[0].set_result(FfStageResult::Current);
    key.stages[0].color_arg1 = narrow(D3DTA_TEXTURE);
    let unbound = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(unbound.contains("float4 temp = float4(0.0);"));
    assert!(unbound.contains("current = float4((current).rgb, (temp).a);"));
}

#[test]
fn per_stage_constant_extent_follows_effective_operands() {
    use mtld3d_types::{D3DTA_CONSTANT, D3DTOP_DOTPRODUCT3, D3DTOP_SELECTARG2};

    let mut key = default_ps_key();
    let active = FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_DIFFUSE),
        color_arg2: narrow(D3DTA_CONSTANT),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_CURRENT),
        alpha_arg2: narrow(D3DTA_CONSTANT),
        flags: FfStageFlags::empty(),
    };
    key.stages[0] = active;
    key.stages[7] = FfStage {
        color_arg1: narrow(D3DTA_CONSTANT),
        ..active
    };
    assert_eq!(
        key.constant_rows(),
        0,
        "unused operands and disabled suffix"
    );
    key.stages[0].color_op = narrow(D3DTOP_SELECTARG2);
    assert_eq!(key.constant_rows(), 2);
    key.stages[0].color_op = narrow(D3DTOP_MODULATE);
    key.stages[0].color_arg1 = narrow(D3DTA_TEXTURE);
    assert_eq!(key.constant_rows(), 0, "unbound color fallback");
    key.stages[0].flags.insert(FfStageFlags::HAS_TEXTURE);
    assert_eq!(
        key.constant_rows(),
        2,
        "texture occupancy makes constant live"
    );
    key.stages[0] = FfStage {
        color_op: narrow(D3DTOP_DOTPRODUCT3),
        color_arg2: narrow(D3DTA_DIFFUSE),
        alpha_arg1: narrow(D3DTA_CONSTANT),
        ..active
    };
    assert_eq!(key.constant_rows(), 0, "effective DOT3 ignores alpha");
    key.stages[0].color_arg1 = narrow(D3DTA_TEXTURE);
    assert_eq!(
        key.constant_rows(),
        2,
        "DOT3 fallback retains independent alpha"
    );
    key.stages[..7].fill(active);
    assert_eq!(
        key.constant_rows(),
        9,
        "highest active stage has its own row"
    );
    let msl = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(msl.contains("current = float4((ps_c[8]).rgb"));
    // An unknown alpha operation retains the emitter's arg1 fallback.
    key.stages = [stage_disable(); 8];
    key.stages[0] = FfStage {
        alpha_op: 255,
        alpha_arg1: narrow(D3DTA_CONSTANT),
        ..active
    };
    assert_eq!(key.constant_rows(), 2);
    // A disabled alpha operation under an enabled colour one reads no argument.
    key.stages[0].alpha_op = narrow(D3DTOP_DISABLE);
    assert_eq!(key.constant_rows(), 0);
    assert!(!key.stages[0].reads_argument(D3DTA_CONSTANT));
}

/// Stage 1 enabled through its colour operation alone, alpha left at `D3DTOP_DISABLE`.
fn modulate_stage_with_alpha_disabled(flags: FfStageFlags) -> FfStage {
    FfStage {
        color_op: narrow(D3DTOP_MODULATE),
        color_arg1: narrow(D3DTA_TEXTURE),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_DISABLE),
        alpha_arg1: narrow(D3DTA_TEXTURE),
        alpha_arg2: narrow(D3DTA_CURRENT),
        flags,
    }
}

/// Stage 0 selecting the diffuse colour and alpha into CURRENT.
fn diffuse_stage() -> FfStage {
    FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_DIFFUSE),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_DIFFUSE),
        ..FfStage::default()
    }
}

#[test]
fn disabled_alpha_under_enabled_color_keeps_the_incoming_alpha() {
    let mut key = default_ps_key();
    key.stages[0] = diffuse_stage();
    key.stages[1] = modulate_stage_with_alpha_disabled(FfStageFlags::HAS_TEXTURE);
    let msl = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    let expected = "    current = float4(((t1 * current)).rgb, (current).a);";
    assert!(msl.lines().any(|line| line == expected), "{msl}");
    assert!(!msl.contains("(t1).a"), "{msl}");
    // Keeping CURRENT's alpha is exactly SELECTARG1(CURRENT) on the alpha.
    key.stages[1].alpha_op = narrow(D3DTOP_SELECTARG1);
    key.stages[1].alpha_arg1 = narrow(D3DTA_CURRENT);
    assert_eq!(
        msl,
        emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY)
    );
}

#[test]
fn disabled_alpha_without_a_texture_keeps_the_incoming_alpha() {
    use mtld3d_types::D3DTA_TFACTOR;

    let mut key = default_ps_key();
    key.stages[0] = diffuse_stage();
    key.stages[1] = modulate_stage_with_alpha_disabled(FfStageFlags::empty());
    key.stages[1].color_arg1 = narrow(D3DTA_DIFFUSE);
    key.stages[1].alpha_arg1 = narrow(D3DTA_TFACTOR);
    let msl = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    let expected = "    current = float4(((in.color0 * current)).rgb, (current).a);";
    assert!(msl.lines().any(|line| line == expected), "{msl}");
    assert!(!msl.contains("ps_c[0]"), "{msl}");
    assert_eq!(key.constant_rows(), 0);
}

#[test]
fn disabled_alpha_keeps_the_temporary_alpha_when_the_stage_writes_temp() {
    use mtld3d_types::D3DTA_TEMP;

    use super::FfStageResult;
    for flags in [FfStageFlags::HAS_TEXTURE, FfStageFlags::empty()] {
        let mut key = default_ps_key();
        key.stages[0] = diffuse_stage();
        key.stages[1] = modulate_stage_with_alpha_disabled(flags);
        key.stages[1].set_result(FfStageResult::Temp);
        key.stages[2] = FfStage {
            color_op: narrow(D3DTOP_SELECTARG1),
            color_arg1: narrow(D3DTA_TEMP),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_TEMP),
            ..FfStage::default()
        };
        let msl = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
        let color = if flags.contains(FfStageFlags::HAS_TEXTURE) {
            "(t1 * current)"
        } else {
            "current"
        };
        let expected = format!("    temp = float4(({color}).rgb, (temp).a);");
        assert!(msl.lines().any(|line| line == expected), "{msl}");
        assert!(msl.contains("float4 temp = float4(0.0);"), "{msl}");
        assert!(
            msl.contains("current = float4((temp).rgb, (temp).a);"),
            "{msl}"
        );
    }
}

#[test]
fn disabled_alpha_on_a_first_stage_writing_temp_keeps_the_zeroed_temporary_alpha() {
    use mtld3d_types::D3DTA_TEMP;

    use super::FfStageResult;
    let mut key = default_ps_key();
    key.stages[0] = modulate_stage_with_alpha_disabled(FfStageFlags::HAS_TEXTURE);
    key.stages[0].set_result(FfStageResult::Temp);
    key.stages[1] = FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_TEMP),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_TEMP),
        ..FfStage::default()
    };
    let msl = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(msl.contains("float4 temp = float4(0.0);"), "{msl}");
    let expected = "    temp = float4(((t0 * current)).rgb, (temp).a);";
    assert!(msl.lines().any(|line| line == expected), "{msl}");
    assert!(!msl.contains("in.color0.a"), "{msl}");
}

#[test]
fn disabled_alpha_samples_no_texture_the_color_does_not_read() {
    use mtld3d_types::D3DTOP_SELECTARG2;

    let mut key = default_ps_key();
    key.stages[0] = diffuse_stage();
    key.stages[1] = modulate_stage_with_alpha_disabled(FfStageFlags::HAS_TEXTURE);
    key.stages[1].color_op = narrow(D3DTOP_SELECTARG2);
    let msl = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(!msl.contains("float4 t1 ="), "{msl}");
    assert!(
        msl.contains("current = float4((current).rgb, (current).a);"),
        "{msl}"
    );
    // The declaration follows the sample, not the bound texture.
    assert_eq!(key.sampled_stage_mask(), 0);
    assert!(!msl.contains("[[texture(1)]]"), "{msl}");
}

#[test]
fn disabled_alpha_leaves_a_dotproduct3_stage_writing_its_whole_result() {
    use mtld3d_types::D3DTOP_DOTPRODUCT3;

    let mut key = default_ps_key();
    key.stages[0] = diffuse_stage();
    key.stages[1] = modulate_stage_with_alpha_disabled(FfStageFlags::HAS_TEXTURE);
    key.stages[1].color_op = narrow(D3DTOP_DOTPRODUCT3);
    let msl = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    let expected =
        "    current = float4(saturate(4.0 * dot((t1).rgb - 0.5, (current).rgb - 0.5)));";
    assert!(msl.lines().any(|line| line == expected), "{msl}");
}

#[test]
fn modulate_alpha_add_color_unbound_operands_keep_ordinary_fallback_source() {
    use mtld3d_types::{D3DTA_CURRENT, D3DTA_TFACTOR, D3DTOP_MODULATEALPHA_ADDCOLOR};
    for (arg1, arg2) in [
        (D3DTA_TEXTURE, D3DTA_DIFFUSE),
        (D3DTA_DIFFUSE, D3DTA_TEXTURE),
    ] {
        let mut key = default_ps_key();
        key.stages[0] = FfStage {
            color_op: narrow(D3DTOP_MODULATEALPHA_ADDCOLOR),
            color_arg1: narrow(arg1),
            color_arg2: narrow(arg2),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_TFACTOR),
            ..FfStage::default()
        };
        let fallback = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
        assert!(!fallback.contains("[[texture("));
        assert!(!fallback.contains("[[sampler("));
        key.stages[0].color_op = narrow(D3DTOP_SELECTARG1);
        key.stages[0].color_arg1 = narrow(D3DTA_CURRENT);
        assert_eq!(
            fallback,
            emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY)
        );
    }
}

#[test]
fn modulate_alpha_add_color_nontexture_inputs_add_no_sampler_or_uniform() {
    use mtld3d_types::{D3DTA_COMPLEMENT, D3DTA_CURRENT, D3DTOP_MODULATEALPHA_ADDCOLOR};
    let mut key = default_ps_key();
    key.stages[0] = FfStage {
        color_op: narrow(D3DTOP_MODULATEALPHA_ADDCOLOR),
        color_arg1: narrow(D3DTA_DIFFUSE | D3DTA_COMPLEMENT),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_DIFFUSE),
        ..FfStage::default()
    };
    let msl = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(!msl.contains("[[texture("));
    assert!(!msl.contains("[[sampler("));
    assert_eq!(key.constant_rows(), 0);
    assert_eq!(key.sampled_stage_mask(), 0);
    assert!(msl.contains("saturate((1.0 - in.color0) + ((1.0 - in.color0)).a * current)"));
}

#[test]
fn modulate_alpha_add_color_constant_rows_follow_effective_binary_arguments() {
    use mtld3d_types::{D3DTA_CONSTANT, D3DTA_CURRENT, D3DTOP_MODULATEALPHA_ADDCOLOR};
    for (arg1, arg2) in [
        (D3DTA_CONSTANT, D3DTA_CURRENT),
        (D3DTA_CURRENT, D3DTA_CONSTANT),
    ] {
        let mut key = default_ps_key();
        key.stages[0] = FfStage {
            color_op: narrow(D3DTOP_SELECTARG1),
            color_arg1: narrow(D3DTA_DIFFUSE),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_DIFFUSE),
            ..FfStage::default()
        };
        key.stages[1] = FfStage {
            color_op: narrow(D3DTOP_MODULATEALPHA_ADDCOLOR),
            color_arg1: narrow(arg1),
            color_arg2: narrow(arg2),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_CURRENT),
            ..FfStage::default()
        };
        assert_eq!(key.constant_rows(), 3);
        assert!(key.stages[1].reads_argument(D3DTA_CONSTANT));
        // Explicit missing textures short-circuit the complete color operation.
        if arg1 == D3DTA_CONSTANT {
            key.stages[1].color_arg2 = narrow(D3DTA_TEXTURE);
        } else {
            key.stages[1].color_arg1 = narrow(D3DTA_TEXTURE);
        }
        assert_eq!(key.constant_rows(), 0);
        assert!(!key.stages[1].reads_argument(D3DTA_CONSTANT));
    }
}

#[test]
fn modulate_color_add_alpha_unbound_operands_keep_ordinary_fallback_source() {
    use mtld3d_types::{
        D3DTA_COMPLEMENT, D3DTA_CURRENT, D3DTA_TFACTOR, D3DTOP_MODULATECOLOR_ADDALPHA,
    };
    for (arg1, arg2) in [
        (D3DTA_TEXTURE, D3DTA_DIFFUSE),
        (D3DTA_DIFFUSE, D3DTA_TEXTURE),
        (D3DTA_TEXTURE | D3DTA_COMPLEMENT, D3DTA_DIFFUSE),
        (D3DTA_DIFFUSE, D3DTA_TEXTURE | D3DTA_ALPHAREPLICATE),
        (
            D3DTA_TEXTURE | D3DTA_COMPLEMENT | D3DTA_ALPHAREPLICATE,
            D3DTA_DIFFUSE,
        ),
    ] {
        let mut key = default_ps_key();
        key.stages[0] = FfStage {
            color_op: narrow(D3DTOP_MODULATECOLOR_ADDALPHA),
            color_arg1: narrow(arg1),
            color_arg2: narrow(arg2),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_TFACTOR),
            ..FfStage::default()
        };
        let fallback = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
        assert!(!fallback.contains("[[texture("));
        assert!(!fallback.contains("[[sampler("));
        key.stages[0].color_op = narrow(D3DTOP_SELECTARG1);
        key.stages[0].color_arg1 = narrow(D3DTA_CURRENT);
        assert_eq!(
            fallback,
            emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY)
        );
    }
}

#[test]
fn modulate_color_add_alpha_nontexture_inputs_add_no_sampler_or_uniform() {
    use mtld3d_types::{D3DTA_COMPLEMENT, D3DTA_CURRENT, D3DTOP_MODULATECOLOR_ADDALPHA};
    let mut key = default_ps_key();
    key.stages[0] = FfStage {
        color_op: narrow(D3DTOP_MODULATECOLOR_ADDALPHA),
        color_arg1: narrow(D3DTA_DIFFUSE | D3DTA_COMPLEMENT),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_DIFFUSE),
        ..FfStage::default()
    };
    let msl = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(!msl.contains("[[texture("));
    assert!(!msl.contains("[[sampler("));
    assert_eq!(key.constant_rows(), 0);
    assert_eq!(key.sampled_stage_mask(), 0);
    assert!(msl.contains("saturate((1.0 - in.color0) * current + ((1.0 - in.color0)).a)"));
}

#[test]
fn modulate_color_add_alpha_constant_rows_follow_effective_binary_arguments() {
    use mtld3d_types::{D3DTA_CONSTANT, D3DTA_CURRENT, D3DTOP_MODULATECOLOR_ADDALPHA};
    for (arg1, arg2) in [
        (D3DTA_CONSTANT, D3DTA_CURRENT),
        (D3DTA_CURRENT, D3DTA_CONSTANT),
    ] {
        let mut key = default_ps_key();
        key.stages[0] = FfStage {
            color_op: narrow(D3DTOP_SELECTARG1),
            color_arg1: narrow(D3DTA_DIFFUSE),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_DIFFUSE),
            ..FfStage::default()
        };
        key.stages[1] = FfStage {
            color_op: narrow(D3DTOP_MODULATECOLOR_ADDALPHA),
            color_arg1: narrow(arg1),
            color_arg2: narrow(arg2),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_CURRENT),
            ..FfStage::default()
        };
        assert_eq!(key.constant_rows(), 3);
        assert!(key.stages[1].reads_argument(D3DTA_CONSTANT));
        // Explicit missing textures short-circuit the complete color operation.
        if arg1 == D3DTA_CONSTANT {
            key.stages[1].color_arg2 = narrow(D3DTA_TEXTURE);
        } else {
            key.stages[1].color_arg1 = narrow(D3DTA_TEXTURE);
        }
        assert_eq!(key.constant_rows(), 0);
        assert!(!key.stages[1].reads_argument(D3DTA_CONSTANT));
    }
}

#[test]
fn modulate_color_add_alpha_dependency_extent_keeps_alpha_and_factor_policy() {
    use mtld3d_types::{D3DTA_CONSTANT, D3DTA_TFACTOR, D3DTOP_MODULATECOLOR_ADDALPHA};
    let mut key = default_ps_key();
    let stage = FfStage {
        color_op: narrow(D3DTOP_MODULATECOLOR_ADDALPHA),
        color_arg1: narrow(D3DTA_DIFFUSE),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_CURRENT),
        ..FfStage::default()
    };
    key.stages[0] = stage;
    key.stages[1] = stage;
    assert_eq!(key.constant_rows(), 0);
    key.stages[1].color_arg1 = narrow(D3DTA_CONSTANT);
    assert_eq!(key.constant_rows(), 3);
    key.stages[1].color_arg2 = narrow(D3DTA_TEXTURE);
    assert_eq!(key.constant_rows(), 0);
    key.stages[1].alpha_arg1 = narrow(D3DTA_CONSTANT);
    assert_eq!(key.constant_rows(), 3, "independent alpha remains live");
    key.stages[1].alpha_arg1 = narrow(D3DTA_TFACTOR);
    assert_eq!(key.constant_rows(), 1);
    key.stages[1].alpha_arg1 = narrow(D3DTA_CURRENT);
    key.stages[1].color_arg1 = narrow(D3DTA_TFACTOR);
    assert_eq!(
        key.constant_rows(),
        1,
        "texture-factor capture stays conservative"
    );
    let msl = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(
        !msl.contains("ps_c[0]"),
        "suppressed factor has no expression"
    );
    key.stages[1].color_arg2 = narrow(D3DTA_CURRENT);
    assert_eq!(key.constant_rows(), 1, "live factor uses only row zero");
    key.stages[1].color_arg1 = narrow(D3DTA_CONSTANT);
    key.stages[0] = stage_disable();
    assert_eq!(key.constant_rows(), 0, "disabled cascade ends dependencies");
}

#[test]
fn modulate_inverse_alpha_add_color_fallback_preserves_source_identity() {
    use mtld3d_types::{D3DTA_COMPLEMENT, D3DTA_TFACTOR, D3DTOP_MODULATEINVALPHA_ADDCOLOR};
    for (arg1, arg2) in [
        (D3DTA_TEXTURE | D3DTA_COMPLEMENT, D3DTA_DIFFUSE),
        (D3DTA_DIFFUSE, D3DTA_TEXTURE | D3DTA_ALPHAREPLICATE),
    ] {
        let mut key = default_ps_key();
        key.stages[0] = FfStage {
            color_op: narrow(D3DTOP_MODULATEINVALPHA_ADDCOLOR),
            color_arg1: narrow(arg1),
            color_arg2: narrow(arg2),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_TFACTOR),
            ..FfStage::default()
        };
        let fallback = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
        assert!(!fallback.contains("[[texture("));
        assert!(!fallback.contains("[[sampler("));
        key.stages[0].color_op = narrow(D3DTOP_SELECTARG1);
        key.stages[0].color_arg1 = narrow(D3DTA_CURRENT);
        assert_eq!(
            fallback,
            emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY)
        );
    }
}

#[test]
fn modulate_inverse_alpha_add_color_uses_existing_binary_constant_extent() {
    use mtld3d_types::{D3DTA_CONSTANT, D3DTA_TFACTOR, D3DTOP_MODULATEINVALPHA_ADDCOLOR};
    for constant_first in [true, false] {
        let mut key = default_ps_key();
        key.stages[0] = FfStage {
            color_op: narrow(D3DTOP_SELECTARG1),
            color_arg1: narrow(D3DTA_DIFFUSE),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_DIFFUSE),
            ..FfStage::default()
        };
        key.stages[1] = FfStage {
            color_op: narrow(D3DTOP_MODULATEINVALPHA_ADDCOLOR),
            color_arg1: narrow(if constant_first {
                D3DTA_CONSTANT
            } else {
                D3DTA_CURRENT
            }),
            color_arg2: narrow(if constant_first {
                D3DTA_CURRENT
            } else {
                D3DTA_CONSTANT
            }),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_CURRENT),
            ..FfStage::default()
        };
        assert_eq!(key.constant_rows(), 3);
        if constant_first {
            key.stages[1].color_arg2 = narrow(D3DTA_TEXTURE);
        } else {
            key.stages[1].color_arg1 = narrow(D3DTA_TEXTURE);
        }
        assert_eq!(key.constant_rows(), 0, "unbound color suppresses CONSTANT");
        key.stages[1].alpha_arg1 = narrow(D3DTA_CONSTANT);
        assert_eq!(key.constant_rows(), 3, "independent alpha retains CONSTANT");
        key.stages[1].alpha_arg1 = narrow(D3DTA_TFACTOR);
        assert_eq!(key.constant_rows(), 1);
        key.stages[1].alpha_arg1 = narrow(D3DTA_CURRENT);
        key.stages[1].color_arg1 = narrow(D3DTA_TFACTOR);
        key.stages[1].color_arg2 = narrow(D3DTA_TEXTURE);
        assert_eq!(
            key.constant_rows(),
            1,
            "inherited conservative TFACTOR extent"
        );
        assert!(
            emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY)
                .contains("current = float4((current).rgb, (current).a);")
        );
        key.stages[0].color_op = narrow(D3DTOP_DISABLE);
        assert_eq!(key.constant_rows(), 0, "disabled tail does not contribute");
    }
}

#[test]
fn modulate_inv_color_add_alpha_unbound_operands_keep_ordinary_fallback_source() {
    use mtld3d_types::{D3DTA_COMPLEMENT, D3DTA_TFACTOR, D3DTOP_MODULATEINVCOLOR_ADDALPHA};
    for modifier in [
        0,
        D3DTA_COMPLEMENT,
        D3DTA_ALPHAREPLICATE,
        D3DTA_COMPLEMENT | D3DTA_ALPHAREPLICATE,
    ] {
        for (arg1, arg2) in [
            (D3DTA_TEXTURE | modifier, D3DTA_DIFFUSE),
            (D3DTA_DIFFUSE, D3DTA_TEXTURE | modifier),
        ] {
            let mut key = default_ps_key();
            key.stages[0] = FfStage {
                color_op: narrow(D3DTOP_MODULATEINVCOLOR_ADDALPHA),
                color_arg1: narrow(arg1),
                color_arg2: narrow(arg2),
                alpha_op: narrow(D3DTOP_SELECTARG1),
                alpha_arg1: narrow(D3DTA_TFACTOR),
                ..FfStage::default()
            };
            let fallback = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
            assert!(!fallback.contains("[[texture("));
            assert!(!fallback.contains("[[sampler("));
            key.stages[0].color_op = narrow(D3DTOP_SELECTARG1);
            key.stages[0].color_arg1 = narrow(D3DTA_CURRENT);
            assert_eq!(
                fallback,
                emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY)
            );
        }
    }
}

#[test]
fn modulate_inv_color_add_alpha_nontexture_inputs_add_no_resource() {
    use mtld3d_types::{D3DTA_COMPLEMENT, D3DTOP_MODULATEINVCOLOR_ADDALPHA};
    let mut key = default_ps_key();
    key.stages[0] = FfStage {
        color_op: narrow(D3DTOP_MODULATEINVCOLOR_ADDALPHA),
        color_arg1: narrow(D3DTA_DIFFUSE | D3DTA_COMPLEMENT),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_DIFFUSE),
        ..FfStage::default()
    };
    let msl = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(!msl.contains("[[texture("));
    assert!(!msl.contains("[[sampler("));
    assert_eq!(key.constant_rows(), 0);
    assert_eq!(key.sampled_stage_mask(), 0);
    assert!(msl.contains("saturate((1.0 - (1.0 - in.color0)) * current + ((1.0 - in.color0)).a)"));
}

#[test]
fn modulate_inv_color_add_alpha_constant_rows_follow_binary_arguments() {
    use mtld3d_types::{D3DTA_CONSTANT, D3DTA_TFACTOR, D3DTOP_MODULATEINVCOLOR_ADDALPHA};
    let mut key = default_ps_key();
    key.stages[0] = FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_DIFFUSE),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_DIFFUSE),
        ..FfStage::default()
    };
    for (arg1, arg2, rows) in [
        (D3DTA_CONSTANT, D3DTA_CURRENT, 3),
        (D3DTA_CURRENT, D3DTA_CONSTANT, 3),
        (D3DTA_TFACTOR, D3DTA_CURRENT, 1),
        (D3DTA_CURRENT, D3DTA_DIFFUSE, 0),
        (D3DTA_CONSTANT, D3DTA_TEXTURE, 0),
        (D3DTA_TEXTURE, D3DTA_CONSTANT, 0),
        // TFACTOR retains the existing conservative uniform extent.
        (D3DTA_TFACTOR, D3DTA_TEXTURE, 1),
    ] {
        key.stages[1] = FfStage {
            color_op: narrow(D3DTOP_MODULATEINVCOLOR_ADDALPHA),
            color_arg1: narrow(arg1),
            color_arg2: narrow(arg2),
            alpha_op: narrow(D3DTOP_SELECTARG1),
            alpha_arg1: narrow(D3DTA_CURRENT),
            ..FfStage::default()
        };
        assert_eq!(key.constant_rows(), rows, "args {arg1}/{arg2}");
        assert_eq!(key.stages[1].reads_argument(D3DTA_CONSTANT), rows == 3);
        if arg2 == D3DTA_TEXTURE {
            let fallback = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
            assert!(fallback.contains("current = float4((current).rgb, (current).a)"));
            key.stages[1].alpha_arg1 = narrow(D3DTA_CONSTANT);
            assert_eq!(key.constant_rows(), 3);
            key.stages[1].alpha_arg1 = narrow(D3DTA_TFACTOR);
            assert_eq!(key.constant_rows(), 1);
        }
    }
    key.stages[0] = stage_disable();
    key.stages[1].color_arg1 = narrow(D3DTA_CONSTANT);
    assert_eq!(key.constant_rows(), 0, "stages after DISABLE are inactive");
}

#[test]
fn modulate_inv_color_add_alpha_constant_values_leave_shader_identity_unchanged() {
    use mtld3d_types::{
        D3DTA_CONSTANT, D3DTA_TFACTOR, D3DTOP_MODULATEINVCOLOR_ADDALPHA, D3DTSS_ALPHAARG1,
        D3DTSS_ALPHAOP, D3DTSS_COLORARG0, D3DTSS_COLORARG1, D3DTSS_COLORARG2, D3DTSS_COLOROP,
        D3DTSS_CONSTANT, render_state_defaults,
    };

    use crate::ff_state::FfState;
    let mut state = FfState::new();
    for (slot, value) in [
        (D3DTSS_COLOROP, D3DTOP_SELECTARG1),
        (D3DTSS_COLORARG1, D3DTA_DIFFUSE),
    ] {
        state.set_texture_stage_state(0, usize::try_from(slot).unwrap(), value);
    }
    for (slot, value) in [
        (D3DTSS_COLOROP, D3DTOP_MODULATEINVCOLOR_ADDALPHA),
        (D3DTSS_COLORARG0, D3DTA_TEXTURE),
        (D3DTSS_COLORARG1, D3DTA_CONSTANT),
        (D3DTSS_COLORARG2, D3DTA_TFACTOR),
        (D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
        (D3DTSS_ALPHAARG1, D3DTA_CURRENT),
    ] {
        state.set_texture_stage_state(1, usize::try_from(slot).unwrap(), value);
    }
    let render_states = render_state_defaults();
    let key = state.build_ps_key(&render_states, 0);
    assert_eq!(
        key.constant_rows(),
        3,
        "unused unbound ARG0 does not suppress the binary operation"
    );
    let source = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    for alpha in [0x40, 0x80, 0x40] {
        state.set_texture_stage_state(
            1,
            usize::try_from(D3DTSS_CONSTANT).unwrap(),
            (alpha << 24) | 0x0033_99cc,
        );
        let changed = state.build_ps_key(&render_states, 0);
        assert_eq!(key, changed);
        assert_eq!(
            source,
            emit_ps_ff_named(&changed, VariantKey::default(), DEFAULT_PS_ENTRY)
        );
    }
}

/// A pre-transformed key passing NORMAL0, FOG0 and BINORMAL0 through, with the FF normal flag set.
fn rhw_passthrough_key() -> FfVsKey {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_RHW, true);
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    let code = |usage| decl_passthrough_code(usage, 0).expect("semantic passes through");
    vs.passthrough[..3].copy_from_slice(&[
        code(D3DDECLUSAGE_NORMAL),
        code(D3DDECLUSAGE_FOG),
        code(D3DDECLUSAGE_BINORMAL),
    ]);
    vs
}

#[test]
fn rhw_passes_declaration_elements_through_by_semantic() {
    let msl = emit_vs_ff_named(&rhw_passthrough_key(), DEFAULT_VS_ENTRY);
    for line in [
        "float4 p0 [[attribute(15)]];",
        "float4 p1 [[attribute(16)]];",
        "float4 p2 [[attribute(17)]];",
        "    float4 normal0;\n",
        "    float4 binormal0;\n",
        "out.normal0 = in.p0;",
        "out.fog = in.p1;",
        "out.binormal0 = in.p2;",
    ] {
        assert!(msl.contains(line), "{line:?} missing from\n{msl}");
    }
    // The pre-transformed stage never reads the FF normal slot, and the
    // descriptor carries the element at its passthrough attribute instead.
    assert!(!msl.contains("[[attribute(1)]]"), "{msl}");
    // Fog is a member every struct declares, not an extra one.
    assert!(!msl.contains("float4 fog0;"), "{msl}");
}

#[test]
fn rhw_specular_alpha_fog_keeps_the_fog_varying() {
    let mut vs = rhw_passthrough_key();
    vs.flags.set(FfVsFlags::HAS_COLOR1, true);
    vs.fog_mode = 4;
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(
        msl.contains("out.fog = float4(in.v3.w, 0.0, 0.0, 0.0);"),
        "{msl}"
    );
    assert!(!msl.contains("out.fog = in.p1;"), "{msl}");
    assert!(msl.contains("out.normal0 = in.p0;"), "{msl}");
}

#[test]
fn an_untransformed_key_passes_nothing_through_and_keeps_its_normal() {
    let mut vs = default_vs_key();
    vs.flags.set(FfVsFlags::HAS_NORMAL, true);
    let msl = emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY);
    assert!(msl.contains("float4 v1 [[attribute(1)]];"), "{msl}");
    assert!(!msl.contains("in.p0"), "{msl}");
    assert!(!msl.contains("normal0"), "{msl}");
    // The FF pixel stage declares no extra member whatever the vertex stage outputs.
    let ps = emit_ps_ff_named(&default_ps_key(), VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(!ps.contains("normal0"), "{ps}");
}

/// `tci_entry` clamps a mode past the nibble and a set past 7 to values the emitter treats alike.
///
/// Mode 0x14 and set 9 read as mode 15 and set 7; an undefined mode emits
/// the same passthru MSL whichever undefined value it carries.
#[test]
fn tci_entry_clamps_without_changing_the_emitted_shader() {
    assert_eq!(tci_entry(0x14, 9), tci_entry(15, 7));
    let msl = |mode| {
        let mut vs = default_vs_key();
        vs.tex_coord_count = 1;
        vs.input_tex_coord_count = 1;
        vs.tex_coord_dims[0] = 2;
        vs.tci[0] = tci_entry(mode, 0);
        emit_vs_ff_named(&vs, DEFAULT_VS_ENTRY)
    };
    assert_eq!(msl(5), msl(0x14));
}

/// A bump-environment stage with the default arguments, `TEXTURE` and `CURRENT`.
fn bump_stage(op: u32, texture: bool) -> FfStage {
    let mut flags = FfStageFlags::empty();
    flags.set(FfStageFlags::HAS_TEXTURE, texture);
    FfStage {
        color_op: narrow(op),
        color_arg1: narrow(D3DTA_TEXTURE),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_TEXTURE),
        alpha_arg2: narrow(D3DTA_CURRENT),
        flags,
    }
}

/// A textured stage selecting its texture for colour and alpha.
fn select_texture_stage() -> FfStage {
    FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_TEXTURE),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_TEXTURE),
        alpha_arg2: narrow(D3DTA_CURRENT),
        flags: FfStageFlags::HAS_TEXTURE,
    }
}

/// The displaced coordinate stage `i` samples at, displaced by bump stage `n` from `base`.
fn displaced(i: usize, n: usize, base: &str) -> String {
    let m = n * 2;
    format!(
        "float4 bc{i} = float4({base}.xy + float2(bump_env[{m}].x * t{n}.x + bump_env[{m}].z * t{n}.y, bump_env[{m}].y * t{n}.x + bump_env[{m}].w * t{n}.y), {base}.zw);"
    )
}

#[test]
fn bump_stage_displaces_the_next_sample_with_its_own_matrix() {
    use mtld3d_types::D3DTOP_BUMPENVMAP;

    let mut ps = default_ps_key();
    ps.stages[0] = bump_stage(D3DTOP_BUMPENVMAP, true);
    ps.stages[1] = select_texture_stage();
    let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(
        msl.contains("constant float4 *bump_env [[buffer(12)]]"),
        "{msl}"
    );
    assert!(
        msl.contains("float4 t0 = s0.sample(samp0, in.texcoord0.xy);"),
        "{msl}"
    );
    assert!(msl.contains(&displaced(1, 0, "in.texcoord1")), "{msl}");
    assert!(
        msl.contains("float4 t1 = s1.sample(samp1, bc1.xy);"),
        "{msl}"
    );
    // The bump stage writes no register: the only CURRENT write is stage 1's.
    assert_eq!(msl.matches("    current = ").count(), 1, "{msl}");
    assert!(msl.contains("current = float4((t1).rgb, (t1).a);"), "{msl}");
    assert!(!msl.contains("*="), "{msl}");

    // A bump stage further down reads its own rows, not the destination's.
    let mut later = default_ps_key();
    later.stages[0] = select_texture_stage();
    later.stages[1] = select_texture_stage();
    later.stages[2] = bump_stage(D3DTOP_BUMPENVMAP, true);
    later.stages[3] = select_texture_stage();
    let msl = emit_ps_ff_named(&later, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(msl.contains(&displaced(3, 2, "in.texcoord3")), "{msl}");
    assert!(msl.contains("bump_env[4]"), "{msl}");
    assert!(!msl.contains("bump_env[6]"), "{msl}");
}

#[test]
fn luminance_bump_stage_scales_all_four_channels_of_the_next_sample() {
    use mtld3d_types::D3DTOP_BUMPENVMAPLUMINANCE;

    let mut ps = default_ps_key();
    ps.stages[0] = bump_stage(D3DTOP_BUMPENVMAPLUMINANCE, true);
    ps.stages[1] = select_texture_stage();
    let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(msl.contains(&displaced(1, 0, "in.texcoord1")), "{msl}");
    assert!(
        msl.contains("t1 *= saturate(t0.z * bump_env[1].x + bump_env[1].y);"),
        "{msl}"
    );

    // On stage 2 the luminance terms are that stage's row.
    let mut later = default_ps_key();
    later.stages[0] = select_texture_stage();
    later.stages[1] = select_texture_stage();
    later.stages[2] = bump_stage(D3DTOP_BUMPENVMAPLUMINANCE, true);
    later.stages[3] = select_texture_stage();
    let msl = emit_ps_ff_named(&later, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(
        msl.contains("t3 *= saturate(t2.z * bump_env[5].x + bump_env[5].y);"),
        "{msl}"
    );
}

#[test]
fn a_projected_destination_is_divided_before_the_displacement() {
    use mtld3d_types::D3DTOP_BUMPENVMAP;

    let mut ps = default_ps_key();
    ps.stages[0] = bump_stage(D3DTOP_BUMPENVMAP, true);
    ps.stages[1] = select_texture_stage();
    ps.tt_projected_mask = 0b10;
    let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(
        msl.contains(
            "float4 pc1 = in.texcoord1.w != 0.0 ? float4(in.texcoord1.xyz / in.texcoord1.w, 1.0) : float4(0.0, 0.0, 0.0, 1.0);"
        ),
        "{msl}"
    );
    assert!(msl.contains(&displaced(1, 0, "pc1")), "{msl}");
    // The divided coordinate is not divided again.
    assert!(
        msl.contains("float4 t1 = s1.sample(samp1, bc1.xy);"),
        "{msl}"
    );
    assert!(!msl.contains("bc1.w"), "{msl}");
}

#[test]
fn every_destination_kind_samples_the_displaced_coordinate() {
    use mtld3d_types::D3DTOP_BUMPENVMAP;

    let mut ps = default_ps_key();
    ps.stages[0] = bump_stage(D3DTOP_BUMPENVMAP, true);
    ps.stages[1] = select_texture_stage();
    let with = |set: fn(&mut VariantKey)| {
        let mut variant = VariantKey::default();
        set(&mut variant);
        variant
    };
    for (variant, sample) in [
        (
            with(|v| v.cube_sampler_mask = 0b10),
            "float4 t1 = s1.sample(samp1, bc1.xyz);",
        ),
        (
            with(|v| v.volume_sampler_mask = 0b10),
            "float4 t1 = s1.sample(samp1, bc1.xyz);",
        ),
        (
            with(|v| v.depth_sampler_mask = 0b10),
            "float4 t1 = float4(s1.sample_compare(samp1, bc1.xy, saturate(bc1.z), level(0)));",
        ),
        (
            with(|v| {
                v.depth_sampler_mask = 0b10;
                v.depth_fetch_mask = 0b10;
            }),
            "float4 t1 = float4(s1.sample(samp1, bc1.xy, level(0)));",
        ),
        (
            with(|v| v.fetch4_mask = 0b10),
            "float4 t1 = s1.gather(samp1, (bc1.xy) + 0.5",
        ),
    ] {
        let msl = emit_ps_ff_named(&ps, variant, DEFAULT_PS_ENTRY);
        // Only `xy` moves: the third coordinate and `w` are the stage's own.
        assert!(msl.contains(&displaced(1, 0, "in.texcoord1")), "{msl}");
        assert!(msl.contains(sample), "{variant:?}:\n{msl}");
    }
}

#[test]
fn an_unbound_bump_stage_follows_the_unbound_texture_rules() {
    use mtld3d_types::{D3DTOP_BUMPENVMAP, D3DTOP_BUMPENVMAPLUMINANCE};

    // An argument naming the missing texture makes the stage SELECTARG1 of
    // CURRENT, which is no bump stage: nothing is displaced.
    let mut ps = default_ps_key();
    ps.stages[0] = bump_stage(D3DTOP_BUMPENVMAP, false);
    ps.stages[1] = select_texture_stage();
    let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert!(!msl.contains("bump_env"), "{msl}");
    assert!(
        msl.contains("float4 t1 = s1.sample(samp1, in.texcoord1.xy);"),
        "{msl}"
    );
    assert!(
        msl.contains("current = float4((current).rgb, (current).a);"),
        "{msl}"
    );

    // With no argument naming it the stage stays a bump stage reading a zero
    // texel: no displacement, and a luminance of `saturate(loffset)`.
    for (op, luminance) in [
        (D3DTOP_BUMPENVMAP, None),
        (
            D3DTOP_BUMPENVMAPLUMINANCE,
            Some("t1 *= saturate(bump_env[1].y);"),
        ),
    ] {
        let mut ps = default_ps_key();
        ps.stages[0] = FfStage {
            color_arg1: narrow(D3DTA_DIFFUSE),
            ..bump_stage(op, false)
        };
        ps.stages[1] = select_texture_stage();
        let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
        assert!(
            msl.contains("float4 t1 = s1.sample(samp1, in.texcoord1.xy);"),
            "{msl}"
        );
        assert!(!msl.contains("bc1"), "{msl}");
        assert_eq!(msl.matches("    current = ").count(), 1, "{msl}");
        match luminance {
            Some(line) => {
                assert!(msl.contains(line), "{msl}");
                assert!(msl.contains("bump_env [[buffer(12)]]"), "{msl}");
            }
            None => assert!(!msl.contains("bump_env"), "{msl}"),
        }
    }
}

#[test]
fn a_bump_stage_without_a_sampled_next_stage_samples_nothing() {
    use mtld3d_types::{D3DTOP_BUMPENVMAP, D3DTOP_BUMPENVMAPLUMINANCE};

    for op in [D3DTOP_BUMPENVMAP, D3DTOP_BUMPENVMAPLUMINANCE] {
        // Last active stage: the next one is DISABLE.
        let mut terminal = default_ps_key();
        terminal.stages[0] = bump_stage(op, true);
        // An unbound next stage, and a textured one that reads no texture.
        let mut unbound = terminal.clone();
        unbound.stages[1] = FfStage {
            flags: FfStageFlags::empty(),
            ..select_texture_stage()
        };
        let mut unread = terminal.clone();
        unread.stages[1] = FfStage {
            color_arg1: narrow(D3DTA_DIFFUSE),
            alpha_arg1: narrow(D3DTA_DIFFUSE),
            ..select_texture_stage()
        };
        for ps in [terminal, unbound, unread] {
            let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
            assert!(!msl.contains("float4 t0"), "{msl}");
            assert!(!msl.contains("float4 t1"), "{msl}");
            assert!(!msl.contains("bump_env"), "{msl}");
        }
    }
}

#[test]
fn consecutive_bump_stages_chain() {
    use mtld3d_types::D3DTOP_BUMPENVMAP;

    let mut ps = default_ps_key();
    ps.stages[0] = bump_stage(D3DTOP_BUMPENVMAP, true);
    ps.stages[1] = bump_stage(D3DTOP_BUMPENVMAP, true);
    ps.stages[2] = select_texture_stage();
    let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    let order = [
        "float4 t0 = s0.sample(samp0, in.texcoord0.xy);".to_string(),
        displaced(1, 0, "in.texcoord1"),
        "float4 t1 = s1.sample(samp1, bc1.xy);".to_string(),
        displaced(2, 1, "in.texcoord2"),
        "float4 t2 = s2.sample(samp2, bc2.xy);".to_string(),
        "current = float4((t2).rgb, (t2).a);".to_string(),
    ];
    let mut at = 0;
    for line in &order {
        let found = msl[at..].find(line.as_str());
        assert!(found.is_some(), "`{line}` missing or out of order:\n{msl}");
        at += found.unwrap_or(0) + line.len();
    }
    assert_eq!(msl.matches("    current = ").count(), 1, "{msl}");
}

#[test]
fn a_bump_stage_writes_neither_current_nor_temp() {
    use mtld3d_types::{D3DTA_TEMP, D3DTA_TFACTOR, D3DTOP_BUMPENVMAP};

    let mut ps = default_ps_key();
    // Stage 0 writes TFACTOR to TEMP, the bump stage names TEMP as its result
    // and reads it for alpha, and stage 3 reads TEMP back.
    ps.stages[0] = FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_TFACTOR),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_TFACTOR),
        alpha_arg2: narrow(D3DTA_CURRENT),
        flags: FfStageFlags::RESULT_TEMP,
    };
    ps.stages[1] = FfStage {
        alpha_arg1: narrow(D3DTA_TEMP),
        flags: FfStageFlags::HAS_TEXTURE | FfStageFlags::RESULT_TEMP,
        ..bump_stage(D3DTOP_BUMPENVMAP, true)
    };
    ps.stages[2] = select_texture_stage();
    ps.stages[3] = FfStage {
        color_op: narrow(D3DTOP_SELECTARG1),
        color_arg1: narrow(D3DTA_TEMP),
        color_arg2: narrow(D3DTA_CURRENT),
        alpha_op: narrow(D3DTOP_SELECTARG1),
        alpha_arg1: narrow(D3DTA_TEMP),
        alpha_arg2: narrow(D3DTA_CURRENT),
        flags: FfStageFlags::empty(),
    };
    let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
    assert_eq!(msl.matches("    temp = ").count(), 1, "{msl}");
    assert!(
        msl.contains("temp = float4((ps_c[0]).rgb, (ps_c[0]).a);"),
        "{msl}"
    );
    assert!(msl.contains(&displaced(2, 1, "in.texcoord2")), "{msl}");
    assert!(
        msl.contains("current = float4((temp).rgb, (temp).a);"),
        "{msl}"
    );
}

#[test]
fn a_bump_alpha_operation_keeps_the_register_alpha() {
    use mtld3d_types::{D3DTA_TEMP, D3DTOP_BUMPENVMAP, D3DTOP_BUMPENVMAPLUMINANCE};

    for op in [D3DTOP_BUMPENVMAP, D3DTOP_BUMPENVMAPLUMINANCE] {
        let mut ps = default_ps_key();
        ps.stages[0] = FfStage {
            alpha_op: narrow(op),
            alpha_arg1: narrow(D3DTA_TEMP),
            ..select_texture_stage()
        };
        let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
        assert!(
            msl.contains("current = float4((t0).rgb, (current).a);"),
            "{msl}"
        );
        assert!(!msl.contains("temp"), "{msl}");
        assert!(!msl.contains("bump_env"), "{msl}");
    }
}

#[test]
fn bump_env_is_declared_only_for_a_bump_colour_operation() {
    use mtld3d_types::{D3DTOP_BUMPENVMAP, D3DTOP_BUMPENVMAPLUMINANCE};

    // Every operation in the colour and alpha roles of stage 0 ahead of a
    // sampling stage 1, with and without textures and a projected stage 1.
    // The uniform, the displaced coordinate and the luminance scale appear
    // only behind a bump colour operation on an active stage.
    let ops: Vec<u8> = (1u32..=26).map(narrow).collect();
    for &op in &ops {
        for role_alpha in [false, true] {
            for texture in [false, true] {
                for projected in [0u8, 0b10] {
                    let mut ps = default_ps_key();
                    let mut stage = select_texture_stage();
                    stage.flags.set(FfStageFlags::HAS_TEXTURE, texture);
                    if role_alpha {
                        stage.alpha_op = op;
                    } else {
                        stage.color_op = op;
                    }
                    ps.stages[0] = stage;
                    ps.stages[1] = select_texture_stage();
                    ps.tt_projected_mask = projected;
                    let msl = emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY);
                    let bump_colour = !role_alpha
                        && matches!(
                            u32::from(op),
                            D3DTOP_BUMPENVMAP | D3DTOP_BUMPENVMAPLUMINANCE
                        );
                    if !bump_colour {
                        for marker in ["bump_env", "bc1", "pc1", "*="] {
                            assert!(
                                !msl.contains(marker),
                                "`{marker}` for op {op} alpha={role_alpha}:\n{msl}"
                            );
                        }
                    }
                }
            }
        }
    }
    // A bump stage behind the cascade's end is no reader.
    let mut ps = default_ps_key();
    ps.stages[0] = select_texture_stage();
    ps.stages[2] = bump_stage(D3DTOP_BUMPENVMAP, true);
    ps.stages[3] = select_texture_stage();
    assert!(!emit_ps_ff_named(&ps, VariantKey::default(), DEFAULT_PS_ENTRY).contains("bump_env"));
}

/// The pixel key `FfState` builds after `writes`, each `(stage, D3DTSS_*, value)`, and its MSL.
fn ps_from_stage_states(writes: &[(usize, u32, u32)], bound_texture_mask: u8) -> (FfPsKey, String) {
    use mtld3d_types::render_state_defaults;

    use crate::ff_state::FfState;
    let mut state = FfState::new();
    for &(stage, ty, value) in writes {
        state.set_texture_stage_state(stage, usize::try_from(ty).expect("fits usize"), value);
    }
    let key = state.build_ps_key(&render_state_defaults(), bound_texture_mask);
    let msl = emit_ps_ff_named(&key, VariantKey::default(), DEFAULT_PS_ENTRY);
    (key, msl)
}

#[test]
fn multiplyadd_adds_arg0_to_the_saturated_product() {
    use mtld3d_types::{
        D3DTA_COMPLEMENT, D3DTA_TFACTOR, D3DTOP_MULTIPLYADD, D3DTSS_ALPHAARG0, D3DTSS_ALPHAARG1,
        D3DTSS_ALPHAARG2, D3DTSS_ALPHAOP, D3DTSS_COLORARG0, D3DTSS_COLORARG1, D3DTSS_COLORARG2,
        D3DTSS_COLOROP,
    };
    // The texture-operation conformance shape: ARG0 diffuse, ARG1 the
    // texture, ARG2 the texture factor.
    let color = [
        (0, D3DTSS_COLOROP, D3DTOP_MULTIPLYADD),
        (0, D3DTSS_COLORARG0, D3DTA_DIFFUSE),
        (0, D3DTSS_COLORARG1, D3DTA_TEXTURE),
        (0, D3DTSS_COLORARG2, D3DTA_TFACTOR),
    ];
    let (_, msl) = ps_from_stage_states(&color, 1);
    assert!(
        msl.contains("    current = float4((saturate(t0 * ps_c[0] + in.color0)).rgb, (t0).a);"),
        "{msl}"
    );
    // ARG0 takes the argument modifiers as ARG1 and ARG2 do, and the alpha
    // operation reads ALPHAARG0.
    let mut writes = color.to_vec();
    writes[1].2 = D3DTA_DIFFUSE | D3DTA_ALPHAREPLICATE | D3DTA_COMPLEMENT;
    writes.extend([
        (0, D3DTSS_ALPHAOP, D3DTOP_MULTIPLYADD),
        (0, D3DTSS_ALPHAARG0, D3DTA_SPECULAR),
        (0, D3DTSS_ALPHAARG1, D3DTA_TEXTURE),
        (0, D3DTSS_ALPHAARG2, D3DTA_DIFFUSE),
    ]);
    let (_, msl) = ps_from_stage_states(&writes, 1);
    assert!(
        msl.contains(
            "    current = float4((saturate(t0 * ps_c[0] + (1.0 - in.color0.aaaa))).rgb, \
             (saturate(t0 * in.color0 + in.color1)).a);"
        ),
        "{msl}"
    );
}

#[test]
fn lerp_interpolates_from_arg2_to_arg1_by_arg0() {
    use mtld3d_types::{
        D3DTA_TFACTOR, D3DTOP_LERP, D3DTSS_ALPHAARG0, D3DTSS_ALPHAARG1, D3DTSS_ALPHAARG2,
        D3DTSS_ALPHAOP, D3DTSS_COLORARG0, D3DTSS_COLORARG1, D3DTSS_COLORARG2, D3DTSS_COLOROP,
    };
    let (_, msl) = ps_from_stage_states(
        &[
            (0, D3DTSS_COLOROP, D3DTOP_LERP),
            (0, D3DTSS_COLORARG0, D3DTA_DIFFUSE),
            (0, D3DTSS_COLORARG1, D3DTA_TEXTURE),
            (0, D3DTSS_COLORARG2, D3DTA_TFACTOR),
            (0, D3DTSS_ALPHAOP, D3DTOP_LERP),
            (0, D3DTSS_ALPHAARG0, D3DTA_TFACTOR),
            (0, D3DTSS_ALPHAARG1, D3DTA_TEXTURE),
            (0, D3DTSS_ALPHAARG2, D3DTA_DIFFUSE),
        ],
        1,
    );
    // Per channel, unclamped: ARG0 weighs ARG1 and its complement ARG2.
    assert!(
        msl.contains(
            "    current = float4(((in.color0 * t0 + (1.0 - in.color0) * ps_c[0])).rgb, \
             ((ps_c[0] * t0 + (1.0 - ps_c[0]) * in.color0)).a);"
        ),
        "{msl}"
    );
}

#[test]
fn an_arg0_reading_temp_alone_keeps_the_temp_stage_and_its_sample() {
    use mtld3d_types::{
        D3DTA_TEMP, D3DTOP_MULTIPLYADD, D3DTSS_COLORARG0, D3DTSS_COLORARG1, D3DTSS_COLORARG2,
        D3DTSS_COLOROP, D3DTSS_RESULTARG, D3DTSS_TEXCOORDINDEX,
    };
    // Four textured stages: stage 1 writes TEMP, and stage 3's ARG0 is the
    // only reader of it.
    let mut writes = Vec::new();
    for stage in 0..4 {
        writes.push((stage, D3DTSS_TEXCOORDINDEX, 0));
    }
    writes.extend([
        (0, D3DTSS_COLOROP, D3DTOP_SELECTARG1),
        (0, D3DTSS_COLORARG1, D3DTA_TEXTURE),
        (1, D3DTSS_COLOROP, D3DTOP_MODULATE),
        (1, D3DTSS_COLORARG1, D3DTA_CURRENT),
        (1, D3DTSS_COLORARG2, D3DTA_TEXTURE),
        (1, D3DTSS_RESULTARG, D3DTA_TEMP),
        (2, D3DTSS_COLOROP, D3DTOP_SELECTARG1),
        (2, D3DTSS_COLORARG1, D3DTA_TEXTURE),
        (3, D3DTSS_COLOROP, D3DTOP_MULTIPLYADD),
        (3, D3DTSS_COLORARG0, D3DTA_TEMP),
        (3, D3DTSS_COLORARG1, D3DTA_CURRENT),
        (3, D3DTSS_COLORARG2, D3DTA_TEXTURE),
    ]);
    let (_, msl) = ps_from_stage_states(&writes, 0b1111);
    for line in [
        "    float4 temp = float4(0.0);",
        "    float4 t1 = s1.sample(samp1, in.texcoord1.xy);",
        "    temp = float4(((current * t1)).rgb, (temp).a);",
        "    current = float4((saturate(current * t3 + temp)).rgb, (current).a);",
    ] {
        assert!(msl.contains(line), "`{line}` missing:\n{msl}");
    }
}

#[test]
fn arg0_sources_select_like_the_other_arguments() {
    use mtld3d_types::{
        D3DTA_CONSTANT, D3DTA_TFACTOR, D3DTOP_LERP, D3DTOP_MULTIPLYADD, D3DTSS_ALPHAARG0,
        D3DTSS_ALPHAARG1, D3DTSS_ALPHAOP, D3DTSS_COLORARG0, D3DTSS_COLORARG1, D3DTSS_COLORARG2,
        D3DTSS_COLOROP,
    };
    let stage = |arg0: u32| {
        [
            (0, D3DTSS_COLOROP, D3DTOP_MULTIPLYADD),
            (0, D3DTSS_COLORARG0, arg0),
            (0, D3DTSS_COLORARG1, D3DTA_DIFFUSE),
            (0, D3DTSS_COLORARG2, D3DTA_CURRENT),
            (0, D3DTSS_ALPHAARG1, D3DTA_DIFFUSE),
        ]
    };
    // An ARG0 naming a missing texture makes the stage select CURRENT, as
    // ARG1 and ARG2 do.
    let (_, msl) = ps_from_stage_states(&stage(D3DTA_TEXTURE), 0);
    assert!(
        msl.contains("    current = float4((current).rgb, (in.color0).a);"),
        "{msl}"
    );
    // A constant or texture-factor ARG0 binds the row it reads.
    let (key, msl) = ps_from_stage_states(&stage(D3DTA_CONSTANT), 0);
    assert_eq!(key.constant_rows(), 2, "{msl}");
    assert!(msl.contains("in.color0 * current + ps_c[1])"), "{msl}");
    let (key, _) = ps_from_stage_states(&stage(D3DTA_TFACTOR), 0);
    assert_eq!(key.constant_rows(), 1);
    let mut alpha = stage(D3DTA_DIFFUSE).to_vec();
    alpha.extend([
        (0, D3DTSS_ALPHAOP, D3DTOP_LERP),
        (0, D3DTSS_ALPHAARG0, D3DTA_CONSTANT),
    ]);
    let (key, _) = ps_from_stage_states(&alpha, 0);
    assert_eq!(key.constant_rows(), 2);
}

#[test]
fn stages_without_a_three_argument_operation_ignore_arg0() {
    use mtld3d_types::{
        D3DTA_COMPLEMENT, D3DTA_TEMP, D3DTA_TFACTOR, D3DTOP_DOTPRODUCT3, D3DTSS_ALPHAARG0,
        D3DTSS_ALPHAOP, D3DTSS_COLORARG0, D3DTSS_COLOROP,
    };
    // Every other operation keys and emits as it does with ARG0 at its
    // default, whatever ARG0 holds: a TEMP there neither declares the
    // register nor changes a byte of the key.
    for op in D3DTOP_SELECTARG1..=D3DTOP_DOTPRODUCT3 {
        for bound in [0, 0b11] {
            let base = [
                (0, D3DTSS_COLOROP, op),
                (0, D3DTSS_ALPHAOP, op),
                (1, D3DTSS_COLOROP, D3DTOP_MODULATE),
            ];
            let (key, msl) = ps_from_stage_states(&base, bound);
            let mut writes = base.to_vec();
            for stage in 0..2 {
                writes.extend([
                    (stage, D3DTSS_COLORARG0, D3DTA_TEMP | D3DTA_COMPLEMENT),
                    (stage, D3DTSS_ALPHAARG0, D3DTA_TFACTOR),
                ]);
            }
            let (written, written_msl) = ps_from_stage_states(&writes, bound);
            assert_eq!(key, written, "op {op}, textures {bound:#b}");
            assert_eq!(msl, written_msl, "op {op}, textures {bound:#b}");
            assert!(!written_msl.contains("temp"), "op {op}:\n{written_msl}");
        }
    }
}

#[test]
fn an_arg0_naming_the_texture_alone_samples_the_bound_stage() {
    use mtld3d_types::{
        D3DTOP_MULTIPLYADD, D3DTSS_ALPHAARG1, D3DTSS_COLORARG0, D3DTSS_COLORARG1, D3DTSS_COLORARG2,
        D3DTSS_COLOROP,
    };
    // Neither ARG1, ARG2 nor the alpha operation names the texture, so ARG0
    // is the only reader of `t0`.
    let (_, msl) = ps_from_stage_states(
        &[
            (0, D3DTSS_COLOROP, D3DTOP_MULTIPLYADD),
            (0, D3DTSS_COLORARG0, D3DTA_TEXTURE),
            (0, D3DTSS_COLORARG1, D3DTA_DIFFUSE),
            (0, D3DTSS_COLORARG2, D3DTA_CURRENT),
            (0, D3DTSS_ALPHAARG1, D3DTA_DIFFUSE),
        ],
        1,
    );
    for line in [
        "    float4 t0 = s0.sample(samp0, in.texcoord0.xy);",
        "    current = float4((saturate(in.color0 * current + t0)).rgb, (in.color0).a);",
    ] {
        assert!(msl.contains(line), "`{line}` missing:\n{msl}");
    }
}

#[test]
fn arg0_keys_per_channel_for_the_channel_whose_operation_reads_it() {
    use mtld3d_types::{
        D3DTA_TFACTOR, D3DTOP_MULTIPLYADD, D3DTSS_ALPHAARG0, D3DTSS_ALPHAOP, D3DTSS_COLORARG0,
        D3DTSS_COLOROP,
    };
    let written = |color_op: u32, alpha_op: u32| {
        ps_from_stage_states(
            &[
                (0, D3DTSS_COLOROP, color_op),
                (0, D3DTSS_COLORARG0, D3DTA_TFACTOR),
                (0, D3DTSS_ALPHAOP, alpha_op),
                (0, D3DTSS_ALPHAARG0, D3DTA_TEXTURE),
            ],
            1,
        )
        .0
        .stages[0]
    };
    let color = written(D3DTOP_MULTIPLYADD, D3DTOP_MODULATE);
    assert_eq!(color.color_arg0(), narrow(D3DTA_TFACTOR));
    assert_eq!(color.alpha_arg0(), 0, "MODULATE alpha keys no ARG0");
    let alpha = written(D3DTOP_MODULATE, D3DTOP_MULTIPLYADD);
    assert_eq!(alpha.color_arg0(), 0, "MODULATE colour keys no ARG0");
    assert_eq!(alpha.alpha_arg0(), narrow(D3DTA_TEXTURE));
}

/// Every narrowed `D3DTA_*` argument: each source with each modifier pair.
fn every_narrowed_argument() -> Vec<u8> {
    use mtld3d_types::{D3DTA_COMPLEMENT, D3DTA_CONSTANT};
    (0..=D3DTA_CONSTANT)
        .flat_map(|source| {
            [
                0,
                D3DTA_COMPLEMENT,
                D3DTA_ALPHAREPLICATE,
                D3DTA_COMPLEMENT | D3DTA_ALPHAREPLICATE,
            ]
            .map(|modifiers| narrow(source | modifiers))
        })
        .collect()
}

#[test]
fn a_stage_that_reads_no_arg0_keys_the_seven_bytes_it_keyed_before() {
    use mtld3d_types::{
        D3DTOP_LERP, D3DTSS_ALPHAARG0, D3DTSS_ALPHAOP, D3DTSS_COLORARG0, D3DTSS_COLORARG2,
        D3DTSS_COLOROP,
    };
    assert_eq!(size_of::<FfStage>(), 7);
    assert_eq!(size_of::<FfPsKey>(), 58);
    // The stage key built with no ARG0 state at all.
    let expected = |op: u32| {
        ps_from_stage_states(
            &[
                (0, D3DTSS_COLOROP, op),
                (0, D3DTSS_COLORARG2, D3DTA_CURRENT | D3DTA_ALPHAREPLICATE),
                (0, D3DTSS_ALPHAOP, op),
            ],
            1,
        )
        .0
        .stages[0]
    };
    // MODULATE of the default TEXTURE and the written CURRENT | ALPHAREPLICATE,
    // its alpha MODULATE of the default TEXTURE and CURRENT, on a sampled stage.
    assert_eq!(
        expected(D3DTOP_MODULATE),
        FfStage {
            color_op: 4,
            color_arg1: 0x02,
            color_arg2: 0x21,
            alpha_op: 4,
            alpha_arg1: 0x02,
            alpha_arg2: 0x01,
            flags: FfStageFlags::HAS_TEXTURE,
        }
    );
    for op in (D3DTOP_SELECTARG1..=D3DTOP_LERP).filter(|&op| !super::op_reads_arg0(op)) {
        let expected_stage = expected(op);
        assert_eq!(expected_stage.color_arg0(), 0, "op {op}");
        assert_eq!(expected_stage.alpha_arg0(), 0, "op {op}");
        for arg0 in every_narrowed_argument() {
            let (key, _) = ps_from_stage_states(
                &[
                    (0, D3DTSS_COLOROP, op),
                    (0, D3DTSS_COLORARG2, D3DTA_CURRENT | D3DTA_ALPHAREPLICATE),
                    (0, D3DTSS_COLORARG0, u32::from(arg0)),
                    (0, D3DTSS_ALPHAOP, op),
                    (0, D3DTSS_ALPHAARG0, u32::from(arg0)),
                ],
                1,
            );
            assert_eq!(key.stages[0], expected_stage, "op {op}, ARG0 {arg0:#x}");
        }
    }
}

#[test]
fn packed_arg0_round_trips_every_narrowed_argument() {
    use mtld3d_types::{D3DTA_COMPLEMENT, D3DTA_TEMP, D3DTOP_LERP, D3DTOP_MULTIPLYADD};
    for color in every_narrowed_argument() {
        for alpha in every_narrowed_argument() {
            for (arg2, flags) in [
                (0, FfStageFlags::empty()),
                (
                    narrow(D3DTA_TEMP | D3DTA_COMPLEMENT | D3DTA_ALPHAREPLICATE),
                    FfStageFlags::HAS_TEXTURE | FfStageFlags::RESULT_TEMP,
                ),
            ] {
                let mut stage = FfStage {
                    color_op: narrow(D3DTOP_MULTIPLYADD),
                    color_arg2: arg2,
                    alpha_op: narrow(D3DTOP_LERP),
                    alpha_arg2: arg2,
                    flags,
                    ..FfStage::default()
                };
                stage.set_color_arg0(color);
                stage.set_alpha_arg0(alpha);
                let what = format!("ARG0 {color:#x}/{alpha:#x}, ARG2 {arg2:#x}");
                assert_eq!(stage.color_arg0(), color, "{what}");
                assert_eq!(stage.alpha_arg0(), alpha, "{what}");
                assert_eq!(stage.color_args(), [color, 0, arg2], "{what}");
                assert_eq!(stage.alpha_args(), [alpha, 0, arg2], "{what}");
                assert_eq!(
                    stage.flags & (FfStageFlags::HAS_TEXTURE | FfStageFlags::RESULT_TEMP),
                    flags,
                    "{what}"
                );
                assert!(FfStageFlags::is_canonical(stage.flags.bits()), "{what}");
                // Packing again over a packed stage replaces, never merges, and
                // packing zero leaves the bytes as they were before.
                stage.set_color_arg0(0);
                stage.set_alpha_arg0(0);
                assert_eq!(stage.color_arg2, arg2, "{what}");
                assert_eq!(stage.alpha_arg2, arg2, "{what}");
                assert_eq!(stage.flags, flags, "{what}");
            }
        }
    }
}
