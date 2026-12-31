//! Unit tests for the Fixed-Function pipeline state stored on `DeviceInner`.
//!
//! Pins the light, texture-transform and bump-stage masks the setters maintain (and that a
//! state-block restore must rebuild), the FF shader keys derived from render state (fog source,
//! local viewer, texcoord routing past a disabled color op, vertex blend), sparse lights
//! compacting into dense eye-space shader slots, the const-row extent checked against the
//! `vs_c` rows the emitter reads, `inverse` round-tripping affine matrices while rejecting
//! singular ones, and the texture-stage-state warn latch firing per stage for unconsumed slots
//! and never for the bump-environment slots, which route to the bump uniform alone, and the
//! unimplemented texture-operation warning firing at the write, once per slot, while a value
//! outside the `D3DTOP_*` space reads as the stage default instead, the draw-time narrowing of
//! stage arguments and result registers reading the stage default with one warning per stage
//! and state, the world-matrix palette sized from the blend mode with every unset matrix
//! carried as identity, the FF VS source fingerprint moving on every light enable and light
//! type change while holding across every matrix, material and light-parameter write, none of
//! which moves the FF VS key or row count, and out-of-table texture-stage-state stages and
//! types clamping to the last stage and to `D3DTSS_CONSTANT`.

use std::sync::Mutex;

use mtld3d_types::{
    D3DCMP_ALWAYS, D3DCMP_GREATER, D3DCMP_GREATEREQUAL, D3DCMP_NEVER, D3DFOG_EXP, D3DFOG_EXP2,
    D3DFOG_LINEAR, D3DMATRIX, D3DRS_ALPHAFUNC, D3DRS_ALPHATESTENABLE, D3DRS_DEPTHBIAS,
    D3DRS_FOGCOLOR, D3DRS_FOGDENSITY, D3DRS_FOGENABLE, D3DRS_FOGEND, D3DRS_FOGSTART,
    D3DRS_FOGTABLEMODE, D3DRS_FOGVERTEXMODE, D3DRS_TEXTUREFACTOR, D3DTA_TEXTURE, D3DTOP_BUMPENVMAP,
    D3DTOP_BUMPENVMAPLUMINANCE, D3DTOP_LERP, D3DTOP_MODULATE, D3DTOP_MULTIPLYADD,
    D3DTOP_PREMODULATE, D3DTSS_ALPHAARG0, D3DTSS_ALPHAOP, D3DTSS_BUMPENVLOFFSET,
    D3DTSS_BUMPENVLSCALE, D3DTSS_BUMPENVMAT00, D3DTSS_BUMPENVMAT01, D3DTSS_BUMPENVMAT10,
    D3DTSS_BUMPENVMAT11, D3DTSS_COLORARG0, D3DTSS_COLOROP, D3DTSS_CONSTANT, D3DTSS_TEXCOORDINDEX,
    D3DTSS_TEXTURETRANSFORMFLAGS, D3DTSS8_ADDRESSU, RENDER_STATE_COUNT, render_state_defaults,
};
use rustc_hash::{FxHashMap, FxHashSet};

use super::{
    FfState, FfVsLayout, LAST_TEXTURE_STAGE, TssWriteFeeds, VariantFlags, VariantKey,
    build_fog_color_bytes, clamp_texture_stage_state, stage_enum_value,
    texture_stage_state_in_table, tss_write_feeds,
};
use crate::{
    convert::FfVsLayoutFlags,
    dxso::{FfPsKey, FfStage, FfVsKey, MAX_LINKED_INPUTS, ProgramReads, emit_ps_ff, emit_vs_ff},
};

fn rs() -> [u32; RENDER_STATE_COUNT] {
    render_state_defaults()
}

#[test]
fn build_ps_constants_is_tfactor_only() {
    let mut states = rs();
    states[D3DRS_TEXTUREFACTOR as usize] = 0xFF80_4020;
    let bytes = FfState::new().build_ps_constants(&states);
    assert_eq!(bytes.len(), 16, "ps_c now only carries texture factor");
    // First float4 decodes back to texture factor (RGBA float).
    let r = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let g = f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let b = f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let a = f32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    // 0xFF80_4020 = ARGB(255,128,64,32).
    assert!((r - 128.0 / 255.0).abs() < 1e-4);
    assert!((g - 64.0 / 255.0).abs() < 1e-4);
    assert!((b - 32.0 / 255.0).abs() < 1e-4);
    assert!((a - 1.0).abs() < 1e-4);
}

#[test]
fn fog_color_bytes_empty_when_fog_off() {
    let mut states = rs();
    states[D3DRS_FOGCOLOR as usize] = 0xFFFF_00FF;
    let variant = VariantKey::default();
    assert_eq!(variant.fog_mode, 0);
    assert_eq!(build_fog_color_bytes(&states, variant).1, 0);
}

#[test]
fn projection_is_ortho_treats_negative_zero_as_zero() {
    use mtld3d_types::{D3DMATRIX, D3DTS_PROJECTION};
    let mut ff = FfState::new();
    // Identity's 4th column is (0,0,0,1) → orthographic.
    assert!(ff.projection_is_ortho());
    // A negative-zero in the column must still count as zero.
    let mut proj = D3DMATRIX::IDENTITY;
    proj.m[3] = -0.0;
    proj.m[7] = -0.0;
    proj.m[11] = -0.0;
    ff.set_transform(D3DTS_PROJECTION, &proj);
    assert!(
        ff.projection_is_ortho(),
        "-0.0 in the projection's 4th column must count as 0"
    );
    // A genuine perspective column is not orthographic.
    proj.m[11] = 0.5;
    ff.set_transform(D3DTS_PROJECTION, &proj);
    assert!(!ff.projection_is_ortho());
}

#[test]
fn table_fog_wins_over_vertex_mode_and_keys_source_on_projection() {
    let mut states = rs();
    states[D3DRS_FOGENABLE as usize] = 1;
    states[D3DRS_FOGVERTEXMODE as usize] = D3DFOG_EXP;
    states[D3DRS_FOGTABLEMODE as usize] = D3DFOG_LINEAR;

    // Identity projection (4th column (0,0,0,1)) = orthographic → Z source.
    let mut ff = FfState::new();
    let variant = ff.variant_key(&states, false, true);
    assert_eq!(variant.fog_mode, 0, "table fog must zero the vertex mode");
    assert_eq!(variant.fog_table_mode, 3);
    assert!(
        !variant.flags.contains(VariantFlags::FOG_SOURCE_W),
        "ortho projection → Z source"
    );

    // Perspective-marked projection (_44 != 1) → W source.
    let mut proj = D3DMATRIX::IDENTITY;
    proj.m[15] = 1.01;
    ff.set_transform(mtld3d_types::D3DTS_PROJECTION, &proj);
    let variant = ff.variant_key(&states, false, true);
    assert!(
        variant.flags.contains(VariantFlags::FOG_SOURCE_W),
        "non-ortho projection → W source"
    );

    // Table fog applies on the RHW path too.
    let variant = ff.variant_key(&states, true, true);
    assert_eq!(variant.fog_table_mode, 3);
    assert_eq!(variant.fog_mode, 0);

    // Vertex fog only: no table mode, no source bit churn from the
    // (still perspective) projection.
    states[D3DRS_FOGTABLEMODE as usize] = 0;
    let variant = ff.variant_key(&states, false, true);
    assert_eq!(variant.fog_mode, 1);
    assert_eq!(variant.fog_table_mode, 0);
    assert!(!variant.flags.contains(VariantFlags::FOG_SOURCE_W));
}

/// The variant `ff` builds for `states`, narrowed as the encoder narrows a fixed-function one.
fn narrowed_variant(ff: &FfState, states: &[u32; RENDER_STATE_COUNT]) -> VariantKey {
    ProgramReads::fixed_function(0, false).narrow_ps_variant(ff.variant_key(states, false, true))
}

#[test]
fn every_vertex_fog_mode_keys_the_pixel_variant_alike() {
    let mut states = rs();
    states[D3DRS_FOGENABLE as usize] = 1;
    let ff = FfState::new();
    for mode in [D3DFOG_EXP, D3DFOG_EXP2, D3DFOG_LINEAR] {
        states[D3DRS_FOGVERTEXMODE as usize] = mode;
        assert_eq!(
            ff.variant_key(&states, false, true).fog_mode,
            u8::try_from(mode).expect("a fog mode fits u8"),
            "the API thread keys the formula as set"
        );
        let variant = narrowed_variant(&ff, &states);
        assert_eq!(variant.fog_mode, 1, "vertex fog mode {mode}");
    }
}

#[test]
fn an_alpha_test_that_passes_everything_keys_as_no_test() {
    let mut states = rs();
    states[D3DRS_ALPHATESTENABLE as usize] = 1;
    let ff = FfState::new();
    for (func, keyed) in [
        (D3DCMP_NEVER, 1),
        (D3DCMP_GREATER, 5),
        (D3DCMP_GREATEREQUAL, 7),
        (D3DCMP_ALWAYS, 0),
    ] {
        states[D3DRS_ALPHAFUNC as usize] = func;
        assert_eq!(
            narrowed_variant(&ff, &states).alpha_func,
            keyed,
            "D3DRS_ALPHAFUNC {func}"
        );
    }
}

/// `restore_filtered` writes back only the FF state owned by the block type.
///
/// Transforms + material are `All`-only, lights are vertex-pipeline, and
/// texture-stage states split per index. `All` restores every category.
#[test]
fn restore_filtered_respects_block_type() {
    use mtld3d_types::{
        D3DLIGHT_DIRECTIONAL, D3DLIGHT9, D3DMATERIAL9, D3DMATRIX, D3DTOP_DISABLE, D3DTOP_MODULATE,
        D3DTS_VIEW, D3DTSS_TEXCOORDINDEX, StateBlockType,
    };

    use super::FfStateSnapshot;

    const COLOROP: usize = D3DTSS_COLOROP as usize;
    const TCI: usize = D3DTSS_TEXCOORDINDEX as usize;

    // One distinctive value per category.
    let mut src = FfState::new();
    src.set_light(
        0,
        &D3DLIGHT9 {
            type_: D3DLIGHT_DIRECTIONAL,
            range: 42.0,
            ..Default::default()
        },
    );
    src.set_light_enabled(0, true);
    let mut view = D3DMATRIX::IDENTITY;
    view.m[0] = 7.0;
    src.set_transform(D3DTS_VIEW, &view);
    src.set_material(&D3DMATERIAL9 {
        power: 13.0,
        ..Default::default()
    });
    src.set_texture_stage_state(0, COLOROP, D3DTOP_DISABLE); // pixel-only TSS
    src.set_texture_stage_state(0, TCI, 5); // vertex + pixel TSS
    let snap = FfStateSnapshot::from(&src);

    // VERTEXSTATE: lights + vertex TSS restored; transforms/material/pixel TSS untouched.
    let mut v = FfState::new();
    snap.restore_filtered(&mut v, StateBlockType::Vertex);
    assert_eq!(
        v.light(0).range.to_bits(),
        42.0_f32.to_bits(),
        "vertex restores lights"
    );
    assert!(v.light_enabled(0), "vertex restores light-enable");
    assert_eq!(
        v.transform(D3DTS_VIEW).unwrap().m[0].to_bits(),
        1.0_f32.to_bits(),
        "vertex leaves transforms at default"
    );
    assert_eq!(
        v.material().power.to_bits(),
        0.0_f32.to_bits(),
        "vertex leaves material"
    );
    assert_eq!(
        v.texture_stage_state(0, COLOROP),
        D3DTOP_MODULATE,
        "vertex leaves pixel-only TSS at stage-0 default"
    );
    assert_eq!(
        v.texture_stage_state(0, TCI),
        5,
        "vertex restores texcoord index"
    );

    // PIXELSTATE: pixel TSS restored; lights/transforms untouched.
    let mut p = FfState::new();
    snap.restore_filtered(&mut p, StateBlockType::Pixel);
    assert_eq!(
        p.light(0).range.to_bits(),
        0.0_f32.to_bits(),
        "pixel leaves lights"
    );
    assert!(!p.light_enabled(0), "pixel leaves light-enable");
    assert_eq!(
        p.texture_stage_state(0, COLOROP),
        D3DTOP_DISABLE,
        "pixel restores color op"
    );
    assert_eq!(
        p.texture_stage_state(0, TCI),
        5,
        "pixel restores texcoord index"
    );

    // ALL: everything restored.
    let mut a = FfState::new();
    snap.restore_filtered(&mut a, StateBlockType::All);
    assert_eq!(a.light(0).range.to_bits(), 42.0_f32.to_bits());
    assert_eq!(
        a.transform(D3DTS_VIEW).unwrap().m[0].to_bits(),
        7.0_f32.to_bits()
    );
    assert_eq!(a.material().power.to_bits(), 13.0_f32.to_bits());
    assert_eq!(a.texture_stage_state(0, COLOROP), D3DTOP_DISABLE);
    assert_eq!(
        a.texture_stage_state(0, TCI),
        5,
        "all restores texcoord index"
    );
}

/// `build_vs_key` carries the whole texgen byte of `D3DTSS_TEXCOORDINDEX` into the key.
///
/// The sphere-map mode is bit 18 of the state, above the two bits the three
/// camera-space modes use, so a mask narrower than the byte would turn it
/// into passthru.
#[test]
fn spheremap_texgen_mode_reaches_the_vs_key() {
    let mut ff = FfState::new();
    ff.set_texture_stage_state(0, D3DTSS_TEXCOORDINDEX as usize, 0x0004_0001);
    let layout = FfVsLayout {
        flags: FfVsLayoutFlags::HAS_NORMAL,
        tex_coord_count: 1,
        tex_coord_dims: [0; 8],
        declared_weights_count: 0,
    };
    let key = ff.build_vs_key(&rs(), layout, 0b0000_0001, [0; 8]);
    assert_eq!(key.tci_mode(0), 4);
    assert_eq!(key.tci_set(0), 1);
}

/// `build_vs_key` must populate the `tci` coordinate sets for every stage the VB layout declares.
///
/// This holds for every stage the layout declares an attribute for, even
/// when the FF PS color-blend chain terminates earlier via
/// `D3DTSS_COLOROP == D3DTOP_DISABLE`.
///
/// A programmable PS bound over FF VS commonly samples several textures
/// while the captured FF state leaves stage 1+'s `COLOROP` at its default
/// `DISABLE` (the game doesn't enable FF blending when a programmable PS
/// is bound). Stopping TCI decode at the first `COLOROP_DISABLE` would
/// leave the sets of stages 1.. at their `[0; 8]` init, routing every
/// VS texcoord output onto `v4`; the PS would then sample every texture
/// at `v4`'s coord set instead of the distinct sets each stage expects,
/// collapsing the intended multi-texture result.
#[test]
fn tci_indices_preserved_past_colorop_disable_terminator() {
    let mut ff = FfState::new();
    // Make stage 0 default-enabled (COLOROP=MODULATE) but leave stages
    // 1+ at their default `COLOROP_DISABLE` — exactly the shape a
    // programmable-PS draw with FF VS produces. Without the fix the
    // loop breaks at stage 1 before reading its TEXCOORDINDEX.
    assert_eq!(
        ff.texture_stage_state(0, D3DTSS_COLOROP as usize),
        D3DTOP_MODULATE,
        "stage 0 default COLOROP must be MODULATE"
    );
    ff.set_texture_stage_state(1, D3DTSS_COLOROP as usize, 1 /* D3DTOP_DISABLE */);

    let layout = FfVsLayout {
        flags: FfVsLayoutFlags::HAS_COLOR0,
        tex_coord_count: 3,
        tex_coord_dims: [2, 2, 2, 0, 0, 0, 0, 0],
        declared_weights_count: 0,
    };
    // bound_texture_mask = stages 0/1/2 all have textures bound.
    let key = ff
        .build_vs_key(&rs(), layout, 0b0000_0111, [0; 8])
        .canonical();

    // D3D9 spec default for `D3DTSS_TEXCOORDINDEX` is the stage index.
    // The fix preserves that for stages past the FF PS chain
    // terminator; the broken behaviour collapsed them all to 0.
    assert_eq!(
        [key.tci_set(0), key.tci_set(1), key.tci_set(2)],
        [0u8, 1, 2],
        "the sets of stages 1..3 must stay populated; collapsing them to 0 \
         would route every FF VS texcoord output onto v4",
    );
    assert_eq!(
        key.tex_coord_count, 3,
        "VS still emits 3 texcoord outputs driven by VB layout"
    );
}

/// A stage past the first `COLOROP_DISABLE` gets a texcoord output when its TCI has a coordinate.
///
/// A programmable PS bound over the FF VS samples the stages it names, and
/// the FF stages stay on their default `DISABLE`, so the count of emitted
/// coordinates follows `D3DTSS_TEXCOORDINDEX` alone: a stage routed to a set
/// the stream carries or generating one counts, a stage routed to a set the
/// stream lacks does not.
#[test]
fn tex_coord_count_covers_routed_and_generated_stages_past_colorop_disable() {
    use mtld3d_types::{
        D3DTOP_DISABLE, D3DTSS_TCI_CAMERASPACENORMAL, D3DTSS_TCI_CAMERASPACEPOSITION,
    };
    let one_set = |flags| FfVsLayout {
        flags,
        tex_coord_count: 1,
        tex_coord_dims: [2, 0, 0, 0, 0, 0, 0, 0],
        declared_weights_count: 0,
    };
    let count = |tci: &[(usize, u32)], layout: FfVsLayout| {
        let mut ff = FfState::new();
        for &(stage, value) in tci {
            ff.set_texture_stage_state(stage, D3DTSS_TEXCOORDINDEX as usize, value);
        }
        assert_eq!(
            ff.texture_stage_state(1, D3DTSS_COLOROP as usize),
            D3DTOP_DISABLE,
            "stage 1 keeps its default DISABLE"
        );
        ff.build_vs_key(&rs(), layout, 0b0000_0011, [0; 8])
            .canonical()
            .tex_coord_count
    };
    let plain = one_set(FfVsLayoutFlags::empty());
    assert_eq!(
        count(&[], plain),
        1,
        "defaults route set i; only set 0 exists"
    );
    assert_eq!(count(&[(1, 0)], plain), 2, "stage 1 rerouted to set 0");
    assert_eq!(count(&[(3, 0)], plain), 4, "stage 3 rerouted to set 0");
    assert_eq!(
        count(&[(1, 2)], plain),
        1,
        "stage 1 routed to an absent set"
    );
    assert_eq!(
        count(&[(2, D3DTSS_TCI_CAMERASPACEPOSITION | 5)], plain),
        3,
        "position texgen needs no set"
    );
    assert_eq!(
        count(&[(1, D3DTSS_TCI_CAMERASPACENORMAL | 1)], plain),
        2,
        "normal texgen without a normal generates from a zero normal"
    );
    assert_eq!(
        count(
            &[(1, D3DTSS_TCI_CAMERASPACENORMAL | 1)],
            one_set(FfVsLayoutFlags::HAS_NORMAL)
        ),
        2,
        "normal texgen with a normal"
    );
    let rhw = one_set(FfVsLayoutFlags::HAS_RHW);
    assert_eq!(
        count(&[(1, D3DTSS_TCI_CAMERASPACEPOSITION | 1)], rhw),
        1,
        "pre-transformed texgen passes an absent set through"
    );
    assert_eq!(count(&[(1, D3DTSS_TCI_CAMERASPACEPOSITION)], rhw), 2);
}

/// `D3DRS_NORMALIZENORMALS` reaches the key for every draw that reads the eye normal.
///
/// Lighting reads it, and so does a texgen stage the VS emits that generates
/// from the normal, lit or not. A draw with neither, or without a vertex
/// normal, keeps the bit clear so the render state does not fork its shader.
#[test]
fn normalize_normals_flag_follows_every_eye_normal_reader() {
    use mtld3d_types::{
        D3DRS_LIGHTING, D3DRS_NORMALIZENORMALS, D3DTSS_TCI_CAMERASPACENORMAL,
        D3DTSS_TCI_CAMERASPACEPOSITION, D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR,
        D3DTSS_TCI_SPHEREMAP,
    };
    let layout = |flags| FfVsLayout {
        flags,
        tex_coord_count: 1,
        tex_coord_dims: [2, 0, 0, 0, 0, 0, 0, 0],
        declared_weights_count: 0,
    };
    let normal = layout(FfVsLayoutFlags::HAS_NORMAL);
    let flag = |lighting: u32, tci: u32, layout: FfVsLayout| {
        let mut ff = lit_state();
        ff.set_texture_stage_state(0, D3DTSS_TEXCOORDINDEX as usize, tci);
        let mut states = rs();
        states[D3DRS_LIGHTING as usize] = lighting;
        states[D3DRS_NORMALIZENORMALS as usize] = 1;
        ff.build_vs_key(&states, layout, 0b1, [0; 8])
            .canonical()
            .normalize_normals()
    };
    assert!(flag(1, 0, normal), "lit");
    assert!(!flag(0, 0, normal), "unlit passthru reads no normal");
    for tci in [
        D3DTSS_TCI_CAMERASPACENORMAL,
        D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR,
        D3DTSS_TCI_SPHEREMAP,
    ] {
        assert!(
            flag(0, tci, normal),
            "unlit texgen {tci:#x} reads the normal"
        );
    }
    assert!(
        !flag(0, D3DTSS_TCI_CAMERASPACEPOSITION, normal),
        "position texgen"
    );
    assert!(
        !flag(0, D3DTSS_TCI_SPHEREMAP, layout(FfVsLayoutFlags::empty())),
        "no vertex normal"
    );
}

#[test]
fn local_viewer_flag_canonicalizes_on_lighting_and_specular() {
    use mtld3d_types::{D3DRS_LIGHTING, D3DRS_LOCALVIEWER, D3DRS_SPECULARENABLE};
    let ff = lit_state();
    let layout = FfVsLayout {
        flags: FfVsLayoutFlags::HAS_NORMAL,
        tex_coord_count: 0,
        tex_coord_dims: [0; 8],
        declared_weights_count: 0,
    };

    // RS defaults: LIGHTING=1, LOCALVIEWER=1, SPECULARENABLE=0 — the
    // bit stays clear while no specular term reads V.
    let mut states = rs();
    let key = ff.build_vs_key(&states, layout, 0, [0; 8]).canonical();
    assert!(!key.local_viewer(), "no specular → no LOCAL_VIEWER bit");

    // Specular on + default LOCALVIEWER=1 → set.
    states[D3DRS_SPECULARENABLE as usize] = 1;
    let key = ff.build_vs_key(&states, layout, 0, [0; 8]).canonical();
    assert!(key.local_viewer(), "specular + RS default → set");

    // Explicit LOCALVIEWER=0 → infinite viewer.
    states[D3DRS_LOCALVIEWER as usize] = 0;
    let key = ff.build_vs_key(&states, layout, 0, [0; 8]).canonical();
    assert!(!key.local_viewer(), "RS off → infinite viewer");

    // Lighting off clears it even with specular + localviewer on.
    states[D3DRS_LOCALVIEWER as usize] = 1;
    states[D3DRS_LIGHTING as usize] = 0;
    let key = ff.build_vs_key(&states, layout, 0, [0; 8]).canonical();
    assert!(!key.local_viewer(), "unlit → no LOCAL_VIEWER bit");
}

/// `D3DRS_LOCALVIEWER` off keys the reflected view axis only where a stage reflects.
#[test]
fn a_far_reflection_keys_only_with_a_reflecting_stage() {
    use mtld3d_types::{
        D3DRS_LIGHTING, D3DRS_LOCALVIEWER, D3DTSS_TCI_CAMERASPACENORMAL,
        D3DTSS_TCI_CAMERASPACEPOSITION, D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR,
        D3DTSS_TCI_SPHEREMAP,
    };
    let flag = |tci: u32, viewer: u32, lighting: u32, flags: FfVsLayoutFlags| {
        let mut ff = lit_state();
        ff.set_texture_stage_state(0, D3DTSS_TEXCOORDINDEX as usize, tci);
        let mut states = rs();
        states[D3DRS_LOCALVIEWER as usize] = viewer;
        states[D3DRS_LIGHTING as usize] = lighting;
        let layout = FfVsLayout {
            flags,
            tex_coord_count: 1,
            tex_coord_dims: [2, 0, 0, 0, 0, 0, 0, 0],
            declared_weights_count: 0,
        };
        ff.build_vs_key(&states, layout, 0b1, [0; 8])
            .canonical()
            .far_reflection()
    };
    let normal = FfVsLayoutFlags::HAS_NORMAL;
    for tci in [D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR, D3DTSS_TCI_SPHEREMAP] {
        for lighting in [0, 1] {
            assert!(flag(tci, 0, lighting, normal), "{tci:#x}");
            assert!(!flag(tci, 1, lighting, normal), "{tci:#x}, local viewer");
        }
        assert!(flag(tci, 0, 0, FfVsLayoutFlags::empty()), "no normal");
        assert!(!flag(tci, 0, 0, FfVsLayoutFlags::HAS_RHW), "pretransformed");
    }
    for tci in [
        0,
        D3DTSS_TCI_CAMERASPACENORMAL,
        D3DTSS_TCI_CAMERASPACEPOSITION,
    ] {
        assert!(!flag(tci, 0, 0, normal), "{tci:#x} reflects nothing");
    }
}

/// The MSL of a reflection is the same with either viewer, and the default keys as before.
#[test]
fn a_far_reflection_leaves_the_msl_as_it_is() {
    let mut key = VsCase::new("far", vs_layout(FfVsLayoutFlags::HAS_NORMAL, &[2], 0))
        .stage(0, D3DTSS_TEXCOORDINDEX, mtld3d_types::D3DTSS_TCI_SPHEREMAP)
        .keys()
        .1;
    assert!(!key.far_reflection());
    let near = emit_vs(&key);
    key.flags.insert(super::FfVsFlags::FAR_REFLECTION);
    assert_eq!(emit_vs(&key), near);
}

#[test]
fn fog_color_bytes_two_rows_when_fog_on() {
    let mut states = rs();
    // D3DCOLOR 0xFF80_40C0 = ARGB(255, 128, 64, 192) → R=128/255, G=64/255, B=192/255, A=1.0
    states[D3DRS_FOGCOLOR as usize] = 0xFF80_40C0;
    states[D3DRS_FOGSTART as usize] = 0.5f32.to_bits();
    states[D3DRS_FOGEND as usize] = 10.0f32.to_bits();
    states[D3DRS_FOGDENSITY as usize] = 2.0f32.to_bits();
    states[D3DRS_DEPTHBIAS as usize] = 0.1f32.to_bits();
    let variant = VariantKey {
        fog_mode: 3,
        ..Default::default()
    };
    let (bytes, len) = build_fog_color_bytes(&states, variant);
    assert_eq!(len, 32);
    let comp = |i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    let (r, g, b, a) = (comp(0), comp(1), comp(2), comp(3));
    assert!((r - 128.0 / 255.0).abs() < 1e-4, "r = {r}");
    assert!((g - 64.0 / 255.0).abs() < 1e-4, "g = {g}");
    assert!((b - 192.0 / 255.0).abs() < 1e-4, "b = {b}");
    assert!((a - 1.0).abs() < 1e-4, "a = {a}");
    // Row 1: (start, end, density, depth-bias), raw f32 bit copies.
    assert_eq!((comp(4), comp(5), comp(6), comp(7)), (0.5, 10.0, 2.0, 0.1));
}

#[test]
fn tss_warn_latch_is_per_stage() {
    // Slot 13 names no D3D9 texture-stage state (it is D3D8's ADDRESSU, which
    // the D3D8 frontend routes to a sampler state), so nothing consumes it
    // and a non-default write fires warn_tss_non_default_once. Its default is
    // zero; write one to stages 0 and 1. A latch keyed only on `ty` would set
    // tss_warn_fired[ty] on stage 0 and silently swallow stage 1, so the
    // per-stage latch must fire for both.
    let slot = D3DTSS8_ADDRESSU as usize;
    let mut state = FfState::new();
    state.set_texture_stage_state(0, slot, 1);
    state.set_texture_stage_state(1, slot, 1);
    assert!(state.tss_warn_fired(0, slot));
    assert!(state.tss_warn_fired(1, slot));
}

#[test]
fn arg0_tss_writes_do_not_warn() {
    // `D3DTOP_MULTIPLYADD` and `D3DTOP_LERP` read ARG0, so a non-default
    // write to either ARG0 slot is consumed and must not fire the "written
    // but not consumed" latch, whichever operation the stage holds when it
    // is written.
    let mut state = FfState::new();
    for stage in 0..8 {
        for ty in [D3DTSS_COLORARG0, D3DTSS_ALPHAARG0] {
            state.set_texture_stage_state(stage, ty as usize, D3DTA_TEXTURE);
            assert!(
                !state.tss_warn_fired(stage, ty as usize),
                "D3DTSS_{ty} (stage {stage}) fired the not-consumed warn"
            );
        }
    }
}

#[test]
fn bump_env_tss_writes_do_not_warn() {
    // The bump-environment matrix and luminance slots feed the PS uniform
    // the SM1 bump instructions and the FF bump-environment stages read, so
    // a non-default write is consumed and must not fire the
    // "written but not consumed" latch on any stage.
    let slots = [
        D3DTSS_BUMPENVMAT00,
        D3DTSS_BUMPENVMAT01,
        D3DTSS_BUMPENVMAT10,
        D3DTSS_BUMPENVMAT11,
        D3DTSS_BUMPENVLSCALE,
        D3DTSS_BUMPENVLOFFSET,
    ];
    let mut state = FfState::new();
    for stage in 0..8 {
        for ty in slots {
            state.set_texture_stage_state(stage, ty as usize, 1.0f32.to_bits());
            assert!(
                !state.tss_warn_fired(stage, ty as usize),
                "D3DTSS_{ty} (stage {stage}) fired the not-consumed warn"
            );
        }
    }
}

#[test]
fn unimplemented_texture_op_write_warns_once_per_slot() {
    // The warning fires at the write, so a warm shader cache that never runs
    // the emitter still reports the operation. An implemented operation never
    // warns, and neither does the not-consumed latch, since both op slots are
    // consumed.
    let color = D3DTSS_COLOROP as usize;
    let alpha = D3DTSS_ALPHAOP as usize;
    let mut state = FfState::new();
    state.set_texture_stage_state(0, color, D3DTOP_MODULATE);
    assert!(!state.texture_op_warn_fired(color, D3DTOP_MODULATE));
    state.set_texture_stage_state(1, color, D3DTOP_PREMODULATE);
    assert!(state.texture_op_warn_fired(color, D3DTOP_PREMODULATE));
    assert!(!state.texture_op_warn_fired(alpha, D3DTOP_PREMODULATE));
    // The bump-environment and three-argument operations are implemented in
    // both slots.
    for op in [
        D3DTOP_BUMPENVMAP,
        D3DTOP_BUMPENVMAPLUMINANCE,
        D3DTOP_MULTIPLYADD,
        D3DTOP_LERP,
    ] {
        state.set_texture_stage_state(3, color, op);
        state.set_texture_stage_state(3, alpha, op);
        assert!(!state.texture_op_warn_fired(color, op));
        assert!(!state.texture_op_warn_fired(alpha, op));
    }
    state.set_texture_stage_state(2, alpha, D3DTOP_PREMODULATE);
    assert!(state.texture_op_warn_fired(alpha, D3DTOP_PREMODULATE));
    assert!(!state.tss_warn_fired(1, color));
    assert!(!state.tss_warn_fired(2, alpha));
}

#[test]
fn texture_op_outside_the_space_reads_the_stage_default() {
    // The emitter renders a value outside the `D3DTOP_*` space as it renders
    // an unimplemented operation, so the key builder reads the stage default
    // instead, and that read carries the warning. The write does not also
    // warn as an unimplemented operation.
    for op in [0, D3DTOP_LERP + 1] {
        let mut state = FfState::new();
        state.set_texture_stage_state(0, D3DTSS_COLOROP as usize, op);
        assert!(!state.texture_op_warn_fired(D3DTSS_COLOROP as usize, op));
        let key = state.build_ps_key(&rs(), 0);
        assert_eq!(u32::from(key.stages[0].color_op), D3DTOP_MODULATE);
    }
}

#[test]
fn bump_env_tss_writes_feed_only_the_bump_uniform() {
    // No FF key, variant or FF constant reads a bump-environment slot, so a
    // write to one routes to the bump-environment uniform alone, which the
    // SM1 bump instructions and the FF bump-environment stages read
    // (`FixedPsSource::uses_bump_env`). The neighbouring slots keep their
    // routing.
    for ty in [
        D3DTSS_BUMPENVMAT00,
        D3DTSS_BUMPENVMAT01,
        D3DTSS_BUMPENVMAT10,
        D3DTSS_BUMPENVMAT11,
        D3DTSS_BUMPENVLSCALE,
        D3DTSS_BUMPENVLOFFSET,
    ] {
        assert!(
            matches!(tss_write_feeds(ty), TssWriteFeeds::BumpEnv),
            "D3DTSS_{ty} does not route to the bump uniform alone"
        );
    }
    assert!(matches!(
        tss_write_feeds(D3DTSS_CONSTANT),
        TssWriteFeeds::StageConstant
    ));
    for ty in [
        D3DTSS_COLOROP,
        D3DTSS_TEXCOORDINDEX,
        D3DTSS_TEXTURETRANSFORMFLAGS,
        D3DTSS_COLORARG0,
    ] {
        assert!(
            matches!(tss_write_feeds(ty), TssWriteFeeds::FfPipeline),
            "D3DTSS_{ty} does not route to the FF pipeline"
        );
    }
}

#[test]
fn set_transform_world_matrix_index_routes_to_palette() {
    use mtld3d_types::{D3DMATRIX, D3DTS_WORLD};
    let mut state = FfState::new();
    // D3DTS_WORLD is palette[0] — must not bump high-water above 0.
    let m = D3DMATRIX::IDENTITY;
    assert!(state.set_transform(D3DTS_WORLD, &m));
    assert_eq!(state.world_palette_used(), 1);
    // D3DTS_WORLDMATRIX(5) = state 261 → palette[5].
    let mut m5 = D3DMATRIX::IDENTITY;
    m5.m[3] = 7.0; // distinguishable value in row 0 col 3
    assert!(state.set_transform(256 + 5, &m5));
    assert_eq!(state.world_palette_used(), 6, "high water 5 → used = 6");
    assert!((state.world_palette()[5].m[3] - 7.0).abs() < f32::EPSILON);
    // Slot 0 unchanged by the slot-5 write.
    assert!(state.world_palette()[0].m[3].abs() < f32::EPSILON);
}

#[test]
fn resolve_vertex_blend_count_normal_mode() {
    let layout_with_weights = FfVsLayout {
        flags: FfVsLayoutFlags::empty(),
        tex_coord_count: 0,
        tex_coord_dims: [0; 8],
        declared_weights_count: 3,
    };
    // D3DVBF_1WEIGHTS → 2 matrices; sequential mode.
    assert_eq!(
        super::resolve_vertex_blend_count(1, layout_with_weights, false),
        2
    );
    // D3DVBF_3WEIGHTS → 4 matrices.
    assert_eq!(
        super::resolve_vertex_blend_count(3, layout_with_weights, false),
        4
    );
    // D3DVBF_DISABLE → 0.
    assert_eq!(
        super::resolve_vertex_blend_count(0, layout_with_weights, false),
        0
    );
    // Tweening unsupported → 0.
    assert_eq!(
        super::resolve_vertex_blend_count(255, layout_with_weights, false),
        0
    );
}

#[test]
fn resolve_vertex_blend_count_indexed_only() {
    let layout_with_indices = FfVsLayout {
        flags: FfVsLayoutFlags::DECLARED_INDICES,
        tex_coord_count: 0,
        tex_coord_dims: [0; 8],
        declared_weights_count: 0,
    };
    // D3DVBF_0WEIGHTS + INDEXED → 1 matrix (single-bone indexed).
    assert_eq!(
        super::resolve_vertex_blend_count(256, layout_with_indices, true),
        1
    );
    // D3DVBF_0WEIGHTS without INDEXED → 0 (mode requires indices).
    assert_eq!(
        super::resolve_vertex_blend_count(256, layout_with_indices, false),
        0
    );
}

#[test]
fn set_light_sets_active_and_directional_masks() {
    use mtld3d_types::{D3DLIGHT_DIRECTIONAL, D3DLIGHT_POINT, D3DLIGHT9};
    let mut state = FfState::new();
    assert_eq!(state.light_active_mask(), 0);
    assert_eq!(state.light_directional_mask(), 0);

    let dir = D3DLIGHT9 {
        type_: D3DLIGHT_DIRECTIONAL,
        ..D3DLIGHT9::default()
    };
    state.set_light(3, &dir);
    state.set_light_enabled(3, true);
    assert_eq!(state.light_active_mask(), 1 << 3);
    assert_eq!(state.light_directional_mask(), 1 << 3);

    let pt = D3DLIGHT9 {
        type_: D3DLIGHT_POINT,
        ..D3DLIGHT9::default()
    };
    state.set_light(5, &pt);
    state.set_light_enabled(5, true);
    assert_eq!(state.light_active_mask(), (1 << 3) | (1 << 5));
    assert_eq!(
        state.light_directional_mask(),
        1 << 3,
        "POINT must not set dir bit"
    );
}

#[test]
fn set_light_with_type_zero_clears_set_bit() {
    use mtld3d_types::{D3DLIGHT_POINT, D3DLIGHT9};
    let mut state = FfState::new();
    let pt = D3DLIGHT9 {
        type_: D3DLIGHT_POINT,
        ..D3DLIGHT9::default()
    };
    state.set_light(2, &pt);
    state.set_light_enabled(2, true);
    assert_eq!(state.light_active_mask(), 1 << 2);

    // SetLight with Type=0 should drop the slot from the set mask, so
    // light_active_mask clears even though LightEnable(2, TRUE) remains.
    // (D3DLIGHT9::default() is DIRECTIONAL — construct Type=0 directly.)
    let zero = D3DLIGHT9 {
        type_: 0,
        ..D3DLIGHT9::default()
    };
    state.set_light(2, &zero);
    assert_eq!(state.light_active_mask(), 0);
}

#[test]
fn light_enable_toggles_active_mask_when_set_bit_present() {
    use mtld3d_types::{D3DLIGHT_DIRECTIONAL, D3DLIGHT9};
    let mut state = FfState::new();
    let dir = D3DLIGHT9 {
        type_: D3DLIGHT_DIRECTIONAL,
        ..D3DLIGHT9::default()
    };
    state.set_light(0, &dir);
    // Set but not enabled → not active.
    assert_eq!(state.light_active_mask(), 0);
    state.set_light_enabled(0, true);
    assert_eq!(state.light_active_mask(), 1);
    state.set_light_enabled(0, false);
    assert_eq!(state.light_active_mask(), 0);
    assert_eq!(
        state.light_directional_mask(),
        1,
        "dir bit persists across enable toggles"
    );
}

#[test]
fn set_light_maintains_spot_mask() {
    use mtld3d_types::{D3DLIGHT_POINT, D3DLIGHT_SPOT, D3DLIGHT9};
    let mut state = FfState::new();
    let spot = D3DLIGHT9 {
        type_: D3DLIGHT_SPOT,
        ..D3DLIGHT9::default()
    };
    state.set_light(1, &spot);
    state.set_light_enabled(1, true);
    assert_eq!(state.light_spot_mask(), 1 << 1);
    assert_eq!(
        state.light_directional_mask(),
        0,
        "SPOT must not set the dir bit"
    );
    assert_eq!(state.light_active_mask(), 1 << 1);

    // Re-typing the slot clears the spot bit.
    let pt = D3DLIGHT9 {
        type_: D3DLIGHT_POINT,
        ..D3DLIGHT9::default()
    };
    state.set_light(1, &pt);
    assert_eq!(state.light_spot_mask(), 0);
}

#[test]
fn restore_recomputes_derived_masks() {
    use mtld3d_types::{D3DLIGHT_DIRECTIONAL, D3DLIGHT_SPOT, D3DLIGHT9, StateBlockType};

    use super::FfStateSnapshot;
    // State-block Apply restores the TSS array wholesale, bypassing the
    // setter that maintains tt_active_mask, which must re-derive from the
    // restored stage states; the lights go back through their setters, so
    // their masks follow the restored lights.
    let mut src = FfState::new();
    src.set_light(
        0,
        &D3DLIGHT9 {
            type_: D3DLIGHT_SPOT,
            ..D3DLIGHT9::default()
        },
    );
    src.set_light_enabled(0, true);
    src.set_texture_stage_state(2, D3DTSS_TEXTURETRANSFORMFLAGS as usize, 2);
    let snap = FfStateSnapshot::from(&src);

    let mut dst = FfState::new();
    dst.set_light(
        0,
        &D3DLIGHT9 {
            type_: D3DLIGHT_DIRECTIONAL,
            ..D3DLIGHT9::default()
        },
    );
    snap.restore_filtered(&mut dst, StateBlockType::All);
    assert_eq!(dst.light_spot_mask(), 1, "spot bit from restored light");
    assert_eq!(
        dst.light_directional_mask(),
        0,
        "stale dir bit must clear on restore"
    );
    assert_eq!(
        dst.light_active_mask(),
        1,
        "set mask re-derived from restored lights"
    );
    assert_eq!(
        dst.tt_active_mask(),
        1 << 2,
        "tt mask re-derived from restored stage states"
    );
}

#[test]
fn light_defined_tracks_set_and_enable() {
    use mtld3d_types::{D3DLIGHT_DIRECTIONAL, D3DLIGHT9};
    let mut state = FfState::new();
    assert!(!state.light_defined(0));
    assert!(!state.light_defined(4));

    // LightEnable defines a previously-undefined slot with the D3D9 default
    // directional light (white diffuse), so GetLight can report it.
    state.set_light_enabled(4, true);
    assert!(state.light_defined(4));
    assert_eq!(state.light(4).type_, D3DLIGHT_DIRECTIONAL);
    assert_eq!(state.light(4).diffuse.r.to_bits(), 1.0f32.to_bits());
    // The materialized default light contributes like an explicit
    // SetLight would: an enable-only light lights the scene.
    assert_eq!(state.light_active_mask(), 1 << 4);
    assert_eq!(state.light_directional_mask(), 1 << 4);
    state.set_light_enabled(4, false);
    assert_eq!(state.light_active_mask(), 0);

    // SetLight defines a slot regardless of light type.
    let zero = D3DLIGHT9 {
        type_: 0,
        ..D3DLIGHT9::default()
    };
    state.set_light(0, &zero);
    assert!(state.light_defined(0));
}

#[test]
fn set_tt_flags_toggles_tt_active_mask() {
    let mut state = FfState::new();
    assert_eq!(state.tt_active_mask(), 0);

    state.set_texture_stage_state(2, D3DTSS_TEXTURETRANSFORMFLAGS as usize, 2);
    assert_eq!(state.tt_active_mask(), 1 << 2);

    state.set_texture_stage_state(5, D3DTSS_TEXTURETRANSFORMFLAGS as usize, 0x101);
    assert_eq!(state.tt_active_mask(), (1 << 2) | (1 << 5));

    state.set_texture_stage_state(2, D3DTSS_TEXTURETRANSFORMFLAGS as usize, 0);
    assert_eq!(state.tt_active_mask(), 1 << 5);
}

#[test]
fn colorop_writes_maintain_the_bump_stage_mask() {
    // Either bump-environment operation on COLOROP sets the stage's bit and
    // any other operation clears it. ALPHAOP leaves the mask alone: a bump
    // operation there reads no uniform.
    let color = D3DTSS_COLOROP as usize;
    let alpha = D3DTSS_ALPHAOP as usize;
    let mut state = FfState::new();
    state.set_texture_stage_state(1, color, D3DTOP_BUMPENVMAP);
    assert_eq!(state.bump_stage_mask(), 1 << 1);
    state.set_texture_stage_state(6, color, D3DTOP_BUMPENVMAPLUMINANCE);
    assert_eq!(state.bump_stage_mask(), (1 << 1) | (1 << 6));
    state.set_texture_stage_state(3, alpha, D3DTOP_BUMPENVMAP);
    assert_eq!(state.bump_stage_mask(), (1 << 1) | (1 << 6));
    state.set_texture_stage_state(1, color, D3DTOP_MODULATE);
    assert_eq!(state.bump_stage_mask(), 1 << 6);
    state.set_texture_stage_state(6, alpha, D3DTOP_MODULATE);
    assert_eq!(state.bump_stage_mask(), 1 << 6);
    state.set_texture_stage_state(6, color, D3DTOP_LERP + 1);
    assert_eq!(state.bump_stage_mask(), 0);
}

#[test]
fn state_block_restores_rederive_the_bump_stage_mask() {
    use mtld3d_types::StateBlockType;

    use super::FfStateSnapshot;

    // A restore writes the stage array past the setter, so the mask follows
    // the restored COLOROP values for every block type that carries them.
    let color = D3DTSS_COLOROP as usize;
    let mut src = FfState::new();
    src.set_texture_stage_state(2, color, D3DTOP_BUMPENVMAPLUMINANCE);
    let snap = FfStateSnapshot::from(&src);

    let fresh_target = || {
        let mut state = FfState::new();
        state.set_texture_stage_state(4, color, D3DTOP_BUMPENVMAP);
        state
    };
    for block_type in [StateBlockType::All, StateBlockType::Pixel] {
        let mut target = fresh_target();
        snap.restore_filtered(&mut target, block_type);
        assert_eq!(target.bump_stage_mask(), 1 << 2, "{block_type:?}");
    }
    // A vertex block does not own COLOROP, so the target keeps its own.
    let mut vertex = fresh_target();
    snap.restore_filtered(&mut vertex, StateBlockType::Vertex);
    assert_eq!(vertex.bump_stage_mask(), 1 << 4, "Vertex");
}

#[test]
fn ff_state_new_clears_all_masks() {
    let state = FfState::new();
    assert_eq!(state.light_active_mask(), 0);
    assert_eq!(state.light_directional_mask(), 0);
    assert_eq!(state.tt_active_mask(), 0);
    assert_eq!(state.bump_stage_mask(), 0);
}

#[test]
fn set_texture_stage_state_reports_value_change() {
    // The `changed` return gates snapshot dirty-marking: a same-value
    // write must report `false` so the redundant FF-key rebuild is
    // skipped; a real change must report `true`.
    let mut state = FfState::new();
    let ty = D3DTSS_COLOROP as usize;
    let initial = state.texture_stage_state(0, ty);

    assert!(
        !state.set_texture_stage_state(0, ty, initial),
        "re-writing the existing value reports unchanged"
    );
    assert!(
        state.set_texture_stage_state(0, ty, initial + 1),
        "writing a new value reports changed"
    );
    assert!(
        !state.set_texture_stage_state(0, ty, initial + 1),
        "re-writing the now-current value reports unchanged"
    );
}

// ─────────────────────────────────────────────────────────────────────
// FF VS const-row extent tests
//
// `ff_vs_row_count` derives the per-draw upload extent from `FfVsKey`
// gating + `FfState.tt_active_mask` + `world_palette_used`. Row
// indices (fog 8, material 10..14, lights 15..62, TTFF 63..94,
// palette 95+) are load-bearing — these tests pin the cascade.
// ─────────────────────────────────────────────────────────────────────

fn make_vs_key(flags: super::FfVsFlags, fog_mode: u8) -> super::FfVsKey {
    super::FfVsKey {
        reserved: 0,
        flags,
        input_tex_coord_count: 0,
        tex_coord_count: 0,
        light_active_mask: 0,
        light_directional_mask: 0,
        light_spot_mask: 0,
        diffuse_source: 0,
        ambient_source: 0,
        specular_source: 0,
        emissive_source: 0,
        fog_mode,
        tci: [0; 8],
        tex_coord_dims: [0; 8],
        tt_flags: [0; 8],
        vertex_blend_count: 0,
        declared_weights_count: 0,
        clip_plane_count: 0,
        passthrough: [0; 8],
    }
}

#[test]
fn ff_vs_row_count_xyzrhw_is_one_row() {
    let mut key = make_vs_key(super::FfVsFlags::HAS_RHW, 0);
    // Add some noise to make sure has_rhw short-circuits past it.
    key.light_active_mask = 0xFF;
    key.tt_flags = [0xFF; 8];
    assert_eq!(FfState::new().ff_vs_row_count(&key), 1);
}

#[test]
fn ff_vs_row_count_unlit_no_fog_no_tt() {
    // Unlit reads only WV/Proj (rows 0..7) + diffuse fallback (row 10).
    let key = make_vs_key(super::FfVsFlags::empty(), 0);
    assert_eq!(FfState::new().ff_vs_row_count(&key), 11);
}

#[test]
fn ff_vs_row_count_unlit_only_fog() {
    // Fog at row 8 < diffuse fallback row 10, so row 10 still wins.
    let key = make_vs_key(super::FfVsFlags::empty(), 3);
    assert_eq!(FfState::new().ff_vs_row_count(&key), 11);
}

#[test]
fn ff_vs_row_count_lit_no_lights() {
    let key = make_vs_key(super::FfVsFlags::LIGHTING_ENABLED, 0);
    // Lit reads through material.emissive (row 13).
    assert_eq!(FfState::new().ff_vs_row_count(&key), 14);
}

#[test]
fn ff_vs_row_count_lit_specular_no_lights() {
    let flags = super::FfVsFlags::LIGHTING_ENABLED | super::FfVsFlags::SPECULAR_ENABLE;
    let key = make_vs_key(flags, 0);
    // Material power lives at row 14.
    assert_eq!(FfState::new().ff_vs_row_count(&key), 15);
}

#[test]
fn ff_vs_row_count_one_light() {
    let mut key = make_vs_key(super::FfVsFlags::LIGHTING_ENABLED, 0);
    key.light_active_mask = 1;
    key.light_directional_mask = 1;
    // Light 0 tail = row 15 + 0*6 + 5 = 20.
    assert_eq!(FfState::new().ff_vs_row_count(&key), 21);
}

#[test]
fn ff_vs_row_count_one_light_with_fog() {
    // Fog folds into the lit block, adding no extra rows beyond what
    // light 0 already forced.
    let mut key = make_vs_key(super::FfVsFlags::LIGHTING_ENABLED, 3);
    key.light_active_mask = 1;
    key.light_directional_mask = 1;
    assert_eq!(FfState::new().ff_vs_row_count(&key), 21);
}

#[test]
fn ff_vs_row_count_light_7() {
    let mut key = make_vs_key(super::FfVsFlags::LIGHTING_ENABLED, 0);
    key.light_active_mask = 1 << 7;
    // Light 7 tail = 15 + 7*6 + 5 = 62.
    assert_eq!(FfState::new().ff_vs_row_count(&key), 63);
}

#[test]
fn ff_vs_row_count_tt_stage_4() {
    let mut state = FfState::new();
    state.set_texture_stage_state(4, D3DTSS_TEXTURETRANSFORMFLAGS as usize, 2);
    let key = make_vs_key(super::FfVsFlags::empty(), 0);
    // Stage 4 tail = 63 + 4*4 + 3 = 82.
    assert_eq!(state.ff_vs_row_count(&key), 83);
}

#[test]
fn ff_vs_row_count_full_no_blend() {
    let mut state = FfState::new();
    for s in 0..8usize {
        state.set_texture_stage_state(s, D3DTSS_TEXTURETRANSFORMFLAGS as usize, 2);
    }
    let mut key = make_vs_key(
        super::FfVsFlags::LIGHTING_ENABLED | super::FfVsFlags::SPECULAR_ENABLE,
        3,
    );
    key.light_active_mask = 0xFF;
    key.light_directional_mask = 0xFF;
    // Worst case without blend: TTFF stage 7 tail = 63+7*4+3 = 94.
    assert_eq!(state.ff_vs_row_count(&key), 95);
}

#[test]
fn ff_vs_row_count_sizes_the_palette_from_the_blend_mode() {
    // Sequential blending reads the key's k matrices and indexed blending
    // every matrix up to the advertised cap, whichever of them the title has
    // set: the high-water mark of the writes sizes nothing.
    let cap = u16::try_from(super::MAX_VERTEX_BLEND_MATRIX_INDEX).expect("cap fits u16");
    for high_water in [0, 1, 4, 255] {
        let state = state_with_palette_high_water(high_water);
        for count in 1..=4u8 {
            assert_eq!(
                state.ff_vs_row_count(&blend_key_with(count, false)),
                super::FF_VS_PALETTE_BASE_ROW + u16::from(count) * 4,
                "sequential blending over {count} matrices, high water {high_water}"
            );
        }
        for count in 1..=4u8 {
            assert_eq!(
                state.ff_vs_row_count(&blend_key_with(count, true)),
                super::FF_VS_PALETTE_BASE_ROW + (cap + 1) * 4,
                "indexed blending over {count} matrices, high water {high_water}"
            );
        }
    }
}

#[test]
fn the_palette_section_carries_unset_world_matrices_as_identity() {
    use mtld3d_types::{D3DTS_VIEW, D3DTS_WORLD};
    // Only D3DTS_WORLD is set, so every other matrix a blended draw reads is
    // the identity D3D9 defines, and reaches the shader as identity times
    // the view.
    let mut state = FfState::new();
    let mut world = D3DMATRIX::IDENTITY;
    world.m[12] = 3.0;
    let mut view = D3DMATRIX::IDENTITY;
    view.m[13] = 2.0;
    state.set_transform(D3DTS_WORLD, &world);
    state.set_transform(D3DTS_VIEW, &view);
    let cap = usize::try_from(super::MAX_VERTEX_BLEND_MATRIX_INDEX).expect("cap fits usize");
    let first = FfState::transpose(&FfState::mat_mul(&world, &view));
    let unset = FfState::transpose(&view);
    for (key, matrices) in [
        (blend_key_with(2, false), 2),
        (blend_key_with(4, false), 4),
        (blend_key_with(2, true), cap + 1),
    ] {
        let rows = state.palette_section_rows(&key);
        assert_eq!(usize::from(rows), matrices * 4, "{matrices} matrices");
        let packed = filled_rows(rows, |dst| state.fill_palette_section(&key, dst));
        for (bone, chunk) in packed.as_chunks::<4>().0.iter().enumerate() {
            let expected = if bone == 0 { &first } else { &unset };
            for (row, lanes) in chunk.iter().enumerate() {
                for (lane, value) in lanes.iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        expected.m[row * 4 + lane].to_bits(),
                        "{matrices} matrices: bone {bone} row {row} lane {lane}"
                    );
                }
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────
// Drift guard: regex over the emitted MSL must agree with our
// inline `max_const_row` derivation. Catches any future edit that
// reorders rows in the emitter without updating the derivation.
// ─────────────────────────────────────────────────────────────────────

fn emitter_high_water(key: &super::FfVsKey) -> u16 {
    use crate::dxso::emit_vs_ff;
    let msl = emit_vs_ff(key);
    let mut max: u16 = 0;
    let mut scanner = msl.as_str();
    while let Some(pos) = scanner.find("vs_c[") {
        let rest = &scanner[pos + "vs_c[".len()..];
        let end = rest.find(']').expect("vs_c[ without closing ]");
        let n: u16 = rest[..end].parse().expect("vs_c index must be u16");
        if n > max {
            max = n;
        }
        scanner = &rest[end + 1..];
    }
    max
}

fn derive_max_const_row(state: &FfState, key: &super::FfVsKey) -> u16 {
    state.ff_vs_row_count(key) - 1
}

#[test]
fn max_const_row_matches_emitter_high_water_unlit() {
    let key = make_vs_key(super::FfVsFlags::empty(), 0);
    let state = FfState::new();
    // Emitter reads diffuse fallback row 10. Our derive matches.
    let emit = emitter_high_water(&key);
    let derive = derive_max_const_row(&state, &key);
    assert!(
        emit <= derive,
        "emitter reads vs_c[{emit}] but we only wrote rows 0..={derive}"
    );
}

#[test]
fn max_const_row_matches_emitter_high_water_lit_no_lights() {
    let mut key = make_vs_key(super::FfVsFlags::LIGHTING_ENABLED, 0);
    key.flags.set(super::FfVsFlags::HAS_NORMAL, true);
    let state = FfState::new();
    let emit = emitter_high_water(&key);
    let derive = derive_max_const_row(&state, &key);
    assert!(
        emit <= derive,
        "emitter reads vs_c[{emit}] but we only wrote rows 0..={derive}"
    );
}

#[test]
fn max_const_row_matches_emitter_high_water_lit_light0() {
    let mut key = make_vs_key(super::FfVsFlags::LIGHTING_ENABLED, 0);
    key.flags.set(super::FfVsFlags::HAS_NORMAL, true);
    key.light_active_mask = 1;
    key.light_directional_mask = 1;
    let state = FfState::new();
    let emit = emitter_high_water(&key);
    let derive = derive_max_const_row(&state, &key);
    assert!(
        emit <= derive,
        "emitter reads vs_c[{emit}] but we only wrote rows 0..={derive}"
    );
}

#[test]
fn max_const_row_matches_emitter_high_water_lit_light7() {
    let mut key = make_vs_key(super::FfVsFlags::LIGHTING_ENABLED, 0);
    key.flags.set(super::FfVsFlags::HAS_NORMAL, true);
    key.light_active_mask = 1 << 7;
    let state = FfState::new();
    let emit = emitter_high_water(&key);
    let derive = derive_max_const_row(&state, &key);
    assert!(
        emit <= derive,
        "emitter reads vs_c[{emit}] but we only wrote rows 0..={derive}"
    );
}

#[test]
fn max_const_row_matches_emitter_high_water_lit_fog_tt_stage_4() {
    let mut key = make_vs_key(super::FfVsFlags::LIGHTING_ENABLED, 3);
    key.flags.set(super::FfVsFlags::HAS_NORMAL, true);
    key.light_active_mask = 1;
    key.light_directional_mask = 1;
    // Emitter reads tt_flags[s] to gate the TTFF rows; mirror in key.
    key.tt_flags[4] = 2;
    key.tex_coord_count = 5;
    let mut state = FfState::new();
    state.set_texture_stage_state(4, D3DTSS_TEXTURETRANSFORMFLAGS as usize, 2);
    let emit = emitter_high_water(&key);
    let derive = derive_max_const_row(&state, &key);
    assert!(
        emit <= derive,
        "emitter reads vs_c[{emit}] but we only wrote rows 0..={derive}"
    );
}

#[test]
fn resolve_vertex_blend_count_decl_mismatch_falls_back() {
    let layout_no_blend = FfVsLayout {
        flags: FfVsLayoutFlags::empty(),
        tex_coord_count: 0,
        tex_coord_dims: [0; 8],
        declared_weights_count: 0,
    };
    // Game asks for blending but decl has no BLENDWEIGHT → 0.
    assert_eq!(
        super::resolve_vertex_blend_count(1, layout_no_blend, false),
        0
    );
    // D3DVBF_0WEIGHTS without indexed blending → 0.
    assert_eq!(
        super::resolve_vertex_blend_count(256, layout_no_blend, false),
        0
    );
}

/// `D3DRS_INDEXEDVERTEXBLENDENABLE` without a BLENDINDICES element blends sequentially.
///
/// The weighted modes read the matrices from 0 up, as with indexed blending
/// off, rather than dropping blending for the single world matrix; the key
/// carries no indexed flag the emitter would read absent indices through.
#[test]
fn indexed_blending_without_indices_blends_the_sequential_matrices() {
    use mtld3d_types::{D3DRS_INDEXEDVERTEXBLENDENABLE, D3DRS_VERTEXBLEND, D3DVBF_2WEIGHTS};

    use crate::dxso::FfVsFlags;
    let weights_only = FfVsLayout {
        flags: FfVsLayoutFlags::empty(),
        tex_coord_count: 0,
        tex_coord_dims: [0; 8],
        declared_weights_count: 2,
    };
    let mut states = rs();
    states[D3DRS_VERTEXBLEND as usize] = D3DVBF_2WEIGHTS;
    states[D3DRS_INDEXEDVERTEXBLENDENABLE as usize] = 1;
    let key = FfState::new()
        .build_vs_key(&states, weights_only, 0, [0; 8])
        .canonical();
    assert_eq!(
        key.vertex_blend_count, 3,
        "two weights and the implicit third"
    );
    assert!(!key.flags.contains(FfVsFlags::VERTEX_BLEND_INDEXED));

    let with_indices = FfVsLayout {
        flags: FfVsLayoutFlags::DECLARED_INDICES,
        ..weights_only
    };
    let key = FfState::new()
        .build_vs_key(&states, with_indices, 0, [0; 8])
        .canonical();
    assert_eq!(key.vertex_blend_count, 3);
    assert!(key.flags.contains(FfVsFlags::VERTEX_BLEND_INDEXED));
}

/// A light whose `D3DLIGHT9::Type` is none of POINT, SPOT and DIRECTIONAL lights nothing.
///
/// `SetLight` keeps it and `GetLight` reports it back, enabled or not, at a
/// fast-path index and past the eight slots alike, but the key gets no
/// active slot for it and the light section packs nothing.
#[test]
fn a_light_of_no_valid_type_contributes_nothing() {
    use mtld3d_types::{D3DCOLORVALUE, D3DLIGHT9, D3DRS_LIGHTING};
    let white = D3DCOLORVALUE {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };
    let light = D3DLIGHT9 {
        type_: 4,
        diffuse: white,
        range: 100.0,
        attenuation0: 1.0,
        ..D3DLIGHT9::default()
    };
    let mut state = FfState::new();
    for index in [0, 9] {
        state.set_light_at(index, &light);
        state.set_light_enabled_at(index, true);
        assert_eq!(state.get_light_at(index).map(|l| l.type_), Some(4));
        assert!(state.is_light_enabled_at(index));
    }
    let mut states = rs();
    states[D3DRS_LIGHTING as usize] = 1;
    let layout = FfVsLayout {
        flags: FfVsLayoutFlags::HAS_NORMAL,
        tex_coord_count: 0,
        tex_coord_dims: [0; 8],
        declared_weights_count: 0,
    };
    let key = state.build_vs_key(&states, layout, 0, [0; 8]).canonical();
    assert_eq!(key.light_active_mask, 0);
    assert_eq!(FfState::lights_section_rows(&key), 0);
}

/// Lit-only render states leave an unlit key, and unreached stages leave every key.
///
/// `D3DRS_SPECULARENABLE`, `D3DRS_COLORVERTEX` and the four material
/// sources fork no unlit shader, and the TCI and texture-transform flags of
/// a stage at or past the key's coordinate count fork none at all.
#[test]
fn unread_vs_state_leaves_the_key() {
    use mtld3d_types::{
        D3DMCS_COLOR2, D3DRS_COLORVERTEX, D3DRS_DIFFUSEMATERIALSOURCE, D3DRS_LIGHTING,
        D3DRS_SPECULARENABLE, D3DTTFF_COUNT2,
    };
    let layout = FfVsLayout {
        flags: FfVsLayoutFlags::HAS_NORMAL,
        tex_coord_count: 1,
        tex_coord_dims: [2, 0, 0, 0, 0, 0, 0, 0],
        declared_weights_count: 0,
    };
    let mut unlit_default = rs();
    unlit_default[D3DRS_LIGHTING as usize] = 0;
    let base = FfState::new()
        .build_vs_key(&unlit_default, layout, 0b1, [0; 8])
        .canonical();
    assert_eq!(base.tex_coord_count, 1);

    let mut unlit = unlit_default;
    unlit[D3DRS_SPECULARENABLE as usize] = 1;
    unlit[D3DRS_COLORVERTEX as usize] = 0;
    unlit[D3DRS_DIFFUSEMATERIALSOURCE as usize] = D3DMCS_COLOR2;
    let mut stale = FfState::new();
    stale.set_texture_stage_state(1, D3DTSS_TEXTURETRANSFORMFLAGS as usize, D3DTTFF_COUNT2);
    stale.set_texture_stage_state(5, D3DTSS_TEXCOORDINDEX as usize, 3);
    assert_eq!(
        stale.build_vs_key(&unlit, layout, 0b1, [0; 8]).canonical(),
        base
    );

    // Lit, the same states are read and key their shader.
    let mut lit = unlit;
    lit[D3DRS_LIGHTING as usize] = 1;
    assert_ne!(
        FfState::new()
            .build_vs_key(&lit, layout, 0b1, [0; 8])
            .canonical(),
        FfState::new()
            .build_vs_key(&rs(), layout, 0b1, [0; 8])
            .canonical()
    );
}

// ─────────────────────────────────────────────────────────────────────
// Sparse-light compaction + eye-space packing.
// ─────────────────────────────────────────────────────────────────────

/// Run a `fill_*_section` helper over a fresh `rows`-row destination and return the rows.
fn filled_rows(
    rows: u16,
    fill: impl FnOnce(&mut [core::mem::MaybeUninit<[f32; 4]>]),
) -> Vec<[f32; 4]> {
    let mut dst = vec![core::mem::MaybeUninit::new([0.0_f32; 4]); usize::from(rows)];
    fill(&mut dst);
    dst.iter()
        .map(|row| {
            // SAFETY: every row was initialized before the fill.
            unsafe { row.assume_init_read() }
        })
        .collect()
}

/// Assert two `[f32; 4]` rows match within a tight tolerance.
///
/// The section data is exact, but float-array `assert_eq!` trips clippy's
/// `float_cmp`.
fn assert_row_eq(got: [f32; 4], want: [f32; 4], what: &str) {
    for (k, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-6, "{what} lane {k}: got {g}, want {w}");
    }
}

/// Build the [`super::FfVsKey`] a lit, normal-carrying draw would produce.
///
/// Reads the real `D3DRS_LIGHTING` default-on state so `build_vs_key`
/// derives the compacted light masks.
fn lit_vs_key(state: &FfState) -> super::FfVsKey {
    use mtld3d_types::{D3DRS_LIGHTING, RENDER_STATE_COUNT};
    let mut rs = [0u32; RENDER_STATE_COUNT];
    rs[D3DRS_LIGHTING as usize] = 1;
    let layout = FfVsLayout {
        flags: FfVsLayoutFlags::HAS_NORMAL,
        tex_coord_count: 0,
        tex_coord_dims: [0; 8],
        declared_weights_count: 0,
    };
    state.build_vs_key(&rs, layout, 0, [0; 8]).canonical()
}

#[test]
fn sparse_light_index_compacts_to_slot_zero() {
    use mtld3d_types::{D3DLIGHT_POINT, D3DLIGHT9};
    // Sparse light addressing: a single light at index 123.
    let mut state = FfState::new();
    let light = D3DLIGHT9 {
        type_: D3DLIGHT_POINT,
        ..D3DLIGHT9::default()
    };
    state.set_light_at(123, &light);
    state.set_light_enabled_at(123, true);

    // The physical fast-path mask is empty — the light lives in overflow.
    assert_eq!(
        state.light_active_mask(),
        0,
        "overflow light not in fast mask"
    );

    let active = state.resolve_active_lights();
    assert_eq!(active.len, 1, "one enabled overflow light compacts");
    assert_eq!(active.as_slice()[0].ty, D3DLIGHT_POINT);

    // And the derived key mask is the single low bit.
    let key = lit_vs_key(&state);
    assert_eq!(
        key.light_active_mask, 0b1,
        "compacted active mask must be slot 0 set"
    );
}

#[test]
fn build_vs_key_compacts_sparse_lights_in_index_order() {
    use mtld3d_types::{D3DLIGHT_DIRECTIONAL, D3DLIGHT_POINT, D3DLIGHT_SPOT, D3DLIGHT9};
    // Lights at fast-path 5 (POINT) and overflow 100 (SPOT), 200 (DIR).
    let mut state = FfState::new();
    state.set_light(
        5,
        &D3DLIGHT9 {
            type_: D3DLIGHT_POINT,
            ..D3DLIGHT9::default()
        },
    );
    state.set_light_enabled(5, true);
    state.set_light_at(
        100,
        &D3DLIGHT9 {
            type_: D3DLIGHT_SPOT,
            ..D3DLIGHT9::default()
        },
    );
    state.set_light_enabled_at(100, true);
    state.set_light_at(
        200,
        &D3DLIGHT9 {
            type_: D3DLIGHT_DIRECTIONAL,
            ..D3DLIGHT9::default()
        },
    );
    state.set_light_enabled_at(200, true);

    let key = lit_vs_key(&state);
    // Three compacted slots → low three bits.
    assert_eq!(key.light_active_mask, 0b111);
    // Slot 0 = index 5 = POINT (neither type bit), slot 1 = index 100 =
    // SPOT, slot 2 = index 200 = DIRECTIONAL.
    assert_eq!(key.light_spot_mask, 0b010, "spot at compacted slot 1");
    assert_eq!(
        key.light_directional_mask, 0b100,
        "directional at compacted slot 2"
    );
}

#[test]
fn eye_space_point_light_position_matches_hand_calc() {
    use mtld3d_types::{D3DLIGHT_POINT, D3DLIGHT9, D3DMATRIX, D3DTS_VIEW, D3DVECTOR};
    // VIEW = pure translation {0.5, 0.5, 0}.
    let view = D3DMATRIX {
        m: [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.5, 0.5, 0.0, 1.0, //
        ],
    };
    let mut state = FfState::new();
    state.set_transform(D3DTS_VIEW, &view);
    state.set_light(
        0,
        &D3DLIGHT9 {
            type_: D3DLIGHT_POINT,
            position: D3DVECTOR {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            },
            ..D3DLIGHT9::default()
        },
    );
    state.set_light_enabled(0, true);

    let key = lit_vs_key(&state);
    let rows = FfState::lights_section_rows(&key);
    assert_eq!(rows, 6, "one light = 6 rows");
    let data = filled_rows(rows, |dst| state.fill_lights_section(&key, dst));
    // Row 0 = eye-space position + type-w. Hand calc for `v * view`:
    //   x' = 1*1 + 2*0 + 3*0 + 0.5 = 1.5
    //   y' = 1*0 + 2*1 + 3*0 + 0.5 = 2.5
    //   z' = 1*0 + 2*0 + 3*1 + 0   = 3.0
    // type-w = 1.0 (POINT).
    assert_row_eq(data[0], [1.5, 2.5, 3.0, 1.0], "eye-space POINT position");
}

#[test]
fn contiguous_index0_light_packing_is_byte_identical() {
    // Guards the common WoW / e2e path: a single light at index 0 with
    // identity VIEW (eye == world) must pack to the exact rows hard-coded
    // below, so a future refactor of the compaction / eye-space path
    // can't silently drift them.
    use mtld3d_types::{D3DCOLORVALUE, D3DLIGHT_POINT, D3DLIGHT9, D3DVECTOR};
    let mut state = FfState::new();
    state.set_light(
        0,
        &D3DLIGHT9 {
            type_: D3DLIGHT_POINT,
            diffuse: D3DCOLORVALUE {
                r: 0.25,
                g: 0.5,
                b: 0.75,
                a: 1.0,
            },
            specular: D3DCOLORVALUE {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 0.5,
            },
            position: D3DVECTOR {
                x: 4.0,
                y: 5.0,
                z: 6.0,
            },
            attenuation0: 1.0,
            attenuation1: 0.1,
            attenuation2: 0.01,
            range: 100.0,
            ..D3DLIGHT9::default()
        },
    );
    state.set_light_enabled(0, true);

    let key = lit_vs_key(&state);
    // Identity VIEW ⇒ compacted slot 0 == physical slot 0, eye == world.
    assert_eq!(key.light_active_mask, 0b1);
    let rows = FfState::lights_section_rows(&key);
    assert_eq!(rows, 6);
    let data = filled_rows(rows, |dst| state.fill_lights_section(&key, dst));
    // Position row: world == eye under identity view; POINT type-w = 1.
    assert_row_eq(data[0], [4.0, 5.0, 6.0, 1.0], "position row");
    // Diffuse colour row (row base+2), carrying the specular alpha in .w:
    // the specular sum reads it there, and the diffuse alpha is dead.
    assert_row_eq(data[2], [0.25, 0.5, 0.75, 0.5], "diffuse row");
    // Attenuation row (row base+4): a0, a1, a2, range.
    assert_row_eq(data[4], [1.0, 0.1, 0.01, 100.0], "attenuation row");
}

#[test]
fn view_change_marks_lights_dirty() {
    use mtld3d_types::{D3DMATRIX, D3DTS_VIEW};
    let mut state = FfState::new();
    // Clear the cold-start all-dirty so we observe the SetTransform mark.
    let _ = state.take_ff_vs_dirty();
    state.set_transform(D3DTS_VIEW, &D3DMATRIX::IDENTITY);
    let dirty = state.take_ff_vs_dirty();
    assert!(
        dirty.contains(super::FfVsDirty::LIGHTS),
        "a VIEW change must invalidate the eye-space LIGHTS section"
    );
}

#[test]
fn overflow_light_writes_mark_lights_dirty() {
    use mtld3d_types::{D3DLIGHT_POINT, D3DLIGHT_SPOT, D3DLIGHT9};
    // A light past the eight fast-path slots still packs into the LIGHTS
    // section when it is enabled, so its SetLight and LightEnable must
    // re-upload the section like a fast-path write does.
    assert_overflow_write_marks_lights("SetLight defines an overflow light", |s| {
        s.set_light_at(
            9,
            &D3DLIGHT9 {
                type_: D3DLIGHT_POINT,
                ..D3DLIGHT9::default()
            },
        );
    });
    assert_overflow_write_marks_lights("SetLight rewrites an overflow light", |s| {
        s.set_light_at(
            100,
            &D3DLIGHT9 {
                type_: D3DLIGHT_SPOT,
                range: 3.0,
                ..D3DLIGHT9::default()
            },
        );
    });
    assert_overflow_write_marks_lights("LightEnable turns an overflow light on", |s| {
        s.set_light_enabled_at(9, true);
    });
    assert_overflow_write_marks_lights("LightEnable turns an overflow light off", |s| {
        s.set_light_enabled_at(100, false);
    });
}

/// A snapshot restores the lights it captured, at any index, and only those.
///
/// `Vertex` and `All` put the captured lights 1 and 100 back, parameters and
/// enable, and leave lights 3 and 200, defined after the capture, defined and
/// enabled: a block applies the lights it captured. `Pixel` leaves every
/// light alone.
#[test]
fn snapshot_restores_the_captured_lights_and_only_those() {
    use mtld3d_types::{D3DLIGHT_DIRECTIONAL, D3DLIGHT9, StateBlockType};

    use super::FfStateSnapshot;

    let captured = D3DLIGHT9 {
        type_: D3DLIGHT_DIRECTIONAL,
        range: 42.0,
        ..Default::default()
    };
    let mut src = FfState::new();
    for index in [1, 100] {
        src.set_light_at(index, &captured);
        src.set_light_enabled_at(index, true);
    }
    let snap = FfStateSnapshot::from(&src);

    let changed = |state: &mut FfState| {
        for index in [1, 100] {
            state.set_light_at(
                index,
                &D3DLIGHT9 {
                    range: 7.0,
                    ..captured
                },
            );
            state.set_light_enabled_at(index, false);
        }
        for index in [3, 200] {
            state.set_light_at(index, &captured);
            state.set_light_enabled_at(index, true);
        }
    };
    let range_at = |state: &FfState, index| state.get_light_at(index).map(|l| l.range.to_bits());
    for block_type in [StateBlockType::All, StateBlockType::Vertex] {
        let mut state = FfState::new();
        changed(&mut state);
        snap.restore_filtered(&mut state, block_type);
        for index in [1, 100] {
            assert_eq!(
                range_at(&state, index),
                Some(42.0_f32.to_bits()),
                "{block_type:?} restores light {index}"
            );
            assert!(
                state.is_light_enabled_at(index),
                "{block_type:?} restores the enable of light {index}"
            );
        }
        for index in [3, 200] {
            assert!(
                state.is_light_defined_at(index) && state.is_light_enabled_at(index),
                "{block_type:?} leaves light {index}, defined after the capture"
            );
        }
        assert_eq!(
            state.light_active_mask(),
            (1 << 1) | (1 << 3),
            "{block_type:?}: the fast-path masks follow the lights the setters wrote"
        );
    }
    let mut state = FfState::new();
    changed(&mut state);
    snap.restore_filtered(&mut state, StateBlockType::Pixel);
    for index in [1, 100] {
        assert_eq!(
            range_at(&state, index),
            Some(7.0_f32.to_bits()),
            "Pixel leaves light {index}"
        );
        assert!(!state.is_light_enabled_at(index), "Pixel leaves its enable");
    }
}

/// A later snapshot kept to an earlier one's light set refreshes those lights and adds none.
#[test]
fn keep_light_set_of_refreshes_the_created_lights_only() {
    use mtld3d_types::{D3DLIGHT_DIRECTIONAL, D3DLIGHT9, StateBlockType};

    use super::FfStateSnapshot;

    let light = |range| D3DLIGHT9 {
        type_: D3DLIGHT_DIRECTIONAL,
        range,
        ..Default::default()
    };
    let mut state = FfState::new();
    state.set_light_at(9, &light(1.0));
    let created = FfStateSnapshot::from(&state);
    state.set_light_at(9, &light(2.0));
    state.set_light_at(10, &light(3.0));
    let mut fresh = FfStateSnapshot::from(&state);
    fresh.keep_light_set_of(&created);

    let mut target = FfState::new();
    target.set_light_at(10, &light(4.0));
    fresh.restore_filtered(&mut target, StateBlockType::Vertex);
    assert_eq!(
        target.get_light_at(9).map(|l| l.range.to_bits()),
        Some(2.0_f32.to_bits()),
        "light 9 refreshed to its value at the later capture"
    );
    assert_eq!(
        target.get_light_at(10).map(|l| l.range.to_bits()),
        Some(4.0_f32.to_bits()),
        "light 10 is not in the created set"
    );

    // A Reset undefines every light; a Capture after it keeps light 9 in the
    // set as the default light, disabled.
    let mut after_reset = FfStateSnapshot::from(&FfState::new());
    after_reset.keep_light_set_of(&created);
    let mut target = FfState::new();
    target.set_light_at(9, &light(5.0));
    target.set_light_enabled_at(9, true);
    after_reset.restore_filtered(&mut target, StateBlockType::Vertex);
    assert_eq!(
        target.get_light_at(9).map(|l| l.diffuse.r.to_bits()),
        Some(FfState::enable_default_light().diffuse.r.to_bits()),
        "light 9 restores as the default light"
    );
    assert!(!target.is_light_enabled_at(9), "light 9 restores disabled");
}

/// Run `write` on a state with enabled overflow light 100 and assert it marked LIGHTS.
fn assert_overflow_write_marks_lights(name: &str, write: fn(&mut FfState)) {
    let mut state = FfState::new();
    state.set_light_at(100, &mtld3d_types::D3DLIGHT9::default());
    state.set_light_enabled_at(100, true);
    // Clear the cold-start all-dirty so the write's own mark shows.
    let _ = state.take_ff_vs_dirty();
    write(&mut state);
    assert!(
        state.take_ff_vs_dirty().contains(super::FfVsDirty::LIGHTS),
        "{name}: the LIGHTS section was not marked"
    );
}

#[test]
fn state_block_restores_mark_the_sections_they_write() {
    use mtld3d_types::{D3DMATERIAL9, D3DTS_PROJECTION, StateBlockType};

    use super::{FfStateSnapshot, FfVsDirty};
    // A restore writes the arrays directly, past the setters and their marks,
    // so the encoder mirror only learns of the restored values if the restore
    // marks the sections itself.
    let snapshot = FfStateSnapshot::from(&FfState::new());
    let cases = [
        (StateBlockType::All, FfVsDirty::all()),
        (StateBlockType::Vertex, FfVsDirty::LIGHTS | FfVsDirty::TT),
        (StateBlockType::Pixel, FfVsDirty::TT),
    ];
    for (block_type, expected) in cases {
        let mut state = FfState::new();
        state.set_transform(D3DTS_PROJECTION, &D3DMATRIX::IDENTITY);
        state.set_material(&D3DMATERIAL9::default());
        let _ = state.take_ff_vs_dirty();
        snapshot.restore_filtered(&mut state, block_type);
        assert_eq!(
            state.take_ff_vs_dirty(),
            expected,
            "{block_type:?} restore marked the wrong sections"
        );
    }
}

mod inverse {
    use mtld3d_types::D3DMATRIX;

    use crate::ff_state::FfState;

    fn assert_close(a: &D3DMATRIX, b: &D3DMATRIX) {
        for (x, y) in a.m.iter().zip(b.m) {
            assert!((x - y).abs() < 1e-5, "{:?} != {:?}", a.m, b.m);
        }
    }

    #[test]
    fn inverse_undoes_a_translation_and_a_scaled_rotation() {
        let mut t = D3DMATRIX::IDENTITY;
        t.m[12] = 3.0;
        t.m[13] = -2.0;
        t.m[14] = 7.5;
        let inv = FfState::inverse(&t).expect("translation is invertible");
        assert_close(&FfState::mat_mul(&t, &inv), &D3DMATRIX::IDENTITY);
        // 90-degree rotation about Z scaled by 2, translated.
        let r = D3DMATRIX {
            m: [
                0.0, 2.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 2.0, 3.0, 1.0,
            ],
        };
        let inv = FfState::inverse(&r).expect("rigid transform is invertible");
        assert_close(&FfState::mat_mul(&r, &inv), &D3DMATRIX::IDENTITY);
        assert_close(&FfState::mat_mul(&inv, &r), &D3DMATRIX::IDENTITY);
    }

    /// The cofactor inverse with `det2` and `sum3` supplied, so one body serves both precisions.
    fn cofactor_inverse<T>(
        m: &[T; 16],
        det2: impl Fn(T, T, T, T) -> T,
        sum3: impl Fn([T; 6]) -> T,
    ) -> [T; 16]
    where
        T: Copy
            + core::ops::Add<Output = T>
            + core::ops::Neg<Output = T>
            + core::ops::Mul<Output = T>
            + core::ops::Div<Output = T>
            + From<f32>,
    {
        let s = [
            det2(m[0], m[4], m[1], m[5]),
            det2(m[0], m[4], m[2], m[6]),
            det2(m[0], m[4], m[3], m[7]),
            det2(m[1], m[5], m[2], m[6]),
            det2(m[1], m[5], m[3], m[7]),
            det2(m[2], m[6], m[3], m[7]),
        ];
        let c = [
            det2(m[8], m[12], m[9], m[13]),
            det2(m[8], m[12], m[10], m[14]),
            det2(m[8], m[12], m[11], m[15]),
            det2(m[9], m[13], m[10], m[14]),
            det2(m[9], m[13], m[11], m[15]),
            det2(m[10], m[14], m[11], m[15]),
        ];
        let det = sum3([s[0], c[5], -s[1], c[4], s[2], c[3]])
            + sum3([s[3], c[2], -s[4], c[1], s[5], c[0]]);
        let inv = T::from(1.0) / det;
        let row = |v: [T; 6]| sum3(v) * inv;
        [
            row([m[5], c[5], -m[6], c[4], m[7], c[3]]),
            row([-m[1], c[5], m[2], c[4], -m[3], c[3]]),
            row([m[13], s[5], -m[14], s[4], m[15], s[3]]),
            row([-m[9], s[5], m[10], s[4], -m[11], s[3]]),
            row([-m[4], c[5], m[6], c[2], -m[7], c[1]]),
            row([m[0], c[5], -m[2], c[2], m[3], c[1]]),
            row([-m[12], s[5], m[14], s[2], -m[15], s[1]]),
            row([m[8], s[5], -m[10], s[2], m[11], s[1]]),
            row([m[4], c[4], -m[5], c[2], m[7], c[0]]),
            row([-m[0], c[4], m[1], c[2], -m[3], c[0]]),
            row([m[12], s[4], -m[13], s[2], m[15], s[0]]),
            row([-m[8], s[4], m[9], s[2], -m[11], s[0]]),
            row([-m[4], c[3], m[5], c[1], -m[6], c[0]]),
            row([m[0], c[3], -m[1], c[1], m[2], c[0]]),
            row([-m[12], s[3], m[13], s[1], -m[14], s[0]]),
            row([m[8], s[3], -m[9], s[1], m[10], s[0]]),
        ]
    }

    /// A left-handed look-at view matrix, row-vector convention, as a game builds one.
    fn look_at(eye: [f32; 3], at: [f32; 3]) -> D3DMATRIX {
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let dot =
            |a: [f32; 3], b: [f32; 3]| [a[0] * b[0], a[1] * b[1], a[2] * b[2]].iter().sum::<f32>();
        let cross = |a: [f32; 3], b: [f32; 3]| {
            let (x0, x1) = (a[1] * b[2], a[2] * b[1]);
            let (y0, y1) = (a[2] * b[0], a[0] * b[2]);
            let (z0, z1) = (a[0] * b[1], a[1] * b[0]);
            [x0 - x1, y0 - y1, z0 - z1]
        };
        let norm = |a: [f32; 3]| {
            let len = dot(a, a).sqrt();
            [a[0] / len, a[1] / len, a[2] / len]
        };
        let z = norm(sub(at, eye));
        let x = norm(cross([0.0, 1.0, 0.0], z));
        let y = cross(z, x);
        D3DMATRIX {
            m: [
                x[0],
                y[0],
                z[0],
                0.0,
                x[1],
                y[1],
                z[1],
                0.0,
                x[2],
                y[2],
                z[2],
                0.0,
                -dot(x, eye),
                -dot(y, eye),
                -dot(z, eye),
                1.0,
            ],
        }
    }

    #[test]
    fn unfused_inverse_is_as_close_to_the_exact_one_as_the_fused_form_was() {
        let mut checked = 0;
        for ex in [-900.0f32, -35.5, -1.0, 0.25, 3.0, 128.0, 5000.0] {
            for ey in [-12.0f32, 0.5, 40.0, 700.0] {
                for (tx, tz) in [
                    (0.0f32, 1.0f32),
                    (10.0, -3.0),
                    (-250.0, 90.0),
                    (1.0e3, 1.0e3),
                ] {
                    let ez = ex * 0.5;
                    let view = look_at([ex, ey, ez], [ex + tx, ey - 1.0, ez + tz]);
                    for scale in [1.0f32, 0.01, 40.0] {
                        let mut m = view;
                        for v in &mut m.m[..12] {
                            *v *= scale;
                        }
                        let new = FfState::inverse(&m).expect("a view matrix is invertible").m;
                        let fused = cofactor_inverse(
                            &m.m,
                            |a: f32, b, c, d| a.mul_add(d, -(b * c)),
                            |v| v[0].mul_add(v[1], v[2].mul_add(v[3], v[4] * v[5])),
                        );
                        let exact = cofactor_inverse(
                            &m.m.map(f64::from),
                            |a: f64, b, c, d| {
                                let (ad, bc) = (a * d, b * c);
                                ad - bc
                            },
                            |v| {
                                let products = [v[0] * v[1], v[2] * v[3], v[4] * v[5]];
                                products[0] + products[1] + products[2]
                            },
                        );
                        // An entry is a sum of products as large as the largest
                        // entry of its row, so that bounds its rounding error.
                        for (row, at) in (0..16).step_by(4).zip(0..) {
                            let scale = exact[row..row + 4]
                                .iter()
                                .fold(1.0f64, |acc, v| acc.max(v.abs()));
                            for i in row..row + 4 {
                                let (new_error, fused_error) = (
                                    (f64::from(new[i]) - exact[i]).abs() / scale,
                                    (f64::from(fused[i]) - exact[i]).abs() / scale,
                                );
                                assert!(
                                    new_error <= 1e-6 && fused_error <= 1e-6,
                                    "row {at} entry {i}: {new_error:e} unfused, {fused_error:e} fused, for {:?}",
                                    m.m
                                );
                            }
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 7 * 4 * 4 * 3);
    }

    #[test]
    fn singular_matrix_has_no_inverse() {
        let mut z = D3DMATRIX::IDENTITY;
        z.m[5] = 0.0;
        assert!(FfState::inverse(&z).is_none());
        assert!(FfState::inverse(&D3DMATRIX { m: [0.0; 16] }).is_none());
    }
}

#[test]
fn range_fog_keys_only_computed_vertex_fog() {
    use mtld3d_types::{D3DFOG_EXP2, D3DRS_RANGEFOGENABLE};

    use crate::dxso::FfVsFlags;

    let ff = FfState::new();
    for mode in [0, D3DFOG_EXP, D3DFOG_EXP2, D3DFOG_LINEAR] {
        for (enabled, table, rhw) in [(1, 0, false), (0, 0, false), (1, 3, false), (1, 0, true)] {
            let mut states = rs();
            states[D3DRS_FOGENABLE as usize] = enabled;
            states[D3DRS_FOGVERTEXMODE as usize] = mode;
            states[D3DRS_FOGTABLEMODE as usize] = table;
            let mut layout = FfVsLayout::default();
            layout.flags.set(FfVsLayoutFlags::HAS_RHW, rhw);
            let ordinary = ff.build_vs_key(&states, layout, 0, [0; 8]).canonical();
            states[D3DRS_RANGEFOGENABLE as usize] = 1;
            let mut range = ff.build_vs_key(&states, layout, 0, [0; 8]).canonical();
            let active = mode != 0 && enabled != 0 && table == 0 && !rhw;
            assert_eq!(range.flags.contains(FfVsFlags::RANGE_FOG), active);
            range.flags.remove(FfVsFlags::RANGE_FOG);
            assert_eq!(ordinary, range, "range fog changes only its active key bit");
        }
    }
}

#[test]
fn shader_owned_fog_reuses_the_existing_disabled_key_and_source() {
    use crate::{
        dxso::{emit_ps_programmable, parse},
        shader_key::ff_key_hash,
    };

    let shader =
        parse(&[0xffff_0300, 0x0200_0001, 0x800f_0800, 0xa0e4_0000, 0xffff]).expect("constant PS3");
    let mut ff = FfState::new();
    let mut states = rs();
    let disabled = ff.variant_key(&states, false, true);
    let source = emit_ps_programmable(&shader, disabled).expect("disabled shader");
    assert!(!source.contains("fog_data"));
    states[D3DRS_FOGENABLE as usize] = 1;
    for projection_w in [1.0, 2.0] {
        let mut projection = D3DMATRIX::IDENTITY;
        projection.m[15] = projection_w;
        ff.set_transform(mtld3d_types::D3DTS_PROJECTION, &projection);
        for table_mode in 0..=3 {
            states[D3DRS_FOGTABLEMODE as usize] = table_mode;
            for vertex_mode in 0..=3 {
                states[D3DRS_FOGVERTEXMODE as usize] = vertex_mode;
                let canonical = ff.variant_key(&states, false, false);
                assert_eq!(canonical, disabled);
                assert_eq!(ff_key_hash(&canonical), ff_key_hash(&disabled));
                assert_eq!(build_fog_color_bytes(&states, canonical).1, 0);
                assert_eq!(emit_ps_programmable(&shader, canonical).unwrap(), source);
                assert_ne!(ff.variant_key(&states, false, true), canonical);
            }
        }
    }
}

#[test]
fn resultarg_narrows_to_the_typed_destination_and_preserves_raw_state() {
    use mtld3d_types::{D3DTA_CURRENT, D3DTA_TEMP, D3DTSS_RESULTARG, render_state_defaults};

    use crate::dxso::FfStageResult;
    let mut state = FfState::new();
    let rs = render_state_defaults();
    for value in [D3DTA_TEMP, D3DTA_CURRENT, 0, 0x105, u32::MAX] {
        state.set_texture_stage_state(0, D3DTSS_RESULTARG as usize, value);
        let key = state.build_ps_key(&rs, 1);
        assert_eq!(
            state.texture_stage_states[0][D3DTSS_RESULTARG as usize],
            value
        );
        assert_eq!(
            key.stages[0].result(),
            if value == D3DTA_TEMP {
                FfStageResult::Temp
            } else {
                FfStageResult::Current
            }
        );
        assert!(key.stages[0].has_texture());
    }
    assert_eq!(
        FfState::new().build_ps_key(&rs, 0).stages[0].result(),
        FfStageResult::Current
    );
}

#[test]
fn per_stage_constants_pack_fresh_prefix_without_changing_keys() {
    use mtld3d_types::{D3DTA_CONSTANT, D3DTOP_SELECTARG1, D3DTSS_COLORARG1, D3DTSS_CONSTANT};

    use crate::scratch::ScratchArena;

    let mut ff = FfState::new();
    let states = rs();
    for stage in 0..8 {
        ff.set_texture_stage_state(stage, D3DTSS_COLOROP as usize, D3DTOP_SELECTARG1);
        ff.set_texture_stage_state(stage, D3DTSS_COLORARG1 as usize, D3DTA_CONSTANT);
        ff.set_texture_stage_state(stage, D3DTSS_CONSTANT as usize, 0x8040_2010);
    }
    let key = ff.build_ps_key(&states, 0).canonical();
    let mut scratch = ScratchArena::new();
    let ptr = ff.build_ps_stage_constants(&states, key.constant_rows(), &mut scratch);
    // SAFETY: the builder initialized nine 16-byte rows retained in scratch.
    let first = unsafe { core::slice::from_raw_parts(ptr, 144) };
    assert_eq!(&first[..16], &ff.build_ps_constants(&states));
    let expected = [64.0_f32 / 255.0, 32.0 / 255.0, 16.0 / 255.0, 128.0 / 255.0];
    for row in first[16..].as_chunks::<16>().0 {
        for (bytes, expected) in row.as_chunks::<4>().0.iter().zip(expected) {
            assert_eq!(*bytes, expected.to_le_bytes());
        }
    }
    ff.set_texture_stage_state(7, D3DTSS_CONSTANT as usize, 0xFF12_3456);
    assert_eq!(
        key,
        ff.build_ps_key(&states, 0).canonical(),
        "values are not shader identity"
    );
    let next = ff.build_ps_stage_constants(&states, 9, &mut scratch);
    assert_ne!(ptr, next, "queued draws keep immutable constant rows");
    // SAFETY: this second allocation also contains nine initialized rows.
    let second = unsafe { core::slice::from_raw_parts(next, 144) };
    assert_ne!(&first[128..], &second[128..]);
    let short = ff.build_ps_stage_constants(&states, 2, &mut scratch);
    // SAFETY: the requested two initialized rows occupy 32 bytes.
    let short = unsafe { core::slice::from_raw_parts(short, 32) };
    assert_eq!(short, &first[..32]);
}

// ─────────────────────────────────────────────────────────────────────
// World-matrix palette bound
//
// `D3DTS_WORLDMATRIX(i)` accepts i up to 255, but the FF VS constant
// block holds the palette only to `MAX_VERTEX_BLEND_MATRIX_INDEX`, the
// index advertised as `D3DCAPS9::MaxVertexBlendMatrixIndex`. Both the
// row count and the packed section stop there, whatever the title set.
// ─────────────────────────────────────────────────────────────────────

/// Rows of the FF VS constant block a draw can bind.
///
/// The encoder's `ff_vs_constants_mirror` is this many `float4` rows, and its
/// own compile-time assert pins the same number against the advertised index.
const FF_VS_CONST_ROWS: u16 = 256;

/// A key blending `count` matrices, by vertex index or in sequence.
fn blend_key_with(count: u8, indexed: bool) -> super::FfVsKey {
    let flags = if indexed {
        super::FfVsFlags::VERTEX_BLEND_INDEXED
    } else {
        super::FfVsFlags::empty()
    };
    let mut key = make_vs_key(flags, 0);
    key.vertex_blend_count = count;
    key
}

/// Indexed one-weight blending, which reads the palette up to the cap.
fn blend_key() -> super::FfVsKey {
    blend_key_with(2, true)
}

fn state_with_palette_high_water(index: u32) -> FfState {
    let mut state = FfState::new();
    state.set_transform(mtld3d_types::D3DTS_WORLD, &D3DMATRIX::IDENTITY);
    state.set_transform(256 + index, &D3DMATRIX::IDENTITY);
    state
}

#[test]
fn ff_vs_row_count_stops_at_the_advertised_palette_index() {
    let key = blend_key();
    let cap = u16::try_from(super::MAX_VERTEX_BLEND_MATRIX_INDEX).expect("cap fits u16");
    let full = super::FF_VS_PALETTE_BASE_ROW + (cap + 1) * 4;
    // The last index the block holds is packed whole.
    assert_eq!(
        state_with_palette_high_water(u32::from(cap)).ff_vs_row_count(&key),
        full
    );
    // One past it, and the highest index D3D9 accepts, add no rows.
    for index in [u32::from(cap) + 1, 255] {
        let rows = state_with_palette_high_water(index).ff_vs_row_count(&key);
        assert_eq!(rows, full, "D3DTS_WORLDMATRIX({index}) extended the count");
        assert!(
            rows <= FF_VS_CONST_ROWS,
            "D3DTS_WORLDMATRIX({index}) counts past the FF VS constant block"
        );
    }
}

#[test]
fn the_palette_section_packs_no_matrix_past_the_advertised_index() {
    let cap = usize::try_from(super::MAX_VERTEX_BLEND_MATRIX_INDEX).expect("cap fits usize");
    let key = blend_key();
    for index in [cap, cap + 1, 255] {
        let mut state = state_with_palette_high_water(u32::try_from(index).expect("index ≤ 255"));
        // A distinct diagonal in the last matrix the block holds and in the
        // one after it, so the packed bytes name which was taken. The view is
        // identity, so the transpose leaves `m[0]` where it was.
        let mut marked = D3DMATRIX::IDENTITY;
        marked.m[0] = 9.0;
        state.set_transform(256 + u32::try_from(cap).expect("cap fits u32"), &marked);
        let mut past = D3DMATRIX::IDENTITY;
        past.m[0] = 5.0;
        state.set_transform(256 + u32::try_from(cap + 1).expect("cap fits u32"), &past);

        let rows = state.palette_section_rows(&key);
        let expected = u16::try_from((cap + 1) * 4).expect("palette rows fit u16");
        assert_eq!(
            rows, expected,
            "D3DTS_WORLDMATRIX({index}) packed extra rows"
        );
        assert!(
            super::FF_VS_PALETTE_BASE_ROW + rows <= FF_VS_CONST_ROWS,
            "D3DTS_WORLDMATRIX({index}) packs past the FF VS constant block"
        );
        let packed = filled_rows(rows, |dst| state.fill_palette_section(&key, dst));
        assert!(
            (packed[cap * 4][0] - 9.0).abs() < f32::EPSILON,
            "the last matrix the block holds was not packed"
        );
    }
}

#[test]
fn inline_variable_sections_fill_exact_queried_rows() {
    use core::mem::MaybeUninit;

    fn destination(rows: u16) -> Vec<MaybeUninit<[f32; 4]>> {
        vec![MaybeUninit::new([f32::from_bits(0x7fc1_2345); 4]); usize::from(rows)]
    }
    fn assert_filled(rows: &[MaybeUninit<[f32; 4]>]) {
        for row in rows {
            // SAFETY: every test destination was initialized before the fill.
            let row = unsafe { row.assume_init_ref() };
            assert!(row.iter().all(|value| value.to_bits() != 0x7fc1_2345));
        }
    }
    for count in 0..=8 {
        let mut state = FfState::new();
        for slot in 0..count {
            state.set_light(
                slot,
                &mtld3d_types::D3DLIGHT9 {
                    type_: mtld3d_types::D3DLIGHT_DIRECTIONAL,
                    ..mtld3d_types::D3DLIGHT9::default()
                },
            );
            state.set_light_enabled(slot, true);
        }
        let key = lit_vs_key(&state);
        let rows = FfState::lights_section_rows(&key);
        assert_eq!(usize::from(rows), count * 6);
        let mut dst = destination(rows);
        state.fill_lights_section(&key, &mut dst);
        assert_filled(&dst);
    }
    for high in 0..8 {
        let mut state = FfState::new();
        state.tt_active_mask = 1 << high;
        let rows = state.tt_section_rows();
        assert_eq!(usize::from(rows), (high + 1) * 4);
        let mut dst = destination(rows);
        state.fill_tt_section(&mut dst);
        assert_filled(&dst);
    }
    let cap = u16::try_from(super::MAX_VERTEX_BLEND_MATRIX_INDEX).expect("cap fits u16");
    for (key, matrices) in [
        (make_vs_key(super::FfVsFlags::empty(), 0), 0),
        (blend_key_with(1, false), 1),
        (blend_key_with(4, false), 4),
        (blend_key(), cap + 1),
    ] {
        let state = state_with_palette_high_water(7);
        let rows = state.palette_section_rows(&key);
        assert_eq!(rows, matrices * 4);
        let mut dst = destination(rows);
        state.fill_palette_section(&key, &mut dst);
        assert_filled(&dst);
    }
}

/// The warnings the `log` facade delivered in this test process.
///
/// A `static` because the resource is process-wide: the `log` crate takes one
/// logger per process, set once, and the warn-once latches under test write
/// only through it.
static WARNINGS: WarningSink = WarningSink(Mutex::new(Vec::new()));

/// A `log` sink that keeps every warning's text.
struct WarningSink(Mutex<Vec<String>>);

impl log::Log for WarningSink {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::Level::Warn
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            self.0
                .lock()
                .expect("warning sink poisoned")
                .push(record.args().to_string());
        }
    }

    fn flush(&self) {}
}

/// Route this process's warnings into [`WARNINGS`]; later calls keep the first logger.
fn capture_warnings() {
    let _ = log::set_logger(&WARNINGS);
    log::set_max_level(log::LevelFilter::Warn);
}

/// How many captured warnings contain `needle`.
fn warnings_containing(needle: &str) -> usize {
    WARNINGS
        .0
        .lock()
        .expect("warning sink poisoned")
        .iter()
        .filter(|line| line.contains(needle))
        .count()
}

/// A colour argument wider than a byte reads the stage default, not its low byte, and warns once.
#[test]
fn a_colour_argument_wider_than_a_byte_reads_the_stage_default_and_warns_once() {
    use mtld3d_types::{D3DTSS_COLORARG2, texture_stage_state_defaults};
    capture_warnings();
    let mut states = texture_stage_state_defaults(6);
    // The low byte is D3DTA_TEXTURE, which a truncation would read.
    states[D3DTSS_COLORARG2 as usize] = 0x0102;
    let default = texture_stage_state_defaults(6)[D3DTSS_COLORARG2 as usize].to_le_bytes()[0];
    for _ in 0..3 {
        assert_eq!(stage_enum_value(&states, 6, D3DTSS_COLORARG2), default);
    }
    assert_eq!(
        warnings_containing("FF: stage 6 D3DTSS_3 = 0x102 outside its value space"),
        1
    );
}

/// An ARG0 outside the `D3DTA_*` space reads the stage default, as ARG1 and ARG2 do.
#[test]
fn an_arg0_outside_the_argument_space_reads_the_stage_default() {
    use mtld3d_types::{D3DTA_CURRENT, texture_stage_state_defaults};
    capture_warnings();
    let mut states = texture_stage_state_defaults(3);
    let current = u8::try_from(D3DTA_CURRENT).expect("D3DTA_CURRENT fits a byte");
    for ty in [D3DTSS_COLORARG0, D3DTSS_ALPHAARG0] {
        states[ty as usize] = D3DTA_TEXTURE;
        assert_eq!(u32::from(stage_enum_value(&states, 3, ty)), D3DTA_TEXTURE);
        // The low byte is D3DTA_TEXTURE, which a truncation would read.
        states[ty as usize] = 0x0102;
        assert_eq!(stage_enum_value(&states, 3, ty), current);
        assert_eq!(
            warnings_containing(&format!(
                "FF: stage 3 D3DTSS_{ty} = 0x102 outside its value space"
            )),
            1
        );
    }
}

/// A result register other than CURRENT or TEMP reads the stage default, warning once per stage.
#[test]
fn a_result_register_outside_current_and_temp_reads_the_stage_default() {
    use mtld3d_types::{D3DTA_CURRENT, D3DTA_TEMP, D3DTSS_RESULTARG, texture_stage_state_defaults};
    capture_warnings();
    let mut states = texture_stage_state_defaults(5);
    let current = u8::try_from(D3DTA_CURRENT).expect("D3DTA_CURRENT fits a byte");
    states[D3DTSS_RESULTARG as usize] = D3DTA_TEMP;
    assert_eq!(
        u32::from(stage_enum_value(&states, 5, D3DTSS_RESULTARG)),
        D3DTA_TEMP
    );
    assert_eq!(warnings_containing("FF: stage 5 D3DTSS_28 ="), 0);
    states[D3DTSS_RESULTARG as usize] = D3DTA_TEXTURE;
    assert_eq!(stage_enum_value(&states, 5, D3DTSS_RESULTARG), current);
    // TEMP in the low byte of a wider value is not TEMP.
    states[D3DTSS_RESULTARG as usize] = 0x100 | D3DTA_TEMP;
    assert_eq!(stage_enum_value(&states, 5, D3DTSS_RESULTARG), current);
    // The latch is per stage and state, so the second value stays quiet.
    assert_eq!(warnings_containing("FF: stage 5 D3DTSS_28 ="), 1);
    assert_eq!(
        warnings_containing("FF: stage 5 D3DTSS_28 = 0x2 outside its value space"),
        1
    );
}

// ── Which FF writes can move the FF VS source ──
//
// SetLight and LightEnable compare `FfState::vs_source_light_inputs` across
// the write, while SetTransform, MultiplyTransform and SetMaterial never mark
// `VS_SOURCE`. These tests hold each comparison to the key and row count it
// stands in for.

/// The fingerprint a light thunk compares, widened for the tests.
fn light_inputs(state: &FfState) -> u64 {
    u64::from(state.vs_source_light_inputs())
}

/// The transform and material thunks compare nothing: they never mark `VS_SOURCE`.
const fn no_inputs(_: &FfState) -> u64 {
    0
}

/// The FF VS sources a draw could build from `state`: key and row count, as the API sends them.
///
/// One unlit, one lit with specular, and one lit with indexed three-weight
/// blending over a declaration with weights and indices, so every
/// setter-owned input (the light masks, the palette extent) is read by at
/// least one of them.
fn vs_sources(state: &FfState) -> Vec<(super::FfVsKey, u16)> {
    use mtld3d_types::{
        D3DRS_INDEXEDVERTEXBLENDENABLE, D3DRS_LIGHTING, D3DRS_SPECULARENABLE, D3DRS_VERTEXBLEND,
        D3DVBF_3WEIGHTS,
    };
    let plain = FfVsLayout {
        flags: FfVsLayoutFlags::HAS_NORMAL,
        tex_coord_count: 1,
        tex_coord_dims: [2, 0, 0, 0, 0, 0, 0, 0],
        declared_weights_count: 0,
    };
    let blended = FfVsLayout {
        flags: FfVsLayoutFlags::HAS_NORMAL | FfVsLayoutFlags::DECLARED_INDICES,
        declared_weights_count: 3,
        ..plain
    };
    let unlit = rs();
    let mut lit = rs();
    lit[D3DRS_LIGHTING as usize] = 1;
    lit[D3DRS_SPECULARENABLE as usize] = 1;
    let mut blend = lit;
    blend[D3DRS_VERTEXBLEND as usize] = D3DVBF_3WEIGHTS;
    blend[D3DRS_INDEXEDVERTEXBLENDENABLE as usize] = 1;
    [(unlit, plain), (lit, plain), (blend, blended)]
        .iter()
        .map(|(states, layout)| {
            let key = state.build_vs_key(states, *layout, 0b1, [0; 8]);
            let rows = state.ff_vs_row_count(&key);
            (key, rows)
        })
        .collect()
}

/// A matrix whose every element depends on `seed`, including the 4th column.
fn seeded_matrix(seed: f32) -> D3DMATRIX {
    let mut m = D3DMATRIX::IDENTITY;
    for (i, value) in m.m.iter_mut().enumerate() {
        let i = f32::from(u8::try_from(i).expect("16 elements fit u8"));
        *value = (seed * (i + 1.0)).mul_add(0.125, *value);
    }
    m
}

/// A light of type `ty` whose every parameter depends on `seed`.
fn seeded_light(ty: u32, seed: f32) -> mtld3d_types::D3DLIGHT9 {
    use mtld3d_types::{D3DCOLORVALUE, D3DLIGHT9, D3DVECTOR};
    let color = D3DCOLORVALUE {
        r: seed,
        g: seed * 0.5,
        b: seed * 0.25,
        a: seed * 0.125,
    };
    let vector = D3DVECTOR {
        x: seed,
        y: -seed,
        z: seed + 1.0,
    };
    D3DLIGHT9 {
        type_: ty,
        diffuse: color,
        specular: color,
        ambient: color,
        position: vector,
        direction: vector,
        range: seed * 10.0,
        falloff: seed,
        attenuation0: seed,
        attenuation1: seed * 0.5,
        attenuation2: seed * 0.25,
        theta: seed * 0.1,
        phi: seed * 0.2,
    }
}

/// A material whose every parameter depends on `seed`.
fn seeded_material(seed: f32) -> mtld3d_types::D3DMATERIAL9 {
    use mtld3d_types::{D3DCOLORVALUE, D3DMATERIAL9};
    let color = D3DCOLORVALUE {
        r: seed,
        g: seed * 0.5,
        b: seed * 0.25,
        a: seed * 0.125,
    };
    D3DMATERIAL9 {
        diffuse: color,
        ambient: color,
        specular: color,
        emissive: color,
        power: seed * 8.0,
    }
}

/// Lights 0 (POINT) and 1 (SPOT) set and enabled; slot 2 set DIRECTIONAL but disabled.
fn lit_state() -> FfState {
    use mtld3d_types::{D3DLIGHT_DIRECTIONAL, D3DLIGHT_POINT, D3DLIGHT_SPOT};
    let mut state = FfState::new();
    state.set_light_at(0, &seeded_light(D3DLIGHT_POINT, 1.0));
    state.set_light_enabled_at(0, true);
    state.set_light_at(1, &seeded_light(D3DLIGHT_SPOT, 1.0));
    state.set_light_enabled_at(1, true);
    state.set_light_at(2, &seeded_light(D3DLIGHT_DIRECTIONAL, 1.0));
    state
}

/// [`lit_state`] plus an enabled SPOT light at overflow index 100.
fn lit_state_with_overflow() -> FfState {
    let mut state = lit_state();
    state.set_light_at(100, &seeded_light(mtld3d_types::D3DLIGHT_SPOT, 1.0));
    state.set_light_enabled_at(100, true);
    state
}

/// One FF write and the fingerprint its thunk compares across it.
struct FfWrite {
    name: &'static str,
    write: fn(&mut FfState),
    fingerprint: fn(&FfState) -> u64,
}

#[test]
fn vs_source_inputs_move_on_every_key_input_the_ff_setters_write() {
    use mtld3d_types::{D3DLIGHT_DIRECTIONAL, D3DLIGHT_POINT, D3DLIGHT_SPOT};
    let cases: [(fn() -> FfState, FfWrite); 15] = [
        (
            lit_state,
            FfWrite {
                name: "LightEnable turns a set light on",
                write: |s| s.set_light_enabled_at(2, true),
                fingerprint: light_inputs,
            },
        ),
        (
            lit_state,
            FfWrite {
                name: "LightEnable turns a light off",
                write: |s| s.set_light_enabled_at(0, false),
                fingerprint: light_inputs,
            },
        ),
        (
            lit_state,
            FfWrite {
                name: "LightEnable materializes a light on",
                write: |s| s.set_light_enabled_at(5, true),
                fingerprint: light_inputs,
            },
        ),
        (
            lit_state,
            FfWrite {
                name: "SetLight changes POINT to SPOT",
                write: |s| s.set_light_at(0, &seeded_light(D3DLIGHT_SPOT, 1.0)),
                fingerprint: light_inputs,
            },
        ),
        (
            lit_state,
            FfWrite {
                name: "SetLight changes SPOT to DIRECTIONAL",
                write: |s| s.set_light_at(1, &seeded_light(D3DLIGHT_DIRECTIONAL, 1.0)),
                fingerprint: light_inputs,
            },
        ),
        (
            lit_state,
            FfWrite {
                name: "SetLight changes POINT to DIRECTIONAL",
                write: |s| s.set_light_at(0, &seeded_light(D3DLIGHT_DIRECTIONAL, 1.0)),
                fingerprint: light_inputs,
            },
        ),
        (
            lit_state,
            FfWrite {
                name: "SetLight changes SPOT to POINT",
                write: |s| s.set_light_at(1, &seeded_light(D3DLIGHT_POINT, 1.0)),
                fingerprint: light_inputs,
            },
        ),
        (
            lit_state,
            FfWrite {
                name: "SetLight changes an enabled light to type 0",
                write: |s| s.set_light_at(0, &seeded_light(0, 1.0)),
                fingerprint: light_inputs,
            },
        ),
        (
            || {
                let mut state = lit_state();
                state.set_light_at(0, &seeded_light(0, 1.0));
                state
            },
            FfWrite {
                name: "SetLight gives an enabled type-0 light a type",
                write: |s| s.set_light_at(0, &seeded_light(D3DLIGHT_POINT, 1.0)),
                fingerprint: light_inputs,
            },
        ),
        (
            lit_state_with_overflow,
            FfWrite {
                name: "SetLight changes an overflow light's type",
                write: |s| s.set_light_at(100, &seeded_light(D3DLIGHT_DIRECTIONAL, 1.0)),
                fingerprint: light_inputs,
            },
        ),
        (
            lit_state_with_overflow,
            FfWrite {
                name: "LightEnable turns an overflow light off",
                write: |s| s.set_light_enabled_at(100, false),
                fingerprint: light_inputs,
            },
        ),
        (
            lit_state,
            FfWrite {
                name: "LightEnable materializes an overflow light on",
                write: |s| s.set_light_enabled_at(200, true),
                fingerprint: light_inputs,
            },
        ),
        (
            lit_state_with_overflow,
            FfWrite {
                name: "LightEnable ahead of an overflow light shifts its compacted slot",
                write: |s| s.set_light_enabled_at(2, true),
                fingerprint: light_inputs,
            },
        ),
        (
            lit_state_with_overflow,
            FfWrite {
                name: "LightEnable turns a fast-path light off beside an overflow light",
                write: |s| s.set_light_enabled_at(0, false),
                fingerprint: light_inputs,
            },
        ),
        (
            lit_state_with_overflow,
            FfWrite {
                name: "SetLight retypes a fast-path light beside an overflow light",
                write: |s| s.set_light_at(0, &seeded_light(D3DLIGHT_DIRECTIONAL, 1.0)),
                fingerprint: light_inputs,
            },
        ),
    ];
    for (
        setup,
        FfWrite {
            name,
            write,
            fingerprint,
        },
    ) in cases
    {
        let mut state = setup();
        let inputs = fingerprint(&state);
        let sources = vs_sources(&state);
        write(&mut state);
        assert_ne!(
            vs_sources(&state),
            sources,
            "{name}: the case does not change the FF VS source, so it pins nothing"
        );
        assert_ne!(
            fingerprint(&state),
            inputs,
            "{name}: the FF VS source changed but the setter's fingerprint did not, so the \
             write would not mark VS_SOURCE"
        );
    }
}

#[test]
fn vs_source_inputs_hold_across_value_only_ff_writes() {
    use mtld3d_types::{
        D3DLIGHT_DIRECTIONAL, D3DLIGHT_POINT, D3DLIGHT_SPOT, D3DTS_PROJECTION, D3DTS_TEXTURE0,
        D3DTS_VIEW, D3DTS_WORLD,
    };
    let writes = [
        FfWrite {
            name: "SetTransform WORLD",
            write: |s| {
                s.set_transform(D3DTS_WORLD, &seeded_matrix(2.0));
            },
            fingerprint: no_inputs,
        },
        FfWrite {
            name: "SetTransform WORLDMATRIX under the high water",
            write: |s| {
                s.set_transform(D3DTS_WORLD + 2, &seeded_matrix(2.0));
            },
            fingerprint: no_inputs,
        },
        FfWrite {
            name: "SetTransform WORLDMATRIX raises the high water",
            write: |s| {
                s.set_transform(D3DTS_WORLD + 9, &seeded_matrix(2.0));
            },
            fingerprint: no_inputs,
        },
        FfWrite {
            name: "MultiplyTransform WORLDMATRIX past the blending cap",
            write: |s| {
                s.multiply_transform(D3DTS_WORLD + 200, &seeded_matrix(2.0));
            },
            fingerprint: no_inputs,
        },
        FfWrite {
            name: "SetTransform VIEW",
            write: |s| {
                s.set_transform(D3DTS_VIEW, &seeded_matrix(2.0));
            },
            fingerprint: no_inputs,
        },
        FfWrite {
            name: "SetTransform PROJECTION",
            write: |s| {
                s.set_transform(D3DTS_PROJECTION, &seeded_matrix(2.0));
            },
            fingerprint: no_inputs,
        },
        FfWrite {
            name: "SetTransform TEXTURE0",
            write: |s| {
                s.set_transform(D3DTS_TEXTURE0, &seeded_matrix(2.0));
            },
            fingerprint: no_inputs,
        },
        FfWrite {
            name: "MultiplyTransform VIEW",
            write: |s| {
                s.multiply_transform(D3DTS_VIEW, &seeded_matrix(2.0));
            },
            fingerprint: no_inputs,
        },
        FfWrite {
            name: "MultiplyTransform WORLD",
            write: |s| {
                s.multiply_transform(D3DTS_WORLD, &seeded_matrix(2.0));
            },
            fingerprint: no_inputs,
        },
        FfWrite {
            name: "SetMaterial",
            write: |s| s.set_material(&seeded_material(2.0)),
            fingerprint: no_inputs,
        },
        FfWrite {
            name: "SetLight keeps an active light's type",
            write: |s| s.set_light_at(0, &seeded_light(D3DLIGHT_POINT, 2.0)),
            fingerprint: light_inputs,
        },
        FfWrite {
            name: "SetLight retypes a disabled light",
            write: |s| s.set_light_at(2, &seeded_light(D3DLIGHT_SPOT, 2.0)),
            fingerprint: light_inputs,
        },
        FfWrite {
            name: "LightEnable repeats an enable",
            write: |s| s.set_light_enabled_at(1, true),
            fingerprint: light_inputs,
        },
        FfWrite {
            name: "LightEnable materializes a light off",
            write: |s| s.set_light_enabled_at(6, false),
            fingerprint: light_inputs,
        },
        FfWrite {
            name: "SetLight keeps an overflow light's type",
            write: |s| s.set_light_at(100, &seeded_light(D3DLIGHT_SPOT, 2.0)),
            fingerprint: light_inputs,
        },
        FfWrite {
            name: "SetLight retypes a disabled overflow light",
            write: |s| s.set_light_at(101, &seeded_light(D3DLIGHT_DIRECTIONAL, 2.0)),
            fingerprint: light_inputs,
        },
    ];
    for (setup_name, setup) in [
        ("fast path", lit_state as fn() -> FfState),
        ("overflow", lit_state_with_overflow),
    ] {
        for FfWrite {
            name,
            write,
            fingerprint,
        } in &writes
        {
            let mut state = setup();
            // Palette high water 3, and a disabled overflow light at 101, so
            // the writes under the high water and the disabled retype have
            // something to leave alone.
            state.set_transform(D3DTS_WORLD + 3, &D3DMATRIX::IDENTITY);
            state.set_light_at(101, &seeded_light(D3DLIGHT_POINT, 1.0));
            let inputs = fingerprint(&state);
            let sources = vs_sources(&state);
            write(&mut state);
            assert_eq!(
                vs_sources(&state),
                sources,
                "{setup_name}, {name}: the write changed the FF VS source"
            );
            assert_eq!(
                fingerprint(&state),
                inputs,
                "{setup_name}, {name}: the write leaves the FF VS source alone but would mark \
                 VS_SOURCE"
            );
        }
    }
}

/// Drift guard: a write that leaves its setter's fingerprint alone leaves the FF VS source alone.
///
/// Holds for every transform, material and light write, over the key and the
/// row count, each write judged by the fingerprint its thunk compares. A
/// deterministic walk over writes that vary every matrix slot, every material
/// and light parameter, every light type and enable. It runs once on the
/// fast-path slots alone and once with overflow indices mixed in, since the
/// light fingerprint encodes the two cases differently and a state never
/// returns from the second to the first; the second walk can enable more
/// than eight lights, so the compaction's truncation is exercised too. A new
/// key input that one of these setters writes, and that its fingerprint does
/// not cover, fails here.
#[test]
fn unchanged_vs_source_inputs_imply_an_unchanged_vs_source() {
    walk_ff_writes(&[0, 1, 3, 7], 0x2545_f491_4f6c_dd1d);
    walk_ff_writes(&[0, 1, 2, 3, 4, 5, 6, 7, 9, 150], 0x9e37_79b9_7f4a_7c15);
}

/// One walk of [`unchanged_vs_source_inputs_imply_an_unchanged_vs_source`] over `light_indices`.
fn walk_ff_writes(light_indices: &[u32], mut rng: u64) {
    use mtld3d_types::{D3DTS_PROJECTION, D3DTS_TEXTURE0, D3DTS_VIEW, D3DTS_WORLD};
    const TRANSFORMS: [u32; 7] = [
        D3DTS_WORLD,
        D3DTS_WORLD + 1,
        D3DTS_WORLD + 7,
        D3DTS_WORLD + 60,
        D3DTS_VIEW,
        D3DTS_PROJECTION,
        D3DTS_TEXTURE0 + 1,
    ];
    // Zero and 4 store a light that lights nothing; the valid types come
    // three times so the walk still spends time past the eight active lights.
    const LIGHT_TYPES: [u32; 11] = [0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 4];
    let mut next = |bound: usize| {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(rng >> 33).expect("31 bits fit usize") % bound
    };
    let mut state = FfState::new();
    let (mut held, mut moved, mut truncated) = (0u32, 0u32, 0u32);
    for step in 0..4000 {
        let seed = f32::from(u8::try_from(next(8)).expect("under 8")) * 0.5;
        let op = next(5);
        let fingerprint: fn(&FfState) -> u64 = match op {
            0..=2 => no_inputs,
            _ => light_inputs,
        };
        let inputs = fingerprint(&state);
        let sources = vs_sources(&state);
        let what = match op {
            0 => {
                let slot = TRANSFORMS[next(TRANSFORMS.len())];
                state.set_transform(slot, &seeded_matrix(seed));
                format!("SetTransform({slot})")
            }
            1 => {
                let slot = TRANSFORMS[next(TRANSFORMS.len())];
                state.multiply_transform(slot, &seeded_matrix(seed));
                format!("MultiplyTransform({slot})")
            }
            2 => {
                state.set_material(&seeded_material(seed));
                "SetMaterial".to_owned()
            }
            3 => {
                let index = light_indices[next(light_indices.len())];
                let ty = LIGHT_TYPES[next(LIGHT_TYPES.len())];
                state.set_light_at(index, &seeded_light(ty, seed));
                format!("SetLight({index}, type {ty})")
            }
            _ => {
                let index = light_indices[next(light_indices.len())];
                // Bias toward enabling so the walk spends time with many
                // lights on, past the eight the compaction keeps.
                let on = next(6) != 0;
                state.set_light_enabled_at(index, on);
                format!("LightEnable({index}, {on})")
            }
        };
        let enabled = light_indices
            .iter()
            .filter(|&&index| {
                state.is_light_enabled_at(index)
                    && state.get_light_at(index).is_some_and(|l| {
                        (mtld3d_types::D3DLIGHT_POINT..=mtld3d_types::D3DLIGHT_DIRECTIONAL)
                            .contains(&l.type_)
                    })
            })
            .count();
        if enabled > super::MAX_ACTIVE_LIGHTS as usize {
            truncated += 1;
        }
        if fingerprint(&state) == inputs {
            held += 1;
            assert_eq!(
                vs_sources(&state),
                sources,
                "step {step}, {what}: the FF VS source changed but the setter's fingerprint did \
                 not"
            );
        } else {
            moved += 1;
        }
    }
    assert!(
        held > 1000 && moved > 100,
        "the walk over {light_indices:?} must exercise both outcomes: {held} held, {moved} moved"
    );
    if light_indices.len() > super::MAX_ACTIVE_LIGHTS as usize {
        assert!(
            truncated > 300,
            "the walk over {light_indices:?} must run past {} active lights: {truncated} steps did",
            super::MAX_ACTIVE_LIGHTS
        );
    }
}

/// `MultiplyTransform` left-multiplies the existing transform (`New = pMatrix * Old`).
#[test]
fn multiply_transform_left_multiplies_existing_matrix() {
    use mtld3d_types::{D3DTS_PROJECTION, D3DTS_TEXTURE0, D3DTS_VIEW, D3DTS_WORLD};

    let mut parent = D3DMATRIX::IDENTITY;
    parent.m[12] = 10.0;
    let mut child = D3DMATRIX::IDENTITY;
    child.m[0] = 2.0;
    // Row vectors: v * (child * parent) scales first, so the parent's
    // translation stays 10. The other order would scale it to 20.
    let mut expected = parent;
    expected.m[0] = 2.0;
    for slot in [
        D3DTS_VIEW,
        D3DTS_PROJECTION,
        D3DTS_TEXTURE0,
        D3DTS_WORLD,
        D3DTS_WORLD + 1,
    ] {
        let mut state = FfState::new();
        assert!(state.set_transform(slot, &parent));
        assert!(state.multiply_transform(slot, &child));
        let got = state.transform(slot).expect("honoured slot");
        assert_eq!(
            got.m.map(f32::to_bits),
            expected.m.map(f32::to_bits),
            "D3DTS_{slot}"
        );
    }
}

/// An unhonoured `D3DTS_*` index is dropped, warned once per index, and marks nothing.
///
/// `SetTransform` and `MultiplyTransform` keep separate latches, so the second
/// setter still warns for an index the first one already reported.
#[test]
fn an_unhonoured_transform_index_is_dropped_and_warned_once_per_setter_and_index() {
    capture_warnings();
    let mut state = FfState::new();
    let _ = state.take_ff_vs_dirty();
    for _ in 0..3 {
        assert!(!state.set_transform(1000, &D3DMATRIX::IDENTITY));
        assert!(!state.multiply_transform(1000, &D3DMATRIX::IDENTITY));
    }
    assert!(!state.set_transform(1001, &D3DMATRIX::IDENTITY));
    assert!(
        state.take_ff_vs_dirty().is_empty(),
        "a dropped value marks no section"
    );
    assert_eq!(
        warnings_containing("SetTransform: D3DTS_1000 not honoured"),
        1
    );
    assert_eq!(
        warnings_containing("MultiplyTransform: D3DTS_1000 not honoured"),
        1
    );
    assert_eq!(
        warnings_containing("SetTransform: D3DTS_1001 not honoured"),
        1
    );
}

/// `set_material` stores every field of the material and marks the material section.
#[test]
fn set_material_stores_every_field_and_marks_the_material_section() {
    use mtld3d_types::{D3DCOLORVALUE, D3DMATERIAL9};
    let color = |base: f32| D3DCOLORVALUE {
        r: base,
        g: base + 1.0,
        b: base + 2.0,
        a: base + 3.0,
    };
    let material = D3DMATERIAL9 {
        diffuse: color(1.0),
        ambient: color(5.0),
        specular: color(9.0),
        emissive: color(13.0),
        power: 17.0,
    };
    let mut state = FfState::new();
    let _ = state.take_ff_vs_dirty();
    state.set_material(&material);
    let bits = |m: &D3DMATERIAL9| {
        [m.diffuse, m.ambient, m.specular, m.emissive]
            .iter()
            .flat_map(|c| [c.r, c.g, c.b, c.a])
            .chain([m.power])
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(state.material()), bits(&material));
    assert_eq!(state.take_ff_vs_dirty(), super::FfVsDirty::MATERIAL);
}

#[test]
fn texture_stage_state_indices_clamp_into_the_table() {
    assert_eq!(LAST_TEXTURE_STAGE, 7);
    for (stage, ty) in [(0, 1), (7, 1), (7, 32), (3, 32)] {
        assert!(texture_stage_state_in_table(stage, ty), "{stage}/{ty}");
        assert_eq!(clamp_texture_stage_state(stage, ty), (stage, ty));
    }
    for (stage, ty, clamped) in [
        (8, 1, (7, 1)),
        (u32::MAX, 32, (7, 32)),
        (0, 0, (0, 32)),
        (0, 33, (0, 32)),
        (7, u32::MAX, (7, 32)),
        (8, 0, (7, 32)),
    ] {
        assert!(!texture_stage_state_in_table(stage, ty), "{stage}/{ty}");
        assert_eq!(
            clamp_texture_stage_state(stage, ty),
            clamped,
            "{stage}/{ty}"
        );
    }
}

/// State on a stage past the first `D3DTOP_DISABLE` leaves the pixel key.
///
/// The operations, arguments, result register, bound texture and projected
/// flag of stages the cascade never reaches key nothing, so two devices that
/// differ only there build equal keys, with the cascade ending where the VS
/// key ends it.
#[test]
fn ps_key_ignores_stages_past_the_first_disable() {
    use mtld3d_types::{
        D3DTA_TEMP, D3DTOP_ADD, D3DTOP_SELECTARG1, D3DTSS_ALPHAARG1, D3DTSS_COLORARG1,
        D3DTSS_RESULTARG, D3DTTFF_COUNT3, D3DTTFF_PROJECTED,
    };
    let leftover = |ff: &mut FfState, stage: usize| {
        for (ty, value) in [
            (D3DTSS_COLOROP, D3DTOP_ADD),
            (D3DTSS_COLORARG1, D3DTA_TEXTURE),
            (D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
            (D3DTSS_ALPHAARG1, D3DTA_TEXTURE),
            (D3DTSS_RESULTARG, D3DTA_TEMP),
            (
                D3DTSS_TEXTURETRANSFORMFLAGS,
                D3DTTFF_COUNT3 | D3DTTFF_PROJECTED,
            ),
        ] {
            ff.set_texture_stage_state(stage, ty as usize, value);
        }
    };
    // Stage 1 keeps its default DISABLE, so stages 1..8 are past the cascade.
    let mut plain = FfState::new();
    plain.set_texture_stage_state(0, D3DTSS_COLOROP as usize, D3DTOP_MODULATE);
    let mut stale = FfState::new();
    stale.set_texture_stage_state(0, D3DTSS_COLOROP as usize, D3DTOP_MODULATE);
    // Stage 1's own arguments and flags, and the whole of stage 2.
    stale.set_texture_stage_state(1, D3DTSS_COLORARG1 as usize, D3DTA_TEXTURE);
    stale.set_texture_stage_state(
        1,
        D3DTSS_TEXTURETRANSFORMFLAGS as usize,
        D3DTTFF_COUNT3 | D3DTTFF_PROJECTED,
    );
    leftover(&mut stale, 2);
    let (plain, stale) = (
        plain.build_ps_key(&rs(), 0b001),
        stale.build_ps_key(&rs(), 0b111),
    );
    assert_eq!(plain, stale, "stages 1.. past stage 1's DISABLE");
    assert_eq!(plain.canonical(), stale.canonical());
}

/// The same state before the first `D3DTOP_DISABLE` keys a different pixel shader.
#[test]
fn ps_key_keeps_stages_before_the_first_disable() {
    use mtld3d_types::{D3DTOP_ADD, D3DTTFF_COUNT3, D3DTTFF_PROJECTED};
    let mut plain = FfState::new();
    plain.set_texture_stage_state(0, D3DTSS_COLOROP as usize, D3DTOP_MODULATE);
    let mut changed = FfState::new();
    changed.set_texture_stage_state(0, D3DTSS_COLOROP as usize, D3DTOP_ADD);
    assert_ne!(
        plain.build_ps_key(&rs(), 0b1).canonical(),
        changed.build_ps_key(&rs(), 0b1).canonical(),
        "stage 0's operation"
    );
    let mut projected = FfState::new();
    projected.set_texture_stage_state(0, D3DTSS_COLOROP as usize, D3DTOP_MODULATE);
    projected.set_texture_stage_state(
        0,
        D3DTSS_TEXTURETRANSFORMFLAGS as usize,
        D3DTTFF_COUNT3 | D3DTTFF_PROJECTED,
    );
    let key = projected.build_ps_key(&rs(), 0b1).canonical();
    assert_eq!(key.tt_projected_mask, 0b1, "stage 0's projected bit");
    assert_ne!(plain.build_ps_key(&rs(), 0b1).canonical(), key);
    assert_ne!(
        plain.build_ps_key(&rs(), 0b0).canonical(),
        plain.build_ps_key(&rs(), 0b1).canonical(),
        "stage 0's bound texture"
    );
}

/// A `D3DTOP_DISABLE` on stage 0 ends the cascade before any stage, which keys nothing past it.
#[test]
fn ps_key_with_stage_zero_disabled_keys_no_stage_state() {
    use mtld3d_types::{
        D3DTOP_ADD, D3DTOP_DISABLE, D3DTSS_COLORARG1, D3DTTFF_COUNT2, D3DTTFF_PROJECTED,
    };
    let mut plain = FfState::new();
    plain.set_texture_stage_state(0, D3DTSS_COLOROP as usize, D3DTOP_DISABLE);
    let mut stale = FfState::new();
    stale.set_texture_stage_state(0, D3DTSS_COLOROP as usize, D3DTOP_DISABLE);
    stale.set_texture_stage_state(0, D3DTSS_COLORARG1 as usize, D3DTA_TEXTURE);
    stale.set_texture_stage_state(
        0,
        D3DTSS_TEXTURETRANSFORMFLAGS as usize,
        D3DTTFF_COUNT2 | D3DTTFF_PROJECTED,
    );
    stale.set_texture_stage_state(1, D3DTSS_COLOROP as usize, D3DTOP_ADD);
    let raw = stale.build_ps_key(&rs(), 0b11);
    assert_eq!(plain.build_ps_key(&rs(), 0), raw);
    assert_eq!(raw.tt_projected_mask, 0);
    assert_eq!(raw.sampled_stage_mask(), 0);
    let key = raw.canonical();
    assert_eq!(plain.build_ps_key(&rs(), 0).canonical(), key);
    assert_eq!(key.tt_projected_mask, 0);
    assert_eq!(key.sampled_stage_mask(), 0);
}

/// One stage-state write: stage, `D3DTSS_*` type and value.
type StageWrite = (usize, u32, u32);

/// The raw and canonical pixel keys of `writes` on a fresh state with the `bound` textures.
fn ps_keys(writes: &[StageWrite], bound: u8) -> (FfPsKey, FfPsKey) {
    let mut ff = FfState::new();
    for &(stage, ty, value) in writes {
        ff.set_texture_stage_state(stage, ty as usize, value);
    }
    (
        ff.build_ps_key(&rs(), bound),
        ff.build_ps_key(&rs(), bound).canonical(),
    )
}

fn emit_ps(key: &FfPsKey) -> String {
    emit_ps_ff(key, VariantKey::default())
}

/// Two states that differ in one field the cascade does not read build one key.
///
/// That key emits the text each state's raw key emits.
fn assert_one_ps_key(a: (&[StageWrite], u8), b: (&[StageWrite], u8)) {
    let (raw_a, key_a) = ps_keys(a.0, a.1);
    let (raw_b, key_b) = ps_keys(b.0, b.1);
    assert_ne!(
        raw_a, raw_b,
        "the two states key apart before the canonical pass"
    );
    assert_eq!(key_a, key_b);
    assert_eq!(emit_ps(&key_a), emit_ps(&raw_a));
    assert_eq!(emit_ps(&key_b), emit_ps(&raw_b));
}

/// Two states that differ in one field the cascade reads build two keys and two shaders.
fn assert_ps_keys_apart(a: (&[StageWrite], u8), b: (&[StageWrite], u8)) {
    let (raw_a, key_a) = ps_keys(a.0, a.1);
    let (raw_b, key_b) = ps_keys(b.0, b.1);
    assert_ne!(key_a, key_b);
    assert_ne!(emit_ps(&key_a), emit_ps(&key_b));
    assert_eq!(emit_ps(&key_a), emit_ps(&raw_a));
    assert_eq!(emit_ps(&key_b), emit_ps(&raw_b));
}

#[test]
fn an_argument_the_operation_does_not_read_keys_nothing() {
    use mtld3d_types::{D3DTA_DIFFUSE, D3DTA_SPECULAR, D3DTOP_SELECTARG1, D3DTSS_COLORARG2};
    let with = |op: u32, arg2: u32| [(0, D3DTSS_COLOROP, op), (0, D3DTSS_COLORARG2, arg2)];
    assert_one_ps_key(
        (&with(D3DTOP_SELECTARG1, D3DTA_DIFFUSE), 1),
        (&with(D3DTOP_SELECTARG1, D3DTA_SPECULAR), 1),
    );
    assert_ps_keys_apart(
        (&with(D3DTOP_MODULATE, D3DTA_DIFFUSE), 1),
        (&with(D3DTOP_MODULATE, D3DTA_SPECULAR), 1),
    );
}

#[test]
fn a_color_operation_that_names_a_missing_texture_ends_the_cascade() {
    use mtld3d_types::{
        D3DTA_ALPHAREPLICATE, D3DTA_COMPLEMENT, D3DTA_CURRENT, D3DTA_DIFFUSE, D3DTA_SPECULAR,
        D3DTA_TEXTURE, D3DTA_TFACTOR, D3DTOP_ADD, D3DTOP_BLENDTEXTUREALPHA, D3DTOP_DISABLE,
        D3DTOP_LERP, D3DTOP_SELECTARG1, D3DTOP_SELECTARG2, D3DTSS_ALPHAARG1, D3DTSS_COLORARG1,
        D3DTSS_COLORARG2,
    };
    let modulate = [(0, D3DTSS_COLORARG2, D3DTA_DIFFUSE)];
    let add = [
        (0, D3DTSS_COLOROP, D3DTOP_ADD),
        (0, D3DTSS_COLORARG2, D3DTA_SPECULAR),
    ];
    let lerp = [
        (0, D3DTSS_COLOROP, D3DTOP_LERP),
        (0, D3DTSS_COLORARG0, D3DTA_SPECULAR),
    ];
    let disabled = [(0, D3DTSS_COLOROP, D3DTOP_DISABLE)];
    assert_one_ps_key((&modulate, 0), (&disabled, 0));
    assert_one_ps_key((&add, 0), (&disabled, 0));
    assert_one_ps_key((&lerp, 0), (&disabled, 0));
    assert_ps_keys_apart((&modulate, 1), (&add, 1));

    // Neither the alpha operation of the stage nor the stage behind it runs.
    let behind = |color_op: u32, arguments: [u32; 2], alpha: u32| {
        [
            (0, D3DTSS_COLOROP, color_op),
            (0, D3DTSS_COLORARG1, arguments[0]),
            (0, D3DTSS_COLORARG2, arguments[1]),
            (0, D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
            (0, D3DTSS_ALPHAARG1, alpha),
            (1, D3DTSS_COLOROP, D3DTOP_SELECTARG1),
            (1, D3DTSS_COLORARG1, D3DTA_TFACTOR),
        ]
    };
    for modifiers in [0, D3DTA_COMPLEMENT, D3DTA_ALPHAREPLICATE] {
        let texture = D3DTA_TEXTURE | modifiers;
        let first = behind(D3DTOP_SELECTARG1, [texture, D3DTA_DIFFUSE], D3DTA_TFACTOR);
        assert_one_ps_key((&first, 0b10), (&disabled, 0));
        let second = behind(D3DTOP_ADD, [D3DTA_DIFFUSE, texture], D3DTA_TFACTOR);
        assert_one_ps_key((&second, 0b10), (&disabled, 0));
    }

    // An argument the operation leaves out, the alpha operation and a blend by
    // the alpha of the texture leave the cascade as it is.
    let [diffuse, texture] = [D3DTA_DIFFUSE, D3DTA_TEXTURE];
    for goes_on in [
        behind(D3DTOP_SELECTARG1, [diffuse, texture], D3DTA_CURRENT),
        behind(D3DTOP_SELECTARG2, [texture, diffuse], D3DTA_CURRENT),
        behind(D3DTOP_SELECTARG1, [diffuse, diffuse], texture),
        behind(D3DTOP_BLENDTEXTUREALPHA, [diffuse, diffuse], D3DTA_CURRENT),
    ] {
        assert_ps_keys_apart((&goes_on, 0), (&disabled, 0));
        let factor = ps_keys(&goes_on, 0).1.constant_rows();
        assert_eq!(factor, 1, "the stage behind it runs");
    }
}

#[test]
fn an_alpha_the_stage_keeps_or_the_colour_writes_keys_nothing() {
    use mtld3d_types::{
        D3DTA_DIFFUSE, D3DTA_SPECULAR, D3DTOP_ADD, D3DTOP_DISABLE, D3DTOP_DOTPRODUCT3,
        D3DTSS_ALPHAARG1,
    };
    let disabled = |arg1: u32| {
        [
            (0, D3DTSS_ALPHAOP, D3DTOP_DISABLE),
            (0, D3DTSS_ALPHAARG1, arg1),
        ]
    };
    assert_one_ps_key(
        (&disabled(D3DTA_DIFFUSE), 1),
        (&disabled(D3DTA_SPECULAR), 1),
    );
    let enabled = |arg1: u32| {
        [
            (0, D3DTSS_ALPHAOP, D3DTOP_MODULATE),
            (0, D3DTSS_ALPHAARG1, arg1),
        ]
    };
    assert_ps_keys_apart((&enabled(D3DTA_DIFFUSE), 1), (&enabled(D3DTA_SPECULAR), 1));
    let dot3 = |alpha_op: u32| {
        [
            (0, D3DTSS_COLOROP, D3DTOP_DOTPRODUCT3),
            (0, D3DTSS_ALPHAOP, alpha_op),
        ]
    };
    assert_one_ps_key((&dot3(D3DTOP_MODULATE), 1), (&dot3(D3DTOP_ADD), 1));
    let modulate = |alpha_op: u32| [(0, D3DTSS_ALPHAOP, alpha_op)];
    assert_ps_keys_apart((&modulate(D3DTOP_MODULATE), 1), (&modulate(D3DTOP_ADD), 1));
}

#[test]
fn an_alpha_writing_its_own_register_back_keys_as_a_kept_alpha() {
    use mtld3d_types::{
        D3DTA_CURRENT, D3DTA_DIFFUSE, D3DTA_TEMP, D3DTOP_ADD, D3DTOP_DISABLE, D3DTOP_SELECTARG1,
        D3DTSS_ALPHAARG1, D3DTSS_COLORARG1, D3DTSS_RESULTARG,
    };
    let alpha = |op: u32, arg1: u32| [(0, D3DTSS_ALPHAOP, op), (0, D3DTSS_ALPHAARG1, arg1)];
    assert_one_ps_key(
        (&alpha(D3DTOP_SELECTARG1, D3DTA_CURRENT), 1),
        (&alpha(D3DTOP_DISABLE, D3DTA_CURRENT), 1),
    );
    assert_ps_keys_apart(
        (&alpha(D3DTOP_SELECTARG1, D3DTA_DIFFUSE), 1),
        (&alpha(D3DTOP_DISABLE, D3DTA_DIFFUSE), 1),
    );
    // A temporary whose only reader is such an alpha stays read, so the stage
    // writing it stays emitted.
    let temp = |op: u32| {
        [
            (0, D3DTSS_RESULTARG, D3DTA_TEMP),
            (0, D3DTSS_ALPHAOP, op),
            (0, D3DTSS_ALPHAARG1, D3DTA_TEMP),
            (1, D3DTSS_COLOROP, D3DTOP_ADD),
            (1, D3DTSS_COLORARG1, D3DTA_DIFFUSE),
            (1, D3DTSS_RESULTARG, D3DTA_TEMP),
            (1, D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
            (1, D3DTSS_ALPHAARG1, D3DTA_TEMP),
        ]
    };
    let (_, key) = ps_keys(&temp(D3DTOP_SELECTARG1), 1);
    assert!(emit_ps(&key).contains("float4 temp = "));
    assert_one_ps_key((&temp(D3DTOP_SELECTARG1), 1), (&temp(D3DTOP_DISABLE), 1));
    // With another reader, every such alpha keys as kept.
    let reads_temp = [
        (1, D3DTSS_COLOROP, D3DTOP_SELECTARG1),
        (1, D3DTSS_COLORARG1, D3DTA_TEMP),
    ];
    let with_reader = |op: u32| [temp(op).as_slice(), &reads_temp].concat();
    assert_one_ps_key(
        (&with_reader(D3DTOP_SELECTARG1), 1),
        (&with_reader(D3DTOP_DISABLE), 1),
    );
    // The temporary is not a stage writing CURRENT's own register.
    let current = |op: u32| [(0, D3DTSS_ALPHAOP, op), (0, D3DTSS_ALPHAARG1, D3DTA_TEMP)];
    assert_ps_keys_apart(
        (&current(D3DTOP_SELECTARG1), 1),
        (&current(D3DTOP_DISABLE), 1),
    );
}

#[test]
fn a_texture_the_cascade_does_not_sample_keys_nothing() {
    use mtld3d_types::{
        D3DTA_DIFFUSE, D3DTOP_SELECTARG1, D3DTSS_ALPHAARG1, D3DTSS_COLORARG1, D3DTTFF_COUNT3,
        D3DTTFF_PROJECTED,
    };
    let select = |arg: u32| {
        [
            (0, D3DTSS_COLOROP, D3DTOP_SELECTARG1),
            (0, D3DTSS_COLORARG1, arg),
            (0, D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
            (0, D3DTSS_ALPHAARG1, arg),
        ]
    };
    assert_one_ps_key((&select(D3DTA_DIFFUSE), 1), (&select(D3DTA_DIFFUSE), 0));
    assert_ps_keys_apart((&select(D3DTA_TEXTURE), 1), (&select(D3DTA_TEXTURE), 0));
    // Only the sampled stages bind and declare a texture.
    assert_eq!(ps_keys(&select(D3DTA_DIFFUSE), 1).1.sampled_stage_mask(), 0);
    assert_eq!(ps_keys(&select(D3DTA_TEXTURE), 1).1.sampled_stage_mask(), 1);
    // Only a sampled stage divides its coordinate.
    let projected = |arg: u32| {
        [
            select(arg).as_slice(),
            &[(
                0,
                D3DTSS_TEXTURETRANSFORMFLAGS,
                D3DTTFF_COUNT3 | D3DTTFF_PROJECTED,
            )],
        ]
        .concat()
    };
    assert_one_ps_key((&select(D3DTA_DIFFUSE), 1), (&projected(D3DTA_DIFFUSE), 1));
    assert_ps_keys_apart((&select(D3DTA_TEXTURE), 1), (&projected(D3DTA_TEXTURE), 1));
}

#[test]
fn a_bump_stage_whose_next_stage_does_not_sample_keys_as_a_silent_stage() {
    use mtld3d_types::{D3DTA_DIFFUSE, D3DTOP_SELECTARG1, D3DTSS_COLORARG1};
    // The bump stage's own argument names no texture, so it stays a bump
    // stage with or without one.
    let pair = |bump: u32, next_arg: u32| {
        [
            (0, D3DTSS_COLOROP, bump),
            (0, D3DTSS_COLORARG1, D3DTA_DIFFUSE),
            (1, D3DTSS_COLOROP, D3DTOP_SELECTARG1),
            (1, D3DTSS_COLORARG1, next_arg),
        ]
    };
    assert_one_ps_key(
        (&pair(D3DTOP_BUMPENVMAP, D3DTA_DIFFUSE), 0b11),
        (&pair(D3DTOP_BUMPENVMAPLUMINANCE, D3DTA_DIFFUSE), 0b11),
    );
    assert_one_ps_key(
        (&pair(D3DTOP_BUMPENVMAP, D3DTA_DIFFUSE), 0b11),
        (&pair(D3DTOP_BUMPENVMAP, D3DTA_DIFFUSE), 0b10),
    );
    assert_ps_keys_apart(
        (&pair(D3DTOP_BUMPENVMAP, D3DTA_TEXTURE), 0b11),
        (&pair(D3DTOP_BUMPENVMAPLUMINANCE, D3DTA_TEXTURE), 0b11),
    );
    assert_ps_keys_apart(
        (&pair(D3DTOP_BUMPENVMAP, D3DTA_TEXTURE), 0b11),
        (&pair(D3DTOP_BUMPENVMAP, D3DTA_TEXTURE), 0b10),
    );
}

#[test]
fn a_stage_writing_a_temporary_nothing_reads_keys_as_a_silent_stage() {
    use mtld3d_types::{
        D3DTA_DIFFUSE, D3DTA_SPECULAR, D3DTA_TEMP, D3DTOP_ADD, D3DTOP_SELECTARG1, D3DTSS_COLORARG1,
        D3DTSS_COLORARG2, D3DTSS_RESULTARG,
    };
    let temp = |op: u32, arg2: u32| {
        [
            (0, D3DTSS_COLOROP, op),
            (0, D3DTSS_COLORARG1, D3DTA_DIFFUSE),
            (0, D3DTSS_COLORARG2, arg2),
            (0, D3DTSS_RESULTARG, D3DTA_TEMP),
            (1, D3DTSS_COLOROP, D3DTOP_SELECTARG1),
            (1, D3DTSS_COLORARG1, D3DTA_DIFFUSE),
        ]
    };
    assert_one_ps_key(
        (&temp(D3DTOP_MODULATE, D3DTA_DIFFUSE), 1),
        (&temp(D3DTOP_ADD, D3DTA_SPECULAR), 0),
    );
    let read = |op: u32, arg2: u32| {
        [
            temp(op, arg2).as_slice(),
            &[(1, D3DTSS_COLORARG1, D3DTA_TEMP)],
        ]
        .concat()
    };
    assert_ps_keys_apart(
        (&read(D3DTOP_MODULATE, D3DTA_DIFFUSE), 1),
        (&read(D3DTOP_ADD, D3DTA_SPECULAR), 1),
    );
}

#[test]
fn operations_written_as_another_key_as_that_operation() {
    use mtld3d_types::{
        D3DTA_DIFFUSE, D3DTA_SPECULAR, D3DTA_TFACTOR, D3DTOP_ADD, D3DTOP_BLENDTEXTUREALPHA,
        D3DTOP_BLENDTEXTUREALPHAPM, D3DTOP_SELECTARG1, D3DTOP_SELECTARG2, D3DTSS_COLORARG1,
        D3DTSS_COLORARG2,
    };
    let op = |op: u32, arg1: u32, arg2: u32| {
        [
            (0, D3DTSS_COLOROP, op),
            (0, D3DTSS_COLORARG1, arg1),
            (0, D3DTSS_COLORARG2, arg2),
        ]
    };
    // The emitter renders PREMODULATE as its first argument.
    assert_one_ps_key(
        (&op(D3DTOP_PREMODULATE, D3DTA_DIFFUSE, D3DTA_SPECULAR), 1),
        (&op(D3DTOP_PREMODULATE, D3DTA_DIFFUSE, D3DTA_TFACTOR), 1),
    );
    assert_one_ps_key(
        (&op(D3DTOP_PREMODULATE, D3DTA_DIFFUSE, D3DTA_SPECULAR), 1),
        (&op(D3DTOP_SELECTARG1, D3DTA_DIFFUSE, D3DTA_TFACTOR), 1),
    );
    assert_one_ps_key(
        (&op(D3DTOP_SELECTARG2, D3DTA_SPECULAR, D3DTA_DIFFUSE), 1),
        (&op(D3DTOP_SELECTARG1, D3DTA_DIFFUSE, D3DTA_TFACTOR), 1),
    );
    // Without a texture the texture alpha is zero: BLENDTEXTUREALPHA selects
    // its second argument and BLENDTEXTUREALPHAPM adds its two.
    assert_one_ps_key(
        (
            &op(D3DTOP_BLENDTEXTUREALPHA, D3DTA_DIFFUSE, D3DTA_SPECULAR),
            0,
        ),
        (
            &op(D3DTOP_BLENDTEXTUREALPHA, D3DTA_TFACTOR, D3DTA_SPECULAR),
            0,
        ),
    );
    assert_one_ps_key(
        (
            &op(D3DTOP_BLENDTEXTUREALPHA, D3DTA_DIFFUSE, D3DTA_SPECULAR),
            0,
        ),
        (&op(D3DTOP_SELECTARG1, D3DTA_SPECULAR, D3DTA_TFACTOR), 0),
    );
    assert_ps_keys_apart(
        (
            &op(D3DTOP_BLENDTEXTUREALPHA, D3DTA_DIFFUSE, D3DTA_SPECULAR),
            1,
        ),
        (
            &op(D3DTOP_BLENDTEXTUREALPHA, D3DTA_TFACTOR, D3DTA_SPECULAR),
            1,
        ),
    );
    assert_one_ps_key(
        (
            &op(D3DTOP_BLENDTEXTUREALPHAPM, D3DTA_DIFFUSE, D3DTA_SPECULAR),
            0,
        ),
        (&op(D3DTOP_ADD, D3DTA_DIFFUSE, D3DTA_SPECULAR), 0),
    );
    assert_ps_keys_apart(
        (
            &op(D3DTOP_BLENDTEXTUREALPHAPM, D3DTA_DIFFUSE, D3DTA_SPECULAR),
            1,
        ),
        (&op(D3DTOP_ADD, D3DTA_DIFFUSE, D3DTA_SPECULAR), 1),
    );
}

/// The fixed-function reads narrow a variant to the stages the cascade samples.
///
/// The narrowed variant emits the text of the full one, keeps no sampler bit
/// of an unsampled stage and no projected stage (the key projects), and keeps
/// the shade mode the colour inputs read.
#[test]
fn the_fixed_function_reads_narrow_the_variant_to_the_sampled_stages() {
    let (_, key) = ps_keys(&[], 0b111);
    let sampled = key.sampled_stage_mask();
    assert_eq!(sampled, 0b1);
    let reads = ProgramReads::fixed_function(sampled, false);
    let all = 0b111;
    let base = VariantKey {
        tt_projected_mask: 0b111,
        point_filter_mask: all,
        flags: VariantFlags::NO_DEPTH_ATTACHMENT | VariantFlags::FLAT_SHADE,
        ..VariantKey::default()
    };
    let variants = [
        VariantKey {
            depth_sampler_mask: all,
            ..base
        },
        VariantKey {
            depth_fetch_mask: all,
            raw_depth_red_mask: all,
            ..base
        },
        VariantKey {
            fetch4_mask: all,
            fetch4_alpha_mask: all,
            depth_sampler_mask: all,
            ..base
        },
        VariantKey {
            volume_sampler_mask: all,
            ..base
        },
        VariantKey {
            cube_sampler_mask: all,
            ..base
        },
    ];
    for variant in variants {
        let narrowed = reads.narrow_ps_variant(variant);
        assert_eq!(emit_ps_ff(&key, narrowed), emit_ps_ff(&key, variant));
        let masks = narrowed.depth_sampler_mask
            | narrowed.depth_fetch_mask
            | narrowed.fetch4_mask
            | narrowed.fetch4_alpha_mask
            | narrowed.raw_depth_red_mask
            | narrowed.volume_sampler_mask
            | narrowed.cube_sampler_mask
            | narrowed.point_filter_mask;
        assert_eq!(masks & !sampled, 0, "{variant:?}");
        assert_ne!(masks, 0, "the sampled stage keeps its kind: {variant:?}");
        assert_eq!(narrowed.tt_projected_mask, 0);
        assert_eq!(narrowed.flags, VariantFlags::FLAT_SHADE);
    }
}

/// The fixed-function reads drop the colour output mask and the depth attachment only.
///
/// The emitter writes `oC0` alone and no depth, so every colour output mask,
/// the linear bit of `oC0` under an sRGB write included, and a pass without
/// depth emit the text of the default key and narrow to it. A field it reads
/// stays and changes the text.
#[test]
fn the_fixed_function_reads_drop_the_colour_outputs_and_the_depth_attachment() {
    let (_, key) = ps_keys(&[], 0b1);
    let reads = ProgramReads::fixed_function(key.sampled_stage_mask(), false);
    let emit = |variant| emit_ps_ff(&key, variant);
    let with = |flags| VariantKey {
        flags,
        ..VariantKey::default()
    };
    for base in [VariantKey::default(), with(VariantFlags::SRGB_WRITE)] {
        let unread = [0x01, 0x02, 0x0E, 0x10, 0x11, 0xF1]
            .map(|color_out_mask| VariantKey {
                color_out_mask,
                ..base
            })
            .into_iter()
            .chain([VariantKey {
                flags: base.flags | VariantFlags::NO_DEPTH_ATTACHMENT,
                ..base
            }]);
        for state in unread {
            assert_eq!(reads.narrow_ps_variant(state), base, "{state:?}");
            assert_eq!(emit(state), emit(base), "{state:?}");
        }
    }
    let read = [
        with(VariantFlags::FLAT_SHADE),
        with(VariantFlags::SRGB_WRITE),
        VariantKey {
            sample_mask: 5,
            ..with(VariantFlags::SAMPLE_MASK)
        },
        VariantKey {
            alpha_func: 5,
            ..VariantKey::default()
        },
    ];
    for state in read {
        assert_eq!(reads.narrow_ps_variant(state), state, "{state:?}");
        assert_ne!(emit(state), emit(VariantKey::default()), "{state:?}");
    }
}

/// One field of a shader key: its name with any index, its name without, and its value.
type KeyField = (String, String, u64);

/// Push every flag of `flags` as a field of its own, by the flag's name.
fn push_flag_fields<F: bitflags::Flags>(fields: &mut Vec<KeyField>, prefix: &str, flags: &F)
where
    F::Bits: Into<u64>,
{
    for flag in F::FLAGS {
        let name = format!("{prefix}.{}", flag.name());
        let value = flags.bits() & flag.value().bits();
        fields.push((name.clone(), name, value.into()));
    }
}

/// Push `value` as a field `name[i]` per element, aggregated as `name`.
fn push_array_fields(fields: &mut Vec<KeyField>, name: &str, values: &[u8]) {
    for (i, value) in values.iter().enumerate() {
        fields.push((format!("{name}[{i}]"), name.to_string(), u64::from(*value)));
    }
}

/// Every field of a pixel key, by name.
///
/// Destructured without a rest pattern, so a new field fails to compile here
/// until the guard sweep reports it.
fn ps_key_fields(key: &FfPsKey) -> Vec<KeyField> {
    let FfPsKey {
        stages,
        specular_add,
        tt_projected_mask,
    } = key;
    let mut fields = Vec::new();
    for (i, stage) in stages.iter().enumerate() {
        let FfStage {
            color_op,
            color_arg1,
            color_arg2,
            alpha_op,
            alpha_arg1,
            alpha_arg2,
            flags,
        } = stage;
        for (name, value) in [
            ("stages.color_op", color_op),
            ("stages.color_arg1", color_arg1),
            ("stages.color_arg2", color_arg2),
            ("stages.alpha_op", alpha_op),
            ("stages.alpha_arg1", alpha_arg1),
            ("stages.alpha_arg2", alpha_arg2),
        ] {
            fields.push((format!("{name}[{i}]"), name.to_string(), u64::from(*value)));
        }
        let mut stage_flags = Vec::new();
        push_flag_fields(&mut stage_flags, "stages.flags", flags);
        fields.extend(
            stage_flags
                .into_iter()
                .map(|(name, aggregate, value)| (format!("{name}[{i}]"), aggregate, value)),
        );
    }
    fields.push((
        "specular_add".to_string(),
        "specular_add".to_string(),
        u64::from(*specular_add),
    ));
    let bits: Vec<u8> = (0..8).map(|i| (tt_projected_mask >> i) & 1).collect();
    push_array_fields(&mut fields, "tt_projected_mask", &bits);
    fields
}

/// Every field of a variant key, by name; destructured as [`ps_key_fields`] is.
fn variant_fields(variant: &VariantKey) -> Vec<KeyField> {
    let VariantKey {
        alpha_func,
        fog_mode,
        fog_table_mode,
        linked_input_mask,
        depth_sampler_mask,
        depth_fetch_mask,
        fetch4_mask,
        fetch4_alpha_mask,
        raw_depth_red_mask,
        volume_sampler_mask,
        cube_sampler_mask,
        point_filter_mask,
        tt_projected_mask,
        color_out_mask,
        sample_mask,
        flags,
        multisampled,
        reserved: _,
    } = *variant;
    let mut fields: Vec<KeyField> = [
        ("variant.alpha_func", u64::from(alpha_func)),
        ("variant.fog_mode", u64::from(fog_mode)),
        ("variant.fog_table_mode", u64::from(fog_table_mode)),
        ("variant.linked_input_mask", u64::from(linked_input_mask)),
        ("variant.depth_sampler_mask", u64::from(depth_sampler_mask)),
        ("variant.depth_fetch_mask", u64::from(depth_fetch_mask)),
        ("variant.fetch4_mask", u64::from(fetch4_mask)),
        ("variant.fetch4_alpha_mask", u64::from(fetch4_alpha_mask)),
        ("variant.raw_depth_red_mask", u64::from(raw_depth_red_mask)),
        (
            "variant.volume_sampler_mask",
            u64::from(volume_sampler_mask),
        ),
        ("variant.cube_sampler_mask", u64::from(cube_sampler_mask)),
        ("variant.point_filter_mask", u64::from(point_filter_mask)),
        ("variant.tt_projected_mask", u64::from(tt_projected_mask)),
        ("variant.color_out_mask", u64::from(color_out_mask)),
        ("variant.sample_mask", u64::from(sample_mask)),
        ("variant.multisampled", u64::from(multisampled)),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_string(), name.to_string(), value))
    .collect();
    push_flag_fields(&mut fields, "variant.flags", &flags);
    fields
}

/// A guard sweep: states that each emit a shader, checked for two keys emitting one text.
struct GuardSweep {
    /// The first state that emitted each text, with its key fields.
    seen: FxHashMap<String, (Vec<KeyField>, String)>,
    /// Every value each field took, by the field's name without an index.
    values: FxHashMap<String, FxHashSet<u64>>,
    /// Pairs of states with different keys and one text.
    collisions: Vec<String>,
}

impl GuardSweep {
    fn new() -> Self {
        Self {
            seen: FxHashMap::default(),
            values: FxHashMap::default(),
            collisions: Vec::new(),
        }
    }

    fn record(&mut self, text: String, fields: Vec<KeyField>, what: &str) {
        for (_, name, value) in &fields {
            self.values.entry(name.clone()).or_default().insert(*value);
        }
        match self.seen.get(&text) {
            Some((other, other_what)) if *other != fields => {
                let diff = other
                    .iter()
                    .zip(&fields)
                    .filter(|(a, b)| a.2 != b.2)
                    .map(|(a, b)| format!("{} {} / {}", a.0, a.2, b.2))
                    .collect::<Vec<_>>()
                    .join(", ");
                self.collisions
                    .push(format!("{other_what} / {what}: {diff}"));
            }
            Some(_) => {}
            None => {
                self.seen.insert(text, (fields, what.to_string()));
            }
        }
    }

    /// No two keys emitted one text, and every field not `excluded` took two values or more.
    fn assert_sound(&self, excluded: &[(&str, &str)]) {
        assert!(
            self.collisions.is_empty(),
            "{} pairs of keys emit one shader, each with the fields they differ in:\n{}",
            self.collisions.len(),
            self.collisions
                .iter()
                .take(40)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
        for (name, reason) in excluded {
            assert!(
                self.values.contains_key(*name),
                "`{name}` is excluded ({reason}) but is no key field"
            );
        }
        let mut unswept: Vec<&String> = self
            .values
            .iter()
            .filter(|(name, values)| values.len() < 2 && !excluded.iter().any(|(e, _)| e == name))
            .map(|(name, _)| name)
            .collect();
        unswept.sort();
        assert!(
            unswept.is_empty(),
            "fields the sweep never varies, to sweep or to exclude with a reason: {unswept:?}"
        );
    }
}

/// Every narrowed `D3DTA_*` argument: each source with each modifier pair.
fn narrowed_arguments() -> Vec<u32> {
    use mtld3d_types::{D3DTA_ALPHAREPLICATE, D3DTA_COMPLEMENT, D3DTA_CONSTANT};
    (0..=D3DTA_CONSTANT)
        .flat_map(|source| {
            [
                0,
                D3DTA_COMPLEMENT,
                D3DTA_ALPHAREPLICATE,
                D3DTA_COMPLEMENT | D3DTA_ALPHAREPLICATE,
            ]
            .map(|modifiers| source | modifiers)
        })
        .collect()
}

/// One pixel state of the guard sweep.
struct PsGuardCase {
    what: String,
    stages: Vec<StageWrite>,
    render: Vec<(u32, u32)>,
    bound: u8,
    perspective: bool,
}

impl PsGuardCase {
    fn with(&self, what: &str, stages: &[StageWrite], render: &[(u32, u32)]) -> Self {
        Self {
            what: format!("{} + {what}", self.what),
            stages: [self.stages.as_slice(), stages].concat(),
            render: [self.render.as_slice(), render].concat(),
            bound: self.bound,
            perspective: self.perspective,
        }
    }

    /// This state's raw key, canonical key and variant, narrowed as the encoder narrows it.
    fn keys(&self) -> (FfPsKey, FfPsKey, VariantKey) {
        let mut ff = FfState::new();
        for &(stage, ty, value) in &self.stages {
            ff.set_texture_stage_state(stage, ty as usize, value);
        }
        if self.perspective {
            let mut projection = D3DMATRIX::IDENTITY;
            projection.m[15] = 1.01;
            ff.set_transform(mtld3d_types::D3DTS_PROJECTION, &projection);
        }
        let mut states = rs();
        for &(state, value) in &self.render {
            states[state as usize] = value;
        }
        let raw = ff.build_ps_key(&states, self.bound);
        let key = raw.canonical();
        let variant = ProgramReads::fixed_function(key.sampled_stage_mask(), false)
            .narrow_ps_variant(ff.variant_key(&states, false, true));
        (raw, key, variant)
    }
}

/// The base pixel states of the guard sweep.
///
/// One textured stage, a missing texture, a bump cascade, a temporary, the
/// three-argument operations and a DOTPRODUCT3 stage.
fn ps_guard_bases() -> Vec<PsGuardCase> {
    use mtld3d_types::{
        D3DTA_CURRENT, D3DTA_DIFFUSE, D3DTA_SPECULAR, D3DTA_TEMP, D3DTA_TFACTOR, D3DTOP_ADD,
        D3DTOP_DISABLE, D3DTOP_DOTPRODUCT3, D3DTOP_SELECTARG1, D3DTSS_ALPHAARG1, D3DTSS_ALPHAARG2,
        D3DTSS_COLORARG1, D3DTSS_COLORARG2, D3DTSS_RESULTARG,
    };
    let base = |what: &str, stages: Vec<StageWrite>, bound: u8| PsGuardCase {
        what: what.to_string(),
        stages,
        render: Vec::new(),
        bound,
        perspective: false,
    };
    vec![
        base("one textured stage", Vec::new(), 0b1),
        base(
            "a missing texture",
            vec![(0, D3DTSS_COLORARG2, D3DTA_DIFFUSE)],
            0,
        ),
        base(
            "a bump cascade",
            vec![
                (0, D3DTSS_COLOROP, D3DTOP_BUMPENVMAP),
                (1, D3DTSS_COLOROP, D3DTOP_MODULATE),
                (1, D3DTSS_COLORARG1, D3DTA_TEXTURE),
                (1, D3DTSS_COLORARG2, D3DTA_CURRENT),
                (1, D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
                (1, D3DTSS_ALPHAARG1, D3DTA_TEXTURE),
                (2, D3DTSS_COLOROP, D3DTOP_ADD),
                (2, D3DTSS_COLORARG1, D3DTA_CURRENT),
                (2, D3DTSS_COLORARG2, D3DTA_SPECULAR),
                (2, D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
                (2, D3DTSS_ALPHAARG1, D3DTA_CURRENT),
            ],
            0b011,
        ),
        base(
            "a temporary",
            vec![
                (0, D3DTSS_RESULTARG, D3DTA_TEMP),
                (1, D3DTSS_COLOROP, D3DTOP_ADD),
                (1, D3DTSS_COLORARG1, D3DTA_TEMP),
                (1, D3DTSS_COLORARG2, D3DTA_DIFFUSE),
                (1, D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
                (1, D3DTSS_ALPHAARG1, D3DTA_TEMP),
            ],
            0b1,
        ),
        base(
            "three arguments",
            vec![
                (0, D3DTSS_COLOROP, D3DTOP_LERP),
                (0, D3DTSS_COLORARG0, D3DTA_TEXTURE),
                (0, D3DTSS_COLORARG1, D3DTA_DIFFUSE),
                (0, D3DTSS_COLORARG2, D3DTA_SPECULAR),
                (0, D3DTSS_ALPHAOP, D3DTOP_MULTIPLYADD),
                (0, D3DTSS_ALPHAARG0, D3DTA_TFACTOR),
                (0, D3DTSS_ALPHAARG1, D3DTA_TEXTURE),
                (0, D3DTSS_ALPHAARG2, D3DTA_DIFFUSE),
            ],
            0b1,
        ),
        base(
            "a DOTPRODUCT3 stage",
            vec![
                (0, D3DTSS_COLOROP, D3DTOP_DOTPRODUCT3),
                (0, D3DTSS_COLORARG2, D3DTA_DIFFUSE),
                (1, D3DTSS_COLOROP, D3DTOP_MODULATE),
                (1, D3DTSS_COLORARG1, D3DTA_CURRENT),
                (1, D3DTSS_COLORARG2, D3DTA_TFACTOR),
                (1, D3DTSS_ALPHAOP, D3DTOP_DISABLE),
            ],
            0b1,
        ),
    ]
}

/// `base` and every state one stage state, bound texture or pixel render state away from it.
fn ps_guard_neighbours(base: &PsGuardCase) -> Vec<PsGuardCase> {
    use mtld3d_types::{
        D3DCMP_NEVER, D3DFOG_NONE, D3DRS_POINTSPRITEENABLE, D3DRS_SHADEMODE, D3DRS_SPECULARENABLE,
        D3DRS_SRGBWRITEENABLE, D3DSHADE_FLAT, D3DTA_CURRENT, D3DTA_TEMP, D3DTSS_ALPHAARG1,
        D3DTSS_ALPHAARG2, D3DTSS_COLORARG1, D3DTSS_COLORARG2, D3DTSS_RESULTARG, D3DTTFF_COUNT3,
        D3DTTFF_PROJECTED,
    };
    let ops: Vec<u32> = (1..=D3DTOP_LERP).collect();
    let args = narrowed_arguments();
    let stage_fields: [(u32, &str, &[u32]); 10] = [
        (D3DTSS_COLOROP, "COLOROP", &ops),
        (D3DTSS_COLORARG0, "COLORARG0", &args),
        (D3DTSS_COLORARG1, "COLORARG1", &args),
        (D3DTSS_COLORARG2, "COLORARG2", &args),
        (D3DTSS_ALPHAOP, "ALPHAOP", &ops),
        (D3DTSS_ALPHAARG0, "ALPHAARG0", &args),
        (D3DTSS_ALPHAARG1, "ALPHAARG1", &args),
        (D3DTSS_ALPHAARG2, "ALPHAARG2", &args),
        (D3DTSS_RESULTARG, "RESULTARG", &[D3DTA_CURRENT, D3DTA_TEMP]),
        (
            D3DTSS_TEXTURETRANSFORMFLAGS,
            "TEXTURETRANSFORMFLAGS",
            &[0, D3DTTFF_COUNT3 | D3DTTFF_PROJECTED],
        ),
    ];
    let mut cases = vec![base.with("nothing", &[], &[])];
    for stage in 0..4 {
        for (ty, name, values) in &stage_fields {
            for &value in *values {
                cases.push(base.with(
                    &format!("stage {stage} {name} {value:#x}"),
                    &[(stage, *ty, value)],
                    &[],
                ));
            }
        }
        let mut toggled = base.with(&format!("stage {stage} texture toggled"), &[], &[]);
        toggled.bound ^= 1 << stage;
        cases.push(toggled);
    }
    let mut render: Vec<(String, Vec<(u32, u32)>)> = vec![
        (
            "SPECULARENABLE".to_string(),
            vec![(D3DRS_SPECULARENABLE, 1)],
        ),
        (
            "SHADEMODE flat".to_string(),
            vec![(D3DRS_SHADEMODE, D3DSHADE_FLAT)],
        ),
        (
            "SRGBWRITEENABLE".to_string(),
            vec![(D3DRS_SRGBWRITEENABLE, 1)],
        ),
        (
            "POINTSPRITEENABLE".to_string(),
            vec![(D3DRS_POINTSPRITEENABLE, 1)],
        ),
    ];
    for func in D3DCMP_NEVER..=D3DCMP_ALWAYS {
        render.push((
            format!("ALPHAFUNC {func}"),
            vec![(D3DRS_ALPHATESTENABLE, 1), (D3DRS_ALPHAFUNC, func)],
        ));
    }
    for table in [D3DFOG_NONE, D3DFOG_EXP, D3DFOG_EXP2, D3DFOG_LINEAR] {
        for vertex in [D3DFOG_NONE, D3DFOG_LINEAR] {
            render.push((
                format!("fog table {table} vertex {vertex}"),
                vec![
                    (D3DRS_FOGENABLE, 1),
                    (D3DRS_FOGTABLEMODE, table),
                    (D3DRS_FOGVERTEXMODE, vertex),
                ],
            ));
        }
    }
    for (what, writes) in render {
        cases.push(base.with(&what, &[], &writes));
        let mut perspective = base.with(&format!("{what}, perspective"), &[], &writes);
        perspective.perspective = true;
        cases.push(perspective);
    }
    cases
}

/// No two fixed-function pixel keys the key builders produce emit one shader.
///
/// Each base state, and every state one field away from it, builds its key and
/// variant through `build_ps_key` and `variant_key`, and the encoder's
/// canonical pass and variant narrowing; its canonical key emits the text its
/// raw key emits. The fields a fixed-function draw cannot vary through these
/// builders are excluded by name.
#[test]
fn no_two_fixed_function_pixel_keys_emit_one_shader() {
    let mut sweep = GuardSweep::new();
    for base in ps_guard_bases() {
        for case in ps_guard_neighbours(&base) {
            let (raw, key, variant) = case.keys();
            let text = emit_ps_ff(&key, variant);
            assert_eq!(emit_ps_ff(&raw, variant), text, "{}", case.what);
            assert_eq!(key.canonical(), key, "{}", case.what);
            let mut fields = ps_key_fields(&key);
            fields.extend(variant_fields(&variant));
            sweep.record(text, fields, &case.what);
        }
    }
    let draw = "set by the draw from the bound textures and the pass, not by variant_key";
    sweep.assert_sound(&[
        ("variant.linked_input_mask", draw),
        ("variant.depth_sampler_mask", draw),
        ("variant.depth_fetch_mask", draw),
        ("variant.fetch4_mask", draw),
        ("variant.fetch4_alpha_mask", draw),
        ("variant.raw_depth_red_mask", draw),
        ("variant.volume_sampler_mask", draw),
        ("variant.cube_sampler_mask", draw),
        ("variant.point_filter_mask", draw),
        ("variant.tt_projected_mask", draw),
        ("variant.color_out_mask", draw),
        ("variant.sample_mask", draw),
        ("variant.multisampled", draw),
        ("variant.flags.NO_DEPTH_ATTACHMENT", draw),
        ("variant.flags.LOD_BIAS", draw),
        ("variant.flags.SAMPLE_MASK", draw),
        ("variant.flags.VPOS_SCALE", draw),
    ]);
}

/// A vertex layout with `flags`, one texture coordinate set per entry of `dims`, and `weights`.
fn vs_layout(flags: FfVsLayoutFlags, dims: &[u8], weights: u8) -> FfVsLayout {
    let mut tex_coord_dims = [0; 8];
    tex_coord_dims[..dims.len()].copy_from_slice(dims);
    FfVsLayout {
        flags,
        tex_coord_count: u8::try_from(dims.len()).expect("at most eight sets"),
        tex_coord_dims,
        declared_weights_count: weights,
    }
}

/// One vertex state of the row tests and the guard sweep.
struct VsCase {
    what: String,
    layout: FfVsLayout,
    render: Vec<(u32, u32)>,
    stages: Vec<StageWrite>,
    /// The lights enabled: none, a POINT and a SPOT ([`lit_state`]), or those and a DIRECTIONAL.
    lights: u8,
    bound: u8,
    passthrough: [u8; MAX_LINKED_INPUTS],
}

impl VsCase {
    /// An unlit state with stage 0 textured, on the default render and stage states.
    fn new(what: &str, layout: FfVsLayout) -> Self {
        Self {
            what: what.to_string(),
            layout,
            render: vec![(mtld3d_types::D3DRS_LIGHTING, 0)],
            stages: Vec::new(),
            lights: 0,
            bound: 0b1,
            passthrough: [0; MAX_LINKED_INPUTS],
        }
    }

    /// A copy of this state, named `what`.
    fn with(&self, what: &str) -> Self {
        Self {
            what: format!("{} + {what}", self.what),
            layout: self.layout,
            render: self.render.clone(),
            stages: self.stages.clone(),
            lights: self.lights,
            bound: self.bound,
            passthrough: self.passthrough,
        }
    }

    fn render(mut self, state: u32, value: u32) -> Self {
        self.render.push((state, value));
        self
    }

    fn stage(mut self, stage: usize, ty: u32, value: u32) -> Self {
        self.stages.push((stage, ty, value));
        self
    }

    /// The same state lit by `lights` (see [`VsCase::lights`]).
    fn lit(self, lights: u8) -> Self {
        let mut lit = self.render(mtld3d_types::D3DRS_LIGHTING, 1);
        lit.lights = lights;
        lit
    }

    /// This state's raw and canonical vertex keys.
    fn keys(&self) -> (FfVsKey, FfVsKey) {
        let (_, raw) = self.raw_key();
        let key = raw.canonical();
        (raw, key)
    }

    /// The `FfState` this case sets up and the vertex key it builds, before the canonical pass.
    fn raw_key(&self) -> (FfState, FfVsKey) {
        let mut ff = if self.lights == 0 {
            FfState::new()
        } else {
            lit_state()
        };
        if self.lights == 2 {
            ff.set_light_enabled_at(2, true);
        }
        for &(stage, ty, value) in &self.stages {
            ff.set_texture_stage_state(stage, ty as usize, value);
        }
        let mut states = rs();
        for &(state, value) in &self.render {
            states[state as usize] = value;
        }
        let raw = ff.build_vs_key(&states, self.layout, self.bound, self.passthrough);
        (ff, raw)
    }
}

fn emit_vs(key: &FfVsKey) -> String {
    emit_vs_ff(key)
}

/// Two vertex states that differ in a value the function does not read build one key.
///
/// That key emits the text each state's raw key emits.
fn assert_one_vs_key(a: &VsCase, b: &VsCase) {
    let (raw_a, key_a) = a.keys();
    let (raw_b, key_b) = b.keys();
    assert_ne!(
        raw_a, raw_b,
        "{} and {} key apart before the canonical pass",
        a.what, b.what
    );
    assert_eq!(key_a, key_b, "{} / {}", a.what, b.what);
    assert_eq!(emit_vs(&key_a), emit_vs(&raw_a), "{}", a.what);
    assert_eq!(emit_vs(&key_b), emit_vs(&raw_b), "{}", b.what);
}

/// Two vertex states that differ in a value the function reads build two keys and two shaders.
fn assert_vs_keys_apart(a: &VsCase, b: &VsCase) {
    let (raw_a, key_a) = a.keys();
    let (raw_b, key_b) = b.keys();
    assert_ne!(key_a, key_b, "{} / {}", a.what, b.what);
    assert_ne!(emit_vs(&key_a), emit_vs(&key_b), "{} / {}", a.what, b.what);
    assert_eq!(emit_vs(&key_a), emit_vs(&raw_a), "{}", a.what);
    assert_eq!(emit_vs(&key_b), emit_vs(&raw_b), "{}", b.what);
}

#[test]
fn a_coordinate_set_no_stage_routes_keys_no_dimension() {
    let case = |dims: &[u8]| {
        VsCase::new("dims", vs_layout(FfVsLayoutFlags::empty(), dims, 0)).stage(
            1,
            D3DTSS_TEXCOORDINDEX,
            0,
        )
    };
    assert_one_vs_key(&case(&[2, 3]), &case(&[2, 4]));
    assert_vs_keys_apart(&case(&[2, 3]), &case(&[3, 3]));
}

#[test]
fn blend_inputs_without_blending_key_nothing() {
    use mtld3d_types::{
        D3DRS_INDEXEDVERTEXBLENDENABLE, D3DRS_VERTEXBLEND, D3DVBF_0WEIGHTS, D3DVBF_1WEIGHTS,
    };
    let case = |flags, weights, blend| {
        VsCase::new("blend", vs_layout(flags, &[2], weights))
            .render(D3DRS_INDEXEDVERTEXBLENDENABLE, 1)
            .render(D3DRS_VERTEXBLEND, blend)
    };
    let indices = FfVsLayoutFlags::DECLARED_INDICES;
    let none = FfVsLayoutFlags::empty();
    assert_one_vs_key(&case(none, 0, 0), &case(indices, 3, 0));
    assert_one_vs_key(
        &case(none, 1, D3DVBF_1WEIGHTS),
        &case(none, 3, D3DVBF_1WEIGHTS),
    );
    assert_vs_keys_apart(&case(none, 0, 0), &case(none, 1, D3DVBF_1WEIGHTS));
    assert_vs_keys_apart(
        &case(indices, 0, D3DVBF_0WEIGHTS),
        &case(indices, 1, D3DVBF_0WEIGHTS),
    );
    assert_vs_keys_apart(
        &case(none, 1, D3DVBF_1WEIGHTS),
        &case(indices, 1, D3DVBF_1WEIGHTS),
    );
}

#[test]
fn a_pretransformed_vertex_keys_no_normal_and_no_blend() {
    use mtld3d_types::{D3DRS_VERTEXBLEND, D3DVBF_1WEIGHTS};
    let case = |flags| VsCase::new("normal", vs_layout(flags, &[2], 1));
    let rhw = FfVsLayoutFlags::HAS_RHW;
    assert_one_vs_key(&case(rhw), &case(rhw | FfVsLayoutFlags::HAS_NORMAL));
    assert_one_vs_key(
        &case(rhw),
        &case(rhw).render(D3DRS_VERTEXBLEND, D3DVBF_1WEIGHTS),
    );
    assert_vs_keys_apart(
        &case(FfVsLayoutFlags::empty()),
        &case(FfVsLayoutFlags::HAS_NORMAL),
    );
}

#[test]
fn the_local_viewer_without_a_specular_light_keys_nothing() {
    use mtld3d_types::{D3DRS_LOCALVIEWER, D3DRS_SPECULARENABLE};
    let case = |flags, lights, viewer| {
        VsCase::new("viewer", vs_layout(flags, &[2], 0))
            .lit(lights)
            .render(D3DRS_SPECULARENABLE, 1)
            .render(D3DRS_LOCALVIEWER, viewer)
    };
    let normal = FfVsLayoutFlags::HAS_NORMAL;
    let none = FfVsLayoutFlags::empty();
    assert_one_vs_key(&case(normal, 0, 0), &case(normal, 0, 1));
    assert_one_vs_key(&case(none, 1, 0), &case(none, 1, 1));
    assert_vs_keys_apart(&case(normal, 1, 0), &case(normal, 1, 1));
}

#[test]
fn normalize_normals_without_a_light_keys_nothing() {
    use mtld3d_types::D3DRS_NORMALIZENORMALS;
    let case = |lights, normalize| {
        VsCase::new("normalize", vs_layout(FfVsLayoutFlags::HAS_NORMAL, &[2], 0))
            .lit(lights)
            .render(D3DRS_NORMALIZENORMALS, normalize)
    };
    assert_one_vs_key(&case(0, 0), &case(0, 1));
    assert_vs_keys_apart(&case(1, 0), &case(1, 1));
}

#[test]
fn a_material_source_reading_the_material_keys_as_the_material() {
    use mtld3d_types::{
        D3DMCS_COLOR1, D3DMCS_COLOR2, D3DMCS_MATERIAL, D3DRS_COLORVERTEX,
        D3DRS_DIFFUSEMATERIALSOURCE, D3DRS_SPECULARENABLE, D3DRS_SPECULARMATERIALSOURCE,
    };
    let case = |flags, colour_vertex, diffuse, specular| {
        VsCase::new("material", vs_layout(flags, &[2], 0))
            .lit(1)
            .render(D3DRS_COLORVERTEX, colour_vertex)
            .render(D3DRS_DIFFUSEMATERIALSOURCE, diffuse)
            .render(D3DRS_SPECULARMATERIALSOURCE, specular)
    };
    let plain = FfVsLayoutFlags::HAS_NORMAL;
    let colours = plain | FfVsLayoutFlags::HAS_COLOR0 | FfVsLayoutFlags::HAS_COLOR1;
    assert_one_vs_key(
        &case(plain, 1, D3DMCS_COLOR1, D3DMCS_COLOR2),
        &case(plain, 0, D3DMCS_COLOR1, D3DMCS_COLOR2),
    );
    assert_one_vs_key(
        &case(plain, 1, D3DMCS_COLOR1, D3DMCS_MATERIAL),
        &case(plain, 1, D3DMCS_MATERIAL, D3DMCS_MATERIAL),
    );
    assert_one_vs_key(
        &case(colours, 1, D3DMCS_COLOR1, D3DMCS_COLOR2),
        &case(colours, 1, D3DMCS_COLOR1, D3DMCS_MATERIAL),
    );
    assert_vs_keys_apart(
        &case(colours, 1, D3DMCS_COLOR1, D3DMCS_MATERIAL),
        &case(colours, 1, D3DMCS_MATERIAL, D3DMCS_MATERIAL),
    );
    assert_vs_keys_apart(
        &case(colours, 1, D3DMCS_COLOR1, D3DMCS_COLOR2).render(D3DRS_SPECULARENABLE, 1),
        &case(colours, 1, D3DMCS_COLOR1, D3DMCS_MATERIAL).render(D3DRS_SPECULARENABLE, 1),
    );
}

#[test]
fn a_supplied_fog_factor_the_vertex_lacks_keys_as_no_fog() {
    use mtld3d_types::D3DFOG_NONE;
    let case = |flags, fog: u32| {
        VsCase::new("fog", vs_layout(flags, &[2], 0))
            .render(D3DRS_FOGENABLE, fog)
            .render(D3DRS_FOGVERTEXMODE, D3DFOG_NONE)
    };
    let fog0 = |mut case: VsCase, code| {
        case.passthrough[0] = code;
        case
    };
    let none = FfVsLayoutFlags::empty();
    let rhw = FfVsLayoutFlags::HAS_RHW;
    let specular = FfVsLayoutFlags::HAS_COLOR1;
    assert_one_vs_key(&case(none, 0), &case(none, 1));
    assert_one_vs_key(&case(rhw, 0), &case(rhw, 1));
    assert_vs_keys_apart(&case(specular, 0), &case(specular, 1));
    // FOG0 is usage 11, index 0.
    assert_vs_keys_apart(&fog0(case(rhw, 0), 0xB0), &fog0(case(rhw, 1), 0xB0));
}

#[test]
fn a_pretransformed_stage_keys_no_texgen_mode_and_no_transform() {
    use mtld3d_types::{D3DTSS_TCI_CAMERASPACEPOSITION, D3DTTFF_COUNT2};
    let case = |flags, tci, ttff| {
        VsCase::new("rhw tci", vs_layout(flags, &[2], 0))
            .stage(0, D3DTSS_TEXCOORDINDEX, tci)
            .stage(0, D3DTSS_TEXTURETRANSFORMFLAGS, ttff)
    };
    let rhw = FfVsLayoutFlags::HAS_RHW;
    let none = FfVsLayoutFlags::empty();
    assert_one_vs_key(
        &case(rhw, 0, 0),
        &case(rhw, D3DTSS_TCI_CAMERASPACEPOSITION, 0),
    );
    assert_one_vs_key(&case(rhw, 0, 0), &case(rhw, 0, D3DTTFF_COUNT2));
    assert_vs_keys_apart(
        &case(none, 0, 0),
        &case(none, D3DTSS_TCI_CAMERASPACEPOSITION, 0),
    );
    assert_vs_keys_apart(&case(none, 0, 0), &case(none, 0, D3DTTFF_COUNT2));
}

#[test]
fn a_generated_coordinate_keys_no_set_and_an_undefined_mode_keys_as_passthru() {
    use mtld3d_types::{D3DTSS_TCI_CAMERASPACENORMAL, D3DTSS_TCI_SPHEREMAP};
    let case = |tci| {
        VsCase::new("texgen", vs_layout(FfVsLayoutFlags::HAS_NORMAL, &[2, 2], 0)).stage(
            0,
            D3DTSS_TEXCOORDINDEX,
            tci,
        )
    };
    assert_one_vs_key(&case(D3DTSS_TCI_SPHEREMAP), &case(D3DTSS_TCI_SPHEREMAP | 1));
    assert_one_vs_key(&case(1), &case((5 << 16) | 1));
    assert_vs_keys_apart(&case(0), &case(1));
    assert_vs_keys_apart(&case(0), &case(D3DTSS_TCI_CAMERASPACENORMAL));
}

#[test]
fn a_stage_reading_a_zero_coordinate_keys_as_one_absent_set() {
    use mtld3d_types::{
        D3DTSS_TCI_CAMERASPACENORMAL, D3DTTFF_COUNT2, D3DTTFF_COUNT4, D3DTTFF_PROJECTED,
    };
    let case = |flags, tci, ttff| {
        VsCase::new("zero", vs_layout(flags, &[2], 0))
            .stage(0, D3DTSS_TEXCOORDINDEX, tci)
            .stage(0, D3DTSS_TEXTURETRANSFORMFLAGS, ttff)
    };
    let none = FfVsLayoutFlags::empty();
    let normal = FfVsLayoutFlags::HAS_NORMAL;
    assert_one_vs_key(&case(none, 3, 0), &case(none, 5, 0));
    assert_one_vs_key(&case(none, 3, 0), &case(none, 3, D3DTTFF_PROJECTED));
    assert_one_vs_key(
        &case(none, 3, 0),
        &case(none, D3DTSS_TCI_CAMERASPACENORMAL, 0),
    );
    assert_one_vs_key(
        &case(none, 0, D3DTTFF_COUNT4),
        &case(none, 0, D3DTTFF_COUNT4 | D3DTTFF_PROJECTED),
    );
    assert_vs_keys_apart(&case(none, 0, 0), &case(none, 0, D3DTTFF_PROJECTED));
    assert_vs_keys_apart(
        &case(none, 0, D3DTTFF_COUNT2),
        &case(none, 0, D3DTTFF_COUNT2 | D3DTTFF_PROJECTED),
    );
    assert_vs_keys_apart(
        &case(normal, 3, 0),
        &case(normal, D3DTSS_TCI_CAMERASPACENORMAL, 0),
    );
    assert_vs_keys_apart(
        &case(none, 3, D3DTTFF_PROJECTED),
        &case(none, D3DTSS_TCI_CAMERASPACENORMAL, D3DTTFF_PROJECTED),
    );
}

/// Every field of a vertex key, by name; destructured as [`ps_key_fields`] is.
fn vs_key_fields(key: &FfVsKey) -> Vec<KeyField> {
    let FfVsKey {
        flags,
        input_tex_coord_count,
        tex_coord_count,
        light_active_mask,
        light_directional_mask,
        light_spot_mask,
        diffuse_source,
        ambient_source,
        specular_source,
        emissive_source,
        fog_mode,
        tci,
        passthrough,
        tex_coord_dims,
        tt_flags,
        vertex_blend_count,
        declared_weights_count,
        clip_plane_count,
        reserved,
    } = key;
    let mut fields: Vec<KeyField> = [
        ("input_tex_coord_count", input_tex_coord_count),
        ("tex_coord_count", tex_coord_count),
        ("light_active_mask", light_active_mask),
        ("light_directional_mask", light_directional_mask),
        ("light_spot_mask", light_spot_mask),
        ("diffuse_source", diffuse_source),
        ("ambient_source", ambient_source),
        ("specular_source", specular_source),
        ("emissive_source", emissive_source),
        ("fog_mode", fog_mode),
        ("vertex_blend_count", vertex_blend_count),
        ("declared_weights_count", declared_weights_count),
        ("clip_plane_count", clip_plane_count),
        ("reserved", reserved),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_string(), name.to_string(), u64::from(*value)))
    .collect();
    push_flag_fields(&mut fields, "flags", flags);
    push_array_fields(&mut fields, "tci", tci);
    push_array_fields(&mut fields, "passthrough", passthrough);
    push_array_fields(&mut fields, "tex_coord_dims", tex_coord_dims);
    push_array_fields(&mut fields, "tt_flags", tt_flags);
    fields
}

/// The base vertex states of the guard sweep.
///
/// Unlit pre-transformed, lit with normals, indexed vertex blending, texgen,
/// a plain unlit vertex without a normal, and a pre-transformed vertex
/// passing `FOG0` through.
fn vs_guard_bases() -> Vec<VsCase> {
    use mtld3d_types::{
        D3DFOG_LINEAR, D3DRS_INDEXEDVERTEXBLENDENABLE, D3DRS_SPECULARENABLE, D3DRS_VERTEXBLEND,
        D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR, D3DTSS_TCI_SPHEREMAP, D3DTTFF_COUNT3,
        D3DTTFF_PROJECTED, D3DVBF_2WEIGHTS,
    };
    let colours = FfVsLayoutFlags::HAS_COLOR0 | FfVsLayoutFlags::HAS_COLOR1;
    let rhw = FfVsLayoutFlags::HAS_RHW | colours;
    let normal = FfVsLayoutFlags::HAS_NORMAL | colours;
    let mut fog_through = VsCase::new("rhw FOG0", vs_layout(rhw, &[2], 0));
    fog_through.passthrough[0] = 0xB0;
    vec![
        VsCase::new("rhw", vs_layout(rhw, &[2, 3], 0)),
        VsCase::new("lit", vs_layout(normal, &[2], 0))
            .lit(2)
            .render(D3DRS_SPECULARENABLE, 1)
            .render(D3DRS_FOGENABLE, 1)
            .render(D3DRS_FOGVERTEXMODE, D3DFOG_LINEAR),
        VsCase::new(
            "blend",
            vs_layout(normal | FfVsLayoutFlags::DECLARED_INDICES, &[2], 3),
        )
        .lit(1)
        .render(D3DRS_VERTEXBLEND, D3DVBF_2WEIGHTS)
        .render(D3DRS_INDEXEDVERTEXBLENDENABLE, 1),
        VsCase::new("texgen", vs_layout(normal, &[2, 2], 0))
            .stage(
                0,
                D3DTSS_TEXCOORDINDEX,
                D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR | 1,
            )
            .stage(
                0,
                D3DTSS_TEXTURETRANSFORMFLAGS,
                D3DTTFF_COUNT3 | D3DTTFF_PROJECTED,
            )
            .stage(1, D3DTSS_TEXCOORDINDEX, D3DTSS_TCI_SPHEREMAP),
        VsCase::new("plain", vs_layout(FfVsLayoutFlags::HAS_COLOR0, &[2], 0)),
        fog_through,
    ]
}

/// The render states the vertex sweep sets one at a time, with the values each takes.
fn vs_guard_render_states() -> Vec<(&'static str, u32, Vec<u32>)> {
    use mtld3d_types::{
        D3DRS_AMBIENTMATERIALSOURCE, D3DRS_CLIPPING, D3DRS_CLIPPLANEENABLE, D3DRS_COLORVERTEX,
        D3DRS_DIFFUSEMATERIALSOURCE, D3DRS_EMISSIVEMATERIALSOURCE, D3DRS_INDEXEDVERTEXBLENDENABLE,
        D3DRS_LIGHTING, D3DRS_LOCALVIEWER, D3DRS_NORMALIZENORMALS, D3DRS_POINTSCALEENABLE,
        D3DRS_RANGEFOGENABLE, D3DRS_SPECULARENABLE, D3DRS_SPECULARMATERIALSOURCE,
        D3DRS_VERTEXBLEND,
    };
    let toggle = || vec![0, 1];
    let source = || vec![0, 1, 2];
    vec![
        ("LIGHTING", D3DRS_LIGHTING, toggle()),
        ("SPECULARENABLE", D3DRS_SPECULARENABLE, toggle()),
        ("COLORVERTEX", D3DRS_COLORVERTEX, toggle()),
        ("LOCALVIEWER", D3DRS_LOCALVIEWER, toggle()),
        ("NORMALIZENORMALS", D3DRS_NORMALIZENORMALS, toggle()),
        (
            "DIFFUSEMATERIALSOURCE",
            D3DRS_DIFFUSEMATERIALSOURCE,
            source(),
        ),
        (
            "AMBIENTMATERIALSOURCE",
            D3DRS_AMBIENTMATERIALSOURCE,
            source(),
        ),
        (
            "SPECULARMATERIALSOURCE",
            D3DRS_SPECULARMATERIALSOURCE,
            source(),
        ),
        (
            "EMISSIVEMATERIALSOURCE",
            D3DRS_EMISSIVEMATERIALSOURCE,
            source(),
        ),
        ("FOGENABLE", D3DRS_FOGENABLE, toggle()),
        ("FOGVERTEXMODE", D3DRS_FOGVERTEXMODE, vec![0, 1, 2, 3]),
        ("FOGTABLEMODE", D3DRS_FOGTABLEMODE, vec![0, 1, 2, 3]),
        ("RANGEFOGENABLE", D3DRS_RANGEFOGENABLE, toggle()),
        ("VERTEXBLEND", D3DRS_VERTEXBLEND, vec![0, 1, 2, 3, 255, 256]),
        (
            "INDEXEDVERTEXBLENDENABLE",
            D3DRS_INDEXEDVERTEXBLENDENABLE,
            toggle(),
        ),
        ("POINTSCALEENABLE", D3DRS_POINTSCALEENABLE, toggle()),
        ("CLIPPING", D3DRS_CLIPPING, toggle()),
        ("CLIPPLANEENABLE", D3DRS_CLIPPLANEENABLE, vec![0, 1, 0b11]),
    ]
}

/// Every vertex state one value away from `base`.
///
/// The value is a render state, a stage state, a layout value, the bound
/// textures, the lights or the passed-through elements.
fn vs_guard_neighbours(base: &VsCase) -> Vec<VsCase> {
    use mtld3d_types::D3DTTFF_PROJECTED;
    let mut cases = vec![base.with("nothing")];
    for (name, state, values) in vs_guard_render_states() {
        for value in values {
            cases.push(base.with(&format!("{name} {value}")).render(state, value));
        }
    }
    for stage in 0..3 {
        for mode in 0..=5u32 {
            for set in 0..=3 {
                cases.push(base.with(&format!("stage {stage} TCI {mode}/{set}")).stage(
                    stage,
                    D3DTSS_TEXCOORDINDEX,
                    (mode << 16) | set,
                ));
            }
        }
        for count in 0..=5 {
            for projected in [0, D3DTTFF_PROJECTED] {
                cases.push(
                    base.with(&format!("stage {stage} TTFF {count}/{projected:#x}"))
                        .stage(stage, D3DTSS_TEXTURETRANSFORMFLAGS, count | projected),
                );
            }
        }
        let mut toggled = base.with(&format!("stage {stage} texture toggled"));
        toggled.bound ^= 1 << stage;
        cases.push(toggled);
    }
    for flag in FfVsLayoutFlags::all().iter() {
        let mut toggled = base.with(&format!("layout {flag:?} toggled"));
        toggled.layout.flags ^= flag;
        cases.push(toggled);
    }
    for count in 0..=3 {
        let mut sets = base.with(&format!("{count} coordinate sets"));
        sets.layout.tex_coord_count = count;
        cases.push(sets);
    }
    for set in 0..3 {
        for dim in 0..=4 {
            let mut dims = base.with(&format!("set {set} dimension {dim}"));
            dims.layout.tex_coord_dims[set] = dim;
            cases.push(dims);
        }
    }
    for weights in 0..=4 {
        let mut layout = base.with(&format!("{weights} weights"));
        layout.layout.declared_weights_count = weights;
        cases.push(layout);
    }
    for lights in 0..=2 {
        let mut lit = base.with(&format!("lights {lights}"));
        lit.lights = lights;
        cases.push(lit);
    }
    // FOG0, COLOR2 and the secondary position, each passed through alone.
    for code in [0, 0xB0, 0xA2, 0x01] {
        let mut through = base.with(&format!("passthrough {code:#x}"));
        through.passthrough = [0; MAX_LINKED_INPUTS];
        through.passthrough[0] = code;
        cases.push(through);
    }
    cases
}

/// The MSL of a key, marked where only the AIR shader of the key differs.
fn vs_guard_text(key: &FfVsKey) -> String {
    let mut text = emit_vs(key);
    if key.far_reflection() {
        text.push_str("// The AIR shader reflects the view axis.\n");
    }
    text
}

/// No two canonical forms of the vertex keys `build_vs_key` produces emit one shader.
///
/// Each base state, and every state one value away from it, builds its key
/// through `build_vs_key` and the encoder's canonical pass; its canonical key
/// emits the text its raw key emits, and the raw key's constant row count,
/// which sizes the upload, covers the canonical key's.
#[test]
fn no_two_fixed_function_vertex_keys_emit_one_shader() {
    let mut sweep = GuardSweep::new();
    for base in vs_guard_bases() {
        for case in vs_guard_neighbours(&base) {
            let (ff, raw) = case.raw_key();
            let key = raw.canonical();
            let text = emit_vs(&key);
            assert_eq!(emit_vs(&raw), text, "{}", case.what);
            assert_eq!(key.canonical(), key, "{}", case.what);
            assert!(
                ff.ff_vs_row_count(&raw) >= ff.ff_vs_row_count(&key),
                "{}: the API thread uploads fewer rows than the canonical key reads",
                case.what
            );
            sweep.record(vs_guard_text(&key), vs_key_fields(&key), &case.what);
        }
    }
    sweep.assert_sound(&[("reserved", "padding the hash skips, not shader state")]);
}
