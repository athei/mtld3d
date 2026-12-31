//! Fixed-function transform + texture-stage routing + alpha test.

use mtld3d_tests::{
    CubeTexture, Harness, LitVertex, PosVertex, RhwVertex, SpecularVertex, Texture, TexturedVertex,
    Vertex, assert_pixel_approx,
};
use mtld3d_types::{
    D3DCMP_GREATER, D3DCOLORVALUE, D3DCULL_NONE, D3DFMT_A8R8G8B8, D3DFVF_DIFFUSE,
    D3DFVF_LASTBETA_UBYTE4, D3DFVF_NORMAL, D3DFVF_SPECULAR, D3DFVF_TEX1, D3DFVF_XYZ, D3DFVF_XYZB1,
    D3DFVF_XYZB2, D3DFVF_XYZRHW, D3DLIGHT_DIRECTIONAL, D3DLIGHT_POINT, D3DLIGHT_SPOT, D3DLIGHT9,
    D3DMATERIAL9, D3DMCS_MATERIAL, D3DPOOL_MANAGED, D3DPT_TRIANGLELIST, D3DPT_TRIANGLESTRIP,
    D3DRS_ALPHAFUNC, D3DRS_ALPHAREF, D3DRS_ALPHATESTENABLE, D3DRS_AMBIENT,
    D3DRS_AMBIENTMATERIALSOURCE, D3DRS_CULLMODE, D3DRS_DIFFUSEMATERIALSOURCE,
    D3DRS_EMISSIVEMATERIALSOURCE, D3DRS_INDEXEDVERTEXBLENDENABLE, D3DRS_LIGHTING,
    D3DRS_LOCALVIEWER, D3DRS_NORMALIZENORMALS, D3DRS_SPECULARENABLE, D3DRS_VERTEXBLEND,
    D3DSAMP_ADDRESSU, D3DSAMP_ADDRESSV, D3DSAMP_MAGFILTER, D3DSAMP_MINFILTER, D3DTA_ALPHAREPLICATE,
    D3DTA_DIFFUSE, D3DTA_SPECULAR, D3DTA_TEXTURE, D3DTADDRESS_CLAMP, D3DTADDRESS_WRAP,
    D3DTEXF_POINT, D3DTOP_DISABLE, D3DTOP_MODULATE, D3DTOP_SELECTARG1, D3DTS_PROJECTION,
    D3DTS_TEXTURE0, D3DTS_VIEW, D3DTS_WORLD, D3DTSS_ALPHAARG1, D3DTSS_ALPHAOP, D3DTSS_COLORARG1,
    D3DTSS_COLORARG2, D3DTSS_COLOROP, D3DTSS_TCI_CAMERASPACENORMAL, D3DTSS_TCI_CAMERASPACEPOSITION,
    D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR, D3DTSS_TCI_SPHEREMAP, D3DTSS_TEXCOORDINDEX,
    D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_COUNT2, D3DTTFF_COUNT3, D3DVBF_1WEIGHTS, D3DVECTOR,
};

#[rustfmt::skip]
const IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
];

const BLUE: u32 = 0xFF00_00FF;

const fn solid_triangle(color: u32) -> [Vertex; 3] {
    [
        Vertex {
            x: 0.0,
            y: 0.5,
            z: 0.5,
            color,
        },
        Vertex {
            x: 0.5,
            y: -0.5,
            z: 0.5,
            color,
        },
        Vertex {
            x: -0.5,
            y: -0.5,
            z: 0.5,
            color,
        },
    ]
}

const fn specular_triangle(diffuse: u32, specular: u32) -> [SpecularVertex; 3] {
    [
        SpecularVertex {
            x: 0.0,
            y: 0.5,
            z: 0.5,
            diffuse,
            specular,
        },
        SpecularVertex {
            x: 0.5,
            y: -0.5,
            z: 0.5,
            diffuse,
            specular,
        },
        SpecularVertex {
            x: -0.5,
            y: -0.5,
            z: 0.5,
            diffuse,
            specular,
        },
    ]
}

#[test]
fn transform_round_trips() {
    let h = Harness::new();
    assert_eq!(h.set_transform(D3DTS_VIEW, &IDENTITY), 0, "SetTransform");
    assert_eq!(
        h.transform(D3DTS_VIEW).map(f32::to_bits),
        IDENTITY.map(f32::to_bits),
        "GetTransform must return the matrix we set",
    );
}

#[test]
fn ff_passes_vertex_diffuse() {
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    // Identity WVP flips the device onto the emit_ff path; result equals the
    // hard-coded passthrough.
    for state in [D3DTS_WORLD, D3DTS_VIEW, D3DTS_PROJECTION] {
        assert_eq!(h.set_transform(state, &IDENTITY), 0, "SetTransform");
    }
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE), 0, "SetFVF");
    h.select_diffuse_stage(0);

    let tri = solid_triangle(0xFF00_FF00);
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), 0, "draw");
    });
    assert_eq!(h.read_pixel(10, 10), BLUE, "corner stays background");
    assert_eq!(
        h.read_pixel(320, 280),
        0xFF00_FF00,
        "center is FF vertex green"
    );
}

#[test]
fn alpha_test_discards_transparent() {
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE), 0, "SetFVF");
    h.select_diffuse_stage(0);

    assert_eq!(h.set_render_state(D3DRS_ALPHATESTENABLE, 1), 0);
    assert_eq!(h.set_render_state(D3DRS_ALPHAFUNC, D3DCMP_GREATER), 0);
    assert_eq!(h.set_render_state(D3DRS_ALPHAREF, 0x80), 0);

    // alpha = 0 (A byte of D3DCOLOR) fails GREATER 0x80 → every fragment killed.
    let tri = solid_triangle(0x0000_FF00);
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), 0, "draw");
    });
    assert_eq!(
        h.read_pixel(320, 280),
        BLUE,
        "alpha test discarded all fragments"
    );
}

#[rustfmt::skip]
const SCALE_2X: [f32; 16] = [
    2.0, 0.0, 0.0, 0.0,
    0.0, 2.0, 0.0, 0.0,
    0.0, 0.0, 2.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
];

#[test]
fn multiply_transform_composes() {
    let h = Harness::new();
    assert_eq!(
        h.set_transform(D3DTS_VIEW, &IDENTITY),
        0,
        "SetTransform identity"
    );
    // identity * scale = scale.
    assert_eq!(
        h.multiply_transform(D3DTS_VIEW, &SCALE_2X),
        0,
        "MultiplyTransform"
    );
    assert_eq!(
        h.transform(D3DTS_VIEW).map(f32::to_bits),
        SCALE_2X.map(f32::to_bits),
        "VIEW = identity * scale",
    );
    // D3D9 specifies New = pMatrix * Old. A scale and a translation do not
    // commute: scale * translate keeps the translation at 10, the other order
    // would scale it to 20.
    let mut expected = SCALE_2X;
    expected[12] = 10.0;
    assert_eq!(h.set_transform(D3DTS_VIEW, &translate_x(10.0)), 0);
    assert_eq!(h.multiply_transform(D3DTS_VIEW, &SCALE_2X), 0);
    assert_eq!(
        h.transform(D3DTS_VIEW).map(f32::to_bits),
        expected.map(f32::to_bits),
        "VIEW = scale * translate",
    );
}

#[test]
fn multiply_transform_while_recording_premultiplies_the_live_matrix() {
    // MultiplyTransform is not recorded: inside Begin/EndStateBlock it
    // composes with the device's matrix, not with the one the block holds.
    let h = Harness::new();
    assert_eq!(h.set_transform(D3DTS_VIEW, &translate_x(10.0)), 0);
    assert_eq!(h.begin_state_block(), 0, "BeginStateBlock");
    assert_eq!(h.set_transform(D3DTS_VIEW, &translate_x(3.0)), 0);
    assert_eq!(h.multiply_transform(D3DTS_VIEW, &SCALE_2X), 0);
    let block = h.end_state_block();
    let mut live = SCALE_2X;
    live[12] = 10.0;
    assert_eq!(
        h.transform(D3DTS_VIEW).map(f32::to_bits),
        live.map(f32::to_bits),
        "live VIEW = scale * translate(10)",
    );
    assert_eq!(block.apply(), 0, "Apply");
    assert_eq!(
        h.transform(D3DTS_VIEW).map(f32::to_bits),
        translate_x(3.0).map(f32::to_bits),
        "the block holds the recorded SetTransform alone",
    );
}

#[test]
fn multiply_transform_world_places_a_child_in_its_parents_space() {
    // A half-size child under a parent that moves right by 0.5 is drawn at
    // x = 0.5. The other order would halve the parent's translation and draw
    // it around x = 0.25.
    let mut half = IDENTITY;
    half[0] = 0.5;
    half[5] = 0.5;
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE), 0, "SetFVF");
    h.select_diffuse_stage(0);
    assert_eq!(h.set_transform(D3DTS_WORLD, &translate_x(0.5)), 0);
    assert_eq!(h.multiply_transform(D3DTS_WORLD, &half), 0);

    let tri = solid_triangle(0xFF00_FF00);
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), 0, "draw");
    });
    assert_eq!(h.read_pixel(480, 264), 0xFF00_FF00, "child at x = 0.5");
    assert_eq!(h.read_pixel(400, 264), BLUE, "nothing at x = 0.25");
}

#[test]
fn transform_states_round_trip() {
    let h = Harness::new();
    for state in [D3DTS_WORLD, D3DTS_VIEW, D3DTS_PROJECTION, D3DTS_TEXTURE0] {
        assert_eq!(h.set_transform(state, &SCALE_2X), 0, "SetTransform {state}");
        assert_eq!(
            h.transform(state).map(f32::to_bits),
            SCALE_2X.map(f32::to_bits),
            "GetTransform {state} round-trip",
        );
    }
}

#[test]
fn material_round_trips() {
    let h = Harness::new();
    let diffuse = D3DCOLORVALUE {
        r: 0.25,
        g: 0.5,
        b: 0.75,
        a: 1.0,
    };
    let material = D3DMATERIAL9 {
        diffuse,
        ambient: D3DCOLORVALUE::default(),
        specular: D3DCOLORVALUE::default(),
        emissive: D3DCOLORVALUE::default(),
        power: 16.0,
    };
    assert_eq!(h.set_material(&material), 0, "SetMaterial");
    let got = h.material();
    assert_eq!(
        got.power.to_bits(),
        16.0_f32.to_bits(),
        "material power round-trip"
    );
    assert_eq!(
        got.diffuse.g.to_bits(),
        0.5_f32.to_bits(),
        "material diffuse round-trip"
    );
}

#[test]
fn light_round_trips_and_enables() {
    let h = Harness::new();
    let light = D3DLIGHT9 {
        type_: D3DLIGHT_POINT,
        range: 50.0,
        ..D3DLIGHT9::default()
    };
    assert_eq!(h.set_light(0, &light), 0, "SetLight");
    let got = h.light(0);
    assert_eq!(got.type_, D3DLIGHT_POINT, "light type round-trip");
    assert_eq!(
        got.range.to_bits(),
        50.0_f32.to_bits(),
        "light range round-trip"
    );

    assert!(!h.light_enabled(0), "lights default disabled");
    assert_eq!(h.light_enable(0, true), 0, "LightEnable(0, true)");
    assert!(h.light_enabled(0), "GetLightEnable reflects enable");
}

#[test]
fn texture_arg_alpha_replicate() {
    // D3DTA_ALPHAREPLICATE broadcasts the diffuse alpha channel across RGB:
    // diffuse 0x80ff00ff (alpha 0x80) renders 0x808080.
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE), 0, "SetFVF");
    h.select_diffuse_stage(0);
    assert_eq!(
        h.set_texture_stage_state(0, D3DTSS_COLORARG1, D3DTA_DIFFUSE | D3DTA_ALPHAREPLICATE),
        0,
        "COLORARG1 = DIFFUSE | ALPHAREPLICATE",
    );

    let tri = solid_triangle(0x80ff_00ff);
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), 0, "draw");
    });

    let px = h.read_pixel(320, 280);
    let (r, g, b) = ((px >> 16) & 0xff, (px >> 8) & 0xff, px & 0xff);
    assert!(
        r.abs_diff(0x80) <= 2 && g.abs_diff(0x80) <= 2 && b.abs_diff(0x80) <= 2,
        "alpha (0x80) replicated to RGB, got 0x{px:08x}",
    );
}

#[test]
fn unlit_missing_diffuse_renders_white() {
    // An FVF without DIFFUSE reads opaque white for the FF diffuse input
    // — not the material diffuse constant.
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(h.set_fvf(D3DFVF_XYZ), 0, "SetFVF");
    h.select_diffuse_stage(0);

    let tri = [
        PosVertex {
            x: 0.0,
            y: 0.5,
            z: 0.5,
        },
        PosVertex {
            x: 0.5,
            y: -0.5,
            z: 0.5,
        },
        PosVertex {
            x: -0.5,
            y: -0.5,
            z: 0.5,
        },
    ];
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), 0, "draw");
    });
    assert_eq!(
        h.read_pixel(320, 280),
        0xFFFF_FFFF,
        "missing COLOR0 defaults to opaque white"
    );
}

#[test]
fn specular_add_joins_cascade_when_enabled() {
    // D3D9 end-of-cascade specular add: with lighting off, oD1 is the vertex
    // COLOR1 attribute; SPECULARENABLE adds its rgb to the cascade result
    // after the last texture stage. Diffuse green 0x80 + specular red 0x80 →
    // (0x80, 0x80, 0x00); with SPECULARENABLE off the red never lands.
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_SPECULAR),
        0,
        "SetFVF"
    );
    h.select_diffuse_stage(0);
    let tri = specular_triangle(0xFF00_8000, 0xFF80_0000);

    assert_eq!(
        h.set_render_state(D3DRS_SPECULARENABLE, 1),
        0,
        "specular on"
    );
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), 0, "draw");
    });
    let px = h.read_pixel(320, 280);
    let (r, g, b) = ((px >> 16) & 0xff, (px >> 8) & 0xff, px & 0xff);
    assert!(
        r.abs_diff(0x80) <= 2 && g.abs_diff(0x80) <= 2 && b <= 2,
        "specular red added to diffuse green, got 0x{px:08x}",
    );

    assert_eq!(
        h.set_render_state(D3DRS_SPECULARENABLE, 0),
        0,
        "specular off"
    );
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), 0, "draw");
    });
    let px = h.read_pixel(320, 280);
    let (r, g) = ((px >> 16) & 0xff, (px >> 8) & 0xff);
    assert!(
        r <= 2 && g.abs_diff(0x80) <= 2,
        "specular add disabled leaves diffuse only, got 0x{px:08x}",
    );
}

#[test]
fn lit_specular_uses_light_specular_color() {
    // The Blinn-Phong specular term weights by lightSpecular × matSpecular.
    // A green-diffuse / red-specular directional light over a black-diffuse,
    // white-specular material must produce a red highlight — green would
    // mean the term still reads the light's diffuse row.
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 1), 0, "lighting on");
    assert_eq!(
        h.set_render_state(D3DRS_SPECULARENABLE, 1),
        0,
        "specular on"
    );
    for state in [D3DTS_WORLD, D3DTS_VIEW, D3DTS_PROJECTION] {
        assert_eq!(h.set_transform(state, &IDENTITY), 0, "SetTransform");
    }
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_NORMAL), 0, "SetFVF");
    h.select_diffuse_stage(0);

    let material = D3DMATERIAL9 {
        diffuse: D3DCOLORVALUE {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        },
        ambient: D3DCOLORVALUE::default(),
        specular: D3DCOLORVALUE {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 0.0,
        },
        emissive: D3DCOLORVALUE::default(),
        power: 1.0,
    };
    assert_eq!(h.set_material(&material), 0, "SetMaterial");

    let light = D3DLIGHT9 {
        type_: D3DLIGHT_DIRECTIONAL,
        diffuse: D3DCOLORVALUE {
            r: 0.0,
            g: 1.0,
            b: 0.0,
            a: 0.0,
        },
        specular: D3DCOLORVALUE {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        },
        direction: D3DVECTOR {
            x: 0.0,
            y: 0.0,
            z: 1.0,
        },
        ..D3DLIGHT9::default()
    };
    assert_eq!(h.set_light(0, &light), 0, "SetLight");
    assert_eq!(h.light_enable(0, true), 0, "LightEnable");

    // Camera-facing triangle: normals point back at the viewer, so
    // ndotl = 1 and the half-vector term is large across the surface.
    let tri = [
        LitVertex {
            x: 0.0,
            y: 0.5,
            z: 0.5,
            nx: 0.0,
            ny: 0.0,
            nz: -1.0,
        },
        LitVertex {
            x: 0.5,
            y: -0.5,
            z: 0.5,
            nx: 0.0,
            ny: 0.0,
            nz: -1.0,
        },
        LitVertex {
            x: -0.5,
            y: -0.5,
            z: 0.5,
            nx: 0.0,
            ny: 0.0,
            nz: -1.0,
        },
    ];
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), 0, "draw");
    });
    let px = h.read_pixel(320, 280);
    let (r, g, b) = ((px >> 16) & 0xff, (px >> 8) & 0xff, px & 0xff);
    assert!(
        r >= 0xC0 && g <= 2 && b <= 2,
        "red highlight from light specular (diffuse green must not leak), got 0x{px:08x}",
    );
}

#[test]
fn lit_without_normal_still_emits_ambient_and_emissive() {
    // FF lighting with no vertex normal: the per-light N·L diffuse/specular
    // terms drop to zero, but the emissive and (global) ambient contributions
    // are normal-independent and must still light the surface. With global
    // ambient = white and a material whose ambient.b = 0.5, emissive.b = 0.25,
    // the result is emissive + ambient*global = 0.25 + 0.5 = 0.75 blue (0xC0).
    // A regression that gates all of lighting on the normal renders the raw
    // (white default) vertex colour instead.
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 1), 0, "lighting on");
    assert_eq!(
        h.set_render_state(D3DRS_AMBIENT, 0xFFFF_FFFF),
        0,
        "global ambient white"
    );
    assert_eq!(
        h.set_render_state(D3DRS_AMBIENTMATERIALSOURCE, D3DMCS_MATERIAL),
        0,
        "ambient from material"
    );
    assert_eq!(
        h.set_render_state(D3DRS_EMISSIVEMATERIALSOURCE, D3DMCS_MATERIAL),
        0,
        "emissive from material"
    );
    for state in [D3DTS_WORLD, D3DTS_VIEW, D3DTS_PROJECTION] {
        assert_eq!(h.set_transform(state, &IDENTITY), 0, "SetTransform");
    }
    assert_eq!(h.set_fvf(D3DFVF_XYZ), 0, "SetFVF (no normal)");
    h.select_diffuse_stage(0);

    let material = D3DMATERIAL9 {
        diffuse: D3DCOLORVALUE::default(),
        ambient: D3DCOLORVALUE {
            r: 0.0,
            g: 0.0,
            b: 0.5,
            a: 0.0,
        },
        specular: D3DCOLORVALUE::default(),
        emissive: D3DCOLORVALUE {
            r: 0.0,
            g: 0.0,
            b: 0.25,
            a: 0.0,
        },
        power: 0.0,
    };
    assert_eq!(h.set_material(&material), 0, "SetMaterial");

    let quad = [
        PosVertex {
            x: -1.0,
            y: -1.0,
            z: 0.5,
        },
        PosVertex {
            x: -1.0,
            y: 1.0,
            z: 0.5,
        },
        PosVertex {
            x: 1.0,
            y: -1.0,
            z: 0.5,
        },
        PosVertex {
            x: 1.0,
            y: -1.0,
            z: 0.5,
        },
        PosVertex {
            x: -1.0,
            y: 1.0,
            z: 0.5,
        },
        PosVertex {
            x: 1.0,
            y: 1.0,
            z: 0.5,
        },
    ];
    h.render_once(0xFF00_0000, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0, "draw");
    });
    let px = h.read_pixel(320, 240);
    let (r, g, b) = ((px >> 16) & 0xff, (px >> 8) & 0xff, px & 0xff);
    assert!(
        r <= 2 && g <= 2 && b.abs_diff(0xC0) <= 2,
        "no-normal lit draw must emit ambient+emissive (0x0000_00c0), got 0x{px:08x}",
    );
}

#[test]
fn spot_light_cone_limits_lighting() {
    // Spot at the eye aimed down +z. FF lighting is Gouraud (evaluated at
    // vertices), so each probe triangle sits entirely inside or entirely
    // outside the cone: the inner one within theta (full umbra factor),
    // the outer one beyond phi (zero).
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 1), 0, "lighting on");
    for state in [D3DTS_WORLD, D3DTS_VIEW, D3DTS_PROJECTION] {
        assert_eq!(h.set_transform(state, &IDENTITY), 0, "SetTransform");
    }
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_NORMAL), 0, "SetFVF");
    h.select_diffuse_stage(0);

    let material = D3DMATERIAL9 {
        diffuse: D3DCOLORVALUE {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 1.0,
        },
        ambient: D3DCOLORVALUE::default(),
        specular: D3DCOLORVALUE::default(),
        emissive: D3DCOLORVALUE::default(),
        power: 0.0,
    };
    assert_eq!(h.set_material(&material), 0, "SetMaterial");

    let light = D3DLIGHT9 {
        type_: D3DLIGHT_SPOT,
        diffuse: D3DCOLORVALUE {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 0.0,
        },
        direction: D3DVECTOR {
            x: 0.0,
            y: 0.0,
            z: 1.0,
        },
        range: 10.0,
        attenuation0: 1.0,
        falloff: 1.0,
        theta: 0.9,                        // ~52° full inner cone → half-angle ~26°
        phi: core::f32::consts::FRAC_PI_3, // 60° full outer cone → half-angle 30°
        ..D3DLIGHT9::default()
    };
    assert_eq!(h.set_light(0, &light), 0, "SetLight");
    assert_eq!(h.light_enable(0, true), 0, "LightEnable");

    let vert = |vx: f32, vy: f32| LitVertex {
        x: vx,
        y: vy,
        z: 0.5,
        nx: 0.0,
        ny: 0.0,
        nz: -1.0,
    };
    // Inner triangle: ±0.1 around the view axis at z = 0.5 → ~16° off
    // axis, inside the umbra. Outer triangle: 0.5..0.9 off axis → 45°+,
    // outside phi.
    let tris = [
        vert(0.0, 0.1),
        vert(0.1, -0.1),
        vert(-0.1, -0.1),
        vert(0.7, 0.3),
        vert(0.9, -0.3),
        vert(0.5, -0.3),
    ];
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &tris), 0, "draw");
    });

    let inside = h.read_pixel(320, 240);
    let (r, g, b) = ((inside >> 16) & 0xff, (inside >> 8) & 0xff, inside & 0xff);
    assert!(
        r >= 0xE0 && g >= 0xE0 && b >= 0xE0,
        "umbra vertexes take full diffuse, got 0x{inside:08x}",
    );

    let outside = h.read_pixel(544, 264);
    let (r, g, b) = (
        (outside >> 16) & 0xff,
        (outside >> 8) & 0xff,
        outside & 0xff,
    );
    assert!(
        r <= 2 && g <= 2 && b <= 2,
        "beyond-phi vertexes get zero light, got 0x{outside:08x}",
    );
}

#[test]
fn local_viewer_models_diverge_off_axis() {
    // D3DRS_LOCALVIEWER selects the specular view-vector model. For an
    // off-axis surface lit head-on by a directional light, the infinite
    // viewer's constant V is parallel to L (half-vector dot = 1 → full
    // highlight) while the local viewer's per-vertex V tilts away from
    // the axis (dimmer highlight under a power of 8).
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 1), 0, "lighting on");
    assert_eq!(
        h.set_render_state(D3DRS_SPECULARENABLE, 1),
        0,
        "specular on"
    );
    for state in [D3DTS_WORLD, D3DTS_VIEW, D3DTS_PROJECTION] {
        assert_eq!(h.set_transform(state, &IDENTITY), 0, "SetTransform");
    }
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_NORMAL), 0, "SetFVF");
    h.select_diffuse_stage(0);

    let material = D3DMATERIAL9 {
        diffuse: D3DCOLORVALUE {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        },
        ambient: D3DCOLORVALUE::default(),
        specular: D3DCOLORVALUE {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 0.0,
        },
        emissive: D3DCOLORVALUE::default(),
        power: 8.0,
    };
    assert_eq!(h.set_material(&material), 0, "SetMaterial");

    let light = D3DLIGHT9 {
        type_: D3DLIGHT_DIRECTIONAL,
        specular: D3DCOLORVALUE {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 0.0,
        },
        direction: D3DVECTOR {
            x: 0.0,
            y: 0.0,
            z: 1.0,
        },
        ..D3DLIGHT9::default()
    };
    assert_eq!(h.set_light(0, &light), 0, "SetLight");
    assert_eq!(h.light_enable(0, true), 0, "LightEnable");

    let vert = |vx: f32, vy: f32| LitVertex {
        x: vx,
        y: vy,
        z: 0.5,
        nx: 0.0,
        ny: 0.0,
        nz: -1.0,
    };
    // Off-axis triangle; probe at its centroid (NDC 0.6, 0.167 → pixel
    // 512, 200).
    let tri = [vert(0.4, 0.3), vert(0.8, 0.3), vert(0.6, -0.1)];

    assert_eq!(h.set_render_state(D3DRS_LOCALVIEWER, 1), 0, "local viewer");
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), 0, "draw");
    });
    let local = (h.read_pixel(512, 200) >> 16) & 0xff;

    assert_eq!(
        h.set_render_state(D3DRS_LOCALVIEWER, 0),
        0,
        "infinite viewer"
    );
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), 0, "draw");
    });
    let infinite = (h.read_pixel(512, 200) >> 16) & 0xff;

    assert!(
        infinite >= 0xF0,
        "infinite viewer: V ∥ L → full highlight, got 0x{infinite:02x}",
    );
    assert!(
        (0x40..=0xC8).contains(&local),
        "local viewer: tilted V dims the off-axis highlight, got 0x{local:02x}",
    );
}

#[test]
fn texture_arg_specular_selects_vertex_color1() {
    // D3DTA_SPECULAR routes the interpolated specular color (oD1) into the
    // stage cascade: SELECTARG1 on it must render the vertex COLOR1.
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_SPECULAR),
        0,
        "SetFVF"
    );
    h.select_diffuse_stage(0);
    assert_eq!(
        h.set_texture_stage_state(0, D3DTSS_COLORARG1, D3DTA_SPECULAR),
        0,
        "COLORARG1 = SPECULAR",
    );

    let tri = specular_triangle(0xFF00_FF00, 0xFFFF_0000);
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), 0, "draw");
    });
    assert_eq!(
        h.read_pixel(320, 280),
        0xFFFF_0000,
        "stage selects vertex specular red"
    );
}

/// Position, normal, diffuse and specular: the `XYZ | NORMAL | DIFFUSE | SPECULAR` FVF.
#[repr(C)]
struct LitSpecularVertex {
    position: [f32; 3],
    normal: [f32; 3],
    diffuse: u32,
    specular: u32,
}

#[test]
fn lit_draw_with_specular_off_passes_vertex_specular_to_a_stage() {
    // Lighting with SPECULARENABLE off computes no specular term, so oD1 is
    // the vertex COLOR1, which D3DTA_SPECULAR selects into the cascade.
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 1), 0, "lighting on");
    assert_eq!(
        h.set_render_state(D3DRS_SPECULARENABLE, 0),
        0,
        "specular off"
    );
    assert_eq!(
        h.set_fvf(D3DFVF_XYZ | D3DFVF_NORMAL | D3DFVF_DIFFUSE | D3DFVF_SPECULAR),
        0,
        "SetFVF"
    );
    h.select_diffuse_stage(0);
    assert_eq!(
        h.set_texture_stage_state(0, D3DTSS_COLORARG1, D3DTA_SPECULAR),
        0,
        "COLORARG1 = SPECULAR",
    );
    let tri = solid_triangle(0).map(|v| LitSpecularVertex {
        position: [v.x, v.y, v.z],
        normal: [0.0, 0.0, -1.0],
        diffuse: 0xFF00_FF00,
        specular: 0xFFFF_0000,
    });
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &tri), 0, "draw");
    });
    assert_eq!(
        h.read_pixel(320, 280),
        0xFFFF_0000,
        "stage selects the lit draw's vertex specular red"
    );
}

#[test]
fn sparse_light_indices_round_trip() {
    // D3D9 lets SetLight / LightEnable address light indices beyond
    // MaxActiveLights — that cap bounds only how many lights contribute to a
    // single draw, not the addressable range. Every slot up to MaxActiveLights —
    // and one past it — must round-trip. Indices at or above the 8 fast-path
    // slots take the sparse overflow store.
    let h = Harness::new();
    let max = h.device_caps().max_active_lights;

    // Enable each light up to the advertised maximum, then one beyond it.
    for i in 1..=(max + 1) {
        assert_eq!(h.light_enable(i, true), 0, "LightEnable({i}, true)");
        assert!(h.light_enabled(i), "light {i} reads back enabled");
    }

    // A SetLight at a high sparse index round-trips through GetLight.
    let high = max + 5;
    let light = D3DLIGHT9 {
        type_: D3DLIGHT_POINT,
        range: 25.0,
        ..D3DLIGHT9::default()
    };
    assert_eq!(h.set_light(high, &light), 0, "SetLight(high)");
    let got = h.light(high);
    assert_eq!(
        got.type_, D3DLIGHT_POINT,
        "high-index light type round-trip"
    );
    assert_eq!(
        got.range.to_bits(),
        25.0_f32.to_bits(),
        "high-index light range round-trip"
    );

    // Disabling a high sparse light sticks.
    assert_eq!(h.light_enable(high, false), 0, "LightEnable(high, false)");
    assert!(
        !h.light_enabled(high),
        "high-index light reads back disabled"
    );
}

/// Grey level of the lit rows' ambient plus emissive sum, as a channel value.
const TEXGEN_AMBIENT_LEVEL: u32 = 0x80;
/// The same with the directional light's full N.L diffuse term added.
const TEXGEN_DIFFUSE_LEVEL: u32 = 0xBF;
/// Unlit geometry without a vertex colour reads opaque white.
const TEXGEN_UNLIT_LEVEL: u32 = 0xFF;

/// A full-viewport quad at z = 0.5 as two triangles, positions only.
const TEXGEN_CORNERS: [(f32, f32); 6] = [
    (-1.0, -1.0),
    (-1.0, 1.0),
    (1.0, -1.0),
    (1.0, -1.0),
    (-1.0, 1.0),
    (1.0, 1.0),
];

/// Arm stage 0 to modulate a 2x2 texture, addressed by eye-space position, by the diffuse colour.
///
/// Every transform is the identity, so the generated coordinate is the vertex
/// position: `u = x`, `v = y`, both spanning -1..1 over the viewport. WRAP
/// addressing with POINT filtering turns that into quarter-viewport bands
/// alternating between the two texel columns and the two texel rows. The
/// texture is (0,0)=red (1,0)=green (0,1)=blue (1,1)=white.
///
/// The lighting inputs are chosen so each term is a distinct grey: global
/// ambient white over material ambient 0.25, emissive 0.25, and a directional
/// light along +z whose white diffuse meets material diffuse 0.25. A vertex
/// without a normal takes ambient plus emissive (0.5) and no N.L term; a
/// vertex facing the light adds the full diffuse (0.75).
fn arm_eye_position_texgen(h: &Harness) -> Texture<'_> {
    for state in [D3DTS_WORLD, D3DTS_VIEW, D3DTS_PROJECTION] {
        assert_eq!(h.set_transform(state, &IDENTITY), 0, "SetTransform");
    }
    for (state, value) in [
        (D3DRS_AMBIENT, 0xFFFF_FFFF),
        (D3DRS_DIFFUSEMATERIALSOURCE, D3DMCS_MATERIAL),
        (D3DRS_AMBIENTMATERIALSOURCE, D3DMCS_MATERIAL),
        (D3DRS_EMISSIVEMATERIALSOURCE, D3DMCS_MATERIAL),
    ] {
        assert_eq!(h.set_render_state(state, value), 0, "SetRenderState");
    }
    let grey = D3DCOLORVALUE {
        r: 0.25,
        g: 0.25,
        b: 0.25,
        a: 1.0,
    };
    let material = D3DMATERIAL9 {
        diffuse: grey,
        ambient: grey,
        specular: D3DCOLORVALUE::default(),
        emissive: grey,
        power: 0.0,
    };
    assert_eq!(h.set_material(&material), 0, "SetMaterial");
    let light = D3DLIGHT9 {
        type_: D3DLIGHT_DIRECTIONAL,
        diffuse: D3DCOLORVALUE {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 0.0,
        },
        direction: D3DVECTOR {
            x: 0.0,
            y: 0.0,
            z: 1.0,
        },
        ..D3DLIGHT9::default()
    };
    assert_eq!(h.set_light(0, &light), 0, "SetLight");
    assert_eq!(h.light_enable(0, true), 0, "LightEnable");

    let tex = h.create_texture(2, 2, 1, 0, D3DFMT_A8R8G8B8, 0);
    tex.lock_rect(0, 0)
        .write_u32(&[0xFFFF_0000, 0xFF00_FF00, 0xFF00_00FF, 0xFFFF_FFFF]);
    assert_eq!(h.set_texture(0, &tex), 0, "SetTexture");
    for (state, value) in [
        (D3DTSS_COLOROP, D3DTOP_MODULATE),
        (D3DTSS_COLORARG1, D3DTA_TEXTURE),
        (D3DTSS_COLORARG2, D3DTA_DIFFUSE),
        (D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
        (D3DTSS_ALPHAARG1, D3DTA_TEXTURE),
        (D3DTSS_TEXCOORDINDEX, D3DTSS_TCI_CAMERASPACEPOSITION),
    ] {
        assert_eq!(
            h.set_texture_stage_state(0, state, value),
            0,
            "SetTextureStageState"
        );
    }
    for (state, value) in [
        (D3DSAMP_MINFILTER, D3DTEXF_POINT),
        (D3DSAMP_MAGFILTER, D3DTEXF_POINT),
        (D3DSAMP_ADDRESSU, D3DTADDRESS_WRAP),
        (D3DSAMP_ADDRESSV, D3DTADDRESS_WRAP),
    ] {
        assert_eq!(h.set_sampler_state(0, state, value), 0, "SetSamplerState");
    }
    tex
}

/// Probe the centre of one band per texel, plus one band right of the origin.
///
/// `level` is the grey the diffuse colour contributes, so each probe expects
/// its texel scaled by it. A draw Metal rejected leaves the clear colour, and
/// a stage that fell back to the absent vertex coordinate reads the (0,0)
/// texel everywhere.
fn assert_eye_position_texgen(h: &Harness, level: u32, context: &str) {
    let grey = |mask: u32| 0xFF00_0000 | ((level * 0x0001_0101) & mask);
    for (x, y, mask, texel) in [
        (80, 180, 0x00FF_0000, "red (0,0) at x=-0.75 y=0.25"),
        (240, 180, 0x0000_FF00, "green (1,0) at x=-0.25 y=0.25"),
        (80, 60, 0x0000_00FF, "blue (0,1) at x=-0.75 y=0.75"),
        (240, 60, 0x00FF_FFFF, "white (1,1) at x=-0.25 y=0.75"),
        (560, 420, 0x0000_FF00, "green (1,0) at x=0.75 y=-0.75"),
    ] {
        assert_pixel_approx(
            h.read_pixel(x, y),
            grey(mask),
            2,
            &format!("{context}: {texel}"),
        );
    }
}

#[test]
fn texgen_cameraspaceposition_lit_without_normal() {
    // Lighting declares the eye-space position for its own use whether or not
    // the vertex has a normal, and the texgen stage reads that same value.
    // Without a normal the light's N.L term is dropped, so the texel is
    // modulated by ambient plus emissive alone.
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 1), 0, "lighting on");
    assert_eq!(h.set_fvf(D3DFVF_XYZ), 0, "SetFVF (no normal)");
    let _tex = arm_eye_position_texgen(&h);
    let quad = TEXGEN_CORNERS.map(|(x, y)| PosVertex { x, y, z: 0.5 });
    h.render_once(0xFFFF_00FF, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0, "draw");
    });
    assert_eye_position_texgen(&h, TEXGEN_AMBIENT_LEVEL, "lit, no normal");
}

#[test]
fn texgen_cameraspaceposition_lit_with_normal() {
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 1), 0, "lighting on");
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_NORMAL), 0, "SetFVF");
    let _tex = arm_eye_position_texgen(&h);
    let quad = TEXGEN_CORNERS.map(|(x, y)| LitVertex {
        x,
        y,
        z: 0.5,
        nx: 0.0,
        ny: 0.0,
        nz: -1.0,
    });
    h.render_once(0xFFFF_00FF, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0, "draw");
    });
    assert_eye_position_texgen(&h, TEXGEN_DIFFUSE_LEVEL, "lit, normal");
}

#[test]
fn texgen_cameraspaceposition_unlit() {
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(h.set_fvf(D3DFVF_XYZ), 0, "SetFVF (no normal)");
    let _tex = arm_eye_position_texgen(&h);
    let quad = TEXGEN_CORNERS.map(|(x, y)| PosVertex { x, y, z: 0.5 });
    h.render_once(0xFFFF_00FF, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0, "draw");
    });
    assert_eye_position_texgen(&h, TEXGEN_UNLIT_LEVEL, "unlit, no normal");
}

/// The colour of texel (`col`, `row`) of the 4x4 sphere-map texture.
///
/// Red encodes the column and green the row in steps of 0x55, so a probe
/// names the texel it read and a swapped or negated axis lands on a different
/// colour. Blue is a constant 0x40, which keeps every texel apart from the
/// magenta clear colour.
const fn sphere_texel(col: u32, row: u32) -> u32 {
    0xFF00_0040 | ((col * 0x55) << 16) | ((row * 0x55) << 8)
}

/// Arm stage 0 to show a 4x4 texture addressed by the sphere map, unmodulated.
///
/// `view` and `projection` place the quad: the sphere map depends on the
/// direction from the eye to the vertex, so the tests move the geometry far
/// from the eye in view space, which makes that direction the same for every
/// vertex to within a hundredth, and undo the move in the projection.
fn arm_sphere_map<'h>(h: &'h Harness, view: &[f32; 16], projection: &[f32; 16]) -> Texture<'h> {
    assert_eq!(h.set_transform(D3DTS_WORLD, &IDENTITY), 0, "world");
    assert_eq!(h.set_transform(D3DTS_VIEW, view), 0, "view");
    assert_eq!(h.set_transform(D3DTS_PROJECTION, projection), 0, "proj");
    let tex = h.create_texture(4, 4, 1, 0, D3DFMT_A8R8G8B8, 0);
    let mut texels = [0u32; 16];
    for row in 0..4u32 {
        for col in 0..4u32 {
            texels[(row * 4 + col) as usize] = sphere_texel(col, row);
        }
    }
    tex.lock_rect(0, 0).write_u32(&texels);
    assert_eq!(h.set_texture(0, &tex), 0, "SetTexture");
    for (state, value) in [
        (D3DTSS_COLOROP, D3DTOP_SELECTARG1),
        (D3DTSS_COLORARG1, D3DTA_TEXTURE),
        (D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
        (D3DTSS_ALPHAARG1, D3DTA_TEXTURE),
        (D3DTSS_TEXCOORDINDEX, D3DTSS_TCI_SPHEREMAP),
    ] {
        assert_eq!(
            h.set_texture_stage_state(0, state, value),
            0,
            "SetTextureStageState"
        );
    }
    for (state, value) in [
        (D3DSAMP_MINFILTER, D3DTEXF_POINT),
        (D3DSAMP_MAGFILTER, D3DTEXF_POINT),
        (D3DSAMP_ADDRESSU, D3DTADDRESS_WRAP),
        (D3DSAMP_ADDRESSV, D3DTADDRESS_WRAP),
    ] {
        assert_eq!(h.set_sampler_state(0, state, value), 0, "SetSamplerState");
    }
    tex
}

/// View matrix that moves the geometry 100 units down the view axis.
#[rustfmt::skip]
const SPHERE_VIEW_AXIAL: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 100.0, 1.0,
];

/// Projection that brings eye-space z = 100 back to depth 0.5.
#[rustfmt::skip]
const SPHERE_PROJ_AXIAL: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 0.005, 0.0,
    0.0, 0.0, 0.0, 1.0,
];

/// Draw one quad per viewport quadrant, each with its own normal, under the sphere map.
///
/// The quadrant with signs (`sx`, `sy`) carries the unit normal
/// (0.576 `sx`, 0.168 `sy`, -0.8). With the eye-to-vertex direction
/// E = (0, 0, 1): N.E = -0.8, R = E - 2 (N.E) N = E + 1.6 N
/// = (0.9216 `sx`, 0.2688 `sy`, -0.28), R + (0, 0, -1) has length
/// sqrt(0.84935 + 0.07225 + 1.6384) = 1.6, so m = 3.2 and
/// (u, v) = (0.5 + 0.288 `sx`, 0.5 + 0.084 `sy`): 0.788 or 0.212 across,
/// 0.584 or 0.416 down. The x and y components differ so that a swapped axis
/// moves the coordinate to another texel. E is off the axis by at most 0.01
/// at the outer corners, which moves a coordinate by less than 0.006, and
/// every pixel interpolates between vertices that all lie in one texel.
fn draw_sphere_map_quadrants(h: &Harness) {
    let mut vertices = Vec::with_capacity(24);
    for (sx, sy) in [(1.0f32, 1.0f32), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
        for (cx, cy) in TEXGEN_CORNERS {
            // Map the corner from -1..1 onto the quadrant without mirroring
            // it, so every quad keeps the clockwise winding.
            vertices.push(LitVertex {
                x: f32::midpoint(sx, cx),
                y: f32::midpoint(sy, cy),
                z: 0.0,
                nx: 0.576 * sx,
                ny: 0.168 * sy,
                nz: -0.8,
            });
        }
    }
    h.render_once(0xFFFF_00FF, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 8, &vertices),
            0,
            "draw"
        );
    });
}

/// Probe the centre of each quadrant for the texel (`col`, `row`) it must show.
///
/// The array is ordered right-top, right-bottom, left-top, left-bottom, the
/// order [`draw_sphere_map_quadrants`] draws in.
fn assert_sphere_map_quadrants(h: &Harness, expected: [(u32, u32); 4], context: &str) {
    for ((x, y), (col, row)) in [(480, 120), (480, 360), (160, 120), (160, 360)]
        .into_iter()
        .zip(expected)
    {
        assert_pixel_approx(
            h.read_pixel(x, y),
            sphere_texel(col, row),
            2,
            &format!("{context}: texel ({col}, {row}) at ({x}, {y})"),
        );
    }
}

/// Texels the untransformed sphere map selects: column 3 or 0 from x, row 2 or 1 from y.
const SPHERE_QUADRANT_TEXELS: [(u32, u32); 4] = [(3, 2), (3, 1), (0, 2), (0, 1)];

#[test]
fn texgen_spheremap_selects_the_texel_by_normal() {
    // The FVF carries no texture coordinate, so a stage that passed its input
    // through reads texel (0, 0) everywhere.
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_NORMAL), 0, "SetFVF");
    let _tex = arm_sphere_map(&h, &SPHERE_VIEW_AXIAL, &SPHERE_PROJ_AXIAL);
    draw_sphere_map_quadrants(&h);
    assert_sphere_map_quadrants(&h, SPHERE_QUADRANT_TEXELS, "unlit");
}

#[test]
fn texgen_spheremap_lit_reads_the_lighting_normal() {
    // With lighting on the sphere map reads the eye-space normal and position
    // the lighting computation declares. The view is a pure translation, so
    // that normal is the vertex normal and the texels are the unlit ones.
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 1), 0, "lighting on");
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_NORMAL), 0, "SetFVF");
    let _tex = arm_sphere_map(&h, &SPHERE_VIEW_AXIAL, &SPHERE_PROJ_AXIAL);
    draw_sphere_map_quadrants(&h);
    assert_sphere_map_quadrants(&h, SPHERE_QUADRANT_TEXELS, "lit");
}

#[test]
fn texgen_spheremap_texture_transform_applies_after_generation() {
    // COUNT2 multiplies the generated coordinate by the stage matrix, here
    // u' = v + 0.25 and v' = u. D3D9 and the AIR shaders pad it to
    // (u, v, 1, 0) and the MSL shaders to (u, v, 0, 1), so the third and the
    // fourth row both hold the quarter offset, and one of them counts.
    // Right-top: (0.584 + 0.25, 0.788) = (0.834, 0.788), texel (3, 3);
    // right-bottom: (0.666, 0.788), texel (2, 3); left-top: (0.834, 0.212),
    // texel (3, 0); left-bottom: (0.666, 0.212), texel (2, 0).
    #[rustfmt::skip]
    const SWAP_AND_SHIFT: [f32; 16] = [
        0.0,  1.0, 0.0, 0.0,
        1.0,  0.0, 0.0, 0.0,
        0.25, 0.0, 1.0, 0.0,
        0.25, 0.0, 0.0, 1.0,
    ];
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_NORMAL), 0, "SetFVF");
    let _tex = arm_sphere_map(&h, &SPHERE_VIEW_AXIAL, &SPHERE_PROJ_AXIAL);
    assert_eq!(h.set_transform(D3DTS_TEXTURE0, &SWAP_AND_SHIFT), 0, "tex");
    assert_eq!(
        h.set_texture_stage_state(0, D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_COUNT2),
        0,
        "COUNT2"
    );
    draw_sphere_map_quadrants(&h);
    assert_sphere_map_quadrants(&h, [(3, 3), (2, 3), (3, 0), (2, 0)], "transformed");
}

#[test]
fn texgen_spheremap_without_normal_maps_the_view_direction() {
    // A vertex without a normal reads a zero normal, so R is the eye-to-vertex
    // direction E. The view moves the quad to (50, -50, 80) and the projection
    // moves it back: E = (5, -5, 8) / sqrt(114) = (0.4683, -0.4683, 0.7493),
    // m = 2 sqrt(2 - 2 * 0.7493) = 1.4162, (u, v) = (0.8306, 0.1694), texel
    // (3, 0) over the whole quad, where a denominator of 2 |R + (0, 0, 1)|
    // gives (0.6252, 0.3748), texel (2, 1). The FVF has no texture
    // coordinate, so a stage that fell back to its input reads texel (0, 0).
    #[rustfmt::skip]
    const VIEW: [f32; 16] = [
        1.0,   0.0,  0.0,  0.0,
        0.0,   1.0,  0.0,  0.0,
        0.0,   0.0,  1.0,  0.0,
        50.0, -50.0, 80.0, 1.0,
    ];
    #[rustfmt::skip]
    const PROJECTION: [f32; 16] = [
        1.0,   0.0,  0.0,     0.0,
        0.0,   1.0,  0.0,     0.0,
        0.0,   0.0,  0.00625, 0.0,
        -50.0, 50.0, 0.0,     1.0,
    ];
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(h.set_fvf(D3DFVF_XYZ), 0, "SetFVF (no normal)");
    let _tex = arm_sphere_map(&h, &VIEW, &PROJECTION);
    let quad = TEXGEN_CORNERS.map(|(x, y)| PosVertex { x, y, z: 0.0 });
    h.render_once(0xFFFF_00FF, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0, "draw");
    });
    for (x, y) in [(320, 240), (80, 60), (560, 420)] {
        assert_pixel_approx(
            h.read_pixel(x, y),
            sphere_texel(3, 0),
            2,
            &format!("no normal: texel (3, 0) at ({x}, {y})"),
        );
    }
}

#[test]
fn texgen_spheremap_coordinate_reaches_a_pixel_shader() {
    // A `ps_1_1` shader writes the generated coordinate out as the colour
    // (`texcoord t0; mov r0, t0`), so red and green read u and v. World and
    // view each translate by (0.2, 0.2, 0) and the projection is the
    // identity, so the triangle sits at z = 0.1 in eye space with the
    // unnormalized normal (0.8, 0, 0.7) at every vertex. Each vertex gets
    // R = reflect(normalize(posEye), N), m = 2 |R + (0, 0, -1)| and
    // (u, v) = R.xy / m + 0.5, and the pixel interpolates the three: at the
    // centre (0.514, 0.412), 0x836900, and at (240, 300) (0.527, 0.352),
    // 0x865a00. A denominator of 2 |R + (0, 0, 1)| gives 0x757d00 and
    // 0x787600. The generated w is not pinned, so the probes drop alpha.
    #[rustfmt::skip]
    const SHIFT: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.2, 0.2, 0.0, 1.0,
    ];
    const PS: &[u32] = &[
        0xffff_0101, // ps_1_1
        0x0000_0040, // texcoord t0
        0xb00f_0000,
        0x0000_0001, // mov r0, t0
        0x800f_0000,
        0xb0e4_0000,
        0x0000_ffff,
    ];
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_NORMAL), 0, "SetFVF");
    assert_eq!(h.set_transform(D3DTS_WORLD, &SHIFT), 0, "world");
    assert_eq!(h.set_transform(D3DTS_VIEW, &SHIFT), 0, "view");
    assert_eq!(h.set_transform(D3DTS_PROJECTION, &IDENTITY), 0, "proj");
    let ps = h.create_pixel_shader(PS);
    assert_eq!(h.set_pixel_shader(&ps), 0, "SetPixelShader");
    assert_eq!(
        h.set_texture_stage_state(0, D3DTSS_TEXCOORDINDEX, D3DTSS_TCI_SPHEREMAP),
        0,
        "SPHEREMAP"
    );
    let triangle = [(2.0, -2.0), (-2.0, -2.0), (0.0, 2.0)].map(|(x, y)| LitVertex {
        x,
        y,
        z: 0.1,
        nx: 0.8,
        ny: 0.0,
        nz: 0.7,
    });
    h.render_once(0xFFFF_FFFF, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 1, &triangle),
            0,
            "draw"
        );
    });
    for ((x, y), expected) in [((320, 240), 0x0083_6900), ((240, 300), 0x0086_5a00)] {
        assert_pixel_approx(
            h.read_pixel(x, y) & 0x00FF_FFFF,
            expected,
            2,
            &format!("sphere-map coordinate at ({x}, {y})"),
        );
    }
}

/// One solid colour per cube face, in `D3DCUBEMAP_FACES` order: +X, -X, +Y, -Y, +Z, -Z.
///
/// None of them is the grey the cube texgen tests clear to.
const CUBE_FACE_COLORS: [u32; 6] = [
    0xFFFF_0000,
    0xFF00_FF00,
    0xFF00_00FF,
    0xFFFF_FF00,
    0xFF00_FFFF,
    0xFFFF_FFFF,
];

/// Clear colour of the cube texgen tests, which no cube face carries.
const CUBE_TEXGEN_CLEAR: u32 = 0xFF20_2020;

/// Arm stage 0 to show a cube texture addressed by the generated vector `tci`, unmodulated.
///
/// The transforms are the ones the sphere-map tests use: the geometry sits 100
/// units down the view axis, so the eye-to-vertex direction is (0, 0, 1) to
/// within a hundredth at every vertex. The stage transforms the generated
/// vector with `D3DTTFF_COUNT3` and an identity matrix, the way a cube
/// environment map is set up.
fn arm_cube_texgen(h: &Harness, tci: u32) -> CubeTexture<'_> {
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_NORMAL), 0, "SetFVF");
    assert_eq!(h.set_transform(D3DTS_WORLD, &IDENTITY), 0, "world");
    assert_eq!(h.set_transform(D3DTS_VIEW, &SPHERE_VIEW_AXIAL), 0, "view");
    assert_eq!(
        h.set_transform(D3DTS_PROJECTION, &SPHERE_PROJ_AXIAL),
        0,
        "proj"
    );
    assert_eq!(h.set_transform(D3DTS_TEXTURE0, &IDENTITY), 0, "tex");
    let cube = h.create_cube_texture_owned(4, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    for (face, color) in (0u32..).zip(CUBE_FACE_COLORS) {
        cube.lock_rect(face, 0, 0).write_u32(&[color; 16]);
    }
    assert_eq!(h.set_cube_texture(0, &cube), 0, "SetTexture");
    for (state, value) in [
        (D3DTSS_COLOROP, D3DTOP_SELECTARG1),
        (D3DTSS_COLORARG1, D3DTA_TEXTURE),
        (D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
        (D3DTSS_ALPHAARG1, D3DTA_TEXTURE),
        (D3DTSS_TEXCOORDINDEX, tci),
        (D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_COUNT3),
    ] {
        assert_eq!(
            h.set_texture_stage_state(0, state, value),
            0,
            "SetTextureStageState"
        );
    }
    for (state, value) in [
        (D3DSAMP_MINFILTER, D3DTEXF_POINT),
        (D3DSAMP_MAGFILTER, D3DTEXF_POINT),
        (D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP),
        (D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP),
    ] {
        assert_eq!(h.set_sampler_state(0, state, value), 0, "SetSamplerState");
    }
    cube
}

/// Unit normals of the four cube texgen quads: right-top, right-bottom, left-top, left-bottom.
///
/// With the eye-to-vertex direction E = (0, 0, 1) the D3D9 reflection vector
/// is R = E - 2 (N.E) N = (-2 nz nx, -2 nz ny, 1 - 2 nz nz), and the cube face
/// is the axis of the largest component with its sign:
///
/// - (0.96, 0, -0.28): R = (0.5376, 0, 0.8432), face +Z; N names +X.
/// - (-0.6, 0, -0.8): R = (-0.96, 0, -0.28), face -X; N names -Z.
/// - (0, 0.6, -0.8): R = (0, 0.96, -0.28), face +Y; N names -Z.
/// - (0, -0.96, -0.28): R = (0, -0.5376, 0.8432), face +Z; N names -Y.
///
/// The negated vector names the opposite face each time, and no quad has R
/// and N on one face. E is off the axis by at most 0.01, which moves a
/// component of R by less than 0.01 against a lead of 0.3 or more, and every
/// pixel interpolates between vertices whose vectors all name one face.
const CUBE_TEXGEN_NORMALS: [(f32, f32, f32); 4] = [
    (0.96, 0.0, -0.28),
    (-0.6, 0.0, -0.8),
    (0.0, 0.6, -0.8),
    (0.0, -0.96, -0.28),
];

/// Draw one quad per viewport quadrant with its normal, then probe each quadrant's centre.
///
/// `faces` is the `D3DCUBEMAP_FACES` index each quadrant must show, in the
/// order of [`CUBE_TEXGEN_NORMALS`].
fn assert_cube_texgen_faces(h: &Harness, faces: [usize; 4], context: &str) {
    assert_scaled_normal_cube_texgen_faces(h, 1.0, faces, context);
}

/// [`assert_cube_texgen_faces`] with every model normal scaled to length `length`.
fn assert_scaled_normal_cube_texgen_faces(
    h: &Harness,
    length: f32,
    faces: [usize; 4],
    context: &str,
) {
    let mut vertices = Vec::with_capacity(24);
    for ((sx, sy), (nx, ny, nz)) in [(1.0f32, 1.0f32), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
        .into_iter()
        .zip(CUBE_TEXGEN_NORMALS)
    {
        for (cx, cy) in TEXGEN_CORNERS {
            vertices.push(LitVertex {
                x: f32::midpoint(sx, cx),
                y: f32::midpoint(sy, cy),
                z: 0.0,
                nx: nx * length,
                ny: ny * length,
                nz: nz * length,
            });
        }
    }
    h.render_once(CUBE_TEXGEN_CLEAR, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLELIST, 8, &vertices),
            0,
            "draw"
        );
    });
    for ((x, y), face) in [(480, 120), (480, 360), (160, 120), (160, 360)]
        .into_iter()
        .zip(faces)
    {
        assert_pixel_approx(
            h.read_pixel(x, y),
            CUBE_FACE_COLORS[face],
            2,
            &format!("{context}: cube face {face} at ({x}, {y})"),
        );
    }
}

#[test]
fn texgen_cube_reflection_vector_selects_the_mirror_face() {
    // The reflection vector leaves the surface on the side the eye is on, so
    // the four quads show +Z, -X, +Y and +Z. The negated vector would show
    // -Z, +X, -Y and -Z.
    let h = Harness::new();
    let _cube = arm_cube_texgen(&h, D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR);
    assert_cube_texgen_faces(&h, [4, 1, 2, 4], "reflection vector");
}

#[test]
fn texgen_cube_camera_space_normal_selects_the_face_the_normal_names() {
    // The same cube and quads addressed by the normal itself show +X, -Z, -Z
    // and -Y, which pins the face layout apart from the reflection.
    let h = Harness::new();
    let _cube = arm_cube_texgen(&h, D3DTSS_TCI_CAMERASPACENORMAL);
    assert_cube_texgen_faces(&h, [0, 5, 5, 3], "camera-space normal");
}

/// CAMERASPACENORMAL under a non-uniform world takes the normal lighting takes.
///
/// The world scales z by 4, which leaves the quads (all at z = 0) where they
/// are. The D3D9 normal matrix, the inverse transpose, divides each normal's z
/// by 4, so the four quads name +X, -X, +Y and -Y; the plain world matrix
/// would multiply it by 4 and turn all four to -Z.
#[test]
fn texgen_cube_camera_space_normal_uses_the_normal_matrix_under_a_scaled_world() {
    let h = Harness::new();
    let _cube = arm_cube_texgen(&h, D3DTSS_TCI_CAMERASPACENORMAL);
    let mut world = IDENTITY;
    world[10] = 4.0;
    assert_eq!(h.set_transform(D3DTS_WORLD, &world), 0, "world");
    assert_cube_texgen_faces(&h, [0, 1, 2, 3], "camera-space normal, world z x4");
}

/// The reflection vector reflects about the unnormalized normal unless NORMALIZENORMALS is set.
///
/// Every model normal has length 2. Reflecting E = (0, 0, 1) about N = 2u
/// gives E - 8 (E.u) u, so the quads show +X, -Z, -Z and -Y; about the unit u
/// they show +Z, -X, +Y and +Z. Lighting on or off does not change which
/// normal the stage reads.
#[test]
fn texgen_cube_reflection_vector_renormalizes_only_under_normalizenormals() {
    let h = Harness::new();
    let _cube = arm_cube_texgen(&h, D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR);
    for lighting in [0, 1] {
        assert_eq!(h.set_render_state(D3DRS_LIGHTING, lighting), 0);
        for (normalize, faces) in [(0, [0, 5, 5, 3]), (1, [4, 1, 2, 4])] {
            assert_eq!(h.set_render_state(D3DRS_NORMALIZENORMALS, normalize), 0);
            assert_scaled_normal_cube_texgen_faces(
                &h,
                2.0,
                faces,
                &format!("reflection, lighting={lighting} normalizenormals={normalize}"),
            );
        }
    }
}

// ── Indexed vertex blending past the advertised palette index ──

const BLEND_RED: u32 = 0xFFFF_0000;

/// Position, one blend weight, four `UBYTE4` indices and a diffuse colour.
///
/// The FVF is `D3DFVF_XYZB2 | D3DFVF_LASTBETA_UBYTE4 | D3DFVF_DIFFUSE`, so the
/// second beta carries the indices rather than a weight.
#[repr(C)]
struct IndexedBlendVertex {
    position: [f32; 3],
    weight: f32,
    indices: [u8; 4],
    color: u32,
}

/// Row-major translation along x.
const fn translate_x(x: f32) -> [f32; 16] {
    let mut m = IDENTITY;
    m[12] = x;
    m
}

/// A quarter-sized quad, its whole weight on the bone `index` names.
fn indexed_quad(index: u8) -> [IndexedBlendVertex; 4] {
    [(-0.25, 0.25), (-0.25, -0.25), (0.25, 0.25), (0.25, -0.25)].map(|(x, y)| IndexedBlendVertex {
        position: [x, y, 0.5],
        weight: 1.0,
        indices: [index, 0, 0, 0],
        color: BLEND_RED,
    })
}

#[test]
fn indexed_vertex_blend_bounds_the_palette_at_the_advertised_index() {
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0);
    assert_eq!(h.set_render_state(D3DRS_CULLMODE, D3DCULL_NONE), 0);
    for state in [D3DTS_VIEW, D3DTS_PROJECTION] {
        assert_eq!(h.set_transform(state, &IDENTITY), 0);
    }
    // The device names the last matrix a blended vertex may index; the test
    // reads it rather than restating it, since the layout owns the number.
    let cap = h.device_caps().max_vertex_blend_matrix_index;
    assert!(cap > 1, "no palette to bound");
    // The palette the draw reads: bone 1 shifts right, the last bone the
    // advertised cap covers shifts left, and a matrix at the highest index
    // D3D9 accepts sits far off screen. Setting it raises the palette's
    // high-water mark to 255, four rows per matrix past the constant block.
    assert_eq!(h.set_transform(D3DTS_WORLD, &IDENTITY), 0);
    assert_eq!(h.set_transform(D3DTS_WORLD + 1, &translate_x(0.5)), 0);
    assert_eq!(h.set_transform(D3DTS_WORLD + cap, &translate_x(-0.5)), 0);
    assert_eq!(h.set_transform(D3DTS_WORLD + 255, &translate_x(10.0)), 0);
    assert_eq!(h.set_render_state(D3DRS_VERTEXBLEND, D3DVBF_1WEIGHTS), 0);
    assert_eq!(h.set_render_state(D3DRS_INDEXEDVERTEXBLENDENABLE, 1), 0);
    assert_eq!(
        h.set_fvf(D3DFVF_XYZB2 | D3DFVF_LASTBETA_UBYTE4 | D3DFVF_DIFFUSE),
        0
    );
    h.select_diffuse_stage(0);

    // An in-range bone still lands where its matrix puts it, although the
    // palette now runs to index 255.
    let in_range = indexed_quad(1);
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &in_range),
            0,
            "in-range draw"
        );
    });
    assert_eq!(h.read_pixel(480, 240), BLEND_RED, "bone 1 shifted right");
    assert_eq!(h.read_pixel(320, 240), BLUE, "nothing left at the origin");

    // A bone past the advertised cap is undefined in D3D9 and clamped here,
    // so it draws with the last matrix the constant block carries rather than
    // reading rows no draw ever bound. The first index outside the cap and one
    // far outside it land on the same matrix.
    let first_past = u8::try_from(cap + 1).expect("a cap under 255 leaves a higher index");
    for index in [first_past, 200] {
        let past_cap = indexed_quad(index);
        h.render_once(BLUE, |d| {
            assert_eq!(
                d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &past_cap),
                0,
                "draw with bone {index}"
            );
        });
        assert_eq!(
            h.read_pixel(160, 240),
            BLEND_RED,
            "bone {index} clamped onto the last matrix the block holds"
        );
        assert_eq!(
            h.read_pixel(320, 240),
            BLUE,
            "bone {index} left nothing at the origin"
        );
    }
}

/// Position, one `D3DCOLOR` blend-index word and a diffuse colour.
///
/// The FVF is `D3DFVF_XYZB1 | D3DFVF_LASTBETA_D3DCOLOR | D3DFVF_DIFFUSE`: the
/// one beta is the packed indices, so the vertex carries no weight.
#[repr(C)]
struct ColorIndexVertex {
    position: [f32; 3],
    indices: u32,
    color: u32,
}

/// Position, one `FLOAT1` blend index and a diffuse colour, through a declaration.
#[repr(C)]
struct FloatIndexVertex {
    position: [f32; 3],
    index: f32,
    color: u32,
}

/// The quarter quad of [`indexed_quad`] with its indices in another vertex format.
fn quarter_quad<V>(vertex: impl Fn([f32; 3]) -> V) -> [V; 4] {
    [(-0.25, 0.25), (-0.25, -0.25), (0.25, 0.25), (0.25, -0.25)].map(|(x, y)| vertex([x, y, 0.5]))
}

/// Indexed blending reads `D3DCOLOR` and `FLOAT` blend indices as palette indices.
///
/// Under `D3DVBF_0WEIGHTS` the whole vertex follows the matrix its first index
/// names. Bone 1 shifts right, bone 3 left, and bone 0 off screen. The
/// `D3DCOLOR` word 0x00030201 holds the bytes 1, 2, 3, 0 in memory, and the
/// first of them is the index, so the quad lands right; the colour channel
/// order would pick 3 and land left. A `FLOAT1` index of 1.0 lands right too.
#[test]
fn indexed_vertex_blend_reads_d3dcolor_and_float_blend_indices() {
    use mtld3d_types::{
        D3DDECL_END, D3DDECLMETHOD_DEFAULT, D3DDECLTYPE_D3DCOLOR, D3DDECLTYPE_FLOAT1,
        D3DDECLTYPE_FLOAT3, D3DDECLUSAGE_BLENDINDICES, D3DDECLUSAGE_COLOR, D3DDECLUSAGE_POSITION,
        D3DFVF_LASTBETA_D3DCOLOR, D3DFVF_XYZB1, D3DVBF_0WEIGHTS, D3DVERTEXELEMENT9,
    };
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0);
    assert_eq!(h.set_render_state(D3DRS_CULLMODE, D3DCULL_NONE), 0);
    for state in [D3DTS_VIEW, D3DTS_PROJECTION] {
        assert_eq!(h.set_transform(state, &IDENTITY), 0);
    }
    assert_eq!(h.set_transform(D3DTS_WORLD, &translate_x(10.0)), 0);
    assert_eq!(h.set_transform(D3DTS_WORLD + 1, &translate_x(0.5)), 0);
    assert_eq!(h.set_transform(D3DTS_WORLD + 3, &translate_x(-0.5)), 0);
    assert_eq!(h.set_render_state(D3DRS_VERTEXBLEND, D3DVBF_0WEIGHTS), 0);
    assert_eq!(h.set_render_state(D3DRS_INDEXEDVERTEXBLENDENABLE, 1), 0);
    h.select_diffuse_stage(0);
    let assert_shifted_right = |context: &str| {
        assert_eq!(
            h.read_pixel(480, 240),
            BLEND_RED,
            "{context}: bone 1 shifted right"
        );
        assert_eq!(h.read_pixel(160, 240), BLUE, "{context}: nothing on bone 3");
        assert_eq!(
            h.read_pixel(320, 240),
            BLUE,
            "{context}: nothing at the origin"
        );
    };

    assert_eq!(
        h.set_fvf(D3DFVF_XYZB1 | D3DFVF_LASTBETA_D3DCOLOR | D3DFVF_DIFFUSE),
        0
    );
    let packed = quarter_quad(|position| ColorIndexVertex {
        position,
        indices: 0x0003_0201,
        color: BLEND_RED,
    });
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &packed), 0);
    });
    assert_shifted_right("D3DCOLOR indices");

    let element = |offset, type_, usage| D3DVERTEXELEMENT9 {
        stream: 0,
        offset,
        type_,
        method: D3DDECLMETHOD_DEFAULT,
        usage,
        usage_index: 0,
    };
    let decl = h.create_vertex_declaration(&[
        element(0, D3DDECLTYPE_FLOAT3, D3DDECLUSAGE_POSITION),
        element(12, D3DDECLTYPE_FLOAT1, D3DDECLUSAGE_BLENDINDICES),
        element(16, D3DDECLTYPE_D3DCOLOR, D3DDECLUSAGE_COLOR),
        D3DDECL_END,
    ]);
    assert_eq!(h.set_vertex_declaration(&decl), 0);
    let float = quarter_quad(|position| FloatIndexVertex {
        position,
        index: 1.0,
        color: BLEND_RED,
    });
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &float), 0);
    });
    assert_shifted_right("FLOAT1 index");
}

// ── FF VS source inputs changing between two draws of one frame ──

/// A lit quad facing the viewer, centred on `x` in clip space.
fn lit_quad_at(x: f32) -> [LitVertex; 4] {
    [(-0.2, 0.2), (-0.2, -0.2), (0.2, 0.2), (0.2, -0.2)].map(|(dx, dy)| LitVertex {
        x: x + dx,
        y: dy,
        z: 0.5,
        nx: 0.0,
        ny: 0.0,
        nz: -1.0,
    })
}

/// Lighting on, identity transforms, `XYZ | NORMAL`, and a material of `diffuse` alone.
fn arm_lit_quads(h: &Harness, diffuse: D3DCOLORVALUE) {
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 1), 0, "lighting on");
    assert_eq!(h.set_render_state(D3DRS_CULLMODE, D3DCULL_NONE), 0);
    for state in [D3DTS_WORLD, D3DTS_VIEW, D3DTS_PROJECTION] {
        assert_eq!(h.set_transform(state, &IDENTITY), 0, "SetTransform");
    }
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_NORMAL), 0, "SetFVF");
    h.select_diffuse_stage(0);
    assert_eq!(h.set_material(&diffuse_material(diffuse)), 0, "SetMaterial");
}

const fn diffuse_material(diffuse: D3DCOLORVALUE) -> D3DMATERIAL9 {
    D3DMATERIAL9 {
        diffuse,
        ambient: D3DCOLORVALUE {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        },
        specular: D3DCOLORVALUE {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        },
        emissive: D3DCOLORVALUE {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        },
        power: 0.0,
    }
}

const fn opaque(r: f32, g: f32, b: f32) -> D3DCOLORVALUE {
    D3DCOLORVALUE { r, g, b, a: 1.0 }
}

/// The `(r, g, b)` bytes of the back-buffer pixel at `(x, 240)`.
fn rgb_at(h: &Harness, x: u32) -> (u32, u32, u32) {
    let px = h.read_pixel(x, 240);
    ((px >> 16) & 0xff, (px >> 8) & 0xff, px & 0xff)
}

#[test]
fn light_enable_and_material_between_draws_of_one_frame_reach_the_later_draws() {
    // A light enable moves the FF VS key's active-light mask, so the draw after
    // it must build a new vertex shader; a material write moves only the
    // constants, which the draw after it must still upload.
    let h = Harness::new();
    arm_lit_quads(&h, opaque(1.0, 0.0, 0.0));
    let light = D3DLIGHT9 {
        type_: D3DLIGHT_DIRECTIONAL,
        diffuse: opaque(1.0, 1.0, 1.0),
        direction: D3DVECTOR {
            x: 0.0,
            y: 0.0,
            z: 1.0,
        },
        ..D3DLIGHT9::default()
    };
    assert_eq!(h.set_light(0, &light), 0, "SetLight");
    let (left, middle, right) = (lit_quad_at(-0.6), lit_quad_at(0.0), lit_quad_at(0.6));
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &left), 0);
        assert_eq!(d.light_enable(0, true), 0, "LightEnable");
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &middle), 0);
        assert_eq!(
            d.set_material(&diffuse_material(opaque(0.0, 1.0, 0.0))),
            0,
            "SetMaterial"
        );
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &right), 0);
    });
    let (r, g, b) = rgb_at(&h, 128);
    assert!(
        r <= 2 && g <= 2 && b <= 2,
        "no light enabled yet: black, got ({r}, {g}, {b})"
    );
    let (r, g, b) = rgb_at(&h, 320);
    assert!(
        r >= 0xF0 && g <= 2 && b <= 2,
        "the light enabled between draws lights the red material, got ({r}, {g}, {b})"
    );
    let (r, g, b) = rgb_at(&h, 512);
    assert!(
        r <= 2 && g >= 0xF0 && b <= 2,
        "the material written between draws is green, got ({r}, {g}, {b})"
    );
}

#[test]
fn light_type_change_between_draws_of_one_frame_reaches_the_later_draws() {
    // One light, retyped between draws. Its position sits on the eye side of
    // the quads and its direction points back at the eye, so as a POINT light
    // it lights them and as a DIRECTIONAL light it arrives from behind and
    // leaves them black. A draw that kept the previous type's vertex shader
    // would read the new parameters the old way and get the other answer.
    let h = Harness::new();
    arm_lit_quads(&h, opaque(1.0, 1.0, 1.0));
    let light = |type_| D3DLIGHT9 {
        type_,
        diffuse: opaque(1.0, 1.0, 1.0),
        position: D3DVECTOR {
            x: 0.0,
            y: 0.0,
            z: -1.0,
        },
        direction: D3DVECTOR {
            x: 0.0,
            y: 0.0,
            z: -1.0,
        },
        range: 10.0,
        attenuation0: 1.0,
        ..D3DLIGHT9::default()
    };
    assert_eq!(h.set_light(0, &light(D3DLIGHT_POINT)), 0, "SetLight POINT");
    assert_eq!(h.light_enable(0, true), 0, "LightEnable");
    let (left, middle, right) = (lit_quad_at(-0.6), lit_quad_at(0.0), lit_quad_at(0.6));
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &left), 0);
        assert_eq!(d.set_light(0, &light(D3DLIGHT_DIRECTIONAL)), 0);
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &middle), 0);
        assert_eq!(d.set_light(0, &light(D3DLIGHT_POINT)), 0);
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &right), 0);
    });
    for (x, what) in [(128, "first"), (512, "third")] {
        let (r, g, b) = rgb_at(&h, x);
        assert!(
            r >= 0xC0 && g >= 0xC0 && b >= 0xC0,
            "{what} draw, POINT light on the eye side: lit, got ({r}, {g}, {b})"
        );
    }
    let (r, g, b) = rgb_at(&h, 320);
    assert!(
        r <= 2 && g <= 2 && b <= 2,
        "second draw, DIRECTIONAL light from behind: black, got ({r}, {g}, {b})"
    );
}

/// Position, one blend weight and a diffuse colour, for `D3DFVF_XYZB1 | D3DFVF_DIFFUSE`.
#[repr(C)]
struct SequentialBlendVertex {
    position: [f32; 3],
    weight: f32,
    color: u32,
}

/// Vertex blending reads a world matrix the title never set as identity.
///
/// Only `D3DTS_WORLD` is written, and it moves everything far off screen,
/// so a quad lands at the origin only through the identity D3D9 defines for
/// every other `D3DTS_WORLDMATRIX(i)`. Sequential `D3DVBF_1WEIGHTS` blending
/// with the whole weight on the implicit second matrix reads matrix 1;
/// indexed blending with the whole weight on bone 5 reads matrix 5.
#[test]
fn vertex_blending_reads_unset_world_matrices_as_identity() {
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0);
    assert_eq!(h.set_render_state(D3DRS_CULLMODE, D3DCULL_NONE), 0);
    for state in [D3DTS_VIEW, D3DTS_PROJECTION] {
        assert_eq!(h.set_transform(state, &IDENTITY), 0);
    }
    assert_eq!(h.set_transform(D3DTS_WORLD, &translate_x(10.0)), 0);
    assert_eq!(h.set_render_state(D3DRS_VERTEXBLEND, D3DVBF_1WEIGHTS), 0);
    assert_eq!(h.set_fvf(D3DFVF_XYZB1 | D3DFVF_DIFFUSE), 0);
    h.select_diffuse_stage(0);

    let sequential = [(-0.25, 0.25), (-0.25, -0.25), (0.25, 0.25), (0.25, -0.25)].map(|(x, y)| {
        SequentialBlendVertex {
            position: [x, y, 0.5],
            weight: 0.0,
            color: BLEND_RED,
        }
    });
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &sequential),
            0,
            "sequential draw"
        );
    });
    assert_eq!(
        h.read_pixel(320, 240),
        BLEND_RED,
        "sequential blending: the unset matrix 1 is identity"
    );

    assert_eq!(h.set_render_state(D3DRS_INDEXEDVERTEXBLENDENABLE, 1), 0);
    assert_eq!(
        h.set_fvf(D3DFVF_XYZB2 | D3DFVF_LASTBETA_UBYTE4 | D3DFVF_DIFFUSE),
        0
    );
    let indexed = indexed_quad(5);
    h.render_once(BLUE, |d| {
        assert_eq!(
            d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &indexed),
            0,
            "indexed draw"
        );
    });
    assert_eq!(
        h.read_pixel(320, 240),
        BLEND_RED,
        "indexed blending: the unset matrix 5 is identity"
    );
}

#[test]
fn palette_growth_between_draws_of_one_frame_reaches_the_second_draw() {
    // A world matrix written between two draws of one frame is uploaded
    // before the blended draw after it, which reads it rather than the
    // identity the first draw saw in that slot.
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0);
    assert_eq!(h.set_render_state(D3DRS_CULLMODE, D3DCULL_NONE), 0);
    for state in [D3DTS_VIEW, D3DTS_PROJECTION] {
        assert_eq!(h.set_transform(state, &IDENTITY), 0);
    }
    assert_eq!(h.set_transform(D3DTS_WORLD, &IDENTITY), 0);
    assert_eq!(h.set_transform(D3DTS_WORLD + 1, &translate_x(0.5)), 0);
    assert_eq!(h.set_render_state(D3DRS_VERTEXBLEND, D3DVBF_1WEIGHTS), 0);
    assert_eq!(h.set_render_state(D3DRS_INDEXEDVERTEXBLENDENABLE, 1), 0);
    assert_eq!(
        h.set_fvf(D3DFVF_XYZB2 | D3DFVF_LASTBETA_UBYTE4 | D3DFVF_DIFFUSE),
        0
    );
    h.select_diffuse_stage(0);

    let (bone_1, bone_3) = (indexed_quad(1), indexed_quad(3));
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &bone_1), 0);
        assert_eq!(d.set_transform(D3DTS_WORLD + 3, &translate_x(-0.5)), 0);
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &bone_3), 0);
    });
    assert_eq!(h.read_pixel(480, 240), BLEND_RED, "bone 1 shifted right");
    assert_eq!(
        h.read_pixel(160, 240),
        BLEND_RED,
        "bone 3, set between the draws, shifted left"
    );
    assert_eq!(h.read_pixel(320, 240), BLUE, "nothing left at the origin");
}

/// A white-diffuse directional light shining down +z, onto the quads' faces.
fn frontal_light(diffuse: D3DCOLORVALUE) -> D3DLIGHT9 {
    D3DLIGHT9 {
        type_: D3DLIGHT_DIRECTIONAL,
        diffuse,
        direction: D3DVECTOR {
            x: 0.0,
            y: 0.0,
            z: 1.0,
        },
        ..D3DLIGHT9::default()
    }
}

#[test]
fn overflow_light_writes_between_draws_of_one_frame_reach_the_later_draw() {
    // Light 9 sits past the eight fast-path slots but still lights the draw
    // once enabled, packed into the first shader slot. Rewriting it or
    // enabling it between draws must upload the lights section again. The
    // view is set once, before the frame, so no VIEW write re-uploads the
    // section on the rewrite's behalf.
    let h = Harness::new();
    arm_lit_quads(&h, opaque(1.0, 1.0, 1.0));
    assert_eq!(h.set_light(9, &frontal_light(opaque(1.0, 0.0, 0.0))), 0);
    assert_eq!(h.light_enable(9, true), 0, "LightEnable(9)");
    let (left, right) = (lit_quad_at(-0.6), lit_quad_at(0.6));
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &left), 0);
        assert_eq!(d.set_light(9, &frontal_light(opaque(0.0, 1.0, 0.0))), 0);
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &right), 0);
    });
    let (r, g, b) = rgb_at(&h, 128);
    assert!(
        r >= 0xF0 && g <= 2 && b <= 2,
        "first draw, light 9 red: red, got ({r}, {g}, {b})"
    );
    let (r, g, b) = rgb_at(&h, 512);
    assert!(
        r <= 2 && g >= 0xF0 && b <= 2,
        "second draw, light 9 rewritten green: green, got ({r}, {g}, {b})"
    );

    // No light in slots 0..8 is on, so light 9's enable alone decides
    // whether anything lights the second draw.
    let h = Harness::new();
    arm_lit_quads(&h, opaque(1.0, 1.0, 1.0));
    assert_eq!(h.set_light(9, &frontal_light(opaque(1.0, 1.0, 1.0))), 0);
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &left), 0);
        assert_eq!(d.light_enable(9, true), 0, "LightEnable(9)");
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &right), 0);
    });
    let (r, g, b) = rgb_at(&h, 128);
    assert!(
        r <= 2 && g <= 2 && b <= 2,
        "first draw, light 9 disabled: black, got ({r}, {g}, {b})"
    );
    let (r, g, b) = rgb_at(&h, 512);
    assert!(
        r >= 0xF0 && g >= 0xF0 && b >= 0xF0,
        "second draw, light 9 enabled between the draws: white, got ({r}, {g}, {b})"
    );
}

// ── A texture transform written before a pretransformed draw ──

const TT_RED: u32 = 0xFFFF_0000;
const TT_GREEN: u32 = 0xFF00_FF00;

/// A textured quad centred on `x` in clip space, every corner at `u = 0.25`.
fn quarter_u_quad_at(x: f32) -> [TexturedVertex; 4] {
    [(-0.3, 0.3), (-0.3, -0.3), (0.3, 0.3), (0.3, -0.3)].map(|(dx, dy)| TexturedVertex {
        x: x + dx,
        y: dy,
        z: 0.5,
        color: 0xFFFF_FFFF,
        u: 0.25,
        v: 0.5,
    })
}

#[test]
fn texture_transform_written_before_a_pretransformed_draw_reaches_the_next_transformed_draw() {
    // A 2x1 texture, red left and green right, sampled at u = 0.25 through a
    // COUNT2 texture transform: the identity reads red, a 3x scale of u reads
    // green. The scale is written between two transformed draws, with an
    // XYZRHW draw in between that does not read the transform; the draw after
    // it, and the next frame's, must still see the scale.
    #[rustfmt::skip]
    const SCALE_U3: [f32; 16] = [
        3.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    const TEXTURED: u32 = D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX1;
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(h.set_render_state(D3DRS_CULLMODE, D3DCULL_NONE), 0);
    for state in [D3DTS_WORLD, D3DTS_VIEW, D3DTS_PROJECTION, D3DTS_TEXTURE0] {
        assert_eq!(h.set_transform(state, &IDENTITY), 0, "SetTransform");
    }
    let tex = h.create_texture(2, 1, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    tex.lock_rect(0, 0).write_u32(&[TT_RED, TT_GREEN]);
    assert_eq!(h.set_texture(0, &tex), 0, "SetTexture");
    for (state, value) in [
        (D3DTSS_COLOROP, D3DTOP_SELECTARG1),
        (D3DTSS_COLORARG1, D3DTA_TEXTURE),
        (D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
        (D3DTSS_ALPHAARG1, D3DTA_TEXTURE),
        (D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_COUNT2),
    ] {
        assert_eq!(h.set_texture_stage_state(0, state, value), 0, "TSS");
    }
    for (state, value) in [
        (D3DSAMP_MINFILTER, D3DTEXF_POINT),
        (D3DSAMP_MAGFILTER, D3DTEXF_POINT),
        (D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP),
        (D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP),
    ] {
        assert_eq!(h.set_sampler_state(0, state, value), 0, "SetSamplerState");
    }
    let (left, right) = (quarter_u_quad_at(-0.5), quarter_u_quad_at(0.5));
    let corner = [(0.0, 0.0), (16.0, 0.0), (0.0, 16.0)].map(|(x, y)| RhwVertex {
        x,
        y,
        z: 0.5,
        rhw: 1.0,
        color: 0xFFFF_FFFF,
    });
    h.render_once(BLUE, |d| {
        assert_eq!(d.set_fvf(TEXTURED), 0, "SetFVF textured");
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &left), 0);
        assert_eq!(d.set_transform(D3DTS_TEXTURE0, &SCALE_U3), 0, "scale u");
        assert_eq!(
            d.set_fvf(D3DFVF_XYZRHW | D3DFVF_DIFFUSE),
            0,
            "SetFVF XYZRHW"
        );
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 1, &corner), 0);
        assert_eq!(d.set_fvf(TEXTURED), 0, "SetFVF textured again");
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &right), 0);
    });
    assert_eq!(h.read_pixel(160, 240), TT_RED, "first draw, identity: red");
    assert_eq!(
        h.read_pixel(480, 240),
        TT_GREEN,
        "the draw after the XYZRHW draw reads the scale written before it"
    );
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLESTRIP, 2, &right), 0);
    });
    assert_eq!(
        h.read_pixel(480, 240),
        TT_GREEN,
        "the next frame's draw reads the scale as well"
    );
}

// ── FF VS coordinates for a programmable PS past the FF chain's end ──

/// Position and one two-component texture coordinate (`D3DFVF_XYZ | D3DFVF_TEX1`).
#[repr(C)]
struct PosUvVertex {
    x: f32,
    y: f32,
    z: f32,
    u: f32,
    v: f32,
}

/// The fixed-function VS writes stage 1's coordinate for a pixel shader while stage 1 is DISABLE.
///
/// `ps_1_1 { tex t1; mov r0, t1 }` samples a 2x1 red|green texture on stage 1
/// with POINT filtering and CLAMP addressing, and the FF colour cascade ends at
/// stage 1, whose `COLOROP` keeps its default `DISABLE`. The stream carries
/// one coordinate set with u = 0.75, so stage 1 routed to set 0 reads green; a
/// coordinate left at zero reads the red texel. Generating stage 1's coordinate
/// from the eye-space position instead puts u = x, so the right quarter reads
/// green and the left half red.
#[test]
fn ff_vs_writes_a_pixel_shader_stage_past_the_first_disabled_stage() {
    const RED: u32 = 0xFFFF_0000;
    const GREEN: u32 = 0xFF00_FF00;
    const PS: &[u32] = &[
        0xffff_0101,
        0x0000_0042,
        0xb00f_0001,
        0x0000_0001,
        0x800f_0000,
        0xb0e4_0001,
        0x0000_ffff,
    ];
    let h = Harness::new();
    assert_eq!(h.set_render_state(D3DRS_LIGHTING, 0), 0, "lighting off");
    assert_eq!(h.set_render_state(D3DRS_CULLMODE, D3DCULL_NONE), 0);
    for state in [D3DTS_WORLD, D3DTS_VIEW, D3DTS_PROJECTION] {
        assert_eq!(h.set_transform(state, &IDENTITY), 0, "SetTransform");
    }
    let tex = h.create_texture(2, 1, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED);
    tex.lock_rect(0, 0).write_u32_rect(2, 1, &[RED, GREEN]);
    assert_eq!(h.set_texture(1, &tex), 0, "SetTexture(1)");
    for (state, value) in [
        (D3DSAMP_MINFILTER, D3DTEXF_POINT),
        (D3DSAMP_MAGFILTER, D3DTEXF_POINT),
        (D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP),
        (D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP),
    ] {
        assert_eq!(h.set_sampler_state(1, state, value), 0, "SetSamplerState");
    }
    assert_eq!(
        h.texture_stage_state(1, D3DTSS_COLOROP),
        D3DTOP_DISABLE,
        "stage 1 keeps its default DISABLE"
    );
    let shader = h.create_pixel_shader(PS);
    assert_eq!(h.set_pixel_shader(&shader), 0, "SetPixelShader");
    assert_eq!(h.set_fvf(D3DFVF_XYZ | D3DFVF_TEX1), 0, "SetFVF");
    let quad = TEXGEN_CORNERS.map(|(x, y)| PosUvVertex {
        x,
        y,
        z: 0.5,
        u: 0.75,
        v: 0.5,
    });

    assert_eq!(h.set_texture_stage_state(1, D3DTSS_TEXCOORDINDEX, 0), 0);
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0, "draw");
    });
    for x in [80, 560] {
        assert_pixel_approx(h.read_pixel(x, 240), GREEN, 2, "stage 1 routed to set 0");
    }

    assert_eq!(
        h.set_texture_stage_state(1, D3DTSS_TEXCOORDINDEX, D3DTSS_TCI_CAMERASPACEPOSITION),
        0
    );
    h.render_once(BLUE, |d| {
        assert_eq!(d.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), 0, "draw");
    });
    assert_pixel_approx(
        h.read_pixel(560, 240),
        GREEN,
        2,
        "stage 1 generated from x = 0.75",
    );
    assert_pixel_approx(
        h.read_pixel(80, 240),
        RED,
        2,
        "stage 1 generated from x = -0.75",
    );
}
