//! The synthetic keys of the fixed-function pipeline, shaped like the ones a game prewarms.

use mtld3d_core::dxso::{
    FfPsKey, FfStage, FfStageFlags, FfVsFlags, FfVsKey, VariantFlags, VariantKey, tci_entry,
};
use mtld3d_types::{
    D3DCMP_GREATEREQUAL, D3DFOG_LINEAR, D3DMCS_COLOR1, D3DMCS_COLOR2, D3DMCS_MATERIAL,
    D3DTA_CURRENT, D3DTA_DIFFUSE, D3DTA_TEXTURE, D3DTOP_ADD, D3DTOP_BLENDCURRENTALPHA,
    D3DTOP_BLENDTEXTUREALPHA, D3DTOP_MODULATE, D3DTOP_MODULATE2X, D3DTOP_MODULATEALPHA_ADDCOLOR,
    D3DTOP_SELECTARG1, D3DTSS_ALPHAARG1, D3DTSS_ALPHAARG2, D3DTSS_ALPHAOP, D3DTSS_COLORARG1,
    D3DTSS_COLORARG2, D3DTSS_COLOROP, texture_stage_state_defaults,
};

/// `D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR` as the mode half of an `FfVsKey::tci` entry.
const TCI_REFLECTION: u8 = 3;

/// `D3DTTFF_COUNT2` in the `FfVsKey::tt_flags` encoding.
const TT_COUNT2: u8 = 2;

/// `D3DTTFF_COUNT3` in the `FfVsKey::tt_flags` encoding.
const TT_COUNT3: u8 = 3;

/// D3D enum constant at the key's narrow width.
pub fn narrow(value: u32) -> u8 {
    u8::try_from(value).expect("D3D9 fixed-function enum value fits u8")
}

/// The vertex layout and render state one synthetic fixed-function vertex key stands for.
struct VsShape {
    geometry: Geometry,
    /// `None` is lighting off; `Some(0)` is lighting on with no light, ambient only.
    lighting: Option<u8>,
    fog: bool,
    specular: bool,
    texturing: Texturing,
}

/// How the texture coordinates of a synthetic fixed-function vertex key are routed.
#[derive(PartialEq, Eq)]
enum Texturing {
    /// Each stage passes its own coordinate set through.
    Plain,
    /// One more stage fed by the camera-space reflection vector through a texture matrix.
    EnvMap,
    /// Stage 0's coordinates go through a `D3DTTFF_COUNT2` texture matrix.
    Scrolled,
    /// Both texture stages read coordinate set 0.
    SharedUv,
}

impl VsShape {
    const fn new(geometry: Geometry, lighting: Option<u8>, fog: bool) -> Self {
        Self {
            geometry,
            lighting,
            fog,
            specular: false,
            texturing: Texturing::Plain,
        }
    }
}

/// The vertex formats a fixed-function game draws with.
enum Geometry {
    /// Position, normal and `tex` texture coordinates: lit world geometry.
    Lit { tex: u8 },
    /// Position, diffuse colour and `tex` texture coordinates: unlit geometry.
    Unlit { tex: u8 },
    /// Pre-transformed position, diffuse colour and `tex` coordinates: interface quads.
    Rhw { tex: u8 },
}

/// About sixty fixed-function vertex keys.
///
/// Lit world geometry with one or two texture sets under zero to four lights
/// (the last of several a point light) or lighting on with ambient alone,
/// vertex fog on and off, specular on and off, an environment-mapped stage fed
/// by the camera-space reflection vector through a texture matrix, a scrolled
/// UV stage through a two-component texture matrix, and two stages sharing one
/// coordinate set; unlit and pre-transformed geometry beside it.
pub fn vertex_keys() -> Vec<FfVsKey> {
    let mut shapes = Vec::new();
    for tex in [1, 2] {
        for lighting in [None, Some(1), Some(2), Some(4)] {
            for fog in [false, true] {
                let mut variants = vec![(Texturing::EnvMap, false), (Texturing::Plain, false)];
                if lighting.is_some() {
                    variants.push((Texturing::Plain, true));
                }
                for (texturing, specular) in variants {
                    let mut shape = VsShape::new(Geometry::Lit { tex }, lighting, fog);
                    shape.texturing = texturing;
                    shape.specular = specular;
                    shapes.push(shape);
                }
            }
        }
        for fog in [false, true] {
            shapes.push(VsShape::new(Geometry::Unlit { tex }, None, fog));
        }
    }
    for fog in [false, true] {
        shapes.push(VsShape::new(Geometry::Lit { tex: 1 }, Some(0), fog));
        let mut scrolled = VsShape::new(Geometry::Unlit { tex: 1 }, None, fog);
        scrolled.texturing = Texturing::Scrolled;
        shapes.push(scrolled);
        let mut detail = VsShape::new(Geometry::Lit { tex: 2 }, Some(1), fog);
        detail.texturing = Texturing::SharedUv;
        shapes.push(detail);
    }
    let mut scrolled_lit = VsShape::new(Geometry::Lit { tex: 1 }, Some(1), true);
    scrolled_lit.texturing = Texturing::Scrolled;
    shapes.push(scrolled_lit);
    let mut detail_unlit = VsShape::new(Geometry::Unlit { tex: 2 }, None, false);
    detail_unlit.texturing = Texturing::SharedUv;
    shapes.push(detail_unlit);
    for tex in [0, 1] {
        shapes.push(VsShape::new(Geometry::Rhw { tex }, None, false));
    }
    shapes.iter().map(vs_key).collect()
}

/// Fifty fixed-function pixel keys with the variants they are drawn in.
///
/// They are the texture cascades such a game sets: one to three stages of
/// modulate, select, blend and add, each with and without alpha test and fog,
/// and a few with the specular add. Stage state a key does not set keeps its
/// D3D9 default, as the layer's key builders read it.
pub fn pixel_keys() -> Vec<(FfPsKey, VariantKey)> {
    let mut keys = Vec::new();
    for (index, cascade) in cascades().iter().enumerate() {
        for alpha_test in [false, true] {
            for fog in [false, true] {
                for specular_add in [false, true] {
                    // Only the plain modulate cascades are drawn lit with specular.
                    if specular_add && index > 1 {
                        continue;
                    }
                    let variant = VariantKey {
                        alpha_func: if alpha_test {
                            narrow(D3DCMP_GREATEREQUAL)
                        } else {
                            0
                        },
                        flags: if fog {
                            VariantFlags::VERTEX_FOG
                        } else {
                            VariantFlags::empty()
                        },
                        ..VariantKey::default()
                    };
                    keys.push((ps_key(cascade, specular_add), variant));
                }
            }
        }
    }
    keys
}

fn vs_key(shape: &VsShape) -> FfVsKey {
    let (tex, normal, rhw) = match shape.geometry {
        Geometry::Lit { tex } => (tex, true, false),
        Geometry::Unlit { tex } => (tex, false, false),
        Geometry::Rhw { tex } => (tex, false, true),
    };
    let lit = normal && shape.lighting.is_some();
    let lights = if lit { shape.lighting.unwrap_or(0) } else { 0 };
    let specular = lights > 0 && shape.specular;
    let mut flags = FfVsFlags::COLOR_VERTEX;
    flags.set(FfVsFlags::HAS_NORMAL, normal);
    flags.set(FfVsFlags::HAS_COLOR0, !normal);
    flags.set(FfVsFlags::HAS_RHW, rhw);
    flags.set(FfVsFlags::LIGHTING_ENABLED, lit);
    flags.set(FfVsFlags::SPECULAR_ENABLE, specular);
    // Canonicalized on only where the specular term reads the view vector.
    flags.set(FfVsFlags::LOCAL_VIEWER, specular);
    let active = if lights == 0 {
        0
    } else {
        0xFFu8 >> (8 - lights)
    };
    let point = if lights > 1 { 1u8 << (lights - 1) } else { 0 };
    let sets = if shape.texturing == Texturing::SharedUv {
        1
    } else {
        tex
    };
    let mut key = FfVsKey {
        reserved: 0,
        flags,
        input_tex_coord_count: sets,
        tex_coord_count: tex,
        light_active_mask: active,
        light_directional_mask: active & !point,
        light_spot_mask: 0,
        diffuse_source: narrow(D3DMCS_COLOR1),
        ambient_source: narrow(D3DMCS_MATERIAL),
        specular_source: narrow(D3DMCS_COLOR2),
        emissive_source: narrow(D3DMCS_MATERIAL),
        fog_mode: if shape.fog && !rhw {
            narrow(D3DFOG_LINEAR)
        } else {
            0
        },
        // Every stage's `D3DTSS_TEXCOORDINDEX` defaults to its own index.
        tci: core::array::from_fn(|stage| {
            tci_entry(0, u8::try_from(stage).expect("stage index fits u8"))
        }),
        tex_coord_dims: [0; 8],
        tt_flags: [0; 8],
        vertex_blend_count: 0,
        declared_weights_count: 0,
        clip_plane_count: 0,
        passthrough: [0; 8],
    };
    for dims in &mut key.tex_coord_dims[..usize::from(sets)] {
        *dims = 2;
    }
    match shape.texturing {
        Texturing::Plain => {}
        Texturing::EnvMap => {
            let stage = usize::from(tex);
            key.tex_coord_count = tex + 1;
            key.tci[stage] = tci_entry(TCI_REFLECTION, tex);
            key.tt_flags[stage] = TT_COUNT3;
        }
        Texturing::Scrolled => key.tt_flags[0] = TT_COUNT2,
        Texturing::SharedUv => key.tci[1] = tci_entry(0, 0),
    }
    key
}

/// The texture cascades of the synthetic pixel keys, one colour op, args, alpha op, args per stage.
///
/// An argument its operation does not read keeps the D3D9 default
/// (`D3DTA_TEXTURE` for arg 1, `D3DTA_CURRENT` for arg 2).
fn cascades() -> Vec<Vec<[u32; 6]>> {
    let modulate = [
        D3DTOP_MODULATE,
        D3DTA_TEXTURE,
        D3DTA_DIFFUSE,
        D3DTOP_MODULATE,
        D3DTA_TEXTURE,
        D3DTA_DIFFUSE,
    ];
    let select_texture = [
        D3DTOP_SELECTARG1,
        D3DTA_TEXTURE,
        D3DTA_CURRENT,
        D3DTOP_SELECTARG1,
        D3DTA_TEXTURE,
        D3DTA_CURRENT,
    ];
    let modulate2x = [
        D3DTOP_MODULATE2X,
        D3DTA_TEXTURE,
        D3DTA_DIFFUSE,
        D3DTOP_SELECTARG1,
        D3DTA_DIFFUSE,
        D3DTA_CURRENT,
    ];
    let over_current = |op| {
        [
            op,
            D3DTA_TEXTURE,
            D3DTA_CURRENT,
            D3DTOP_SELECTARG1,
            D3DTA_CURRENT,
            D3DTA_CURRENT,
        ]
    };
    vec![
        vec![modulate],
        vec![modulate, over_current(D3DTOP_MODULATE)],
        vec![select_texture],
        vec![modulate2x],
        vec![[
            D3DTOP_SELECTARG1,
            D3DTA_DIFFUSE,
            D3DTA_CURRENT,
            D3DTOP_SELECTARG1,
            D3DTA_DIFFUSE,
            D3DTA_CURRENT,
        ]],
        vec![select_texture, over_current(D3DTOP_BLENDTEXTUREALPHA)],
        vec![modulate, over_current(D3DTOP_ADD)],
        vec![modulate2x, over_current(D3DTOP_MODULATE2X)],
        vec![modulate, over_current(D3DTOP_MODULATEALPHA_ADDCOLOR)],
        vec![modulate, over_current(D3DTOP_BLENDCURRENTALPHA)],
        vec![
            modulate2x,
            over_current(D3DTOP_BLENDTEXTUREALPHA),
            over_current(D3DTOP_MODULATE),
        ],
    ]
}

/// A pixel key whose stages past the cascade keep their D3D9 default state.
fn ps_key(cascade: &[[u32; 6]], specular_add: bool) -> FfPsKey {
    let stages = core::array::from_fn(|index| {
        let defaults = texture_stage_state_defaults(u8::try_from(index).expect("stage fits u8"));
        let state = |ty: u32| defaults[usize::try_from(ty).expect("state index fits usize")];
        let ops = cascade.get(index).copied().unwrap_or_else(|| {
            [
                state(D3DTSS_COLOROP),
                state(D3DTSS_COLORARG1),
                state(D3DTSS_COLORARG2),
                state(D3DTSS_ALPHAOP),
                state(D3DTSS_ALPHAARG1),
                state(D3DTSS_ALPHAARG2),
            ]
        });
        let [
            color_op,
            color_arg1,
            color_arg2,
            alpha_op,
            alpha_arg1,
            alpha_arg2,
        ] = ops;
        // A game binds a texture to the stages it samples and to no others.
        let textured = index < cascade.len()
            && [color_arg1, color_arg2, alpha_arg1, alpha_arg2].contains(&D3DTA_TEXTURE);
        FfStage {
            color_op: narrow(color_op),
            color_arg1: narrow(color_arg1),
            color_arg2: narrow(color_arg2),
            alpha_op: narrow(alpha_op),
            alpha_arg1: narrow(alpha_arg1),
            alpha_arg2: narrow(alpha_arg2),
            flags: if textured {
                FfStageFlags::HAS_TEXTURE
            } else {
                FfStageFlags::empty()
            },
        }
    });
    FfPsKey {
        stages,
        specular_add,
        tt_projected_mask: 0,
    }
}
