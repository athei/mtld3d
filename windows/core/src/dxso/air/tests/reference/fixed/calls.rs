//! The calls an application makes for the states of the tests.
//!
//! The renderer takes them on macOS and Microsoft's devices on Windows, so both
//! draw the same state.

use mtld3d_types::{
    D3DCOLORVALUE, D3DLIGHT9, D3DMATERIAL9, D3DMATRIX, D3DRS_ALPHAFUNC, D3DRS_ALPHAREF,
    D3DRS_ALPHATESTENABLE, D3DRS_AMBIENT, D3DRS_AMBIENTMATERIALSOURCE, D3DRS_CLIPPING,
    D3DRS_CLIPPLANEENABLE, D3DRS_COLORVERTEX, D3DRS_DEPTHBIAS, D3DRS_DIFFUSEMATERIALSOURCE,
    D3DRS_EMISSIVEMATERIALSOURCE, D3DRS_FOGCOLOR, D3DRS_FOGDENSITY, D3DRS_FOGENABLE, D3DRS_FOGEND,
    D3DRS_FOGSTART, D3DRS_FOGTABLEMODE, D3DRS_FOGVERTEXMODE, D3DRS_INDEXEDVERTEXBLENDENABLE,
    D3DRS_LIGHTING, D3DRS_LOCALVIEWER, D3DRS_NORMALIZENORMALS, D3DRS_POINTSCALE_A,
    D3DRS_POINTSCALE_B, D3DRS_POINTSCALE_C, D3DRS_POINTSCALEENABLE, D3DRS_POINTSIZE,
    D3DRS_POINTSIZE_MAX, D3DRS_POINTSIZE_MIN, D3DRS_RANGEFOGENABLE, D3DRS_SPECULARENABLE,
    D3DRS_SPECULARMATERIALSOURCE, D3DRS_SRGBWRITEENABLE, D3DRS_TEXTUREFACTOR, D3DRS_VERTEXBLEND,
    D3DTA_CURRENT, D3DTA_TEMP, D3DTS_PROJECTION, D3DTS_TEXTURE0, D3DTS_VIEW, D3DTS_WORLD,
    D3DTSS_ALPHAARG0, D3DTSS_ALPHAARG1, D3DTSS_ALPHAARG2, D3DTSS_ALPHAOP, D3DTSS_BUMPENVLOFFSET,
    D3DTSS_BUMPENVLSCALE, D3DTSS_BUMPENVMAT00, D3DTSS_BUMPENVMAT01, D3DTSS_BUMPENVMAT10,
    D3DTSS_BUMPENVMAT11, D3DTSS_COLORARG0, D3DTSS_COLORARG1, D3DTSS_COLORARG2, D3DTSS_COLOROP,
    D3DTSS_CONSTANT, D3DTSS_RESULTARG, D3DTSS_TEXCOORDINDEX, D3DTSS_TEXTURETRANSFORMFLAGS,
    D3DTTFF_PROJECTED, D3DVBF_0WEIGHTS, D3DVECTOR,
};

use super::{
    pixel::{self, Stage, StageFlags},
    vertex::{self, Flags, LightingFlags, Matrix},
};

/// One call of `IDirect3DDevice9`.
pub enum Call {
    /// `SetRenderState`.
    Render(u32, u32),
    /// `SetTextureStageState`: the stage, the state and its value.
    Stage(u32, u32, u32),
    /// `SetTransform`.
    Transform(u32, D3DMATRIX),
    /// `SetMaterial`.
    Material(D3DMATERIAL9),
    /// `SetLight` and `LightEnable`.
    Light(u32, D3DLIGHT9),
    /// `SetClipPlane`.
    Plane(u32, [f32; 4]),
}

/// The states of the vertex stage.
pub fn of_vertex(state: &vertex::State) -> Vec<Call> {
    let mut calls: Vec<_> = (D3DTS_WORLD..)
        .zip(&state.world)
        .chain([
            (D3DTS_VIEW, &state.view),
            (D3DTS_PROJECTION, &state.projection),
        ])
        .map(|(index, rows)| Call::Transform(index, matrix(rows)))
        .collect();
    for ((stage, transform), coordinate) in (0..).zip(D3DTS_TEXTURE0..).zip(&state.coordinates) {
        calls.extend([
            Call::Transform(transform, matrix(&coordinate.matrix)),
            Call::Stage(stage, D3DTSS_TEXCOORDINDEX, coordinate.index),
            Call::Stage(stage, D3DTSS_TEXTURETRANSFORMFLAGS, coordinate.flags),
        ]);
    }
    let blend = state.blend.map_or(0, |count| match count {
        1 => D3DVBF_0WEIGHTS,
        count => u32::from(count) - 1,
    });
    let is = |flag| u32::from(state.flags.contains(flag));
    calls.extend([
        Call::Render(D3DRS_VERTEXBLEND, blend),
        Call::Render(D3DRS_INDEXEDVERTEXBLENDENABLE, is(Flags::INDEXED)),
        Call::Render(D3DRS_NORMALIZENORMALS, is(Flags::NORMALIZES)),
        Call::Render(D3DRS_LOCALVIEWER, is(Flags::LOCAL_VIEWER)),
        Call::Render(D3DRS_LIGHTING, state.lighting.is_some().into()),
        Call::Render(D3DRS_FOGENABLE, state.fog.is_some().into()),
    ]);
    if let Some(lighting) = &state.lighting {
        calls.extend(of_lighting(lighting));
    }
    if let Some(fog) = &state.fog {
        calls.extend([
            Call::Render(D3DRS_FOGVERTEXMODE, fog.mode),
            Call::Render(D3DRS_RANGEFOGENABLE, fog.is_ranged.into()),
        ]);
        calls.extend(of_fog(fog));
    }
    let point = &state.point;
    let [a, b, c] = point.scale.unwrap_or([1.0, 0.0, 0.0]);
    calls.extend([
        Call::Render(D3DRS_POINTSCALEENABLE, point.scale.is_some().into()),
        Call::Render(D3DRS_CLIPPING, 1),
        Call::Render(D3DRS_CLIPPLANEENABLE, (1 << state.planes.len()) - 1),
    ]);
    calls.extend(
        (0..)
            .zip(&state.planes)
            .map(|(index, plane)| Call::Plane(index, *plane)),
    );
    calls.extend(floats([
        (D3DRS_POINTSIZE, point.size),
        (D3DRS_POINTSIZE_MIN, point.smallest),
        (D3DRS_POINTSIZE_MAX, point.largest),
        (D3DRS_POINTSCALE_A, a),
        (D3DRS_POINTSCALE_B, b),
        (D3DRS_POINTSCALE_C, c),
    ]));
    calls
}

/// The states of the pixel stage.
pub fn of_pixel(state: &pixel::State) -> Vec<Call> {
    let is = |flag| u32::from(state.flags.contains(flag));
    let mut calls: Vec<_> = (0..).zip(&state.stages).flat_map(of_stage).collect();
    calls.extend([
        Call::Render(D3DRS_TEXTUREFACTOR, state.factor),
        Call::Render(D3DRS_SPECULARENABLE, is(pixel::Flags::ADDS_SPECULAR)),
        Call::Render(D3DRS_SRGBWRITEENABLE, is(pixel::Flags::SRGB)),
    ]);
    if let Some((function, reference)) = state.alpha_test {
        calls.extend([
            Call::Render(D3DRS_ALPHATESTENABLE, 1),
            Call::Render(D3DRS_ALPHAFUNC, function),
            Call::Render(D3DRS_ALPHAREF, reference.into()),
        ]);
    }
    if let Some(fog) = &state.fog {
        calls.extend([
            Call::Render(D3DRS_FOGENABLE, 1),
            Call::Render(D3DRS_FOGCOLOR, fog.color),
            // The vertex stage has made the factor of any mode here.
            Call::Render(D3DRS_FOGVERTEXMODE, 1),
        ]);
        if let Some((table, bias)) = &fog.table {
            calls.push(Call::Render(D3DRS_FOGTABLEMODE, table.mode));
            calls.extend(of_fog(table));
            calls.extend(floats([(D3DRS_DEPTHBIAS, *bias)]));
        }
        let mut projection = D3DMATRIX::IDENTITY;
        if fog.reads_w {
            [projection.m[11], projection.m[15]] = [1.0, 0.0];
        }
        calls.push(Call::Transform(D3DTS_PROJECTION, projection));
    }
    calls
}

fn of_stage((stage, value): (u32, &Stage)) -> impl Iterator<Item = Call> {
    let [color0, color1, color2] = value.color.arguments;
    let [alpha0, alpha1, alpha2] = value.alpha.arguments;
    let states = [
        (D3DTSS_COLOROP, value.color.op),
        (D3DTSS_COLORARG0, color0),
        (D3DTSS_COLORARG1, color1),
        (D3DTSS_COLORARG2, color2),
        (D3DTSS_ALPHAOP, value.alpha.op),
        (D3DTSS_ALPHAARG0, alpha0),
        (D3DTSS_ALPHAARG1, alpha1),
        (D3DTSS_ALPHAARG2, alpha2),
        (
            D3DTSS_RESULTARG,
            if value.flags.contains(StageFlags::TEMPORARY) {
                D3DTA_TEMP
            } else {
                D3DTA_CURRENT
            },
        ),
        (D3DTSS_CONSTANT, value.constant),
        (
            D3DTSS_TEXTURETRANSFORMFLAGS,
            if value.flags.contains(StageFlags::PROJECTED) {
                D3DTTFF_PROJECTED
            } else {
                0
            },
        ),
        (D3DTSS_BUMPENVMAT00, value.bump[0].to_bits()),
        (D3DTSS_BUMPENVMAT01, value.bump[1].to_bits()),
        (D3DTSS_BUMPENVMAT10, value.bump[2].to_bits()),
        (D3DTSS_BUMPENVMAT11, value.bump[3].to_bits()),
        (D3DTSS_BUMPENVLSCALE, value.luminance[0].to_bits()),
        (D3DTSS_BUMPENVLOFFSET, value.luminance[1].to_bits()),
    ];
    let states = states.into_iter();
    states.map(move |(ty, value)| Call::Stage(stage, ty, value))
}

/// Lights with a gap between their numbers, which the renderer closes.
fn of_lighting(lighting: &vertex::Lighting) -> Vec<Call> {
    let material = &lighting.material;
    let mut calls = vec![Call::Material(D3DMATERIAL9 {
        diffuse: color_value(material.diffuse),
        ambient: color_value(material.ambient),
        specular: color_value(material.specular),
        emissive: color_value(material.emissive),
        power: material.power,
    })];
    for (index, light) in lighting.lights.iter().enumerate() {
        let index = u32::try_from(index * 3 + 1).expect("at most eight lights");
        let [attenuation0, attenuation1, attenuation2] = light.attenuation;
        let light = D3DLIGHT9 {
            type_: light.kind,
            diffuse: color_value(light.diffuse),
            specular: color_value(light.specular),
            ambient: color_value(light.ambient),
            position: vector_value(light.position),
            direction: vector_value(light.direction),
            range: light.range,
            falloff: light.falloff,
            attenuation0,
            attenuation1,
            attenuation2,
            theta: light.theta,
            phi: light.phi,
        };
        calls.push(Call::Light(index, light));
    }
    let is = |flag| u32::from(lighting.flags.contains(flag));
    calls.extend([
        Call::Render(D3DRS_AMBIENT, lighting.ambient),
        Call::Render(D3DRS_SPECULARENABLE, is(LightingFlags::SPECULAR)),
        Call::Render(D3DRS_COLORVERTEX, lighting.sources.is_some().into()),
    ]);
    if let Some(sources) = &lighting.sources {
        calls.extend([
            Call::Render(D3DRS_DIFFUSEMATERIALSOURCE, sources.diffuse),
            Call::Render(D3DRS_AMBIENTMATERIALSOURCE, sources.ambient),
            Call::Render(D3DRS_SPECULARMATERIALSOURCE, sources.specular),
            Call::Render(D3DRS_EMISSIVEMATERIALSOURCE, sources.emissive),
        ]);
    }
    calls
}

fn of_fog(fog: &vertex::Fog) -> impl Iterator<Item = Call> {
    floats([
        (D3DRS_FOGSTART, fog.start),
        (D3DRS_FOGEND, fog.end),
        (D3DRS_FOGDENSITY, fog.density),
    ])
}

fn floats<const N: usize>(states: [(u32, f32); N]) -> impl Iterator<Item = Call> {
    let states = states.into_iter();
    states.map(|(state, value)| Call::Render(state, value.to_bits()))
}

pub fn matrix(rows: &Matrix) -> D3DMATRIX {
    let mut result = D3DMATRIX::IDENTITY;
    result.m.copy_from_slice(rows.as_flattened());
    result
}

const fn color_value([r, g, b, a]: [f32; 4]) -> D3DCOLORVALUE {
    D3DCOLORVALUE { r, g, b, a }
}

const fn vector_value([x, y, z]: [f32; 3]) -> D3DVECTOR {
    D3DVECTOR { x, y, z }
}
