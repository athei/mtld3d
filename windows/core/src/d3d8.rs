//! Direct3D 8 in terms of Direct3D 9: the translations `d3d8.dll` makes, without a device.
//!
//! `d3d8.dll` serves each D3D8 call with the D3D9 device's. Where the two
//! versions differ, the difference is worked out here: the structures D3D8
//! shapes its own way, the states D3D9 renumbered or dropped, the vertex
//! shader declarations D3D8 binds by register, and the shader handles D3D8
//! names by number.

use mtld3d_types::{
    D3D8_VS_HIGHEST_FVF, D3DADAPTER_IDENTIFIER8, D3DADAPTER_IDENTIFIER9,
    D3DCAPS2_CANRENDERWINDOWED, D3DCAPS8, D3DCAPS9, D3DDECL_END, D3DDECLMETHOD_DEFAULT,
    D3DDECLTYPE_FLOAT3, D3DDECLUSAGE_BLENDINDICES, D3DDECLUSAGE_BLENDWEIGHT, D3DDECLUSAGE_COLOR,
    D3DDECLUSAGE_NORMAL, D3DDECLUSAGE_POSITION, D3DDECLUSAGE_PSIZE, D3DDECLUSAGE_TEXCOORD,
    D3DFMT_A1R5G5B5, D3DFMT_A8R8G8B8, D3DFMT_X1R5G5B5, D3DFMT_X8R8G8B8, D3DPOOL_DEFAULT,
    D3DPOOL_MANAGED, D3DPRESENT_INTERVAL_IMMEDIATE, D3DPRESENT_INTERVAL_ONE, D3DPRESENT_PARAMETERS,
    D3DPRESENT_PARAMETERS8, D3DPRESENTFLAG_LOCKABLE_BACKBUFFER, D3DRS_POINTSIZE_MIN,
    D3DRS8_EDGEANTIALIAS, D3DRS8_LINEPATTERN, D3DRS8_PATCHSEGMENTS,
    D3DRS8_SOFTWAREVERTEXPROCESSING, D3DRS8_ZBIAS, D3DRS8_ZVISIBLE, D3DSAMP_ADDRESSU,
    D3DSAMP_ADDRESSV, D3DSAMP_ADDRESSW, D3DSAMP_BORDERCOLOR, D3DSAMP_MAGFILTER,
    D3DSAMP_MAXANISOTROPY, D3DSAMP_MAXMIPLEVEL, D3DSAMP_MINFILTER, D3DSAMP_MIPFILTER,
    D3DSAMP_MIPMAPLODBIAS, D3DSBT_ALL, D3DSBT_PIXELSTATE, D3DSBT_VERTEXSTATE,
    D3DSHADER_COMMENT_OPCODE, D3DSHADER_DCL_TOKEN, D3DSHADER_END_TOKEN, D3DSHADER_INPUT_DEST_ALL,
    D3DSHADER_PARAM_BIT, D3DSURFACE_DESC, D3DSURFACE_DESC8, D3DSWAPEFFECT_COPY,
    D3DSWAPEFFECT_COPY_VSYNC, D3DTEXF_LINEAR, D3DTEXF8_FLATCUBIC, D3DTEXF8_GAUSSIANCUBIC,
    D3DTSS8_ADDRESSU, D3DTSS8_ADDRESSV, D3DTSS8_ADDRESSW, D3DTSS8_BORDERCOLOR, D3DTSS8_MAGFILTER,
    D3DTSS8_MAXANISOTROPY, D3DTSS8_MAXMIPLEVEL, D3DTSS8_MINFILTER, D3DTSS8_MIPFILTER,
    D3DTSS8_MIPMAPLODBIAS, D3DUSAGE_RENDERTARGET, D3DVERTEXELEMENT9, D3DVOLUME_DESC,
    D3DVOLUME_DESC8, D3DVSD_DATALOADTYPE_SKIP, D3DVSD_END, D3DVSD_STREAMTESSMASK,
    D3DVSD_TOKEN_CONSTMEM, D3DVSD_TOKEN_EXT, D3DVSD_TOKEN_NOP, D3DVSD_TOKEN_STREAM,
    D3DVSD_TOKEN_STREAMDATA, D3DVSD_TOKENTYPESHIFT, D3DVSDE_NORMAL2, D3DVSDT_SHORT4, d3dps_version,
    d3dvs_version,
};

use crate::{
    dxso::{RegKind, parse},
    format::{is_render_target_format, map_d3d_format, surface_bytes},
};

/// The most tokens a declaration or a shader program is read for before it is refused.
///
/// D3D8 gives neither a length: each ends at its own end token. A program
/// with no end token would be read until the read faulted, so the read stops
/// here instead. No D3D8 program comes near it: vs.1.1 has 128 instruction
/// slots and ps.1.4 fewer, each at most a handful of tokens.
pub const MAX_TOKENS: usize = 1 << 16;

/// The highest vertex shader version D3D8 knows, which its caps report at most.
const VS_1_1: u32 = d3dvs_version(1, 1);
/// The highest pixel shader version D3D8 knows, which its caps report at most.
const PS_1_4: u32 = d3dps_version(1, 4);

/// How a D3D8 render state reaches the D3D9 device.
#[derive(Debug, PartialEq, Eq)]
pub enum RenderState8 {
    /// D3D9 numbers the state as D3D8 does: it passes through.
    Shared,
    /// D3D9 has no such state and nothing it draws depends on it; `d3d8.dll` keeps the value.
    Kept,
    /// `D3DRS_ZBIAS`, which D3D9 takes as `D3DRS_DEPTHBIAS` ([`zbias_depth_bias`]).
    ZBias,
    /// `D3DRS_SOFTWAREVERTEXPROCESSING`, which D3D9 takes as `SetSoftwareVertexProcessing`.
    SoftwareVertexProcessing,
}

/// How `SetRenderState` and `GetRenderState` of `state` reach the D3D9 device.
#[must_use]
pub const fn render_state(state: u32) -> RenderState8 {
    match state {
        D3DRS8_LINEPATTERN | D3DRS8_ZVISIBLE | D3DRS8_EDGEANTIALIAS | D3DRS8_PATCHSEGMENTS => {
            RenderState8::Kept
        }
        D3DRS8_ZBIAS => RenderState8::ZBias,
        D3DRS8_SOFTWAREVERTEXPROCESSING => RenderState8::SoftwareVertexProcessing,
        _ => RenderState8::Shared,
    }
}

/// `D3DRS_ZBIAS` as the bits of the `D3DRS_DEPTHBIAS` float D3D9 takes.
///
/// `ZBIAS` is a small integer, higher drawing nearer; `DEPTHBIAS` an offset
/// added to depth, negative drawing nearer. One step of `ZBIAS` is one unit
/// of a 16-bit depth buffer, the depth format of the hardware D3D8 ran on.
#[must_use]
pub fn zbias_depth_bias(zbias: u32) -> u32 {
    const STEP: f32 = 1.0 / 65536.0;
    let steps = f32::from(u16::try_from(zbias).unwrap_or(u16::MAX));
    // Added to +0.0, so no bias is +0.0, the state's default, not -0.0.
    steps.mul_add(-STEP, 0.0).to_bits()
}

/// The D3D9 sampler state a D3D8 texture stage state names, if it is one.
///
/// D3D8 sets addressing and filtering per texture stage; D3D9 moved them to
/// samplers, numbered the same as the stages.
#[must_use]
pub const fn sampler_state(stage_state: u32) -> Option<u32> {
    match stage_state {
        D3DTSS8_ADDRESSU => Some(D3DSAMP_ADDRESSU),
        D3DTSS8_ADDRESSV => Some(D3DSAMP_ADDRESSV),
        D3DTSS8_ADDRESSW => Some(D3DSAMP_ADDRESSW),
        D3DTSS8_BORDERCOLOR => Some(D3DSAMP_BORDERCOLOR),
        D3DTSS8_MAGFILTER => Some(D3DSAMP_MAGFILTER),
        D3DTSS8_MINFILTER => Some(D3DSAMP_MINFILTER),
        D3DTSS8_MIPFILTER => Some(D3DSAMP_MIPFILTER),
        D3DTSS8_MIPMAPLODBIAS => Some(D3DSAMP_MIPMAPLODBIAS),
        D3DTSS8_MAXMIPLEVEL => Some(D3DSAMP_MAXMIPLEVEL),
        D3DTSS8_MAXANISOTROPY => Some(D3DSAMP_MAXANISOTROPY),
        _ => None,
    }
}

/// The value D3D9 takes for sampler state `sampler` set to D3D8's `value`.
///
/// D3D8's two cubic filters have no D3D9 counterpart; they filter linearly.
#[must_use]
pub const fn sampler_value(sampler: u32, value: u32) -> u32 {
    let filter = matches!(
        sampler,
        D3DSAMP_MAGFILTER | D3DSAMP_MINFILTER | D3DSAMP_MIPFILTER
    );
    if filter && matches!(value, D3DTEXF8_FLATCUBIC | D3DTEXF8_GAUSSIANCUBIC) {
        D3DTEXF_LINEAR
    } else {
        value
    }
}

/// Render states whose D3D8 default differs from D3D9's, with D3D8's value.
///
/// D3D8 starts `POINTSIZE_MIN` at 0.0, D3D9 at 1.0. `d3d8.dll` sets these on
/// a new device and after every reset, which returns D3D9's defaults.
pub const D3D8_DEFAULT_STATES: [(u32, u32); 1] = [(D3DRS_POINTSIZE_MIN, 0)];

/// Whether D3D8 presents back buffers of `back_buffer` on a display of `display`.
///
/// D3D8 converts no formats at present, windowed or not: the back buffer is
/// the display's format or its alpha form (`A8R8G8B8` on `X8R8G8B8`,
/// `A1R5G5B5` on `X1R5G5B5`). `CheckDeviceType` names the back buffer's
/// format; `D3DFMT_UNKNOWN` is none.
#[must_use]
pub const fn display_takes_back_buffer(display: u32, back_buffer: u32) -> bool {
    let alpha = match display {
        D3DFMT_X8R8G8B8 => D3DFMT_A8R8G8B8,
        D3DFMT_X1R5G5B5 => D3DFMT_A1R5G5B5,
        _ => display,
    };
    back_buffer != 0 && (back_buffer == display || back_buffer == alpha)
}

/// D3D8's present parameters as D3D9 takes them.
///
/// D3D9 has no `COPY_VSYNC`: it is `COPY` at interval one. A windowed D3D8
/// device presents at once unless it asked for `COPY_VSYNC`, and only a
/// full-screen one names its interval. D3D8 makes a multisampled back buffer
/// asked for lockable and refuses only its lock; D3D9 refuses the device, so
/// the flag is dropped and the lock refused as D3D8 would.
#[must_use]
pub const fn present_parameters_9(pp: &D3DPRESENT_PARAMETERS8) -> D3DPRESENT_PARAMETERS {
    let windowed = pp.windowed != 0;
    let copy_vsync = pp.swap_effect == D3DSWAPEFFECT_COPY_VSYNC;
    D3DPRESENT_PARAMETERS {
        back_buffer_width: pp.back_buffer_width,
        back_buffer_height: pp.back_buffer_height,
        back_buffer_format: pp.back_buffer_format,
        back_buffer_count: pp.back_buffer_count,
        multi_sample_type: pp.multi_sample_type,
        multi_sample_quality: 0,
        swap_effect: if copy_vsync {
            D3DSWAPEFFECT_COPY
        } else {
            pp.swap_effect
        },
        device_window: pp.device_window,
        windowed: pp.windowed,
        enable_auto_depth_stencil: pp.enable_auto_depth_stencil,
        auto_depth_stencil_format: pp.auto_depth_stencil_format,
        flags: if pp.multi_sample_type == 0 {
            pp.flags
        } else {
            pp.flags & !D3DPRESENTFLAG_LOCKABLE_BACKBUFFER
        },
        full_screen_refresh_rate_in_hz: pp.full_screen_refresh_rate_in_hz,
        presentation_interval: if !windowed {
            pp.full_screen_presentation_interval
        } else if copy_vsync {
            D3DPRESENT_INTERVAL_ONE
        } else {
            D3DPRESENT_INTERVAL_IMMEDIATE
        },
    }
}

/// Write back into D3D8's present parameters what the D3D9 device filled in.
///
/// D3D8 reports only the back buffer count it chose for a zero count;
/// `CreateDevice`, `Reset` and `CreateAdditionalSwapChain` leave a zero size
/// and the format as the application gave them.
pub const fn report_present_parameters(
    pp: &mut D3DPRESENT_PARAMETERS8,
    pp9: &D3DPRESENT_PARAMETERS,
) {
    pp.back_buffer_count = pp9.back_buffer_count;
}

/// `D3DCAPS_READ_SCANLINE`, the one `Caps` flag D3D8 defines.
const CAPS8: u32 = 0x0002_0000;
/// The `Caps2` flags D3D8 defines.
///
/// `NO2DDURING3DSCENE`, `FULLSCREENGAMMA`, `CANRENDERWINDOWED`,
/// `CANCALIBRATEGAMMA`, `RESERVED`, `CANMANAGERESOURCE` and `DYNAMICTEXTURES`.
const CAPS2_8: u32 = 0x321A_0002;
/// The `Caps3` flags D3D8 defines: `RESERVED` and `ALPHA_FULLSCREEN_FLIP_OR_DISCARD`.
const CAPS3_8: u32 = 0x8000_003F;
/// The `PrimitiveMiscCaps` flags D3D8 defines, `MASKZ` to `NULLREFERENCE`.
const PRIMITIVE_MISC_CAPS8: u32 = 0x0000_1FF6;
/// The `RasterCaps` flags D3D8 defines, `DITHER` to `STRETCHBLTMULTISAMPLE`.
const RASTER_CAPS8: u32 = 0x00F7_F199;
/// D3D9's `D3DPRASTERCAPS_DEPTHBIAS`, which D3D8 reports as `ZBIAS`.
const RASTER_DEPTHBIAS9: u32 = 0x0400_0000;
/// D3D8's `D3DPRASTERCAPS_ZBIAS`.
const RASTER_ZBIAS8: u32 = 0x0000_4000;
/// The blend factors D3D8 defines, `ZERO` to `BOTHINVSRCALPHA`.
///
/// D3D9 adds `BLENDFACTOR` and later ones.
const BLEND_CAPS8: u32 = 0x1FFF;
/// The stencil operations D3D8 defines, `KEEP` to `DECR`; D3D9 adds `TWOSIDED`.
const STENCIL_CAPS8: u32 = 0xFF;
/// The `VertexProcessingCaps` flags D3D8 defines, `TEXGEN` to `NO_VSDT_UBYTE4`.
const VERTEX_PROCESSING_CAPS8: u32 = 0x0000_00FB;

/// The device's D3D9 caps as D3D8 reports them.
///
/// The fields D3D8 has, with the shader versions capped at the highest D3D8
/// knows (a D3D8 application cannot create the later ones) and each flag
/// field cut to the flags D3D8 defines, as its runtime reports them.
/// D3D9's `DEPTHBIAS` is reported as `ZBIAS`, which becomes it, and
/// `CANRENDERWINDOWED`, which D3D9 has no bit for, is set.
#[must_use]
pub fn caps8(c: &D3DCAPS9) -> D3DCAPS8 {
    D3DCAPS8 {
        device_type: c.device_type,
        adapter_ordinal: c.adapter_ordinal,
        caps: c.caps & CAPS8,
        caps2: c.caps2 & CAPS2_8 | D3DCAPS2_CANRENDERWINDOWED,
        caps3: c.caps3 & CAPS3_8,
        presentation_intervals: c.presentation_intervals,
        cursor_caps: c.cursor_caps,
        dev_caps: c.dev_caps,
        primitive_misc_caps: c.primitive_misc_caps & PRIMITIVE_MISC_CAPS8,
        raster_caps: c.raster_caps & RASTER_CAPS8
            | if c.raster_caps & RASTER_DEPTHBIAS9 == 0 {
                0
            } else {
                RASTER_ZBIAS8
            },
        z_cmp_caps: c.z_cmp_caps,
        src_blend_caps: c.src_blend_caps & BLEND_CAPS8,
        dest_blend_caps: c.dest_blend_caps & BLEND_CAPS8,
        alpha_cmp_caps: c.alpha_cmp_caps,
        shade_caps: c.shade_caps,
        texture_caps: c.texture_caps,
        texture_filter_caps: c.texture_filter_caps,
        cube_texture_filter_caps: c.cube_texture_filter_caps,
        volume_texture_filter_caps: c.volume_texture_filter_caps,
        texture_address_caps: c.texture_address_caps,
        volume_texture_address_caps: c.volume_texture_address_caps,
        line_caps: c.line_caps,
        max_texture_width: c.max_texture_width,
        max_texture_height: c.max_texture_height,
        max_volume_extent: c.max_volume_extent,
        max_texture_repeat: c.max_texture_repeat,
        max_texture_aspect_ratio: c.max_texture_aspect_ratio,
        max_anisotropy: c.max_anisotropy,
        max_vertex_w: c.max_vertex_w,
        guard_band_left: c.guard_band_left,
        guard_band_top: c.guard_band_top,
        guard_band_right: c.guard_band_right,
        guard_band_bottom: c.guard_band_bottom,
        extents_adjust: c.extents_adjust,
        stencil_caps: c.stencil_caps & STENCIL_CAPS8,
        fvf_caps: c.fvf_caps,
        texture_op_caps: c.texture_op_caps,
        max_texture_blend_stages: c.max_texture_blend_stages,
        max_simultaneous_textures: c.max_simultaneous_textures,
        vertex_processing_caps: c.vertex_processing_caps & VERTEX_PROCESSING_CAPS8,
        max_active_lights: c.max_active_lights,
        max_user_clip_planes: c.max_user_clip_planes,
        max_vertex_blend_matrices: c.max_vertex_blend_matrices,
        max_vertex_blend_matrix_index: c.max_vertex_blend_matrix_index,
        max_point_size: c.max_point_size,
        max_primitive_count: c.max_primitive_count,
        max_vertex_index: c.max_vertex_index,
        max_streams: c.max_streams,
        max_stream_stride: c.max_stream_stride,
        vertex_shader_version: c.vertex_shader_version.min(VS_1_1),
        max_vertex_shader_const: c.max_vertex_shader_const,
        pixel_shader_version: c.pixel_shader_version.min(PS_1_4),
        max_pixel_shader_value: c.pixel_shader_1x_max_value,
    }
}

/// A surface's D3D9 description as D3D8 gives it, with the size in bytes D3D8 carries.
#[must_use]
pub fn surface_desc8(d: &D3DSURFACE_DESC) -> D3DSURFACE_DESC8 {
    D3DSURFACE_DESC8 {
        format: d.format,
        resource_type: d.resource_type,
        usage: d.usage,
        pool: d.pool,
        size: byte_size(d.width, d.height, 1, d.format),
        multi_sample_type: d.multi_sample_type,
        width: d.width,
        height: d.height,
    }
}

/// A volume's D3D9 description as D3D8 gives it, with the size in bytes D3D8 carries.
#[must_use]
pub fn volume_desc8(d: &D3DVOLUME_DESC) -> D3DVOLUME_DESC8 {
    D3DVOLUME_DESC8 {
        format: d.format,
        resource_type: d.resource_type,
        usage: d.usage,
        pool: d.pool,
        size: byte_size(d.width, d.height, d.depth, d.format),
        width: d.width,
        height: d.height,
        depth: d.depth,
    }
}

/// The adapter's D3D9 identifier as D3D8 gives it, which has no device name.
#[must_use]
pub const fn adapter_identifier8(id: &D3DADAPTER_IDENTIFIER9) -> D3DADAPTER_IDENTIFIER8 {
    D3DADAPTER_IDENTIFIER8 {
        driver: id.driver,
        description: id.description,
        driver_version: id.driver_version,
        vendor_id: id.vendor_id,
        device_id: id.device_id,
        sub_sys_id: id.sub_sys_id,
        revision: id.revision,
        device_identifier: id.device_identifier,
        whql_level: id.whql_level,
    }
}

/// The bytes a `width` x `height` x `depth` image of `format` occupies, as a D3D8 `Size`.
fn byte_size(width: u32, height: u32, depth: u32, format: u32) -> u32 {
    let bytes = surface_bytes(width, height, format).saturating_mul(u64::from(depth));
    u32::try_from(bytes).unwrap_or(u32::MAX)
}

/// One step through a token stream that ends at its own end token.
#[derive(Debug, PartialEq, Eq)]
pub enum TokenStep {
    /// The token ends the stream.
    End,
    /// The token is followed by this many tokens that belong to it.
    Skip(usize),
}

/// How a shader program's `token` steps: its end, a comment and its length, or one token.
#[must_use]
pub const fn shader_token_step(token: u32) -> TokenStep {
    if token == D3DSHADER_END_TOKEN {
        return TokenStep::End;
    }
    if token & D3DSHADER_PARAM_BIT == 0 && token & 0xFFFF == D3DSHADER_COMMENT_OPCODE {
        return TokenStep::Skip(((token >> 16) & 0x7FFF) as usize);
    }
    TokenStep::Skip(0)
}

/// How a vertex shader declaration's `token` steps: its end, or the data it carries.
#[must_use]
pub const fn declaration_token_step(token: u32) -> TokenStep {
    if token == D3DVSD_END {
        return TokenStep::End;
    }
    match token >> D3DVSD_TOKENTYPESHIFT {
        D3DVSD_TOKEN_CONSTMEM => TokenStep::Skip(4 * ((token >> 25) & 0xF) as usize),
        D3DVSD_TOKEN_EXT => TokenStep::Skip(((token >> 24) & 0x1F) as usize),
        _ => TokenStep::Skip(0),
    }
}

/// The number of tokens in a stream through its end token, read one token at a time.
///
/// `read` returns the token at an index. `None` when no end token comes
/// within [`MAX_TOKENS`].
pub fn token_count(
    mut read: impl FnMut(usize) -> u32,
    step: fn(u32) -> TokenStep,
) -> Option<usize> {
    let mut at = 0;
    while at < MAX_TOKENS {
        match step(read(at)) {
            TokenStep::End => return Some(at + 1),
            TokenStep::Skip(n) => at += 1 + n,
        }
    }
    None
}

/// Constant registers a declaration loads when its shader is set.
#[derive(Debug, PartialEq, Eq)]
pub struct DeclConstants {
    /// The first register.
    pub register: u32,
    /// The registers' values, four floats each, as bits.
    pub values: Vec<u32>,
}

/// A D3D8 vertex shader declaration as D3D9 takes it.
#[derive(Debug, PartialEq, Eq)]
pub struct Declaration9 {
    /// The vertex elements, ending with `D3DDECL_END`.
    pub elements: Vec<D3DVERTEXELEMENT9>,
    /// The input registers the declaration binds, in its order.
    pub registers: Vec<u8>,
    /// The constants it loads.
    pub constants: Vec<DeclConstants>,
}

/// Why a declaration cannot become a D3D9 one.
#[derive(Debug, PartialEq, Eq)]
pub enum DeclarationError {
    /// A token D3D9 has nothing for: a tessellator input, or a type or register out of range.
    Unsupported(u32),
    /// The tokens ran out before `D3DVSD_END`.
    Unterminated,
}

impl Declaration9 {
    /// Whether the fixed-function pipeline draws from the declaration.
    ///
    /// A shader with no program draws this way.
    ///
    /// D3D8 refuses such a declaration whose normal (`D3DVSDE_NORMAL`) is not
    /// three floats; a program reads its inputs however it likes.
    #[must_use]
    pub fn fixed_function_draws(&self) -> bool {
        self.elements.iter().all(|e| {
            e.usage != D3DDECLUSAGE_NORMAL || e.usage_index != 0 || e.type_ == D3DDECLTYPE_FLOAT3
        })
    }
}

/// The D3D9 usage and usage index of D3D8 input register `register` (`D3DVSDE_*`).
#[must_use]
pub fn register_usage(register: u32) -> Option<(u8, u8)> {
    match register {
        0 => Some((D3DDECLUSAGE_POSITION, 0)),
        1 => Some((D3DDECLUSAGE_BLENDWEIGHT, 0)),
        2 => Some((D3DDECLUSAGE_BLENDINDICES, 0)),
        3 => Some((D3DDECLUSAGE_NORMAL, 0)),
        4 => Some((D3DDECLUSAGE_PSIZE, 0)),
        5 => Some((D3DDECLUSAGE_COLOR, 0)),
        6 => Some((D3DDECLUSAGE_COLOR, 1)),
        7..=14 => u8::try_from(register - 7)
            .ok()
            .map(|index| (D3DDECLUSAGE_TEXCOORD, index)),
        15 => Some((D3DDECLUSAGE_POSITION, 1)),
        D3DVSDE_NORMAL2 => Some((D3DDECLUSAGE_NORMAL, 1)),
        _ => None,
    }
}

/// The bytes of D3D8 data type `ty` (`D3DVSDT_*`, which are `D3DDECLTYPE_*` 0 to 7).
const fn type_bytes(ty: u32) -> u16 {
    match ty {
        0 | 4 | 5 | 6 => 4,
        1 | 7 => 8,
        2 => 12,
        _ => 16,
    }
}

/// Translate the declaration `tokens`, which run through `D3DVSD_END`.
///
/// # Errors
///
/// [`DeclarationError`] when a token has no D3D9 form or the end is missing.
pub fn declaration9(tokens: &[u32]) -> Result<Declaration9, DeclarationError> {
    let mut out = Declaration9 {
        elements: Vec::new(),
        registers: Vec::new(),
        constants: Vec::new(),
    };
    let mut stream: u16 = 0;
    let mut offset: u16 = 0;
    let mut at = 0;
    loop {
        let Some(&token) = tokens.get(at) else {
            return Err(DeclarationError::Unterminated);
        };
        at += 1;
        if token == D3DVSD_END {
            break;
        }
        match token >> D3DVSD_TOKENTYPESHIFT {
            D3DVSD_TOKEN_NOP => {}
            D3DVSD_TOKEN_STREAM => {
                if token & D3DVSD_STREAMTESSMASK != 0 {
                    return Err(DeclarationError::Unsupported(token));
                }
                stream = u16::try_from(token & 0xF).unwrap_or_default();
                offset = 0;
            }
            D3DVSD_TOKEN_STREAMDATA if token & D3DVSD_DATALOADTYPE_SKIP != 0 => {
                let dwords = u16::try_from((token >> 16) & 0xF).unwrap_or_default();
                offset = offset.saturating_add(4 * dwords);
            }
            D3DVSD_TOKEN_STREAMDATA => {
                let ty = (token >> 16) & 0xF;
                let register = token & 0x1F;
                let Some((usage, usage_index)) = register_usage(register) else {
                    return Err(DeclarationError::Unsupported(token));
                };
                if ty > D3DVSDT_SHORT4 {
                    return Err(DeclarationError::Unsupported(token));
                }
                out.elements.push(D3DVERTEXELEMENT9 {
                    stream,
                    offset,
                    type_: u8::try_from(ty).unwrap_or_default(),
                    method: D3DDECLMETHOD_DEFAULT,
                    usage,
                    usage_index,
                });
                out.registers
                    .push(u8::try_from(register).unwrap_or_default());
                offset = offset.saturating_add(type_bytes(ty));
            }
            D3DVSD_TOKEN_CONSTMEM => {
                let count = ((token >> 25) & 0xF) as usize;
                let values = tokens
                    .get(at..at + 4 * count)
                    .ok_or(DeclarationError::Unterminated)?
                    .to_vec();
                at += 4 * count;
                out.constants.push(DeclConstants {
                    register: token & 0x7F,
                    values,
                });
            }
            D3DVSD_TOKEN_EXT => at += ((token >> 24) & 0x1F) as usize,
            _ => return Err(DeclarationError::Unsupported(token)),
        }
    }
    out.elements.push(D3DDECL_END);
    Ok(out)
}

/// A vs.1.x program as D3D9 takes it: version 1.1, a `dcl` for each input register.
///
/// D3D8 binds a program's inputs by register, through its declaration; D3D9
/// declares them in the program. `program` runs from its version token
/// through its end token.
#[must_use]
pub fn vertex_program9(program: &[u32], registers: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(program.len() + 3 * registers.len());
    out.push(VS_1_1);
    for &register in registers {
        let Some((usage, index)) = register_usage(u32::from(register)) else {
            continue;
        };
        out.push(D3DSHADER_DCL_TOKEN);
        out.push(D3DSHADER_PARAM_BIT | u32::from(usage) | (u32::from(index) << 16));
        out.push(D3DSHADER_INPUT_DEST_ALL | u32::from(register));
    }
    out.extend_from_slice(program.get(1..).unwrap_or_default());
    out
}

/// The input registers a vs.1.x `program` reads that `registers`, its declaration's, leave out.
///
/// A mask, bit `n` for `vN`; zero when every input it reads is declared.
/// D3D8 refuses such a program at `CreateVertexShader`, where D3D9 lets the
/// register read its default. Every source operand counts, the only way a
/// vs.1.x program names an input. A program that does not parse reads as
/// zero: the D3D9 create that follows answers for it.
#[must_use]
pub fn undeclared_inputs(program: &[u32], registers: &[u8]) -> u32 {
    let Ok(parsed) = parse(&vertex_program9(program, &[])) else {
        return 0;
    };
    let read = parsed
        .instructions
        .iter()
        .flat_map(|instruction| instruction.srcs.iter().chain(&instruction.predicate))
        .filter(|src| matches!(src.reg.kind, RegKind::Input))
        .fold(0_u32, |mask, src| {
            mask | 1_u32.checked_shl(u32::from(src.reg.index)).unwrap_or(0)
        });
    let declared = registers.iter().fold(0_u32, |mask, &register| {
        mask | 1_u32.checked_shl(u32::from(register)).unwrap_or(0)
    });
    read & !declared
}

/// Whether `program` is a shader of the kind `version_base` names that D3D8 accepts.
///
/// `version_base` is `0xFFFE_0000` for a vertex shader, `0xFFFF_0000` for a
/// pixel shader. The version must be one D3D8 knows (vs.1.0 and 1.1, ps.1.0 to
/// 1.4) and the program end with its end token.
#[must_use]
pub fn validates(program: &[u32], version_base: u32) -> bool {
    let Some(&version) = program.first() else {
        return false;
    };
    let highest = if version_base == 0xFFFE_0000 {
        VS_1_1
    } else {
        PS_1_4
    };
    if version & 0xFFFF_0000 != version_base
        || version < (version_base | 0x100)
        || version > highest
    {
        return false;
    }
    program.last() == Some(&D3DSHADER_END_TOKEN)
}

/// Whether a device whose caps report shader version `supported` runs `program`.
///
/// Only the version is compared, major then minor, as `ValidateVertexShader`
/// and `ValidatePixelShader` do when handed caps; the kind bits are not.
#[must_use]
pub fn caps_run(program: &[u32], supported: u32) -> bool {
    program
        .first()
        .is_some_and(|&version| version & 0xFFFF <= supported & 0xFFFF)
}

/// Objects D3D8 names by a `DWORD` handle, numbered from a base.
///
/// A handle is the slot's index plus one plus the base, so no handle is the
/// base itself (0 for pixel shaders and state blocks, which take 0 as none;
/// [`D3D8_VS_HIGHEST_FVF`] for vertex shaders, whose handles sit above every
/// FVF code). A freed slot is taken again by the next object.
#[derive(Debug)]
pub struct HandleTable<T> {
    base: u32,
    slots: Vec<Option<T>>,
}

impl<T> HandleTable<T> {
    /// A table of pixel shader or state block handles, numbered from 1.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            base: 0,
            slots: Vec::new(),
        }
    }

    /// A table of vertex shader handles, numbered above every FVF code.
    #[must_use]
    pub const fn above_fvf_codes() -> Self {
        Self {
            base: D3D8_VS_HIGHEST_FVF,
            slots: Vec::new(),
        }
    }

    /// Store `value` and return its handle.
    pub fn insert(&mut self, value: T) -> u32 {
        let index = self
            .slots
            .iter()
            .position(Option::is_none)
            .unwrap_or_else(|| {
                self.slots.push(None);
                self.slots.len() - 1
            });
        self.slots[index] = Some(value);
        self.base
            .saturating_add(1)
            .saturating_add(u32::try_from(index).unwrap_or(u32::MAX))
    }

    /// The object `handle` names, if it names one.
    #[must_use]
    pub fn get(&self, handle: u32) -> Option<&T> {
        self.slots.get(self.index(handle)?)?.as_ref()
    }

    /// The object `handle` names, if it names one, to change.
    pub fn get_mut(&mut self, handle: u32) -> Option<&mut T> {
        let index = self.index(handle)?;
        self.slots.get_mut(index)?.as_mut()
    }

    /// Take the object `handle` names out of the table, freeing the handle.
    pub fn remove(&mut self, handle: u32) -> Option<T> {
        let index = self.index(handle)?;
        self.slots.get_mut(index)?.take()
    }

    /// Take every object out of the table.
    pub fn drain(&mut self) -> impl Iterator<Item = T> + '_ {
        self.slots.drain(..).flatten()
    }

    fn index(&self, handle: u32) -> Option<usize> {
        let offset = handle.checked_sub(self.base)?.checked_sub(1)?;
        usize::try_from(offset).ok()
    }
}

impl<T> Default for HandleTable<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether `handle` passed to `SetVertexShader` names a shader rather than an FVF code.
#[must_use]
pub const fn is_vertex_shader_handle(handle: u32) -> bool {
    handle > D3D8_VS_HIGHEST_FVF
}

/// The D3D9 call that copies a rectangle between surfaces of these pools.
///
/// D3D8's `CopyRects` copies between any two surfaces of one format; D3D9
/// has a method for each pair of pools.
#[derive(Debug, PartialEq, Eq)]
pub enum CopyRoute {
    /// System memory into video memory: `UpdateSurface`.
    Upload,
    /// A managed surface into video memory, through a system-memory copy.
    ///
    /// Locked and copied into a system-memory surface, then `UpdateSurface`,
    /// which takes only system memory.
    StagedUpload,
    /// Video memory to video memory: `StretchRect`, unscaled.
    Blit,
    /// Video memory into system memory: through `GetRenderTargetData`.
    ReadBack,
    /// System memory to system memory: both surfaces locked and copied.
    Locked,
}

/// The route of a `CopyRects` from a surface of pool `src` into one of pool `dst`.
#[must_use]
pub const fn copy_route(src: u32, dst: u32) -> CopyRoute {
    match (src == D3DPOOL_DEFAULT, dst == D3DPOOL_DEFAULT) {
        (false, true) if src == D3DPOOL_MANAGED => CopyRoute::StagedUpload,
        (false, true) => CopyRoute::Upload,
        (true, true) => CopyRoute::Blit,
        (true, false) => CopyRoute::ReadBack,
        (false, false) => CopyRoute::Locked,
    }
}

/// How a [`CopyRoute::ReadBack`] reads its video-memory source.
#[derive(Debug, PartialEq, Eq)]
pub enum ReadBackRoute {
    /// `GetRenderTargetData`, which reads a single-sampled render target alone.
    RenderTarget,
    /// A `StretchRect` into a single-sampled render target, then that.
    ///
    /// A multisampled source, which the `StretchRect` resolves, or a level of
    /// a texture without `D3DUSAGE_RENDERTARGET` of a format render targets
    /// take.
    ThroughRenderTarget,
    /// A read-only lock of the source.
    ///
    /// A level of a texture of a format no render target takes (a compressed
    /// or a bump-map format), so no render target can carry it back. D3D9
    /// locks such a DEFAULT-pool level only with `D3DUSAGE_DYNAMIC`, so the
    /// lock is `IMtld3dPrivate`'s, which takes any.
    Locked,
}

/// How `CopyRects` reads back a video-memory source of `usage` and `format`.
#[must_use]
pub const fn read_back_route(usage: u32, multisampled: bool, format: u32) -> ReadBackRoute {
    if multisampled {
        ReadBackRoute::ThroughRenderTarget
    } else if usage & D3DUSAGE_RENDERTARGET != 0 {
        ReadBackRoute::RenderTarget
    } else if is_render_target_format(format) {
        ReadBackRoute::ThroughRenderTarget
    } else {
        ReadBackRoute::Locked
    }
}

/// Whether D3D8 locks rectangle `rect` (left, top, right, bottom) of a `width` x `height` surface.
///
/// D3D8 refuses an empty, inverted or out-of-bounds rectangle when it locks
/// a surface other than a 2D texture's level, where D3D9 clamps it.
#[must_use]
pub const fn lock_rect_fits(rect: [i32; 4], width: u32, height: u32) -> bool {
    let [left, top, right, bottom] = rect;
    left >= 0
        && top >= 0
        && left < right
        && top < bottom
        // Both are positive here, past `left` and `top`.
        && right.unsigned_abs() <= width
        && bottom.unsigned_abs() <= height
}

/// The bytes of one row of blocks, and the rows of blocks, of a rectangle.
///
/// The rectangle is `width` x `height` texels of `format`.
///
/// What a locked copy of the rectangle moves: rows of whole blocks (texels,
/// for an uncompressed format). `None` for a format with no fixed block size.
#[must_use]
pub fn rect_span(format: u32, width: u32, height: u32) -> Option<(usize, usize)> {
    let mapping = map_d3d_format(format)?;
    let block_width = mapping.block_width().max(1);
    let block_height = mapping.block_height().max(1);
    let block_bytes = if mapping.is_compressed() {
        mapping.block_bytes()
    } else {
        mapping.bytes_per_pixel()
    };
    if block_bytes == 0 {
        return None;
    }
    let row = usize::try_from(width.div_ceil(block_width).checked_mul(block_bytes)?).ok()?;
    let rows = usize::try_from(height.div_ceil(block_height)).ok()?;
    Some((row, rows))
}

/// Where a rectangle's blocks lie in a whole lock of a surface that locks a byte per texel.
///
/// Such a lock ([`crate::format::locks_byte_per_texel`]) reports a pitch of a quarter of a
/// block row and points a sub-rect lock `y * pitch + x` bytes in, which is not
/// where the rectangle's blocks are, while the surface holds its blocks row
/// after row. So a copy locks the whole surface and walks the blocks itself:
/// the rectangle's first block is `offset` bytes in, and its block rows are
/// `stride` bytes apart, one stored row of blocks of the `width`-texel
/// surface. Returns `(offset, stride)`.
///
/// `None` unless `rect` (left, top, right, bottom) lies inside the `width` x
/// `height` surface with every edge on the block grid, a right or bottom edge
/// at the surface's own edge excepted: a copy moves whole blocks, and a
/// partial one would write texels outside the rectangle.
#[must_use]
pub fn whole_lock_block_walk(
    format: u32,
    rect: [i32; 4],
    width: u32,
    height: u32,
) -> Option<(usize, usize)> {
    if !lock_rect_fits(rect, width, height) {
        return None;
    }
    let mapping = map_d3d_format(format)?;
    let block_width = mapping.block_width().max(1);
    let block_height = mapping.block_height().max(1);
    let [left, top, right, bottom] = rect.map(i32::unsigned_abs);
    let on_grid = |edge: u32, block: u32, extent: u32| edge.is_multiple_of(block) || edge == extent;
    if !left.is_multiple_of(block_width)
        || !top.is_multiple_of(block_height)
        || !on_grid(right, block_width, width)
        || !on_grid(bottom, block_height, height)
    {
        return None;
    }
    let stride = width
        .div_ceil(block_width)
        .checked_mul(mapping.block_bytes())?;
    let offset = (top / block_height)
        .checked_mul(stride)?
        .checked_add((left / block_width).checked_mul(mapping.block_bytes())?)?;
    Some((usize::try_from(offset).ok()?, usize::try_from(stride).ok()?))
}

/// The render states D3D8 has and D3D9 does not, whose values `d3d8.dll` keeps.
///
/// `ZBIAS` is among them though D3D9 draws it as `DEPTHBIAS`: `GetRenderState`
/// gives back the value set, not the bias it became.
const KEPT_STATES: [(u32, u32); 5] = [
    (D3DRS8_LINEPATTERN, 0),
    (D3DRS8_ZVISIBLE, 0),
    (D3DRS8_EDGEANTIALIAS, 0),
    (D3DRS8_ZBIAS, 0),
    (D3DRS8_PATCHSEGMENTS, 0x3F80_0000),
];

/// A piece of the D3D8 state `d3d8.dll` keeps, which no D3D9 state block holds.
pub enum ShadowSlot {
    /// The vertex shader handle or FVF code `SetVertexShader` was given.
    VertexShader,
    /// The pixel shader handle `SetPixelShader` was given.
    PixelShader,
    /// The base vertex index `SetIndices` was given.
    BaseVertex,
    /// A render state D3D9 does not have ([`kept_slot`]).
    Kept(usize),
}

impl ShadowSlot {
    const fn index(&self) -> usize {
        match self {
            Self::VertexShader => 0,
            Self::PixelShader => 1,
            Self::BaseVertex => 2,
            Self::Kept(k) => 3 + *k,
        }
    }

    /// Whether a D3D8 state block of type `block_type` (`D3DSBT_*`) holds the slot.
    ///
    /// D3D8 classes the pixel shader and the rasterizer's states as pixel
    /// state, the vertex shader and patch tessellation as vertex state;
    /// `D3DSBT_ALL` holds everything, the base vertex index only there.
    const fn in_block_type(&self, block_type: u32) -> bool {
        match block_type {
            D3DSBT_ALL => true,
            D3DSBT_PIXELSTATE => matches!(self, Self::PixelShader | Self::Kept(0..=3)),
            D3DSBT_VERTEXSTATE => matches!(self, Self::VertexShader | Self::Kept(4)),
            _ => false,
        }
    }
}

const SHADOW_SLOTS: usize = 3 + KEPT_STATES.len();

/// The slot of render state `state`, if it is one `d3d8.dll` keeps.
#[must_use]
pub fn kept_slot(state: u32) -> Option<ShadowSlot> {
    KEPT_STATES
        .iter()
        .position(|&(s, _)| s == state)
        .map(ShadowSlot::Kept)
}

/// The D3D8 state `d3d8.dll` keeps itself: what D3D9 has no place for.
#[derive(Debug, PartialEq, Eq)]
pub struct Shadow([u32; SHADOW_SLOTS]);

impl Shadow {
    /// The state of a new or reset device.
    #[must_use]
    pub const fn new() -> Self {
        let mut slots = [0; SHADOW_SLOTS];
        let mut k = 0;
        while k < KEPT_STATES.len() {
            slots[3 + k] = KEPT_STATES[k].1;
            k += 1;
        }
        Self(slots)
    }

    /// The value in `slot`.
    #[must_use]
    pub const fn get(&self, slot: &ShadowSlot) -> u32 {
        self.0[slot.index()]
    }

    /// Set `slot` to `value`.
    pub const fn set(&mut self, slot: &ShadowSlot, value: u32) {
        self.0[slot.index()] = value;
    }
}

impl Default for Shadow {
    fn default() -> Self {
        Self::new()
    }
}

/// The part of a [`Shadow`] a state block holds: the slots it captures and applies.
#[derive(Debug, PartialEq, Eq)]
pub struct ShadowBlock([Option<u32>; SHADOW_SLOTS]);

impl ShadowBlock {
    /// A block holding nothing yet, as recording begins.
    #[must_use]
    pub const fn recording() -> Self {
        Self([None; SHADOW_SLOTS])
    }

    /// A block of type `block_type` (`D3DSBT_*`) holding `current`'s values.
    #[must_use]
    pub fn of_type(block_type: u32, current: &Shadow) -> Self {
        let mut block = Self::recording();
        for (index, held) in block.0.iter_mut().enumerate() {
            let slot = match index {
                0 => ShadowSlot::VertexShader,
                1 => ShadowSlot::PixelShader,
                2 => ShadowSlot::BaseVertex,
                k => ShadowSlot::Kept(k - 3),
            };
            if slot.in_block_type(block_type) {
                *held = Some(current.0[index]);
            }
        }
        block
    }

    /// Record `value` into `slot`, as a set made while recording does.
    pub const fn record(&mut self, slot: &ShadowSlot, value: u32) {
        self.0[slot.index()] = Some(value);
    }

    /// Take `current`'s values into the slots the block holds (`Capture`).
    pub fn capture(&mut self, current: &Shadow) {
        for (held, &value) in self.0.iter_mut().zip(&current.0) {
            if held.is_some() {
                *held = Some(value);
            }
        }
    }

    /// Put the block's values into `current` (`Apply`).
    pub fn apply(&self, current: &mut Shadow) {
        for (held, value) in self.0.iter().zip(&mut current.0) {
            if let Some(held) = held {
                *value = *held;
            }
        }
    }
}

#[cfg(test)]
mod tests;
