//! The Direct3D 8 ABI: the structures, constants and vtables `d3d8.dll` serves.
//!
//! Direct3D 8 is the D3D9 interface less what D3D9 added, with a few methods
//! shaped differently. What both versions share (formats, pools, usages,
//! primitive types, the fixed-function structures, the render states both
//! number alike) is D3D9's and lives beside the D3D9 ABI; this module holds
//! only what D3D8 has of its own.

use core::ffi::c_void;

use super::{D3DLOCKED_BOX, D3DLOCKED_RECT, Guid};

/// `D3D_SDK_VERSION` of the Direct3D 8.1 SDK, the value `Direct3DCreate8` is passed.
pub const D3D8_SDK_VERSION: u32 = 220;

/// `D3DCAPS2_CANRENDERWINDOWED`, a `Caps2` flag D3D8 has and D3D9 dropped.
pub const D3DCAPS2_CANRENDERWINDOWED: u32 = 0x0008_0000;

/// `D3DSWAPEFFECT_COPY_VSYNC`: D3D8's copy swap that waits for the vertical blank.
pub const D3DSWAPEFFECT_COPY_VSYNC: u32 = 4;

// Render states D3D8 numbers that D3D9 removed. D3D8 numbers every other
// state as D3D9 does.

/// `D3DRS_LINEPATTERN`: a `D3DLINEPATTERN` for line primitives.
pub const D3DRS8_LINEPATTERN: u32 = 10;
/// `D3DRS_ZVISIBLE`: an occlusion hint drivers never implemented.
pub const D3DRS8_ZVISIBLE: u32 = 30;
/// `D3DRS_EDGEANTIALIAS`: antialiasing of line primitives.
pub const D3DRS8_EDGEANTIALIAS: u32 = 40;
/// `D3DRS_ZBIAS`: a depth bias of 0 to 16, higher drawing nearer.
pub const D3DRS8_ZBIAS: u32 = 47;
/// `D3DRS_SOFTWAREVERTEXPROCESSING`: D3D9's `SetSoftwareVertexProcessing`, as a state.
pub const D3DRS8_SOFTWAREVERTEXPROCESSING: u32 = 153;
/// `D3DRS_PATCHSEGMENTS`: the segment count of an N-patch edge.
pub const D3DRS8_PATCHSEGMENTS: u32 = 164;
/// The highest D3D8 `D3DRENDERSTATETYPE`, `D3DRS_NORMALORDER`.
pub const D3DRS8_MAX: u32 = 173;

// Texture stage states D3D8 has where D3D9 has sampler states. Each names the
// sampler state of the same name.

/// `D3DTSS_ADDRESSU`, D3D9's `D3DSAMP_ADDRESSU`.
pub const D3DTSS8_ADDRESSU: u32 = 13;
/// `D3DTSS_ADDRESSV`, D3D9's `D3DSAMP_ADDRESSV`.
pub const D3DTSS8_ADDRESSV: u32 = 14;
/// `D3DTSS_BORDERCOLOR`, D3D9's `D3DSAMP_BORDERCOLOR`.
pub const D3DTSS8_BORDERCOLOR: u32 = 15;
/// `D3DTSS_MAGFILTER`, D3D9's `D3DSAMP_MAGFILTER`.
pub const D3DTSS8_MAGFILTER: u32 = 16;
/// `D3DTSS_MINFILTER`, D3D9's `D3DSAMP_MINFILTER`.
pub const D3DTSS8_MINFILTER: u32 = 17;
/// `D3DTSS_MIPFILTER`, D3D9's `D3DSAMP_MIPFILTER`.
pub const D3DTSS8_MIPFILTER: u32 = 18;
/// `D3DTSS_MIPMAPLODBIAS`, D3D9's `D3DSAMP_MIPMAPLODBIAS`.
pub const D3DTSS8_MIPMAPLODBIAS: u32 = 19;
/// `D3DTSS_MAXMIPLEVEL`, D3D9's `D3DSAMP_MAXMIPLEVEL`.
pub const D3DTSS8_MAXMIPLEVEL: u32 = 20;
/// `D3DTSS_MAXANISOTROPY`, D3D9's `D3DSAMP_MAXANISOTROPY`.
pub const D3DTSS8_MAXANISOTROPY: u32 = 21;
/// `D3DTSS_ADDRESSW`, D3D9's `D3DSAMP_ADDRESSW`.
pub const D3DTSS8_ADDRESSW: u32 = 25;

/// `D3DTEXF_FLATCUBIC`: a D3D8 filter D3D9 dropped.
pub const D3DTEXF8_FLATCUBIC: u32 = 4;
/// `D3DTEXF_GAUSSIANCUBIC`: a D3D8 filter D3D9 dropped.
pub const D3DTEXF8_GAUSSIANCUBIC: u32 = 5;

// D3DVSD_* vertex shader declaration tokens: a token's kind is its top three
// bits, the rest its operands.

/// `D3DVSD_END()`, the token that ends a declaration.
pub const D3DVSD_END: u32 = 0xFFFF_FFFF;
/// The bit position of a declaration token's kind.
pub const D3DVSD_TOKENTYPESHIFT: u32 = 29;
/// `D3DVSD_TOKEN_NOP`.
pub const D3DVSD_TOKEN_NOP: u32 = 0;
/// `D3DVSD_TOKEN_STREAM`: the stream the next data tokens read.
pub const D3DVSD_TOKEN_STREAM: u32 = 1;
/// `D3DVSD_TOKEN_STREAMDATA`: an input register's data, or bytes to skip.
pub const D3DVSD_TOKEN_STREAMDATA: u32 = 2;
/// `D3DVSD_TOKEN_TESSELLATOR`: an input the tessellator generates.
pub const D3DVSD_TOKEN_TESSELLATOR: u32 = 3;
/// `D3DVSD_TOKEN_CONSTMEM`: constant registers loaded with the shader.
pub const D3DVSD_TOKEN_CONSTMEM: u32 = 4;
/// `D3DVSD_TOKEN_EXT`: extension data the runtime skips.
pub const D3DVSD_TOKEN_EXT: u32 = 5;
/// The bit of a `STREAMDATA` token that makes it a skip.
pub const D3DVSD_DATALOADTYPE_SKIP: u32 = 1 << 28;
/// The bit of a `STREAM` token that makes it a tessellator stream.
pub const D3DVSD_STREAMTESSMASK: u32 = 1 << 28;

/// `D3DVSDT_FLOAT1`; `D3DVSDT_*` 0 to 7 are `D3DDECLTYPE_*` 0 to 7.
pub const D3DVSDT_FLOAT1: u32 = 0;
/// `D3DVSDT_SHORT4`, the last of the data types.
pub const D3DVSDT_SHORT4: u32 = 7;

// D3DVSDE_* input registers of a declaration.

/// `D3DVSDE_POSITION`.
pub const D3DVSDE_POSITION: u32 = 0;
/// `D3DVSDE_BLENDWEIGHT`.
pub const D3DVSDE_BLENDWEIGHT: u32 = 1;
/// `D3DVSDE_BLENDINDICES`.
pub const D3DVSDE_BLENDINDICES: u32 = 2;
/// `D3DVSDE_NORMAL`.
pub const D3DVSDE_NORMAL: u32 = 3;
/// `D3DVSDE_PSIZE`.
pub const D3DVSDE_PSIZE: u32 = 4;
/// `D3DVSDE_DIFFUSE`.
pub const D3DVSDE_DIFFUSE: u32 = 5;
/// `D3DVSDE_SPECULAR`.
pub const D3DVSDE_SPECULAR: u32 = 6;
/// `D3DVSDE_TEXCOORD0`; `TEXCOORD1` to `TEXCOORD7` follow it.
pub const D3DVSDE_TEXCOORD0: u32 = 7;
/// `D3DVSDE_POSITION2`.
pub const D3DVSDE_POSITION2: u32 = 15;
/// `D3DVSDE_NORMAL2`.
pub const D3DVSDE_NORMAL2: u32 = 16;

/// The highest fixed-function vertex shader handle: D3D8 shader handles start above it.
///
/// `SetVertexShader` takes an FVF code or a handle `CreateVertexShader`
/// returned, so every handle it returns is above every FVF code.
pub const D3D8_VS_HIGHEST_FVF: u32 = 0xF000_0000;

/// `D3DPRESENT_PARAMETERS` as D3D8 defines it.
///
/// It has no `MultiSampleQuality`, and the interval a windowed device
/// presents at is not the application's to choose: only a full-screen one
/// names it, in `FullScreen_PresentationInterval`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3DPRESENT_PARAMETERS8 {
    pub back_buffer_width: u32,
    pub back_buffer_height: u32,
    pub back_buffer_format: u32,
    pub back_buffer_count: u32,
    pub multi_sample_type: u32,
    pub swap_effect: u32,
    pub device_window: usize, // HWND
    pub windowed: u32,
    pub enable_auto_depth_stencil: u32,
    pub auto_depth_stencil_format: u32,
    pub flags: u32,
    pub full_screen_refresh_rate_in_hz: u32,
    pub full_screen_presentation_interval: u32,
}

#[cfg(target_pointer_width = "32")]
const _: () = assert!(core::mem::size_of::<D3DPRESENT_PARAMETERS8>() == 52);
// The native build's layout, which `NATIVE.md` gives the host.
#[cfg(target_pointer_width = "64")]
const _: () = assert!(core::mem::size_of::<D3DPRESENT_PARAMETERS8>() == 56);
#[cfg(target_pointer_width = "64")]
const _: () = assert!(core::mem::offset_of!(D3DPRESENT_PARAMETERS8, device_window) == 24);

/// `D3DSURFACE_DESC` as D3D8 defines it: the size in bytes where D3D9 has a quality.
#[repr(C)]
pub struct D3DSURFACE_DESC8 {
    pub format: u32,
    pub resource_type: u32,
    pub usage: u32,
    pub pool: u32,
    pub size: u32,
    pub multi_sample_type: u32,
    pub width: u32,
    pub height: u32,
}

const _: () = assert!(core::mem::size_of::<D3DSURFACE_DESC8>() == 32);

/// `D3DVOLUME_DESC` as D3D8 defines it, with the size in bytes D3D9 dropped.
#[repr(C)]
pub struct D3DVOLUME_DESC8 {
    pub format: u32,
    pub resource_type: u32,
    pub usage: u32,
    pub pool: u32,
    pub size: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

const _: () = assert!(core::mem::size_of::<D3DVOLUME_DESC8>() == 32);

/// `D3DADAPTER_IDENTIFIER8`: D3D9's identifier without its `DeviceName`.
#[repr(C)]
pub struct D3DADAPTER_IDENTIFIER8 {
    pub driver: [u8; 512],
    pub description: [u8; 512],
    /// `LARGE_INTEGER DriverVersion`, as two halves, as in `D3DADAPTER_IDENTIFIER9`.
    pub driver_version: [u32; 2],
    pub vendor_id: u32,
    pub device_id: u32,
    pub sub_sys_id: u32,
    pub revision: u32,
    pub device_identifier: [u8; 16],
    pub whql_level: u32,
}

const _: () = assert!(core::mem::offset_of!(D3DADAPTER_IDENTIFIER8, driver_version) == 1024);
const _: () = assert!(core::mem::size_of::<D3DADAPTER_IDENTIFIER8>() == 1068);

/// `D3DCAPS8`: the first 53 fields of `D3DCAPS9`, which D3D9 kept as they were.
///
/// D3D8 names the last one `MaxPixelShaderValue`.
#[repr(C)]
pub struct D3DCAPS8 {
    pub device_type: u32,
    pub adapter_ordinal: u32,
    pub caps: u32,
    pub caps2: u32,
    pub caps3: u32,
    pub presentation_intervals: u32,
    pub cursor_caps: u32,
    pub dev_caps: u32,
    pub primitive_misc_caps: u32,
    pub raster_caps: u32,
    pub z_cmp_caps: u32,
    pub src_blend_caps: u32,
    pub dest_blend_caps: u32,
    pub alpha_cmp_caps: u32,
    pub shade_caps: u32,
    pub texture_caps: u32,
    pub texture_filter_caps: u32,
    pub cube_texture_filter_caps: u32,
    pub volume_texture_filter_caps: u32,
    pub texture_address_caps: u32,
    pub volume_texture_address_caps: u32,
    pub line_caps: u32,
    pub max_texture_width: u32,
    pub max_texture_height: u32,
    pub max_volume_extent: u32,
    pub max_texture_repeat: u32,
    pub max_texture_aspect_ratio: u32,
    pub max_anisotropy: u32,
    pub max_vertex_w: f32,
    pub guard_band_left: f32,
    pub guard_band_top: f32,
    pub guard_band_right: f32,
    pub guard_band_bottom: f32,
    pub extents_adjust: f32,
    pub stencil_caps: u32,
    pub fvf_caps: u32,
    pub texture_op_caps: u32,
    pub max_texture_blend_stages: u32,
    pub max_simultaneous_textures: u32,
    pub vertex_processing_caps: u32,
    pub max_active_lights: u32,
    pub max_user_clip_planes: u32,
    pub max_vertex_blend_matrices: u32,
    pub max_vertex_blend_matrix_index: u32,
    pub max_point_size: f32,
    pub max_primitive_count: u32,
    pub max_vertex_index: u32,
    pub max_streams: u32,
    pub max_stream_stride: u32,
    pub vertex_shader_version: u32,
    pub max_vertex_shader_const: u32,
    pub pixel_shader_version: u32,
    pub max_pixel_shader_value: f32,
}

const _: () = assert!(core::mem::size_of::<D3DCAPS8>() == 53 * 4);
const _: () = assert!(core::mem::offset_of!(super::D3DCAPS9, dev_caps2) == 53 * 4);

/// `IID_IDirect3D8`: `{1DD9E8DA-1C77-4D40-B0CF-98FEFDFF9512}`.
pub const IID_IDIRECT3D8: Guid = Guid {
    data1: 0x1DD9_E8DA,
    data2: 0x1C77,
    data3: 0x4D40,
    data4: [0xB0, 0xCF, 0x98, 0xFE, 0xFD, 0xFF, 0x95, 0x12],
};

/// `IID_IDirect3DDevice8`: `{7385E5DF-8FE8-41D5-86B6-D7B48547B6CF}`.
pub const IID_IDIRECT3DDEVICE8: Guid = Guid {
    data1: 0x7385_E5DF,
    data2: 0x8FE8,
    data3: 0x41D5,
    data4: [0x86, 0xB6, 0xD7, 0xB4, 0x85, 0x47, 0xB6, 0xCF],
};

/// `IID_IDirect3DResource8`: `{1B36BB7B-09B7-410A-B445-7D1430D7B33F}`.
pub const IID_IDIRECT3DRESOURCE8: Guid = Guid {
    data1: 0x1B36_BB7B,
    data2: 0x09B7,
    data3: 0x410A,
    data4: [0xB4, 0x45, 0x7D, 0x14, 0x30, 0xD7, 0xB3, 0x3F],
};

/// `IID_IDirect3DBaseTexture8`: `{B4211CFA-51B9-4A9F-AB78-DB99B2BB678E}`.
pub const IID_IDIRECT3DBASETEXTURE8: Guid = Guid {
    data1: 0xB421_1CFA,
    data2: 0x51B9,
    data3: 0x4A9F,
    data4: [0xAB, 0x78, 0xDB, 0x99, 0xB2, 0xBB, 0x67, 0x8E],
};

/// `IID_IDirect3DTexture8`: `{E4CDD575-2866-4F01-B12E-7EECE1EC9358}`.
pub const IID_IDIRECT3DTEXTURE8: Guid = Guid {
    data1: 0xE4CD_D575,
    data2: 0x2866,
    data3: 0x4F01,
    data4: [0xB1, 0x2E, 0x7E, 0xEC, 0xE1, 0xEC, 0x93, 0x58],
};

/// `IID_IDirect3DCubeTexture8`: `{3EE5B968-2ACA-4C34-8BB5-7E0C3D19B750}`.
pub const IID_IDIRECT3DCUBETEXTURE8: Guid = Guid {
    data1: 0x3EE5_B968,
    data2: 0x2ACA,
    data3: 0x4C34,
    data4: [0x8B, 0xB5, 0x7E, 0x0C, 0x3D, 0x19, 0xB7, 0x50],
};

/// `IID_IDirect3DVolumeTexture8`: `{4B8AAAFA-140F-42BA-9131-597EAFAA2EAD}`.
pub const IID_IDIRECT3DVOLUMETEXTURE8: Guid = Guid {
    data1: 0x4B8A_AAFA,
    data2: 0x140F,
    data3: 0x42BA,
    data4: [0x91, 0x31, 0x59, 0x7E, 0xAF, 0xAA, 0x2E, 0xAD],
};

/// `IID_IDirect3DVertexBuffer8`: `{8AEEEAC7-05F9-44D4-B591-000B0DF1CB95}`.
pub const IID_IDIRECT3DVERTEXBUFFER8: Guid = Guid {
    data1: 0x8AEE_EAC7,
    data2: 0x05F9,
    data3: 0x44D4,
    data4: [0xB5, 0x91, 0x00, 0x0B, 0x0D, 0xF1, 0xCB, 0x95],
};

/// `IID_IDirect3DIndexBuffer8`: `{0E689C9A-053D-44A0-9D92-DB0E3D750F86}`.
pub const IID_IDIRECT3DINDEXBUFFER8: Guid = Guid {
    data1: 0x0E68_9C9A,
    data2: 0x053D,
    data3: 0x44A0,
    data4: [0x9D, 0x92, 0xDB, 0x0E, 0x3D, 0x75, 0x0F, 0x86],
};

/// `IID_IDirect3DSurface8`: `{B96EEBCA-B326-4EA5-882F-2FF5BAE021DD}`.
pub const IID_IDIRECT3DSURFACE8: Guid = Guid {
    data1: 0xB96E_EBCA,
    data2: 0xB326,
    data3: 0x4EA5,
    data4: [0x88, 0x2F, 0x2F, 0xF5, 0xBA, 0xE0, 0x21, 0xDD],
};

/// `IID_IDirect3DVolume8`: `{BD7349F5-14F1-42E4-9C79-972380DB40C0}`.
pub const IID_IDIRECT3DVOLUME8: Guid = Guid {
    data1: 0xBD73_49F5,
    data2: 0x14F1,
    data3: 0x42E4,
    data4: [0x9C, 0x79, 0x97, 0x23, 0x80, 0xDB, 0x40, 0xC0],
};

/// `IID_IDirect3DSwapChain8`: `{928C088B-76B9-4C6B-A536-A590853876CD}`.
pub const IID_IDIRECT3DSWAPCHAIN8: Guid = Guid {
    data1: 0x928C_088B,
    data2: 0x76B9,
    data3: 0x4C6B,
    data4: [0xA5, 0x36, 0xA5, 0x90, 0x85, 0x38, 0x76, 0xCD],
};

/// The `QueryInterface`, `AddRef` and `Release` slots every D3D8 interface opens with.
#[repr(C)]
pub struct IUnknownVtbl8 {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
}

/// The `IDirect3D8` vtable.
#[repr(C)]
pub struct IDirect3D8Vtbl {
    pub unknown: IUnknownVtbl8,
    pub register_software_device: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    pub get_adapter_count: unsafe extern "system" fn(*mut c_void) -> u32,
    pub get_adapter_identifier:
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut D3DADAPTER_IDENTIFIER8) -> i32,
    pub get_adapter_mode_count: unsafe extern "system" fn(*mut c_void, u32) -> u32,
    pub enum_adapter_modes: unsafe extern "system" fn(*mut c_void, u32, u32, *mut c_void) -> i32,
    pub get_adapter_display_mode: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32,
    pub check_device_type: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, i32) -> i32,
    pub check_device_format:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32, u32) -> i32,
    pub check_device_multi_sample_type:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32) -> i32,
    pub check_depth_stencil_match:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32) -> i32,
    pub get_device_caps: unsafe extern "system" fn(*mut c_void, u32, u32, *mut D3DCAPS8) -> i32,
    pub get_adapter_monitor: unsafe extern "system" fn(*mut c_void, u32) -> *mut c_void,
    pub create_device: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        *mut c_void,
        u32,
        *mut D3DPRESENT_PARAMETERS8,
        *mut *mut c_void,
    ) -> i32,
}

/// The `IDirect3DDevice8` vtable.
#[repr(C)]
pub struct IDirect3DDevice8Vtbl {
    pub unknown: IUnknownVtbl8,
    pub test_cooperative_level: unsafe extern "system" fn(*mut c_void) -> i32,
    pub get_available_texture_mem: unsafe extern "system" fn(*mut c_void) -> u32,
    pub resource_manager_discard_bytes: unsafe extern "system" fn(*mut c_void, u32) -> i32,
    pub get_direct3d: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32,
    pub get_device_caps: unsafe extern "system" fn(*mut c_void, *mut D3DCAPS8) -> i32,
    pub get_display_mode: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    pub get_creation_parameters: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    pub set_cursor_properties: unsafe extern "system" fn(*mut c_void, u32, u32, *mut c_void) -> i32,
    pub set_cursor_position: unsafe extern "system" fn(*mut c_void, i32, i32, u32),
    pub show_cursor: unsafe extern "system" fn(*mut c_void, i32) -> i32,
    pub create_additional_swap_chain: unsafe extern "system" fn(
        *mut c_void,
        *mut D3DPRESENT_PARAMETERS8,
        *mut *mut c_void,
    ) -> i32,
    pub reset: unsafe extern "system" fn(*mut c_void, *mut D3DPRESENT_PARAMETERS8) -> i32,
    pub present: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *const c_void,
    ) -> i32,
    pub get_back_buffer: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32,
    pub get_raster_status: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    pub set_gamma_ramp: unsafe extern "system" fn(*mut c_void, u32, *const c_void),
    pub get_gamma_ramp: unsafe extern "system" fn(*mut c_void, *mut c_void),
    pub create_texture: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut *mut c_void,
    ) -> i32,
    pub create_volume_texture: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut *mut c_void,
    ) -> i32,
    pub create_cube_texture:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32, *mut *mut c_void) -> i32,
    pub create_vertex_buffer:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, *mut *mut c_void) -> i32,
    pub create_index_buffer:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, *mut *mut c_void) -> i32,
    pub create_render_target:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, i32, *mut *mut c_void) -> i32,
    pub create_depth_stencil_surface:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, *mut *mut c_void) -> i32,
    pub create_image_surface:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, *mut *mut c_void) -> i32,
    pub copy_rects: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        u32,
        *mut c_void,
        *const c_void,
    ) -> i32,
    pub update_texture: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> i32,
    pub get_front_buffer: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    pub set_render_target: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> i32,
    pub get_render_target: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32,
    pub get_depth_stencil_surface: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32,
    pub begin_scene: unsafe extern "system" fn(*mut c_void) -> i32,
    pub end_scene: unsafe extern "system" fn(*mut c_void) -> i32,
    pub clear:
        unsafe extern "system" fn(*mut c_void, u32, *const c_void, u32, u32, f32, u32) -> i32,
    pub set_transform: unsafe extern "system" fn(*mut c_void, u32, *const c_void) -> i32,
    pub get_transform: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32,
    pub multiply_transform: unsafe extern "system" fn(*mut c_void, u32, *const c_void) -> i32,
    pub set_viewport: unsafe extern "system" fn(*mut c_void, *const c_void) -> i32,
    pub get_viewport: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    pub set_material: unsafe extern "system" fn(*mut c_void, *const c_void) -> i32,
    pub get_material: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    pub set_light: unsafe extern "system" fn(*mut c_void, u32, *const c_void) -> i32,
    pub get_light: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32,
    pub light_enable: unsafe extern "system" fn(*mut c_void, u32, i32) -> i32,
    pub get_light_enable: unsafe extern "system" fn(*mut c_void, u32, *mut i32) -> i32,
    pub set_clip_plane: unsafe extern "system" fn(*mut c_void, u32, *const f32) -> i32,
    pub get_clip_plane: unsafe extern "system" fn(*mut c_void, u32, *mut f32) -> i32,
    pub set_render_state: unsafe extern "system" fn(*mut c_void, u32, u32) -> i32,
    pub get_render_state: unsafe extern "system" fn(*mut c_void, u32, *mut u32) -> i32,
    pub begin_state_block: unsafe extern "system" fn(*mut c_void) -> i32,
    pub end_state_block: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32,
    pub apply_state_block: unsafe extern "system" fn(*mut c_void, u32) -> i32,
    pub capture_state_block: unsafe extern "system" fn(*mut c_void, u32) -> i32,
    pub delete_state_block: unsafe extern "system" fn(*mut c_void, u32) -> i32,
    pub create_state_block: unsafe extern "system" fn(*mut c_void, u32, *mut u32) -> i32,
    pub set_clip_status: unsafe extern "system" fn(*mut c_void, *const c_void) -> i32,
    pub get_clip_status: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    pub get_texture: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32,
    pub set_texture: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32,
    pub get_texture_stage_state: unsafe extern "system" fn(*mut c_void, u32, u32, *mut u32) -> i32,
    pub set_texture_stage_state: unsafe extern "system" fn(*mut c_void, u32, u32, u32) -> i32,
    pub validate_device: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32,
    pub get_info: unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> i32,
    pub set_palette_entries: unsafe extern "system" fn(*mut c_void, u32, *const c_void) -> i32,
    pub get_palette_entries: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32,
    pub set_current_texture_palette: unsafe extern "system" fn(*mut c_void, u32) -> i32,
    pub get_current_texture_palette: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32,
    pub draw_primitive: unsafe extern "system" fn(*mut c_void, u32, u32, u32) -> i32,
    pub draw_indexed_primitive:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32) -> i32,
    pub draw_primitive_up:
        unsafe extern "system" fn(*mut c_void, u32, u32, *const c_void, u32) -> i32,
    pub draw_indexed_primitive_up: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        *const c_void,
        u32,
        *const c_void,
        u32,
    ) -> i32,
    pub process_vertices:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, *mut c_void, u32) -> i32,
    pub create_vertex_shader:
        unsafe extern "system" fn(*mut c_void, *const u32, *const u32, *mut u32, u32) -> i32,
    pub set_vertex_shader: unsafe extern "system" fn(*mut c_void, u32) -> i32,
    pub get_vertex_shader: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32,
    pub delete_vertex_shader: unsafe extern "system" fn(*mut c_void, u32) -> i32,
    pub set_vertex_shader_constant:
        unsafe extern "system" fn(*mut c_void, u32, *const c_void, u32) -> i32,
    pub get_vertex_shader_constant:
        unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> i32,
    pub get_vertex_shader_declaration:
        unsafe extern "system" fn(*mut c_void, u32, *mut c_void, *mut u32) -> i32,
    pub get_vertex_shader_function:
        unsafe extern "system" fn(*mut c_void, u32, *mut c_void, *mut u32) -> i32,
    pub set_stream_source: unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> i32,
    pub get_stream_source:
        unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void, *mut u32) -> i32,
    pub set_indices: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) -> i32,
    pub get_indices: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut u32) -> i32,
    pub create_pixel_shader: unsafe extern "system" fn(*mut c_void, *const u32, *mut u32) -> i32,
    pub set_pixel_shader: unsafe extern "system" fn(*mut c_void, u32) -> i32,
    pub get_pixel_shader: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32,
    pub delete_pixel_shader: unsafe extern "system" fn(*mut c_void, u32) -> i32,
    pub set_pixel_shader_constant:
        unsafe extern "system" fn(*mut c_void, u32, *const c_void, u32) -> i32,
    pub get_pixel_shader_constant:
        unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> i32,
    pub get_pixel_shader_function:
        unsafe extern "system" fn(*mut c_void, u32, *mut c_void, *mut u32) -> i32,
    pub draw_rect_patch:
        unsafe extern "system" fn(*mut c_void, u32, *const f32, *const c_void) -> i32,
    pub draw_tri_patch:
        unsafe extern "system" fn(*mut c_void, u32, *const f32, *const c_void) -> i32,
    pub delete_patch: unsafe extern "system" fn(*mut c_void, u32) -> i32,
}

/// The `IDirect3DSwapChain8` vtable.
#[repr(C)]
pub struct IDirect3DSwapChain8Vtbl {
    pub unknown: IUnknownVtbl8,
    pub present: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *const c_void,
    ) -> i32,
    pub get_back_buffer: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32,
}

/// The slots of `IDirect3DResource8`, after `IUnknown`'s.
#[repr(C)]
pub struct IDirect3DResource8Slots {
    pub get_device: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32,
    pub set_private_data:
        unsafe extern "system" fn(*mut c_void, *const Guid, *const c_void, u32, u32) -> i32,
    pub get_private_data:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut c_void, *mut u32) -> i32,
    pub free_private_data: unsafe extern "system" fn(*mut c_void, *const Guid) -> i32,
    pub set_priority: unsafe extern "system" fn(*mut c_void, u32) -> u32,
    pub get_priority: unsafe extern "system" fn(*mut c_void) -> u32,
    pub pre_load: unsafe extern "system" fn(*mut c_void),
    pub get_type: unsafe extern "system" fn(*mut c_void) -> u32,
}

/// The slots of `IDirect3DBaseTexture8`, after `IDirect3DResource8`'s.
#[repr(C)]
pub struct IDirect3DBaseTexture8Slots {
    pub set_lod: unsafe extern "system" fn(*mut c_void, u32) -> u32,
    pub get_lod: unsafe extern "system" fn(*mut c_void) -> u32,
    pub get_level_count: unsafe extern "system" fn(*mut c_void) -> u32,
}

/// The `IDirect3DTexture8` vtable.
#[repr(C)]
pub struct IDirect3DTexture8Vtbl {
    pub unknown: IUnknownVtbl8,
    pub resource: IDirect3DResource8Slots,
    pub base: IDirect3DBaseTexture8Slots,
    pub get_level_desc: unsafe extern "system" fn(*mut c_void, u32, *mut D3DSURFACE_DESC8) -> i32,
    pub get_surface_level: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32,
    pub lock_rect:
        unsafe extern "system" fn(*mut c_void, u32, *mut D3DLOCKED_RECT, *const c_void, u32) -> i32,
    pub unlock_rect: unsafe extern "system" fn(*mut c_void, u32) -> i32,
    pub add_dirty_rect: unsafe extern "system" fn(*mut c_void, *const c_void) -> i32,
}

/// The `IDirect3DCubeTexture8` vtable.
#[repr(C)]
pub struct IDirect3DCubeTexture8Vtbl {
    pub unknown: IUnknownVtbl8,
    pub resource: IDirect3DResource8Slots,
    pub base: IDirect3DBaseTexture8Slots,
    pub get_level_desc: unsafe extern "system" fn(*mut c_void, u32, *mut D3DSURFACE_DESC8) -> i32,
    pub get_cube_map_surface:
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32,
    pub lock_rect: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        *mut D3DLOCKED_RECT,
        *const c_void,
        u32,
    ) -> i32,
    pub unlock_rect: unsafe extern "system" fn(*mut c_void, u32, u32) -> i32,
    pub add_dirty_rect: unsafe extern "system" fn(*mut c_void, u32, *const c_void) -> i32,
}

/// The `IDirect3DVolumeTexture8` vtable.
#[repr(C)]
pub struct IDirect3DVolumeTexture8Vtbl {
    pub unknown: IUnknownVtbl8,
    pub resource: IDirect3DResource8Slots,
    pub base: IDirect3DBaseTexture8Slots,
    pub get_level_desc: unsafe extern "system" fn(*mut c_void, u32, *mut D3DVOLUME_DESC8) -> i32,
    pub get_volume_level: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32,
    pub lock_box:
        unsafe extern "system" fn(*mut c_void, u32, *mut D3DLOCKED_BOX, *const c_void, u32) -> i32,
    pub unlock_box: unsafe extern "system" fn(*mut c_void, u32) -> i32,
    pub add_dirty_box: unsafe extern "system" fn(*mut c_void, *const c_void) -> i32,
}

/// The `IDirect3DVertexBuffer8` and `IDirect3DIndexBuffer8` vtable, which have the same shape.
#[repr(C)]
pub struct IDirect3DBuffer8Vtbl {
    pub unknown: IUnknownVtbl8,
    pub resource: IDirect3DResource8Slots,
    pub lock: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut u8, u32) -> i32,
    pub unlock: unsafe extern "system" fn(*mut c_void) -> i32,
    pub get_desc: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
}

/// The `IDirect3DSurface8` vtable, which has no `IDirect3DResource8` base.
#[repr(C)]
pub struct IDirect3DSurface8Vtbl {
    pub unknown: IUnknownVtbl8,
    pub get_device: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32,
    pub set_private_data:
        unsafe extern "system" fn(*mut c_void, *const Guid, *const c_void, u32, u32) -> i32,
    pub get_private_data:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut c_void, *mut u32) -> i32,
    pub free_private_data: unsafe extern "system" fn(*mut c_void, *const Guid) -> i32,
    pub get_container: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
    pub get_desc: unsafe extern "system" fn(*mut c_void, *mut D3DSURFACE_DESC8) -> i32,
    pub lock_rect:
        unsafe extern "system" fn(*mut c_void, *mut D3DLOCKED_RECT, *const c_void, u32) -> i32,
    pub unlock_rect: unsafe extern "system" fn(*mut c_void) -> i32,
}

/// The `IDirect3DVolume8` vtable.
#[repr(C)]
pub struct IDirect3DVolume8Vtbl {
    pub unknown: IUnknownVtbl8,
    pub get_device: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32,
    pub set_private_data:
        unsafe extern "system" fn(*mut c_void, *const Guid, *const c_void, u32, u32) -> i32,
    pub get_private_data:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut c_void, *mut u32) -> i32,
    pub free_private_data: unsafe extern "system" fn(*mut c_void, *const Guid) -> i32,
    pub get_container: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
    pub get_desc: unsafe extern "system" fn(*mut c_void, *mut D3DVOLUME_DESC8) -> i32,
    pub lock_box:
        unsafe extern "system" fn(*mut c_void, *mut D3DLOCKED_BOX, *const c_void, u32) -> i32,
    pub unlock_box: unsafe extern "system" fn(*mut c_void) -> i32,
}

const VTBL_SLOT: usize = core::mem::size_of::<usize>();
const _: () = assert!(core::mem::size_of::<IDirect3D8Vtbl>() == 16 * VTBL_SLOT);
const _: () = assert!(core::mem::size_of::<IDirect3DDevice8Vtbl>() == 97 * VTBL_SLOT);
const _: () = assert!(core::mem::offset_of!(IDirect3DDevice8Vtbl, copy_rects) == 28 * VTBL_SLOT);
const _: () =
    assert!(core::mem::offset_of!(IDirect3DDevice8Vtbl, set_render_state) == 50 * VTBL_SLOT);
const _: () =
    assert!(core::mem::offset_of!(IDirect3DDevice8Vtbl, create_vertex_shader) == 75 * VTBL_SLOT);
const _: () = assert!(core::mem::size_of::<IDirect3DSwapChain8Vtbl>() == 5 * VTBL_SLOT);
const _: () = assert!(core::mem::size_of::<IDirect3DTexture8Vtbl>() == 19 * VTBL_SLOT);
const _: () = assert!(core::mem::size_of::<IDirect3DCubeTexture8Vtbl>() == 19 * VTBL_SLOT);
const _: () = assert!(core::mem::size_of::<IDirect3DVolumeTexture8Vtbl>() == 19 * VTBL_SLOT);
const _: () = assert!(core::mem::size_of::<IDirect3DBuffer8Vtbl>() == 14 * VTBL_SLOT);
const _: () = assert!(core::mem::size_of::<IDirect3DSurface8Vtbl>() == 11 * VTBL_SLOT);
const _: () = assert!(core::mem::size_of::<IDirect3DVolume8Vtbl>() == 11 * VTBL_SLOT);

// Shader bytecode tokens a D3D8 program is completed with before D3D9 takes it.

/// The token that ends a shader program (`D3DSIO_END`).
pub const D3DSHADER_END_TOKEN: u32 = 0x0000_FFFF;
/// The opcode of a comment token (`D3DSIO_COMMENT`); its length is in bits 16 to 30.
pub const D3DSHADER_COMMENT_OPCODE: u32 = 0xFFFE;
/// The instruction token of `dcl` (`D3DSIO_DCL`).
pub const D3DSHADER_DCL_TOKEN: u32 = 31;
/// The bit every parameter token carries, which an instruction token never does.
pub const D3DSHADER_PARAM_BIT: u32 = 0x8000_0000;
/// A destination parameter naming an input register (`D3DSPR_INPUT`) with every component.
pub const D3DSHADER_INPUT_DEST_ALL: u32 = 0x900F_0000;

/// `IID_IMtld3dPrivate`: `{6D3D9F01-5A7C-4E21-8B3F-1D62C4907E15}`, mtld3d's own.
///
/// Not a Windows interface: what `d3d8.dll` asks of the D3D9 objects of
/// mtld3d's `d3d9.dll` it stands for. Any other `d3d9.dll` answers
/// `E_NOINTERFACE`.
pub const IID_IMTLD3DPRIVATE: Guid = Guid {
    data1: 0x6D3D_9F01,
    data2: 0x5A7C,
    data3: 0x4E21,
    data4: [0x8B, 0x3F, 0x1D, 0x62, 0xC4, 0x90, 0x7E, 0x15],
};

/// The `IMtld3dPrivate` vtable a D3D9 device and its child objects answer for.
///
/// The interface holds no reference on its object and is valid while the
/// object lives. Its methods run in `d3d9.dll`, so the API lock's layout
/// stays there: `enter_api_lock` hands back an opaque token, which
/// `leave_api_lock` takes back exactly once, on the thread that entered.
#[repr(C)]
pub struct IMtld3dPrivateVtbl {
    pub unknown: IUnknownVtbl8,
    /// `TRUE` if the object is a device whose last `Reset` was refused for resources still held.
    pub reset_was_blocked: unsafe extern "system" fn(*mut c_void) -> i32,
    /// Enter the reentrant API lock that covers the object; a no-op token without one.
    pub enter_api_lock: unsafe extern "system" fn(*mut c_void) -> *mut c_void,
    /// Leave one level of the lock an `enter_api_lock` token names.
    pub leave_api_lock: unsafe extern "system" fn(*mut c_void, *mut c_void),
    /// Lock a surface `D3DLOCK_READONLY` whatever its pool and usage; its `UnlockRect` ends it.
    ///
    /// `LockRect`'s arguments but the flags. `D3DERR_INVALIDCALL` from an
    /// object that is not a surface.
    pub lock_rect_for_read:
        unsafe extern "system" fn(*mut c_void, *mut D3DLOCKED_RECT, *const c_void) -> i32,
    /// Create a D3D8 image surface: width, height, format, out slot.
    ///
    /// A system-memory offscreen plain surface, made in every format D3D9's
    /// scratch pool takes, as D3D8's `CreateImageSurface` makes one. A child
    /// object answers `D3DERR_INVALIDCALL`.
    pub create_image_surface:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, *mut *mut c_void) -> i32,
    /// `d3d8.dll` released a reference on the device and holds this many of those left itself.
    ///
    /// The device leaves fullscreen when managed textures alone hold the
    /// rest. From then on it calls the function with the context after it
    /// whenever a child gave a reference back and others are left, inside
    /// its API lock, so that `d3d8.dll` can end it: a texture that moved here
    /// from another device names that one there. A child object does nothing.
    pub frontend_released: unsafe extern "system" fn(
        *mut c_void,
        u32,
        unsafe extern "system" fn(*mut c_void),
        *mut c_void,
    ),
}

/// The slots every D3D9 resource, surface and volume opens with, through its private data.
///
/// `IDirect3DResource9` and `IDirect3DVolume9` both begin with `IUnknown`,
/// `GetDevice` and the three private-data methods, in this order.
#[repr(C)]
pub struct IDirect3DPrivateData9Head {
    pub unknown: IUnknownVtbl8,
    pub get_device: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32,
    pub set_private_data:
        unsafe extern "system" fn(*mut c_void, *const Guid, *const c_void, u32, u32) -> i32,
    pub get_private_data:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut c_void, *mut u32) -> i32,
    pub free_private_data: unsafe extern "system" fn(*mut c_void, *const Guid) -> i32,
}

/// The slots every D3D9 resource opens with.
///
/// [`IDirect3DPrivateData9Head`]'s, then the resource's own.
///
/// Textures, buffers and surfaces all begin this way, which `d3d8.dll` calls
/// without knowing which of them it holds.
#[repr(C)]
pub struct IDirect3DResource9Head {
    pub head: IDirect3DPrivateData9Head,
    pub set_priority: unsafe extern "system" fn(*mut c_void, u32) -> u32,
    pub get_priority: unsafe extern "system" fn(*mut c_void) -> u32,
    pub pre_load: unsafe extern "system" fn(*mut c_void),
    pub get_type: unsafe extern "system" fn(*mut c_void) -> u32,
}

/// The slots every D3D9 texture opens with: [`IDirect3DResource9Head`]'s, then the level ones.
#[repr(C)]
pub struct IDirect3DBaseTexture9Head {
    pub resource: IDirect3DResource9Head,
    pub set_lod: unsafe extern "system" fn(*mut c_void, u32) -> u32,
    pub get_lod: unsafe extern "system" fn(*mut c_void) -> u32,
    pub get_level_count: unsafe extern "system" fn(*mut c_void) -> u32,
}

const _: () = assert!(core::mem::size_of::<IMtld3dPrivateVtbl>() == 9 * VTBL_SLOT);
const _: () = assert!(core::mem::size_of::<IDirect3DResource9Head>() == 11 * VTBL_SLOT);
const _: () = assert!(core::mem::size_of::<IDirect3DBaseTexture9Head>() == 14 * VTBL_SLOT);
