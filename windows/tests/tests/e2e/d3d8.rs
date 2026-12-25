//! Direct3D 8 over the layer's Direct3D 9.
//!
//! A device, its drawing, its objects' lifetimes.
//!
//! The PE build's `d3d8.dll` is built for i686 alone, and the native build
//! exports `Direct3DCreate8` from `libd3d9.dylib`, so `main.rs` declares this
//! module for those two. Each test makes an `IDirect3D8` through the
//! harness's `direct3d_create8` (on Win32 it also checks the `d3d8.dll` that
//! answered is the layer's) and a device on a window of its own, and checks
//! what it draws by reading the back buffer back through `CopyRects` into an
//! image surface, as a D3D8 program would.

use core::ffi::c_void;
use std::{
    sync::{
        Barrier,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use mtld3d_tests::{WindowStyle, create_window, deref_vtbl, destroy_window, pump, spawn_scoped};
use mtld3d_types::{
    Caps2, D3D_OK, D3DBLEND_ONE, D3DBLENDOP_MAX, D3DCAPS2_CANRENDERWINDOWED, D3DCAPS8,
    D3DCLEAR_TARGET, D3DCREATE_HARDWARE_VERTEXPROCESSING, D3DCREATE_MULTITHREADED, D3DCULL_NONE,
    D3DDEVTYPE_HAL, D3DERR_DEVICELOST, D3DERR_DEVICENOTRESET, D3DERR_INVALIDCALL, D3DFMT_A8R8G8B8,
    D3DFMT_ATI2, D3DFMT_DXT1, D3DFMT_INDEX16, D3DFMT_V8U8, D3DFMT_X8R8G8B8, D3DFVF_DIFFUSE,
    D3DFVF_XYZRHW, D3DLOCK_READONLY, D3DLOCKED_RECT, D3DPOOL_DEFAULT, D3DPOOL_MANAGED,
    D3DPOOL_SYSTEMMEM, D3DPRESENT_PARAMETERS8, D3DPT_TRIANGLELIST, D3DPT_TRIANGLESTRIP,
    D3DRS_ALPHABLENDENABLE, D3DRS_BLENDOP, D3DRS_CULLMODE, D3DRS_DESTBLEND, D3DRS_SRCBLEND,
    D3DRS8_ZBIAS, D3DSBT_ALL, D3DSURFACE_DESC8, D3DSWAPEFFECT_DISCARD, D3DUSAGE_WRITEONLY, Guid,
    IDirect3D8Vtbl, IDirect3DBuffer8Vtbl, IDirect3DCubeTexture8Vtbl, IDirect3DDevice8Vtbl,
    IDirect3DSurface8Vtbl, IDirect3DTexture8Vtbl, IID_IDIRECT3DTEXTURE8,
};

use super::device::{
    PRIVATE_LOG_FILTER, await_logged_lines, logged_lines, run_in_private_log_child, running_as,
};

const SIZE: u32 = 64;
const D3D_SDK_VERSION8: u32 = 220;

/// Call method `$method` of interface `$vtbl` on the live object `$obj`.
///
/// A method in a block of shared slots is named by its path (`resource.get_device`).
macro_rules! call {
    ($vtbl:ty, $obj:expr, $($method:ident).+ $(, $arg:expr)* $(,)?) => {{
        let obj: *mut c_void = $obj;
        // SAFETY: `obj` is a live object of interface `$vtbl`, handed out by
        // the layer's D3D8 in this test, and the arguments are the method's.
        let vtbl = unsafe { deref_vtbl::<$vtbl>(obj) };
        // SAFETY: as above.
        unsafe { (vtbl.$($method).+)(obj $(, $arg)*) }
    }};
}

/// The `IUnknown` slots every interface opens with.
macro_rules! release {
    ($obj:expr) => {
        call!(mtld3d_types::IUnknownVtbl8, $obj, release)
    };
}

/// A D3D8 device on a window of its own, and the factory that made it.
pub struct Device8 {
    d3d: *mut c_void,
    /// The `IDirect3DDevice8`, live until [`Self::finish`].
    pub device: *mut c_void,
    /// The window the device was made on.
    pub window: usize,
}

impl Device8 {
    /// A device made with hardware vertex processing and no other flag.
    pub fn new() -> Self {
        Self::with_flags(D3DCREATE_HARDWARE_VERTEXPROCESSING)
    }

    /// A device made with the `D3DCREATE_*` flags `behavior_flags`.
    fn with_flags(behavior_flags: u32) -> Self {
        let d3d = direct3d_create8();
        let window = create_window(SIZE, SIZE, false, &WindowStyle::Borderless);
        let mut params = windowed_params(window);
        let mut device: *mut c_void = core::ptr::null_mut();
        let hr = call!(
            IDirect3D8Vtbl,
            d3d,
            create_device,
            0,
            D3DDEVTYPE_HAL,
            window as *mut c_void,
            behavior_flags,
            &raw mut params,
            &raw mut device
        );
        assert_eq!(hr, D3D_OK, "IDirect3D8::CreateDevice");
        assert!(!device.is_null());
        let hr = call!(
            IDirect3DDevice8Vtbl,
            device,
            set_render_state,
            D3DRS_CULLMODE,
            D3DCULL_NONE
        );
        assert_eq!(hr, D3D_OK);
        Self {
            d3d,
            device,
            window,
        }
    }

    /// Clear the back buffer to `color`.
    fn clear(&self, color: u32) {
        let hr = call!(
            IDirect3DDevice8Vtbl,
            self.device,
            clear,
            0,
            core::ptr::null(),
            D3DCLEAR_TARGET,
            color,
            1.0,
            0
        );
        assert_eq!(hr, D3D_OK, "Clear");
    }

    /// The back buffer's pixel at (`x`, `y`), read back through `CopyRects` into an image surface.
    fn pixel(&self, x: u32, y: u32) -> u32 {
        let mut back: *mut c_void = core::ptr::null_mut();
        let hr = call!(
            IDirect3DDevice8Vtbl,
            self.device,
            get_back_buffer,
            0,
            0,
            &raw mut back
        );
        assert_eq!(hr, D3D_OK, "GetBackBuffer");
        let mut image: *mut c_void = core::ptr::null_mut();
        let hr = call!(
            IDirect3DDevice8Vtbl,
            self.device,
            create_image_surface,
            SIZE,
            SIZE,
            D3DFMT_X8R8G8B8,
            &raw mut image
        );
        assert_eq!(hr, D3D_OK, "CreateImageSurface");
        let hr = call!(
            IDirect3DDevice8Vtbl,
            self.device,
            copy_rects,
            back,
            core::ptr::null(),
            0,
            image,
            core::ptr::null()
        );
        assert_eq!(hr, D3D_OK, "CopyRects back buffer → image surface");
        let value = read_pixel(image, x, y);
        release!(image);
        release!(back);
        value
    }

    /// `CopyRects` of `src` into `dst`: the whole surface, or one rectangle to one point.
    fn copy_rects(
        &self,
        src: *mut c_void,
        rect: Option<[i32; 4]>,
        dst: *mut c_void,
        point: Option<[i32; 2]>,
    ) -> i32 {
        call!(
            IDirect3DDevice8Vtbl,
            self.device,
            copy_rects,
            src,
            rect.as_ref()
                .map_or(core::ptr::null(), |r| r.as_ptr().cast()),
            u32::from(rect.is_some()),
            dst,
            point
                .as_ref()
                .map_or(core::ptr::null(), |p| p.as_ptr().cast())
        )
    }

    fn draw_up(&self, kind: u32, count: u32, vertices: &[u8], stride: u32) {
        let device = self.device;
        assert_eq!(call!(IDirect3DDevice8Vtbl, device, begin_scene), D3D_OK);
        let hr = call!(
            IDirect3DDevice8Vtbl,
            device,
            draw_primitive_up,
            kind,
            count,
            vertices.as_ptr().cast(),
            stride
        );
        assert_eq!(hr, D3D_OK, "DrawPrimitiveUP");
        assert_eq!(call!(IDirect3DDevice8Vtbl, device, end_scene), D3D_OK);
    }

    /// An 8x8 one-level `D3DPOOL_MANAGED` texture.
    pub fn managed_texture(&self) -> *mut c_void {
        let mut texture: *mut c_void = core::ptr::null_mut();
        let hr = call!(
            IDirect3DDevice8Vtbl,
            self.device,
            create_texture,
            8,
            8,
            1,
            0,
            D3DFMT_X8R8G8B8,
            D3DPOOL_MANAGED,
            &raw mut texture
        );
        assert_eq!(hr, D3D_OK, "CreateTexture");
        texture
    }

    /// Bind `texture`, or none for null, at stage 0.
    fn bind(&self, texture: *mut c_void) {
        let hr = call!(IDirect3DDevice8Vtbl, self.device, set_texture, 0, texture);
        assert_eq!(hr, D3D_OK, "SetTexture");
    }

    /// Set the vertex format [`full_quad`] has.
    fn set_quad_format(&self) {
        let hr = call!(
            IDirect3DDevice8Vtbl,
            self.device,
            set_vertex_shader,
            D3DFVF_XYZRHW | D3DFVF_DIFFUSE
        );
        assert_eq!(hr, D3D_OK, "SetVertexShader(FVF)");
    }

    /// Draw once with `texture`, which moves it to this device, and unbind it.
    fn take_over(&self, texture: *mut c_void) {
        self.set_quad_format();
        self.bind(texture);
        self.draw_up(D3DPT_TRIANGLESTRIP, 2, &full_quad(0x0000_FF00), 20);
        self.bind(core::ptr::null_mut());
    }

    /// The device's reference count, read by taking a reference and giving it back.
    fn count(&self) -> u32 {
        call!(mtld3d_types::IUnknownVtbl8, self.device, add_ref);
        release!(self.device)
    }

    /// Release the factory and the window of a device that has ended.
    pub fn finish_ended(self) {
        assert_eq!(
            release!(self.d3d),
            0,
            "the factory's last reference, the device's gone"
        );
        destroy_window(self.window);
    }

    /// Release the device and the factory, checking both reach zero.
    pub fn finish(self) {
        assert_eq!(release!(self.device), 0, "the device's last reference");
        assert_eq!(release!(self.d3d), 0, "the factory's last reference");
        destroy_window(self.window);
    }
}

/// Present parameters for a `SIZE`-square windowed back buffer on `window`.
pub const fn windowed_params(window: usize) -> D3DPRESENT_PARAMETERS8 {
    D3DPRESENT_PARAMETERS8 {
        back_buffer_width: SIZE,
        back_buffer_height: SIZE,
        back_buffer_format: D3DFMT_X8R8G8B8,
        back_buffer_count: 1,
        multi_sample_type: 0,
        swap_effect: D3DSWAPEFFECT_DISCARD,
        device_window: window,
        windowed: 1,
        enable_auto_depth_stencil: 0,
        auto_depth_stencil_format: 0,
        flags: 0,
        full_screen_refresh_rate_in_hz: 0,
        full_screen_presentation_interval: 0,
    }
}

/// An `IDirect3D8` from the layer.
pub fn direct3d_create8() -> *mut c_void {
    let d3d = mtld3d_tests::direct3d_create8(D3D_SDK_VERSION8);
    assert!(!d3d.is_null(), "Direct3DCreate8");
    d3d
}

/// The pixel at (`x`, `y`) of a lockable `X8R8G8B8` surface, without its X byte.
fn read_pixel(surface: *mut c_void, x: u32, y: u32) -> u32 {
    let mut locked = D3DLOCKED_RECT {
        pitch: 0,
        bits: core::ptr::null_mut(),
    };
    let hr = call!(
        IDirect3DSurface8Vtbl,
        surface,
        lock_rect,
        &raw mut locked,
        core::ptr::null(),
        0
    );
    assert_eq!(hr, D3D_OK, "LockRect");
    let offset = y as usize * locked.pitch.unsigned_abs() as usize + x as usize * 4;
    let at = locked
        .bits
        .cast::<u8>()
        .wrapping_add(offset)
        .cast::<[u8; 4]>();
    // SAFETY: the lock maps the whole surface, `pitch` bytes a row, and
    // (`x`, `y`) is inside it; a byte array needs no alignment.
    let value = u32::from_le_bytes(unsafe { at.read() });
    assert_eq!(call!(IDirect3DSurface8Vtbl, surface, unlock_rect), D3D_OK);
    value & 0x00FF_FFFF
}

/// The edge of the square textures and image surfaces `CopyRects` round-trips.
const EDGE: u32 = 16;

/// A texture format by the blocks its rows are made of.
struct Blocks {
    format: u32,
    name: &'static str,
    /// Texels on a side of one block.
    side: u32,
    /// Bytes of one block.
    bytes: usize,
}

/// A format D3D9 renders into.
const A8R8G8B8_TEXELS: Blocks = Blocks {
    format: D3DFMT_A8R8G8B8,
    name: "A8R8G8B8",
    side: 1,
    bytes: 4,
};

/// A block-compressed format, which no D3D9 device renders into.
const DXT1_BLOCKS: Blocks = Blocks {
    format: D3DFMT_DXT1,
    name: "DXT1",
    side: 4,
    bytes: 8,
};

/// A bump-map format D3D9 does not render into.
const V8U8_TEXELS: Blocks = Blocks {
    format: D3DFMT_V8U8,
    name: "V8U8",
    side: 1,
    bytes: 2,
};

impl Blocks {
    /// The rows of blocks of an `EDGE`-square surface, byte `b` of row `r` being `byte(r, b)`.
    fn rows(&self, byte: impl Fn(usize, usize) -> u8) -> Vec<Vec<u8>> {
        let blocks = (EDGE / self.side) as usize;
        (0..blocks)
            .map(|r| (0..blocks * self.bytes).map(|b| byte(r, b)).collect())
            .collect()
    }
}

/// An `EDGE`-square image surface of `format` holding `rows`, its rows of blocks.
fn image_surface(device: *mut c_void, format: u32, rows: &[Vec<u8>]) -> *mut c_void {
    let mut image: *mut c_void = core::ptr::null_mut();
    let hr = call!(
        IDirect3DDevice8Vtbl,
        device,
        create_image_surface,
        EDGE,
        EDGE,
        format,
        &raw mut image
    );
    assert_eq!(hr, D3D_OK, "CreateImageSurface({format:#x})");
    let locked = lock_whole(image, 0);
    for (r, row) in rows.iter().enumerate() {
        let at = locked
            .bits
            .cast::<u8>()
            .wrapping_add(r * locked.pitch.unsigned_abs() as usize);
        // SAFETY: the lock maps every row of blocks of the surface, `pitch`
        // bytes apart and `row.len()` bytes long, and `row` is our own memory.
        unsafe { core::ptr::copy_nonoverlapping(row.as_ptr(), at, row.len()) };
    }
    assert_eq!(call!(IDirect3DSurface8Vtbl, image, unlock_rect), D3D_OK);
    image
}

/// The rows of blocks of `surface`, in the shape of `like`.
fn surface_rows(surface: *mut c_void, like: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let locked = lock_whole(surface, D3DLOCK_READONLY);
    let rows = like
        .iter()
        .enumerate()
        .map(|(r, row)| {
            let at = locked
                .bits
                .cast::<u8>()
                .wrapping_add(r * locked.pitch.unsigned_abs() as usize);
            // SAFETY: as in `image_surface`, read rather than written.
            unsafe { core::slice::from_raw_parts(at.cast_const(), row.len()) }.to_vec()
        })
        .collect();
    assert_eq!(call!(IDirect3DSurface8Vtbl, surface, unlock_rect), D3D_OK);
    rows
}

/// Lock the whole of `surface` with `flags`.
fn lock_whole(surface: *mut c_void, flags: u32) -> D3DLOCKED_RECT {
    let mut locked = D3DLOCKED_RECT {
        pitch: 0,
        bits: core::ptr::null_mut(),
    };
    let hr = call!(
        IDirect3DSurface8Vtbl,
        surface,
        lock_rect,
        &raw mut locked,
        core::ptr::null(),
        flags
    );
    assert_eq!(hr, D3D_OK, "LockRect");
    locked
}

/// `CopyRects` of `format` into a DEFAULT-pool level and back out, whole and in part.
///
/// The level is level 0 of a one-level texture, or face 2 of a one-level cube
/// texture, made without usage. Its bytes go in from an image surface, come
/// back whole into another, and one rectangle of it comes back to a third's
/// corner; each reads as it should, byte for byte.
fn copy_rects_round_trip(d: &Device8, format: &Blocks, cube: bool) {
    let what = format!(
        "{} {}",
        format.name,
        if cube { "cube face" } else { "2D level" }
    );
    let mut texture: *mut c_void = core::ptr::null_mut();
    let mut level: *mut c_void = core::ptr::null_mut();
    if cube {
        let hr = call!(
            IDirect3DDevice8Vtbl,
            d.device,
            create_cube_texture,
            EDGE,
            1,
            0,
            format.format,
            D3DPOOL_DEFAULT,
            &raw mut texture
        );
        assert_eq!(hr, D3D_OK, "{what}: CreateCubeTexture");
        let hr = call!(
            IDirect3DCubeTexture8Vtbl,
            texture,
            get_cube_map_surface,
            2,
            0,
            &raw mut level
        );
        assert_eq!(hr, D3D_OK, "{what}: GetCubeMapSurface");
    } else {
        let hr = call!(
            IDirect3DDevice8Vtbl,
            d.device,
            create_texture,
            EDGE,
            EDGE,
            1,
            0,
            format.format,
            D3DPOOL_DEFAULT,
            &raw mut texture
        );
        assert_eq!(hr, D3D_OK, "{what}: CreateTexture");
        let hr = call!(
            IDirect3DTexture8Vtbl,
            texture,
            get_surface_level,
            0,
            &raw mut level
        );
        assert_eq!(hr, D3D_OK, "{what}: GetSurfaceLevel");
    }
    let pattern = format.rows(|r, b| u8::try_from((r * 37 + b * 11 + 1) % 251).expect("below 251"));
    let zero = format.rows(|_, _| 0);
    let source = image_surface(d.device, format.format, &pattern);
    assert_eq!(
        d.copy_rects(source, None, level, None),
        D3D_OK,
        "{what}: CopyRects image surface → level"
    );

    let whole = image_surface(d.device, format.format, &zero);
    assert_eq!(
        d.copy_rects(level, None, whole, None),
        D3D_OK,
        "{what}: CopyRects level → image surface"
    );
    assert_eq!(
        surface_rows(whole, &zero),
        pattern,
        "{what}: the whole level"
    );

    // The middle rows of the right half, to the top-left corner.
    let (quarter, half) = (EDGE / 4, EDGE / 2);
    let rect = [half, quarter, EDGE, EDGE - quarter].map(u32::cast_signed);
    let part = image_surface(d.device, format.format, &zero);
    assert_eq!(
        d.copy_rects(level, Some(rect), part, Some([0, 0])),
        D3D_OK,
        "{what}: CopyRects one rectangle of the level"
    );
    let first_row = (quarter / format.side) as usize;
    let span = (half / format.side) as usize * format.bytes;
    let mut expected = zero.clone();
    for (r, row) in expected
        .iter_mut()
        .take((half / format.side) as usize)
        .enumerate()
    {
        row[..span].copy_from_slice(&pattern[first_row + r][span..]);
    }
    assert_eq!(surface_rows(part, &zero), expected, "{what}: one rectangle");

    for object in [part, whole, source, level] {
        release!(object);
    }
    assert_eq!(release!(texture), 0, "{what}: the texture's last reference");
}

/// A screen-space vertex with a colour (`D3DFVF_XYZRHW | D3DFVF_DIFFUSE`).
fn rhw_vertex(out: &mut Vec<u8>, x: f32, y: f32, color: u32) {
    for f in [x, y, 0.5, 1.0] {
        out.extend_from_slice(&f.to_le_bytes());
    }
    out.extend_from_slice(&color.to_le_bytes());
}

/// Two triangles covering the whole target, as a strip.
fn full_quad(color: u32) -> Vec<u8> {
    let mut v = Vec::new();
    let s = f32::from(u16::try_from(SIZE).expect("small"));
    for (x, y) in [(0.0, 0.0), (s, 0.0), (0.0, s), (s, s)] {
        rhw_vertex(&mut v, x, y, color);
    }
    v
}

/// Windows' D3D8 caps report that it renders windowed and cannot manage resources.
fn assert_window_and_managed_caps2(caps2: u32) {
    assert_ne!(
        caps2 & D3DCAPS2_CANRENDERWINDOWED,
        0,
        "CANRENDERWINDOWED is clear in {caps2:#010x}"
    );
    assert_eq!(
        caps2 & Caps2::CANMANAGERESOURCE.bits(),
        0,
        "CANMANAGERESOURCE is set in {caps2:#010x}"
    );
}

#[test]
fn d3d8_created_device_reports_the_adapter_caps2() {
    let d = Device8::new();
    let mut caps = core::mem::MaybeUninit::<D3DCAPS8>::zeroed();
    let hr = call!(
        IDirect3DDevice8Vtbl,
        d.device,
        get_device_caps,
        caps.as_mut_ptr()
    );
    assert_eq!(hr, D3D_OK, "IDirect3DDevice8::GetDeviceCaps");
    // SAFETY: the call filled the caps, and zeroed caps are valid besides.
    let caps = unsafe { caps.assume_init() };
    assert_window_and_managed_caps2(caps.caps2);
    d.finish();
}

#[test]
fn d3d8_factory_reports_adapter_caps_and_modes() {
    let d3d = direct3d_create8();
    assert!(call!(IDirect3D8Vtbl, d3d, get_adapter_count) >= 1);
    let mut caps = core::mem::MaybeUninit::<D3DCAPS8>::zeroed();
    let hr = call!(
        IDirect3D8Vtbl,
        d3d,
        get_device_caps,
        0,
        D3DDEVTYPE_HAL,
        caps.as_mut_ptr()
    );
    assert_eq!(hr, D3D_OK, "GetDeviceCaps");
    // SAFETY: the call filled the caps, and zeroed caps are valid besides.
    let caps = unsafe { caps.assume_init() };
    assert_eq!(caps.device_type, D3DDEVTYPE_HAL);
    assert_window_and_managed_caps2(caps.caps2);
    assert!(
        caps.vertex_shader_version <= 0xFFFE_0101,
        "D3D8 knows vs.1.1 at most"
    );
    assert!(
        caps.pixel_shader_version <= 0xFFFF_0104,
        "D3D8 knows ps.1.4 at most"
    );
    let modes = call!(IDirect3D8Vtbl, d3d, get_adapter_mode_count, 0);
    assert!(modes > 0, "the adapter lists display modes");
    let mut mode = [0_u32; 4];
    let hr = call!(
        IDirect3D8Vtbl,
        d3d,
        enum_adapter_modes,
        0,
        modes - 1,
        mode.as_mut_ptr().cast()
    );
    assert_eq!(hr, D3D_OK, "the last mode listed is there");
    let hr = call!(
        IDirect3D8Vtbl,
        d3d,
        enum_adapter_modes,
        0,
        modes,
        mode.as_mut_ptr().cast()
    );
    assert_eq!(hr, D3DERR_INVALIDCALL, "no mode past the count");
    assert_eq!(release!(d3d), 0);
}

#[test]
fn d3d8_clear_reads_back_through_copy_rects() {
    let d = Device8::new();
    d.clear(0x00FF_0000);
    assert_eq!(d.pixel(10, 10), 0x00FF_0000);
    d.clear(0x0000_80FF);
    assert_eq!(d.pixel(SIZE - 1, SIZE - 1), 0x0000_80FF);
    d.finish();
}

#[test]
fn d3d8_fvf_draw_fills_the_target() {
    let d = Device8::new();
    d.clear(0);
    let hr = call!(
        IDirect3DDevice8Vtbl,
        d.device,
        set_vertex_shader,
        D3DFVF_XYZRHW | D3DFVF_DIFFUSE
    );
    assert_eq!(hr, D3D_OK, "SetVertexShader(FVF)");
    let mut handle = 0;
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            d.device,
            get_vertex_shader,
            &raw mut handle
        ),
        D3D_OK
    );
    assert_eq!(
        handle,
        D3DFVF_XYZRHW | D3DFVF_DIFFUSE,
        "GetVertexShader gives the FVF back"
    );
    d.draw_up(D3DPT_TRIANGLESTRIP, 2, &full_quad(0x0000_FF00), 20);
    assert_eq!(d.pixel(32, 32), 0x0000_FF00);
    d.finish();
}

/// `D3DVSD_STREAM(0)`, `D3DVSD_REG(0, FLOAT4)`, `D3DVSD_REG(5, D3DCOLOR)`, `D3DVSD_END`.
const DECLARATION: [u32; 4] = [0x2000_0000, 0x4003_0000, 0x4004_0005, 0xFFFF_FFFF];

/// vs.1.1: `mov oPos, v0` and `mov oD0, v5`.
const VS_PASS: [u32; 8] = [
    0xFFFE_0101,
    0x0000_0001,
    0xC00F_0000,
    0x90E4_0000,
    0x0000_0001,
    0xD00F_0000,
    0x90E4_0005,
    0x0000_FFFF,
];

#[test]
fn d3d8_vertex_shader_binds_inputs_by_declaration() {
    let d = Device8::new();
    let mut handle = 0;
    let hr = call!(
        IDirect3DDevice8Vtbl,
        d.device,
        create_vertex_shader,
        DECLARATION.as_ptr(),
        VS_PASS.as_ptr(),
        &raw mut handle,
        0
    );
    assert_eq!(hr, D3D_OK, "CreateVertexShader");
    assert!(
        handle > 0xF000_0000,
        "a shader handle sits above every FVF code"
    );

    let mut size = 0;
    let hr = call!(
        IDirect3DDevice8Vtbl,
        d.device,
        get_vertex_shader_declaration,
        handle,
        core::ptr::null_mut(),
        &raw mut size
    );
    assert_eq!(
        (hr, size),
        (D3D_OK, 16),
        "GetVertexShaderDeclaration's size"
    );
    let mut tokens = [0_u32; 4];
    let hr = call!(
        IDirect3DDevice8Vtbl,
        d.device,
        get_vertex_shader_declaration,
        handle,
        tokens.as_mut_ptr().cast(),
        &raw mut size
    );
    assert_eq!(
        (hr, tokens),
        (D3D_OK, DECLARATION),
        "the declaration comes back as given"
    );

    d.clear(0);
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, d.device, set_vertex_shader, handle),
        D3D_OK
    );
    let mut vertices = Vec::new();
    for (x, y) in [(-1.0_f32, 1.0_f32), (1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        for f in [x, y, 0.5, 1.0] {
            vertices.extend_from_slice(&f.to_le_bytes());
        }
        vertices.extend_from_slice(&0x00FF_00FF_u32.to_le_bytes());
    }
    d.draw_up(D3DPT_TRIANGLESTRIP, 2, &vertices, 20);
    assert_eq!(
        d.pixel(32, 32),
        0x00FF_00FF,
        "the program read v0 and v5 where the declaration put them"
    );

    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            d.device,
            set_vertex_shader,
            D3DFVF_XYZRHW | D3DFVF_DIFFUSE
        ),
        D3D_OK
    );
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, d.device, delete_vertex_shader, handle),
        D3D_OK
    );
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, d.device, delete_vertex_shader, handle),
        D3DERR_INVALIDCALL
    );
    d.finish();
}

/// A vertex shader whose program reads an input its declaration does not supply is refused.
///
/// D3D8 answers `D3DERR_INVALIDCALL` and makes no handle; the same program
/// over a declaration that supplies the input is taken.
#[test]
fn d3d8_vertex_shader_reading_an_undeclared_input_is_refused() {
    let d = Device8::new();
    // vs.1.1: `mov oPos, v0` and `mov oD0, v4`; `DECLARATION` supplies v0 and v5.
    let reads_v4 = [
        0xFFFE_0101,
        0x0000_0001,
        0xC00F_0000,
        0x90E4_0000,
        0x0000_0001,
        0xD00F_0000,
        0x90E4_0004,
        0x0000_FFFF,
    ];
    let mut handle = 0;
    let hr = call!(
        IDirect3DDevice8Vtbl,
        d.device,
        create_vertex_shader,
        DECLARATION.as_ptr(),
        reads_v4.as_ptr(),
        &raw mut handle,
        0
    );
    assert_eq!(hr, D3DERR_INVALIDCALL, "v4 is not in the declaration");
    assert_eq!(handle, 0, "a refused create hands out no handle");

    // `D3DVSD_STREAM(0)`, `D3DVSD_REG(0, FLOAT4)`, `D3DVSD_REG(4, D3DCOLOR)`, `D3DVSD_END`.
    let supplies_v4: [u32; 4] = [0x2000_0000, 0x4003_0000, 0x4004_0004, 0xFFFF_FFFF];
    let hr = call!(
        IDirect3DDevice8Vtbl,
        d.device,
        create_vertex_shader,
        supplies_v4.as_ptr(),
        reads_v4.as_ptr(),
        &raw mut handle,
        0
    );
    assert_eq!(hr, D3D_OK, "the same program over a declaration with v4");
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, d.device, delete_vertex_shader, handle),
        D3D_OK
    );
    d.finish();
}

#[test]
fn d3d8_indexed_draw_takes_the_base_vertex_of_set_indices() {
    let d = Device8::new();
    let device = d.device;
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            set_vertex_shader,
            D3DFVF_XYZRHW | D3DFVF_DIFFUSE
        ),
        D3D_OK
    );
    // Four red vertices the indices skip over, then the quad in blue.
    let mut vertices = full_quad(0x00FF_0000);
    vertices.extend(full_quad(0x0000_00FF));
    let mut vb: *mut c_void = core::ptr::null_mut();
    let length = u32::try_from(vertices.len()).expect("small");
    let hr = call!(
        IDirect3DDevice8Vtbl,
        device,
        create_vertex_buffer,
        length,
        D3DUSAGE_WRITEONLY,
        0,
        D3DPOOL_MANAGED,
        &raw mut vb
    );
    assert_eq!(hr, D3D_OK, "CreateVertexBuffer");
    let mut data: *mut u8 = core::ptr::null_mut();
    assert_eq!(
        call!(IDirect3DBuffer8Vtbl, vb, lock, 0, 0, &raw mut data, 0),
        D3D_OK
    );
    // SAFETY: the lock maps the whole buffer, `length` bytes.
    unsafe { core::ptr::copy_nonoverlapping(vertices.as_ptr(), data, vertices.len()) };
    assert_eq!(call!(IDirect3DBuffer8Vtbl, vb, unlock), D3D_OK);

    let indices: [u16; 6] = [0, 1, 2, 2, 1, 3];
    let mut ib: *mut c_void = core::ptr::null_mut();
    let hr = call!(
        IDirect3DDevice8Vtbl,
        device,
        create_index_buffer,
        12,
        D3DUSAGE_WRITEONLY,
        D3DFMT_INDEX16,
        D3DPOOL_MANAGED,
        &raw mut ib
    );
    assert_eq!(hr, D3D_OK, "CreateIndexBuffer");
    assert_eq!(
        call!(IDirect3DBuffer8Vtbl, ib, lock, 0, 0, &raw mut data, 0),
        D3D_OK
    );
    // SAFETY: the lock maps the whole buffer, 12 bytes.
    unsafe { core::ptr::copy_nonoverlapping(indices.as_ptr().cast::<u8>(), data, 12) };
    assert_eq!(call!(IDirect3DBuffer8Vtbl, ib, unlock), D3D_OK);

    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, set_stream_source, 0, vb, 20),
        D3D_OK
    );
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, set_indices, ib, 4),
        D3D_OK
    );
    let mut got_ib: *mut c_void = core::ptr::null_mut();
    let mut base = 0;
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            get_indices,
            &raw mut got_ib,
            &raw mut base
        ),
        D3D_OK
    );
    assert_eq!(
        (got_ib, base),
        (ib, 4),
        "GetIndices gives the same object and the base vertex back"
    );
    release!(got_ib);

    d.clear(0);
    assert_eq!(call!(IDirect3DDevice8Vtbl, device, begin_scene), D3D_OK);
    let hr = call!(
        IDirect3DDevice8Vtbl,
        device,
        draw_indexed_primitive,
        D3DPT_TRIANGLELIST,
        0,
        4,
        0,
        2
    );
    assert_eq!(hr, D3D_OK, "DrawIndexedPrimitive");
    assert_eq!(call!(IDirect3DDevice8Vtbl, device, end_scene), D3D_OK);
    assert_eq!(
        d.pixel(32, 32),
        0x0000_00FF,
        "the indices counted from the base vertex"
    );

    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            set_stream_source,
            0,
            core::ptr::null_mut(),
            0
        ),
        D3D_OK
    );
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            set_indices,
            core::ptr::null_mut(),
            0
        ),
        D3D_OK
    );
    assert_eq!(release!(ib), 0);
    assert_eq!(release!(vb), 0);
    d.finish();
}

#[test]
fn d3d8_objects_keep_one_identity_and_share_the_d3d9_count() {
    let d = Device8::new();
    let device = d.device;
    let mut texture: *mut c_void = core::ptr::null_mut();
    let hr = call!(
        IDirect3DDevice8Vtbl,
        device,
        create_texture,
        16,
        16,
        1,
        0,
        D3DFMT_X8R8G8B8,
        D3DPOOL_MANAGED,
        &raw mut texture
    );
    assert_eq!(hr, D3D_OK, "CreateTexture");

    let mut level: *mut c_void = core::ptr::null_mut();
    let mut again: *mut c_void = core::ptr::null_mut();
    assert_eq!(
        call!(
            IDirect3DTexture8Vtbl,
            texture,
            get_surface_level,
            0,
            &raw mut level
        ),
        D3D_OK
    );
    assert_eq!(
        call!(
            IDirect3DTexture8Vtbl,
            texture,
            get_surface_level,
            0,
            &raw mut again
        ),
        D3D_OK
    );
    assert_eq!(
        level, again,
        "a level is one object however often it is asked for"
    );
    release!(again);

    let mut desc = core::mem::MaybeUninit::<D3DSURFACE_DESC8>::zeroed();
    assert_eq!(
        call!(IDirect3DSurface8Vtbl, level, get_desc, desc.as_mut_ptr()),
        D3D_OK
    );
    // SAFETY: the call filled the description.
    let desc = unsafe { desc.assume_init() };
    assert_eq!(
        (desc.width, desc.height, desc.size),
        (16, 16, 16 * 16 * 4),
        "D3D8 describes a level with its size in bytes"
    );

    let mut container: *mut c_void = core::ptr::null_mut();
    let iid: Guid = IID_IDIRECT3DTEXTURE8;
    assert_eq!(
        call!(
            IDirect3DSurface8Vtbl,
            level,
            get_container,
            &raw const iid,
            &raw mut container
        ),
        D3D_OK
    );
    assert_eq!(
        container, texture,
        "GetContainer gives the texture's own object"
    );
    release!(container);

    let mut owner: *mut c_void = core::ptr::null_mut();
    assert_eq!(
        call!(IDirect3DSurface8Vtbl, level, get_device, &raw mut owner),
        D3D_OK
    );
    assert_eq!(owner, device, "GetDevice gives the device's own object");
    release!(owner);

    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, set_texture, 0, texture),
        D3D_OK
    );
    let mut bound: *mut c_void = core::ptr::null_mut();
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, get_texture, 0, &raw mut bound),
        D3D_OK
    );
    assert_eq!(bound, texture, "GetTexture gives the texture's own object");
    release!(bound);
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            set_texture,
            0,
            core::ptr::null_mut()
        ),
        D3D_OK
    );

    release!(level);
    assert_eq!(release!(texture), 0);
    d.finish();
}

#[test]
fn d3d8_device_outlives_its_last_release_while_a_child_lives() {
    let d = Device8::new();
    let mut texture: *mut c_void = core::ptr::null_mut();
    let hr = call!(
        IDirect3DDevice8Vtbl,
        d.device,
        create_texture,
        8,
        8,
        1,
        0,
        D3DFMT_X8R8G8B8,
        D3DPOOL_DEFAULT,
        &raw mut texture
    );
    assert_eq!(hr, D3D_OK, "CreateTexture");
    let mut handle = 0;
    let hr = call!(
        IDirect3DDevice8Vtbl,
        d.device,
        create_vertex_shader,
        DECLARATION.as_ptr(),
        VS_PASS.as_ptr(),
        &raw mut handle,
        0
    );
    assert_eq!(hr, D3D_OK, "CreateVertexShader");
    // The texture holds the device; the shader, which only the device's
    // tables hold, does not show in its count.
    assert_eq!(
        release!(d.device),
        1,
        "the texture's reference on the device is what is left"
    );
    // The texture's last release takes the device, and its shader, with it.
    assert_eq!(release!(texture), 0);
    assert_eq!(
        release!(d.d3d),
        0,
        "the factory's last reference, the device's gone"
    );
    destroy_window(d.window);
}

#[test]
fn d3d8_zbias_and_kept_states_round_trip_through_state_blocks() {
    let d = Device8::new();
    let device = d.device;
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            set_render_state,
            D3DRS8_ZBIAS,
            3
        ),
        D3D_OK
    );
    let mut block = 0;
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            create_state_block,
            D3DSBT_ALL,
            &raw mut block
        ),
        D3D_OK
    );
    assert_ne!(block, 0, "a state block handle is never 0");
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            set_render_state,
            D3DRS8_ZBIAS,
            9
        ),
        D3D_OK
    );
    let mut value = 0;
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            get_render_state,
            D3DRS8_ZBIAS,
            &raw mut value
        ),
        D3D_OK
    );
    assert_eq!(value, 9, "GetRenderState(ZBIAS) gives the value set");
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, apply_state_block, block),
        D3D_OK
    );
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            get_render_state,
            D3DRS8_ZBIAS,
            &raw mut value
        ),
        D3D_OK
    );
    assert_eq!(
        value, 3,
        "applying the block restores the ZBIAS it captured"
    );

    // A recorded block holds what was set while recording, and nothing set before.
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, begin_state_block),
        D3D_OK
    );
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            set_render_state,
            D3DRS8_ZBIAS,
            5
        ),
        D3D_OK
    );
    let mut recorded = 0;
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            end_state_block,
            &raw mut recorded
        ),
        D3D_OK
    );
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            get_render_state,
            D3DRS8_ZBIAS,
            &raw mut value
        ),
        D3D_OK
    );
    assert_eq!(value, 3, "a set made while recording is not applied");
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, apply_state_block, recorded),
        D3D_OK
    );
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            get_render_state,
            D3DRS8_ZBIAS,
            &raw mut value
        ),
        D3D_OK
    );
    assert_eq!(value, 5);

    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, delete_state_block, block),
        D3D_OK
    );
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, delete_state_block, recorded),
        D3D_OK
    );
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, apply_state_block, block),
        D3DERR_INVALIDCALL
    );
    d.finish();
}

#[test]
fn d3d8_managed_texture_holds_its_device() {
    let d = Device8::new();
    let mut texture: *mut c_void = core::ptr::null_mut();
    let hr = call!(
        IDirect3DDevice8Vtbl,
        d.device,
        create_texture,
        8,
        8,
        1,
        0,
        D3DFMT_X8R8G8B8,
        D3DPOOL_MANAGED,
        &raw mut texture
    );
    assert_eq!(hr, D3D_OK, "CreateTexture");
    assert_eq!(
        release!(d.device),
        1,
        "the managed texture holds the device, as a default-pool one does"
    );
    let mut owner = core::ptr::null_mut();
    assert_eq!(
        call!(
            IDirect3DTexture8Vtbl,
            texture,
            resource.get_device,
            &raw mut owner
        ),
        D3D_OK,
        "GetDevice past the application's last device reference"
    );
    assert_eq!(owner, d.device, "the device that created the texture");
    assert_eq!(release!(owner), 1, "the reference handed out is given back");
    // The texture's last release takes the device with it.
    assert_eq!(release!(texture), 0);
    assert_eq!(
        release!(d.d3d),
        0,
        "the factory's last reference, the device's gone"
    );
    destroy_window(d.window);
}

/// A released device ends when the last managed texture it was held by moves to another device.
///
/// The device's own references keep its D3D9 device alive, so the move has
/// to tell it that nothing else does. The factory the device holds shows
/// whether it ended.
#[test]
fn d3d8_device_ends_when_its_last_texture_moves_away() {
    let first = Device8::new();
    let second = Device8::new();
    let texture = first.managed_texture();
    assert_eq!(release!(first.device), 1, "the texture holds its device");
    second.take_over(texture);
    first.finish_ended();
    assert_eq!(release!(texture), 0, "the texture's last reference");
    second.finish();
}

/// A released device ends with a texture another device made and that moved to it.
///
/// The D3D8 texture names the device that made it, which is not the one its
/// last release leaves without a holder.
#[test]
fn d3d8_device_ends_with_a_texture_that_moved_to_it() {
    let first = Device8::new();
    let second = Device8::new();
    let texture = first.managed_texture();
    second.take_over(texture);
    first.finish();
    assert_eq!(release!(second.device), 1, "the texture holds its device");
    assert_eq!(release!(texture), 0, "the texture's last reference");
    second.finish_ended();
}

/// A texture that moves through three devices ends each released one it leaves, and the last.
#[test]
fn d3d8_texture_moved_twice_ends_every_device_it_held() {
    let first = Device8::new();
    let second = Device8::new();
    let third = Device8::new();
    let texture = first.managed_texture();
    second.take_over(texture);
    assert_eq!(release!(second.device), 1, "the texture holds the second");
    third.take_over(texture);
    second.finish_ended();
    assert_eq!(release!(third.device), 1, "the texture holds the third");
    assert_eq!(release!(texture), 0, "the texture's last reference");
    third.finish_ended();
    first.finish();
}

/// Deleting what the device's own tables hold leaves a device the application holds alone.
///
/// Each shader and state block holds the D3D9 device, which the layer counts
/// out. Their deletion gives those references back like any child's release,
/// once a `Release` has made the D3D9 device report them.
#[test]
fn d3d8_deleting_shaders_and_blocks_keeps_a_held_device() {
    let d = Device8::new();
    let texture = d.managed_texture();
    let mut owner = core::ptr::null_mut();
    let hr = call!(
        IDirect3DTexture8Vtbl,
        texture,
        resource.get_device,
        &raw mut owner
    );
    assert_eq!(hr, D3D_OK, "GetDevice");
    let shader = vertex_shader(d.device, &DECLARATION, &VS_PASS[..VS_PASS.len() - 1]);
    let mut block = 0;
    let hr = call!(
        IDirect3DDevice8Vtbl,
        d.device,
        create_state_block,
        D3DSBT_ALL,
        &raw mut block
    );
    assert_eq!(hr, D3D_OK, "CreateStateBlock");
    assert_eq!(
        release!(owner),
        2,
        "the application's reference and the texture's"
    );
    assert_eq!(release!(texture), 0, "the texture's last reference");

    let hr = call!(IDirect3DDevice8Vtbl, d.device, delete_state_block, block);
    assert_eq!(hr, D3D_OK, "DeleteStateBlock");
    let hr = call!(IDirect3DDevice8Vtbl, d.device, delete_vertex_shader, shader);
    assert_eq!(hr, D3D_OK, "DeleteVertexShader");
    d.set_quad_format();
    d.clear(0);
    d.draw_up(D3DPT_TRIANGLESTRIP, 2, &full_quad(0x0000_FF00), 20);
    assert_eq!(d.pixel(32, 32), 0x0000_FF00, "the device still draws");
    d.finish();
}

/// A texture released right after it moved leaves the end of its old device undisturbed.
///
/// One thread draws with the texture on a second device, which moves it
/// there and then, past that device's lock, ends the released device. The
/// other thread sees the reference the texture took along on the second
/// device, unbinds the texture and drops its last reference, and with it
/// the hold on the released device's D3D8 object. Neither thread may reach
/// that object once it is freed. The release waits longer each round, from
/// at once to past the end of the device. The rounds run in a child, whose
/// time is bounded.
#[test]
fn d3d8_texture_released_right_after_its_move_leaves_its_old_device_alone() {
    const CHILD: &str = "d3d8-release-after-move.exe";
    const ROUNDS: u32 = 96;
    const STEPS: u32 = 16;
    if !running_as(CHILD) {
        run_in_private_log_child(CHILD, PRIVATE_LOG_FILTER);
        return;
    }

    let flags = D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED;
    let second = Device8::with_flags(flags);
    second.set_quad_format();
    let alone = second.count();
    // Raw pointers are not `Send`; the drawing thread takes the address.
    let second_at = second.device.expose_provenance();
    let quad = full_quad(0x0000_FF00);
    for round in 0..ROUNDS {
        let first = Device8::with_flags(flags);
        let texture = first.managed_texture();
        assert_eq!(release!(first.device), 1, "the texture holds its device");
        second.bind(texture);
        let start = Barrier::new(2);
        std::thread::scope(|scope| {
            let drawer = spawn_scoped(scope, || {
                let device = core::ptr::with_exposed_provenance_mut::<c_void>(second_at);
                start.wait();
                call!(
                    IDirect3DDevice8Vtbl,
                    device,
                    draw_primitive_up,
                    D3DPT_TRIANGLESTRIP,
                    2,
                    quad.as_ptr().cast(),
                    20
                )
            });
            start.wait();
            while second.count() == alone && !drawer.is_finished() {
                core::hint::spin_loop();
            }
            second.bind(core::ptr::null_mut());
            let released_at = Instant::now() + Duration::from_micros(1 << (round % STEPS));
            while Instant::now() < released_at {
                core::hint::spin_loop();
            }
            assert_eq!(release!(texture), 0, "the texture's last reference");
            while !drawer.is_finished() {
                assert!(pump(), "WM_QUIT on a test window");
                std::thread::yield_now();
            }
            let hr = drawer.join().expect("the drawing thread panicked");
            assert_eq!(hr, D3D_OK, "DrawPrimitiveUP, round {round}");
        });
        first.finish_ended();
        assert_eq!(second.count(), alone, "references left, round {round}");
    }
    second.finish();
}

#[test]
fn d3d8_copy_rects_reads_back_default_texture_levels() {
    let d = Device8::new();
    // A renderable format reads back through a render target, the others
    // through a lock of the level; a cube face and a 2D level of each.
    for (format, cube) in [
        (&A8R8G8B8_TEXELS, false),
        (&DXT1_BLOCKS, false),
        (&V8U8_TEXELS, false),
        (&A8R8G8B8_TEXELS, true),
        (&DXT1_BLOCKS, true),
    ] {
        copy_rects_round_trip(&d, format, cube);
    }
    d.finish();
}

#[test]
fn d3d8_reset_refused_for_a_held_resource_is_device_lost() {
    let d = Device8::new();
    let mut texture: *mut c_void = core::ptr::null_mut();
    let hr = call!(
        IDirect3DDevice8Vtbl,
        d.device,
        create_texture,
        8,
        8,
        1,
        0,
        D3DFMT_X8R8G8B8,
        D3DPOOL_DEFAULT,
        &raw mut texture
    );
    assert_eq!(hr, D3D_OK, "CreateTexture");

    // Malformed parameters are refused before the held texture is looked at,
    // with D3D9's answer, and leave the device as it was.
    let mut params = windowed_params(d.window);
    params.swap_effect = 0;
    let hr = call!(IDirect3DDevice8Vtbl, d.device, reset, &raw mut params);
    assert_eq!(hr, D3DERR_INVALIDCALL, "Reset with no swap effect");
    let hr = call!(IDirect3DDevice8Vtbl, d.device, test_cooperative_level);
    assert_eq!(hr, D3D_OK, "a malformed Reset leaves the device working");

    // The held default-pool texture refuses a well-formed Reset, which D3D8
    // answers with DEVICELOST where D3D9 says INVALIDCALL.
    let mut params = windowed_params(d.window);
    let hr = call!(IDirect3DDevice8Vtbl, d.device, reset, &raw mut params);
    assert_eq!(
        hr, D3DERR_DEVICELOST,
        "Reset with a default-pool texture held"
    );
    let hr = call!(IDirect3DDevice8Vtbl, d.device, test_cooperative_level);
    assert_eq!(hr, D3DERR_DEVICENOTRESET, "the refused Reset is owed");

    assert_eq!(release!(texture), 0, "the texture's last reference");
    let mut params = windowed_params(d.window);
    let hr = call!(IDirect3DDevice8Vtbl, d.device, reset, &raw mut params);
    assert_eq!(hr, D3D_OK, "Reset once the texture is released");
    let hr = call!(IDirect3DDevice8Vtbl, d.device, test_cooperative_level);
    assert_eq!(hr, D3D_OK);
    d.finish();
}

#[test]
fn d3d8_ati2_image_surface_is_system_memory_and_locks() {
    let d = Device8::new();
    // D3D8 makes an image surface in ATI2 at any size, off the block grid too,
    // where a D3D9 system-memory offscreen plain refuses the format.
    for (width, height, pitch) in [(8_u32, 8_u32, 8_i32), (6, 10, 8)] {
        let mut image: *mut c_void = core::ptr::null_mut();
        let hr = call!(
            IDirect3DDevice8Vtbl,
            d.device,
            create_image_surface,
            width,
            height,
            D3DFMT_ATI2,
            &raw mut image
        );
        assert_eq!(hr, D3D_OK, "CreateImageSurface({width}x{height}, ATI2)");
        assert!(!image.is_null());

        let mut desc = core::mem::MaybeUninit::<D3DSURFACE_DESC8>::zeroed();
        assert_eq!(
            call!(IDirect3DSurface8Vtbl, image, get_desc, desc.as_mut_ptr()),
            D3D_OK
        );
        // SAFETY: the call filled the description.
        let desc = unsafe { desc.assume_init() };
        assert_eq!(
            (desc.format, desc.pool, desc.usage, desc.width, desc.height),
            (D3DFMT_ATI2, D3DPOOL_SYSTEMMEM, 0, width, height),
            "an image surface is a system-memory surface of the format and size asked for"
        );

        // The lock reports a byte per texel, the width rounded up to whole
        // blocks, and keeps what was written through it.
        let pattern = ati2_pattern(width, height, 3);
        assert_eq!(
            write_whole(image, &pattern),
            pitch,
            "the {width}x{height} lock's pitch"
        );
        assert_eq!(
            read_whole(image, pattern.len()),
            pattern,
            "the surface keeps the blocks written to it"
        );
        assert_eq!(release!(image), 0, "the image surface's last reference");
    }
    d.finish();
}

#[test]
fn d3d8_copy_rects_moves_ati2_blocks() {
    let d = Device8::new();
    let image = |width: u32, height: u32| {
        let mut image: *mut c_void = core::ptr::null_mut();
        let hr = call!(
            IDirect3DDevice8Vtbl,
            d.device,
            create_image_surface,
            width,
            height,
            D3DFMT_ATI2,
            &raw mut image
        );
        assert_eq!(hr, D3D_OK, "CreateImageSurface({width}x{height}, ATI2)");
        image
    };
    let copy =
        |src: *mut c_void, rect: Option<[i32; 4]>, dst: *mut c_void, at: Option<[i32; 2]>| {
            let (rects, count): (*const c_void, u32) = rect
                .as_ref()
                .map_or((core::ptr::null(), 0), |r| (r.as_ptr().cast(), 1));
            let points: *const c_void =
                at.as_ref().map_or(core::ptr::null(), |p| p.as_ptr().cast());
            call!(
                IDirect3DDevice8Vtbl,
                d.device,
                copy_rects,
                src,
                rects,
                count,
                dst,
                points
            )
        };
    // An 8x8 ATI2 surface is four 16-byte blocks, block (x, y) at byte
    // `32 * y + 16 * x`.
    let block = |bytes: &[u8], x: usize, y: usize| bytes[32 * y + 16 * x..][..16].to_vec();
    let source = image(8, 8);
    let pattern = ati2_pattern(8, 8, 3);
    write_whole(source, &pattern);

    // The whole surface, between two image surfaces.
    let whole = image(8, 8);
    write_whole(whole, &[0; 64]);
    assert_eq!(copy(source, None, whole, None), D3D_OK, "CopyRects, whole");
    assert_eq!(read_whole(whole, 64), pattern, "the whole surface's blocks");

    // Block (1, 0) to block (0, 1); the other three keep their zeros.
    let part = image(8, 8);
    write_whole(part, &[0; 64]);
    assert_eq!(
        copy(source, Some([4, 0, 8, 4]), part, Some([0, 4])),
        D3D_OK,
        "CopyRects, one block"
    );
    let read = read_whole(part, 64);
    assert_eq!(
        block(&read, 0, 1),
        block(&pattern, 1, 0),
        "the block copied"
    );
    for (x, y) in [(0, 0), (1, 0), (1, 1)] {
        assert_eq!(block(&read, x, y), [0; 16], "block ({x}, {y}) untouched");
    }

    // A managed level into a default-pool one, through system memory.
    let level = |pool: u32| {
        let mut texture: *mut c_void = core::ptr::null_mut();
        let hr = call!(
            IDirect3DDevice8Vtbl,
            d.device,
            create_texture,
            8,
            8,
            1,
            0,
            D3DFMT_ATI2,
            pool,
            &raw mut texture
        );
        assert_eq!(hr, D3D_OK, "CreateTexture(ATI2, pool {pool})");
        let mut surface: *mut c_void = core::ptr::null_mut();
        let hr = call!(
            IDirect3DTexture8Vtbl,
            texture,
            get_surface_level,
            0,
            &raw mut surface
        );
        assert_eq!(hr, D3D_OK, "GetSurfaceLevel");
        (texture, surface)
    };
    let (managed, managed_level) = level(D3DPOOL_MANAGED);
    let (default, default_level) = level(D3DPOOL_DEFAULT);
    let uploaded = ati2_pattern(8, 8, 101);
    write_whole(managed_level, &uploaded);
    assert_eq!(
        copy(managed_level, None, default_level, None),
        D3D_OK,
        "CopyRects, managed into default"
    );
    assert_eq!(
        read_whole(default_level, 64),
        uploaded,
        "the default-pool level's blocks"
    );

    // And back out of the default-pool level, which no render target takes,
    // so it is read through a lock of the level: whole, then block (1, 1) to
    // block (0, 0).
    let back = image(8, 8);
    write_whole(back, &[0; 64]);
    assert_eq!(
        copy(default_level, None, back, None),
        D3D_OK,
        "CopyRects, default level out whole"
    );
    assert_eq!(read_whole(back, 64), uploaded, "the read-back blocks");
    let corner = image(8, 8);
    write_whole(corner, &[0; 64]);
    assert_eq!(
        copy(default_level, Some([4, 4, 8, 8]), corner, Some([0, 0])),
        D3D_OK,
        "CopyRects, one block out of the default level"
    );
    let read = read_whole(corner, 64);
    assert_eq!(
        block(&read, 0, 0),
        block(&uploaded, 1, 1),
        "the block read back"
    );
    for (x, y) in [(1, 0), (0, 1), (1, 1)] {
        assert_eq!(block(&read, x, y), [0; 16], "block ({x}, {y}) untouched");
    }

    for surface in [
        source,
        whole,
        part,
        managed_level,
        default_level,
        back,
        corner,
    ] {
        release!(surface);
    }
    assert_eq!(release!(managed), 0);
    assert_eq!(release!(default), 0);
    d.finish();
}

/// Bytes for every block of a `width` x `height` ATI2 surface, counting on from `seed`.
fn ati2_pattern(width: u32, height: u32, seed: usize) -> Vec<u8> {
    let len = (width.div_ceil(4) * height.div_ceil(4) * 16) as usize;
    (0..len)
        .map(|i| u8::try_from((i * 7 + seed) % 256).expect("below 256"))
        .collect()
}

/// Write `bytes` from the start of a whole lock of `surface`, returning the lock's pitch.
fn write_whole(surface: *mut c_void, bytes: &[u8]) -> i32 {
    let locked = lock_whole(surface, 0);
    // SAFETY: the whole lock maps the surface's every block, `bytes.len()`
    // bytes from its start.
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), locked.bits.cast::<u8>(), bytes.len());
    }
    assert_eq!(call!(IDirect3DSurface8Vtbl, surface, unlock_rect), D3D_OK);
    locked.pitch
}

/// The first `len` bytes of a whole read-only lock of `surface`.
fn read_whole(surface: *mut c_void, len: usize) -> Vec<u8> {
    let locked = lock_whole(surface, D3DLOCK_READONLY);
    // SAFETY: the whole lock maps at least `len` bytes from its start.
    let read = unsafe { core::slice::from_raw_parts(locked.bits.cast::<u8>(), len) }.to_vec();
    assert_eq!(call!(IDirect3DSurface8Vtbl, surface, unlock_rect), D3D_OK);
    read
}

/// `1.0` as the bits of a declaration constant.
const ONE: u32 = 0x3F80_0000;

/// A declaration of a position and a colour in stream 0, and the constants `c0` and `c1`.
///
/// `D3DVSD_STREAM(0)`, `D3DVSD_REG(0, FLOAT4)`, `D3DVSD_REG(5, D3DCOLOR)`,
/// `D3DVSD_CONST(0, 2)` with the eight values, `D3DVSD_END`.
const fn constant_declaration(c0: [u32; 4], c1: [u32; 4]) -> [u32; 13] {
    [
        0x2000_0000,
        0x4003_0000,
        0x4004_0005,
        0x8400_0000,
        c0[0],
        c0[1],
        c0[2],
        c0[3],
        c1[0],
        c1[1],
        c1[2],
        c1[3],
        0xFFFF_FFFF,
    ]
}

/// vs.1.1: `mov oPos, v0` and `add oD0, v5, c<constant>`.
const fn add_constant_program(constant: u32) -> [u32; 8] {
    [
        0xFFFE_0101,
        0x0000_0001,
        0xC00F_0000,
        0x90E4_0000,
        0x0000_0002,
        0xD00F_0000,
        0x90E4_0005,
        0xA0E4_0000 | constant,
    ]
}

/// A vertex shader handle made on `device` from `declaration` and `program` plus its end token.
fn vertex_shader(device: *mut c_void, declaration: &[u32], program: &[u32]) -> u32 {
    let mut function = program.to_vec();
    function.push(0x0000_FFFF);
    let mut handle = 0;
    let hr = call!(
        IDirect3DDevice8Vtbl,
        device,
        create_vertex_shader,
        declaration.as_ptr(),
        function.as_ptr(),
        &raw mut handle,
        0
    );
    assert_eq!(hr, D3D_OK, "CreateVertexShader");
    handle
}

/// A managed buffer holding `bytes`: a vertex buffer, or a 16-bit index buffer if `index`.
fn filled_buffer(device: *mut c_void, bytes: &[u8], index: bool) -> *mut c_void {
    let length = u32::try_from(bytes.len()).expect("small");
    let mut buffer: *mut c_void = core::ptr::null_mut();
    let hr = if index {
        call!(
            IDirect3DDevice8Vtbl,
            device,
            create_index_buffer,
            length,
            D3DUSAGE_WRITEONLY,
            D3DFMT_INDEX16,
            D3DPOOL_MANAGED,
            &raw mut buffer
        )
    } else {
        call!(
            IDirect3DDevice8Vtbl,
            device,
            create_vertex_buffer,
            length,
            D3DUSAGE_WRITEONLY,
            0,
            D3DPOOL_MANAGED,
            &raw mut buffer
        )
    };
    assert_eq!(hr, D3D_OK, "Create*Buffer");
    let mut data: *mut u8 = core::ptr::null_mut();
    assert_eq!(
        call!(IDirect3DBuffer8Vtbl, buffer, lock, 0, 0, &raw mut data, 0),
        D3D_OK
    );
    // SAFETY: the lock maps the whole buffer, `length` bytes.
    unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
    assert_eq!(call!(IDirect3DBuffer8Vtbl, buffer, unlock), D3D_OK);
    buffer
}

/// A full-target quad in clip space, each vertex a `FLOAT4` position and a `D3DCOLOR`.
fn clip_quad(out: &mut Vec<u8>, color: u32) {
    for (x, y) in [(-1.0_f32, 1.0_f32), (1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        for f in [x, y, 0.5, 1.0] {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&color.to_le_bytes());
    }
}

/// Two threads on one multithreaded device: one draws, one switches what it draws with.
///
/// The drawer's `DrawIndexedPrimitive` adds the base vertex `SetIndices` gave
/// to a D3D9 indexed draw, and the switcher's `SetIndices` sets the D3D9
/// index buffer and that base, and its `SetVertexShader` sets a declaration,
/// a program and the declaration's constants: compound D3D8 calls, each
/// several steps over D3D9. Either index buffer with its own base, and either
/// shader with its own constants, draws green. A draw that lands inside a
/// switch takes one index buffer with the other's base, which reaches red
/// vertices, or a program with the other shader's constants, which adds red.
/// Every draw blends with `MAX` over a black clear, so a single torn one
/// leaves red in the pixel.
#[test]
fn d3d8_multithreaded_device_keeps_compound_calls_whole() {
    const GREEN: u32 = 0xFF00_FF00;
    const RED: u32 = 0xFFFF_0000;
    let d = Device8::with_flags(D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED);
    let device = d.device;
    for (state, value) in [
        (D3DRS_ALPHABLENDENABLE, 1),
        (D3DRS_SRCBLEND, D3DBLEND_ONE),
        (D3DRS_DESTBLEND, D3DBLEND_ONE),
        (D3DRS_BLENDOP, D3DBLENDOP_MAX),
    ] {
        assert_eq!(
            call!(IDirect3DDevice8Vtbl, device, set_render_state, state, value),
            D3D_OK
        );
    }

    // Vertices 0 to 3 and 8 to 11 are red, 4 to 7 green. `ib_a` at base 4
    // and `ib_b` at base 0 both reach the green ones.
    let mut vertices = Vec::new();
    for color in [RED, GREEN, RED] {
        clip_quad(&mut vertices, color);
    }
    let vb = filled_buffer(device, &vertices, false);
    let index_bytes = |first: u16| -> Vec<u8> {
        [0, 1, 2, 2, 1, 3]
            .iter()
            .flat_map(|i: &u16| (first + i).to_le_bytes())
            .collect()
    };
    let ib_a = filled_buffer(device, &index_bytes(0), true);
    let ib_b = filled_buffer(device, &index_bytes(4), true);

    // Shader A adds `c0` and shader B `c1`; each declaration makes its own
    // shader's constant zero and the other one red.
    let zero = [0, 0, 0, 0];
    let red = [ONE, 0, 0, 0];
    let shader_a = vertex_shader(
        device,
        &constant_declaration(zero, red),
        &add_constant_program(0),
    );
    let shader_b = vertex_shader(
        device,
        &constant_declaration(red, zero),
        &add_constant_program(1),
    );

    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, set_stream_source, 0, vb, 20),
        D3D_OK
    );
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, set_indices, ib_a, 4),
        D3D_OK
    );
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, set_vertex_shader, shader_a),
        D3D_OK
    );

    let stop = AtomicBool::new(false);
    // Raw pointers are not `Send`; the switching thread takes the addresses.
    let device_at = device.expose_provenance();
    let pairs = [(ib_b, 0, shader_b), (ib_a, 4, shader_a)]
        .map(|(ib, base, shader)| (ib.expose_provenance(), base, shader));
    std::thread::scope(|scope| {
        let switcher = spawn_scoped(scope, || {
            let device = core::ptr::with_exposed_provenance_mut::<c_void>(device_at);
            let mut calls = 0_u32;
            while !stop.load(Ordering::Acquire) {
                for (ib_at, base, shader) in pairs {
                    let ib = core::ptr::with_exposed_provenance_mut::<c_void>(ib_at);
                    let hr = call!(IDirect3DDevice8Vtbl, device, set_indices, ib, base);
                    assert_eq!(hr, D3D_OK, "SetIndices on the switching thread");
                    let hr = call!(IDirect3DDevice8Vtbl, device, set_vertex_shader, shader);
                    assert_eq!(hr, D3D_OK, "SetVertexShader on the switching thread");
                    calls += 2;
                }
            }
            calls
        });

        for frame in 0..100 {
            d.clear(0);
            assert_eq!(call!(IDirect3DDevice8Vtbl, device, begin_scene), D3D_OK);
            for draw in 0..50 {
                let hr = call!(
                    IDirect3DDevice8Vtbl,
                    device,
                    draw_indexed_primitive,
                    D3DPT_TRIANGLELIST,
                    0,
                    8,
                    0,
                    2
                );
                assert_eq!(hr, D3D_OK, "DrawIndexedPrimitive {draw}, frame {frame}");
            }
            assert_eq!(call!(IDirect3DDevice8Vtbl, device, end_scene), D3D_OK);
            assert_eq!(
                d.pixel(32, 32),
                0x0000_FF00,
                "frame {frame}: a draw saw a switch half done"
            );
        }
        stop.store(true, Ordering::Release);
        let calls = switcher.join().expect("the switching thread panicked");
        assert!(calls > 0, "the switching thread made no calls");
    });

    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            set_vertex_shader,
            D3DFVF_XYZRHW | D3DFVF_DIFFUSE
        ),
        D3D_OK
    );
    for handle in [shader_a, shader_b] {
        assert_eq!(
            call!(IDirect3DDevice8Vtbl, device, delete_vertex_shader, handle),
            D3D_OK
        );
    }
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            set_indices,
            core::ptr::null_mut(),
            0
        ),
        D3D_OK
    );
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            set_stream_source,
            0,
            core::ptr::null_mut(),
            0
        ),
        D3D_OK
    );
    assert_eq!(release!(ib_a), 0);
    assert_eq!(release!(ib_b), 0);
    assert_eq!(release!(vb), 0);
    d.finish();
}

/// A D3D8 device leaves no line naming the call it ends in.
///
/// `d3d8.dll` holds the D3D9 device's lock around its own release of it, so
/// the line would name the frontend's entry and not the application's call:
/// at the device's last release, and at that of the texture that outlived it.
#[test]
fn d3d8_device_does_not_name_the_call_it_ends_in() {
    const CHILD: &str = "d3d8-release-outside.exe";
    if !running_as(CHILD) {
        run_in_private_log_child(CHILD, "warn,mtld3d::d3d9=info");
        return;
    }
    let flags = D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED;
    Device8::with_flags(flags).finish();
    let held = Device8::with_flags(flags);
    let texture = held.managed_texture();
    assert_eq!(release!(held.device), 1, "the texture holds its device");
    assert_eq!(release!(texture), 0, "the texture's last reference");
    held.finish_ended();
    // The third device's line is in the log after everything the first two left.
    let last = Device8::with_flags(flags);
    await_logged_lines("CreateDevice succeeded", 3);
    let reported = logged_lines("the device ends in the call");
    assert!(reported.is_empty(), "{reported:?}");
    last.finish();
}

/// The paths that re-enter the lock from inside a D3D8 entry point do not deadlock.
///
/// `SetTexture` takes the D3D9 texture's `AddRef` from inside the device's
/// entry point, a state block's `Apply` goes through the setters, `Reset`
/// reapplies D3D8's defaults and asks the D3D9 device why a refusal came,
/// `DeleteVertexShader` of the shader set runs `SetVertexShader`, and
/// `GetDevice` on a child hands back a reference whose release re-enters the
/// device. Each holds the lock twice on one thread; a lock that is not
/// reentrant wedges here and the runner's timeout fails the test. A managed
/// texture is then called after the application's last device release,
/// through the lock its own D3D9 object carries, and its own last release
/// destroys the device from inside its entry point.
#[test]
fn d3d8_multithreaded_device_reenters_its_lock_on_one_thread() {
    let d = Device8::with_flags(D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED);
    let device = d.device;
    let mut texture: *mut c_void = core::ptr::null_mut();
    let hr = call!(
        IDirect3DDevice8Vtbl,
        device,
        create_texture,
        8,
        8,
        1,
        0,
        D3DFMT_X8R8G8B8,
        D3DPOOL_MANAGED,
        &raw mut texture
    );
    assert_eq!(hr, D3D_OK, "CreateTexture");
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, set_texture, 0, texture),
        D3D_OK,
        "SetTexture"
    );

    let mut block = 0;
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            create_state_block,
            D3DSBT_ALL,
            &raw mut block
        ),
        D3D_OK
    );
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, capture_state_block, block),
        D3D_OK
    );
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, apply_state_block, block),
        D3D_OK
    );
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, delete_state_block, block),
        D3D_OK
    );
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            set_texture,
            0,
            core::ptr::null_mut()
        ),
        D3D_OK
    );

    let handle = vertex_shader(device, &DECLARATION, &VS_PASS[..VS_PASS.len() - 1]);
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, set_vertex_shader, handle),
        D3D_OK
    );
    assert_eq!(
        call!(IDirect3DDevice8Vtbl, device, delete_vertex_shader, handle),
        D3D_OK,
        "DeleteVertexShader of the shader set"
    );

    // A held default-pool buffer refuses the Reset; the device's private
    // interface says why from inside the D3D8 call.
    let vb = {
        let mut vb: *mut c_void = core::ptr::null_mut();
        let hr = call!(
            IDirect3DDevice8Vtbl,
            device,
            create_vertex_buffer,
            64,
            D3DUSAGE_WRITEONLY,
            0,
            D3DPOOL_DEFAULT,
            &raw mut vb
        );
        assert_eq!(hr, D3D_OK, "CreateVertexBuffer");
        vb
    };
    let mut held = core::ptr::null_mut();
    assert_eq!(
        call!(IDirect3DBuffer8Vtbl, vb, resource.get_device, &raw mut held),
        D3D_OK,
        "GetDevice"
    );
    assert_eq!(held, device, "GetDevice hands back the device");
    release!(held);
    let mut params = windowed_params(d.window);
    let hr = call!(IDirect3DDevice8Vtbl, device, reset, &raw mut params);
    assert_eq!(
        hr, D3DERR_DEVICELOST,
        "Reset with a default-pool buffer held"
    );
    assert_eq!(release!(vb), 0);
    let mut params = windowed_params(d.window);
    let hr = call!(IDirect3DDevice8Vtbl, device, reset, &raw mut params);
    assert_eq!(hr, D3D_OK, "same-size Reset");

    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            set_vertex_shader,
            D3DFVF_XYZRHW | D3DFVF_DIFFUSE
        ),
        D3D_OK
    );
    assert_eq!(
        call!(
            IDirect3DDevice8Vtbl,
            device,
            set_render_state,
            D3DRS_CULLMODE,
            D3DCULL_NONE
        ),
        D3D_OK
    );
    d.clear(0);
    d.draw_up(D3DPT_TRIANGLESTRIP, 2, &full_quad(0x0000_FF00), 20);
    assert_eq!(
        d.pixel(32, 32),
        0x0000_FF00,
        "the device renders after every re-entrant path"
    );

    assert_eq!(
        release!(d.device),
        1,
        "the managed texture holds the device"
    );
    assert_eq!(
        call!(IDirect3DTexture8Vtbl, texture, base.get_level_count),
        1,
        "the texture answers after the application's last device release"
    );
    assert_eq!(release!(texture), 0);
    assert_eq!(release!(d.d3d), 0);
    destroy_window(d.window);
}
