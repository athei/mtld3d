//! Drive the native `libd3d9.dylib` through its two factories in a hidden `NSWindow`.
//!
//! The library is loaded from the path given as the first argument, and the
//! layer logs into the directory given as the second, which the checks read.
//! The window is never ordered front, and `debug.presentOccluded` has the
//! presenter acquire a drawable for it anyway; each `Present` waits for the
//! layer's line saying it did.
//!
//! Each check prints one `PASS` or `FAIL` line, and the exit status is the
//! number of failures. The checks run on the main thread, which `AppKit`
//! needs. One device is created on another thread while the main thread runs
//! its run loop, which is how a host serves the layer's synchronous
//! main-thread hop, and one sets and shows a cursor and presents from another
//! thread after a resize while the main thread runs nothing. The cursor
//! checks run the main thread's loop until the cursor change they wait for
//! has reached the view.

use core::ffi::{CStr, c_void};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use libloading::Library;
use mtld3d_types::{
    D3D_OK, D3DCLEAR_TARGET, D3DCREATE_HARDWARE_VERTEXPROCESSING, D3DCREATE_MULTITHREADED,
    D3DCULL_NONE, D3DDEVTYPE_HAL, D3DERR_INVALIDCALL, D3DERR_NOTAVAILABLE, D3DFMT_A8R8G8B8,
    D3DFMT_X8R8G8B8, D3DFVF_DIFFUSE, D3DFVF_XYZRHW, D3DLOCK_READONLY, D3DLOCKED_RECT,
    D3DPOOL_DEFAULT, D3DPOOL_SCRATCH, D3DPOOL_SYSTEMMEM, D3DPRESENT_INTERVAL_IMMEDIATE,
    D3DPRESENT_PARAMETERS, D3DPT_TRIANGLELIST, D3DRS_CULLMODE, D3DRS_LIGHTING, D3DSDK_VERSION,
    D3DSURFACE_DESC, D3DSWAPEFFECT_DISCARD, IDirect3D9ExVtbl, IDirect3D9Vtbl, IDirect3DDevice9Vtbl,
    IDirect3DSurface9Vtbl, IUNKNOWN_RELEASE_SLOT,
};
use objc2::{
    AnyThread, MainThreadMarker, MainThreadOnly, Message, define_class, extern_class,
    extern_methods,
    rc::{Retained, autoreleasepool},
    runtime::{AnyObject, NSObject},
};
use objc2_app_kit::{
    NSApplication, NSBackingStoreType, NSBitmapImageRep, NSCursor, NSEvent, NSTrackingArea,
    NSTrackingAreaOptions, NSView, NSWindow, NSWindowStyleMask,
};
use objc2_core_foundation::{CFRunLoop, CGPoint, CGRect, CGSize, kCFRunLoopDefaultMode};

/// The configuration the checks run under, over any the caller set.
const CONFIG: &str = "shaderCache.enable=false;shader.asyncCompile=false;color.hdr.enable=false;\
                      debug.mainThreadChecker=true;debug.presentOccluded=true";

/// The window's first content size, in points.
const FIRST_SIZE: (f64, f64) = (320.0, 240.0);
/// The content size the resize check moves the window to, in points.
const RESIZED: (f64, f64) = (400.0, 300.0);
/// The back-buffer size the `Reset` after a resize asks for, in pixels.
const RESET_SIZE: (u32, u32) = (256, 128);
/// The back-buffer size the later explicit `Reset` asks for, which the device does not have yet.
const SECOND_RESET_SIZE: (u32, u32) = (192, 96);
/// The size the test views' resizes end at, in points.
const GROWN_SIZE: CGSize = CGSize {
    width: 350.0,
    height: 260.0,
};
/// The colour the clear writes, as an X8R8G8B8 texel.
const CLEAR_COLOR: u32 = 0x00FF_0000;
/// The colour the triangle is drawn in, as an X8R8G8B8 texel.
const TRIANGLE_COLOR: u32 = 0x0000_FF00;
/// A value of the form of a D3DKMT global handle; no resource is behind it.
const SHARED_HANDLE: usize = 0x4000_0002;
/// A value of another form, which is no such handle.
const NO_SHARED_HANDLE: usize = 0x10;
/// How long a device made on another thread may take before the run is called hung.
const WORKER_TIMEOUT: Duration = Duration::from_secs(60);
/// The log filter under which the presenter logs one line per drawable it acquires.
const DRAWABLE_LOG_FILTER: &str = "warn,mtld3d::unix=info,mtld3d::unix::present=debug";
/// How long the drawable line of one `Present` may take to reach the log.
///
/// The layer allows `nextDrawable` to time out after one second; the rest is
/// slack for a slow runner.
const DRAWABLE_WAIT: Duration = Duration::from_secs(11);
/// The class of the cursor that owns the tracking area the layer claims a metal subview with.
const VIEW_CURSOR_CLASS: &CStr = c"Mtld3dViewCursor";
/// The cursor bitmap's size in pixels, which the cursor keeps in points.
const CURSOR_SIZE: u32 = 32;
/// The cursor bitmap's hotspot, in its pixels.
const CURSOR_HOTSPOT: (u32, u32) = (5, 7);
/// The first cursor bitmap's texel: alpha 0x80 over red 0xFF, green 0x40 and blue 0x20.
const CURSOR_ARGB: u32 = 0x80FF_4020;
/// [`CURSOR_ARGB`] as the cursor's bytes: RGBA, each colour times 0x80 / 0xFF, rounded.
const CURSOR_RGBA: [u8; 4] = [0x80, 0x20, 0x10, 0x80];
/// The second cursor bitmap's texel, opaque, so its content differs from the first's.
const SECOND_CURSOR_ARGB: u32 = 0xFF20_C040;
/// [`SECOND_CURSOR_ARGB`] as the cursor's bytes: opaque, so the colours stay as they are.
const SECOND_CURSOR_RGBA: [u8; 4] = [0x20, 0xC0, 0x40, 0xFF];
/// How long the main thread runs its loop before a check that nothing changed.
const CURSOR_SETTLE: Duration = Duration::from_millis(200);
/// How long the main thread runs its loop at most for a cursor change to arrive.
const CURSOR_WAIT: Duration = Duration::from_secs(5);

/// The two factories the dylib exports.
struct Factories {
    create9: unsafe extern "system" fn(u32) -> *mut c_void,
    create9_ex: unsafe extern "system" fn(u32, *mut *mut c_void) -> i32,
}

/// A pre-transformed, coloured vertex (`D3DFVF_XYZRHW | D3DFVF_DIFFUSE`).
#[repr(C)]
struct RhwVertex {
    x: f32,
    y: f32,
    z: f32,
    rhw: f32,
    color: u32,
}

define_class!(
    /// A view that takes [`GROWN_SIZE`] when the layer adds its subview.
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "Mtld3dAttachResizedView"]
    struct AttachResizedView;

    impl AttachResizedView {
        #[unsafe(method(didAddSubview:))]
        fn did_add_subview(&self, _subview: &NSView) {
            self.setFrameSize(GROWN_SIZE);
        }
    }
);

impl AttachResizedView {
    extern_methods!(
        #[unsafe(method(new))]
        #[unsafe(method_family = new)]
        fn new(mtm: MainThreadMarker) -> Retained<Self>;
    );
}

define_class!(
    /// A view that gives its superview [`GROWN_SIZE`] when its size in pixels is read.
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "Mtld3dSizeReadView"]
    struct SizeReadView;

    impl SizeReadView {
        #[unsafe(method(convertRectToBacking:))]
        fn convert_rect_to_backing(&self, rect: CGRect) -> CGRect {
            // SAFETY: the checks run on the main thread and change the hierarchy nowhere else.
            if let Some(superview) = unsafe { self.superview() } {
                superview.setFrameSize(GROWN_SIZE);
            }
            let scale = self.window().map_or(1.0, |window| window.backingScaleFactor());
            CGRect {
                origin: CGPoint {
                    x: rect.origin.x * scale,
                    y: rect.origin.y * scale,
                },
                size: CGSize {
                    width: rect.size.width * scale,
                    height: rect.size.height * scale,
                },
            }
        }
    }
);

impl SizeReadView {
    extern_methods!(
        #[unsafe(method(new))]
        #[unsafe(method_family = new)]
        fn new(mtm: MainThreadMarker) -> Retained<Self>;
    );
}

extern_class!(
    /// The layer's cursor, which owns the tracking area it claims a metal subview with.
    ///
    /// Registered by the layer the first time it builds one, so it is only
    /// named once an area it owns was found by [`VIEW_CURSOR_CLASS`].
    #[unsafe(super(NSCursor, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "Mtld3dViewCursor"]
    struct ViewCursor;
);

impl ViewCursor {
    extern_methods!(
        /// What `AppKit` sends the owner when the pointer enters the area.
        #[unsafe(method(cursorUpdate:))]
        fn cursor_update(&self, event: Option<&NSEvent>);
    );
}

/// The checks' tally, and the log they read the drawable lines from.
struct Run {
    failures: i32,
    log: PathBuf,
    /// The view the devices present into, unless a check names another.
    view: usize,
    /// The drawable lines counted so far, per view.
    acquired: Vec<(usize, usize)>,
}

impl Run {
    /// Wait for the drawable line of the `Present` just made into the main view.
    fn presents_acquired(&mut self, name: &str) {
        self.presents_acquired_on(self.view, name);
    }

    /// Wait for one more drawable line on `view` than the last check counted.
    ///
    /// Every `Present` the checks make is followed by one of these, so each
    /// counts its own drawable.
    fn presents_acquired_on(&mut self, view: usize, name: &str) {
        let slot = self
            .acquired
            .iter()
            .position(|&(v, _)| v == view)
            .unwrap_or_else(|| {
                self.acquired.push((view, 0));
                self.acquired.len() - 1
            });
        let expected = self.acquired[slot].1 + 1;
        let needle = format!("drawable acquired on window {view:#x} for");
        let deadline = Instant::now() + DRAWABLE_WAIT;
        let mut acquired = logged_lines(&self.log, &needle);
        while acquired < expected && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
            acquired = logged_lines(&self.log, &needle);
        }
        self.acquired[slot].1 = acquired;
        self.check(
            &format!("{name} acquires a drawable"),
            acquired == expected,
            &format!("{acquired} drawable line(s) on view {view:#x}, {expected} expected"),
        );
    }

    fn check(&mut self, name: &str, ok: bool, detail: &str) {
        if ok {
            println!("PASS {name}");
        } else {
            println!("FAIL {name}: {detail}");
            self.failures += 1;
        }
    }
}

/// A COM object's vtable.
///
/// # Safety
///
/// `p` is a live COM object whose vtable has the layout of `T`.
unsafe fn vtbl<T>(p: *mut c_void) -> &'static T {
    // SAFETY: per the contract, the first field of `p` points at a static `T`.
    let table = unsafe { *p.cast::<*const T>() };
    // SAFETY: per the contract, the vtable is static.
    unsafe { &*table }
}

/// Release one COM reference.
///
/// # Safety
///
/// `p` is null or a live COM object the caller holds a reference on, which it
/// does not use afterwards.
unsafe fn release(p: *mut c_void) {
    if p.is_null() {
        return;
    }
    // SAFETY: per the contract, the first field of `p` points at its vtable.
    let table = unsafe { *p.cast::<*const unsafe extern "system" fn(*mut c_void) -> u32>() };
    // SAFETY: every COM vtable has at least the three slots of `IUnknown`.
    let slot = unsafe { table.add(IUNKNOWN_RELEASE_SLOT) };
    // SAFETY: the slot holds `Release`, whose signature this is.
    let release = unsafe { *slot };
    // SAFETY: per the contract, the caller holds the reference this gives back.
    unsafe { release(p) };
}

/// Windowed (`windowed` 1) or fullscreen present parameters on `view`.
const fn present_params(view: usize, size: (u32, u32), windowed: u32) -> D3DPRESENT_PARAMETERS {
    D3DPRESENT_PARAMETERS {
        back_buffer_width: size.0,
        back_buffer_height: size.1,
        back_buffer_format: D3DFMT_X8R8G8B8,
        back_buffer_count: 1,
        multi_sample_type: 0,
        multi_sample_quality: 0,
        swap_effect: D3DSWAPEFFECT_DISCARD,
        device_window: view,
        windowed,
        enable_auto_depth_stencil: 0,
        auto_depth_stencil_format: 0,
        flags: 0,
        full_screen_refresh_rate_in_hz: 0,
        presentation_interval: D3DPRESENT_INTERVAL_IMMEDIATE,
    }
}

/// `IDirect3D9::CreateDevice` on `view`; the device or the failing `HRESULT`.
fn create_device(d3d: usize, view: usize, pp: &mut D3DPRESENT_PARAMETERS) -> Result<usize, i32> {
    create_device_with(d3d, view, pp, 0)
}

/// `IDirect3D9::CreateDevice` on `view` with `flags` added to hardware vertex processing.
fn create_device_with(
    d3d: usize,
    view: usize,
    pp: &mut D3DPRESENT_PARAMETERS,
    flags: u32,
) -> Result<usize, i32> {
    let d3d = d3d as *mut c_void;
    // SAFETY: `d3d` is a live `IDirect3D9`.
    let table = unsafe { vtbl::<IDirect3D9Vtbl>(d3d) };
    let mut device = core::ptr::null_mut();
    // SAFETY: the arguments follow `CreateDevice`'s contract; `pp` and `device` are live.
    let hr = unsafe {
        (table.create_device)(
            d3d,
            0,
            D3DDEVTYPE_HAL,
            view as *mut c_void,
            D3DCREATE_HARDWARE_VERTEXPROCESSING | flags,
            (&raw mut *pp).cast::<c_void>(),
            &raw mut device,
        )
    };
    if hr == D3D_OK && !device.is_null() {
        Ok(device as usize)
    } else {
        Err(hr)
    }
}

/// `IDirect3D9Ex::CreateDeviceEx` on `view`, windowed; the device or the failing `HRESULT`.
fn create_device_ex(
    d3d_ex: usize,
    view: usize,
    pp: &mut D3DPRESENT_PARAMETERS,
) -> Result<usize, i32> {
    let d3d_ex = d3d_ex as *mut c_void;
    // SAFETY: `d3d_ex` is a live `IDirect3D9Ex`.
    let table = unsafe { vtbl::<IDirect3D9ExVtbl>(d3d_ex) };
    let mut device = core::ptr::null_mut();
    // SAFETY: the arguments follow `CreateDeviceEx`'s contract; a windowed
    // device takes no display mode, and `pp` and `device` are live.
    let hr = unsafe {
        (table.create_device_ex)(
            d3d_ex,
            0,
            D3DDEVTYPE_HAL,
            view as *mut c_void,
            D3DCREATE_HARDWARE_VERTEXPROCESSING,
            (&raw mut *pp).cast::<c_void>(),
            core::ptr::null_mut(),
            &raw mut device,
        )
    };
    if hr == D3D_OK && !device.is_null() {
        Ok(device as usize)
    } else {
        Err(hr)
    }
}

/// A live `IDirect3DDevice9` and the calls the checks make on it.
struct Device {
    ptr: *mut c_void,
}

impl Device {
    fn table(&self) -> &'static IDirect3DDevice9Vtbl {
        // SAFETY: `ptr` is a live device until `drop`.
        unsafe { vtbl::<IDirect3DDevice9Vtbl>(self.ptr) }
    }

    fn clear(&self, color: u32) -> i32 {
        // SAFETY: a full-target clear; no rects.
        unsafe {
            (self.table().clear)(
                self.ptr,
                0,
                core::ptr::null(),
                D3DCLEAR_TARGET,
                color,
                1.0,
                0,
            )
        }
    }

    /// The top-left half of a `width`x`height` target as one triangle, in `TRIANGLE_COLOR`.
    fn draw_triangle(&self, width: u32, height: u32) -> i32 {
        let (w, h) = (f32_of(width), f32_of(height));
        let vertex = |x, y| RhwVertex {
            x,
            y,
            z: 0.5,
            rhw: 1.0,
            color: 0xFF00_0000 | TRIANGLE_COLOR,
        };
        let vertices = [vertex(0.0, 0.0), vertex(w, 0.0), vertex(0.0, h)];
        let table = self.table();
        // SAFETY: plain state setters on a live device.
        unsafe {
            (table.set_render_state)(self.ptr, D3DRS_CULLMODE, D3DCULL_NONE);
        }
        // SAFETY: as above.
        unsafe { (table.set_render_state)(self.ptr, D3DRS_LIGHTING, 0) };
        // SAFETY: as above.
        unsafe { (table.set_fvf)(self.ptr, D3DFVF_XYZRHW | D3DFVF_DIFFUSE) };
        // SAFETY: a scene bracket on a live device.
        unsafe { (table.begin_scene)(self.ptr) };
        // SAFETY: `vertices` holds one triangle of `RhwVertex`, the stride passed.
        let hr = unsafe {
            (table.draw_primitive_up)(
                self.ptr,
                D3DPT_TRIANGLELIST,
                1,
                vertices.as_ptr().cast::<c_void>(),
                u32::try_from(size_of::<RhwVertex>()).expect("a vertex is 20 bytes"),
            )
        };
        // SAFETY: closes the bracket opened above.
        unsafe { (table.end_scene)(self.ptr) };
        hr
    }

    fn present(&self) -> i32 {
        // SAFETY: a whole-surface present into the device window.
        unsafe {
            (self.table().present)(
                self.ptr,
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null_mut(),
                core::ptr::null(),
            )
        }
    }

    fn reset(&self, pp: &mut D3DPRESENT_PARAMETERS) -> i32 {
        // SAFETY: `pp` is a live, writable `D3DPRESENT_PARAMETERS`.
        unsafe { (self.table().reset)(self.ptr, (&raw mut *pp).cast::<c_void>()) }
    }

    fn create_additional_swap_chain(&self, pp: &mut D3DPRESENT_PARAMETERS) -> i32 {
        let mut chain = core::ptr::null_mut();
        // SAFETY: `pp` is a live, writable `D3DPRESENT_PARAMETERS`; `chain` a live out slot.
        let hr = unsafe {
            (self.table().create_additional_swap_chain)(
                self.ptr,
                (&raw mut *pp).cast::<c_void>(),
                &raw mut chain,
            )
        };
        // SAFETY: null, or the chain the call above made.
        unsafe { release(chain) };
        hr
    }

    fn show_cursor(&self, show: bool) -> i32 {
        // SAFETY: a plain call on a live device.
        unsafe { (self.table().show_cursor)(self.ptr, i32::from(show)) }
    }

    fn back_buffer(&self) -> Option<Surface> {
        let mut surface = core::ptr::null_mut();
        // SAFETY: swap chain 0, back buffer 0, type 0
        // (`D3DBACKBUFFER_TYPE_MONO`); `surface` is a live out slot.
        let hr = unsafe { (self.table().get_back_buffer)(self.ptr, 0, 0, 0, &raw mut surface) };
        (hr == D3D_OK && !surface.is_null()).then_some(Surface { ptr: surface })
    }

    fn offscreen(&self, size: (u32, u32), format: u32, pool: u32) -> Option<Surface> {
        let mut surface = core::ptr::null_mut();
        // SAFETY: a plain create; `surface` is a live out slot, no shared handle.
        let hr = unsafe {
            (self.table().create_offscreen_plain_surface)(
                self.ptr,
                size.0,
                size.1,
                format,
                pool,
                &raw mut surface,
                core::ptr::null_mut(),
            )
        };
        (hr == D3D_OK && !surface.is_null()).then_some(Surface { ptr: surface })
    }

    /// `CreateTexture` of a 64x64 default-pool A8R8G8B8 level, opening the shared `handle`.
    fn open_shared_texture(&self, mut handle: usize) -> i32 {
        let mut texture = core::ptr::null_mut();
        // SAFETY: a plain create; `texture` and `handle` are live slots.
        let hr = unsafe {
            (self.table().create_texture)(
                self.ptr,
                64,
                64,
                1,
                0,
                D3DFMT_A8R8G8B8,
                D3DPOOL_DEFAULT,
                &raw mut texture,
                (&raw mut handle).cast::<c_void>(),
            )
        };
        // SAFETY: null, or the texture the call above made.
        unsafe { release(texture) };
        hr
    }

    /// The back buffer's texel at (`x`, `y`), read back through `GetRenderTargetData`.
    fn read_back(&self, x: u32, y: u32) -> Option<u32> {
        let back = self.back_buffer()?;
        let (width, height) = back.size()?;
        let copy = self.offscreen((width, height), D3DFMT_X8R8G8B8, D3DPOOL_SYSTEMMEM)?;
        // SAFETY: both surfaces are live and of one size and format.
        let hr = unsafe { (self.table().get_render_target_data)(self.ptr, back.ptr, copy.ptr) };
        if hr != D3D_OK {
            return None;
        }
        copy.texel(x, y)
    }

    /// `SetCursorProperties` with `bitmap` and its hotspot at [`CURSOR_HOTSPOT`].
    fn set_cursor_properties(&self, bitmap: &Surface) -> i32 {
        let (x, y) = CURSOR_HOTSPOT;
        // SAFETY: `bitmap` is a live A8R8G8B8 surface.
        unsafe { (self.table().set_cursor_properties)(self.ptr, x, y, bitmap.ptr) }
    }

    /// A [`CURSOR_SIZE`] square A8R8G8B8 bitmap with every texel `argb`.
    fn cursor_bitmap(&self, argb: u32) -> Option<Surface> {
        let bitmap =
            self.offscreen((CURSOR_SIZE, CURSOR_SIZE), D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH)?;
        bitmap.fill(argb).then_some(bitmap)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: `ptr` is live and its reference is this value's.
        unsafe { release(self.ptr) };
    }
}

/// A live `IDirect3DSurface9`.
struct Surface {
    ptr: *mut c_void,
}

impl Surface {
    fn table(&self) -> &'static IDirect3DSurface9Vtbl {
        // SAFETY: `ptr` is a live surface until `drop`.
        unsafe { vtbl::<IDirect3DSurface9Vtbl>(self.ptr) }
    }

    fn size(&self) -> Option<(u32, u32)> {
        let mut desc = D3DSURFACE_DESC {
            format: 0,
            resource_type: 0,
            usage: 0,
            pool: 0,
            multi_sample_type: 0,
            multi_sample_quality: 0,
            width: 0,
            height: 0,
        };
        // SAFETY: `desc` is a live out struct.
        let hr = unsafe { (self.table().get_desc)(self.ptr, &raw mut desc) };
        (hr == D3D_OK).then_some((desc.width, desc.height))
    }

    fn texel(&self, x: u32, y: u32) -> Option<u32> {
        let (width, height) = self.size()?;
        if x >= width || y >= height {
            return None;
        }
        let mut locked = D3DLOCKED_RECT {
            pitch: 0,
            bits: core::ptr::null_mut(),
        };
        // SAFETY: a read-only lock of the whole surface into a live out struct.
        let hr = unsafe {
            (self.table().lock_rect)(
                self.ptr,
                &raw mut locked,
                core::ptr::null(),
                D3DLOCK_READONLY,
            )
        };
        if hr != D3D_OK || locked.bits.is_null() {
            return None;
        }
        let pitch = usize::try_from(locked.pitch).ok()?;
        let offset = usize::try_from(y).ok()? * pitch + usize::try_from(x).ok()? * 4;
        // SAFETY: the lock maps the whole surface, and (`x`, `y`) lies inside it.
        let at = unsafe { locked.bits.cast::<u8>().add(offset) };
        // SAFETY: `at` names four readable bytes of the locked texel; no alignment is assumed.
        let texel = unsafe { at.cast::<u32>().read_unaligned() };
        // SAFETY: pairs with the lock above.
        unsafe { (self.table().unlock_rect)(self.ptr) };
        Some(texel & 0x00FF_FFFF)
    }

    /// Write `argb` into every texel; `false` when the surface could not be locked.
    fn fill(&self, argb: u32) -> bool {
        let Some((width, height)) = self.size() else {
            return false;
        };
        let mut locked = D3DLOCKED_RECT {
            pitch: 0,
            bits: core::ptr::null_mut(),
        };
        // SAFETY: a writable lock of the whole surface into a live out struct.
        let hr =
            unsafe { (self.table().lock_rect)(self.ptr, &raw mut locked, core::ptr::null(), 0) };
        if hr != D3D_OK || locked.bits.is_null() {
            return false;
        }
        let pitch = usize::try_from(locked.pitch).unwrap_or(0);
        let row = usize::try_from(width).unwrap_or(0) * 4;
        let filled = pitch >= row;
        if filled {
            for y in 0..usize::try_from(height).unwrap_or(0) {
                for x in (0..row).step_by(4) {
                    // SAFETY: the lock maps `height` rows `pitch` bytes apart,
                    // each at least `row` bytes long, so the texel is inside it.
                    let at = unsafe { locked.bits.cast::<u8>().add(y * pitch + x) };
                    // SAFETY: `at` names four writable bytes of the locked
                    // texel; no alignment is assumed.
                    unsafe { at.cast::<u32>().write_unaligned(argb) };
                }
            }
        }
        // SAFETY: pairs with the lock above.
        unsafe { (self.table().unlock_rect)(self.ptr) };
        filled
    }

    fn get_dc(&self) -> i32 {
        let mut dc = core::ptr::null_mut();
        // SAFETY: `dc` is a live out slot.
        unsafe { (self.table().get_dc)(self.ptr, &raw mut dc) }
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        // SAFETY: `ptr` is live and its reference is this value's.
        unsafe { release(self.ptr) };
    }
}

fn main() {
    let mtm = MainThreadMarker::new().expect("the checks run on the main thread");
    let (Some(path), Some(log_dir)) = (std::env::args_os().nth(1), std::env::args_os().nth(2))
    else {
        eprintln!("usage: native-d3d9-test <path to libd3d9.dylib> <log directory>");
        std::process::exit(2);
    };
    let log_dir = PathBuf::from(log_dir);
    if !log_dir.is_absolute() {
        eprintln!("the log directory {} is not absolute", log_dir.display());
        std::process::exit(2);
    }
    set_config(&log_dir);
    // SAFETY: the library is the layer's own build; loading it runs no
    // initialiser that needs more than the process it is loaded into.
    let library = match unsafe { Library::new(&path) } {
        Ok(library) => library,
        Err(e) => {
            eprintln!("cannot load {}: {e}", path.display());
            std::process::exit(2);
        }
    };
    // SAFETY: both exports have these signatures in the native build.
    let create9 = unsafe { library.get(b"Direct3DCreate9\0") }.map(|s| *s);
    // SAFETY: as above.
    let create9_ex = unsafe { library.get(b"Direct3DCreate9Ex\0") }.map(|s| *s);
    let (Ok(create9), Ok(create9_ex)) = (create9, create9_ex) else {
        eprintln!("{} does not export both factories", path.display());
        std::process::exit(2);
    };
    // `AppKit` needs its shared application before a window is made.
    let _app = NSApplication::sharedApplication(mtm);
    let (window, view) = hidden_window(mtm);
    let view_addr = Retained::as_ptr(&view) as usize;
    let log = log_dir.join(format!("native-d3d9-test-{}.log", std::process::id()));
    // A file of an earlier process with this id would hold lines that are not this run's.
    if let Err(e) = std::fs::remove_file(&log)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        eprintln!("cannot remove {}: {e}", log.display());
        std::process::exit(2);
    }
    let mut run = Run {
        failures: 0,
        log,
        view: view_addr,
        acquired: Vec::new(),
    };
    let factories = Factories {
        create9,
        create9_ex,
    };
    run_checks(&mut run, &factories, &window, &view, view_addr);
    drop(view);
    drop(window);
    // `library` stays loaded: the layer's observers live until the process exits.
    println!("{} failed", run.failures);
    std::process::exit(run.failures);
}

/// Put the checks' entries after whatever `MTLD3D_CONFIG` the caller set, and log the drawables.
///
/// The checks' entries and `log_dir`, where the layer logs, go after the
/// caller's entries, as the drawable filter goes after the caller's
/// `RUST_LOG`: a later entry wins, and the checks need theirs.
fn set_config(log_dir: &Path) {
    let mut value = std::env::var_os("MTLD3D_CONFIG").unwrap_or_default();
    if !value.is_empty() {
        value.push(";");
    }
    value.push(CONFIG);
    value.push(";log.dir=");
    value.push(log_dir);
    let mut filter = std::env::var_os("RUST_LOG").unwrap_or_default();
    if !filter.is_empty() {
        filter.push(",");
    }
    filter.push(DRAWABLE_LOG_FILTER);
    // SAFETY: no other thread exists yet, so nothing reads the environment meanwhile.
    unsafe { std::env::set_var("MTLD3D_CONFIG", value) };
    // SAFETY: as above.
    unsafe { std::env::set_var("RUST_LOG", filter) };
}

/// The number of lines of the log at `path` that contain `needle`; none while it does not exist.
fn logged_lines(path: &Path, needle: &str) -> usize {
    std::fs::read_to_string(path).map_or(0, |text| {
        text.lines().filter(|line| line.contains(needle)).count()
    })
}

/// A borderless `NSWindow` that is never ordered front, and its content view.
fn hidden_window(mtm: MainThreadMarker) -> (Retained<NSWindow>, Retained<NSView>) {
    let rect = CGRect {
        origin: CGPoint { x: 0.0, y: 0.0 },
        size: CGSize {
            width: FIRST_SIZE.0,
            height: FIRST_SIZE.1,
        },
    };
    // SAFETY: a plain designated initializer on a fresh allocation.
    let window = unsafe {
        NSWindow::initWithContentRect_styleMask_backing_defer(
            NSWindow::alloc(mtm),
            rect,
            NSWindowStyleMask::Borderless,
            NSBackingStoreType::Buffered,
            false,
        )
    };
    // SAFETY: the window is released by the `Retained` above, not on close.
    unsafe { window.setReleasedWhenClosed(false) };
    let view = NSView::initWithFrame(NSView::alloc(mtm), rect);
    window.setContentView(Some(&view));
    (window, view)
}

/// The view's size in backing pixels.
fn backing_size(view: &NSView) -> (u32, u32) {
    let backing = view.convertRectToBacking(view.bounds());
    (pixels(backing.size.width), pixels(backing.size.height))
}

fn run_checks(
    run: &mut Run,
    factories: &Factories,
    window: &NSWindow,
    view: &NSView,
    view_addr: usize,
) {
    // SAFETY: the export takes the SDK version and returns an interface or null.
    let d3d = unsafe { (factories.create9)(D3DSDK_VERSION) };
    run.check("Direct3DCreate9", !d3d.is_null(), "null interface");
    let mut d3d_ex = core::ptr::null_mut();
    // SAFETY: `d3d_ex` is a live out slot.
    let hr = unsafe { (factories.create9_ex)(D3DSDK_VERSION, &raw mut d3d_ex) };
    run.check(
        "Direct3DCreate9Ex",
        hr == D3D_OK && !d3d_ex.is_null(),
        &format!("hr={hr:#x}"),
    );
    if d3d.is_null() {
        return;
    }
    let d3d_addr = d3d as usize;

    let mut fullscreen = present_params(view_addr, (640, 480), 0);
    let hr = create_device(d3d_addr, view_addr, &mut fullscreen)
        .err()
        .unwrap_or(D3D_OK);
    run.check(
        "CreateDevice(Windowed = FALSE) is INVALIDCALL",
        hr == D3DERR_INVALIDCALL,
        &format!("hr={hr:#x}"),
    );
    let window_addr = core::ptr::from_ref(window) as usize;
    let mut on_window = present_params(window_addr, (0, 0), 1);
    let hr = create_device(d3d_addr, window_addr, &mut on_window)
        .err()
        .unwrap_or(D3D_OK);
    run.check(
        "CreateDevice on an NSWindow is INVALIDCALL",
        hr == D3DERR_INVALIDCALL,
        &format!("hr={hr:#x}"),
    );

    let mut pp = present_params(view_addr, (0, 0), 1);
    let device = match create_device(d3d_addr, view_addr, &mut pp) {
        Ok(device) => Device {
            ptr: device as *mut c_void,
        },
        Err(hr) => {
            run.check(
                "CreateDevice on the main thread",
                false,
                &format!("hr={hr:#x}"),
            );
            // SAFETY: the interface made above.
            unsafe { release(d3d) };
            // SAFETY: null, or the interface made above.
            unsafe { release(d3d_ex) };
            return;
        }
    };
    run.check("CreateDevice on the main thread", true, "");
    let expected = backing_size(view);
    let size = device.back_buffer().and_then(|b| b.size());
    run.check(
        "a zero-size request takes the view's size in pixels",
        size == Some(expected),
        &format!("back buffer {size:?}, view {expected:?}"),
    );
    render_checks(run, &device, expected);

    resize_checks(run, &device, window, view);
    reset_after_resize_check(run, &device, window, view_addr);
    zero_reset_after_resize_check(run, &device, window, view);

    // A second view in the window, which a Reset moves the device to. Reading
    // its size resizes the first, so that resize is pending after the read;
    // the later Resets move the device back.
    let other = SizeReadView::new(view.mtm());
    other.setFrameSize(view.bounds().size);
    view.addSubview(&other);
    window.setContentSize(CGSize {
        width: FIRST_SIZE.0,
        height: FIRST_SIZE.1,
    });
    let mut onto_other = present_params(core::ptr::from_ref(&*other) as usize, RESET_SIZE, 1);
    let reset = device.reset(&mut onto_other);
    let presented = device.present();
    let size = device.back_buffer().and_then(|b| b.size());
    run.check(
        "a Reset onto another view keeps its size over the old view's pending resize",
        reset == D3D_OK && presented == D3D_OK && size == Some(RESET_SIZE),
        &format!("reset={reset:#x}, present={presented:#x}, back buffer {size:?}"),
    );
    run.presents_acquired_on(
        core::ptr::from_ref(&*other) as usize,
        "the present on the other view",
    );
    let grown = view.frame().size;
    run.check(
        "the old view was resized while the Reset read the new one's size",
        (grown.width, grown.height) == (GROWN_SIZE.width, GROWN_SIZE.height),
        &format!("{grown:?}"),
    );
    view.setFrameSize(CGSize {
        width: FIRST_SIZE.0,
        height: FIRST_SIZE.1,
    });

    let mut chain_on_window = present_params(window_addr, (0, 0), 1);
    let hr = device.create_additional_swap_chain(&mut chain_on_window);
    run.check(
        "CreateAdditionalSwapChain on an NSWindow is INVALIDCALL",
        hr == D3DERR_INVALIDCALL,
        &format!("hr={hr:#x}"),
    );
    let mut reset_on_window = present_params(window_addr, (0, 0), 1);
    let hr = device.reset(&mut reset_on_window);
    run.check(
        "Reset onto an NSWindow is INVALIDCALL",
        hr == D3DERR_INVALIDCALL,
        &format!("hr={hr:#x}"),
    );

    let mut windowed_off = present_params(view_addr, (640, 480), 0);
    let hr = device.reset(&mut windowed_off);
    run.check(
        "Reset(Windowed = FALSE) is INVALIDCALL",
        hr == D3DERR_INVALIDCALL,
        &format!("hr={hr:#x}"),
    );
    let mut sized = present_params(view_addr, SECOND_RESET_SIZE, 1);
    let hr = device.reset(&mut sized);
    let size = device.back_buffer().and_then(|b| b.size());
    run.check(
        "Reset to an explicit size",
        hr == D3D_OK && size == Some(SECOND_RESET_SIZE),
        &format!("hr={hr:#x}, back buffer {size:?}"),
    );
    other.removeFromSuperview();
    render_checks(run, &device, SECOND_RESET_SIZE);

    tracking_area_owner_check(run);
    cursor_and_dc_checks(run, device, view);

    let mut again = present_params(view_addr, (0, 0), 1);
    match create_device(d3d_addr, view_addr, &mut again) {
        Ok(device) => {
            let device = Device {
                ptr: device as *mut c_void,
            };
            run.check("a device recreated on the same view", true, "");
            render_checks(run, &device, backing_size(view));
        }
        Err(hr) => run.check(
            "a device recreated on the same view",
            false,
            &format!("hr={hr:#x}"),
        ),
    }

    if !d3d_ex.is_null() {
        let mut pp = present_params(view_addr, (0, 0), 1);
        match create_device_ex(d3d_ex as usize, view_addr, &mut pp) {
            Ok(device) => {
                let device = Device {
                    ptr: device as *mut c_void,
                };
                run.check("CreateDeviceEx", true, "");
                render_checks(run, &device, backing_size(view));
                shared_texture_checks(run, &device);
                rejected_retarget_check(run, &device, window, view);
            }
            Err(hr) => run.check("CreateDeviceEx", false, &format!("hr={hr:#x}")),
        }
    }

    cursor_retarget_check(run, d3d_addr, view);
    resize_during_attach_checks(run, d3d_addr, view);
    worker_check(run, d3d_addr, view_addr);
    present_without_main_loop_check(run, d3d_addr, window, view);

    // SAFETY: the interface made above, whose devices are gone.
    unsafe { release(d3d) };
    // SAFETY: as above, or null.
    unsafe { release(d3d_ex) };
}

/// Clear, draw, read back and present on a back buffer of `size`.
fn render_checks(run: &mut Run, device: &Device, size: (u32, u32)) {
    let (width, height) = size;
    let hr = device.clear(0xFF00_0000 | CLEAR_COLOR);
    let corner = device.read_back(width - 1, height - 1);
    run.check(
        &format!("clear reads back at {width}x{height}"),
        hr == D3D_OK && corner == Some(CLEAR_COLOR),
        &format!("hr={hr:#x}, texel {corner:x?}"),
    );
    let hr = device.draw_triangle(width, height);
    let inside = device.read_back(width / 4, height / 4);
    let outside = device.read_back(width - 1, height - 1);
    run.check(
        &format!("a triangle reads back at {width}x{height}"),
        hr == D3D_OK && inside == Some(TRIANGLE_COLOR) && outside == Some(CLEAR_COLOR),
        &format!("hr={hr:#x}, inside {inside:x?}, outside {outside:x?}"),
    );
    let hr = device.present();
    run.check(
        &format!("Present at {width}x{height}"),
        hr == D3D_OK,
        &format!("hr={hr:#x}"),
    );
    run.presents_acquired(&format!("Present at {width}x{height}"));
}

/// Grow the view and check the back buffer follows it at the next present.
fn resize_checks(run: &mut Run, device: &Device, window: &NSWindow, view: &NSView) {
    window.setContentSize(CGSize {
        width: RESIZED.0,
        height: RESIZED.1,
    });
    let expected = backing_size(view);
    // The present after the frame change is the one that follows it.
    let hr = device.present();
    let size = device.back_buffer().and_then(|b| b.size());
    run.check(
        "the back buffer follows a resized view at the next present",
        hr == D3D_OK && size == Some(expected),
        &format!("hr={hr:#x}, back buffer {size:?}, view {expected:?}"),
    );
    run.presents_acquired("the present after a resize");
    render_checks(run, device, expected);
}

/// Resize the view, then `Reset` to an explicit size: the next present keeps that size.
fn reset_after_resize_check(run: &mut Run, device: &Device, window: &NSWindow, view: usize) {
    window.setContentSize(CGSize {
        width: FIRST_SIZE.0,
        height: FIRST_SIZE.1,
    });
    let mut sized = present_params(view, RESET_SIZE, 1);
    let reset = device.reset(&mut sized);
    let presented = device.present();
    let size = device.back_buffer().and_then(|b| b.size());
    run.check(
        "a Reset after a view resize keeps its size at the next present",
        reset == D3D_OK && presented == D3D_OK && size == Some(RESET_SIZE),
        &format!("reset={reset:#x}, present={presented:#x}, back buffer {size:?}"),
    );
    run.presents_acquired("the present after that Reset");
}

/// Resize the view inside the attach of a `CreateDevice` and of a `Reset` onto it.
///
/// The [`AttachResizedView`] grows as the layer adds its subview, after the
/// size was read and before the frame observer is there. The back buffer has
/// the explicit size asked for, and the next present follows the view.
fn resize_during_attach_checks(run: &mut Run, d3d: usize, view: &NSView) {
    let host = AttachResizedView::new(view.mtm());
    host.setFrameSize(view.bounds().size);
    view.addSubview(&host);
    let host_addr = core::ptr::from_ref(&*host) as usize;
    let mut pp = present_params(host_addr, RESET_SIZE, 1);
    let before = backing_size(&host);
    match create_device(d3d, host_addr, &mut pp) {
        Ok(device) => {
            let device = Device {
                ptr: device as *mut c_void,
            };
            follows_after_attach(run, &device, &host, before, "CreateDevice");
        }
        Err(hr) => run.check(
            "CreateDevice on a view its attach resizes",
            false,
            &format!("hr={hr:#x}"),
        ),
    }
    let view_addr = core::ptr::from_ref(view) as usize;
    let mut pp = present_params(view_addr, RESET_SIZE, 1);
    match create_device(d3d, view_addr, &mut pp) {
        Ok(device) => {
            let device = Device {
                ptr: device as *mut c_void,
            };
            host.setFrameSize(view.bounds().size);
            let before = backing_size(&host);
            let mut onto = present_params(host_addr, RESET_SIZE, 1);
            let hr = device.reset(&mut onto);
            run.check(
                "Reset onto a view its attach resizes",
                hr == D3D_OK,
                &format!("hr={hr:#x}"),
            );
            follows_after_attach(run, &device, &host, before, "Reset");
            // A Reset onto a view nothing resizes keeps its size.
            let mut back = present_params(view_addr, RESET_SIZE, 1);
            let reset = device.reset(&mut back);
            let presented = device.present();
            let size = device.back_buffer().and_then(|b| b.size());
            run.check(
                "a Reset onto a view its attach leaves alone keeps its size",
                reset == D3D_OK && presented == D3D_OK && size == Some(RESET_SIZE),
                &format!("reset={reset:#x}, present={presented:#x}, back buffer {size:?}"),
            );
            run.presents_acquired("the present on the view left alone");
        }
        Err(hr) => run.check("a device to Reset", false, &format!("hr={hr:#x}")),
    }
    host.removeFromSuperview();
}

/// Present once on the view an attach grew from `before`, and check the back buffer follows it.
fn follows_after_attach(
    run: &mut Run,
    device: &Device,
    host: &NSView,
    before: (u32, u32),
    call: &str,
) {
    let expected = backing_size(host);
    run.check(
        &format!("the view grew during the attach of {call}"),
        expected != before,
        &format!("view {expected:?}"),
    );
    let at_first = device.back_buffer().and_then(|b| b.size());
    let hr = device.present();
    let size = device.back_buffer().and_then(|b| b.size());
    run.check(
        &format!("the present after {call} follows a resize during its attach"),
        at_first == Some(RESET_SIZE) && hr == D3D_OK && size == Some(expected),
        &format!("hr={hr:#x}, back buffer {at_first:?} then {size:?}, view {expected:?}"),
    );
    run.presents_acquired_on(
        core::ptr::from_ref(host) as usize,
        &format!("the present after {call}"),
    );
}

/// Resize the view, then `Reset` with zero dimensions: the back buffer takes the new size.
fn zero_reset_after_resize_check(run: &mut Run, device: &Device, window: &NSWindow, view: &NSView) {
    window.setContentSize(CGSize {
        width: RESIZED.0,
        height: RESIZED.1,
    });
    let expected = backing_size(view);
    let mut zero = present_params(core::ptr::from_ref(view) as usize, (0, 0), 1);
    let reset = device.reset(&mut zero);
    let size = device.back_buffer().and_then(|b| b.size());
    run.check(
        "a zero-size Reset after a view resize takes the new size",
        reset == D3D_OK && size == Some(expected),
        &format!("reset={reset:#x}, back buffer {size:?}, view {expected:?}"),
    );
    render_checks(run, device, expected);
}

/// The cursor claims the device's metal subview from the first show to the last `Release`.
///
/// `ShowCursor` reports the previous state. Nothing is claimed before the
/// first show after `SetCursorProperties`; the show claims the subview, not
/// the host `view`, with the bitmap at its size in points and its hotspot,
/// whose `cursorUpdate:` makes it the current cursor; a hide claims it with
/// a 1x1 blank, and a repeated hide keeps that area. The release takes the
/// area off and puts the arrow up in place of the device's cursor. `GetDC`
/// is refused. Each change reaches the view once the main thread runs its
/// loop.
fn cursor_and_dc_checks(run: &mut Run, device: Device, view: &NSView) {
    let sentinel = NSCursor::crosshairCursor();
    sentinel.set();
    let before = device.show_cursor(true);
    run.check(
        "ShowCursor before a cursor surface reports hidden and changes nothing",
        before == 0 && device.show_cursor(true) == 0,
        &format!("previous {before}"),
    );
    let (Some(bitmap), Some(second_bitmap)) = (
        device.cursor_bitmap(CURSOR_ARGB),
        device.cursor_bitmap(SECOND_CURSOR_ARGB),
    ) else {
        run.check(
            "two filled cursor bitmaps",
            false,
            "CreateOffscreenPlainSurface or LockRect failed",
        );
        return;
    };
    let hr = device.set_cursor_properties(&bitmap);
    run.check("SetCursorProperties", hr == D3D_OK, &format!("hr={hr:#x}"));
    run_main_loop(CURSOR_SETTLE, || false);
    let areas = cursor_areas(view);
    run.check(
        "nothing claims the view before the first show",
        areas.is_empty() && is_current(&sentinel),
        &format!(
            "{} area(s), sentinel current {}",
            areas.len(),
            is_current(&sentinel)
        ),
    );

    let first = device.show_cursor(true);
    run_main_loop(CURSOR_WAIT, || !cursor_areas(view).is_empty());
    let shown = shown_cursor_checks(run, view);

    let second = device.show_cursor(false);
    let is_blank = |cursor: &NSCursor| {
        same_points(point_size(cursor), (1.0, 1.0)) && pixels_wide(cursor) == Some(1)
    };
    run_main_loop(CURSOR_WAIT, || {
        claimed_cursor(view).is_some_and(|(_, cursor)| is_blank(&cursor))
    });
    let hidden = claimed_cursor(view);
    let blank = hidden
        .as_ref()
        .map(|(_, cursor)| (point_size(cursor), pixels_wide(cursor)));
    run.check(
        "a hidden cursor claims the subview with a 1x1 blank",
        cursor_areas(view).len() == 1 && hidden.as_ref().is_some_and(|(_, c)| is_blank(c)),
        &format!("{} area(s), blank {blank:?}", cursor_areas(view).len()),
    );
    let third = device.show_cursor(false);
    run_main_loop(CURSOR_SETTLE, || false);
    let kept = claimed_cursor(view);
    run.check(
        "a repeated hide keeps the area",
        hidden
            .as_ref()
            .zip(kept.as_ref())
            .is_some_and(|((a, _), (b, _))| {
                core::ptr::eq(Retained::as_ptr(a), Retained::as_ptr(b))
            }),
        &format!(
            "area before {:?}, after {:?}",
            hidden.map(|(a, _)| a),
            kept.map(|(a, _)| a)
        ),
    );
    let fourth = device.show_cursor(true);
    let is_image = |cursor: &NSCursor| !is_blank(cursor);
    run_main_loop(CURSOR_WAIT, || {
        claimed_cursor(view).is_some_and(|(_, cursor)| is_image(&cursor))
    });
    let reshown = claimed_cursor(view);
    run.check(
        "a show after a hide claims the view with the cursor built before",
        shown
            .as_ref()
            .zip(reshown.as_ref())
            .is_some_and(|(before, (_, after))| {
                core::ptr::eq(Retained::as_ptr(before), Retained::as_ptr(after))
            }),
        &format!(
            "first shown {:?}, shown again {:?}",
            shown.as_ref().map(Retained::as_ptr),
            reshown.as_ref().map(|(_, cursor)| Retained::as_ptr(cursor)),
        ),
    );
    run.check(
        "ShowCursor returns the previous state",
        (first, second, third, fourth) == (0, 1, 0, 0),
        &format!("{first}, {second}, {third}, {fourth}"),
    );
    second_bitmap_check(run, &device, &second_bitmap, view, reshown.as_ref());

    let surface = device.offscreen((16, 16), D3DFMT_X8R8G8B8, D3DPOOL_SYSTEMMEM);
    let hr = surface.as_ref().map_or(D3D_OK, Surface::get_dc);
    run.check(
        "GetDC is INVALIDCALL",
        hr == D3DERR_INVALIDCALL,
        &format!("hr={hr:#x}"),
    );
    drop(surface);
    drop(bitmap);
    drop(second_bitmap);

    // The claimed cursor becomes current, so the release has a cursor of its own to replace.
    if let Some((_, cursor)) = claimed_cursor(view) {
        cursor.cursor_update(None);
    }
    let subviews = view.subviews().to_vec();
    drop(device);
    let left = subviews
        .iter()
        .flat_map(|subview| owned_areas(subview))
        .count();
    let current = NSCursor::currentCursor();
    let arrow = NSCursor::arrowCursor();
    run.check(
        "the last Release takes the area off and puts the arrow up",
        left == 0 && is_current(&arrow),
        &format!(
            "{left} area(s) left, current cursor {:p}, arrow {:p}",
            Retained::as_ptr(&current),
            Retained::as_ptr(&arrow),
        ),
    );
}

/// `SetCursorProperties` with another bitmap while shown: its cursor takes the one area.
///
/// `before` is the area and cursor claimed before the call.
fn second_bitmap_check(
    run: &mut Run,
    device: &Device,
    bitmap: &Surface,
    view: &NSView,
    before: Option<&(Retained<NSTrackingArea>, Retained<ViewCursor>)>,
) {
    let hr = device.set_cursor_properties(bitmap);
    let changed = |claimed: &(Retained<NSTrackingArea>, Retained<ViewCursor>)| {
        before.is_some_and(|(_, old)| {
            !core::ptr::eq(Retained::as_ptr(old), Retained::as_ptr(&claimed.1))
        })
    };
    run_main_loop(CURSOR_WAIT, || {
        claimed_cursor(view).is_some_and(|c| changed(&c))
    });
    let areas = cursor_areas(view);
    let after = claimed_cursor(view);
    let old_area_gone = before.is_some_and(|(old, _)| {
        areas
            .iter()
            .all(|(_, area)| !core::ptr::eq(Retained::as_ptr(area), Retained::as_ptr(old)))
    });
    let pixel = after.as_ref().and_then(|(_, cursor)| centre_pixel(cursor));
    run.check(
        "SetCursorProperties while shown swaps the one area to a new cursor",
        hr == D3D_OK
            && areas.len() == 1
            && after.as_ref().is_some_and(changed)
            && old_area_gone
            && pixel == Some(SECOND_CURSOR_RGBA),
        &format!(
            "hr={hr:#x}, {} area(s), old area gone {old_area_gone}, new owner {:?}, centre \
             pixel {pixel:x?}",
            areas.len(),
            after.as_ref().map(|(_, cursor)| Retained::as_ptr(cursor)),
        ),
    );
}

/// The checks of a shown cursor: one area on the subview, the bitmap's size, hotspot and pixels.
///
/// Returns the cursor shown.
fn shown_cursor_checks(run: &mut Run, view: &NSView) -> Option<Retained<ViewCursor>> {
    let areas = cursor_areas(view);
    let on_host = owned_areas(view).len();
    let options = areas.first().map(|(_, area)| area.options());
    let expected_options = NSTrackingAreaOptions::CursorUpdate
        | NSTrackingAreaOptions::InVisibleRect
        | NSTrackingAreaOptions::ActiveInActiveApp;
    run.check(
        "a shown cursor claims the metal subview with one cursor-update area",
        areas.len() == 1 && on_host == 0 && options == Some(expected_options),
        &format!(
            "{} area(s), {on_host} on the host view, options {options:?}",
            areas.len()
        ),
    );
    let Some((_, cursor)) = claimed_cursor(view) else {
        run.check("the shown cursor is the bitmap", false, "no area owner");
        return None;
    };
    let backing = view
        .window()
        .map_or(1.0, |window| window.backingScaleFactor());
    let size = point_size(&cursor);
    let hot_spot = cursor.hotSpot();
    let wide = pixels_wide(&cursor);
    let expected_wide = isize::try_from(pixels(f64::from(CURSOR_SIZE) * backing)).ok();
    let edge = f64::from(CURSOR_SIZE);
    let hot = (f64::from(CURSOR_HOTSPOT.0), f64::from(CURSOR_HOTSPOT.1));
    run.check(
        "the shown cursor keeps the bitmap's size and hotspot in points",
        same_points(size, (edge, edge))
            && same_points((hot_spot.x, hot_spot.y), hot)
            && wide.is_some()
            && wide == expected_wide,
        &format!(
            "size {size:?}, hotspot ({}, {}), {wide:?} pixels wide at backing scale {backing}",
            hot_spot.x, hot_spot.y,
        ),
    );
    let pixel = centre_pixel(&cursor);
    run.check(
        "the shown cursor holds the bitmap's pixels as premultiplied RGBA",
        pixel == Some(CURSOR_RGBA),
        &format!("centre pixel {pixel:x?}, expected {CURSOR_RGBA:x?}"),
    );
    cursor.cursor_update(None);
    run.check(
        "cursorUpdate: makes the shown cursor current",
        is_current(&cursor),
        &format!(
            "current {:p}, shown {:p}",
            Retained::as_ptr(&NSCursor::currentCursor()),
            Retained::as_ptr(&cursor),
        ),
    );
    Some(cursor)
}

/// The centre pixel of a cursor's bitmap, as its four 8-bit samples in memory order.
///
/// The centre, because the 2x upscale filters the edges of a bitmap against
/// the transparent outside. `None` unless the image's one representation is
/// a meshed bitmap of four 8-bit samples per pixel.
fn centre_pixel(cursor: &NSCursor) -> Option<[u8; 4]> {
    let reps = cursor.image().representations().to_vec();
    let [rep] = reps.as_slice() else {
        return None;
    };
    let bitmap = rep.clone().downcast::<NSBitmapImageRep>().ok()?;
    if bitmap.bitsPerSample() != 8
        || bitmap.samplesPerPixel() != 4
        || bitmap.bitsPerPixel() != 32
        || bitmap.isPlanar()
    {
        return None;
    }
    let data = bitmap.bitmapData();
    if data.is_null() {
        return None;
    }
    let row = usize::try_from(bitmap.bytesPerRow()).ok()?;
    let x = usize::try_from(bitmap.pixelsWide()).ok()? / 2;
    let y = usize::try_from(bitmap.pixelsHigh()).ok()? / 2;
    // SAFETY: a meshed 32-bit bitmap holds `pixelsHigh` rows of `bytesPerRow`
    // bytes behind `data`, and (`x`, `y`) is inside it.
    let at = unsafe { data.add(y * row + x * 4) };
    let mut pixel = [0; 4];
    // SAFETY: `at` names the pixel's four bytes, which `bitmap` keeps alive.
    unsafe { core::ptr::copy_nonoverlapping(at, pixel.as_mut_ptr(), 4) };
    Some(pixel)
}

/// A tracking area holds its owner weakly: once the owner's last reference goes, it reads `None`.
///
/// The layer drops a departing device's cursors at once and relies on this,
/// so that a `cursorUpdate:` still pending for a removed area reaches no one.
fn tracking_area_owner_check(run: &mut Run) {
    let (area, before) = autoreleasepool(|_| {
        let owner = NSObject::new();
        let owner_ref: &AnyObject = &owner;
        let rect = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(0.0, 0.0));
        // SAFETY: the area is never added to a view, so it sends its owner
        // nothing; there is no user info.
        let area = unsafe {
            NSTrackingArea::initWithRect_options_owner_userInfo(
                NSTrackingArea::alloc(),
                rect,
                NSTrackingAreaOptions::CursorUpdate | NSTrackingAreaOptions::ActiveInActiveApp,
                Some(owner_ref),
                None,
            )
        };
        let before = area
            .owner()
            .is_some_and(|read| core::ptr::eq(Retained::as_ptr(&read), owner_ref));
        drop(owner);
        (area, before)
    });
    let after = area.owner();
    run.check(
        "a tracking area's owner reads None once its last reference is gone",
        before && after.is_none(),
        &format!(
            "owner read back before the drop {before}, after {:?}",
            after.as_ref().map(Retained::as_ptr)
        ),
    );
}

/// A retargeting `Reset` while the cursor is shown moves its area to the new view's subview.
///
/// Each attach builds its own cursors, so the one on the new view is compared
/// with the old by its size, hotspot and pixels, not by identity.
fn cursor_retarget_check(run: &mut Run, d3d: usize, view: &NSView) {
    let view_addr = core::ptr::from_ref(view) as usize;
    let mut pp = present_params(view_addr, (0, 0), 1);
    let device = match create_device(d3d, view_addr, &mut pp) {
        Ok(device) => Device {
            ptr: device as *mut c_void,
        },
        Err(hr) => {
            run.check(
                "a device for the cursor retarget",
                false,
                &format!("hr={hr:#x}"),
            );
            return;
        }
    };
    let Some(bitmap) = device.cursor_bitmap(CURSOR_ARGB) else {
        run.check(
            "a cursor bitmap for the retarget",
            false,
            "no filled bitmap",
        );
        return;
    };
    let set = device.set_cursor_properties(&bitmap);
    let shown = device.show_cursor(true);
    run_main_loop(CURSOR_WAIT, || claimed_cursor(view).is_some());
    let old = cursor_areas(view).pop().map(|(on, _)| on);
    let before = claimed_cursor(view).map(|(_, cursor)| cursor_look(&cursor));

    let other = NSView::initWithFrame(NSView::alloc(view.mtm()), view.bounds());
    view.addSubview(&other);
    let mut onto_other = present_params(core::ptr::from_ref(&*other) as usize, (64, 64), 1);
    let reset = device.reset(&mut onto_other);
    run_main_loop(CURSOR_WAIT, || claimed_cursor(&other).is_some());
    let after = claimed_cursor(&other).map(|(_, cursor)| cursor_look(&cursor));
    let left_on_old = old.as_ref().map(|old| owned_areas(old).len());
    let on_other_itself = owned_areas(&other).len();
    run.check(
        "a Reset onto another view while shown moves the area there with the same cursor",
        (set, shown, reset) == (D3D_OK, 0, D3D_OK)
            && before
                .as_ref()
                .is_some_and(|look| look.2 == Some(CURSOR_RGBA))
            && before == after
            && left_on_old == Some(0)
            && on_other_itself == 0,
        &format!(
            "set={set:#x}, shown={shown}, reset={reset:#x}, before {before:x?}, after \
             {after:x?}, {left_on_old:?} area(s) left on the old subview, {on_other_itself} on \
             the new view itself"
        ),
    );
    drop(bitmap);
    drop(device);
    other.removeFromSuperview();
}

/// A cursor's size and hotspot in points by their bits, its pixel width and its centre pixel.
fn cursor_look(cursor: &NSCursor) -> ([u64; 4], Option<isize>, Option<[u8; 4]>) {
    let (width, height) = point_size(cursor);
    let hot_spot = cursor.hotSpot();
    (
        [
            width.to_bits(),
            height.to_bits(),
            hot_spot.x.to_bits(),
            hot_spot.y.to_bits(),
        ],
        pixels_wide(cursor),
        centre_pixel(cursor),
    )
}

/// Run the main thread's loop until `done` or `limit` passes, so queued main-thread work runs.
fn run_main_loop(limit: Duration, mut done: impl FnMut() -> bool) {
    let started = Instant::now();
    while !done() && started.elapsed() < limit {
        // SAFETY: the default mode is a framework constant.
        let mode = unsafe { kCFRunLoopDefaultMode };
        CFRunLoop::run_in_mode(mode, 0.01, false);
    }
}

/// The tracking areas on `view` itself whose owner is the layer's cursor.
fn owned_areas(view: &NSView) -> Vec<Retained<NSTrackingArea>> {
    view.trackingAreas()
        .to_vec()
        .into_iter()
        .filter(|area| {
            area.owner()
                .is_some_and(|owner| owner.class().name() == VIEW_CURSOR_CLASS)
        })
        .collect()
}

/// The layer's tracking areas on `view` and its subviews, each with the view it is on.
fn cursor_areas(view: &NSView) -> Vec<(Retained<NSView>, Retained<NSTrackingArea>)> {
    core::iter::once(view.retain())
        .chain(view.subviews().to_vec())
        .flat_map(|on| {
            owned_areas(&on)
                .into_iter()
                .map(move |area| (on.clone(), area))
        })
        .collect()
}

/// The one layer's area on `view` or its subviews, and the cursor owning it; `None` unless one.
fn claimed_cursor(view: &NSView) -> Option<(Retained<NSTrackingArea>, Retained<ViewCursor>)> {
    let mut areas = cursor_areas(view);
    if areas.len() != 1 {
        return None;
    }
    let (_, area) = areas.pop()?;
    let owner: Retained<AnyObject> = area.owner()?;
    let cursor = owner.downcast::<ViewCursor>().ok()?;
    Some((area, cursor))
}

/// The size of a cursor's image in points.
fn point_size(cursor: &NSCursor) -> (f64, f64) {
    let size = cursor.image().size();
    (size.width, size.height)
}

/// The pixel width of a cursor image's first representation.
fn pixels_wide(cursor: &NSCursor) -> Option<isize> {
    cursor
        .image()
        .representations()
        .to_vec()
        .first()
        .map(|rep| rep.pixelsWide())
}

/// Whether two sizes or points in points are the same, bit for bit.
const fn same_points(a: (f64, f64), b: (f64, f64)) -> bool {
    a.0.to_bits() == b.0.to_bits() && a.1.to_bits() == b.1.to_bits()
}

/// Whether `cursor` is `AppKit`'s current cursor.
fn is_current(cursor: &NSCursor) -> bool {
    core::ptr::eq(
        Retained::as_ptr(&NSCursor::currentCursor()),
        core::ptr::from_ref(cursor),
    )
}

/// An extended device opens no shared texture, and rejects a value that is no handle.
///
/// `INVALIDCALL` for the second shows that a create of this shape reaches the
/// open: the shapes that do not answer `NOTAVAILABLE` whatever the slot holds.
fn shared_texture_checks(run: &mut Run, device: &Device) {
    let handle = device.open_shared_texture(SHARED_HANDLE);
    let no_handle = device.open_shared_texture(NO_SHARED_HANDLE);
    run.check(
        "CreateTexture with a shared handle is NOTAVAILABLE",
        (handle, no_handle) == (D3DERR_NOTAVAILABLE, D3DERR_INVALIDCALL),
        &format!("handle {handle:#x}, no handle {no_handle:#x}"),
    );
}

/// Resize the view, then `Reset` onto an empty view: the refusal keeps the resize pending.
///
/// The device is extended, so a refused `Reset` changes nothing and the next
/// present still follows the view the device is on.
fn rejected_retarget_check(run: &mut Run, device: &Device, window: &NSWindow, view: &NSView) {
    let before = backing_size(view);
    window.setContentSize(CGSize {
        width: FIRST_SIZE.0 + RESIZED.0,
        height: RESIZED.1,
    });
    let expected = backing_size(view);
    let empty = NSView::new(view.mtm());
    view.addSubview(&empty);
    let mut onto_empty = present_params(core::ptr::from_ref(&*empty) as usize, (0, 0), 1);
    let reset = device.reset(&mut onto_empty);
    let presented = device.present();
    let size = device.back_buffer().and_then(|b| b.size());
    run.check(
        "a refused Reset onto an empty view keeps the old view's pending resize",
        reset == D3DERR_INVALIDCALL
            && presented == D3D_OK
            && expected != before
            && size == Some(expected),
        &format!(
            "reset={reset:#x}, present={presented:#x}, back buffer {size:?}, view {before:?} then \
             {expected:?}"
        ),
    );
    run.presents_acquired("the present after the refused Reset");
    empty.removeFromSuperview();
}

/// Create, render and release a device on another thread while the main thread runs its loop.
fn worker_check(run: &mut Run, d3d: usize, view: usize) {
    let worker = std::thread::spawn(move || {
        let mut pp = present_params(view, (64, 64), 1);
        create_device(d3d, view, &mut pp).map(|device| {
            let device = Device {
                ptr: device as *mut c_void,
            };
            let hr = device.clear(0xFF00_0000 | CLEAR_COLOR);
            let texel = device.read_back(0, 0);
            (hr, texel, device.present())
        })
    });
    let started = Instant::now();
    while !worker.is_finished() && started.elapsed() < WORKER_TIMEOUT {
        // SAFETY: the default mode is a framework constant.
        let mode = unsafe { kCFRunLoopDefaultMode };
        CFRunLoop::run_in_mode(mode, 0.01, false);
    }
    if !worker.is_finished() {
        // The worker still uses the device and the dylib: nothing may be released under it.
        eprintln!("FAIL the worker thread did not finish");
        std::process::exit(1);
    }
    let outcome = worker.join();
    run.check(
        "CreateDevice, clear, read back and Present from another thread",
        matches!(outcome, Ok(Ok((D3D_OK, Some(CLEAR_COLOR), D3D_OK)))),
        &format!("{outcome:x?}"),
    );
    run.presents_acquired("the Present from another thread");
}

/// Resize the view, then set and show a cursor and `Present` from another thread.
///
/// The main thread runs nothing meanwhile. The `Present` follows the new size
/// without asking the main thread, and the cursor calls queue their work for
/// it without waiting, so all three return although nothing serves a
/// main-thread hop, as when the host's main thread waits for the render
/// thread. The cursor reaches the view once the main thread runs its loop.
fn present_without_main_loop_check(run: &mut Run, d3d: usize, window: &NSWindow, view: &NSView) {
    let view_addr = core::ptr::from_ref(view) as usize;
    let mut pp = present_params(view_addr, (0, 0), 1);
    let device = match create_device_with(d3d, view_addr, &mut pp, D3DCREATE_MULTITHREADED) {
        Ok(device) => Device {
            ptr: device as *mut c_void,
        },
        Err(hr) => {
            run.check("a multithreaded device", false, &format!("hr={hr:#x}"));
            return;
        }
    };
    let before = backing_size(view);
    render_checks(run, &device, before);
    let current = view.bounds().size;
    let grown = (current.width + 40.0, current.height + 30.0);
    window.setContentSize(CGSize {
        width: grown.0,
        height: grown.1,
    });
    let expected = backing_size(view);
    run.check(
        "the view changed size before the Present from another thread",
        expected != before,
        &format!("view {expected:?}"),
    );
    let Some(bitmap) =
        device.offscreen((CURSOR_SIZE, CURSOR_SIZE), D3DFMT_A8R8G8B8, D3DPOOL_SCRATCH)
    else {
        run.check(
            "a cursor bitmap for the other thread",
            false,
            "CreateOffscreenPlainSurface failed",
        );
        return;
    };
    let device_addr = device.ptr as usize;
    let bitmap_addr = bitmap.ptr as usize;
    let worker = std::thread::spawn(move || {
        let device = core::mem::ManuallyDrop::new(Device {
            ptr: device_addr as *mut c_void,
        });
        let bitmap = core::mem::ManuallyDrop::new(Surface {
            ptr: bitmap_addr as *mut c_void,
        });
        let set = device.set_cursor_properties(&bitmap);
        let shown = device.show_cursor(true);
        (set, shown, device.present())
    });
    let started = Instant::now();
    while !worker.is_finished() && started.elapsed() < DRAWABLE_WAIT {
        std::thread::sleep(Duration::from_millis(10));
    }
    if !worker.is_finished() {
        // The worker still uses the device and the dylib: nothing may be released under it.
        eprintln!("FAIL a cursor change or a Present after a resize waited for the main thread");
        std::process::exit(1);
    }
    let outcome = worker.join();
    let size = device.back_buffer().and_then(|b| b.size());
    run.check(
        "SetCursorProperties, ShowCursor and a Present after a resize return while the main \
         thread runs nothing",
        matches!(outcome, Ok((D3D_OK, 0, D3D_OK))) && size == Some(expected),
        &format!("{outcome:x?}, back buffer {size:?}, view {expected:?}"),
    );
    run.presents_acquired("a Present from another thread after a resize");
    run_main_loop(CURSOR_WAIT, || claimed_cursor(view).is_some());
    let claimed = claimed_cursor(view).map(|(_, cursor)| point_size(&cursor));
    run.check(
        "the cursor shown from another thread claims the view once the main thread runs",
        claimed.is_some_and(|size| {
            same_points(size, (f64::from(CURSOR_SIZE), f64::from(CURSOR_SIZE)))
        }),
        &format!("claimed cursor size {claimed:?}"),
    );
}

/// A point extent in whole pixels.
fn pixels(extent: f64) -> u32 {
    format!("{:.0}", extent.max(0.0)).parse().unwrap_or(0)
}

/// A pixel count as a vertex coordinate.
fn f32_of(value: u32) -> f32 {
    u16::try_from(value).map_or(f32::MAX, f32::from)
}
