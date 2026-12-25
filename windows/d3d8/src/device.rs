//! `IDirect3DDevice8`, over an `IDirect3DDevice9`.
//!
//! Most methods are the D3D9 device's own, called through. The rest differ:
//! the state D3D8 names by `DWORD` handle (shaders, state blocks) lives in
//! tables here over D3D9 objects ([`shaders`], [`state`]); the render and
//! stage states D3D9 renumbered or moved are translated ([`state`]); and
//! `CopyRects`, which D3D9 split by pool, is routed ([`copy`]).
//!
//! # Lifetime
//!
//! The device's reference count is the D3D9 device's, less the references
//! this library holds itself (`hidden`): one of its own, which keeps the D3D9
//! device alive while D3D8 objects are torn down, and one for each D3D9
//! shader, declaration and state block in its tables (each holds the D3D9
//! device, as D3D9 children do). D3D8 objects the application holds count
//! toward it as D3D8's own children did. When the count reaches `hidden`
//! nothing outside this library holds the device: the tables are released,
//! then the device's own reference, and the D3D9 device is destroyed.
//!
//! The application's last `Release` can leave the device to its children. A
//! texture among them may have come from another device or move on to one, so
//! the D3D8 object that made it is not the one its release concerns: the
//! D3D9 device reports the references its children give back
//! ([`device_child_released`]).
//!
//! # Threads
//!
//! Every entry point holds the D3D9 device's API lock first ([`crate::api_lock`]),
//! so on a `D3DCREATE_MULTITHREADED` device one thread at a time runs here,
//! and on any other one the application's single thread does, as D3D8
//! requires. That is what keeps [`State`] unsynchronised.

use core::{
    cell::UnsafeCell,
    ffi::c_void,
    sync::atomic::{AtomicBool, AtomicU32, Ordering},
};

use mtld3d_core::d3d8::{
    D3D8_DEFAULT_STATES, HandleTable, Shadow, ShadowBlock, ShadowSlot, caps8, present_parameters_9,
    report_present_parameters,
};
use mtld3d_shared::{OutPtr, ValueIn, VtableThis};
use mtld3d_types::{
    D3D_OK, D3DCAPS8, D3DCAPS9, D3DCREATE_MULTITHREADED, D3DDEVTYPE_HAL, D3DERR_DEVICELOST,
    D3DERR_INVALIDCALL, D3DERR_NOTAVAILABLE, D3DERR_UNSUPPORTEDTEXTUREFILTER, D3DFMT_UNKNOWN,
    D3DPOOL_SYSTEMMEM, D3DPRESENT_PARAMETERS8, D3DSURFACE_DESC, D3DVIEWPORT9, E_FAIL, Guid,
    IDirect3D9Vtbl, IDirect3DDevice8Vtbl, IDirect3DDevice9Vtbl, IDirect3DSurface9Vtbl,
    IID_IDIRECT3DDEVICE8, IUnknownVtbl8, S_FALSE,
};

use self::{
    shaders::{PixelShader8, VertexShader8},
    state::StateBlock8,
};
use crate::{
    LOG_TARGET,
    api_lock::{ApiGuard, PrivateInterface},
    com::{add_ref9, null_out, query_interface, release9, write_out, write_u32},
    direct3d8::Direct3D8,
    resource::{Kind, empty_surface_desc, inner_of, wrap, wrap_resource},
    swapchain::SwapChain8,
};

/// The device state D3D9 has no place for, and the handle tables.
struct State {
    vertex_shaders: HandleTable<VertexShader8>,
    pixel_shaders: HandleTable<PixelShader8>,
    blocks: HandleTable<StateBlock8>,
    /// The D3D8-only state in effect.
    shadow: Shadow,
    /// The D3D8-only part of the state block being recorded.
    ///
    /// `Some` between `BeginStateBlock` and `EndStateBlock`.
    recording: Option<ShadowBlock>,
    /// The D3D9 device references this library holds: its own and its tables' objects'.
    hidden: u32,
}

impl State {
    /// Set a D3D8-only value, or record it if a state block is being recorded.
    ///
    /// D3D8, like D3D9, records a set made while recording rather than
    /// applying it.
    const fn set_shadow(&mut self, slot: &ShadowSlot, value: u32) {
        match &mut self.recording {
            Some(block) => block.record(slot, value),
            None => self.shadow.set(slot, value),
        }
    }
}

/// An `IDirect3DDevice8`.
#[repr(C)]
pub struct Device8 {
    vtbl: *const IDirect3DDevice8Vtbl,
    /// The `IDirect3DDevice9`.
    inner: *mut c_void,
    /// The `IDirect3D8` that made the device, one reference of which it holds.
    parent: *mut Direct3D8,
    /// The D3D9 device's `IMtld3dPrivate`: its `Reset` answer and its API lock.
    private: PrivateInterface,
    /// Whether the device was made with `D3DCREATE_MULTITHREADED`, so its entry points lock.
    multithreaded: bool,
    /// Unsynchronised: every access is inside an entry point, which holds the API lock.
    state: UnsafeCell<State>,
    torn_down: AtomicBool,
    /// What keeps this allocation alive.
    ///
    /// One for the device until it is torn down, and one for each D3D8 object
    /// made over one of its D3D9 objects.
    ///
    /// A D3D9 object can outlive its device (a texture bound on another
    /// device moves there and takes its device reference along), so the D3D8
    /// object over it can too, and it still names this device.
    holds: AtomicU32,
}

impl Device8 {
    /// A device over `inner`, which carries the reference the application's device holds.
    ///
    /// Takes a reference on `parent`, as D3D8's devices do. `behavior_flags`
    /// are the `D3DCREATE_*` flags the D3D9 device was made with.
    pub fn create(inner: *mut c_void, parent: *mut Direct3D8, behavior_flags: u32) -> *mut Self {
        // The device's own reference, released last at teardown.
        add_ref9(inner);
        Direct3D8::add_ref(parent);
        let private = PrivateInterface::query(inner);
        let multithreaded = behavior_flags & D3DCREATE_MULTITHREADED != 0;
        // No other thread holds the device before it is handed out, but the
        // D3D9 calls take the lock all the same, as every D3D8 call's do.
        let api = if multithreaded {
            private.enter()
        } else {
            ApiGuard::NOOP
        };
        set_d3d8_defaults(inner);
        drop(api);
        let state = State {
            vertex_shaders: HandleTable::above_fvf_codes(),
            pixel_shaders: HandleTable::new(),
            blocks: HandleTable::new(),
            shadow: Shadow::new(),
            recording: None,
            hidden: 1,
        };
        Box::into_raw(Box::new(Self {
            vtbl: &raw const VTBL,
            inner,
            parent,
            private,
            multithreaded,
            state: UnsafeCell::new(state),
            torn_down: AtomicBool::new(false),
            holds: AtomicU32::new(1),
        }))
    }

    /// Run `f` on the state, for an entry point of this device or of one of its children.
    ///
    /// No `f` runs inside another. A D3D9 call an `f` makes reaches back into
    /// this library through a [`crate::com::Keeper`]'s release, which frees a
    /// child and never touches device state, and through
    /// [`device_child_released`] for a device a child gives its reference
    /// back to. No `f` releases a child of this device, so nothing else
    /// reaches the state while `f` runs.
    fn with_state<R>(&self, f: impl FnOnce(&mut State) -> R) -> R {
        // SAFETY: the entry points that reach here are serialised, by the API
        // lock on a multithreaded device and by the application's one thread
        // otherwise, and per the doc above nothing inside `f` reaches the
        // state, so this is the only reference to it while `f` runs.
        f(unsafe { &mut *self.state.get() })
    }

    /// The private interface a child of `device` keeps for the D3D9 object `object9`.
    ///
    /// Asked for only on a multithreaded device whose D3D9 device answered
    /// one: a child of any other device takes no lock.
    pub fn child_private(device: *mut Self, object9: *mut c_void) -> PrivateInterface {
        // SAFETY: `device` made the D3D9 object being wrapped, whose D3D8
        // object holds it allocated.
        let d = unsafe { VtableThis::<Self>::new(device.cast::<c_void>()) };
        if d.multithreaded && d.private.is_some() {
            PrivateInterface::query(object9)
        } else {
            PrivateInterface::NONE
        }
    }

    /// The D3D9 device of `device`, `None` unless it is a `Device8` that is not torn down.
    ///
    /// # Safety
    /// `device` is null or points at a live COM object, whose first word is its vtable.
    pub unsafe fn inner_of(device: *mut c_void) -> Option<*mut c_void> {
        if device.is_null() {
            return None;
        }
        // SAFETY: the caller's contract; a COM object is aligned for its first word.
        let vtbl = unsafe { device.cast::<*const c_void>().read() };
        if !core::ptr::addr_eq(vtbl, &raw const VTBL) || Self::is_torn_down(device.cast()) {
            return None;
        }
        // SAFETY: the vtable says `device` is one of ours, and it is live.
        Some(unsafe { VtableThis::<Self>::new(device) }.inner)
    }

    /// Whether `device` was torn down, its D3D9 device gone, while a child keeps it allocated.
    pub fn is_torn_down(device: *mut Self) -> bool {
        // SAFETY: the caller's child holds `device` allocated.
        let d = unsafe { VtableThis::<Self>::new(device.cast::<c_void>()) };
        d.torn_down.load(Ordering::Acquire)
    }

    /// Keep the allocation of `device` alive.
    ///
    /// For a D3D8 object made over one of its D3D9 objects, and across a
    /// release that may free that object.
    pub fn hold(device: *mut Self) {
        // SAFETY: the device is allocated: a D3D9 object of it is being
        // wrapped, or the caller's child holds it.
        let d = unsafe { VtableThis::<Self>::new(device.cast::<c_void>()) };
        d.holds.fetch_add(1, Ordering::AcqRel);
    }

    /// Give back a hold taken with [`Self::hold`], or the device's own at teardown.
    ///
    /// The last frees it.
    pub fn unhold(device: *mut Self) {
        let left = {
            // SAFETY: the caller's hold keeps the allocation alive until here.
            let d = unsafe { VtableThis::<Self>::new(device.cast::<c_void>()) };
            d.holds.fetch_sub(1, Ordering::AcqRel) - 1
        };
        if left == 0 {
            // SAFETY: the last hold is gone, so nothing names the device any
            // more; it was made by `Box::into_raw`.
            drop(unsafe { Box::from_raw(device) });
        }
    }

    /// A D3D8 child made on `device` dropped its last reference.
    ///
    /// Nothing to do over mtld3d's D3D9, which reports the release itself,
    /// for the device the child is on by now and under that device's lock.
    /// The caller holds `device` allocated.
    pub fn child_released(device: *mut Self) {
        // SAFETY: the caller's hold keeps the allocation alive.
        let d = unsafe { VtableThis::<Self>::new(device.cast::<c_void>()) };
        if !d.private.is_some() {
            Self::end_if_unheld(device);
        }
    }

    /// Tear `device` down if nothing outside this library holds it; else report the own references.
    ///
    /// Runs under the device's API lock, with `device` allocated. A device
    /// already torn down has nothing left to do.
    fn end_if_unheld(device: *mut Self) {
        // SAFETY: the caller keeps the allocation alive.
        let d = unsafe { VtableThis::<Self>::new(device.cast::<c_void>()) };
        if d.torn_down.load(Ordering::Acquire) {
            return;
        }
        let hidden = d.with_state(|s| s.hidden);
        // The device's own reference keeps the D3D9 device alive through the probe.
        add_ref9(d.inner);
        if release9(d.inner) == hidden {
            teardown(device);
        } else {
            d.private
                .frontend_released(hidden, device_child_released, device.cast::<c_void>());
        }
    }
}

/// Release what the device holds and give back its own hold, once nothing outside holds it.
fn teardown(device: *mut Device8) {
    let (inner, parent, objects) = {
        // SAFETY: called with the device's last outside reference gone; nothing else reaches it.
        let d = unsafe { VtableThis::<Device8>::new(device.cast::<c_void>()) };
        if d.torn_down.swap(true, Ordering::AcqRel) {
            return;
        }
        let objects = d.with_state(|state| {
            let mut objects = Vec::new();
            for shader in state.vertex_shaders.drain() {
                objects.extend(shader.objects());
            }
            objects.extend(state.pixel_shaders.drain().map(|shader| shader.shader9));
            objects.extend(state.blocks.drain().map(|block| block.block9));
            objects
        });
        (d.inner, d.parent, objects)
    };
    for object in objects {
        release9(object);
    }
    // The device's own reference, the last: the D3D9 device is destroyed here.
    release9(inner);
    Direct3D8::release(parent);
    Device8::unhold(device);
}

/// Take a reference on the device, as handing it out does.
pub fn add_ref(device: *mut Device8) {
    device_add_ref(device.cast::<c_void>());
}

/// The device `this` names.
const fn device<'a>(this: *mut c_void) -> VtableThis<'a, Device8> {
    // SAFETY: vtable thunk; `this` is a live `Device8`.
    unsafe { VtableThis::<Device8>::new(this) }
}

/// The D3D9 device behind `this`.
fn inner(this: *mut c_void) -> *mut c_void {
    device(this).inner
}

/// Hold the API lock of device `this` for an entry point; nothing on a device without one.
///
/// Every `IDirect3DDevice8` entry point binds this as its first statement.
fn device_api_lock(this: *mut c_void) -> ApiGuard {
    let d = device(this);
    if d.multithreaded {
        d.private.enter()
    } else {
        ApiGuard::NOOP
    }
}

/// Run `f` on the state of device `this`, inside one of its entry points.
fn with_state<R>(this: *mut c_void, f: impl FnOnce(&mut State) -> R) -> R {
    device(this).with_state(f)
}

/// Call method `$method` of the D3D9 device behind `$this`.
macro_rules! dev {
    ($this:expr, $method:ident $(, $arg:expr)* $(,)?) => {
        d9!(IDirect3DDevice9Vtbl, inner($this), $method $(, $arg)*)
    };
}

mod copy;
mod shaders;
mod state;

static VTBL: IDirect3DDevice8Vtbl = IDirect3DDevice8Vtbl {
    unknown: IUnknownVtbl8 {
        query_interface: device_query_interface,
        add_ref: device_add_ref,
        release: device_release,
    },
    test_cooperative_level: device_test_cooperative_level,
    get_available_texture_mem: device_get_available_texture_mem,
    resource_manager_discard_bytes: device_resource_manager_discard_bytes,
    get_direct3d: device_get_direct3d,
    get_device_caps: device_get_device_caps,
    get_display_mode: device_get_display_mode,
    get_creation_parameters: device_get_creation_parameters,
    set_cursor_properties: device_set_cursor_properties,
    set_cursor_position: device_set_cursor_position,
    show_cursor: device_show_cursor,
    create_additional_swap_chain: device_create_additional_swap_chain,
    reset: device_reset,
    present: device_present,
    get_back_buffer: device_get_back_buffer,
    get_raster_status: device_get_raster_status,
    set_gamma_ramp: device_set_gamma_ramp,
    get_gamma_ramp: device_get_gamma_ramp,
    create_texture: device_create_texture,
    create_volume_texture: device_create_volume_texture,
    create_cube_texture: device_create_cube_texture,
    create_vertex_buffer: device_create_vertex_buffer,
    create_index_buffer: device_create_index_buffer,
    create_render_target: device_create_render_target,
    create_depth_stencil_surface: device_create_depth_stencil_surface,
    create_image_surface: device_create_image_surface,
    copy_rects: copy::copy_rects,
    update_texture: device_update_texture,
    get_front_buffer: device_get_front_buffer,
    set_render_target: device_set_render_target,
    get_render_target: device_get_render_target,
    get_depth_stencil_surface: device_get_depth_stencil_surface,
    begin_scene: device_begin_scene,
    end_scene: device_end_scene,
    clear: device_clear,
    set_transform: device_set_transform,
    get_transform: device_get_transform,
    multiply_transform: device_multiply_transform,
    set_viewport: device_set_viewport,
    get_viewport: device_get_viewport,
    set_material: device_set_material,
    get_material: device_get_material,
    set_light: device_set_light,
    get_light: device_get_light,
    light_enable: device_light_enable,
    get_light_enable: device_get_light_enable,
    set_clip_plane: device_set_clip_plane,
    get_clip_plane: device_get_clip_plane,
    set_render_state: state::set_render_state,
    get_render_state: state::get_render_state,
    begin_state_block: state::begin_state_block,
    end_state_block: state::end_state_block,
    apply_state_block: state::apply_state_block,
    capture_state_block: state::capture_state_block,
    delete_state_block: state::delete_state_block,
    create_state_block: state::create_state_block,
    set_clip_status: device_set_clip_status,
    get_clip_status: device_get_clip_status,
    get_texture: device_get_texture,
    set_texture: device_set_texture,
    get_texture_stage_state: state::get_texture_stage_state,
    set_texture_stage_state: state::set_texture_stage_state,
    validate_device: device_validate_device,
    get_info: device_get_info,
    set_palette_entries: device_set_palette_entries,
    get_palette_entries: device_get_palette_entries,
    set_current_texture_palette: device_set_current_texture_palette,
    get_current_texture_palette: device_get_current_texture_palette,
    draw_primitive: device_draw_primitive,
    draw_indexed_primitive: device_draw_indexed_primitive,
    draw_primitive_up: device_draw_primitive_up,
    draw_indexed_primitive_up: device_draw_indexed_primitive_up,
    process_vertices: device_process_vertices,
    create_vertex_shader: shaders::create_vertex_shader,
    set_vertex_shader: shaders::set_vertex_shader,
    get_vertex_shader: shaders::get_vertex_shader,
    delete_vertex_shader: shaders::delete_vertex_shader,
    set_vertex_shader_constant: shaders::set_vertex_shader_constant,
    get_vertex_shader_constant: shaders::get_vertex_shader_constant,
    get_vertex_shader_declaration: shaders::get_vertex_shader_declaration,
    get_vertex_shader_function: shaders::get_vertex_shader_function,
    set_stream_source: device_set_stream_source,
    get_stream_source: device_get_stream_source,
    set_indices: device_set_indices,
    get_indices: device_get_indices,
    create_pixel_shader: shaders::create_pixel_shader,
    set_pixel_shader: shaders::set_pixel_shader,
    get_pixel_shader: shaders::get_pixel_shader,
    delete_pixel_shader: shaders::delete_pixel_shader,
    set_pixel_shader_constant: shaders::set_pixel_shader_constant,
    get_pixel_shader_constant: shaders::get_pixel_shader_constant,
    get_pixel_shader_function: shaders::get_pixel_shader_function,
    draw_rect_patch: device_draw_rect_patch,
    draw_tri_patch: device_draw_tri_patch,
    delete_patch: device_delete_patch,
};

// ── IUnknown ──

extern "system" fn device_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    query_interface(this, riid, out, &[IID_IDIRECT3DDEVICE8], device_add_ref)
}

extern "system" fn device_add_ref(this: *mut c_void) -> u32 {
    let _api = device_api_lock(this);
    let hidden = with_state(this, |s| s.hidden);
    add_ref9(inner(this)).saturating_sub(hidden)
}

extern "system" fn device_release(this: *mut c_void) -> u32 {
    let _api = device_api_lock(this);
    let hidden = with_state(this, |s| s.hidden);
    let left = release9(inner(this));
    if left == hidden {
        teardown(this.cast::<Device8>());
    } else {
        device(this)
            .private
            .frontend_released(hidden, device_child_released, this);
    }
    left.saturating_sub(hidden)
}

/// A child of the D3D9 device behind `this` gave its reference back, or took it to another device.
///
/// The D3D9 device calls this from inside its own API lock, while it still
/// counts the references this library holds. They go at the teardown alone,
/// which runs under the same lock, so `this` is allocated.
extern "system" fn device_child_released(this: *mut c_void) {
    let _api = device_api_lock(this);
    Device8::end_if_unheld(this.cast::<Device8>());
}

// ── The device and its swap chains ──

extern "system" fn device_test_cooperative_level(this: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, test_cooperative_level)
}

extern "system" fn device_get_available_texture_mem(this: *mut c_void) -> u32 {
    let _api = device_api_lock(this);
    dev!(this, get_available_texture_mem)
}

/// `ResourceManagerDiscardBytes`: D3D9 evicts every managed resource.
///
/// D3D8 asks for some bytes back; D3D9 has no partial eviction.
extern "system" fn device_resource_manager_discard_bytes(this: *mut c_void, _bytes: u32) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, evict_managed_resources)
}

extern "system" fn device_get_direct3d(this: *mut c_void, out: *mut *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    let parent = device(this).parent;
    Direct3D8::add_ref(parent);
    write_out(out, parent.cast::<c_void>());
    D3D_OK
}

extern "system" fn device_get_device_caps(this: *mut c_void, out: *mut D3DCAPS8) -> i32 {
    let _api = device_api_lock(this);
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    let mut caps = core::mem::MaybeUninit::<D3DCAPS9>::zeroed();
    let hr = dev!(this, get_device_caps, caps.as_mut_ptr());
    if hr == D3D_OK {
        // SAFETY: the D3D9 call filled the caps, and all-zero bytes are valid caps besides.
        let caps = unsafe { caps.assume_init_ref() };
        // SAFETY: non-null, and per the ABI writable caps; no alignment is assumed.
        unsafe { OutPtr::write_opt(out, caps8(caps)) };
    }
    hr
}

extern "system" fn device_get_display_mode(this: *mut c_void, out: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, get_display_mode, 0, out)
}

/// `GetCreationParameters`: D3D8's `D3DDEVICE_CREATION_PARAMETERS` is D3D9's.
extern "system" fn device_get_creation_parameters(this: *mut c_void, out: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, get_creation_parameters, out)
}

extern "system" fn device_set_cursor_properties(
    this: *mut c_void,
    x: u32,
    y: u32,
    surface: *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, set_cursor_properties, x, y, inner_of(surface))
}

extern "system" fn device_set_cursor_position(this: *mut c_void, x: i32, y: i32, flags: u32) {
    let _api = device_api_lock(this);
    dev!(this, set_cursor_position, x, y, flags);
}

extern "system" fn device_show_cursor(this: *mut c_void, show: i32) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, show_cursor, show)
}

/// Run a D3D9 call that takes present parameters on D3D8's, then write back what it chose.
fn with_present_parameters(
    params: *mut D3DPRESENT_PARAMETERS8,
    call: impl FnOnce(*mut c_void) -> i32,
) -> i32 {
    // SAFETY: per the ABI `params` is null or readable present parameters; no alignment is assumed.
    let Some(mut pp8) = (unsafe { ValueIn::<D3DPRESENT_PARAMETERS8>::read_opt(params.cast()) })
    else {
        return D3DERR_INVALIDCALL;
    };
    let mut pp9 = present_parameters_9(&pp8);
    let hr = call((&raw mut pp9).cast::<c_void>());
    report_present_parameters(&mut pp8, &pp9);
    // SAFETY: `params` was read above, so it is non-null and per the ABI writable.
    unsafe { OutPtr::write_opt(params, pp8) };
    hr
}

extern "system" fn device_create_additional_swap_chain(
    this: *mut c_void,
    params: *mut D3DPRESENT_PARAMETERS8,
    out: *mut *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    null_out(out);
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    let mut chain: *mut c_void = core::ptr::null_mut();
    let hr = with_present_parameters(params, |pp9| {
        dev!(this, create_additional_swap_chain, pp9, &raw mut chain)
    });
    if hr == D3D_OK && !chain.is_null() {
        write_out(
            out,
            SwapChain8::create(chain, this.cast::<Device8>()).cast::<c_void>(),
        );
    }
    hr
}

/// Set on the D3D9 device `device9` the render states whose D3D8 default differs from D3D9's.
fn set_d3d8_defaults(device9: *mut c_void) {
    for (state, value) in D3D8_DEFAULT_STATES {
        d9!(
            IDirect3DDevice9Vtbl,
            device9,
            set_render_state,
            state,
            value
        );
    }
}

/// `Reset`, which sends window messages, in which the game may release the device to zero.
///
/// The hold keeps `this` allocated until the call is through.
extern "system" fn device_reset(this: *mut c_void, params: *mut D3DPRESENT_PARAMETERS8) -> i32 {
    let _api = device_api_lock(this);
    Device8::hold(this.cast::<Device8>());
    let hr = reset(this, params);
    Device8::unhold(this.cast::<Device8>());
    hr
}

/// [`device_reset`] on a device that stays allocated.
fn reset(this: *mut c_void, params: *mut D3DPRESENT_PARAMETERS8) -> i32 {
    let hr = with_present_parameters(params, |pp9| dev!(this, reset, pp9));
    // D3D9 refuses a Reset while the app holds a default-pool resource or an
    // implicit surface with `D3DERR_INVALIDCALL`, as it refuses a malformed
    // one; D3D8 answers that refusal alone with `D3DERR_DEVICELOST`.
    if hr == D3DERR_INVALIDCALL && device(this).private.reset_was_blocked() {
        return D3DERR_DEVICELOST;
    }
    if hr == D3D_OK {
        // D3D9's reset returns the device to its defaults; D3D8's, and the D3D8-only state, follow.
        set_d3d8_defaults(inner(this));
        with_state(this, |s| {
            s.shadow = Shadow::new();
            s.recording = None;
        });
    }
    hr
}

extern "system" fn device_present(
    this: *mut c_void,
    src: *const c_void,
    dst: *const c_void,
    window: *mut c_void,
    dirty: *const c_void,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, present, src, dst, window, dirty)
}

extern "system" fn device_get_back_buffer(
    this: *mut c_void,
    index: u32,
    kind: u32,
    out: *mut *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    // The device's call nulls the pointer on failure; the swap chain's leaves it.
    null_out(out);
    let mut surface: *mut c_void = core::ptr::null_mut();
    let hr = dev!(this, get_back_buffer, 0, index, kind, &raw mut surface);
    hand_out(this, hr, surface, &Kind::Surface, out)
}

extern "system" fn device_get_raster_status(this: *mut c_void, out: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, get_raster_status, 0, out)
}

extern "system" fn device_set_gamma_ramp(this: *mut c_void, flags: u32, ramp: *const c_void) {
    let _api = device_api_lock(this);
    dev!(this, set_gamma_ramp, 0, flags, ramp);
}

extern "system" fn device_get_gamma_ramp(this: *mut c_void, ramp: *mut c_void) {
    let _api = device_api_lock(this);
    dev!(this, get_gamma_ramp, 0, ramp);
}

// ── Resources ──

/// Hand out the D3D8 object of a D3D9 object a create or a getter returned.
fn hand_out(
    this: *mut c_void,
    hr: i32,
    object: *mut c_void,
    kind: &Kind,
    out: *mut *mut c_void,
) -> i32 {
    if hr == D3D_OK {
        write_out(out, wrap(object, kind, this.cast::<Device8>()));
    }
    hr
}

/// A multisampled create call's result as D3D8 gives it.
///
/// `NOTAVAILABLE` for a sample count the format lacks.
///
/// mtld3d's D3D9 refuses such a surface with `INVALIDCALL`; D3D8 answers
/// as `CheckDeviceMultiSampleType` does.
fn sample_count_answer(this: *mut c_void, hr: i32, format: u32, multi_sample: u32) -> i32 {
    if hr != D3DERR_INVALIDCALL || multi_sample == 0 {
        return hr;
    }
    let mut d3d9: *mut c_void = core::ptr::null_mut();
    if dev!(this, get_direct3d, &raw mut d3d9) != D3D_OK {
        return hr;
    }
    let check = d9!(
        IDirect3D9Vtbl,
        d3d9,
        check_device_multi_sample_type,
        0, // the default adapter, mtld3d's only one
        D3DDEVTYPE_HAL,
        format,
        1,
        multi_sample,
        core::ptr::null_mut()
    );
    release9(d3d9);
    if check == D3D_OK {
        hr
    } else {
        D3DERR_NOTAVAILABLE
    }
}

// A D3D8 create call refuses `D3DFMT_UNKNOWN` before it touches `out`; any
// later failure nulls it.

extern "system" fn device_create_texture(
    this: *mut c_void,
    width: u32,
    height: u32,
    levels: u32,
    usage: u32,
    format: u32,
    pool: u32,
    out: *mut *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    if format == D3DFMT_UNKNOWN {
        return D3DERR_INVALIDCALL;
    }
    null_out(out);
    let mut texture: *mut c_void = core::ptr::null_mut();
    let hr = dev!(
        this,
        create_texture,
        width,
        height,
        levels,
        usage,
        format,
        pool,
        &raw mut texture,
        core::ptr::null_mut()
    );
    hand_out(this, hr, texture, &Kind::Texture, out)
}

extern "system" fn device_create_volume_texture(
    this: *mut c_void,
    width: u32,
    height: u32,
    depth: u32,
    levels: u32,
    usage: u32,
    format: u32,
    pool: u32,
    out: *mut *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    if format == D3DFMT_UNKNOWN {
        return D3DERR_INVALIDCALL;
    }
    null_out(out);
    let mut texture: *mut c_void = core::ptr::null_mut();
    let hr = dev!(
        this,
        create_volume_texture,
        width,
        height,
        depth,
        levels,
        usage,
        format,
        pool,
        &raw mut texture,
        core::ptr::null_mut()
    );
    hand_out(this, hr, texture, &Kind::VolumeTexture, out)
}

extern "system" fn device_create_cube_texture(
    this: *mut c_void,
    edge: u32,
    levels: u32,
    usage: u32,
    format: u32,
    pool: u32,
    out: *mut *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    if format == D3DFMT_UNKNOWN {
        return D3DERR_INVALIDCALL;
    }
    null_out(out);
    let mut texture: *mut c_void = core::ptr::null_mut();
    let hr = dev!(
        this,
        create_cube_texture,
        edge,
        levels,
        usage,
        format,
        pool,
        &raw mut texture,
        core::ptr::null_mut()
    );
    hand_out(this, hr, texture, &Kind::CubeTexture, out)
}

extern "system" fn device_create_vertex_buffer(
    this: *mut c_void,
    length: u32,
    usage: u32,
    fvf: u32,
    pool: u32,
    out: *mut *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    null_out(out);
    let mut buffer: *mut c_void = core::ptr::null_mut();
    let hr = dev!(
        this,
        create_vertex_buffer,
        length,
        usage,
        fvf,
        pool,
        &raw mut buffer,
        core::ptr::null_mut()
    );
    hand_out(this, hr, buffer, &Kind::VertexBuffer, out)
}

extern "system" fn device_create_index_buffer(
    this: *mut c_void,
    length: u32,
    usage: u32,
    format: u32,
    pool: u32,
    out: *mut *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    null_out(out);
    let mut buffer: *mut c_void = core::ptr::null_mut();
    let hr = dev!(
        this,
        create_index_buffer,
        length,
        usage,
        format,
        pool,
        &raw mut buffer,
        core::ptr::null_mut()
    );
    hand_out(this, hr, buffer, &Kind::IndexBuffer, out)
}

extern "system" fn device_create_render_target(
    this: *mut c_void,
    width: u32,
    height: u32,
    format: u32,
    multi_sample: u32,
    lockable: i32,
    out: *mut *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    if format == D3DFMT_UNKNOWN {
        return D3DERR_INVALIDCALL;
    }
    null_out(out);
    let mut surface: *mut c_void = core::ptr::null_mut();
    let hr = dev!(
        this,
        create_render_target,
        width,
        height,
        format,
        multi_sample,
        0,
        lockable,
        &raw mut surface,
        core::ptr::null_mut()
    );
    let hr = sample_count_answer(this, hr, format, multi_sample);
    hand_out(this, hr, surface, &Kind::Surface, out)
}

extern "system" fn device_create_depth_stencil_surface(
    this: *mut c_void,
    width: u32,
    height: u32,
    format: u32,
    multi_sample: u32,
    out: *mut *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    if format == D3DFMT_UNKNOWN {
        return D3DERR_INVALIDCALL;
    }
    null_out(out);
    let mut surface: *mut c_void = core::ptr::null_mut();
    let hr = dev!(
        this,
        create_depth_stencil_surface,
        width,
        height,
        format,
        multi_sample,
        0,
        0,
        &raw mut surface,
        core::ptr::null_mut()
    );
    let hr = sample_count_answer(this, hr, format, multi_sample);
    hand_out(this, hr, surface, &Kind::Surface, out)
}

/// `CreateImageSurface`: a system-memory surface, D3D9's offscreen plain one in `SYSTEMMEM`.
extern "system" fn device_create_image_surface(
    this: *mut c_void,
    width: u32,
    height: u32,
    format: u32,
    out: *mut *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    null_out(out);
    let mut surface: *mut c_void = core::ptr::null_mut();
    let hr = create_image_surface9(this, width, height, format, &raw mut surface);
    hand_out(this, hr, surface, &Kind::Surface, out)
}

/// A D3D8 image surface on the D3D9 device behind `this`, into `out`, as a D3D9 surface.
///
/// Made through the D3D9 device's private interface, since D3D8 makes one in
/// every format D3D9's scratch pool takes and D3D9's own create refuses ATI2
/// in system memory; D3D9's system-memory offscreen plain without it.
fn create_image_surface9(
    this: *mut c_void,
    width: u32,
    height: u32,
    format: u32,
    out: *mut *mut c_void,
) -> i32 {
    device(this)
        .private
        .create_image_surface(width, height, format, out)
        .unwrap_or_else(|| {
            dev!(
                this,
                create_offscreen_plain_surface,
                width,
                height,
                format,
                D3DPOOL_SYSTEMMEM,
                out,
                core::ptr::null_mut()
            )
        })
}

extern "system" fn device_update_texture(
    this: *mut c_void,
    src: *mut c_void,
    dst: *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, update_texture, inner_of(src), inner_of(dst))
}

extern "system" fn device_get_front_buffer(this: *mut c_void, dst: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, get_front_buffer_data, 0, inner_of(dst))
}

/// `SetRenderTarget`: D3D9's two calls, after D3D8's depth-surface check.
///
/// A null `target` keeps the current one. D3D8 refuses a depth surface
/// smaller than the target or of another sample count, and sets nothing.
extern "system" fn device_set_render_target(
    this: *mut c_void,
    target: *mut c_void,
    depth: *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    let (target9, depth9) = (inner_of(target), inner_of(depth));
    if !depth9.is_null() && !depth_covers(this, target9, depth9) {
        return D3DERR_INVALIDCALL;
    }
    if !target9.is_null() {
        let hr = dev!(this, set_render_target, 0, target9);
        if hr != D3D_OK {
            return hr;
        }
    }
    dev!(this, set_depth_stencil_surface, depth9)
}

/// The description of D3D9 surface `surface`, or `None` if D3D9 gives none.
fn surface_desc(surface: *mut c_void) -> Option<D3DSURFACE_DESC> {
    let mut desc = empty_surface_desc();
    let hr = d9!(IDirect3DSurface9Vtbl, surface, get_desc, &raw mut desc);
    (hr == D3D_OK).then_some(desc)
}

/// The description of the device's render target 0.
fn current_target_desc(this: *mut c_void) -> Option<D3DSURFACE_DESC> {
    let mut current: *mut c_void = core::ptr::null_mut();
    if dev!(this, get_render_target, 0, &raw mut current) != D3D_OK {
        return None;
    }
    let desc = surface_desc(current);
    release9(current);
    desc
}

/// Whether D3D9 depth surface `depth9` covers render target `target9`.
///
/// A null `target9` stands for the current target.
fn depth_covers(this: *mut c_void, target9: *mut c_void, depth9: *mut c_void) -> bool {
    let target_desc = if target9.is_null() {
        current_target_desc(this)
    } else {
        surface_desc(target9)
    };
    let (Some(target), Some(depth)) = (target_desc, surface_desc(depth9)) else {
        return false;
    };
    depth.width >= target.width
        && depth.height >= target.height
        && depth.multi_sample_type == target.multi_sample_type
}

extern "system" fn device_get_render_target(this: *mut c_void, out: *mut *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    null_out(out);
    let mut surface: *mut c_void = core::ptr::null_mut();
    let hr = dev!(this, get_render_target, 0, &raw mut surface);
    hand_out(this, hr, surface, &Kind::Surface, out)
}

extern "system" fn device_get_depth_stencil_surface(
    this: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    null_out(out);
    let mut surface: *mut c_void = core::ptr::null_mut();
    let hr = dev!(this, get_depth_stencil_surface, &raw mut surface);
    hand_out(this, hr, surface, &Kind::Surface, out)
}

extern "system" fn device_get_texture(this: *mut c_void, stage: u32, out: *mut *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    null_out(out);
    let mut texture: *mut c_void = core::ptr::null_mut();
    let hr = dev!(this, get_texture, stage, &raw mut texture);
    if hr == D3D_OK {
        write_out(out, wrap_resource(texture, this.cast::<Device8>()));
    }
    hr
}

extern "system" fn device_set_texture(this: *mut c_void, stage: u32, texture: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, set_texture, stage, inner_of(texture))
}

extern "system" fn device_set_stream_source(
    this: *mut c_void,
    stream: u32,
    buffer: *mut c_void,
    stride: u32,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, set_stream_source, stream, inner_of(buffer), 0, stride)
}

extern "system" fn device_get_stream_source(
    this: *mut c_void,
    stream: u32,
    out: *mut *mut c_void,
    stride: *mut u32,
) -> i32 {
    let _api = device_api_lock(this);
    null_out(out);
    let mut buffer: *mut c_void = core::ptr::null_mut();
    let mut offset = 0;
    let hr = dev!(
        this,
        get_stream_source,
        stream,
        &raw mut buffer,
        &raw mut offset,
        stride
    );
    hand_out(this, hr, buffer, &Kind::VertexBuffer, out)
}

/// `SetIndices`: D3D8 gives the base vertex index here; D3D9 takes it with each indexed draw.
extern "system" fn device_set_indices(
    this: *mut c_void,
    buffer: *mut c_void,
    base_vertex: u32,
) -> i32 {
    let _api = device_api_lock(this);
    let hr = dev!(this, set_indices, inner_of(buffer));
    if hr == D3D_OK {
        with_state(this, |s| s.set_shadow(&ShadowSlot::BaseVertex, base_vertex));
    }
    hr
}

extern "system" fn device_get_indices(
    this: *mut c_void,
    out: *mut *mut c_void,
    base_vertex: *mut u32,
) -> i32 {
    let _api = device_api_lock(this);
    null_out(out);
    let mut buffer: *mut c_void = core::ptr::null_mut();
    let hr = dev!(this, get_indices, &raw mut buffer);
    if hr == D3D_OK {
        let base = with_state(this, |s| s.shadow.get(&ShadowSlot::BaseVertex));
        crate::com::write_u32(base_vertex, base);
    }
    hand_out(this, hr, buffer, &Kind::IndexBuffer, out)
}

// ── Drawing ──

extern "system" fn device_begin_scene(this: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, begin_scene)
}

extern "system" fn device_end_scene(this: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, end_scene)
}

extern "system" fn device_clear(
    this: *mut c_void,
    count: u32,
    rects: *const c_void,
    flags: u32,
    color: u32,
    z: f32,
    stencil: u32,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, clear, count, rects, flags, color, z, stencil)
}

extern "system" fn device_draw_primitive(
    this: *mut c_void,
    kind: u32,
    start: u32,
    count: u32,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, draw_primitive, kind, start, count)
}

extern "system" fn device_draw_indexed_primitive(
    this: *mut c_void,
    kind: u32,
    min_index: u32,
    vertices: u32,
    start: u32,
    count: u32,
) -> i32 {
    let _api = device_api_lock(this);
    let base = with_state(this, |s| s.shadow.get(&ShadowSlot::BaseVertex));
    dev!(
        this,
        draw_indexed_primitive,
        kind,
        base.cast_signed(),
        min_index,
        vertices,
        start,
        count
    )
}

extern "system" fn device_draw_primitive_up(
    this: *mut c_void,
    kind: u32,
    count: u32,
    data: *const c_void,
    stride: u32,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, draw_primitive_up, kind, count, data, stride)
}

/// `DrawIndexedPrimitiveUP`, after which the base vertex of `SetIndices` is 0.
extern "system" fn device_draw_indexed_primitive_up(
    this: *mut c_void,
    kind: u32,
    min_index: u32,
    vertices: u32,
    count: u32,
    indices: *const c_void,
    index_format: u32,
    data: *const c_void,
    stride: u32,
) -> i32 {
    let _api = device_api_lock(this);
    let hr = dev!(
        this,
        draw_indexed_primitive_up,
        kind,
        min_index,
        vertices,
        count,
        indices,
        index_format,
        data,
        stride
    );
    if hr == D3D_OK {
        // Like D3D9, D3D8 unbinds the index buffer after an indexed UP draw,
        // and its base vertex with it. A state block being recorded does
        // not take the change.
        with_state(this, |s| s.shadow.set(&ShadowSlot::BaseVertex, 0));
    }
    hr
}

/// `ProcessVertices`: D3D9 also takes a declaration, which D3D8's current vertex shader gives.
extern "system" fn device_process_vertices(
    this: *mut c_void,
    src_start: u32,
    dst_index: u32,
    count: u32,
    dst: *mut c_void,
    flags: u32,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(
        this,
        process_vertices,
        src_start,
        dst_index,
        count,
        inner_of(dst),
        core::ptr::null_mut(),
        flags
    )
}

extern "system" fn device_draw_rect_patch(
    this: *mut c_void,
    handle: u32,
    segments: *const f32,
    info: *const c_void,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, draw_rect_patch, handle, segments, info)
}

extern "system" fn device_draw_tri_patch(
    this: *mut c_void,
    handle: u32,
    segments: *const f32,
    info: *const c_void,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, draw_tri_patch, handle, segments, info)
}

extern "system" fn device_delete_patch(this: *mut c_void, handle: u32) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, delete_patch, handle)
}

// ── Fixed-function state D3D8 and D3D9 share ──

extern "system" fn device_set_transform(
    this: *mut c_void,
    kind: u32,
    matrix: *const c_void,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, set_transform, kind, matrix)
}

extern "system" fn device_get_transform(this: *mut c_void, kind: u32, matrix: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, get_transform, kind, matrix)
}

extern "system" fn device_multiply_transform(
    this: *mut c_void,
    kind: u32,
    matrix: *const c_void,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, multiply_transform, kind, matrix)
}

/// `SetViewport`: D3D9's, after D3D8's check that the viewport lies inside the render target.
extern "system" fn device_set_viewport(this: *mut c_void, viewport: *const c_void) -> i32 {
    let _api = device_api_lock(this);
    // SAFETY: per the D3D8 ABI `viewport` is null or a readable
    // `D3DVIEWPORT8`, laid out as `D3DVIEWPORT9`; no alignment is assumed.
    let Some(vp) = (unsafe { ValueIn::<D3DVIEWPORT9>::read_opt(viewport) }) else {
        return D3DERR_INVALIDCALL;
    };
    let Some(target) = current_target_desc(this) else {
        return D3DERR_INVALIDCALL;
    };
    if u64::from(vp.x) + u64::from(vp.width) > u64::from(target.width)
        || u64::from(vp.y) + u64::from(vp.height) > u64::from(target.height)
    {
        return D3DERR_INVALIDCALL;
    }
    dev!(this, set_viewport, viewport)
}

extern "system" fn device_get_viewport(this: *mut c_void, viewport: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, get_viewport, viewport)
}

extern "system" fn device_set_material(this: *mut c_void, material: *const c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, set_material, material)
}

extern "system" fn device_get_material(this: *mut c_void, material: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, get_material, material)
}

extern "system" fn device_set_light(this: *mut c_void, index: u32, light: *const c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, set_light, index, light)
}

extern "system" fn device_get_light(this: *mut c_void, index: u32, light: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, get_light, index, light)
}

extern "system" fn device_light_enable(this: *mut c_void, index: u32, enable: i32) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, light_enable, index, enable)
}

extern "system" fn device_get_light_enable(this: *mut c_void, index: u32, enable: *mut i32) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, get_light_enable, index, enable)
}

extern "system" fn device_set_clip_plane(this: *mut c_void, index: u32, plane: *const f32) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, set_clip_plane, index, plane)
}

extern "system" fn device_get_clip_plane(this: *mut c_void, index: u32, plane: *mut f32) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, get_clip_plane, index, plane)
}

extern "system" fn device_set_clip_status(this: *mut c_void, status: *const c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, set_clip_status, status)
}

extern "system" fn device_get_clip_status(this: *mut c_void, status: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, get_clip_status, status)
}

/// `ValidateDevice`: D3D9's answer, except that D3D8 validates every filter.
///
/// D3D8 reports one pass for any `D3DTSS_*FILTER` value; D3D9 refuses some
/// combinations, and the device draws them with the filter it supports.
extern "system" fn device_validate_device(this: *mut c_void, passes: *mut u32) -> i32 {
    let _api = device_api_lock(this);
    let hr = dev!(this, validate_device, passes);
    if hr == D3DERR_UNSUPPORTEDTEXTUREFILTER {
        write_u32(passes, 1);
        return D3D_OK;
    }
    hr
}

/// `GetInfo`: the driver statistics D3D8's debug runtime gathered, which this one does not.
///
/// The identifiers below 4 were never defined (`E_FAIL`); the defined ones
/// are not gathered (`S_FALSE`, D3D8's answer for statistics it lacks).
extern "system" fn device_get_info(
    this: *mut c_void,
    id: u32,
    _data: *mut c_void,
    _size: u32,
) -> i32 {
    let _api = device_api_lock(this);
    mtld3d_shared::log_once_warn!(target: LOG_TARGET, "IDirect3DDevice8::GetInfo({id}): no statistics are gathered → S_FALSE");
    if id < 4 { E_FAIL } else { S_FALSE }
}

extern "system" fn device_set_palette_entries(
    this: *mut c_void,
    palette: u32,
    entries: *const c_void,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, set_palette_entries, palette, entries)
}

extern "system" fn device_get_palette_entries(
    this: *mut c_void,
    palette: u32,
    entries: *mut c_void,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, get_palette_entries, palette, entries)
}

extern "system" fn device_set_current_texture_palette(this: *mut c_void, palette: u32) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, set_current_texture_palette, palette)
}

extern "system" fn device_get_current_texture_palette(this: *mut c_void, palette: *mut u32) -> i32 {
    let _api = device_api_lock(this);
    dev!(this, get_current_texture_palette, palette)
}
