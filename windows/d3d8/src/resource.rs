//! The D3D8 resources, surfaces and volumes: one object for each D3D9 one.
//!
//! A [`Child8`] stands for a D3D9 texture, buffer, surface or volume. Its
//! reference count is the D3D9 object's: `AddRef` and `Release` go straight
//! through, so the two agree on when the object dies, which D3D9 decides. The
//! child is stored in the D3D9 object through its [`Keeper`], found again by
//! every call that hands the D3D9 object back, and freed as the D3D9 object
//! is destroyed.

use core::ffi::c_void;

use mtld3d_core::d3d8::{lock_rect_fits, surface_desc8, volume_desc8};
use mtld3d_shared::{OutPtr, ValueIn, VtableThis};
use mtld3d_types::{
    D3D_OK, D3DERR_INVALIDCALL, D3DLOCKED_BOX, D3DLOCKED_RECT, D3DPRESENT_PARAMETERS,
    D3DPRESENTFLAG_LOCKABLE_BACKBUFFER, D3DRTYPE_CUBETEXTURE, D3DRTYPE_INDEXBUFFER,
    D3DRTYPE_SURFACE, D3DRTYPE_TEXTURE, D3DRTYPE_VERTEXBUFFER, D3DRTYPE_VOLUME,
    D3DRTYPE_VOLUMETEXTURE, D3DSURFACE_DESC, D3DSURFACE_DESC8, D3DVOLUME_DESC, D3DVOLUME_DESC8,
    E_NOINTERFACE, Guid, IDirect3DBaseTexture8Slots, IDirect3DBaseTexture9Head,
    IDirect3DBuffer8Vtbl, IDirect3DCubeTexture8Vtbl, IDirect3DCubeTexture9Vtbl,
    IDirect3DIndexBuffer9Vtbl, IDirect3DPrivateData9Head, IDirect3DResource8Slots,
    IDirect3DResource9Head, IDirect3DSurface8Vtbl, IDirect3DSurface9Vtbl, IDirect3DSwapChain9Vtbl,
    IDirect3DTexture8Vtbl, IDirect3DTexture9Vtbl, IDirect3DVertexBuffer9Vtbl, IDirect3DVolume8Vtbl,
    IDirect3DVolume9Vtbl, IDirect3DVolumeTexture8Vtbl, IDirect3DVolumeTexture9Vtbl,
    IID_IDIRECT3DBASETEXTURE8, IID_IDIRECT3DBASETEXTURE9, IID_IDIRECT3DCUBETEXTURE8,
    IID_IDIRECT3DINDEXBUFFER8, IID_IDIRECT3DRESOURCE8, IID_IDIRECT3DSURFACE8,
    IID_IDIRECT3DSWAPCHAIN9, IID_IDIRECT3DTEXTURE8, IID_IDIRECT3DTEXTURE9,
    IID_IDIRECT3DVERTEXBUFFER8, IID_IDIRECT3DVOLUME8, IID_IDIRECT3DVOLUMETEXTURE8, IUnknownVtbl8,
};

use crate::{
    LOG_TARGET,
    api_lock::{ApiGuard, PrivateInterface},
    com::{
        Keeper, add_ref9, null_out, query_interface, read_iid, release9, store_keeper,
        stored_owner, write_out,
    },
    device::{self, Device8},
};

/// Which D3D8 interface a [`Child8`] presents.
pub enum Kind {
    Texture,
    CubeTexture,
    VolumeTexture,
    VertexBuffer,
    IndexBuffer,
    Surface,
    Volume,
}

impl Kind {
    /// The kind of a D3D9 resource of type `resource_type` (`D3DRTYPE_*`).
    const fn of_type(resource_type: u32) -> Option<Self> {
        match resource_type {
            D3DRTYPE_TEXTURE => Some(Self::Texture),
            D3DRTYPE_CUBETEXTURE => Some(Self::CubeTexture),
            D3DRTYPE_VOLUMETEXTURE => Some(Self::VolumeTexture),
            D3DRTYPE_VERTEXBUFFER => Some(Self::VertexBuffer),
            D3DRTYPE_INDEXBUFFER => Some(Self::IndexBuffer),
            D3DRTYPE_SURFACE => Some(Self::Surface),
            D3DRTYPE_VOLUME => Some(Self::Volume),
            _ => None,
        }
    }

    /// The vtable a child of this kind carries.
    const fn vtbl(&self) -> *const c_void {
        match self {
            Self::Texture => (&raw const TEXTURE_VTBL).cast(),
            Self::CubeTexture => (&raw const CUBE_TEXTURE_VTBL).cast(),
            Self::VolumeTexture => (&raw const VOLUME_TEXTURE_VTBL).cast(),
            Self::VertexBuffer => (&raw const VERTEX_BUFFER_VTBL).cast(),
            Self::IndexBuffer => (&raw const INDEX_BUFFER_VTBL).cast(),
            Self::Surface => (&raw const SURFACE_VTBL).cast(),
            Self::Volume => (&raw const VOLUME_VTBL).cast(),
        }
    }
}

/// A D3D8 texture, buffer, surface or volume over the D3D9 object `inner`.
#[repr(C)]
pub struct Child8 {
    vtbl: *const c_void,
    keeper: Keeper,
    inner: *mut c_void,
    /// The device that made the D3D9 object, which outlives every public reference to it.
    device: *mut Device8,
    /// The private interface of `inner`, through which its entry points take the API lock.
    private: PrivateInterface,
}

/// Give a [`Child8`] back to the allocator, once its D3D9 object is destroyed.
///
/// # Safety
///
/// `child` was made by [`wrap`] and nothing reaches it any more.
unsafe fn free_child(child: *mut c_void) {
    // SAFETY: per the contract, a `Box`ed `Child8` no one reaches again.
    let child = unsafe { Box::from_raw(child.cast::<Child8>()) };
    Device8::unhold(child.device);
}

/// The D3D8 object for D3D9 object `inner`, of kind `kind`, made if it has none yet.
///
/// `inner` carries a reference the caller hands over, which becomes the
/// reference the returned object carries: the two share one count. Null for
/// a null `inner`.
///
/// Runs inside an entry point, under the API lock, so two threads that ask
/// for the same object get one.
pub fn wrap(inner: *mut c_void, kind: &Kind, device: *mut Device8) -> *mut c_void {
    if inner.is_null() {
        return core::ptr::null_mut();
    }
    if let Some(owner) = stored_owner(inner) {
        return owner;
    }
    Device8::hold(device);
    let mut child = Box::new(Child8 {
        vtbl: kind.vtbl(),
        keeper: Keeper::new(core::ptr::null_mut(), free_child),
        inner,
        device,
        private: Device8::child_private(device, inner),
    });
    let owner = (&raw mut *child).cast::<c_void>();
    child.keeper = Keeper::new(owner, free_child);
    let child = Box::into_raw(child);
    // SAFETY: `child` is the live allocation `Box::into_raw` just returned.
    let keeper = unsafe { &raw mut (*child).keeper };
    store_keeper(inner, keeper);
    child.cast::<c_void>()
}

/// The D3D8 object for D3D9 resource `inner`, of whatever kind its type says.
pub fn wrap_resource(inner: *mut c_void, device: *mut Device8) -> *mut c_void {
    if inner.is_null() {
        return core::ptr::null_mut();
    }
    let resource_type = d9!(IDirect3DResource9Head, inner, get_type);
    let Some(kind) = Kind::of_type(resource_type) else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "d3d8: a D3D9 resource of unknown type {resource_type} → handed out as none"
        );
        release9(inner);
        return core::ptr::null_mut();
    };
    wrap(inner, &kind, device)
}

/// The D3D9 object behind the D3D8 object `this`, or null for a null `this`.
///
/// `this` is null or a [`Child8`] an application was handed.
pub fn inner_of(this: *mut c_void) -> *mut c_void {
    if this.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: non-null, and per the D3D8 ABI an object this library handed out.
    unsafe { VtableThis::<Child8>::new(this) }.inner
}

/// Hold the API lock that covers the D3D9 object behind `this` for an entry point.
///
/// Every entry point of a [`Child8`] binds this as its first statement. The
/// lock is the D3D9 object's own, so a texture whose device is gone or going
/// still finds it.
fn child_api_lock(this: *mut c_void) -> ApiGuard {
    // SAFETY: vtable thunk; `this` is a live `Child8`.
    unsafe { VtableThis::<Child8>::new(this) }.private.enter()
}

/// The device behind the D3D8 object `this`.
fn device_of(this: *mut c_void) -> *mut Device8 {
    // SAFETY: vtable thunk; `this` is a live `Child8`.
    unsafe { VtableThis::<Child8>::new(this) }.device
}

// ── IUnknown, and the slots every resource, surface and volume shares ──

/// `QueryInterface` answering for `iids` besides `IUnknown`.
fn child_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
    iids: &[Guid],
) -> i32 {
    query_interface(this, riid, out, iids, child_add_ref)
}

extern "system" fn child_add_ref(this: *mut c_void) -> u32 {
    let _api = child_api_lock(this);
    add_ref9(inner_of(this))
}

extern "system" fn child_release(this: *mut c_void) -> u32 {
    let _api = child_api_lock(this);
    let device = device_of(this);
    // The release may destroy the D3D9 object, and with it `this` and its hold on the device.
    Device8::hold(device);
    let left = release9(inner_of(this));
    if left == 0 {
        Device8::child_released(device);
    }
    Device8::unhold(device);
    left
}

extern "system" fn child_get_device(this: *mut c_void, out: *mut *mut c_void) -> i32 {
    let _api = child_api_lock(this);
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    let device = device_of(this);
    // A texture that moved to another device outlives this one; once it is
    // torn down there is none to hand out, as D3D9's `GetDevice` answers then.
    if Device8::is_torn_down(device) {
        null_out(out);
        return D3DERR_INVALIDCALL;
    }
    device::add_ref(device);
    write_out(out, device.cast::<c_void>());
    D3D_OK
}

extern "system" fn child_set_private_data(
    this: *mut c_void,
    guid: *const Guid,
    data: *const c_void,
    size: u32,
    flags: u32,
) -> i32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DPrivateData9Head,
        inner_of(this),
        set_private_data,
        guid,
        data,
        size,
        flags
    )
}

extern "system" fn child_get_private_data(
    this: *mut c_void,
    guid: *const Guid,
    data: *mut c_void,
    size: *mut u32,
) -> i32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DPrivateData9Head,
        inner_of(this),
        get_private_data,
        guid,
        data,
        size
    )
}

extern "system" fn child_free_private_data(this: *mut c_void, guid: *const Guid) -> i32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DPrivateData9Head,
        inner_of(this),
        free_private_data,
        guid
    )
}

extern "system" fn child_set_priority(this: *mut c_void, priority: u32) -> u32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DResource9Head,
        inner_of(this),
        set_priority,
        priority
    )
}

extern "system" fn child_get_priority(this: *mut c_void) -> u32 {
    let _api = child_api_lock(this);
    d9!(IDirect3DResource9Head, inner_of(this), get_priority)
}

extern "system" fn child_pre_load(this: *mut c_void) {
    let _api = child_api_lock(this);
    d9!(IDirect3DResource9Head, inner_of(this), pre_load);
}

extern "system" fn child_get_type(this: *mut c_void) -> u32 {
    let _api = child_api_lock(this);
    d9!(IDirect3DResource9Head, inner_of(this), get_type)
}

extern "system" fn child_set_lod(this: *mut c_void, lod: u32) -> u32 {
    let _api = child_api_lock(this);
    d9!(IDirect3DBaseTexture9Head, inner_of(this), set_lod, lod)
}

extern "system" fn child_get_lod(this: *mut c_void) -> u32 {
    let _api = child_api_lock(this);
    d9!(IDirect3DBaseTexture9Head, inner_of(this), get_lod)
}

extern "system" fn child_get_level_count(this: *mut c_void) -> u32 {
    let _api = child_api_lock(this);
    d9!(IDirect3DBaseTexture9Head, inner_of(this), get_level_count)
}

const RESOURCE_SLOTS: IDirect3DResource8Slots = IDirect3DResource8Slots {
    get_device: child_get_device,
    set_private_data: child_set_private_data,
    get_private_data: child_get_private_data,
    free_private_data: child_free_private_data,
    set_priority: child_set_priority,
    get_priority: child_get_priority,
    pre_load: child_pre_load,
    get_type: child_get_type,
};

const BASE_TEXTURE_SLOTS: IDirect3DBaseTexture8Slots = IDirect3DBaseTexture8Slots {
    set_lod: child_set_lod,
    get_lod: child_get_lod,
    get_level_count: child_get_level_count,
};

/// An `IUnknown` block whose `QueryInterface` is `query_interface`.
const fn unknown(
    query_interface: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
) -> IUnknownVtbl8 {
    IUnknownVtbl8 {
        query_interface,
        add_ref: child_add_ref,
        release: child_release,
    }
}

/// Write a surface description `GetLevelDesc` or `GetDesc` filled, as D3D8's.
fn write_surface_desc(hr: i32, desc: &D3DSURFACE_DESC, out: *mut D3DSURFACE_DESC8) -> i32 {
    if hr == D3D_OK {
        // SAFETY: per the D3D8 ABI `out` is null (skipped) or a writable description.
        unsafe { OutPtr::write_opt(out, surface_desc8(desc)) };
    }
    hr
}

/// Write a volume description `GetLevelDesc` or `GetDesc` filled, as D3D8's.
fn write_volume_desc(hr: i32, desc: &D3DVOLUME_DESC, out: *mut D3DVOLUME_DESC8) -> i32 {
    if hr == D3D_OK {
        // SAFETY: per the D3D8 ABI `out` is null (skipped) or a writable description.
        unsafe { OutPtr::write_opt(out, volume_desc8(desc)) };
    }
    hr
}

pub const fn empty_surface_desc() -> D3DSURFACE_DESC {
    D3DSURFACE_DESC {
        format: 0,
        resource_type: 0,
        usage: 0,
        pool: 0,
        multi_sample_type: 0,
        multi_sample_quality: 0,
        width: 0,
        height: 0,
    }
}

const fn empty_volume_desc() -> D3DVOLUME_DESC {
    D3DVOLUME_DESC {
        format: 0,
        resource_type: 0,
        usage: 0,
        pool: 0,
        width: 0,
        height: 0,
        depth: 0,
    }
}

/// Hand the D3D8 object for D3D9 object `inner` out through `out`, as a getter does.
fn hand_out(
    hr: i32,
    inner: *mut c_void,
    kind: &Kind,
    device: *mut Device8,
    out: *mut *mut c_void,
) -> i32 {
    if hr == D3D_OK {
        write_out(out, wrap(inner, kind, device));
    }
    hr
}

// ── IDirect3DTexture8 ──

extern "system" fn texture_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    let _api = child_api_lock(this);
    child_query_interface(
        this,
        riid,
        out,
        &[
            IID_IDIRECT3DRESOURCE8,
            IID_IDIRECT3DBASETEXTURE8,
            IID_IDIRECT3DTEXTURE8,
        ],
    )
}

extern "system" fn texture_get_level_desc(
    this: *mut c_void,
    level: u32,
    out: *mut D3DSURFACE_DESC8,
) -> i32 {
    let _api = child_api_lock(this);
    let mut desc = empty_surface_desc();
    let hr = d9!(
        IDirect3DTexture9Vtbl,
        inner_of(this),
        get_level_desc,
        level,
        &raw mut desc
    );
    write_surface_desc(hr, &desc, out)
}

extern "system" fn texture_get_surface_level(
    this: *mut c_void,
    level: u32,
    out: *mut *mut c_void,
) -> i32 {
    let _api = child_api_lock(this);
    null_out(out);
    let mut surface: *mut c_void = core::ptr::null_mut();
    let hr = d9!(
        IDirect3DTexture9Vtbl,
        inner_of(this),
        get_surface_level,
        level,
        &raw mut surface
    );
    hand_out(hr, surface, &Kind::Surface, device_of(this), out)
}

extern "system" fn texture_lock_rect(
    this: *mut c_void,
    level: u32,
    locked: *mut D3DLOCKED_RECT,
    rect: *const c_void,
    flags: u32,
) -> i32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DTexture9Vtbl,
        inner_of(this),
        lock_rect,
        level,
        locked,
        rect,
        flags
    )
}

extern "system" fn texture_unlock_rect(this: *mut c_void, level: u32) -> i32 {
    let _api = child_api_lock(this);
    d9!(IDirect3DTexture9Vtbl, inner_of(this), unlock_rect, level)
}

extern "system" fn texture_add_dirty_rect(this: *mut c_void, rect: *const c_void) -> i32 {
    let _api = child_api_lock(this);
    d9!(IDirect3DTexture9Vtbl, inner_of(this), add_dirty_rect, rect)
}

static TEXTURE_VTBL: IDirect3DTexture8Vtbl = IDirect3DTexture8Vtbl {
    unknown: unknown(texture_query_interface),
    resource: RESOURCE_SLOTS,
    base: BASE_TEXTURE_SLOTS,
    get_level_desc: texture_get_level_desc,
    get_surface_level: texture_get_surface_level,
    lock_rect: texture_lock_rect,
    unlock_rect: texture_unlock_rect,
    add_dirty_rect: texture_add_dirty_rect,
};

// ── IDirect3DCubeTexture8 ──

extern "system" fn cube_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    let _api = child_api_lock(this);
    child_query_interface(
        this,
        riid,
        out,
        &[
            IID_IDIRECT3DRESOURCE8,
            IID_IDIRECT3DBASETEXTURE8,
            IID_IDIRECT3DCUBETEXTURE8,
        ],
    )
}

extern "system" fn cube_get_level_desc(
    this: *mut c_void,
    level: u32,
    out: *mut D3DSURFACE_DESC8,
) -> i32 {
    let _api = child_api_lock(this);
    let mut desc = empty_surface_desc();
    let hr = d9!(
        IDirect3DCubeTexture9Vtbl,
        inner_of(this),
        get_level_desc,
        level,
        (&raw mut desc).cast::<c_void>()
    );
    write_surface_desc(hr, &desc, out)
}

extern "system" fn cube_get_cube_map_surface(
    this: *mut c_void,
    face: u32,
    level: u32,
    out: *mut *mut c_void,
) -> i32 {
    let _api = child_api_lock(this);
    null_out(out);
    let mut surface: *mut c_void = core::ptr::null_mut();
    let hr = d9!(
        IDirect3DCubeTexture9Vtbl,
        inner_of(this),
        get_cube_map_surface,
        face,
        level,
        &raw mut surface
    );
    hand_out(hr, surface, &Kind::Surface, device_of(this), out)
}

/// Level `level` of face `face` of D3D9 cube texture `cube9`, referenced; null if none.
fn cube_face(cube9: *mut c_void, face: u32, level: u32) -> *mut c_void {
    let mut surface: *mut c_void = core::ptr::null_mut();
    let hr = d9!(
        IDirect3DCubeTexture9Vtbl,
        cube9,
        get_cube_map_surface,
        face,
        level,
        &raw mut surface
    );
    if hr == D3D_OK {
        surface
    } else {
        core::ptr::null_mut()
    }
}

/// `LockRect`: the face's, locked as D3D8 locks a cube face (`lock_checked`).
extern "system" fn cube_lock_rect(
    this: *mut c_void,
    face: u32,
    level: u32,
    locked: *mut D3DLOCKED_RECT,
    rect: *const c_void,
    flags: u32,
) -> i32 {
    let _api = child_api_lock(this);
    let surface = cube_face(inner_of(this), face, level);
    let mut desc = empty_surface_desc();
    let hr = if surface.is_null() {
        D3DERR_INVALIDCALL
    } else {
        d9!(IDirect3DSurface9Vtbl, surface, get_desc, &raw mut desc)
    };
    let hr = if hr == D3D_OK {
        lock_checked(surface, &desc, locked, rect, flags)
    } else {
        // SAFETY: per the D3D8 ABI `locked` is null or a writable `D3DLOCKED_RECT`.
        unsafe {
            OutPtr::write_opt(
                locked,
                D3DLOCKED_RECT {
                    pitch: 0,
                    bits: core::ptr::null_mut(),
                },
            );
        }
        hr
    };
    if !surface.is_null() {
        d9!(IUnknownVtbl8, surface, release);
    }
    hr
}

/// `UnlockRect`: the face's, which D3D8 refuses for a face that is not locked.
extern "system" fn cube_unlock_rect(this: *mut c_void, face: u32, level: u32) -> i32 {
    let _api = child_api_lock(this);
    let surface = cube_face(inner_of(this), face, level);
    if surface.is_null() {
        return D3DERR_INVALIDCALL;
    }
    let hr = d9!(IDirect3DSurface9Vtbl, surface, unlock_rect);
    d9!(IUnknownVtbl8, surface, release);
    hr
}

extern "system" fn cube_add_dirty_rect(this: *mut c_void, face: u32, rect: *const c_void) -> i32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DCubeTexture9Vtbl,
        inner_of(this),
        add_dirty_rect,
        face,
        rect
    )
}

static CUBE_TEXTURE_VTBL: IDirect3DCubeTexture8Vtbl = IDirect3DCubeTexture8Vtbl {
    unknown: unknown(cube_query_interface),
    resource: RESOURCE_SLOTS,
    base: BASE_TEXTURE_SLOTS,
    get_level_desc: cube_get_level_desc,
    get_cube_map_surface: cube_get_cube_map_surface,
    lock_rect: cube_lock_rect,
    unlock_rect: cube_unlock_rect,
    add_dirty_rect: cube_add_dirty_rect,
};

// ── IDirect3DVolumeTexture8 ──

extern "system" fn volume_texture_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    let _api = child_api_lock(this);
    child_query_interface(
        this,
        riid,
        out,
        &[
            IID_IDIRECT3DRESOURCE8,
            IID_IDIRECT3DBASETEXTURE8,
            IID_IDIRECT3DVOLUMETEXTURE8,
        ],
    )
}

extern "system" fn volume_texture_get_level_desc(
    this: *mut c_void,
    level: u32,
    out: *mut D3DVOLUME_DESC8,
) -> i32 {
    let _api = child_api_lock(this);
    let mut desc = empty_volume_desc();
    let hr = d9!(
        IDirect3DVolumeTexture9Vtbl,
        inner_of(this),
        get_level_desc,
        level,
        (&raw mut desc).cast::<c_void>()
    );
    write_volume_desc(hr, &desc, out)
}

extern "system" fn volume_texture_get_volume_level(
    this: *mut c_void,
    level: u32,
    out: *mut *mut c_void,
) -> i32 {
    let _api = child_api_lock(this);
    null_out(out);
    let mut volume: *mut c_void = core::ptr::null_mut();
    let hr = d9!(
        IDirect3DVolumeTexture9Vtbl,
        inner_of(this),
        get_volume_level,
        level,
        &raw mut volume
    );
    hand_out(hr, volume, &Kind::Volume, device_of(this), out)
}

extern "system" fn volume_texture_lock_box(
    this: *mut c_void,
    level: u32,
    locked: *mut D3DLOCKED_BOX,
    bounds: *const c_void,
    flags: u32,
) -> i32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DVolumeTexture9Vtbl,
        inner_of(this),
        lock_box,
        level,
        locked,
        bounds,
        flags
    )
}

extern "system" fn volume_texture_unlock_box(this: *mut c_void, level: u32) -> i32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DVolumeTexture9Vtbl,
        inner_of(this),
        unlock_box,
        level
    )
}

extern "system" fn volume_texture_add_dirty_box(this: *mut c_void, bounds: *const c_void) -> i32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DVolumeTexture9Vtbl,
        inner_of(this),
        add_dirty_box,
        bounds
    )
}

static VOLUME_TEXTURE_VTBL: IDirect3DVolumeTexture8Vtbl = IDirect3DVolumeTexture8Vtbl {
    unknown: unknown(volume_texture_query_interface),
    resource: RESOURCE_SLOTS,
    base: BASE_TEXTURE_SLOTS,
    get_level_desc: volume_texture_get_level_desc,
    get_volume_level: volume_texture_get_volume_level,
    lock_box: volume_texture_lock_box,
    unlock_box: volume_texture_unlock_box,
    add_dirty_box: volume_texture_add_dirty_box,
};

// ── IDirect3DVertexBuffer8 and IDirect3DIndexBuffer8 ──

extern "system" fn vertex_buffer_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    let _api = child_api_lock(this);
    child_query_interface(
        this,
        riid,
        out,
        &[IID_IDIRECT3DRESOURCE8, IID_IDIRECT3DVERTEXBUFFER8],
    )
}

extern "system" fn vertex_buffer_lock(
    this: *mut c_void,
    offset: u32,
    size: u32,
    data: *mut *mut u8,
    flags: u32,
) -> i32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DVertexBuffer9Vtbl,
        inner_of(this),
        lock,
        offset,
        size,
        data.cast::<*mut c_void>(),
        flags
    )
}

extern "system" fn vertex_buffer_unlock(this: *mut c_void) -> i32 {
    let _api = child_api_lock(this);
    d9!(IDirect3DVertexBuffer9Vtbl, inner_of(this), unlock)
}

/// `GetDesc`: D3D8's `D3DVERTEXBUFFER_DESC` is D3D9's.
extern "system" fn vertex_buffer_get_desc(this: *mut c_void, out: *mut c_void) -> i32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DVertexBuffer9Vtbl,
        inner_of(this),
        get_desc,
        out.cast()
    )
}

static VERTEX_BUFFER_VTBL: IDirect3DBuffer8Vtbl = IDirect3DBuffer8Vtbl {
    unknown: unknown(vertex_buffer_query_interface),
    resource: RESOURCE_SLOTS,
    lock: vertex_buffer_lock,
    unlock: vertex_buffer_unlock,
    get_desc: vertex_buffer_get_desc,
};

extern "system" fn index_buffer_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    let _api = child_api_lock(this);
    child_query_interface(
        this,
        riid,
        out,
        &[IID_IDIRECT3DRESOURCE8, IID_IDIRECT3DINDEXBUFFER8],
    )
}

extern "system" fn index_buffer_lock(
    this: *mut c_void,
    offset: u32,
    size: u32,
    data: *mut *mut u8,
    flags: u32,
) -> i32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DIndexBuffer9Vtbl,
        inner_of(this),
        lock,
        offset,
        size,
        data.cast::<*mut c_void>(),
        flags
    )
}

extern "system" fn index_buffer_unlock(this: *mut c_void) -> i32 {
    let _api = child_api_lock(this);
    d9!(IDirect3DIndexBuffer9Vtbl, inner_of(this), unlock)
}

/// `GetDesc`: D3D8's `D3DINDEXBUFFER_DESC` is D3D9's.
extern "system" fn index_buffer_get_desc(this: *mut c_void, out: *mut c_void) -> i32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DIndexBuffer9Vtbl,
        inner_of(this),
        get_desc,
        out.cast()
    )
}

static INDEX_BUFFER_VTBL: IDirect3DBuffer8Vtbl = IDirect3DBuffer8Vtbl {
    unknown: unknown(index_buffer_query_interface),
    resource: RESOURCE_SLOTS,
    lock: index_buffer_lock,
    unlock: index_buffer_unlock,
    get_desc: index_buffer_get_desc,
};

// ── IDirect3DSurface8 and IDirect3DVolume8 ──

/// `GetContainer` of a surface or volume: the device, or the texture holding it.
///
/// As D3D8 does: a texture's level asks its texture for the interface, and
/// any other surface or volume asks the device. D3D9 is asked only whether
/// a texture holds it.
fn get_container(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
    get: fn(*mut c_void, &Guid, &mut *mut c_void) -> i32,
) -> i32 {
    null_out(out);
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    if read_iid(riid).is_none() {
        return D3DERR_INVALIDCALL;
    }
    let device = device_of(this);
    let mut container: *mut c_void = core::ptr::null_mut();
    if get(inner_of(this), &IID_IDIRECT3DBASETEXTURE9, &mut container) != D3D_OK {
        // Not a texture's: D3D8 names the device as the container, where
        // D3D9 names a back buffer's swap chain.
        return d9!(
            IUnknownVtbl8,
            device.cast::<c_void>(),
            query_interface,
            riid,
            out
        );
    }
    let texture = wrap_resource(container, device);
    if texture.is_null() {
        return E_NOINTERFACE;
    }
    let hr = d9!(IUnknownVtbl8, texture, query_interface, riid, out);
    d9!(IUnknownVtbl8, texture, release);
    hr
}

extern "system" fn surface_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    let _api = child_api_lock(this);
    child_query_interface(this, riid, out, &[IID_IDIRECT3DSURFACE8])
}

fn surface_container9(inner: *mut c_void, iid: &Guid, out: &mut *mut c_void) -> i32 {
    d9!(IDirect3DSurface9Vtbl, inner, get_container, iid, out)
}

extern "system" fn surface_get_container(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    let _api = child_api_lock(this);
    get_container(this, riid, out, surface_container9)
}

extern "system" fn surface_get_desc(this: *mut c_void, out: *mut D3DSURFACE_DESC8) -> i32 {
    let _api = child_api_lock(this);
    let mut desc = empty_surface_desc();
    let hr = d9!(
        IDirect3DSurface9Vtbl,
        inner_of(this),
        get_desc,
        &raw mut desc
    );
    write_surface_desc(hr, &desc, out)
}

/// `LockRect`: D3D9's, after the checks D3D8 makes first.
///
/// D3D8 never locks a multisampled surface. A surface other than a 2D
/// texture's level (an image surface, a cube face, a render target) refuses
/// a rectangle that is empty or leaves the surface, where D3D9 clamps it,
/// and a failed lock of one zeroes `locked`.
extern "system" fn surface_lock_rect(
    this: *mut c_void,
    locked: *mut D3DLOCKED_RECT,
    rect: *const c_void,
    flags: u32,
) -> i32 {
    let _api = child_api_lock(this);
    let mut desc = empty_surface_desc();
    let hr = d9!(
        IDirect3DSurface9Vtbl,
        inner_of(this),
        get_desc,
        &raw mut desc
    );
    if hr != D3D_OK || desc.multi_sample_type != 0 {
        return D3DERR_INVALIDCALL;
    }
    let mut texture: *mut c_void = core::ptr::null_mut();
    let texture_level = d9!(
        IDirect3DSurface9Vtbl,
        inner_of(this),
        get_container,
        &IID_IDIRECT3DTEXTURE9,
        &raw mut texture
    ) == D3D_OK;
    if texture_level {
        d9!(IUnknownVtbl8, texture, release);
        return d9!(
            IDirect3DSurface9Vtbl,
            inner_of(this),
            lock_rect,
            locked,
            rect,
            flags
        );
    }
    if unlockable_back_buffer(inner_of(this)) {
        let empty = D3DLOCKED_RECT {
            pitch: 0,
            bits: core::ptr::null_mut(),
        };
        // SAFETY: per the D3D8 ABI `locked` is null or a writable `D3DLOCKED_RECT`.
        unsafe { OutPtr::write_opt(locked, empty) };
        return D3DERR_INVALIDCALL;
    }
    lock_checked(inner_of(this), &desc, locked, rect, flags)
}

/// Whether D3D9 surface `surface9` is a back buffer D3D8 refuses to lock.
///
/// That is one of a swap chain made without
/// `D3DPRESENTFLAG_LOCKABLE_BACKBUFFER`. D3D8 locks no such back buffer, not
/// even `D3DLOCK_READONLY`, which mtld3d's D3D9 lets through.
fn unlockable_back_buffer(surface9: *mut c_void) -> bool {
    let mut swap_chain: *mut c_void = core::ptr::null_mut();
    if d9!(
        IDirect3DSurface9Vtbl,
        surface9,
        get_container,
        &IID_IDIRECT3DSWAPCHAIN9,
        &raw mut swap_chain
    ) != D3D_OK
    {
        return false;
    }
    let mut pp = D3DPRESENT_PARAMETERS {
        back_buffer_width: 0,
        back_buffer_height: 0,
        back_buffer_format: 0,
        back_buffer_count: 0,
        multi_sample_type: 0,
        multi_sample_quality: 0,
        swap_effect: 0,
        device_window: 0,
        windowed: 0,
        enable_auto_depth_stencil: 0,
        auto_depth_stencil_format: 0,
        flags: 0,
        full_screen_refresh_rate_in_hz: 0,
        presentation_interval: 0,
    };
    let hr = d9!(
        IDirect3DSwapChain9Vtbl,
        swap_chain,
        get_present_parameters,
        (&raw mut pp).cast::<c_void>()
    );
    d9!(IUnknownVtbl8, swap_chain, release);
    hr == D3D_OK && pp.flags & D3DPRESENTFLAG_LOCKABLE_BACKBUFFER == 0
}

/// Lock D3D9 surface `surface9`, described by `desc`, as D3D8 locks a non-texture surface.
///
/// That is any surface but a 2D texture's level. A rectangle that is empty
/// or leaves the surface is refused, and a failed lock zeroes `locked`.
fn lock_checked(
    surface9: *mut c_void,
    desc: &D3DSURFACE_DESC,
    locked: *mut D3DLOCKED_RECT,
    rect: *const c_void,
    flags: u32,
) -> i32 {
    // SAFETY: per the D3D8 ABI `rect` is null or a readable `RECT`, four
    // `LONG`s; no alignment is assumed.
    let fits = unsafe { ValueIn::<[i32; 4]>::read_opt(rect) }
        .is_none_or(|r| lock_rect_fits(r, desc.width, desc.height));
    let hr = if fits {
        d9!(
            IDirect3DSurface9Vtbl,
            surface9,
            lock_rect,
            locked,
            rect,
            flags
        )
    } else {
        D3DERR_INVALIDCALL
    };
    if hr != D3D_OK {
        let empty = D3DLOCKED_RECT {
            pitch: 0,
            bits: core::ptr::null_mut(),
        };
        // SAFETY: per the D3D8 ABI `locked` is null or a writable
        // `D3DLOCKED_RECT`.
        unsafe { OutPtr::write_opt(locked, empty) };
    }
    hr
}

extern "system" fn surface_unlock_rect(this: *mut c_void) -> i32 {
    let _api = child_api_lock(this);
    d9!(IDirect3DSurface9Vtbl, inner_of(this), unlock_rect)
}

static SURFACE_VTBL: IDirect3DSurface8Vtbl = IDirect3DSurface8Vtbl {
    unknown: unknown(surface_query_interface),
    get_device: child_get_device,
    set_private_data: child_set_private_data,
    get_private_data: child_get_private_data,
    free_private_data: child_free_private_data,
    get_container: surface_get_container,
    get_desc: surface_get_desc,
    lock_rect: surface_lock_rect,
    unlock_rect: surface_unlock_rect,
};

extern "system" fn volume_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    let _api = child_api_lock(this);
    child_query_interface(this, riid, out, &[IID_IDIRECT3DVOLUME8])
}

fn volume_container9(inner: *mut c_void, iid: &Guid, out: &mut *mut c_void) -> i32 {
    d9!(IDirect3DVolume9Vtbl, inner, get_container, iid, out)
}

extern "system" fn volume_get_container(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    let _api = child_api_lock(this);
    get_container(this, riid, out, volume_container9)
}

extern "system" fn volume_get_desc(this: *mut c_void, out: *mut D3DVOLUME_DESC8) -> i32 {
    let _api = child_api_lock(this);
    let mut desc = empty_volume_desc();
    let hr = d9!(
        IDirect3DVolume9Vtbl,
        inner_of(this),
        get_desc,
        &raw mut desc
    );
    write_volume_desc(hr, &desc, out)
}

extern "system" fn volume_lock_box(
    this: *mut c_void,
    locked: *mut D3DLOCKED_BOX,
    bounds: *const c_void,
    flags: u32,
) -> i32 {
    let _api = child_api_lock(this);
    d9!(
        IDirect3DVolume9Vtbl,
        inner_of(this),
        lock_box,
        locked,
        bounds,
        flags
    )
}

extern "system" fn volume_unlock_box(this: *mut c_void) -> i32 {
    let _api = child_api_lock(this);
    d9!(IDirect3DVolume9Vtbl, inner_of(this), unlock_box)
}

static VOLUME_VTBL: IDirect3DVolume8Vtbl = IDirect3DVolume8Vtbl {
    unknown: unknown(volume_query_interface),
    get_device: child_get_device,
    set_private_data: child_set_private_data,
    get_private_data: child_get_private_data,
    free_private_data: child_free_private_data,
    get_container: volume_get_container,
    get_desc: volume_get_desc,
    lock_box: volume_lock_box,
    unlock_box: volume_unlock_box,
};
