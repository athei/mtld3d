//! `IMtld3dPrivate`: what the D3D8 frontend asks of the D3D9 objects it stands for.
//!
//! The frontend is `d3d8.dll` on the PE build and the `d3d8` crate linked
//! into `libd3d9.dylib` on the native one; both reach this interface the
//! same way. The device and every child object answer `QueryInterface` for
//! [`IID_IMTLD3DPRIVATE`] with a small object of its own, made for the query
//! (a tear-off). Through it the frontend reads whether the device's last
//! `Reset` was refused for the resources still held, which D3D8 answers
//! with `D3DERR_DEVICELOST`, and enters and leaves the reentrant API lock
//! that covers the object, so a D3D8 call that makes several D3D9 calls is
//! atomic on a `D3DCREATE_MULTITHREADED` device. It also locks a surface for
//! reading whatever its pool and usage, which D3D8's `CopyRects` reads a
//! texture level of video memory through where D3D9 locks none and renders
//! into none of its format. The lock is entered here,
//! in `d3d9.dll`, and handed across as an opaque token, so its layout never
//! leaves this image. On a device without the flag the lock calls do
//! nothing, as [`crate::device::device_api_lock`] does. A device also
//! creates D3D8's image surfaces through it: system-memory plains in every
//! format the scratch pool takes, which D3D9's own create does not make
//! (ATI2 among them), and learns through it how many of its references are
//! the frontend's own, which it counts out when it decides whether an
//! application still holds it.
//!
//! The tear-off holds no reference on its object: the frontend keeps one per
//! object it wraps for as long as the object lives, and a reference would
//! keep the object alive forever. It is valid while its object lives.

use core::{
    ffi::c_void,
    sync::atomic::{AtomicU32, Ordering},
};

use mtld3d_core::api_lock::ApiGuard;
use mtld3d_shared::{ValueIn, VtableThis};
use mtld3d_types::{
    D3D_OK, D3DERR_INVALIDCALL, D3DLOCKED_RECT, E_NOINTERFACE, Guid, IID_IMTLD3DPRIVATE,
    IID_IUNKNOWN, IMtld3dPrivateVtbl, IUnknownVtbl8,
};

/// What an object's tear-off does, in the object's own terms.
pub struct PrivateOps {
    /// Enter the API lock that covers the object, the way its own entry points do.
    pub enter: fn(*mut c_void) -> ApiGuard,
    /// Whether the object is a device whose last `Reset` was refused for the resources held.
    pub reset_was_blocked: fn(*mut c_void) -> bool,
    /// Lock the object, a surface, `D3DLOCK_READONLY` whatever its pool and usage.
    pub lock_rect_for_read: fn(*mut c_void, *mut D3DLOCKED_RECT, *const c_void) -> i32,
    /// Create a D3D8 image surface on the object's device: width, height, format, out slot.
    pub create_image_surface: fn(*mut c_void, u32, u32, u32, *mut *mut c_void) -> i32,
    /// The frontend released a reference on the object, a device; what it still holds.
    pub frontend_released: fn(*mut c_void, FrontendHold),
}

/// What the D3D8 frontend holds of a D3D9 device, and whom to tell when a child lets go of it.
#[derive(Clone, Copy)]
pub struct FrontendHold {
    /// References of the frontend's own.
    pub hidden: u32,
    /// Called with `context` after a child gave a reference back and others are left.
    ///
    /// Inside the device's API lock, from the decision that references are
    /// left to the call's return: `context` lives as long as the frontend's
    /// own references, and another thread could give those back in between.
    pub child_released: unsafe extern "system" fn(*mut c_void),
    pub context: *mut c_void,
}

impl PrivateOps {
    /// A child object's operations: its lock, and nothing of what a device or a surface does.
    pub const fn child(enter: fn(*mut c_void) -> ApiGuard) -> Self {
        Self {
            enter,
            reset_was_blocked: never_blocked,
            lock_rect_for_read: no_lock_for_read,
            create_image_surface: no_image_surface,
            frontend_released: not_a_device,
        }
    }
}

/// `QueryInterface` for an object that answers for `accepted` and for `IMtld3dPrivate`.
///
/// [`crate::com_ref::com_query_interface`] for every other interface.
///
/// # Safety
/// As [`crate::com_ref::com_query_interface`]'s; `ops` operate on `this`.
pub unsafe fn query_interface(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
    accepted: &[Guid],
    add_ref: extern "system" fn(*mut c_void) -> u32,
    name: &'static str,
    ops: PrivateOps,
) -> i32 {
    // SAFETY: `riid` is the caller's read-only GUID pointer or null, per the
    // contract; no alignment is assumed.
    let asks_private =
        unsafe { ValueIn::<Guid>::read_opt(riid.cast()) } == Some(IID_IMTLD3DPRIVATE);
    if asks_private && !ppv.is_null() {
        let tear_off = Box::new(TearOff {
            vtbl: &raw const VTBL,
            refs: AtomicU32::new(1),
            object: this,
            ops,
        });
        crate::write_out(ppv, Box::into_raw(tear_off).cast::<c_void>());
        return D3D_OK;
    }
    // SAFETY: the caller's contract is `com_query_interface`'s.
    unsafe { crate::com_ref::com_query_interface(this, riid, ppv, accepted, add_ref, name) }
}

/// An `IMtld3dPrivate` over `object`, freed at its last `Release`.
#[repr(C)]
struct TearOff {
    vtbl: *const IMtld3dPrivateVtbl,
    refs: AtomicU32,
    object: *mut c_void,
    ops: PrivateOps,
}

static VTBL: IMtld3dPrivateVtbl = IMtld3dPrivateVtbl {
    unknown: IUnknownVtbl8 {
        query_interface: tear_off_query_interface,
        add_ref: tear_off_add_ref,
        release: tear_off_release,
    },
    reset_was_blocked: tear_off_reset_was_blocked,
    enter_api_lock: tear_off_enter_api_lock,
    leave_api_lock: tear_off_leave_api_lock,
    lock_rect_for_read: tear_off_lock_rect_for_read,
    create_image_surface: tear_off_create_image_surface,
    frontend_released: tear_off_frontend_released,
};

const fn never_blocked(_object: *mut c_void) -> bool {
    false
}

/// A child object's answer to a frontend release: only a device has a display to give back.
const fn not_a_device(_object: *mut c_void, _hold: FrontendHold) {}

/// The read lock of an object that is not a surface: there is nothing to lock.
fn no_lock_for_read(
    _object: *mut c_void,
    _locked: *mut D3DLOCKED_RECT,
    _rect: *const c_void,
) -> i32 {
    mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
        "IMtld3dPrivate::LockRectForRead on an object that is not a surface → INVALIDCALL");
    D3DERR_INVALIDCALL
}

/// A child object's answer to an image-surface create: only a device makes surfaces.
fn no_image_surface(
    _object: *mut c_void,
    _width: u32,
    _height: u32,
    _format: u32,
    out: *mut *mut c_void,
) -> i32 {
    mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
        "IMtld3dPrivate::CreateImageSurface on a child object → INVALIDCALL (only a device creates one)");
    crate::null_out(out);
    D3DERR_INVALIDCALL
}

/// The tear-off `this` names.
const fn tear_off<'a>(this: *mut c_void) -> VtableThis<'a, TearOff> {
    // SAFETY: vtable thunk; `this` is a live `TearOff`, the only object with this vtable.
    unsafe { VtableThis::<TearOff>::new(this) }
}

/// `QueryInterface` on the tear-off: itself for `IMtld3dPrivate`, its object for `IUnknown`.
///
/// `IUnknown` is the object's identity, so it is the object's own
/// `QueryInterface` that answers it, with a reference of the caller's own on
/// the object. Nothing else is answered.
extern "system" fn tear_off_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: `riid` is null or the caller's readable GUID per the COM ABI; no
    // alignment is assumed.
    let iid = unsafe { ValueIn::<Guid>::read_opt(riid.cast()) };
    if iid == Some(IID_IMTLD3DPRIVATE) && !ppv.is_null() {
        tear_off_add_ref(this);
        crate::write_out(ppv, this);
        return D3D_OK;
    }
    if iid == Some(IID_IUNKNOWN) {
        let object = tear_off(this).object;
        // SAFETY: the tear-off is valid only while its object lives, so
        // `object` is a live COM object, whose first field is its vtable pointer.
        let vtbl = unsafe { object.cast::<*const IUnknownVtbl8>().read() };
        // SAFETY: a live object's vtable pointer is valid and opens with `IUnknown`.
        let vtbl = unsafe { &*vtbl };
        // SAFETY: the object's own `QueryInterface`, with the caller's arguments.
        return unsafe { (vtbl.query_interface)(object, riid, ppv) };
    }
    crate::null_out(ppv);
    E_NOINTERFACE
}

extern "system" fn tear_off_add_ref(this: *mut c_void) -> u32 {
    tear_off(this).refs.fetch_add(1, Ordering::AcqRel) + 1
}

extern "system" fn tear_off_release(this: *mut c_void) -> u32 {
    let left = tear_off(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone, so nothing reaches the tear-off
        // again; `query_interface` made it with `Box::into_raw`.
        drop(unsafe { Box::from_raw(this.cast::<TearOff>()) });
    }
    left
}

extern "system" fn tear_off_reset_was_blocked(this: *mut c_void) -> i32 {
    let tear_off = tear_off(this);
    i32::from((tear_off.ops.reset_was_blocked)(tear_off.object))
}

extern "system" fn tear_off_enter_api_lock(this: *mut c_void) -> *mut c_void {
    let tear_off = tear_off(this);
    (tear_off.ops.enter)(tear_off.object)
        .into_raw()
        .cast_mut()
        .cast::<c_void>()
}

extern "system" fn tear_off_lock_rect_for_read(
    this: *mut c_void,
    locked: *mut D3DLOCKED_RECT,
    rect: *const c_void,
) -> i32 {
    let tear_off = tear_off(this);
    (tear_off.ops.lock_rect_for_read)(tear_off.object, locked, rect)
}

extern "system" fn tear_off_create_image_surface(
    this: *mut c_void,
    width: u32,
    height: u32,
    format: u32,
    out: *mut *mut c_void,
) -> i32 {
    let tear_off = tear_off(this);
    (tear_off.ops.create_image_surface)(tear_off.object, width, height, format, out)
}

extern "system" fn tear_off_frontend_released(
    this: *mut c_void,
    hidden: u32,
    child_released: unsafe extern "system" fn(*mut c_void),
    context: *mut c_void,
) {
    let tear_off = tear_off(this);
    let hold = FrontendHold {
        hidden,
        child_released,
        context,
    };
    (tear_off.ops.frontend_released)(tear_off.object, hold);
}

extern "system" fn tear_off_leave_api_lock(_this: *mut c_void, token: *mut c_void) {
    // SAFETY: per the interface's contract `token` is what `enter_api_lock`
    // returned on this thread, handed back once.
    drop(unsafe { ApiGuard::from_raw(token.cast_const().cast()) });
}
