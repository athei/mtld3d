//! The D3D9 API lock, entered through the D3D9 object a D3D8 object stands for.
//!
//! A D3D9 device made with `D3DCREATE_MULTITHREADED` serialises its entry
//! points and its children's on a reentrant lock. Every D3D8 entry point
//! enters that same lock first, through the `IMtld3dPrivate` interface of
//! its own D3D9 object, so the D3D9 calls one D3D8 call makes run as one
//! unit for every other thread, and the state this library keeps beside the
//! D3D9 device needs no lock of its own. A D3D8 child enters through its own
//! D3D9 object, never through its device: a D3D9 texture can be called
//! during or after its device's final `Release`, and carries the lock itself.
//!
//! The interface is asked for once per object. Every device asks for it when
//! it is made, since it also answers why a `Reset` was refused; a child asks
//! when it is wrapped, and only on a multithreaded device. On any other
//! device the application calls from one thread, and an entry point pays a
//! flag test and takes no lock. `CopyRects` asks a source surface for it to
//! lock a level D3D9 locks only when dynamic.

use core::ffi::c_void;

use mtld3d_types::{
    D3DERR_INVALIDCALL, D3DLOCKED_RECT, D3DRECT, IID_IMTLD3DPRIVATE, IMtld3dPrivateVtbl,
    IUnknownVtbl8,
};

/// The `IMtld3dPrivate` interface of a D3D9 object, or none.
///
/// None from a `d3d9.dll` that is not mtld3d's, and for a child of a device
/// without `D3DCREATE_MULTITHREADED`. Holds one reference on the interface,
/// which holds none on its object: it lives as long as the D3D8 object that
/// keeps it, which dies with the D3D9 object. `CopyRects` asks a source
/// surface for one on any device and drops it at the end of the call.
pub struct PrivateInterface(*mut c_void);

impl PrivateInterface {
    /// No interface: the lock calls do nothing, and no `Reset` reads as refused for held resources.
    pub const NONE: Self = Self(core::ptr::null_mut());

    /// The interface of the live D3D9 object `object9`, or [`Self::NONE`] if it has none.
    pub fn query(object9: *mut c_void) -> Self {
        let mut private: *mut c_void = core::ptr::null_mut();
        let hr = d9!(
            IUnknownVtbl8,
            object9,
            query_interface,
            &IID_IMTLD3DPRIVATE,
            &raw mut private
        );
        if hr != mtld3d_types::D3D_OK || private.is_null() {
            mtld3d_shared::log_once_warn!(
                target: crate::LOG_TARGET,
                "d3d8: the D3D9 object answers no IMtld3dPrivate ({hr:#x}) → no API lock, D3D9's Reset answers pass on"
            );
            return Self::NONE;
        }
        Self(private)
    }

    /// Whether the D3D9 object answered one.
    pub const fn is_some(&self) -> bool {
        !self.0.is_null()
    }

    /// Hold the API lock that covers the D3D9 object until the guard drops.
    ///
    /// The guard keeps the interface alive until it leaves, since a `Release`
    /// in the call it covers may free the D3D8 object that holds this one.
    pub fn enter(&self) -> ApiGuard {
        if self.0.is_null() {
            return ApiGuard::NOOP;
        }
        d9!(IUnknownVtbl8, self.0, add_ref);
        let token = d9!(IMtld3dPrivateVtbl, self.0, enter_api_lock);
        ApiGuard {
            private: self.0,
            token,
        }
    }

    /// Whether the D3D9 device's last `Reset` was refused for the resources still held.
    ///
    /// False without the interface, so D3D9's answer passes on as it is.
    pub fn reset_was_blocked(&self) -> bool {
        !self.0.is_null() && d9!(IMtld3dPrivateVtbl, self.0, reset_was_blocked) != 0
    }

    /// Tell the D3D9 device a reference on it was given back and `hidden` of the rest are ours.
    ///
    /// From then on it calls `child_released` with `context`, inside its API
    /// lock, whenever a child gave a reference back and others are left.
    /// Nothing without the interface.
    pub fn frontend_released(
        &self,
        hidden: u32,
        child_released: extern "system" fn(*mut c_void),
        context: *mut c_void,
    ) {
        if !self.0.is_null() {
            d9!(
                IMtld3dPrivateVtbl,
                self.0,
                frontend_released,
                hidden,
                child_released,
                context
            );
        }
    }

    /// Lock the D3D9 surface `D3DLOCK_READONLY` whatever its pool and usage.
    ///
    /// `rect` of it, or all of it for `None`. The surface's `UnlockRect` ends
    /// the lock. `D3DERR_INVALIDCALL` without the interface, and from an
    /// object that is not a surface.
    pub fn lock_rect_for_read(&self, locked: &mut D3DLOCKED_RECT, rect: Option<&D3DRECT>) -> i32 {
        if self.0.is_null() {
            return D3DERR_INVALIDCALL;
        }
        let rect: *const D3DRECT = rect.map_or(core::ptr::null(), core::ptr::from_ref);
        d9!(
            IMtld3dPrivateVtbl,
            self.0,
            lock_rect_for_read,
            locked,
            rect.cast()
        )
    }

    /// The D3D9 device's answer to D3D8's `CreateImageSurface`, or `None` without the interface.
    ///
    /// A system-memory offscreen plain surface into `out`, made in every
    /// format the scratch pool takes, as D3D8 makes one.
    pub fn create_image_surface(
        &self,
        width: u32,
        height: u32,
        format: u32,
        out: *mut *mut c_void,
    ) -> Option<i32> {
        (!self.0.is_null()).then(|| {
            d9!(
                IMtld3dPrivateVtbl,
                self.0,
                create_image_surface,
                width,
                height,
                format,
                out
            )
        })
    }
}

impl Drop for PrivateInterface {
    fn drop(&mut self) {
        if !self.0.is_null() {
            d9!(IUnknownVtbl8, self.0, release);
        }
    }
}

/// One level of the D3D9 API lock, left when the guard drops.
#[must_use = "bind to `_api`; `let _ = ...` leaves the lock at once"]
pub struct ApiGuard {
    /// The interface that entered, with a reference of the guard's own; null for [`Self::NOOP`].
    private: *mut c_void,
    /// What `enter_api_lock` handed back, given to `leave_api_lock` once.
    token: *mut c_void,
}

impl ApiGuard {
    /// The guard of an object without the lock: dropping it does nothing.
    pub const NOOP: Self = Self {
        private: core::ptr::null_mut(),
        token: core::ptr::null_mut(),
    };
}

impl Drop for ApiGuard {
    fn drop(&mut self) {
        if self.private.is_null() {
            return;
        }
        d9!(IMtld3dPrivateVtbl, self.private, leave_api_lock, self.token);
        d9!(IUnknownVtbl8, self.private, release);
    }
}
