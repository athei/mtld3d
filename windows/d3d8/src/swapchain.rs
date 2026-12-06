//! `IDirect3DSwapChain8`: an additional swap chain, over a D3D9 one.
//!
//! D3D8 hands a swap chain out once, from `CreateAdditionalSwapChain`, and
//! has no call that finds it again, so its object is made there and lives as
//! long as the D3D9 swap chain's public count: `AddRef` and `Release` go
//! through, and the object is freed when that count reaches zero.

use core::ffi::c_void;

use mtld3d_shared::VtableThis;
use mtld3d_types::{
    D3DERR_INVALIDCALL, Guid, IDirect3DSwapChain8Vtbl, IDirect3DSwapChain9Vtbl,
    IID_IDIRECT3DSWAPCHAIN8, IUnknownVtbl8,
};

use crate::{
    api_lock::{ApiGuard, PrivateInterface},
    com::{add_ref9, query_interface, release9},
    device::Device8,
    resource::{Kind, wrap},
};

/// An `IDirect3DSwapChain8` over the D3D9 swap chain `inner`.
#[repr(C)]
pub struct SwapChain8 {
    vtbl: *const IDirect3DSwapChain8Vtbl,
    inner: *mut c_void,
    device: *mut Device8,
    /// The private interface of `inner`, through which its entry points take the API lock.
    private: PrivateInterface,
}

impl SwapChain8 {
    /// A swap chain object over `inner`, taking over the reference it carries.
    pub fn create(inner: *mut c_void, device: *mut Device8) -> *mut Self {
        Device8::hold(device);
        Box::into_raw(Box::new(Self {
            vtbl: &raw const VTBL,
            inner,
            device,
            private: Device8::child_private(device, inner),
        }))
    }
}

/// Hold the API lock that covers the D3D9 swap chain behind `this` for an entry point.
fn swapchain_api_lock(this: *mut c_void) -> ApiGuard {
    // SAFETY: vtable thunk; `this` is a live `SwapChain8`.
    unsafe { VtableThis::<SwapChain8>::new(this) }
        .private
        .enter()
}

static VTBL: IDirect3DSwapChain8Vtbl = IDirect3DSwapChain8Vtbl {
    unknown: IUnknownVtbl8 {
        query_interface: swapchain_query_interface,
        add_ref: swapchain_add_ref,
        release: swapchain_release,
    },
    present: swapchain_present,
    get_back_buffer: swapchain_get_back_buffer,
};

/// The D3D9 swap chain and the device behind `this`.
fn parts(this: *mut c_void) -> (*mut c_void, *mut Device8) {
    // SAFETY: vtable thunk; `this` is a live `SwapChain8`.
    let chain = unsafe { VtableThis::<SwapChain8>::new(this) };
    (chain.inner, chain.device)
}

extern "system" fn swapchain_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    let _api = swapchain_api_lock(this);
    query_interface(
        this,
        riid,
        out,
        &[IID_IDIRECT3DSWAPCHAIN8],
        swapchain_add_ref,
    )
}

extern "system" fn swapchain_add_ref(this: *mut c_void) -> u32 {
    let _api = swapchain_api_lock(this);
    add_ref9(parts(this).0)
}

extern "system" fn swapchain_release(this: *mut c_void) -> u32 {
    let _api = swapchain_api_lock(this);
    let (inner, device) = parts(this);
    let left = release9(inner);
    if left == 0 {
        // SAFETY: the last public reference is gone and D3D8 has no call that
        // hands the swap chain out again; it was made by `Box::into_raw`.
        drop(unsafe { Box::from_raw(this.cast::<SwapChain8>()) });
        Device8::child_released(device);
        Device8::unhold(device);
    }
    left
}

extern "system" fn swapchain_present(
    this: *mut c_void,
    src: *const c_void,
    dst: *const c_void,
    window: *mut c_void,
    dirty: *const c_void,
) -> i32 {
    let _api = swapchain_api_lock(this);
    d9!(
        IDirect3DSwapChain9Vtbl,
        parts(this).0,
        present,
        src,
        dst,
        window as usize,
        dirty,
        0
    )
}

extern "system" fn swapchain_get_back_buffer(
    this: *mut c_void,
    index: u32,
    kind: u32,
    out: *mut *mut c_void,
) -> i32 {
    let _api = swapchain_api_lock(this);
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    let (inner, device) = parts(this);
    let mut surface: *mut c_void = core::ptr::null_mut();
    let hr = d9!(
        IDirect3DSwapChain9Vtbl,
        inner,
        get_back_buffer,
        index,
        kind,
        &raw mut surface
    );
    if hr == mtld3d_types::D3D_OK {
        crate::com::write_out(out, wrap(surface, &Kind::Surface, device));
    }
    hr
}
