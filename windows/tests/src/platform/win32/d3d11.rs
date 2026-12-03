//! A minimal Direct3D 11 device, for the tests that open a texture it shares.
//!
//! An extended D3D9 device opens a texture a Direct3D 11 device of the same
//! process shared through its global handle, so a test of that needs the
//! other runtime in the process. This is the least of it: a hardware device,
//! a shared BGRA render-target texture and its handle, and a clear that
//! returns once the GPU has finished it. `d3d11.dll` is loaded by name rather
//! than imported, so a Wine without it fails the tests that ask for a device
//! and no other, and every method is called through its vtable slot, which the
//! Direct3D 11 ABI fixes.

use core::{ffi::c_void, marker::PhantomData};
use std::time::{Duration, Instant};

use mtld3d_types::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_OK, D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE,
    D3D11_QUERY_DESC, D3D11_QUERY_EVENT, D3D11_RESOURCE_MISC_SHARED, D3D11_SDK_VERSION,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC, Guid,
    ID3D11DEVICE_CREATE_QUERY_SLOT, ID3D11DEVICE_CREATE_RENDER_TARGET_VIEW_SLOT,
    ID3D11DEVICE_CREATE_TEXTURE2D_SLOT, ID3D11DEVICECONTEXT_CLEAR_RENDER_TARGET_VIEW_SLOT,
    ID3D11DEVICECONTEXT_END_SLOT, ID3D11DEVICECONTEXT_FLUSH_SLOT,
    ID3D11DEVICECONTEXT_GET_DATA_SLOT, IDXGIRESOURCE_GET_SHARED_HANDLE_SLOT, IID_IDXGIRESOURCE,
    IUNKNOWN_QUERY_INTERFACE_SLOT, IUNKNOWN_RELEASE_SLOT, S_FALSE,
};

use super::{library_export, load_library, module_loaded};

/// How long [`D3d11Device::clear`] waits for its event query before it fails the test.
const GPU_WAIT_LIMIT: Duration = Duration::from_secs(10);

/// A hardware Direct3D 11 device and its immediate context.
pub struct D3d11Device {
    device: *mut c_void,
    context: *mut c_void,
}

/// An `ID3D11Texture2D` a [`D3d11Device`] created.
pub struct D3d11Texture<'d> {
    texture: *mut c_void,
    _device: PhantomData<&'d D3d11Device>,
}

impl D3d11Device {
    /// A hardware device on the default adapter, at the runtime's default feature levels.
    ///
    /// `d3d11.dll` stays loaded for the rest of the process once this has
    /// loaded it: the runtime's own threads can outlive the device that
    /// started them, and an unload would take their code away under them.
    ///
    /// # Panics
    /// Panics when `d3d11.dll` does not load, exports no `D3D11CreateDevice`,
    /// or the create fails, with its `HRESULT` in the message.
    #[must_use]
    pub fn create() -> Self {
        let module = load_library(c"d3d11.dll").expect("LoadLibraryA(d3d11.dll)");
        let entry = library_export(module, c"D3D11CreateDevice");
        assert!(!entry.is_null(), "d3d11.dll exports no D3D11CreateDevice");
        // SAFETY: `entry` is d3d11's `D3D11CreateDevice`, whose signature is
        // the function-pointer type it is turned into.
        let create = unsafe {
            core::mem::transmute::<
                *mut c_void,
                unsafe extern "system" fn(
                    adapter: *mut c_void,
                    driver_type: u32,
                    software: usize,
                    flags: u32,
                    feature_levels: *const u32,
                    feature_level_count: u32,
                    sdk_version: u32,
                    device: *mut *mut c_void,
                    feature_level: *mut u32,
                    context: *mut *mut c_void,
                ) -> i32,
            >(entry)
        };
        let mut device = core::ptr::null_mut();
        let mut context = core::ptr::null_mut();
        // SAFETY: both out slots are writable and every optional argument is
        // null or zero, which asks for the default adapter and feature levels.
        let hr = unsafe {
            create(
                core::ptr::null_mut(),
                D3D_DRIVER_TYPE_HARDWARE,
                0,
                0,
                core::ptr::null(),
                0,
                D3D11_SDK_VERSION,
                &raw mut device,
                core::ptr::null_mut(),
                &raw mut context,
            )
        };
        assert!(
            hr >= 0 && !device.is_null() && !context.is_null(),
            "D3D11CreateDevice(HARDWARE) failed: 0x{hr:08X}"
        );
        Self { device, context }
    }

    /// Whether the runtime shares its textures through Metal, the storage an extended device opens.
    ///
    /// That runtime reaches Metal through a bridge module of its own, which
    /// no other Direct3D 11 loads, so the module being loaded once a device
    /// exists names it.
    #[must_use]
    pub fn shares_through_metal(&self) -> bool {
        module_loaded(c"winemetal.dll")
    }

    /// A shared BGRA render target of `width`×`height` and the global handle that names it.
    ///
    /// The runtime registers every shared texture for the rest of the login
    /// session and never withdraws the registration, so the storage outlives
    /// the texture's release and the process. A caller makes as few as its
    /// test needs and keeps them small.
    ///
    /// # Panics
    /// Panics when the create, the `IDXGIResource` query or
    /// `GetSharedHandle` fails, or the handle it gives is null.
    #[must_use]
    pub fn create_shared_texture(&self, width: u32, height: u32) -> (D3d11Texture<'_>, usize) {
        let desc = D3D11_TEXTURE2D_DESC {
            width,
            height,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET,
            cpu_access_flags: 0,
            misc_flags: D3D11_RESOURCE_MISC_SHARED,
        };
        // SAFETY: `self.device` is a live `ID3D11Device`, whose vtable reaches
        // past `CreateTexture2D`.
        let entry = unsafe { vtbl_entry(self.device, ID3D11DEVICE_CREATE_TEXTURE2D_SLOT) };
        // SAFETY: the entry is `CreateTexture2D`, whose signature this is.
        let create = unsafe {
            core::mem::transmute::<
                *const c_void,
                unsafe extern "system" fn(
                    *mut c_void,
                    *const D3D11_TEXTURE2D_DESC,
                    *const c_void,
                    *mut *mut c_void,
                ) -> i32,
            >(entry)
        };
        let mut texture = core::ptr::null_mut();
        // SAFETY: a live device, a live description, no initial data and a
        // writable out slot.
        let hr = unsafe {
            create(
                self.device,
                &raw const desc,
                core::ptr::null(),
                &raw mut texture,
            )
        };
        assert!(
            hr >= 0 && !texture.is_null(),
            "CreateTexture2D of a shared {width}x{height} texture failed: 0x{hr:08X}"
        );
        let texture = D3d11Texture {
            texture,
            _device: PhantomData,
        };
        // SAFETY: `texture.texture` is the live `ID3D11Texture2D` just created.
        let resource = unsafe { query_interface(texture.texture, &IID_IDXGIRESOURCE) };
        // SAFETY: `resource` is a live `IDXGIResource`, whose vtable reaches
        // past `GetSharedHandle`.
        let entry = unsafe { vtbl_entry(resource, IDXGIRESOURCE_GET_SHARED_HANDLE_SLOT) };
        // SAFETY: the entry is `GetSharedHandle`, whose signature this is.
        let get = unsafe {
            core::mem::transmute::<
                *const c_void,
                unsafe extern "system" fn(*mut c_void, *mut usize) -> i32,
            >(entry)
        };
        let mut handle = 0_usize;
        // SAFETY: `resource` is live and `handle` a writable `HANDLE` slot.
        let hr = unsafe { get(resource, &raw mut handle) };
        // SAFETY: `resource` is the live `IDXGIResource` the query above handed
        // this call a reference on, not used after this.
        unsafe { release(resource) };
        assert!(
            hr >= 0 && handle != 0,
            "GetSharedHandle failed: 0x{hr:08X}, handle {handle:#x}"
        );
        (texture, handle)
    }

    /// Clear `texture` to `rgba` through a render-target view, returning once the GPU has finished.
    ///
    /// The clear is flushed and followed by an event query, and the call
    /// polls the query until its data turns true, so what reads the texture
    /// after it, on any queue, finds the clear done.
    ///
    /// # Panics
    /// Panics when the view or the query cannot be created, the query fails,
    /// or it has not signalled within ten seconds.
    pub fn clear(&self, texture: &D3d11Texture<'_>, rgba: [f32; 4]) {
        // SAFETY: `self.device` is a live `ID3D11Device`, whose vtable reaches
        // past `CreateRenderTargetView`.
        let entry = unsafe { vtbl_entry(self.device, ID3D11DEVICE_CREATE_RENDER_TARGET_VIEW_SLOT) };
        // SAFETY: the entry is `CreateRenderTargetView`, whose signature this is.
        let create = unsafe {
            core::mem::transmute::<
                *const c_void,
                unsafe extern "system" fn(
                    *mut c_void,
                    *mut c_void,
                    *const c_void,
                    *mut *mut c_void,
                ) -> i32,
            >(entry)
        };
        let mut view = core::ptr::null_mut();
        // SAFETY: a live device and resource, the default view description
        // and a writable out slot.
        let hr = unsafe {
            create(
                self.device,
                texture.texture,
                core::ptr::null(),
                &raw mut view,
            )
        };
        assert!(
            hr >= 0 && !view.is_null(),
            "CreateRenderTargetView failed: 0x{hr:08X}"
        );
        // SAFETY: `self.context` is a live `ID3D11DeviceContext`, whose vtable
        // reaches past `ClearRenderTargetView`.
        let entry = unsafe {
            vtbl_entry(
                self.context,
                ID3D11DEVICECONTEXT_CLEAR_RENDER_TARGET_VIEW_SLOT,
            )
        };
        // SAFETY: the entry is `ClearRenderTargetView`, whose signature this is.
        let clear = unsafe {
            core::mem::transmute::<
                *const c_void,
                unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32),
            >(entry)
        };
        // SAFETY: a live context and view, and four floats to read.
        unsafe { clear(self.context, view, rgba.as_ptr()) };
        // SAFETY: `view` is the live `ID3D11RenderTargetView` created above,
        // whose one reference this call holds and does not use after this.
        unsafe { release(view) };
        self.wait_for_gpu();
    }

    /// Flush the immediate context and return once the GPU has finished everything before it.
    fn wait_for_gpu(&self) {
        let desc = D3D11_QUERY_DESC {
            query: D3D11_QUERY_EVENT,
            misc_flags: 0,
        };
        // SAFETY: `self.device` is a live `ID3D11Device`, whose vtable reaches
        // past `CreateQuery`.
        let entry = unsafe { vtbl_entry(self.device, ID3D11DEVICE_CREATE_QUERY_SLOT) };
        // SAFETY: the entry is `CreateQuery`, whose signature this is.
        let create = unsafe {
            core::mem::transmute::<
                *const c_void,
                unsafe extern "system" fn(
                    *mut c_void,
                    *const D3D11_QUERY_DESC,
                    *mut *mut c_void,
                ) -> i32,
            >(entry)
        };
        let mut query = core::ptr::null_mut();
        // SAFETY: a live device, a live description and a writable out slot.
        let hr = unsafe { create(self.device, &raw const desc, &raw mut query) };
        assert!(
            hr >= 0 && !query.is_null(),
            "CreateQuery(EVENT) failed: 0x{hr:08X}"
        );
        // SAFETY: `self.context` is a live `ID3D11DeviceContext`, whose vtable
        // reaches past `End`.
        let entry = unsafe { vtbl_entry(self.context, ID3D11DEVICECONTEXT_END_SLOT) };
        // SAFETY: the entry is `End`, whose signature this is.
        let end = unsafe {
            core::mem::transmute::<*const c_void, unsafe extern "system" fn(*mut c_void, *mut c_void)>(
                entry,
            )
        };
        // SAFETY: a live context and query.
        unsafe { end(self.context, query) };
        // SAFETY: `self.context` is a live `ID3D11DeviceContext`, whose vtable
        // reaches past `Flush`.
        let entry = unsafe { vtbl_entry(self.context, ID3D11DEVICECONTEXT_FLUSH_SLOT) };
        // SAFETY: the entry is `Flush`, whose signature this is.
        let flush = unsafe {
            core::mem::transmute::<*const c_void, unsafe extern "system" fn(*mut c_void)>(entry)
        };
        // SAFETY: a live context.
        unsafe { flush(self.context) };
        // SAFETY: `self.context` is a live `ID3D11DeviceContext`, whose vtable
        // reaches past `GetData`.
        let entry = unsafe { vtbl_entry(self.context, ID3D11DEVICECONTEXT_GET_DATA_SLOT) };
        // SAFETY: the entry is `GetData`, whose signature this is.
        let get_data = unsafe {
            core::mem::transmute::<
                *const c_void,
                unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, u32, u32) -> i32,
            >(entry)
        };
        let started = Instant::now();
        let hr = loop {
            let mut done = 0_u32;
            // SAFETY: a live context and query, and a writable `BOOL`, the size
            // an event query's data has.
            let hr =
                unsafe { get_data(self.context, query, (&raw mut done).cast::<c_void>(), 4, 0) };
            if hr != S_FALSE || started.elapsed() > GPU_WAIT_LIMIT {
                break hr;
            }
            std::thread::yield_now();
        };
        // SAFETY: `query` is the live `ID3D11Query` created above, whose one
        // reference this call holds and does not use after this.
        unsafe { release(query) };
        assert_eq!(
            hr, D3D_OK,
            "the event query after the Direct3D 11 work did not signal: 0x{hr:08X}"
        );
    }
}

impl Drop for D3d11Device {
    fn drop(&mut self) {
        // SAFETY: `self.context` is the live `ID3D11DeviceContext` the create
        // handed this device a reference on, not used after the drop.
        unsafe { release(self.context) };
        // SAFETY: `self.device` is the live `ID3D11Device` the create handed
        // this device a reference on, not used after the drop.
        unsafe { release(self.device) };
    }
}

impl Drop for D3d11Texture<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.texture` is the live `ID3D11Texture2D` whose reference
        // `create_shared_texture` handed this wrapper, not used after the drop.
        unsafe { release(self.texture) };
    }
}

/// `QueryInterface` for `iid` on a live COM object, the reference it hands out the caller's.
///
/// # Safety
/// `object` must be a live COM object.
///
/// # Panics
/// Panics when the object has no such interface.
unsafe fn query_interface(object: *mut c_void, iid: &Guid) -> *mut c_void {
    // SAFETY: per contract `object` is a live COM object, and slot 0 of every
    // COM vtable is `QueryInterface`.
    let entry = unsafe { vtbl_entry(object, IUNKNOWN_QUERY_INTERFACE_SLOT) };
    // SAFETY: the entry is `QueryInterface`, whose signature this is.
    let query = unsafe {
        core::mem::transmute::<
            *const c_void,
            unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
        >(entry)
    };
    let mut out = core::ptr::null_mut();
    // SAFETY: a live object (per contract), a live interface id and a
    // writable out slot.
    let hr = unsafe { query(object, iid, &raw mut out) };
    assert!(
        hr >= 0 && !out.is_null(),
        "QueryInterface failed: 0x{hr:08X}"
    );
    out
}

/// `Release` of a reference the caller holds on a live COM object.
///
/// # Safety
/// `object` must be a live COM object on which the caller holds a reference,
/// which this gives back: the caller does not use it afterwards.
unsafe fn release(object: *mut c_void) {
    // SAFETY: per contract `object` is a live COM object, and slot 2 of every
    // COM vtable is `Release`.
    let entry = unsafe { vtbl_entry(object, IUNKNOWN_RELEASE_SLOT) };
    // SAFETY: the entry is `Release`, whose signature this is.
    let release = unsafe {
        core::mem::transmute::<*const c_void, unsafe extern "system" fn(*mut c_void) -> u32>(entry)
    };
    // SAFETY: per contract the caller holds the reference this gives back.
    unsafe { release(object) };
}

/// Entry `slot` of the vtable of the COM object at `p`, for an interface with no vtable struct.
///
/// # Safety
/// `p` must be a live COM object whose vtable has more than `slot` entries.
unsafe fn vtbl_entry(p: *mut c_void, slot: usize) -> *const c_void {
    // SAFETY: per contract, the first pointer-sized field of `p` is the vtable
    // pointer.
    let vtbl_ptr = unsafe { *p.cast::<*const *const c_void>() };
    // SAFETY: per contract, the vtable holds more than `slot` entries.
    let entry = unsafe { vtbl_ptr.add(slot) };
    // SAFETY: `entry` is inside the vtable, as above.
    unsafe { entry.read() }
}
