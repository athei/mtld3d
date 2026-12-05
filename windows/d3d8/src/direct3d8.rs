//! `IDirect3D8`: the factory, over an `IDirect3D9`.
//!
//! It counts its own references: each device it makes holds one, as D3D8's
//! does, and it holds one reference on its `IDirect3D9` for as long as it lives.

use core::{
    ffi::c_void,
    sync::atomic::{AtomicU32, Ordering},
};

use mtld3d_core::d3d8::{
    adapter_identifier8, caps8, display_takes_back_buffer, present_parameters_9,
    report_present_parameters,
};
use mtld3d_shared::{InPtr, OutPtr, ValueIn, VtableThis};
use mtld3d_types::{
    D3D_OK, D3DADAPTER_IDENTIFIER8, D3DADAPTER_IDENTIFIER9, D3DCAPS8, D3DCAPS9, D3DDISPLAYMODE,
    D3DERR_INVALIDCALL, D3DERR_NOTAVAILABLE, D3DFMT_R5G6B5, D3DFMT_X8R8G8B8,
    D3DPRESENT_PARAMETERS8, Guid, IDirect3D8Vtbl, IDirect3D9Vtbl, IID_IDIRECT3D8, IUnknownVtbl8,
};

use crate::{
    Direct3D9Backend, LOG_TARGET,
    com::{null_out, query_interface, release9, write_out},
    device::Device8,
};

/// The display formats whose modes D3D8 lists, in the order it lists them.
///
/// D3D8 lists every mode of every format in one list; D3D9 asks for one
/// format's at a time.
const MODE_FORMATS: [u32; 2] = [D3DFMT_X8R8G8B8, D3DFMT_R5G6B5];

/// `D3DENUM_NO_WHQL_LEVEL`: D3D8's flag to skip the WHQL level, the inverse of D3D9's.
const D3DENUM8_NO_WHQL_LEVEL: u32 = 0x2;
/// `D3DENUM_WHQL_LEVEL`: D3D9's flag to ask for the WHQL level.
const D3DENUM9_WHQL_LEVEL: u32 = 0x2;

/// An `IDirect3D8`.
#[repr(C)]
pub struct Direct3D8 {
    vtbl: *const IDirect3D8Vtbl,
    refs: AtomicU32,
    /// The `IDirect3D9`, one reference of which this object holds.
    inner: *mut c_void,
    /// The D3D9 side this object and its devices run over.
    backend: &'static Direct3D9Backend,
}

impl Direct3D8 {
    /// A new `IDirect3D8` at one reference, taking over the reference `d3d9` carries.
    pub fn create(d3d9: *mut c_void, backend: &'static Direct3D9Backend) -> *mut Self {
        Box::into_raw(Box::new(Self {
            vtbl: &raw const VTBL,
            refs: AtomicU32::new(1),
            inner: d3d9,
            backend,
        }))
    }

    /// The D3D9 side `this` was made over.
    pub fn backend(this: *mut Self) -> &'static Direct3D9Backend {
        // SAFETY: `this` is a live `Direct3D8`: a caller holds a reference on it.
        unsafe { (*this).backend }
    }

    /// Take one more reference, as a device made from this object does.
    pub fn add_ref(this: *mut Self) {
        d3d8_add_ref(this.cast::<c_void>());
    }

    /// Give back a reference taken with [`Self::add_ref`].
    pub fn release(this: *mut Self) {
        d3d8_release(this.cast::<c_void>());
    }
}

static VTBL: IDirect3D8Vtbl = IDirect3D8Vtbl {
    unknown: IUnknownVtbl8 {
        query_interface: d3d8_query_interface,
        add_ref: d3d8_add_ref,
        release: d3d8_release,
    },
    register_software_device: d3d8_register_software_device,
    get_adapter_count: d3d8_get_adapter_count,
    get_adapter_identifier: d3d8_get_adapter_identifier,
    get_adapter_mode_count: d3d8_get_adapter_mode_count,
    enum_adapter_modes: d3d8_enum_adapter_modes,
    get_adapter_display_mode: d3d8_get_adapter_display_mode,
    check_device_type: d3d8_check_device_type,
    check_device_format: d3d8_check_device_format,
    check_device_multi_sample_type: d3d8_check_device_multi_sample_type,
    check_depth_stencil_match: d3d8_check_depth_stencil_match,
    get_device_caps: d3d8_get_device_caps,
    get_adapter_monitor: d3d8_get_adapter_monitor,
    create_device: d3d8_create_device,
};

/// The `IDirect3D9` behind `this`, or null for a null `this`.
fn inner(this: *mut c_void) -> *mut c_void {
    // SAFETY: vtable thunk; `this` is the `Direct3D8` the application was handed.
    unsafe { InPtr::<Direct3D8>::opt(this) }.map_or(core::ptr::null_mut(), |d| d.inner)
}

extern "system" fn d3d8_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    query_interface(this, riid, out, &[IID_IDIRECT3D8], d3d8_add_ref)
}

extern "system" fn d3d8_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: IUnknown thunk; `this` is a live `Direct3D8`.
    let d = unsafe { VtableThis::<Direct3D8>::new(this) };
    d.refs.fetch_add(1, Ordering::AcqRel) + 1
}

extern "system" fn d3d8_release(this: *mut c_void) -> u32 {
    let (left, inner) = {
        // SAFETY: IUnknown thunk; `this` is a live `Direct3D8`.
        let d = unsafe { VtableThis::<Direct3D8>::new(this) };
        (d.refs.fetch_sub(1, Ordering::AcqRel) - 1, d.inner)
    };
    if left == 0 {
        release9(inner);
        // SAFETY: the last reference is gone, and every device holds one, so
        // nothing reaches the object again; it was made by `Box::into_raw`.
        drop(unsafe { Box::from_raw(this.cast::<Direct3D8>()) });
    }
    left
}

extern "system" fn d3d8_register_software_device(this: *mut c_void, init: *mut c_void) -> i32 {
    d9!(IDirect3D9Vtbl, inner(this), register_software_device, init)
}

extern "system" fn d3d8_get_adapter_count(this: *mut c_void) -> u32 {
    d9!(IDirect3D9Vtbl, inner(this), get_adapter_count)
}

extern "system" fn d3d8_get_adapter_identifier(
    this: *mut c_void,
    adapter: u32,
    flags: u32,
    out: *mut D3DADAPTER_IDENTIFIER8,
) -> i32 {
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    let flags9 = if flags & D3DENUM8_NO_WHQL_LEVEL == 0 {
        D3DENUM9_WHQL_LEVEL
    } else {
        0
    };
    let mut id = core::mem::MaybeUninit::<D3DADAPTER_IDENTIFIER9>::zeroed();
    let hr = d9!(
        IDirect3D9Vtbl,
        inner(this),
        get_adapter_identifier,
        adapter,
        flags9,
        id.as_mut_ptr()
    );
    if hr == D3D_OK {
        // SAFETY: the D3D9 call filled the identifier, and all-zero bytes are a valid one besides.
        let id = unsafe { id.assume_init_ref() };
        // SAFETY: non-null, and per the ABI a writable identifier; no alignment is assumed.
        unsafe { OutPtr::write_opt(out, adapter_identifier8(id)) };
    }
    hr
}

extern "system" fn d3d8_get_adapter_mode_count(this: *mut c_void, adapter: u32) -> u32 {
    let d3d9 = inner(this);
    MODE_FORMATS
        .iter()
        .map(|&f| d9!(IDirect3D9Vtbl, d3d9, get_adapter_mode_count, adapter, f))
        .sum()
}

extern "system" fn d3d8_enum_adapter_modes(
    this: *mut c_void,
    adapter: u32,
    mode: u32,
    out: *mut c_void,
) -> i32 {
    let d3d9 = inner(this);
    let mut index = mode;
    for format in MODE_FORMATS {
        let count = d9!(
            IDirect3D9Vtbl,
            d3d9,
            get_adapter_mode_count,
            adapter,
            format
        );
        if index < count {
            return d9!(
                IDirect3D9Vtbl,
                d3d9,
                enum_adapter_modes,
                adapter,
                format,
                index,
                out
            );
        }
        index -= count;
    }
    D3DERR_INVALIDCALL
}

extern "system" fn d3d8_get_adapter_display_mode(
    this: *mut c_void,
    adapter: u32,
    out: *mut c_void,
) -> i32 {
    d9!(
        IDirect3D9Vtbl,
        inner(this),
        get_adapter_display_mode,
        adapter,
        out
    )
}

/// `CheckDeviceType`: D3D9's answer, after D3D8's rule that a back buffer is the display's format.
extern "system" fn d3d8_check_device_type(
    this: *mut c_void,
    adapter: u32,
    device_type: u32,
    display_format: u32,
    back_buffer_format: u32,
    windowed: i32,
) -> i32 {
    if !display_takes_back_buffer(display_format, back_buffer_format) {
        return D3DERR_NOTAVAILABLE;
    }
    d9!(
        IDirect3D9Vtbl,
        inner(this),
        check_device_type,
        adapter,
        device_type,
        display_format,
        back_buffer_format,
        windowed
    )
}

extern "system" fn d3d8_check_device_format(
    this: *mut c_void,
    adapter: u32,
    device_type: u32,
    adapter_format: u32,
    usage: u32,
    resource_type: u32,
    check_format: u32,
) -> i32 {
    d9!(
        IDirect3D9Vtbl,
        inner(this),
        check_device_format,
        adapter,
        device_type,
        adapter_format,
        usage,
        resource_type,
        check_format
    )
}

extern "system" fn d3d8_check_device_multi_sample_type(
    this: *mut c_void,
    adapter: u32,
    device_type: u32,
    surface_format: u32,
    windowed: i32,
    multi_sample_type: u32,
) -> i32 {
    d9!(
        IDirect3D9Vtbl,
        inner(this),
        check_device_multi_sample_type,
        adapter,
        device_type,
        surface_format,
        windowed,
        multi_sample_type,
        core::ptr::null_mut()
    )
}

extern "system" fn d3d8_check_depth_stencil_match(
    this: *mut c_void,
    adapter: u32,
    device_type: u32,
    adapter_format: u32,
    render_target_format: u32,
    depth_stencil_format: u32,
) -> i32 {
    d9!(
        IDirect3D9Vtbl,
        inner(this),
        check_depth_stencil_match,
        adapter,
        device_type,
        adapter_format,
        render_target_format,
        depth_stencil_format
    )
}

extern "system" fn d3d8_get_device_caps(
    this: *mut c_void,
    adapter: u32,
    device_type: u32,
    out: *mut D3DCAPS8,
) -> i32 {
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    let mut caps = core::mem::MaybeUninit::<D3DCAPS9>::zeroed();
    let hr = d9!(
        IDirect3D9Vtbl,
        inner(this),
        get_device_caps,
        adapter,
        device_type,
        caps.as_mut_ptr()
    );
    if hr == D3D_OK {
        // SAFETY: the D3D9 call filled the caps, and all-zero bytes are valid caps besides.
        let caps = unsafe { caps.assume_init_ref() };
        // SAFETY: non-null, and per the ABI writable caps; no alignment is assumed.
        unsafe { OutPtr::write_opt(out, caps8(caps)) };
    }
    hr
}

extern "system" fn d3d8_get_adapter_monitor(this: *mut c_void, adapter: u32) -> *mut c_void {
    d9!(IDirect3D9Vtbl, inner(this), get_adapter_monitor, adapter)
}

extern "system" fn d3d8_create_device(
    this: *mut c_void,
    adapter: u32,
    device_type: u32,
    focus_window: *mut c_void,
    behavior_flags: u32,
    params: *mut D3DPRESENT_PARAMETERS8,
    out: *mut *mut c_void,
) -> i32 {
    null_out(out);
    // SAFETY: per the ABI `params` is null or readable present parameters; no alignment is assumed.
    let Some(mut pp8) = (unsafe { ValueIn::<D3DPRESENT_PARAMETERS8>::read_opt(params.cast()) })
    else {
        return D3DERR_INVALIDCALL;
    };
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    crate::platform::pin_image();
    let mut pp9 = present_parameters_9(&pp8);
    let mut device: *mut c_void = core::ptr::null_mut();
    let hr = d9!(
        IDirect3D9Vtbl,
        inner(this),
        create_device,
        adapter,
        device_type,
        focus_window,
        behavior_flags,
        (&raw mut pp9).cast::<c_void>(),
        &raw mut device
    );
    report_present_parameters(&mut pp8, &pp9);
    // SAFETY: `params` was read above, so it is non-null and per the ABI writable.
    unsafe { OutPtr::write_opt(params, pp8) };
    if hr != D3D_OK || device.is_null() {
        log::warn!(target: LOG_TARGET, "IDirect3D8::CreateDevice: the D3D9 device refused ({hr:#x})");
        return hr;
    }
    let parent = this.cast::<Direct3D8>();
    let device8 = Device8::create(device, parent);
    log::info!(
        target: LOG_TARGET,
        "IDirect3D8::CreateDevice: {}x{} format {} {}",
        pp8.back_buffer_width,
        pp8.back_buffer_height,
        pp8.back_buffer_format,
        if pp8.windowed != 0 { "windowed" } else { "full screen" }
    );
    write_out(out, device8.cast::<c_void>());
    D3D_OK
}

/// A mode D3D8 lists: D3D9's `D3DDISPLAYMODE`, which D3D8 shares.
const _: () = assert!(size_of::<D3DDISPLAYMODE>() == 16);
