//! What every D3D8 object shares: calls into the D3D9 object it stands for, and its identity.
//!
//! Each D3D8 object holds the D3D9 object it stands for and serves its
//! methods with that object's. COM asks that one object hand out one
//! interface pointer, so the D3D8 object behind a D3D9 resource, surface or
//! volume is found again from the D3D9 object rather than made anew: it is
//! stored in the D3D9 object's private data as an `IUnknown`, a [`Keeper`],
//! which the D3D9 object releases when it is destroyed. That release frees
//! the D3D8 object, so the two live and die together.

use core::{
    ffi::c_void,
    sync::atomic::{AtomicU32, Ordering},
};

use mtld3d_shared::{OutPtr, ValueIn, VtableThis};
use mtld3d_types::{
    D3D_OK, D3DSPD_IUNKNOWN, E_NOINTERFACE, Guid, IDirect3DPrivateData9Head, IID_IUNKNOWN,
    IUnknownVtbl8,
};

/// The private-data key under which a D3D9 object holds the [`Keeper`] of its D3D8 object.
const WRAPPER_GUID: Guid = Guid {
    data1: 0x6D3D_8F00,
    data2: 0x8A1E,
    data3: 0x4C0B,
    data4: [0x9D, 0x38, 0x57, 0x2E, 0x0F, 0x1B, 0xD8, 0x01],
};

/// Call method `$method` of D3D9 interface `$vtbl` on the live D3D9 object `$obj`.
///
/// Every call `d3d8.dll` makes into the D3D9 device goes through here, so
/// the contract is asserted once: `$obj` is a live D3D9 object whose vtable
/// is a `$vtbl` (the object a D3D8 object was made over, or one a D3D9 call
/// just returned), and the arguments are the method's, any pointer among them
/// valid for the call as the D3D8 caller's own was.
macro_rules! d9 {
    ($vtbl:ty, $obj:expr, $method:ident $(, $arg:expr)* $(,)?) => {{
        let obj: *mut core::ffi::c_void = $obj;
        // SAFETY: `obj` is a live D3D9 object (the macro's contract), whose
        // first field is its vtable pointer.
        let vtbl = unsafe { *obj.cast::<*const $vtbl>() };
        // SAFETY: the vtable pointer of a live object is valid and of type `$vtbl`.
        let vtbl = unsafe { &*vtbl };
        // SAFETY: a D3D9 method called on its own object with its own
        // arguments, per the macro's contract.
        unsafe { (vtbl.$method)(obj $(, $arg)*) }
    }};
}

/// An `IUnknown` that frees a D3D8 object when the D3D9 object holding it releases it.
///
/// It is the D3D8 object's second field; `owner` is the D3D8 object and
/// `free` gives it back to the allocator.
#[repr(C)]
pub struct Keeper {
    vtbl: *const IUnknownVtbl8,
    refs: AtomicU32,
    owner: *mut c_void,
    free: unsafe fn(*mut c_void),
}

impl Keeper {
    /// A keeper for `owner` not yet stored anywhere, which `free` frees.
    pub const fn new(owner: *mut c_void, free: unsafe fn(*mut c_void)) -> Self {
        Self {
            vtbl: &raw const KEEPER_VTBL,
            refs: AtomicU32::new(0),
            owner,
            free,
        }
    }

    /// The D3D8 object this keeper frees.
    pub const fn owner(&self) -> *mut c_void {
        self.owner
    }
}

static KEEPER_VTBL: IUnknownVtbl8 = IUnknownVtbl8 {
    query_interface: keeper_query_interface,
    add_ref: keeper_add_ref,
    release: keeper_release,
};

extern "system" fn keeper_query_interface(
    _this: *mut c_void,
    _riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    null_out(out);
    E_NOINTERFACE
}

extern "system" fn keeper_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: IUnknown thunk; the D3D9 private-data store calls it on the
    // keeper it was handed, which lives inside its D3D8 object.
    let keeper = unsafe { VtableThis::<Keeper>::new(this) };
    keeper.refs.fetch_add(1, Ordering::AcqRel) + 1
}

extern "system" fn keeper_release(this: *mut c_void) -> u32 {
    let (left, owner, free) = {
        // SAFETY: as `keeper_add_ref`.
        let keeper = unsafe { VtableThis::<Keeper>::new(this) };
        let left = keeper.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        (left, keeper.owner, keeper.free)
    };
    if left == 0 {
        // SAFETY: the D3D9 object held the keeper's only reference, and it
        // releases it as it is destroyed: nothing reaches the D3D8 object
        // through it any more. `free` is the owner's own deallocation.
        unsafe { free(owner) };
    }
    left
}

/// The D3D8 object stored in D3D9 object `inner`, if one is.
///
/// `inner` is a live D3D9 resource, surface or volume.
pub fn stored_owner(inner: *mut c_void) -> Option<*mut c_void> {
    let mut keeper: *mut c_void = core::ptr::null_mut();
    let mut size = u32::try_from(size_of::<*mut c_void>()).expect("a pointer's size");
    let hr = d9!(
        IDirect3DPrivateData9Head,
        inner,
        get_private_data,
        &WRAPPER_GUID,
        (&raw mut keeper).cast::<c_void>(),
        &raw mut size
    );
    if hr != D3D_OK || keeper.is_null() {
        return None;
    }
    // `GetPrivateData` handed out a reference on the keeper; the store keeps its own.
    d9!(IUnknownVtbl8, keeper, release);
    // SAFETY: the keeper under `WRAPPER_GUID` is always a `Keeper` this
    // module stored, alive while the store holds it.
    let keeper = unsafe { VtableThis::<Keeper>::new(keeper) };
    Some(keeper.owner())
}

/// Store `keeper` in D3D9 object `inner`, which releases it when it is destroyed.
pub fn store_keeper(inner: *mut c_void, keeper: *mut Keeper) {
    let size = u32::try_from(size_of::<*mut c_void>()).expect("a pointer's size");
    let hr = d9!(
        IDirect3DPrivateData9Head,
        inner,
        set_private_data,
        &WRAPPER_GUID,
        keeper.cast::<c_void>().cast_const(),
        size,
        D3DSPD_IUNKNOWN
    );
    if hr != D3D_OK {
        mtld3d_shared::log_once_warn!(
            target: crate::LOG_TARGET,
            "d3d8: SetPrivateData of a wrapper's keeper failed ({hr:#x}) → the D3D8 object is not found again and leaks"
        );
    }
}

/// `AddRef` on any live D3D9 object.
pub fn add_ref9(obj: *mut c_void) -> u32 {
    d9!(IUnknownVtbl8, obj, add_ref)
}

/// `Release` on any live D3D9 object.
pub fn release9(obj: *mut c_void) -> u32 {
    d9!(IUnknownVtbl8, obj, release)
}

/// The interface ID an application passed, or `None` for a null pointer.
pub const fn read_iid(riid: *const Guid) -> Option<Guid> {
    // SAFETY: per the COM ABI `riid` is null or a readable GUID; no alignment is assumed.
    unsafe { ValueIn::<Guid>::read_opt(riid.cast()) }
}

/// `QueryInterface` for a D3D8 object that answers for `IUnknown` and `iids` with itself.
///
/// `add_ref` is the object's own `AddRef`, so the reference handed out is
/// counted the way the object counts.
pub fn query_interface(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
    iids: &[Guid],
    add_ref: extern "system" fn(*mut c_void) -> u32,
) -> i32 {
    if out.is_null() {
        return mtld3d_types::E_POINTER;
    }
    let Some(iid) = read_iid(riid) else {
        null_out(out);
        return mtld3d_types::E_POINTER;
    };
    if iid == IID_IUNKNOWN || iids.contains(&iid) {
        add_ref(this);
        write_out(out, this);
        return D3D_OK;
    }
    null_out(out);
    E_NOINTERFACE
}

/// Null a COM `**out` parameter, as a failing call leaves it.
pub fn null_out(out: *mut *mut c_void) {
    write_out(out, core::ptr::null_mut());
}

/// Write a COM `**out` parameter.
pub fn write_out(out: *mut *mut c_void, value: *mut c_void) {
    // SAFETY: per the COM ABI `out` is null, which `write_opt` skips, or a
    // writable `*mut c_void` slot owned by the caller.
    unsafe { OutPtr::write_opt(out, value) };
}

/// Write a `DWORD` out parameter.
pub fn write_u32(out: *mut u32, value: u32) {
    // SAFETY: per the D3D8 ABI `out` is null, which `write_opt` skips, or a writable `DWORD`.
    unsafe { OutPtr::write_opt(out, value) };
}
