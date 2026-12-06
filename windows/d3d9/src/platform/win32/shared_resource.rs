//! D3DKMT shared resources through gdi32: reading one's private runtime data, and creating one.
//!
//! A texture another Direct3D runtime of the process shares is a D3DKMT
//! resource whose global handle the application passes to `CreateTexture`; its
//! private runtime data is the record `mtld3d_core::shared_texture` reads.
//! Every D3DKMT resource call names a device, and win32u looks a resource up
//! by its own handle whatever device asks, so for a read the device is only a
//! name: one is opened for each read and destroyed with it, which keeps
//! nothing open between creates and lets a failed open be tried again by the
//! next one. A texture this layer shares is a resource it creates with the
//! record as its runtime data ([`create_shared_resource`]); that resource,
//! and the device it was created on, live as long as the texture.

use core::ffi::c_void;

use mtld3d_core::shared_texture::{RECORD_LEN, RecordReadError, ShareCreateError};
use mtld3d_types::LUID;

use super::adapter::KmtAdapter;
use crate::LOG_TARGET;

const _: () = assert!(size_of::<D3dkmtCreateDevice>() == pointer_sized(36, 64));
const _: () = assert!(size_of::<D3dkmtQueryResourceInfo>() == pointer_sized(28, 32));
const _: () = assert!(size_of::<D3dddiOpenAllocationInfo2>() == pointer_sized(48, 80));
const _: () = assert!(size_of::<D3dkmtOpenResource>() == pointer_sized(44, 72));
const _: () = assert!(size_of::<D3dkmtDestroyAllocation>() == pointer_sized(16, 24));
const _: () = assert!(size_of::<D3dkmtCreateStandardAllocation>() == pointer_sized(12, 24));
const _: () = assert!(size_of::<D3dddiAllocationInfo2>() == pointer_sized(56, 96));
const _: () = assert!(size_of::<D3dkmtCreateAllocation>() == pointer_sized(44, 72));

/// `D3DKMT_CREATEALLOCATIONFLAGS.CreateResource`.
const CREATE_RESOURCE: u32 = 1 << 0;
/// `D3DKMT_CREATEALLOCATIONFLAGS.CreateShared`.
const CREATE_SHARED: u32 = 1 << 1;
/// `D3DKMT_CREATEALLOCATIONFLAGS.ExistingSysMem`.
const EXISTING_SYS_MEM: u32 = 1 << 5;
/// `D3DKMT_CREATEALLOCATIONFLAGS.StandardAllocation`.
const STANDARD_ALLOCATION: u32 = 1 << 16;
/// `D3DKMT_STANDARDALLOCATIONTYPE_EXISTINGHEAP`.
const STANDARD_ALLOCATION_EXISTING_HEAP: u32 = 1;

#[link(name = "gdi32")]
unsafe extern "system" {
    fn D3DKMTCreateDevice(desc: *mut D3dkmtCreateDevice) -> i32;
    fn D3DKMTDestroyDevice(desc: *const D3dkmtDestroyDevice) -> i32;
    fn D3DKMTQueryResourceInfo(desc: *mut D3dkmtQueryResourceInfo) -> i32;
    fn D3DKMTOpenResource2(desc: *mut D3dkmtOpenResource) -> i32;
    fn D3DKMTDestroyAllocation(desc: *const D3dkmtDestroyAllocation) -> i32;
    fn D3DKMTCreateAllocation2(desc: *mut D3dkmtCreateAllocation) -> i32;
}

/// A D3DKMT shared resource this process created, destroyed when it is dropped.
pub struct SharedResource {
    device: KmtDevice,
    resource: u32,
    global: u32,
}

impl SharedResource {
    /// The global handle another runtime opens the resource by.
    pub const fn global_handle(&self) -> u32 {
        self.global
    }
}

impl Drop for SharedResource {
    fn drop(&mut self) {
        destroy_resource(self.device.handle, self.resource);
    }
}

/// Create a shared D3DKMT resource whose private runtime data is `record`.
///
/// The resource is a standard allocation over existing system memory, the one
/// shape win32u creates; it backs nothing, since the texture's storage is the
/// Metal texture the record names. The resource keeps a device of its own,
/// and both are destroyed when the returned value drops.
///
/// # Errors
///
/// [`ShareCreateError::NoDevice`] when no D3DKMT device could be created, and
/// [`ShareCreateError::CreateFailed`] when the create was refused.
pub fn create_shared_resource(
    record: &[u8; RECORD_LEN],
) -> Result<SharedResource, ShareCreateError> {
    let device = KmtDevice::open().map_err(|status| ShareCreateError::NoDevice { status })?;
    let mut standard = D3dkmtCreateStandardAllocation {
        kind: STANDARD_ALLOCATION_EXISTING_HEAP,
        existing_heap_size: 0,
        flags: 0,
    };
    let system_memory = 0u64;
    let mut allocation = D3dddiAllocationInfo2 {
        allocation: 0,
        system_memory: (&raw const system_memory).cast(),
        private_driver_data: core::ptr::null_mut(),
        private_driver_data_size: 0,
        vid_pn_source_id: 0,
        flags: 0,
        gpu_virtual_address: 0,
        priority: 0,
        reserved: [0; 5],
    };
    let mut create = D3dkmtCreateAllocation {
        device: device.handle,
        resource: 0,
        global_share: 0,
        private_runtime_data: record.as_ptr().cast(),
        private_runtime_data_size: u32::try_from(RECORD_LEN).expect("the record length fits u32"),
        standard_allocation: &raw mut standard,
        private_driver_data_size: 0,
        num_allocations: 1,
        allocation_info: &raw mut allocation,
        flags: CREATE_RESOURCE | CREATE_SHARED | EXISTING_SYS_MEM | STANDARD_ALLOCATION,
        private_runtime_resource_handle: core::ptr::null_mut(),
    };
    // SAFETY: gdi32 export; every pointer of `create` names a live local or
    // `record`, of the size its field states, for the call.
    let status = unsafe { D3DKMTCreateAllocation2(&raw mut create) };
    if status != 0 {
        return Err(ShareCreateError::CreateFailed { status });
    }
    let shared = SharedResource {
        device,
        resource: create.resource,
        global: create.global_share,
    };
    // A legacy shared resource always has a global handle; none is a refusal.
    if shared.global == 0 {
        return Err(ShareCreateError::CreateFailed { status });
    }
    Ok(shared)
}

/// The private runtime data of the shared resource `global` names.
///
/// The resource is opened to read the data and destroyed again at once: the
/// storage behind it lives on in the Metal texture opened over it, and this
/// side keeps no D3DKMT reference.
///
/// # Errors
///
/// [`RecordReadError::NoDevice`] when no D3DKMT device could be created,
/// [`RecordReadError::NoResource`] when the query names no resource,
/// [`RecordReadError::ForeignRecord`] when its runtime data is not
/// [`RECORD_LEN`] bytes, and [`RecordReadError::OpenFailed`] when the open
/// that copies the data fails.
pub fn shared_resource_runtime_data(global: u32) -> Result<[u8; RECORD_LEN], RecordReadError> {
    let device = KmtDevice::open().map_err(|status| RecordReadError::NoDevice { status })?;
    let mut bytes = [0u8; RECORD_LEN];
    let record_len = u32::try_from(RECORD_LEN).expect("the record length fits u32");
    let mut query = D3dkmtQueryResourceInfo {
        device: device.handle,
        global_share: global,
        private_runtime_data: bytes.as_mut_ptr().cast(),
        private_runtime_data_size: record_len,
        total_private_driver_data_size: 0,
        resource_private_driver_data_size: 0,
        num_allocations: 0,
    };
    // SAFETY: gdi32 export; `query` is a live struct of the documented layout
    // whose runtime-data pointer names `bytes`, live and `record_len` long.
    let status = unsafe { D3DKMTQueryResourceInfo(&raw mut query) };
    if status != 0 {
        return Err(RecordReadError::NoResource { status });
    }
    if query.private_runtime_data_size != record_len {
        return Err(RecordReadError::ForeignRecord {
            len: query.private_runtime_data_size,
        });
    }
    let mut allocation = D3dddiOpenAllocationInfo2 {
        allocation: 0,
        private_driver_data: core::ptr::null(),
        private_driver_data_size: 0,
        gpu_virtual_address: 0,
        reserved: [0; 6],
    };
    let mut open = D3dkmtOpenResource {
        device: device.handle,
        global_share: global,
        num_allocations: 1,
        open_allocation_info: &raw mut allocation,
        private_runtime_data: bytes.as_mut_ptr().cast(),
        private_runtime_data_size: record_len,
        resource_private_driver_data: core::ptr::null_mut(),
        resource_private_driver_data_size: 0,
        total_private_driver_data_buffer: core::ptr::null_mut(),
        total_private_driver_data_buffer_size: 0,
        resource: 0,
    };
    // SAFETY: gdi32 export; every pointer of `open` names a live local of the
    // size its field states.
    let status = unsafe { D3DKMTOpenResource2(&raw mut open) };
    if status != 0 {
        return Err(RecordReadError::OpenFailed { status });
    }
    destroy_resource(device.handle, open.resource);
    Ok(bytes)
}

/// A D3DKMT device and the adapter it was created on, both closed when it is dropped.
struct KmtDevice {
    handle: u32,
    /// Dropped after the device, which `Drop` destroys first.
    adapter: KmtAdapter,
}

impl KmtDevice {
    /// Open the primary display's adapter, or any adapter, and create a device on it.
    ///
    /// The display's adapter is not required: the device only names the
    /// caller, so an adapter opened by a zero LUID, which win32u grants
    /// whatever LUID it is given, serves when the display name opens none.
    ///
    /// # Errors
    ///
    /// The `NTSTATUS` of the open of the adapter by a zero LUID, or of the
    /// device's creation.
    fn open() -> Result<Self, i32> {
        let adapter = match KmtAdapter::open_primary() {
            Ok(adapter) => adapter,
            Err(primary) => {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "shared textures: the primary display's D3DKMT adapter does not open \
                     (status {primary:#x}); opening one by a zero LUID instead"
                );
                KmtAdapter::open_by_luid(LUID {
                    low_part: 0,
                    high_part: 0,
                })?
            }
        };
        let mut create = D3dkmtCreateDevice {
            adapter: usize::try_from(adapter.handle()).expect("a u32 fits usize"),
            flags: 0,
            device: 0,
            command_buffer: core::ptr::null_mut(),
            command_buffer_size: 0,
            allocation_list: core::ptr::null_mut(),
            allocation_list_size: 0,
            patch_location_list: core::ptr::null_mut(),
            patch_location_list_size: 0,
        };
        // SAFETY: gdi32 export; `create` is a live struct of the documented
        // layout naming the adapter just opened.
        let status = unsafe { D3DKMTCreateDevice(&raw mut create) };
        if status != 0 {
            return Err(status);
        }
        Ok(Self {
            handle: create.device,
            adapter,
        })
    }
}

impl Drop for KmtDevice {
    fn drop(&mut self) {
        let destroy = D3dkmtDestroyDevice {
            device: self.handle,
        };
        // SAFETY: gdi32 export; `destroy` names the device this value created.
        let status = unsafe { D3DKMTDestroyDevice(&raw const destroy) };
        if status != 0 {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "shared textures: D3DKMTDestroyDevice({:#x}) on adapter {:#x} failed (status \
                 {status:#x}); the device handle stays open until the process ends",
                self.handle,
                self.adapter.handle()
            );
        }
    }
}

/// Destroy the local resource an open of a shared one made on `device`.
fn destroy_resource(device: u32, resource: u32) {
    let destroy = D3dkmtDestroyAllocation {
        device,
        resource,
        allocation_list: core::ptr::null(),
        allocation_count: 0,
    };
    // SAFETY: gdi32 export; `destroy` names a resource opened on `device`
    // and no allocation list.
    let status = unsafe { D3DKMTDestroyAllocation(&raw const destroy) };
    if status != 0 {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "shared textures: D3DKMTDestroyAllocation({resource:#x}) failed (status \
             {status:#x}); the resource handle stays open until the process ends"
        );
    }
}

/// The size of a struct on this target: `narrow` with 32-bit pointers, `wide` with 64-bit ones.
const fn pointer_sized(narrow: usize, wide: usize) -> usize {
    if cfg!(target_pointer_width = "64") {
        wide
    } else {
        narrow
    }
}

/// Win32 `D3DKMT_CREATEDEVICE`; its leading union of an adapter handle and pointer is a `usize`.
#[repr(C)]
struct D3dkmtCreateDevice {
    adapter: usize,
    flags: u32,
    device: u32,
    command_buffer: *mut c_void,
    command_buffer_size: u32,
    allocation_list: *mut c_void,
    allocation_list_size: u32,
    patch_location_list: *mut c_void,
    patch_location_list_size: u32,
}

/// Win32 `D3DKMT_DESTROYDEVICE`.
#[repr(C)]
struct D3dkmtDestroyDevice {
    device: u32,
}

/// Win32 `D3DKMT_QUERYRESOURCEINFO`.
#[repr(C)]
struct D3dkmtQueryResourceInfo {
    device: u32,
    global_share: u32,
    private_runtime_data: *mut c_void,
    private_runtime_data_size: u32,
    total_private_driver_data_size: u32,
    resource_private_driver_data_size: u32,
    num_allocations: u32,
}

/// Win32 `D3DDDI_OPENALLOCATIONINFO2`.
#[repr(C)]
struct D3dddiOpenAllocationInfo2 {
    allocation: u32,
    private_driver_data: *const c_void,
    private_driver_data_size: u32,
    gpu_virtual_address: u64,
    reserved: [usize; 6],
}

/// Win32 `D3DKMT_OPENRESOURCE`, whose allocation-info union `D3DKMTOpenResource2` reads as v2.
#[repr(C)]
struct D3dkmtOpenResource {
    device: u32,
    global_share: u32,
    num_allocations: u32,
    open_allocation_info: *mut D3dddiOpenAllocationInfo2,
    private_runtime_data: *mut c_void,
    private_runtime_data_size: u32,
    resource_private_driver_data: *mut c_void,
    resource_private_driver_data_size: u32,
    total_private_driver_data_buffer: *mut c_void,
    total_private_driver_data_buffer_size: u32,
    resource: u32,
}

/// Win32 `D3DKMT_DESTROYALLOCATION`.
#[repr(C)]
struct D3dkmtDestroyAllocation {
    device: u32,
    resource: u32,
    allocation_list: *const u32,
    allocation_count: u32,
}

/// Win32 `D3DKMT_CREATESTANDARDALLOCATION` of the existing-heap type.
#[repr(C)]
struct D3dkmtCreateStandardAllocation {
    kind: u32,
    existing_heap_size: usize,
    flags: u32,
}

/// Win32 `D3DDDI_ALLOCATIONINFO2`; its union of a section handle and a pointer is the pointer.
#[repr(C)]
struct D3dddiAllocationInfo2 {
    allocation: u32,
    system_memory: *const c_void,
    private_driver_data: *mut c_void,
    private_driver_data_size: u32,
    vid_pn_source_id: u32,
    flags: u32,
    gpu_virtual_address: u64,
    priority: usize,
    reserved: [usize; 5],
}

/// Win32 `D3DKMT_CREATEALLOCATION`, with the standard-allocation and v2 arms of its unions.
#[repr(C)]
struct D3dkmtCreateAllocation {
    device: u32,
    resource: u32,
    global_share: u32,
    private_runtime_data: *const c_void,
    private_runtime_data_size: u32,
    standard_allocation: *mut D3dkmtCreateStandardAllocation,
    private_driver_data_size: u32,
    num_allocations: u32,
    allocation_info: *mut D3dddiAllocationInfo2,
    flags: u32,
    private_runtime_resource_handle: *mut c_void,
}
