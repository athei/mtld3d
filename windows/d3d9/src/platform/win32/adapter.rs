//! The display's D3DKMT adapter, and the LUID it reports or one allocated for the process.

use mtld3d_types::LUID;

use crate::{LOG_TARGET, direct3d9::PRIMARY_DISPLAY_NAME};

// The structs hold no pointer, so one size serves every target.
const _: () = assert!(size_of::<D3dkmtOpenAdapterFromGdiDisplayName>() == 80);
const _: () = assert!(size_of::<D3dkmtOpenAdapterFromLuid>() == 12);

#[link(name = "gdi32")]
unsafe extern "system" {
    fn D3DKMTOpenAdapterFromGdiDisplayName(desc: *mut D3dkmtOpenAdapterFromGdiDisplayName) -> i32;
    fn D3DKMTOpenAdapterFromLuid(desc: *mut D3dkmtOpenAdapterFromLuid) -> i32;
    fn D3DKMTCloseAdapter(desc: *const D3dkmtCloseAdapter) -> i32;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn AllocateLocallyUniqueId(luid: *mut LUID) -> i32;
}

/// An open D3DKMT adapter, closed when it is dropped.
pub struct KmtAdapter {
    handle: u32,
    luid: LUID,
}

impl KmtAdapter {
    /// Open the adapter of the primary display, named by its GDI display name.
    ///
    /// # Errors
    ///
    /// The `NTSTATUS` of the failed open.
    pub fn open_primary() -> Result<Self, i32> {
        let mut open = D3dkmtOpenAdapterFromGdiDisplayName {
            device_name: [0; 32],
            adapter: 0,
            adapter_luid: LUID {
                low_part: 0,
                high_part: 0,
            },
            vid_pn_source_id: 0,
        };
        for (slot, unit) in open
            .device_name
            .iter_mut()
            .zip(PRIMARY_DISPLAY_NAME.encode_utf16())
        {
            *slot = unit;
        }
        // SAFETY: gdi32 export; `open` is a live, initialised struct of the
        // documented layout whose name is NUL-terminated (the array is zeroed past it).
        let status = unsafe { D3DKMTOpenAdapterFromGdiDisplayName(&raw mut open) };
        if status != 0 {
            return Err(status);
        }
        Ok(Self {
            handle: open.adapter,
            luid: open.adapter_luid,
        })
    }

    /// Open the adapter `luid` names.
    ///
    /// # Errors
    ///
    /// The `NTSTATUS` of the failed open.
    pub fn open_by_luid(luid: LUID) -> Result<Self, i32> {
        let mut open = D3dkmtOpenAdapterFromLuid {
            adapter_luid: luid,
            adapter: 0,
        };
        // SAFETY: gdi32 export; `open` is a live, initialised struct of the documented layout.
        let status = unsafe { D3DKMTOpenAdapterFromLuid(&raw mut open) };
        if status != 0 {
            return Err(status);
        }
        Ok(Self {
            handle: open.adapter,
            luid: open.adapter_luid,
        })
    }

    /// The `D3DKMT_HANDLE` of the adapter, valid until it is dropped.
    pub const fn handle(&self) -> u32 {
        self.handle
    }

    /// The LUID the open reported for the adapter.
    pub const fn luid(&self) -> &LUID {
        &self.luid
    }
}

impl Drop for KmtAdapter {
    fn drop(&mut self) {
        let close = D3dkmtCloseAdapter {
            adapter: self.handle,
        };
        // SAFETY: gdi32 export; `close` names the adapter handle this value opened.
        let status = unsafe { D3DKMTCloseAdapter(&raw const close) };
        if status != 0 {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "D3DKMTCloseAdapter({:#x}) failed (status {status:#x}); the adapter handle stays \
                 open until the process ends",
                self.handle
            );
        }
    }
}

/// Read the adapter LUID the driver reports, or allocate one when it reports none.
pub fn adapter_luid() -> (u32, i32) {
    let status = match KmtAdapter::open_primary() {
        Ok(adapter) => {
            let luid = adapter.luid();
            if luid.low_part != 0 || luid.high_part != 0 {
                return (luid.low_part, luid.high_part);
            }
            0
        }
        Err(status) => status,
    };
    let mut allocated = LUID {
        low_part: 0,
        high_part: 0,
    };
    // SAFETY: advapi32 export; `allocated` is a writable `LUID`.
    let ok = unsafe { AllocateLocallyUniqueId(&raw mut allocated) };
    mtld3d_shared::log_once_info!(
        target: LOG_TARGET,
        "GetAdapterLUID: the display driver reports no LUID for {PRIMARY_DISPLAY_NAME} \
         (status {status:#x}); the adapter is named by a LUID allocated for the process \
         (allocated={})",
        ok != 0
    );
    (allocated.low_part, allocated.high_part)
}

/// Win32 `D3DKMT_OPENADAPTERFROMGDIDISPLAYNAME`: a GDI display name in, its adapter out.
#[repr(C)]
struct D3dkmtOpenAdapterFromGdiDisplayName {
    device_name: [u16; 32],
    adapter: u32,
    adapter_luid: LUID,
    vid_pn_source_id: u32,
}

/// Win32 `D3DKMT_OPENADAPTERFROMLUID`: a LUID in, its adapter out.
#[repr(C)]
struct D3dkmtOpenAdapterFromLuid {
    adapter_luid: LUID,
    adapter: u32,
}

/// Win32 `D3DKMT_CLOSEADAPTER`: the adapter handle an open handed out.
#[repr(C)]
struct D3dkmtCloseAdapter {
    adapter: u32,
}
