//! Opening and creating the textures an extended device shares with the other Direct3D runtimes.
//!
//! An extended device's default-pool `CreateTexture` and
//! `CreateOffscreenPlainSurface` read a non-null `*pSharedHandle` as the
//! handle of a shared texture to open, and a null one as a request for a new
//! shared texture (`mtld3d_core::shared_texture` has which shapes share and
//! the record a handle names). [`open`] runs the steps of an open in order:
//! the platform reads the record of the D3DKMT resource the handle names, the
//! record is checked against the create, and the unix side opens the Metal
//! storage the record names and files it under the texture's id, where the
//! encoder adopts it when the texture's creation record arrives. [`export`]
//! runs them the other way: the unix side creates the storage, publishes its
//! port and files it, and the platform creates the D3DKMT resource whose
//! record names the port, whose global handle the create hands back.
//! [`revoke`] ends that port's publication at the texture's final release.
//!
//! Nothing orders the two runtimes' GPU work on the texture: each submits to
//! its own Metal command queue, and Metal orders no work between two queues.
//! The application orders it with what each API gives it, a Direct3D 11
//! flush or event query on the producing side and a D3D9 read-back or query
//! on the consuming one, which is what an application written for legacy
//! shared handles does.

use log::info;
use mtld3d_core::{
    ids::TextureId,
    shared_texture::{SharedTextureRecord, export_record, global_handle},
};
use mtld3d_shared::{
    CreateSharedTextureParams, OpenSharedTextureParams, RevokeSharedTextureParams,
    SHARED_TEXTURE_NAME_LEN,
    mtl::{PixelFormat, TextureUsage},
    record_handle::DeviceRecordHandle,
};

use crate::{
    D3DERR_INVALIDCALL, LOG_TARGET,
    platform::{self, SharedResource},
    unix_call::unix_call,
};

/// The texture a `CreateTexture` that opens a shared one describes, and the device it is made on.
pub struct ShareRequest {
    /// The device record whose shared-texture table files the opened storage.
    pub record_handle: DeviceRecordHandle,
    /// The id the texture is created under, the key of its entry in that table.
    pub texture_id: TextureId,
    pub width: u32,
    pub height: u32,
    /// The D3D9 format of the create.
    pub d3d_format: u32,
    /// The Metal format the D3D9 format maps to, which the storage has to have.
    pub pixel_format: PixelFormat,
    /// The usage of the create, which the storage has to allow.
    pub usage: TextureUsage,
}

/// Open the shared texture `slot` names, the value the application's `pSharedHandle` slot holds.
///
/// On success the unix side holds the texture's storage under the request's
/// texture id until the texture's destroy reaches the encoder. Each refusal is
/// logged once per kind.
///
/// # Errors
///
/// The HRESULT of the create: `D3DERR_INVALIDCALL` for a value that is no
/// D3DKMT global handle, names no shared resource, or names one that is not
/// the texture the create describes or whose storage does not open, and
/// `D3DERR_NOTAVAILABLE` when no D3DKMT device can be made or the resource
/// carries no record of the Direct3D 11 runtime.
pub fn open(request: &ShareRequest, slot: usize) -> Result<(), i32> {
    let (width, height) = (request.width, request.height);
    let Some(global) = global_handle(slot) else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "reject CreateTexture({width}x{height}) with a pSharedHandle holding {slot:#x} → \
             INVALIDCALL: no D3DKMT global handle (D3D9 opens neither an NT handle nor a pointer)"
        );
        return Err(D3DERR_INVALIDCALL);
    };
    let bytes = platform::shared_resource_runtime_data(global).map_err(|error| {
        let hr = error.hresult();
        mtld3d_shared::log_once_warn_by!(
            target: LOG_TARGET,
            key: error.key(),
            "reject CreateTexture({width}x{height}) with shared handle {global:#x} → {hr:#010x}: \
             {error}"
        );
        hr
    })?;
    let record = SharedTextureRecord::from_bytes(&bytes);
    if !record.describes_texture(width, height) {
        let (found_width, found_height) = record.extent();
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "reject CreateTexture({width}x{height}) with shared handle {global:#x} → INVALIDCALL: \
             the handle names a dimension-{} {found_width}x{found_height} resource with {} array \
             slices and {} samples (DXGI format {}), not a single-sample 2D texture of {width}x\
             {height}",
            record.dimension(),
            record.array_size(),
            record.sample_count(),
            record.format()
        );
        return Err(D3DERR_INVALIDCALL);
    }
    if record.keyed_mutex() != 0 {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "CreateTexture: shared handle {global:#x} carries keyed mutex {:#x}, which D3D9 has \
             no call to acquire; the texture is used without it",
            record.keyed_mutex()
        );
    }
    let mut params = OpenSharedTextureParams {
        record_handle: request.record_handle,
        tex_id: request.texture_id.raw(),
        width,
        height,
        d3d_format: request.d3d_format,
        pixel_format: request.pixel_format,
        usage: request.usage,
        pad0: 0,
        name: *record.service_name(),
        pad1: [0; 2],
    };
    let status = unix_call(&mut params);
    if status != 0 {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "reject CreateTexture({width}x{height}) with shared handle {global:#x} → INVALIDCALL: \
             its Metal storage did not open (status {status:#x}; mtld3d::unix says why)"
        );
        return Err(D3DERR_INVALIDCALL);
    }
    info!(
        target: LOG_TARGET,
        "CreateTexture: opened shared handle {global:#x} as texture {:#x} ({width}x{height}, \
         DXGI format {}, bind {:#x}, misc {:#x}, mips {})",
        request.texture_id.raw(),
        record.format(),
        record.bind_flags(),
        record.misc_flags(),
        record.mip_levels()
    );
    Ok(())
}

/// End the name of the texture `texture_id` a device of `record_handle` created shared.
///
/// The texture's final release calls it before it destroys the texture's
/// D3DKMT resource. Under Wine every process created with handle inheritance
/// while the texture lived holds a reference on that resource, which keeps its
/// global handle resolving until the process exits; with the port's
/// publication revoked here, an open of the handle still finds no storage once
/// `Release` returns.
///
/// A texture adopted on a device other than its creator's has no publication
/// under that device's record, so its revoke finds none and ends no name here.
/// That outcome is logged at debug.
pub fn revoke(record_handle: DeviceRecordHandle, texture_id: TextureId) {
    let mut params = RevokeSharedTextureParams {
        record_handle,
        tex_id: texture_id.raw(),
    };
    let status = unix_call(&mut params);
    if status != 0 {
        log::debug!(
            target: LOG_TARGET,
            "Release of shared texture {:#x}: no publication under this device's record (status \
             {status:#x})",
            texture_id.raw()
        );
    }
}

/// What a create that asked for a new shared texture made.
pub struct Exported {
    /// Whether the unix side filed shared storage under the texture's id, which the texture adopts.
    pub filed: bool,
    /// The resource whose global handle names the texture, `None` when none was created.
    pub resource: Option<SharedResource>,
}

/// Create the shared texture `request` describes, and the resource whose handle names it.
///
/// The create goes on whatever this returns, as D3D9 has the texture in
/// either case: storage the unix side filed is the texture's, shared or not,
/// and a texture without a resource is one no other runtime opens. Each
/// failure is logged once per kind.
pub fn export(request: &ShareRequest) -> Exported {
    let (width, height) = (request.width, request.height);
    let mut params = CreateSharedTextureParams {
        record_handle: request.record_handle,
        tex_id: request.texture_id.raw(),
        width,
        height,
        pixel_format: request.pixel_format,
        pad0: 0,
        name: [0; SHARED_TEXTURE_NAME_LEN],
        pad1: [0; 2],
    };
    let status = unix_call(&mut params);
    if status != 0 {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "CreateTexture({width}x{height}) with a null shared handle: its Metal storage was not \
             created shared (status {status:#x}; mtld3d::unix says why); the texture is created \
             unshared and the handle stays null"
        );
        return Exported {
            filed: false,
            resource: None,
        };
    }
    let Some(record) = export_record(&params.name, width, height, request.d3d_format) else {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "CreateTexture({width}x{height}) with a null shared handle: format {} has no record \
             of a shared texture; the handle stays null",
            request.d3d_format
        );
        return Exported {
            filed: true,
            resource: None,
        };
    };
    let resource = platform::create_shared_resource(&record)
        .inspect_err(|error| {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "CreateTexture({width}x{height}) with a null shared handle: {error}; the texture \
                 is no other runtime's to open and the handle stays null"
            );
        })
        .ok();
    if let Some(resource) = &resource {
        info!(
            target: LOG_TARGET,
            "CreateTexture: created texture {:#x} ({width}x{height}, format {}) shared as handle \
             {:#x}",
            request.texture_id.raw(),
            request.d3d_format,
            resource.global_handle()
        );
    }
    Exported {
        filed: true,
        resource,
    }
}
