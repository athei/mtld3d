//! Opening the Metal storage of a texture another Direct3D runtime of the process shares.
//!
//! An extended D3D9 device opens a `D3DPOOL_DEFAULT` texture through the
//! `pSharedHandle` argument of `CreateTexture`. The Direct3D 11 runtime of the
//! same process creates such a texture with `newSharedTextureWithDescriptor:`
//! and names its storage by the Mach port of its `MTLSharedTextureHandle`.
//! The private data of the texture's D3DKMT resource carries a name for that
//! port (`mtld3d_core::shared_texture`), in one of two forms. A name of the
//! form `DXMT_shared_v2_<broker>_<id>` asks the broker port the creating
//! runtime registered with the bootstrap server under the name's first 31
//! bytes for the port it publishes under `<id>`; any other name is the port's
//! own registration with the bootstrap server. [`open_shared_texture`]
//! resolves that name, makes an `MTLTexture` of this runtime over the same
//! storage and files it in the device record's [`SharedTextures`] under the
//! texture's id: `CreateTexture` has to answer before the encoder creates the
//! texture from its creation record, which then adopts the filed storage.
//!
//! `initWithMachPort:` is not in Metal's headers. It makes the handle of a
//! shared texture from a send right to the port the creating runtime made with
//! `createMachPort`. `MachPortTextureHandle` declares it, and the class is
//! probed for it before use, so a macOS without it refuses the open with a
//! logged line instead of raising.

use std::{
    ffi::{CStr, CString},
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU32, Ordering},
    },
};

use mtld3d_core::upload_pass::needs_render_target;
use mtld3d_shared::{
    MetalHandle, OpenSharedTextureParams, mtl::TextureUsage, mtl_handle::MTLTextureKind,
};
use objc2::{
    AnyThread, ClassType, extern_class, extern_methods,
    rc::{Allocated, Retained},
    runtime::{ProtocolObject, Sel},
};
use objc2_foundation::{NSObject, NSString};
use objc2_metal::{
    MTLCommandQueue, MTLDevice, MTLResource, MTLSharedTextureHandle, MTLStorageMode, MTLTexture,
    MTLTextureType, MTLTextureUsage,
};
use rustc_hash::FxHashMap;

use super::{
    device::min_linear_texture_align,
    handle::{IntoRetained, ReleaseRetain},
    record::DeviceRecord,
    texture::mtl_pixel_format,
};
use crate::{
    LOG_TARGET,
    mach::{self, SendRight},
};

/// What a broker-form name starts with.
const V2_PREFIX: &[u8] = b"DXMT_shared_v2_";
/// Bytes of the broker's service name: the prefix and the broker's 16 hex digits.
const V2_SERVICE_LEN: usize = 31;
/// Bytes of a broker-form name: the broker's service name, `_` and the id's 16 hex digits.
const V2_NAME_LEN: usize = 48;

/// The shared textures one device opened, by `TextureId`, one retain each.
///
/// [`open_shared_texture`] fills it on the API thread inside `CreateTexture`,
/// before the texture's creation record is submitted. The device's encoder
/// takes a retain of its own from [`Self::storage`] each time it creates the
/// texture from that record, and gives the entry back with [`Self::release`]
/// when the texture's destroy record arrives. Every entry owns one retain of
/// its texture; dropping the table, with the device record, releases the ones
/// left.
pub struct SharedTextures {
    textures: Mutex<FxHashMap<u64, MetalHandle<MTLTextureKind>>>,
    /// How many entries `textures` holds, so [`Self::release`] can skip the lock at zero.
    ///
    /// Changed only under the lock, so while the lock is free it equals the
    /// number of entries. The API thread raises it in [`Self::insert`]; the
    /// encoder thread lowers it in [`Self::release`]. The id a release names
    /// was filed by an open that returned before `CreateTexture` queued the
    /// texture's creation record, and the destroy record follows the creation
    /// record in the device's frame stream. The hand-off of that stream to the
    /// encoder thread (`submit_handler`) orders the raise before the load, and
    /// every lowering removes an entry whose raise came first under the lock,
    /// so the load reads at least one while the id's entry exists: a zero it
    /// reads is never stale for that id. A stale nonzero costs one lock.
    live: AtomicU32,
}

impl Default for SharedTextures {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedTextures {
    #[must_use]
    pub fn new() -> Self {
        Self {
            textures: Mutex::new(FxHashMap::default()),
            live: AtomicU32::new(0),
        }
    }

    /// File `texture` under `tex_id`, taking over its retain.
    ///
    /// Texture ids are unique in the process, so an id is filed once. A second
    /// open under one id replaces the first entry and releases its texture,
    /// warned once, rather than leaving a retain nothing can reach.
    pub fn insert(&self, tex_id: u64, texture: Retained<ProtocolObject<dyn MTLTexture>>) {
        // SAFETY: `Retained::into_raw` hands over the texture's retain, which
        // the entry owns from here on.
        let handle =
            unsafe { MetalHandle::<MTLTextureKind>::new(Retained::into_raw(texture) as u64) };
        let mut textures = self.lock();
        let replaced = textures.insert(tex_id, handle);
        if replaced.is_none() {
            self.live.fetch_add(1, Ordering::Relaxed);
        }
        drop(textures);
        let Some(replaced) = replaced else {
            return;
        };
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "shared texture {tex_id:#x}: opened twice; the storage opened first is released"
        );
        // SAFETY: the replaced entry owned this retain and has left the table,
        // so nothing else names it.
        unsafe { replaced.release_retain() };
    }

    /// A retain of the storage filed under `tex_id` for the caller, `None` when none is.
    ///
    /// The entry keeps its own retain, so a create that fails after the call,
    /// or a later create of the same id, finds the storage again.
    pub fn storage(&self, tex_id: u64) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
        self.lock()
            .get(&tex_id)
            .and_then(|handle| handle.into_retained())
    }

    /// Remove the entry of `tex_id` and release its retain, if the table has one.
    ///
    /// The encoder calls it for every texture it destroys, shared or not, so
    /// it returns after one atomic load while the table is empty; `live`
    /// argues why that load cannot miss an entry. The retain is released after
    /// the lock is dropped.
    pub fn release(&self, tex_id: u64) {
        if self.live.load(Ordering::Relaxed) == 0 {
            return;
        }
        let mut textures = self.lock();
        let Some(handle) = textures.remove(&tex_id) else {
            // Another texture's destroy while a shared one is filed: not ours to release.
            return;
        };
        self.live.fetch_sub(1, Ordering::Relaxed);
        drop(textures);
        log::debug!(target: LOG_TARGET,
            "shared texture {tex_id:#x}: destroyed; the table's retain of its storage is released");
        // SAFETY: the entry owned this retain and has left the table, so
        // nothing else names it.
        unsafe { handle.release_retain() };
    }

    fn lock(&self) -> MutexGuard<'_, FxHashMap<u64, MetalHandle<MTLTextureKind>>> {
        self.textures.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for SharedTextures {
    fn drop(&mut self) {
        let textures = self
            .textures
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        for (_, handle) in textures.drain() {
            // SAFETY: each entry owns one retain of its texture, and the table
            // goes away with it.
            unsafe { handle.release_retain() };
        }
    }
}

/// Open the storage `params` names and file it in `record`'s table under `params.tex_id`.
///
/// Runs on the API thread inside `CreateTexture`. The storage has to be the
/// 2D, single-level, single-sample `Private` texture of the extent and format
/// the D3D9 create describes, since every later use of the D3D9 texture is
/// sized from those arguments and the encoder adopts it as a texture of its
/// own. Its usage has to allow sampling, and rendering when the D3D9 usage
/// asks for a render target or the texture's uploads take the upload pass
/// (`needs_render_target`). Anything else is refused with one logged line that
/// names what was found and what was expected.
///
/// The name is resolved to a send right by `look_up_service`, and the
/// storage opened over that right by `open_port`. The right is deallocated
/// once the handle and the texture are made, whether or not they were: neither
/// takes over the user reference the look-up added, so a kept right would hold
/// one more reference to the port per open for the life of the process.
///
/// Returns whether the table holds the storage; a refusal is logged.
pub fn open_shared_texture(record: &DeviceRecord, params: &OpenSharedTextureParams) -> bool {
    let tex_id = params.tex_id;
    let Ok(service) = CStr::from_bytes_until_nul(&params.name) else {
        log::error!(target: LOG_TARGET,
            "shared texture {tex_id:#x}: the service name is not NUL-terminated; refused");
        return false;
    };
    let Some(port) = look_up_service(tex_id, service) else {
        return false;
    };
    open_port(record, params, port, service)
}

/// The send right the name `service` resolves to, `None` when that fails.
///
/// A broker-form name ([`broker_name`]) is requested from its broker; any
/// other name is looked up with the bootstrap server.
fn look_up_service(tex_id: u64, service: &CStr) -> Option<SendRight> {
    if let Some((broker, id)) = broker_name(service) {
        return mach::request_shared_port(&broker, id)
            .inspect_err(|error| {
                log::error!(target: LOG_TARGET,
                    "shared texture {tex_id:#x}: requesting {id:#x} from {broker:?}: {error}; \
                     refused");
            })
            .ok();
    }
    mach::look_up(service)
        .inspect_err(|error| {
            log::error!(target: LOG_TARGET,
                "shared texture {tex_id:#x}: looking up {service:?}: {error}; refused");
        })
        .ok()
}

/// The broker's service name and the id of a broker-form name, `None` for any other name.
///
/// The form is exactly `DXMT_shared_v2_<broker>_<id>`, where `<broker>` and
/// `<id>` are 16 lowercase hex digits each, most significant first. The
/// broker's service name is the first [`V2_SERVICE_LEN`] bytes.
fn broker_name(name: &CStr) -> Option<(CString, u64)> {
    let bytes = name.to_bytes();
    if bytes.len() != V2_NAME_LEN {
        return None;
    }
    let (service, id) = bytes.split_at(V2_SERVICE_LEN);
    let broker = service.strip_prefix(V2_PREFIX)?;
    let id = id.strip_prefix(b"_")?;
    lower_hex(broker)?;
    let id = lower_hex(id)?;
    let service = CString::new(service).expect("a C string's bytes hold no NUL");
    Some((service, id))
}

/// The value of `digits` as lowercase hex digits, `None` when one is not.
///
/// Callers pass at most 16 digits, so the value fits.
fn lower_hex(digits: &[u8]) -> Option<u64> {
    digits.iter().try_fold(0u64, |value, &digit| {
        let nibble = match digit {
            b'0'..=b'9' => digit - b'0',
            b'a'..=b'f' => digit - b'a' + 10,
            _ => return None,
        };
        Some((value << 4) | u64::from(nibble))
    })
}

/// Open the storage the send right `port` names and file it under `params.tex_id`.
///
/// Everything [`open_shared_texture`] does after the look-up. `port` is
/// deallocated once the handle and the texture are made, or on the refusal
/// that comes first. `service` names the port in the log lines.
fn open_port(
    record: &DeviceRecord,
    params: &OpenSharedTextureParams,
    port: SendRight,
    service: &CStr,
) -> bool {
    let tex_id = params.tex_id;
    let Some(queue) = record.queue().into_retained() else {
        log::error!(target: LOG_TARGET,
            "shared texture {tex_id:#x}: the device record holds no command queue; refused");
        return false;
    };
    let device = queue.device();
    let texture = texture_over_port(&device, tex_id, &port, service);
    drop(port);
    let Some(texture) = texture else {
        return false;
    };
    let mut needed = MTLTextureUsage::ShaderRead;
    if params.usage.contains(TextureUsage::RENDER_TARGET)
        || needs_render_target(
            params.d3d_format,
            params.pixel_format,
            params.width,
            1,
            min_linear_texture_align(&device),
        )
    {
        needed |= MTLTextureUsage::RenderTarget;
    }
    if let Some(mismatch) = mismatch(&texture, params, needed) {
        log::error!(target: LOG_TARGET,
            "shared texture {tex_id:#x}: {service:?} has {mismatch}; refused");
        return false;
    }
    texture.setLabel(Some(&NSString::from_str(&format!(
        "mtld3d-sharedtex-{tex_id:#x}"
    ))));
    log::info!(target: LOG_TARGET,
        "shared texture {tex_id:#x}: opened {service:?} as {}x{} {:?} usage={:#x} \
         (registry id {:#x})",
        params.width, params.height, params.pixel_format, texture.usage().0, device.registryID());
    record.shared_textures().insert(tex_id, texture);
    true
}

/// The texture behind the shared texture port `port`, made on `device`.
fn texture_over_port(
    device: &ProtocolObject<dyn MTLDevice>,
    tex_id: u64,
    port: &SendRight,
    service: &CStr,
) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    if !MachPortTextureHandle::class().responds_to(Sel::register(c"initWithMachPort:")) {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET,
            "shared texture: this macOS's MTLSharedTextureHandle has no initWithMachPort:, so no \
             texture of another runtime opens; every open is refused");
        return None;
    }
    // SAFETY: the class answers `initWithMachPort:`, probed above, and `port`
    // is a live send right of this task.
    let handle = unsafe {
        MachPortTextureHandle::init_with_mach_port(MachPortTextureHandle::alloc(), port.name())
    };
    let Some(handle) = handle else {
        log::error!(target: LOG_TARGET,
            "shared texture {tex_id:#x}: initWithMachPort: made no handle for {service:?}; refused");
        return None;
    };
    let Ok(handle) = handle.downcast::<MTLSharedTextureHandle>() else {
        log::error!(target: LOG_TARGET,
            "shared texture {tex_id:#x}: initWithMachPort: answered another class for \
             {service:?}; refused");
        return None;
    };
    let texture = device.newSharedTextureWithHandle(&handle);
    if texture.is_none() {
        log::error!(target: LOG_TARGET,
            "shared texture {tex_id:#x}: no texture behind {service:?} on device registry id \
             {:#x} (another GPU, or the port is not a shared texture's); refused",
            device.registryID());
    }
    texture
}

/// Why `texture` cannot back the D3D9 texture `params` describes, `None` when it can.
fn mismatch(
    texture: &ProtocolObject<dyn MTLTexture>,
    params: &OpenSharedTextureParams,
    needed: MTLTextureUsage,
) -> Option<String> {
    let width = usize::try_from(params.width).expect("u32 fits usize");
    let height = usize::try_from(params.height).expect("u32 fits usize");
    if (texture.width(), texture.height()) != (width, height) {
        return Some(format!(
            "extent {}x{}, expected {width}x{height}",
            texture.width(),
            texture.height()
        ));
    }
    if texture.textureType() != MTLTextureType::Type2D {
        return Some(format!(
            "texture type {:?}, expected {:?}",
            texture.textureType(),
            MTLTextureType::Type2D
        ));
    }
    if texture.mipmapLevelCount() != 1 {
        return Some(format!(
            "{} mip levels, expected 1",
            texture.mipmapLevelCount()
        ));
    }
    if texture.sampleCount() != 1 {
        return Some(format!("{} samples, expected 1", texture.sampleCount()));
    }
    let format = mtl_pixel_format(params.pixel_format);
    if texture.pixelFormat() != format {
        return Some(format!(
            "pixel format {:?}, expected {format:?} ({:?})",
            texture.pixelFormat(),
            params.pixel_format
        ));
    }
    if texture.storageMode() != MTLStorageMode::Private {
        return Some(format!(
            "storage mode {:?}, expected {:?}",
            texture.storageMode(),
            MTLStorageMode::Private
        ));
    }
    if !texture.usage().contains(needed) {
        return Some(format!(
            "usage {:#x}, expected at least {:#x}",
            texture.usage().0,
            needed.0
        ));
    }
    None
}

extern_class!(
    /// `MTLSharedTextureHandle`, declared again to carry an initializer Metal's headers leave out.
    ///
    /// The same Objective-C class as `objc2_metal::MTLSharedTextureHandle`; an
    /// instance is downcast to that type, a checked cast, before Metal is
    /// handed it.
    #[unsafe(super(NSObject))]
    #[name = "MTLSharedTextureHandle"]
    struct MachPortTextureHandle;
);

impl MachPortTextureHandle {
    extern_methods!(
        /// The handle of the shared texture `port` names, `None` when it names none.
        ///
        /// # Safety
        ///
        /// The class answers `initWithMachPort:`, and `port` is a send right of
        /// this task.
        #[unsafe(method(initWithMachPort:))]
        #[unsafe(method_family = init)]
        unsafe fn init_with_mach_port(
            this: Allocated<Self>,
            port: libc::mach_port_t,
        ) -> Option<Retained<Self>>;
    );
}

#[cfg(test)]
mod tests;
