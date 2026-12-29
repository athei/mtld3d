use core::ffi::c_void;
use std::sync::Arc;

use log::trace;
use mtld3d_core::{
    api_lock::ApiGuard,
    back_buffer_ring::BackBufferTextures,
    device_refs::RefHolder,
    encoder_data::{ColorRegionUpdate, StretchKind},
    held_pages::{HeldPages, PageHolder},
    page_box::PageBox,
    perf::SurfaceSubCategory,
    render_scale::{RenderScale, TargetExtent},
    surface_lock::{ColorSurfaceLock, classify_color_surface_lock},
};
use mtld3d_shared::{
    BlitTextureToBufferParams, InPtr, InPtrMut, MetalHandle, OutPtr, ValueIn, VtableThis,
    mtl_handle::MTLTextureKind,
};
use mtld3d_types::{
    D3DFMT_A1R5G5B5, D3DFMT_A8R8G8B8, D3DFMT_R5G6B5, D3DFMT_R8G8B8, D3DFMT_X1R5G5B5,
    D3DFMT_X8R8G8B8, D3DLOCK_DISCARD, D3DLOCK_READONLY, D3DLOCKED_RECT, D3DPOOL_DEFAULT,
    D3DPRESENTFLAG_LOCKABLE_BACKBUFFER, D3DRECT, D3DRTYPE_SURFACE, D3DSURFACE_DESC,
    D3DUSAGE_DEPTHSTENCIL, D3DUSAGE_DYNAMIC, D3DUSAGE_RENDERTARGET, Guid, IDirect3DSurface9Vtbl,
};

use super::{
    D3D_OK, D3DERR_INVALIDCALL, LOG_TARGET,
    com_ref::ComUnknown,
    device::{DeviceInner, QueuedReadback},
    encoder::ResampledUpload,
    null_out,
    platform::SurfaceDc,
    private_data::PrivateDataStore,
    texture::{Direct3DTexture9, TextureInner},
    unix_call::unix_call,
};

static DIRECT3D_SURFACE9_VTBL: IDirect3DSurface9Vtbl = IDirect3DSurface9Vtbl {
    query_interface: surface_query_interface,
    add_ref: surface_add_ref,
    release: surface_release,
    get_device: surface_get_device,
    set_private_data: surface_set_private_data,
    get_private_data: surface_get_private_data,
    free_private_data: surface_free_private_data,
    set_priority: surface_set_priority,
    get_priority: surface_get_priority,
    pre_load: surface_pre_load,
    get_type: surface_get_type,
    get_container: surface_get_container,
    get_desc: surface_get_desc,
    lock_rect: surface_lock_rect,
    unlock_rect: surface_unlock_rect,
    get_dc: surface_get_dc,
    release_dc: surface_release_dc,
};

/// The system-memory bytes a read-back blit writes into.
///
/// Resolved from the destination surface of `GetRenderTargetData` /
/// `GetFrontBufferData` by [`Direct3DSurface9::system_memory_blit_dst`]. The
/// blit takes the whole backing as its Metal buffer and writes `height` rows
/// of `bytes_per_row` from its start, which is the layout the destination's
/// own `LockRect` reports.
pub struct SystemMemoryDst {
    /// Address of the destination's first row.
    pub ptr: u64,
    /// Page-aligned length of the backing, the length the Metal wrapper takes.
    pub len: u64,
    /// Width the destination reports from `GetDesc` / `GetLevelDesc`.
    pub width: u32,
    /// Height the destination reports from `GetDesc` / `GetLevelDesc`.
    pub height: u32,
    /// Row stride the destination's own `LockRect` reports.
    pub bytes_per_row: u32,
    /// The destination's D3D9 format (`D3DFMT_*`).
    pub format: u32,
}

/// Marks a surface as one of the device's **implicit** (device-owned) surfaces.
///
/// `None` marks an ordinary app-owned surface.
///
/// Implicit surfaces are cached on `DeviceInner`, created with refcount 0,
/// forward their refcount to the device on the 0↔1 boundary, are never freed
/// when their refcount reaches 0 (destroyed only at their owner's teardown), and
/// resolve their Metal handle + dimensions **live** from the device every call
/// — so a backbuffer/depth texture recreated by a window resize
/// (`DeviceInner::apply_auto_resize`) or `Reset` is never observed through a
/// freed handle. [`Self::SwapChainBackbuffer`] shares the counting alone: its
/// swap chain caches and destroys it, and it keeps its own handles and size.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ImplicitKind {
    /// Ordinary surface: normal refcount-1 lifecycle, snapshot fields.
    None,
    /// A back buffer of the implicit swap chain, by its `GetBackBuffer` index.
    ///
    /// Index 0 is the implicit render target (`GetRenderTarget(0)`). Resolves
    /// its textures from the device's buffer at that index, which `Present`
    /// moves, and its size from the device's back buffer.
    Backbuffer(u8),
    /// The implicit depth-stencil (`GetDepthStencilSurface`).
    ///
    /// Resolves depth handle + dims + format from the device's current
    /// depth-stencil.
    DepthStencil,
    /// The back buffer of an additional swap chain, which owns it.
    ///
    /// Lives as the other two do, but its size and textures are the swap
    /// chain's own, so they are the stored fields rather than the device's.
    SwapChainBackbuffer,
}

/// Resource-wide `LockRect`/`GetDC` mutual-exclusion state.
///
/// Tracks the D3D9 per-resource map bookkeeping: an outstanding-map count plus
/// a DC-in-use flag. Stored on a `SurfaceInner` for a standalone surface (a
/// single-sub-resource resource) and on a `TextureInner` for every shell a
/// texture hands out, which share one per-resource state — D3D9 gates `GetDC`
/// against the *whole* texture while still permitting two distinct levels or
/// faces to be `LockRect`-mapped at once.
///
/// The per-sub-resource lock flag (`SurfaceFlags::MAPPED` for a standalone
/// surface, the parent texture's own per-level / per-face flag for a shell)
/// lives elsewhere; this struct holds only the resource-wide pieces:
/// * `map_count` — number of outstanding standalone-surface locks **plus** an
///   outstanding DC. `GetDC` is rejected whenever it is non-zero.
/// * `dc_in_use` — a `GetDC` is outstanding somewhere on the resource. Blocks
///   every `LockRect`, and turns an `UnlockRect` of an unmapped sub-resource
///   into a no-op success (the D3D9 behavior the conformance test asserts).
/// * `held_dc` — the GDI objects of that outstanding `GetDC`.
/// * `holder`: the `(cube face, mip level)` whose `GetDC` returned them, the
///   one subresource whose `ReleaseDC` may give them back.
pub struct DcLockState {
    map_count: u32,
    dc_in_use: bool,
    held_dc: SurfaceDc,
    holder: (u32, u32),
}

impl Default for DcLockState {
    fn default() -> Self {
        Self {
            map_count: 0,
            dc_in_use: false,
            held_dc: SurfaceDc::NULL,
            holder: (u32::MAX, 0),
        }
    }
}

impl DcLockState {
    /// Whether a `GetDC` is outstanding somewhere on the resource.
    pub const fn dc_in_use(&self) -> bool {
        self.dc_in_use
    }

    /// Tear down any GDI objects of an outstanding `GetDC` and reset to the unlocked state.
    ///
    /// Called at resource teardown (a cube texture finalizing with a face's DC
    /// never released) so the memory DC + DIB do not leak.
    pub fn teardown(&mut self) {
        crate::platform::destroy_surface_dc(self.held_dc);
        *self = Self::default();
    }
}

/// The pixel store and geometry a `GetDC` wraps.
pub struct SurfaceDcSource {
    pub memory: *mut u8,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
}

/// A surface's multisample configuration as D3D9 states it and Metal needs it.
///
/// `multi_sample_type` / `multi_sample_quality` are the values `GetDesc`
/// reports back, and `sample_count` is what they resolve to for Metal. Kept
/// together because the three are always set and read as one.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SurfaceMultiSample {
    pub multi_sample_type: u32,
    pub multi_sample_quality: u32,
    /// Sample count the two fields resolve to; 1 for a single-sampled surface.
    pub sample_count: u8,
}

impl SurfaceMultiSample {
    /// A surface with no multisampling.
    pub const NONE: Self = Self {
        multi_sample_type: 0,
        multi_sample_quality: 0,
        sample_count: 1,
    };
}

/// Everything [`Direct3DSurface9::new_color_target`] needs to build the surface.
///
/// `width` and `height` are the logical extent `GetDesc` reports;
/// `render_scale` is the factor the Metal texture was allocated at. `usage` is
/// `D3DUSAGE_RENDERTARGET` for a render target and `0` for an offscreen-plain
/// `D3DPOOL_DEFAULT` surface. The multisample trio travels as one value.
pub struct ColorTargetCreateInfo {
    pub device_inner: *mut DeviceInner,
    pub metal_color_handle: MetalHandle<MTLTextureKind>,
    /// sRGB twin view of the colour texture, NULL when the format has none.
    pub metal_color_srgb_handle: MetalHandle<MTLTextureKind>,
    /// Multisampled companion, NULL when the surface is single-sampled.
    pub metal_msaa_handle: MetalHandle<MTLTextureKind>,
    /// sRGB twin view of that companion, NULL whenever the companion is.
    pub metal_msaa_srgb_handle: MetalHandle<MTLTextureKind>,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub usage: u32,
    pub render_scale: RenderScale,
    pub multi_sample: SurfaceMultiSample,
}

#[repr(C)]
pub struct Direct3DSurface9 {
    vtbl: *const IDirect3DSurface9Vtbl,
    refcount: u32,
    /// Device-internal "bound slot" refcount, kept in sync by `CachedComPtr<_, Bound>`.
    ///
    /// The wrapper is destroyed only when both `refcount` and
    /// `private_refcount` reach zero.
    private_refcount: u32,
    inner: *mut SurfaceInner,
}

impl Direct3DSurface9 {
    /// Standalone color render-target surface.
    ///
    /// Created by `CreateRenderTarget` and by `CreateOffscreenPlainSurface`
    /// with `D3DPOOL_DEFAULT`. Wraps a persistent render-target-capable
    /// `MTLTexture` via `metal_color_handle`, identical to the backbuffer
    /// surface, so `StretchRect` and `GetRenderTargetData` resolve it for free.
    /// `usage` is `D3DUSAGE_RENDERTARGET` for a render target, `0` for an
    /// offscreen-plain `D3DPOOL_DEFAULT` surface.
    pub fn new_color_target(init: &ColorTargetCreateInfo) -> Self {
        let &ColorTargetCreateInfo {
            device_inner,
            metal_color_handle,
            metal_color_srgb_handle,
            metal_msaa_handle,
            metal_msaa_srgb_handle,
            width,
            height,
            format,
            usage,
            render_scale,
            multi_sample,
        } = init;
        let inner = Box::into_raw(Box::new(SurfaceInner {
            device_inner,
            parent_texture: core::ptr::null_mut(),
            mip_level: 0,
            cube_face: u32::MAX,
            standalone_width: width,
            standalone_height: height,
            standalone_render_scale: render_scale,
            standalone_format: format,
            standalone_usage: usage,
            standalone_pool: D3DPOOL_DEFAULT,
            metal_depth_handle: MetalHandle::NULL,
            metal_color_handle,
            metal_color_srgb_handle,
            metal_msaa_handle,
            metal_msaa_srgb_handle,
            multi_sample,
            readback: None,
            system_memory: None,
            queued_readback: None,
            flags: SurfaceFlags::empty(),
            private_data: PrivateDataStore::default(),
            dc_lock: DcLockState::default(),
            lock_flags: 0,
            state_owner_texture: core::ptr::null_mut(),
            implicit_kind: ImplicitKind::None,
            container: 0,
        }));
        Self {
            vtbl: &raw const DIRECT3D_SURFACE9_VTBL,
            refcount: 1,
            private_refcount: 0,
            inner,
        }
    }

    /// Standalone depth-stencil surface backed by a real Metal depth texture.
    ///
    /// `SetDepthStencilSurface` reads `metal_depth_handle()` and binds it to
    /// the next pass; without a backing handle the bind would silently fall
    /// back to the device default depth, mismatching the color attachment's
    /// size when `WoW` renders to an offscreen RT.
    ///
    /// It owns no parent texture because D3D9 exposes none: a
    /// `CreateDepthStencilSurface` surface is reachable by no `SetTexture`,
    /// and its `MTLTexture` is allocated `RenderTarget`-only to match. That
    /// is what `depth_is_sampleable` reports, and why binding one carries no
    /// keep-Store exemption.
    ///
    /// `discard` is the creation's `Discard` argument.
    pub fn new_depth_stencil(
        device_inner: *mut DeviceInner,
        metal_depth_handle: MetalHandle<MTLTextureKind>,
        (width, height): (u32, u32),
        format: u32,
        render_scale: RenderScale,
        multi_sample: SurfaceMultiSample,
        discard: bool,
    ) -> Self {
        let mut flags = SurfaceFlags::empty();
        flags.set(SurfaceFlags::DISCARD_AT_PRESENT, discard);
        let inner = Box::into_raw(Box::new(SurfaceInner {
            device_inner,
            parent_texture: core::ptr::null_mut(),
            mip_level: 0,
            cube_face: u32::MAX,
            standalone_width: width,
            standalone_height: height,
            standalone_render_scale: render_scale,
            standalone_format: format,
            // CreateDepthStencilSurface → a D3DUSAGE_DEPTHSTENCIL surface.
            standalone_usage: D3DUSAGE_DEPTHSTENCIL,
            standalone_pool: D3DPOOL_DEFAULT,
            metal_depth_handle,
            metal_color_handle: MetalHandle::NULL,
            metal_color_srgb_handle: MetalHandle::NULL,
            metal_msaa_handle: MetalHandle::NULL,
            metal_msaa_srgb_handle: MetalHandle::NULL,
            multi_sample,
            readback: None,
            system_memory: None,
            queued_readback: None,
            flags,
            private_data: PrivateDataStore::default(),
            dc_lock: DcLockState::default(),
            lock_flags: 0,
            state_owner_texture: core::ptr::null_mut(),
            implicit_kind: ImplicitKind::None,
            container: 0,
        }));
        Self {
            vtbl: &raw const DIRECT3D_SURFACE9_VTBL,
            refcount: 1,
            private_refcount: 0,
            inner,
        }
    }

    /// Back buffer `index` of the device's implicit swap chain.
    ///
    /// Handed out by `GetBackBuffer(index)`, and for index 0 by
    /// `GetRenderTarget(0)`. Device-owned: refcount starts at 0, forwards to
    /// the device on the 0↔1 boundary, is never freed at refcount 0 (destroyed
    /// at device teardown), and resolves its color handle, dimensions and
    /// format live from the device (see [`ImplicitKind`]). `container` is the
    /// implicit swapchain wrapper `GetContainer` returns.
    pub fn new_implicit_backbuffer(
        device_inner: *mut DeviceInner,
        container: u64,
        index: u8,
    ) -> Self {
        let inner = Box::into_raw(Box::new(SurfaceInner {
            device_inner,
            parent_texture: core::ptr::null_mut(),
            mip_level: 0,
            cube_face: u32::MAX,
            // Extent, format and Metal handle resolve live from the device.
            standalone_width: 0,
            standalone_height: 0,
            standalone_render_scale: RenderScale::IDENTITY,
            standalone_format: D3DFMT_X8R8G8B8,
            // The implicit backbuffer/render target.
            standalone_usage: D3DUSAGE_RENDERTARGET,
            standalone_pool: D3DPOOL_DEFAULT,
            metal_depth_handle: MetalHandle::NULL,
            metal_color_handle: MetalHandle::NULL,
            metal_color_srgb_handle: MetalHandle::NULL,
            metal_msaa_handle: MetalHandle::NULL,
            metal_msaa_srgb_handle: MetalHandle::NULL,
            multi_sample: SurfaceMultiSample::NONE,
            readback: None,
            system_memory: None,
            queued_readback: None,
            flags: SurfaceFlags::empty(),
            private_data: PrivateDataStore::default(),
            dc_lock: DcLockState::default(),
            lock_flags: 0,
            state_owner_texture: core::ptr::null_mut(),
            implicit_kind: ImplicitKind::Backbuffer(index),
            container,
        }));
        Self {
            vtbl: &raw const DIRECT3D_SURFACE9_VTBL,
            refcount: 0,
            private_refcount: 0,
            inner,
        }
    }

    /// The back buffer of an additional swap chain, which pins that swap chain while referenced.
    ///
    /// Counted like [`Self::new_implicit_backbuffer`]: the swap chain caches it
    /// and frees it with itself. Its textures and size are the ones `init`
    /// describes, a standalone colour target's, which it retires as one when
    /// it is freed. `swap_chain` is the `Direct3DSwapChain9` wrapper that is
    /// its `GetContainer` and that it pins (see
    /// [`SurfaceFlags::PINS_SWAP_CHAIN`]).
    pub fn new_swap_chain_backbuffer(init: &ColorTargetCreateInfo, swap_chain: u64) -> Self {
        let mut surface = Self::new_color_target(init);
        surface.refcount = 0;
        // SAFETY: `surface.inner` is the live `SurfaceInner` `new_color_target`
        // just made, and nothing else references it yet.
        let inner = unsafe { &mut *surface.inner };
        inner.flags = SurfaceFlags::PINS_SWAP_CHAIN;
        inner.implicit_kind = ImplicitKind::SwapChainBackbuffer;
        inner.container = swap_chain;
        surface
    }

    /// The device's implicit depth-stencil (`GetDepthStencilSurface`).
    ///
    /// Device-owned exactly like [`Self::new_implicit_backbuffer`]; resolves its
    /// depth handle + dimensions + format live from the device. `container` is
    /// the device wrapper `GetContainer` returns.
    ///
    /// The handle it resolves is the device's auto depth-stencil, allocated
    /// `RenderTarget`-only like every standalone depth texture, so it owns no
    /// parent texture and `depth_is_sampleable` reports false for it.
    pub fn new_implicit_depth_stencil(device_inner: *mut DeviceInner, container: u64) -> Self {
        let inner = Box::into_raw(Box::new(SurfaceInner {
            device_inner,
            parent_texture: core::ptr::null_mut(),
            mip_level: 0,
            cube_face: u32::MAX,
            standalone_width: 0,
            standalone_height: 0,
            standalone_render_scale: RenderScale::IDENTITY,
            standalone_format: 0,
            // The implicit depth-stencil surface.
            standalone_usage: D3DUSAGE_DEPTHSTENCIL,
            standalone_pool: D3DPOOL_DEFAULT,
            metal_depth_handle: MetalHandle::NULL,
            metal_color_handle: MetalHandle::NULL,
            metal_color_srgb_handle: MetalHandle::NULL,
            metal_msaa_handle: MetalHandle::NULL,
            metal_msaa_srgb_handle: MetalHandle::NULL,
            multi_sample: SurfaceMultiSample::NONE,
            readback: None,
            system_memory: None,
            queued_readback: None,
            flags: SurfaceFlags::empty(),
            private_data: PrivateDataStore::default(),
            dc_lock: DcLockState::default(),
            lock_flags: 0,
            state_owner_texture: core::ptr::null_mut(),
            implicit_kind: ImplicitKind::DepthStencil,
            container,
        }));
        Self {
            vtbl: &raw const DIRECT3D_SURFACE9_VTBL,
            refcount: 0,
            private_refcount: 0,
            inner,
        }
    }

    /// A 2D texture level surface (`GetSurfaceLevel`).
    ///
    /// Container-cached: the parent texture keeps it in a sub-resource slot and
    /// hands the same object back on every call for that level, so
    /// `Release`-to-zero leaves the wrapper alive and only
    /// `finalize_texture` frees it. See [`SurfaceFlags::CONTAINER_CACHED`].
    /// The owning texture is recorded twice, as `parent_texture` and as
    /// `state_owner_texture`, so every level of one texture shares the
    /// resource-wide lock/DC state D3D9 gates `GetDC` and `LockRect` on.
    pub fn new_texture_backed(
        device_inner: *mut DeviceInner,
        parent_texture: *mut Direct3DTexture9,
        mip_level: u32,
    ) -> Self {
        let inner = Box::into_raw(Box::new(SurfaceInner {
            device_inner,
            parent_texture,
            mip_level,
            cube_face: u32::MAX,
            standalone_width: 0,
            standalone_height: 0,
            standalone_render_scale: RenderScale::IDENTITY,
            standalone_format: 0,
            standalone_usage: 0,
            standalone_pool: D3DPOOL_DEFAULT,
            metal_depth_handle: MetalHandle::NULL,
            metal_color_handle: MetalHandle::NULL,
            metal_color_srgb_handle: MetalHandle::NULL,
            metal_msaa_handle: MetalHandle::NULL,
            metal_msaa_srgb_handle: MetalHandle::NULL,
            multi_sample: SurfaceMultiSample::NONE,
            readback: None,
            system_memory: None,
            queued_readback: None,
            flags: SurfaceFlags::CONTAINER_CACHED,
            private_data: PrivateDataStore::default(),
            dc_lock: DcLockState::default(),
            lock_flags: 0,
            state_owner_texture: parent_texture,
            implicit_kind: ImplicitKind::None,
            container: 0,
        }));
        Self {
            vtbl: &raw const DIRECT3D_SURFACE9_VTBL,
            refcount: 1,
            private_refcount: 0,
            inner,
        }
    }

    /// Cube face surface backed by its parent cube subresource.
    ///
    /// Container-cached exactly like [`Self::new_texture_backed`], keyed by
    /// `(face, mip_level)`. The owning cube is recorded twice: as
    /// `parent_texture`, which carries extent, format and the refcount
    /// forwarding every sub-surface does, and as `state_owner_texture`, the
    /// resource-wide lock/DC state all six faces share. Both are the same
    /// pointer, so a face never has one without the other.
    pub fn new_cube_texture_backed(
        device_inner: *mut DeviceInner,
        parent_texture: *mut Direct3DTexture9,
        face: u32,
        mip_level: u32,
    ) -> Self {
        debug_assert!(
            !parent_texture.is_null(),
            "cube face surface created without its owning cube texture"
        );
        let inner = Box::into_raw(Box::new(SurfaceInner {
            device_inner,
            parent_texture,
            mip_level,
            cube_face: face,
            standalone_width: 0,
            standalone_height: 0,
            standalone_render_scale: RenderScale::IDENTITY,
            standalone_format: 0,
            standalone_usage: 0,
            standalone_pool: D3DPOOL_DEFAULT,
            metal_depth_handle: MetalHandle::NULL,
            metal_color_handle: MetalHandle::NULL,
            metal_color_srgb_handle: MetalHandle::NULL,
            metal_msaa_handle: MetalHandle::NULL,
            metal_msaa_srgb_handle: MetalHandle::NULL,
            multi_sample: SurfaceMultiSample::NONE,
            readback: None,
            system_memory: None,
            queued_readback: None,
            flags: SurfaceFlags::CONTAINER_CACHED,
            private_data: PrivateDataStore::default(),
            dc_lock: DcLockState::default(),
            lock_flags: 0,
            state_owner_texture: parent_texture,
            implicit_kind: ImplicitKind::None,
            container: 0,
        }));
        Self {
            vtbl: &raw const DIRECT3D_SURFACE9_VTBL,
            refcount: 1,
            private_refcount: 0,
            inner,
        }
    }

    /// Texture-backed surface that *owns* its parent texture.
    ///
    /// A `D3DPOOL_DEFAULT` offscreen-plain surface backed by an internal
    /// texture the app never sees. Takes over the texture's single create-ref
    /// (no `AddRef`); `finalize_surface` `Release`s it. Lock/Unlock/upload
    /// reuse the texture machinery (CPU staging + encoder
    /// `CopyBufferToTexture`), and `StretchRect` resolves the texture's Metal
    /// handle — so a single storage-with-CPU-sync path covers the surface.
    pub fn new_owned_texture_backed(
        device_inner: *mut DeviceInner,
        parent_texture: *mut Direct3DTexture9,
    ) -> Self {
        let inner = Box::into_raw(Box::new(SurfaceInner {
            device_inner,
            parent_texture,
            mip_level: 0,
            cube_face: u32::MAX,
            standalone_width: 0,
            standalone_height: 0,
            standalone_render_scale: RenderScale::IDENTITY,
            standalone_format: 0,
            standalone_usage: 0,
            standalone_pool: D3DPOOL_DEFAULT,
            metal_depth_handle: MetalHandle::NULL,
            metal_color_handle: MetalHandle::NULL,
            metal_color_srgb_handle: MetalHandle::NULL,
            metal_msaa_handle: MetalHandle::NULL,
            metal_msaa_srgb_handle: MetalHandle::NULL,
            multi_sample: SurfaceMultiSample::NONE,
            readback: None,
            system_memory: None,
            queued_readback: None,
            flags: SurfaceFlags::OWNS_PARENT_TEXTURE,
            private_data: PrivateDataStore::default(),
            dc_lock: DcLockState::default(),
            lock_flags: 0,
            state_owner_texture: core::ptr::null_mut(),
            implicit_kind: ImplicitKind::None,
            container: 0,
        }));
        Self {
            vtbl: &raw const DIRECT3D_SURFACE9_VTBL,
            refcount: 1,
            private_refcount: 0,
            inner,
        }
    }

    /// System-memory offscreen plain surface.
    ///
    /// Created by `CreateOffscreenPlainSurface` with `D3DPOOL_SYSTEMMEM`.
    /// Backed by a page-aligned PE-heap buffer that `GetRenderTargetData` blits
    /// into and `LockRect` reads back — the destination half of the conformance
    /// / portrait readback path. `unwritten` says the backing is as the
    /// allocator handed it out, to be zeroed at its first exposure.
    pub fn new_system_memory(
        device_inner: *mut DeviceInner,
        (width, height): (u32, u32),
        format: u32,
        pool: u32,
        backing: PageBox,
        unwritten: bool,
    ) -> Self {
        let inner = Box::into_raw(Box::new(SurfaceInner {
            device_inner,
            parent_texture: core::ptr::null_mut(),
            mip_level: 0,
            cube_face: u32::MAX,
            standalone_width: width,
            standalone_height: height,
            standalone_render_scale: RenderScale::IDENTITY,
            standalone_format: format,
            standalone_usage: 0,
            standalone_pool: pool,
            metal_depth_handle: MetalHandle::NULL,
            metal_color_handle: MetalHandle::NULL,
            metal_color_srgb_handle: MetalHandle::NULL,
            metal_msaa_handle: MetalHandle::NULL,
            metal_msaa_srgb_handle: MetalHandle::NULL,
            multi_sample: SurfaceMultiSample::NONE,
            readback: None,
            system_memory: Some(HeldPages::new(Arc::new(backing), PageHolder::Surface)),
            queued_readback: None,
            flags: if unwritten {
                SurfaceFlags::SYSTEM_MEMORY_UNWRITTEN
            } else {
                SurfaceFlags::empty()
            },
            private_data: PrivateDataStore::default(),
            dc_lock: DcLockState::default(),
            lock_flags: 0,
            state_owner_texture: core::ptr::null_mut(),
            implicit_kind: ImplicitKind::None,
            container: 0,
        }));
        Self {
            vtbl: &raw const DIRECT3D_SURFACE9_VTBL,
            refcount: 1,
            private_refcount: 0,
            inner,
        }
    }

    /// Attach a CPU staging buffer to a standalone colour render target.
    ///
    /// Turns it into a **lockable** render target (`CreateRenderTarget` with
    /// `Lockable == TRUE`). The surface stays a standalone RT in every other
    /// respect — `parent_texture` null, `container` 0, `owns_parent_texture`
    /// false — so `GetContainer`/`GetDesc`/`StretchRect` behave exactly as for
    /// a non-lockable RT. Only `LockRect`/`UnlockRect` change: they now read /
    /// write `backing` and upload it to `metal_color_handle` on unlock. The
    /// `backing` must be sized `linear_row_pitch(width, bpp) * height`, the
    /// same layout every other host-visible surface store carries.
    pub fn set_lockable_staging(&mut self, backing: PageBox) {
        // SAFETY: `self.inner` is the live `SurfaceInner` for this wrapper,
        // freshly created by `new_color_target` (refcount 1); access is
        // exclusive: D3D9 objects are single-threaded, or serialised by the
        // device `ApiLock` under `D3DCREATE_MULTITHREADED`.
        unsafe { &mut *self.inner }.system_memory =
            Some(HeldPages::new(Arc::new(backing), PageHolder::Surface));
    }

    fn inner(&self) -> &SurfaceInner {
        // SAFETY: `self.inner` was installed by `Self::new` as a
        // `Box::into_raw` and is dropped only in `surface_release` at
        // refcount zero, so it stays live for every live wrapper
        // reference.
        unsafe { &*self.inner }
    }

    pub const fn vtbl(&self) -> &IDirect3DSurface9Vtbl {
        // SAFETY: `self.vtbl` is the `'static` `DIRECT3D_SURFACE9_VTBL`
        // installed at `Self::new`.
        unsafe { &*self.vtbl }
    }

    /// Non-null parent for texture-backed surfaces (from `GetSurfaceLevel`).
    ///
    /// Null for standalone surfaces (backbuffer from `GetBackBuffer`,
    /// depth-stencil from `CreateDepthStencilSurface`). Used by the
    /// `SetRenderTarget` pass-break path to decide between rebinding a
    /// texture's Metal handle and restoring the backbuffer.
    pub fn parent_texture(&self) -> *mut Direct3DTexture9 {
        self.inner().parent_texture
    }

    /// The container texture both refcounts of this surface forward to, or null.
    ///
    /// Non-null only for a `GetSurfaceLevel` / `GetCubeMapSurface` sub-surface:
    /// D3D9 makes a sub-resource's count identical to its container's, and the
    /// sub-surface reads its extent, format and lock state *through* the parent,
    /// so the parent has to outlive every reference to the surface, public or
    /// device-internal. Null for a standalone RT / depth-stencil, an owned
    /// offscreen-plain (which forwards through the texture it owns instead), a
    /// system-memory surface, and a device-owned implicit surface: those use the
    /// central engine.
    fn forward_texture(&self) -> *mut Direct3DTexture9 {
        let inner = self.inner();
        if inner.implicit_kind == ImplicitKind::None
            && !inner.parent_texture.is_null()
            && !inner.flags.contains(SurfaceFlags::OWNS_PARENT_TEXTURE)
        {
            inner.parent_texture
        } else {
            core::ptr::null_mut()
        }
    }

    /// Whether the container texture caches this wrapper and owns its lifetime.
    ///
    /// A cached sub-surface survives its own refcounts reaching zero so that
    /// `GetSurfaceLevel` keeps handing back one identity; `finalize_texture`
    /// frees it. See [`SurfaceFlags::CONTAINER_CACHED`].
    fn container_cached(&self) -> bool {
        self.inner().flags.contains(SurfaceFlags::CONTAINER_CACHED)
    }

    /// The additional swap chain this back buffer pins while referenced, or 0.
    ///
    /// See [`SurfaceFlags::PINS_SWAP_CHAIN`].
    fn pinned_swap_chain(&self) -> u64 {
        if self.inner().flags.contains(SurfaceFlags::PINS_SWAP_CHAIN) {
            self.inner().container
        } else {
            0
        }
    }

    /// Whether nothing references this surface, publicly or through a device binding.
    const fn unreferenced(&self) -> bool {
        self.refcount == 0 && self.private_refcount == 0
    }

    /// Whether this surface currently has an outstanding `LockRect`.
    ///
    /// D3D9 rejects `UpdateSurface` and `GetDC` when the surface is mapped. A
    /// surface whose `LockRect` delegates to a backing texture records the lock
    /// there and never touches its own flags, so the parent's per-subresource
    /// lock state is what decides: that covers a `GetSurfaceLevel` level, a
    /// cube face, and a `D3DPOOL_DEFAULT` offscreen plain over the texture it
    /// owns. Every other surface uses its own `MAPPED` flag.
    pub fn is_locked(&self) -> bool {
        let parent = self.inner().parent_texture;
        if parent.is_null() {
            self.inner().flags.contains(SurfaceFlags::MAPPED)
        } else {
            // SAFETY: `parent` is non-null (checked) and a live `Direct3DTexture9`
            // whose refcount keeps it alive while this surface is alive.
            if self.inner().cube_face == u32::MAX {
                // SAFETY: `parent` is the live parent texture held by this surface.
                unsafe { (*parent).inner() }.is_level_locked(self.mip_level() as usize)
            } else {
                // SAFETY: same live-parent invariant as the 2D branch.
                unsafe { (*parent).inner() }
                    .cube_is_locked(self.inner().cube_face, self.mip_level() as usize)
            }
        }
    }

    /// Whether a `GetDC` is outstanding on the resource this surface belongs to.
    ///
    /// D3D9 counts a held device context as a map of the surface, so a caller
    /// that rejects a mapped endpoint rejects one with an open DC too. For a
    /// texture level or a cube face the state is the whole texture's, matching
    /// the way `GetDC` itself gates every sub-resource together.
    pub fn has_open_dc(&self) -> bool {
        // SAFETY: `self.inner` is this wrapper's live `SurfaceInner`; access is
        // exclusive (D3D9 objects are single-threaded, or serialised by the
        // device `ApiLock` under `D3DCREATE_MULTITHREADED`), so the exclusive
        // reborrow is sound.
        let state = unsafe { (*self.inner).dc_lock_ptr() };
        // SAFETY: `dc_lock_ptr` returns the live resource-wide state, read-only here.
        unsafe { &*state }.dc_in_use
    }

    /// The `DeviceInner` that created this surface.
    ///
    /// Used by `SetRenderTarget` to reject a surface owned by a different
    /// device; mirrors `GetDevice`'s back-reference.
    pub fn device_inner(&self) -> *mut DeviceInner {
        self.inner().device_inner
    }

    /// True only for a `CreateOffscreenPlainSurface(D3DPOOL_DEFAULT)` surface.
    ///
    /// Such a surface owns its backing texture. D3D9 treats this as a valid
    /// `StretchRect` destination (a DEFAULT offscreen-plain surface), unlike an
    /// ordinary texture-level surface from `GetSurfaceLevel`.
    pub fn owns_parent_texture(&self) -> bool {
        self.inner()
            .flags
            .contains(SurfaceFlags::OWNS_PARENT_TEXTURE)
    }

    /// Metal depth texture backing this *standalone* surface, or null.
    ///
    /// Texture-backed depth surfaces (sampleable shadow maps from
    /// `CreateTexture(D24X8, DEPTHSTENCIL)` → `GetSurfaceLevel`) report
    /// null here — call `depth_texture_info` instead and resolve the
    /// Metal handle on the encoder thread via `get_or_create_texture`.
    pub fn metal_depth_handle(&self) -> MetalHandle<MTLTextureKind> {
        self.inner().live_depth_handle()
    }

    /// Snapshot the parent depth-format texture's `TextureInfo`.
    ///
    /// For `SetDepthStencilSurface` lazy-fetch. Returns `None` for standalone
    /// surfaces (use `metal_depth_handle()` instead) and for texture-backed
    /// color surfaces.
    pub fn depth_texture_info(&self) -> Option<crate::encoder::TextureInfo> {
        let parent = self.inner().parent_texture;
        if parent.is_null() {
            return None;
        }
        // SAFETY: `parent` is non-null (checked above); texture-backed
        // surfaces are created by `GetSurfaceLevel` with a live
        // `Direct3DTexture9*`, and the parent texture's refcount keeps
        // it alive for as long as this surface is live.
        let tex = unsafe { &*parent };
        if !tex.is_depth_format() {
            return None;
        }
        Some(tex.inner().texture_info())
    }

    /// Whether binding this surface as depth/stencil attaches a texture the app can sample.
    ///
    /// True only for a texture-backed depth surface: `CreateTexture` with a
    /// depth format and `D3DUSAGE_DEPTHSTENCIL`, reached through
    /// `GetSurfaceLevel`. Its `MTLTexture` is allocated shader-readable, and
    /// a later `SetTexture` of the parent samples the depth the pass wrote,
    /// possibly frames later, which is what earns the attachment its
    /// unconditional `Store`.
    ///
    /// Both handle-carrying shapes answer false, and answer it here rather
    /// than by falling through a bind-path `else`: a
    /// `CreateDepthStencilSurface` surface and the implicit depth-stencil
    /// shell name `RenderTarget`-only Metal textures that no D3D9 call can
    /// hand to a sampler.
    ///
    /// The same predicate [`Self::depth_texture_info`] answers `Some` on,
    /// without building the `TextureInfo` the bind needs.
    pub fn depth_is_sampleable(&self) -> bool {
        let parent = self.inner().parent_texture;
        if parent.is_null() {
            return false;
        }
        // SAFETY: `parent` is non-null (checked above); texture-backed
        // surfaces are created by `GetSurfaceLevel` with a live
        // `Direct3DTexture9*`, and the parent texture's refcount keeps
        // it alive for as long as this surface is live.
        unsafe { (*parent).is_depth_format() }
    }

    /// Whether this surface was created with `Discard = TRUE`.
    ///
    /// D3D9 then drops its contents at every `Present` it is bound for. The
    /// present parameters' `D3DPRESENTFLAG_DISCARD_DEPTHSTENCIL` does the same
    /// for any bound surface, and travels with the frame instead. The implicit
    /// surface and a level of a depth texture have no such switch.
    pub fn created_with_discard(&self) -> bool {
        self.inner()
            .flags
            .contains(SurfaceFlags::DISCARD_AT_PRESENT)
    }

    /// D3D9 format of a surface with no parent texture (D3DFMT_*).
    ///
    /// The format a standalone surface was created with, or the device's
    /// current back-buffer or depth-stencil format for an implicit surface. A
    /// surface with a parent texture (a texture level, or a `D3DPOOL_DEFAULT`
    /// offscreen plain over the texture it owns) has no format of its own and
    /// reads 0 here, so only a caller that has ruled out a parent texture uses
    /// this; [`Self::reported_format`] and [`Self::depth_attachment_format`]
    /// answer for both kinds.
    pub fn standalone_format(&self) -> u32 {
        self.inner().live_format()
    }

    /// D3D9 format `GetDesc` reports: the surface's own, or its parent texture's.
    pub fn reported_format(&self) -> u32 {
        let parent = self.parent_texture();
        if parent.is_null() {
            return self.inner().live_format();
        }
        // SAFETY: `parent` is non-null (checked above) and a surface keeps its
        // parent texture alive while it is live.
        unsafe { &*parent }.d3d_format()
    }

    /// `D3DPOOL_*` the standalone surface was created with.
    ///
    /// Only meaningful when `parent_texture()` is null; texture-backed surfaces
    /// report their parent texture's pool instead. `D3DPOOL_DEFAULT` for a
    /// render target, depth-stencil or backbuffer surface, and the creation
    /// pool for an offscreen-plain one.
    pub fn standalone_pool(&self) -> u32 {
        self.inner().standalone_pool
    }

    /// `D3DUSAGE_*` flags `GetDesc` reports for this surface.
    ///
    /// A texture-level surface reports its parent texture's usage, a
    /// standalone surface the usage it was created with.
    pub fn d3d_usage(&self) -> u32 {
        let parent = self.parent_texture();
        if parent.is_null() {
            return self.inner().standalone_usage;
        }
        // SAFETY: `parent` is non-null (checked above) and a surface keeps a
        // reference on its parent texture for its whole lifetime.
        unsafe { &*parent }.d3d_usage()
    }

    /// D3D9 format of this surface when bound as a depth attachment (D3DFMT_*).
    ///
    /// Texture-backed depth surfaces report the parent texture's format;
    /// standalone and implicit surfaces resolve their own (live) format.
    /// The device's `depth_stencil_has_stencil`, which `Clear`, the draw
    /// snapshot and `SetDepthStencilSurface` read, derives `has_stencil` from
    /// this, so the pipeline's declared depth/stencil formats always match
    /// the texture the pass actually binds: a texture-backed D24S8 depth
    /// surface creates a `Depth32Float_Stencil8` Metal texture, and a
    /// pipeline declaring plain `Depth32Float` against it is a Metal
    /// validation error.
    pub fn depth_attachment_format(&self) -> u32 {
        let parent = self.inner().parent_texture;
        if parent.is_null() {
            return self.inner().live_format();
        }
        // SAFETY: `parent` is non-null (checked above); texture-backed
        // surfaces are created by `GetSurfaceLevel` with a live
        // `Direct3DTexture9*`, and the parent texture's refcount keeps
        // it alive for as long as this surface is live.
        unsafe { (*parent).d3d_format() }
    }

    /// Width of a standalone surface (backbuffer / depth-stencil).
    ///
    /// Zero for texture-backed surfaces — query the parent texture mip instead
    /// via `mip_level()` + `Direct3DTexture9::mip_width()`.
    pub fn standalone_width(&self) -> u32 {
        self.inner().live_width()
    }

    pub fn standalone_height(&self) -> u32 {
        self.inner().live_height()
    }

    /// What this surface's Metal texture is rasterized at, relative to what D3D9 reports.
    ///
    /// Meaningful for a standalone or implicit surface; a texture-backed
    /// surface reads its parent texture's scale instead. A caller converting a
    /// rect or an extent for the Metal texture behind this surface takes the
    /// answer from here rather than re-deriving it from the device.
    pub fn render_scale(&self) -> RenderScale {
        self.inner().live_render_scale()
    }

    /// The extent `GetDesc` reports, with the scale the Metal texture behind it is rasterized at.
    ///
    /// For a standalone or implicit surface that is the surface's own pair;
    /// for a texture level, the level's extent and the parent texture's scale.
    pub fn reported_extent(&self) -> ((u32, u32), RenderScale) {
        let inner = self.inner();
        if inner.parent_texture.is_null() {
            return (
                (inner.live_width(), inner.live_height()),
                inner.live_render_scale(),
            );
        }
        // SAFETY: `parent_texture` is non-null (checked) and points to a live
        // `Direct3DTexture9` whose refcount keeps it alive while this surface is.
        let tex = unsafe { &*inner.parent_texture }.inner();
        let level = inner.mip_level as usize;
        (
            (tex.mip_width(level), tex.mip_height(level)),
            tex.render_scale(),
        )
    }

    /// Mip level inside the parent texture.
    ///
    /// Only meaningful when `parent_texture()` is non-null.
    pub fn mip_level(&self) -> u32 {
        self.inner().mip_level
    }

    /// Cube face index for a cube-backed surface, or `None` for other surfaces.
    pub fn cube_face(&self) -> Option<u32> {
        (self.inner().cube_face != u32::MAX).then_some(self.inner().cube_face)
    }

    /// Persistent `MTLTexture*` for standalone color surfaces.
    ///
    /// The backbuffer returned by `GetBackBuffer`. Null on texture-backed or
    /// depth-stencil surfaces — `StretchRect` uses this to source / destination
    /// the backbuffer in a Metal blit without touching the transient
    /// `CAMetalLayer` drawable.
    pub fn metal_color_handle(&self) -> MetalHandle<MTLTextureKind> {
        self.inner().live_color_handle()
    }

    /// The implicit swap chain's back-buffer index of this surface, `None` for any other surface.
    pub fn implicit_back_buffer_index(&self) -> Option<usize> {
        match self.inner().implicit_kind {
            ImplicitKind::Backbuffer(index) => Some(usize::from(index)),
            _ => None,
        }
    }

    /// sRGB twin view of [`Self::metal_color_handle`], or null.
    ///
    /// The implicit back buffer answers with the device's current twin, which
    /// `Reset` and an auto-resize replace along with the texture itself.
    pub fn metal_color_srgb_handle(&self) -> MetalHandle<MTLTextureKind> {
        let inner = self.inner();
        inner
            .device_back_buffer()
            .map_or(inner.metal_color_srgb_handle, |textures| textures.srgb)
    }

    /// Multisampled companion of the colour texture, null when there is none.
    ///
    /// The implicit back buffer resolves the device's current companion live,
    /// exactly as it does its colour handle.
    pub fn metal_msaa_handle(&self) -> MetalHandle<MTLTextureKind> {
        self.inner().live_msaa_handle()
    }

    /// sRGB twin view of that companion, null whenever the companion is.
    pub fn metal_msaa_srgb_handle(&self) -> MetalHandle<MTLTextureKind> {
        self.inner().live_msaa_srgb_handle()
    }

    /// Multisample type, quality and sample count this surface carries.
    pub fn multi_sample(&self) -> SurfaceMultiSample {
        self.inner().live_multi_sample()
    }

    /// This surface as a `BlitTextureToBuffer` destination, or `None`.
    ///
    /// The two system-memory shapes D3D9 accepts as the destination of
    /// `GetRenderTargetData` / `GetFrontBufferData`: a `D3DPOOL_SYSTEMMEM` or
    /// `D3DPOOL_SCRATCH` offscreen-plain surface, whose backing is its own,
    /// and a level of a texture in either pool, whose backing is that level's
    /// staging. The pointer stays valid for the surface's lifetime.
    ///
    /// A lockable render target also owns a CPU staging buffer, but it is a
    /// `D3DPOOL_DEFAULT` render target (it keeps its renderable colour handle),
    /// which D3D9 rejects as a destination, so this returns `None` for it, as
    /// it does for a level of a `D3DPOOL_DEFAULT` or `D3DPOOL_MANAGED` texture.
    ///
    /// The caller has settled a readback queued into the surface
    /// ([`Self::settle_readback`]) before it borrowed the device: two
    /// readbacks into one memory through two Metal buffers are not ordered
    /// against each other.
    pub fn system_memory_blit_dst(&self) -> Option<SystemMemoryDst> {
        // SAFETY: `self.inner` is the live `SurfaceInner` for this wrapper;
        // access is exclusive (D3D9 objects are single-threaded, or serialised
        // by the device `ApiLock` under `D3DCREATE_MULTITHREADED`), so the
        // transient exclusive borrow taken to read the buffer pointer is sound.
        let inner = unsafe { &mut *self.inner };
        if !inner.metal_color_handle.is_null() {
            return None;
        }
        debug_assert!(
            inner.queued_readback.is_none(),
            "the caller settles a queued readback first"
        );
        if inner.system_memory.is_some() {
            let fmt = mtld3d_core::format::map_d3d_format(inner.standalone_format)?;
            let width = inner.standalone_width;
            let height = inner.standalone_height;
            // The stride the surface was allocated at and `LockRect` reports.
            let bytes_per_row = mtld3d_core::format::linear_row_pitch(width, fmt.bytes_per_pixel());
            let page = inner.system_memory.as_ref()?;
            return Some(SystemMemoryDst {
                ptr: page.as_ptr() as u64,
                len: page.len() as u64,
                width,
                height,
                bytes_per_row,
                format: inner.standalone_format,
            });
        }
        if inner.parent_texture.is_null() {
            return None;
        }
        // SAFETY: `parent_texture` is non-null (checked) and a live
        // `Direct3DTexture9` whose refcount keeps it alive while this surface
        // is alive; it is a distinct allocation from the `SurfaceInner`.
        let texture = unsafe { (*inner.parent_texture).inner_mut() };
        // Only the two system-memory pools keep their bytes CPU-side; a level
        // of a GPU-resident texture has no backing to blit into.
        if !mtld3d_core::pool::is_cpu_only(texture.d3d_pool()) {
            return None;
        }
        let level = inner.mip_level as usize;
        let face = (inner.cube_face != u32::MAX).then_some(inner.cube_face);
        let (ptr, len, bytes_per_row) = texture.readback_staging(face, level)?;
        mtld3d_core::format::map_d3d_format(texture.d3d_format())?;
        Some(SystemMemoryDst {
            ptr,
            len,
            width: texture.mip_width(level),
            height: texture.mip_height(level),
            bytes_per_row,
            format: texture.d3d_format(),
        })
    }

    /// Share the pages [`Self::system_memory_blit_dst`] named with the frame that writes them.
    ///
    /// Memory nothing has written yet is zeroed here, while this is its only
    /// owner and before the frame that carries the copy is submitted: the copy
    /// can still fail, and a lock after a failed copy then reads zeros, as it
    /// would have before it. `None` for a surface without system memory.
    pub fn readback_pages(&self) -> Option<Arc<PageBox>> {
        // SAFETY: `self.inner` is the live `SurfaceInner` for this wrapper;
        // access is exclusive (D3D9 objects are single-threaded, or serialised
        // by the device `ApiLock` under `D3DCREATE_MULTITHREADED`).
        let inner = unsafe { &mut *self.inner };
        if let Some((texture, face, level)) = inner.texture_subresource() {
            return texture.readback_pages(face, level);
        }
        inner.expose_system_memory();
        inner.system_memory.as_ref().map(|p| Arc::clone(p.owner()))
    }

    /// Note a readback queued into the pages [`Self::readback_pages`] shared.
    ///
    /// A standalone surface keeps `copy`; a texture level hands it to its
    /// texture, whose staging the copy writes
    /// ([`crate::texture::TextureInner::queue_readback`]).
    pub fn queue_readback(&self, copy: QueuedReadback) {
        // SAFETY: `self.inner` is the live `SurfaceInner` for this wrapper;
        // access is exclusive (D3D9 objects are single-threaded, or serialised
        // by the device `ApiLock` under `D3DCREATE_MULTITHREADED`).
        let inner = unsafe { &mut *self.inner };
        if let Some((texture, face, level)) = inner.texture_subresource() {
            texture.queue_readback(face, level, copy);
            return;
        }
        inner.queued_readback = Some(copy);
    }

    /// Wait for a readback queued into this surface's memory, if one is.
    ///
    /// A texture level settles the copy its texture holds for that level. The
    /// settle borrows the surface's own device, so a caller that reads the
    /// memory with a device borrowed, `GetFrontBufferData` or `UpdateSurface`,
    /// settles here first, before it takes that borrow (see
    /// [`SurfaceInner::settle_readback`]).
    pub fn settle_readback(&self) {
        // SAFETY: `self.inner` is the live `SurfaceInner` for this wrapper;
        // access is exclusive (D3D9 objects are single-threaded, or serialised
        // by the device `ApiLock` under `D3DCREATE_MULTITHREADED`), and the
        // caller holds no borrow of the device the settle borrows.
        unsafe { &mut *self.inner }.settle_readback();
    }

    /// CPU backing of a standalone offscreen surface.
    ///
    /// Yields `(ptr, len, pitch, width, height, format)`. `None` for any
    /// GPU-backed or texture-backed surface. The pool is not filtered, so a
    /// `D3DPOOL_SCRATCH` surface answers as well as a `D3DPOOL_SYSTEMMEM` one;
    /// a caller that needs a valid `UpdateSurface` source checks
    /// [`Self::standalone_pool`] too. The row pitch is the stored layout
    /// `CreateOffscreenPlainSurface` allocated: a block-row stride for
    /// compressed formats and a dword-aligned pixel-row stride for linear
    /// formats. `systemmem_lock_rect` reports the same pitch, except for a
    /// format that locks a byte per texel (`format::locks_byte_per_texel`),
    /// whose lock pitch is a quarter of the stored block row.
    ///
    /// The read is the backing's exposure, so a backing nothing has written
    /// yet is zeroed first. The caller has settled a readback queued into the
    /// surface ([`Self::settle_readback`]) before it borrowed the device.
    pub fn system_memory_source(&self) -> Option<(*const u8, usize, usize, u32, u32, u32)> {
        if !self.inner().parent_texture.is_null() {
            return None;
        }
        // SAFETY: `self.inner` is the live `SurfaceInner` for this wrapper;
        // access is exclusive (D3D9 objects are single-threaded, or serialised
        // by the device `ApiLock` under `D3DCREATE_MULTITHREADED`), so the
        // transient exclusive borrow taken to zero the backing is sound.
        let inner = unsafe { &mut *self.inner };
        debug_assert!(
            inner.queued_readback.is_none(),
            "the caller settles a queued readback first"
        );
        inner.expose_system_memory();
        let inner = self.inner();
        let fmt = mtld3d_core::format::map_d3d_format(inner.standalone_format)?;
        let pitch = mtld3d_core::format::block_row_pitch(
            inner.standalone_width,
            fmt.block_width(),
            fmt.block_bytes(),
            fmt.bytes_per_pixel(),
        );
        inner.system_memory.as_ref().map(|p| {
            (
                p.as_ptr(),
                p.len(),
                usize::try_from(pitch).expect("u32 pitch fits usize on PE targets"),
                inner.standalone_width,
                inner.standalone_height,
                inner.standalone_format,
            )
        })
    }
}

bitflags::bitflags! {
    /// Per-surface boolean state.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct SurfaceFlags: u8 {
        /// The surface *owns* `parent_texture` and must `Release` it on finalize.
        ///
        /// A `D3DPOOL_DEFAULT` offscreen-plain surface backed by an internal
        /// texture the app never sees. Clear for ordinary `GetSurfaceLevel`
        /// surfaces, where the app holds the texture and the surface only
        /// borrows it.
        const OWNS_PARENT_TEXTURE = 1 << 0;
        /// This surface's own `LockRect` flag (the D3D9 per-sub-resource map count).
        ///
        /// Set between a successful `LockRect` and its `UnlockRect`. Distinct
        /// faces of one cube map each carry their own, so two faces can be
        /// mapped at once even though they share `DcLockState`.
        const MAPPED = 1 << 1;
        /// The container texture caches this wrapper, so `Release` never frees it.
        ///
        /// Set on a `GetSurfaceLevel` / `GetCubeMapSurface` surface, which the
        /// parent texture keeps in a sub-resource slot: repeated getter calls
        /// hand back the same object (D3D9 sub-resource identity), and
        /// `finalize_texture` is the single free site. Clear for every other
        /// surface, freed on its own last release.
        const CONTAINER_CACHED = 1 << 2;
        /// The back buffer of an additional swap chain, which it pins while referenced.
        ///
        /// Its first reference of either kind, public or a device binding,
        /// pins the swap chain it names as `container`, and its last one
        /// unpins it, so the swap chain and this surface with it are freed
        /// only once neither the application nor the device references the
        /// surface. Clear on the device's own implicit back buffer, which the
        /// device keeps.
        const PINS_SWAP_CHAIN = 1 << 3;
        /// `system_memory` still holds what the allocator handed out.
        ///
        /// Set at creation for a system-memory surface the create did not fill.
        /// D3D9 hands such a surface out zeroed, so its first exposure, a
        /// lock, a device context or a read as an `UpdateSurface` source,
        /// zeroes the bytes and clears the flag. A read back into the surface
        /// zeroes the bytes when it is queued, since its copy can still fail
        /// on the GPU.
        const SYSTEM_MEMORY_UNWRITTEN = 1 << 4;
        /// A `CreateDepthStencilSurface` surface created with `Discard = TRUE`.
        ///
        /// D3D9 leaves its contents undefined after every `Present` it is
        /// bound for, so the pass optimiser discards its stencil plane across
        /// `Present` as it does its depth plane.
        const DISCARD_AT_PRESENT = 1 << 5;
    }
}

struct SurfaceInner {
    /// `DeviceInner` back-reference for `ApiTimer` accumulation.
    ///
    /// May be null for surfaces whose creation predated device tracking; the
    /// timer treats null as a no-op.
    device_inner: *mut DeviceInner,
    /// Non-null for texture-backed surfaces (from `GetSurfaceLevel`).
    ///
    /// Null for standalone surfaces wrapping a Metal object directly (e.g. the
    /// backbuffer surface `GetBackBuffer` hands out).
    parent_texture: *mut Direct3DTexture9,
    /// Per-surface boolean state (`OWNS_PARENT_TEXTURE` / `MAPPED`).
    ///
    /// See [`SurfaceFlags`].
    flags: SurfaceFlags,
    mip_level: u32,
    /// Cube face index for a parent-backed cube surface, or `u32::MAX`.
    cube_face: u32,
    /// Standalone-surface description; only used when `parent_texture` is null.
    standalone_width: u32,
    standalone_height: u32,
    /// What a standalone surface's Metal texture is rasterized at.
    ///
    /// `standalone_width`/`standalone_height` stay logical, the size D3D9
    /// reports and the space every game-supplied rect lives in; this converts
    /// them to the Metal texture's own resolution. Fixed when the surface is
    /// created, so a consumer that has to address the texture asks the surface
    /// rather than re-deriving the answer from the device's current
    /// back-buffer size. Identity for every surface that is not a
    /// render-target or depth-stencil surface sized like the back buffer, and
    /// unused by an implicit surface, which resolves the device's live scale
    /// the way it resolves its extent.
    standalone_render_scale: RenderScale,
    standalone_format: u32,
    /// `D3DUSAGE_*` flags a standalone surface reports from `GetDesc`.
    ///
    /// Only meaningful when `parent_texture` is null. `D3DUSAGE_RENDERTARGET`
    /// for a `CreateRenderTarget` color surface; `0` for the backbuffer,
    /// depth-stencil, offscreen-plain (system-memory or `D3DPOOL_DEFAULT`)
    /// surfaces.
    standalone_usage: u32,
    /// `D3DPOOL_*` a standalone surface reports from `GetDesc`.
    ///
    /// Only meaningful when `parent_texture` is null. `D3DPOOL_DEFAULT` for
    /// RT / depth-stencil / backbuffer; the actual creation pool
    /// (`D3DPOOL_SYSTEMMEM` or `D3DPOOL_SCRATCH`) for a system-memory
    /// offscreen-plain surface.
    standalone_pool: u32,
    /// Non-null for depth-stencil standalone surfaces created via `CreateDepthStencilSurface`.
    ///
    /// Holds the retained `MTLTexture*`, which the surface owns: it goes on
    /// the encoder's seq-gated retention queue when the surface finalizes.
    metal_depth_handle: MetalHandle<MTLTextureKind>,
    /// Non-null for standalone color surfaces (the backbuffer returned by `GetBackBuffer`).
    ///
    /// Holds the persistent offscreen `MTLTexture*` (same handle
    /// `DeviceInner::backbuffer_handle` carries). Enables synchronous
    /// `LockRect` readback via texture→buffer blit.
    metal_color_handle: MetalHandle<MTLTextureKind>,
    /// sRGB twin view of `metal_color_handle`, or null.
    ///
    /// Created with the colour texture and retired with it. The render pass
    /// attaches it in place of the base under `D3DRS_SRGBWRITEENABLE`, which
    /// puts the encode after the blender.
    metal_color_srgb_handle: MetalHandle<MTLTextureKind>,
    /// Multisampled companion of `metal_color_handle`, or null.
    ///
    /// Non-null only for a `CreateRenderTarget` surface asked for a
    /// multisample type. It is what a render pass attaches; every other
    /// consumer (sampling, `StretchRect`, `LockRect`, `GetRenderTargetData`,
    /// Present) keeps reading `metal_color_handle`, which the pass resolves
    /// into.
    metal_msaa_handle: MetalHandle<MTLTextureKind>,
    /// sRGB twin view of `metal_msaa_handle`, or null.
    ///
    /// Created and retired with the companion. A multisampled pass encoding
    /// on write attaches it and resolves into `metal_color_srgb_handle`,
    /// which Metal requires to carry the same pixel format.
    metal_msaa_srgb_handle: MetalHandle<MTLTextureKind>,
    /// Multisample type, quality and resolved sample count of a standalone surface.
    ///
    /// [`SurfaceMultiSample::NONE`] for every texture-backed or system-memory
    /// surface; an implicit surface resolves its own live from the device.
    multi_sample: SurfaceMultiSample,
    /// Page-aligned PE-addressable readback buffer held between `LockRect` and `UnlockRect`.
    ///
    /// Allocated on the `LockRect` readback path (backbuffer), dropped on
    /// `UnlockRect`. Persists across the Lock so the game can read the returned
    /// pointer.
    readback: Option<HeldPages>,
    /// Backing store for a `D3DPOOL_SYSTEMMEM` offscreen plain surface.
    ///
    /// From `CreateOffscreenPlainSurface`. Allocated full-size at creation;
    /// `GetRenderTargetData`/`GetFrontBufferData` blit a render target's pixels
    /// into it, and `LockRect` hands back a pointer into it. `None` for every
    /// GPU-backed surface kind. Shared with the frame that carries a queued
    /// readback, whose lease keeps the pages for as long as a Metal buffer is
    /// over them.
    system_memory: Option<HeldPages<Arc<PageBox>>>,
    /// A `GetRenderTargetData` or `GetFrontBufferData` copy the GPU may still be writing.
    ///
    /// Into `system_memory`. Set by a queued readback and settled, then
    /// cleared, by [`SurfaceInner::settle_readback`] before anything reads
    /// the memory, writes it, reads it back again or frees it. A texture
    /// level's copy is held by its texture, per subresource.
    queued_readback: Option<QueuedReadback>,
    /// GUID-keyed application private data (`Set/Get/FreePrivateData`).
    ///
    /// Any stored `IUnknown` is released when this `SurfaceInner` drops.
    private_data: PrivateDataStore,
    /// `None` for an ordinary app-owned surface.
    ///
    /// `Backbuffer`/`DepthStencil` for the device's implicit (device-owned)
    /// surfaces, `SwapChainBackbuffer` for an additional swap chain's back
    /// buffer — see [`ImplicitKind`].
    implicit_kind: ImplicitKind,
    /// The implicit COM object `GetContainer` queries.
    ///
    /// The implicit swapchain for an implicit `Backbuffer`, the device wrapper
    /// for an implicit `DepthStencil`. Ordinary texture levels query
    /// `parent_texture`; standalone surfaces query their creating device.
    container: u64,
    /// Resource-wide `LockRect`/`GetDC` state for this surface alone (see [`DcLockState`]).
    ///
    /// For a texture level or a cube face the *effective* resource-wide state
    /// lives on the owning texture (`state_owner_texture`) and this field is
    /// unused; the `MAPPED` flag is always this surface's own per-sub-resource
    /// flag.
    dc_lock: DcLockState,
    /// `D3DLOCK_*` flags captured by the most recent successful `LockRect`.
    ///
    /// Consumed by `UnlockRect`. Only meaningful for a lockable standalone
    /// render target and for the back buffer: a `D3DLOCK_READONLY` lock must
    /// skip the write-back to the GPU on unlock (its pages were filled by a
    /// read-back, never written, so pushing them back would clobber the
    /// rendered pixels). `0` otherwise.
    lock_flags: u32,
    /// Non-null for a container-cached texture shell, where it equals `parent_texture`.
    ///
    /// The owning `Direct3DTexture9`, whose `TextureInner` carries the
    /// per-resource lock/DC state every shell of it shares (D3D9 gates the
    /// whole texture, not the individual level or face). Such a shell is
    /// constructed with both this field and `parent_texture` pointing at that
    /// texture, so neither is ever null alone. The texture outlives the shell:
    /// each reference `GetSurfaceLevel` / `GetCubeMapSurface` takes on it is
    /// dropped by the container forwarding in `surface_release`, and the shell
    /// itself is freed from inside the texture's own teardown
    /// (`finalize_texture`), so nothing is released here on its behalf. Null for
    /// every other surface, including the offscreen plain that owns a private
    /// backing texture no second shell can reach.
    state_owner_texture: *mut Direct3DTexture9,
}

impl Drop for SurfaceInner {
    /// A queued readback is awaited before the outcome slot it reports into is freed.
    ///
    /// The frame that carries it has the pages leased, so they need no wait;
    /// but the wait also sends that frame, without which a program that reads
    /// back and releases would pile up pages. A texture level's copy is its
    /// texture's, which settles it before it lets the staging go.
    fn drop(&mut self) {
        self.settle_own_readback();
    }
}

impl SurfaceInner {
    /// Settle a readback queued into this surface's memory, if one is.
    ///
    /// See [`QueuedReadback::settle`]. A texture level settles the copy its
    /// texture holds for that level.
    /// Takes the surface's own device; the caller holds that device's lock
    /// and no borrow of it.
    pub fn settle_readback(&mut self) {
        if let Some((texture, face, level)) = self.texture_subresource() {
            texture.settle_readback(face, level);
            return;
        }
        self.settle_own_readback();
    }

    /// The parent texture and the `(face, level)` this surface names, for a texture level.
    ///
    /// `face` is `None` for a level of the 2D mip chain. The texture is a
    /// distinct allocation the surface holds a reference on.
    fn texture_subresource(&mut self) -> Option<(&mut TextureInner, Option<u32>, usize)> {
        if self.parent_texture.is_null() {
            return None;
        }
        let face = (self.cube_face != u32::MAX).then_some(self.cube_face);
        // SAFETY: `parent_texture` is non-null (checked) and a live
        // `Direct3DTexture9` whose refcount keeps it alive while this surface
        // is alive; access is exclusive (D3D9 objects are single-threaded, or
        // serialised by the device `ApiLock` under `D3DCREATE_MULTITHREADED`).
        let texture = unsafe { (*self.parent_texture).inner_mut() };
        Some((texture, face, self.mip_level as usize))
    }

    /// Settle the readback queued into this surface's own system memory, if one is.
    fn settle_own_readback(&mut self) {
        let Some(copy) = self.queued_readback.take() else {
            return;
        };
        // SAFETY: `device_inner` was stamped at creation from the live
        // `DeviceInner` that owns this surface, which outlives it, and
        // `GetRenderTargetData` and `GetFrontBufferData` queue only into a
        // surface of their own device. The caller holds this device's lock:
        // the device and swap chain entry points that settle
        // (`GetFrontBufferData`, the device's and the swap chain's,
        // `UpdateSurface` and `GetRenderTargetData`) refuse a surface of
        // another device, and the surface's own `LockRect`, `GetDC` and
        // `Release` take the lock of the device that owns it. Every caller
        // settles before it borrows that device.
        let dev = unsafe { &mut *self.device_inner };
        copy.settle(dev);
    }

    /// Raw pointer to the effective resource-wide `DcLockState` for this surface.
    ///
    /// The owning texture's shared state for a level or face shell, else this
    /// surface's own. Returned as a raw pointer so a caller can hold it
    /// alongside a borrow of this surface's own `MAPPED` flag (they live in
    /// separate allocations for a shell, and the same one otherwise).
    fn dc_lock_ptr(&mut self) -> *mut DcLockState {
        if self.state_owner_texture.is_null() {
            return &raw mut self.dc_lock;
        }
        // SAFETY: `state_owner_texture` is the owning `Direct3DTexture9`, which
        // outlives every shell it hands out (a shell is freed only from inside
        // the texture's own teardown); access is exclusive (D3D9 objects are
        // single-threaded, or serialised by the device `ApiLock` under
        // `D3DCREATE_MULTITHREADED`), so the exclusive borrow of its inner
        // state is sound for this call.
        let tex = unsafe { &*self.state_owner_texture };
        tex.dc_lock_state_ptr()
    }

    /// `LockRect` state transition.
    ///
    /// `Err(hr)` rejects the lock with `hr` (the caller must not write the
    /// out-`D3DLOCKED_RECT`); `Ok(())` permits it and records the lock. A
    /// `GetDC` anywhere on the resource blocks it; so does this surface already
    /// being mapped (same-face double-lock).
    fn try_begin_lock(&mut self) -> Result<(), i32> {
        let shared = self.dc_lock_ptr();
        // SAFETY: `shared` is the live resource-wide state (own field or the
        // owning cube texture's); access is exclusive (D3D9 objects are
        // single-threaded, or serialised by the device `ApiLock` under
        // `D3DCREATE_MULTITHREADED`), so the deref is sound.
        let shared = unsafe { &mut *shared };
        if shared.dc_in_use || self.flags.contains(SurfaceFlags::MAPPED) {
            return Err(D3DERR_INVALIDCALL);
        }
        self.flags.insert(SurfaceFlags::MAPPED);
        shared.map_count += 1;
        Ok(())
    }

    /// `UnlockRect` state transition.
    ///
    /// Unmapping an unmapped surface is `INVALIDCALL` — except while a `GetDC`
    /// is outstanding on the resource, when it is a no-op `S_OK` (the D3D9
    /// behavior the conformance test asserts when unlocking the non-DC face of
    /// a cube).
    fn try_end_lock(&mut self) -> i32 {
        let shared = self.dc_lock_ptr();
        // SAFETY: see `try_begin_lock`.
        let shared = unsafe { &mut *shared };
        if !self.flags.contains(SurfaceFlags::MAPPED) {
            return if shared.dc_in_use {
                D3D_OK
            } else {
                D3DERR_INVALIDCALL
            };
        }
        self.flags.remove(SurfaceFlags::MAPPED);
        shared.map_count = shared.map_count.saturating_sub(1);
        D3D_OK
    }
}

impl SurfaceInner {
    /// Whether this surface is the device's own, with a size and format the device holds.
    ///
    /// The implicit back buffer and depth stencil. An additional swap chain's
    /// back buffer is implicit in its lifetime alone, and keeps its own.
    const fn follows_device(&self) -> bool {
        matches!(
            self.implicit_kind,
            ImplicitKind::Backbuffer(_) | ImplicitKind::DepthStencil
        ) && !self.device_inner.is_null()
    }

    /// The device's current textures at this implicit back buffer's index.
    ///
    /// `None` for every other surface. Read on each call, so a back buffer
    /// never observes a handle that `Present` moved away or that a
    /// resize/`Reset` freed.
    fn device_back_buffer(&self) -> Option<BackBufferTextures> {
        match self.implicit_kind {
            ImplicitKind::Backbuffer(index) if !self.device_inner.is_null() => {
                // SAFETY: `device_inner` is the live owning device; it outlives
                // its child surfaces per D3D9 lifetime rules.
                Some(*unsafe { (*self.device_inner).back_buffer_textures(usize::from(index)) })
            }
            _ => None,
        }
    }

    /// Live Metal color handle: the device's for an implicit back buffer, else the stored snapshot.
    fn live_color_handle(&self) -> MetalHandle<MTLTextureKind> {
        self.device_back_buffer()
            .map_or(self.metal_color_handle, |textures| textures.color)
    }

    /// Live multisampled colour companion.
    ///
    /// The device's current one for an implicit back buffer, else the stored
    /// snapshot. Null for every surface that is not multisampled.
    fn live_msaa_handle(&self) -> MetalHandle<MTLTextureKind> {
        self.device_back_buffer()
            .map_or(self.metal_msaa_handle, |textures| textures.msaa)
    }

    /// Live sRGB twin view of the multisampled colour companion.
    ///
    /// Resolved the same way `live_msaa_handle` is, and null wherever that is.
    fn live_msaa_srgb_handle(&self) -> MetalHandle<MTLTextureKind> {
        self.device_back_buffer()
            .map_or(self.metal_msaa_srgb_handle, |textures| textures.msaa_srgb)
    }

    /// Live multisample configuration.
    ///
    /// Both implicit surfaces take the swap chain's, which is the only
    /// configuration `CreateDevice` and `Reset` ever give them.
    fn live_multi_sample(&self) -> SurfaceMultiSample {
        if self.follows_device() {
            // SAFETY: `device_inner` is the live owning device (see above).
            let dev = unsafe { &*self.device_inner };
            return SurfaceMultiSample {
                multi_sample_type: dev.backbuffer_multi_sample_type(),
                multi_sample_quality: dev.backbuffer_multi_sample_quality(),
                sample_count: dev.backbuffer_sample_count(),
            };
        }
        self.multi_sample
    }

    /// Live Metal depth handle.
    ///
    /// The device's current depth-stencil for an implicit `DepthStencil`
    /// surface, else the stored snapshot.
    fn live_depth_handle(&self) -> MetalHandle<MTLTextureKind> {
        if self.implicit_kind == ImplicitKind::DepthStencil && !self.device_inner.is_null() {
            // SAFETY: `device_inner` is the live owning device (see above).
            unsafe { (*self.device_inner).depth_stencil_handle() }
        } else {
            self.metal_depth_handle
        }
    }

    /// Live surface width.
    ///
    /// The device's current backbuffer width for any implicit surface
    /// (backbuffer and auto depth-stencil share the device dimensions), else
    /// the stored snapshot.
    fn live_width(&self) -> u32 {
        if self.follows_device() {
            // SAFETY: `device_inner` is the live owning device (see above).
            unsafe { (*self.device_inner).backbuffer_width() }
        } else {
            self.standalone_width
        }
    }

    /// Live surface height — counterpart to [`Self::live_width`].
    fn live_height(&self) -> u32 {
        if self.follows_device() {
            // SAFETY: `device_inner` is the live owning device (see above).
            unsafe { (*self.device_inner).backbuffer_height() }
        } else {
            self.standalone_height
        }
    }

    /// Live render scale.
    ///
    /// The device's current scale for any implicit surface (whose Metal
    /// texture the device recreates at that scale on a `Reset` or a window
    /// resize), else the stored snapshot.
    fn live_render_scale(&self) -> RenderScale {
        if self.follows_device() {
            // SAFETY: `device_inner` is the live owning device (see above).
            unsafe { (*self.device_inner).render_scale() }
        } else {
            self.standalone_render_scale
        }
    }

    /// Live surface format.
    ///
    /// Implicit surfaces follow the device across Reset, including a change
    /// between A8 and X8 that keeps the same BGRA8 backbuffer storage.
    fn live_format(&self) -> u32 {
        if self.follows_device() {
            // SAFETY: `device_inner` is the live owning device (see above).
            let device = unsafe { &*self.device_inner };
            if self.implicit_kind == ImplicitKind::DepthStencil {
                device.depth_stencil_format()
            } else {
                mtld3d_core::format::backbuffer_surface_format(
                    device.present_params().back_buffer_format,
                )
            }
        } else {
            self.standalone_format
        }
    }

    /// The owning device's `Direct3DDevice9`* wrapper, or null when unset.
    ///
    /// The forward target for a device-owned implicit surface's refcount.
    fn device_wrapper(&self) -> *mut c_void {
        if self.device_inner.is_null() {
            return core::ptr::null_mut();
        }
        // SAFETY: `device_inner` is the live owning device (see above).
        unsafe { (*self.device_inner).device_wrapper() }
    }
}

// ── IUnknown ──

#[inline]
fn surf_timer(this: *mut c_void, sub: SurfaceSubCategory) -> mtld3d_core::perf::ApiTimer {
    use mtld3d_core::perf::ApiTimer;
    // SAFETY: vtable thunk; `this` is *mut Direct3DSurface9 per IDirect3DSurface9 ABI.
    let storage = (unsafe { InPtr::<Direct3DSurface9>::opt(this) }).and_then(|obj| {
        // SAFETY: the entry point holds the API lock and the device is live at timer entry.
        unsafe { crate::device::DeviceInner::perf_storage_of(obj.inner().device_inner) }
    });
    ApiTimer::start_surface(storage, sub)
}

extern "system" fn surface_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::Misc);
    // SAFETY: vtable thunk; `this`, `riid` and `ppv` are the caller's per the
    // IUnknown::QueryInterface ABI.
    unsafe {
        crate::private_interface::query_interface(
            this,
            riid,
            ppv,
            &[
                mtld3d_types::IID_IUNKNOWN,
                mtld3d_types::IID_IDIRECT3DRESOURCE9,
                mtld3d_types::IID_IDIRECT3DSURFACE9,
            ],
            surface_add_ref,
            "IDirect3DSurface9",
            crate::private_interface::PrivateOps {
                lock_rect_for_read: surface_lock_rect_for_read,
                ..crate::private_interface::PrivateOps::child(
                    crate::com_ref::com_api_lock::<Direct3DSurface9>,
                )
            },
        )
    }
}

/// `LockRect` with `D3DLOCK_READONLY`, of a level of any pool and usage.
///
/// D3D9 locks a level of a DEFAULT-pool texture only with `D3DUSAGE_DYNAMIC`.
/// A read of one is served anyway, through its texture, which reads what the
/// GPU wrote back first, as for every other lock of a GPU-written level: a 2D
/// level through `IDirect3DTexture9::LockRect`, which serves it already (a
/// kept divergence), a cube face through the cube's lock without the usage
/// rule. Every other surface takes its own `LockRect`. The surface's
/// `UnlockRect` ends the lock.
fn surface_lock_rect_for_read(
    this: *mut c_void,
    locked: *mut D3DLOCKED_RECT,
    rect: *const c_void,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    // SAFETY: the tear-off's object is a live `Direct3DSurface9`; it is valid
    // only while its surface lives.
    let Some(obj) = (unsafe { InPtr::<Direct3DSurface9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let parent_tex = obj.inner().parent_texture;
    if parent_tex.is_null()
        || obj
            .inner()
            .flags
            .contains(SurfaceFlags::OWNS_PARENT_TEXTURE)
    {
        return surface_lock_rect(this, locked, rect, D3DLOCK_READONLY);
    }
    let level = obj.inner().mip_level;
    if obj.inner().cube_face != u32::MAX {
        return crate::texture::cube_lock_rect_any_usage(
            parent_tex.cast::<c_void>(),
            obj.inner().cube_face,
            level,
            locked,
            rect,
            D3DLOCK_READONLY,
        );
    }
    // SAFETY: `parent_tex` is non-null (checked above) and held live by the surface.
    let tex_vtbl = unsafe { (*parent_tex).vtbl() };
    // SAFETY: the texture's own `lock_rect` thunk with the texture as `this`;
    // `locked` and `rect` are the caller's, as `LockRect`'s are.
    unsafe {
        (tex_vtbl.lock_rect)(
            parent_tex.cast::<c_void>(),
            level,
            locked,
            rect,
            D3DLOCK_READONLY,
        )
    }
}

/// The parent texture a `GetSurfaceLevel` sub-surface forwards its public refcount to.
///
/// The D3D9 "texture and surface refcount are identical" container model —
/// Wine `d3d9_surface_AddRef`/`Release` forward to `surface->texture`. Null
/// when this surface is not such a sub-surface (a standalone RT/DS, an owned
/// offscreen-plain, a system-memory, or a device-owned implicit surface). Those
/// use the central engine instead.
///
/// # Safety
/// `this` is a live `Direct3DSurface9` wrapper.
unsafe fn container_forward_texture(this: *mut c_void) -> *mut Direct3DTexture9 {
    // SAFETY: live wrapper per the caller's contract.
    let obj = unsafe { &*this.cast::<Direct3DSurface9>() };
    obj.forward_texture()
}

extern "system" fn surface_add_ref(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::Misc);
    // SAFETY: IDirect3DSurface9 AddRef thunk; `this` is the live wrapper.
    let tex = unsafe { container_forward_texture(this) };
    if tex.is_null() {
        // The first reference of either kind pins an additional swap chain.
        let pin = {
            // SAFETY: live wrapper per the thunk; the borrow ends before the engine call.
            let obj = unsafe { &*this.cast::<Direct3DSurface9>() };
            if obj.unreferenced() {
                obj.pinned_swap_chain()
            } else {
                0
            }
        };
        // SAFETY: a standalone/implicit surface — the central engine forwards
        // the device reference on a device-owned implicit surface's 0→1 edge.
        let rc = unsafe { crate::com_ref::com_add_ref::<Direct3DSurface9>(this) };
        if pin != 0 {
            // SAFETY: an additional swap chain's back buffer names its live
            // swap chain as `container`, unpinned until this reference.
            unsafe { crate::swapchain::pin_for_backbuffer(pin) };
        }
        return rc;
    }
    // A texture sub-surface: forward the public AddRef to the container texture
    // (so the shared count the test observes is the texture's), and bump our own
    // refcount so the surface Box is freed when its last app/bound ref drops —
    // the texture references are released in lockstep in `surface_release`.
    {
        // SAFETY: live wrapper; the bump is a plain field write after the borrow.
        let mut wrap = unsafe { VtableThis::<Direct3DSurface9>::new(this) };
        wrap.refcount += 1;
    }
    // SAFETY: `tex` is the live parent texture; forward to its AddRef thunk,
    // whose return is the shared (texture) refcount D3D9 reports for the surface.
    unsafe { crate::com_ref::com_add_ref::<Direct3DTexture9>(tex.cast::<c_void>()) }
}

extern "system" fn surface_release(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::Misc);
    // SAFETY: IDirect3DSurface9 Release thunk; `this` is the live wrapper.
    let tex = unsafe { container_forward_texture(this) };
    if tex.is_null() {
        // The release that takes the last reference of either kind unpins an
        // additional swap chain. Decided before the engine call, which can
        // free an ordinary surface and, through the device release it
        // forwards, tear down a device whose binding was this surface's other
        // reference; a release past zero is not the last reference.
        let (swap_chain, device) = {
            // SAFETY: live wrapper per the thunk; the borrow ends before the engine call.
            let obj = unsafe { &*this.cast::<Direct3DSurface9>() };
            let last = obj.refcount == 1 && obj.private_refcount == 0;
            let swap_chain = if last { obj.pinned_swap_chain() } else { 0 };
            let owns_texture = obj
                .inner()
                .flags
                .contains(SurfaceFlags::OWNS_PARENT_TEXTURE);
            if swap_chain != 0 || (last && owns_texture) {
                (swap_chain, obj.inner().device_wrapper())
            } else {
                (0, core::ptr::null_mut())
            }
        };
        // The unpin below can retire this surface's textures through the device
        // the engine's forwarded release can tear down, and an offscreen plain
        // surface's finalize gives back its texture's device reference while
        // the surface still follows the device. So the device is kept until
        // both are done. No-op for every other surface.
        crate::device::device_wrapper_follow(device);
        crate::device::device_wrapper_add_ref(device, RefHolder::Other);
        // SAFETY: a standalone/implicit surface — the central engine finalizes it
        // (or forwards the device release for a device-owned implicit surface).
        let rc = unsafe { crate::com_ref::com_release::<Direct3DSurface9>(this) };
        if swap_chain != 0 {
            // SAFETY: the last reference is gone, which releases the pin the
            // first one took on the live swap chain. That can free the swap
            // chain and this surface with it, so it comes last.
            unsafe { crate::swapchain::unpin_for_backbuffer(swap_chain) };
        }
        crate::device::device_wrapper_unfollow(device);
        crate::device::device_wrapper_release(device, RefHolder::Other);
        return rc;
    }
    // A texture sub-surface: drop our own refcount and free the surface Box once
    // no app/bound reference remains, THEN forward the public Release to the
    // container texture (its return is the shared count we report). The forward
    // has to come last: it can take the texture to zero, and a cached
    // sub-surface is freed together with its container, so nothing may touch
    // `this` afterwards.
    let finalize_now = {
        // SAFETY: `this` is live: this surface still holds the container
        // reference that the forward below drops.
        let mut wrap = unsafe { VtableThis::<Direct3DSurface9>::new(this) };
        // D3D9 tolerates Release past zero, and a cached sub-surface makes it
        // reachable: the wrapper outlives its own last release. Answer 0 without
        // dropping a container reference this surface never took.
        if wrap.refcount == 0 {
            return 0;
        }
        wrap.refcount -= 1;
        wrap.refcount == 0 && wrap.private_refcount == 0 && !wrap.container_cached()
    };
    if finalize_now {
        // SAFETY: both surface counters are zero and the container does not cache
        // this wrapper, so no other reference survives; a sub-surface does not
        // own the texture, so this only frees the Box.
        unsafe { finalize_surface(this.cast::<Direct3DSurface9>()) };
    }
    // SAFETY: `tex` is the live parent texture; forward to its Release thunk,
    // whose return is the shared (texture) refcount D3D9 reports for the surface.
    unsafe { crate::com_ref::com_release::<Direct3DTexture9>(tex.cast::<c_void>()) }
}

/// Destroy a `Direct3DSurface9` wrapper once `refcount` and `private_refcount` reach zero.
///
/// Frees the inner + outer allocations; no encoder-thread or registry
/// interaction is required.
///
/// # Safety
/// `this` must point to a live `Direct3DSurface9` wrapper with both
/// counters at zero; caller must not access the wrapper afterwards.
unsafe fn finalize_surface(this: *mut Direct3DSurface9) {
    // SAFETY: caller asserts wrapper still live; both counters at zero
    // means no other reference can be outstanding.
    let obj = unsafe { &*this };
    let inner_ptr = obj.inner;
    // SAFETY: both counters reached zero; `inner_ptr` is the original
    // `Box::into_raw(SurfaceInner)` from `Self::new` and no other
    // reference can survive.
    let inner = unsafe { Box::from_raw(inner_ptr) };
    // An implicit surface must reach this point ONLY via
    // `finalize_implicit_surface` at its owner's teardown (which clears
    // `implicit_kind` first). Any other path here with a live `implicit_kind` is
    // a gating bug that would free a surface its owner still hands out — fail
    // loudly.
    debug_assert!(
        inner.implicit_kind == ImplicitKind::None,
        "implicit surface finalized outside its owner's teardown"
    );
    // Same invariant for a container-cached sub-surface: only
    // `finalize_cached_surface` (from `finalize_texture`) may bring one here, and
    // it clears the marker first, so any other path is a gating bug that would
    // free a wrapper the texture still hands out.
    debug_assert!(
        !inner.flags.contains(SurfaceFlags::CONTAINER_CACHED),
        "container-cached sub-resource surface finalized outside its container's teardown"
    );
    // A standalone colour target owns its Metal colour texture, the
    // multisampled companion it resolves from, and the sRGB twin view taken
    // of each. All of them go on the encoder's seq-gated retention queue so a
    // blit or pass this frame still referencing them finishes first, and the
    // twin's registration goes with them.
    if inner.parent_texture.is_null()
        && !inner.metal_color_handle.is_null()
        && !inner.device_inner.is_null()
    {
        let retired = crate::encoder::RetiredColorTarget {
            base: inner.metal_color_handle,
            srgb: inner.metal_color_srgb_handle,
            msaa: inner.metal_msaa_handle,
            msaa_srgb: inner.metal_msaa_srgb_handle,
        };
        // SAFETY: a standalone surface forwards a device reference for its
        // public lifetime, so the device outlives this finalize.
        unsafe { &*inner.device_inner }.deregister_standalone_surface(
            inner.standalone_width,
            inner.standalone_height,
            inner.standalone_format,
            u32::from(inner.multi_sample.sample_count),
            mtld3d_core::format::StandaloneSurfaceKind::ColorTarget,
            inner.standalone_render_scale,
        );
        // SAFETY: a standalone surface forwards a device reference for its
        // public lifetime, so the device outlives this finalize.
        unsafe { &mut *inner.device_inner }.retire_color_target(retired);
    }
    // A standalone depth-stencil target owns its Metal depth texture the same
    // way, and retires it the same way. The implicit auto depth-stencil
    // surface leaves the field null and resolves the device's handle live, so
    // only a `CreateDepthStencilSurface` surface reaches this.
    if inner.parent_texture.is_null()
        && !inner.metal_depth_handle.is_null()
        && !inner.device_inner.is_null()
    {
        let depth = inner.metal_depth_handle;
        // SAFETY: a standalone surface forwards a device reference for its
        // public lifetime, so the device outlives this finalize.
        unsafe { &*inner.device_inner }.deregister_standalone_surface(
            inner.standalone_width,
            inner.standalone_height,
            inner.standalone_format,
            u32::from(inner.multi_sample.sample_count),
            mtld3d_core::format::StandaloneSurfaceKind::DepthStencil,
            inner.standalone_render_scale,
        );
        // SAFETY: a standalone surface forwards a device reference for its
        // public lifetime, so the device outlives this finalize.
        unsafe { &mut *inner.device_inner }.retire_depth_target(depth);
    }
    // A texture shell has nothing of the texture to give back here. The
    // reference `GetSurfaceLevel` / `GetCubeMapSurface` took on it is dropped by
    // the container forwarding in `surface_release`, and the shell's DC lives on
    // the shared texture state, torn down when the texture itself finalizes. A
    // shell only ever reaches this point from inside that teardown
    // (`finalize_texture` calls `finalize_cached_surface` with the texture's
    // inner state borrowed and about to be freed), so calling back into the
    // texture from here would re-enter an object mid-teardown.
    if inner.state_owner_texture.is_null() {
        // A standalone surface released while a `GetDC` is still outstanding
        // (the app skipped `ReleaseDC`) would leak its memory DC + DIB; tear
        // them down.
        crate::platform::destroy_surface_dc(inner.dc_lock.held_dc);
    }
    // Release the internal texture an owned offscreen-plain surface holds. The
    // surface took over the texture's single create-ref, so this drops it to
    // zero and finalizes the texture (its Metal handle + staging teardown).
    if inner.flags.contains(SurfaceFlags::OWNS_PARENT_TEXTURE) && !inner.parent_texture.is_null() {
        // SAFETY: `parent_texture` is the live internal `Direct3DTexture9` this
        // surface owns; calling its Release thunk consumes the owned ref.
        let release = unsafe { (*inner.parent_texture).vtbl().release };
        // SAFETY: `release` is the texture's IUnknown::Release; `parent_texture`
        // is a valid `*mut Direct3DTexture9` per the ABI.
        unsafe { release(inner.parent_texture.cast::<c_void>()) };
    }
    drop(inner);
    // SAFETY: both counters reached zero; `this` is the original
    // `Box::into_raw(Direct3DSurface9)` allocation.
    drop(unsafe { Box::from_raw(this) });
}

/// Finalize an implicit surface at its owner's teardown.
///
/// Drop its `SurfaceInner` — which releases any registered `D3DSPD_IUNKNOWN`
/// private-data object via `PrivateDataStore` — and free the wrapper shell.
/// Implicit surfaces are never finalized by `surface_release` (they outlive
/// the app's `Release`), so this is the single finalize site, called once
/// from `device_release` per cached surface and from `finalize_swapchain`
/// for an additional swap chain's back buffer, which also retires its
/// textures here through the device, so the device has to outlive the call.
///
/// # Safety
/// `ptr` must be `0` or a live `*mut Direct3DSurface9` produced by
/// `new_implicit_backbuffer`, `new_implicit_depth_stencil` or
/// `new_swap_chain_backbuffer`; after this returns the pointer is dangling and
/// must not be used again.
pub unsafe fn finalize_implicit_surface(ptr: u64) {
    if ptr == 0 {
        return;
    }
    let surf = ptr as *mut Direct3DSurface9;
    // Mark this surface as no longer implicit before finalizing: its owner's
    // teardown is the one legitimate finalize of an implicit surface, so clearing
    // the kind lets `finalize_surface`'s invariant assert catch every OTHER path.
    // SAFETY: `surf` is the live cached implicit surface wrapper.
    let inner_ptr = unsafe { (*surf).inner };
    // SAFETY: `inner_ptr` is its valid `SurfaceInner` for the duration of teardown.
    unsafe { (*inner_ptr).implicit_kind = ImplicitKind::None };
    // SAFETY: the caller guarantees `ptr` is a live implicit surface wrapper
    // whose owner is tearing down; access is exclusive (D3D9 objects are single-threaded,
    // or serialised by the device `ApiLock` under `D3DCREATE_MULTITHREADED`),
    // so nothing else references it at teardown.
    unsafe { finalize_surface(surf) };
}

/// Whether the application holds the implicit surface at `ptr`; false for 0.
///
/// # Safety
/// `ptr` is 0 or a live implicit surface wrapper.
pub unsafe fn implicit_surface_is_held(ptr: u64) -> bool {
    // SAFETY: the caller's contract: null or a live wrapper.
    unsafe { (ptr as *const Direct3DSurface9).as_ref() }.is_some_and(|surf| surf.refcount != 0)
}

/// Add usage bits an extended create carries to what the surface at `ptr` reports.
///
/// A standalone surface keeps its own usage; an offscreen plain backed by a
/// texture of its own reports that texture's.
///
/// # Safety
/// `ptr` is a live surface wrapper a create just handed out.
pub unsafe fn add_reported_usage(ptr: *mut c_void, usage: u32) {
    // SAFETY: the caller's contract: a live surface wrapper.
    let inner_ptr = unsafe { (*ptr.cast::<Direct3DSurface9>()).inner };
    // SAFETY: a live wrapper's `inner` is its live `SurfaceInner`, borrowed
    // exclusively under the device's API lock for the create.
    let inner = unsafe { &mut *inner_ptr };
    if inner.parent_texture.is_null() {
        inner.standalone_usage |= usage;
    } else if inner.flags.contains(SurfaceFlags::OWNS_PARENT_TEXTURE) {
        // SAFETY: an owned parent texture is live for as long as the surface.
        unsafe { (*inner.parent_texture).inner_mut() }.add_reported_usage(usage);
    } else {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "add_reported_usage: a texture level reports its texture's usage; {usage:#x} not added");
    }
}

/// What a held implicit surface is before a `Reset` changes the swap chain under it.
///
/// Its extent, format, scale and multisample configuration resolve from the
/// device, which a `Reset` updates before it recreates the textures, so they
/// are read while they still describe the surface the application holds.
pub struct HeldSurface {
    ptr: u64,
    kind: ImplicitKind,
    width: u32,
    height: u32,
    format: u32,
    render_scale: RenderScale,
    multi_sample: SurfaceMultiSample,
}

impl HeldSurface {
    /// The held surface's back-buffer index, `None` for the depth stencil.
    pub fn back_buffer_index(&self) -> Option<usize> {
        match self.kind {
            ImplicitKind::Backbuffer(index) => Some(usize::from(index)),
            _ => None,
        }
    }
}

/// Capture the cached implicit surface at `ptr` if the application holds it.
///
/// `None` for no surface, one only the device references, and a surface
/// that is not implicit.
///
/// # Safety
/// `ptr` is `0` or the device's live cached implicit surface.
pub unsafe fn hold_implicit_surface(ptr: u64) -> Option<HeldSurface> {
    // SAFETY: the caller's contract: `0` or a live surface wrapper.
    let surf = unsafe { (ptr as *const Direct3DSurface9).as_ref() }?;
    let inner = surf.inner();
    if surf.refcount == 0 || inner.implicit_kind == ImplicitKind::None {
        return None;
    }
    if inner.device_inner.is_null() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "hold_implicit_surface: an implicit surface without a device is not detached");
        return None;
    }
    Some(HeldSurface {
        ptr,
        kind: inner.implicit_kind,
        width: inner.live_width(),
        height: inner.live_height(),
        format: inner.live_format(),
        render_scale: inner.live_render_scale(),
        multi_sample: inner.live_multi_sample(),
    })
}

/// Turn a held implicit surface into a standalone one that keeps the textures it names.
///
/// An extended device's `Reset` makes a new back buffer and auto
/// depth-stencil while the application may still hold the surfaces of the old
/// ones. `D3D9Ex` leaves such a reference naming the old surface, at the old
/// size and no longer part of the swap chain. The surface takes over the
/// textures it has resolved from the device until now, which the device then
/// forgets, and becomes a standalone default-pool target described by
/// `held`, captured before the `Reset` changed anything: its container is the
/// device, and its final release retires the textures as any standalone
/// target's does. The device's reference the implicit surface took on its
/// first public reference is the one a standalone surface gives back on its
/// last, so the counts stay balanced.
///
/// # Safety
/// `held` was captured from the device's live cached implicit surface, still
/// held by the application, and the device forgets it as its cached surface
/// and drops its own handles to the textures right after.
pub unsafe fn detach_implicit_surface(held: &HeldSurface) {
    let surf = held.ptr as *mut Direct3DSurface9;
    // SAFETY: the caller's contract: a live cached implicit surface wrapper.
    let inner_ptr = unsafe { (*surf).inner };
    // SAFETY: `inner_ptr` is its live `SurfaceInner`; access is exclusive
    // under the device's `Reset`.
    let inner = unsafe { &mut *inner_ptr };
    // SAFETY: `hold_implicit_surface` checked the device pointer, and the
    // device is live during its `Reset`.
    let device = unsafe { &*inner.device_inner };
    let standalone_kind = if let Some(index) = held.back_buffer_index() {
        let textures = device.back_buffer_textures(index);
        inner.metal_color_handle = textures.color;
        inner.metal_color_srgb_handle = textures.srgb;
        inner.metal_msaa_handle = textures.msaa;
        inner.metal_msaa_srgb_handle = textures.msaa_srgb;
        mtld3d_core::format::StandaloneSurfaceKind::ColorTarget
    } else {
        inner.metal_depth_handle = device.depth_stencil_handle();
        mtld3d_core::format::StandaloneSurfaceKind::DepthStencil
    };
    inner.standalone_width = held.width;
    inner.standalone_height = held.height;
    inner.standalone_format = held.format;
    inner.standalone_render_scale = held.render_scale;
    inner.standalone_pool = D3DPOOL_DEFAULT;
    inner.multi_sample = held.multi_sample;
    device.register_standalone_surface(
        held.width,
        held.height,
        held.format,
        u32::from(held.multi_sample.sample_count),
        standalone_kind,
        held.render_scale,
    );
    inner.container = device.device_wrapper() as u64;
    inner.implicit_kind = ImplicitKind::None;
}

/// Finalize a container-cached sub-resource surface at its container's teardown.
///
/// Mirrors [`finalize_implicit_surface`]: clear the ownership marker first so
/// `finalize_surface`'s invariant assert keeps catching every other path, then
/// drop the `SurfaceInner` (releasing any registered `D3DSPD_IUNKNOWN`
/// private-data object) and free the wrapper shell. A cached sub-surface is
/// never finalized by `Release` (it outlives the app's last one so
/// `GetSurfaceLevel` keeps handing back one identity), so `finalize_texture` is
/// its single finalize site.
///
/// # Safety
/// `ptr` must be `0` or a live `*mut Direct3DSurface9` held in a `TextureInner`
/// sub-resource slot with both refcounts at zero; after this returns the pointer
/// is dangling and must not be used again.
pub unsafe fn finalize_cached_surface(ptr: u64) {
    if ptr == 0 {
        return;
    }
    let surf = ptr as *mut Direct3DSurface9;
    // SAFETY: `surf` is the live cached sub-resource surface wrapper.
    let inner_ptr = unsafe { (*surf).inner };
    // SAFETY: `inner_ptr` is its valid `SurfaceInner` for the duration of teardown.
    unsafe { (*inner_ptr).flags.remove(SurfaceFlags::CONTAINER_CACHED) };
    // SAFETY: the caller guarantees `ptr` is a live cached sub-resource wrapper
    // whose container is finalizing; access is exclusive (D3D9 objects are
    // single-threaded, or serialised by the device `ApiLock` under
    // `D3DCREATE_MULTITHREADED`), so nothing else references it.
    unsafe { finalize_surface(surf) };
}

/// Repoint a container-cached sub-resource surface at `device_inner`.
///
/// A cached sub-surface keeps a `DeviceInner*` of its own (for `ApiTimer`
/// accumulation and the `SetRenderTarget` same-device check) and outlives the
/// app's last `Release`, so it has to travel with its container across the two
/// migration points a `D3DPOOL_MANAGED` texture sees: `detach_from_device`
/// passes null when the creating device goes (otherwise `surf_timer` would read
/// a freed `DeviceInner`), and `rehydrate_for_device` passes the device the
/// texture has just been adopted by.
///
/// # Safety
/// `ptr` must be `0` or a live `*mut Direct3DSurface9` held in a `TextureInner`
/// sub-resource slot, and `device_inner` null or a live `DeviceInner`.
pub unsafe fn set_cached_surface_device(ptr: u64, device_inner: *mut DeviceInner) {
    if ptr == 0 {
        return;
    }
    // SAFETY: `ptr` is a live cached sub-resource surface wrapper per the contract.
    let inner_ptr = unsafe { (*(ptr as *mut Direct3DSurface9)).inner };
    // SAFETY: `inner_ptr` is its valid `SurfaceInner`; access is exclusive:
    // D3D9 objects are single-threaded, or serialised by the device `ApiLock`
    // under `D3DCREATE_MULTITHREADED`.
    unsafe { (*inner_ptr).device_inner = device_inner };
}

impl ComUnknown for Direct3DSurface9 {
    fn private_refcount_inc(&mut self) {
        let pin = if self.unreferenced() {
            self.pinned_swap_chain()
        } else {
            0
        };
        self.private_refcount += 1;
        if pin != 0 {
            // SAFETY: an additional swap chain's back buffer names its live
            // swap chain as `container`, unpinned until this device binding.
            unsafe { crate::swapchain::pin_for_backbuffer(pin) };
        }
        // A sub-surface's private count pins its container too. `bound_rt` holds
        // a private reference on a bound render-target or depth-stencil surface,
        // and every accessor on that surface (`GetDesc`, `LockRect`,
        // `GetContainer`, the `SetRenderTarget` attachment capture) reads through
        // `parent_texture`, so the parent must outlive the binding even after the
        // application's last public `Release` of both.
        let tex = self.forward_texture();
        if !tex.is_null() {
            // SAFETY: `tex` is the live container texture, kept alive by the
            // reference this surface already holds on it; access is exclusive
            // (D3D9 objects are single-threaded, or serialised by the device
            // `ApiLock` under `D3DCREATE_MULTITHREADED`), so the exclusive
            // borrow is sound for this call.
            unsafe { &mut *tex }.private_refcount_inc();
        }
    }
    unsafe fn private_refcount_dec_maybe_finalize(this: *mut Self) {
        let (finalize_now, tex, unpin) = {
            // SAFETY: caller asserts `this` points to a live wrapper with
            // at least one private refcount outstanding.
            let obj = unsafe { &mut *this };
            obj.private_refcount -= 1;
            // Device-owned implicit surfaces are NEVER finalized by the
            // private-ref path (e.g. `bound_rt` unbinding the implicit RT), and
            // neither is a container-cached sub-surface: both are destroyed only
            // at their owner's teardown, which keeps the cached pointer their
            // owner hands out valid (see `ImplicitKind` and
            // `SurfaceFlags::CONTAINER_CACHED`).
            let finalize_now = obj.refcount == 0
                && obj.private_refcount == 0
                && obj.inner().implicit_kind == ImplicitKind::None
                && !obj.container_cached();
            let unpin = if obj.unreferenced() {
                obj.pinned_swap_chain()
            } else {
                0
            };
            (finalize_now, obj.forward_texture(), unpin)
        };
        if finalize_now {
            // SAFETY: both counters reached zero — no other reference
            // can survive; finalize takes exclusive ownership.
            unsafe { finalize_surface(this) };
        }
        if !tex.is_null() {
            // Drop the container's private reference last: it can finalize the
            // texture, which frees the sub-surfaces it caches along with it, so
            // `this` must not be touched afterwards.
            // SAFETY: `tex` is the live container texture this surface took a
            // private reference on in `private_refcount_inc`.
            unsafe { Direct3DTexture9::private_refcount_dec_maybe_finalize(tex) };
        }
        if unpin != 0 {
            // A back buffer is never finalized above. Its last reference of
            // either kind is gone, which releases the pin on the live swap
            // chain; that can free the swap chain and this surface with it,
            // so it comes last.
            // SAFETY: the pinned swap chain is live until this unpin.
            unsafe { crate::swapchain::unpin_for_backbuffer(unpin) };
        }
    }
}

// SAFETY: `refcount_mut`/`private_refcount` expose this wrapper's own counters;
// `finalize` frees a standalone surface exactly once when both reach zero.
unsafe impl crate::com_ref::ComChild for Direct3DSurface9 {
    fn refcount_mut(&mut self) -> &mut u32 {
        &mut self.refcount
    }
    fn private_refcount(&self) -> u32 {
        self.private_refcount
    }
    fn device_forward_target(&self) -> *mut c_void {
        let inner = self.inner();
        if inner.implicit_kind != ImplicitKind::None {
            // Device-owned implicit surface: forwards on its 0↔1 boundary
            // (D3D9 implicit-object model).
            return inner.device_wrapper();
        }
        if inner.flags.contains(SurfaceFlags::OWNS_PARENT_TEXTURE) {
            // Owned offscreen-plain surface: its internal texture forwards the
            // device reference, so the surface itself must not (no double-count).
            return core::ptr::null_mut();
        }
        if !inner.parent_texture.is_null() {
            // A `GetSurfaceLevel` sub-surface forwards to its container texture,
            // not the device (handled separately); creation does not register it.
            return core::ptr::null_mut();
        }
        // Standalone surface (render target / depth-stencil / system-memory):
        // forwards one device reference for its public lifetime.
        inner.device_wrapper()
    }
    fn followed_device(&self) -> *mut c_void {
        let inner = self.inner();
        if inner.flags.contains(SurfaceFlags::OWNS_PARENT_TEXTURE) {
            // The internal texture is detached when the device goes; this
            // surface's own pointer to it is not.
            return inner.device_wrapper();
        }
        self.device_forward_target()
    }
    fn owning_device(&self) -> *mut c_void {
        let inner = self.inner();
        // A surface that belongs to a texture answers through that texture
        // rather than from its own copy of the pointer. The texture is what
        // the device detaches at teardown and what moves to another device, so
        // the surface's own copy can outlive the device it names.
        if !inner.parent_texture.is_null() {
            // SAFETY: `parent_texture` is live for as long as a public
            // reference to this surface is, which is what reaching this thunk
            // requires: the surface's public count holds one reference on the
            // container, and an owned parent is released only in this
            // surface's finalize.
            return unsafe { (*inner.parent_texture).owning_device() };
        }
        // Standalone surface: it pins the device for its public lifetime, so
        // its own pointer cannot go stale under it.
        inner.device_wrapper()
    }
    fn enter_api_lock(&self) -> ApiGuard {
        let inner = self.inner();
        // A surface that belongs to a texture is covered by the lock the
        // texture carries, which outlives the texture's device; see
        // `owning_device` for why the container is the one to ask.
        if !inner.parent_texture.is_null() {
            // SAFETY: as in `owning_device`, the parent texture is live for as
            // long as a public reference to this surface is.
            let parent = unsafe { &*inner.parent_texture };
            return parent.enter_api_lock();
        }
        crate::device::device_api_lock(inner.device_wrapper())
    }
    fn finalizes_on_zero(&self) -> bool {
        // Implicit surfaces are never freed by `Release` — they are destroyed
        // only at their owner's teardown (see `ImplicitKind`), and neither is a
        // container-cached sub-surface, freed by its texture's finalize.
        self.inner().implicit_kind == ImplicitKind::None && !self.container_cached()
    }
    fn blocks_reset_while_referenced(&self) -> bool {
        // The implicit surfaces, and the standalone `D3DPOOL_DEFAULT` ones
        // (`CreateRenderTarget` / `CreateDepthStencilSurface`). A texture
        // sub-surface forwards its public count to the texture, which counts
        // itself; an owned offscreen-plain surface is counted through the
        // internal texture it keeps alive.
        let inner = self.inner();
        inner.implicit_kind != ImplicitKind::None
            || (inner.parent_texture.is_null() && inner.standalone_pool == D3DPOOL_DEFAULT)
    }
    unsafe fn finalize(this: *mut Self) {
        // SAFETY: forwarded from the engine — both counters are zero and the
        // surface is standalone (`finalizes_on_zero()` true).
        unsafe { finalize_surface(this) };
    }
}

// ── IDirect3DResource9 stubs ──

extern "system" fn surface_get_device(this: *mut c_void, device: *mut *mut c_void) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::Misc);
    trace!(target: LOG_TARGET, "IDirect3DSurface9::GetDevice()");
    // SAFETY: vtable thunk; `this` is *mut Direct3DSurface9 per IDirect3DSurface9 ABI.
    unsafe { crate::com_ref::com_get_device::<Direct3DSurface9>(this, device) }
}

extern "system" fn surface_set_private_data(
    this: *mut c_void,
    guid: *const Guid,
    data: *const c_void,
    size: u32,
    flags: u32,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::Misc);
    // SAFETY: vtable in-param; `guid` is *const Guid per IDirect3DResource9 ABI; alignment is not
    // assumed.
    let Some(guid) = (unsafe { ValueIn::<Guid>::read_opt(guid.cast()) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: vtable thunk; `this` is *mut Direct3DSurface9 per ABI.
    let Some(obj) = (unsafe { InPtrMut::<Direct3DSurface9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let inner_mut = obj.inner;
    // SAFETY: `inner_mut` lives until `surface_release` at refcount zero;
    // `InPtrMut` above guarantees exclusive access.
    let store = unsafe { &mut (*inner_mut).private_data };
    // SAFETY: `data`/`size`/`flags` are the caller-supplied private-data
    // payload per the D3D9 ABI; `set` validates them.
    unsafe { store.set(&guid, data, size, flags) }
}

extern "system" fn surface_get_private_data(
    this: *mut c_void,
    guid: *const Guid,
    data: *mut c_void,
    size: *mut u32,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::Misc);
    // SAFETY: vtable in-param; `guid` is *const Guid per IDirect3DResource9 ABI; alignment is not
    // assumed.
    let Some(guid) = (unsafe { ValueIn::<Guid>::read_opt(guid.cast()) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: vtable thunk; `this` is *mut Direct3DSurface9 per ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DSurface9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: `data`/`size` are the caller-owned out buffer + size slot per
    // the D3D9 ABI; the store validates the size before any copy.
    unsafe { obj.inner().private_data.get(&guid, data, size) }
}

extern "system" fn surface_free_private_data(this: *mut c_void, guid: *const Guid) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::Misc);
    // SAFETY: vtable in-param; `guid` is *const Guid per IDirect3DResource9 ABI; alignment is not
    // assumed.
    let Some(guid) = (unsafe { ValueIn::<Guid>::read_opt(guid.cast()) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: vtable thunk; `this` is *mut Direct3DSurface9 per ABI.
    let Some(obj) = (unsafe { InPtrMut::<Direct3DSurface9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let inner_mut = obj.inner;
    // SAFETY: `inner_mut` lives until `surface_release`; `InPtrMut` guarantees
    // exclusive access.
    unsafe { (*inner_mut).private_data.free(&guid) }
}

extern "system" fn surface_set_priority(this: *mut c_void, _priority: u32) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::Misc);
    mtld3d_shared::log_once_info!(
        target: crate::LOG_TARGET,
        "IDirect3DSurface9::SetPriority: no Metal analog, no-op"
    );
    0
}

extern "system" fn surface_get_priority(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::Misc);
    mtld3d_shared::log_once_info!(
        target: crate::LOG_TARGET,
        "IDirect3DSurface9::GetPriority: no Metal analog, no-op"
    );
    0
}

extern "system" fn surface_pre_load(this: *mut c_void) {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::Misc);
    // See IDirect3DTexture9::PreLoad — Metal has no resident-set hint.
    mtld3d_shared::log_once_info!(
        target: crate::LOG_TARGET,
        "IDirect3DSurface9::PreLoad: no Metal analog, no-op"
    );
}

extern "system" fn surface_get_type(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::Misc);
    trace!(target: LOG_TARGET, "IDirect3DSurface9::GetType()");
    D3DRTYPE_SURFACE
}

// ── IDirect3DSurface9 ──

/// Minimal `IUnknown` layout for querying a surface's container.
///
/// The container (the implicit swapchain or the device) is reached without
/// naming its full vtable type — every d3d9 wrapper is `repr(C)` with
/// `{query_interface, add_ref, release}` as its first three vtable entries, so
/// the shared prologue suffices.
#[repr(C)]
struct ContainerIUnknown {
    vtbl: *const ContainerIUnknownVtbl,
}
#[repr(C)]
struct ContainerIUnknownVtbl {
    query_interface: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
    _add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    _release: unsafe extern "system" fn(*mut c_void) -> u32,
}

extern "system" fn surface_get_container(
    this: *mut c_void,
    riid: *const Guid,
    container: *mut *mut c_void,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::Misc);
    if container.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: vtable thunk; `this` is *mut Direct3DSurface9 per IDirect3DSurface9 ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DSurface9>::opt(this) }) else {
        null_out(container);
        return D3DERR_INVALIDCALL;
    };
    let inner = obj.inner();
    let container_ptr = if !inner.parent_texture.is_null()
        && !inner.flags.contains(SurfaceFlags::OWNS_PARENT_TEXTURE)
    {
        // A texture-level surface reports the texture that owns the level.
        inner.parent_texture.cast::<c_void>()
    } else if inner.container != 0 {
        // An implicit backbuffer names its swapchain; an implicit depth surface
        // names its device.
        inner.container as *mut c_void
    } else {
        // A standalone surface reports the device that created it. The private
        // backing texture of a DEFAULT offscreen-plain surface is not exposed.
        inner.device_wrapper()
    };
    if container_ptr.is_null() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "IDirect3DSurface9::GetContainer on a surface with no container → INVALIDCALL");
        null_out(container);
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: `container_ptr` is the live texture, swapchain, or device selected
    // above; every wrapper begins with its IUnknown vtable.
    let unk = unsafe { &*(container_ptr.cast::<ContainerIUnknown>()) };
    // SAFETY: `unk.vtbl` is the container wrapper's `'static` vtable.
    let vtbl = unsafe { &*unk.vtbl };
    // SAFETY: the selected container is live, `riid` is the caller's read-only
    // GUID, and `container` is non-null and writable per the vtable ABI.
    unsafe { (vtbl.query_interface)(container_ptr, riid, container) }
}

extern "system" fn surface_get_desc(this: *mut c_void, desc: *mut D3DSURFACE_DESC) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::Misc);
    // SAFETY: vtable thunk; `this` is *mut Direct3DSurface9 per IDirect3DSurface9 ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DSurface9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let inner = obj.inner();
    if desc.is_null() {
        return D3DERR_INVALIDCALL;
    }
    if inner.parent_texture.is_null() {
        // Implicit surfaces resolve format + dims live from the device (see
        // `ImplicitKind`); ordinary standalone surfaces read their snapshot.
        let ms = inner.live_multi_sample();
        let standalone = D3DSURFACE_DESC {
            format: inner.live_format(),
            resource_type: D3DRTYPE_SURFACE,
            usage: inner.standalone_usage,
            // A standalone surface reports its creation pool: RT / depth-stencil /
            // backbuffer / lockable-RT are `D3DPOOL_DEFAULT`; a system-memory
            // offscreen-plain surface reports the pool it was created with
            // (`D3DPOOL_SYSTEMMEM` or `D3DPOOL_SCRATCH`).
            pool: inner.standalone_pool,
            multi_sample_type: ms.multi_sample_type,
            multi_sample_quality: ms.multi_sample_quality,
            width: inner.live_width(),
            height: inner.live_height(),
        };
        // SAFETY: `desc` is non-null (checked above) and per the D3D9 ABI
        // points to a writable `D3DSURFACE_DESC` slot owned by the caller;
        // alignment is not assumed.
        unsafe { OutPtr::write_opt(desc, standalone) };
        return 0; // S_OK
    }
    // SAFETY: `inner.parent_texture` is non-null (checked above) and
    // points to a live `Direct3DTexture9` whose refcount keeps it alive
    // for as long as this surface is live.
    let tex = unsafe { &*inner.parent_texture };
    let ti = tex.inner();
    let level = inner.mip_level as usize;

    let level_desc = D3DSURFACE_DESC {
        format: tex.d3d_format(),
        resource_type: D3DRTYPE_SURFACE,
        // A texture-level surface reports its parent texture's usage and pool, not
        // 0/0, since SetRenderTarget / SetDepthStencilSurface gate on them.
        usage: tex.d3d_usage(),
        pool: tex.d3d_pool(),
        multi_sample_type: 0,
        multi_sample_quality: 0,
        width: ti.mip_width(level),
        height: ti.mip_height(level),
    };
    // SAFETY: `desc` is non-null (checked above) and per the D3D9 ABI points to
    // a writable `D3DSURFACE_DESC` slot owned by the caller; alignment is not assumed.
    unsafe { OutPtr::write_opt(desc, level_desc) };
    0 // S_OK
}

extern "system" fn surface_lock_rect(
    this: *mut c_void,
    locked_rect: *mut D3DLOCKED_RECT,
    rect: *const c_void,
    flags: u32,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::LockRect);
    if locked_rect.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: vtable thunk; `this` is *mut Direct3DSurface9 per IDirect3DSurface9 ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DSurface9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    // A surface lock and an outstanding GDI DC are mutually exclusive: reject a
    // `LockRect` while a `GetDC` is held anywhere on the resource (for a
    // texture, on any level or face). The systemmem path additionally tracks the
    // per-sub-resource map flag in `systemmem_lock_rect` via `try_begin_lock`.
    // SAFETY: `obj.inner` is the live `SurfaceInner`; access is exclusive (D3D9
    // objects are single-threaded, or serialised by the device `ApiLock` under
    // `D3DCREATE_MULTITHREADED`), so the transient exclusive borrow is sound.
    let inner_mut = unsafe { &mut *obj.inner };
    // SAFETY: `dc_lock_ptr` returns the live resource-wide state.
    if (unsafe { &*inner_mut.dc_lock_ptr() }).dc_in_use {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "IDirect3DSurface9::LockRect while a GetDC on the resource is outstanding → INVALIDCALL");
        return D3DERR_INVALIDCALL;
    }
    let parent_tex = obj.inner().parent_texture;
    if !parent_tex.is_null() {
        // D3D9 forbids LockRect on a non-lockable resource: a D3DPOOL_DEFAULT
        // texture-level surface that is not D3DUSAGE_DYNAMIC and not an
        // offscreen-plain surface (owns_parent_texture) lives in VRAM with no
        // CPU-mappable backing. MANAGED / SYSTEMMEM
        // / SCRATCH and DYNAMIC-DEFAULT textures remain lockable, as does the
        // offscreen-plain surface used by ColorFill / read-back, and a level of
        // a format D3D9 locks in the default pool whatever its usage (ATI2).
        // SAFETY: `parent_tex` is a live `Direct3DTexture9` whose refcount keeps
        // it alive while this surface is live.
        let tex = unsafe { &*parent_tex };
        let (pool, usage) = (tex.d3d_pool(), tex.d3d_usage());
        if pool == D3DPOOL_DEFAULT
            && usage & D3DUSAGE_DYNAMIC == 0
            && !mtld3d_core::format::locks_in_default_pool_without_dynamic(tex.d3d_format())
            && !obj
                .inner()
                .flags
                .contains(SurfaceFlags::OWNS_PARENT_TEXTURE)
        {
            if tex.is_depth_format() {
                mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                    "IDirect3DSurface9::LockRect on a level of a depth texture (a lockable \
                     depth format included: no CPU copy of depth is kept) → INVALIDCALL");
            } else {
                mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                    "IDirect3DSurface9::LockRect on a level of a non-dynamic D3DPOOL_DEFAULT \
                     texture → INVALIDCALL");
            }
            return D3DERR_INVALIDCALL;
        }
        mtld3d_shared::crumb!(
            "api:surf_lock",
            (u64::from(obj.inner().mip_level) << 32) | u64::from(flags),
        );
        // SAFETY: `parent_tex` is non-null (checked above) and points to
        // a live `Direct3DTexture9` whose refcount keeps it alive while
        // this surface is live.
        if obj.inner().cube_face != u32::MAX {
            // A face and its cube map one subresource, so the cube's per-face
            // lock is the face surface's lock too: either object's `UnlockRect`
            // ends a lock either one took. The cube refuses a second lock and
            // a lock under an outstanding DC.
            return crate::texture::cube_lock_rect(
                parent_tex.cast::<c_void>(),
                obj.inner().cube_face,
                obj.inner().mip_level,
                locked_rect,
                rect,
                flags,
            );
        }
        // SAFETY: `parent_tex` is non-null and held live by the surface.
        let tex_vtbl = unsafe { (*parent_tex).vtbl() };
        // SAFETY: calling the just-loaded `lock_rect` thunk through
        // `tex_vtbl` with the parent texture as `this`; `locked_rect`,
        // `rect`, `flags` are forwarded straight from the caller.
        return unsafe {
            (tex_vtbl.lock_rect)(
                parent_tex.cast::<c_void>(),
                obj.inner().mip_level,
                locked_rect,
                rect,
                flags,
            )
        };
    }
    // A standalone colour surface is one of three things, and only two of them
    // have bytes a lock can hand back: a lockable render target
    // (`CreateRenderTarget` with `Lockable == TRUE`) carries BOTH a renderable
    // colour handle AND a CPU staging buffer, and the implicit back buffer is
    // read back on demand. A `Lockable == FALSE` render target has neither.
    if !obj.inner().live_color_handle().is_null() {
        let route = {
            let inner = obj.inner();
            classify_color_surface_lock(
                inner.system_memory.is_some(),
                matches!(inner.implicit_kind, ImplicitKind::Backbuffer(_)),
            )
        };
        return match route {
            ColorSurfaceLock::Staging => lockable_rt_lock_rect(&obj, locked_rect, rect, flags),
            ColorSurfaceLock::BackBufferReadback => {
                backbuffer_lock_readback(&obj, locked_rect, rect, flags)
            }
            ColorSurfaceLock::Reject => {
                mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                    "IDirect3DSurface9::LockRect on a non-lockable render target → INVALIDCALL"
                );
                D3DERR_INVALIDCALL
            }
        };
    }
    if obj.inner().system_memory.is_some() {
        return systemmem_lock_rect(&obj, locked_rect, rect);
    }
    if mtld3d_core::format::is_null_render_target(obj.inner().standalone_format) {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "IDirect3DSurface9::LockRect on a non-lockable NULL render target → INVALIDCALL");
        return D3DERR_INVALIDCALL;
    }
    mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
        "IDirect3DSurface9::LockRect on a depth-stencil surface (a lockable depth format \
         included: no CPU copy of depth is kept) → INVALIDCALL"
    );
    D3DERR_INVALIDCALL
}

extern "system" fn surface_unlock_rect(this: *mut c_void) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::UnlockRect);
    // SAFETY: vtable thunk; `this` is *mut Direct3DSurface9 per IDirect3DSurface9 ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DSurface9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let parent_tex = obj.inner().parent_texture;
    if !parent_tex.is_null() {
        if obj.inner().cube_face != u32::MAX {
            let (face, level) = (obj.inner().cube_face, obj.inner().mip_level);
            // SAFETY: `parent_tex` is non-null (checked above) and points to the
            // live cube texture whose refcount keeps it alive while this face
            // surface is live.
            let cube = unsafe { (*parent_tex).inner() };
            // Unmapping an unmapped face is INVALIDCALL, except while a `GetDC`
            // is outstanding on the cube, when it is a no-op success.
            if !cube.cube_is_locked(face, level as usize) {
                return if cube.dc_in_use() {
                    D3D_OK
                } else {
                    D3DERR_INVALIDCALL
                };
            }
            return crate::texture::cube_unlock_rect(parent_tex.cast::<c_void>(), face, level);
        }
        // An offscreen-plain D3DPOOL_DEFAULT surface (it owns its backing texture)
        // rejects an unlock-without-lock / double-unlock with INVALIDCALL, unlike
        // a regular GetSurfaceLevel texture surface which returns S_OK. Check
        // the backing texture's per-level lock state before forwarding the Unlock.
        if obj
            .inner()
            .flags
            .contains(SurfaceFlags::OWNS_PARENT_TEXTURE)
        {
            let level = obj.inner().mip_level as usize;
            // SAFETY: `parent_tex` is non-null (checked) and points to a live
            // `Direct3DTexture9` whose refcount keeps it alive while this surface
            // is live.
            if !unsafe { (*parent_tex).inner() }.is_level_locked(level) {
                return D3DERR_INVALIDCALL;
            }
        }
        mtld3d_shared::crumb!("api:surf_ulock", u64::from(obj.inner().mip_level));
        // SAFETY: `parent_tex` is non-null (checked above) and points to
        // a live `Direct3DTexture9` whose refcount keeps it alive while
        // this surface is live.
        let tex_vtbl = unsafe { (*parent_tex).vtbl() };
        // SAFETY: calling the just-loaded `unlock_rect` thunk through
        // `tex_vtbl` with the parent texture as `this`.
        return unsafe {
            (tex_vtbl.unlock_rect)(parent_tex.cast::<c_void>(), obj.inner().mip_level)
        };
    }
    mtld3d_shared::crumb!("api:surf_ulk_sa");
    // SAFETY: vtable thunk; `this` is *mut Direct3DSurface9 per IDirect3DSurface9 ABI.
    let Some(obj_mut) = (unsafe { InPtrMut::<Direct3DSurface9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let inner_mut = obj_mut.inner;
    // SAFETY: `inner_mut` was installed by `Self::new` as a `Box::into_raw`
    // and lives until `surface_release` at refcount zero; `InPtrMut` above
    // guarantees exclusive access.
    let inner = unsafe { &mut *inner_mut };
    if inner.system_memory.is_some() {
        // A lockable standalone render target also carries a renderable colour
        // handle: push the just-written staging up to that GPU texture before
        // closing the lock so `StretchRect`/sampling observe the new pixels.
        // (A staging-less colour surface never reaches here — its `UnlockRect`
        // falls through to the read-back drop below.) A `D3DLOCK_READONLY` lock
        // never wrote the staging (it only read the read-back), so uploading it
        // would clobber the rendered pixels with a stale copy — skip the upload.
        let read_only = inner.lock_flags & D3DLOCK_READONLY != 0;
        if inner.flags.contains(SurfaceFlags::MAPPED)
            && !read_only
            && !inner.live_color_handle().is_null()
        {
            lockable_rt_upload(inner);
        }
        // A system-memory surface (offscreen-plain or a cube-map face shell)
        // tracks the lock/DC state machine: a double-`UnlockRect` returns
        // INVALIDCALL, but unmapping an unmapped face while a `GetDC` is held on
        // the (shared cube) resource is a no-op success — see `try_end_lock`.
        return inner.try_end_lock();
    }
    // Standalone colour surface (the back-buffer read-back path). A successful
    // `LockRect` recorded the lock and stashed its page in `readback`, so
    // ending that lock drops the page (the performance-critical portrait
    // Lock→read→Unlock cycle). Without a lock `try_end_lock` answers: a no-op
    // S_OK while a `GetDC` holds the same page, which must survive until
    // `ReleaseDC` writes it back, and INVALIDCALL otherwise (a double unlock,
    // or a non-lockable render target whose `LockRect` was refused).
    // A writable lock of a lockable back buffer mapped a read-back of the
    // whole surface, and what the application wrote exists only there until
    // it is pushed into the back buffer the way `ReleaseDC` pushes GDI's
    // drawing.
    let was_mapped = inner.flags.contains(SurfaceFlags::MAPPED);
    let wrote = was_mapped && core::mem::take(&mut inner.lock_flags) & D3DLOCK_READONLY == 0;
    let hr = inner.try_end_lock();
    if wrote && inner.is_lockable_backbuffer() {
        backbuffer_page_upload(inner);
    }
    if was_mapped {
        inner.readback = None;
    }
    hr
}

/// Synchronous backbuffer readback.
///
/// Flush the in-progress frame to Metal so the most recent draws land in the
/// backbuffer texture, then blit the requested sub-rect into a page-aligned
/// PE-heap buffer that stays alive until `UnlockRect`. `WoW` uses this for
/// character portraits (a small sub-rect blit back to a game-side texture).
fn backbuffer_lock_readback(
    obj: &Direct3DSurface9,
    locked_rect: *mut D3DLOCKED_RECT,
    rect: *const c_void,
    flags: u32,
) -> i32 {
    let inner_ptr = obj.inner;
    // SAFETY: `inner_ptr` is the live `SurfaceInner` allocation for this
    // wrapper; access is exclusive (D3D9 objects are single-threaded, or
    // serialised by the device `ApiLock` under `D3DCREATE_MULTITHREADED`), so
    // the exclusive borrow is sound for the duration of this fn.
    let inner = unsafe { &mut *inner_ptr };

    // A backbuffer created with D3DPRESENTFLAG_LOCKABLE_BACKBUFFER accepts a
    // LockRect with any flags (e.g. D3DLOCK_DISCARD); a non-lockable backbuffer
    // rejects a non-READONLY lock. The portrait read-back path (WoW) always
    // locks D3DLOCK_READONLY, so it is unaffected either way.
    let lockable = inner.is_lockable_backbuffer();
    if flags & D3DLOCK_READONLY == 0 && !lockable {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "backbuffer LockRect without D3DLOCK_READONLY (flags={flags:#x}) on a non-lockable backbuffer → INVALIDCALL"
        );
        return D3DERR_INVALIDCALL;
    }
    // The read-back page is what the lock maps, and a `GetDC` wraps the same
    // slot, so the back buffer takes the surface lock state like every other
    // lockable surface: a second lock or a lock under an outstanding DC is
    // refused before anything replaces the page the first one handed out.
    if let Err(hr) = inner.try_begin_lock() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "backbuffer LockRect while the back buffer is already locked or a GetDC on it is outstanding → INVALIDCALL"
        );
        return hr;
    }
    // A writable lock maps the whole surface: what the application writes
    // goes back into the back buffer at `UnlockRect`, which takes the whole
    // page the way `ReleaseDC` takes a DC's. A read-only one reads only the
    // rect it names, the portrait path's cost.
    let hr = if flags & D3DLOCK_READONLY == 0 {
        backbuffer_map_for_write(inner, locked_rect, rect)
    } else {
        backbuffer_read_into_lock(inner, locked_rect, rect)
    };
    if hr == D3D_OK {
        inner.lock_flags = flags;
    } else {
        let _ = inner.try_end_lock();
    }
    hr
}

/// Map `rect` of a lockable back buffer for writing, through a read-back of the whole surface.
///
/// The page is the one `GetDC` reads into, at the surface's host-visible
/// pitch, which is the pitch the lock reports, and `bits` points at the rect's
/// first texel inside it. The caller has recorded the lock; on a failure it is
/// the caller that takes the record back.
fn backbuffer_map_for_write(
    inner: &mut SurfaceInner,
    locked_rect: *mut D3DLOCKED_RECT,
    rect: *const c_void,
) -> i32 {
    let (x, y, w, h) = parse_surface_rect(rect, inner.live_width(), inner.live_height());
    if w == 0 || h == 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer LockRect: the locked area is empty → INVALIDCALL");
        return D3DERR_INVALIDCALL;
    }
    let Some((_, _, bytes_per_row)) = readback_full_backbuffer(inner) else {
        return D3DERR_INVALIDCALL;
    };
    let bytes_per_pixel = mtld3d_core::format::map_d3d_format(inner.live_format())
        .map_or(0, |mapping| mapping.bytes_per_pixel());
    let offset = (y as usize)
        .saturating_mul(bytes_per_row as usize)
        .saturating_add((x as usize).saturating_mul(bytes_per_pixel as usize));
    let Some(page) = inner.readback.as_mut().filter(|page| offset < page.len()) else {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer LockRect: the read-back page does not reach the locked rect → INVALIDCALL");
        inner.readback = None;
        return D3DERR_INVALIDCALL;
    };
    crate::page_box_pool::debug_assert_lock_memory(page);
    let locked = D3DLOCKED_RECT {
        pitch: bytes_per_row.cast_signed(),
        bits: page.as_mut_slice()[offset..].as_mut_ptr().cast::<c_void>(),
    };
    // SAFETY: `locked_rect` is non-null (checked by the caller before
    // entry) and per the D3D9 ABI points to a writable `D3DLOCKED_RECT`
    // slot owned by the caller; alignment is not assumed.
    unsafe { OutPtr::write_opt(locked_rect, locked) };
    D3D_OK
}

/// Read the back buffer, or `rect` of it, into the page a successful back-buffer lock maps.
///
/// The caller has recorded the lock; on a failure it is the caller that
/// takes the record back.
fn backbuffer_read_into_lock(
    inner: &mut SurfaceInner,
    locked_rect: *mut D3DLOCKED_RECT,
    rect: *const c_void,
) -> i32 {
    // Implicit backbuffer surface resolves its extent + Metal handle live from
    // the device (see `ImplicitKind`) — read before borrowing `device_inner`
    // below so the two derefs of the raw device pointer never overlap.
    let full_w = inner.live_width();
    let full_h = inner.live_height();
    let tex_handle = inner.live_color_handle();
    let (x, y, w, h) = parse_surface_rect(rect, full_w, full_h);
    if w == 0 || h == 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer LockRect: the locked area is empty → INVALIDCALL");
        return D3DERR_INVALIDCALL;
    }

    // The read-back page is a host-visible store, so it takes the one pitch
    // every host-visible store of this format uses: the blit writes rows at it,
    // `LockRect` reports it, and a `GetDC` DIB over the same page steps by it.
    // A back buffer is not pinned to `X8R8G8B8`, so the pitch comes from the
    // surface's own format rather than a fixed four bytes per texel.
    let format = inner.live_format();
    let Some(fmt) = mtld3d_core::format::map_d3d_format(format) else {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "colour-surface LockRect: no format mapping for {format:#x} → INVALIDCALL"
        );
        return D3DERR_INVALIDCALL;
    };
    if fmt.bytes_per_pixel() == 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "colour-surface LockRect: block-compressed format {format:#x} has no read-back layout → INVALIDCALL"
        );
        return D3DERR_INVALIDCALL;
    }
    let bytes_per_row = mtld3d_core::format::linear_row_pitch(w, fmt.bytes_per_pixel());
    let bytes = (bytes_per_row as usize).saturating_mul(h as usize);
    if bytes == 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer LockRect: the read-back page would be empty → INVALIDCALL");
        return D3DERR_INVALIDCALL;
    }
    let mut page = PageBox::new_uninit_in(crate::platform::lock_pages(), bytes);

    if inner.device_inner.is_null() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer LockRect: the surface has no owning device → INVALIDCALL");
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: `inner.device_inner` was stamped at `Self::new` from a
    // live `DeviceInner`; non-null here, and the device outlives all
    // its child resources per D3D9 lifetime rules.
    let device_inner = unsafe { &mut *inner.device_inner };
    if let Err(hr) = device_inner.flush_current_frame_blocking() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer LockRect: flushing the frame before the read-back failed → {hr:#x}");
        return hr;
    }

    let mut params = BlitTextureToBufferParams {
        planes: mtld3d_shared::mtl::ReadbackPlanes::Color,
        stencil_bytes_per_row: 0,
        stencil_offset: 0,
        record_handle: device_inner.record_handle(),
        device_handle: device_inner.device_handle(),
        tex_handle,
        dst_ptr: page.as_mut_ptr() as u64,
        dst_len: page.len() as u64,
        mip_level: 0,
        origin_x: x,
        origin_y: y,
        width: w,
        height: h,
        bytes_per_row,
        slice: 0,
        // `x/y/w/h` are a sub-rect of the full logical surface, which is what
        // `parse_surface_rect` clamped them against. The unix side resolves the
        // whole frame to this size before cropping, so the sub-rect lands where
        // the game expects and `bytes_per_row` above stays logical.
        source_width: full_w,
        source_height: full_h,
        // BGRA8 back buffer: a block row is a pixel row.
        block_height: 1,
    };
    let status = unix_call(&mut params);
    if status != 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "backbuffer LockRect: BlitTextureToBuffer failed status={status:#x} → INVALIDCALL"
        );
        return D3DERR_INVALIDCALL;
    }

    crate::page_box_pool::debug_assert_lock_memory(&page);
    let locked = D3DLOCKED_RECT {
        pitch: bytes_per_row.cast_signed(),
        bits: page.as_mut_ptr().cast::<c_void>(),
    };
    // SAFETY: `locked_rect` is non-null (checked by the caller before
    // entry) and per the D3D9 ABI points to a writable `D3DLOCKED_RECT`
    // slot owned by the caller; alignment is not assumed.
    unsafe { OutPtr::write_opt(locked_rect, locked) };
    inner.readback = Some(HeldPages::new(page, PageHolder::Surface));
    D3D_OK
}

/// Read the FULL implicit backbuffer texture into a fresh PE-heap page.
///
/// The page is held on `inner.readback`, returning `(width, height,
/// bytes_per_row)` or `None` on failure. Used by `GetDC` on the backbuffer (the
/// `LockRect` portrait path has its own sub-rect variant above). The page is
/// what the DC's DIB wraps, so it is sized and written at the surface format's
/// host-visible pitch, which is the stride GDI derives for a DIB of the same
/// width and bit count.
fn readback_full_backbuffer(inner: &mut SurfaceInner) -> Option<(u32, u32, u32)> {
    if inner.device_inner.is_null() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer GetDC: the surface has no owning device → INVALIDCALL");
        return None;
    }
    let w = inner.live_width();
    let h = inner.live_height();
    let tex_handle = inner.live_color_handle();
    let format = inner.live_format();
    let bytes_per_pixel =
        mtld3d_core::format::map_d3d_format(format).map_or(0, |mapping| mapping.bytes_per_pixel());
    let bytes_per_row = mtld3d_core::format::linear_row_pitch(w, bytes_per_pixel);
    let bytes = (bytes_per_row as usize).saturating_mul(h as usize);
    if tex_handle.is_null() || bytes == 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer GetDC: nothing to read back ({w}x{h}, format {format:#x}, \
             texture {:#x}) → INVALIDCALL", tex_handle.raw());
        return None;
    }
    let mut page = PageBox::new_uninit_in(crate::platform::lock_pages(), bytes);
    // SAFETY: `device_inner` is non-null (checked) and points to the live owning
    // device, which outlives its child surfaces per D3D9 lifetime rules.
    let device_inner = unsafe { &mut *inner.device_inner };
    if let Err(hr) = device_inner.flush_current_frame_blocking() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer GetDC: flushing the frame failed ({hr:#x}) → INVALIDCALL");
        return None;
    }
    let mut params = BlitTextureToBufferParams {
        planes: mtld3d_shared::mtl::ReadbackPlanes::Color,
        stencil_bytes_per_row: 0,
        stencil_offset: 0,
        record_handle: device_inner.record_handle(),
        device_handle: device_inner.device_handle(),
        tex_handle,
        dst_ptr: page.as_mut_ptr() as u64,
        dst_len: page.len() as u64,
        mip_level: 0,
        origin_x: 0,
        origin_y: 0,
        width: w,
        height: h,
        bytes_per_row,
        slice: 0,
        // Whole-surface read at its logical size; a scaled back buffer's
        // texture is smaller and gets resolved up to this first, so the DIB
        // this seeds is the size `GetDC` promised.
        source_width: w,
        source_height: h,
        // BGRA8 back buffer: a block row is a pixel row.
        block_height: 1,
    };
    let status = unix_call(&mut params);
    if status != 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer GetDC: BlitTextureToBuffer failed status={status:#x} → INVALIDCALL");
        return None;
    }
    inner.readback = Some(HeldPages::new(page, PageHolder::Surface));
    Some((w, h, bytes_per_row))
}

/// Push the back buffer's whole-surface snapshot page back into its colour texture.
///
/// The write half of [`readback_full_backbuffer`]. The DIB `GetDC` handed out
/// and the pointer a writable `LockRect` handed out both point into that page,
/// not the back buffer itself, so what was drawn or written lives only there
/// until it is copied back. The copy rides the frame's leading blit pass, so
/// it lands before the next draw (`GetDC` and the lock read the back buffer
/// back, which flushed everything before them).
///
/// A `render.scale` below 100% rasterizes the back buffer into a texture
/// smaller than the extent the DIB was handed out at, so the page cannot be
/// copied in as it stands. It goes through a scratch texture at its own extent
/// and a linear-filtered quad instead, the downscale counterpart of the
/// `MetalFX` resolve that seeded the page at `GetDC`.
fn backbuffer_page_upload(inner: &mut SurfaceInner) {
    let (width, height) = (inner.live_width(), inner.live_height());
    let color_handle = inner.live_color_handle().raw();
    let live_format = inner.live_format();
    let Some(mapping) = mtld3d_core::format::map_d3d_format(live_format) else {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer write-back: format {live_format:#x} has no mapping; the page is not \
             written back");
        return;
    };
    let format = mapping.metal_pixel_format();
    let bpp = mapping.bytes_per_pixel();
    if bpp == 0 || width == 0 || height == 0 || color_handle == 0 || inner.device_inner.is_null() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer write-back: nothing to write back into ({width}x{height}, {bpp} bytes \
             per pixel, texture {color_handle:#x}); the page is not written back");
        return;
    }
    // SAFETY: `device_inner` is non-null (checked above) and points to the live
    // owning device, which outlives its child surfaces.
    let scale = unsafe { (*inner.device_inner).scale_for_created_target(width, height, true) };
    let needed = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(bpp as usize);
    let Some(page) = inner.readback.as_ref() else {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer write-back: the snapshot page is gone; nothing is written back");
        return;
    };
    if page.len() < needed {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "back-buffer write-back: the snapshot page holds {} bytes, {needed} needed; the \
             page is not written back", page.len());
        return;
    }
    // Capture into frame-owned bytes before the caller can drop the page.
    // SAFETY: `inner.device_inner` is non-null (checked above) and points to
    // the live owning device, a different allocation from the page above.
    let device_inner = unsafe { &mut *inner.device_inner };
    if device_inner.has_ended() {
        return;
    }
    // SAFETY: the captured token moves directly into this frame's upload operation.
    let bytes = unsafe { device_inner.capture_frame_bytes(&page.as_slice()[..needed]) };
    // The snapshot page is tightly packed, so a row is exactly `width` pixels.
    let src_stride = width * bpp;
    if scale.is_identity() {
        device_inner.push_control(crate::device::UploadColorOp {
            color_handle,
            bytes,
            width,
            height,
            src_stride,
        });
        return;
    }
    let target = ResampledUpload {
        color_handle,
        format,
        logical: (width, height),
        texture: scale.size((width, height)),
        bytes_per_row: src_stride,
        msaa: inner.live_msaa_handle(),
        msaa_srgb: inner.live_msaa_srgb_handle(),
        sample_count: inner.live_multi_sample().sample_count,
    };
    device_inner.push_control(crate::device::UploadResampledOp { target, bytes });
}

/// `LockRect` for a system-memory offscreen surface.
///
/// Hand back a pointer into the persistent backing buffer (no GPU work). A
/// sub-rect offsets `bits`; `NULL` locks the whole surface. `pitch` is always
/// the full-surface stride.
fn systemmem_lock_rect(
    obj: &Direct3DSurface9,
    locked_rect: *mut D3DLOCKED_RECT,
    rect: *const c_void,
) -> i32 {
    let inner_ptr = obj.inner;
    // SAFETY: `inner_ptr` is the live `SurfaceInner` for this wrapper; access
    // is exclusive (D3D9 objects are single-threaded, or serialised by the
    // device `ApiLock` under `D3DCREATE_MULTITHREADED`), so the exclusive
    // borrow is sound.
    let inner = unsafe { &mut *inner_ptr };
    if inner.system_memory.is_none() {
        return D3DERR_INVALIDCALL;
    }
    // The caller reads what a queued `GetRenderTargetData` writes.
    inner.settle_readback();
    // Re-locking an already-mapped surface, or locking one while a `GetDC` is
    // outstanding on the resource, returns INVALIDCALL with the caller's
    // `D3DLOCKED_RECT` untouched — checked + committed before any out-param
    // write. For a cube-map face this consults the shared cube state, so a
    // `GetDC` on a sibling face also blocks (but a lock on a sibling does not).
    if let Err(hr) = inner.try_begin_lock() {
        return hr;
    }
    inner.expose_system_memory();
    let full_w = inner.standalone_width;
    // A lockable `NULL` render target has no format mapping: its CPU copy is a
    // linear one at `NULL_LOCK_BYTES_PER_PIXEL`, as `CreateRenderTarget` sized it.
    let fmt = if mtld3d_core::format::is_null_render_target(inner.standalone_format) {
        None
    } else {
        let Some(fmt) = mtld3d_core::format::map_d3d_format(inner.standalone_format) else {
            return D3DERR_INVALIDCALL;
        };
        Some(fmt)
    };
    // Standalone SYSTEMMEM/SCRATCH surfaces accept ANY lock rect and return
    // pBits at the RAW, unclamped origin `top*pitch + left*bpp` — the XP
    // accept-invalid behaviour. An out-of-bounds or negative rect yields a
    // pointer outside the allocation that the caller is not expected to
    // dereference; we compute it by wrapping integer arithmetic (no UB pointer
    // `add`, and no overflow on a 32-bit pointer for a far-off rect). A
    // NULL rect locks the whole surface (origin 0,0). (DEFAULT offscreen-plain
    // surfaces are texture-backed and validate strictly in `texture_lock_rect`.)
    // SAFETY: `rect` is the *const D3DRECT delivered by LockRect; null → None.
    let (left, top) = unsafe { ValueIn::<D3DRECT>::read_opt(rect) }
        .map_or((0, 0), |r| (r.x1 as isize, r.y1 as isize));
    // Block-compressed surfaces lock at block granularity: the pitch is the
    // bytes per row of blocks (`ceil(width/block_width) * block_bytes`) and a
    // sub-rect origin steps in whole blocks. Linear formats use the
    // bytes-per-pixel row stride, rounded up to a 4-byte boundary (D3D9 reports
    // a 4-byte-aligned pitch and the backing buffer is sized to match).
    let to_i = |v: u32| isize::try_from(v).unwrap_or(isize::MAX);
    let bpp = fmt.as_ref().map_or(
        mtld3d_core::format::NULL_LOCK_BYTES_PER_PIXEL,
        mtld3d_core::format::FormatMapping::bytes_per_pixel,
    );
    let format = inner.standalone_format;
    let (pitch, offset) = if let Some(fmt) = fmt.as_ref()
        && bpp == 0
    {
        let bw = fmt.block_width().max(1);
        let bh = fmt.block_height().max(1);
        let bb = fmt.block_bytes();
        let stored_pitch = full_w.div_ceil(bw).saturating_mul(bb);
        let pitch = mtld3d_core::format::lock_row_pitch(format, stored_pitch, bh);
        let offset = if mtld3d_core::format::locks_byte_per_texel(format) {
            // A byte per texel: row `top`, byte `left`.
            top.wrapping_mul(to_i(pitch)).wrapping_add(left)
        } else {
            // Origin steps in whole blocks: block row `top / bh`, block column `left / bw`.
            top.div_euclid(to_i(bh))
                .wrapping_mul(to_i(pitch))
                .wrapping_add(left.div_euclid(to_i(bw)).wrapping_mul(to_i(bb)))
        };
        (pitch, offset)
    } else {
        let pitch = mtld3d_core::format::linear_row_pitch(full_w, bpp);
        let offset = top
            .wrapping_mul(to_i(pitch))
            .wrapping_add(left.wrapping_mul(to_i(bpp)));
        (pitch, offset)
    };
    let Some(page) = inner.system_memory.as_ref() else {
        return D3DERR_INVALIDCALL;
    };
    // Integer pointer arithmetic: the raw offset may land outside the
    // allocation for an out-of-bounds rect, which is the documented
    // accept-invalid contract (the caller does not dereference it).
    crate::page_box_pool::debug_assert_lock_memory(page);
    let locked = D3DLOCKED_RECT {
        pitch: pitch.cast_signed(),
        bits: page
            .as_ptr()
            .cast_mut()
            .wrapping_offset(offset)
            .cast::<c_void>(),
    };
    // SAFETY: `locked_rect` is non-null (checked by the caller before entry)
    // and per the D3D9 ABI points to a writable `D3DLOCKED_RECT`; alignment is not assumed.
    unsafe { OutPtr::write_opt(locked_rect, locked) };
    D3D_OK
}

/// `LockRect` for a lockable standalone render target.
///
/// `CreateRenderTarget` with `Lockable == TRUE`: hand back a pointer into the
/// CPU staging buffer at the requested sub-rect, at the
/// [`mtld3d_core::format::linear_row_pitch`] stride the staging was allocated
/// at. `UnlockRect` later uploads it to the renderable colour texture
/// (`lockable_rt_upload`). A `NULL` rect locks the whole surface (origin 0,0).
/// Mirrors the systemmem accept-any-rect contract, pitch included: D3D9 leaves
/// the pitch to the driver, and one stride for every host-visible surface store
/// is what keeps the staging, the read-back, the upload and a `GetDC` DIB in
/// agreement.
///
/// Unless the lock is `D3DLOCK_DISCARD` (the app will overwrite every pixel),
/// the GPU colour texture is first read back into the staging so a read lock
/// (`D3DLOCK_READONLY`, or a default read/modify lock) observes the rendered /
/// blitted pixels rather than stale staging. The read-back reuses the same
/// `BlitTextureToBuffer` core as the backbuffer / `GetRenderTargetData` path.
fn lockable_rt_lock_rect(
    obj: &Direct3DSurface9,
    locked_rect: *mut D3DLOCKED_RECT,
    rect: *const c_void,
    flags: u32,
) -> i32 {
    let inner_ptr = obj.inner;
    // SAFETY: `inner_ptr` is the live `SurfaceInner` for this wrapper; access
    // is exclusive (D3D9 objects are single-threaded, or serialised by the
    // device `ApiLock` under `D3DCREATE_MULTITHREADED`), so the exclusive
    // borrow is sound.
    let inner = unsafe { &mut *inner_ptr };
    if inner.system_memory.is_none() {
        return D3DERR_INVALIDCALL;
    }
    let Some(fmt) = mtld3d_core::format::map_d3d_format(inner.standalone_format) else {
        return D3DERR_INVALIDCALL;
    };
    let bpp = fmt.bytes_per_pixel();
    if bpp == 0 {
        // Lockable RTs are uncompressed colour formats; a compressed format
        // never reaches here (CreateRenderTarget rejects it).
        return D3DERR_INVALIDCALL;
    }
    // Reject an existing mapping before any readback, without publishing a new lock.
    if let Err(hr) = inner.try_begin_lock() {
        return hr;
    }
    // A sub-rect origin steps in whole pixels: `top * pitch + left * bpp`.
    let pitch = mtld3d_core::format::linear_row_pitch(inner.standalone_width, bpp);
    // A read (or read/modify) lock sees the current GPU content: sync the colour
    // texture into the staging before handing back the pointer. `D3DLOCK_DISCARD`
    // skips it — the app will overwrite the whole surface. The read-back fills
    // the full surface (origin 0,0) so any sub-rect pointer derived below
    // indexes valid bytes.
    if flags & D3DLOCK_DISCARD == 0 && !lockable_rt_readback_fill(inner, bpp) {
        let _ = inner.try_end_lock();
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: `rect` is the *const D3DRECT delivered by LockRect; null → None.
    let (left, top) = unsafe { ValueIn::<D3DRECT>::read_opt(rect) }
        .map_or((0, 0), |r| (r.x1 as isize, r.y1 as isize));
    let to_i = |v: u32| isize::try_from(v).unwrap_or(isize::MAX);
    let offset = top
        .wrapping_mul(to_i(pitch))
        .wrapping_add(left.wrapping_mul(to_i(bpp)));
    let Some(page) = inner.system_memory.as_ref() else {
        let _ = inner.try_end_lock();
        return D3DERR_INVALIDCALL;
    };
    inner.lock_flags = flags;
    // Integer pointer arithmetic: an out-of-bounds rect lands outside the
    // allocation (accept-invalid; the caller does not dereference it).
    crate::page_box_pool::debug_assert_lock_memory(page);
    let locked = D3DLOCKED_RECT {
        pitch: pitch.cast_signed(),
        bits: page
            .as_ptr()
            .cast_mut()
            .wrapping_offset(offset)
            .cast::<c_void>(),
    };
    // SAFETY: `locked_rect` is non-null (checked by the caller before entry)
    // and per the D3D9 ABI points to a writable `D3DLOCKED_RECT`; alignment is not assumed.
    unsafe { OutPtr::write_opt(locked_rect, locked) };
    D3D_OK
}

/// Bring a lockable render target's CPU staging up to date with its colour texture.
///
/// The entry point for a caller that has no byte size of its own to pass:
/// resolves the format's bytes per pixel and defers to
/// [`lockable_rt_readback_fill`], rejecting a format with no CPU byte size.
fn refresh_lockable_rt_staging(inner: &SurfaceInner) -> bool {
    let bpp = mtld3d_core::format::map_d3d_format(inner.standalone_format)
        .map_or(0, |f| f.bytes_per_pixel());
    lockable_rt_readback_fill(inner, bpp)
}

/// Read the lockable render target's colour `MTLTexture` back into its CPU staging buffer.
///
/// The read-half of a non-discard `LockRect`. Flushes the in-progress frame so
/// the latest draws / `StretchRect` land in the texture, then blits the full
/// surface into the staging at its own row pitch, via the same
/// `BlitTextureToBuffer` core the backbuffer / `GetRenderTargetData` path
/// uses. Marks the texture
/// read-back BEFORE the flush so the store-action rules treat the rendered
/// content as live. A failed blit rejects the mapping; staging may contain
/// only part of the requested pixels.
fn lockable_rt_readback_fill(inner: &SurfaceInner, bpp: u32) -> bool {
    let (width, height) = (inner.standalone_width, inner.standalone_height);
    let tex_handle = inner.live_color_handle();
    if bpp == 0 || width == 0 || height == 0 || tex_handle.is_null() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "lockable RT read-back skipped: bpp={bpp} extent={width}x{height} color_handle={:#x} (readback failed)",
            tex_handle.raw()
        );
        return false;
    }
    let bytes_per_row = mtld3d_core::format::linear_row_pitch(width, bpp);
    let needed = (bytes_per_row as usize).saturating_mul(height as usize);
    if needed == 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "lockable RT read-back skipped: zero byte size for {width}x{height} at {bpp} bpp (readback failed)"
        );
        return false;
    }
    let device_ptr = inner.device_inner;
    if device_ptr.is_null() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "lockable RT read-back skipped: surface has no owning device (readback failed)"
        );
        return false;
    }
    // Borrow the staging (the blit destination) and the device separately;
    // `device_inner` is a distinct allocation from the `system_memory` PageBox,
    // so the two raw-pointer derefs never overlap.
    let Some(page) = inner.system_memory.as_ref() else {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "lockable RT read-back skipped: surface carries no CPU staging buffer"
        );
        return false;
    };
    if page.len() < needed {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "lockable RT read-back skipped: staging {} bytes, {needed} needed for {width}x{height} at {bpp} bpp (readback failed)",
            page.len()
        );
        return false;
    }
    let dst_ptr = page.as_ptr() as u64;
    let dst_len = page.len() as u64;
    // SAFETY: `device_ptr` was stamped at `Self::new` from a live `DeviceInner`;
    // non-null here, and the device outlives all its child resources per D3D9
    // lifetime rules. It is a different allocation from `page` above.
    let device_inner = unsafe { &mut *device_ptr };
    // This blit reads the RT right after the flush. Mark it read-back BEFORE
    // the flush so the store-action rules treat it as live and never discard
    // its colour store.
    device_inner.push_control(crate::device::NoteColorReadOp { src: tex_handle });
    if device_inner.flush_current_frame_blocking().is_err() {
        return false;
    }
    let mut params = BlitTextureToBufferParams {
        planes: mtld3d_shared::mtl::ReadbackPlanes::Color,
        stencil_bytes_per_row: 0,
        stencil_offset: 0,
        record_handle: device_inner.record_handle(),
        device_handle: device_inner.device_handle(),
        tex_handle,
        dst_ptr,
        dst_len,
        mip_level: 0,
        origin_x: 0,
        origin_y: 0,
        width,
        height,
        bytes_per_row,
        slice: 0,
        // Whole-surface read, in the extent D3D9 reports. A lockable render
        // target at the back-buffer size is rasterized at `render.scale`, so
        // the unix side resolves the level up to this extent before the copy;
        // at any other size the two already agree and the resolve is skipped.
        source_width: width,
        source_height: height,
        // A lockable render target has a non-zero `bpp`, so its format is
        // uncompressed and a block row is a pixel row.
        block_height: 1,
    };
    let status = unix_call(&mut params);
    if status != 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "lockable RT LockRect read-back: BlitTextureToBuffer failed status={status:#x} (readback failed)"
        );
        return false;
    }
    true
}

/// `UnlockRect` and `ReleaseDC` upload for a lockable standalone render target.
///
/// Push the CPU staging buffer up to the renderable colour `MTLTexture` so a
/// subsequent `StretchRect` / sample observes the just-written pixels. The
/// staging rows are *copied* into the frame's capture at the staging's own row
/// pitch, so the surface's `PageBox` is never aliased across the API/encoder
/// boundary.
///
/// The write goes out as a whole-surface colour region update, the op an
/// `UpdateSurface` into a render target sends, so it lands in application
/// order: after a draw earlier in the frame and under a draw after it, which a
/// `D3DLOCK_DISCARD` lock, reading nothing back first, does not otherwise
/// separate. The staging is laid out at the extent D3D9 reports and the colour
/// texture at `render.scale` of it; the region update copies the rows as they
/// are at the identity and resamples them through a scratch of the surface's
/// own otherwise.
fn lockable_rt_upload(inner: &mut SurfaceInner) {
    let Some(fmt) = mtld3d_core::format::map_d3d_format(inner.standalone_format) else {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "lockable RT staging upload skipped: unmapped surface format {:#x} (colour texture left as-is)",
            inner.standalone_format
        );
        return;
    };
    let bpp = fmt.bytes_per_pixel();
    let (width, height) = (inner.standalone_width, inner.standalone_height);
    let color_handle = inner.live_color_handle().raw();
    if bpp == 0 || width == 0 || height == 0 || color_handle == 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "lockable RT staging upload skipped: bpp={bpp} extent={width}x{height} color_handle={color_handle:#x} (colour texture left as-is)"
        );
        return;
    }
    let Some(page) = inner.system_memory.as_ref() else {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "lockable RT staging upload skipped: surface carries no CPU staging buffer"
        );
        return;
    };
    let pitch = mtld3d_core::format::linear_row_pitch(width, bpp);
    let needed = (pitch as usize).saturating_mul(height as usize);
    if page.len() < needed {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "lockable RT staging upload skipped: staging {} bytes, {needed} needed for {width}x{height} at {bpp} bpp (colour texture left as-is)",
            page.len()
        );
        return;
    }
    // Capture into the frame arena before the application can rewrite staging.
    if inner.device_inner.is_null() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "lockable RT staging upload skipped: surface has no owning device (colour texture left as-is)"
        );
        return;
    }
    let scale = inner.live_render_scale();
    // SAFETY: `inner.device_inner` was stamped at `Self::new` from a live
    // `DeviceInner`; non-null here, and the device outlives all its child
    // resources per D3D9 lifetime rules. It is a different allocation from the
    // surface, so the borrows below never overlap.
    let device_inner = unsafe { &mut *inner.device_inner };
    if device_inner.has_ended() {
        return;
    }
    // SAFETY: the captured token moves directly into this frame's upload operation.
    let bytes = unsafe { device_inner.capture_frame_bytes(&page.as_slice()[..needed]) };
    // A lockable render target is never multisampled (`CreateRenderTarget`
    // refuses the pair), so the region update has no companion to resolve.
    device_inner.push_control(crate::device::UpdateColorRegionOp {
        kind: StretchKind::Backbuffer(inner.live_color_handle()),
        target: ColorRegionUpdate {
            level: 0,
            format: fmt.metal_pixel_format(),
            origin: (0, 0),
            extent: (width, height),
            logical: (width, height),
            texture: TargetExtent::whole(scale, (width, height)).texture(),
            scale,
            bytes_per_row: pitch,
        },
        bytes,
    });
}

/// Parse a `RECT*` pointer passed to `LockRect` and clamp it against `(full_w, full_h)`.
///
/// `NULL` means "full surface". Returns `(x, y, w, h)` with
/// `w == 0 || h == 0` indicating a zero-area (empty) rect the caller should
/// treat as `INVALIDCALL`.
fn parse_surface_rect(rect: *const c_void, full_w: u32, full_h: u32) -> (u32, u32, u32, u32) {
    // SAFETY: vtable in-param; `rect` is *const D3DRECT per ABI.
    let Some(r) = (unsafe { ValueIn::<D3DRECT>::read_opt(rect) }) else {
        return (0, 0, full_w, full_h);
    };
    let x1 = r.x1.max(0).cast_unsigned();
    let y1 = r.y1.max(0).cast_unsigned();
    let x2 = r.x2.max(0).cast_unsigned();
    let y2 = r.y2.max(0).cast_unsigned();
    let x = x1.min(full_w);
    let y = y1.min(full_h);
    let right = x2.min(full_w);
    let bottom = y2.min(full_h);
    if right <= x || bottom <= y {
        return (0, 0, 0, 0);
    }
    (x, y, right - x, bottom - y)
}

/// Per-format GDI mapping for `GetDC`.
///
/// The DIB bit count and, for 16-bit `BI_BITFIELDS` formats, the R/G/B channel
/// masks. `None` for formats D3D9 does not expose a GDI DC for (those reject
/// `GetDC` with `INVALIDCALL`).
const fn dc_format_info(d3d_format: u32) -> Option<(u16, Option<[u32; 3]>)> {
    match d3d_format {
        D3DFMT_A8R8G8B8 | D3DFMT_X8R8G8B8 => Some((32, None)),
        // No colour format mapping backs R8G8B8, so no surface can be
        // created in it and nothing reaches this arm yet.
        D3DFMT_R8G8B8 => Some((24, None)),
        D3DFMT_R5G6B5 => Some((16, Some([0x0000_f800, 0x0000_07e0, 0x0000_001f]))),
        // X1R5G5B5 and A1R5G5B5 share the GDI 5-5-5 mask set; the alpha /
        // padding bit is not represented in the DIB masks.
        D3DFMT_X1R5G5B5 | D3DFMT_A1R5G5B5 => {
            Some((16, Some([0x0000_7c00, 0x0000_03e0, 0x0000_001f])))
        }
        _ => None,
    }
}

/// Pixel store + geometry a `GetDC` reads/writes.
///
/// The surface's CPU pixels, its row pitch, and its dimensions. Resolved from
/// the system-memory backing (offscreen-plain + cube-face shells) or from a
/// parent texture's per-level staging, whether the surface reaches that texture
/// through `GetSurfaceLevel` or owns it (a `D3DPOOL_DEFAULT` offscreen plain).
struct SurfacePixels {
    bits: *mut u8,
    width: u32,
    height: u32,
    src_pitch: usize,
    d3d_format: u32,
}

/// The row stride GDI steps this surface's DIB by, in bytes.
///
/// `width * bytes per pixel` rounded up to a dword, taken from the DIB bit
/// count the format maps to rather than from the store's own pitch: that is
/// the rounding GDI computes for a DIB of this width and bit count, and it
/// rejects any pitch below it. `None` for a format with no GDI mapping.
fn dc_dib_pitch(px: &SurfacePixels) -> Option<u32> {
    let (bit_count, _masks) = dc_format_info(px.d3d_format)?;
    Some(mtld3d_core::format::linear_row_pitch(
        px.width,
        u32::from(bit_count / 8),
    ))
}

impl SurfaceInner {
    /// True for the implicit backbuffer surface only when it is lockable.
    ///
    /// That is, when the backbuffer was created/Reset with
    /// `D3DPRESENTFLAG_LOCKABLE_BACKBUFFER`. It is the gate both CPU readers
    /// of the backbuffer take: `GetDC` is rejected without it, and so is a
    /// `LockRect` asking for anything but `D3DLOCK_READONLY`.
    fn is_lockable_backbuffer(&self) -> bool {
        matches!(self.implicit_kind, ImplicitKind::Backbuffer(_))
            && !self.device_inner.is_null()
            // SAFETY: `device_inner` is non-null (checked) and points to the live
            // owning device, which outlives its child surfaces.
            && (unsafe { (*self.device_inner).present_params() }.flags
                & D3DPRESENTFLAG_LOCKABLE_BACKBUFFER)
                != 0
    }

    /// Zero a system-memory surface's backing at its first exposure.
    ///
    /// A no-op once the backing has been exposed or written whole, and for
    /// every surface without system memory (see
    /// [`SurfaceFlags::SYSTEM_MEMORY_UNWRITTEN`]).
    fn expose_system_memory(&mut self) {
        if !self.flags.contains(SurfaceFlags::SYSTEM_MEMORY_UNWRITTEN) {
            return;
        }
        self.flags.remove(SurfaceFlags::SYSTEM_MEMORY_UNWRITTEN);
        if let Some(page) = self.system_memory.as_mut() {
            page.unshared()
                .expect("pages are first shared by a readback, which exposes them")
                .zero_logical();
        }
    }

    /// True for a lockable standalone render target.
    ///
    /// `CreateRenderTarget` with `Lockable == TRUE`: a standalone colour
    /// surface that also carries CPU staging, so its pixels live in two
    /// places. Every CPU read of it has to refresh the staging from the
    /// colour texture first and every CPU write has to be pushed back.
    /// Mirrors the dispatch in [`surface_lock_rect`]: the implicit backbuffer
    /// keeps no staging, so it never lands here.
    fn is_lockable_render_target(&self) -> bool {
        self.parent_texture.is_null()
            && self.system_memory.is_some()
            && !self.live_color_handle().is_null()
    }

    /// Resolve the CPU pixel store this surface exposes through `GetDC`.
    ///
    /// `None` for a surface kind with no host-readable pixels (a GPU-only
    /// render target / depth-stencil / backbuffer).
    fn dc_pixels(&self) -> Option<SurfacePixels> {
        if self.system_memory.is_some() {
            let format = self.standalone_format;
            let bpp = mtld3d_core::format::map_d3d_format(format)?.bytes_per_pixel();
            if bpp == 0 {
                // Block-compressed surfaces have no GDI representation.
                return None;
            }
            let width = self.standalone_width;
            let height = self.standalone_height;
            // The backing buffer pitch matches the DIB's `bmWidthBytes`, which
            // GDI derives from the same rounding.
            let src_pitch = mtld3d_core::format::linear_row_pitch(width, bpp) as usize;
            // SAFETY: `system_memory` is `Some` (checked above); the `PageBox`
            // pointer stays valid for the surface's lifetime and is only read
            // through this borrow, and access is exclusive: D3D9 objects are
            // single-threaded, or serialised by the device `ApiLock` under
            // `D3DCREATE_MULTITHREADED`.
            let bits = self
                .system_memory
                .as_ref()
                .map_or(core::ptr::null_mut(), |p| p.as_ptr().cast_mut());
            return Some(SurfacePixels {
                bits,
                width,
                height,
                src_pitch,
                d3d_format: format,
            });
        }
        // The implicit backbuffer is a GPU-only colour surface with no
        // persistent CPU store. `surface_get_dc` performs a full read-back into
        // `self.readback` immediately before this call, so a held DC reads the
        // backbuffer's current pixels (BGRA8, matching the X8R8G8B8 DIB order).
        if matches!(self.implicit_kind, ImplicitKind::Backbuffer(_)) {
            let page = self.readback.as_ref()?;
            let format = self.live_format();
            let fmt = mtld3d_core::format::map_d3d_format(format)?;
            if fmt.bytes_per_pixel() == 0 {
                return None;
            }
            let width = self.live_width();
            return Some(SurfacePixels {
                bits: page.as_ptr().cast_mut(),
                width,
                height: self.live_height(),
                // The pitch `readback_full_backbuffer` sized and wrote the page
                // at, which is also the DIB's `bmWidthBytes`.
                src_pitch: mtld3d_core::format::linear_row_pitch(width, fmt.bytes_per_pixel())
                    as usize,
                d3d_format: format,
            });
        }
        if self.parent_texture.is_null() {
            return None;
        }
        // A texture-backed surface: the pixels live in the parent texture's
        // per-level CPU staging. That covers a sub-surface from
        // `GetSurfaceLevel` (a `D3DPOOL_MANAGED` texture keeps a permanent
        // staging copy, which is what `GetDC` exposes) and a `D3DPOOL_DEFAULT`
        // offscreen plain, whose single-level texture the surface owns and
        // whose staging is likewise never released.
        // SAFETY: `parent_texture` is non-null (checked above) and points to a
        // live `Direct3DTexture9` whose refcount keeps it alive for as long as
        // this surface is live.
        let tex = unsafe { &*self.parent_texture };
        let level = self.mip_level as usize;
        let ti = tex.inner();
        let (bits, row_pitch, _slice_pitch) = if self.cube_face == u32::MAX {
            ti.lock_box(level)?
        } else {
            ti.cube_lock_box(self.cube_face, level)?
        };
        // Every released level of every texture aliases one placeholder page,
        // so a DIB over it reads that page and its writes reach every other
        // released level. `GetDC` re-materialises the level before it resolves
        // the store, and `ReleaseDC` maps the level the `GetDC` held.
        debug_assert!(
            !crate::texture::is_dropped_staging_page(bits),
            "a device context resolved the shared dropped-staging page as its pixel store"
        );
        Some(SurfacePixels {
            bits,
            width: ti.mip_width(level),
            height: ti.mip_height(level),
            src_pitch: usize::try_from(row_pitch).unwrap_or(0),
            d3d_format: tex.d3d_format(),
        })
    }
}

/// Re-materialise a texture subresource's pixels before a device context maps them.
///
/// Two conditions leave a `D3DPOOL_DEFAULT` subresource's pixels on the GPU
/// alone: a `StretchRect` blit or a `ColorFill` claimed it for the GPU and never
/// touched its staging, or the staging went once its upload retired and its slot
/// now points at the page every released level shares. A DC reads the pixels and
/// keeps what GDI draws into them, so it takes the same GPU reads a `LockRect` of
/// the subresource takes. An offscreen plain reaches its level through the
/// texture it owns and takes them the same way: a `StretchRect` or a `ColorFill`
/// claims it exactly as it claims any other texture level. Only the claim half
/// reaches a cube face, which keeps its staging for the texture's life. What
/// GDI draws must not reach an upload an earlier draw still reads, so staging
/// such an upload holds is renamed before the DIB is built over it.
fn refill_dc_texture_level(inner: &SurfaceInner) -> bool {
    if inner.parent_texture.is_null() {
        return true;
    }
    // A 2D level surface carries no face; its texture keeps one staging
    // allocation per level, which the mask indexes as face zero.
    let face = if inner.cube_face == u32::MAX {
        0
    } else {
        inner.cube_face
    };
    // SAFETY: `parent_texture` is non-null (checked above) and points to a live
    // `Direct3DTexture9` whose refcount keeps it alive for as long as this
    // surface is live; it is a distinct allocation from the surface inner.
    let texture = unsafe { (*inner.parent_texture).inner_mut() };
    texture.prepare_subresource_for_dc(face, inner.mip_level as usize)
}

/// Hold a texture level's staging for as long as a device context maps it.
///
/// The DIB aliases the level's staging pages directly and `ReleaseDC` keeps
/// what GDI drew in them, so an upload that retires while the DC is open must
/// not release the level: the DIB would alias a page nothing owns and the
/// drawing would reach the GPU nowhere. It pairs with
/// [`refill_dc_texture_level`] and skips the level classes that never release
/// their staging in the first place.
fn pin_dc_texture_level(inner: &SurfaceInner, open: bool) {
    if inner.parent_texture.is_null()
        || inner.flags.contains(SurfaceFlags::OWNS_PARENT_TEXTURE)
        || inner.cube_face != u32::MAX
    {
        return;
    }
    // SAFETY: `parent_texture` is non-null (checked above) and points to a live
    // `Direct3DTexture9` whose refcount keeps it alive for as long as this
    // surface is live; it is a distinct allocation from the surface inner.
    let texture = unsafe { (*inner.parent_texture).inner_mut() };
    texture.set_level_dc_open(inner.mip_level as usize, open);
}

extern "system" fn surface_get_dc(this: *mut c_void, hdc: *mut *mut c_void) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::GetDc);
    if hdc.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: vtable thunk; `this` is *mut Direct3DSurface9 per IDirect3DSurface9 ABI.
    let Some(obj) = (unsafe { InPtrMut::<Direct3DSurface9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    // A surface is either mapped or holds a DC, never both. A surface whose
    // `LockRect` delegates to a backing texture records the lock there, out of
    // reach of the resource-wide map count read below, so the delegated state
    // is consulted first. Ahead of every other reject for the same reason they
    // are: a failed `GetDC` leaves the caller's out-`HDC` slot untouched.
    if obj.is_locked() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "IDirect3DSurface9::GetDC while a LockRect on the surface is outstanding → INVALIDCALL");
        return D3DERR_INVALIDCALL;
    }
    let inner_ptr = obj.inner;
    // SAFETY: `inner_ptr` is the live `SurfaceInner` for this wrapper; access
    // is exclusive (D3D9 objects are single-threaded, or serialised by the
    // device `ApiLock` under `D3DCREATE_MULTITHREADED`), so the exclusive
    // borrow is sound.
    let inner = unsafe { &mut *inner_ptr };
    // The DC shows what a queued `GetRenderTargetData` writes.
    inner.settle_readback();

    // A failed `GetDC` must leave the caller's out-`HDC` slot untouched, so
    // every reject below returns before writing through `hdc`.
    // `GetDC` is INVALIDCALL while any lock OR a DC is outstanding on the
    // resource (`map_count != 0`). A texture shell's own lock is recorded on the
    // parent, per sub-resource, so the whole texture is consulted: a lock on any
    // sibling level or face blocks the call too.
    if !inner.state_owner_texture.is_null() {
        // SAFETY: the shell holds a reference on its live parent texture.
        let texture = unsafe { &*inner.state_owner_texture };
        if texture.inner().any_subresource_locked() {
            mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                "IDirect3DSurface9::GetDC while a LockRect on the texture is outstanding → INVALIDCALL");
            return D3DERR_INVALIDCALL;
        }
    }
    // SAFETY: `dc_lock_ptr` returns the live resource-wide state; read-only here.
    if (unsafe { &*inner.dc_lock_ptr() }).map_count != 0 {
        return D3DERR_INVALIDCALL;
    }
    // Before the read-backs below, which would only be thrown away.
    if !crate::platform::surface_dcs() {
        return D3DERR_INVALIDCALL;
    }
    // A LOCKABLE implicit backbuffer is GPU-only: snapshot it via a full
    // read-back into `readback` so `dc_pixels` (and the DIB it seeds) have host
    // pixels. A NON-lockable backbuffer rejects GetDC: the
    // `is_lockable_backbuffer` guard is false, so we skip the read-back and fall
    // through to `dc_pixels` → None → INVALIDCALL with the out-HDC left untouched.
    if inner.is_lockable_backbuffer() && readback_full_backbuffer(inner).is_none() {
        return D3DERR_INVALIDCALL;
    }
    // A lockable standalone render target keeps its pixels in the colour
    // texture the GPU writes and hands the DC a DIB over its CPU staging, so
    // the staging has to be refreshed from the texture first. Otherwise a
    // `ColorFill`, a draw or a `StretchRect` into the surface is invisible to
    // the DC, exactly as it would be to a `LockRect` that skipped the same
    // read-back.
    if inner.is_lockable_render_target() && !refresh_lockable_rt_staging(inner) {
        return D3DERR_INVALIDCALL;
    }
    if !refill_dc_texture_level(inner) {
        return D3DERR_INVALIDCALL;
    }
    inner.expose_system_memory();
    let Some(px) = inner.dc_pixels() else {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "IDirect3DSurface9::GetDC on a surface with no host pixel store → INVALIDCALL");
        return D3DERR_INVALIDCALL;
    };
    // Reject a format with no GDI mapping; the DIB layout itself is derived
    // from `format` by the kernel.
    let Some(dib_pitch) = dc_dib_pitch(&px) else {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "IDirect3DSurface9::GetDC: format has no GDI mapping → INVALIDCALL");
        return D3DERR_INVALIDCALL;
    };
    // The DC reads the surface pixels, so there must be a live store.
    if px.bits.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // Every store a surface resolves is sized and strided by
    // `linear_row_pitch`, the rounding GDI derives the DIB stride from, so the
    // store's own pitch is the DIB's and the DIB aliases it directly. GDI
    // rejects a pitch below the DIB stride outright, so a store that ever came
    // in tighter would have to be copied through a page of its own.
    debug_assert!(
        px.src_pitch >= dib_pitch as usize,
        "a device context resolved a pixel store tighter than its DIB stride"
    );
    let Ok(pitch) = u32::try_from(px.src_pitch) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: `px.bits` is the non-null store `dc_pixels` resolved, `height`
    // rows of `pitch` bytes; the surface owns it, and the pin below keeps a
    // texture level's staging until the DC is destroyed.
    let Some(dc) = (unsafe {
        crate::platform::create_surface_dc(&SurfaceDcSource {
            memory: px.bits,
            format: px.d3d_format,
            width: px.width,
            height: px.height,
            pitch,
        })
    }) else {
        return D3DERR_INVALIDCALL;
    };

    // The DC now maps the level, so nothing may release the staging under it
    // until `ReleaseDC` drops the pin.
    pin_dc_texture_level(inner, true);
    // SAFETY: `dc_lock_ptr` returns the live resource-wide state; the prior
    // immutable borrow above ended, so this exclusive deref does not alias it.
    let dc_lock = unsafe { &mut *inner.dc_lock_ptr() };
    dc_lock.held_dc = dc;
    dc_lock.dc_in_use = true;
    dc_lock.holder = (inner.cube_face, inner.mip_level);
    // A `GetDC` counts toward the resource map count (per D3D9), so a
    // subsequent `GetDC`/`LockRect` on any face is rejected until `ReleaseDC`.
    dc_lock.map_count += 1;
    // Written only on success; `hdc` is non-null (checked above).
    crate::write_out(hdc, dc.handle());
    D3D_OK
}

extern "system" fn surface_release_dc(this: *mut c_void, hdc: *mut c_void) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DSurface9>(this);
    let _timer = surf_timer(this, SurfaceSubCategory::ReleaseDc);
    // SAFETY: vtable thunk; `this` is *mut Direct3DSurface9 per IDirect3DSurface9 ABI.
    let Some(obj) = (unsafe { InPtrMut::<Direct3DSurface9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let inner_ptr = obj.inner;
    // SAFETY: `inner_ptr` is the live `SurfaceInner` for this wrapper; access
    // is exclusive (D3D9 objects are single-threaded, or serialised by the
    // device `ApiLock` under `D3DCREATE_MULTITHREADED`), so the exclusive
    // borrow is sound.
    let inner = unsafe { &mut *inner_ptr };

    // A `ReleaseDC` is valid only while a `GetDC` is outstanding, only for
    // the exact `HDC` that `GetDC` returned, and only on the subresource that
    // took it: the state is resource-wide, but a DC belongs to one level of one
    // face. A second (stale) `ReleaseDC` of the same now-deleted DC, or one
    // through a sibling's surface, is INVALIDCALL. Snapshot the state, then
    // release the borrow so the immutable `dc_pixels` read below does not
    // alias it.
    let held = {
        let subresource = (inner.cube_face, inner.mip_level);
        // SAFETY: `dc_lock_ptr` returns the live resource-wide state.
        let dc_lock = unsafe { &mut *inner.dc_lock_ptr() };
        if !dc_lock.dc_in_use || hdc != dc_lock.held_dc.handle() || dc_lock.holder != subresource {
            return D3DERR_INVALIDCALL;
        }
        dc_lock.held_dc
    };

    // A GetDC/ReleaseDC cycle records a source dirty rect (the app may have
    // drawn into the DC): a subsequent UpdateTexture from this surface's parent
    // texture must re-copy it, and the next bind must re-upload the level so a
    // draw samples what GDI drew rather than the pixels the texture was last
    // uploaded with.
    let parent_tex = inner.parent_texture;
    let level = inner.mip_level as usize;
    if !parent_tex.is_null() {
        // SAFETY: `parent_tex` is a live `Direct3DTexture9` (its refcount keeps
        // it alive while this surface is live); distinct from the surface inner.
        let texture = unsafe { (*parent_tex).inner_mut() };
        if inner.cube_face == u32::MAX {
            texture.mark_update_dirty(level, None);
            texture.mark_mip_dirty(level);
        } else {
            texture.mark_cube_surface_dirty(inner.cube_face, level);
        }
        // `flush_dirty_mips` runs at bind time, and bindings are only re-walked
        // while the snapshot is dirty: without this an otherwise-clean draw
        // after a `ReleaseDC` would never dispatch the upload just scheduled.
        // Mirrors the tail of a texture's `UnlockRect`.
        if !inner.device_inner.is_null() {
            // SAFETY: `device_inner` was stamped at `Self::new` from a live
            // `DeviceInner`, which outlives every surface it owns, and is a
            // distinct allocation from the texture borrowed above.
            let dev = unsafe { &mut *inner.device_inner };
            dev.mark_snapshot_dirty_all();
            crate::texture::publish_gpu_drawn_write(texture, dev);
        }
    }
    crate::platform::destroy_surface_dc(held);
    // The DC's DIB aliased a lockable render target's CPU staging, so whatever
    // GDI drew is in the staging alone: push it to the colour texture the way
    // `UnlockRect` does, or the next read-back overwrites it with the pixels
    // the GPU still holds.
    if inner.is_lockable_render_target() {
        lockable_rt_upload(inner);
    }
    // The back buffer's DC wraps the read-back snapshot page rather than any
    // persistent store, so GDI's drawing exists only there: push it back into
    // the back buffer before the page is dropped just below.
    if inner.is_lockable_backbuffer() {
        backbuffer_page_upload(inner);
    }
    // A backbuffer GetDC stashed a full read-back snapshot in `readback`; drop it
    // now the DC is gone (the LockRect path reuses the same slot). No-op for
    // every other surface kind (their `readback` is already None here).
    inner.readback = None;
    // Nothing maps the level any more, so the upload the dirty mark above
    // schedules may release its staging again once it has carried GDI's rows.
    pin_dc_texture_level(inner, false);
    // SAFETY: `dc_lock_ptr` returns the live resource-wide state; the prior
    // borrows ended, so this exclusive deref does not alias them.
    let dc_lock = unsafe { &mut *inner.dc_lock_ptr() };
    dc_lock.held_dc = SurfaceDc::NULL;
    dc_lock.dc_in_use = false;
    // The DC's contribution to the resource map count is released; no face can
    // be mapped while a DC is held, so the count returns to zero.
    dc_lock.map_count = dc_lock.map_count.saturating_sub(1);
    D3D_OK
}
