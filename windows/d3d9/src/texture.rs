use core::ffi::c_void;
use std::sync::{
    Arc,
    atomic::{AtomicPtr, Ordering},
};

use mtld3d_core::{
    api_lock::{ApiGuard, ApiLock},
    device_refs::RefHolder,
    dirty_rect::{DirtyRect, clip_copy_region},
    encoder_data::{ColorRegionUpdate, StretchKind},
    format::block_row_pitch,
    ids::TextureId,
    level_authority::{LevelAuthorityMask, WritePlan},
    page_box::{PageBox, PageBoxRead},
    page_box_pool::StagingTake,
    pixel_convert,
    render_scale::{RenderScale, TargetExtent},
    staging_coverage::StagingCoverage,
    texture_flags::TextureFlags,
    texture_staging::{
        LockAction, MipShape, PreserveKind, ReleasedLevelFill, StagingWrite, decide_lock_action,
        decide_staging_write, drawn_on_gpu, first_upload_carries_level, gpu_copy_holds_pixels,
        honoured_lock_flags, is_in_flight, new_levels_owe_upload, staging_droppable_class,
        staging_lazy_class,
    },
};
use mtld3d_shared::{
    BlitTextureToBufferParams, InPtr, InPtrMut, MetalHandle, OutPtr, ValueIn,
    mtl::{PixelFormat, Swizzle, TextureUsage},
    mtl_handle::{MTLDeviceKind, MTLTextureKind},
};
use mtld3d_types::{
    D3DBOX, D3DFMT_A8R8G8B8, D3DFMT_NV12, D3DFMT_UYVY, D3DFMT_YUY2, D3DFMT_YV12, D3DLOCK_DISCARD,
    D3DLOCK_KNOWN_BITS, D3DLOCK_NO_DIRTY_UPDATE, D3DLOCK_NOOVERWRITE, D3DLOCK_READONLY,
    D3DLOCKED_BOX, D3DLOCKED_RECT, D3DPOOL_DEFAULT, D3DPOOL_MANAGED, D3DRECT, D3DRTYPE_CUBETEXTURE,
    D3DRTYPE_SURFACE, D3DRTYPE_TEXTURE, D3DRTYPE_VOLUME, D3DRTYPE_VOLUMETEXTURE, D3DSURFACE_DESC,
    D3DTEXF_LINEAR, D3DTEXF_NONE, D3DUSAGE_AUTOGENMIPMAP, D3DUSAGE_DYNAMIC, D3DVOLUME_DESC, Guid,
    IDirect3DCubeTexture9Vtbl, IDirect3DTexture9Vtbl, IDirect3DVolume9Vtbl,
    IDirect3DVolumeTexture9Vtbl, IID_IDIRECT3DBASETEXTURE9, IID_IDIRECT3DCUBETEXTURE9,
    IID_IDIRECT3DRESOURCE9, IID_IDIRECT3DTEXTURE9, IID_IDIRECT3DVOLUME9,
    IID_IDIRECT3DVOLUMETEXTURE9, IID_IUNKNOWN,
};

use super::{
    D3D_OK, D3DERR_INVALIDCALL, E_NOINTERFACE,
    com_ref::{ComChild, ComUnknown},
    device::{DeviceInner, QueuedReadback, SnapshotDirty},
    encoder::{TextureInfo, TextureUploadJob},
    null_out,
    private_data::PrivateDataStore,
    surface::{DcLockState, Direct3DSurface9},
    unix_call::unix_call,
};

/// Sub-target for texture-lifecycle probes.
///
/// Covers the Lock/Unlock dirty-flag set, bind-time `flush_dirty_mips`, and the
/// `EvictManagedResources` action. Mirrors `device.rs::TEX_TRACE_TARGET`; both
/// files key the same `RUST_LOG=mtld3d::d3d9::tex=trace` switch.
const TEX_TRACE_TARGET: &str = "mtld3d::d3d9::tex";

/// The word the lock-rename trace line uses for a [`PreserveKind`].
const fn preserve_label(preserve: PreserveKind) -> &'static str {
    match preserve {
        PreserveKind::None => "none",
        PreserveKind::Cpu => "cpu",
    }
}

/// Cube-map face count; `D3DCUBEMAP_FACE_*` are `0..=5`.
pub const CUBE_FACE_COUNT: u32 = 6;

static DIRECT3D_TEXTURE9_VTBL: IDirect3DTexture9Vtbl = IDirect3DTexture9Vtbl {
    query_interface: texture_query_interface,
    add_ref: texture_add_ref,
    release: texture_release,
    get_device: texture_get_device,
    set_private_data: texture_set_private_data,
    get_private_data: texture_get_private_data,
    free_private_data: texture_free_private_data,
    set_priority: texture_set_priority,
    get_priority: texture_get_priority,
    pre_load: texture_pre_load,
    get_type: texture_get_type,
    set_lod: texture_set_lod,
    get_lod: texture_get_lod,
    get_level_count: texture_get_level_count,
    set_auto_gen_filter_type: texture_set_auto_gen_filter_type,
    get_auto_gen_filter_type: texture_get_auto_gen_filter_type,
    generate_mip_sub_levels: texture_generate_mip_sub_levels,
    get_level_desc: texture_get_level_desc,
    get_surface_level: texture_get_surface_level,
    lock_rect: texture_lock_rect,
    unlock_rect: texture_unlock_rect,
    add_dirty_rect: texture_add_dirty_rect,
};

/// A source image laid out like a mip level, for [`TextureInner::update_bytes_to_staging_region`].
///
/// `bytes` at `pitch` bytes/row, `width` × `height` texels in D3D format
/// `format`.
pub struct SourceImage<'a> {
    pub bytes: &'a [u8],
    pub pitch: usize,
    pub width: u32,
    pub height: u32,
    pub format: u32,
}

/// State used only by cube textures.
///
/// Ordinary 2D and volume textures carry only the optional pointer in
/// `TextureInner`; their staging vectors and dirty-mask fast path are unchanged.
struct CubeStorage {
    staging: Vec<Arc<PageBox>>,
    dirty_masks: [u32; CUBE_FACE_COUNT as usize],
    current_lock_readonly: Vec<bool>,
    current_lock_no_dirty: Vec<bool>,
    /// The rect each subresource's open `LockRect` named (`None` = whole face level).
    ///
    /// Read back at `UnlockRect` to publish only what the lock covered.
    current_lock_rect: Vec<Option<DirtyRect>>,
    /// Sub-rect a dirty face level's upload may narrow to (`None` = whole level).
    ///
    /// The cube form of `TextureInner::pending_upload_rects`, indexed by
    /// subresource; whole-level writes reset the entry to `None`.
    pending_upload_rects: Vec<Option<DirtyRect>>,
    last_submit_seq: Vec<u64>,
    was_uploaded: Vec<bool>,
    locked: Vec<bool>,
    update_dirty: Vec<Option<DirtyRect>>,
}

impl CubeStorage {
    fn new(staging: Vec<PageBox>, levels: usize, width: u32, height: u32) -> Self {
        let count = levels.saturating_mul(CUBE_FACE_COUNT as usize);
        debug_assert_eq!(staging.len(), count);
        Self {
            staging: staging.into_iter().map(Arc::new).collect(),
            dirty_masks: [0; CUBE_FACE_COUNT as usize],
            current_lock_readonly: vec![false; count],
            current_lock_no_dirty: vec![false; count],
            current_lock_rect: vec![None; count],
            pending_upload_rects: vec![None; count],
            last_submit_seq: vec![0; count],
            was_uploaded: vec![false; count],
            locked: vec![false; count],
            update_dirty: (0..count)
                .map(|index| {
                    let level = index % levels.max(1);
                    Some(DirtyRect::full(
                        (width >> level).max(1),
                        (height >> level).max(1),
                    ))
                })
                .collect(),
        }
    }
}

pub struct TextureInner {
    // Texture metadata (formerly outer-struct fields).
    texture_id: TextureId,
    device_handle: MetalHandle<MTLDeviceKind>,
    /// Opaque `DeviceInner*`.
    ///
    /// Kept as `u64` because `DeviceInner::from_ptr` takes a `u64` by
    /// convention.
    device_inner: u64,
    /// The API lock that serialises calls on this texture, null when its device has none.
    ///
    /// The lock of the device the texture belongs to: taken from the creating
    /// device and replaced by `rehydrate_for_device` when a bind moves the
    /// texture to another device, whose threads then work on it. A detach
    /// keeps it, so a call that arrives while the device's final `Release`
    /// tears that device down waits for the teardown to end instead of
    /// running beside it, and afterwards runs on the texture alone. Atomic
    /// because a thread reads it to find the lock before it holds one; the
    /// lock it names is leaked at device creation and never freed.
    api_lock: AtomicPtr<ApiLock>,
    width: u32,
    height: u32,
    /// Slice count: 1 for ordinary 2D textures, >1 for a volume (3D) texture.
    ///
    /// Created via `CreateVolumeTexture`. Drives the `MTLTextureType3D`
    /// descriptor on the unix side and `LockBox` sizing.
    depth: u32,
    levels: u32,
    d3d_format: u32,
    metal_pixel_format: PixelFormat,
    /// Packed boolean attributes — see [`TextureFlags`].
    flags: TextureFlags,
    swizzle: Option<[Swizzle; 4]>,
    /// Metal usage bits for the backing texture.
    ///
    /// Empty for plain sampled textures, `RENDER_TARGET` for textures created
    /// with `D3DUSAGE_RENDERTARGET` — passed through to `CreateTextureParams`
    /// so the Metal texture is allocated with `MTLTextureUsage::RenderTarget`.
    usage_flags: TextureUsage,
    /// References state blocks hold on this texture.
    ///
    /// A `D3DPOOL_DEFAULT` texture a state block keeps alive is a `Reset`
    /// blocker until this and the public refcount are both zero
    /// (`ComChild::state_block_refs_mut`).
    state_block_refs: u32,
    /// Raw D3D9 `D3DUSAGE_*` bits.
    ///
    /// Read by the lock entry points to tell the default-pool texture D3D9
    /// lets the game lock (`D3DUSAGE_DYNAMIC`) from the one it does not, and
    /// by the staging-release class. A Lock's preserve decision does not read
    /// it: D3D9 keeps a level's contents across a plain Lock whatever the
    /// usage says.
    d3d_usage: u32,
    /// What the backing Metal texture is rasterized at relative to `width`/`height`.
    ///
    /// Non-identity only for a render-target or depth-stencil texture created
    /// at the reported back-buffer size, which is the game's main view and
    /// shares the back buffer's `render.scale`. `width`/`height` and every mip
    /// dimension stay logical, so `GetLevelDesc` and the game's coordinates are
    /// unaffected; only what measures the Metal texture itself converts, its
    /// create extent in [`TextureInner::texture_info`] and the memory charge in
    /// [`TextureInner::allocated_bytes`].
    render_scale: RenderScale,
    /// App-set `SetAutoGenFilterType` value, round-tripped by `GetAutoGenFilterType`.
    ///
    /// Metal's `generateMipmaps` is fixed-linear, so this is app-visible state
    /// only and does not change how the chain is generated. Defaults to
    /// `D3DTEXF_LINEAR`.
    autogen_filter_type: u32,

    /// App-set `SetLOD` value (the most-detailed mip the runtime may use).
    ///
    /// Round-tripped by `GetLOD`. D3D9 honours it only for `D3DPOOL_MANAGED`
    /// textures; other pools always report 0. Defaults to 0.
    lod: u32,

    /// Per-mip persistent staging.
    ///
    /// Each `Arc<PageBox>` holds the full mip bytes in a page-aligned +
    /// page-sized allocation so the encoder can wrap it via
    /// `newBufferWithBytesNoCopy:` (which requires page alignment for both
    /// pointer and length). The game writes through the
    /// pointer returned by `lock_region_ptr`. The bind-time flush hands the
    /// upload a read of the `Arc` (a refcount bump, no memcpy), unless the
    /// level is in `snapshot_staging` and the box is copied out instead.
    /// `lock_region_ptr` decides between `WriteInPlace` (cast `as_ptr()` to
    /// `*mut u8`, the primitive READONLY uses) when no upload can see the
    /// write, and `FreshBox` (allocate + swap) otherwise.
    staging: Vec<Arc<PageBox>>,
    mip_widths: Vec<u32>,
    mip_heights: Vec<u32>,
    mip_bytes_per_row: Vec<u32>,
    /// Source-format bytes per pixel.
    ///
    /// Zero for compressed formats (BC1/2/3), which fall back to full-mip
    /// upload with a `log_once_warn!`.
    bytes_per_pixel: u32,
    /// Format block geometry.
    ///
    /// For uncompressed formats: `(1, 1, bpp)` — the unified offset formula in
    /// `lock_region_ptr` reduces to the obvious `r.y * pitch + r.x * bpp`. For
    /// DXT (BC1/2/3): `(4, 4, 8 or 16)` — the formula correctly converts
    /// pixel-space rect coords to block-row/block-col before the offset math,
    /// so `Lock(rect{y:128})` on a 512×512 DXT1 mip returns `(128/4) * pitch` =
    /// block-row 32 rather than the buggy pixel-row 128 (which overshot the
    /// staging Box by 4×).
    block_w: u32,
    block_h: u32,
    block_bytes: u32,

    /// Per-mip "needs upload" mask, bit `level` set at non-READONLY `UnlockRect`.
    ///
    /// Cleared by `flush_dirty_mips` at bind time. The bind-time flush
    /// schedules an upload via `schedule_upload`. A mask (not a `Vec<bool>`)
    /// so the every-draw bind-time gate is a single load; level count is
    /// bounded by log2(max texture dim 16384) + 1 = 15 bits.
    dirty_mask: u32,
    /// Sub-rect a dirty 2D level's upload may narrow to (`None` = whole mip).
    ///
    /// The bounding box of every write since the last flush, so a glyph
    /// written into a font atlas costs a glyph-sized blit rather than a
    /// whole-mip one; a partial `LockRect` narrows the same way through the
    /// rect its `UnlockRect` publishes. The box also spans texels between the
    /// writes, which is sound only because a present staging holds every
    /// texel the GPU was given: a partial write into a released level reads
    /// it back first, or starts from zero when the GPU was given nothing
    /// ([`TextureInner::ensure_staging_for_write`]). Whole-mip
    /// writes reset the entry to `None`.
    pending_upload_rects: Vec<Option<DirtyRect>>,
    /// Levels whose staging was released after their upload retired (bit N = level N).
    ///
    /// Only default-pool textures the game cannot lock qualify, see
    /// [`TextureInner::staging_droppable`]; `staging[N]` then holds the
    /// shared placeholder page until a write re-creates the level.
    dropped_staging: u32,
    /// Levels that keep their staging for good once re-created (bit N = level N).
    ///
    /// Set when a partial write lands in a released level and reads it back
    /// from the GPU. A level the game re-writes in part after its release is
    /// one it keeps writing, and releasing it again would cost that blocking
    /// read on every later write.
    kept_staging: u32,
    /// Levels whose only upload so far carried their creation's zeroed staging (bit N = level N).
    ///
    /// Set when a level released at creation is bound before any write
    /// ([`TextureInner::stage_released_level_for_upload`]), cleared by the
    /// next upload from staging a write filled. Such a level's GPU copy is
    /// zero, so it refills released staging with zero, not from the GPU
    /// ([`gpu_copy_holds_pixels`]).
    zero_uploaded: u32,
    /// Per-level union of the writes that landed since the level's staging was allocated.
    ///
    /// The staging can only be released once the GPU holds every byte of the
    /// level, which several partial writes reach as surely as one whole-level
    /// one, so the drop reads the accumulated union rather than the rect of a
    /// single upload. Empty for a texture whose class can never release its
    /// staging ([`TextureInner::staging_droppable_class`]), which pays neither
    /// the memory nor the bookkeeping.
    staging_coverage: Vec<StagingCoverage>,
    /// Per-level write-clock number of the level's latest upload (empty when untracked).
    ///
    /// A level releases its staging when the encoder answers that an upload of
    /// it was emitted, and the answer arrives a frame later, by which time the
    /// level may have scheduled another upload the encoder has not answered
    /// yet. The number ([`LevelAuthorityMask::number_upload`]) tells the two
    /// apart, so the pages a pending upload may still have to be retried from
    /// stay put. Only the class that can release its staging keeps it, next to
    /// its coverage.
    upload_generation: Vec<u32>,
    /// Levels a device context currently maps (bit N = level N).
    ///
    /// A `GetDC` hands GDI a DIB over the level's staging pages, and
    /// `ReleaseDC` keeps whatever GDI drew in them, so the level holds its
    /// staging for as long as the DC does, exactly as a `LockRect` does.
    dc_open: u32,
    /// Subresources whose pending uploads a GPU operation recorded later may see.
    ///
    /// Bit `face * levels + level` for a cube, bit `level` otherwise.
    /// [`Self::note_gpu_use`] sets every bit wherever a GPU operation on the
    /// texture is recorded, after it flushes the texture's dirty levels. A CPU
    /// write, a `LockRect` included, clears its subresource's bit once it
    /// lands on pages no upload reads, fresh or renamed. Scheduling an upload
    /// onto pages an earlier frame's upload still reads sets the bit too. So
    /// a clear bit over pages uploads still read means no GPU operation on
    /// the texture was recorded since those uploads were scheduled.
    ///
    /// That holds only while every path that schedules an upload of the
    /// texture either marks the device's snapshot dirty, so the next draw
    /// walks its stages and calls `note_gpu_use`, or calls `note_gpu_use`
    /// itself. A draw that reuses a cached snapshot records no use, so an
    /// upload scheduled without either would let such a draw sample pages a
    /// later write changes in place.
    observed_staging: u128,
    /// Subresources whose partial uploads copy their box instead of reading the staging.
    ///
    /// Indexed like `observed_staging`. Set, and never cleared, when a write
    /// moves the subresource's staging to fresh pages carrying the old
    /// contents: the write landed while an upload still read the pages, which
    /// a level the game rewrites in part between draws does on every lock.
    /// From then on each partial upload of it snapshots its box into the
    /// device's arena when it is scheduled, so it no longer reads the
    /// staging and the next lock writes in place instead of copying the
    /// whole level again. Every other subresource keeps reading its staging
    /// with no copy at all.
    snapshot_staging: u128,
    /// Subresources whose staging still holds what the allocator handed out.
    ///
    /// Indexed like `observed_staging`. Set at creation for staging that came
    /// from the page-box pool or the allocator unwritten: a pooled box carries
    /// a released resource's bytes, where D3D9 hands out a zeroed
    /// system-memory copy and a new default-pool texture reads zero. A level
    /// that releases its staging loses its bit with the pages
    /// ([`Self::drop_staging`]). The first exposure of a subresource's
    /// staging, a lock, a device context, a partial write, a read as a copy
    /// source or an upload, zeroes it and clears the bit; a write that covers
    /// the whole level clears the bit without the memset. A subresource that
    /// is never exposed costs nothing. Only an exposure can make an upload
    /// read the staging, so a set bit also means no upload has read it.
    unzeroed_staging: u128,
    /// Which copy of each subresource holds the pixels it is defined by.
    ///
    /// A subresource moves to the GPU when it is written there with no CPU
    /// mirror: a `StretchRect` blit or a `ColorFill` into a `D3DPOOL_DEFAULT`
    /// surface. It moves back at the next write of its staging, which reads the
    /// subresource back from the GPU first unless the write covers the whole
    /// level. Indexed by (face, level): a cube face is claimed on its own, and
    /// every other texture kind occupies face 0.
    level_authority: LevelAuthorityMask,
    /// `LockRect(D3DLOCK_READONLY)` stash per mip.
    ///
    /// Suppresses the upload at `UnlockRect` so a game's read-only inspection
    /// of a static atlas never re-uploads.
    current_lock_readonly: Vec<bool>,
    /// `LockRect(D3DLOCK_NO_DIRTY_UPDATE)` stash per mip.
    ///
    /// Its `UnlockRect` must NOT add a source dirty rect, so a later
    /// `UpdateTexture` ignores it, per the D3D9 spec.
    current_lock_no_dirty: Vec<bool>,
    /// The rect each mip's open `LockRect` named (`None` = whole mip).
    ///
    /// Read back at `UnlockRect`, which publishes only what the lock covered
    /// and adds only that to the `UpdateTexture` source dirty region.
    current_lock_rect: Vec<Option<DirtyRect>>,
    /// Per-mip submit seq of the most recent GPU-visible reference to this staging.
    ///
    /// Stamped by `schedule_upload` on the API thread. Compared against
    /// `DeviceInner::coherent_seq_arc()` by `lock_region_ptr` to decide whether
    /// to reuse the Box in place or allocate a fresh one — same mechanism VB/IB
    /// rename uses.
    last_submit_seq: Vec<u64>,
    /// Sticky "this mip has been uploaded at least once on *some* device."
    ///
    /// A read back of a level the GPU wrote counts as its upload: either way
    /// the staging and the Metal texture hold the same pixels afterwards.
    ///
    /// Survives cross-device migration where `last_submit_seq` is device-scoped
    /// and gets reset to 0 by `rehydrate_for_device`. `evict_mark_dirty` and
    /// `rehydrate_for_device` use this to decide which mips need a re-upload
    /// after recreate; `last_submit_seq` alone is insufficient because the seq
    /// counter belongs to a specific encoder thread and is meaningless across
    /// devices.
    was_uploaded: Vec<bool>,
    /// Lock/Unlock pairing assertion.
    ///
    /// Mismatches are non-fatal but loudly logged via `log_once_warn!` — real
    /// games don't trip this in practice.
    locked: Vec<bool>,
    /// D3D9 *source* dirty region per mip, used only by `UpdateTexture`/`UpdateSurface`.
    ///
    /// `None` = clean (a copy is a no-op), `Some(rect)` = the region modified
    /// since the last copy (the bounding box of every `AddDirtyRect` and
    /// non-`READONLY` `UnlockRect` since then). Created full-dirty;
    /// `UpdateTexture` copies only the dirty region and then clears it, so a
    /// second copy from a clean source does nothing. Distinct from
    /// `dirty_mask` (the GPU-upload-needed flag).
    update_dirty: Vec<Option<DirtyRect>>,
    /// The `D3DPOOL` this texture was created in.
    ///
    /// A texture of any pool holds one reference on its device for its public
    /// lifetime (D3D9 child-refcount model). The device counts a
    /// `D3DPOOL_MANAGED` texture's apart (`device_ref_holder`): an
    /// application that recreates its device can keep those textures and bind
    /// them on the next one, which moves the reference with them
    /// (`rehydrate_for_device`).
    d3d_pool: u32,
    /// App-set resource priority, round-tripped by `GetPriority` / `SetPriority`.
    ///
    /// D3D9 honours priority for the pool a memory manager pages, which
    /// orders its evictions: `D3DPOOL_MANAGED` on a plain device and
    /// `D3DPOOL_DEFAULT` on an extended one. For every other pool both
    /// accessors are fixed at `0`. Metal has no eviction-order hint, so this
    /// is app-visible state only and never acted upon.
    priority: u32,
    /// Per-resource `LockRect` / `GetDC` mutual-exclusion state.
    ///
    /// Shared by every sub-resource shell the texture hands out: each reaches it
    /// through `Direct3DTexture9::dc_lock_state_ptr`, so a `GetDC` held on one
    /// level or face blocks a `LockRect` on any other. D3D9 gates the two
    /// against the whole resource, not against the single sub-resource. See
    /// [`DcLockState`].
    dc_lock: DcLockState,
    /// Lazily allocated cube-only staging and per-face lock state.
    ///
    /// `None` for an ordinary 2D or volume texture, which gains neither the
    /// inline face arrays nor the allocation.
    cube: Option<Box<CubeStorage>>,
    /// GUID-keyed application private data (`Set/Get/FreePrivateData`).
    ///
    /// Shared by the 2D, cube, and volume-texture vtbls (all
    /// `TextureInner`-backed); any stored `IUnknown` is released when this
    /// `TextureInner` drops.
    private_data: PrivateDataStore,
    /// Cached sub-resource COM wrappers, one raw pointer per sub-resource.
    ///
    /// D3D9 sub-resources have identity: repeated `GetSurfaceLevel(0)` hands
    /// back the same `IDirect3DSurface9*` (one reference stronger each time),
    /// and the same holds for `GetCubeMapSurface` and `GetVolumeLevel`. The
    /// slots hold `*mut Direct3DSurface9` as `u64` (matching
    /// `DeviceInner::implicit_render_target`), or `*mut Direct3DVolume9` when
    /// [`TextureFlags::VOLUME_TEXTURE`] is set. Indexed by mip level, or by
    /// [`TextureInner::cube_subresource_index`] for a cube map.
    ///
    /// The slot holds NO reference: the wrapper holds one on this texture, so
    /// counting back would be a cycle. It is instead an owning raw pointer freed
    /// by `finalize_texture`, which cannot run while any wrapper still holds a
    /// public or private reference here.
    ///
    /// Empty until the first getter hands a sub-resource out, so a texture a
    /// streaming engine only ever writes through `LockRect` pays nothing.
    subresources: Vec<u64>,
    /// Read backs queued into subresources' staging that the GPU may still be writing.
    ///
    /// A `GetRenderTargetData` or `GetFrontBufferData` into a level of a
    /// system-memory texture, at most one per subresource. Settled before
    /// anything reads, writes, moves or frees that staging: a `LockRect` of
    /// the level or face (the level surface's forwards to it), a device
    /// context on it, a read back into it again, an `UpdateSurface` or
    /// `UpdateTexture` reading it, an upload of the texture, a move to
    /// another device and the final release, which parks the staging in the
    /// page-box pool. Empty for every texture nothing was read back into.
    queued_readbacks: Vec<LevelReadback>,
    /// The D3DKMT resource whose global handle names this texture to the other runtimes.
    ///
    /// Set for a texture an extended device created shared, and destroyed
    /// with the texture at its final release, which first revokes its
    /// storage's name (`shared_texture::revoke`): under Wine a process that
    /// inherited the resource's handle keeps the global handle resolving, so
    /// the revoke is what ends what an open of the handle finds.
    shared_resource: Option<crate::platform::SharedResource>,
}

/// A read back queued into one subresource's staging.
struct LevelReadback {
    /// The cube face, `None` for the 2D mip chain.
    face: Option<u32>,
    level: usize,
    copy: QueuedReadback,
}

/// Locks taken on default-pool textures created without `D3DUSAGE_DYNAMIC`.
///
/// D3D9 rejects those; mtld3d serves them. The count tells whether a game
/// streams through that path, which the staging drop has to respect.
static DEFAULT_STATIC_LOCKS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// How many locks landed on default-pool textures without `D3DUSAGE_DYNAMIC`.
pub fn default_static_lock_count() -> u32 {
    DEFAULT_STATIC_LOCKS.load(Ordering::Relaxed)
}

/// The staging bytes one texture holds, as requested and as page boxes hold them.
///
/// Each level is its own page box, rounded up to a 16 KiB page, so a chain
/// of small levels holds several times the bytes its levels ask for.
pub struct StagingBytes {
    /// The levels' own lengths.
    pub requested: u64,
    /// The page-rounded lengths, the bytes the address space gives up.
    pub padded: u64,
}

/// The page every dropped staging level points at.
///
/// One shared page instead of a per-level allocation: the slot has to hold
/// an `Arc<PageBox>` so the accessors keep their shape, but nothing may
/// read it, and a write re-creates the level first.
fn dropped_staging_placeholder() -> Arc<PageBox> {
    static PLACEHOLDER: std::sync::LazyLock<Arc<PageBox>> = std::sync::LazyLock::new(|| {
        Arc::new(PageBox::new_zeroed_in(crate::platform::lock_pages(), 1))
    });
    Arc::clone(&PLACEHOLDER)
}

/// Whether `bits` is the page every released level's staging points at.
///
/// One page stands in for the staging of every released level of every
/// texture, so a CPU mapping built over it reads whatever the page holds and
/// writes into every other released level. A mapping re-materialises its level
/// first; this answers whether it did.
#[must_use]
pub fn is_dropped_staging_page(bits: *const u8) -> bool {
    core::ptr::eq(dropped_staging_placeholder().as_ptr(), bits)
}

impl TextureInner {
    /// Hold the API lock that covers this texture until the guard drops.
    ///
    /// Reads the lock, enters it, and reads it again: a texture a bind moved
    /// to another device while this thread waited is covered by that
    /// device's lock now, so the stale one is left and the new one entered.
    /// The move itself runs under the adopting device's lock alone, so a
    /// call already inside the old lock when it happens is not serialised
    /// against it; only a texture two live devices use at once can get
    /// there, which D3D9 does not allow (a resource belongs to the device
    /// that created it).
    #[track_caller]
    fn enter_api_lock(&self) -> ApiGuard {
        loop {
            let lock = self.api_lock.load(Ordering::Acquire);
            if lock.is_null() {
                return ApiGuard::NOOP;
            }
            // SAFETY: a non-null pointer names a lock leaked at its device's
            // creation, which lives for the rest of the process.
            let lock_ref = unsafe { &*lock };
            // SAFETY: the lock lives for the rest of the process, so it
            // outlives the guard.
            let guard = unsafe { lock_ref.enter() };
            if self.api_lock.load(Ordering::Acquire) == lock {
                return guard;
            }
            drop(guard);
        }
    }

    /// Process-unique id of the texture this inner belongs to.
    pub const fn texture_id(&self) -> TextureId {
        self.texture_id
    }

    /// D3DPOOL_* the texture was created in.
    pub const fn d3d_pool(&self) -> u32 {
        self.d3d_pool
    }

    /// D3DUSAGE_* the texture was created with.
    pub const fn d3d_usage(&self) -> u32 {
        self.d3d_usage
    }

    /// Add usage bits an extended create carries to what this texture reports.
    ///
    /// The extended surface creates take content and sharing restrictions
    /// that change nothing here; `GetDesc` reports them all the same.
    pub const fn add_reported_usage(&mut self, usage: u32) {
        self.d3d_usage |= usage;
    }

    /// D3DFMT_* the texture was created with.
    ///
    /// The format the application declared, which is what a byte-layout
    /// comparison against another D3D9 resource is made on: the Metal format
    /// alone would call an R8G8B8 level, which is widened to BGRA8 on the GPU,
    /// the same layout as a real BGRA8 one.
    pub const fn d3d_format(&self) -> u32 {
        self.d3d_format
    }

    /// Staging this texture still holds in the 32-bit address space.
    ///
    /// Every level not yet dropped, and every cube face level, which is
    /// never dropped. A level shares the one placeholder page once dropped,
    /// so it holds nothing of its own.
    pub fn resident_staging(&self) -> StagingBytes {
        let levels = self
            .staging
            .iter()
            .enumerate()
            .filter(|(level, _)| self.dropped_staging & (1u32 << level) == 0)
            .map(|(_, b)| b);
        let faces = self.cube.iter().flat_map(|cube| cube.staging.iter());
        let mut bytes = StagingBytes {
            requested: 0,
            padded: 0,
        };
        for page in levels.chain(faces) {
            bytes.requested += page.logical_len() as u64;
            bytes.padded += page.len() as u64;
        }
        bytes
    }

    /// Claim `(face, level)` for the GPU: its Metal texture holds pixels staging does not.
    ///
    /// The next write of that subresource's staging resolves the claim, reading
    /// it back first unless it is about to be overwritten whole. `face` is a
    /// cube face index and zero for every other texture kind.
    pub fn mark_subresource_gpu_authoritative(&mut self, face: u32, level: usize) {
        self.level_authority.gpu_wrote(face, level);
    }

    /// Stamp that passes may have drawn into `(face, level)` as an attachment up to now.
    ///
    /// For a level leaving an attachment slot, or still bound when a declined
    /// upload's retry is weighed ([`LevelAuthorityMask::gpu_drew`]).
    pub fn note_attachment_drawn(&mut self, face: u32, level: usize) {
        self.level_authority.gpu_drew(face, level);
    }

    /// Claim a subresource of a texture drawn on the GPU for the GPU ahead of a CPU read.
    ///
    /// The passes that draw into a render target write its Metal texture and
    /// never its staging, the other runtime writes a shared texture's storage
    /// whenever it draws, and nothing records which pass or which runtime last
    /// wrote either ([`drawn_on_gpu`]), so every CPU read of one presumes
    /// they did and reads it back. A subresource holding a CPU write no upload
    /// has carried yet keeps its staging as the answer: that copy is the newer
    /// one, and a read back would put the pixels from before the write over
    /// it. One whose upload the encoder declined is put on the GPU before the
    /// read back reads it ([`materialize_subresource_from_gpu`]).
    fn claim_gpu_drawn_for_cpu_read(&mut self, face: u32, level: usize) {
        if !drawn_on_gpu(self.d3d_usage, self.flags) || self.cpu_write_pending(face, level) {
            return;
        }
        self.level_authority.gpu_presumed(face, level);
    }

    /// Whether `(face, level)` holds a CPU write its next upload has not carried yet.
    fn cpu_write_pending(&self, face: u32, level: usize) -> bool {
        if level >= u32::BITS as usize {
            return false;
        }
        let bit = 1u32 << level;
        self.cube
            .as_deref()
            .map_or(self.dirty_mask & bit != 0, |cube| {
                cube.dirty_masks
                    .get(face as usize)
                    .is_some_and(|mask| mask & bit != 0)
            })
    }

    /// Prepare a subresource's staging before a map or CPU write.
    ///
    /// Every path that gives the staging that role goes through here first: a
    /// map, a `GetDC`, and each of the copies. A write covering the whole level
    /// defines every byte of it and needs no read back; one that leaves pixels
    /// untouched would otherwise push staging the GPU's pixels never reached
    /// back over them. `face` is a cube face index and zero for every other
    /// texture kind.
    ///
    /// It is also the subresource's exposure: staging still as the allocator
    /// handed it out is zeroed first, unless the write covers the whole level
    /// or the read back fills it.
    fn move_subresource_to_staging(&mut self, face: u32, level: usize, whole_level: bool) -> bool {
        let plan = self.level_authority.plan_write(face, level, whole_level);
        // An overwrite releases the claim only once the caller finishes its write.
        if matches!(plan, WritePlan::ReadBackFirst) {
            if !materialize_subresource_from_gpu(self, face, level) {
                return false;
            }
            self.staging_overwritten(face, level);
            self.level_authority.staging_wrote(face, level);
            self.mark_read_back_as_uploaded(face, level);
        } else if whole_level {
            self.staging_overwritten(face, level);
        } else {
            self.expose_staging(face, level);
        }
        true
    }

    /// Count a read back of `(face, level)` as that subresource's upload.
    ///
    /// The staging now holds what the Metal texture holds, which is the state
    /// an upload leaves behind, so the initial upload a first `UnlockRect`
    /// owes a subresource is already paid: a `READONLY` map of pixels only the
    /// GPU wrote publishes nothing, and an upload of the read back would push
    /// a conversion of the GPU's pixels over the pixels themselves.
    fn mark_read_back_as_uploaded(&mut self, face: u32, level: usize) {
        let index = self.cube_subresource_index(face, level);
        let uploaded = match self.cube.as_deref_mut() {
            Some(cube) => index.and_then(|index| cube.was_uploaded.get_mut(index)),
            None => self.was_uploaded.get_mut(level),
        };
        if let Some(uploaded) = uploaded {
            *uploaded = true;
        }
    }

    /// Whether a staging write of `rect` covers every byte of `level`.
    ///
    /// The one predicate that decides both what the write leaves for the GPU's
    /// copy to supply and whether the upload it schedules can stay whole-mip.
    fn write_covers_level(&self, level: usize, rect: DirtyRect) -> bool {
        rect.x == 0
            && rect.y == 0
            && rect.w >= self.mip_width(level)
            && rect.h >= self.mip_height(level)
    }

    /// The rectangle an upload of `(face, level)` for a write of `rect` carries.
    ///
    /// `rect` once the subresource has been uploaded, and the whole level for
    /// its first upload ([`first_upload_carries_level`]), whatever its first
    /// write covered, unless the GPU holds pixels its staging lacks. `face` is
    /// a cube face and zero for every other texture kind.
    fn upload_rect(&self, face: u32, level: usize, rect: DirtyRect) -> DirtyRect {
        let was_uploaded = self.cube.as_deref().map_or_else(
            || self.was_uploaded.get(level),
            |cube| {
                self.cube_subresource_index(face, level)
                    .and_then(|index| cube.was_uploaded.get(index))
            },
        );
        if was_uploaded.is_some_and(|&uploaded| {
            first_upload_carries_level(
                uploaded,
                self.level_authority.gpu_holds(face, level),
                self.d3d_usage,
                self.flags,
            )
        }) {
            DirtyRect::full(self.mip_width(level), self.mip_height(level))
        } else {
            rect
        }
    }

    /// Whether a copy from `src`'s `src_level` reaches every depth slice of `level`.
    ///
    /// A copy walks the slices the two levels share, so a source level with
    /// fewer slices leaves the rest of a volume level as it was. A 2D or cube
    /// level is one slice and always covered.
    fn copy_covers_depth(&self, level: usize, src: &Self, src_level: usize) -> bool {
        (src.depth >> src_level).max(1) >= (self.depth >> level).max(1)
    }

    /// Raw pointer and byte length of one subresource's staging allocation.
    ///
    /// A cube addresses its six faces through the sidecar; every other texture
    /// kind keeps one allocation per level and ignores `face`. `None` when the
    /// subresource carries no staging at all, which is the case for a
    /// GPU-only depth texture's levels.
    fn subresource_staging_backing(&self, face: u32, level: usize) -> Option<(u64, usize)> {
        let page = match self.cube.as_deref() {
            Some(cube) => cube
                .staging
                .get(self.cube_subresource_index(face, level)?)?,
            None => self.staging.get(level)?,
        };
        Some((page.as_ptr() as u64, page.len()))
    }

    /// Borrow one surface subresource as a standalone source image.
    ///
    /// `face` selects cube staging; a plain 2D level uses the ordinary staging
    /// vector. Keeping that choice here lets `UpdateSurface` select each
    /// endpoint independently without losing the face or mip it was handed.
    pub fn surface_source_image(&self, face: Option<u32>, level: usize) -> Option<SourceImage<'_>> {
        let page = match (face, self.cube.as_deref()) {
            (Some(face), Some(cube)) => {
                let index = self.cube_subresource_index(face, level)?;
                cube.staging.get(index)?
            }
            (None, None) => self.staging.get(level)?,
            _ => return None,
        };
        // SAFETY: `page` owns this allocation for the lifetime of the returned
        // image, and `logical_len` is the initialized D3D staging extent.
        let bytes = unsafe { std::slice::from_raw_parts(page.as_ptr(), page.logical_len()) };
        Some(SourceImage {
            bytes,
            pitch: usize::try_from(*self.mip_bytes_per_row.get(level)?).ok()?,
            width: *self.mip_widths.get(level)?,
            height: *self.mip_heights.get(level)?,
            format: self.d3d_format,
        })
    }

    /// Whether `level`'s staging can go once its upload has retired.
    ///
    /// A default-pool texture without `D3DUSAGE_DYNAMIC` cannot be locked
    /// in D3D9, and the runtime keeps no system-memory copy of it: the GPU
    /// holds the only bytes. Keeping ours doubles the footprint of every
    /// streamed texture inside a 32-bit game. Depth textures, cubes and
    /// volumes keep theirs (their copies serve other paths); so do the
    /// lockable pools. A render target never releases a level here: its
    /// levels start released instead and keep the staging their first CPU
    /// use gives them ([`staging_lazy_class`]). A level a `LockRect` or a `GetDC`
    /// holds keeps its staging either way: both hand out a pointer into those
    /// pages that stays live until the map is released. So does a level in
    /// `kept_staging`, which the game writes in part after a release.
    fn staging_droppable(&self, level: usize) -> bool {
        self.staging_droppable_class()
            && (self.dropped_staging | self.kept_staging) & (1u32 << level) == 0
            && !self.locked[level]
            && !self.level_dc_open(level)
    }

    /// Number this level's next upload on the texture's write clock and hand the number back.
    ///
    /// The number comes back with the encoder's answer. A decline compares it
    /// with the level's GPU claims (`LevelAuthorityMask::claimed_after`), and
    /// a level whose class releases its staging records it as its latest
    /// upload, which the emitted answer is compared with.
    fn next_upload_generation(&mut self, level: usize) -> u32 {
        let generation = self.level_authority.number_upload();
        if let Some(slot) = self.upload_generation.get_mut(level) {
            *slot = generation;
        }
        generation
    }

    /// Whether `generation` is the number of the last upload scheduled for `level`.
    fn is_latest_upload(&self, level: usize, generation: u32) -> bool {
        self.upload_generation.get(level) == Some(&generation)
    }

    /// Whether a device context currently maps `level`.
    const fn level_dc_open(&self, level: usize) -> bool {
        level < u32::BITS as usize && self.dc_open & (1u32 << level) != 0
    }

    /// Record whether a device context maps `level`, pinning its staging while one does.
    ///
    /// A D3D9 mip chain tops out at 15 levels, so the mask covers every level a
    /// texture can carry; the bound is a guard, not a limit anything reaches.
    pub const fn set_level_dc_open(&mut self, level: usize, open: bool) {
        if level >= u32::BITS as usize {
            return;
        }
        if open {
            self.dc_open |= 1u32 << level;
        } else {
            self.dc_open &= !(1u32 << level);
        }
    }

    /// Whether every texel of `level` has been written since its staging was allocated.
    ///
    /// A level that still holds bytes the GPU never received keeps its staging:
    /// releasing it would leave the level's only copy of them nowhere.
    fn staging_fully_written(&self, level: usize) -> bool {
        self.staging_coverage
            .get(level)
            .is_some_and(StagingCoverage::is_full)
    }

    /// The texture-wide half of [`Self::staging_droppable`]: pool, usage and shape.
    ///
    /// None of it changes after creation except the offscreen-plain mark, which
    /// only ever narrows the class, so a texture outside it at creation stays
    /// outside it and needs no coverage tracking at all.
    const fn staging_droppable_class(&self) -> bool {
        staging_droppable_class(self.d3d_pool, self.d3d_usage, self.flags, self.depth)
    }

    /// Release `level`'s staging; the in-flight upload keeps its own `Arc`.
    ///
    /// The level's unzeroed bit goes with the pages: the placeholder is never
    /// exposed, and the re-creation decides what its fresh pages start as.
    fn drop_staging(&mut self, level: usize) {
        debug_assert!(
            !self.has_queued_readback(None, level),
            "a queued readback settles before its staging goes"
        );
        let released = core::mem::replace(&mut self.staging[level], dropped_staging_placeholder());
        retire_staging(self.device_inner, released);
        self.dropped_staging |= 1u32 << level;
        self.unzeroed_staging &= !self.observed_bit(0, level);
        self.reset_staging_coverage(level);
    }

    /// Give every staging allocation to the page-box pool at the texture's final release.
    ///
    /// A level whose upload is still in flight stays with that upload's
    /// lease and is parked, if at all, when the lease retires. A box the
    /// pool has no room for waits for a later `Present` to free it.
    fn retire_all_staging(&mut self) {
        debug_assert!(
            self.queued_readbacks.is_empty(),
            "queued readbacks settle before the staging is parked"
        );
        let device_inner = self.device_inner;
        for backing in self.staging.drain(..) {
            retire_released_staging(device_inner, backing);
        }
        if let Some(cube) = self.cube.as_deref_mut() {
            for backing in cube.staging.drain(..) {
                retire_released_staging(device_inner, backing);
            }
        }
    }

    /// Forget what the level's staging held, because it no longer holds it.
    ///
    /// A released, re-created or unpreserved-renamed allocation carries none of
    /// the pixels the recorded rects describe, so the union starts empty again.
    fn reset_staging_coverage(&mut self, level: usize) {
        if let Some(coverage) = self.staging_coverage.get_mut(level) {
            coverage.reset();
        }
    }

    /// Give `level` a staging buffer again before a write lands in it.
    ///
    /// The fresh buffer holds a released resource's bytes, so it serves only a
    /// caller that defines every byte it will upload: a whole-level write, a
    /// `D3DLOCK_DISCARD` lock, or a read back of the level. A level the GPU
    /// never received takes [`Self::ensure_zeroed_staging`]. A partial CPU write goes
    /// through [`Self::ensure_staging_for_write`] and a `LockRect`, which D3D9
    /// promises the level's current contents, through
    /// [`Self::ensure_staging_for_lock`].
    fn ensure_staging(&mut self, level: usize) {
        if self.dropped_staging & (1u32 << level) == 0 {
            return;
        }
        let block_rows = self.mip_heights[level].div_ceil(self.block_h.max(1));
        let len = (self.mip_bytes_per_row[level] as usize).saturating_mul(block_rows as usize);
        // The slot holds the shared placeholder, never its last owner.
        self.staging[level] = Arc::new(take_staging_for(self.device_inner, len.max(1)));
        self.dropped_staging &= !(1u32 << level);
        self.reset_staging_coverage(level);
        // The allocation is fresh, so no GPU-visible command references it and
        // nothing about it is contended. Same reset the `FreshBox` rename does
        // for the same reason.
        self.last_submit_seq[level] = 0;
        mtld3d_shared::log_once_trace_by!(
            target: TEX_TRACE_TARGET,
            key: self.texture_id.raw(),
            "texture {:#x}: staging re-created for level {level} after a write",
            self.texture_id.raw()
        );
    }

    /// Give released `level` zeroed staging, the contents of a level nothing has written.
    fn ensure_zeroed_staging(&mut self, level: usize) {
        if self.dropped_staging & (1u32 << level) == 0 {
            return;
        }
        self.ensure_staging(level);
        Arc::get_mut(&mut self.staging[level])
            .expect("re-created staging is unique")
            .zero_logical();
    }

    /// Give released `level` the staging its upload carries; false when it has none to carry.
    ///
    /// A level released after its upload, or one the GPU draws, holds its
    /// bytes on the GPU alone, so the GPU copy stands. A level released at
    /// creation and never uploaded still owes its first upload
    /// ([`new_levels_owe_upload`]) and holds what nothing wrote, zero, so it
    /// gets zeroed pages. Those hold every texel of the level, which counts as
    /// written in full: the pages go again once the upload is emitted, as a
    /// whole-level write's do.
    fn stage_released_level_for_upload(&mut self, level: usize) -> bool {
        if self.gpu_copy_holds_pixels(level) || self.level_authority.gpu_holds(0, level) {
            return false;
        }
        self.ensure_zeroed_staging(level);
        if let Some(coverage) = self.staging_coverage.get_mut(level) {
            coverage.mark_full();
        }
        self.zero_uploaded |= 1u32 << level;
        true
    }

    /// Whether released `level`'s GPU copy holds pixels a zeroed staging would lack.
    fn gpu_copy_holds_pixels(&self, level: usize) -> bool {
        gpu_copy_holds_pixels(
            self.was_uploaded[level],
            self.zero_uploaded & (1u32 << level) != 0,
            self.level_authority.gpu_holds(0, level),
        )
    }

    /// Re-materialise `level`'s released staging for a `LockRect`.
    ///
    /// D3D9 hands a lock the level's current contents, and a released level
    /// holds them on the GPU alone, so the fresh pages are filled from there
    /// before the pointer goes out. The read costs a synchronous flush and blit
    /// per lock, which the warning names. `D3DLOCK_DISCARD` and a level the GPU
    /// never received skip it: the first takes the pages as allocated, because
    /// the caller declared the old contents dead, and the second takes them
    /// zeroed, which is what D3D9 reads for a level nothing wrote; its first
    /// upload then carries the whole level.
    fn ensure_staging_for_lock(&mut self, level: usize, flags: u32) -> bool {
        if self.dropped_staging & (1u32 << level) == 0 {
            return true;
        }
        match mtld3d_core::texture_staging::released_level_lock_fill(
            flags,
            self.gpu_copy_holds_pixels(level),
        ) {
            ReleasedLevelFill::AsAllocated => {
                self.ensure_staging(level);
                mtld3d_shared::log_once_info_by!(
                    target: crate::LOG_TARGET,
                    key: self.texture_id.raw(),
                    "texture {:#x}: D3DLOCK_DISCARD lock of level {level} after its staging was \
                     released hands out the pages as allocated; the lock discards the level's \
                     contents",
                    self.texture_id.raw()
                );
                return true;
            }
            ReleasedLevelFill::Zeroed => {
                self.ensure_zeroed_staging(level);
                return true;
            }
            ReleasedLevelFill::ReadBack => {}
        }
        if self.read_released_level_back(level) {
            mtld3d_shared::log_once_warn_by!(
                target: crate::LOG_TARGET,
                key: self.texture_id.raw(),
                "texture {:#x}: lock of level {level} after its staging was released; the level \
                 is read back from the GPU, one blocking flush and blit per lock",
                self.texture_id.raw()
            );
            return true;
        }
        mtld3d_shared::log_once_warn_by!(
            target: crate::LOG_TARGET,
            key: self.texture_id.raw(),
            "texture {:#x}: lock of level {level} after its staging was released and the read \
             back of it failed; the mapping is rejected",
            self.texture_id.raw()
        );
        false
    }

    /// Re-create released `level`'s staging for a partial CPU write of it.
    ///
    /// For a level already uploaded, the upload the write schedules is the
    /// bounding box of every write since the last flush, which is sound only
    /// over a staging holding the whole level, so the level is read back from
    /// the GPU before the write lands. It then keeps its staging
    /// (`kept_staging`): a level written in part after its release is written
    /// again, and each release would cost the same blocking read at the next
    /// write. A level never uploaded reads zero wherever nothing wrote it, as in
    /// D3D9, so its staging starts zeroed instead and its first upload carries
    /// the whole level. A whole-level write takes the pages as allocated.
    /// Returns false when the read back fails, which rejects the write.
    fn ensure_staging_for_write(&mut self, level: usize, whole_level: bool) -> bool {
        if self.dropped_staging & (1u32 << level) == 0 {
            return true;
        }
        match mtld3d_core::texture_staging::released_level_write_fill(
            whole_level,
            self.gpu_copy_holds_pixels(level),
        ) {
            ReleasedLevelFill::AsAllocated => {
                self.ensure_staging(level);
                return true;
            }
            ReleasedLevelFill::Zeroed => {
                self.ensure_zeroed_staging(level);
                return true;
            }
            ReleasedLevelFill::ReadBack => {}
        }
        if self.read_released_level_back(level) {
            self.kept_staging |= 1u32 << level;
            mtld3d_shared::log_once_info_by!(
                target: crate::LOG_TARGET,
                key: self.texture_id.raw(),
                "texture {:#x}: partial write of level {level} after its staging was released; \
                 the level is read back from the GPU once and keeps its staging from now on",
                self.texture_id.raw()
            );
            return true;
        }
        mtld3d_shared::log_once_warn_by!(
            target: crate::LOG_TARGET,
            key: self.texture_id.raw(),
            "texture {:#x}: partial write of level {level} after its staging was released and \
             the read back of it failed; the write is rejected",
            self.texture_id.raw()
        );
        false
    }

    /// Re-create released `level`'s staging and fill it from the GPU copy.
    ///
    /// On success the staging is a byte-for-byte copy of what the GPU holds,
    /// so every texel of the level is accounted for. On failure the
    /// reallocation has still cleared the dropped bit, so the read back
    /// obligation moves to the GPU claim, and a later map or partial write
    /// retries it.
    fn read_released_level_back(&mut self, level: usize) -> bool {
        self.ensure_staging(level);
        if !self.read_level_from_gpu(level) {
            self.level_authority.gpu_wrote(0, level);
            return false;
        }
        if let Some(coverage) = self.staging_coverage.get_mut(level) {
            coverage.mark_full();
        }
        true
    }

    /// Make a subresource's current pixels available in staging for a CPU read.
    ///
    /// `GetDC` and CPU format conversion both consume existing pixels. A
    /// subresource claimed for the GPU holds pixels its staging does not; a
    /// level whose staging was released after its upload holds them nowhere
    /// else at all. A cube never releases its staging, so only the claim applies
    /// to a face. A successful read clears the GPU claim without marking the
    /// staging dirty, while a failed required read leaves GPU authority for retry.
    pub fn materialize_subresource_for_cpu_read(&mut self, face: u32, level: usize) -> bool {
        self.claim_gpu_drawn_for_cpu_read(face, level);
        self.move_subresource_to_staging(face, level, false)
            && (self.cube.is_some() || self.ensure_staging_for_lock(level, 0))
    }

    /// Make a subresource's staging ready for a device context to map.
    ///
    /// The DIB aliases the staging and GDI may read or write any texel of it,
    /// so the current pixels are materialized first and the staging is then
    /// prepared as for a partial CPU write.
    pub fn prepare_subresource_for_dc(&mut self, face: u32, level: usize) -> bool {
        if !self.materialize_subresource_for_cpu_read(face, level) {
            return false;
        }
        self.prepare_staging_write(face, level, false);
        true
    }

    /// Fill `level`'s staging from the GPU copy of the texture.
    ///
    /// Flushes the frame so every pending upload has landed, resolves the
    /// texture's Metal handle on the encoder thread, then blits the level into
    /// the staging pages and waits for it. Returns false when the texture sits
    /// between devices, has no Metal texture yet, or the blit fails. A failed
    /// GPU operation may have written only part of the destination.
    ///
    /// Takes `&self`: the pages are written through the `PageBox` raw-pointer
    /// accessors, the same way every other staging writer in this file reaches
    /// them, and no field of the texture changes.
    fn read_level_from_gpu(&self, level: usize) -> bool {
        if self.device_inner == 0 {
            return false;
        }
        let bytes_per_row = self.mip_bytes_per_row[level];
        let block_rows = self.mip_heights[level].div_ceil(self.block_h.max(1));
        let needed = u64::from(bytes_per_row).saturating_mul(u64::from(block_rows));
        let dst_len = self.staging[level].len() as u64;
        if needed == 0 || dst_len < needed {
            return false;
        }
        let texture_id = self.texture_id;
        let dev = DeviceInner::from_ptr(self.device_inner);
        let slot = Arc::new(core::sync::atomic::AtomicU64::new(0));
        let slot_op = Arc::clone(&slot).into();
        dev.push_control(crate::device::ReadTextureHandleOp {
            texture_id,
            slot_op,
        });
        if dev.flush_current_frame_blocking().is_err() {
            return false;
        }
        let handle = slot.load(Ordering::Acquire);
        if handle == 0 {
            return false;
        }
        let (width, height) = (self.mip_widths[level], self.mip_heights[level]);
        let staging_ptr = self.staging[level].as_ptr() as u64;
        // A widened level is read back four bytes a texel into pages of its
        // own and narrowed into the staging rows, as every read back of one is.
        let mut wide =
            mtld3d_core::upload_pass::is_expanded_upload(self.d3d_format, self.metal_pixel_format)
                .then(|| {
                    PageBox::new_zeroed_in(
                        crate::platform::lock_pages(),
                        (width as usize) * 4 * (height as usize),
                    )
                });
        let (read_ptr, read_len, read_pitch) = wide
            .as_mut()
            .map_or((staging_ptr, dst_len, bytes_per_row), |page| {
                (page.as_mut_ptr() as u64, page.len() as u64, width * 4)
            });
        let read = crate::device::blit_handle_to_systemmem(
            dev,
            &crate::device::SystemMemReadback {
                // SAFETY: `handle` is non-zero (checked above) and a live
                // retained MTLTexture handle from the encoder texture cache.
                tex_handle: unsafe { MetalHandle::<MTLTextureKind>::new(handle) },
                dst_ptr: read_ptr,
                dst_len: read_len,
                level: self.metal_level(level),
                // Only a class that can release its staging reaches here, and a
                // cube never does, so the read is always slice zero.
                slice: 0,
                width,
                height,
                bytes_per_row: read_pitch,
                // The mip extent above addresses the level; these two carry the
                // texture's own logical extent, which the read is measured
                // against. They match the Metal texture for every class that
                // can release its staging, so nothing is resolved.
                full_width: self.width,
                full_height: self.height,
            },
        ) == D3D_OK;
        read && wide.as_ref().is_none_or(|page| {
            narrow_widened_read(
                page,
                &NarrowTarget {
                    format: self.d3d_format,
                    dst_ptr: staging_ptr,
                    dst_len: self.staging[level].len(),
                    width,
                    height,
                    bytes_per_row,
                },
            )
        })
    }

    pub fn mip_width(&self, level: usize) -> u32 {
        self.mip_widths[level]
    }

    pub fn mip_height(&self, level: usize) -> u32 {
        self.mip_heights[level]
    }

    pub fn mip_depth(&self, level: usize) -> u32 {
        (self.depth >> level).max(1)
    }

    /// What this texture's Metal levels are rasterized at, relative to what D3D9 reports.
    ///
    /// Fixed when the texture is created and carried for its whole life, so a
    /// command that has to convert a coordinate for this texture asks the
    /// texture rather than re-deriving the answer from the device's current
    /// back-buffer size. [`Self::render_extent`] is this applied to the base
    /// level.
    pub const fn render_scale(&self) -> RenderScale {
        self.render_scale
    }

    /// Base-level extent of the backing Metal texture.
    ///
    /// `mip_width`/`mip_height` report the logical size D3D9 answers with. A
    /// render-target or depth-stencil texture created at the reported
    /// back-buffer size is rasterized at `render.scale` of that, so a command
    /// that addresses the Metal texture directly (a full-surface blit, an
    /// attachment extent) has to be measured here instead.
    pub fn render_extent(&self) -> (u32, u32) {
        self.render_scale.size((self.width, self.height))
    }

    /// Mip levels the backing Metal texture holds.
    ///
    /// The chain D3D9 reports, `levels`, unless the texture is rasterized at
    /// a `render.scale` whose smaller base holds fewer
    /// ([`mtld3d_core::render_scale::rasterized_level_count`]).
    pub fn metal_levels(&self) -> u32 {
        mtld3d_core::render_scale::rasterized_level_count(
            self.render_scale,
            (self.width, self.height),
            self.levels,
        )
    }

    /// The Metal level a reported mip `level` addresses.
    ///
    /// Every level but the reported tail of a shortened chain is itself; that
    /// tail shares the Metal chain's last level
    /// ([`mtld3d_core::render_scale::rasterized_level`]). Every read-back
    /// thunk that names a level of this texture asks here; the encoder
    /// records map theirs through [`TextureInfo::rasterized_level`].
    pub fn metal_level(&self, level: usize) -> u32 {
        mtld3d_core::render_scale::rasterized_level(
            u32::try_from(level).expect("a D3D9 mip level fits u32"),
            self.metal_levels(),
        )
    }

    pub fn mip_bytes_per_row(&self, level: usize) -> u32 {
        self.mip_bytes_per_row[level]
    }

    /// Total bytes the full mip chain occupies.
    ///
    /// Summed as `row_pitch * ceil(mip_h / block_h)` per level (the same
    /// slice-size formula `lock_box` uses). Drives `GetAvailableTextureMem`
    /// accounting for `D3DPOOL_DEFAULT` resources.
    ///
    /// The chain that occupies memory is the Metal one, so a texture whose
    /// levels are rasterized at `render.scale` is charged the scaled chain
    /// while its per-level arrays keep the logical dimensions `GetLevelDesc`
    /// reports.
    pub fn allocated_bytes(&self) -> u64 {
        let bh = self.block_h.max(1);
        let one_face = (0..self.levels as usize)
            .map(|level| {
                let (pitch, height) = self.level_charge_extent(level);
                u64::from(pitch).saturating_mul(u64::from(height.div_ceil(bh)))
            })
            .sum::<u64>();
        if self.flags.contains(TextureFlags::CUBE) {
            one_face.saturating_mul(u64::from(CUBE_FACE_COUNT))
        } else {
            one_face
        }
    }

    /// Row pitch and texel row count one mip level is charged on.
    ///
    /// The level's own arrays at the identity scale. Under `render.scale` the
    /// level occupies the extent its Metal counterpart was created at, so both
    /// are re-measured there, on the pitch formula the arrays themselves were
    /// built with.
    fn level_charge_extent(&self, level: usize) -> (u32, u32) {
        if let Some(storage) = self.planar_storage_extent() {
            // One level, charged for the chroma rows it holds after the luma
            // rows. The charge and the refund both come through here.
            return storage;
        }
        if self.render_scale.is_identity() {
            return (self.mip_bytes_per_row[level], self.mip_heights[level]);
        }
        // A reported tail level past a shortened Metal chain shares the
        // chain's last level, which the level before it is charged for.
        if self.metal_level(level) as usize != level {
            return (0, 0);
        }
        let (width, height) = TargetExtent::mip_level(
            self.render_scale,
            (self.mip_widths[level], self.mip_heights[level]),
            self.render_extent(),
            u32::try_from(level).expect("a mip level index fits u32"),
        )
        .texture();
        (
            block_row_pitch(width, self.block_w, self.block_bytes, self.bytes_per_pixel),
            height,
        )
    }

    /// Pitch and storage row count of a planar YUV level, `None` for any other format.
    ///
    /// The extent of the level's staging allocation in rows of its lock pitch,
    /// and of the one-byte-per-texel Metal texture that holds the same bytes.
    /// It is taller than the logical height `mip_heights` keeps, by the chroma
    /// rows, and as wide as the pitch rather than the width, because the
    /// chroma planes use the row padding's columns too. The create path only
    /// builds a planar texture at an extent the layout defines.
    fn planar_storage_extent(&self) -> Option<(u32, u32)> {
        let layout =
            mtld3d_core::planar_yuv::planar_yuv_layout(self.d3d_format, self.width, self.height)?;
        Some((layout.pitch(), layout.storage_rows()))
    }

    /// True for `D3DPOOL_DEFAULT` textures.
    ///
    /// GPU-resident; counted against the `GetAvailableTextureMem` budget.
    pub const fn is_default_pool(&self) -> bool {
        self.d3d_pool == D3DPOOL_DEFAULT
    }

    /// True while this texture is system memory with no `MTLTexture`.
    ///
    /// See [`TextureFlags::CPU_ONLY`]. Every site that would hand the texture
    /// to the encoder checks it first: the create-time warmup, the upload
    /// flush, and the cross-device rehydrate.
    pub const fn is_cpu_only(&self) -> bool {
        self.flags.contains(TextureFlags::CPU_ONLY)
    }

    /// Volume (`LockBox`) lock: a writable pointer into the level's single staging buffer.
    ///
    /// The D3D9 row/slice pitches come back with it. The encoder created a
    /// `MTLTextureType3D` texture for the same `(width, height, depth)`; the
    /// paired `UnlockBox` schedules a full-box upload of this staging into it.
    /// Returns `None` if the level is out of range or has no staging
    /// (depth-format volumes).
    pub fn lock_box(&self, level: usize) -> Option<(*mut u8, i32, i32)> {
        let staging = self.staging.get(level)?;
        // Block-aware pitches: the stored `mip_bytes_per_row` is the
        // block-aligned row pitch (one block-row of bytes), and a slice spans
        // `ceil(mip_h / block_h)` block-rows. For uncompressed formats
        // `block_h == 1`, so this reduces to `row_pitch * mip_h`.
        let row_pitch = *self.mip_bytes_per_row.get(level)?;
        let block_rows = self.mip_heights.get(level)?.div_ceil(self.block_h.max(1));
        let slice_pitch = row_pitch.saturating_mul(block_rows);
        // The caller writes at most `slice_pitch * depth` bytes, which is how
        // the buffer was sized; `as_ptr().cast_mut()` matches the in-place
        // write primitive the 2D `lock_region_ptr` uses.
        let ptr = staging.as_ptr().cast_mut();
        Some((
            ptr,
            i32::try_from(row_pitch).unwrap_or(i32::MAX),
            i32::try_from(slice_pitch).unwrap_or(i32::MAX),
        ))
    }

    pub const fn autogen_mipmap(&self) -> bool {
        self.flags.contains(TextureFlags::AUTOGEN_MIPMAP)
    }

    /// App-visible mip level count.
    ///
    /// An `AUTOGENMIPMAP` texture exposes a single level (0). The backing
    /// Metal texture carries the full chain (`levels`) only where the GPU
    /// generates it, and one level for a compressed or NOAUTOGEN format
    /// (`autogen_backing_levels`). Non-autogen textures expose all `levels`.
    pub const fn app_level_count(&self) -> u32 {
        if self.flags.contains(TextureFlags::AUTOGEN_MIPMAP) {
            1
        } else {
            self.levels
        }
    }

    /// Raw `DeviceInner*` (as `u64`) recorded at create, or 0 if detached.
    pub const fn device_inner(&self) -> u64 {
        self.device_inner
    }

    /// How many sub-resource cache slots this texture addresses.
    ///
    /// `levels * 6` for a cube map (see
    /// [`Self::cube_subresource_index`]), else one per mip level. Sized from
    /// `levels` rather than [`Self::app_level_count`] because that is the widest
    /// range any of the three getters admits.
    const fn subresource_slot_count(&self) -> usize {
        if self.flags.contains(TextureFlags::CUBE) {
            (self.levels as usize).saturating_mul(CUBE_FACE_COUNT as usize)
        } else {
            self.levels as usize
        }
    }

    /// The cached sub-resource wrapper at `index`, or `0` when there is none yet.
    ///
    /// `index` is a mip level, or a [`Self::cube_subresource_index`] for a cube
    /// map. An out-of-range index answers `0`: the slots are unallocated until
    /// the first hand-out, which is the one case a caller sees before its own
    /// bounds check has anything to index.
    fn cached_subresource(&self, index: usize) -> u64 {
        self.subresources.get(index).copied().unwrap_or(0)
    }

    /// Record `ptr` as the cached sub-resource wrapper at `index`.
    ///
    /// Allocates the slot vector on first use. `index` has already been bounds
    /// checked by the getter against `levels`, which is what
    /// [`Self::subresource_slot_count`] covers.
    fn cache_subresource(&mut self, index: usize, ptr: u64) {
        if self.subresources.is_empty() {
            self.subresources = vec![0; self.subresource_slot_count()];
        }
        self.subresources[index] = ptr;
    }

    /// Take every cached sub-resource wrapper, leaving the slots empty.
    ///
    /// For the container's finalize, which owns them: taking the `Vec` hands
    /// ownership over in one move and leaves nothing behind that a later
    /// accessor could hand out again.
    fn take_subresources(&mut self) -> Vec<u64> {
        core::mem::take(&mut self.subresources)
    }

    /// Validate an `UpdateSurface` region of a `src_extent` source into `dst_level`.
    ///
    /// The source is a level of another texture or a standalone system-memory
    /// surface, `src_extent` its width and height, optionally narrowed to a
    /// sub-rect `[l,t,r,b)`, and the destination origin is `dst_point` `(x,y)`.
    /// Returns false → INVALIDCALL for a region
    /// `mtld3d_core::dirty_rect::update_surface_region` refuses: an empty or
    /// inverted rect, one that leaves either level, or (for block-compressed
    /// formats) origins and extents off the block grid.
    ///
    /// `UpdateSurface` only: the region is the application's there, so a bad one
    /// is rejected. `UpdateTexture` takes no region, deriving one per mip from
    /// the source's dirty rectangle and the size-based mip pairing, and D3D9
    /// accepts pairings this would reject (a 2x4 source level against a 4x2
    /// destination level). Clipping in [`Self::copy_sub_region_from`] is what
    /// bounds that copy.
    pub fn update_region_valid(
        &self,
        dst_level: usize,
        src_extent: (u32, u32),
        src_rect: Option<(i32, i32, i32, i32)>,
        dst_point: (i32, i32),
    ) -> bool {
        mtld3d_core::dirty_rect::update_surface_region(
            src_rect,
            dst_point,
            src_extent,
            (self.mip_width(dst_level), self.mip_height(dst_level)),
            (self.block_w, self.block_h),
        )
        .is_some()
    }

    /// Copy a sub-rectangle of `src`'s `src_level` staging into `dst_level`'s staging.
    ///
    /// Lands at `dst_point`, honouring `src_rect` (the `UpdateSurface` region
    /// relocation). `None` rect/`(0,0)` point copy the whole mip.
    /// `UpdateSurface` rejects a bad region up front via
    /// [`Self::update_region_valid`]; `UpdateTexture` pairs mips by size and
    /// has no such rejection, so the region is clipped to both levels here.
    /// Block-compressed formats copy whole blocks: the clip rounds the region
    /// out to the block grid and keeps it inside both mips.
    pub fn copy_sub_region_from(
        &mut self,
        dst_level: usize,
        src: &Self,
        src_level: usize,
        src_rect: Option<(i32, i32, i32, i32)>,
        dst_point: (i32, i32),
    ) -> bool {
        let (sw, sh) = (src.mip_width(src_level), src.mip_height(src_level));
        let (rx, ry, rw, rh) = match src_rect {
            None => (0u32, 0u32, sw, sh),
            Some((l, t, r, b)) => {
                if l < 0 || t < 0 || r <= l || b <= t {
                    return false;
                }
                (
                    l.cast_unsigned(),
                    t.cast_unsigned(),
                    (r - l).cast_unsigned(),
                    (b - t).cast_unsigned(),
                )
            }
        };
        let (dx, dy) = (
            dst_point.0.max(0).cast_unsigned(),
            dst_point.1.max(0).cast_unsigned(),
        );
        let (dw, dh) = (self.mip_width(dst_level), self.mip_height(dst_level));
        let (bw, bh) = (self.block_w.max(1), self.block_h.max(1));
        // The copy has to sit inside both levels. `UpdateTexture` pairs source
        // and destination mips on the larger of width and height, so a source
        // whose two dimensions are transposed relative to the destination's
        // (4x2 into 2x4) arrives with an extent that overhangs one of them;
        // only the part the two levels share is defined. Clipping keeps the
        // memcpy inside both staging allocations and keeps the dirty region
        // this records inside the destination mip, which the upload blit's
        // copy region must never exceed.
        let Some((src_rect, dst_rect)) = clip_copy_region(
            DirtyRect {
                x: rx,
                y: ry,
                w: rw,
                h: rh,
            },
            (dx, dy),
            (sw, sh),
            (dw, dh),
            (bw, bh),
        ) else {
            return false;
        };
        let (rx, ry, rw, rh) = (src_rect.x, src_rect.y, src_rect.w, src_rect.h);
        let (dx, dy) = (dst_rect.x, dst_rect.y);
        // Preserve GPU-only pixels before a partial write reaches staging.
        // A volume level is covered only when every one of its slices is.
        let whole = self.write_covers_level(dst_level, dst_rect)
            && self.copy_covers_depth(dst_level, src, src_level);
        if !self.move_subresource_to_staging(0, dst_level, whole) {
            return false;
        }
        if !self.ensure_staging_for_write(dst_level, whole) {
            return false;
        }
        self.prepare_staging_write(0, dst_level, whole);
        let (Some(dst_box), Some(src_box)) =
            (self.staging.get(dst_level), src.staging.get(src_level))
        else {
            return false;
        };
        let src_pitch = src.mip_bytes_per_row(src_level) as usize;
        let dst_pitch = self.mip_bytes_per_row(dst_level) as usize;
        // Both sides carry the same format, which the raw-copy path is only
        // entered for, so one block is the same size on each. The row pitch
        // cannot stand in for it: a padded row carries bytes past its last
        // block.
        let block_bytes = self.block_bytes.max(1) as usize;
        let rblock_cols = rw.div_ceil(bw) as usize;
        let rblock_rows = rh.div_ceil(bh) as usize;
        let (src_col0, src_row0) = ((rx / bw) as usize, (ry / bh) as usize);
        let (dst_col0, dst_row0) = ((dx / bw) as usize, (dy / bh) as usize);
        let copy_bytes = rblock_cols * block_bytes;
        // A volume level is `depth` slices of `block_rows * pitch` bytes laid
        // out back to back (`lock_box` reports that slice pitch); a 2D or cube
        // level is the single-slice case. The rectangle applies to every
        // slice the two levels share.
        let src_slice = src_pitch * (sh.div_ceil(bh) as usize);
        let dst_slice = dst_pitch * (dh.div_ceil(bh) as usize);
        let depth = (src.depth >> src_level)
            .max(1)
            .min((self.depth >> dst_level).max(1)) as usize;
        for z in 0..depth {
            for br in 0..rblock_rows {
                let s_off = z * src_slice + (src_row0 + br) * src_pitch + src_col0 * block_bytes;
                let d_off = z * dst_slice + (dst_row0 + br) * dst_pitch + dst_col0 * block_bytes;
                if s_off + copy_bytes > src_box.logical_len()
                    || d_off + copy_bytes > dst_box.logical_len()
                {
                    return false;
                }
                // SAFETY: `s_off + copy_bytes <= src_box.logical_len()` (checked).
                let src_ptr = unsafe { src_box.as_ptr().add(s_off) };
                // SAFETY: `d_off + copy_bytes <= dst_box.logical_len()` (checked).
                let dst_ptr = unsafe { dst_box.as_ptr().cast_mut().add(d_off) };
                // SAFETY: both ranges are in-bounds (above) and `src`/`self` are
                // distinct textures with disjoint PageBox allocations.
                unsafe {
                    core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, copy_bytes);
                }
            }
        }
        self.mark_written_region(
            dst_level,
            DirtyRect {
                x: dx,
                y: dy,
                w: rw,
                h: rh,
            },
        );
        true
    }

    /// Copy one cube face sub-rectangle between cube staging allocations.
    ///
    /// The region is clipped to both levels, so a caller that skipped
    /// [`Self::update_region_valid`] still cannot write past either face
    /// allocation. The source and destination textures are distinct, so their
    /// face allocations cannot overlap.
    pub fn copy_cube_sub_region_from(
        &mut self,
        dst_subresource: (u32, usize),
        src: &Self,
        src_face: u32,
        src_level: usize,
        src_rect: Option<(i32, i32, i32, i32)>,
        dst_point: (i32, i32),
    ) -> bool {
        let (dst_face, dst_level) = dst_subresource;
        let (Some(dst_index), Some(src_index)) = (
            self.cube_subresource_index(dst_face, dst_level),
            src.cube_subresource_index(src_face, src_level),
        ) else {
            return false;
        };
        let (sw, sh) = (src.mip_width(src_level), src.mip_height(src_level));
        let (rx, ry, rw, rh) = match src_rect {
            None => (0u32, 0u32, sw, sh),
            Some((l, t, r, b)) => {
                if l < 0 || t < 0 || r <= l || b <= t {
                    return false;
                }
                (
                    l.cast_unsigned(),
                    t.cast_unsigned(),
                    (r - l).cast_unsigned(),
                    (b - t).cast_unsigned(),
                )
            }
        };
        let (dx, dy) = (
            dst_point.0.max(0).cast_unsigned(),
            dst_point.1.max(0).cast_unsigned(),
        );
        let (dw, dh) = (self.mip_width(dst_level), self.mip_height(dst_level));
        let (bw, bh) = (self.block_w.max(1), self.block_h.max(1));
        // Same clip as the 2D path, so the memcpy cannot run past either
        // face's staging allocation. Cube levels are square and the mip
        // pairing lines the two up, which makes this a guard rather than a
        // live correction.
        let Some((src_rect, dst_rect)) = clip_copy_region(
            DirtyRect {
                x: rx,
                y: ry,
                w: rw,
                h: rh,
            },
            (dx, dy),
            (sw, sh),
            (dw, dh),
            (bw, bh),
        ) else {
            return false;
        };
        let whole = self.write_covers_level(dst_level, dst_rect);
        if !self.move_subresource_to_staging(dst_face, dst_level, whole) {
            return false;
        }
        self.prepare_staging_write(dst_face, dst_level, whole);
        let (Some(dst_cube), Some(src_cube)) = (self.cube.as_deref(), src.cube.as_deref()) else {
            return false;
        };
        let dst_box = &dst_cube.staging[dst_index];
        let src_box = &src_cube.staging[src_index];
        let (rx, ry, rw, rh) = (src_rect.x, src_rect.y, src_rect.w, src_rect.h);
        let (dx, dy) = (dst_rect.x, dst_rect.y);
        let src_pitch = src.mip_bytes_per_row(src_level) as usize;
        let dst_pitch = self.mip_bytes_per_row(dst_level) as usize;
        // A padded row carries bytes past its last block, so the block size
        // comes from the format rather than from the pitch.
        let block_bytes = self.block_bytes.max(1) as usize;
        let rblock_cols = rw.div_ceil(bw) as usize;
        let rblock_rows = rh.div_ceil(bh) as usize;
        let (src_col0, src_row0) = ((rx / bw) as usize, (ry / bh) as usize);
        let (dst_col0, dst_row0) = ((dx / bw) as usize, (dy / bh) as usize);
        let copy_bytes = rblock_cols * block_bytes;
        for br in 0..rblock_rows {
            let s_off = (src_row0 + br) * src_pitch + src_col0 * block_bytes;
            let d_off = (dst_row0 + br) * dst_pitch + dst_col0 * block_bytes;
            if s_off + copy_bytes > src_box.logical_len()
                || d_off + copy_bytes > dst_box.logical_len()
            {
                return false;
            }
            // SAFETY: `s_off + copy_bytes <= src_box.logical_len()` (checked).
            let src_ptr = unsafe { src_box.as_ptr().add(s_off) };
            // SAFETY: `d_off + copy_bytes <= dst_box.logical_len()` (checked).
            let dst_ptr = unsafe { dst_box.as_ptr().cast_mut().add(d_off) };
            // SAFETY: both ranges are in-bounds and belong to distinct textures.
            unsafe { core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, copy_bytes) };
        }
        self.mark_cube_written_region(dst_face, dst_level, dst_rect);
        true
    }

    /// Copy or convert `src`'s `src_level` into `dst_level`, per the two formats.
    ///
    /// `UpdateSurface` and `UpdateTexture` accept a source and a destination of
    /// different formats and convert; an identical pair is a raw block copy.
    pub fn update_sub_region_from(
        &mut self,
        dst_level: usize,
        src: &Self,
        src_level: usize,
        src_rect: Option<(i32, i32, i32, i32)>,
        dst_point: (i32, i32),
    ) -> bool {
        if src.d3d_format == self.d3d_format {
            self.copy_sub_region_from(dst_level, src, src_level, src_rect, dst_point)
        } else {
            self.convert_sub_region_from(dst_level, src, src_level, src_rect, dst_point)
        }
    }

    /// One cube face's [`Self::update_sub_region_from`].
    pub fn update_cube_sub_region_from(
        &mut self,
        dst_subresource: (u32, usize),
        src: &Self,
        src_face: u32,
        src_level: usize,
        src_rect: Option<(i32, i32, i32, i32)>,
        dst_point: (i32, i32),
    ) -> bool {
        if src.d3d_format == self.d3d_format {
            self.copy_cube_sub_region_from(
                dst_subresource,
                src,
                src_face,
                src_level,
                src_rect,
                dst_point,
            )
        } else {
            self.convert_cube_sub_region_from(
                dst_subresource,
                src,
                src_face,
                src_level,
                src_rect,
                dst_point,
            )
        }
    }

    /// Convert a sub-rectangle of `src`'s `src_level` staging into `dst_level`'s staging.
    ///
    /// Lands at `dst_point`, re-encoding each texel from `src`'s D3D format
    /// into this texture's (`mtld3d_core::pixel_convert`). Two paths need it.
    /// The cross-format `StretchRect` into an offscreen-plain destination:
    /// neither GPU path serves that one, the 1:1 blit cannot convert and the
    /// render-quad conversion needs a render-target destination. And an
    /// `UpdateSurface` / `UpdateTexture` whose endpoints differ in format,
    /// which D3D9 accepts and converts. Returns false for a pair the codec
    /// does not cover (callers reject unsupported pairs up front) and for a region
    /// no part of which lies in both levels. Same-size only (`src_rect` extent
    /// equals the destination extent), the caller rejects scaling upstream. The
    /// region is clipped to the source and the destination level, so a caller
    /// that paired a source with a smaller destination converts only what the
    /// two share instead of running the row loop off the destination staging.
    /// Every depth slice the two levels share converts, so a volume level
    /// carries its whole depth. Marks the written rectangle of `dst_level`
    /// dirty on success so a later `flush_dirty_mips` uploads the converted
    /// texels.
    pub fn convert_sub_region_from(
        &mut self,
        dst_level: usize,
        src: &Self,
        src_level: usize,
        src_rect: Option<(i32, i32, i32, i32)>,
        dst_point: (i32, i32),
    ) -> bool {
        let (src_fmt, dst_fmt) = (src.d3d_format, self.d3d_format);
        if !pixel_convert::can_convert(src_fmt, dst_fmt) {
            return false;
        }
        let (sw, sh) = (src.mip_width(src_level), src.mip_height(src_level));
        let (rx, ry, rw, rh) = match src_rect {
            None => (0u32, 0u32, sw, sh),
            Some((l, t, r, b)) => {
                if l < 0 || t < 0 || r <= l || b <= t {
                    return false;
                }
                (
                    l.cast_unsigned(),
                    t.cast_unsigned(),
                    (r - l).cast_unsigned(),
                    (b - t).cast_unsigned(),
                )
            }
        };
        let (dx, dy) = (
            dst_point.0.max(0).cast_unsigned(),
            dst_point.1.max(0).cast_unsigned(),
        );
        let (dw, dh) = (self.mip_width(dst_level), self.mip_height(dst_level));
        let (bw, bh) = (self.block_w.max(1), self.block_h.max(1));
        // The same clip the two raw-copy paths run, so neither half of the
        // conversion reaches past its own level: a row running off the
        // destination's right edge would wrap into the next one, and the dirty
        // rectangle recorded below has to describe a real part of the level.
        // Every format this path accepts is one texel per block, so the clip
        // reduces to trimming both rectangles to the extent the levels share.
        let Some((src_rect, dst_rect)) = clip_copy_region(
            DirtyRect {
                x: rx,
                y: ry,
                w: rw,
                h: rh,
            },
            (dx, dy),
            (sw, sh),
            (dw, dh),
            (bw, bh),
        ) else {
            return false;
        };
        // Preserve GPU-only pixels before a partial conversion reaches staging.
        // A volume level is covered only when every one of its slices is.
        let whole = self.write_covers_level(dst_level, dst_rect)
            && self.copy_covers_depth(dst_level, src, src_level);
        if !self.move_subresource_to_staging(0, dst_level, whole) {
            return false;
        }
        if !self.ensure_staging_for_write(dst_level, whole) {
            return false;
        }
        self.prepare_staging_write(0, dst_level, whole);
        let (Some(dst_box), Some(src_box)) =
            (self.staging.get(dst_level), src.staging.get(src_level))
        else {
            return false;
        };
        let src_pitch = src.mip_bytes_per_row(src_level) as usize;
        let dst_pitch = self.mip_bytes_per_row(dst_level) as usize;
        let region = pixel_convert::ConvertRegion {
            src_x: src_rect.x,
            src_y: src_rect.y,
            dst_x: dst_rect.x,
            dst_y: dst_rect.y,
            width: dst_rect.w,
            height: dst_rect.h,
            src_pitch,
            dst_pitch,
            // A volume level is `depth` slices of `pitch * height` bytes laid
            // out back to back; a 2D level is the single-slice case.
            src_slice_pitch: src_pitch * sh as usize,
            dst_slice_pitch: dst_pitch * dh as usize,
            depth: (src.depth >> src_level)
                .max(1)
                .min((self.depth >> dst_level).max(1)) as usize,
        };
        // SAFETY: `src_box` is the source level's whole staging allocation, and
        // `src` is a different texture from `self`, so the two allocations are
        // disjoint and the slice cannot alias the destination's.
        let src_bytes =
            unsafe { std::slice::from_raw_parts(src_box.as_ptr(), src_box.logical_len()) };
        // SAFETY: `dst_box` is this level's whole staging allocation, disjoint
        // from the source's as above, and access is exclusive: D3D9 objects are
        // single-threaded, or serialised by the device `ApiLock` under
        // `D3DCREATE_MULTITHREADED`.
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(dst_box.as_ptr().cast_mut(), dst_box.logical_len())
        };
        if !pixel_convert::convert_region(dst_bytes, dst_fmt, src_bytes, src_fmt, &region) {
            return false;
        }
        self.mark_written_region(dst_level, dst_rect);
        true
    }

    /// Convert one cube face sub-rectangle between cube staging allocations.
    ///
    /// The cube counterpart of [`Self::convert_sub_region_from`], down to the
    /// clip against both levels; a face is a single depth slice.
    pub fn convert_cube_sub_region_from(
        &mut self,
        dst_subresource: (u32, usize),
        src: &Self,
        src_face: u32,
        src_level: usize,
        src_rect: Option<(i32, i32, i32, i32)>,
        dst_point: (i32, i32),
    ) -> bool {
        let (src_fmt, dst_fmt) = (src.d3d_format, self.d3d_format);
        if !pixel_convert::can_convert(src_fmt, dst_fmt) {
            return false;
        }
        let (dst_face, dst_level) = dst_subresource;
        let (Some(dst_index), Some(src_index)) = (
            self.cube_subresource_index(dst_face, dst_level),
            src.cube_subresource_index(src_face, src_level),
        ) else {
            return false;
        };
        let (sw, sh) = (src.mip_width(src_level), src.mip_height(src_level));
        let (rx, ry, rw, rh) = match src_rect {
            None => (0u32, 0u32, sw, sh),
            Some((l, t, r, b)) => {
                if l < 0 || t < 0 || r <= l || b <= t {
                    return false;
                }
                (
                    l.cast_unsigned(),
                    t.cast_unsigned(),
                    (r - l).cast_unsigned(),
                    (b - t).cast_unsigned(),
                )
            }
        };
        let (dx, dy) = (
            dst_point.0.max(0).cast_unsigned(),
            dst_point.1.max(0).cast_unsigned(),
        );
        let (dw, dh) = (self.mip_width(dst_level), self.mip_height(dst_level));
        let (bw, bh) = (self.block_w.max(1), self.block_h.max(1));
        // Same clip as the 2D conversion, so neither half reaches past its own
        // face allocation.
        let Some((src_rect, dst_rect)) = clip_copy_region(
            DirtyRect {
                x: rx,
                y: ry,
                w: rw,
                h: rh,
            },
            (dx, dy),
            (sw, sh),
            (dw, dh),
            (bw, bh),
        ) else {
            return false;
        };
        let whole = self.write_covers_level(dst_level, dst_rect);
        if !self.move_subresource_to_staging(dst_face, dst_level, whole) {
            return false;
        }
        self.prepare_staging_write(dst_face, dst_level, whole);
        let (Some(dst_cube), Some(src_cube)) = (self.cube.as_deref(), src.cube.as_deref()) else {
            return false;
        };
        let (dst_box, src_box) = (&dst_cube.staging[dst_index], &src_cube.staging[src_index]);
        let src_pitch = src.mip_bytes_per_row(src_level) as usize;
        let dst_pitch = self.mip_bytes_per_row(dst_level) as usize;
        let region = pixel_convert::ConvertRegion {
            src_x: src_rect.x,
            src_y: src_rect.y,
            dst_x: dst_rect.x,
            dst_y: dst_rect.y,
            width: dst_rect.w,
            height: dst_rect.h,
            src_pitch,
            dst_pitch,
            src_slice_pitch: src_pitch * sh as usize,
            dst_slice_pitch: dst_pitch * dh as usize,
            depth: 1,
        };
        // SAFETY: `src_box` is the source face's whole staging allocation, and
        // `src` is a different texture from `self`, so the two allocations are
        // disjoint and the slice cannot alias the destination's.
        let src_bytes =
            unsafe { std::slice::from_raw_parts(src_box.as_ptr(), src_box.logical_len()) };
        // SAFETY: `dst_box` is this face's whole staging allocation, disjoint
        // from the source's as above, and access is exclusive: D3D9 objects are
        // single-threaded, or serialised by the device `ApiLock` under
        // `D3DCREATE_MULTITHREADED`.
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(dst_box.as_ptr().cast_mut(), dst_box.logical_len())
        };
        if !pixel_convert::convert_region(dst_bytes, dst_fmt, src_bytes, src_fmt, &region) {
            return false;
        }
        self.mark_cube_written_region(dst_face, dst_level, dst_rect);
        true
    }

    /// Copy a sub-rectangle of raw source bytes into `dst_level`'s CPU staging.
    ///
    /// The bytes are a standalone system-memory offscreen surface's backing,
    /// laid out like a mip: `src_pitch` bytes/row. This is the `UpdateSurface`
    /// path for a `D3DPOOL_SYSTEMMEM` offscreen-plain *source* surface (which is
    /// not texture-backed, so [`Self::copy_sub_region_from`] cannot serve it).
    /// Block-aware, mirroring `copy_sub_region_from`, down to marking only the
    /// written rectangle dirty. Returns false on a missing level or an
    /// out-of-bounds region.
    pub fn copy_bytes_to_staging_region(
        &mut self,
        dst_level: usize,
        src: &SourceImage<'_>,
        src_rect: Option<(i32, i32, i32, i32)>,
        dst_point: (i32, i32),
    ) -> bool {
        let &SourceImage {
            bytes: src_bytes,
            pitch: src_pitch,
            width: src_w,
            height: src_h,
            format: _,
        } = src;
        let (rx, ry, rw, rh) = match src_rect {
            None => (0u32, 0u32, src_w, src_h),
            Some((l, t, r, b)) => {
                if l < 0 || t < 0 || r <= l || b <= t {
                    return false;
                }
                (
                    l.cast_unsigned(),
                    t.cast_unsigned(),
                    (r - l).cast_unsigned(),
                    (b - t).cast_unsigned(),
                )
            }
        };
        if rx + rw > src_w || ry + rh > src_h {
            return false;
        }
        let (dx, dy) = (
            dst_point.0.max(0).cast_unsigned(),
            dst_point.1.max(0).cast_unsigned(),
        );
        // The region has to land inside the destination mip: a row that ran
        // past its right edge would wrap into the next one, and the dirty
        // rectangle recorded below has to describe a real part of the level.
        if dx + rw > self.mip_width(dst_level) || dy + rh > self.mip_height(dst_level) {
            return false;
        }
        // Rejected before the staging is touched: a rename for a write that
        // then never lands would leave the level holding fresh, unwritten pages.
        if src_pitch == 0 {
            return false;
        }
        // Preserve GPU-only pixels before a partial write reaches staging.
        let whole = self.write_covers_level(
            dst_level,
            DirtyRect {
                x: dx,
                y: dy,
                w: rw,
                h: rh,
            },
        );
        if !self.move_subresource_to_staging(0, dst_level, whole) {
            return false;
        }
        if !self.ensure_staging_for_write(dst_level, whole) {
            return false;
        }
        self.prepare_staging_write(0, dst_level, whole);
        let Some(dst_box) = self.staging.get(dst_level) else {
            return false;
        };
        let (bw, bh) = (self.block_w.max(1), self.block_h.max(1));
        let dst_pitch = self.mip_bytes_per_row(dst_level) as usize;
        // A padded row carries bytes past its last block, so the block size
        // comes from the format rather than from the pitch.
        let block_bytes = self.block_bytes.max(1) as usize;
        let rblock_cols = rw.div_ceil(bw) as usize;
        let rblock_rows = rh.div_ceil(bh) as usize;
        let (src_col0, src_row0) = ((rx / bw) as usize, (ry / bh) as usize);
        let (dst_col0, dst_row0) = ((dx / bw) as usize, (dy / bh) as usize);
        let copy_bytes = rblock_cols * block_bytes;
        for br in 0..rblock_rows {
            let s_off = (src_row0 + br) * src_pitch + src_col0 * block_bytes;
            let d_off = (dst_row0 + br) * dst_pitch + dst_col0 * block_bytes;
            if s_off + copy_bytes > src_bytes.len() || d_off + copy_bytes > dst_box.logical_len() {
                return false;
            }
            // SAFETY: `d_off + copy_bytes <= dst_box.logical_len()` (checked); the
            // destination PageBox is distinct from the caller-owned `src_bytes`.
            let dst_ptr = unsafe { dst_box.as_ptr().cast_mut().add(d_off) };
            // SAFETY: `s_off + copy_bytes <= src_bytes.len()` (checked).
            let src_ptr = unsafe { src_bytes.as_ptr().add(s_off) };
            // SAFETY: both ranges are in-bounds (checked above).
            unsafe {
                core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, copy_bytes);
            }
        }
        self.mark_written_region(
            dst_level,
            DirtyRect {
                x: dx,
                y: dy,
                w: rw,
                h: rh,
            },
        );
        true
    }

    /// Copy raw source bytes into one cube face's CPU staging allocation.
    ///
    /// This is the cube destination counterpart to
    /// [`Self::copy_bytes_to_staging_region`].
    pub fn copy_bytes_to_cube_staging_region(
        &mut self,
        dst_face: u32,
        dst_level: usize,
        src: &SourceImage<'_>,
        src_rect: Option<(i32, i32, i32, i32)>,
        dst_point: (i32, i32),
    ) -> bool {
        let Some(dst_index) = self.cube_subresource_index(dst_face, dst_level) else {
            return false;
        };
        let &SourceImage {
            bytes: src_bytes,
            pitch: src_pitch,
            width: src_w,
            height: src_h,
            format: _,
        } = src;
        let (rx, ry, rw, rh) = match src_rect {
            None => (0u32, 0u32, src_w, src_h),
            Some((l, t, r, b)) => {
                if l < 0 || t < 0 || r <= l || b <= t {
                    return false;
                }
                (
                    l.cast_unsigned(),
                    t.cast_unsigned(),
                    (r - l).cast_unsigned(),
                    (b - t).cast_unsigned(),
                )
            }
        };
        if rx + rw > src_w || ry + rh > src_h {
            return false;
        }
        let (dx, dy) = (
            dst_point.0.max(0).cast_unsigned(),
            dst_point.1.max(0).cast_unsigned(),
        );
        if dx + rw > self.mip_width(dst_level) || dy + rh > self.mip_height(dst_level) {
            return false;
        }
        // Rejected before the staging is touched, as in the 2D path.
        if src_pitch == 0 {
            return false;
        }
        let dst_rect = DirtyRect {
            x: dx,
            y: dy,
            w: rw,
            h: rh,
        };
        let whole = self.write_covers_level(dst_level, dst_rect);
        if !self.move_subresource_to_staging(dst_face, dst_level, whole) {
            return false;
        }
        self.prepare_staging_write(dst_face, dst_level, whole);
        let Some(dst_box) = self
            .cube
            .as_deref()
            .and_then(|cube| cube.staging.get(dst_index))
        else {
            return false;
        };
        let (bw, bh) = (self.block_w.max(1), self.block_h.max(1));
        let dst_pitch = self.mip_bytes_per_row(dst_level) as usize;
        // A padded row carries bytes past its last block, so the block size
        // comes from the format rather than from the pitch.
        let block_bytes = self.block_bytes.max(1) as usize;
        let rblock_cols = rw.div_ceil(bw) as usize;
        let rblock_rows = rh.div_ceil(bh) as usize;
        let (src_col0, src_row0) = ((rx / bw) as usize, (ry / bh) as usize);
        let (dst_col0, dst_row0) = ((dx / bw) as usize, (dy / bh) as usize);
        let copy_bytes = rblock_cols * block_bytes;
        for br in 0..rblock_rows {
            let s_off = (src_row0 + br) * src_pitch + src_col0 * block_bytes;
            let d_off = (dst_row0 + br) * dst_pitch + dst_col0 * block_bytes;
            if s_off + copy_bytes > src_bytes.len() || d_off + copy_bytes > dst_box.logical_len() {
                return false;
            }
            // SAFETY: `d_off + copy_bytes <= dst_box.logical_len()` (checked).
            let dst_ptr = unsafe { dst_box.as_ptr().cast_mut().add(d_off) };
            // SAFETY: `s_off + copy_bytes <= src_bytes.len()` (checked).
            let src_ptr = unsafe { src_bytes.as_ptr().add(s_off) };
            // SAFETY: both ranges are in-bounds and cannot overlap.
            unsafe { core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, copy_bytes) };
        }
        self.mark_cube_written_region(dst_face, dst_level, dst_rect);
        true
    }

    /// Copy or convert standalone source bytes into `dst_level`, per the two formats.
    ///
    /// The [`Self::update_sub_region_from`] contract for a source that is not
    /// texture-backed: an identical pair is a raw block copy, and a mismatched
    /// pair the CPU codec covers is re-encoded.
    pub fn update_bytes_to_staging_region(
        &mut self,
        dst_level: usize,
        src: &SourceImage<'_>,
        src_rect: Option<(i32, i32, i32, i32)>,
        dst_point: (i32, i32),
    ) -> bool {
        if src.format == self.d3d_format {
            self.copy_bytes_to_staging_region(dst_level, src, src_rect, dst_point)
        } else {
            self.convert_bytes_to_staging_region(dst_level, src, src_rect, dst_point)
        }
    }

    /// One cube face's [`Self::update_bytes_to_staging_region`].
    pub fn update_bytes_to_cube_staging_region(
        &mut self,
        dst_face: u32,
        dst_level: usize,
        src: &SourceImage<'_>,
        src_rect: Option<(i32, i32, i32, i32)>,
        dst_point: (i32, i32),
    ) -> bool {
        if src.format == self.d3d_format {
            self.copy_bytes_to_cube_staging_region(dst_face, dst_level, src, src_rect, dst_point)
        } else {
            self.convert_bytes_to_cube_staging_region(dst_face, dst_level, src, src_rect, dst_point)
        }
    }

    /// Re-encode a sub-rectangle of standalone source bytes into `dst_level`'s staging.
    ///
    /// The [`Self::convert_sub_region_from`] counterpart for a source that is
    /// a standalone system-memory surface rather than a level of another
    /// texture: one 2D image at its own pitch, so there is a single slice to
    /// walk. Returns false for a pair the codec does not cover and for a
    /// region no part of which lies in both images. Marks the written
    /// rectangle dirty so a later `flush_dirty_mips` uploads the converted
    /// texels.
    pub fn convert_bytes_to_staging_region(
        &mut self,
        dst_level: usize,
        src: &SourceImage<'_>,
        src_rect: Option<(i32, i32, i32, i32)>,
        dst_point: (i32, i32),
    ) -> bool {
        let dst_fmt = self.d3d_format;
        if !pixel_convert::can_convert(src.format, dst_fmt) {
            return false;
        }
        let (dw, dh) = (self.mip_width(dst_level), self.mip_height(dst_level));
        let Some((src_rect, dst_rect)) =
            clip_texel_region(src_rect, dst_point, (src.width, src.height), (dw, dh))
        else {
            return false;
        };
        let whole = self.write_covers_level(dst_level, dst_rect);
        if !self.move_subresource_to_staging(0, dst_level, whole) {
            return false;
        }
        if !self.ensure_staging_for_write(dst_level, whole) {
            return false;
        }
        self.prepare_staging_write(0, dst_level, whole);
        let Some(dst_box) = self.staging.get(dst_level) else {
            return false;
        };
        let dst_pitch = self.mip_bytes_per_row(dst_level) as usize;
        let region = pixel_convert::ConvertRegion {
            src_x: src_rect.x,
            src_y: src_rect.y,
            dst_x: dst_rect.x,
            dst_y: dst_rect.y,
            width: dst_rect.w,
            height: dst_rect.h,
            src_pitch: src.pitch,
            dst_pitch,
            src_slice_pitch: src.pitch * src.height as usize,
            dst_slice_pitch: dst_pitch * dh as usize,
            depth: 1,
        };
        // SAFETY: `dst_box` is this level's whole staging allocation, distinct
        // from the caller-owned source bytes, and access is exclusive: D3D9
        // objects are single-threaded, or serialised by the device `ApiLock`
        // under `D3DCREATE_MULTITHREADED`.
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(dst_box.as_ptr().cast_mut(), dst_box.logical_len())
        };
        if !pixel_convert::convert_region(dst_bytes, dst_fmt, src.bytes, src.format, &region) {
            return false;
        }
        self.mark_written_region(dst_level, dst_rect);
        true
    }

    /// One cube face's [`Self::convert_bytes_to_staging_region`].
    pub fn convert_bytes_to_cube_staging_region(
        &mut self,
        dst_face: u32,
        dst_level: usize,
        src: &SourceImage<'_>,
        src_rect: Option<(i32, i32, i32, i32)>,
        dst_point: (i32, i32),
    ) -> bool {
        let dst_fmt = self.d3d_format;
        if !pixel_convert::can_convert(src.format, dst_fmt) {
            return false;
        }
        let Some(dst_index) = self.cube_subresource_index(dst_face, dst_level) else {
            return false;
        };
        let (dw, dh) = (self.mip_width(dst_level), self.mip_height(dst_level));
        let Some((src_rect, dst_rect)) =
            clip_texel_region(src_rect, dst_point, (src.width, src.height), (dw, dh))
        else {
            return false;
        };
        let whole = self.write_covers_level(dst_level, dst_rect);
        if !self.move_subresource_to_staging(dst_face, dst_level, whole) {
            return false;
        }
        self.prepare_staging_write(dst_face, dst_level, whole);
        let Some(dst_box) = self
            .cube
            .as_deref()
            .and_then(|cube| cube.staging.get(dst_index))
        else {
            return false;
        };
        let dst_pitch = self.mip_bytes_per_row(dst_level) as usize;
        let region = pixel_convert::ConvertRegion {
            src_x: src_rect.x,
            src_y: src_rect.y,
            dst_x: dst_rect.x,
            dst_y: dst_rect.y,
            width: dst_rect.w,
            height: dst_rect.h,
            src_pitch: src.pitch,
            dst_pitch,
            src_slice_pitch: src.pitch * src.height as usize,
            dst_slice_pitch: dst_pitch * dh as usize,
            depth: 1,
        };
        // SAFETY: `dst_box` is this face's whole staging allocation, distinct
        // from the caller-owned source bytes, and access is exclusive: D3D9
        // objects are single-threaded, or serialised by the device `ApiLock`
        // under `D3DCREATE_MULTITHREADED`.
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(dst_box.as_ptr().cast_mut(), dst_box.logical_len())
        };
        if !pixel_convert::convert_region(dst_bytes, dst_fmt, src.bytes, src.format, &region) {
            return false;
        }
        self.mark_cube_written_region(dst_face, dst_level, dst_rect);
        true
    }

    /// Fill a sub-rectangle of `level`'s CPU staging with a repeated `pixel`.
    ///
    /// The `ColorFill` path for a lockable `D3DPOOL_DEFAULT` offscreen-plain
    /// surface: its read-back is a `LockRect` into this CPU staging, which no
    /// path re-reads from the GPU, so the fill has to land here on the calling
    /// thread. One row is splatted at memcpy rate and the rest of the region
    /// copies from it. Uncompressed formats only (`pixel.len()` ==
    /// bytes/pixel; block-compressed `ColorFill` is rejected upstream).
    /// Returns false on a missing level or an out-of-bounds region.
    pub fn fill_staging_region(
        &mut self,
        level: usize,
        ox: u32,
        oy: u32,
        w: u32,
        h: u32,
        pixel: &[u8],
    ) -> bool {
        // A fill is a write: a level whose staging was never materialized (or
        // was dropped after its upload) gets one here, like any first write.
        self.ensure_staging(level);
        if level >= self.staging.len() {
            return false;
        }
        let bpp = pixel.len();
        if bpp == 0 || w == 0 || h == 0 {
            return false;
        }
        let pitch = self.mip_bytes_per_row(level) as usize;
        let run = w as usize * bpp;
        // Every row ends before the last one does, so checking the last row
        // bounds the whole fill before the staging is renamed for it.
        let last_row_end = (oy as usize + h as usize - 1) * pitch + ox as usize * bpp + run;
        if last_row_end > self.staging[level].logical_len() {
            return false;
        }
        let whole = self.write_covers_level(level, DirtyRect { x: ox, y: oy, w, h });
        // The fill is the level's exposure, as any other CPU write is.
        if whole {
            self.staging_overwritten(0, level);
        } else {
            self.expose_staging(0, level);
        }
        self.prepare_staging_write(0, level, whole);
        let Some(box_) = self.staging.get(level) else {
            return false;
        };
        let logical = box_.logical_len();
        let base = box_.as_ptr().cast_mut();
        for row in oy..oy.saturating_add(h) {
            let row_off = row as usize * pitch + ox as usize * bpp;
            if row_off + run > logical {
                return false;
            }
            // SAFETY: `row_off + run <= logical` (checked), so `row_off` is
            // within the allocation.
            let row_ptr = unsafe { base.add(row_off) };
            // SAFETY: `row_ptr..row_ptr+run` is in-bounds (above), no other
            // slice aliases this run, and access is exclusive: D3D9 objects are
            // single-threaded, or serialised by the device `ApiLock` under
            // `D3DCREATE_MULTITHREADED`.
            let dst = unsafe { core::slice::from_raw_parts_mut(row_ptr, run) };
            mtld3d_core::convert::splat_pixel_pattern(dst, pixel);
        }
        true
    }

    /// Drop the link to the owning `DeviceInner` because the device is being released.
    ///
    /// Called for every entry in `live_textures` when the device ends, and for
    /// one made on the ended device when its memory goes.
    /// After this returns:
    ///   - `device_inner == 0` and `device_handle == 0` so no accessor
    ///     can dereference the freed `DeviceInner`;
    ///   - `last_submit_seq[level] == 0` because the seq counter is
    ///     scoped to the encoder we just shut down;
    ///   - `was_uploaded[level]` is preserved so a future
    ///     `rehydrate_for_device` on a new device knows which mips to
    ///     re-mark dirty.
    ///
    /// `dirty_mask` is left alone — it's still a "needs upload" hint.
    pub fn detach_from_device(&mut self) {
        self.device_inner = 0;
        self.device_handle = MetalHandle::NULL;
        self.last_submit_seq.fill(0);
        if let Some(cube) = self.cube.as_deref_mut() {
            cube.last_submit_seq.fill(0);
        }
        self.point_cached_surfaces_at(core::ptr::null_mut());
    }

    /// Whether the application holds the texture itself, not a surface that owns it.
    pub const fn is_held_by_application(&self) -> bool {
        self.flags.contains(TextureFlags::HELD)
            && !self.flags.contains(TextureFlags::OFFSCREEN_PLAIN)
    }

    /// Repoint every cached sub-resource surface at `device_inner`.
    ///
    /// They outlive the app's last `Release` of them, so they travel with the
    /// container across both migration points a `D3DPOOL_MANAGED` texture sees
    /// (`detach_from_device` with null, `rehydrate_for_device` with the adopting
    /// device). Volume level shells hold no device pointer of their own; they
    /// read the container.
    fn point_cached_surfaces_at(&self, device_inner: *mut DeviceInner) {
        if self.flags.contains(TextureFlags::VOLUME_TEXTURE) {
            return;
        }
        for &slot in &self.subresources {
            // SAFETY: a non-zero slot is a live cached sub-resource surface this
            // texture owns (freed only by `finalize_texture`), and `device_inner`
            // is null or the live device this texture has just joined.
            unsafe { crate::surface::set_cached_surface_device(slot, device_inner) };
        }
    }

    /// Which GPU retirement counter this mip's staging must be measured against.
    ///
    /// A blit upload reads the staging from the frame-leading blit command
    /// buffer, which is committed before the draw command buffer and retires
    /// ~a frame earlier, so `upload_coherent_seq` frees the staging sooner. A
    /// mip the encoder writes with a GPU upload pass conservatively waits
    /// for `coherent_seq`, which also covers the upload command buffer.
    /// The predicate mirrors the encoder's upload-path choice, off the same
    /// format pair, mip pitch and device alignment.
    fn staging_coherent_seq(&self, level: usize) -> u64 {
        if self.device_inner == 0 {
            return 0;
        }
        let device = DeviceInner::from_ptr(self.device_inner);
        let takes_upload_pass = mtld3d_core::upload_pass::upload_pass_decode(
            self.d3d_format,
            self.metal_pixel_format,
            self.mip_bytes_per_row[level],
            device.gpu_caps().min_linear_texture_align,
        )
        .is_some();
        let seq = if takes_upload_pass {
            device.coherent_seq_arc()
        } else {
            device.upload_coherent_seq_arc()
        };
        seq.load(Ordering::Acquire)
    }

    /// Build a `TextureInfo` snapshot for upload operations and draw-time stage binding capture.
    pub fn texture_info(&self) -> TextureInfo {
        // Render space: this snapshot is what creates and addresses the Metal
        // texture. `self.width`/`self.height` stay logical for `GetLevelDesc`
        // and for every rect the game supplies. A planar YUV level is backed
        // by a texture of its whole allocation, chroma rows included, which no
        // scale applies to: it is never a render target.
        let (width, height) = self
            .planar_storage_extent()
            .unwrap_or_else(|| self.render_scale.size((self.width, self.height)));
        TextureInfo {
            texture_id: self.texture_id,
            d3d_format: self.d3d_format,
            width,
            height,
            depth: self.depth,
            levels: self.metal_levels(),
            pixel_format: self.metal_pixel_format,
            create_flags: {
                let mut flags = mtld3d_shared::mtl::TextureCreateFlags::empty();
                flags.set(
                    mtld3d_shared::mtl::TextureCreateFlags::HAS_SWIZZLE,
                    self.swizzle.is_some(),
                );
                flags.set(
                    mtld3d_shared::mtl::TextureCreateFlags::TYPE_3D,
                    self.depth > 1,
                );
                flags.set(
                    mtld3d_shared::mtl::TextureCreateFlags::TYPE_CUBE,
                    self.flags.contains(TextureFlags::CUBE),
                );
                flags.set(
                    mtld3d_shared::mtl::TextureCreateFlags::SHARED,
                    self.flags.contains(TextureFlags::SHARED),
                );
                flags
            },
            swizzle: self.swizzle.unwrap_or([Swizzle::Zero; 4]),
            usage_flags: self.usage_flags,
        }
    }

    /// Base, page-aligned length and row stride of one subresource's staging.
    ///
    /// `face` selects a cube subresource, `None` the 2D mip chain. The
    /// destination of a `GetRenderTargetData` / `GetFrontBufferData` copy: the
    /// blit wraps the whole page as its Metal buffer and writes `mip_height`
    /// rows at the returned stride from offset zero, because every subresource
    /// owns its own allocation. The staging is materialized first, so a level
    /// whose backing was released still receives the copy. Staging an upload
    /// still reads is renamed first, keeping its bytes: the call can still be
    /// rejected, or its copy fail, after this returns. `None` when the
    /// subresource does not exist. The caller has settled a read back queued
    /// into the subresource ([`Self::settle_readback`]).
    pub fn readback_staging(&mut self, face: Option<u32>, level: usize) -> Option<(u64, u64, u32)> {
        debug_assert!(
            !self.has_queued_readback(face, level),
            "the caller settles a queued readback first"
        );
        let bytes_per_row = *self.mip_bytes_per_row.get(level)?;
        if let Some(face) = face {
            let index = self.cube_subresource_index(face, level)?;
            self.cube.as_deref()?.staging.get(index)?;
            self.prepare_staging_read_back(face, level, false);
            let page = self.cube.as_deref()?.staging.get(index)?;
            return Some((page.as_ptr() as u64, page.len() as u64, bytes_per_row));
        }
        if level >= self.staging.len() {
            return None;
        }
        self.ensure_staging(level);
        self.prepare_staging_read_back(0, level, false);
        Some((
            self.staging[level].as_ptr() as u64,
            self.staging[level].len() as u64,
            bytes_per_row,
        ))
    }

    const fn cube_subresource_index(&self, face: u32, level: usize) -> Option<usize> {
        if face >= CUBE_FACE_COUNT || level >= self.levels as usize {
            return None;
        }
        Some(face as usize * self.levels as usize + level)
    }

    pub fn cube_is_locked(&self, face: u32, level: usize) -> bool {
        let Some(index) = self.cube_subresource_index(face, level) else {
            return false;
        };
        self.cube.as_deref().is_some_and(|cube| cube.locked[index])
    }

    /// Whether any cube face subresource currently has an outstanding lock.
    #[must_use]
    pub fn cube_any_locked(&self) -> bool {
        self.cube
            .as_deref()
            .is_some_and(|cube| cube.locked.iter().any(|locked| *locked))
    }

    /// Whether any subresource of this texture currently has an outstanding `LockRect`.
    ///
    /// Reads the 2D/volume per-level flags and the cube per-face ones, which is
    /// what `GetDC` gates on: D3D9 rejects it while any part of the resource is
    /// mapped, not merely the sub-resource the call names.
    #[must_use]
    pub fn any_subresource_locked(&self) -> bool {
        self.locked.iter().any(|locked| *locked) || self.cube_any_locked()
    }

    /// Whether a `GetDC` is outstanding on any subresource of this texture.
    ///
    /// D3D9 counts a held device context as a map of the whole resource, so
    /// every `LockRect` entry point is rejected while one is open, whichever
    /// level or face it was taken from.
    #[must_use]
    pub const fn dc_in_use(&self) -> bool {
        self.dc_lock.dc_in_use()
    }

    /// Return the CPU staging pointer and pitches for one cube subresource.
    ///
    /// Used by a parent-backed face surface's `GetDC` path. The pointer remains
    /// valid while the cube texture remains alive and the subresource is not
    /// renamed by a writable `LockRect`.
    pub fn cube_lock_box(&self, face: u32, level: usize) -> Option<(*mut u8, i32, i32)> {
        let index = self.cube_subresource_index(face, level)?;
        let staging = self.cube.as_deref()?.staging.get(index)?;
        let row_pitch = *self.mip_bytes_per_row.get(level)?;
        let block_rows = self.mip_heights.get(level)?.div_ceil(self.block_h.max(1));
        let slice_pitch = row_pitch.saturating_mul(block_rows);
        Some((
            staging.as_ptr().cast_mut(),
            i32::try_from(row_pitch).unwrap_or(i32::MAX),
            i32::try_from(slice_pitch).unwrap_or(i32::MAX),
        ))
    }

    /// The pages behind one cube face level's staging, `None` when the cube has no such level.
    fn cube_staging_pages(&self, face: u32, level: usize) -> Option<&PageBox> {
        let index = self.cube_subresource_index(face, level)?;
        self.cube
            .as_deref()?
            .staging
            .get(index)
            .map(|pages| &**pages)
    }

    /// Mark a cube face as modified through its surface interface.
    ///
    /// The next bind uploads the face, and a later `UpdateTexture` sees the
    /// subresource as source-dirty.
    pub fn mark_cube_surface_dirty(&mut self, face: u32, level: usize) {
        self.mark_cube_update_dirty(face, level, None);
        self.mark_cube_dirty(face, level);
    }

    fn cube_lock_region_ptr(
        &mut self,
        face: u32,
        level: usize,
        rect: Option<DirtyRect>,
        flags: u32,
    ) -> Option<(*mut u8, u32)> {
        let index = self.cube_subresource_index(face, level)?;
        let (pitch, offset) = mtld3d_core::texture_staging::level_lock_layout(
            self.d3d_format,
            rect,
            self.mip_bytes_per_row[level],
            (self.block_w, self.block_h, self.block_bytes),
        );
        let staging_len = self.cube.as_deref()?.staging[index].logical_len();
        assert!(
            offset < staging_len,
            "cube LockRect offset {offset} >= face {face} level {level} length {staging_len}"
        );

        if flags & D3DLOCK_READONLY != 0 {
            let base = self.cube.as_deref()?.staging[index].as_ptr().cast_mut();
            // SAFETY: `offset` was checked against the logical staging length.
            return Some((unsafe { base.add(offset) }, pitch));
        }

        let coherent_seq = self.staging_coherent_seq(level);
        let last_submit_seq = self.cube.as_deref()?.last_submit_seq[index];
        // Pages no upload reads take the lock in place whatever the flags
        // (`decide_lock_action` answers `WriteInPlace` without a reader), so
        // the full write facts are gathered only for pages one still reads.
        let contended = is_in_flight(last_submit_seq, coherent_seq)
            || self.cube.as_deref()?.staging[index].has_readers();
        let action = if contended {
            let mut write = self.staging_write_facts(face, level)?;
            write.insert(StagingWrite::HAS_READERS);
            decide_lock_action(&write, flags, self.d3d_pool, rect, self.mip_shape(level))
        } else {
            LockAction::WriteInPlace
        };
        let device_inner = self.device_inner;
        let base = match action {
            LockAction::WriteInPlace => {
                // In place over a reader only when every upload reading the
                // pages is this frame's and no GPU operation on the cube was
                // recorded since, which is counted (see `lock_region_ptr`).
                if !contended {
                    // The write lands on pages no upload reads, so the next
                    // GPU use is the first that can see it, as for any writer.
                    self.note_unread_staging(face, level);
                } else if device_inner != 0 {
                    DeviceInner::from_ptr(device_inner)
                        .perf_mut()
                        .bump_texture_write_in_place_unseen();
                }
                self.cube.as_deref()?.staging[index].as_ptr().cast_mut()
            }
            LockAction::FreshBox { preserve } => {
                let base = self.rename_cube_staging(face, level, preserve);
                self.note_unread_staging(face, level);
                base
            }
        };
        // SAFETY: `offset` was checked against the logical staging length.
        Some((unsafe { base.add(offset) }, pitch))
    }

    /// Rename one cube face level's staging while earlier uploads retain the old allocation.
    ///
    /// The cube counterpart of [`Self::rename_staging`]: the face level gets
    /// fresh pages, carrying every logical byte of the old ones for
    /// `PreserveKind::Cpu`, and the old pages stay with whichever uploads
    /// still read them.
    fn rename_cube_staging(&mut self, face: u32, level: usize, preserve: PreserveKind) -> *mut u8 {
        debug_assert!(
            !self.has_queued_readback(Some(face), level),
            "a queued readback settles before its staging moves"
        );
        let index = self
            .cube_subresource_index(face, level)
            .expect("validated cube subresource");
        let device_inner = self.device_inner;
        let texture_id = self.texture_id;
        if preserve == PreserveKind::Cpu {
            self.snapshot_staging |= self.observed_bit(face, level);
        }
        mtld3d_shared::log_once_trace_by!(
            target: TEX_TRACE_TARGET,
            key: (texture_id.raw() << 8)
                | (index as u64 & 0x7f)
                | (u64::from(preserve == PreserveKind::Cpu) << 7),
            "cube {texture_id:#x} face {face} mip {level} staging rename preserve={}",
            preserve_label(preserve)
        );
        let cube = self.cube.as_deref_mut().expect("cube storage");
        let mip_len = cube.staging[index].logical_len();
        let old = core::mem::replace(
            &mut cube.staging[index],
            Arc::new(take_staging_for(device_inner, mip_len)),
        );
        if preserve == PreserveKind::Cpu {
            let dst = Arc::get_mut(&mut cube.staging[index])
                .expect("fresh cube staging Arc is unique")
                .as_mut_ptr();
            // SAFETY: old and new cube staging allocations are disjoint
            // and both contain `mip_len` logical bytes.
            unsafe { core::ptr::copy_nonoverlapping(old.as_ptr(), dst, mip_len) };
        }
        retire_staging(device_inner, old);
        if device_inner != 0 {
            let mut perf = DeviceInner::from_ptr(device_inner).perf_mut();
            match preserve {
                PreserveKind::None => perf.bump_texture_discard(),
                PreserveKind::Cpu => perf.bump_texture_preserve_cpu(),
            }
            perf.bump_texture_rename();
        }
        cube.last_submit_seq[index] = 0;
        Arc::get_mut(&mut cube.staging[index])
            .expect("fresh cube staging Arc is unique")
            .as_mut_ptr()
    }

    /// Move a subresource's staging off pages an upload still reads, ahead of a CPU write.
    ///
    /// Every upload scheduled for the subresource holds a read of its pages
    /// until it retires, and a replay reads them again. The write moves to
    /// fresh pages when a GPU operation on the texture was recorded after one
    /// of those uploads (see `observed_staging`): that operation has to see
    /// the bytes the upload was scheduled with. The fresh pages are bare for a
    /// write covering the whole level and carry the rest of the level for a
    /// partial one; for a volume level, whole means every depth slice.
    ///
    /// The write lands in place only when every pending upload of the pages
    /// was scheduled in the frame still being recorded and no GPU operation on
    /// the texture was recorded since. The encoder replays a frame only after
    /// it is handed off, so nothing reads the pages while this thread writes
    /// them; each pending upload then reads the newest bytes, and nothing
    /// recorded between the uploads and this write can see the version it
    /// replaces. An upload of an earlier frame may be replaying on the encoder
    /// thread at this moment, so pages it reads are renamed like observed
    /// ones. So are the pages of a render-target or depth texture, which the
    /// passes it is attached to use unrecorded, and a read back from the GPU.
    /// A subresource the game holds mapped, through a `LockRect` or a device
    /// context, is written in place whatever its readers: its pointer aliases
    /// the current pages, and what the game writes through it has to land in
    /// the pages the unmap publishes. `face` is a cube face index and zero for
    /// every other texture kind.
    fn prepare_staging_write(&mut self, face: u32, level: usize, whole_level: bool) {
        self.move_staging_off_readers(face, level, whole_level, false);
    }

    /// [`Self::prepare_staging_write`] for a read back into the subresource from the GPU.
    ///
    /// A read back renames staging an upload still reads whether or not a GPU
    /// operation was recorded since: it is itself one, and its copy runs on the
    /// GPU while an earlier submission's upload may still read the pages.
    fn prepare_staging_read_back(&mut self, face: u32, level: usize, whole_level: bool) {
        self.move_staging_off_readers(face, level, whole_level, true);
    }

    /// The bit `observed_staging` keeps for one subresource.
    ///
    /// Zero for a subresource past the mask, which the callers read as seen.
    fn observed_bit(&self, face: u32, level: usize) -> u128 {
        let index = if self.cube.is_some() {
            self.cube_subresource_index(face, level)
        } else {
            Some(level)
        };
        index
            .and_then(|index| u32::try_from(index).ok())
            .and_then(|index| 1u128.checked_shl(index))
            .unwrap_or(0)
    }

    /// Zero `(face, level)`'s staging at its first exposure, if it still holds what it was given.
    ///
    /// Every path that hands the staging to the application, reads it as a
    /// copy source or uploads it calls this first (see `unzeroed_staging`).
    /// A set bit means no upload has read the box, so this thread owns it
    /// alone and the memset lands in place. `face` is a cube face index and
    /// zero for every other texture kind.
    pub fn expose_staging(&mut self, face: u32, level: usize) {
        let bit = self.observed_bit(face, level);
        if self.unzeroed_staging & bit == 0 {
            return;
        }
        self.unzeroed_staging &= !bit;
        if let Some(page) = self.unexposed_staging_page(face, level) {
            page.zero_logical();
        }
    }

    /// The staging box of `(face, level)` while no other owner holds it.
    ///
    /// For the zeroing of a subresource no upload has read yet, whose box
    /// therefore has no other owner. `None`, warned once, breaks that
    /// invariant, and the box is left as allocated.
    fn unexposed_staging_page(&mut self, face: u32, level: usize) -> Option<&mut PageBox> {
        let slot = if self.cube.is_some() {
            let index = self.cube_subresource_index(face, level);
            self.cube
                .as_deref_mut()
                .zip(index)
                .and_then(|(cube, index)| cube.staging.get_mut(index))
        } else {
            self.staging.get_mut(level)
        };
        let page = slot.and_then(Arc::get_mut);
        if page.is_none() {
            mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                "texture staging: an unexposed level is shared → left as allocated");
        }
        page
    }

    /// [`Self::expose_staging`] for every subresource, ahead of a copy that may read any of them.
    pub fn expose_all_staging(&mut self) {
        // The bit index is `cube_subresource_index` for a cube, face-major, and
        // the level otherwise.
        let levels = self.levels.max(1) as usize;
        let mut remaining = self.unzeroed_staging;
        while remaining != 0 {
            let index = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            let (face, level) = if self.cube.is_some() {
                (
                    u32::try_from(index / levels).expect("a cube face index fits u32"),
                    index % levels,
                )
            } else {
                (0, index)
            };
            self.expose_staging(face, level);
        }
    }

    /// Record that a write is about to define every byte of `(face, level)`'s staging.
    ///
    /// The write is the subresource's first exposure and leaves nothing of what
    /// the allocator handed out, so the memset is skipped.
    fn staging_overwritten(&mut self, face: u32, level: usize) {
        let bit = self.observed_bit(face, level);
        self.unzeroed_staging &= !bit;
    }

    /// Record that a GPU operation on this texture follows every upload scheduled so far.
    ///
    /// Called where a draw's stage walk, a vertex texture bind, a `StretchRect`
    /// or `ColorFill` endpoint, a read of the texture back, a depth resolve
    /// into it or a mip generation flushes its dirty levels. One store: every
    /// subresource is marked, since the operation may read any of them.
    pub const fn note_gpu_use(&mut self) {
        self.observed_staging = u128::MAX;
    }

    /// What a CPU write of `(face, level)` would find on its staging pages right now.
    ///
    /// Every fact [`decide_staging_write`] reads except the two the writer
    /// knows itself, `WHOLE_LEVEL` and a read back's `ALWAYS_RENAME`: whether
    /// the game holds the subresource mapped, whether an upload still reads
    /// the pages, whether the latest upload belongs to the frame being
    /// recorded, whether a GPU operation on the texture was recorded since,
    /// and whether passes the texture is attached to use it unrecorded.
    /// `None` for a cube face past the chain.
    fn staging_write_facts(&self, face: u32, level: usize) -> Option<StagingWrite> {
        let (mapped, has_readers, last_upload_seq) = match self.cube.as_deref() {
            Some(cube) => {
                let index = self.cube_subresource_index(face, level)?;
                (
                    cube.locked.get(index).copied().unwrap_or(false),
                    cube.staging
                        .get(index)
                        .is_some_and(|staging| staging.has_readers()),
                    cube.last_submit_seq.get(index).copied(),
                )
            }
            None => (
                self.locked.get(level).copied().unwrap_or(false),
                self.staging
                    .get(level)
                    .is_some_and(|staging| staging.has_readers()),
                self.last_submit_seq.get(level).copied(),
            ),
        };
        let bit = self.observed_bit(face, level);
        let same_frame = self.device_inner != 0
            && last_upload_seq == Some(DeviceInner::from_ptr(self.device_inner).current_seq());
        // A render target or depth texture is read and written by the passes
        // it is attached to, and a shared texture by the other runtime, none
        // of which a stage walk records.
        let attached = drawn_on_gpu(self.d3d_usage, self.flags)
            || self.d3d_usage & mtld3d_types::D3DUSAGE_DEPTHSTENCIL != 0;
        let mut write = StagingWrite::empty();
        write.set(StagingWrite::MAPPED, mapped);
        write.set(StagingWrite::HAS_READERS, has_readers);
        write.set(StagingWrite::SAME_FRAME, same_frame);
        write.set(
            StagingWrite::OBSERVED,
            bit == 0 || self.observed_staging & bit != 0,
        );
        write.set(StagingWrite::ALWAYS_RENAME, attached);
        Some(write)
    }

    /// Note that a write of `(face, level)` landed on pages no upload reads.
    ///
    /// The next GPU use of the texture is then the first that can see what
    /// lands in them, so the subresource's observed bit starts over.
    fn note_unread_staging(&mut self, face: u32, level: usize) {
        let bit = self.observed_bit(face, level);
        self.observed_staging &= !bit;
    }

    fn move_staging_off_readers(
        &mut self,
        face: u32,
        level: usize,
        whole_level: bool,
        always: bool,
    ) {
        if self.dc_in_use() {
            return;
        }
        let Some(mut write) = self.staging_write_facts(face, level) else {
            return;
        };
        if !write.intersects(StagingWrite::MAPPED.union(StagingWrite::HAS_READERS)) {
            self.note_unread_staging(face, level);
        }
        if always {
            write.insert(StagingWrite::ALWAYS_RENAME);
        }
        write.set(StagingWrite::WHOLE_LEVEL, whole_level);
        let LockAction::FreshBox { preserve } = decide_staging_write(&write) else {
            return;
        };
        if self.cube.is_some() {
            self.rename_cube_staging(face, level, preserve);
        } else {
            self.rename_staging(level, preserve);
        }
        self.note_unread_staging(face, level);
    }

    fn cube_stash_lock(
        &mut self,
        face: u32,
        level: usize,
        read_only: bool,
        no_dirty: bool,
        rect: Option<DirtyRect>,
    ) {
        let index = self
            .cube_subresource_index(face, level)
            .expect("validated cube subresource");
        let published = self.published_lock_rect(rect);
        let cube = self.cube.as_deref_mut().expect("cube storage");
        cube.current_lock_readonly[index] = read_only;
        cube.current_lock_no_dirty[index] = no_dirty;
        cube.current_lock_rect[index] = published;
        cube.locked[index] = true;
    }

    /// The region a lock of `rect` publishes when it ends, `None` for the whole level.
    ///
    /// A format that locks a byte per texel (`format::locks_byte_per_texel`)
    /// hands out a pointer that does not address the rect's own blocks, so
    /// its writes may land in any block of the level and the whole level is
    /// published. Every other format publishes the rect it locked.
    const fn published_lock_rect(&self, rect: Option<DirtyRect>) -> Option<DirtyRect> {
        if mtld3d_core::format::locks_byte_per_texel(self.d3d_format) {
            None
        } else {
            rect
        }
    }

    /// Consume the state `cube_stash_lock` left for one face level.
    ///
    /// Returns `(read_only, no_dirty, was_locked, was_uploaded, lock_rect)`.
    fn cube_take_lock(
        &mut self,
        face: u32,
        level: usize,
    ) -> (bool, bool, bool, bool, Option<DirtyRect>) {
        let index = self
            .cube_subresource_index(face, level)
            .expect("validated cube subresource");
        let cube = self.cube.as_deref_mut().expect("cube storage");
        let was_locked = core::mem::take(&mut cube.locked[index]);
        let read_only = core::mem::take(&mut cube.current_lock_readonly[index]);
        let no_dirty = core::mem::take(&mut cube.current_lock_no_dirty[index]);
        let rect = core::mem::take(&mut cube.current_lock_rect[index]);
        let was_uploaded = cube.was_uploaded[index];
        (read_only, no_dirty, was_locked, was_uploaded, rect)
    }

    fn mark_cube_dirty(&mut self, face: u32, level: usize) {
        if level >= (self.levels as usize).min(32) || face >= CUBE_FACE_COUNT {
            return;
        }
        let index = self.cube_subresource_index(face, level);
        let cube = self.cube.as_deref_mut().expect("cube storage");
        cube.dirty_masks[face as usize] |= 1 << level;
        if let Some(index) = index {
            cube.pending_upload_rects[index] = None;
        }
        // Preserve the established single-load fast gate. Face selection is
        // deferred to `flush_dirty_mips_slow` after this aggregate bit fires.
        self.dirty_mask |= 1 << level;
    }

    /// The cube form of `mark_mip_dirty_rect`: dirty one face level for `rect` of it.
    ///
    /// A face level already dirty for its whole extent stays whole; partial
    /// marks union. Cubes never release their staging, so there is no coverage
    /// to feed.
    fn mark_cube_dirty_rect(&mut self, face: u32, level: usize, rect: DirtyRect) {
        if level >= (self.levels as usize).min(32) || face >= CUBE_FACE_COUNT {
            return;
        }
        let Some(index) = self.cube_subresource_index(face, level) else {
            return;
        };
        let cube = self.cube.as_deref_mut().expect("cube storage");
        let already_full = cube.dirty_masks[face as usize] & (1 << level) != 0
            && cube.pending_upload_rects[index].is_none();
        cube.dirty_masks[face as usize] |= 1 << level;
        if !already_full {
            cube.pending_upload_rects[index] =
                Some(cube.pending_upload_rects[index].map_or(rect, |cur| cur.union(rect)));
        }
        self.dirty_mask |= 1 << level;
    }

    /// The cube form of `mark_written_region`.
    fn mark_cube_written_region(&mut self, face: u32, level: usize, rect: DirtyRect) {
        self.level_authority.staging_wrote(face, level);
        self.mark_cube_declined_upload(face, level, rect);
    }

    /// The cube form of `mark_declined_upload`: the dirty marks of `mark_cube_written_region`.
    fn mark_cube_declined_upload(&mut self, face: u32, level: usize, rect: DirtyRect) {
        if self.write_covers_level(level, rect) {
            self.mark_cube_dirty(face, level);
        } else {
            self.mark_cube_dirty_rect(face, level, rect);
        }
    }

    fn mark_cube_update_dirty(&mut self, face: u32, level: usize, rect: Option<DirtyRect>) {
        let Some(index) = self.cube_subresource_index(face, level) else {
            return;
        };
        let add =
            rect.unwrap_or_else(|| DirtyRect::full(self.mip_width(level), self.mip_height(level)));
        let cube = self.cube.as_deref_mut().expect("cube storage");
        cube.update_dirty[index] = Some(cube.update_dirty[index].map_or(add, |cur| cur.union(add)));
    }

    /// Return a pointer into the staging buffer for `LockRect`.
    ///
    /// READONLY is a fast-path: the game promised it won't write, so
    /// two readers (the game + any in-flight GPU blit sourcing from
    /// `pending_blit_retention`'s Arc clone) can share the same
    /// backing Box with no race. Return `as_ptr()` directly: no
    /// rename, no allocation, no preserve memcpy. The pointer is cast
    /// to `*mut u8` only to satisfy the shared signature; the lock
    /// contract forbids writes through it.
    ///
    /// Writable locks delegate the policy decision to
    /// `decide_lock_action` in `mtld3d-core`, fed the same facts every
    /// other CPU write of the level gathers (`staging_write_facts`).
    /// `WriteInPlace` returns `as_ptr() as *mut u8` (the same cast READONLY
    /// uses): either no upload reads the pages, or every upload reading them
    /// is this frame's and nothing recorded since can see the version the
    /// write replaces. `FreshBox { preserve }` allocates a fresh Box and
    /// applies the requested preserve, and the old `Arc<PageBox>` stays with
    /// the uploads that read it until they retire.
    fn lock_region_ptr(
        &mut self,
        level: usize,
        rect: Option<DirtyRect>,
        flags: u32,
    ) -> Option<(*mut u8, u32, usize)> {
        if self.d3d_pool == D3DPOOL_DEFAULT && self.d3d_usage & D3DUSAGE_DYNAMIC == 0 {
            DEFAULT_STATIC_LOCKS.fetch_add(1, Ordering::Relaxed);
        }
        if !self.ensure_staging_for_lock(level, flags) {
            return None;
        }
        let (pitch, offset) = mtld3d_core::texture_staging::level_lock_layout(
            self.d3d_format,
            rect,
            self.mip_bytes_per_row[level],
            (self.block_w, self.block_h, self.block_bytes),
        );
        // Invariant: the Lock pointer must land strictly within the
        // staging Box. We hand the game a raw `*mut c_void` through
        // `D3DLOCKED_RECT.bits`, so Rust's bounds-checking is no help
        // past this point — the game then writes via `rep movsd`
        // outside our control. A bad offset here would surface as
        // either an `0xC0000005` access violation (page unmapped) or
        // as snmalloc-metadata corruption on an unrelated free much
        // later. Catch at construction.
        // `logical_len`, not `len()` — the page-padded tail is owned by
        // the PageBox but contains no mip data, so the overshoot
        // assertion must trip on a write past the actual mip bytes
        // (otherwise DXT compressed-format offset bugs land as snmalloc
        // metadata corruption visible only at a much later free).
        let staging_len = self.staging[level].logical_len();
        assert!(
            offset < staging_len,
            "texture LockRect offset {offset} >= staging[{level}].logical_len() {staging_len} \
             (mip={mw}×{mh}, pitch={pitch}, block={bw}×{bh}×{bb}, rect={rect:?})",
            mw = self.mip_widths[level],
            mh = self.mip_heights[level],
            bw = self.block_w,
            bh = self.block_h,
            bb = self.block_bytes,
        );

        if flags & D3DLOCK_READONLY != 0 {
            // Shared-reader fast path. No rename, no preserve memcpy.
            // Caller must honour the READONLY contract.
            let base = self.staging[level].as_ptr().cast_mut();
            // SAFETY: `offset` is the byte offset of the locked sub-rect
            // within the staging mip, computed and bounds-checked by
            // `decide_lock_action`; the staging `PageBox` holds at least
            // `offset + locked_bytes` bytes.
            let ptr = unsafe { base.add(offset) };
            return Some((ptr, pitch, offset));
        }

        // `device_inner == 0` after `detach_from_device` — texture is
        // between devices (post-Release, pre-rehydrate). Treat as "no GPU
        // activity": next bind on a new device will rehydrate and
        // re-upload, so an in-place write here is sound.
        //
        // The staging Box is read by the upload, not by draws; which
        // command buffer that upload rides decides which retirement counter
        // frees it. See `staging_coherent_seq`.
        let coherent_seq = self.staging_coherent_seq(level);
        // Pages no upload reads take the lock in place whatever the flags
        // (`decide_lock_action` answers `WriteInPlace` without a reader), so
        // the full write facts are gathered only for pages one still reads.
        let contended = is_in_flight(self.last_submit_seq[level], coherent_seq)
            || self.staging[level].has_readers();
        let action = if !contended {
            LockAction::WriteInPlace
        } else if self.flags.contains(TextureFlags::DEPTH_FORMAT) {
            LockAction::FreshBox {
                preserve: if flags & D3DLOCK_DISCARD == 0 {
                    PreserveKind::Cpu
                } else {
                    PreserveKind::None
                },
            }
        } else {
            let mut write = self.staging_write_facts(0, level)?;
            write.insert(StagingWrite::HAS_READERS);
            decide_lock_action(&write, flags, self.d3d_pool, rect, self.mip_shape(level))
        };

        let base: *mut u8 = match action {
            LockAction::WriteInPlace => {
                // No rename, no preserve: the same primitive as the
                // READONLY fast path above. `PageBox` exposes only
                // raw-pointer accessors, so no Rust `&[u8]` borrow of the
                // bytes lives across this cast. Encoder operations hold Arc
                // clones to keep the staging alive while they wrap it; they
                // never borrow the bytes themselves.
                //
                // With a reader this is an upload of this frame no GPU
                // operation has seen: counted, since each one is a write
                // that lands in pages an upload will carry.
                if !contended {
                    // The write lands on pages no upload reads, so the next
                    // GPU use is the first that can see it, as for any writer.
                    self.note_unread_staging(0, level);
                } else if self.device_inner != 0 {
                    DeviceInner::from_ptr(self.device_inner)
                        .perf_mut()
                        .bump_texture_write_in_place_unseen();
                }
                self.staging[level].as_ptr().cast_mut()
            }
            LockAction::FreshBox { preserve } => {
                let base = self.rename_staging(level, preserve);
                self.note_unread_staging(0, level);
                base
            }
        };

        // SAFETY: `offset` is the byte offset of the locked sub-rect
        // within the staging mip, computed and bounds-checked by
        // `decide_lock_action`; `base` is the staging-mip allocation
        // (either in-place or freshly renamed) and holds at least
        // `offset + locked_bytes` bytes.
        let ptr = unsafe { base.add(offset) };
        Some((ptr, pitch, offset))
    }

    /// Rename one mip's staging while earlier uploads retain the old allocation.
    fn rename_staging(&mut self, level: usize, preserve: PreserveKind) -> *mut u8 {
        debug_assert!(
            !self.has_queued_readback(None, level),
            "a queued readback settles before its staging moves"
        );
        mtld3d_shared::log_once_trace_by!(
            target: TEX_TRACE_TARGET,
            key: (self.texture_id.raw() << 8)
                | (level as u64 & 0x7f)
                | (u64::from(preserve == PreserveKind::Cpu) << 7),
            "tex {:#x} mip {level} staging rename preserve={}",
            self.texture_id.raw(),
            preserve_label(preserve)
        );
        // Copy only logical mip bytes, excluding the page-padded tail.
        let mip_len = self.staging[level].logical_len();
        let fresh = take_staging_for(self.device_inner, mip_len);
        let old = core::mem::replace(&mut self.staging[level], Arc::new(fresh));
        // A detached texture has no live device profiling state.
        let dev_inner_raw = self.device_inner;
        let perf_attached = dev_inner_raw != 0;
        match preserve {
            PreserveKind::None => {
                // A whole-level DISCARD: the game promised to
                // rewrite every byte before reading any. The
                // fresh allocation carries none of the old
                // pixels, so the written union starts over.
                self.reset_staging_coverage(level);
                if perf_attached {
                    DeviceInner::from_ptr(dev_inner_raw)
                        .perf_mut()
                        .bump_texture_discard();
                }
            }
            PreserveKind::Cpu => {
                // A later lock or whole-mip upload can read bytes outside
                // the write region, so preserve every logical byte across
                // all depth slices. The old Arc keeps the source live.
                self.snapshot_staging |= self.observed_bit(0, level);
                if perf_attached {
                    DeviceInner::from_ptr(dev_inner_raw)
                        .perf_mut()
                        .bump_texture_preserve_cpu();
                }
                let dst = Arc::get_mut(&mut self.staging[level])
                    .expect("fresh Arc is unique")
                    .as_mut_ptr();
                // SAFETY: `old` and `dst` are distinct `PageBox`
                // allocations of `mip_len` bytes (logical mip
                // size); ranges don't alias.
                unsafe {
                    core::ptr::copy_nonoverlapping(old.as_ptr(), dst, mip_len);
                }
            }
        }
        retire_staging(dev_inner_raw, old);
        if perf_attached {
            DeviceInner::from_ptr(dev_inner_raw)
                .perf_mut()
                .bump_texture_rename();
        }
        // The new allocation has never been queued for an upload.
        self.last_submit_seq[level] = 0;
        Arc::get_mut(&mut self.staging[level])
            .expect("fresh Arc is unique")
            .as_mut_ptr()
    }

    fn stash_lock(
        &mut self,
        level: usize,
        read_only: bool,
        no_dirty: bool,
        rect: Option<DirtyRect>,
    ) {
        self.current_lock_readonly[level] = read_only;
        self.current_lock_no_dirty[level] = no_dirty;
        self.current_lock_rect[level] = self.published_lock_rect(rect);
        self.locked[level] = true;
    }

    /// Consume the state stashed by `stash_lock` at `UnlockRect` time.
    ///
    /// Returns `(was_read_only, no_dirty_update, was_properly_locked, lock_rect)`.
    fn take_lock(&mut self, level: usize) -> (bool, bool, bool, Option<DirtyRect>) {
        let was_locked = core::mem::take(&mut self.locked[level]);
        let read_only = core::mem::take(&mut self.current_lock_readonly[level]);
        let no_dirty = core::mem::take(&mut self.current_lock_no_dirty[level]);
        let rect = core::mem::take(&mut self.current_lock_rect[level]);
        (read_only, no_dirty, was_locked, rect)
    }

    /// The `D3DLOCK_*` bits a Lock of `level` is served with.
    ///
    /// See `honoured_lock_flags`. A dropped `D3DLOCK_DISCARD` or
    /// `D3DLOCK_NOOVERWRITE` is logged once per texture: the game asked for a
    /// flag it does not get, which is what D3D9 gives it too, but the line is
    /// where to look when its writes come out wrong.
    fn served_lock_flags(&self, level: usize, rect: Option<DirtyRect>, flags: u32) -> u32 {
        let served = honoured_lock_flags(flags, self.d3d_pool, rect, self.mip_shape(level));
        let dropped = flags & !served;
        if dropped & D3DLOCK_NOOVERWRITE != 0 {
            mtld3d_shared::log_once_info_by!(
                target: TEX_TRACE_TARGET,
                key: self.texture_id.raw(),
                "tex {:#x}: D3DLOCK_NOOVERWRITE is not a texture lock flag and is ignored, the \
                 lock is served as a plain one",
                self.texture_id.raw()
            );
        }
        if dropped & D3DLOCK_DISCARD != 0 {
            let shape = if self.d3d_pool == D3DPOOL_DEFAULT {
                "partial"
            } else {
                "non-default-pool"
            };
            mtld3d_shared::log_once_info_by!(
                target: TEX_TRACE_TARGET,
                key: self.texture_id.raw(),
                "tex {:#x}: D3DLOCK_DISCARD on a {shape} lock is ignored, the level keeps its \
                 contents",
                self.texture_id.raw()
            );
        }
        served
    }

    /// The mip and block dimensions of `level`, as the lock decision reads them.
    fn mip_shape(&self, level: usize) -> MipShape {
        MipShape {
            mip_w: self.mip_widths[level],
            mip_h: self.mip_heights[level],
            block_w: self.block_w,
            block_h: self.block_h,
        }
    }

    /// Whether `level` is currently mapped (`LockRect` held).
    ///
    /// Used by an offscreen-plain surface's `UnlockRect` to reject an
    /// unlock-without-lock.
    pub fn is_level_locked(&self, level: usize) -> bool {
        self.locked.get(level).copied().unwrap_or(false)
    }

    /// Set `level`'s bit in `dirty_mask`; the next bind-time flush re-uploads the mip.
    ///
    /// An out-of-range `level` is ignored, mirroring the bounds tolerance
    /// the format-conversion call sites relied on when this was a
    /// `Vec<bool>` written through `get_mut`.
    pub fn mark_mip_dirty(&mut self, level: usize) {
        if level < (self.levels as usize).min(32) {
            self.mark_upload_whole(level);
            if let Some(coverage) = self.staging_coverage.get_mut(level) {
                coverage.mark_full();
            }
        }
    }

    /// Mark `level` dirty for only `rect` of it (see `pending_upload_rects`).
    ///
    /// A level already dirty for its whole mip stays whole; partial marks
    /// union.
    pub fn mark_mip_dirty_rect(&mut self, level: usize, rect: DirtyRect) {
        if level >= (self.levels as usize).min(32) {
            return;
        }
        let (level_w, level_h) = (self.mip_widths[level], self.mip_heights[level]);
        if let Some(coverage) = self.staging_coverage.get_mut(level) {
            coverage.add(rect, level_w, level_h);
        }
        self.mark_upload_rect(level, rect);
    }

    /// Schedule a whole-level upload of in-range `level` without recording a staging write.
    fn mark_upload_whole(&mut self, level: usize) {
        self.dirty_mask |= 1 << level;
        if let Some(slot) = self.pending_upload_rects.get_mut(level) {
            *slot = None;
        }
    }

    /// Mark every level of a new texture that owes the GPU an upload dirty, whole.
    ///
    /// The levels the application addresses, every cube face of them, when
    /// [`new_levels_owe_upload`] says the texture owes them one. An
    /// `AUTOGENMIPMAP` texture addresses level 0 alone; the upload that
    /// carries it regenerates the levels below it. Nothing is recorded as
    /// written: the staging still holds what nothing wrote, which its first
    /// exposure zeroes.
    fn mark_new_levels_dirty(&mut self) {
        if !new_levels_owe_upload(self.d3d_usage, self.flags) {
            return;
        }
        let levels = (self.app_level_count() as usize).min(u32::BITS as usize);
        for level in 0..levels {
            if self.cube.is_some() {
                for face in 0..CUBE_FACE_COUNT {
                    self.mark_cube_dirty(face, level);
                }
            } else {
                self.mark_upload_whole(level);
            }
        }
    }

    /// Schedule an upload of `rect` of in-range `level` without recording a staging write.
    ///
    /// A level already dirty for its whole mip stays whole; partial marks
    /// union.
    fn mark_upload_rect(&mut self, level: usize, rect: DirtyRect) {
        let already_full = self.dirty_mask & (1 << level) != 0
            && self
                .pending_upload_rects
                .get(level)
                .copied()
                .flatten()
                .is_none();
        self.dirty_mask |= 1 << level;
        if already_full {
            return;
        }
        if let Some(slot) = self.pending_upload_rects.get_mut(level) {
            *slot = Some(slot.map_or(rect, |cur| cur.union(rect)));
        }
    }

    /// Mark the rectangle a staging write covered dirty, narrowing where it can.
    ///
    /// A write covering the whole destination level marks it whole; a partial
    /// one narrows the upload to the written union, which the scheduler widens
    /// back to the whole level for a subresource's first upload where
    /// [`Self::upload_rect`] says so. Volume levels always mark whole: the
    /// upload path has no sub-rect form for them.
    fn mark_written_region(&mut self, level: usize, rect: DirtyRect) {
        self.level_authority.staging_wrote(0, level);
        if self.write_covers_level(level, rect) || self.depth > 1 {
            self.mark_mip_dirty(level);
        } else {
            self.mark_mip_dirty_rect(level, rect);
        }
    }

    /// Mark the rectangle a `ColorFill` wrote into `level`'s staging dirty.
    ///
    /// The dirty marks are the ones `mark_written_region` sets, and the GPU's
    /// claim on the level stays: the fill reads nothing back, so where the GPU
    /// holds pixels the staging lacks the upload carries the filled rect alone
    /// ([`Self::upload_rect`]) and the next map reads the level back, the fill
    /// and the pixels around it.
    pub fn mark_filled_region(&mut self, level: usize, rect: DirtyRect) {
        if self.write_covers_level(level, rect) {
            self.mark_mip_dirty(level);
        } else {
            self.mark_mip_dirty_rect(level, rect);
        }
    }

    /// Schedule the retry of a declined upload of `rect` of `level`.
    ///
    /// The dirty marks are the ones `mark_written_region` sets. The retry
    /// writes nothing into the staging, so the level's staging coverage stays
    /// what the writes before it made it, and so does the GPU's claim on it.
    fn mark_declined_upload(&mut self, level: usize, rect: DirtyRect) {
        if level >= (self.levels as usize).min(32) {
            return;
        }
        if self.write_covers_level(level, rect) || self.depth > 1 {
            self.mark_upload_whole(level);
        } else {
            self.mark_upload_rect(level, rect);
        }
    }

    /// Union `rect` (the whole mip when `None`) into the source dirty region for `level`.
    ///
    /// Called on every `AddDirtyRect` and non-`READONLY` `UnlockRect`.
    pub fn mark_update_dirty(&mut self, level: usize, rect: Option<DirtyRect>) {
        if level >= self.update_dirty.len() {
            return;
        }
        let add =
            rect.unwrap_or_else(|| DirtyRect::full(self.mip_width(level), self.mip_height(level)));
        self.update_dirty[level] = Some(self.update_dirty[level].map_or(add, |cur| cur.union(add)));
    }

    /// Union an `AddDirtyRect` region into the source dirty region of every level.
    ///
    /// D3D9 applies the level-0 rect to the whole chain, each level getting it
    /// scaled to its own extent with the edges rounded outward; `None` marks
    /// every level whole. `face` selects one cube face's chain, `None` the 2D
    /// chain.
    pub fn mark_update_dirty_every_level(&mut self, face: Option<u32>, rect: Option<DirtyRect>) {
        let mut level_rect = rect;
        for level in 0..self.app_level_count() as usize {
            let clipped = if let Some(r) = level_rect {
                level_rect = Some(r.next_mip());
                // A rect that misses this level's extent leaves it clean.
                let Some(clamped) = r.clamp(self.mip_width(level), self.mip_height(level)) else {
                    continue;
                };
                Some(clamped)
            } else {
                None
            };
            match face {
                Some(face) => self.mark_cube_update_dirty(face, level, clipped),
                None => self.mark_update_dirty(level, clipped),
            }
        }
    }

    /// Share the staging [`Self::readback_staging`] named with the frame that writes it.
    ///
    /// A subresource nothing has written yet is zeroed here, while this is its
    /// only owner and before the frame that carries the copy is submitted: the
    /// copy can still fail, and a lock after a failed copy then reads zeros.
    pub fn readback_pages(&mut self, face: Option<u32>, level: usize) -> Option<Arc<PageBox>> {
        self.expose_staging(face.unwrap_or(0), level);
        self.staging_box(face, level).map(Arc::clone)
    }

    /// The staging of one subresource; `face` selects a cube one, `None` the 2D mip chain.
    fn staging_box(&self, face: Option<u32>, level: usize) -> Option<&Arc<PageBox>> {
        face.map_or_else(
            || self.staging.get(level),
            |face| {
                self.cube_subresource_index(face, level)
                    .and_then(|index| self.cube.as_deref()?.staging.get(index))
            },
        )
    }

    /// Hold `copy`, a read back queued into one subresource's staging, until it is settled.
    ///
    /// `face` selects a cube subresource, `None` the 2D mip chain; the
    /// staging is the one [`Self::readback_pages`] shared. Both consumers of
    /// the level's contents are re-armed: a later `UpdateTexture` from this
    /// texture copies the level again, and a bind for sampling uploads it,
    /// each settling the copy first.
    pub fn queue_readback(&mut self, face: Option<u32>, level: usize, copy: QueuedReadback) {
        debug_assert!(
            !self.has_queued_readback(face, level),
            "the caller settles a queued readback first"
        );
        if let Some(face) = face {
            self.mark_cube_surface_dirty(face, level);
        } else {
            self.mark_update_dirty(level, None);
            self.mark_mip_dirty(level);
        }
        self.queued_readbacks
            .push(LevelReadback { face, level, copy });
    }

    /// Settle the read back queued into `(face, level)`'s staging, if one is.
    ///
    /// On the texture's own device, whose lock the caller holds, with no
    /// borrow of that device ([`QueuedReadback::settle`]).
    pub fn settle_readback(&mut self, face: Option<u32>, level: usize) {
        if !self.has_queued_readback(face, level) {
            return;
        }
        if self.device_inner == 0 {
            // A detached texture's device waited for the GPU at its teardown.
            self.queued_readbacks.clear();
            return;
        }
        self.settle_readback_on(face, level, DeviceInner::from_ptr(self.device_inner));
    }

    /// [`Self::settle_readback`] on `dev`, the texture's device, for a caller that borrows it.
    pub fn settle_readback_on(&mut self, face: Option<u32>, level: usize, dev: &mut DeviceInner) {
        let Some(index) = self
            .queued_readbacks
            .iter()
            .position(|queued| queued.face == face && queued.level == level)
        else {
            return;
        };
        self.queued_readbacks.swap_remove(index).copy.settle(dev);
    }

    /// [`Self::settle_readback`] for every subresource, on the texture's own device.
    pub fn settle_all_readbacks(&mut self) {
        if self.queued_readbacks.is_empty() {
            return;
        }
        if self.device_inner == 0 {
            // A detached texture's device waited for the GPU at its teardown.
            self.queued_readbacks.clear();
            return;
        }
        self.settle_all_readbacks_on(DeviceInner::from_ptr(self.device_inner));
    }

    /// Settle every queued read back on `dev`, the device whose frames carry them.
    ///
    /// For a caller that already borrows that device.
    pub fn settle_all_readbacks_on(&mut self, dev: &mut DeviceInner) {
        for queued in core::mem::take(&mut self.queued_readbacks) {
            queued.copy.settle(dev);
        }
    }

    /// Whether a read back queued into `(face, level)`'s staging is still unsettled.
    fn has_queued_readback(&self, face: Option<u32>, level: usize) -> bool {
        self.queued_readbacks
            .iter()
            .any(|queued| queued.face == face && queued.level == level)
    }

    /// The source dirty region for `level` (`None` = clean).
    ///
    /// Read by `UpdateTexture` to copy only what changed.
    pub fn update_dirty_rect(&self, level: usize) -> Option<DirtyRect> {
        self.update_dirty.get(level).copied().flatten()
    }

    /// Source dirty region for one cube face mip, or `None` when clean.
    pub fn cube_update_dirty_rect(&self, face: u32, level: usize) -> Option<DirtyRect> {
        let index = self.cube_subresource_index(face, level)?;
        self.cube
            .as_deref()?
            .update_dirty
            .get(index)
            .copied()
            .flatten()
    }

    /// Clear every mip's source dirty region — done after a successful copy.
    pub fn clear_all_update_dirty(&mut self) {
        self.update_dirty.fill(None);
    }

    /// Clear every cube face mip's source dirty region after `UpdateTexture`.
    pub fn clear_all_cube_update_dirty(&mut self) {
        if let Some(cube) = self.cube.as_deref_mut() {
            cube.update_dirty.fill(None);
        }
    }

    /// The app-set `SetLOD` value (the most-detailed mip the runtime may use).
    pub const fn lod(&self) -> u32 {
        self.lod
    }
}

/// Take uninitialised page-aligned staging, a parked box of each size first.
///
/// A box popped from the page-box pool carries a released resource's bytes
/// and a fresh one is uninitialised, so the two are interchangeable, and
/// neither is zeroed here. A create of a pool whose system-memory copy D3D9
/// hands out zeroed marks its staging unwritten, and each subresource is
/// zeroed at its first exposure ([`TextureInner::expose_staging`]). The
/// other takes need no zero: a rename copies the old contents in or is
/// covered by the write, and every other take re-creates a released level,
/// which only a default-pool texture has. That level is read back from the
/// GPU when the GPU holds its pixels; otherwise D3D9 leaves a default-pool
/// level's unwritten contents undefined, and the pages go out as allocated.
///
/// Page-aligned because the encoder wraps the staging via
/// `newBufferWithBytesNoCopy:`, whose contract requires a page-aligned
/// pointer and length. Apple Silicon tolerates the misalignment in practice
/// but documents the contract; a pooled box has the same alignment and
/// padded length as a fresh one.
pub fn take_staging() -> StagingTake<'static> {
    crate::page_box_pool::PAGEBOX_POOL.take_staging()
}

/// Drop one owner of a staging box, parking it in the page-box pool if it was the last.
///
/// Every site where `TextureInner` gives up a staging `Arc` comes through
/// here. An upload still in flight holds its own `Arc`, so the box stays
/// with it and is parked, if at all, when that lease retires. A detached
/// texture (`device_inner == 0`) drops instead: its device drained the
/// staging lane at teardown, and parking afterwards would undo that.
pub fn retire_staging(device_inner: u64, backing: Arc<PageBox>) {
    if device_inner != 0 {
        crate::page_box_pool::PAGEBOX_POOL.recycle_staging(backing);
    }
}

/// [`retire_staging`] at the texture's final release, which frees no box itself.
fn retire_released_staging(device_inner: u64, backing: Arc<PageBox>) {
    if device_inner != 0 {
        crate::page_box_pool::PAGEBOX_POOL.recycle_released_staging(backing);
    }
}

/// One staging allocation, counted on the owning device when the texture still has one.
fn take_staging_for(device_inner: u64, len: usize) -> PageBox {
    let (page, (hits, misses)) = {
        let mut take = take_staging();
        let page = take.take(len);
        (page, take.finish())
    };
    if device_inner != 0 {
        DeviceInner::from_ptr(device_inner)
            .perf_mut()
            .add_texture_pool_outcomes(hits, misses);
    }
    page
}

/// Parameters for `Direct3DTexture9::new`.
///
/// Keeps the constructor signature from exploding into a dozen positional
/// arguments.
pub struct TextureCreateInfo {
    pub texture_id: TextureId,
    pub device_handle: MetalHandle<MTLDeviceKind>,
    pub device_inner: u64,
    pub width: u32,
    pub height: u32,
    /// 1 for 2D textures; >1 for a volume (3D) texture.
    pub depth: u32,
    pub levels: u32,
    pub d3d_format: u32,
    pub metal_pixel_format: PixelFormat,
    /// Packed boolean attributes — see [`TextureFlags`].
    pub flags: TextureFlags,
    pub swizzle: Option<[Swizzle; 4]>,
    pub usage_flags: TextureUsage,
    /// Raw D3D9 `D3DUSAGE_*` bits as passed to `CreateTexture`.
    ///
    /// Kept on `TextureInner` alongside the Metal `usage_flags`: the lock
    /// entry points read `D3DUSAGE_DYNAMIC` to tell a lockable default-pool
    /// texture from one D3D9 rejects, and the staging-release class reads the
    /// render-target and depth bits.
    pub d3d_usage: u32,
    /// Scale for the backing Metal texture; see [`TextureInner::render_scale`].
    pub render_scale: RenderScale,
    /// The `D3DPOOL` the texture was created in.
    ///
    /// Drives device-refcount forwarding (see [`TextureInner::d3d_pool`]).
    pub d3d_pool: u32,
    pub bytes_per_pixel: u32,
    /// Format block geometry, populated from `FormatMapping` at create time.
    ///
    /// For uncompressed: `(1, 1, bytes_per_pixel)`. For DXT (BC1/2/3):
    /// `(4, 4, 8 or 16)`. Carried on `TextureInner` so `lock_region_ptr` can
    /// compute a correct sub-rect offset for compressed mips without
    /// re-resolving the format on every Lock.
    pub block_w: u32,
    pub block_h: u32,
    pub block_bytes: u32,
    /// Per-mip owned staging bytes.
    ///
    /// Page-aligned + page-sized so the encoder can wrap them via
    /// `newBufferWithBytesNoCopy:`. `Direct3DTexture9::new` wraps each entry in
    /// an `Arc<PageBox>` for refcount-based handoff to the encoder thread.
    /// Empty for depth-format textures (`LockRect` rejected upstream).
    pub staging: Vec<PageBox>,
    /// Whether `staging` is as the allocator handed it out and has to read zero.
    ///
    /// True in every pool unless the create filled the staging itself (an
    /// extended device's user-memory texture) or allocated it zeroed. D3D9
    /// hands out zeroed contents for every level of a new texture, and the
    /// first upload a new level owes carries them to the GPU
    /// (`new_levels_owe_upload`). Each subresource is zeroed at its first
    /// exposure rather than here.
    pub staging_unwritten: bool,
    pub mip_widths: Vec<u32>,
    pub mip_heights: Vec<u32>,
    pub mip_bytes_per_row: Vec<u32>,
}

#[repr(C)]
pub struct Direct3DTexture9 {
    vtbl: *const IDirect3DTexture9Vtbl,
    refcount: u32,
    /// Device-internal "bound slot" refcount, kept in sync by `CachedComPtr<_, Bound>`.
    ///
    /// The wrapper is destroyed only when both `refcount` and
    /// `private_refcount` reach zero — the private count is a device-internal
    /// binding refcount distinct from the public `IUnknown` count.
    private_refcount: u32,
    inner: *mut TextureInner,
}

/// Build the shared `TextureInner` and register it with the owning device.
///
/// Used by both `Direct3DTexture9::new` (2D) and `Direct3DVolumeTexture9::new`
/// (3D) — the COM wrappers differ only in their vtable; the backing state is
/// identical (with `depth > 1` for volumes).
fn build_texture_inner(info: TextureCreateInfo) -> *mut TextureInner {
    // Depth-format textures carry an empty staging Vec (no CPU
    // upload path), so size the per-mip tracking arrays from
    // `levels` instead. For color textures the two are equal.
    let is_cube = info.flags.contains(TextureFlags::CUBE);
    let mip_count = if is_cube {
        0
    } else if info.flags.contains(TextureFlags::DEPTH_FORMAT) {
        info.levels as usize
    } else {
        info.staging.len()
    };
    let dev_ptr = info.device_inner;
    // The two system-memory pools get no Metal texture, so the residency bit
    // is derived from the pool here rather than restated at each Create*.
    let mut flags = info.flags;
    flags.set(
        TextureFlags::CPU_ONLY,
        mtld3d_core::pool::is_cpu_only(info.d3d_pool),
    );
    // A freshly created texture is fully dirty as an UpdateTexture source until
    // its first copy (per the D3D9 spec, a managed texture starts full-dirty).
    let update_dirty: Vec<Option<DirtyRect>> = (0..mip_count)
        .map(|i| {
            let w = info.mip_widths.get(i).copied().unwrap_or(info.width).max(1);
            let h = info
                .mip_heights
                .get(i)
                .copied()
                .unwrap_or(info.height)
                .max(1);
            Some(DirtyRect::full(w, h))
        })
        .collect();
    // One bit per staging box, indexed as `observed_bit` indexes them: a cube's
    // boxes are face-major, which is `cube_subresource_index`'s order. The
    // largest chain D3D9 builds is 15 levels, six faces of it 90 boxes, so
    // every box has its bit; a box past the mask would never be zeroed.
    debug_assert!(
        info.staging.len() <= u128::BITS as usize,
        "{} staging boxes do not fit the unzeroed mask",
        info.staging.len()
    );
    let unzeroed_staging = if info.staging_unwritten {
        match info.staging.len() {
            0 => 0,
            count if count >= u128::BITS as usize => u128::MAX,
            count => (1u128 << count) - 1,
        }
    } else {
        0
    };
    let (staging, cube): (Vec<Arc<PageBox>>, Option<Box<CubeStorage>>) = if is_cube {
        (
            Vec::new(),
            Some(Box::new(CubeStorage::new(
                info.staging,
                info.levels as usize,
                info.width,
                info.height,
            ))),
        )
    } else {
        (info.staging.into_iter().map(Arc::new).collect(), None)
    };
    let mut boxed = Box::new(TextureInner {
        texture_id: info.texture_id,
        device_handle: info.device_handle,
        device_inner: info.device_inner,
        api_lock: AtomicPtr::new(DeviceInner::from_ptr(dev_ptr).api_lock_ptr()),
        width: info.width,
        height: info.height,
        depth: info.depth,
        levels: info.levels,
        d3d_format: info.d3d_format,
        metal_pixel_format: info.metal_pixel_format,
        flags,
        swizzle: info.swizzle,
        usage_flags: info.usage_flags,
        state_block_refs: 0,
        d3d_usage: info.d3d_usage,
        render_scale: info.render_scale,
        autogen_filter_type: D3DTEXF_LINEAR,
        lod: 0,
        d3d_pool: info.d3d_pool,
        priority: 0,
        staging,
        dropped_staging: 0,
        kept_staging: 0,
        zero_uploaded: 0,
        staging_coverage: Vec::new(),
        upload_generation: Vec::new(),
        dc_open: 0,
        observed_staging: 0,
        snapshot_staging: 0,
        unzeroed_staging,
        level_authority: LevelAuthorityMask::new(),
        mip_widths: info.mip_widths,
        mip_heights: info.mip_heights,
        mip_bytes_per_row: info.mip_bytes_per_row,
        bytes_per_pixel: info.bytes_per_pixel,
        block_w: info.block_w,
        block_h: info.block_h,
        block_bytes: info.block_bytes,
        dirty_mask: 0,
        pending_upload_rects: vec![None; mip_count],
        current_lock_readonly: vec![false; mip_count],
        current_lock_no_dirty: vec![false; mip_count],
        current_lock_rect: vec![None; mip_count],
        last_submit_seq: vec![0; mip_count],
        was_uploaded: vec![false; mip_count],
        locked: vec![false; mip_count],
        update_dirty,
        dc_lock: DcLockState::default(),
        cube,
        private_data: PrivateDataStore::default(),
        subresources: Vec::new(),
        queued_readbacks: Vec::new(),
        shared_resource: None,
    });
    // Only a texture whose class can release its staging tracks what has been
    // written into it; every other one keeps an empty Vec.
    if boxed.staging_droppable_class() {
        boxed.staging_coverage = core::iter::repeat_with(StagingCoverage::new)
            .take(boxed.staging.len())
            .collect();
        boxed.upload_generation = vec![0; boxed.staging.len()];
    }
    // A default-pool static texture's staging only carries writes to the
    // GPU, and a streaming engine creates far more textures than it ever
    // writes through this device. Release the pages now and let
    // `ensure_staging` materialize a level on its first write; a whole-level
    // upload then releases it again ([`schedule_upload`]). A level bound
    // before any write gets zeroed pages for the upload it owes
    // (`TextureInner::stage_released_level_for_upload`).
    for level in 0..boxed.staging.len() {
        if boxed.staging_droppable(level) {
            boxed.drop_staging(level);
        }
    }
    // A render-target texture's pixels are the GPU's from the first pass that
    // draws into it, and a shared texture's from its creation, so its staging
    // starts released and claimed for the GPU:
    // the first CPU use of a level reads it back into fresh pages
    // (`move_subresource_to_staging`), and the level keeps them from then on.
    if staging_lazy_class(boxed.d3d_pool, boxed.d3d_usage, boxed.flags, boxed.depth) {
        for level in 0..boxed.staging.len() {
            boxed.drop_staging(level);
            boxed.mark_subresource_gpu_authoritative(0, level);
        }
    }
    boxed.mark_new_levels_dirty();
    let metal_levels = boxed.metal_levels();
    if metal_levels < boxed.levels {
        let (width, height) = boxed.render_extent();
        mtld3d_shared::log_once_info!(target: crate::LOG_TARGET,
            "texture {:#x}: {} levels at {}x{} rasterize at {width}x{height}, which holds {metal_levels}; \
             the last {} share its last level",
            boxed.texture_id.raw(),
            boxed.levels,
            boxed.width,
            boxed.height,
            boxed.levels - metal_levels + 1
        );
    }
    let inner = Box::into_raw(boxed);
    DeviceInner::from_ptr(dev_ptr).register_texture(inner);
    inner
}

impl Direct3DTexture9 {
    pub fn new(info: TextureCreateInfo) -> Self {
        Self {
            vtbl: &raw const DIRECT3D_TEXTURE9_VTBL,
            refcount: 1,
            private_refcount: 0,
            inner: build_texture_inner(info),
        }
    }

    pub const fn vtbl(&self) -> &IDirect3DTexture9Vtbl {
        // SAFETY: `self.vtbl` is the `'static` `DIRECT3D_TEXTURE9_VTBL`
        // installed at `Self::new`.
        unsafe { &*self.vtbl }
    }

    pub fn inner(&self) -> &TextureInner {
        // SAFETY: `self.inner` was installed by `Self::new` as a
        // `Box::into_raw` and is dropped only in `tex_release` at refcount
        // zero, so it stays live for every live wrapper reference.
        unsafe { &*self.inner }
    }

    pub fn inner_mut(&mut self) -> &mut TextureInner {
        // SAFETY: see [`Self::inner`] — same `Box::into_raw` lifetime
        // contract; `&mut self` guarantees exclusive access.
        unsafe { &mut *self.inner }
    }

    /// Address of the backing state, for telling textures apart without borrowing it.
    pub const fn inner_ptr(&self) -> *const TextureInner {
        self.inner
    }

    /// Keep `resource`, the shared resource that names this texture, until the final release.
    pub fn keep_shared_resource(&mut self, resource: crate::platform::SharedResource) {
        self.inner_mut().shared_resource = Some(resource);
    }

    /// Raw pointer to the per-resource `LockRect`/`GetDC` state its sub-surfaces share.
    ///
    /// Called through a raw `*mut Direct3DTexture9` from a level or face
    /// surface, so it takes `&self` and points into the inner allocation;
    /// access is exclusive (D3D9 objects are single-threaded, or serialised by
    /// the device `ApiLock` under `D3DCREATE_MULTITHREADED`), so no two
    /// sub-resources touch it concurrently. A raw pointer (not `&mut`) so the
    /// caller can hold it alongside an unrelated borrow of the sub-surface.
    pub fn dc_lock_state_ptr(&self) -> *mut DcLockState {
        // SAFETY: `self.inner` is the live `Box::into_raw(TextureInner)` from
        // `Self::new`; access is exclusive (D3D9 objects are single-threaded,
        // or serialised by the device `ApiLock` under
        // `D3DCREATE_MULTITHREADED`), so the exclusive reborrow is sound.
        let inner = unsafe { &mut *self.inner };
        &raw mut inner.dc_lock
    }

    pub fn texture_id(&self) -> TextureId {
        self.inner().texture_id
    }

    pub fn d3d_format(&self) -> u32 {
        self.inner().d3d_format
    }

    /// D3DUSAGE_* flags the texture was created with (e.g. RENDERTARGET).
    pub fn d3d_usage(&self) -> u32 {
        self.inner().d3d_usage
    }

    /// D3DPOOL_* the texture was created in.
    pub fn d3d_pool(&self) -> u32 {
        self.inner().d3d_pool
    }

    pub fn metal_pixel_format(&self) -> PixelFormat {
        self.inner().metal_pixel_format
    }

    /// True for sampleable depth-format textures (shadow maps).
    ///
    /// `SetTexture` reads this to set the per-stage depth-sampler bit
    /// so the DXSO emitter picks the `depth2d<float>` MSL type for
    /// the bound slot.
    pub fn is_depth_format(&self) -> bool {
        self.inner().flags.contains(TextureFlags::DEPTH_FORMAT)
    }

    /// True when the backing Metal texture is `MTLTextureType3D`.
    ///
    /// Uses the same predicate as the unix-side create (`depth > 1`): a
    /// `CreateVolumeTexture` resource with a single depth slice is created
    /// as a plain 2D texture on both sides, so it must NOT set the
    /// per-stage volume-sampler bit either.
    pub fn is_volume(&self) -> bool {
        self.inner().depth > 1
    }

    pub fn is_cube(&self) -> bool {
        self.inner().flags.contains(TextureFlags::CUBE)
    }

    /// The `D3DRESOURCETYPE` this container was created as.
    ///
    /// Read from the creation flags, not from the backing Metal texture, so it
    /// answers what the application asked for: a `CreateVolumeTexture` resource
    /// with a single depth slice is backed 2D and still reports
    /// `D3DRTYPE_VOLUMETEXTURE`. `UpdateTexture` pairs its two resources on
    /// this.
    pub fn d3d_resource_type(&self) -> u32 {
        let flags = self.inner().flags;
        if flags.contains(TextureFlags::CUBE) {
            D3DRTYPE_CUBETEXTURE
        } else if flags.contains(TextureFlags::VOLUME_TEXTURE) {
            D3DRTYPE_VOLUMETEXTURE
        } else {
            D3DRTYPE_TEXTURE
        }
    }
}

// ── IUnknown ──

#[inline]
fn tex_timer(this: *mut c_void) -> mtld3d_core::perf::ApiTimer {
    use mtld3d_core::perf::{ApiCategory, ApiTimer};
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per IDirect3DTexture9 ABI.
    let storage = (unsafe { InPtr::<Direct3DTexture9>::opt(this) }).and_then(|obj| {
        // SAFETY: the entry point holds the API lock and the device is live at timer entry.
        unsafe { DeviceInner::perf_storage_of(obj.inner().device_inner as *mut DeviceInner) }
    });
    ApiTimer::start(storage, ApiCategory::Texture)
}

extern "system" fn texture_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // The leaf interface follows the wrapper's kind; the 2D, cube and volume
    // textures share this vtable slot.
    // SAFETY: vtable `this` is the live texture wrapper for this call.
    let kind =
        unsafe { InPtr::<Direct3DTexture9>::opt(this) }.map(|obj| (obj.is_cube(), obj.is_volume()));
    let (leaf, name) = match kind {
        Some((true, _)) => (IID_IDIRECT3DCUBETEXTURE9, "IDirect3DCubeTexture9"),
        Some((false, true)) => (IID_IDIRECT3DVOLUMETEXTURE9, "IDirect3DVolumeTexture9"),
        _ => (IID_IDIRECT3DTEXTURE9, "IDirect3DTexture9"),
    };
    // SAFETY: vtable thunk; `this`, `riid` and `ppv` are the caller's per the
    // IUnknown::QueryInterface ABI.
    unsafe {
        crate::private_interface::query_interface(
            this,
            riid,
            ppv,
            &[
                IID_IUNKNOWN,
                IID_IDIRECT3DRESOURCE9,
                IID_IDIRECT3DBASETEXTURE9,
                leaf,
            ],
            texture_add_ref,
            name,
            crate::private_interface::PrivateOps::child(
                crate::com_ref::com_api_lock::<Direct3DTexture9>,
            ),
        )
    }
}

// Shared by the 2D and volume texture vtables: both wrappers have the identical
// `{ vtbl, refcount, private_refcount, inner: *mut TextureInner }` layout, so
// the engine treats either as `Direct3DTexture9` for refcount purposes.
extern "system" fn texture_add_ref(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: IDirect3DTexture9/IDirect3DVolumeTexture9 IUnknown AddRef thunk;
    // the D3D9 ABI guarantees `this` is the live wrapper for the call.
    unsafe { crate::com_ref::com_add_ref::<Direct3DTexture9>(this) }
}

extern "system" fn texture_release(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: IDirect3DTexture9/IDirect3DVolumeTexture9 IUnknown Release thunk;
    // the D3D9 ABI guarantees `this` is the live wrapper for the call.
    unsafe { crate::com_ref::com_release::<Direct3DTexture9>(this) }
}

/// Destroy a `Direct3DTexture9` wrapper once both `refcount` and `private_refcount` are zero.
///
/// Pushes the Metal-handle teardown to the encoder thread, deregisters from
/// the device's live-textures registry, then frees the inner + outer
/// allocations.
///
/// # Safety
/// `this` must point to a live `Direct3DTexture9` wrapper with both
/// counters at zero; caller must not access the wrapper afterwards.
unsafe fn finalize_texture(this: *mut Direct3DTexture9) {
    // SAFETY: caller asserts wrapper still live; both counters at zero
    // means no other reference can be outstanding.
    let obj = unsafe { &*this };
    let inner_ptr = obj.inner;
    let ti = obj.inner();
    let texture_id = ti.texture_id;
    let dev_inner_raw = ti.device_inner;
    // Mirror of the "target texture created" line: target textures are rare
    // and their release timing decides cross-pass data flow.
    if obj.d3d_usage() & (mtld3d_types::D3DUSAGE_RENDERTARGET | mtld3d_types::D3DUSAGE_DEPTHSTENCIL)
        != 0
    {
        log::debug!(
            target: crate::LOG_TARGET,
            "target texture destroyed: {texture_id:?} ptr={this:p}"
        );
    }

    // `device_inner == 0` after `detach_from_device` — the owning
    // device has already been released and torn down (its
    // `shutdown_cleanup` already drained the texture cache + freed
    // the matching `MTLTexture`). No operation to push, no live
    // registry to drop from. Just free the PE-side allocations.
    if dev_inner_raw != 0 {
        let dev = DeviceInner::from_ptr(dev_inner_raw);
        // The storage's name ends with the release, not with the destroy the
        // encoder reaches later; the D3DKMT resource drops with the inner below.
        if ti.shared_resource.is_some() {
            crate::shared_texture::revoke(dev.record_handle(), texture_id);
        }
        // Push cleanup operation to encoder thread — it owns the Metal handle
        dev.push_texture_destroy(texture_id);
        // Drop from the live-textures registry before freeing the
        // inner Box so `evict_managed_resources` never sees a dangling
        // pointer.
        dev.deregister_texture(inner_ptr);
    }
    // Free the sub-resource wrappers this texture cached for `GetSurfaceLevel` /
    // `GetCubeMapSurface` / `GetVolumeLevel`. They survive their own last
    // `Release` so the getters keep handing back one identity, which makes the
    // container their single free site. Both of a cached wrapper's counters are
    // necessarily zero here: a live one holds a public or private reference on
    // this texture, and we would not be finalizing.
    // SAFETY: `inner_ptr` is the live `TextureInner` about to be freed.
    let ti_mut = unsafe { &mut *inner_ptr };
    let volume_levels = ti_mut.flags.contains(TextureFlags::VOLUME_TEXTURE);
    for slot in ti_mut.take_subresources() {
        if volume_levels {
            // SAFETY: a non-zero slot of a volume texture is a live cached
            // `Direct3DVolume9` shell this texture owns; freed exactly once here.
            unsafe { finalize_cached_volume(slot) };
        } else {
            // SAFETY: a non-zero slot is a live cached sub-resource surface this
            // texture owns; finalized exactly once here.
            unsafe { crate::surface::finalize_cached_surface(slot) };
        }
    }
    // A texture finalizing with a sub-resource's `GetDC` never released would
    // otherwise leak the memory DC + DIB held on the shared state; tear it down.
    // (The texture outlives every shell referencing it, so this is the last
    // owner, and the shells were freed just above.)
    ti_mut.dc_lock.teardown();
    // A queued read back still writes staging the pool would hand out again.
    ti_mut.settle_all_readbacks();
    // Offer the staging to the page-box pool; a detached texture drops it.
    ti_mut.retire_all_staging();
    // SAFETY: both counters reached zero; `inner_ptr` is the original
    // `Box::into_raw(TextureInner)` from `Self::new` and no other
    // reference can survive.
    drop(unsafe { Box::from_raw(inner_ptr) });
    // SAFETY: both counters reached zero; `this` is the original
    // `Box::into_raw(Direct3DTexture9)` allocation.
    drop(unsafe { Box::from_raw(this) });
}

impl ComUnknown for Direct3DTexture9 {
    fn private_refcount_inc(&mut self) {
        self.private_refcount += 1;
    }
    unsafe fn private_refcount_dec_maybe_finalize(this: *mut Self) {
        // SAFETY: caller asserts `this` points to a live wrapper with
        // at least one private refcount outstanding.
        let obj = unsafe { &mut *this };
        obj.private_refcount -= 1;
        if obj.refcount == 0 && obj.private_refcount == 0 {
            // SAFETY: both counters reached zero — no other reference
            // can survive; finalize takes exclusive ownership.
            unsafe { finalize_texture(this) };
        }
    }
}

// SAFETY: `refcount_mut`/`private_refcount` expose this wrapper's own counters;
// `finalize` frees it exactly once when both reach zero. Shared by the 2D and
// volume texture vtables (identical layout) via the `texture_*` thunks.
unsafe impl crate::com_ref::ComChild for Direct3DTexture9 {
    fn refcount_mut(&mut self) -> &mut u32 {
        &mut self.refcount
    }
    fn blocks_reset_while_referenced(&self) -> bool {
        self.inner().is_default_pool()
    }
    fn state_block_refs_mut(&mut self) -> Option<&mut u32> {
        Some(&mut self.inner_mut().state_block_refs)
    }
    fn private_refcount(&self) -> u32 {
        self.private_refcount
    }
    fn device_forward_target(&self) -> *mut c_void {
        // Every texture pins, whatever its pool and shape and wherever its
        // pixels live: the two system-memory pools keep no Metal texture, and
        // still hold the device that created them. Null for a detached texture
        // (`device_inner == 0`), whose device is gone.
        self.owning_device()
    }
    fn followed_device(&self) -> *mut c_void {
        // The device detaches every live texture before its memory goes.
        core::ptr::null_mut()
    }
    fn note_held(&mut self, held: bool) {
        self.inner_mut().flags.set(TextureFlags::HELD, held);
    }
    fn device_ref_holder(&self) -> RefHolder {
        if self.inner().d3d_pool == mtld3d_types::D3DPOOL_MANAGED {
            RefHolder::ManagedTexture
        } else {
            RefHolder::Other
        }
    }
    fn owning_device(&self) -> *mut c_void {
        // Null only once the device is gone, which `detach_from_device` zeroes
        // at teardown.
        let inner = self.inner();
        if inner.device_inner == 0 {
            return core::ptr::null_mut();
        }
        DeviceInner::from_ptr(inner.device_inner).device_wrapper()
    }
    fn enter_api_lock(&self) -> ApiGuard {
        // The texture carries its lock rather than reading it off the device:
        // an application that releases the device until its count reaches zero
        // takes the texture's reference too, so the device can be in its final
        // `Release`, or gone, while a call on the texture arrives.
        self.inner().enter_api_lock()
    }
    unsafe fn finalize(this: *mut Self) {
        // SAFETY: forwarded from the engine — both counters are zero.
        unsafe { finalize_texture(this) };
    }
}

// ── IDirect3DResource9 ──

extern "system" fn texture_get_device(this: *mut c_void, device: *mut *mut c_void) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: IDirect3DTexture9 / IDirect3DVolumeTexture9 / IDirect3DCubeTexture9
    // GetDevice thunk: all three vtables share it, and their wrappers share a
    // layout, as the refcount thunks above already rely on. `device` is the
    // caller's out-param.
    unsafe { crate::com_ref::com_get_device::<Direct3DTexture9>(this, device) }
}

extern "system" fn texture_set_private_data(
    this: *mut c_void,
    guid: *const Guid,
    data: *const c_void,
    size: u32,
    flags: u32,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable in-param; `guid` is *const Guid per IDirect3DResource9 ABI; alignment is not
    // assumed.
    let Some(guid) = (unsafe { ValueIn::<Guid>::read_opt(guid.cast()) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per ABI (shared by the
    // 2D/cube/volume-texture vtbls).
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let store = &mut obj.inner_mut().private_data;
    // SAFETY: `data`/`size`/`flags` are the caller-supplied payload; `set` validates.
    unsafe { store.set(&guid, data, size, flags) }
}

extern "system" fn texture_get_private_data(
    this: *mut c_void,
    guid: *const Guid,
    data: *mut c_void,
    size: *mut u32,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable in-param; `guid` is *const Guid per IDirect3DResource9 ABI; alignment is not
    // assumed.
    let Some(guid) = (unsafe { ValueIn::<Guid>::read_opt(guid.cast()) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: `data`/`size` are caller out-params per the D3D9 ABI; `get` validates.
    unsafe { obj.inner().private_data.get(&guid, data, size) }
}

extern "system" fn texture_free_private_data(this: *mut c_void, guid: *const Guid) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable in-param; `guid` is *const Guid per IDirect3DResource9 ABI; alignment is not
    // assumed.
    let Some(guid) = (unsafe { ValueIn::<Guid>::read_opt(guid.cast()) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per ABI.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    obj.inner_mut().private_data.free(&guid)
}

// Priority is honoured for the pool a device's memory manager pages:
// `D3DPOOL_MANAGED` on a plain device, `D3DPOOL_DEFAULT` on an extended one.
// For every other pool both accessors are fixed at `0`. Metal has no
// eviction-order hint, so the value is stored and round-tripped but never
// acted upon.
extern "system" fn texture_set_priority(this: *mut c_void, priority: u32) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per IDirect3DTexture9 ABI.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return 0;
    };
    let ti = obj.inner_mut();
    // A default-pool texture holds a reference on its device, which is live.
    let extended = ti.d3d_pool == mtld3d_types::D3DPOOL_DEFAULT
        // SAFETY: a default-pool texture forwards a reference to its device,
        // so `device_inner` is 0 or that live device.
        && unsafe { crate::device::device_inner_is_extended(ti.device_inner()) };
    if !mtld3d_core::pool::priority_settable(ti.d3d_pool, extended) {
        return 0;
    }
    core::mem::replace(&mut ti.priority, priority)
}

extern "system" fn texture_get_priority(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per IDirect3DTexture9 ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DTexture9>::opt(this) }) else {
        return 0;
    };
    obj.inner().priority
}

extern "system" fn texture_pre_load(this: *mut c_void) {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // PreLoad is a hint to bring a managed texture into VRAM. Metal
    // has no equivalent (textures live in unified memory, the driver
    // resident-set is implicit), so this is an intentional no-op.
    // Logged once at info so it doesn't show up as a port candidate
    // in routine `RUST_LOG=warn` triage.
    mtld3d_shared::log_once_info!(
        target: crate::LOG_TARGET,
        "IDirect3DTexture9::PreLoad: no Metal analog, no-op"
    );
}

extern "system" fn texture_get_type(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    D3DRTYPE_TEXTURE
}

// ── IDirect3DBaseTexture9 ──

extern "system" fn texture_set_lod(this: *mut c_void, lod: u32) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per the ABI.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return 0;
    };
    let ti = obj.inner_mut();
    // D3D9 honours SetLOD only for D3DPOOL_MANAGED textures (it picks the
    // most-detailed resident mip); other pools ignore it and report 0. The
    // accepted value is clamped to the last mip. Returns the PREVIOUS LOD.
    if ti.d3d_pool != D3DPOOL_MANAGED {
        return 0;
    }
    let prev = ti.lod;
    let lod = lod.min(ti.levels.saturating_sub(1));
    if lod == prev {
        return prev;
    }
    ti.lod = lod;
    // The draw snapshot carries the LOD in the sampler-state copy of each stage
    // the texture is bound to, and recaptures the stages only when STAGES is
    // dirty. A vertex sampler's row carries it the same way, pushed to the
    // encoder for each vertex slot the texture is bound to.
    // A texture on no device, or not bound on its own device, has no capture to
    // refresh: the next SetTexture that binds it marks STAGES or pushes the row
    // itself.
    let device_inner = ti.device_inner;
    if device_inner != 0 {
        let dev = DeviceInner::from_ptr(device_inner);
        if dev.stage_bindings().binds(this.cast()) {
            dev.mark_snapshot_dirty(SnapshotDirty::STAGES);
        }
        dev.refresh_vertex_texture_lod(this.cast());
    }
    prev
}

extern "system" fn texture_get_lod(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per the ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DTexture9>::opt(this) }) else {
        return 0;
    };
    obj.inner().lod
}

extern "system" fn texture_get_level_count(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per IDirect3DTexture9 ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DTexture9>::opt(this) }) else {
        return 0;
    };
    obj.inner().app_level_count()
}

// AUTOGENMIPMAP filter type: Metal's `generateMipmaps` always uses
// linear filtering; we accept any D3DTEXF_* the game sets but the
// effective filter is always linear. Report that truthfully via Get,
// log once-by-value when Set asks for something other than LINEAR so
// "this game wanted point-filtered mipgen" is visible without spam.
extern "system" fn texture_set_auto_gen_filter_type(this: *mut c_void, filter_type: u32) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // D3DTEXF_NONE is not a valid autogen filter (the chain must be generated
    // with *some* filter). Metal's generateMipmaps is fixed-linear, so any
    // other value is stored as app-visible state but does not change the chain.
    if filter_type == D3DTEXF_NONE {
        return D3DERR_INVALIDCALL;
    }
    if filter_type != D3DTEXF_LINEAR {
        mtld3d_shared::log_once_warn_by!(target: crate::LOG_TARGET, key: u64::from(filter_type),
            "SetAutoGenFilterType({filter_type}): Metal generateMipmaps always uses linear, request stored but honoured as LINEAR"
        );
    }
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per IDirect3DTexture9 ABI.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    obj.inner_mut().autogen_filter_type = filter_type;
    0 // S_OK
}

extern "system" fn texture_get_auto_gen_filter_type(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per IDirect3DTexture9 ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DTexture9>::opt(this) }) else {
        return D3DTEXF_LINEAR;
    };
    obj.inner().autogen_filter_type
}

// Game-driven explicit mip regeneration. For an AUTOGENMIPMAP texture it
// publishes level 0's pending write and generates the chain from it, once.
// For a non-AUTOGENMIPMAP texture the D3D9 spec leaves it undefined —
// log once and do nothing.
extern "system" fn texture_generate_mip_sub_levels(this: *mut c_void) {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per IDirect3DTexture9 ABI.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return;
    };
    let ti = obj.inner_mut();
    if !ti.autogen_mipmap() {
        // A texture created with AUTOGENMIPMAP in a format that answers
        // D3DOK_NOAUTOGEN keeps the usage and has one level, so there is
        // nothing to regenerate and returning is the whole behaviour.
        if ti.d3d_usage() & D3DUSAGE_AUTOGENMIPMAP == 0 {
            mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                "GenerateMipSubLevels on non-AUTOGENMIPMAP texture → no-op"
            );
        }
        return;
    }
    let texture_id = ti.texture_id;
    if ti.device_inner == 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "GenerateMipSubLevels on detached texture (device released) → no-op"
        );
        return;
    }
    let dev = DeviceInner::from_ptr(ti.device_inner);
    // A set level-0 bit is a write waiting for a bind to upload it, and the
    // generate op leads the frame it is pushed into, so without this flush the
    // chain would be downsampled from the copy the GPU still holds. The flush
    // emits that upload with its own regeneration behind it, which is the
    // chain this call asks for, so pushing another op here would generate it
    // a second time.
    let upload_regenerates = ti.dirty_mask & 1 != 0 && !ti.is_cpu_only();
    // A render target's pending level-0 write goes out between application
    // passes, and its ordered upload regenerates the chain behind it.
    if ti.d3d_usage & mtld3d_types::D3DUSAGE_RENDERTARGET != 0 {
        flush_converted_mips(ti, dev);
    } else {
        flush_dirty_mips(ti, dev);
    }
    ti.note_gpu_use();
    if upload_regenerates {
        return;
    }
    dev.push_control(crate::device::GenerateMipmapsOp { texture_id });
}

// ── IDirect3DTexture9 ──

extern "system" fn texture_get_level_desc(
    this: *mut c_void,
    level: u32,
    desc: *mut D3DSURFACE_DESC,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per IDirect3DTexture9 ABI.
    let Some(obj) = (unsafe { InPtr::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let ti = obj.inner();
    if level >= ti.app_level_count() || desc.is_null() {
        return D3DERR_INVALIDCALL;
    }
    let level_desc = D3DSURFACE_DESC {
        format: ti.d3d_format,
        // A texture level is itself a surface, so its `D3DSURFACE_DESC.Type`
        // reports `D3DRTYPE_SURFACE` even though `GetType` on the container texture
        // returns `D3DRTYPE_TEXTURE`. Mirrors `surface_get_desc`.
        resource_type: D3DRTYPE_SURFACE,
        usage: ti.d3d_usage,
        pool: ti.d3d_pool,
        multi_sample_type: 0,
        multi_sample_quality: 0,
        width: ti.mip_width(level as usize),
        height: ti.mip_height(level as usize),
    };
    // SAFETY: `desc` is non-null (checked above) and per the D3D9 ABI points to
    // a writable `D3DSURFACE_DESC` slot owned by the caller; alignment is not assumed.
    unsafe { OutPtr::write_opt(desc, level_desc) };
    0 // S_OK
}

extern "system" fn texture_get_surface_level(
    this: *mut c_void,
    level: u32,
    surface: *mut *mut c_void,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per IDirect3DTexture9 ABI.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    if level >= obj.inner().app_level_count() || surface.is_null() {
        null_out(surface);
        return D3DERR_INVALIDCALL;
    }
    let index = level as usize;
    let cached = obj.inner().cached_subresource(index); // last use of `obj` on this path
    if cached != 0 {
        // SAFETY: a non-zero slot is the live cached surface for this level, and
        // the `obj` borrow ended above, so the AddRef it forwards to this texture
        // does not alias it.
        unsafe { hand_back_cached_surface(cached, surface) };
        return 0; // S_OK
    }
    let device_inner = obj.inner().device_inner as *mut DeviceInner;
    let surf = Direct3DSurface9::new_texture_backed(device_inner, this.cast(), level);
    let surf_ptr = Box::into_raw(Box::new(surf));
    // The container owns the wrapper from here: every later call for this level
    // hands the same pointer back, and `finalize_texture` frees it.
    obj.inner_mut().cache_subresource(index, surf_ptr as u64); // last use of `obj`
    // The sub-surface's public refcount is shared with (forwards to) this
    // texture, so account for the reference the returned surface holds — D3D9's
    // GetSurfaceLevel AddRefs the container texture.
    // The `obj` borrow ended above, so this AddRef does not alias it.
    // SAFETY: `this` is the live parent texture for the call.
    unsafe { crate::com_ref::com_add_ref::<Direct3DTexture9>(this) };
    // SAFETY: vtable out-param; `surface` is *mut *mut c_void per IDirect3DTexture9 ABI.
    unsafe { OutPtr::write_opt(surface, surf_ptr.cast::<c_void>()) };
    0 // S_OK
}

/// Hand a cached sub-resource surface back to a getter's caller.
///
/// D3D9 sub-resource getters return the *same* object every call, one reference
/// stronger. The surface's own `AddRef` forwards to its container texture, so the
/// count the application observes is identical to the creating call's.
///
/// # Safety
/// `cached` must be a live `*mut Direct3DSurface9` from a `TextureInner`
/// sub-resource slot, and `out` a writable out-param per the D3D9 ABI.
unsafe fn hand_back_cached_surface(cached: u64, out: *mut *mut c_void) {
    let surf = cached as *mut Direct3DSurface9;
    // SAFETY: `surf` is the live cached surface wrapper per the contract.
    let add_ref = unsafe { (*surf).vtbl().add_ref };
    // SAFETY: `add_ref` is the surface's own IUnknown::AddRef thunk; `surf` is
    // its `this`.
    unsafe { add_ref(surf.cast::<c_void>()) };
    // SAFETY: `out` is the getter's writable out-param per the contract.
    unsafe { OutPtr::write_opt(out, surf.cast::<c_void>()) };
}

/// Read a GPU-authoritative subresource back into its CPU staging.
///
/// The read half of a `LockRect` or a `GetDC` on a subresource the GPU wrote
/// with no CPU mirror (a `StretchRect` blit or a `ColorFill` into a
/// `D3DPOOL_DEFAULT` texture). Flush the frame so the write has landed, then
/// blit the subresource into its staging through the same
/// `BlitTextureToBuffer` core `GetRenderTargetData` uses; a D3D9 Lock of a
/// GPU-written surface stalls on a real driver too. A failed read keeps the
/// GPU authoritative so a later map or partial write retries the readback. A
/// texture with no Metal texture holds nothing on the GPU, so the claim was
/// left by an operation the encoder dropped and the staging answers as it is.
///
/// The flush also has the encoder answer every upload sent before it. A
/// declined upload of the texture that no later GPU write superseded is the
/// newer copy of its region, so its retry is published in application order
/// and flushed before the read, and the read back carries it: D3D9 orders the
/// write before the read, so the level the read returns holds it.
fn materialize_subresource_from_gpu(ti: &mut TextureInner, face: u32, level: usize) -> bool {
    let (width, height) = (ti.mip_width(level), ti.mip_height(level));
    let bytes_per_row = ti.mip_bytes_per_row(level);
    let block_rows = height.div_ceil(ti.block_h.max(1));
    let needed = (bytes_per_row as usize).saturating_mul(block_rows as usize);
    let device_inner_ptr = ti.device_inner;
    let texture_id = ti.texture_id;
    if device_inner_ptr == 0 || width == 0 || height == 0 || needed == 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "texture {texture_id:#x}: face {face} level {level} read-back has no device or extent");
        return false;
    }
    // The Metal texture lives encoder-side keyed by texture id, so resolve the
    // handle inside an op and read it back through an atomic slot once the
    // flush has drained the queue. It is resolved before the staging moves, so
    // that a texture with nothing on the GPU keeps the pages it has. A retry
    // the flush brought back goes out ahead of a second flush; the retry
    // budget ends a decline that repeats.
    let handle = loop {
        // SAFETY: `device_inner` is the `DeviceInner*` recorded at texture
        // creation (non-zero, checked); the device outlives every texture it
        // owns, and the borrow ends before the staging calls below reach it.
        let dev = unsafe { &mut *(device_inner_ptr as *mut DeviceInner) };
        let slot = Arc::new(core::sync::atomic::AtomicU64::new(0));
        let slot_op = Arc::clone(&slot).into();
        dev.push_control(crate::device::ReadTextureColorHandleOp {
            texture_id,
            slot_op,
        });
        if dev.flush_current_frame_blocking().is_err() {
            return false;
        }
        if !retry_declined_uploads_now(ti, dev) {
            break slot.load(Ordering::Acquire);
        }
        flush_converted_mips(ti, dev);
    };
    if handle == 0 {
        // No Metal texture was ever made for this texture, so no GPU
        // operation reached it. A render-target texture nothing has drawn
        // into yet is one (the encoder makes its texture at the first use):
        // its levels start released, so it answers as a level nothing wrote,
        // zeros. Otherwise the claim came from a `StretchRect` or a
        // `ColorFill` the encoder dropped for a missing texture, it names
        // pixels that do not exist, and the staging is the level's only copy,
        // which the caller keeps as the answer; nothing wrote it, so a staging
        // no one has exposed yet is zeroed first.
        if ti.cube.is_none() && ti.dropped_staging & (1u32 << level) != 0 {
            mtld3d_shared::log_once_trace_by!(target: TEX_TRACE_TARGET, key: texture_id.raw(),
                "texture {texture_id:#x}: level {level} read before any GPU use; it reads as zeros");
            ti.ensure_zeroed_staging(level);
        } else {
            mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                "texture {texture_id:#x}: no Metal texture behind the GPU write of face {face} \
                 level {level}; the staging keeps the level's pixels");
            ti.expose_staging(face, level);
        }
        return true;
    }
    // A cube keeps its faces in the sidecar and never releases one; every other
    // texture kind may have to allocate the level's staging again first.
    if ti.cube.is_none() {
        ti.ensure_staging(level);
    }
    // The read replaces the level, so staging an upload still reads moves to
    // fresh pages without a copy and the read lands there. A depth level
    // publishes fresh pages of its own after the read, and a volume read
    // covers one slice, so the rest of that level is carried over.
    if mtld3d_core::depth_texture::PackedDepth::from_d3d(ti.d3d_format).is_none() {
        let whole = !ti.flags.contains(TextureFlags::VOLUME_TEXTURE);
        ti.prepare_staging_read_back(face, level, whole);
    }
    let Some((dst_ptr, dst_len)) = ti.subresource_staging_backing(face, level) else {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "texture {texture_id:#x}: face {face} level {level} has no staging to read back \
             into → materialization failed");
        return false;
    };
    if dst_len < needed {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "texture {texture_id:#x}: face {face} level {level} staging is too small for a \
             read-back ({dst_len} < {needed}) → materialization failed");
        return false;
    }
    if let Some(format) = mtld3d_core::depth_texture::PackedDepth::from_d3d(ti.d3d_format) {
        return materialize_depth_planes(ti, level, handle, &format);
    }
    // SAFETY: as above; the staging calls that reach the device are done.
    let dev = unsafe { &*(device_inner_ptr as *const DeviceInner) };
    // A widened level (R8G8B8) is BGRA8 on the GPU and narrower in its
    // staging, so its texels come back four bytes wide into pages of their
    // own and are narrowed into the staging rows the lock reports.
    let mut wide =
        mtld3d_core::upload_pass::is_expanded_upload(ti.d3d_format, ti.metal_pixel_format).then(
            || {
                PageBox::new_zeroed_in(
                    crate::platform::lock_pages(),
                    (width as usize) * 4 * (height as usize),
                )
            },
        );
    let (read_ptr, read_len, read_pitch) = wide
        .as_mut()
        .map_or((dst_ptr, dst_len, bytes_per_row), |page| {
            (page.as_mut_ptr() as u64, page.len(), width * 4)
        });
    let mut params = BlitTextureToBufferParams {
        planes: mtld3d_shared::mtl::ReadbackPlanes::Color,
        stencil_bytes_per_row: 0,
        stencil_offset: 0,
        record_handle: dev.record_handle(),
        device_handle: dev.device_handle(),
        // SAFETY: `handle` is non-zero (checked above) and a live retained
        // `MTLTexture` handle from the encoder texture cache.
        tex_handle: unsafe { MetalHandle::<MTLTextureKind>::new(handle) },
        dst_ptr: read_ptr,
        dst_len: read_len as u64,
        mip_level: ti.metal_level(level),
        slice: face,
        origin_x: 0,
        origin_y: 0,
        width,
        height,
        bytes_per_row: read_pitch,
        // The texture's own logical extent, which the read is measured
        // against: a render-target texture rasterized at `render.scale` is
        // resolved up to it first, and an offscreen plain, which never inherits
        // that scale, already matches it.
        source_width: ti.mip_width(0),
        source_height: ti.mip_height(0),
        // A block-compressed level strides by block rows, so the slice size
        // counts them the same way `needed` above does.
        block_height: ti.block_h.max(1),
    };
    let status = unix_call(&mut params);
    if status != 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "texture {texture_id:#x}: face {face} level {level} read-back \
             BlitTextureToBuffer failed status={status:#x} → materialization failed");
        return false;
    }
    if let Some(page) = wide
        && !narrow_widened_read(
            &page,
            &NarrowTarget {
                format: ti.d3d_format,
                dst_ptr,
                dst_len,
                width,
                height,
                bytes_per_row,
            },
        )
    {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "texture {texture_id:#x}: face {face} level {level} read-back could not be \
             narrowed to format {:#x} → materialization failed", ti.d3d_format);
        return false;
    }
    if ti.cube.is_none()
        && let Some(coverage) = ti.staging_coverage.get_mut(level)
    {
        coverage.mark_full();
    }
    true
}

/// The staging rows a read back of a widened level is narrowed into.
struct NarrowTarget {
    /// The level's D3D format, narrower than the BGRA8 it lives in on the GPU.
    format: u32,
    /// The level's staging, at least `bytes_per_row * height` bytes from `dst_ptr`.
    dst_ptr: u64,
    dst_len: usize,
    width: u32,
    height: u32,
    /// The staging row pitch the lock reports.
    bytes_per_row: u32,
}

/// Narrow a level read back as four-byte texels into its staging rows.
///
/// A widened level (R8G8B8) is BGRA8 on the GPU and narrower in its staging,
/// so a read back of it lands four bytes a texel at `width * 4` in `wide` and
/// is converted into the layout the lock reports. False when the codec does not
/// cover the format or a row would run past either side.
fn narrow_widened_read(wide: &PageBox, target: &NarrowTarget) -> bool {
    let needed = (target.bytes_per_row as usize).saturating_mul(target.height as usize);
    if target.dst_len < needed {
        return false;
    }
    let region = mtld3d_core::pixel_convert::ConvertRegion {
        src_x: 0,
        src_y: 0,
        dst_x: 0,
        dst_y: 0,
        width: target.width,
        height: target.height,
        src_pitch: target.width as usize * 4,
        dst_pitch: target.bytes_per_row as usize,
        src_slice_pitch: wide.len(),
        dst_slice_pitch: needed,
        depth: 1,
    };
    // SAFETY: `dst_ptr`/`dst_len` name a level's live staging, at least
    // `needed` bytes long (checked above); the caller holds the texture
    // exclusively, so nothing else borrows it, and it is a different
    // allocation from `wide`.
    let staging = unsafe {
        core::slice::from_raw_parts_mut(
            core::ptr::with_exposed_provenance_mut::<u8>(
                usize::try_from(target.dst_ptr).expect("a PE staging address fits usize"),
            ),
            target.dst_len,
        )
    };
    mtld3d_core::pixel_convert::convert_region(
        staging,
        target.format,
        wide.as_slice(),
        D3DFMT_A8R8G8B8,
        &region,
    )
}

/// Recover both native planes with one submission and publish fresh packed staging.
fn materialize_depth_planes(
    ti: &mut TextureInner,
    level: usize,
    handle: u64,
    format: &mtld3d_core::depth_texture::PackedDepth,
) -> bool {
    let Some(layout) = mtld3d_core::depth_texture::PlaneLayout::new(
        ti.mip_width(level),
        ti.mip_height(level),
        256,
    ) else {
        log::error!(target: crate::LOG_TARGET, "depth readback: invalid plane geometry");
        return false;
    };
    let depth_len = layout.depth_pitch * layout.height;
    let stencil_len = if format.has_stencil() {
        layout.stencil_pitch * layout.height
    } else {
        0
    };
    let Some(length) = depth_len.checked_add(stencil_len) else {
        log::error!(target: crate::LOG_TARGET, "depth readback: plane allocation overflow");
        return false;
    };
    let mut planes = PageBox::new_zeroed_in(crate::platform::lock_pages(), length);
    let dev = DeviceInner::from_ptr(ti.device_inner);
    let mut params = BlitTextureToBufferParams {
        planes: if format.has_stencil() {
            mtld3d_shared::mtl::ReadbackPlanes::DepthStencil
        } else {
            mtld3d_shared::mtl::ReadbackPlanes::Depth
        },
        stencil_bytes_per_row: u32::try_from(layout.stencil_pitch)
            .expect("depth texture pitch fits u32"),
        stencil_offset: depth_len as u64,
        record_handle: dev.record_handle(),
        device_handle: dev.device_handle(),
        // SAFETY: the caller resolved this live texture handle after draining the encoder.
        tex_handle: unsafe { MetalHandle::new(handle) },
        dst_ptr: planes.as_mut_ptr() as u64,
        dst_len: planes.len() as u64,
        mip_level: ti.metal_level(level),
        slice: 0,
        origin_x: 0,
        origin_y: 0,
        width: ti.mip_width(level),
        height: ti.mip_height(level),
        bytes_per_row: u32::try_from(layout.depth_pitch).expect("depth texture pitch fits u32"),
        source_width: ti.mip_width(0),
        source_height: ti.mip_height(0),
        block_height: 1,
    };
    if unix_call(&mut params) != 0 {
        log::error!(target: crate::LOG_TARGET, "depth readback: native plane copy failed");
        return false;
    }
    let pitch = ti.mip_bytes_per_row(level) as usize;
    ti.rename_staging(level, PreserveKind::None);
    let packed = Arc::get_mut(&mut ti.staging[level]).expect("renamed staging is unique");
    let (depth, stencil) = planes.as_slice().split_at(depth_len);
    if !layout.pack(format, depth, stencil, packed.as_mut_slice(), pitch) {
        log::error!(target: crate::LOG_TARGET, "depth readback: packed destination bounds failed");
        return false;
    }
    true
}

extern "system" fn texture_lock_rect(
    this: *mut c_void,
    level: u32,
    out_locked_rect: *mut D3DLOCKED_RECT,
    rect: *const c_void,
    flags: u32,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per IDirect3DTexture9 ABI.
    // SAFETY: vtable `this` is the live cube wrapper for this call.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let ti = obj.inner_mut();
    if level >= ti.app_level_count() || out_locked_rect.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // A held device context maps the whole resource, so no level of it can be
    // locked until `ReleaseDC`. The DC is taken through a level surface and
    // recorded on the texture, which is the only place this entry point can see
    // it. Checked before the out-`D3DLOCKED_RECT` is written.
    if ti.dc_in_use() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "IDirect3DTexture9::LockRect while a GetDC on the texture is outstanding → INVALIDCALL");
        return D3DERR_INVALIDCALL;
    }

    // Depth-format textures (sampleable shadow maps) have no CPU staging
    // path; the GPU is the sole writer and reader. D3D9 spec disallows
    // LockRect on D3DUSAGE_DEPTHSTENCIL textures unless the depth format
    // is one of the LOCKABLE variants — mtld3d doesn't expose those, so any
    // LockRect on a depth texture is a real error to surface.
    if ti.flags.contains(TextureFlags::DEPTH_FORMAT) && ti.d3d_usage & D3DUSAGE_DYNAMIC == 0 {
        mtld3d_shared::log_once_warn!(
            target: crate::LOG_TARGET,
            "reject IDirect3DTexture9::LockRect on depth-format texture → INVALIDCALL"
        );
        return D3DERR_INVALIDCALL;
    }

    let level_u = level as usize;
    // D3D9 rejects re-locking an already-locked level with INVALIDCALL and
    // leaves the caller's D3DLOCKED_RECT untouched.
    // Checked before lock_region_ptr (which may rename) and the out-param write.
    if ti.locked[level_u] {
        return D3DERR_INVALIDCALL;
    }
    // The lock reads what a queued `GetRenderTargetData` or
    // `GetFrontBufferData` writes into the level, and may move its staging.
    ti.settle_readback(None, level_u);
    let level_u8 = u8::try_from(level).expect("D3D9 mip level ≤ 14");
    let mip_w = ti.mip_width(level_u);
    let mip_h = ti.mip_height(level_u);
    // DEFAULT-pool surfaces strictly validate a provided lock rect; the CPU
    // pools (SYSTEMMEM/MANAGED/SCRATCH) accept any rect, falling back to the
    // whole surface for a degenerate one.
    if ti.d3d_pool == D3DPOOL_DEFAULT {
        // SAFETY: `rect` is the *const RECT from the LockRect ABI; null → None
        // (whole surface, always valid).
        // SAFETY: `rect` is the caller's optional read-only RECT pointer.
        let provided = unsafe { ValueIn::<D3DRECT>::read_opt(rect) };
        // YUY2/UYVY are 2×1-macropixel packed formats in D3D9, but we map them to
        // a 1×1 RG8 surface (block_w/h stay 1 so the pitch/upload path is correct).
        // For DEFAULT-pool lock validation they nonetheless require 2-pixel X
        // alignment, so derive a YUV-aware block size
        // here without disturbing the stored block_w/h.
        // The planar 4:2:0 formats share one chroma sample across a 2×2 luma
        // block, so their rects align in both directions.
        let (vbw, vbh) = match ti.d3d_format {
            D3DFMT_YUY2 | D3DFMT_UYVY => (2, 1),
            D3DFMT_YV12 | D3DFMT_NV12 => (2, 2),
            _ => (ti.block_w, ti.block_h),
        };
        if provided.is_some_and(|r| !default_lock_rect_valid(&r, mip_w, mip_h, vbw, vbh)) {
            return D3DERR_INVALIDCALL;
        }
    }
    let dirty_rect = parse_rect(rect, mip_w, mip_h);
    // A `D3DLOCK_DISCARD` the lock cannot honour (partial rect, CPU pool) and
    // a `D3DLOCK_NOOVERWRITE` (not a texture lock flag) are dropped here, so
    // every consumer below sees the flags the lock is served with.
    let flags = ti.served_lock_flags(level_u, dirty_rect, flags);
    // A level the GPU wrote with no CPU mirror has to be read back before the
    // Lock hands out a pointer into staging, and before `lock_region_ptr` may
    // rename the box (a preserve then copies the fresh bytes). A surviving
    // `D3DLOCK_DISCARD` is a whole-level one and promises a whole-level
    // overwrite, so it skips the stall and the claim goes with it: the staging
    // this Lock hands out is what the level holds next. A render-target level
    // is the GPU's after any pass, so it is claimed here first.
    ti.claim_gpu_drawn_for_cpu_read(0, level_u);
    let discard = flags & D3DLOCK_DISCARD != 0;
    // A DISCARD lock is still the level's exposure: the first one hands out
    // zero where nothing was ever written, as every other first lock does.
    if discard {
        ti.expose_staging(0, level_u);
    }
    if !ti.move_subresource_to_staging(0, level_u, discard) {
        return D3DERR_INVALIDCALL;
    }
    let read_only = flags & D3DLOCK_READONLY != 0;
    let no_dirty = flags & D3DLOCK_NO_DIRTY_UPDATE != 0;

    let Some((ptr, pitch, _offset)) = ti.lock_region_ptr(level_u, dirty_rect, flags) else {
        return D3DERR_INVALIDCALL;
    };
    crate::page_box_pool::debug_assert_lock_memory(&ti.staging[level_u]);
    ti.level_authority.staging_wrote(0, level_u);
    ti.stash_lock(level_u, read_only, no_dirty, dirty_rect);

    // D3DLOCKED_RECT.pitch is i32 by D3D9 spec but always non-negative —
    // bit-preserving cast.
    let locked = D3DLOCKED_RECT {
        pitch: pitch.cast_signed(),
        bits: ptr.cast::<c_void>(),
    };
    // SAFETY: `out_locked_rect` is non-null (checked above) and per the
    // D3D9 ABI points to a writable `D3DLOCKED_RECT` slot owned by the
    // caller; alignment is not assumed.
    unsafe { OutPtr::write_opt(out_locked_rect, locked) };

    mtld3d_shared::crumb!(
        "api:tex_lock",
        (u64::from(level_u8) << 32) | u64::from(flags),
        ptr as usize as u64,
    );
    mtld3d_shared::crumb!(
        "tex_lock:geom",
        ti.texture_id.raw(),
        (u64::from(mip_w) << 32) | u64::from(mip_h),
    );

    let unknown = flags & !D3DLOCK_KNOWN_BITS;
    if unknown != 0 {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET, "texture_lock_rect: unrecognised D3DLOCK bits {unknown:#x} ignored");
    }

    0 // S_OK
}

/// The `INVALIDCALL` `UnlockRect` answers for a level past the mip chain.
///
/// Out of line so the unlock path does not build the log arguments.
#[cold]
#[inline(never)]
fn reject_unlock_level(level: u32) -> i32 {
    mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
        "IDirect3DTexture9::UnlockRect: level {level} past the mip chain → INVALIDCALL"
    );
    D3DERR_INVALIDCALL
}

extern "system" fn texture_unlock_rect(this: *mut c_void, level: u32) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per IDirect3DTexture9 ABI.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let ti = obj.inner_mut();
    // Checked before anything narrows `level`: an application may pass any
    // `u32`, and a level past the chain is INVALIDCALL, never a panic.
    if level >= ti.app_level_count() {
        return reject_unlock_level(level);
    }
    mtld3d_shared::crumb!("api:tex_ulock", u64::from(level));
    let level_u = level as usize;
    let (read_only, no_dirty, was_locked, lock_rect) = ti.take_lock(level_u);
    if !was_locked {
        // A texture-level surface's (and IDirect3DTexture9::UnlockRect's)
        // Unlock-without-Lock / double-Unlock returns S_OK in D3D9 for a
        // D3DRTYPE_TEXTURE surface. (The offscreen-plain INVALIDCALL contract
        // lives on the standalone surface path in surface::surface_unlock_rect,
        // not here.)
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "texture_unlock_rect: Unlock without matching Lock (level={level_u}) → S_OK"
        );
        return 0;
    }
    // A READONLY lock wrote nothing, so it normally schedules no upload — EXCEPT
    // a mip's very FIRST lock, which must still upload its initial sysmem
    // contents once (D3D9 "managed textures are initially dirty"; a managed mip
    // filled only via a READONLY lock must still reach VRAM). A READONLY re-lock
    // of an already-uploaded mip stays a true no-op, and so does one of a mip
    // this lock read back from the GPU, which counts as its upload. Gating on
    // `was_uploaded` (not the pool) avoids clobbering GPU-autogenerated
    // sub-mips: those are never locked, so they keep their generated contents.
    if read_only && ti.was_uploaded[level_u] {
        return 0;
    }
    // A non-READONLY Unlock adds the locked rect (the whole mip for a rect-less
    // Lock) to the UpdateTexture source dirty region; a later UpdateTexture
    // from this texture then copies it and clears the region. A
    // D3DLOCK_NO_DIRTY_UPDATE lock is excluded — UpdateTexture must ignore it. A
    // READONLY first lock wrote nothing, so it adds no UpdateTexture dirty rect;
    // it only triggers the one-time initial upload below.
    if !read_only && !no_dirty {
        ti.mark_update_dirty(level_u, lock_rect);
    }
    // Dynamic depth keeps explicit dirty updates: a no-dirty write changes only
    // its retained packed staging, until a later dirty write publishes it.
    if no_dirty && ti.flags.contains(TextureFlags::DEPTH_FORMAT) {
        return D3D_OK;
    }
    // Managed staging can be newer than its sampled image. An unannounced
    // write leaves existing publication regions intact, but adds none. The
    // first upload still publishes the initially dirty mip.
    let managed_no_dirty = no_dirty && ti.d3d_pool == D3DPOOL_MANAGED;
    if managed_no_dirty && ti.was_uploaded[level_u] {
        return D3D_OK;
    }
    // Lazy upload: flag the mip dirty. Bind-time `flush_dirty_mips`
    // dispatches the actual upload via `schedule_upload`, so Unlock is a
    // single byte write and the Box+Arc+Vec work happens at the first bind
    // after it; a render-target texture publishes at the end of this call
    // instead (`publish_gpu_drawn_write`). A writing Lock marks the rect it
    // named and a READONLY first lock the whole mip; a mip's first upload
    // carries the whole mip unless the GPU holds its pixels (`upload_rect`).
    match lock_rect {
        Some(rect) if !read_only && !managed_no_dirty => ti.mark_written_region(level_u, rect),
        _ => ti.mark_mip_dirty(level_u),
    }
    let texture_id = ti.texture_id;
    let device_inner_ptr = ti.device_inner;
    mtld3d_shared::log_once_trace_by!(
        target: TEX_TRACE_TARGET, key: (texture_id.raw() << 8) | (level_u as u64 & 0xff),
        "tex {texture_id:#x} mip {level_u} dirty (deferred upload)"
    );
    // Force snapshot re-emit on the next draw: bind-time
    // `flush_dirty_mips` only runs when the API thread re-walks stage
    // bindings, which only happens when SnapshotDirty is non-empty.
    // Without this, an Unlock between two draws with otherwise-clean
    // state would leave the upload un-scheduled and the second draw
    // would sample stale GPU content. We don't check "is this texture
    // bound" here — any over-dirty just causes one redundant snapshot
    // re-emit, which the LastBoundCache + ScratchSlice cache dedup at
    // the encoder.
    if device_inner_ptr != 0 {
        // SAFETY: `device_inner` is the `DeviceInner*` recorded at
        // texture creation; the device outlives every texture it owns
        // (textures hold a refcount on the device via their COM ABI).
        let dev = unsafe { &mut *(device_inner_ptr as *mut DeviceInner) };
        dev.mark_snapshot_dirty_all();
        publish_gpu_drawn_write(ti, dev);
    }
    0 // S_OK
}

extern "system" fn texture_add_dirty_rect(this: *mut c_void, rect: *const c_void) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per the ABI. InPtrMut
    // so we can union the rect into the source dirty region.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let ti = obj.inner_mut();
    let w = ti.mip_width(0);
    let h = ti.mip_height(0);
    // A non-NULL dirty rect must lie within the level-0 surface and be
    // non-empty/non-inverted, else INVALIDCALL. A NULL rect means "the whole
    // texture". Validated against sub-resource 0, per the D3D9 AddDirtyRect
    // validation rules.
    // SAFETY: `rect` is the *const RECT delivered by the game; null → None.
    let dirty = if let Some(r) = unsafe { ValueIn::<D3DRECT>::read_opt(rect) } {
        if r.x1 < 0
            || r.y1 < 0
            || r.x2 <= r.x1
            || r.y2 <= r.y1
            || r.x2.cast_unsigned() > w
            || r.y2.cast_unsigned() > h
        {
            return D3DERR_INVALIDCALL;
        }
        Some(DirtyRect {
            x: r.x1.cast_unsigned(),
            y: r.y1.cast_unsigned(),
            w: (r.x2 - r.x1).cast_unsigned(),
            h: (r.y2 - r.y1).cast_unsigned(),
        })
    } else {
        None
    };
    // AddDirtyRect probe (perf builds): does the game declare a usable changed
    // sub-region we could use to shrink the whole-mip preserve into a dirty-rect
    // snapshot upload? `partial` = the rect is narrower than the level-0 surface;
    // `area_bp` = its area in basis points of the mip (whole-mip / NULL = 10000).
    // Surfaces in the `AddDirtyRect` row of the Resources(textures) summary.
    let di = ti.device_inner;
    if di != 0 {
        let partial = dirty.is_some_and(|r| r.x > 0 || r.y > 0 || r.w < w || r.h < h);
        let area_bp = dirty.map_or(10000, |r| {
            // A dirty sub-rect has `r.w <= w` and `r.h <= h`, so the basis-point
            // ratio is at most 10000 and always fits `u32`; fall back to "whole
            // mip" (10000) on the impossible overflow rather than truncating.
            u32::try_from(
                (u64::from(r.w) * u64::from(r.h) * 10000) / (u64::from(w) * u64::from(h)).max(1),
            )
            .unwrap_or(10000)
        });
        DeviceInner::from_ptr(di)
            .perf_mut()
            .bump_texture_add_dirty_rect(partial, area_bp);
    }
    // A format whose lock writes reach any block of the level publishes the
    // whole level here too.
    let dirty = ti.published_lock_rect(dirty);
    // Source dirtiness and managed GPU publication are separate consumers.
    // Other pools keep their existing metadata-only AddDirtyRect behavior.
    ti.mark_update_dirty_every_level(None, dirty);
    if ti.d3d_pool == D3DPOOL_MANAGED {
        let mut mip_rect = dirty;
        for level in 0..ti.app_level_count() as usize {
            if let Some(rect) = mip_rect {
                if let Some(region) = rect.clip_to_level(
                    ti.mip_width(level),
                    ti.mip_height(level),
                    ti.block_w,
                    ti.block_h,
                ) {
                    ti.mark_written_region(level, region);
                }
                mip_rect = Some(rect.next_mip());
            } else {
                ti.mark_mip_dirty(level);
            }
        }
        if di != 0 {
            // SAFETY: the texture owns a reference to this attached device;
            // the entry point holds its API lock.
            unsafe { &mut *(di as *mut DeviceInner) }.mark_snapshot_dirty_all();
        }
    }
    0 // S_OK
}

/// Whether a non-NULL `LockRect` rect is valid on a `D3DPOOL_DEFAULT` surface.
///
/// D3D9 validates a provided lock rect strictly on `D3DPOOL_DEFAULT`
/// surfaces: it must be in-bounds, non-empty/non-inverted,
/// and — for block-compressed formats — block-aligned (offsets on a block edge,
/// extents on a block edge or the surface edge). Returns false → INVALIDCALL.
/// SYSTEMMEM/MANAGED/SCRATCH surfaces accept any rect, and a NULL rect (whole
/// surface) is always valid, so this is only consulted for a non-NULL rect on a
/// DEFAULT-pool surface.
const fn default_lock_rect_valid(
    r: &D3DRECT,
    mip_w: u32,
    mip_h: u32,
    block_w: u32,
    block_h: u32,
) -> bool {
    if r.x1 < 0 || r.y1 < 0 || r.x2 <= r.x1 || r.y2 <= r.y1 {
        return false;
    }
    let x1 = r.x1.cast_unsigned();
    let y1 = r.y1.cast_unsigned();
    let x2 = r.x2.cast_unsigned();
    let y2 = r.y2.cast_unsigned();
    if x2 > mip_w || y2 > mip_h {
        return false;
    }
    x1.is_multiple_of(block_w)
        && y1.is_multiple_of(block_h)
        && (x2.is_multiple_of(block_w) || x2 == mip_w)
        && (y2.is_multiple_of(block_h) || y2 == mip_h)
}

/// Parse a `RECT*` passed by the game and clamp it to the mip dimensions.
///
/// `NULL` means "whole mip" → returns `None` so the caller substitutes
/// `DirtyRect::full(...)`. A non-null rect that is empty, inverted, or clamps to
/// zero area is loudly logged and likewise returns `None`.
fn parse_rect(rect: *const c_void, mip_w: u32, mip_h: u32) -> Option<DirtyRect> {
    // RECT and D3DRECT share the { left/x1, top/y1, right/x2, bottom/y2 }
    // i32 layout, so reusing D3DRECT here is safe for the RECT* the D3D9
    // Lock/AddDirtyRect APIs hand us. `ValueIn::read_opt` returns None on
    // null, which matches the spec's "NULL means whole mip" semantic.
    // SAFETY: `rect` is the *const c_void RECT* delivered by the game per
    // the IDirect3DTexture9 ABI; null is filtered.
    let r = unsafe { ValueIn::<D3DRECT>::read_opt(rect) }?;
    let x = r.x1.max(0).cast_unsigned();
    let y = r.y1.max(0).cast_unsigned();
    let x2 = r.x2.max(0).cast_unsigned();
    let y2 = r.y2.max(0).cast_unsigned();
    if x2 <= x || y2 <= y {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "texture: zero-area rect ({},{})-({},{}) → treating as full-mip",
            r.x1,
            r.y1,
            r.x2,
            r.y2
        );
        return None;
    }
    DirtyRect {
        x,
        y,
        w: x2 - x,
        h: y2 - y,
    }
    .clamp(mip_w, mip_h)
    .or_else(|| {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "texture: rect ({},{})-({},{}) clamped to zero on mip {mip_w}x{mip_h}",
            r.x1,
            r.y1,
            r.x2,
            r.y2
        );
        None
    })
}

/// What an upload of one subresource reads: its staging, or a snapshot of its box.
struct UploadSource {
    staging: PageBoxRead,
    /// Row stride of `staging`: the level's, or the snapshot's.
    src_pitch: u32,
    /// Slice stride of `staging`: the level's, or the snapshot's whole span.
    slice_pitch: u32,
    /// Byte offset of the box in a snapshot chunk; `None` for the staging.
    snapshot_offset: Option<u32>,
}

impl UploadSource {
    /// A read of the subresource's own staging pages.
    fn staging(pages: &Arc<PageBox>, src_pitch: u32, slice_pitch: u32) -> Self {
        Self {
            staging: PageBoxRead::new(Arc::clone(pages)),
            src_pitch,
            slice_pitch,
            snapshot_offset: None,
        }
    }
}

/// The source an upload of `rect` of `(face, level)` reads.
///
/// A subresource marked in `snapshot_staging` copies a partial box into the
/// device's snapshot arena, so the upload leaves its staging pages alone; any
/// other upload, and one the arena cannot take, reads the staging at
/// `slice_pitch`. A volume level, a depth format and a planar YUV level always
/// read the staging: their uploads take paths that address the whole level.
fn upload_source(
    ti: &TextureInner,
    dev: &mut DeviceInner,
    (face, level): (u32, usize),
    rect: DirtyRect,
    slice_pitch: u32,
) -> UploadSource {
    use mtld3d_core::texture_staging::SnapshotBox;
    let pages = ti.cube.as_deref().map_or_else(
        || &ti.staging[level],
        |cube| {
            &cube.staging[ti
                .cube_subresource_index(face, level)
                .expect("validated cube subresource")]
        },
    );
    let src_pitch = ti.mip_bytes_per_row(level);
    if ti.snapshot_staging & ti.observed_bit(face, level) == 0
        || ti.depth > 1
        || ti.flags.contains(TextureFlags::DEPTH_FORMAT)
        || ti.planar_storage_extent().is_some()
    {
        return UploadSource::staging(pages, src_pitch, slice_pitch);
    }
    // The upload pass addresses its source by texel and takes any 16-byte
    // aligned pitch; a blit needs the device's linear texture alignment, so
    // a snapshot never falls into the encoder's repack.
    let expansion =
        mtld3d_core::upload_pass::is_expanded_upload(ti.d3d_format, ti.metal_pixel_format);
    let align = u32::try_from(mtld3d_core::upload_snapshot::SNAPSHOT_ALIGN).expect("16 fits u32");
    let pitch_align = if expansion {
        align
    } else {
        align.max(dev.gpu_caps().min_linear_texture_align)
    };
    let layout = match mtld3d_core::texture_staging::snapshot_box(
        rect,
        ti.mip_shape(level),
        ti.block_bytes,
        src_pitch,
        pitch_align,
    ) {
        SnapshotBox::Copy(layout) => layout,
        // A whole-level upload reads the staging by design: a whole-level
        // write already moves to bare pages.
        SnapshotBox::WholeLevel => return UploadSource::staging(pages, src_pitch, slice_pitch),
        SnapshotBox::Declined => {
            mtld3d_shared::log_once_info!(
                target: crate::LOG_TARGET,
                "texture upload snapshot: a box off the compressed block grid or larger than an \
                 arena chunk reads the staging, so the next partial lock of its level renames it \
                 again"
            );
            dev.perf_mut().bump_texture_snapshot_declined();
            return UploadSource::staging(pages, src_pitch, slice_pitch);
        }
    };
    if !layout.fits_source(src_pitch, pages.logical_len()) {
        mtld3d_shared::log_once_warn!(
            target: crate::LOG_TARGET,
            "texture upload snapshot: the box's rows reach past the level's staging \
             ({} bytes) → the upload reads the staging",
            pages.logical_len()
        );
        dev.perf_mut().bump_texture_snapshot_declined();
        return UploadSource::staging(pages, src_pitch, slice_pitch);
    }
    let source = &pages.as_slice()[..pages.logical_len()];
    let mut written = write_snapshot(dev, source, src_pitch, &layout);
    if written.is_none() {
        match wait_for_snapshot_room(dev) {
            SnapshotRoom::Waited => written = write_snapshot(dev, source, src_pitch, &layout),
            SnapshotRoom::Recording => {
                return UploadSource::staging(pages, src_pitch, slice_pitch);
            }
            SnapshotRoom::NoWait => {}
        }
    }
    let Some(snapshot) = written else {
        mtld3d_shared::log_once_info!(
            target: crate::LOG_TARGET,
            "texture upload snapshot: every arena chunk is still read and the arena is at its \
             cap after a wait for the oldest chunk, or one already covered it, or a new chunk \
             could not be allocated → the upload reads the staging and the next partial lock \
             of its level may rename it"
        );
        dev.perf_mut().bump_texture_snapshot_full();
        return UploadSource::staging(pages, src_pitch, slice_pitch);
    };
    dev.perf_mut().bump_texture_snapshot(layout.len);
    UploadSource {
        staging: snapshot.read,
        src_pitch: layout.pitch,
        slice_pitch: layout.len,
        snapshot_offset: Some(snapshot.offset),
    }
}

/// Copy the box `layout` describes out of `source` into the device's snapshot arena.
///
/// The snapshot is stamped with the submit sequence of the frame being
/// recorded, the one whose upload reads it.
fn write_snapshot(
    dev: &mut DeviceInner,
    source: &[u8],
    src_pitch: u32,
    layout: &mtld3d_core::texture_staging::SnapshotLayout,
) -> Option<mtld3d_core::upload_snapshot::UploadSnapshot> {
    let seq = dev.current_seq();
    dev.upload_snapshots_mut()
        .write(layout.len as usize, seq, |destination| {
            mtld3d_core::texture_staging::copy_rows(
                source,
                layout.src_offset,
                src_pitch as usize,
                destination,
                layout.pitch as usize,
                layout.row_bytes as usize,
                layout.rows as usize,
            )
        })
}

/// What a full snapshot arena's wait for its oldest chunk came to.
enum SnapshotRoom {
    /// The wait ran; the write may find room now.
    Waited,
    /// The frame being recorded reads the oldest chunk, which no wait can free.
    Recording,
    /// No wait applies, or the wait failed.
    ///
    /// The arena is not at its cap with its oldest chunk read, or an earlier
    /// wait already covered that chunk's sequence.
    NoWait,
}

/// Wait for a full snapshot arena's oldest chunk to lose its readers.
///
/// The arena is at its cap and its oldest chunk still read, so a write can
/// only find room once the submission that recorded that chunk's newest
/// snapshot has retired and the encoder has dropped the reads. One wait frees
/// a whole chunk, where reading the staging instead costs a whole-level copy
/// at each later partial lock of the level. A chunk the frame being recorded
/// still reads cannot come free, since that frame has not been submitted:
/// that is counted as `recording` and the upload reads the staging. The wait
/// does not prove the chunk free (a replay after an aborted submit keeps its
/// read), so the caller writes again and falls back as a full arena does,
/// and the arena does not ask for a second wait on the same sequence.
fn wait_for_snapshot_room(dev: &mut DeviceInner) -> SnapshotRoom {
    let Some(seq) = dev.upload_snapshots_mut().wait_target() else {
        return SnapshotRoom::NoWait;
    };
    if seq >= dev.current_seq() {
        mtld3d_shared::log_once_info!(
            target: crate::LOG_TARGET,
            "texture upload snapshot: the arena is full and its oldest chunk is read by the frame \
             being recorded, which no wait can retire → the upload reads the staging"
        );
        dev.perf_mut().bump_texture_snapshot_wait_recording();
        return SnapshotRoom::Recording;
    }
    dev.upload_snapshots_mut().note_wait(seq);
    dev.perf_mut().bump_texture_snapshot_wait();
    let _wait =
        mtld3d_core::perf::CycleAddTimer::start(dev.perf_mut().texture_snapshot_wait_cycles_ptr());
    if dev.retire_uploads_through(seq).is_ok() {
        SnapshotRoom::Waited
    } else {
        SnapshotRoom::NoWait
    }
}

/// Build the upload operation and push it onto the current frame's op list.
///
/// The operation holds an `Arc` clone of the staging mip plus a snapshot of
/// the D3D9 format / pitch / bpp — refcount bump, zero memcpy on the API
/// thread. `ORDERED` runs it in application order, after the passes recorded
/// before it; otherwise it leads the frame it is recorded in.
///
/// Also stamps the current submit seq onto the mip's `last_submit_seq`
/// so a later `LockRect` can detect GPU-in-flight contention the same
/// way the VB/IB slab does. With lazy upload, this is the **sole**
/// stamp site for `last_submit_seq` — Unlock no longer stamps because
/// no upload is dispatched there. Stamping at the dispatch moment is
/// the correct semantic.
///
/// Caller passes `dev` explicitly to avoid lifting a second `&mut
/// DeviceInner` from `ti.device_inner` when a parent caller (e.g.
/// `snapshot_stage_bindings`) already holds one.
fn schedule_upload<const ORDERED: bool>(
    ti: &mut TextureInner,
    dev: &mut DeviceInner,
    level: u32,
    rect: DirtyRect,
) {
    let level_u = level as usize;
    // An `AddDirtyRect` can publish a level no lock exposed; it uploads zero.
    ti.expose_staging(0, level_u);
    let released = ti.dropped_staging & (1u32 << level_u) != 0;
    if !released {
        ti.zero_uploaded &= !(1u32 << level_u);
    }
    if released && !ti.stage_released_level_for_upload(level_u) {
        // Nothing to upload from: the level's bytes live on the GPU only. A
        // re-upload request (eviction, device rehydration) for it is moot.
        mtld3d_shared::log_once_warn_by!(
            target: crate::LOG_TARGET,
            key: ti.texture_id.raw(),
            "texture {:#x}: upload of level {level} requested after its staging was released; \
             the GPU copy stands",
            ti.texture_id.raw()
        );
        return;
    }
    let rect = ti.upload_rect(0, level_u, rect);
    // A const-generic test: the bind-time instantiation keeps its code as it
    // was, and the ordered one pays this compare at the identity scale.
    if ORDERED && !ti.render_scale.is_identity() {
        schedule_resampled_upload(ti, dev, level, rect);
        return;
    }
    // Volume (3D) textures upload `(depth >> level)` slices; 2D textures are
    // `depth == 1` (the encoder then keeps the untouched single-slice path).
    // `slice_pitch` is the box slice stride — `row_pitch * ceil(mip_h /
    // block_h)`, the same block-aware formula `lock_box` uses — and is only
    // consulted by the volume blit path.
    let block_rows = ti.mip_height(level_u).div_ceil(ti.block_h.max(1));
    let slice_pitch = ti.mip_bytes_per_row(level_u).saturating_mul(block_rows);
    // A planar YUV level always uploads whole. A dirty rect is in luma texels,
    // and the chroma that belongs to it sits in other rows of the allocation,
    // so no sub-rect of the backing texture carries one write. The whole
    // upload reads `pitch * storage_rows` bytes from offset 0, which is the
    // staging's logical length by construction, so the source span the
    // encoder checks always ends exactly at the allocation's end.
    let rect = ti
        .planar_storage_extent()
        .map_or(rect, |(pitch, rows)| DirtyRect::full(pitch, rows));
    // Every byte of a level the game cannot lock again is on the GPU once this
    // upload is emitted: each write since the staging was allocated was
    // uploaded by the flush that followed it, this one included, and together
    // they cover the level. The release waits for the encoder's answer, since
    // a declined upload is retried from the staging this would have released.
    let release_staging = ti.staging_droppable(level_u) && ti.staging_fully_written(level_u);
    let upload_generation = ti.next_upload_generation(level_u);
    if ti.staging[level_u].has_readers() && ti.last_submit_seq[level_u] != dev.current_seq() {
        ti.observed_staging |= ti.observed_bit(0, level_u);
    }
    let source = upload_source(ti, dev, (0, level_u), rect, slice_pitch);
    let snapshot_offset = source.snapshot_offset;
    let job = TextureUploadJob {
        info: ti.texture_info(),
        staging: source.staging,
        level,
        destination_slice: 0,
        staging_index: level_u,
        origin_x: rect.x,
        origin_y: rect.y,
        region_w: rect.w,
        region_h: rect.h,
        src_d3d_format: ti.d3d_format,
        src_pitch: source.src_pitch,
        bytes_per_pixel: ti.bytes_per_pixel,
        depth: (ti.depth >> level).max(1),
        slice_pitch: source.slice_pitch,
        redirty: dev.upload_redirty(),
        release_staging,
        upload_generation,
        snapshot_offset,
    };
    let texture_id = ti.texture_id;
    let regen_mipmaps = ti.autogen_mipmap() && level == 0;
    // A snapshot leaves the staging unread, so the level's in-flight stamp
    // stays as it was, as for a resampled upload.
    if snapshot_offset.is_none() {
        ti.last_submit_seq[level as usize] = dev.current_seq();
    }
    ti.was_uploaded[level as usize] = true;
    // Once per (texture, level, whole-or-partial), so a log shows which levels
    // publish sub-rects and which always go whole.
    let partial = !ti.write_covers_level(level_u, rect);
    mtld3d_shared::log_once_trace_by!(
        target: TEX_TRACE_TARGET,
        key: (texture_id.raw() << 8) | (level_u as u64 & 0x7f) | (u64::from(partial) << 7),
        "tex {texture_id:#x} mip {level} upload {},{} {}x{}",
        rect.x,
        rect.y,
        rect.w,
        rect.h
    );
    dev.push_control(crate::device::UploadTextureAndMipsOp {
        job,
        texture_id,
        flags: {
            let mut flags = crate::device::UploadTextureOpFlags::empty();
            flags.set(crate::device::UploadTextureOpFlags::ORDERED, ORDERED);
            flags.set(
                crate::device::UploadTextureOpFlags::REGENERATE_MIPMAPS,
                regen_mipmaps,
            );
            flags
        },
    });
}

/// Upload a written rect of a level `render.scale` shrinks, resampled into its Metal level.
///
/// The staging holds the rect at the extent D3D9 reports and the level's
/// Metal texture is smaller, so no buffer copy can carry it. Its rows go to
/// the encoder as a colour region update instead, which stages them at their
/// own extent and resamples them into the rect's rasterized counterpart, in
/// application order. Only the rect goes: the texels around it stay as the GPU
/// holds them rather than taking a resample down and back up.
///
/// Only a 2D render-target texture created at the reported back-buffer size
/// is scaled, and every CPU write into one publishes in order
/// ([`publish_gpu_drawn_write`]), so the ordered upload path is the one
/// that comes here. The GPU never reads the staging for this upload, so the
/// level's in-flight stamp stays as it was.
fn schedule_resampled_upload(
    ti: &mut TextureInner,
    dev: &mut DeviceInner,
    level: u32,
    rect: DirtyRect,
) {
    let level_u = level as usize;
    let texture_id = ti.texture_id;
    let bpp = ti.bytes_per_pixel as usize;
    let pitch = ti.mip_bytes_per_row(level_u) as usize;
    let row_bytes = rect.w as usize * bpp;
    let staging = &ti.staging[level_u];
    let mut rows = vec![0; row_bytes * rect.h as usize];
    let copied = mtld3d_core::texture_staging::copy_rows(
        &staging.as_slice()[..staging.logical_len()],
        rect.y as usize * pitch + rect.x as usize * bpp,
        pitch,
        &mut rows,
        row_bytes,
        row_bytes,
        rect.h as usize,
    );
    if !copied || rows.is_empty() {
        mtld3d_shared::log_once_warn_by!(
            target: crate::LOG_TARGET,
            key: texture_id.raw(),
            "texture {:#x}: level {level} rect {},{} {}x{} has no rows to resample into its \
             scaled texture ({bpp} bytes per texel); the write is not uploaded",
            texture_id.raw(),
            rect.x,
            rect.y,
            rect.w,
            rect.h
        );
        return;
    }
    let logical = (ti.mip_width(level_u), ti.mip_height(level_u));
    let texture = TargetExtent::mip_level(
        ti.render_scale,
        logical,
        ti.render_extent(),
        ti.metal_level(level_u),
    )
    .texture();
    mtld3d_shared::log_once_trace_by!(
        target: TEX_TRACE_TARGET,
        key: (texture_id.raw() << 8) | (level_u as u64 & 0xff),
        "tex {texture_id:#x} mip {level} resampled upload {},{} {}x{} into {}x{}",
        rect.x,
        rect.y,
        rect.w,
        rect.h,
        texture.0,
        texture.1
    );
    // SAFETY: the captured token moves directly into this frame's operation.
    let bytes = unsafe { dev.capture_frame_bytes(&rows) };
    dev.push_control(crate::device::UpdateColorRegionOp {
        kind: StretchKind::Texture(ti.texture_info()),
        target: ColorRegionUpdate {
            level,
            format: ti.metal_pixel_format,
            origin: (rect.x, rect.y),
            extent: (rect.w, rect.h),
            logical,
            texture,
            scale: ti.render_scale,
            bytes_per_row: u32::try_from(row_bytes).expect("a level row fits u32"),
        },
        bytes,
    });
    ti.was_uploaded[level_u] = true;
    if ti.autogen_mipmap() && level == 0 {
        dev.push_control(crate::device::GenerateMipmapsOrderedOp { old_id: texture_id });
    }
}

fn schedule_cube_upload<const ORDERED: bool>(
    ti: &mut TextureInner,
    dev: &mut DeviceInner,
    face: u32,
    level: u32,
    rect: DirtyRect,
) {
    let level_u = level as usize;
    // A guard, one bit test: every path that marks a face for upload exposes
    // it first (a cube's `AddDirtyRect` marks only the `UpdateTexture`
    // region), so this zeroes only a face a later path publishes unexposed.
    ti.expose_staging(face, level_u);
    let index = ti
        .cube_subresource_index(face, level_u)
        .expect("validated cube subresource");
    let rect = ti.upload_rect(face, level_u, rect);
    let block_rows = ti.mip_height(level_u).div_ceil(ti.block_h.max(1));
    let slice_pitch = ti.mip_bytes_per_row(level_u).saturating_mul(block_rows);
    let partial = !ti.write_covers_level(level_u, rect);
    let texture_id = ti.texture_id;
    mtld3d_shared::log_once_trace_by!(
        target: TEX_TRACE_TARGET,
        key: (texture_id.raw() << 8) | (index as u64 & 0x7f) | (u64::from(partial) << 7),
        "cube {texture_id:#x} face {face} mip {level} upload {},{} {}x{}",
        rect.x,
        rect.y,
        rect.w,
        rect.h
    );
    let bit = ti.observed_bit(face, level_u);
    let source = upload_source(ti, dev, (face, level_u), rect, slice_pitch);
    let snapshot_offset = source.snapshot_offset;
    let cube = ti.cube.as_deref_mut().expect("cube storage");
    let older_reader =
        cube.staging[index].has_readers() && cube.last_submit_seq[index] != dev.current_seq();
    // A snapshot leaves the staging unread, so its in-flight stamp stays.
    if snapshot_offset.is_none() {
        cube.last_submit_seq[index] = dev.current_seq();
    }
    cube.was_uploaded[index] = true;
    if older_reader {
        ti.observed_staging |= bit;
    }
    let job = TextureUploadJob {
        info: ti.texture_info(),
        staging: source.staging,
        level,
        destination_slice: face,
        staging_index: index,
        origin_x: rect.x,
        origin_y: rect.y,
        region_w: rect.w,
        region_h: rect.h,
        src_d3d_format: ti.d3d_format,
        src_pitch: source.src_pitch,
        bytes_per_pixel: ti.bytes_per_pixel,
        depth: 1,
        slice_pitch: source.slice_pitch,
        redirty: dev.upload_redirty(),
        // A cube is outside the staging-droppable class: its faces are
        // written and uploaded by paths that expect the level to be there.
        release_staging: false,
        upload_generation: ti.level_authority.number_upload(),
        snapshot_offset,
    };
    if ORDERED {
        // The ordered placement rides the flags only the mip-carrying form
        // has; the chain, if any, is regenerated by the caller's own op.
        dev.push_control(crate::device::UploadTextureAndMipsOp {
            job,
            texture_id,
            flags: crate::device::UploadTextureOpFlags::ORDERED,
        });
    } else {
        dev.push_control(crate::device::UploadTextureOp { job });
    }
}

/// Re-mark a subresource whose upload the encoder emitted nothing for.
///
/// The bind-time flush takes a level's dirty bit and its pending rectangle
/// before the job crosses to the encoder thread, so an upload that reaches no
/// command buffer leaves the region unannounced: a writing `UnlockRect`
/// publishes only the rectangle the game locked, and the level is not
/// re-announced until the game writes those texels again. Restoring the dirty
/// state here schedules the retry, and the caller publishes it in application
/// order at once ([`flush_converted_mips`]), so it lands under the GPU writes
/// issued after it rather than at the head of the frame that next binds the
/// texture, over them. `rect` is the job's own
/// region, so a first upload the scheduler widened to the whole level
/// (`TextureInner::upload_rect`) retries whole although the
/// subresource already counts as uploaded. The rectangle unions with anything
/// the game has written since, and a write that already covers the level
/// keeps it whole, so the retry never narrows what was going to be uploaded
/// anyway.
///
/// A retry is no staging write, so it leaves the level's staging coverage as
/// the game's writes made it: a widened first upload of a level the game
/// wrote in part does not make the staging releasable. Cubes keep no
/// coverage. For the same reason it leaves the GPU's claim on the
/// subresource standing.
///
/// A GPU write recorded on the subresource after the declined upload was
/// scheduled (`generation` is the upload's number) drops the retry, and the
/// call returns false: a claim, or a binding as an attachment that ended
/// after it or is still open (`bound`, stamped here first,
/// [`crate::bound_rt::BoundRt::stamp_open_bindings`]). The retry would run after that write
/// and put pixels older than it back on the GPU; dropped, the GPU's copy
/// keeps the newer write. What the upload carried outside that write is lost
/// with the decline. A presumed claim records no write and drops nothing
/// ([`LevelAuthorityMask::gpu_presumed`]).
pub fn redirty_declined_upload(
    ti: &mut TextureInner,
    bound: &crate::bound_rt::BoundRt,
    face: u32,
    level: usize,
    rect: DirtyRect,
    generation: u32,
) -> bool {
    bound.stamp_open_bindings(ti);
    if ti.level_authority.claimed_after(face, level, generation) {
        mtld3d_shared::log_once_warn_by!(
            target: crate::LOG_TARGET,
            key: ti.texture_id.raw(),
            "texture {:#x}: declined upload of face {face} level {level} not retried, the GPU \
             wrote the level after it; the region outside that write keeps the older pixels",
            ti.texture_id.raw()
        );
        return false;
    }
    if ti.flags.contains(TextureFlags::CUBE) {
        ti.mark_cube_declined_upload(face, level, rect);
    } else {
        ti.mark_declined_upload(level, rect);
    }
    true
}

/// Retry the uploads of `ti` the encoder declined, ahead of the `Present` drain.
///
/// For a read back, after a flush that had the encoder answer every upload
/// sent before it: a write the GPU never received has to reach it before the
/// read copies the level. Each decline goes through
/// [`redirty_declined_upload`], as the drain's would. Returns whether any
/// retry was scheduled; the caller publishes it.
fn retry_declined_uploads_now(ti: &mut TextureInner, dev: &DeviceInner) -> bool {
    let declined = dev.upload_redirty().take_pending_for(ti.texture_id);
    let mut retried = false;
    for entry in &declined {
        retried |= redirty_declined_upload(
            ti,
            dev.bound_rt(),
            entry.face,
            entry.level as usize,
            entry.rect,
            entry.generation,
        );
    }
    retried
}

/// Release the staging of a level whose upload the encoder emitted.
///
/// The scheduler asked for the release when it built the job and the GPU now
/// holds every texel of the level, so the pages are redundant: this is the
/// half of the 32-bit footprint saving that has to wait for an answer, since
/// a declined upload is retried from exactly these pages. The job carries its
/// own `Arc` of them, so an upload the encoder still holds for replay keeps
/// reading what it was built from.
///
/// The conditions are re-read here because the level's state moves while the
/// answer is in flight. A later upload of the level may still be waiting for
/// an answer of its own, and would be retried from these pages; a write that
/// landed after the upload was scheduled marks the level dirty and its bytes
/// have reached no command buffer yet; a lock or a device context maps the
/// pages; a rename or a release of its own leaves the coverage short of the
/// whole level. Each of them keeps the staging, and the level is offered
/// again by the answer or the upload that follows.
pub fn release_emitted_staging(ti: &mut TextureInner, level: usize, generation: u32) {
    if level >= (ti.levels as usize).min(32) {
        return;
    }
    if !ti.is_latest_upload(level, generation) || ti.dirty_mask & (1u32 << level) != 0 {
        return;
    }
    if !ti.staging_droppable(level) || !ti.staging_fully_written(level) {
        return;
    }
    ti.drop_staging(level);
}

/// Mark a managed texture's uploaded mips dirty for the next `flush_dirty_mips`.
///
/// That replays the staging upload, which is what makes the eviction free of
/// consequence: the runtime owns a `D3DPOOL_MANAGED` texture's system-memory
/// copy, so the pixels come back. Every other pool is skipped, because nothing
/// else has a copy worth replaying. A `D3DPOOL_DEFAULT` texture's staging is
/// whatever its last lock wrote, and a render target, a RESZ destination or a
/// `StretchRect` destination holds pixels that exist only on the device, which
/// the replay would overwrite; the CPU-only pools have no device copy to drop.
/// Returns `Some(texture_id)` when any mip was marked so
/// `evict_managed_resources` can enqueue a cache eviction; `None` for an
/// unwritten managed texture and for every other pool.
pub fn evict_mark_dirty(ti: &mut TextureInner) -> Option<TextureId> {
    if !mtld3d_core::pool::is_runtime_managed(ti.d3d_pool) {
        return None;
    }
    if ti.flags.contains(TextureFlags::CUBE) {
        let mut had_uploads = false;
        for face in 0..CUBE_FACE_COUNT {
            for level in 0..ti.levels as usize {
                let index = ti
                    .cube_subresource_index(face, level)
                    .expect("validated cube subresource");
                if ti.cube.as_deref().expect("cube storage").was_uploaded[index] {
                    ti.mark_cube_dirty(face, level);
                    had_uploads = true;
                }
            }
        }
        return had_uploads.then_some(ti.texture_id);
    }
    let mut had_uploads = false;
    for level in 0..ti.levels as usize {
        if ti.was_uploaded[level] {
            ti.mark_mip_dirty(level);
            had_uploads = true;
        }
    }
    had_uploads.then_some(ti.texture_id)
}

/// Detect cross-device migration of a managed texture and prepare it for re-upload.
///
/// `D3DPOOL_MANAGED` textures survive a `Release` + `CreateDevice` (the game
/// keeps holding `IDirect3DTexture9`), so a `TextureInner` created on the old
/// device can be bound on a new one. The new device's `FrameEncoder` has an
/// empty texture cache and a fresh seq counter; the old MTL handles stay with
/// the old device, which the texture's reference keeps alive until here.
///
/// Without rehydration: the bind-time `flush_dirty_mips` finds nothing
/// dirty (the old device's upload completed cleanly), `get_or_create_texture`
/// cache-misses → creates a fresh empty `MTLTexture`, and the draw samples
/// zeros.
///
/// With rehydration: every previously-uploaded mip flips back to dirty,
/// `last_submit_seq` resets (it was scoped to the old device's encoder),
/// `device_handle` repoints to the new `MTLDevice`, and `flush_dirty_mips`
/// dispatches re-uploads against fresh `MTLTextures` on the right device.
///
/// Idempotent: returns immediately when `ti.device_inner` already matches
/// `dev`. Called from every bind site (draw + `StretchRect` + similar).
///
/// Takes the wrapper rather than the inner state because the device reference
/// a texture holds is counted against the public refcount, which lives on the
/// wrapper, and has to move with `device_inner`.
#[inline]
pub fn rehydrate_for_device(tex: &mut Direct3DTexture9, dev: &mut DeviceInner) {
    let dev_ptr = std::ptr::from_mut::<DeviceInner>(dev) as u64;
    if tex.inner().device_inner == dev_ptr {
        return;
    }
    rehydrate_for_device_slow(tex, dev, dev_ptr);
}

/// Migration tail of [`rehydrate_for_device`], reached only on a device change.
///
/// Outlined `#[cold]` so the per-draw bind path inlines just the
/// same-device pointer compare above.
#[cold]
#[inline(never)]
fn rehydrate_for_device_slow(tex: &mut Direct3DTexture9, dev: &mut DeviceInner, dev_ptr: u64) {
    // A texture with a public reference holds exactly one reference on its
    // forwarding device, taken at registration or on the public 0->1 edge and
    // handed back on the 1->0 edge. That device is derived from
    // `device_inner`, so the reference moves with the texture: left where it
    // is, the `Release` answers with the adopting device, which never took
    // one, and the creating device is pinned for good. Both edges of the
    // `Reset` blocker the engine counts for a `D3DPOOL_DEFAULT` resource move
    // with it. A texture between devices answers null for the device it left.
    let pinned = tex.refcount > 0;
    let holder = tex.device_ref_holder();
    let blocks_reset = pinned && tex.blocks_reset_while_referenced();
    let left_behind = if pinned {
        tex.device_forward_target()
    } else {
        core::ptr::null_mut()
    };
    let ti = tex.inner_mut();
    let texture_id = ti.texture_id;
    let mut levels_remarked: u32 = 0;
    if ti.flags.contains(TextureFlags::CUBE) {
        for face in 0..CUBE_FACE_COUNT {
            for level in 0..ti.levels as usize {
                let index = ti
                    .cube_subresource_index(face, level)
                    .expect("validated cube subresource");
                let uploaded = {
                    let cube = ti.cube.as_deref_mut().expect("cube storage");
                    cube.last_submit_seq[index] = 0;
                    cube.was_uploaded[index]
                };
                if uploaded {
                    // Whole-level: the mark drops any pending partial rect an
                    // unflushed lock left behind, which would otherwise narrow
                    // this upload into the new device's empty face.
                    ti.mark_cube_dirty(face, level);
                    levels_remarked += 1;
                }
            }
        }
    } else {
        for level in 0..ti.levels as usize {
            if ti.was_uploaded[level] {
                ti.mark_mip_dirty(level);
                levels_remarked += 1;
            }
            // Old seq is from the old device's encoder counter, so it is meaningless.
            // on the new device. Zero it so `decide_lock_action` doesn't
            // misread "old huge seq vs new tiny coherent_seq" as GPU contention.
            ti.last_submit_seq[level] = 0;
        }
    }
    // An opened shared texture's storage is filed with the device that opened
    // it, and that device's destroy of the departed id releases it. The new
    // device holds no storage for it and cannot open any, so its creation of
    // the texture fails and the texture draws nothing there.
    if ti.flags.contains(TextureFlags::SHARED) {
        mtld3d_shared::log_once_warn!(
            target: crate::LOG_TARGET,
            "texture {texture_id:#x}: an opened shared texture is used on a device other than the \
             one that opened it, which has no storage for it; it draws nothing there"
        );
    }
    // A read back queued into the staging rides the frames of the device being
    // left, whose sequence numbers mean nothing to the adopting one.
    ti.settle_all_readbacks();
    // The device being left has to forget the texture: `finalize_texture`
    // deregisters from `device_inner` alone, which by then names the adopting
    // device, so an entry left on a device that is still alive dangles the
    // moment the texture is freed. Both that device's release teardown and its
    // `EvictManagedResources` walk their registry and dereference every entry.
    // Its encoder caches the texture's Metal storage under the same id, and
    // the destroy `finalize_texture` sends goes to the adopting device alone,
    // so this one has to drop it too. Its frame is its own lock's to write,
    // not this one's, so the id is filed with it and its next frame hand-off
    // records the destroy, behind every op it recorded before. A zero here is
    // a device already released, whose `detach_from_device` zeroed the link
    // and whose registry and caches went away with it.
    if ti.device_inner != 0 {
        let left = DeviceInner::from_ptr(ti.device_inner);
        left.note_departed_texture(texture_id);
        left.deregister_texture(std::ptr::from_mut::<TextureInner>(ti));
    }
    ti.device_inner = dev_ptr;
    ti.api_lock.store(dev.api_lock_ptr(), Ordering::Release);
    ti.device_handle = dev.device_handle();
    ti.point_cached_surfaces_at(std::ptr::from_mut::<DeviceInner>(dev));
    dev.register_texture(std::ptr::from_mut::<TextureInner>(ti));
    // Back on a device it left before that device dropped it: the storage
    // there is this texture's again, so the pending drop is called off.
    dev.cancel_departed_texture(texture_id);
    // Seed the new device's encoder texture_cache with this texture's
    // info so the per-draw stage binding (which carries only
    // `texture_id`) resolves to a real Metal handle without needing
    // TextureInfo on the per-draw bump. The warmup is drained at
    // `run_frame` before any op processes — including the bind that
    // triggered this rehydrate call. A system-memory texture has no Metal
    // texture on any device, so it seeds nothing.
    if !ti.is_cpu_only() {
        dev.push_texture_warmup(&ti.texture_info());
    }
    // A texture rasterized at a `render.scale` uploads only through the
    // ordered, resampled region update, which the bind-time flush never sends,
    // so the levels re-marked above go out here, ahead of the bind.
    if !ti.render_scale.is_identity() {
        flush_converted_mips(ti, dev);
    }
    let adopted = if pinned {
        tex.device_forward_target()
    } else {
        core::ptr::null_mut()
    };
    crate::device::device_wrapper_add_ref(adopted, holder);
    if blocks_reset {
        crate::device::device_wrapper_note_reset_blocker(adopted, true);
        crate::device::device_wrapper_note_reset_blocker(left_behind, false);
    }
    // Last, the way the public `Release` forwards it: this can be the
    // reference the device being left was still standing on. That device ends
    // under its own lock, which must not be waited for under this one's.
    dev.give_back_left_reference(left_behind, holder);
    log::info!(
        target: TEX_TRACE_TARGET,
        "tex {texture_id:#x} rehydrated for new device (re-marked {levels_remarked} mips dirty)"
    );
}

/// End a system-memory texture's CPU-only phase; report whether it was in one.
///
/// D3D9 samples a `D3DPOOL_SYSTEMMEM` texture bound at a texture stage, so a
/// sampling bind is where the pool stops meaning "no GPU allocation". Clearing
/// the flag is all this does: the caller queues the `MTLTexture` create, and
/// every level the application has written is already marked dirty, so the
/// flush that follows the bind uploads them.
pub fn promote_to_gpu(ti: &mut TextureInner) -> bool {
    if !ti.is_cpu_only() {
        return false;
    }
    ti.flags.remove(TextureFlags::CPU_ONLY);
    true
}

/// Walk a texture's `dirty_mask` and dispatch a full-mip upload for every dirty level.
///
/// Called at bind time from `device.rs::snapshot_stage_bindings` (every Draw)
/// and `device.rs::device_stretch_rect` (`StretchRect` texture-source).
/// Access is exclusive (D3D9 objects are single-threaded, or serialised by the
/// device `ApiLock` under `D3DCREATE_MULTITHREADED`), so the
/// `&mut TextureInner` and `&mut DeviceInner` here are sound: both are held
/// only for the duration of this call. The `dev` parameter avoids lifting a
/// second `&mut DeviceInner` from `ti.device_inner` (which would alias the
/// caller's already-held `dev` borrow).
#[inline]
pub fn flush_dirty_mips(ti: &mut TextureInner, dev: &mut DeviceInner) {
    if ti.dirty_mask == 0 {
        return;
    }
    flush_dirty_mips_slow::<false>(ti, dev);
}

/// Settle the read backs queued into `tex` before `dev` reads it or binds it for sampling.
///
/// `UpdateTexture` reads the source's staging. A bound texture uploads its
/// levels from a draw's stage walk, which cannot submit the frame a queued copy
/// rides, so a bound texture holds none: they settle at the bind, and a read
/// back into a level of a bound texture settles as soon as it is queued. Null
/// names nothing. A texture of another device settles on that device, whose
/// frames carry its copies.
#[inline]
pub fn settle_texture_readbacks(tex: *mut Direct3DTexture9, dev: &mut DeviceInner) {
    // SAFETY: `tex` is null or a live texture the caller is about to read or
    // bind, a distinct allocation from the device.
    let Some(tex) = (unsafe { tex.as_mut() }) else {
        return;
    };
    let ti = tex.inner_mut();
    if !ti.queued_readbacks.is_empty() {
        settle_texture_readbacks_slow(ti, dev);
    }
}

/// Settling tail of [`settle_texture_readbacks`], reached only when a read back is queued.
///
/// Outlined `#[cold]` so that `SetTexture` inlines just the gate above.
#[cold]
#[inline(never)]
fn settle_texture_readbacks_slow(ti: &mut TextureInner, dev: &mut DeviceInner) {
    if ti.device_inner == std::ptr::from_mut::<DeviceInner>(dev) as u64 {
        ti.settle_all_readbacks_on(dev);
    } else {
        ti.settle_all_readbacks();
    }
}

/// Publish a CPU write of a texture in application order, after the passes before it.
///
/// A CPU `StretchRect` conversion, a `ColorFill` of an offscreen-plain surface,
/// a write into a render-target texture and the retry of a declined upload
/// take this path; every other write waits for the level's next bind.
pub fn flush_converted_mips(ti: &mut TextureInner, dev: &mut DeviceInner) {
    if ti.dirty_mask != 0 {
        flush_dirty_mips_slow::<true>(ti, dev);
    }
}

/// Upload a CPU write into a texture drawn on the GPU now, in application order.
///
/// Passes draw into a render target without looking at the uploads it owes,
/// so an upload left for the level's next sampling bind would land at the head
/// of that later frame, over every pass drawn into the target since the write.
/// Published in application order now, the write sits after the passes before
/// it and under the passes after it, as D3D9 orders them. A shared texture
/// publishes the same way: the other runtime draws into it at any time, and a
/// CPU read finds staging that a write left pending as the newer copy rather
/// than reading the level back ([`drawn_on_gpu`]). Any other texture keeps the
/// upload for its next bind.
pub fn publish_gpu_drawn_write(ti: &mut TextureInner, dev: &mut DeviceInner) {
    if drawn_on_gpu(ti.d3d_usage, ti.flags) {
        flush_converted_mips(ti, dev);
    }
}

/// Upload tail of [`flush_dirty_mips`], reached only when some mip is dirty.
///
/// Outlined `#[cold]` so the per-draw bind path inlines just the
/// mask-is-zero gate above.
#[cold]
#[inline(never)]
fn flush_dirty_mips_slow<const ORDERED: bool>(ti: &mut TextureInner, dev: &mut DeviceInner) {
    if ti.is_cpu_only() {
        // No `MTLTexture` to upload into yet. The bits stay set, so the
        // promotion a sampling bind performs uploads every level still
        // dirty from its creation or a write since.
        return;
    }
    // An upload reads the staging a queued read back writes, so the flush
    // settles them here. A draw's stage walk, which must not submit its frame,
    // finds none, since a bound texture holds none (`settle_texture_readbacks`);
    // a copy or a resolve that flushes the texture at its own entry point
    // settles them in this call.
    ti.settle_all_readbacks_on(dev);
    if ti.flags.contains(TextureFlags::CUBE) {
        let mut dirty_count = 0u32;
        let mut regenerate_mipmaps = false;
        ti.dirty_mask = 0;
        for face in 0..CUBE_FACE_COUNT {
            let mut mask = {
                let cube = ti.cube.as_deref_mut().expect("cube storage");
                core::mem::take(&mut cube.dirty_masks[face as usize])
            };
            while mask != 0 {
                let level = mask.trailing_zeros();
                mask &= mask - 1;
                let level_u = level as usize;
                let index = ti
                    .cube_subresource_index(face, level_u)
                    .expect("validated cube subresource");
                let rect = ti
                    .cube
                    .as_deref_mut()
                    .expect("cube storage")
                    .pending_upload_rects[index]
                    .take()
                    .unwrap_or_else(|| {
                        DirtyRect::full(ti.mip_widths[level_u], ti.mip_heights[level_u])
                    });
                schedule_cube_upload::<ORDERED>(ti, dev, face, level, rect);
                regenerate_mipmaps |= ti.autogen_mipmap() && level == 0;
                dirty_count += 1;
            }
        }
        let texture_id = ti.texture_id;
        if regenerate_mipmaps && ORDERED {
            dev.push_control(crate::device::GenerateMipmapsOrderedOp { old_id: texture_id });
        } else if regenerate_mipmaps {
            dev.push_control(crate::device::GenerateMipmapsOp { texture_id });
        }
        mtld3d_shared::log_once_trace_by!(
            target: TEX_TRACE_TARGET, key: texture_id.raw(),
            "cube {texture_id:#x} flush dirty subresources={dirty_count}"
        );
        return;
    }
    let mut dirty_count: u32 = 0;
    let mut mask = ti.dirty_mask;
    ti.dirty_mask = 0;
    while mask != 0 {
        let level = mask.trailing_zeros();
        mask &= mask - 1;
        let level_u = level as usize;
        let rect = ti
            .pending_upload_rects
            .get_mut(level_u)
            .and_then(Option::take)
            .unwrap_or_else(|| DirtyRect::full(ti.mip_widths[level_u], ti.mip_heights[level_u]));
        schedule_upload::<ORDERED>(ti, dev, level, rect);
        dirty_count += 1;
    }
    let texture_id = ti.texture_id;
    mtld3d_shared::log_once_trace_by!(
        target: TEX_TRACE_TARGET, key: texture_id.raw(),
        "tex {texture_id:#x} flush dirty levels={dirty_count}"
    );
}

// ── IDirect3DVolumeTexture9 (volume / 3D textures) ──
//
// `Direct3DVolumeTexture9` has the SAME `#[repr(C)]` layout as
// `Direct3DTexture9` (vtbl ptr + refcount + private_refcount + inner ptr) and
// the same backing `TextureInner` (with `depth > 1`). Only the vtable differs,
// so the IUnknown / IDirect3DResource9 / IDirect3DBaseTexture9 thunks are
// reused verbatim, and `SetTexture`'s cast-to-`Direct3DTexture9` reads the
// shared `inner`/`texture_id` correctly. The 3D-specific tail is implemented
// here; `LockBox`/`UnlockBox` are real (a paired non-readonly `UnlockBox`
// schedules the box→3D upload — see `TextureInner::lock_box`), the rest are
// minimal.

static DIRECT3D_VOLUME_TEXTURE9_VTBL: IDirect3DVolumeTexture9Vtbl = IDirect3DVolumeTexture9Vtbl {
    query_interface: texture_query_interface,
    add_ref: texture_add_ref,
    release: texture_release,
    get_device: texture_get_device,
    set_private_data: texture_set_private_data,
    get_private_data: texture_get_private_data,
    free_private_data: texture_free_private_data,
    set_priority: texture_set_priority,
    get_priority: texture_get_priority,
    pre_load: texture_pre_load,
    get_type: volume_get_type,
    set_lod: texture_set_lod,
    get_lod: texture_get_lod,
    get_level_count: texture_get_level_count,
    set_auto_gen_filter_type: texture_set_auto_gen_filter_type,
    get_auto_gen_filter_type: texture_get_auto_gen_filter_type,
    generate_mip_sub_levels: texture_generate_mip_sub_levels,
    get_level_desc: volume_get_level_desc,
    get_volume_level: volume_get_volume_level,
    lock_box: volume_lock_box,
    unlock_box: volume_unlock_box,
    add_dirty_box: volume_add_dirty_box,
};

/// `IDirect3DVolumeTexture9` COM wrapper.
///
/// Layout-identical to `Direct3DTexture9` (see the module note above).
#[repr(C)]
pub struct Direct3DVolumeTexture9 {
    vtbl: *const IDirect3DVolumeTexture9Vtbl,
    refcount: u32,
    private_refcount: u32,
    inner: *mut TextureInner,
}

impl Direct3DVolumeTexture9 {
    pub fn new(info: TextureCreateInfo) -> Self {
        Self {
            vtbl: &raw const DIRECT3D_VOLUME_TEXTURE9_VTBL,
            refcount: 1,
            private_refcount: 0,
            inner: build_texture_inner(info),
        }
    }

    pub const fn inner(&self) -> &TextureInner {
        // SAFETY: `self.inner` is the `build_texture_inner` allocation, live
        // until `finalize_texture` at refcount zero.
        unsafe { &*self.inner }
    }
}

extern "system" fn volume_get_type(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    D3DRTYPE_VOLUMETEXTURE
}

extern "system" fn volume_get_level_desc(this: *mut c_void, level: u32, desc: *mut c_void) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    if desc.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: vtable thunk; volume-texture layout matches `Direct3DTexture9`,
    // so the cast reads the shared `inner` correctly.
    let Some(obj) = (unsafe { InPtr::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let inner = obj.inner();
    let lvl = level as usize;
    if lvl >= inner.levels as usize {
        return D3DERR_INVALIDCALL;
    }
    let volume_desc = D3DVOLUME_DESC {
        format: inner.d3d_format,
        resource_type: D3DRTYPE_VOLUME,
        usage: inner.d3d_usage,
        pool: inner.d3d_pool,
        width: inner.mip_width(lvl),
        height: inner.mip_height(lvl),
        depth: (inner.depth >> level).max(1),
    };
    // SAFETY: `desc` is a writable `D3DVOLUME_DESC` out-param per the ABI; alignment is not
    // assumed.
    unsafe { OutPtr::write_opt(desc.cast::<D3DVOLUME_DESC>(), volume_desc) };
    D3D_OK
}

extern "system" fn volume_get_volume_level(
    this: *mut c_void,
    level: u32,
    volume: *mut *mut c_void,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    if volume.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: vtable thunk; `this` is *mut Direct3DTexture9 per the shared ABI.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        null_out(volume);
        return D3DERR_INVALIDCALL;
    };
    if level >= obj.inner().levels {
        null_out(volume);
        return D3DERR_INVALIDCALL;
    }
    let index = level as usize;
    let cached = obj.inner().cached_subresource(index); // last use of `obj` on this path
    if cached != 0 {
        let vol = cached as *mut c_void;
        // The same shell every call, one reference stronger: its `AddRef`
        // forwards to this texture, so the count the app observes is what the
        // creating call reported. The `obj` borrow ended above, so that forward
        // does not alias it.
        volume9_add_ref(vol);
        // SAFETY: `volume` is non-null per the check at entry; the app owns the slot; alignment is
        // not assumed.
        unsafe { OutPtr::write_opt(volume, vol) };
        return D3D_OK;
    }
    let vol = Direct3DVolume9::new(this, level);
    // The container owns the shell from here: every later call for this level
    // hands the same pointer back, and `finalize_texture` frees it.
    obj.inner_mut().cache_subresource(index, vol as u64); // last use of `obj`
    texture_add_ref(this);
    // SAFETY: `volume` is non-null per the check above; the app owns the slot; alignment is not
    // assumed.
    unsafe { OutPtr::write_opt(volume, vol.cast::<c_void>()) };
    D3D_OK
}

/// Warn once that a `LockBox` passed `D3DLOCK` bits this layer does not know.
///
/// Out of line so `LockBox` does not build the log arguments on its hot path.
#[cold]
#[inline(never)]
fn warn_unknown_lock_box_bits(unknown: u32) {
    mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
        "volume LockBox: unrecognised D3DLOCK bits {unknown:#x} ignored");
}

extern "system" fn volume_lock_box(
    this: *mut c_void,
    level: u32,
    locked_box: *mut D3DLOCKED_BOX,
    box_ptr: *const c_void,
    flags: u32,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    if locked_box.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // A rejected lock hands back a null `pBits` (the caller may have seeded
    // the struct with garbage); the success path overwrites this.
    // SAFETY: `locked_box` is a writable `D3DLOCKED_BOX` out-param per the ABI; alignment is
    // not assumed.
    unsafe {
        OutPtr::write_opt(
            locked_box,
            D3DLOCKED_BOX {
                row_pitch: 0,
                slice_pitch: 0,
                bits: core::ptr::null_mut(),
            },
        );
    }
    // SAFETY: vtable thunk; volume layout matches `Direct3DTexture9`, so the
    // cast reads the shared `inner` correctly. InPtrMut so we can record the
    // per-level lock state so a double LockBox is rejected.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let inner = obj.inner_mut();
    let lvl = level as usize;
    if lvl >= inner.levels as usize {
        return D3DERR_INVALIDCALL;
    }
    // Re-locking an already-mapped level is INVALIDCALL.
    if inner.locked[lvl] {
        return D3DERR_INVALIDCALL;
    }
    // A DEFAULT-pool volume is CPU-accessible only when it is DYNAMIC; the
    // same rule every 2D DEFAULT-pool texture lock applies.
    if inner.d3d_pool == D3DPOOL_DEFAULT && inner.d3d_usage & D3DUSAGE_DYNAMIC == 0 {
        return D3DERR_INVALIDCALL;
    }
    let Some((_, stored_row_pitch, slice_pitch)) = inner.lock_box(lvl) else {
        return D3DERR_INVALIDCALL;
    };
    // A byte-per-texel format reports a quarter of its block row; a slice
    // still spans the level's block rows.
    let byte_per_texel = mtld3d_core::format::locks_byte_per_texel(inner.d3d_format);
    let row_pitch = mtld3d_core::format::lock_row_pitch(
        inner.d3d_format,
        stored_row_pitch.cast_unsigned(),
        inner.block_h,
    )
    .cast_signed();
    // An optional box must be a non-empty, in-bounds half-open region; unlike
    // 2D surfaces, volumes validate it strictly.
    // The returned pointer is then offset to the box origin.
    // SAFETY: `box_ptr` is the *const D3DBOX from the LockBox ABI; null → None.
    let offset = if let Some(b) = unsafe { ValueIn::<D3DBOX>::read_opt(box_ptr) } {
        let mip_w = inner.mip_width(lvl);
        let mip_h = inner.mip_height(lvl);
        let mip_d = (inner.depth >> lvl).max(1);
        if b.right <= b.left
            || b.bottom <= b.top
            || b.back <= b.front
            || b.right > mip_w
            || b.bottom > mip_h
            || b.back > mip_d
        {
            return D3DERR_INVALIDCALL;
        }
        // Block-compressed volumes (DXT/BC) require the box to land on the block
        // grid: offsets on a block edge, extents on a block edge or the mip edge
        // — mirroring `default_lock_rect_valid` / `update_region_valid`. Block
        // depth is always 1 for D3D9 BC/YUV, so no front/back block check.
        // Uncompressed formats have block_w == block_h == 1, so this is inert.
        let bw = inner.block_w.max(1);
        let bh = inner.block_h.max(1);
        if (bw > 1 || bh > 1)
            && (!b.left.is_multiple_of(bw)
                || !b.top.is_multiple_of(bh)
                || (!b.right.is_multiple_of(bw) && b.right != mip_w)
                || (!b.bottom.is_multiple_of(bh) && b.bottom != mip_h))
        {
            return D3DERR_INVALIDCALL;
        }
        // YUY2/UYVY are 2×1-macropixel packed formats mapped to a 1×1 RG8 texture
        // (block_w/h stay 1 for the upload path); LockBox still requires 2-pixel X
        // alignment of the box.
        if matches!(inner.d3d_format, D3DFMT_YUY2 | D3DFMT_UYVY)
            && (!b.left.is_multiple_of(2) || (!b.right.is_multiple_of(2) && b.right != mip_w))
        {
            return D3DERR_INVALIDCALL;
        }
        let row = usize::try_from(row_pitch).unwrap_or(0);
        let slice = usize::try_from(slice_pitch).unwrap_or(0);
        if byte_per_texel {
            // A byte per texel: row `top`, byte `left` of the front slice.
            (b.front as usize).saturating_mul(slice)
                + (b.top as usize).saturating_mul(row)
                + b.left as usize
        } else {
            // Block-space offset: `row_pitch` is bytes-per-block-row for
            // compressed formats, so convert pixel coords to block coords
            // before the multiply (block_bytes == bytes_per_pixel for
            // uncompressed, so unchanged there).
            (b.front as usize).saturating_mul(slice)
                + ((b.top / bh) as usize).saturating_mul(row)
                + ((b.left / bw) as usize).saturating_mul(inner.block_bytes as usize)
        }
    } else {
        0
    };
    let read_only = flags & D3DLOCK_READONLY != 0;
    let no_dirty = flags & D3DLOCK_NO_DIRTY_UPDATE != 0;
    // The lock hands the level to the application, which may read any of it.
    inner.expose_staging(0, lvl);
    // A read-only lock writes nothing, so it reads the pages an upload may
    // still be reading rather than moving the level off them.
    if !read_only {
        inner.prepare_staging_write(0, lvl, false);
    }
    crate::page_box_pool::debug_assert_lock_memory(&inner.staging[lvl]);
    let ptr = inner.staging[lvl].as_ptr().cast_mut();
    // Record the lock only after all validation passed, so a rejected LockBox
    // leaves the per-level state untouched.
    inner.stash_lock(lvl, read_only, no_dirty, None);
    let unknown = flags & !D3DLOCK_KNOWN_BITS;
    if unknown != 0 {
        warn_unknown_lock_box_bits(unknown);
    }
    // SAFETY: `offset` lands inside the level's allocation — the box is
    // validated above against the level dimensions and `lock_box` sized the
    // backing as `slice_pitch * depth`.
    let ptr = unsafe { ptr.add(offset) };
    // SAFETY: `locked_box` is a writable `D3DLOCKED_BOX` out-param per the ABI; alignment is
    // not assumed.
    unsafe {
        OutPtr::write_opt(
            locked_box,
            D3DLOCKED_BOX {
                row_pitch,
                slice_pitch,
                bits: ptr.cast::<c_void>(),
            },
        );
    }
    D3D_OK
}

extern "system" fn volume_unlock_box(this: *mut c_void, level: u32) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    // SAFETY: vtable thunk; volume layout matches `Direct3DTexture9`.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let inner = obj.inner_mut();
    let lvl = level as usize;
    if lvl >= inner.levels as usize {
        return D3DERR_INVALIDCALL;
    }
    let (read_only, no_dirty, was_locked, _) = inner.take_lock(lvl);
    if !was_locked {
        // UnlockBox without a matching LockBox (or a double-Unlock) is INVALIDCALL.
        return D3DERR_INVALIDCALL;
    }
    // A read-only lock wrote nothing, so it publishes nothing, except on a
    // level that was never uploaded: its contents are owed to the GPU once,
    // as the 2D `UnlockRect` does for a READONLY first lock.
    if read_only && inner.was_uploaded[lvl] {
        return D3D_OK;
    }
    // The written level is now an `UpdateTexture` source: a SYSTEMMEM volume
    // filled through LockBox and pushed into a DEFAULT-pool twin is the
    // standard way an engine uploads a colour-grading LUT, and UpdateTexture
    // copies only levels marked here. Volumes track dirtiness per whole
    // level (no sub-box), so the mark is the full mip. A read-only lock and a
    // `D3DLOCK_NO_DIRTY_UPDATE` lock add no dirty region. The GPU upload below
    // still carries a NO_DIRTY_UPDATE write, because a volume's `AddDirtyBox`
    // publishes nothing to the GPU and the write would otherwise never reach
    // it.
    if !read_only && !no_dirty {
        inner.mark_update_dirty(lvl, None);
    }
    // Lazy box→3D upload, mirroring the 2D `texture_unlock_rect` path: mark the
    // level dirty so the next bind-time `flush_dirty_mips` dispatches
    // `schedule_upload` (the volume variant), which routes the whole staging
    // box through the encoder as a `depth`-slice `CopyBufferToTexture`. The
    // staging retains every byte the game wrote, so a full-box re-upload on
    // each Unlock subsumes any sub-box lock.
    inner.mark_mip_dirty(lvl);
    let device_inner_ptr = inner.device_inner();
    // `inner` is not used past this point, so lifting a `&mut DeviceInner` from
    // the recorded pointer does not alias it (distinct allocations anyway).
    if device_inner_ptr != 0 {
        // SAFETY: `device_inner` is the `DeviceInner*` recorded at texture
        // creation; the device outlives every texture it owns (textures hold a
        // device refcount via their COM ABI). Forces the next Draw to re-walk
        // stage bindings so `flush_dirty_mips` runs.
        let dev = unsafe { &mut *(device_inner_ptr as *mut DeviceInner) };
        dev.mark_snapshot_dirty_all();
    }
    D3D_OK
}

extern "system" fn volume_add_dirty_box(this: *mut c_void, _box: *const c_void) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    // SAFETY: vtable thunk; volume layout matches `Direct3DTexture9`.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    // Volume dirty boxes update source metadata for the next UpdateTexture.
    // They do not schedule GPU uploads; staging may not carry Lock-written bytes.
    // Volumes track the whole level, so the box itself is not recorded, and
    // like a 2D rect it reaches every level of the chain.
    obj.inner_mut().mark_update_dirty_every_level(None, None);
    D3D_OK
}

// ── IDirect3DVolume9 (one level of a volume texture) ──
//
// `GetVolumeLevel` hands back a shell that owns no pixels of its own: it names
// a level of the container and forwards `GetDesc`/`LockBox`/`UnlockBox` there,
// so a write through the level lands in the same staging the texture uploads
// from. It is a leaf object (never bound, no Metal backing, no device reference
// forwarded of its own), and it is container-cached like a `GetSurfaceLevel`
// surface: the same pointer every call, alive past its own last `Release`, and
// freed by `finalize_texture`.

static DIRECT3D_VOLUME9_VTBL: IDirect3DVolume9Vtbl = IDirect3DVolume9Vtbl {
    query_interface: volume9_query_interface,
    add_ref: volume9_add_ref,
    release: volume9_release,
    get_device: volume9_get_device,
    set_private_data: volume9_set_private_data,
    get_private_data: volume9_get_private_data,
    free_private_data: volume9_free_private_data,
    get_container: volume9_get_container,
    get_desc: volume9_get_desc,
    lock_box: volume9_lock_box,
    unlock_box: volume9_unlock_box,
};

/// `IDirect3DVolume9` COM wrapper for a single volume-texture level.
///
/// The shell owns no pixels: `LockBox`/`UnlockBox` go to the parent texture's
/// per-level path, so a write through the level lands in the same staging the
/// texture uploads from, and `GetDesc` reads the parent at call time.
///
/// D3D9 specifies that a volume level's refcount is **identical** to its parent
/// volume texture's, so `AddRef`/`Release` forward there and report its count;
/// `GetVolumeLevel` takes one parent reference on the app's behalf. Forwarding
/// (rather than an independent count) is load-bearing: an independent count
/// would let the app's `Release(volumeTexture)` free the texture while a level
/// reference is still held.
///
/// The container caches the shell for the lifetime of the texture, so
/// `GetVolumeLevel(n)` answers with one identity and the private data stored
/// through it round-trips; `finalize_texture` is the single free site. Its own
/// count then tracks only the references the application still holds, so a
/// stray extra `Release` is answered rather than underflowing the shared count.
#[repr(C)]
struct Direct3DVolume9 {
    vtbl: *const IDirect3DVolume9Vtbl,
    /// References handed out on this shell; zero means only the container holds it.
    refcount: u32,
    /// Parent `Direct3DVolumeTexture9` wrapper; `AddRef`/`Release` forward here.
    parent_texture: *mut c_void,
    /// Mip level of the parent this shell addresses.
    level: u32,
    /// GUID-keyed application private data (`Set/Get/FreePrivateData`).
    ///
    /// A volume is not an `IDirect3DResource9`, so this is the level's own store
    /// rather than the container's: `SetPrivateData` on a level and on its
    /// texture address different tables. Any stored `IUnknown` is released when
    /// the shell drops.
    private_data: PrivateDataStore,
}

impl Direct3DVolume9 {
    /// `parent_texture` is the owning `Direct3DVolumeTexture9*`.
    ///
    /// The caller must have already taken the parent reference this volume
    /// forwards; the shell starts with one reference of its own.
    fn new(parent_texture: *mut c_void, level: u32) -> *mut Self {
        Box::into_raw(Box::new(Self {
            vtbl: &raw const DIRECT3D_VOLUME9_VTBL,
            refcount: 1,
            parent_texture,
            level,
            private_data: PrivateDataStore::default(),
        }))
    }

    fn parent(&self) -> &Direct3DTexture9 {
        // SAFETY: every reference on the shell is forwarded to the parent, and
        // past the shell's own last one the parent owns the shell and frees it
        // in its finalize, so the wrapper behind `parent_texture` is live either
        // way.
        unsafe { &*self.parent_texture.cast::<Direct3DTexture9>() }
    }
}

/// Hold the API lock that covers a volume shell's parent texture.
///
/// The shell has no device of its own; its parent volume texture carries the
/// lock, and a sub-resource and its container cannot come from different
/// devices.
#[track_caller]
fn volume9_api_lock(this: *mut c_void) -> ApiGuard {
    // SAFETY: vtable thunk; `this` is *mut Direct3DVolume9 per IDirect3DVolume9 ABI.
    let parent = (unsafe { InPtr::<Direct3DVolume9>::opt(this) })
        .map_or(core::ptr::null_mut(), |v| v.parent_texture);
    crate::com_ref::com_api_lock::<Direct3DTexture9>(parent)
}

extern "system" fn volume9_query_interface(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    let _api = volume9_api_lock(this);
    // A volume is an `IUnknown` and an `IDirect3DVolume9`, nothing else: it is
    // not a resource (the parent texture is).
    // SAFETY: `this` is the live volume for the vtable call, `riid` the
    // caller's read-only GUID pointer and `ppv` its out slot, per the ABI.
    unsafe {
        crate::private_interface::query_interface(
            this,
            riid,
            ppv,
            &[IID_IUNKNOWN, IID_IDIRECT3DVOLUME9],
            volume9_add_ref,
            "IDirect3DVolume9",
            crate::private_interface::PrivateOps::child(volume9_api_lock),
        )
    }
}

extern "system" fn volume9_add_ref(this: *mut c_void) -> u32 {
    let _api = volume9_api_lock(this);
    // SAFETY: IDirect3DVolume9 AddRef thunk; `this` is the live wrapper.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DVolume9>::opt(this) }) else {
        return 0;
    };
    obj.refcount += 1;
    // Forward to the parent texture; its (shared) count is what D3D9 reports.
    texture_add_ref(obj.parent_texture)
}

extern "system" fn volume9_release(this: *mut c_void) -> u32 {
    let _api = volume9_api_lock(this);
    // SAFETY: IDirect3DVolume9 Release thunk; `this` is the live wrapper.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DVolume9>::opt(this) }) else {
        return 0;
    };
    // D3D9 tolerates Release past zero, which a container-cached shell makes
    // reachable: it outlives its own last release. Answer 0 without dropping a
    // container reference this shell never took.
    if obj.refcount == 0 {
        return 0;
    }
    obj.refcount -= 1;
    let parent = obj.parent_texture;
    // Reaching zero does NOT free the shell: the container caches it so
    // `GetVolumeLevel(n)` keeps one identity and the private data stored through
    // it survives, and `finalize_texture` frees it. Forward last, since that can
    // take the texture to zero and free the shell along with it, and report the
    // parent's (shared) count, which is what D3D9 answers for a sub-resource.
    texture_release(parent)
}

/// Free a container-cached `IDirect3DVolume9` shell at its container's teardown.
///
/// The volume counterpart of `crate::surface::finalize_cached_surface`: a level
/// shell is never freed by `Release`, so `finalize_texture` is its single free
/// site. Dropping the shell releases any `D3DSPD_IUNKNOWN` private-data object
/// it holds.
///
/// # Safety
/// `ptr` must be `0` or a live `*mut Direct3DVolume9` held in a `TextureInner`
/// sub-resource slot; after this returns the pointer is dangling and must not be
/// used again.
unsafe fn finalize_cached_volume(ptr: u64) {
    if ptr == 0 {
        return;
    }
    // SAFETY: `ptr` is the `Box::into_raw` allocation of `Direct3DVolume9::new`
    // and the caller guarantees no reference to the shell remains.
    drop(unsafe { Box::from_raw(ptr as *mut Direct3DVolume9) });
}

extern "system" fn volume9_get_device(this: *mut c_void, device: *mut *mut c_void) -> i32 {
    let _api = volume9_api_lock(this);
    // The shell holds no device of its own, but it does hold the volume
    // texture that owns it, and that is the same device: a sub-resource and
    // its container cannot come from different ones.
    if device.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: vtable thunk; `this` is *mut Direct3DVolume9 per IDirect3DVolume9 ABI.
    let parent = (unsafe { InPtr::<Direct3DVolume9>::opt(this) })
        .map_or(core::ptr::null_mut(), |v| v.parent_texture);
    if parent.is_null() {
        null_out(device);
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: `parent` is the live owning `Direct3DVolumeTexture9` this shell
    // forwards its refcount to.
    let dev_inner = (unsafe { InPtr::<Direct3DVolumeTexture9>::opt(parent) })
        .map_or(0, |t| t.inner().device_inner);
    let wrapper = if dev_inner == 0 {
        core::ptr::null_mut()
    } else {
        DeviceInner::from_ptr(dev_inner).device_wrapper()
    };
    if wrapper.is_null() {
        null_out(device);
        return D3DERR_INVALIDCALL;
    }
    crate::device::device_wrapper_add_ref(wrapper, RefHolder::Other);
    // SAFETY: non-null (checked at entry) and writable per the ABI; alignment is not assumed.
    unsafe { OutPtr::write_opt(device, wrapper) };
    D3D_OK
}

extern "system" fn volume9_set_private_data(
    this: *mut c_void,
    guid: *const Guid,
    data: *const c_void,
    size: u32,
    flags: u32,
) -> i32 {
    let _api = volume9_api_lock(this);
    // SAFETY: vtable in-param; `guid` is *const Guid per the D3D9 ABI; alignment is not assumed.
    let Some(guid) = (unsafe { ValueIn::<Guid>::read_opt(guid.cast()) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: IDirect3DVolume9 SetPrivateData thunk; `this` is the live wrapper.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DVolume9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: `data`/`size`/`flags` are the caller-supplied payload; `set` validates.
    unsafe { obj.private_data.set(&guid, data, size, flags) }
}

extern "system" fn volume9_get_private_data(
    this: *mut c_void,
    guid: *const Guid,
    data: *mut c_void,
    size: *mut u32,
) -> i32 {
    let _api = volume9_api_lock(this);
    // SAFETY: vtable in-param; `guid` is *const Guid per the D3D9 ABI; alignment is not assumed.
    let Some(guid) = (unsafe { ValueIn::<Guid>::read_opt(guid.cast()) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: IDirect3DVolume9 GetPrivateData thunk; `this` is the live wrapper.
    let Some(obj) = (unsafe { InPtr::<Direct3DVolume9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: `data`/`size` are caller out-params per the D3D9 ABI; `get` validates.
    unsafe { obj.private_data.get(&guid, data, size) }
}

extern "system" fn volume9_free_private_data(this: *mut c_void, guid: *const Guid) -> i32 {
    let _api = volume9_api_lock(this);
    // SAFETY: vtable in-param; `guid` is *const Guid per the D3D9 ABI; alignment is not assumed.
    let Some(guid) = (unsafe { ValueIn::<Guid>::read_opt(guid.cast()) }) else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: IDirect3DVolume9 FreePrivateData thunk; `this` is the live wrapper.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DVolume9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    obj.private_data.free(&guid)
}

extern "system" fn volume9_get_container(
    this: *mut c_void,
    riid: *const Guid,
    container: *mut *mut c_void,
) -> i32 {
    let _api = volume9_api_lock(this);
    if container.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: vtable thunk; `this` is the live wrapper.
    let Some(obj) = (unsafe { InPtr::<Direct3DVolume9>::opt(this) }) else {
        null_out(container);
        return D3DERR_INVALIDCALL;
    };
    // `GetContainer` is `QueryInterface` against the parent volume texture,
    // so it answers the texture's own interface IIDs with an owned reference
    // and `E_NOINTERFACE` for anything else (a volume is not its own
    // container).
    // SAFETY: `riid` is a *const Guid per the QueryInterface ABI; alignment is not assumed.
    let matches_texture = (unsafe { ValueIn::<Guid>::read_opt(riid.cast()) }).is_some_and(|g| {
        g == IID_IUNKNOWN
            || g == IID_IDIRECT3DRESOURCE9
            || g == IID_IDIRECT3DBASETEXTURE9
            || g == IID_IDIRECT3DVOLUMETEXTURE9
    });
    if !matches_texture {
        null_out(container);
        return E_NOINTERFACE;
    }
    // `parent_texture` is the live owning `Direct3DVolumeTexture9`, kept alive
    // by the reference this volume forwards; the returned reference is the
    // caller's to release.
    texture_add_ref(obj.parent_texture);
    // SAFETY: `container` is non-null (checked) and a writable out-pointer; alignment is not
    // assumed.
    unsafe { OutPtr::write_opt(container, obj.parent_texture) };
    D3D_OK
}

extern "system" fn volume9_get_desc(this: *mut c_void, desc: *mut D3DVOLUME_DESC) -> i32 {
    let _api = volume9_api_lock(this);
    if desc.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: IDirect3DVolume9 GetDesc thunk; `this` is the live wrapper.
    let Some(obj) = (unsafe { InPtr::<Direct3DVolume9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let inner = obj.parent().inner();
    let lvl = obj.level as usize;
    // SAFETY: `desc` is non-null per the check above; D3DVOLUME_DESC is plain data, and
    // alignment is not assumed.
    unsafe {
        OutPtr::write_opt(
            desc,
            D3DVOLUME_DESC {
                format: inner.d3d_format,
                resource_type: D3DRTYPE_VOLUME,
                usage: inner.d3d_usage,
                pool: inner.d3d_pool,
                width: inner.mip_widths[lvl],
                height: inner.mip_heights[lvl],
                depth: (inner.depth >> obj.level).max(1),
            },
        );
    }
    D3D_OK
}

extern "system" fn volume9_lock_box(
    this: *mut c_void,
    locked_box: *mut D3DLOCKED_BOX,
    box_ptr: *const c_void,
    flags: u32,
) -> i32 {
    let _api = volume9_api_lock(this);
    // SAFETY: IDirect3DVolume9 LockBox thunk; `this` is the live wrapper.
    let Some(obj) = (unsafe { InPtr::<Direct3DVolume9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    // The parent's per-level lock: same staging, same contention rules, same
    // dirty marking on unlock, so a write through the level uploads exactly
    // like one through `IDirect3DVolumeTexture9::LockBox`.
    volume_lock_box(obj.parent_texture, obj.level, locked_box, box_ptr, flags)
}

extern "system" fn volume9_unlock_box(this: *mut c_void) -> i32 {
    let _api = volume9_api_lock(this);
    // SAFETY: IDirect3DVolume9 UnlockBox thunk; `this` is the live wrapper.
    let Some(obj) = (unsafe { InPtr::<Direct3DVolume9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    volume_unlock_box(obj.parent_texture, obj.level)
}

static DIRECT3D_CUBE_TEXTURE9_VTBL: IDirect3DCubeTexture9Vtbl = IDirect3DCubeTexture9Vtbl {
    query_interface: texture_query_interface,
    add_ref: texture_add_ref,
    release: texture_release,
    get_device: texture_get_device,
    set_private_data: texture_set_private_data,
    get_private_data: texture_get_private_data,
    free_private_data: texture_free_private_data,
    set_priority: texture_set_priority,
    get_priority: texture_get_priority,
    pre_load: texture_pre_load,
    get_type: cube_get_type,
    set_lod: texture_set_lod,
    get_lod: texture_get_lod,
    get_level_count: texture_get_level_count,
    set_auto_gen_filter_type: texture_set_auto_gen_filter_type,
    get_auto_gen_filter_type: texture_get_auto_gen_filter_type,
    generate_mip_sub_levels: texture_generate_mip_sub_levels,
    get_level_desc: cube_get_level_desc,
    get_cube_map_surface: cube_get_cube_map_surface,
    lock_rect: cube_lock_rect,
    unlock_rect: cube_unlock_rect,
    add_dirty_rect: cube_add_dirty_rect,
};

/// `IDirect3DCubeTexture9` COM wrapper.
///
/// Layout-identical to `Direct3DTexture9` (see the module note above).
#[repr(C)]
pub struct Direct3DCubeTexture9 {
    vtbl: *const IDirect3DCubeTexture9Vtbl,
    refcount: u32,
    private_refcount: u32,
    inner: *mut TextureInner,
}

impl Direct3DCubeTexture9 {
    pub fn new(info: TextureCreateInfo) -> Self {
        Self {
            vtbl: &raw const DIRECT3D_CUBE_TEXTURE9_VTBL,
            refcount: 1,
            private_refcount: 0,
            inner: build_texture_inner(info),
        }
    }

    pub fn inner(&self) -> &TextureInner {
        // SAFETY: installed by `build_texture_inner` and owned for the live
        // wrapper lifetime, identical to `Direct3DTexture9`.
        unsafe { &*self.inner }
    }
}

extern "system" fn cube_get_type(this: *mut c_void) -> u32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    D3DRTYPE_CUBETEXTURE
}

// Cube faces share the parent texture and select their face and mip through the
// cube sidecar. The wrapper is layout-identical to `Direct3DTexture9`, so the
// delegated texture thunks and their casts are sound.
extern "system" fn cube_get_level_desc(this: *mut c_void, level: u32, desc: *mut c_void) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    // A cube level is a surface, so the delegated `D3DSURFACE_DESC.Type` of
    // `D3DRTYPE_SURFACE` is already correct — no per-level override.
    texture_get_level_desc(this, level, desc.cast::<D3DSURFACE_DESC>())
}

extern "system" fn cube_get_cube_map_surface(
    this: *mut c_void,
    face: u32,
    level: u32,
    surface: *mut *mut c_void,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    if face >= CUBE_FACE_COUNT || surface.is_null() {
        null_out(surface);
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: vtable thunk; `this` is *mut Direct3DCubeTexture9, layout-identical
    // to Direct3DTexture9.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        null_out(surface);
        return D3DERR_INVALIDCALL;
    };
    let ti = obj.inner();
    if level >= ti.app_level_count() {
        null_out(surface);
        return D3DERR_INVALIDCALL;
    }
    let Some(index) = ti.cube_subresource_index(face, level as usize) else {
        null_out(surface);
        return D3DERR_INVALIDCALL;
    };
    let cached = ti.cached_subresource(index); // last use of `obj` on this path
    if cached != 0 {
        // SAFETY: a non-zero slot is the live cached surface for this face and
        // level, and the `obj` borrow ended above, so the AddRef it forwards to
        // this cube does not alias it.
        unsafe { hand_back_cached_surface(cached, surface) };
        return 0;
    }
    let device_inner = ti.device_inner as *mut DeviceInner;
    let surf = Direct3DSurface9::new_cube_texture_backed(
        device_inner,
        this.cast::<Direct3DTexture9>(),
        face,
        level,
    );
    let surf_ptr = Box::into_raw(Box::new(surf));
    // The container owns the wrapper from here: every later call for this face
    // and level hands the same pointer back, and `finalize_texture` frees it.
    obj.inner_mut().cache_subresource(index, surf_ptr as u64); // last use of `obj`
    // The returned surface forwards its public reference to the parent cube,
    // matching ordinary texture-level surfaces.
    // SAFETY: `this` is the live cube parent and the surface owns the new ref.
    unsafe { crate::com_ref::com_add_ref::<Direct3DTexture9>(this) };
    // SAFETY: vtable out-param; `surface` is *mut *mut c_void per the ABI.
    unsafe { OutPtr::write_opt(surface, surf_ptr.cast::<c_void>()) };
    0
}

/// Lock one cube face subresource.
pub extern "system" fn cube_lock_rect(
    this: *mut c_void,
    face: u32,
    level: u32,
    locked_rect: *mut D3DLOCKED_RECT,
    rect: *const c_void,
    flags: u32,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    let _timer = tex_timer(this);
    // A default-pool face locks only with dynamic usage, but for a format D3D9
    // locks there whatever the usage (ATI2).
    // SAFETY: vtable `this` is the live cube wrapper for this call.
    let refused = (unsafe { InPtr::<Direct3DTexture9>::opt(this) }).is_none_or(|obj| {
        let ti = obj.inner();
        ti.d3d_pool == D3DPOOL_DEFAULT
            && ti.d3d_usage & D3DUSAGE_DYNAMIC == 0
            && !mtld3d_core::format::locks_in_default_pool_without_dynamic(ti.d3d_format)
    });
    if refused {
        return D3DERR_INVALIDCALL;
    }
    cube_lock_rect_any_usage(this, face, level, locked_rect, rect, flags)
}

/// Lock one cube face subresource, whatever the cube's pool and usage.
///
/// `IDirect3DCubeTexture9::LockRect` without its rule for a face of a
/// DEFAULT-pool cube. A face the GPU wrote is read back into the cube's
/// staging first, as for every lock. `IMtld3dPrivate`'s read lock serves a
/// face of a non-dynamic DEFAULT-pool cube through here.
pub fn cube_lock_rect_any_usage(
    this: *mut c_void,
    face: u32,
    level: u32,
    locked_rect: *mut D3DLOCKED_RECT,
    rect: *const c_void,
    flags: u32,
) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    if face >= CUBE_FACE_COUNT || locked_rect.is_null() {
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: `this` is a live cube wrapper, the caller's contract.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let ti = obj.inner_mut();
    if level >= ti.app_level_count() {
        return D3DERR_INVALIDCALL;
    }
    // A held device context maps the whole cube, so no face of it can be locked
    // until `ReleaseDC` (the same resource-wide rule the 2D entry point obeys).
    if ti.dc_in_use() {
        mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
            "IDirect3DCubeTexture9::LockRect while a GetDC on the cube is outstanding → INVALIDCALL");
        return D3DERR_INVALIDCALL;
    }
    let level_u = level as usize;
    if ti.cube_is_locked(face, level_u) {
        return D3DERR_INVALIDCALL;
    }
    // The lock reads what a queued read back writes into the face, and may
    // move its staging.
    ti.settle_readback(Some(face), level_u);
    let mip_w = ti.mip_width(level_u);
    let mip_h = ti.mip_height(level_u);
    if ti.d3d_pool == D3DPOOL_DEFAULT {
        // SAFETY: `rect` is the caller's optional read-only RECT pointer.
        let provided = unsafe { ValueIn::<D3DRECT>::read_opt(rect) };
        if provided
            .is_some_and(|r| !default_lock_rect_valid(&r, mip_w, mip_h, ti.block_w, ti.block_h))
        {
            return D3DERR_INVALIDCALL;
        }
    }
    let dirty_rect = parse_rect(rect, mip_w, mip_h);
    let flags = ti.served_lock_flags(level_u, dirty_rect, flags);
    // A face the GPU wrote with no CPU mirror has to be read back before the
    // Lock hands out a pointer into its staging, and before `cube_lock_region_ptr`
    // may rename the box. A surviving `D3DLOCK_DISCARD` is a whole-level one and
    // promises a whole-level overwrite, so it skips the stall and the claim goes
    // with it. It is still the face's exposure, so the first one hands out zero
    // where nothing was ever written.
    let discard = flags & D3DLOCK_DISCARD != 0;
    if discard {
        ti.expose_staging(face, level_u);
    }
    if !ti.move_subresource_to_staging(face, level_u, discard) {
        return D3DERR_INVALIDCALL;
    }
    let Some((ptr, pitch)) = ti.cube_lock_region_ptr(face, level_u, dirty_rect, flags) else {
        return D3DERR_INVALIDCALL;
    };
    if let Some(pages) = ti.cube_staging_pages(face, level_u) {
        crate::page_box_pool::debug_assert_lock_memory(pages);
    }
    ti.level_authority.staging_wrote(face, level_u);
    ti.cube_stash_lock(
        face,
        level_u,
        flags & D3DLOCK_READONLY != 0,
        flags & D3DLOCK_NO_DIRTY_UPDATE != 0,
        dirty_rect,
    );
    let locked = D3DLOCKED_RECT {
        pitch: pitch.cast_signed(),
        bits: ptr.cast::<c_void>(),
    };
    // SAFETY: checked non-null and points to a writable ABI out-param; alignment is not assumed.
    unsafe { OutPtr::write_opt(locked_rect, locked) };
    D3D_OK
}

/// Unlock one cube face subresource.
pub extern "system" fn cube_unlock_rect(this: *mut c_void, face: u32, level: u32) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    if face >= CUBE_FACE_COUNT {
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: vtable `this` is the live cube wrapper for this call.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let ti = obj.inner_mut();
    if level >= ti.app_level_count() {
        return D3DERR_INVALIDCALL;
    }
    let level_u = level as usize;
    let (read_only, no_dirty, was_locked, was_uploaded, lock_rect) =
        ti.cube_take_lock(face, level_u);
    if !was_locked {
        return D3D_OK;
    }
    if read_only && was_uploaded {
        return D3D_OK;
    }
    if !read_only && !no_dirty {
        ti.mark_cube_update_dirty(face, level_u, lock_rect);
    }
    // The 2D rule: a writing Lock marks the rect it named, a READONLY first
    // lock the whole face level, and the face level's first upload carries
    // the whole of it unless the GPU holds its pixels.
    match lock_rect {
        Some(rect) if !read_only => ti.mark_cube_written_region(face, level_u, rect),
        _ => ti.mark_cube_dirty(face, level_u),
    }
    let device_inner = ti.device_inner;
    if device_inner != 0 {
        // SAFETY: the cube's device back-reference remains live while attached.
        unsafe { &mut *(device_inner as *mut DeviceInner) }.mark_snapshot_dirty_all();
    }
    D3D_OK
}

extern "system" fn cube_add_dirty_rect(this: *mut c_void, face: u32, rect: *const c_void) -> i32 {
    let _api = crate::com_ref::com_api_lock::<Direct3DTexture9>(this);
    if face >= CUBE_FACE_COUNT {
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: vtable `this` is the live cube wrapper for this call.
    let Some(mut obj) = (unsafe { InPtrMut::<Direct3DTexture9>::opt(this) }) else {
        return D3DERR_INVALIDCALL;
    };
    let ti = obj.inner_mut();
    let (w, h) = (ti.mip_width(0), ti.mip_height(0));
    // SAFETY: `rect` is the caller's optional read-only RECT pointer.
    let dirty = if let Some(r) = unsafe { ValueIn::<D3DRECT>::read_opt(rect) } {
        if r.x1 < 0
            || r.y1 < 0
            || r.x2 <= r.x1
            || r.y2 <= r.y1
            || r.x2.cast_unsigned() > w
            || r.y2.cast_unsigned() > h
        {
            return D3DERR_INVALIDCALL;
        }
        Some(DirtyRect {
            x: r.x1.cast_unsigned(),
            y: r.y1.cast_unsigned(),
            w: (r.x2 - r.x1).cast_unsigned(),
            h: (r.y2 - r.y1).cast_unsigned(),
        })
    } else {
        None
    };
    let dirty = ti.published_lock_rect(dirty);
    ti.mark_update_dirty_every_level(Some(face), dirty);
    D3D_OK
}

/// Clip a texel-addressed source rectangle and destination origin to the two levels.
///
/// The conversion paths address one texel per block, so this is the raw-copy
/// clip with unit blocks: `None` for a rectangle that is empty, inverted, or
/// lies outside both levels.
fn clip_texel_region(
    src_rect: Option<(i32, i32, i32, i32)>,
    dst_point: (i32, i32),
    (sw, sh): (u32, u32),
    (dw, dh): (u32, u32),
) -> Option<(DirtyRect, DirtyRect)> {
    let (rx, ry, rw, rh) = match src_rect {
        None => (0u32, 0u32, sw, sh),
        Some((l, t, r, b)) => {
            if l < 0 || t < 0 || r <= l || b <= t {
                return None;
            }
            (
                l.cast_unsigned(),
                t.cast_unsigned(),
                (r - l).cast_unsigned(),
                (b - t).cast_unsigned(),
            )
        }
    };
    let (dx, dy) = (
        dst_point.0.max(0).cast_unsigned(),
        dst_point.1.max(0).cast_unsigned(),
    );
    clip_copy_region(
        DirtyRect {
            x: rx,
            y: ry,
            w: rw,
            h: rh,
        },
        (dx, dy),
        (sw, sh),
        (dw, dh),
        (1, 1),
    )
}
