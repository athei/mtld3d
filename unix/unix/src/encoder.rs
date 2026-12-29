use std::{
    collections::{VecDeque, hash_map::Entry},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
};

use log::{Level, debug, error, info, log_enabled, trace};
pub use mtld3d_core::encoder_data::FrameDataFlags;
use mtld3d_core::{
    async_compile::{
        ClearHistory, ClearPlanes, DeferredPipelineId, JobTicket, TicketSource, bodies::BodyTable,
    },
    buffer_rename::{BufferMapMode, stage_upload_needs_preserve},
    build_index::BuildIndex,
    config::Mtld3dConfig,
    convert::{FAN_PATTERN_MAX_TRIANGLES, fan_pattern_bytes, fill_fan_pattern_u16},
    depth_stencil_state::{DepthStencilSnapshot, description_from_snapshot, key_from_snapshot},
    draw_data::VsSourceView,
    dxso::{
        DxsoProgram, FF_VS_PALETTE_BASE_ROW, LinkInputs, MAX_VERTEX_BLEND_MATRIX_INDEX,
        ProgramReads, SemanticSet,
    },
    encoder_packet::NativeVbibRetention,
    format::map_d3d_format,
    gpu_caps::GpuCaps,
    guest_pages::GuestOwnedPage,
    hud_stats::{HudFrameStats, HudSample, hud_rows},
    ids::{BodyId, BufferId, DepthStencilKey, ProgramId, SamplerKey, TextureId},
    page_box::{PageBox, PageBoxRead},
    passes::{
        ColorClearOutcome, ColorLoad, DepthClearOutcome, DepthLoad, DrawWrites, ExtraColorSlot,
        LastBoundCache, Pass, PassState, SnapshotBytesCache, StencilClearOutcome, StencilLoad,
        StoreAction as PassStoreAction, UploadPassTarget,
    },
    perf::{
        CacheSizes, EncoderPerfState, FrameSummaryContext, MemoryGauges, OpSub, OpSubDetail,
        PairShaderId, PairStatsSample,
        compilation::{Identity as CompileIdentity, Kind as CompileKind},
        perf_enabled,
    },
    pipeline_state::PipelineKey,
    render_scale::{RenderScale, TargetExtent},
    sampler_state,
    scratch::ScratchArena,
    shader_cache::{self, ShaderRecordRef},
    shader_compile_stats::{self, CompileStats},
    stretch_rect::StretchRegion,
    texture_versions::{
        TexelRect, TextureVersions, UploadFootprint, VersionBudget, VersionShape,
        records_every_write, upload_written_rect,
    },
    upload_pass::UploadDecode,
    upload_recovery::{UploadFate, UploadRecoveryQueue},
    upload_redirty::RedirtyEntry,
    visibility::{
        BufferNeed, RetiredVisibilityBuffer, SLOT_BYTES, VisibilityQueryCore, VisibilityQueryState,
    },
};
use mtld3d_shared::{
    BlitCommand, BlitCommandType, BufferCreateDesc, Command, CommandType, CopyBufferToBufferInfo,
    CopyBufferToTextureInfo, CopyTextureSubRectInfo, ExtraColorDesc, MetalHandle, PassDescriptor,
    TextureCreateDesc,
    encoder_protocol::EncoderSubmitMode,
    mtl::{
        BufferKind, ClearQuadFlags, CullMode, DestroyKind, LoadAction, PRESENT_PIPELINE_DEPTH,
        PixelFormat, PresentWaitPolicy, PrimitiveType, StorageMode, StoreAction, Swizzle,
        TextureCreateFlags, TextureUsage, TriangleFillMode, VisibilityResultMode,
    },
    mtl_handle::{
        MTLBufferKind, MTLDepthStencilStateKind, MTLDeviceKind, MTLFunctionKind,
        MTLRenderPipelineStateKind, MTLSamplerStateKind, MTLTextureKind,
    },
    perf::{NanosSetTimer, ShaderTimings},
    record_handle::DeviceRecordHandle,
    texture_views::TextureViews,
    tsc::rdtsc,
};
#[cfg(perf_tracking)]
use mtld3d_shared::{mtl::SnapshotFlags, perf::SubmitTimings};
use mtld3d_types::{D3DSAMP_MIPMAPLODBIAS, SAMPLER_STATE_COUNT};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_metal::MTLDevice;
// Fast non-cryptographic hasher for the per-draw resource caches below
// (texture/lib/pipeline/sampler/buffer/...). Keys are small trusted integers
// or fixed structs; SipHash's DoS resistance buys nothing here and its
// per-probe cost shows up in the encoder `resolve`/`binds`/`samplers` phases.
use rustc_hash::{FxHashMap, FxHashSet};

use super::{
    LOG_TARGET,
    draw::{self, PsKey, ScratchSlice, ShaderRef},
};
use crate::{
    metal::{
        capture_layer_loaded,
        handle::IntoRetained,
        submission::{FrameSubmission, RetirementCounter, SubmissionOutcome, SubmitDescription},
    },
    scheduling::ThreadClass,
};

/// Sub-target for the per-draw breadcrumb emitted by `FrameEncoder::maybe_emit_draw_trace`.
///
/// Sits under `mtld3d::d3d9::*` so `RUST_LOG=mtld3d::d3d9::draw=trace`
/// opts in granularly without flipping the rest of the d3d9 logger. MSL
/// dumps reuse `mtld3d_core::dxso::LOG_TARGET` (imported as
/// `MSL_TRACE_TARGET` by the compile module, which emits them) so the
/// emitter and its output share one knob.
const DRAW_TRACE_TARGET: &str = "mtld3d::d3d9::draw";

const CONSTANT_ROWS: usize = 256;

mod blit_retention;
mod compile;
mod depth;
mod destroyer;

mod upload_view;
pub use compile::{StretchCopyTargets, libraries::CanonicalSources};
use destroyer::{Destroyer, RetiredBatch};
pub use mtld3d_core::encoder_data::{
    BlitSide, ColorFillTarget, ColorRegionUpdate, ColorRtBinding, DepthTransfer, ResampledUpload,
    RetiredColorTarget, TextureUploadJob,
};
use mtld3d_core::{
    encoder_draw::draw_record::{IndexView, VertexView},
    encoder_packet::NativeFrame,
    encoder_records::{TextureRecord, TextureUploadRecord},
};
use mtld3d_shared::encoder_wire::WireError;
use upload_view::{TextureView, UploadView};
mod ops;

#[cfg(test)]
mod tests;

/// Sub-target for the once-per-distinct sampler-state diagnostic.
///
/// Emitted from `get_or_create_sampler`. Permanent probe (zero-cost when
/// off); gated under its own sub-target so a sampler-state investigation
/// can `RUST_LOG=mtld3d::d3d9::sampler=trace` without flipping the
/// per-draw breadcrumb's flood.
const SAMPLER_TRACE_TARGET: &str = "mtld3d::d3d9::sampler";

/// Sub-target for the depth-path diagnostic probes.
///
/// Here, the per-render-pass depth-attachment load action emitted from
/// `submit`. Permanent probe (zero-cost when off);
/// `RUST_LOG=mtld3d::d3d9::depth=trace` opts in. Mirrored as
/// `device.rs::DEPTH_TRACE_TARGET`.
const DEPTH_TRACE_TARGET: &str = "mtld3d::d3d9::depth";

/// Sub-target for the `StretchRect` blit-path diagnostic.
///
/// Mirrors `device.rs::BLIT_TRACE_TARGET`; the scaling-`StretchRect`
/// render path lives on the encoder thread so its trace is emitted from
/// here. `RUST_LOG=mtld3d::d3d9::blit=trace` opts in.
const BLIT_TRACE_TARGET: &str = "mtld3d::d3d9::blit";

/// Sub-target for the occlusion-query visibility buffers.
///
/// One debug row per buffer a frame fills and continues past, with the
/// submission and the buffer it moves on to.
/// `RUST_LOG=mtld3d::unix::visibility=debug` opts in.
const VISIBILITY_LOG_TARGET: &str = "mtld3d::unix::visibility";

/// Number of [`FramePayload`]s allowed to exist.
///
/// One is being built while up to one is in flight on the submit thread;
/// a third request blocks on the return channel. This bounds render-ahead
/// to ≤1 frame (the encoder can be at most one finalize ahead of the
/// submit stage) and caps the pooled buffer memory at two payload sets.
const SUBMIT_PAYLOAD_CAP: u32 = 2;

/// Frames the API thread can queue for the encoder before `Present` blocks.
const API_FRAME_CHANNEL_CAP: usize = 1;

// The presenter's snapshot slots cover every present-bearing frame the
// pipeline can hold ahead of a partial submit: the frame channel, the frame
// the encoder holds while it waits for a payload, one frame per payload (on
// the submit thread or in the work channel ahead of it), and the one present
// the pacing rule leaves pending.
const _: () = assert!(
    PRESENT_PIPELINE_DEPTH == API_FRAME_CHANNEL_CAP + 1 + SUBMIT_PAYLOAD_CAP as usize + 1,
    "the shared pipeline depth no longer matches the encoder's caps"
);

/// `u16` view of [`CONSTANT_ROWS`] for the populated-rows watermark arithmetic.
///
/// Used by the pixel and fixed-function mirrors; the programmable vertex
/// mirror is sized per device. Defined as a `u16` literal and
/// cross-checked against `CONSTANT_ROWS` below, so a change to the row
/// count is a compile error rather than a silent truncating `as` cast.
const CONSTANT_ROWS_U16: u16 = 256;
const _: () = assert!(CONSTANT_ROWS == CONSTANT_ROWS_U16 as usize);

// The FF VS world-matrix palette shares this mirror: it starts at
// `FF_VS_PALETTE_BASE_ROW` and takes four rows per matrix, and `caps::fill`
// reports the last index that fits as `D3DCAPS9::MaxVertexBlendMatrixIndex`.
// A mirror too small for that index would leave a title's blended vertex
// reading rows no draw ever bound.
const _: () = assert!(
    FF_VS_PALETTE_BASE_ROW as usize + (MAX_VERTEX_BLEND_MATRIX_INDEX as usize + 1) * 4
        <= CONSTANT_ROWS,
    "the FF VS constant mirror no longer holds the advertised vertex-blend palette"
);

/// Wire size of an `f32` clear-depth scratch entry.
///
/// Used by `emit_clear_quad_*` to size the `setVertexBytes` command
/// without a runtime `.len() as u32` cast (the value is a compile-time
/// constant of the depth path's IEEE-754 little-endian encoding).
const F32_BYTE_LEN: u32 = 4;

/// Wire size of the `float4` clear-color scratch entry.
///
/// For the color-quad fragment shader's `[[buffer(0)]]` uniform.
const RGBA_BYTE_LEN: u32 = 16;

/// Hand an upload the encoder emitted nothing for back to the API thread.
///
/// The scheduler cleared the subresource's dirty bit and took its pending
/// rectangle before the job crossed to this thread, so without this the
/// region is lost: `UnlockRect` publishes only the rectangle the game
/// locked, and nothing re-announces the rest until the game writes those
/// texels again. The queue carries the rectangle back and the next bind
/// retries. `reason` names the emit path that produced nothing, so a
/// subresource that spends its retry budget says which one on the way out.
fn decline_texture_upload(job: &UploadView<'_>, reason: &str) {
    let subresource = job.redirty_subresource();
    let entry = RedirtyEntry {
        subresource,
        face: job.destination_slice(),
        level: job.level(),
        rect: job.redirty_rect(),
        generation: job.upload_generation(),
    };
    if job.redirty().decline(entry) {
        return;
    }
    mtld3d_shared::log_once_warn_by!(
        target: LOG_TARGET,
        key: subresource.texture_id.raw(),
        "run_texture_upload: texture {:#x} subresource {} has declined its upload \
         {} times ({reason}); the region keeps whatever the texture holds",
        subresource.texture_id.raw(),
        subresource.index,
        mtld3d_core::upload_redirty::MAX_REDIRTY_ATTEMPTS,
    );
}

/// Per-mip `MTLBuffer` wrapper for texture staging.
///
/// `handle = 0` means "not yet created". `backing_ptr` tracks which
/// PE-heap Box this `MTLBuffer` wraps — if the PE-side staging Arc is
/// replaced (which happens under the DISCARD-contended /
/// default-contended paths), the next upload sees a different `as_ptr()`
/// and we re-create the wrapper to target the fresh backing.
///
/// `keepalive` holds the PE-side `Arc<PageBox>` for the entire
/// lifetime of `handle`'s `MTLBuffer` wrapper. `texture_release` drops
/// the `TextureInner.staging` Arc synchronously on the API thread, so
/// without our own clone the `MTLBuffer` would wrap freed pages
/// between "queue for destroy" and the eventual bulk-destroy after
/// GPU retire. The clone moves into the matching
/// `PendingResourceRetention.staging_arc` when the slot is parked: at a
/// backing change, at the emitted upload that read it, and at the
/// texture's destroy. Until then the clone also keeps the upload lease that
/// delivered it, and with it the PE pages, from completing.
///
/// Most levels are uploaded once, so a wrapper kept for the texture's life
/// would only add to what the texture's release destroys at once. A slot an
/// upload emptied keeps `backing_ptr` and `length` with a null `handle`.
/// When the next upload wraps that same backing again, the level is
/// rewritten in place, so the new wrapper is marked `kept_for_rewrites` and
/// later uploads leave it cached: one extra wrapper per backing, not one per
/// upload.
#[derive(Clone, Default)]
pub struct MipStagingBuffer {
    pub handle: MetalHandle<MTLBufferKind>,
    pub backing_ptr: u64,
    pub length: u64,
    pub keepalive: Option<Arc<PageBox>>,
    /// An upload already retired a wrapper over this backing, and the backing came back.
    pub kept_for_rewrites: bool,
}

impl MipStagingBuffer {
    /// A fresh wrapper over `backing_ptr`/`length`, replacing what `prior` held in the slot.
    const fn created(
        handle: MetalHandle<MTLBufferKind>,
        backing_ptr: u64,
        length: u64,
        keepalive: Arc<PageBox>,
        prior: &Self,
    ) -> Self {
        Self {
            handle,
            backing_ptr,
            length,
            keepalive: Some(keepalive),
            kept_for_rewrites: prior.handle.is_null()
                && prior.backing_ptr != 0
                && prior.backing_ptr == backing_ptr
                && prior.length == length,
        }
    }
}

/// A device-shared `AtomicU64` counter reached across the encoder boundary by its raw address.
///
/// The API side keeps the counter in an `Arc<AtomicU64>` that outlives every
/// encoder; the encoder stores only the `u64` address (also forwarded verbatim
/// across the PE/Unix boundary) and recovers a typed handle at each access, so
/// the raw-pointer deref lives behind one contract instead of being repeated at
/// every call site.
#[repr(transparent)]
struct SharedCounter(*const AtomicU64);

impl SharedCounter {
    /// # Safety
    ///
    /// `raw` must be the non-zero address of a live `AtomicU64` owned by an
    /// `Arc` that outlives the returned handle — the device-side counter `Arc`,
    /// whose raw pointer the API thread seeds into the frame.
    const unsafe fn new(raw: u64) -> Self {
        Self(raw as *const AtomicU64)
    }

    fn load(&self, order: Ordering) -> u64 {
        // SAFETY: `SharedCounter::new`'s contract — `self.0` is a live
        // `AtomicU64` for the handle's lifetime.
        unsafe { &*self.0 }.load(order)
    }

    fn fetch_add(&self, val: u64, order: Ordering) -> u64 {
        // SAFETY: `SharedCounter::new`'s contract.
        unsafe { &*self.0 }.fetch_add(val, order)
    }

    fn fetch_sub(&self, val: u64, order: Ordering) -> u64 {
        // SAFETY: `SharedCounter::new`'s contract.
        unsafe { &*self.0 }.fetch_sub(val, order)
    }
}

/// A Relaxed read of a shared `AtomicU64` counter, 0 for a null address.
///
/// # Safety
///
/// `raw` must be 0 or the address of an `AtomicU64` that stays live for the call.
unsafe fn load_shared(raw: u64) -> u64 {
    if raw == 0 {
        return 0;
    }
    // SAFETY: nonzero, so by the caller's contract a live `AtomicU64`.
    unsafe { SharedCounter::new(raw) }.load(Ordering::Relaxed)
}

/// One entry of `FrameEncoder::sampler_resolve_memo`.
///
/// The raw D3D9 sampler-state words a stage last resolved, and the
/// `MTLSamplerState` handle that resolve produced. Compared wholesale
/// (14 words + the compare flag) — cheaper than rebuilding the
/// snapshot + `SamplerKey` and probing `sampler_cache` on every draw.
struct SamplerResolveMemo {
    state: [u32; SAMPLER_STATE_COUNT],
    is_compare: bool,
    handle: u64,
}

/// Per-texture encoder-thread state.
///
/// Owns the `MTLTexture` handle and one `MTLBuffer` wrapper per mip that
/// wraps the PE-heap staging `PageBox` via `newBufferWithBytesNoCopy`.
/// `mip_staging_buffers` is sized to the texture's `levels` count but
/// entries stay unpopulated (`handle == 0`) until the first upload for
/// that mip.
/// A scratch texture staging a `StretchRect` whose two endpoints are one texture.
///
/// Sized to the largest region asked of it so far, so a game that scrolls the
/// same surface every frame allocates once. Keyed by the source handle in
/// `stretch_scratch`.
struct StretchScratch {
    handle: MetalHandle<MTLTextureKind>,
    width: u32,
    height: u32,
    format: PixelFormat,
}

/// A scratch copy of a depth attachment handed to draws that sample it.
struct DepthSnapshot {
    handle: MetalHandle<MTLTextureKind>,
    width: u32,
    height: u32,
    format: mtld3d_shared::mtl::PixelFormat,
    /// `depth_write_epoch` the copy reflects.
    epoch: u64,
}

/// A depth plane bound in place of a level of a sampleable depth texture.
///
/// Noted when a depth transfer carries a texture level into a depth surface
/// handle, which only the transfer that opens a span does, and dropped by the
/// next depth transfer, the one that closes the span. A draw that samples the
/// texture while the plane is the depth attachment has to read the plane's
/// depth, so the plane is carried back into the level ahead of such a draw.
struct DepthStandIn {
    /// The span's carry back into the level, with the plane as its source.
    write_back: DepthTransfer,
    /// The texture the level belongs to, as draws bind it.
    texture: TextureId,
    /// `depth_write_epoch` the level matches the plane at.
    epoch: u64,
}

/// Take the scratch copies cached for `source`, whose texture is being destroyed.
///
/// `depth_snapshots` and `stretch_scratch` are keyed by the source's handle,
/// an allocation address Metal hands to the next texture it creates once this
/// one is gone. An entry left behind would leak its full-size copy and hand
/// that copy, with the old texture's contents, to whatever lands at the
/// address. Every use of a copy names its source too, so once the source has
/// retired the copies are unreferenced.
fn take_source_scratch(
    depth_snapshots: &mut FxHashMap<u64, DepthSnapshot>,
    stretch_scratch: &mut FxHashMap<u64, StretchScratch>,
    source: u64,
) -> [Option<MetalHandle<MTLTextureKind>>; 2] {
    [
        depth_snapshots
            .remove(&source)
            .map(|snapshot| snapshot.handle),
        stretch_scratch
            .remove(&source)
            .map(|scratch| scratch.handle),
    ]
}

/// Empty both source-keyed scratch caches, returning every copy they held.
fn drain_source_scratch(
    depth_snapshots: &mut FxHashMap<u64, DepthSnapshot>,
    stretch_scratch: &mut FxHashMap<u64, StretchScratch>,
) -> Vec<MetalHandle<MTLTextureKind>> {
    depth_snapshots
        .drain()
        .map(|(_, snapshot)| snapshot.handle)
        .chain(stretch_scratch.drain().map(|(_, scratch)| scratch.handle))
        .collect()
}

/// Take the cached wrapper of one staging slot, leaving the slot empty.
///
/// `None` when the texture is not cached, the slot is out of range, or no
/// wrapper was created for it. The caller parks what it gets behind the
/// submission that may still read it.
fn take_staging_wrapper(
    texture_cache: &mut FxHashMap<TextureId, TextureGpuState>,
    texture_id: TextureId,
    index: usize,
) -> Option<MipStagingBuffer> {
    let slot = texture_cache
        .get_mut(&texture_id)?
        .mip_staging_buffers
        .get_mut(index)?;
    if slot.handle.is_null() {
        return None;
    }
    Some(core::mem::take(slot))
}

/// Take a slot's wrapper once an upload that reads the level's staging is emitted.
///
/// `None`, leaving the slot alone, when there is no wrapper or an upload
/// already retired one over the same backing. The emptied slot
/// keeps the backing's address and length so [`MipStagingBuffer::created`]
/// can tell when that backing comes back.
fn take_uploaded_staging_wrapper(
    texture_cache: &mut FxHashMap<TextureId, TextureGpuState>,
    texture_id: TextureId,
    index: usize,
) -> Option<MipStagingBuffer> {
    let slot = texture_cache
        .get_mut(&texture_id)?
        .mip_staging_buffers
        .get_mut(index)?;
    if slot.handle.is_null() || slot.kept_for_rewrites {
        return None;
    }
    let taken = core::mem::take(slot);
    slot.backing_ptr = taken.backing_ptr;
    slot.length = taken.length;
    Some(taken)
}

/// Padded staging bytes under every cached per-level wrapper of `texture_cache`.
fn staging_wrapped_bytes(texture_cache: &FxHashMap<TextureId, TextureGpuState>) -> u64 {
    texture_cache
        .values()
        .flat_map(|state| &state.mip_staging_buffers)
        .filter(|slot| !slot.handle.is_null())
        .map(|slot| slot.length)
        .sum()
}

pub struct TextureGpuState {
    pub views: TextureViews,
    pub mip_staging_buffers: Vec<MipStagingBuffer>,
    /// Half of D3D's 1/256-texel step in the Metal texture's level 0, `(1/512) / size`.
    ///
    /// A point-filtered 2D sample of this texture adds it to its coordinate
    /// (`mtld3d_shared::mtl::PS_SUBTEXEL_SLOT`). A coarser level gets a
    /// proportionally smaller step, which still settles an on-edge sample,
    /// since the interpolation error it covers shrinks the same way.
    pub subtexel: [f32; 2],
}

impl TextureGpuState {
    /// The sRGB twin view, or the linear one for a format without an sRGB encoding.
    fn srgb_sample_view(&self, texture_id: mtld3d_core::ids::TextureId) -> u64 {
        if !self.views.sample_srgb.is_null() {
            return self.views.sample_srgb.raw();
        }
        mtld3d_shared::log_once_info_by!(
            target: LOG_TARGET,
            key: texture_id.raw(),
            "encoder: texture {:#x} sampled with D3DSAMP_SRGBTEXTURE=1 but its format has \
             no sRGB twin: sampled linear (matches hardware D3D9)",
            texture_id.raw()
        );
        self.views.sample_linear.raw()
    }
}

/// Inputs every slice of one texture upload's passes shares.
///
/// `mip_size` is the destination mip's extent, `level` its mip index;
/// `src_pitch` is the staging row stride in bytes and `decode` the source
/// layout the upload quad's fragment function reads it with.
struct UploadPassInputs {
    pipeline: u64,
    depth_state: u64,
    staging_buffer_handle: u64,
    texture_handle: u64,
    format: PixelFormat,
    level: u32,
    mip_size: (u32, u32),
    src_pitch: u32,
    decode: UploadDecode,
}

/// Resolved handles for a compiled per-stage MSL library.
///
/// Each library contains a single entry point (`mtld3d_vs` for VS libraries,
/// `mtld3d_ps` for PS libraries) and serves every shader key of its body.
/// Both handles carry one retain, which the encoder's body table owns; every
/// other copy is a route that owns nothing. Pipelines hold strong refs to the
/// function and the function to its library, so shutdown destroys functions
/// before libraries and the refcount graph drains leaf-first.
#[derive(Clone, Copy)]
pub struct StageLibHandles {
    pub library: MetalHandle<mtld3d_shared::mtl_handle::MTLLibraryKind>,
    pub func: MetalHandle<MTLFunctionKind>,
}

// ── FrameEncoder — persistent context that closures execute against ──
//
// Persists across frames on the encoder thread. `begin_frame()` resets
// per-frame state (commands, scratch) while preserving caches.

/// Owns every per-frame buffer read by native submission.
///
/// Pass descriptors borrow command and blit storage in this payload. The
/// whole payload stays alive and unmutated until submission returns. It is
/// detached by O(1) `Vec`/arena swaps in `finalize_submit`. The heap behind
/// each field never moves, so command pointers stay valid during handoff. It
/// is recycled afterwards (`reclaim_payload`) so steady-state frames allocate
/// nothing here. In `Async` mode the payload crosses to the dedicated submit
/// thread; synchronous submission runs inline on the encoder thread.
#[derive(Default)]
struct FramePayload {
    /// Per-frame scratch: shader constants, `DrawPrimitiveUP` data.
    ///
    /// Pointers to its chunks are embedded in `Command`s inside `passes`.
    /// Recycling it with the payload is what keeps steady-state frames from
    /// allocating a chunk, and it is cleared on the encoder thread, never
    /// freed on the submit thread.
    scratch: ScratchArena,
    /// The frame's finalized passes, each owning its `commands` and `leading_blits`.
    ///
    /// Taken from `PassState`. `descriptors` point into these.
    passes: Vec<Pass>,
    /// One descriptor per pass, plus optional upload-tail and trailing blit-only descriptors.
    ///
    /// Native submission borrows this vec as a slice at execution time.
    descriptors: Vec<PassDescriptor>,
    /// Frame-leading blits (texture uploads, GPU preserves, notifies).
    ///
    /// The initial blit pointer or the upload-tail descriptor aliases this backing.
    frame_blit_commands: Vec<BlitCommand>,
    /// `StretchRect` blits queued after the last draw of the frame.
    ///
    /// Carried by the synthetic trailing `PassDescriptor`.
    trailing_blits: Vec<BlitCommand>,
}

impl FramePayload {
    /// Take the encoder's finished per-frame buffers and hand it this payload's cleared ones.
    ///
    /// Only the headers swap: the chunks and blits the frame's commands point
    /// into stay where they are, and the encoder records the next frame into
    /// storage this payload kept from an earlier one.
    const fn adopt_frame_buffers(
        &mut self,
        scratch: &mut ScratchArena,
        blits: &mut Vec<BlitCommand>,
    ) {
        core::mem::swap(&mut self.scratch, scratch);
        core::mem::swap(&mut self.frame_blit_commands, blits);
    }

    /// Clear what a finished submission read, keeping every allocation for the next frame.
    fn clear(&mut self, pass_state: &mut PassState) {
        pass_state.recycle_passes(&mut self.passes);
        self.descriptors.clear();
        self.frame_blit_commands.clear();
        self.trailing_blits.clear();
        self.scratch.clear();
    }
}

/// How `submit` runs the native submission for one frame.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SubmitMode {
    /// Hand the finalized payload to the dedicated submit thread and return immediately.
    ///
    /// Overlaps the unix command-walk + present with the next frame's
    /// build. The normal Present path.
    Async,
    /// Run the native submission inline on the encoder thread and block until it returns.
    ///
    /// Used after a submit-thread barrier for the rare paths that need the
    /// command buffer committed before they proceed (mid-frame readback,
    /// GPU capture, device reset, shutdown).
    Sync,
}

/// One frame's finalized work handed to the submit thread.
///
/// Sent through the work channel by value (no extra `Box`): the per-frame
/// handoff stays alloc-free, and the channel slot carries the struct inline.
struct SubmitPacket {
    failure_ptr: u64,
    params: SubmitDescription,
    payload: FramePayload,
    /// The immutable PE command lease.
    ///
    /// It remains live until `execute_submit` returns; dropping it afterwards
    /// publishes the replay completion that lets PE reuse the packet storage.
    frame: NativeFrame,
}

/// What one native submission reported back.
///
/// PERF durations retain nanosecond units until native calibration completes.
/// Disabled builds return only the submission status.
struct SubmitOutcome {
    status: i32,
    /// The last present's `nextDrawable` wait, as the presenter measured it.
    ///
    /// The presenter runs on its own thread, so the submit that hands over
    /// the next frame reports the wait of the one before: lagged by one
    /// present, like every submit-side figure under async.
    #[cfg(perf_tracking)]
    drawable_wait_ns: u64,
    /// How long the submit waited for the previous present to commit.
    ///
    /// The display's cadence as the submit thread sees it: part of
    /// `submit_exec`, and what `Encode+commit` subtracts.
    #[cfg(perf_tracking)]
    present_wait_ns: u64,
    /// Whether the submit copied the pending present's frame into a slot, and waited for one.
    #[cfg(perf_tracking)]
    snapshot: SnapshotFlags,
    /// The encode and commit split, and the GPU time of the buffers that finished meanwhile.
    #[cfg(perf_tracking)]
    timings: SubmitTimings,
}

/// A finished frame coming back from the submit thread.
///
/// The payload (for recycling) plus what submission reported.
struct ReturnedPayload {
    payload: FramePayload,
    outcome: SubmitOutcome,
    /// Total submit-thread CPU for `execute_submit`.
    ///
    /// Covers the unix command-walk, the wait for the previous present and
    /// the commit. Folded into perf so the summary can show the submit
    /// thread's own cost; `submit_exec - present_wait` is the encode+commit
    /// CPU.
    submit_exec_tsc: u64,
}

/// The dedicated submit thread.
///
/// Drains `SubmitFrame` work items, calls the native command walker, waits
/// for the previous present, commits work, and returns each
/// payload for recycling. Exits when the encoder drops the work channel at
/// teardown (`recv` returns `Err`).
fn submit_thread_main(
    record: Option<&Arc<crate::metal::DeviceRecord>>,
    work_rx: &mpsc::Receiver<SubmitPacket>,
    return_tx: &mpsc::Sender<ReturnedPayload>,
) {
    mtld3d_shared::crumb::init();
    while let Ok(packet) = work_rx.recv() {
        mtld3d_shared::crumb!("phase:SubmitExec");
        let SubmitPacket {
            failure_ptr,
            params,
            payload,
            frame,
        } = packet;
        let mut submit_exec_tsc: u64 = 0;
        let (payload, outcome) = {
            let _exec = mtld3d_core::perf::CycleSetTimer::start(&raw mut submit_exec_tsc);
            execute_submit(record, &params, payload, failure_ptr)
        };
        // The final CPU reader has finished with the retained command regions, and the
        // payload carrying the snapshots goes back to the encoder. GPU resource leases
        // retire independently.
        drop(frame);
        if return_tx
            .send(ReturnedPayload {
                payload,
                outcome,
                submit_exec_tsc,
            })
            .is_err()
        {
            break;
        }
    }
}

bitflags::bitflags! {
    /// Assorted per-`FrameEncoder` boolean state.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct FrameEncoderFlags: u8 {
        /// Set once the pre-warm payload has been ingested.
        ///
        /// Gates lazy file opening on first miss-compile so no records are
        /// written before pre-warm validates / wipes the file's header.
        const CACHE_READY = 1 << 1;
        /// Latched when the disk cache is disabled at startup (`shaderCache.enable = false`).
        ///
        /// Also latched when any open/write failure makes further attempts
        /// pointless.
        const CACHE_DISABLED = 1 << 2;
        /// A Metal GPU capture is open: every frame runs `SubmitMode::Sync`.
        ///
        /// Set on `FrameDataFlags::GPU_CAPTURE_START`, cleared after the frame
        /// carrying `GPU_CAPTURE_STOP`, so the native submissions of the
        /// whole run execute inline on the encoder thread between the
        /// native capture start and stop calls.
        const GPU_CAPTURING = 1 << 3;
        /// `shader.asyncCompile` is on and a compile worker started.
        ///
        /// A draw whose build is in flight may then be left out of its frame
        /// (`FrameEncoder::skip_pending_draw`); without it every such draw
        /// is kept, and its submission waits for its build.
        const ASYNC_COMPILE = 1 << 4;
        /// Metal's capture layer was loaded when the encoder started (`MTL_CAPTURE_ENABLED=1`).
        ///
        /// The layer sits under every Metal call, so each perf window says
        /// whether its submit and GPU rows were measured with it.
        const CAPTURE_LAYER = 1 << 5;
    }
}

/// One vertex-sampler slot's binding, mirrored from the device.
struct VertexTexBinding {
    /// Bound texture, or `None` for an empty slot.
    texture_id: Option<mtld3d_core::ids::TextureId>,
    sampler_state: [u32; SAMPLER_STATE_COUNT],
}

impl Default for VertexTexBinding {
    fn default() -> Self {
        Self {
            texture_id: None,
            sampler_state: mtld3d_types::sampler_state_defaults(),
        }
    }
}

pub struct FrameEncoder {
    cache_path: Option<PathBuf>,
    compile_threads: Vec<thread::JoinHandle<()>>,
    submit_thread: Option<thread::JoinHandle<()>>,
    pagebox_pool: mtld3d_core::page_box_pool::PageBoxPool,
    /// Pass-management state (passes, pending clears, current attachments).
    ///
    /// See `mtld3d_core::passes::PassState`.
    pass_state: PassState,
    /// Per-pass last-bound state cache.
    ///
    /// Skips redundant fragment-sampler / fragment-texture / pipeline /
    /// depth-stencil / cull-mode emissions for draws that share state with
    /// the previous draw in the same Metal render encoder. Reset on every
    /// new-pass entry from `begin_render_pass_if_needed`.
    last_bound: LastBoundCache,
    /// Derived LOD-bias uniform, keyed independently of per-pass bindings.
    lod_bias_table: sampler_state::LodBiasTableCache,
    /// The fetch of the last draw with an attribute past its stream's stride.
    ///
    /// Lent to each such draw and handed back after it, so the storage is
    /// allocated once, a draw over the same declaration record and layouts
    /// reuses the fetch, and every other draw's frame carries only the
    /// empty slot.
    crossing_fetch: Option<Box<mtld3d_core::streams::CrossingFetch>>,
    /// Immutable VS/PS snapshots, valid only within their owning frame and encoder.
    vs_bound_constants: SnapshotBytesCache<ScratchSlice>,
    ps_bound_constants: SnapshotBytesCache<ScratchSlice>,
    /// Per-frame scratch arena for API→encoder copies.
    ///
    /// Shader constants and `DrawPrimitiveUP` inline vertices. A chunked
    /// bump: existing chunks never move, so pointers handed out earlier in
    /// the frame stay valid for the unix-side read during `SubmitFrame`. A
    /// single growing `Vec<u8>` would reallocate and silently invalidate
    /// those pointers. `clear()` at `begin_frame` retains the hot chunk, so
    /// steady-state frames allocate 0 chunks here.
    scratch: ScratchArena,
    /// Leading blit commands accumulated during the frame.
    ///
    /// Texture uploads and GPU-side preserves. Replayed inside a single
    /// `MTLBlitCommandEncoder` before
    /// any render pass. Stable backing for
    /// the frame-leading blit slice.
    frame_blit_commands: Vec<BlitCommand>,
    /// Assorted encoder booleans (`CACHE_READY` / `CACHE_DISABLED` and others).
    ///
    /// See [`FrameEncoderFlags`].
    flags: FrameEncoderFlags,
    /// Free-list of recycled [`FramePayload`]s.
    ///
    /// `finalize_submit` pops one (or default-allocates) to swap the live
    /// per-frame buffers into; `reclaim_payload` clears a finished payload
    /// and pushes it back. `Sync` mode holds one entry (the payload returns
    /// within the same frame); `Async` mode lets a second be in flight on the
    /// submit thread, which bounds the pool's steady-state size to ~2.
    payload_pool: Vec<FramePayload>,
    /// Work channel to the dedicated submit thread (`Async` mode).
    ///
    /// Dropping it at encoder teardown is what tells the submit thread to
    /// exit.
    submit_work_tx: mpsc::SyncSender<SubmitPacket>,
    /// Finished payloads coming back from the submit thread for recycling.
    submit_return_rx: mpsc::Receiver<ReturnedPayload>,
    /// Packets sent to the submit thread but not yet returned.
    ///
    /// The barrier (`drain_submit_thread`) blocks until this reaches zero.
    submit_in_flight: u32,
    /// How many `FramePayload`s have been created, capped at [`SUBMIT_PAYLOAD_CAP`].
    ///
    /// Once at the cap, `acquire_clean_payload` blocks on the return
    /// channel instead of allocating a new one.
    submit_payloads_total: u32,
    /// Most recent `SubmitFrame` status, folded in when a payload returns.
    ///
    /// The `Async` per-frame perf summary reports this (lagged ≤1 frame).
    last_submit_status: i32,
    runtime_failure_ptr: u64,
    clock: Arc<mtld3d_shared::clock_calibration::ClockCalibration>,
    /// Whether the previous submit was a mid-frame flush (`NO_PRESENT`).
    ///
    /// Set in `finalize_submit` from the frame's flags, read in the next
    /// `begin_frame` so `PassState::reset_frame` keeps the seen-rt sets when
    /// the D3D9 frame did not actually end at the flush. Encoder-thread only.
    prev_submit_no_present: bool,
    /// Frame-dump index of the draw about to be emitted, while a dump runs.
    ///
    /// Set by the closure op `frame_dump_draw` pushes ahead of the draw op,
    /// taken by `emit_draw`, which wraps the Metal draw in a `draw N` debug
    /// group so the trace node and the `[dump] draw N` line name each other.
    /// `None` outside a dump; cleared in `begin_frame`.
    dump_draw: Option<u32>,
    /// Read guards for staging the frame's blits read, then queued per submitted frame.
    ///
    /// Queued at submit time with the frame's `submit_seq`; released in
    /// `begin_frame` once `coherent_seq` catches up.
    blit_retention: blit_retention::BlitRetention,
    /// Pointer to the shared `coherent_seq` atomic, established by the device creation context.
    ///
    /// Read on the encoder thread to release the queued `blit_retention` reads. 0
    /// means "not yet seeded" — the very first frame has no retention to
    /// drain.
    coherent_seq_ptr: u64,
    /// Pointer to the shared `failed_submit_seq` atomic.
    ///
    /// Established by the device creation context.
    ///
    /// Read next to `coherent_seq_ptr` when the upload-recovery queues
    /// settle: a seq that retired at or below this one had its command
    /// buffer discarded, so its upload has to be re-issued rather than
    /// freed. 0 means "not yet seeded".
    failed_seq_ptr: u64,
    /// Pointer to the shared `upload_coherent_seq` atomic.
    ///
    /// Established by the device creation context.
    ///
    /// The upload command buffer is the one that actually carries an
    /// upload's copy, and the draw buffer's completion does not stand for
    /// it, so an upload, and every retention entry, is only settled once
    /// both counters have reached its seq. The unix side moves this one as
    /// each upload buffer ends in order, and publishes a submission without
    /// an upload buffer once none up to it is in flight, at submit time or
    /// at the end of a retirement wait. 0 means "not yet seeded", or the
    /// defensive path where the leading blits rode the draw command buffer
    /// instead.
    upload_coherent_seq_ptr: u64,
    /// `Staged` VB/IB dirty-range uploads the GPU has not acknowledged yet.
    ///
    /// Each entry owns the transient `bytesNoCopy` wrapper and the
    /// PE-heap snapshot the blit reads, so settling one either frees both
    /// or re-emits the copy from them. Replaces what used to be a plain
    /// `PendingResourceRetention` entry: destroying at a seq and replaying
    /// at a seq are different policies, and one front-gated loop cannot
    /// hold both.
    pending_stage_uploads: UploadRecoveryQueue<StagedUploadRetry>,
    /// Texture mip uploads the GPU has not acknowledged yet.
    ///
    /// Holds the whole `TextureUploadJob`, whose `staging_arc` is a clone
    /// of the texture's own persistent staging, so a replay costs one blit
    /// and no extra memory.
    pending_texture_uploads: UploadRecoveryQueue<TextureUploadJob>,
    /// Pointer to the shared `vbib_retained_bytes` atomic (device-owned).
    ///
    /// Established by the device creation context. `fetch_add`'d when a
    /// `PageBox` enters retention and `fetch_sub`'d when one drains, so
    /// the API thread can cap retention. 0 means "not yet seeded".
    retained_bytes_ptr: u64,
    /// Submit seq for the frame currently being encoded.
    ///
    /// Stashed here in `begin_frame` so VB/IB wrap helpers can record
    /// "this frame used the cache entry" on the cache entry for retention
    /// keying.
    current_submit_seq: u64,

    // Per-frame config (seeded by begin_frame).
    backbuffer_width: u32,
    backbuffer_height: u32,
    /// Size and pixel format of the bound depth attachment.
    ///
    /// Seeded from the frame's default attachment at `begin_frame` and set by
    /// every `BindDepth` op. Read by the RESZ resolve to match its destination
    /// and by `depth_snapshot_for_sampling` to size its copy.
    depth_attachment_desc: (u32, u32, mtld3d_shared::mtl::PixelFormat),
    /// Bumped by every depth-writing draw and every depth clear.
    ///
    /// A snapshot taken under an older value is stale.
    depth_write_epoch: u64,
    /// Scratch copies of depth attachments that draws sampled while bound, by source handle.
    depth_snapshots: FxHashMap<u64, DepthSnapshot>,
    /// The depth plane of an open span over a level of a sampleable depth texture.
    depth_stand_in: Option<DepthStandIn>,
    /// Scratch textures staging same-texture `StretchRect` copies, by source handle.
    stretch_scratch: FxHashMap<u64, StretchScratch>,

    /// Every per-frame and rolling telemetry field.
    ///
    /// TSC buckets, per-category API timers, Lock / wrap / destroy
    /// counters, and the 2-second `PerfWindow` aggregator. See
    /// `mtld3d_core::perf` for the full field list.
    perf: EncoderPerfState,

    /// The draw and pass counts the Metal HUD rows show, kept in every build.
    hud_stats: HudFrameStats,
    /// Pointer to the largest free block the PE watch thread stores, in MiB plus one.
    ///
    /// Established by the device creation context and read only for a Metal
    /// HUD sample; the value stays zero, no walk, in a 64-bit build. 0 means
    /// no device supplied one.
    largest_free_word_ptr: u64,
    /// Pointer to `d3d9.dll`'s live page-box bytes, a process-lifetime static; 0 for none.
    guest_page_bytes_ptr: u64,
    /// Pointer to `d3d9.dll`'s recycle pool's parked bytes, a process-lifetime static; 0 for none.
    guest_pool_bytes_ptr: u64,
    /// This encoder's live rows in the Metal HUD.
    hud: crate::hud_state::HudReporter,

    /// Set of `(rt_handle, vs_id, ps_id)` tuples already logged by `maybe_log_pass_shader`.
    ///
    /// Lets one `debug` run emit one line per unique triple. Keyed on the
    /// Metal texture handle (not RT size) so distinct render targets that
    /// happen to share dimensions stay distinguishable. Lives on
    /// `FrameEncoder` rather than the perf struct because the log itself
    /// is a shader-debug aid (target `mtld3d::d3d9`), not perf telemetry.
    pass_shader_log_fired: FxHashSet<(MetalHandle<MTLTextureKind>, PairShaderId, PairShaderId)>,

    /// Captured at encoder spawn from `MTLDevice` queries.
    ///
    /// Drives texture-buffer alignment and the device-specific encoder rules.
    gpu_caps: GpuCaps,
    /// The configuration of the `IDirect3D9` behind this encoder's device.
    config: Arc<Mtld3dConfig>,

    // Persistent caches (survive across frames)
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    device_handle: MetalHandle<MTLDeviceKind>,
    /// Device identity for synchronous control calls.
    record_handle: DeviceRecordHandle,
    /// Keeps the frame queue alive for creation-time clears through encoder cleanup.
    record: Option<Arc<crate::metal::DeviceRecord>>,
    /// New color targets cleared together before this frame reaches the GPU.
    texture_clears: crate::metal::TextureClearBatch,
    depth_stencil_cache: FxHashMap<DepthStencilKey, MetalHandle<MTLDepthStencilStateKind>>,
    /// The last depth-stencil snapshot resolved to a built state, and that state.
    ///
    /// Consecutive draws almost always share their depth-stencil state, so an
    /// equal snapshot skips the key packing and the cache probe. It names an
    /// entry of `depth_stencil_cache`, which is emptied only at shutdown,
    /// where the memo is forgotten with it.
    depth_stencil_memo: Option<(DepthStencilSnapshot, MetalHandle<MTLDepthStencilStateKind>)>,
    /// Every render pipeline build by key, failures included.
    ///
    /// A key Metal refused is remembered as failed, so its later draws are
    /// dropped on the probe instead of repeating the build; a key a worker
    /// is building is in `pending_pipelines` until its outcome lands here. The
    /// no-color sibling has a key of its own and is remembered the same way.
    /// `reset_cleanup` forgets the failures; it runs when the device replaces
    /// its implicit surfaces or moves its window, not on every Reset.
    pipeline_cache: BuildIndex<PipelineKey, MetalHandle<MTLRenderPipelineStateKind>>,
    /// Per-format-combo "clear-quad" pipeline handles.
    ///
    /// One entry per `(depth_format, color_format, has_color, has_stencil)`
    /// combo. Used by the mid-pass `Clear` translation path to emit a
    /// scissored fullscreen triangle that writes the constant clear value
    /// as depth (and optionally color), preserving D3D9's viewport-clipped
    /// Clear semantics on Metal. A typical shadow-cascade caster pass lands
    /// at a single combo (`Depth32Float`, no color); the cache caps at a
    /// handful of entries across games. Process-lifetime — the underlying
    /// `MTLRenderPipelineState`s leak for the unix process lifetime in the
    /// unix-side cache.
    clear_quad_pipeline_cache: FxHashMap<ClearQuadKey, MetalHandle<MTLRenderPipelineStateKind>>,
    /// Per-destination-format "blit-quad" pipeline handles.
    ///
    /// One entry per `(destination colour format, pass sample count)`. Used by the scaling
    /// `StretchRect` path (`stretch_blit_scaled`) to render the source
    /// texture onto a quad covering the destination rect — Metal's blit
    /// encoder can't scale. Process-lifetime, same posture as
    /// `clear_quad_pipeline_cache`.
    blit_pipeline_cache: FxHashMap<(PixelFormat, u8), MetalHandle<MTLRenderPipelineStateKind>>,
    /// Per-destination-format "upload-quad" pipeline handles.
    ///
    /// One entry per destination colour `PixelFormat`. Used by the GPU
    /// texture-upload pass, which reads the staging slab as a fragment
    /// buffer argument. Process-lifetime, same posture as
    /// `blit_pipeline_cache`.
    upload_pipeline_cache: FxHashMap<PixelFormat, MetalHandle<MTLRenderPipelineStateKind>>,
    depth_transfer: depth::TransferState,
    /// Reusable command buffer for one texture-upload pass.
    ///
    /// Held on the encoder so the six commands an upload pass carries cost
    /// no allocation per upload; `emit_upload_pass` takes it, fills it, hands
    /// the slice to `PassState`, and puts it back.
    upload_pass_commands: Vec<Command>,
    /// Scratch texture the scaled back-buffer `ReleaseDC` write-back stages through.
    ///
    /// `NULL` until a `ReleaseDC` on a lockable back buffer has to change size
    /// on the way in (see [`FrameEncoder::upload_bytes_resampled`]). One
    /// texture, replaced when [`Self::dc_write_back_scratch_key`] stops
    /// matching, because the extent it is built for is the back buffer's own
    /// and that changes only at `Reset`.
    dc_write_back_scratch: MetalHandle<MTLTextureKind>,
    /// `(width, height, format)` [`Self::dc_write_back_scratch`] was built for.
    dc_write_back_scratch_key: (u32, u32, PixelFormat),
    /// `with-color-handle → no-color-handle` side-map.
    ///
    /// Populated whenever a draw arrives with `color_write_mask == 0`:
    /// `get_or_create_pipeline` queues the no-color variant beside the one it
    /// draws with (both cached in `pipeline_cache` under their own keys), and
    /// the sibling of the emitted handle is recorded here when its build is
    /// installed, or on a later draw that finds it built. Consumed at submit
    /// time by `PassState::strip_color_from_no_color_draw_passes` (Rule H)
    /// to retroactively rewrite the pass's `SetRenderPipelineState`
    /// commands, and queried by later draws before rebuilding a known
    /// sibling. Lives as long as `pipeline_cache`, which holds both handles
    /// until device teardown destroys them, so the mapping never dangles; no
    /// per-frame clear.
    no_color_pipeline_alt: FxHashMap<u64, MetalHandle<MTLRenderPipelineStateKind>>,
    /// The recent built pipelines by snapshot, in front of `pipeline_cache`.
    ///
    /// An equal snapshot returns the handle without rebuilding the
    /// `PipelineKey` (its D3D→Metal translations) or probing the cache. It
    /// holds `PipelineSnapshot`s (all-`Copy` fields, no borrowed/arena
    /// pointer) and `u64` handles, so it persists across frames safely:
    /// `pipeline_cache` never evicts, so a snapshot→handle mapping stays
    /// valid for the device's lifetime. Only successful (non-null) resolves
    /// are stored; a failing snapshot goes to `pipeline_cache`, which
    /// remembers the failure.
    pipeline_memo: mtld3d_core::pipeline_memo::PipelineMemo,
    /// Parsed programs by content-hash id, shared with the compile jobs that emit from them.
    program_cache: FxHashMap<ProgramId, Arc<DxsoProgram>>,
    /// What each program reads of the draw state, computed once at registration.
    ///
    /// Read on every programmable draw: its declared sampler slots confine
    /// the binds and get the opaque-black fallback when unbound, and the rest
    /// narrows the draw's pixel variant and vertex sampler kinds to the state
    /// the program reads.
    prog_reads: FxHashMap<ProgramId, ProgramReads>,
    /// The pixel shaders that declare `vPos`.
    ///
    /// Read on every programmable draw into a scaled target: only such a
    /// shader takes the render-scale variant and its `PsDraw` uniform.
    prog_reads_vpos: FxHashSet<ProgramId>,
    /// The extra input semantics of each `ps_3_0` that reads one.
    ///
    /// Read only by a draw whose pixel shader record carries
    /// `ShaderSourceFlags::LINKED_INPUTS`, to build its
    /// `VariantKey::linked_input_mask`.
    prog_link_inputs: FxHashMap<ProgramId, LinkInputs>,
    /// The extra output semantics of each `vs_3_0` that declares one.
    ///
    /// The other half of `linked_input_mask`: a vertex shader with no entry
    /// outputs none, which every fixed-function, SM1 and SM2 one shares.
    prog_link_outputs: FxHashMap<ProgramId, SemanticSet>,
    /// The library of each shader record (`disk_key`), a route into `bodies` that owns nothing.
    ///
    /// One entry per shader key with a library; keys of one body route to
    /// the same handles. Pre-warm ingest and installed builds populate it,
    /// and a source-index miss consults it (about once per shader) before
    /// queueing a build; the per-draw lookup goes through `libraries`.
    lib_cache: FxHashMap<ShaderRecordRef, StageLibHandles>,
    /// Per-draw shader-library lookup by source key, with a memo of the previous draw's answer.
    ///
    /// `reset_cleanup` forgets the failures, shutdown forgets everything,
    /// and `begin_frame` forgets the memo, whose record addresses are only
    /// meaningful inside the packet that carries them.
    libraries: compile::libraries::StageLibraries,
    texture_cache: FxHashMap<TextureId, TextureGpuState>,
    /// One `MTLBuffer` wrapper per upload-snapshot chunk, keyed by the chunk's page generation.
    ///
    /// A snapshot upload reads a shared arena chunk rather than its level's
    /// staging, so its wrapper belongs to the chunk and never takes a texture's
    /// per-level slot. The PE side keeps its chunks for the device's life and
    /// restarts them in place, so a wrapper stays valid across restarts and
    /// lives until shutdown, where it is destroyed with the staging wrappers.
    snapshot_wrappers: FxHashMap<u64, MipStagingBuffer>,
    /// Retired versions of renamed textures: retiring behind their submission, or parked.
    ///
    /// `rename_sampled_texture` takes a spare from here before it allocates,
    /// and queues the version it replaces; the retention drain reclaims
    /// what has settled under the same gate as `pending_resource_retention`.
    texture_versions: TextureVersions<TextureViews>,
    /// Every version handle of a texture whose preserve copies follow its write history.
    ///
    /// Live and retiring versions; a version leaves at `retire_texture_handle`
    /// and comes back when a rename takes it again. The attachment setters
    /// and the `ColorFill`, region-update and colour write-back writers check
    /// their destination against it (`assert_unversioned_write`), since a
    /// write through any of them would be missing from the history.
    #[cfg(debug_assertions)]
    versioned_handles: FxHashSet<u64>,
    sampler_cache: FxHashMap<SamplerKey, MetalHandle<MTLSamplerStateKind>>,
    /// Per-stage memo of the last sampler resolve, keyed on the raw D3D9 sampler-state words.
    ///
    /// A hit skips the snapshot + key build AND the `sampler_cache` probe
    /// (`get_or_create_sampler` runs per bound stage per draw, and sampler
    /// state almost never changes between consecutive draws). Never
    /// invalidated: `sampler_cache` entries live until encoder shutdown,
    /// so a memoized handle can't dangle.
    sampler_resolve_memo: [Option<SamplerResolveMemo>; mtld3d_core::draw_data::STAGE_COUNT],
    /// Vertex texture fetch slots 0..3, mirrored from the device via ops.
    ///
    /// `SetTexture` / `SetSamplerState` on `D3DVERTEXTEXTURESAMPLER0..3`
    /// push updates; `emit_draw` binds the slots a programmable VS
    /// declares samplers for. Kept off the per-draw snapshot: vertex
    /// textures change orders of magnitude less often than draws.
    vertex_tex_bindings: [VertexTexBinding; mtld3d_core::passes::VERTEX_SAMPLER_SLOTS],
    /// The vertex slots' explicit-LOD rows, derived from `vertex_tex_bindings` as states arrive.
    vertex_lod_table: sampler_state::VertexLodTable,
    /// Lazy `MTLBuffer` wrappers for bound VBs / IBs, keyed by their process-unique `BufferId`.
    ///
    /// One entry per live backing; on Lock-rename the API thread pushes
    /// the old `PageBox` into `pending_resource_retention`, `begin_frame`
    /// merges that with the cache's `MTLBuffer` handle, and the drain
    /// destroys both once the GPU retires the frame that last bound it.
    buffer_cache: FxHashMap<BufferId, BufferGpuState>,
    /// `MTLBuffer` wrappers + `MTLTextures` + their `PageBox` backings.
    ///
    /// Waiting for their submit seq to retire on the GPU. Drained at
    /// `begin_frame`. See `PendingResourceRetention` for the producer
    /// list.
    pending_resource_retention: VecDeque<PendingResourceRetention>,
    /// Destroys what the drain finds retired, a large batch on a thread of its own.
    destroyer: Destroyer,
    /// The shared triangle-fan index pattern every `IndexView::Fan` draw binds.
    fan_index_buffer: FanIndexBuffer,
    /// D3D9 occlusion-query state.
    ///
    /// Per-frame slot allocator, shared visibility-buffer pool,
    /// active-query counter, pending finalize list. Reset per-frame via
    /// `visibility.reset_frame()` after queries retiring on the GPU have
    /// been finalized.
    visibility: VisibilityQueryState,
    /// This device's shader-compile counters and their burst debounce.
    ///
    /// Bumped when a library build is installed and when a draw is left out
    /// for one still in flight, and polled once per frame from `run_frame`;
    /// emits when the counts have been stable + nonzero for ≥1 second of TSC
    /// cycles.
    compile_stats: CompileStats,
    /// The builds waiting for a compile worker, shared with this encoder's workers.
    compile_queue: Arc<compile::CompileQueue>,
    /// Every shader library this encoder holds, one per body, and the owner of their retains.
    ///
    /// Shared with the compile workers, which claim a body before they
    /// compile it, so keys of one body build once. Touched only on a library
    /// miss; teardown destroys what it holds, after the workers joined.
    bodies: Arc<BodyTable<StageLibHandles>>,
    /// Finished builds coming back from the workers, installed by `drain_compile_results`.
    compile_results: mpsc::Receiver<compile::CompileResult>,
    /// The shader records a worker is building, by the ticket of the job building each.
    ///
    /// Kept apart from the source-keyed indices, which hold only outcomes:
    /// a draw whose library is built probes those alone, as it did before
    /// builds went to workers, and only a miss computes the record and
    /// probes here.
    pending_libs: FxHashMap<ShaderRecordRef, JobTicket>,
    /// The render pipelines a worker is building, by key, apart from `pipeline_cache` likewise.
    pending_pipelines: FxHashMap<PipelineKey, JobTicket>,
    /// Tickets of the builds queued or running, with the TSC reading at their enqueue.
    compile_in_flight: FxHashMap<JobTicket, u64>,
    compile_tickets: TicketSource,
    /// The draws of the submission being encoded that bound a placeholder pipeline.
    ///
    /// Filled by draws whose builds are pending and that may not be left
    /// out; emptied by `resolve_deferred_draws` in `finalize_submit`, which
    /// waits for their builds and binds the real pipelines, so it is empty
    /// between submissions.
    deferred: Box<compile::DeferredDraws>,
    /// Per attachment plane, the recent presented frames a whole-target `Clear` reached it in.
    ///
    /// Read by `skip_pending_draw`: a draw may be left out while its build is
    /// in flight only when what it depends on was cleared in this frame and
    /// the one before. Advanced at `begin_frame` unless the previous submit
    /// was a mid-frame flush, whose frame goes on.
    cleared_targets: ClearHistory,
    /// Encoder-thread mirror of the programmable VS constant array.
    ///
    /// Kept in sync with `ShaderBindings::vs_constants` (API thread) via
    /// `EncoderOpcode::SetVsConstRange` delta ops. As many rows as the
    /// device's vertex float constant file: 256, or 8192 on a software or
    /// mixed device. Lifetime spans the encoder thread; persists across
    /// frames just like the API mirror.
    vs_constants_mirror: Box<[[f32; 4]]>,
    ps_constants_mirror: Box<[[f32; 4]; CONSTANT_ROWS]>,
    /// High-watermark of populated rows in each mirror.
    ///
    /// Mirrors `ShaderBindings::{vs,ps}_constants_populated_rows`. Used
    /// when a shader binds with `uses_rel_const` to bind the full
    /// populated prefix.
    vs_constants_populated_rows: u16,
    ps_constants_populated_rows: u16,
    /// Per-pass cache for the programmable VS const slice.
    ///
    /// Bumped into the current frame's `ScratchArena`. `emit_draw` reuses
    /// the cached slice across consecutive draws when the encoder-side
    /// mirror hasn't been touched by a `SetVsConstRange` op and the bound
    /// shader's `rows_to_bind` is unchanged. Cleared at `begin_frame`
    /// because the pointee lives in the previous frame's arena (about to
    /// drop). The cache is also invalidated whenever a delta op is applied
    /// (mirror content changed) or `rows_to_bind` changes.
    vs_const_scratch_cache: Option<(ScratchSlice, u16)>,
    ps_const_scratch_cache: Option<(ScratchSlice, u16)>,
    /// Encoder-thread mirror of the FF VS const buffer.
    ///
    /// Kept in sync with `FfState`-derived section deltas via
    /// `EncoderOpcode::SetFfVsConstRange`. Parallel to `vs_constants_mirror`
    /// (programmable). No populated-rows watermark needed — every FF draw
    /// carries `max_row + 1` via `VsSource::FixedFunction.max_row`.
    ff_vs_constants_mirror: Box<[[f32; 4]; CONSTANT_ROWS]>,
    /// Per-pass cache for the FF VS const slice bumped into the current frame's `ScratchArena`.
    ///
    /// Mirrors `vs_const_scratch_cache` semantics: cleared at
    /// `begin_frame` AND on every `apply_ff_vs_const_range` (delta op
    /// changes the mirror → stale cache). Distinct slices per "mirror
    /// epoch" between deltas guarantee the per-draw isolation invariant
    /// Metal's submit-time setVertexBytes copy depends on.
    ff_vs_const_scratch_cache: Option<(ScratchSlice, u16)>,
    /// Failed replay storage remains live through cleanup of all native snapshot users.
    ///
    /// Last field so cached snapshot tokens and deferred draws drop before their arenas.
    failed_replay: Option<Box<mtld3d_core::encoder_packet::ReplayPacket>>,
}

/// Shared body for `apply_{vs,ps}_const_range`.
///
/// Reads `rows × 16` bytes from `data` and writes them into
/// `mirror[start_row..]`. Out-of-range inputs are clamped (the API thread
/// should have clamped already; this is a defence-in-depth check). `tag`
/// is logged on the rare clamp path to make a bug observable without
/// spamming.
fn apply_const_range_into(
    mirror: &mut [[f32; 4]],
    start_row: u16,
    rows: u16,
    data: ScratchSlice,
    tag: &'static str,
) {
    if rows == 0 {
        return;
    }
    let start = usize::from(start_row);
    if start >= mirror.len() {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET, "{tag}: start_row {start} out of range");
        return;
    }
    let end = (start + usize::from(rows)).min(mirror.len());
    let need_bytes = (end - start) * core::mem::size_of::<[f32; 4]>();
    let bytes = data.as_slice();
    if bytes.len() < need_bytes {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "{tag}: data {} < need {need_bytes}",
            bytes.len()
        );
        return;
    }
    // SAFETY: `start < mirror.len()` per the early-return above; offset
    // stays inside the mirror's allocation.
    let dst_row = unsafe { mirror.as_mut_ptr().add(start) };
    // SAFETY: `bytes.len() >= need_bytes` was just bounds-checked.
    // `dst_row` points at `mirror[start]`, covering exactly `need_bytes`
    // contiguous bytes of `[f32; 4]` rows up to `end`. POD bytewise copy.
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_row.cast::<u8>(), need_bytes);
    }
}

/// Cache key for the per-format-combo clear-quad pipeline.
///
/// Used by `emit_clear_quad_depth_stencil_inner` / `emit_clear_quad_color_inner`.
/// Includes every format and flag used by the native pipeline cache.
#[derive(Hash, PartialEq, Eq, Clone, Copy)]
struct ClearQuadKey {
    depth_format: PixelFormat,
    color_format: PixelFormat,
    flags: ClearQuadFlags,
    /// Render targets 1..3 of the pass, alpha bits cleared (the quad blends nothing).
    extra: mtld3d_core::pipeline_state::ExtraColorAttachments,
    /// Sample count of the pass the quad draws into; Metal requires the match.
    sample_count: u8,
}

/// Where a mid-pass clear quad lands, as the depth and stencil clear chains report it.
///
/// `clear_depth_stencil` compares the two reports to decide whether one quad
/// can serve both planes.
struct ClearQuadTarget {
    viewport: (u32, u32, u32, u32),
    has_color: bool,
    color_format: PixelFormat,
}

impl ClearQuadTarget {
    fn same_as(&self, other: &Self) -> bool {
        self.viewport == other.viewport
            && self.has_color == other.has_color
            && self.color_format == other.color_format
    }
}

/// Cached `MTLBuffer` wrapper for one live VB/IB `PageBox`.
struct BufferGpuState {
    /// `Direct` buffers: the `bytesNoCopy` wrapper over the CPU backing the GPU reads directly.
    ///
    /// `Staged` buffers: `NULL` (the GPU never reads the CPU staging —
    /// see `device_buffer`).
    mtl_buffer: MetalHandle<MTLBufferKind>,
    /// `Staged` buffers only: the persistent `StorageModePrivate` device buffer that draws bind.
    ///
    /// Written by the staging-upload blit. `NULL` for `Direct`, and for a
    /// `Staged` buffer whose warmup create failed (the placeholder shape,
    /// recreated lazily on the buffer's next upload or draw).
    device_buffer: MetalHandle<MTLBufferKind>,
    /// `true` for a non-DYNAMIC buffer on the separate-staging upload path.
    ///
    /// `false` for the zero-copy `Direct` path.
    is_staged: bool,
    backing_ptr: u64,
    length: u64,
    /// Identity of the backing allocation the wrapper was created over.
    ///
    /// A cache hit needs it to match alongside the address: the allocator
    /// can hand a freed backing's address to a later allocation, and the
    /// `bytesNoCopy` wrapper pins the dead allocation's pages, so an
    /// address-only match pairs GPU reads with pages the CPU no longer
    /// writes (issue #76's garbled text). Meaningless for `Staged` (0).
    backing_generation: u64,
    /// Max submit seq this wrapper has been bound into a Draw for.
    ///
    /// Used when the cache entry is evicted to retention.
    last_submit_seq: u64,
}

/// Take the device buffer of a released `Staged` buffer out of the cache.
///
/// Returns the retention entry that destroys it once the GPU has retired
/// `after` and every submission that used it. A `Direct` entry wraps a CPU
/// backing, which reaches the cache only through the retention queue with
/// that backing attached, so it is left where it is.
fn take_released_buffer(
    buffer_cache: &mut FxHashMap<BufferId, BufferGpuState>,
    buffer_id: BufferId,
    after: u64,
) -> Option<PendingResourceRetention> {
    if !buffer_cache.get(&buffer_id)?.is_staged {
        return None;
    }
    let state = buffer_cache.remove(&buffer_id)?;
    Some(PendingResourceRetention {
        kind: DestroyKind::Buffer,
        handle: state.device_buffer.raw(),
        page_box: None,
        staging_arc: None,
        seq: state.last_submit_seq.max(after),
        from_texture: false,
    })
}

/// Every Metal buffer the cache owns: `Direct` wrappers and `Staged` device buffers.
fn cached_buffer_handles(buffer_cache: &FxHashMap<BufferId, BufferGpuState>) -> Vec<u64> {
    buffer_cache
        .values()
        .flat_map(|state| [state.mtl_buffer, state.device_buffer])
        .filter(|handle| !handle.is_null())
        .map(MetalHandle::raw)
        .collect()
}

/// The encoder's shared 16-bit triangle-fan index pattern.
///
/// `convert::fill_fan_pattern_u16` in a PE `PageBox` wrapped as an
/// `MTLBuffer`, grown to the longest fan drawn so far. A grown-out pattern
/// goes through `pending_resource_retention` like any other buffer: an
/// earlier draw this frame may still reference it.
struct FanIndexBuffer {
    backing: Option<PageBox>,
    handle: MetalHandle<MTLBufferKind>,
    /// Triangles the pattern currently covers.
    triangles: u32,
}

impl FanIndexBuffer {
    const EMPTY: Self = Self {
        backing: None,
        handle: MetalHandle::NULL,
        triangles: 0,
    };
}

/// Backing held until its Metal wrapper and GPU users have retired.
enum RetainedPages {
    Page(PageBox),
    GuestLease(GuestOwnedPage),
    /// Length of a backing freed at its buffer's release.
    ///
    /// Holds no memory. It keeps the length counted toward the retention cap
    /// for as long as the entry holds the buffer's device buffer.
    Freed(usize),
    /// Pages under the entry's wrapper that only the PE side keeps.
    ///
    /// It may free them once a submission that waits for the GPU returns,
    /// which drains (`readback_device_buffer`), or hand them over in an entry
    /// of their own that a later and smaller drain takes. The drain therefore
    /// destroys the wrapper itself, however much else it has to destroy, and
    /// before any pages.
    Caller,
}

impl RetainedPages {
    const fn len(&self) -> usize {
        match self {
            Self::Page(page) => page.len(),
            Self::GuestLease(page) => page.len(),
            Self::Freed(len) => *len,
            Self::Caller => 0,
        }
    }
}

/// One deferred Metal-handle retention entry owned by the encoder thread.
///
/// On drain: `destroy_resources_bulk(kind, &[handle])` if `handle != 0`,
/// then drop `page_box` if present. Producers:
///
/// 1. API-thread VB/IB Lock-rename (`intake_vbib_retention`):
///    `Buffer` + handle + `page_box`.
/// 2. Encoder-side VB/IB mid-frame cache swap
///    (`ensure_vbib_mtl_buffer`): `Buffer` + handle, `page_box = Caller`.
///    The new backing is live in the replacement cache entry; the old one
///    comes behind this one in an entry of its own (1.), which the same
///    drain takes. When a `Lock` was open at the rename, that entry comes
///    with the last `Unlock` or the release instead, maybe frames later.
/// 3. Encoder-side texture-staging wrapper retirement
///    (`park_staging_wrapper`), at a mid-frame backing swap in
///    `get_or_create_staging_buffer` and at the emitted upload that read
///    it: `Buffer` + handle, `page_box = None`, the slot's keepalive in
///    `staging_arc`.
/// 4. Visibility-buffer free-list trim (the intake path, via
///    `VisibilityQueryState::intake_completed`, and buffer growth, via
///    `VisibilityQueryState::install_grown_buffer`): `Buffer` +
///    handle + `page_box`, `seq = release_seq` of the evicted buffer.
///    `newBufferWithBytesNoCopy:` over the evicted `PageBox`; drain must
///    destroy the wrapper before the backing drops.
/// 5. Texture upload transients (`repack_blit_source_padded`,
///    `stage_color_rows`, the depth planes of a depth upload): `Buffer` +
///    handle + `page_box`, which goes back to the allocator.
/// 6. `destroy_cached_texture` (refcount → 0): `Texture` + the cached
///    `MTLTexture` handle, plus `Buffer` entries for each mip staging
///    wrapper. Both kinds get queued together so any `BlitCommand`
///    pushed earlier in this frame referencing them outlives this
///    frame's submit. Destroying these synchronously races against
///    the in-flight blit replay, where Metal can recycle the freed
///    address as the wrong type.
/// 7. `fan_index_buffer` growth: `Buffer` + the grown-out pattern's
///    handle + `page_box`, `seq = current_submit_seq`, since a draw
///    earlier this frame may still bind it.
/// 8. `readback_device_buffer` destination wrapper: `Buffer` + handle,
///    `page_box = Caller`. The PE pages under it belong to whoever asked for
///    the read. `queue_color_readback` destination wrapper: `Buffer` +
///    handle, the leased PE pages in `staging_arc`.
/// 9. `warmup_buffer` collision: `Buffer` + the orphaned handle, `Caller`
///    when it wraps the buffer's CPU backing.
/// 10. The `Private` device buffer of a `Staged` VB/IB, at its release
///     (`take_released_buffer`) or when an upload overlaps a draw
///     (`apply_stage_upload`): `Buffer` + handle, over no CPU pages.
struct PendingResourceRetention {
    kind: DestroyKind,
    handle: u64,
    /// Page-backed resources or an ownership-only retired guest allocation.
    ///
    /// VB/IB rename, visibility eviction, padded-blit transient. Released at
    /// drain time, after the wrapping `MTLBuffer` is destroyed. A wrapper
    /// over CPU pages that neither this field nor `staging_arc` keeps is
    /// marked [`RetainedPages::Caller`].
    page_box: Option<RetainedPages>,
    /// Shared `Arc<PageBox>` keepalive used by texture-staging and colour read-back entries.
    ///
    /// The PE-side staging is `Vec<Arc<PageBox>>` on `TextureInner` —
    /// `texture_release` drops the original Arc synchronously on the
    /// API thread, so the staging `MTLBuffer` cache slot must hold its
    /// own clone to outlive that drop. This field carries that clone
    /// from `MipStagingBuffer.keepalive` into the retention queue when
    /// the slot is parked.
    staging_arc: Option<Arc<PageBox>>,
    seq: u64,
    /// `true` when the entry comes from the texture lifecycle.
    ///
    /// The sites are `MTLTexture` destroy, mip-staging `MTLBuffer`
    /// wrapper destroy on rename, padded-blit transient wrapper, and the
    /// single-slice view a scaling blit out of a cube face binds. At
    /// drain time the destroy is attributed to the textures `destroys`
    /// row instead of VB/IB. Default `false` covers VB/IB rename/intake
    /// and visibility-pool eviction — those stay on the VB/IB row.
    from_texture: bool,
}

/// Everything a replay of one `Staged` VB/IB upload needs.
///
/// The payload of a `pending_stage_uploads` entry. Both the transient
/// `bytesNoCopy` wrapper and the PE-heap snapshot it wraps stay alive
/// until the GPU acknowledges the copy, so a replay is one more
/// buffer-to-buffer blit from the same source: the buffer's persistent CPU
/// staging may have moved on since, and the bytes this upload owed are the
/// ones in `page_box`. Freed the other way round (wrapper destroyed, then
/// backing dropped) because Metal holds a raw pointer into the box.
struct StagedUploadRetry {
    buffer_id: BufferId,
    transient: MetalHandle<MTLBufferKind>,
    page_box: GuestOwnedPage,
    dst_offset: u32,
    size: u32,
}

/// Out-parameter for `drain_retention_and_wait`.
///
/// Holds the `PageBox`/`Arc<PageBox>` backings of every drained
/// `PendingResourceRetention` entry so they outlive the caller's
/// `destroy_resources_bulk` calls. Order matters at drop time: the
/// wrapping `MTLBuffer` (created via `bytesNoCopy`) must be released
/// by Metal before its backing memory drops, or the buffer holds a
/// dangling pointer.
#[derive(Default)]
struct HeldBackings {
    pageboxes: Vec<RetainedPages>,
    staging_arcs: Vec<Arc<PageBox>>,
    staging_reads: Vec<PageBoxRead>,
}

/// Intersect a D3D9 `RECT` `(x1, y1, x2, y2)` with the viewport `(x, y, w, h)`.
///
/// The rect is half-open, top-left origin. Returns the overlap as
/// `(x, y, w, h)`, or `None` if the rect is inverted/degenerate or the
/// overlap is empty. Used by `clear_color_rects` to turn each `Clear`
/// pRect into a clip-to-viewport scissor region.
fn clip_rect_to_viewport(
    rect: (i32, i32, i32, i32),
    vp: (u32, u32, u32, u32),
) -> Option<(u32, u32, u32, u32)> {
    let (rx1, ry1, rx2, ry2) = rect;
    if rx2 <= rx1 || ry2 <= ry1 {
        return None;
    }
    let (vx, vy, vw, vh) = vp;
    let vx2 = vx.saturating_add(vw);
    let vy2 = vy.saturating_add(vh);
    let x1 = rx1.max(0).cast_unsigned().max(vx);
    let y1 = ry1.max(0).cast_unsigned().max(vy);
    let x2 = rx2.max(0).cast_unsigned().min(vx2);
    let y2 = ry2.max(0).cast_unsigned().min(vy2);
    if x2 <= x1 || y2 <= y1 {
        return None;
    }
    Some((x1, y1, x2 - x1, y2 - y1))
}

impl FrameEncoder {
    fn new(
        gpu_caps: GpuCaps,
        config: Arc<Mtld3dConfig>,
        cache_path: Option<PathBuf>,
        clock: Arc<mtld3d_shared::clock_calibration::ClockCalibration>,
        context: &crate::encoder_service::EncoderContext,
        submit: impl SubmitSpawner,
    ) -> std::io::Result<Self> {
        let device = context
            .device_handle
            .into_retained()
            .ok_or_else(|| std::io::Error::other("encoder: missing Metal device"))?;
        // The rename pool's share of GPU memory, read once for the device.
        let working_set = device.recommendedMaxWorkingSetSize();
        let version_budget = VersionBudget::from_working_set(working_set);
        info!(
            target: LOG_TARGET,
            "texture versions: rename pool cap {} MiB, gives spares back past {} MiB \
             allocated, of a {} MiB recommended working set",
            version_budget.spare_cap() >> 20,
            version_budget.pressure_above() >> 20,
            working_set >> 20,
        );
        // Spawn the dedicated submit thread. It invokes the native backend
        // for `Async` frames so the command walk and presentation
        // overlaps the encoder's next build. The work channel is cap-1 so
        // the encoder can queue at most one packet ahead of an in-progress
        // submit; the return channel is unbounded so the submit thread
        // never blocks handing payloads back.
        let (submit_work_tx, submit_work_rx) = mpsc::sync_channel::<SubmitPacket>(1);
        let (submit_return_tx, submit_return_rx) = mpsc::channel::<ReturnedPayload>();
        // SAFETY: the context retains the record through encoder initialization.
        let record = unsafe { crate::metal::DeviceRecord::borrow(context.record_handle) };
        let submit_record = record.clone();
        let submit_thread = submit.spawn(move || {
            submit_thread_main(submit_record.as_ref(), &submit_work_rx, &submit_return_tx);
        })?;
        let compile_queue = Arc::new(compile::CompileQueue::new());
        let bodies = Arc::new(BodyTable::new());
        let (compile_results_tx, compile_results) = mpsc::channel();
        let compile_threads = compile::spawn_workers(&compile_queue, &bodies, &compile_results_tx);
        drop(compile_results_tx);
        let mut flags = if config.shader_cache_enable && cache_path.is_some() {
            FrameEncoderFlags::empty()
        } else {
            FrameEncoderFlags::CACHE_DISABLED
        };
        if config.shader_async_compile {
            if compile_threads.is_empty() {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "encoder: no compile worker started, shader.asyncCompile off: \
                     every build runs on the encoder thread"
                );
            } else {
                flags.insert(FrameEncoderFlags::ASYNC_COMPILE);
            }
        }
        flags.set(FrameEncoderFlags::CAPTURE_LAYER, capture_layer_loaded());
        // The clock allocation lives as long as this encoder, so its address
        // names the encoder among the live ones.
        let hud = crate::hud_state::HudReporter::new(Arc::as_ptr(&clock) as u64);
        Ok(Self {
            cache_path,
            compile_threads,
            submit_thread: Some(submit_thread),
            pagebox_pool: mtld3d_core::page_box_pool::PageBoxPool::new(
                usize::try_from(config.pagebox_pool_cap_bytes).unwrap_or(usize::MAX),
            ),
            pass_state: {
                // Which pass reads which texture is what keeps a draw into a
                // target feeding kept content from being left out.
                let mut pass_state = PassState::new();
                pass_state.record_pass_reads(flags.contains(FrameEncoderFlags::ASYNC_COMPILE));
                pass_state
            },
            last_bound: LastBoundCache::new(),
            lod_bias_table: sampler_state::LodBiasTableCache::new(),
            crossing_fetch: None,
            vs_bound_constants: SnapshotBytesCache::new(),
            ps_bound_constants: SnapshotBytesCache::new(),
            scratch: ScratchArena::new(),
            frame_blit_commands: Vec::new(),
            flags,
            config,
            payload_pool: Vec::new(),
            submit_work_tx,
            submit_return_rx,
            submit_in_flight: 0,
            submit_payloads_total: 0,
            last_submit_status: 0,
            runtime_failure_ptr: 0,
            clock,
            prev_submit_no_present: false,
            dump_draw: None,
            blit_retention: blit_retention::BlitRetention::default(),
            coherent_seq_ptr: context.coherent_seq_ptr,
            failed_seq_ptr: context.failed_submit_seq_ptr,
            upload_coherent_seq_ptr: context.upload_coherent_seq_ptr,
            pending_stage_uploads: UploadRecoveryQueue::new(),
            pending_texture_uploads: UploadRecoveryQueue::new(),
            retained_bytes_ptr: context.retained_bytes_ptr,
            current_submit_seq: 0,
            backbuffer_width: 0,
            backbuffer_height: 0,
            depth_attachment_desc: (0, 0, mtld3d_shared::mtl::PixelFormat::Depth32Float),
            depth_write_epoch: 0,
            depth_snapshots: FxHashMap::default(),
            depth_stand_in: None,
            stretch_scratch: FxHashMap::default(),
            perf: EncoderPerfState::new(),
            hud_stats: HudFrameStats::default(),
            largest_free_word_ptr: context.largest_free_word_ptr,
            guest_page_bytes_ptr: context.guest_page_bytes_ptr,
            guest_pool_bytes_ptr: context.guest_pool_bytes_ptr,
            hud,
            pass_shader_log_fired: FxHashSet::default(),
            gpu_caps,
            device,
            device_handle: context.device_handle,
            record_handle: context.record_handle,
            // SAFETY: native destruction joins this worker before consuming the
            // device record supplied at startup. A failed creation may be null.
            record,
            texture_clears: crate::metal::TextureClearBatch::new(),
            depth_stencil_cache: FxHashMap::default(),
            depth_stencil_memo: None,
            pipeline_cache: BuildIndex::default(),
            clear_quad_pipeline_cache: FxHashMap::default(),
            blit_pipeline_cache: FxHashMap::default(),
            upload_pipeline_cache: FxHashMap::default(),
            depth_transfer: depth::TransferState::default(),
            upload_pass_commands: Vec::new(),
            dc_write_back_scratch: MetalHandle::NULL,
            dc_write_back_scratch_key: (0, 0, PixelFormat::Bgra8Unorm),
            no_color_pipeline_alt: FxHashMap::default(),
            pipeline_memo: mtld3d_core::pipeline_memo::PipelineMemo::default(),
            program_cache: FxHashMap::default(),
            prog_reads: FxHashMap::default(),
            prog_reads_vpos: FxHashSet::default(),
            prog_link_inputs: FxHashMap::default(),
            prog_link_outputs: FxHashMap::default(),
            lib_cache: FxHashMap::default(),
            libraries: compile::libraries::StageLibraries::default(),
            texture_cache: FxHashMap::default(),
            snapshot_wrappers: FxHashMap::default(),
            texture_versions: TextureVersions::new(version_budget),
            #[cfg(debug_assertions)]
            versioned_handles: FxHashSet::default(),
            sampler_cache: FxHashMap::default(),
            sampler_resolve_memo: core::array::from_fn(|_| None),
            vertex_tex_bindings: core::array::from_fn(|_| VertexTexBinding::default()),
            vertex_lod_table: sampler_state::VertexLodTable::new(),
            buffer_cache: FxHashMap::default(),
            pending_resource_retention: VecDeque::new(),
            destroyer: Destroyer::new(context.retained_bytes_ptr),
            fan_index_buffer: FanIndexBuffer::EMPTY,
            visibility: VisibilityQueryState::new(gpu_caps.visibility_buffer_slots()),
            compile_stats: CompileStats::new(),
            compile_queue,
            bodies,
            compile_results,
            pending_libs: FxHashMap::default(),
            pending_pipelines: FxHashMap::default(),
            compile_in_flight: FxHashMap::default(),
            deferred: Box::new(compile::DeferredDraws::new()),
            compile_tickets: TicketSource::new(),
            cleared_targets: ClearHistory::new(),
            vs_constants_mirror: vec![[0.0; 4]; usize::from(context.vertex_float_rows)]
                .into_boxed_slice(),
            ps_constants_mirror: Box::new([[0.0; 4]; CONSTANT_ROWS]),
            vs_constants_populated_rows: 0,
            ps_constants_populated_rows: 0,
            vs_const_scratch_cache: None,
            ps_const_scratch_cache: None,
            ff_vs_constants_mirror: Box::new([[0.0; 4]; CONSTANT_ROWS]),
            ff_vs_const_scratch_cache: None,
            failed_replay: None,
        })
    }

    /// The configuration of the `IDirect3D9` behind this encoder's device.
    #[must_use]
    pub fn config(&self) -> &Mtld3dConfig {
        &self.config
    }

    /// Create textures directly on the encoder's retained Metal device.
    ///
    /// Initialization and each encoder work item supply a bounded autorelease pool.
    /// Each successful slot owns one retain per distinct handle; failed slots are empty.
    fn batch_create_textures(
        &mut self,
        descs: &[TextureCreateDesc],
        views_out: &mut [TextureViews],
    ) -> i32 {
        if descs.is_empty() {
            return 0;
        }
        let Some(record) = &self.record else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "CreateTexturesBatch: no device record for handle {:#x}; the call is dropped",
                self.record_handle,
            );
            return 0xC000_0001_u32.cast_signed();
        };
        if crate::metal::create_textures(
            &self.device,
            record.shared_textures(),
            descs,
            views_out,
            &mut self.texture_clears,
        ) {
            return 0;
        }
        0xC000_0001_u32.cast_signed()
    }

    /// Commit initialization clears before frame submission or replay failure cleanup.
    fn commit_texture_clears(&mut self) {
        let queue = self
            .record
            .as_ref()
            .map_or(MetalHandle::NULL, |record| record.queue());
        drop(
            self.texture_clears
                .commit(queue, crate::metal::TRANSPARENT_BLACK),
        );
    }

    /// Create buffers directly on the encoder's retained Metal device.
    ///
    /// Initialization and each encoder work item supply a bounded autorelease pool.
    fn batch_create_buffers(
        &self,
        descs: &[BufferCreateDesc],
        handles_out: &mut [MetalHandle<MTLBufferKind>],
    ) -> i32 {
        if crate::metal::create_buffers(&self.device, descs, handles_out) {
            return 0;
        }
        0xC000_0001_u32.cast_signed()
    }

    /// Build a backend texture descriptor from its borrowed creation fields.
    ///
    /// The single source for both the load-phase warmup batch
    /// (`drain_texture_warmups`) and the one-off lazy fallback
    /// (`get_or_create_texture`), so both emit byte-identical descriptors.
    fn texture_desc_from_view(&self, info: &TextureView<'_>) -> TextureCreateDesc {
        // Every texture created here is `Private`. Nothing CPU-writes a
        // texture directly: render targets are GPU output, and all uploads
        // (including the A4R4G4B4 / R5G6B5 / A1R5G5B5 → BGRA8 expansion path)
        // go through `copyFromBuffer:toTexture:` blits, whose destination can
        // be Private. There is deliberately no CPU-timeline `replaceRegion`
        // path — it would race a texture sampled by an in-flight frame — so no
        // texture needs a CPU-writable mode. Only the staging *buffers* (blit
        // sources) are `Shared`.
        let storage_mode = StorageMode::Private;
        // Uploads that cannot ride a blit copy (an R8G8B8 source widened
        // to BGRA8, or a mip whose row pitch is under the linear
        // texture alignment) are written by a render pass, which needs the
        // destination to be an attachment. The predicate is a superset of
        // what the upload path selects per upload, so an upload never finds a
        // texture without the usage.
        let mut usage_flags = info.usage_flags();
        // Read from the application's own usage, before the OR below: that
        // one marks a texture whose upload needs an attachment, and an upload
        // defines the pixels it writes. A depth texture carries the bit too. A
        // shared texture keeps what the runtime that created it drew there.
        let mut flags = info.create_flags();
        flags.set(
            TextureCreateFlags::CLEAR_ON_CREATE,
            usage_flags.contains(TextureUsage::RENDER_TARGET)
                && !flags.contains(TextureCreateFlags::SHARED),
        );
        if mtld3d_core::upload_pass::needs_render_target(
            info.d3d_format(),
            info.pixel_format(),
            info.width(),
            info.levels(),
            self.gpu_caps.min_linear_texture_align,
        ) {
            usage_flags |= TextureUsage::RENDER_TARGET;
        }
        TextureCreateDesc {
            tex_id: info.texture_id().raw(),
            width: info.width(),
            height: info.height(),
            depth: info.depth(),
            levels: info.levels(),
            pixel_format: info.pixel_format(),
            storage_mode,
            flags,
            swizzle_r: info.swizzle()[0],
            swizzle_g: info.swizzle()[1],
            swizzle_b: info.swizzle()[2],
            swizzle_a: info.swizzle()[3],
            usage_flags,
        }
    }

    /// Create a buffer from its borrowed declaration before its first use.
    ///
    /// A failed staged create keeps a placeholder so later uploads preserve the buffer model.
    fn warmup_buffer_record(
        &mut self,
        warmup: &mtld3d_core::encoder_packet::metadata::BufferWarmupRecord,
    ) -> Result<(), WireError> {
        let mode = match warmup.map_mode {
            value if value == BufferMapMode::Direct as u32 => BufferMapMode::Direct,
            value if value == BufferMapMode::Staged as u32 => BufferMapMode::Staged,
            _ => return Err(WireError::InvalidValue),
        };
        let staged = matches!(mode, BufferMapMode::Staged);
        let desc = BufferCreateDesc {
            backing_ptr: if staged { 0 } else { warmup.backing_ptr },
            length: warmup.backing_len,
            id: warmup.buffer_id,
            storage_mode: StorageMode::Shared,
            kind: if staged {
                BufferKind::VbIbDevice
            } else {
                BufferKind::VbIb
            },
        };
        let mut handles = [MetalHandle::<MTLBufferKind>::NULL];
        let status = self.batch_create_buffers(std::slice::from_ref(&desc), &mut handles);
        if status != 0 {
            error!(target: LOG_TARGET, "warmup_buffer: CreateBuffersBatch status={status:#x}");
        }
        let [handle] = handles;
        let current_seq = self.current_submit_seq;
        if handle.is_null() {
            error!(
                target: LOG_TARGET,
                "warmup_buffer: CreateBuffer failed \
                 (id={:#x}, len={}, staged={staged})",
                warmup.buffer_id,
                warmup.backing_len,
            );
            if staged {
                // Keep the staged identity alive: the device buffer is
                // recreated lazily on the buffer's next touch. Occupied
                // is unreachable (ids are minted once and warmups are
                // pushed once per Create), and there is no handle to
                // orphan here anyway.
                if let Entry::Vacant(v) = self
                    .buffer_cache
                    .entry(BufferId::from_raw(warmup.buffer_id))
                {
                    v.insert(BufferGpuState {
                        mtl_buffer: MetalHandle::NULL,
                        device_buffer: MetalHandle::NULL,
                        is_staged: true,
                        backing_ptr: 0,
                        length: warmup.backing_len,
                        backing_generation: 0,
                        last_submit_seq: current_seq,
                    });
                }
            }
            return Ok(());
        }
        match self
            .buffer_cache
            .entry(BufferId::from_raw(warmup.buffer_id))
        {
            Entry::Vacant(v) => {
                v.insert(BufferGpuState {
                    mtl_buffer: if staged { MetalHandle::NULL } else { handle },
                    device_buffer: if staged { handle } else { MetalHandle::NULL },
                    is_staged: staged,
                    backing_ptr: if staged { 0 } else { warmup.backing_ptr },
                    length: warmup.backing_len,
                    backing_generation: if staged { 0 } else { warmup.backing_generation },
                    last_submit_seq: current_seq,
                });
            }
            Entry::Occupied(_) => {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "warmup_buffer: cache collision for buffer_id, queueing orphan handle for retire"
                );
                self.pending_resource_retention
                    .push_back(PendingResourceRetention {
                        kind: DestroyKind::Buffer,
                        handle: handle.raw(),
                        page_box: (!staged).then_some(RetainedPages::Caller),
                        staging_arc: None,
                        seq: current_seq,
                        from_texture: false,
                    });
            }
        }
        Ok(())
    }

    /// Apply one inline `Staged` VB/IB upload in op-stream order.
    ///
    /// The transient `page_box` snapshots the bytes the game wrote between
    /// `Lock` and `Unlock` (taken on the API thread, so a later frame's
    /// writes to the persistent CPU staging can't corrupt the in-flight
    /// copy). We wrap it as a `Shared` `bytesNoCopy` blit source and copy
    /// its range into the buffer's persistent `Private` device buffer via
    /// `frame_blit_commands` (a leading phase, before any draw), then
    /// retire the transient once this frame's submit retires.
    ///
    /// RENAME-AT-OVERLAP: if a draw earlier this frame already read a
    /// region this upload overwrites, writing the upload into the live
    /// device buffer would corrupt that earlier draw (they share one
    /// buffer — and the blit lands frame-head, before every pass). Instead
    /// we allocate a FRESH device buffer,
    /// preserve any bytes the upload leaves untouched, write
    /// the upload there, and rebind it for later draws — the earlier draws
    /// keep the old buffer (per-draw snapshot). These blits land in
    /// the leading phase precisely because the fresh buffer is read by no
    /// earlier draw, so NO render-pass split is needed: the TBDR-correct
    /// equivalent of a `D3DLOCK_DISCARD` buffer rename. Overlaps are rare (measured
    /// ~0.07/frame), so the extra device-buffer churn is negligible and
    /// bounded by the same seq-gated retire as every other VB/IB rename.
    ///
    /// A cache entry whose `device_buffer` is NULL is the failed-warmup
    /// placeholder; the device buffer is recreated here before the upload
    /// is applied, which makes a warmup create failure fully recoverable.
    fn apply_stage_upload(
        &mut self,
        buffer_id: BufferId,
        page_box: GuestOwnedPage,
        dst_offset: u32,
        size: u32,
    ) {
        let _t =
            mtld3d_core::perf::CycleAddTimer::start(self.op_sub_cycles_ptr(OpSub::StageUpload));
        let current_seq = self.current_submit_seq;

        // Resolve the buffer's current device buffer + length, gating its
        // eventual destroy past this frame's upload write.
        let Some((device_handle, length)) = self
            .buffer_cache
            .get_mut(&buffer_id)
            .filter(|s| s.is_staged)
            .map(|s| {
                if current_seq > s.last_submit_seq {
                    s.last_submit_seq = current_seq;
                }
                (s.device_buffer.raw(), s.length)
            })
        else {
            mtld3d_shared::log_once_warn_by!(
                target: LOG_TARGET,
                key: buffer_id.raw(),
                "apply_stage_upload: no cache entry for buffer_id {:#x}, dropping upload",
                buffer_id.raw()
            );
            return;
        };

        // A NULL device buffer is the placeholder `warmup_buffer_record`
        // leaves behind when the warmup create failed: recreate it here so
        // the upload lands. Warmups drain before the op loop, so the first
        // post-failure upload passes through this recreate and nothing is
        // lost once Metal allocates again. Both failure returns above and
        // below sit before `add_retained_bytes`, so the dropped `page_box`
        // never skews the retention cap. This must also stay ahead of the
        // transient create below: returning after it would leak a live
        // transient wrapper.
        let device_handle = if device_handle == 0 {
            let Some(fresh) = self.alloc_fresh_device_buffer(buffer_id, length) else {
                error!(
                    target: LOG_TARGET,
                    "apply_stage_upload: device buffer recreate failed \
                     (id={buffer_id:#x}), dropping upload ({size} bytes at {dst_offset})",
                );
                return;
            };
            if let Some(s) = self.buffer_cache.get_mut(&buffer_id) {
                s.device_buffer = fresh;
            }
            mtld3d_shared::log_once_info_by!(
                target: LOG_TARGET,
                key: buffer_id.raw(),
                "apply_stage_upload: recreated device buffer for buffer_id {:#x} \
                 after a failed warmup create",
                buffer_id.raw()
            );
            fresh.raw()
        } else {
            device_handle
        };

        // Wrap the transient snapshot as a `Shared` `bytesNoCopy` blit
        // source.
        let desc = BufferCreateDesc {
            backing_ptr: page_box.as_ptr() as u64,
            length: page_box.len() as u64,
            id: buffer_id.raw(),
            storage_mode: StorageMode::Shared,
            kind: BufferKind::VbIb,
        };
        let mut transient = MetalHandle::<MTLBufferKind>::NULL;
        let status = self.batch_create_buffers(
            core::slice::from_ref(&desc),
            core::slice::from_mut(&mut transient),
        );
        if status != 0 || transient.is_null() {
            error!(
                target: LOG_TARGET,
                "apply_stage_upload: transient CreateBuffer failed (status={status:#x}, len={})",
                page_box.len(),
            );
            return;
        }

        // Does this upload overwrite a region a draw already read this
        // frame? If so, rename rather than corrupt that draw (the blit
        // lands frame-head, before every pass).
        let end = dst_offset.saturating_add(size);
        let overlap = self
            .pass_state
            .drawn_range_overlaps(buffer_id.raw(), dst_offset, end);

        let dst_handle = if overlap {
            if let Some(fresh) = self.alloc_fresh_device_buffer(buffer_id, length) {
                // Preserve the complement unless the upload replaces the
                // entire allocation, including any padded tail. Earlier
                // draws still read the old buffer, so retain it either way.
                if stage_upload_needs_preserve(length, dst_offset, size) {
                    self.frame_blit_commands
                        .push(BlitCommand::copy_buffer_to_buffer(
                            &CopyBufferToBufferInfo {
                                src_buffer: device_handle,
                                dst_buffer: fresh.raw(),
                                src_offset: 0,
                                dst_offset: 0,
                                byte_size: length,
                            },
                        ));
                    #[cfg(perf_tracking)]
                    self.perf.bump_vbib_preserve_gpu(length);
                } else {
                    #[cfg(perf_tracking)]
                    self.perf.bump_vbib_full_upload_skip(length);
                }
                if let Some(s) = self.buffer_cache.get_mut(&buffer_id) {
                    s.device_buffer = fresh;
                }
                self.pending_resource_retention
                    .push_back(PendingResourceRetention {
                        kind: DestroyKind::Buffer,
                        handle: device_handle,
                        page_box: None,
                        staging_arc: None,
                        seq: current_seq,
                        from_texture: false,
                    });
                // The fresh buffer has been read by no draw yet.
                self.pass_state.clear_drawn_range(buffer_id.raw());
                self.perf.bump_vbib_mid_pass_reorder();
                fresh.raw()
            } else {
                #[cfg(perf_tracking)]
                self.perf.bump_vbib_reorder_alloc_failure();
                // Alloc failed — fall back to overwriting the live buffer.
                // One draw may glitch this frame, but dropping the upload
                // would persist stale geometry instead.
                device_handle
            }
        } else {
            device_handle
        };

        // Apply the dirty-range upload to the (possibly fresh) device buffer.
        self.frame_blit_commands
            .push(BlitCommand::copy_buffer_to_buffer(
                &CopyBufferToBufferInfo {
                    src_buffer: transient.raw(),
                    dst_buffer: dst_handle,
                    src_offset: 0,
                    dst_offset: u64::from(dst_offset),
                    byte_size: u64::from(size),
                },
            ));
        self.perf.bump_vbib_staging_upload();

        // Hold the transient wrapper + backing until this frame's submit is
        // *acknowledged*, not merely retired: an aborted command buffer
        // discards the blit above, and the recovery queue is what re-emits
        // it from these same bytes. Account the CPU bytes into the shared
        // retention total like every queued `PageBox`.
        self.perf.bump_vbib_retained_add(page_box.len());
        self.add_retained_bytes(page_box.len());
        self.pending_stage_uploads.push(
            buffer_id.raw(),
            current_seq,
            StagedUploadRetry {
                buffer_id,
                transient,
                page_box,
                dst_offset,
                size,
            },
        );
    }

    /// Re-emit one discarded `Staged` VB/IB upload into this frame's leading blits.
    ///
    /// The transient `MTLBuffer` and its backing are still alive (holding
    /// them is the recovery queue's whole job), so the replay is the same
    /// buffer-to-buffer copy aimed at the buffer's *current* device buffer.
    /// No rename-at-overlap check, because this runs from `begin_frame` after
    /// `PassState::reset_frame`, so no draw of this frame has read the
    /// destination yet.
    ///
    /// Returns `false` when the buffer no longer has a `Staged` device
    /// buffer, which means the game released it and the lost upload has
    /// nowhere left to land. A live entry with a NULL `device_buffer`
    /// (the failed-warmup placeholder) also returns `false`. That state
    /// should be unreachable (a pending upload implies a successful
    /// `apply_stage_upload`, which implies a device buffer nothing nulls
    /// back out), but the placeholder makes it constructible, and a blit
    /// into buffer 0 is the one outcome worth a guard.
    fn reissue_stage_upload(&mut self, retry: &StagedUploadRetry) -> bool {
        let current_seq = self.current_submit_seq;
        let Some(dst_handle) = self
            .buffer_cache
            .get_mut(&retry.buffer_id)
            .filter(|s| s.is_staged && !s.device_buffer.is_null())
            .map(|s| {
                if current_seq > s.last_submit_seq {
                    s.last_submit_seq = current_seq;
                }
                s.device_buffer.raw()
            })
        else {
            return false;
        };
        self.frame_blit_commands
            .push(BlitCommand::copy_buffer_to_buffer(
                &CopyBufferToBufferInfo {
                    src_buffer: retry.transient.raw(),
                    dst_buffer: dst_handle,
                    src_offset: 0,
                    dst_offset: u64::from(retry.dst_offset),
                    byte_size: u64::from(retry.size),
                },
            ));
        self.perf.bump_vbib_staging_upload();
        true
    }

    /// Allocate a fresh `StorageModePrivate` device buffer for a `Staged` VB/IB.
    ///
    /// Backs a rename-at-overlap, and the lazy recreate after a failed
    /// warmup create. Returns `None` on create failure; each caller has its
    /// own fallback (overwrite the live buffer, drop the upload, drop the
    /// draw).
    fn alloc_fresh_device_buffer(
        &self,
        buffer_id: BufferId,
        length: u64,
    ) -> Option<MetalHandle<MTLBufferKind>> {
        let desc = BufferCreateDesc {
            backing_ptr: 0,
            length,
            id: buffer_id.raw(),
            storage_mode: StorageMode::Shared,
            kind: BufferKind::VbIbDevice,
        };
        let mut handle = MetalHandle::<MTLBufferKind>::NULL;
        let status = self.batch_create_buffers(
            core::slice::from_ref(&desc),
            core::slice::from_mut(&mut handle),
        );
        if status != 0 || handle.is_null() {
            error!(
                target: LOG_TARGET,
                "alloc_fresh_device_buffer: CreateBuffer failed (status={status:#x}, len={length})"
            );
            return None;
        }
        Some(handle)
    }

    fn begin_frame(&mut self, owner: &NativeFrame) {
        let frame = owner.view();
        // Every submission resolves its placeholders, so none names a
        // record of an earlier one.
        debug_assert!(
            self.deferred.is_empty(),
            "a deferred draw outlived its submission"
        );
        self.reset_bound_constants();
        self.scratch.clear();
        // Cached const-slice pointers alias the previous frame's
        // arena which is about to be cleared / reused. Drop them so
        // emit_draw re-bumps on the first dirty draw of the new frame.
        self.vs_const_scratch_cache = None;
        self.ps_const_scratch_cache = None;
        // FF VS scratch cache pointed into the previous frame's arena
        // (about to drop). Drop the cached slice; next FF draw re-bumps
        // from the persistent mirror.
        self.ff_vs_const_scratch_cache = None;
        // The library memo names source records by address, and this
        // packet's records may sit where the previous packet's did.
        self.libraries.begin_packet();
        // So does the crossing fetch, which remembers the record it was built from.
        if let Some(fetch) = &mut self.crossing_fetch {
            fetch.forget_source();
        }
        self.frame_blit_commands.clear();
        self.dump_draw = None;
        // A mid-frame flush does not end the D3D9 frame, so its clears still
        // stand for the draws after it.
        if !self.prev_submit_no_present {
            self.cleared_targets.begin_frame(frame.backbuffer_handle());
        }
        self.drain_compile_results();
        self.check_stalled_compiles();
        mtld3d_shared::crumb!("phase:BfRecl");
        self.reclaim_retired_blit_retention();
        self.current_submit_seq = frame.header().submit_seq;
        self.backbuffer_width = frame.header().backbuffer_width;
        self.backbuffer_height = frame.header().backbuffer_height;
        #[cfg(perf_tracking)]
        self.perf.begin_frame(
            frame
                .perf()
                .expect("validated frame PERF payload")
                .expect("PERF frame payload"),
        );
        #[cfg(not(perf_tracking))]
        self.perf
            .begin_frame(&mtld3d_core::perf::FramePerfPayload::new());
        // Drain VB/IB retention entries whose seq has retired on the
        // GPU. Intake of *this* frame's entries is deferred to
        // `intake_vbib_retentions`, called after the op loop in
        // `run_frame` — doing it here would remove a cache entry whose
        // backing a same-frame draw closure still references (via a
        // pre-Lock snapshot), forcing `ensure_vb` to rebuild and
        // re-destroy an MTLBuffer wrapper within one frame.
        mtld3d_shared::crumb!("phase:BfDrain");
        self.drain_retired_resource_retention();
        mtld3d_shared::crumb!("phase:BfVisIn");
        self.intake_visibility();
        mtld3d_shared::crumb!("phase:BfVisRst");
        self.visibility.reset_frame();
        // A span the previous submit cut continues here, against this
        // frame's own slot allocator and buffer.
        self.visibility.resume_open_spans(self.current_submit_seq);
        mtld3d_shared::crumb!("phase:BfPassRst");
        // Keep the seen-rt sets when the previous submit was a mid-frame flush
        // (the D3D9 frame did not end there); `finalize_submit` consumes the
        // flag by the time this reads it.
        let reset = frame_reset(&frame, self.prev_submit_no_present);
        // The default attachment arrives with the frame, not through a
        // `BindDepth` op, so its descriptor is set here; a bind later in the
        // frame replaces both. Without it a RESZ of the implicit surface
        // would measure a descriptor left at zero or by an earlier bind.
        self.set_depth_attachment_desc(
            reset.depth_size.0,
            reset.depth_size.1,
            if reset.depth_has_stencil {
                PixelFormat::Depth32FloatStencil8
            } else {
                PixelFormat::Depth32Float
            },
        );
        self.pass_state.reset_frame(&reset);
        // After `reset_frame`: a replayed upload is a frame-leading blit,
        // and the rename-at-overlap bookkeeping it must not trip on still
        // holds the previous frame's draws until the reset above runs.
        mtld3d_shared::crumb!("phase:BfUpRec");
        self.settle_pending_uploads();
        mtld3d_shared::crumb!("phase:BfDone");
    }

    /// Finalize visibility queries whose Issue(END) frame has retired on the GPU.
    ///
    /// Then release retired buffers back into the pool's free list, and
    /// route the free buffers past its cap to destruction.
    /// Delegates to `VisibilityQueryState::intake_completed` for the
    /// sum + pool release. Called from `begin_frame` each frame, plus
    /// on-demand via the `IntakeVisibility` message when an app polls
    /// `GetData(D3DGETDATA_FLUSH)` between frames.
    pub fn intake_visibility(&mut self) {
        let coherent = if self.coherent_seq_ptr == 0 {
            0
        } else {
            // SAFETY: `coherent_seq_ptr` is a PE-heap `Arc<AtomicU64>` raw
            // pointer kept alive by the device-side `Arc`; nonzero here
            // means the encoder has been wired up and the Arc is still
            // live.
            unsafe { SharedCounter::new(self.coherent_seq_ptr) }.load(Ordering::Acquire)
        };
        for evicted in self.visibility.intake_completed(coherent) {
            self.retain_evicted_visibility_buffer(evicted);
        }
    }

    /// Cross-field adapter for `EncoderPerfState::log_frame_summary`.
    ///
    /// It reaches the pass list (on `self.pass_state`) and the cache
    /// sizes (on `self.*_cache`). Lives on `FrameEncoder` so the
    /// disjoint-field borrow between `&mut self.perf` and
    /// `&self.pass_state` / `&self.*_cache` is obvious to the borrow
    /// checker — splitting via `self.perf.log_frame_summary(self.pass_state…)`
    /// from an outside caller would not compile.
    ///
    /// Emit the per-frame perf summary. Reads the frame's `passes` and
    /// `scratch` from the just-submitted `payload` rather than from
    /// `self`: `finalize_submit` has already swapped the live arena and
    /// taken the passes out of `self` into the payload, so the payload
    /// is where this frame's state now lives. `submit_cycles` /
    /// `drawable_wait` / `status` are settled by the time this runs, and
    /// the payload is recycled only afterwards — reproducing the
    /// pre-split ordering exactly.
    fn log_perf_summary(&mut self, payload: &FramePayload, ctx: &FrameSummaryContext, status: i32) {
        // The once-per-window reads (getrusage, the footprint, the process's
        // malloc, snmalloc's committed bytes, the Metal allocated size, the
        // wrapper walk) run only when the summary is both enabled and about
        // to emit; every other frame passes None.
        let due = perf_enabled() && self.perf.window_due();
        let caches = self.cache_sizes(payload, due.then(|| self.memory_gauges()));
        let cmd_vec_realloc_bytes = self.pass_state.take_cmd_vec_realloc_bytes();
        let task_faults = due.then(|| {
            #[cfg(perf_tracking)]
            self.pagebox_pool.log_diagnostics("encoder");
            crate::handlers::task_faults()
        });
        self.perf.log_frame_summary(
            &caches,
            &payload.passes,
            ctx,
            status,
            cmd_vec_realloc_bytes,
            task_faults,
        );
    }

    /// Cache-length snapshot handed to `EncoderPerfState::log_frame_summary`.
    ///
    /// Walks every cache `HashMap` exactly once; cheap even at debug
    /// log levels because `HashMap::len()` is O(1). The submitted payload owns
    /// this frame's passes and filled scratch arena; the live encoder already
    /// holds the clean state for the next frame. `memory` is the
    /// once-per-window [`Self::memory_gauges`] read, `None` on other frames.
    fn cache_sizes(&self, payload: &FramePayload, memory: Option<MemoryGauges>) -> CacheSizes {
        CacheSizes {
            textures: self.texture_cache.len(),
            pipelines: self.pipeline_cache.len(),
            samplers: self.sampler_cache.len(),
            programs: self.program_cache.len(),
            libs: self.lib_cache.len(),
            bodies: self.bodies.ready_count(),
            depth_states: self.depth_stencil_cache.len(),
            scratch_small_blocks: payload.scratch.small_chunk_count(),
            scratch_oversized_blocks: payload.scratch.oversized_chunk_count(),
            scratch_bytes: payload.scratch.capacity_bytes(),
            cmd_vec_capacity_bytes: PassState::cmd_vec_capacity_bytes(&payload.passes),
            pending_blit_retention_depth: self.blit_retention.queued(),
            pending_resource_retention_depth: self.pending_resource_retention.len()
                + self.destroyer.waiting(),
            pagebox_pool_bytes: self.pagebox_pool.pooled_bytes() as u64,
            memory,
            capture_layer: self.flags.contains(FrameEncoderFlags::CAPTURE_LAYER),
        }
    }

    /// The footprint, the process's `malloc`, our heap, the device's size and the wrappers' bytes.
    ///
    /// Three system queries (the `malloc` one takes every zone's lock),
    /// snmalloc's two atomic loads and a walk of every cached texture's level
    /// slots, so it runs once per summary window, never per frame.
    fn memory_gauges(&self) -> MemoryGauges {
        MemoryGauges {
            process_footprint: crate::handlers::process_footprint(),
            metal_allocated: u64::try_from(self.device.currentAllocatedSize()).unwrap_or(u64::MAX),
            unix_heap: u64::try_from(snmalloc_rs::SnMalloc::memory_stats().current_memory_usage)
                .unwrap_or(u64::MAX),
            malloc_in_use: crate::handlers::malloc_in_use(),
            staging_wrapped: staging_wrapped_bytes(&self.texture_cache),
        }
    }

    /// Acquire a clean [`FramePayload`] to swap this frame's buffers into.
    ///
    /// Reuses a recycled one if available; otherwise allocates a fresh one
    /// until [`SUBMIT_PAYLOAD_CAP`] exist, after which it blocks on the
    /// return channel — the backpressure that bounds render-ahead to ≤1
    /// frame.
    fn acquire_clean_payload(&mut self) -> FramePayload {
        self.drain_returned_payloads();
        if let Some(payload) = self.payload_pool.pop() {
            return payload;
        }
        if self.submit_payloads_total < SUBMIT_PAYLOAD_CAP {
            self.submit_payloads_total += 1;
            return FramePayload::default();
        }
        // At the cap with an empty pool → every payload is in flight. Block
        // until the submit thread hands one back. This wait is the encoder's
        // backpressure stall (the submit thread is the pacing stage, usually
        // GPU/present-bound); time it separately so it isn't billed as
        // encoder CPU.
        mtld3d_shared::crumb!("phase:SubmitBackpr");
        let mut stall_tsc: u64 = 0;
        let returned = {
            let _stall = mtld3d_core::perf::CycleSetTimer::start(&raw mut stall_tsc);
            self.submit_return_rx
                .recv()
                .expect("submit thread alive while frames are in flight")
        };
        self.perf.add_submit_stall_cycles(stall_tsc);
        self.reclaim_returned(returned);
        self.payload_pool
            .pop()
            .expect("reclaim_returned refilled the pool")
    }

    /// Non-blocking reclaim of any payloads the submit thread has finished.
    ///
    /// Recycles their buffers and folds back their status /
    /// drawable-wait. Called at frame head so the command-vec pool is
    /// warm before the op loop, and inside `acquire_clean_payload`.
    fn drain_returned_payloads(&mut self) {
        while let Ok(returned) = self.submit_return_rx.try_recv() {
            self.reclaim_returned(returned);
        }
    }

    /// Fold one returned frame back in.
    ///
    /// Decrement the in-flight count, latch what submission reported for the
    /// next `Async` summary, log on failure, and recycle the payload's
    /// buffers.
    fn reclaim_returned(&mut self, returned: ReturnedPayload) {
        self.submit_in_flight = self.submit_in_flight.saturating_sub(1);
        self.fold_submit_outcome(&returned.outcome, returned.submit_exec_tsc);
        if returned.outcome.status != 0 {
            error!(
                target: LOG_TARGET,
                "encoder: SubmitFrame failed (status={:#x})",
                returned.outcome.status,
            );
        }
        reclaim_payload(self, returned.payload);
    }

    /// Latch submission status and fold its timings into the perf counters.
    ///
    /// Submit durations remain nanoseconds until native calibration is ready.
    #[cfg(perf_tracking)]
    fn fold_submit_outcome(&mut self, outcome: &SubmitOutcome, submit_exec_tsc: u64) {
        self.last_submit_status = outcome.status;
        self.perf
            .add_submit_wait_nanos(outcome.drawable_wait_ns, outcome.present_wait_ns);
        if outcome.snapshot.contains(SnapshotFlags::TAKEN) {
            self.perf.bump_snapshot();
        }
        if outcome.snapshot.contains(SnapshotFlags::SLOT_WAITED) {
            self.perf.bump_slot_wait();
        }
        self.perf
            .fold_submit_timings(&outcome.timings, submit_exec_tsc);
    }

    #[cfg(not(perf_tracking))]
    const fn fold_submit_outcome(&mut self, outcome: &SubmitOutcome, _submit_exec_tsc: u64) {
        self.last_submit_status = outcome.status;
    }

    /// Hand a finalized packet to the submit thread (`Async` mode).
    ///
    /// Blocks only if the cap-1 work channel is full, i.e. a prior
    /// submit is still in progress — the other half of the render-ahead
    /// backpressure.
    fn dispatch_submit(&mut self, packet: SubmitPacket) {
        self.submit_in_flight += 1;
        if self.submit_work_tx.send(packet).is_err() {
            // SAFETY: the device retains its mailbox through encoder shutdown.
            unsafe {
                crate::encoder_service::publish_failure(self.runtime_failure_ptr);
            }
            // The frame never commits; a `Present` waiting for it ends with the signal.
            if let Some(record) = self.record.as_ref() {
                record.present().frame_signal().end();
            }
            self.last_submit_status = mtld3d_types::D3DERR_INVALIDCALL;
            // Submit thread is gone (only possible post-shutdown). Undo the
            // count so a later barrier doesn't wait forever.
            self.submit_in_flight = self.submit_in_flight.saturating_sub(1);
        }
    }

    /// Barrier: block until every in-flight async submit has been issued and its payload returned.
    ///
    /// Recycles each. After this, no `SubmitFrame` runs on the submit
    /// thread and every frame handed to it has committed, so a synchronous
    /// submit / GPU wait / capture / reset can proceed with correct ordering.
    ///
    /// The barrier must not wait on the display: its caller may be the
    /// read-back a parked presenter is holding the frame for. So while it
    /// waits, a submit that would wait for the previous present to commit
    /// copies that present's frame into a slot and commits at once; the
    /// policy is a level, set around the whole wait, since up to two submits
    /// can be in flight behind one barrier.
    fn drain_submit_thread(&mut self) {
        self.drain_returned_payloads();
        if self.submit_in_flight == 0 {
            return;
        }
        self.set_present_wait_policy(PresentWaitPolicy::SnapshotPending);
        while self.submit_in_flight > 0 {
            let returned = self
                .submit_return_rx
                .recv()
                .expect("submit thread alive while frames are in flight");
            self.reclaim_returned(returned);
        }
        self.set_present_wait_policy(PresentWaitPolicy::WaitForCommit);
    }

    /// Tell the queue's presenter how a submit treats a present still waiting for its drawable.
    fn set_present_wait_policy(&self, policy: PresentWaitPolicy) {
        if self.record_handle.is_null() {
            return;
        }
        if let Some(record) = self.record.as_ref() {
            crate::metal::set_wait_policy(record.present(), policy);
        }
    }

    /// Wait until every present queued so far has committed and the last one retired.
    ///
    /// After [`Self::drain_submit_thread`], so no frame is queued meanwhile.
    /// What a `Reset` needs before it replaces the back buffer or the layer
    /// a present may still read, what shutdown needs before it destroys
    /// them, and what the GPU capture needs so the present buffers of the
    /// frames it brackets are inside the trace and no earlier frame's is.
    fn drain_presentation(&self) {
        if self.record_handle.is_null() {
            // Every frame carries the handle, so a null one before the first
            // frame is a device that has queued no present and has nothing to
            // drain. After one, the wait cannot run at all, and what follows
            // it goes ahead of presents still reading the surfaces it
            // replaces.
            if !self.device_handle.is_null() {
                error!(
                    target: LOG_TARGET,
                    "encoder: WaitForPresentIdle skipped, the device has no record handle; a queued present may still be reading the surfaces this drain guards"
                );
            }
            return;
        }
        if let Some(record) = self.record.as_ref() {
            crate::metal::wait_for_present_idle(record);
        } else {
            error!(target: LOG_TARGET, "encoder: WaitForPresentIdle failed, no device record; a queued present may still be reading the surfaces this drain guards");
        }
    }

    /// Tag the current pass with "this draw wants to write color".
    ///
    /// Applied iff `D3DRS_COLORWRITEENABLE != 0`. Forwarded into
    /// `PassState` so Rule H can strip the color attachment from passes
    /// where every draw closed with `mask == 0`. Opens a pass first if
    /// none is live.
    pub fn note_draw_color_write_mask(&mut self, mask: u32) {
        self.pass_state.note_draw_color_write_mask(mask);
    }

    /// Tag the current pass with what the draw about to be emitted does to depth and stencil.
    ///
    /// Forwarded into `PassState`; see
    /// [`PassState::note_draw_depth_stencil`]. Opens a pass first if none is
    /// live.
    pub fn note_draw_depth_stencil(
        &mut self,
        depth_stencil: &DepthStencilSnapshot,
        attach: mtld3d_core::pipeline_state::PipelineAttachFlags,
    ) {
        self.pass_state
            .note_draw_depth_stencil(depth_stencil, attach);
    }

    pub fn emit_command(&mut self, cmd: Command) {
        self.pass_state.emit_command(cmd);
    }

    /// Whether the draw about to be emitted can write nothing and is left out.
    ///
    /// Proxies [`PassState::skip_dead_draw`], filling in the one fact only the
    /// encoder has: whether an occlusion query is open. Asked before the draw
    /// emits anything, so a skipped draw leaves `last_bound` and the pass
    /// list exactly as they were.
    pub fn skip_dead_draw(
        &self,
        rs: &mtld3d_core::pipeline_state::PipelineRsBits,
        depth_stencil: &mtld3d_core::depth_stencil_state::DepthStencilSnapshot,
        ps_color_out_mask: u8,
        attach: mtld3d_core::pipeline_state::PipelineAttachFlags,
    ) -> bool {
        let extra = self.pass_state.extra_color_attachments();
        self.pass_state.skip_dead_draw(&DrawWrites {
            rs,
            extra: &extra,
            ps_color_out_mask,
            depth_stencil,
            attach,
            counting_query: self.visibility.active_count() != 0,
        })
    }

    /// Reserve the frame's next visibility slot.
    ///
    /// The frame has no slot limit: its first buffer comes from the pool or
    /// a fresh allocation, a full buffer below the device's size is replaced
    /// by a larger one, and a full buffer at the device's size is followed by
    /// another after a pass break. `None` only once a buffer the frame needed
    /// could not be allocated, which marks the frame exhausted, so every span
    /// open at that point publishes the permissive answer instead of a
    /// partial count.
    fn allocate_visibility_slot(&mut self) -> Option<u32> {
        if self.visibility.exhausted_this_frame() {
            return None;
        }
        let provided = match self.visibility.buffer_need() {
            BufferNeed::Ready => true,
            BufferNeed::First(slots) => self.provide_visibility_buffer(slots).is_some_and(|buf| {
                self.visibility.install_first_buffer(buf);
                true
            }),
            BufferNeed::Grow(slots) => self.provide_visibility_buffer(slots).is_some_and(|buf| {
                for evicted in self.visibility.install_grown_buffer(buf) {
                    self.retain_evicted_visibility_buffer(evicted);
                }
                true
            }),
            BufferNeed::Spill(slots) => self.provide_visibility_buffer(slots).is_some_and(|buf| {
                self.spill_visibility_buffer(buf);
                true
            }),
        };
        let slot = if provided {
            self.visibility.bump_slot()
        } else {
            None
        };
        if slot.is_none() {
            self.mark_visibility_exhausted();
        }
        slot
    }

    /// Move the frame on to `buf` once its current visibility buffer is full at the device's size.
    ///
    /// The open pass ends, so the passes after it bind `buf`, and every open
    /// span carries on counting in `buf`. A draw-site arm that lands here
    /// emits its Counting mode into the pass that opens next, which resets
    /// the per-draw dedup like any other fresh encoder.
    fn spill_visibility_buffer(&mut self, buf: RetiredVisibilityBuffer) {
        let full = self.visibility.current_buffer_index();
        self.pass_state.break_for_visibility_buffer();
        self.visibility.spill_into(self.current_submit_seq, buf);
        mtld3d_shared::log_once_info!(
            target: LOG_TARGET,
            "visibility queries filled a buffer of {} slots: the frame continues in another \
             buffer after a pass break",
            self.visibility.buffer_slots()
        );
        debug!(
            target: VISIBILITY_LOG_TARGET,
            "visibility buffer {full} of submission {} full at {} slots: continuing in buffer {}",
            self.current_submit_seq,
            self.visibility.buffer_slots(),
            full + 1
        );
    }

    /// Reserve the slot that arms the draw's pass for the occlusion queries counting across it.
    ///
    /// A Metal render encoder starts with visibility counting off, so a pass
    /// opened between `Issue(BEGIN)` and `Issue(END)` counts nothing until a
    /// Counting-mode set lands on it, and every pass split in between (an
    /// `D3DRS_SRGBWRITEENABLE` toggle, a render-target change, a `Clear`
    /// under a counting pass) opens one. This is the draw-site arm, so the
    /// synthetic quad a `Clear` emits into a fresh pass stays outside the
    /// count while every game draw after it is inside it. `None` when no
    /// query is open, when the open pass already counts, or when the frame
    /// is exhausted.
    ///
    /// Asked before the draw's pass opens: a closed pass answers that it
    /// does not count, which is what the pass about to open starts with, so
    /// the answer is the same as after. A full buffer then ends the open
    /// pass here, before the draw opens its own in the next buffer, rather
    /// than after a pass that would carry only the pending clears.
    fn reserve_draw_visibility_slot(&mut self) -> Option<u32> {
        if self.visibility.active_count() == 0
            || self.pass_state.current_pass_has_counting_visibility()
        {
            return None;
        }
        self.allocate_visibility_slot()
    }

    /// Arm a visibility query.
    ///
    /// Captures the current frame's `submit_seq` as BEGIN and emits a
    /// Counting-mode command onto the current pass. The slot comes from the
    /// frame's current visibility buffer, which the allocation provides,
    /// grows or follows with another.
    pub fn begin_visibility_query(&mut self, core: &Arc<VisibilityQueryCore>, generation: u64) {
        let slot = self.allocate_visibility_slot();
        // Without a slot the frame is exhausted and the span starts at its
        // high-water mark, so a frame boundary cuts an empty segment rather
        // than one over the slots other spans counted into.
        core.begin_recorded(
            generation,
            self.current_submit_seq,
            slot.unwrap_or_else(|| self.visibility.next_slot()),
            self.pass_state.current_color_logical_size(),
            self.pass_state.current_color_size(),
            self.visibility.draws_seen(),
        );
        self.visibility.push_active(core);
        let Some(slot) = slot else {
            // Nothing to count into. `begin` above cleared the flag for the
            // fresh span, so mark it after rather than before.
            core.mark_uncounted();
            return;
        };
        let cmd =
            Command::set_visibility_result_mode(VisibilityResultMode::Counting, slot * SLOT_BYTES);
        // `emit_command` opens a fresh Metal pass when the prior one was
        // closed — e.g. a `SetRenderTarget` immediately before `Issue(BEGIN)`,
        // which closes the pass so the visibility mode is the first command of
        // a new encoder. Like the clear-quad paths, reset the per-draw
        // `last_bound` dedup across that encoder boundary so the following draw
        // re-emits its pipeline + bindings: the fresh encoder starts with none,
        // and `emit_draw`'s own reset would no-op here since this call already
        // opened the pass (a draw with no pipeline bound faults in Metal).
        let passes_before = self.pass_state.passes().len();
        self.pass_state.emit_command(cmd);
        self.reset_last_bound_if_pass_opened(passes_before);
    }

    /// Close a visibility query.
    ///
    /// Bumps to a fresh slot so summation sees a half-open `[begin, end)`
    /// range, transitions the Metal encoder to Disabled (or re-arms to
    /// Counting if other queries are still active), and queues the closing
    /// segment so the total is published once the GPU has retired this
    /// frame. The span's start is read after the slot is reserved: a full
    /// buffer moves every open span, this one included, to slot 0 of the
    /// next. With no slot the span closes empty and answers from the
    /// uncounted flag instead of the sum.
    pub fn end_visibility_query(&mut self, core: Arc<VisibilityQueryCore>, generation: u64) {
        let submit_seq = self.current_submit_seq;
        let slot = self.allocate_visibility_slot();
        let begin = core.offset_begin();
        core.end_recorded(generation, submit_seq, self.visibility.draws_seen());
        self.visibility.remove_active(&core);
        if let Some(slot) = slot {
            let mode = if self.visibility.active_count() == 0 {
                VisibilityResultMode::Disabled
            } else {
                VisibilityResultMode::Counting
            };
            let cmd = Command::set_visibility_result_mode(mode, slot * SLOT_BYTES);
            // Symmetric with `begin_visibility_query`: if this mode-set opens a
            // fresh pass, reset `last_bound` so any later draw in the frame
            // re-emits its bindings across the encoder boundary.
            let passes_before = self.pass_state.passes().len();
            self.pass_state.emit_command(cmd);
            self.reset_last_bound_if_pass_opened(passes_before);
        } else {
            core.mark_uncounted();
        }
        // An unallocated end closes an empty span, which sums to zero
        // without reading a buffer; the flag above is what decides whether
        // that zero or the permissive answer is published.
        self.visibility
            .push_pending(submit_seq, core, (begin, slot.unwrap_or(begin)), true);
    }

    /// A visibility buffer of at least `slots`, from the pool or freshly allocated.
    ///
    /// `None` when neither the page allocation nor the `MTLBuffer` that wraps
    /// it can be made; the caller marks the frame exhausted.
    fn provide_visibility_buffer(&mut self, slots: u32) -> Option<RetiredVisibilityBuffer> {
        // Pool-acquired buffer first — reuses a PageBox + Metal wrapper.
        if let Some(reused) = self.visibility.try_acquire_reusable(slots) {
            return Some(reused);
        }
        let Some(mut backing) = PageBox::try_new_zeroed((slots * SLOT_BYTES) as usize) else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "visibility buffer of {slots} slots: page allocation failed → the queries open \
                 now and begun later this frame report u32::MAX if they drew"
            );
            return None;
        };
        let backing_ptr = backing.as_mut_ptr() as u64;
        let length = backing.len() as u64;
        let desc = BufferCreateDesc {
            backing_ptr,
            length,
            id: 0,
            storage_mode: StorageMode::Shared,
            kind: BufferKind::Visibility,
        };
        let mut handle = MetalHandle::<MTLBufferKind>::NULL;
        let status = self.batch_create_buffers(
            core::slice::from_ref(&desc),
            core::slice::from_mut(&mut handle),
        );
        if status != 0 || handle.is_null() {
            error!(
                target: LOG_TARGET,
                "visibility buffer of {slots} slots: CreateBuffer failed (status={status:#x})"
            );
            return None;
        }
        Some(RetiredVisibilityBuffer::new(backing, handle, 0))
    }

    /// The shared fan index buffer, covering at least `primitive_count` triangles.
    ///
    /// Grows geometrically (capped at the 16-bit pattern's reach) so a scene
    /// of ever-longer fans allocates a logarithmic number of times. Returns
    /// 0 when Metal refuses the allocation.
    pub fn fan_index_buffer(&mut self, primitive_count: u32) -> u64 {
        const FIRST_TRIANGLES: u32 = 256;
        if !self.fan_index_buffer.handle.is_null()
            && self.fan_index_buffer.triangles >= primitive_count
        {
            return self.fan_index_buffer.handle.raw();
        }
        let triangles = primitive_count
            .max(self.fan_index_buffer.triangles.saturating_mul(2))
            .clamp(FIRST_TRIANGLES, FAN_PATTERN_MAX_TRIANGLES);
        let mut backing = PageBox::new_zeroed(fan_pattern_bytes(triangles));
        fill_fan_pattern_u16(backing.as_mut_slice(), triangles);
        let length = backing.len() as u64;
        let desc = BufferCreateDesc {
            backing_ptr: backing.as_mut_ptr() as u64,
            length,
            id: 0,
            storage_mode: StorageMode::Shared,
            kind: BufferKind::VbIb,
        };
        let mut handle = MetalHandle::<MTLBufferKind>::NULL;
        let status = self.batch_create_buffers(
            core::slice::from_ref(&desc),
            core::slice::from_mut(&mut handle),
        );
        if status != 0 || handle.is_null() {
            error!(
                target: LOG_TARGET,
                "fan_index_buffer: CreateBuffer failed (triangles={triangles}, status={status:#x})"
            );
            return 0;
        }
        let grown_out = core::mem::replace(
            &mut self.fan_index_buffer,
            FanIndexBuffer {
                backing: Some(backing),
                handle,
                triangles,
            },
        );
        if !grown_out.handle.is_null() {
            // Every box entering retention is counted here, as the drain
            // subtracts it when it leaves.
            if let Some(backing) = &grown_out.backing {
                self.perf.bump_vbib_retained_add(backing.len());
                self.add_retained_bytes(backing.len());
            }
            self.pending_resource_retention
                .push_back(PendingResourceRetention {
                    kind: DestroyKind::Buffer,
                    handle: grown_out.handle.raw(),
                    page_box: grown_out.backing.map(RetainedPages::Page),
                    staging_arc: None,
                    seq: self.current_submit_seq,
                    from_texture: false,
                });
        }
        handle.raw()
    }

    fn mark_visibility_exhausted(&mut self) {
        self.visibility.mark_exhausted();
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "visibility buffer allocation failed for this frame: the queries open then or begun \
             later in the frame report u32::MAX if they drew"
        );
    }

    /// Route a visibility buffer the pool let go of through the seq-gated destruction.
    ///
    /// Metal still holds a `bytesNoCopy` pointer into the backing until
    /// `DestroyBuffer` fires, so the wrapper is destroyed before the
    /// `PageBox` drops, once GPU work on its `release_seq` has retired.
    fn retain_evicted_visibility_buffer(&mut self, evicted: RetiredVisibilityBuffer) {
        let (page_box, mtl_buffer, release_seq) = evicted.into_parts();
        mtld3d_shared::log_once_info!(
            target: LOG_TARGET,
            "visibility buffer pool: more free buffers than it keeps, releasing one (seq={release_seq}) \
             through pending_resource_retention so DestroyBuffer fires before the PageBox drops"
        );
        self.perf.bump_vbib_retained_add(page_box.len());
        self.add_retained_bytes(page_box.len());
        self.pending_resource_retention
            .push_back(PendingResourceRetention {
                kind: DestroyKind::Buffer,
                handle: mtl_buffer.raw(),
                page_box: Some(RetainedPages::Page(page_box)),
                staging_arc: None,
                seq: release_seq,
                from_texture: false,
            });
    }

    pub fn end_current_pass(&mut self, caller: &'static str) {
        self.pass_state.end_current_pass(caller);
    }

    /// Index of the currently-open pass within the frame.
    ///
    /// Proxies `PassState::current_pass_index` for the
    /// `mtld3d::d3d9::decal` trace probe in `emit_draw`.
    #[must_use]
    pub const fn current_pass_index(&self) -> usize {
        self.pass_state.current_pass_index()
    }

    /// Metal handle of the currently-bound depth attachment.
    ///
    /// Proxies `PassState::current_depth_texture` for the
    /// `mtld3d::d3d9::caster` trace probe in `emit_draw`.
    /// Record what the depth attachment just bound looks like.
    ///
    /// A snapshot copy of it (see [`Self::depth_snapshot_for_sampling`]) has
    /// to match in size and format, and the encoder's texture cache keeps
    /// only handles.
    pub const fn set_depth_attachment_desc(
        &mut self,
        width: u32,
        height: u32,
        format: mtld3d_shared::mtl::PixelFormat,
    ) {
        self.depth_attachment_desc = (width, height, format);
    }

    /// Note that the bound depth attachment is about to be written.
    ///
    /// Depth-writing draws and depth clears call this; a snapshot taken
    /// before the bump no longer reflects the attachment.
    pub const fn bump_depth_write_epoch(&mut self) {
        self.depth_write_epoch += 1;
    }

    /// Tag the next draw with its frame-dump index; see `dump_draw`.
    pub const fn set_dump_draw(&mut self, index: u32) {
        self.dump_draw = Some(index);
    }

    /// Take the frame-dump index tagged for the draw being emitted, if any.
    pub const fn take_dump_draw(&mut self) -> Option<u32> {
        self.dump_draw.take()
    }

    /// Resolve the bound depth attachment into `dst` (the RESZ hack).
    ///
    /// The magic `SetRenderState(POINTSIZE, 0x7fa05000)` asks for the
    /// current depth-stencil contents in the texture bound at stage 0.
    /// From a single-sampled depth surface that is a full-surface depth
    /// blit queued ahead of the next pass. From a multisampled one it is a
    /// depth transfer that takes sample zero, written by compute and blit
    /// work rather than a render-pass resolve attachment: on some devices a
    /// resolve into a texture an earlier render pass cleared reads back as
    /// that clear. The destination keeps its own contents when no depth
    /// attachment is bound (the resolve is then a no-op, as on hardware).
    pub fn resolve_depth_to_texture(
        &mut self,
        dst: u64,
        dst_w: u32,
        dst_h: u32,
        dst_format: PixelFormat,
    ) {
        let src = self.pass_state.current_depth_texture();
        if src.is_null() || dst == 0 {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "RESZ resolve without a bound depth attachment or destination texture — skipped"
            );
            return;
        }
        let (width, height, source_format) = self.depth_attachment_desc;
        if width != dst_w || height != dst_h {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "RESZ resolve size mismatch: depth {width}x{height} vs destination \
                 {dst_w}x{dst_h} — skipped"
            );
            return;
        }
        let samples = self.pass_state.current_depth_sample_count();
        if samples > 1 {
            mtld3d_shared::log_once_info!(
                target: LOG_TARGET,
                "RESZ resolve: resolving the bound {samples}x multisampled depth attachment \
                 ({width}x{height}) into the stage-0 texture"
            );
            self.queue_depth_transfer(&DepthTransfer {
                source: src,
                source_level: self.pass_state.current_depth_level(),
                source_size: (width, height),
                source_format,
                source_samples: samples,
                // SAFETY: `dst` is a Metal texture handle the encoder's typed
                // cache produced through `.raw()` and checked non-zero above.
                destination: unsafe { MetalHandle::<MTLTextureKind>::new(dst) },
                destination_level: 0,
                destination_size: (dst_w, dst_h),
                destination_format: dst_format,
            });
            return;
        }
        mtld3d_shared::log_once_info!(
            target: LOG_TARGET,
            "RESZ resolve: copying the bound depth attachment ({width}x{height}) into the \
             stage-0 texture"
        );
        self.pass_state.push_leading_blit_after_clears(
            BlitCommand {
                cmd: BlitCommandType::CopyTextureToTexture as u32,
                mip_level: 0,
                src_handle: src.raw(),
                dst_handle: dst,
                src_offset: 0,
                bytes_per_row: 0,
                origin_x: 0,
                origin_y: 0,
                region_w: width,
                region_h: height,
                dst_offset: 0,
                byte_size: 0,
                depth: 1,
                bytes_per_image: 0,
                dst_mip_level: 0,
                dst_slice: 0,
                src_slice: 0,
            },
            "resz",
        );
        // The copy writes the destination's depth with no draw or clear, so a
        // snapshot taken of it for sampling while bound no longer reflects it.
        self.bump_depth_write_epoch();
    }

    /// Carry one whole depth surface into another through a depth transfer.
    ///
    /// Two callers record it, told apart by the source's sample count. The
    /// multisample arm of the depth-to-depth `StretchRect`: D3D9 resolves
    /// the samples on a copy that leaves a multisampled surface, and Metal's
    /// blit encoder refuses a sample-count change outright, so the copy is a
    /// depth transfer (see [`Self::resolve_depth_to_texture`] for why not a
    /// render-pass resolve). Sample zero is the reduction: D3D9 defines no
    /// filter for this and it is what the hardware the copy was written for
    /// delivers. And the depth plane of a pass whose render target 0 and
    /// depth surface are rasterized on different grids, single-sampled at
    /// both ends, into the plane before the pass and back after it. Both
    /// handles address the whole surface, which the caller has established.
    ///
    /// `source_texture` names the texture whose level the source is, when it
    /// is one. Only a span over a level of a sampleable depth texture carries
    /// one into a depth surface handle, the plane, so that transfer notes the
    /// plane as standing in for the level, and every other transfer ends the
    /// stand-in (see [`Self::write_back_depth_stand_in`]).
    pub fn resolve_depth_surface(
        &mut self,
        transfer: &DepthTransfer,
        source_texture: Option<TextureId>,
    ) {
        let (width, height) = transfer.source_size;
        let (to_width, to_height) = transfer.destination_size;
        let queued = self.queue_depth_transfer(transfer);
        self.depth_stand_in = source_texture
            .filter(|_| queued)
            .map(|texture| DepthStandIn {
                write_back: DepthTransfer {
                    source: transfer.destination,
                    source_level: transfer.destination_level,
                    source_size: transfer.destination_size,
                    source_format: transfer.destination_format,
                    source_samples: 1,
                    destination: transfer.source,
                    destination_level: transfer.source_level,
                    destination_size: transfer.source_size,
                    destination_format: transfer.source_format,
                },
                texture,
                epoch: self.depth_write_epoch,
            });
        if transfer.source_samples > 1 {
            if queued {
                mtld3d_shared::log_once_info!(
                    target: LOG_TARGET,
                    "StretchRect: resolving a multisampled {width}x{height} depth surface \
                     into a single-sampled one"
                );
            } else {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "StretchRect: depth resolve skipped (src={:#x}, dst={:#x})",
                    transfer.source.raw(),
                    transfer.destination.raw()
                );
            }
        } else if queued {
            mtld3d_shared::log_once_info!(
                target: LOG_TARGET,
                "depth plane: a pass draws through a render target and a depth surface on \
                 different raster grids; its depth is carried between a {width}x{height} and a \
                 {to_width}x{to_height} texture around it"
            );
        } else {
            // One line per direction and extent pair: the pass draws against a
            // plane that was not filled, or its depth is not carried back.
            let key = (u64::from(width) << 48)
                | (u64::from(height) << 32)
                | (u64::from(to_width) << 16)
                | u64::from(to_height);
            mtld3d_shared::log_once_warn_by!(
                target: LOG_TARGET,
                key: key,
                "depth plane: the {width}x{height} to {to_width}x{to_height} depth transfer was \
                 not queued (src={:#x}, dst={:#x}), so the depth of a pass on another raster \
                 grid is lost",
                transfer.source.raw(),
                transfer.destination.raw()
            );
        }
    }

    /// Copy one depth texture's contents into another (`depth.aliasSameSize`).
    ///
    /// The bind-time carry for engines that expect equal-size depth-stencil
    /// surfaces to share one physical allocation: the destination is about to
    /// be bound as the depth attachment and must open on the source's
    /// contents. Same shape as the RESZ resolve: land a pending clear, close
    /// the pass, queue a full-surface blit ahead of the next one (which
    /// registers the destination as blit-written, so its first-use load stays
    /// `Load`).
    pub fn carry_depth_contents(&mut self, src_id: TextureId, dst_id: TextureId, w: u32, h: u32) {
        let src = self.get_texture_handle_by_id(src_id);
        let dst = self.get_texture_handle_by_id(dst_id);
        if src == 0 || dst == 0 || src == dst {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "depth.aliasSameSize: carry skipped (unresolved handle or identical textures)"
            );
            return;
        }
        mtld3d_shared::log_once_info!(
            target: LOG_TARGET,
            "depth.aliasSameSize: carrying {w}x{h} depth contents across a same-size bind"
        );
        self.pass_state.push_leading_blit_after_clears(
            BlitCommand {
                cmd: BlitCommandType::CopyTextureToTexture as u32,
                mip_level: 0,
                src_handle: src,
                dst_handle: dst,
                src_offset: 0,
                bytes_per_row: 0,
                origin_x: 0,
                origin_y: 0,
                region_w: w,
                region_h: h,
                dst_offset: 0,
                byte_size: 0,
                depth: 1,
                bytes_per_image: 0,
                dst_mip_level: 0,
                dst_slice: 0,
                src_slice: 0,
            },
            "depth-alias",
        );
        // As for the RESZ copy: the destination's depth changed under any
        // snapshot taken of it.
        self.bump_depth_write_epoch();
    }

    /// The texture whose level the bound depth attachment stands in for, if it does.
    ///
    /// `None` unless a span over a level of a sampleable depth texture is
    /// open and its plane is the depth attachment bound now.
    #[inline]
    pub fn depth_stand_in_texture(&self) -> Option<TextureId> {
        let stand_in = self.depth_stand_in.as_ref()?;
        (stand_in.write_back.source.raw() == self.pass_state.current_depth_texture().raw())
            .then_some(stand_in.texture)
    }

    /// Carry the bound plane back into its texture level, ahead of a draw that samples the texture.
    ///
    /// D3D9 has the draw sample the depth written through the level, which
    /// the plane holds while the span is open. The carry is the span's own
    /// closing transfer, queued ahead of the next pass with the plane staying
    /// bound, so it costs a pass break and one transfer. It runs only when
    /// depth was written since the level last matched the plane, so a run of
    /// draws that sample without writing pays it once.
    pub fn write_back_depth_stand_in(&mut self) {
        let Some(mut stand_in) = self.depth_stand_in.take() else {
            return;
        };
        if stand_in.epoch != self.depth_write_epoch {
            if self.queue_depth_transfer(&stand_in.write_back) {
                mtld3d_shared::log_once_info!(
                    target: LOG_TARGET,
                    "depth plane: a draw samples the depth texture whose plane is bound; carrying \
                     the plane back into the texture before such draws"
                );
            } else {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "depth plane: carrying the plane back into the depth texture a draw samples \
                     was not queued → the draw samples the depth from before the span"
                );
            }
            stand_in.epoch = self.depth_write_epoch;
        }
        self.depth_stand_in = Some(stand_in);
    }

    /// A readable copy of the bound depth attachment, for a draw that samples it.
    ///
    /// Metal forbids reading a texture that is an attachment of the running
    /// pass, and Apple GPUs return garbage rather than the depth. D3D9 allows
    /// it (a deferred renderer binds its INTZ scene depth for the depth test
    /// and samples it for position reconstruction in the same draws), with
    /// the values as of the last write or clear. So: land a pending clear,
    /// close the pass, queue a blit that copies the attachment into a scratch
    /// depth texture of the same size and format, and hand that copy out. The
    /// copy stays valid until a depth write, a clear or a copy into a depth texture
    /// (RESZ, a depth transfer, the alias carry) bumps the epoch, so a run
    /// of light-volume draws costs one copy. Returns 0 when no depth attachment is bound or the
    /// scratch texture cannot be created.
    pub fn depth_snapshot_for_sampling(&mut self) -> u64 {
        let src = self.pass_state.current_depth_texture();
        if src.is_null() {
            return 0;
        }
        let (width, height, format) = self.depth_attachment_desc;
        if width == 0 || height == 0 {
            return 0;
        }
        let epoch = self.depth_write_epoch;
        let stale_handle = match self.depth_snapshots.get(&src.raw()) {
            Some(snap) if snap.width == width && snap.height == height && snap.format == format => {
                None
            }
            Some(snap) => Some(snap.handle),
            None => None,
        };
        if let Some(old) = stale_handle {
            // Same source handle, different geometry: the texture behind the
            // handle was recreated. Retire the old copy behind the GPU.
            self.depth_snapshots.remove(&src.raw());
            self.pending_resource_retention
                .push_back(PendingResourceRetention {
                    kind: DestroyKind::Texture,
                    handle: old.raw(),
                    page_box: None,
                    staging_arc: None,
                    seq: self.current_submit_seq,
                    from_texture: false,
                });
        }
        if !self.depth_snapshots.contains_key(&src.raw()) {
            // The generic texture path: a depth format with DEPTH_STENCIL |
            // RENDER_TARGET usage comes back RenderTarget | ShaderRead, which
            // the copy needs on both ends (blit destination, then sampled).
            let desc = TextureCreateDesc {
                tex_id: src.raw(),
                width,
                height,
                depth: 1,
                levels: 1,
                pixel_format: format,
                storage_mode: StorageMode::Private,
                flags: TextureCreateFlags::empty(),
                swizzle_r: mtld3d_shared::mtl::Swizzle::Red,
                swizzle_g: mtld3d_shared::mtl::Swizzle::Green,
                swizzle_b: mtld3d_shared::mtl::Swizzle::Blue,
                swizzle_a: mtld3d_shared::mtl::Swizzle::Alpha,
                usage_flags: TextureUsage::DEPTH_STENCIL | TextureUsage::RENDER_TARGET,
            };
            let mut views = [TextureViews::EMPTY];
            let status = self.batch_create_textures(&[desc], &mut views);
            let handles = [views[0].linear];
            self.retire_texture_views(&views[0], handles[0]);
            if status != 0 || handles[0].is_null() {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "depth snapshot: creating a {width}x{height} {format:?} copy failed \
                     ({status:#x}); the draw samples the live attachment"
                );
                return 0;
            }
            mtld3d_shared::log_once_info!(
                target: LOG_TARGET,
                "depth snapshot: a draw samples the bound depth attachment; copying it \
                 ({width}x{height} {format:?}) before such draws"
            );
            self.depth_snapshots.insert(
                src.raw(),
                DepthSnapshot {
                    handle: handles[0],
                    width,
                    height,
                    format,
                    epoch: epoch.wrapping_sub(1),
                },
            );
        }
        let (dst, needs_copy) = {
            let snap = self
                .depth_snapshots
                .get_mut(&src.raw())
                .expect("inserted above");
            let needs_copy = snap.epoch != epoch;
            snap.epoch = epoch;
            (snap.handle, needs_copy)
        };
        if needs_copy {
            self.pass_state.push_leading_blit_after_clears(
                BlitCommand {
                    cmd: BlitCommandType::CopyTextureToTexture as u32,
                    mip_level: 0,
                    src_handle: src.raw(),
                    dst_handle: dst.raw(),
                    src_offset: 0,
                    bytes_per_row: 0,
                    origin_x: 0,
                    origin_y: 0,
                    region_w: width,
                    region_h: height,
                    dst_offset: 0,
                    byte_size: 0,
                    depth: 1,
                    bytes_per_image: 0,
                    dst_mip_level: 0,
                    dst_slice: 0,
                    src_slice: 0,
                },
                "depth_snapshot",
            );
        }
        dst.raw()
    }

    /// Scratch texture staging a `StretchRect` whose two endpoints are one texture.
    ///
    /// D3D9 reads the whole source region before it writes any of the
    /// destination, so an overlapping or scaled copy inside one texture needs
    /// somewhere to hold the source first. The scratch is kept per source
    /// handle and grown to the largest region ever asked of it, so a game
    /// scrolling the same surface every frame allocates once. `src_handle` is
    /// the copy's one texture, used as the cache key. Returns 0 when
    /// `None` when the texture cannot be created; the caller then drops the copy
    /// and says so. The returned dimensions are the scratch's own, which the
    /// scaled route needs to build its texcoord transform.
    pub fn stretch_scratch_texture(
        &mut self,
        src_handle: u64,
        size: (u32, u32),
        format: PixelFormat,
    ) -> Option<(u64, u32, u32)> {
        let (want_w, want_h) = size;
        if src_handle == 0 || want_w == 0 || want_h == 0 {
            return None;
        }
        let stale = match self.stretch_scratch.get(&src_handle) {
            Some(scratch)
                if scratch.format == format
                    && scratch.width >= want_w
                    && scratch.height >= want_h =>
            {
                return Some((scratch.handle.raw(), scratch.width, scratch.height));
            }
            Some(scratch) => Some((scratch.handle, scratch.width, scratch.height)),
            None => None,
        };
        // Grow rather than shrink: a later call with the earlier geometry then
        // hits the cache instead of trading one allocation for another.
        let (width, height) =
            stale.map_or((want_w, want_h), |(_, w, h)| (w.max(want_w), h.max(want_h)));
        if let Some((old, _, _)) = stale {
            self.stretch_scratch.remove(&src_handle);
            self.pending_resource_retention
                .push_back(PendingResourceRetention {
                    kind: DestroyKind::Texture,
                    handle: old.raw(),
                    page_box: None,
                    staging_arc: None,
                    seq: self.current_submit_seq,
                    from_texture: false,
                });
        }
        // `ShaderRead` comes free with every texture the unix side creates,
        // which is all the scaled route needs: the scratch is a blit
        // destination and then either a blit source or a sampled source.
        let desc = TextureCreateDesc {
            tex_id: src_handle,
            width,
            height,
            depth: 1,
            levels: 1,
            pixel_format: format,
            storage_mode: StorageMode::Private,
            flags: TextureCreateFlags::empty(),
            swizzle_r: Swizzle::Red,
            swizzle_g: Swizzle::Green,
            swizzle_b: Swizzle::Blue,
            swizzle_a: Swizzle::Alpha,
            usage_flags: TextureUsage::empty(),
        };
        let mut views = [TextureViews::EMPTY];
        let status = self.batch_create_textures(&[desc], &mut views);
        let handles = [views[0].linear];
        self.retire_texture_views(&views[0], handles[0]);
        if status != 0 || handles[0].is_null() {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "StretchRect: creating a {width}x{height} {format:?} scratch for a copy inside \
                 one texture failed ({status:#x}); the copy is dropped"
            );
            return None;
        }
        mtld3d_shared::log_once_info!(
            target: LOG_TARGET,
            "StretchRect: copying between two rects of one surface; staging through a \
             {width}x{height} {format:?} scratch"
        );
        self.stretch_scratch.insert(
            src_handle,
            StretchScratch {
                handle: handles[0],
                width,
                height,
                format,
            },
        );
        Some((handles[0].raw(), width, height))
    }

    #[must_use]
    pub const fn current_depth_texture(&self) -> MetalHandle<MTLTextureKind> {
        self.pass_state.current_depth_texture()
    }

    /// Whether the live pass carries the bound depth attachment.
    ///
    /// Proxies [`PassState::pass_binds_depth`] for the draw and clear-quad
    /// paths, which build the pipelines that have to agree with the pass on
    /// whether a depth and a stencil format are declared.
    #[must_use]
    pub const fn pass_binds_depth(&self) -> bool {
        self.pass_state.pass_binds_depth()
    }

    /// Record a caster draw against the currently-bound cascade depth handle.
    ///
    /// Called from `draw.rs::emit_draw`. The `PassState` implementation
    /// self-filters to known-sampleable handles via
    /// `seen_sampleable_depth_textures`.
    pub fn note_caster_draw(&mut self, depth_tex: MetalHandle<MTLTextureKind>) {
        self.pass_state.note_caster_draw(depth_tex);
    }

    /// `true` when `depth_tex` is a live handle bound as a sampleable shadow map this session.
    ///
    /// Proxies `PassState::is_depth_handle_sampleable` for the
    /// `mtld3d::d3d9::caster`/`cascade` trace probes, which classify a draw by
    /// the texture it targets. `current_depth_is_sampleable()` answers a
    /// different question (whether the surface bound right now is a shadow
    /// map) and so reads false for every draw against the scene depth.
    #[must_use]
    pub fn is_depth_handle_sampleable(&self, depth_tex: MetalHandle<MTLTextureKind>) -> bool {
        self.pass_state.is_depth_handle_sampleable(depth_tex)
    }

    /// Queue a `StretchRect` blit to run before the *next* pass.
    ///
    /// Caller must `flush_pending_clears()` and `end_current_pass()` first so
    /// the blit is correctly ordered after a `Clear` still waiting for a pass
    /// and between the just-ended pass's draws and the next pass's draws. If
    /// no further pass opens this frame, `submit` synthesises a trailing
    /// blit-only `PassDescriptor` to drain it.
    pub fn push_stretch_rect_blit(&mut self, blit: BlitCommand) {
        self.pass_state.push_pending_leading_blit(blit);
    }

    /// Materialize any pending clears as a pass on the current attachments.
    ///
    /// A `Clear` issued with no pass open waits for the next pass's load
    /// action; a blit queued in between would otherwise run before it and
    /// either read the pre-clear source or be wiped by the clear.
    pub fn flush_pending_clears(&mut self) {
        self.pass_state.flush_pending_clears();
    }

    /// Bind render target 0, with its subresource, alpha bit and multisample companion.
    pub fn set_color_render_target(&mut self, binding: &ColorRtBinding) {
        #[cfg(debug_assertions)]
        self.assert_unversioned_write(binding.texture.raw(), "render target 0");
        self.pass_state.set_color_render_target_subresource(
            binding.texture,
            &TargetExtent::new(binding.scale, binding.logical_size, binding.size),
            binding.format,
            binding.subresource,
        );
        // Kept in lockstep with the format: the Metal pixel format alone can't
        // distinguish X8R8G8B8 (no alpha) from A8R8G8B8 (both `Bgra8Unorm`).
        self.pass_state.set_color_rt_has_alpha(binding.has_alpha);
        // Likewise in lockstep: the setter above clears the companion, so a
        // single-sampled target can never inherit the previous one's.
        self.pass_state.set_color_msaa(
            binding.msaa_texture,
            binding.msaa_srgb_texture,
            binding.sample_count,
        );
    }

    /// Metal pixel format of the currently bound color RT.
    ///
    /// Read at draw time to key the pipeline cache on RT format so
    /// multiple passes against different formats don't share a pipeline.
    pub const fn current_color_format(&self) -> PixelFormat {
        self.pass_state.current_color_format()
    }

    /// Register a live sRGB twin view so a colour target bound later can attach it.
    pub fn register_srgb_twin(
        &mut self,
        twin: MetalHandle<MTLTextureKind>,
        base: MetalHandle<MTLTextureKind>,
    ) {
        self.pass_state.register_srgb_twin(twin, base);
    }

    /// Park a standalone colour target's textures on the retention queue.
    ///
    /// Called when the surface that owns them finalizes. Each view goes ahead
    /// of the texture it was made from, since it holds a retain on it, and
    /// the sRGB twin's registration is dropped with it so no later binding
    /// can resolve a view whose storage is gone. Every destroy is gated on
    /// the current submit seq, since a pass or blit already encoded this
    /// frame may still name any of the handles.
    pub fn retire_color_target(&mut self, target: &RetiredColorTarget) {
        self.pass_state.unregister_srgb_twin(target.srgb);
        let seq = self.current_submit_seq;
        for handle in [target.srgb, target.base, target.msaa_srgb, target.msaa] {
            if handle.is_null() {
                continue;
            }
            self.pending_resource_retention
                .push_back(PendingResourceRetention {
                    kind: DestroyKind::Texture,
                    handle: handle.raw(),
                    page_box: None,
                    staging_arc: None,
                    seq,
                    from_texture: true,
                });
        }
    }

    /// Park a standalone depth-stencil target's texture on the retention queue.
    ///
    /// Called when the surface that owns it finalizes. The destroy is gated
    /// on the current submit seq, since a pass already encoded this frame may
    /// still attach the handle, and the pass state forgets the handle here so
    /// nothing binds or classifies it once the storage is gone.
    pub fn retire_depth_target(&mut self, depth: MetalHandle<MTLTextureKind>) {
        if depth.is_null() {
            return;
        }
        self.pass_state.retire_depth_texture(depth);
        self.pending_resource_retention
            .push_back(PendingResourceRetention {
                kind: DestroyKind::Texture,
                handle: depth.raw(),
                page_box: None,
                staging_arc: None,
                seq: self.current_submit_seq,
                from_texture: true,
            });
    }

    /// Apply `D3DRS_SRGBWRITEENABLE` as the draw or `Clear` about to run sees it.
    pub fn set_srgb_write_enabled(&mut self, enabled: bool) {
        self.pass_state.set_srgb_write_enabled(enabled);
    }

    /// Whether the bindings let the next draw leave render target 0 out.
    ///
    /// See `PassState::rt0_drop_candidate`. Pure: the draw path asks it before
    /// anything that can end the pass, and applies the answer with
    /// [`Self::set_rt0_dropped`] only right before the pass opens.
    pub const fn rt0_drop_candidate(&self) -> mtld3d_core::passes::Rt0DropCandidate {
        self.pass_state.rt0_drop_candidate()
    }

    /// Decide whether the draw about to open or continue its pass leaves render target 0 out.
    ///
    /// See `PassState::set_rt0_dropped`.
    pub fn set_rt0_dropped(&mut self, drop: bool) {
        self.pass_state.set_rt0_dropped(drop);
    }

    /// Whether the open pass, or the one about to open, leaves render target 0 out.
    pub const fn rt0_dropped(&self) -> bool {
        self.pass_state.rt0_dropped()
    }

    /// Whether render target 0 is a `NULL` target. See `PassState::rt0_is_null_target`.
    pub const fn rt0_is_null_target(&self) -> bool {
        self.pass_state.rt0_is_null_target()
    }

    /// The colour outputs the pixel shader encodes itself under `D3DRS_SRGBWRITEENABLE`.
    ///
    /// See `PassState::shader_srgb_encode_mask`. Read at draw time: zero
    /// while the pass binds sRGB views, where the hardware encodes post-blend
    /// and a shader encode would apply the curve twice, and for every target
    /// of a format without an sRGB twin, which D3D9 writes linear.
    #[must_use]
    pub fn shader_srgb_encode_mask(&self) -> u8 {
        self.pass_state.shader_srgb_encode_mask()
    }

    /// Sample count of the currently bound color RT, 1 when single-sampled.
    ///
    /// Read at draw time into the pipeline key: Metal requires a pipeline's
    /// `rasterSampleCount` to match the pass's attachments.
    pub const fn current_color_sample_count(&self) -> u8 {
        self.pass_state.current_color_sample_count()
    }

    /// Whether the currently bound color RT's D3D format has a real alpha channel.
    ///
    /// Read at draw time into the pipeline snapshot's `COLOR_HAS_ALPHA`
    /// bit so destination-alpha blend factors clamp on alpha-less
    /// targets (X8R8G8B8).
    pub const fn current_color_rt_has_alpha(&self) -> bool {
        self.pass_state.current_color_rt_has_alpha()
    }

    /// Render targets 1..3 as the next pass attaches them, for the pipeline key.
    pub const fn current_extra_color_attachments(
        &self,
    ) -> mtld3d_core::pipeline_state::ExtraColorAttachments {
        self.pass_state.extra_color_attachments()
    }

    /// Bind or unbind render target `slot` (1..=3).
    ///
    /// `binding.logical_size` is the D3D9-reported extent and `binding.scale`
    /// what it is rasterized at, as for render target 0.
    pub fn set_extra_color_render_target(&mut self, slot: usize, binding: Option<ExtraColorSlot>) {
        #[cfg(debug_assertions)]
        if let Some(bound) = &binding {
            self.assert_unversioned_write(bound.texture.raw(), "an extra render target");
        }
        self.pass_state.set_extra_color_render_target(slot, binding);
    }

    /// Render targets 1..3 as a clear-quad pipeline must declare them.
    ///
    /// The quad blends nothing, so the alpha bits are dropped to keep the
    /// pipeline key canonical.
    const fn clear_quad_extra_targets(&self) -> mtld3d_core::pipeline_state::ExtraColorAttachments {
        let mut extra = self.pass_state.extra_color_attachments();
        extra.has_alpha_mask = 0;
        extra
    }

    /// Run `f` once per colour target that is bound but outside the pass, with it bound alone.
    ///
    /// A render target 1..3 sized unlike target 0 is attached to no pass
    /// (the D3D9 rule), yet `Clear` still reaches it. Each such target gets
    /// the single-target clear treatment in turn, with depth unbound for the
    /// scoped pass (a depth attachment smaller than the target would clip
    /// the clear). The device's binding set comes back exactly as it was,
    /// alpha bits and extras included. Never runs when every bound target
    /// matches target 0, so the common multi-target shape costs no pass
    /// break here.
    fn clear_targets_outside_pass(&mut self, mut f: impl FnMut(&mut Self)) {
        let saved = self.pass_state.take_color_attachments();
        let prev_depth = self.pass_state.current_depth_texture();
        let prev_depth_level = self.pass_state.current_depth_level();
        let prev_depth_size = self.pass_state.current_depth_size();
        let prev_depth_sampleable = self.pass_state.current_depth_is_sampleable();
        let prev_depth_has_stencil = self.pass_state.current_depth_has_stencil();
        let prev_depth_sample_count = self.pass_state.current_depth_sample_count();
        let prev_depth_unscaled = self.pass_state.current_depth_unscaled();
        let prev_depth_discard = self.pass_state.current_depth_discard();
        for slot in 1..4usize {
            if saved.extra_matches_rt0(slot) {
                continue;
            }
            let Some(target) = saved.slot(slot) else {
                continue;
            };
            self.pass_state.set_color_render_target_subresource(
                target.texture,
                &TargetExtent::new(target.scale, target.logical_size, target.size),
                target.format,
                (target.subresource & 0xffff, target.subresource >> 16),
            );
            self.pass_state.set_color_rt_has_alpha(target.has_alpha);
            self.pass_state.set_color_msaa(
                target.msaa_texture,
                target.msaa_srgb_texture,
                target.sample_count,
            );
            self.pass_state
                .set_depth_stencil_attachment(MetalHandle::NULL, (0, 0), false, false);
            f(self);
            // A folded clear is still only pending; materialise it while this
            // target is bound alone and depth is off, or the restore below
            // lands it on a pass that attaches the device's depth.
            self.pass_state.flush_pending_clears();
            self.end_current_pass("color_target_clear");
        }
        self.pass_state.set_depth_stencil_attachment_level(
            prev_depth,
            prev_depth_level,
            prev_depth_size,
            prev_depth_sampleable,
            prev_depth_has_stencil,
        );
        // The setter above reset the count, so it travels back with the
        // handle; without it a multisampled depth attachment would come back
        // declared single-sampled and be dropped at the next pass open.
        self.pass_state
            .set_depth_sample_count(prev_depth_sample_count);
        // The unscaled bit was reset with the count and comes back the same
        // way; left cleared, the device's depth surface would read as scaled.
        self.pass_state.set_depth_unscaled(prev_depth_unscaled);
        self.pass_state.set_depth_discard(prev_depth_discard);
        self.pass_state.restore_color_attachments(saved);
    }

    /// Current viewport `(x, y, w, h)` in pixels, with the `ensure_pass_open` fallback.
    ///
    /// Falls back to the bound RT size when the game never set a
    /// viewport. Read at draw time to derive the half-pixel `pos_fixup`
    /// uniform (VS slot 13).
    pub fn effective_viewport(&self) -> (u32, u32, u32, u32) {
        self.pass_state.effective_viewport()
    }

    /// Depth range of the current viewport, `(min_z, max_z)`.
    ///
    /// Read at draw time for the `pos_fixup` uniform: the vertex shader adds
    /// `D3DRS_DEPTHBIAS` ahead of the viewport's depth mapping, so the bias
    /// is divided by this range first.
    pub const fn viewport_depth_range(&self) -> (f32, f32) {
        self.pass_state.viewport_depth_range()
    }

    /// Scale between the D3D9-reported space and the bound target's own.
    ///
    /// `render.scale` while the back buffer is bound, the identity otherwise.
    /// Read at draw time for the `pos_fixup` uniform, whose `.w` lane converts
    /// the point size from the logical pixels D3D9 states it in to the render
    /// pixels Metal rasterizes with.
    pub const fn target_scale(&self) -> RenderScale {
        self.pass_state.target_scale()
    }

    /// Mark a colour texture as read back this session.
    ///
    /// See `PassState::note_color_read_back`. The store-action optimiser
    /// then keeps its rendered content for a post-frame
    /// `GetRenderTargetData` blit.
    pub fn note_color_read_back(&mut self, handle: MetalHandle<MTLTextureKind>) {
        self.pass_state.note_color_read_back(handle);
    }

    /// Resolve `handle` now, because a blit is about to read it.
    ///
    /// See `PassState::note_msaa_read`. A no-op for a single-sampled target.
    pub fn note_msaa_read(&mut self, handle: MetalHandle<MTLTextureKind>) {
        self.pass_state.note_msaa_read(handle);
    }

    /// Bind mip `level` of `texture`, extent `size`, as the depth/stencil attachment.
    pub fn set_depth_stencil_attachment_level(
        &mut self,
        texture: MetalHandle<MTLTextureKind>,
        level: u32,
        size: (u32, u32),
        is_sampleable: bool,
        has_stencil: bool,
    ) {
        #[cfg(debug_assertions)]
        self.assert_unversioned_write(texture.raw(), "the depth-stencil attachment");
        self.pass_state.set_depth_stencil_attachment_level(
            texture,
            level,
            size,
            is_sampleable,
            has_stencil,
        );
    }

    /// Declare the bound depth attachment's sample count.
    ///
    /// Called in lockstep with `set_depth_stencil_attachment_level`, which
    /// resets it to 1.
    pub const fn set_depth_sample_count(&mut self, sample_count: u8) {
        self.pass_state.set_depth_sample_count(sample_count);
    }

    /// Declare whether the bound depth attachment is rasterized at the size D3D9 reports.
    ///
    /// Called in lockstep with `set_depth_stencil_attachment_level`, which
    /// clears it.
    pub fn set_depth_unscaled(&mut self, unscaled: bool) {
        self.pass_state.set_depth_unscaled(unscaled);
    }

    /// Declare whether the bound depth surface was created with `Discard = TRUE`.
    ///
    /// Called in lockstep with `set_depth_stencil_attachment_level`, which
    /// clears it.
    pub fn set_depth_discard(&mut self, discard: bool) {
        self.pass_state.set_depth_discard(discard);
    }

    /// Apply a whole-target colour `Clear` whose viewport covers target 0.
    ///
    /// `srgb_write` is `D3DRS_SRGBWRITEENABLE` at the `Clear` call. It is
    /// resolved into the value here rather than on the API thread because
    /// only the pass state knows whether the attachment about to be bound
    /// is an sRGB view that converts the clear value itself.
    fn clear_color(&mut self, r: u32, g: u32, b: u32, a: u32, srgb_write: bool) {
        self.clear_color_in_pass(r, g, b, a, srgb_write);
        // A target bound outside the pass (sized unlike target 0) is owed the
        // clear too; neither the fold nor the quad above reached it. It takes
        // the caller's value, resolved again for its own attachment, and the
        // viewport over its own extent, which a covering viewport on target 0
        // need not cover.
        if self.pass_state.has_extra_color_targets_outside_pass() {
            self.clear_targets_outside_pass(|enc| {
                enc.clear_color_bounded_to_viewport(r, g, b, a, srgb_write);
            });
        }
    }

    /// Apply a whole-target colour `Clear` to the targets the pass attaches.
    ///
    /// The caller has decided the clear covers them; targets bound outside
    /// the pass are the caller's to reach.
    fn clear_color_in_pass(&mut self, r: u32, g: u32, b: u32, a: u32, srgb_write: bool) {
        self.pass_state.set_srgb_write_enabled(srgb_write);
        self.note_color_targets_cleared();
        let resolved = self.resolved_clear_rgba(r, g, b, a, srgb_write);
        let passes_before = self.pass_state.passes().len();
        match self
            .pass_state
            .clear_color(resolved.0, resolved.1, resolved.2, resolved.3)
        {
            ColorClearOutcome::Folded => {}
            ColorClearOutcome::EmitQuad {
                rgba,
                viewport,
                color_format,
            } => {
                self.reset_last_bound_if_pass_opened(passes_before);
                self.emit_clear_quad_color_inner(rgba, viewport, color_format);
            }
        }
    }

    /// The clear colour as the bound attachment needs it stored.
    ///
    /// A pass that binds sRGB views takes the linear value and lets Metal
    /// encode it, exactly as it encodes a draw's blended output, and a target
    /// of a format without an sRGB twin stores it linear, as D3D9 does. Only
    /// a render target 0 that takes the sRGB write through its linear view
    /// (Metal declined its twin) gets the curve here: the same encode the
    /// pixel-shader OETF variant performs for a draw. The one value serves
    /// every target the pass attaches, so in such a pass a target beside it
    /// follows render target 0's rule.
    fn resolved_clear_rgba(
        &self,
        r: u32,
        g: u32,
        b: u32,
        a: u32,
        srgb_write: bool,
    ) -> (u32, u32, u32, u32) {
        if !srgb_write || self.pass_state.shader_srgb_encode_mask() & 1 == 0 {
            return (r, g, b, a);
        }
        let encoded = mtld3d_core::convert::linear_to_srgb_rgba([
            f32::from_bits(r),
            f32::from_bits(g),
            f32::from_bits(b),
            f32::from_bits(a),
        ]);
        (
            encoded[0].to_bits(),
            encoded[1].to_bits(),
            encoded[2].to_bits(),
            encoded[3].to_bits(),
        )
    }

    /// End an open pass that leaves render target 0 out, ahead of a colour `Clear`.
    ///
    /// A colour clear writes render target 0, so every decision it makes
    /// (coverage, the viewport it clips to, the pass it folds into) has to
    /// see render target 0 attached. The next draw that leaves it unwritten
    /// opens a pass without it again, landing the clear first.
    fn end_rt0_dropped_pass_for_color_clear(&mut self) {
        self.pass_state.end_rt0_dropped_pass("rt0_drop_color_clear");
    }

    /// `Clear(pRects = NULL)` for colour: D3D9 bounds it to the current viewport ∩ RT.
    ///
    /// A viewport that covers the whole attachment folds to a fast
    /// full-attachment `loadAction = Clear`; a strict sub-region instead
    /// emits one scissored clear-quad over the viewport so pixels
    /// outside it keep their prior content.
    ///
    /// Every whole-target colour `Clear` comes here, combined with a depth or
    /// stencil plane or not. The bound is per plane and per attachment;
    /// [`Self::clear_depth_stencil_bounded_to_viewport`] answers the same
    /// question for the depth-stencil side.
    pub fn clear_color_bounded_to_viewport(
        &mut self,
        r: u32,
        g: u32,
        b: u32,
        a: u32,
        srgb_write: bool,
    ) {
        self.end_rt0_dropped_pass_for_color_clear();
        if self.pass_state.viewport_covers_color_attachment() {
            self.clear_color(r, g, b, a, srgb_write);
        } else {
            let (vpx, vpy, vpw, vph) = self.pass_state.effective_viewport();
            let rect = (
                vpx.cast_signed(),
                vpy.cast_signed(),
                vpx.saturating_add(vpw).cast_signed(),
                vpy.saturating_add(vph).cast_signed(),
            );
            // Derived from `effective_viewport`, so already in the bound
            // texture's space — goes to the resolved entry point, not the
            // converting one.
            self.clear_color_rects_resolved(r, g, b, a, srgb_write, std::iter::once(rect));
            // A target outside the pass bounds the clear to its own extent.
            if self.pass_state.has_extra_color_targets_outside_pass() {
                self.clear_targets_outside_pass(|enc| {
                    enc.clear_color_bounded_to_viewport(r, g, b, a, srgb_write);
                });
            }
        }
    }

    /// `Clear` with explicit `pRects`: clip each rect to the current viewport.
    ///
    /// Emit one scissored colour clear-quad per surviving region.
    /// Inverted / degenerate / fully-clipped-out rects are dropped
    /// silently. Routes through `PassState::begin_region_color_clear` so
    /// the render pass/encoder is open before any `drawPrimitives` —
    /// never a NULL encoder. `(r,g,b,a)` are f32 bits, as for
    /// `clear_color`.
    pub fn clear_color_rects(
        &mut self,
        r: u32,
        g: u32,
        b: u32,
        a: u32,
        srgb_write: bool,
        rects: &(impl Iterator<Item = (i32, i32, i32, i32)> + Clone),
    ) {
        self.end_rt0_dropped_pass_for_color_clear();
        // `rects` are the game's own; the viewport they clip against is already
        // the bound texture's, so convert before clipping rather than after, or
        // the intersection is taken between two different spaces.
        let extent = self.pass_state.target_extent();
        if extent.scale().is_identity() {
            self.clear_color_rects_resolved(r, g, b, a, srgb_write, (*rects).clone());
        } else {
            self.clear_color_rects_resolved(
                r,
                g,
                b,
                a,
                srgb_write,
                (*rects).clone().map(|rc| extent.rect_edges_i32(rc)),
            );
        }
        // A target outside the pass clips the rects against its own viewport
        // and converts them at its own scale.
        if self.pass_state.has_extra_color_targets_outside_pass() {
            self.clear_targets_outside_pass(|enc| {
                enc.clear_color_rects(r, g, b, a, srgb_write, rects);
            });
        }
    }

    /// `clear_color_rects` for rects already in the bound texture's space.
    ///
    /// Split out so a caller that derived its rect from `effective_viewport`
    /// (itself already converted) cannot scale it a second time. A clipped
    /// region that spans the whole attachment takes the whole-target path,
    /// which can fold into the load action; every other region then lies
    /// inside it and changes nothing.
    fn clear_color_rects_resolved(
        &mut self,
        r: u32,
        g: u32,
        b: u32,
        a: u32,
        srgb_write: bool,
        rects: impl Iterator<Item = (i32, i32, i32, i32)> + Clone,
    ) {
        self.pass_state.set_srgb_write_enabled(srgb_write);
        let vp = self.pass_state.effective_viewport();
        let regions: Vec<(u32, u32, u32, u32)> = rects
            .filter_map(|rc| clip_rect_to_viewport(rc, vp))
            .collect();
        if regions.is_empty() {
            return;
        }
        if regions
            .iter()
            .any(|&region| self.pass_state.region_covers_color_attachment(region))
        {
            self.clear_color_in_pass(r, g, b, a, srgb_write);
            return;
        }
        let (r, g, b, a) = self.resolved_clear_rgba(r, g, b, a, srgb_write);
        let passes_before = self.pass_state.passes().len();
        let color_format = self.pass_state.begin_region_color_clear();
        self.reset_last_bound_if_pass_opened(passes_before);
        for region in regions {
            self.emit_clear_quad_color_inner((r, g, b, a), region, color_format);
        }
    }

    /// Depth and/or stencil `Clear` with explicit `pRects`: clip each rect to the viewport.
    ///
    /// The depth-stencil mirror of `clear_color_rects`: one scissored
    /// clear-quad per surviving region, through
    /// `PassState::begin_region_depth_stencil_clear` so the pass is open
    /// before any draw and pixels outside the rects keep their content.
    /// `rects` are the game's own; they are converted to the bound texture's
    /// space before clipping. `depth`/`stencil` carry the f32 bits / the
    /// masked stencil value of the planes being cleared.
    pub fn clear_depth_stencil_rects(
        &mut self,
        depth: Option<u32>,
        stencil: Option<u32>,
        rects: impl Iterator<Item = (i32, i32, i32, i32)> + Clone,
    ) {
        let extent = self.pass_state.target_extent();
        if extent.scale().is_identity() {
            self.clear_depth_stencil_rects_resolved(depth, stencil, rects);
        } else {
            self.clear_depth_stencil_rects_resolved(
                depth,
                stencil,
                rects.map(|rc| extent.rect_edges_i32(rc)),
            );
        }
    }

    /// `clear_depth_stencil_rects` for rects already in the bound texture's space.
    ///
    /// The depth-stencil mirror of `clear_color_rects_resolved`, split out for
    /// the same reason: a caller that derived its rect from
    /// `effective_viewport` (itself already converted) must not scale it a
    /// second time. Coverage is measured against the depth attachment's own
    /// extent, which D3D9 lets exceed render target 0's.
    fn clear_depth_stencil_rects_resolved(
        &mut self,
        depth: Option<u32>,
        stencil: Option<u32>,
        rects: impl Iterator<Item = (i32, i32, i32, i32)> + Clone,
    ) {
        self.bump_depth_write_epoch();
        let vp = self.pass_state.effective_viewport();
        let regions: Vec<(u32, u32, u32, u32)> = rects
            .filter_map(|rc| clip_rect_to_viewport(rc, vp))
            .collect();
        if regions.is_empty() {
            return;
        }
        if regions
            .iter()
            .any(|&region| self.pass_state.region_covers_depth_attachment(region))
        {
            self.clear_depth_stencil_planes(depth, stencil);
            return;
        }
        let passes_before = self.pass_state.passes().len();
        let Some((has_color, color_format)) = self.pass_state.begin_region_depth_stencil_clear()
        else {
            return;
        };
        self.reset_last_bound_if_pass_opened(passes_before);
        for region in regions {
            self.emit_clear_quad_depth_stencil_inner(
                depth,
                stencil,
                region,
                has_color,
                color_format,
            );
        }
    }

    /// `Clear(pRects = NULL)` for depth and/or stencil, bounded to the viewport ∩ DS.
    ///
    /// The depth-stencil mirror of [`Self::clear_color_bounded_to_viewport`]:
    /// a viewport covering the whole depth attachment folds to a fast
    /// full-attachment `loadAction = Clear`, and a strict sub-region emits one
    /// scissored clear-quad over the viewport so depth and stencil outside it
    /// keep their prior values. Coverage is asked of the depth attachment's
    /// own extent rather than the colour one: a depth-only pass has no colour
    /// attachment to measure against, and D3D9 permits a depth surface larger
    /// than render target 0.
    ///
    /// `depth`/`stencil` carry the f32 bits / the masked stencil value of the
    /// planes being cleared, as for `clear_depth_stencil_rects`. Both planes
    /// arrive in one call so a covering clear of both paints one quad rather
    /// than two: shadow-volume renderers clear depth and stencil together
    /// between lights.
    pub fn clear_depth_stencil_bounded_to_viewport(
        &mut self,
        depth: Option<u32>,
        stencil: Option<u32>,
    ) {
        if depth.is_none() && stencil.is_none() {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "viewport-bounded depth-stencil clear with neither plane; skipped"
            );
            return;
        }
        if self.pass_state.viewport_covers_depth_attachment() {
            self.clear_depth_stencil_planes(depth, stencil);
            return;
        }
        let (vpx, vpy, vpw, vph) = self.pass_state.effective_viewport();
        let rect = (
            vpx.cast_signed(),
            vpy.cast_signed(),
            vpx.saturating_add(vpw).cast_signed(),
            vpy.saturating_add(vph).cast_signed(),
        );
        // Derived from `effective_viewport`, so already in the bound texture's
        // space: it goes to the resolved entry point, not the converting one.
        self.clear_depth_stencil_rects_resolved(depth, stencil, std::iter::once(rect));
    }

    /// Apply a whole-target depth and/or stencil `Clear` to the planes named.
    ///
    /// The caller has decided the clear covers the depth attachment.
    fn clear_depth_stencil_planes(&mut self, depth: Option<u32>, stencil: Option<u32>) {
        let mut planes = ClearPlanes::empty();
        planes.set(ClearPlanes::DEPTH, depth.is_some());
        planes.set(ClearPlanes::STENCIL, stencil.is_some());
        self.note_depth_stencil_cleared(planes);
        match (depth, stencil) {
            (Some(depth), Some(stencil)) => self.clear_depth_stencil(depth, stencil),
            (Some(depth), None) => self.clear_depth(depth),
            (None, Some(stencil)) => self.clear_stencil(stencil),
            // `device_clear` pushes no depth-stencil op without a plane, and
            // the viewport-bounded entry rejects the pair with a warning. The
            // arm exists for exhaustiveness, not because it is reachable.
            (None, None) => {}
        }
    }

    fn clear_depth(&mut self, value: u32) {
        self.bump_depth_write_epoch();
        let passes_before = self.pass_state.passes().len();
        match self.pass_state.clear_depth(value) {
            DepthClearOutcome::Folded | DepthClearOutcome::NoOp => {}
            DepthClearOutcome::EmitQuad {
                value,
                viewport,
                has_color,
                color_format,
            } => {
                self.reset_last_bound_if_pass_opened(passes_before);
                self.emit_clear_quad_depth_stencil_inner(
                    Some(value),
                    None,
                    viewport,
                    has_color,
                    color_format,
                );
            }
        }
    }

    fn clear_stencil(&mut self, value: u32) {
        self.bump_depth_write_epoch();
        let passes_before = self.pass_state.passes().len();
        match self.pass_state.clear_stencil(value) {
            StencilClearOutcome::Folded | StencilClearOutcome::NoOp => {}
            StencilClearOutcome::EmitQuad {
                value,
                viewport,
                has_color,
                color_format,
            } => {
                self.reset_last_bound_if_pass_opened(passes_before);
                self.emit_clear_quad_depth_stencil_inner(
                    None,
                    Some(value),
                    viewport,
                    has_color,
                    color_format,
                );
            }
        }
    }

    /// `Clear(D3DCLEAR_ZBUFFER | D3DCLEAR_STENCIL)`: both planes, one quad where a quad is due.
    ///
    /// Asks the depth chain and then the stencil chain. Neither call changes
    /// the state the other reads, except through a single `ensure_pass_open`,
    /// after which the stencil chain takes the branch that sees that same
    /// open pass. So the two answers pair up: both fold, or both paint the
    /// same rect, or both find nothing to clear; one draw writes both planes.
    /// Shadow-volume renderers clear both planes between lights, so the
    /// two-quad shape would double the clear draws on exactly that workload.
    /// The single-plane fallback below only guards the pairing; it is not
    /// expected to run.
    fn clear_depth_stencil(&mut self, depth: u32, stencil: u32) {
        self.bump_depth_write_epoch();
        let passes_before = self.pass_state.passes().len();
        let depth_outcome = self.pass_state.clear_depth(depth);
        let stencil_outcome = self.pass_state.clear_stencil(stencil);
        let depth_quad = match depth_outcome {
            DepthClearOutcome::Folded | DepthClearOutcome::NoOp => None,
            DepthClearOutcome::EmitQuad {
                value,
                viewport,
                has_color,
                color_format,
            } => Some((
                value,
                ClearQuadTarget {
                    viewport,
                    has_color,
                    color_format,
                },
            )),
        };
        let stencil_quad = match stencil_outcome {
            StencilClearOutcome::Folded | StencilClearOutcome::NoOp => None,
            StencilClearOutcome::EmitQuad {
                value,
                viewport,
                has_color,
                color_format,
            } => Some((
                value,
                ClearQuadTarget {
                    viewport,
                    has_color,
                    color_format,
                },
            )),
        };
        debug_assert!(
            stencil_quad.is_none() || depth_quad.is_some(),
            "depth folded while stencil painted"
        );
        debug_assert!(
            depth_quad.is_none() || !matches!(stencil_outcome, StencilClearOutcome::Folded),
            "depth painted while stencil folded"
        );
        if depth_quad.is_none() && stencil_quad.is_none() {
            return;
        }
        self.reset_last_bound_if_pass_opened(passes_before);
        match (depth_quad, stencil_quad) {
            (Some((depth, at)), Some((stencil, stencil_at))) if at.same_as(&stencil_at) => {
                self.emit_clear_quad_depth_stencil_inner(
                    Some(depth),
                    Some(stencil),
                    at.viewport,
                    at.has_color,
                    at.color_format,
                );
            }
            (depth_quad, stencil_quad) => {
                if let Some((depth, at)) = depth_quad {
                    self.emit_clear_quad_depth_stencil_inner(
                        Some(depth),
                        None,
                        at.viewport,
                        at.has_color,
                        at.color_format,
                    );
                }
                if let Some((stencil, at)) = stencil_quad {
                    self.emit_clear_quad_depth_stencil_inner(
                        None,
                        Some(stencil),
                        at.viewport,
                        at.has_color,
                        at.color_format,
                    );
                }
            }
        }
    }

    /// Flush `last_bound` when a `PassState` call opened a fresh Metal encoder.
    ///
    /// `PassState`'s region-clear entries and the visibility mode-sets open
    /// the new pass themselves (`ensure_pass_open`, with `loadAction = Load`
    /// to preserve prior tiles), but they can't reach the
    /// `FrameEncoder`-owned `last_bound`, so unlike
    /// `begin_render_pass_if_needed` the per-draw dedup would carry stale
    /// bindings across the encoder boundary. The new encoder starts with no
    /// bindings, so the next draw must re-emit everything, including the FF
    /// VS constants at buffer 15, whose content-based dedup otherwise
    /// suppresses the re-bind when the constants are unchanged from the
    /// prior pass (e.g. a sample pass after `SetDepthStencilSurface(NULL)`
    /// with the same viewport).
    ///
    /// A fresh pass is detected by the pass count growing, not by whether
    /// the pass was closed beforehand: a clear under a counting visibility
    /// query ends the open pass and opens a new one within one call.
    fn reset_last_bound_if_pass_opened(&mut self, passes_before: usize) {
        if self.pass_state.passes().len() != passes_before {
            self.reset_last_bound_for_fresh_encoder();
        }
    }

    /// Flush `last_bound` for an encoder known to have just opened.
    fn reset_last_bound_for_fresh_encoder(&mut self) {
        self.last_bound.reset();
        self.reset_bound_constants();
        // Keep the debug-build emitted-command shadow in lockstep with the
        // cache so the in-sync assertion shares the same fresh-encoder
        // baseline (no bindings yet).
        #[cfg(debug_assertions)]
        self.pass_state.debug_reset_emitted();
    }

    fn reset_bound_constants(&mut self) {
        self.vs_bound_constants.reset();
        self.ps_bound_constants.reset();
    }

    pub fn vs_constants_changed(&mut self, snapshot: ScratchSlice) -> bool {
        self.vs_bound_constants.changed(snapshot)
    }

    pub fn ps_constants_changed(&mut self, snapshot: ScratchSlice) -> bool {
        self.ps_bound_constants.changed(snapshot)
    }

    /// Debug-build invariant on the per-draw dedup cache (`last_bound`).
    ///
    /// Assert it still matches what was actually emitted onto the
    /// encoder before a draw consumes it. Catches a cached-slot bind
    /// that bypassed its `_changed` gate (the clear-quad desync class).
    /// Compiled out of release builds.
    #[cfg(debug_assertions)]
    pub fn debug_assert_cache_in_sync(&self) {
        self.last_bound
            .debug_assert_in_sync(self.pass_state.debug_emitted());
    }

    /// Lazy create-or-fetch of the `(depth_format, color_format, flags)` clear-quad pipeline.
    ///
    /// Returns 0 if the unix-side pipeline creation fails (MSL compile
    /// error or Metal pipeline-create error). The clear-quad emit path
    /// guards on `handle != 0` and falls back to the legacy pass-break
    /// behaviour when 0 — rendering keeps working, but viewport-scoped
    /// mid-pass clears degrade to full-attachment clears for that frame,
    /// with a once-per-process warn.
    fn get_or_create_clear_quad_pipeline(&mut self, key: ClearQuadKey) -> u64 {
        if let Some(&handle) = self.clear_quad_pipeline_cache.get(&key) {
            return handle.raw();
        }
        let Some(pipeline) = crate::metal::ensure_clear_quad_pipeline(
            &self.device,
            key.depth_format,
            key.color_format,
            key.flags,
            &key.extra,
            u32::from(key.sample_count),
        ) else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "clear-quad: EnsureClearQuadPipeline failed → fallback to pass-break Clear (WoW tile-atlas shadows will regress)"
            );
            self.clear_quad_pipeline_cache
                .insert(key, MetalHandle::NULL);
            return 0;
        };
        self.clear_quad_pipeline_cache.insert(key, pipeline);
        if key.flags.contains(ClearQuadFlags::COLOR_FORMAT_NO_WRITE) {
            // This depth clear-quad declares the pass's color format (write
            // mask off) so it binds against a color-retaining pass. If Rule H
            // later strips that color attachment (cascade caster passes), the
            // SetPSO must be rewritten to a depth-only sibling — build it now
            // and map color→sibling in `no_color_pipeline_alt`. (The recursive
            // build self-maps the sibling, satisfying Rule H's resolvable check
            // for the unstripped case too.)
            let sibling_key = ClearQuadKey {
                flags: key.flags - ClearQuadFlags::COLOR_FORMAT_NO_WRITE,
                extra: mtld3d_core::pipeline_state::ExtraColorAttachments::NONE,
                ..key
            };
            let _ = self.get_or_create_clear_quad_pipeline(sibling_key);
            if let Some(&sibling) = self.clear_quad_pipeline_cache.get(&sibling_key)
                && !sibling.is_null()
            {
                self.no_color_pipeline_alt.insert(pipeline.raw(), sibling);
            }
        } else if !key.flags.contains(ClearQuadFlags::HAS_COLOR) {
            // Depth-only clear-quad pipelines are, by construction, no-color.
            // Self-mapping the handle in `no_color_pipeline_alt` lets Rule H's
            // resolvable check (passes.rs) succeed when a cascade caster pass
            // contains mid-pass depth clear-quads alongside zero-mask caster
            // draws — rewriting `SetRenderPipelineState` to the same handle is
            // a no-op, and the depth-only pipeline binds cleanly against a
            // depth-only render-pass descriptor. Color clear-quads (`HAS_COLOR`,
            // which writes color via the fragment function) must not be
            // self-mapped: their pipeline declares a color output and would fail
            // Metal's pipeline-vs-RP format validation against a stripped
            // (depth-only) descriptor.
            self.no_color_pipeline_alt.insert(pipeline.raw(), pipeline);
        }
        pipeline.raw()
    }

    /// Lazy create-or-fetch of the per-destination-format "blit-quad" pipeline.
    ///
    /// Used by the scaling `StretchRect` path. Returns 0 on a unix-side
    /// compile / pipeline-create failure; `stretch_blit_scaled` guards
    /// on `!= 0` and aborts the scale (the 1:1 path is unaffected).
    fn get_or_create_blit_pipeline(&mut self, color_format: PixelFormat, sample_count: u8) -> u64 {
        let key = (color_format, sample_count);
        if let Some(&handle) = self.blit_pipeline_cache.get(&key) {
            return handle.raw();
        }
        let Some(pipeline) =
            crate::metal::ensure_blit_pipeline(&self.device, color_format, u32::from(sample_count))
        else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "blit-quad: EnsureBlitPipeline failed → scaling StretchRect dropped"
            );
            self.blit_pipeline_cache.insert(key, MetalHandle::NULL);
            return 0;
        };
        self.blit_pipeline_cache.insert(key, pipeline);
        pipeline.raw()
    }

    /// Lazy create-or-fetch of the per-destination-format "upload-quad" pipeline.
    ///
    /// Used by the GPU texture-upload pass. Returns 0 on a unix-side compile
    /// / pipeline-create failure; the caller then falls back to the blit
    /// upload where the source layout allows one.
    fn get_or_create_upload_pipeline(&mut self, color_format: PixelFormat) -> u64 {
        if let Some(&handle) = self.upload_pipeline_cache.get(&color_format) {
            return handle.raw();
        }
        let Some(pipeline) = crate::metal::ensure_upload_pipeline(&self.device, color_format)
        else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "upload-quad: EnsureBlitPipeline failed → texture upload pass dropped"
            );
            self.upload_pipeline_cache
                .insert(color_format, MetalHandle::NULL);
            return 0;
        };
        self.upload_pipeline_cache.insert(color_format, pipeline);
        pipeline.raw()
    }

    /// Clamp-addressed sampler for the scaling-`StretchRect` blit.
    ///
    /// Built, or fetched from the sampler cache. The D3D9 `filter`
    /// selects POINT (`D3DTEXF_NONE` / `D3DTEXF_POINT`) or LINEAR
    /// (`D3DTEXF_LINEAR`) min/mag; mip is `NONE` (the source is always
    /// sampled at its bound mip level — there is no mip chain to
    /// traverse during a `StretchRect`); the address mode is CLAMP so a
    /// scale that samples exactly the rect edges never wraps in from the
    /// opposite side.
    fn get_or_create_blit_sampler(&mut self, filter: u32) -> u64 {
        // D3DTEXF_NONE on a StretchRect means "no filtering" → point sample.
        let min_mag = if filter == mtld3d_types::D3DTEXF_LINEAR {
            mtld3d_types::D3DTEXF_LINEAR
        } else {
            mtld3d_types::D3DTEXF_POINT
        };
        let mut ss = [0u32; mtld3d_types::SAMPLER_STATE_COUNT];
        ss[mtld3d_types::D3DSAMP_MINFILTER as usize] = min_mag;
        ss[mtld3d_types::D3DSAMP_MAGFILTER as usize] = min_mag;
        // The blit shader samples an explicit source level; a point mip filter
        // makes that level exact (without one the texture's level 0 is read
        // regardless of the explicit level).
        ss[mtld3d_types::D3DSAMP_MIPFILTER as usize] = mtld3d_types::D3DTEXF_POINT;
        ss[mtld3d_types::D3DSAMP_ADDRESSU as usize] = mtld3d_types::D3DTADDRESS_CLAMP;
        ss[mtld3d_types::D3DSAMP_ADDRESSV as usize] = mtld3d_types::D3DTADDRESS_CLAMP;
        ss[mtld3d_types::D3DSAMP_ADDRESSW as usize] = mtld3d_types::D3DTADDRESS_CLAMP;
        self.get_or_create_sampler(0, &ss, false, false)
    }

    /// A 2D view of one array slice of `handle`, retired with the frame that binds it.
    ///
    /// The scaling-`StretchRect` fragment function samples a `texture2d`, so a
    /// cube-map source is bound through a view of the single face it
    /// addresses. The view is a fresh Metal object: it goes on the retention
    /// queue at the current submit seq, so it outlives the replay of the pass
    /// that binds it and is destroyed once the GPU has retired that frame.
    /// Returns 0 when the unix side cannot create it, which drops the blit.
    fn slice_view_for_frame(&mut self, handle: u64, slice: u32) -> u64 {
        // SAFETY: this nonzero texture is retained in the encoder cache through this call.
        let texture = unsafe { MetalHandle::<MTLTextureKind>::new(handle) };
        let Some(view) = crate::metal::create_texture_slice_view(texture, slice) else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "blit-quad: CreateTextureSliceView failed, a scaling \
                 StretchRect out of a cube face is dropped"
            );
            return 0;
        };
        self.pending_resource_retention
            .push_back(PendingResourceRetention {
                kind: DestroyKind::Texture,
                handle: view.raw(),
                page_box: None,
                staging_arc: None,
                seq: self.current_submit_seq,
                from_texture: true,
            });
        view.raw()
    }

    /// Scaling `StretchRect`: render the source texture onto a quad covering the destination rect.
    ///
    /// Metal's blit encoder can only do 1:1 copies, so a size-mismatch
    /// `StretchRect` is translated into a one-off render pass on the
    /// destination texture.
    ///
    /// `src_dims` / `dst_dims` are the source / destination mip-level pixel
    /// dimensions; `src_rect` / `dst_rect` are the (already-clamped) sub-rects.
    /// `dst_format` is the destination's Metal colour format (drives the
    /// pipeline cache + the pass colour attachment); `decode` is the
    /// source-side decode the fragment function applies (as-is, or one of the
    /// packed YUV formats, which it converts to RGB while sampling); `filter`
    /// is the D3D9 `D3DTEXF_*` value (POINT / LINEAR).
    ///
    /// The destination pass opens with `loadAction = Load`, so content outside
    /// the dst rect is preserved. When the dst rect covers the whole
    /// destination level, the quad is the pass's first draw and writes every
    /// pixel and sample of it, so the pass is opened through
    /// `open_pass_for_covering_draw` and its load becomes `DontCare` (Rule K).
    /// A pass that is already open on the destination keeps its load, which
    /// serves the draws it holds.
    ///
    /// The prior render-target / depth / viewport binding is saved and
    /// restored around the pass, so a `StretchRect` mid-frame doesn't perturb
    /// the device's current RT. `note_color_read_back` marks the dst as read,
    /// so the store-action rules treat its content as live.
    pub fn stretch_blit_scaled(
        &mut self,
        src: &BlitSide,
        dst: &BlitSide,
        dst_format: PixelFormat,
        decode: mtld3d_core::stretch_rect::BlitDecode,
        filter: u32,
    ) {
        let &BlitSide {
            handle: src_handle,
            rect: src_rect,
            dims: src_dims,
            mip: src_mip,
            slice: src_slice,
            ..
        } = src;
        let &BlitSide {
            handle: dst_handle,
            rect: dst_rect,
            dims: dst_dims,
            mip: dst_mip,
            slice: dst_slice,
            ..
        } = dst;
        if dst_handle == 0 || src_handle == 0 {
            return;
        }
        // SAFETY: both handles are live Metal texture addresses resolved by
        // the caller (`get_or_create_texture` / a standalone colour handle),
        // non-zero per the guard above.
        let dst_tex = unsafe { MetalHandle::<MTLTextureKind>::new(dst_handle) };
        // `StretchRect` copies pixels verbatim, so no render state reaches it
        // and `D3DRS_SRGBWRITEENABLE` must not pick sRGB views for the
        // destination pass: encoding the copy would change the pixels it is
        // supposed to reproduce. One decision therefore drives both halves:
        // the pass attaches the destination's own format and the quad's
        // pipeline declares that same format. It is applied before the
        // destination is bound, so `ensure_pass_open` freezes the same
        // choice, and the next draw or `Clear` re-applies the game's state.
        self.pass_state.set_srgb_write_enabled(false);
        let pipeline = self.get_or_create_blit_pipeline(dst_format, dst.sample_count.max(1));
        if pipeline == 0 {
            return;
        }
        let sampler = self.get_or_create_blit_sampler(filter);
        if sampler == 0 {
            return;
        }

        // The fragment function declares `texture2d<float>`, so a cube-map
        // source reaches it through a 2D view of the face the call named;
        // binding the cube itself is a `texturecube` binding that reads face 0.
        let src_bind = match src_slice {
            Some(face) => {
                let view = self.slice_view_for_frame(src_handle, face);
                if view == 0 {
                    return;
                }
                view
            }
            None => src_handle,
        };

        // Source-rect → [0,1] texcoord transform, applied per-vertex in the
        // blit VS: `texcoord = q * scale + offset`, where `q` is the quad's
        // normalised coord in [0,1] (top-left origin). `scale` maps the unit
        // quad onto the source rect's *size* (normalised to the source
        // texture) and `offset` shifts it to the rect's *origin* — so q=(0,0)
        // samples the rect's top-left texel and q=(1,1) its bottom-right.
        // D3D9 surface dimensions and clamped sub-rect coords are ≤16384, so
        // the `u32 → u16 → f32` conversion is exact (well inside f32's 23-bit
        // mantissa). `saturating` on the (unreachable) >u16 case keeps the
        // conversion total without an `as`-cast precision-loss lint.
        let to_f = |v: u32| f32::from(u16::try_from(v).unwrap_or(u16::MAX));
        let (sw, sh) = (to_f(src_dims.0).max(1.0), to_f(src_dims.1).max(1.0));
        let scale_x = to_f(src_rect.w) / sw;
        let scale_y = to_f(src_rect.h) / sh;
        let offset_x = to_f(src_rect.x) / sw;
        let offset_y = to_f(src_rect.y) / sh;
        let mut xform = [0u8; 16];
        for (i, v) in [scale_x, scale_y, offset_x, offset_y].iter().enumerate() {
            xform[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let xform_ptr = self.scratch.alloc(&xform);
        // The source level, as the float the blit PS passes to `level()`; mip
        // counts are tiny, so the conversion is exact. `.y` carries the source
        // decode (`BlitDecode::uniform`) so one pipeline per destination
        // format serves every source format. `.zw` carries the source's
        // logical extent, the space the texcoord is normalised to. For every
        // source but a planar YUV one that is also the texture's extent; a
        // planar texture is as wide as the lock pitch and holds the chroma
        // rows after the luma rows, so its decode cannot take the extent from
        // the texture.
        let mut src_level = [0u8; 16];
        src_level[..4].copy_from_slice(&to_f(src_mip).to_le_bytes());
        src_level[4..8].copy_from_slice(&decode.uniform().to_le_bytes());
        src_level[8..12].copy_from_slice(&to_f(src_dims.0).to_le_bytes());
        src_level[12..16].copy_from_slice(&to_f(src_dims.1).to_le_bytes());
        let src_level_ptr = self.scratch.alloc(&src_level);

        // Save the device's current attachments + viewport so the one-off
        // destination pass doesn't perturb the live render target. The colour
        // set comes back verbatim, scale and extra targets included: the
        // blit's own binds run in already-converted coordinates and so declare
        // the identity, which would otherwise leak onto the device's target.
        let saved_color = self.pass_state.take_color_attachments();
        let prev_depth = self.pass_state.current_depth_texture();
        let prev_depth_level = self.pass_state.current_depth_level();
        let prev_depth_size = self.pass_state.current_depth_size();
        let prev_depth_sampleable = self.pass_state.current_depth_is_sampleable();
        let prev_depth_has_stencil = self.pass_state.current_depth_has_stencil();
        let prev_depth_sample_count = self.pass_state.current_depth_sample_count();
        let prev_depth_unscaled = self.pass_state.current_depth_unscaled();
        let prev_depth_discard = self.pass_state.current_depth_discard();
        let prev_viewport = self.pass_state.viewport();
        let (prev_min_z, prev_max_z) = self.pass_state.viewport_depth_range();

        // Bind the destination as the colour RT with no depth attachment, then
        // open a Load pass scoped to the destination rect via the viewport.
        // Changing attachments ends the current pass. A destination already
        // bound without depth can reuse the current encoder.
        // `dst_dims` and `dst_rect` are already in the destination texture's own
        // space (the caller converted them), so this binding declares the
        // identity rather than converting a second time.
        self.pass_state.set_color_render_target_subresource(
            dst_tex,
            &TargetExtent::new(RenderScale::IDENTITY, dst_dims, dst_dims),
            dst_format,
            (dst_slice.unwrap_or(0), dst_mip),
        );
        // A multisampled destination is written through its companion and
        // resolved into `dst_tex` at pass end, which is what every later read
        // of the surface looks at.
        self.pass_state
            .set_color_msaa(dst.msaa, dst.msaa_srgb, dst.sample_count);
        self.pass_state
            .set_depth_stencil_attachment(MetalHandle::NULL, (0, 0), false, false);
        self.pass_state
            .set_viewport(dst_rect.x, dst_rect.y, dst_rect.w, dst_rect.h, 0.0, 1.0);
        // A pipeline whose colour format differs from the bound attachment's
        // is undefined behaviour with the validation layer off, so pin the
        // two together where the binding is finished.
        debug_assert_eq!(
            self.pass_state.current_color_format(),
            dst_format,
            "blit-quad pipeline format must equal the pass's attachment format"
        );
        let passes_before = self.pass_state.passes().len();
        if mtld3d_core::stretch_rect::quad_covers_destination(dst_rect, dst_dims) {
            self.pass_state.open_pass_for_covering_draw();
        } else {
            self.pass_state.ensure_pass_open();
        }
        self.reset_last_bound_if_pass_opened(passes_before);
        // The destination's content survives the readback that drives the
        // conformance check (and any real `GetRenderTargetData`).
        self.pass_state.note_color_read_back(dst_tex);
        // A reused encoder can still carry the preceding draw's raster state.
        // Fresh encoders already default to no culling and Fill.
        if self.pass_state.passes().len() == passes_before
            && self.last_bound.cull_mode_changed(CullMode::None)
        {
            self.pass_state
                .emit_command(Command::set_cull_mode(CullMode::None));
        }
        self.emit_triangle_fill_mode(TriangleFillMode::Fill);

        let depth_state = self.get_or_create_depth_stencil(&DepthStencilSnapshot::inert(), false);
        if self.last_bound.pipeline_changed(pipeline) {
            self.pass_state
                .emit_command(Command::set_render_pipeline_state(pipeline));
        }
        if self.last_bound.depth_stencil_changed(depth_state) {
            self.pass_state
                .emit_command(Command::set_depth_stencil_state(depth_state));
        }
        self.emit_scissor_rect_resolved((dst_rect.x, dst_rect.y, dst_rect.w, dst_rect.h));
        // Bind the source texture + sampler at fragment slot 0, and the
        // texcoord transform at vertex bytes slot 0.
        if self.last_bound.fragment_texture_changed(0, src_bind) {
            self.pass_state
                .emit_command(Command::set_fragment_texture(src_bind, 0));
        }
        if self.last_bound.fragment_sampler_changed(0, sampler) {
            self.pass_state
                .emit_command(Command::set_fragment_sampler_state(sampler, 0));
        }
        self.pass_state
            .emit_command(Command::set_vertex_bytes_at(xform_ptr, RGBA_BYTE_LEN, 0));
        self.pass_state.emit_command(Command::set_fragment_bytes_at(
            src_level_ptr,
            RGBA_BYTE_LEN,
            0,
        ));
        // Inline slot-0 vertex bind clobbers any real bound VB; drop the cache
        // so a subsequent bound draw re-emits its `setVertexBuffer`.
        self.last_bound.invalidate_vertex_buffer();
        self.pass_state
            .emit_command(Command::draw_primitives(PrimitiveType::Triangle, 0, 3));
        self.end_current_pass("stretch_blit_scaled");

        // Restore the device's previous attachments + viewport.
        self.pass_state.restore_color_attachments(saved_color);
        self.pass_state.set_depth_stencil_attachment_level(
            prev_depth,
            prev_depth_level,
            prev_depth_size,
            prev_depth_sampleable,
            prev_depth_has_stencil,
        );
        // The setter above reset the count, so it travels back with the
        // handle; without it a multisampled depth attachment would come back
        // declared single-sampled and be dropped at the next pass open.
        self.pass_state
            .set_depth_sample_count(prev_depth_sample_count);
        // The unscaled bit was reset with the count and comes back the same
        // way; left cleared, the device's depth surface would read as scaled.
        self.pass_state.set_depth_unscaled(prev_depth_unscaled);
        self.pass_state.set_depth_discard(prev_depth_discard);
        let (pvx, pvy, pvw, pvh) = prev_viewport;
        self.pass_state
            .set_viewport(pvx, pvy, pvw, pvh, prev_min_z, prev_max_z);

        trace!(
            target: BLIT_TRACE_TARGET,
            "StretchRect SCALE src={src_handle:#x} {sw}x{sh} src_rect={sx},{sy}+{srw}x{srh} \
             dst={dst_handle:#x} {dw}x{dh} dst_rect={dx},{dy}+{drw}x{drh} filter={filter}",
            sw = src_dims.0, sh = src_dims.1,
            sx = src_rect.x, sy = src_rect.y, srw = src_rect.w, srh = src_rect.h,
            dw = dst_dims.0, dh = dst_dims.1,
            dx = dst_rect.x, dy = dst_rect.y, drw = dst_rect.w, drh = dst_rect.h,
        );
    }

    /// `ColorFill` a render target: paint the fill colour over `fill.rect`.
    ///
    /// The destination is bound as a one-off colour attachment with no depth
    /// and the ordinary clear machinery paints it, so a whole-surface fill
    /// folds into `loadAction = Clear` and a sub-rect becomes one clear-quad
    /// scissored to the rect. The device's own attachments and viewport are
    /// saved and restored around the pass, exactly as `stretch_blit_scaled`
    /// does, so a `ColorFill` mid-frame does not perturb the bound target.
    ///
    /// Being a pass rather than a blit also puts the fill in stream order:
    /// a fill issued after this frame's draws lands after them.
    ///
    /// `note_color_read_back` marks the destination so the store-action
    /// optimiser keeps the fill for whatever reads it later (a `StretchRect`
    /// source, a `GetRenderTargetData`, the next frame).
    pub fn color_fill_target(&mut self, fill: &ColorFillTarget) {
        let (rx, ry, rw, rh) = fill.rect;
        if fill.texture.is_null() || rw == 0 || rh == 0 {
            return;
        }
        #[cfg(debug_assertions)]
        self.assert_unversioned_write(fill.texture.raw(), "ColorFill");
        // Save the device's current attachments + viewport so the one-off
        // destination pass doesn't perturb the live render target. The colour
        // set comes back verbatim, scale and extra targets included.
        let saved_color = self.pass_state.take_color_attachments();
        let prev_depth = self.pass_state.current_depth_texture();
        let prev_depth_level = self.pass_state.current_depth_level();
        let prev_depth_size = self.pass_state.current_depth_size();
        let prev_depth_sampleable = self.pass_state.current_depth_is_sampleable();
        let prev_depth_has_stencil = self.pass_state.current_depth_has_stencil();
        let prev_depth_sample_count = self.pass_state.current_depth_sample_count();
        let prev_depth_unscaled = self.pass_state.current_depth_unscaled();
        let prev_depth_discard = self.pass_state.current_depth_discard();
        let prev_viewport = self.pass_state.viewport();
        let (prev_min_z, prev_max_z) = self.pass_state.viewport_depth_range();

        // Bind the destination alone, then scope the fill with the viewport:
        // `clear_color_bounded_to_viewport` folds a viewport that covers the
        // attachment into the load action and scissors a quad to it otherwise.
        self.pass_state.set_color_render_target_subresource(
            fill.texture,
            &TargetExtent::new(fill.scale, fill.logical_size, fill.texture_size),
            fill.format,
            fill.subresource,
        );
        // A multisampled destination is filled through its companion and
        // resolved into `fill.texture` at pass end; the next resolve would
        // otherwise overwrite a fill painted into the single-sample texture.
        self.pass_state
            .set_color_msaa(fill.msaa, fill.msaa_srgb, fill.sample_count);
        self.pass_state
            .set_depth_stencil_attachment(MetalHandle::NULL, (0, 0), false, false);
        self.pass_state.set_viewport(rx, ry, rw, rh, 0.0, 1.0);
        self.pass_state.note_color_read_back(fill.texture);
        // `ColorFill` writes the colour bytes verbatim, so the fill pass
        // attaches the base view and applies no encode whatever
        // `D3DRS_SRGBWRITEENABLE` the game left set. The next draw or `Clear`
        // re-applies the game's state to the pass it opens.
        self.pass_state.set_srgb_write_enabled(false);
        let (r, g, b, a) = fill.rgba;
        self.clear_color_bounded_to_viewport(r, g, b, a, false);
        // A folded fill is still only a pending clear; materialise it here so
        // it lands on this destination rather than on the restored one.
        self.pass_state.ensure_pass_open();
        self.end_current_pass("color_fill");
        // An autogen destination regenerates from the level the fill painted.
        // The blit rides the ordered stream right behind the fill's own pass,
        // so it reads the filled level 0 rather than leading the frame the way
        // the upload path's `run_generate_mipmaps` does.
        if fill.regenerate_mipmaps {
            self.push_stretch_rect_blit(BlitCommand::generate_mipmaps(fill.texture.raw()));
        }

        // Restore the device's previous attachments + viewport.
        self.pass_state.restore_color_attachments(saved_color);
        self.pass_state.set_depth_stencil_attachment_level(
            prev_depth,
            prev_depth_level,
            prev_depth_size,
            prev_depth_sampleable,
            prev_depth_has_stencil,
        );
        // The setter above reset the count, so it travels back with the
        // handle; without it a multisampled depth attachment would come back
        // declared single-sampled and be dropped at the next pass open.
        self.pass_state
            .set_depth_sample_count(prev_depth_sample_count);
        // The unscaled bit was reset with the count and comes back the same
        // way; left cleared, the device's depth surface would read as scaled.
        self.pass_state.set_depth_unscaled(prev_depth_unscaled);
        self.pass_state.set_depth_discard(prev_depth_discard);
        let (pvx, pvy, pvw, pvh) = prev_viewport;
        self.pass_state
            .set_viewport(pvx, pvy, pvw, pvh, prev_min_z, prev_max_z);

        trace!(
            target: BLIT_TRACE_TARGET,
            "ColorFill dst={dst:#x} {lw}x{lh} rect={rx},{ry}+{rw}x{rh} level={level}",
            dst = fill.texture.raw(),
            lw = fill.logical_size.0,
            lh = fill.logical_size.1,
            level = fill.subresource.1,
        );
    }

    /// Emit the clear-quad sequence for a mid-pass depth, stencil, or depth+stencil `Clear`.
    ///
    /// Sequence: pipeline → DSS → stencil reference (stencil clears only) →
    /// scissor → `SetVertexBytesAt(slot=0, &z)` → `DrawPrimitives (Triangle,
    /// 0, 3)`. Pipeline/DSS/reference/scissor are routed through
    /// `LastBoundCache` so back-to-back clear-quads and
    /// clear-quad-then-redraw both dedup (and the cache stays in sync with
    /// the encoder's actual bound state). The 3-vertex VS uses `vertex_id`
    /// to synthesise a fullscreen triangle covering `[-1, 1]^2` in clip
    /// space; the scissor constrains writes to the D3D9 viewport rect.
    ///
    /// Which planes the quad writes is decided by the depth-stencil state
    /// alone, so the same pipeline serves all three shapes. The constant `z`
    /// becomes the depth value where depth is requested. MSL cannot export a
    /// stencil value, so the stencil value rides the encoder as the stencil
    /// reference, which a `Replace` operation on every outcome writes to each
    /// covered fragment. `Clear(ZBUFFER | STENCIL)` therefore costs one draw.
    fn emit_clear_quad_depth_stencil_inner(
        &mut self,
        depth: Option<u32>,
        stencil: Option<u32>,
        viewport: (u32, u32, u32, u32),
        has_color: bool,
        color_format: PixelFormat,
    ) {
        let snapshot = match (depth.is_some(), stencil.is_some()) {
            (true, true) => DepthStencilSnapshot::depth_stencil_overwrite(),
            (true, false) => DepthStencilSnapshot::depth_overwrite(),
            (false, true) => DepthStencilSnapshot::stencil_overwrite(),
            (false, false) => {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "clear quad requested with neither plane; skipped"
                );
                return;
            }
        };
        // A depth-only clear writes no color, but Metal still validates the
        // pipeline's color format against the bound attachment. Two cases:
        //   - The live pass has NO color attachment (a Rule-H-stripped cascade
        //     caster pass, or a depth-only pass): use the no-color pipeline.
        //   - The live pass STILL has a color attachment (a smaller depth-stencil
        //     bound under a larger colour RT, or a caster pass before Rule H
        //     decides whether to strip): the pipeline
        //     must declare that color format with a zero write mask
        //     (`COLOR_FORMAT_NO_WRITE`), or Metal rejects the bind (and it is
        //     heap-corrupting UB with the layer off). `get_or_create_clear_quad_
        //     pipeline` also builds the depth-only sibling and maps
        //     color→sibling in `no_color_pipeline_alt`, so if Rule H later
        //     strips this pass's color the SetPSO is rewritten to the sibling.
        //
        // Every depth attachment is one of the two formats
        // `map_d3d_depth_format` maps a D3D9 depth format to: `Depth32Float`,
        // which the key names, or the combined `Depth32Float_Stencil8`.
        // Declare a stencil plane iff the bound depth attachment is the
        // combined one; the unix builder switches the depth format to it when
        // `HAS_STENCIL` is set. Mismatching the pass's depth format is a Metal
        // validation failure / heap-corrupting UB.
        let mut flags = ClearQuadFlags::HAS_DEPTH;
        flags.set(
            ClearQuadFlags::HAS_STENCIL,
            self.pass_state.current_depth_has_stencil(),
        );
        flags.set(ClearQuadFlags::COLOR_FORMAT_NO_WRITE, has_color);
        let key = ClearQuadKey {
            depth_format: PixelFormat::Depth32Float,
            color_format: if has_color {
                color_format
            } else {
                PixelFormat::Bgra8Unorm
            },
            flags,
            sample_count: self.pass_state.current_color_sample_count(),
            extra: if has_color {
                self.clear_quad_extra_targets()
            } else {
                mtld3d_core::pipeline_state::ExtraColorAttachments::NONE
            },
        };
        let pipeline = self.get_or_create_clear_quad_pipeline(key);
        if pipeline == 0 {
            if let Some(value) = depth {
                self.pass_state.clear_depth_legacy_break(value);
            }
            if let Some(value) = stencil {
                self.pass_state.clear_stencil_legacy_break(value);
            }
            return;
        }
        let depth_state = self.get_or_create_depth_stencil(&snapshot, false);
        self.pass_state
            .note_depth_stencil_clear_quad(stencil.is_some());
        // `Clear`'s Z is a raw depth value: D3D9's `MinZ`/`MaxZ` scale a
        // transformed vertex's z, not a clear. The quad writes its value as
        // the vertex's clip-space z, so Metal's viewport depth transform would
        // remap it under a partitioned depth range (a sky / world / weapon
        // split, and D3D9 accepts an inverted `MinZ > MaxZ` too). Emit
        // the raw range for the draw and hand the game's own range back
        // straight after, so nothing downstream sees the bracket. Skipped
        // where the range is already raw, which is the overwhelmingly common
        // case, and where no depth plane is being written at all.
        let saved_range = self.pass_state.viewport_depth_range();
        let raw_range = (0.0f32, 1.0f32);
        let bracket_depth_range = depth.is_some()
            && (saved_range.0.to_bits(), saved_range.1.to_bits())
                != (raw_range.0.to_bits(), raw_range.1.to_bits());
        if bracket_depth_range {
            self.pass_state
                .set_emitted_depth_range(raw_range.0, raw_range.1);
        }
        // A stencil-only clear writes no depth, but the vertex stage still
        // consumes a constant z at slot 0; any value inside the clip range
        // will do.
        let z_bytes = depth.map_or(0.0f32, f32::from_bits).to_le_bytes();
        let z_ptr = self.scratch.alloc(&z_bytes);
        let (vx, vy, vw, vh) = viewport;
        if self.last_bound.pipeline_changed(pipeline) {
            self.pass_state
                .emit_command(Command::set_render_pipeline_state(pipeline));
        }
        if self.last_bound.depth_stencil_changed(depth_state) {
            self.pass_state
                .emit_command(Command::set_depth_stencil_state(depth_state));
        }
        if let Some(value) = stencil
            && self.last_bound.stencil_reference_changed(value)
        {
            self.pass_state
                .emit_command(Command::set_stencil_reference(value));
        }
        self.emit_scissor_rect_resolved((vx, vy, vw, vh));
        // The quad is one counter-clockwise triangle, back-facing under
        // Metal's default clockwise front face, so the cull mode the last
        // draw left behind (D3D's default CULL_CCW is cull-back) would drop
        // it whole. Go through the dedup cache so the next draw re-emits
        // its own mode.
        if self.last_bound.cull_mode_changed(CullMode::None) {
            self.pass_state
                .emit_command(Command::set_cull_mode(CullMode::None));
        }
        self.emit_triangle_fill_mode(TriangleFillMode::Fill);
        self.pass_state
            .emit_command(Command::set_vertex_bytes_at(z_ptr, F32_BYTE_LEN, 0));
        // Inline slot-0 bind clobbers the real Metal vertex-buffer binding;
        // drop the cached bound-VB so the next bound draw re-emits its
        // `setVertexBuffer` instead of reading this constant-z payload.
        self.last_bound.invalidate_vertex_buffer();
        // All clear-quad state is bound; assert the dedup cache matches the
        // encoder before the draw consumes it.
        #[cfg(debug_assertions)]
        self.debug_assert_cache_in_sync();
        self.pass_state
            .emit_command(Command::draw_primitives(PrimitiveType::Triangle, 0, 3));
        if bracket_depth_range {
            self.pass_state
                .set_emitted_depth_range(saved_range.0, saved_range.1);
        }
    }

    /// Color-clear mirror of `emit_clear_quad_depth_inner`.
    ///
    /// Same shape; writes the constant RGBA via `setFragmentBytes` instead
    /// of a constant depth.
    fn emit_clear_quad_color_inner(
        &mut self,
        rgba: (u32, u32, u32, u32),
        viewport: (u32, u32, u32, u32),
        color_format: PixelFormat,
    ) {
        // The pipeline bind, the inline arguments and the draw go in a
        // color-clear-quad block so Rule H can tell synthetic clear-quad
        // writes apart from real color-writing draws. When every other draw
        // in the pass has `COLORWRITEENABLE == 0` and Rule C already made the
        // pass's colour store `DontCare`, Rule H strips the color attachment
        // AND drains this block: both are dead work once the attachment is
        // gone (the clear-quad pipeline declares a color output and would
        // otherwise fail Metal's pipeline-vs-RP format validation against the
        // depth-only descriptor). A block whose colour is stored keeps the
        // pass's colour attachment.
        // Every state change the dedup cache records stays outside the
        // block: a later command that skips re-binding a matching value
        // relies on it still being bound after Rule H drops the block.
        self.emit_triangle_fill_mode(TriangleFillMode::Fill);
        // A color clear-quad must declare a depth attachment ONLY when the live
        // pass has one. On a no-depth pass (an explicit
        // `SetDepthStencilSurface(NULL)`, or a depth surface the pass drops
        // for disagreeing with render target 0 on sample count) a pipeline
        // that declares depth is rejected by Metal ("depth attachment
        // pixelFormat must be Invalid, as no texture is set"), so gate
        // `HAS_DEPTH` on the attachment the pass actually takes.
        let mut flags = ClearQuadFlags::HAS_COLOR;
        let has_depth = self.pass_binds_depth();
        flags.set(ClearQuadFlags::HAS_DEPTH, has_depth);
        // Match the bound depth attachment's stencil-ness (see the depth
        // clear-quad above) so the pipeline's depth/stencil formats agree with
        // the pass — only meaningful when a depth attachment is present.
        flags.set(
            ClearQuadFlags::HAS_STENCIL,
            has_depth && self.pass_state.current_depth_has_stencil(),
        );
        let key = ClearQuadKey {
            depth_format: PixelFormat::Depth32Float,
            color_format,
            flags,
            extra: self.clear_quad_extra_targets(),
            sample_count: self.pass_state.current_color_sample_count(),
        };
        let pipeline = self.get_or_create_clear_quad_pipeline(key);
        if pipeline == 0 {
            self.pass_state
                .clear_color_legacy_break(rgba.0, rgba.1, rgba.2, rgba.3);
            return;
        }
        // Color clear doesn't write depth: bind a no-write depth-stencil
        // state so a transient color clear over an in-use depth
        // attachment doesn't perturb depth values.
        let depth_state = self.get_or_create_depth_stencil(&DepthStencilSnapshot::inert(), false);
        // Color: write rgba as float4 via setFragmentBytes. The caller
        // (`device_clear` → `clear_color`/`clear_color_rects`) passes each
        // channel as f32 BITS, exactly like the folded load-action clear
        // (unix `command.rs` reads `f32::from_bits(pass.clear_*)` for the
        // MTLClearColor), so decode the same way — NOT as a D3DCOLOR byte.
        // Stable backing via scratch.
        let component = f32::from_bits;
        let rgba_f = [
            component(rgba.0),
            component(rgba.1),
            component(rgba.2),
            component(rgba.3),
        ];
        let mut rgba_bytes = [0u8; 16];
        for (i, v) in rgba_f.iter().enumerate() {
            rgba_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        // Depth: zero so it doesn't write to depth (mask=0 + always works,
        // but Metal needs *some* z, so 0.0 is harmless).
        let z_bytes = 0f32.to_le_bytes();
        let z_ptr = self.scratch.alloc(&z_bytes);
        let rgba_ptr = self.scratch.alloc(&rgba_bytes);
        let (vx, vy, vw, vh) = viewport;
        if self.last_bound.depth_stencil_changed(depth_state) {
            self.pass_state
                .emit_command(Command::set_depth_stencil_state(depth_state));
        }
        self.emit_scissor_rect_resolved((vx, vy, vw, vh));
        // The quad is one counter-clockwise triangle, back-facing under
        // Metal's default clockwise front face, so the cull mode the last
        // draw left behind (D3D's default CULL_CCW is cull-back) would drop
        // it whole. Go through the dedup cache so the next draw re-emits
        // its own mode.
        if self.last_bound.cull_mode_changed(CullMode::None) {
            self.pass_state
                .emit_command(Command::set_cull_mode(CullMode::None));
        }
        let block_start = self.pass_state.open_color_clear_quad_block();
        // The pipeline declares a color output, so it goes with the block.
        // Once Rule H drains it the cache still names this pipeline, which
        // only makes the next draw re-bind its own.
        if self.last_bound.pipeline_changed(pipeline) {
            self.pass_state
                .emit_command(Command::set_render_pipeline_state(pipeline));
        }
        self.pass_state
            .emit_command(Command::set_vertex_bytes_at(z_ptr, F32_BYTE_LEN, 0));
        // Inline slot-0 bind clobbers the real Metal vertex-buffer binding;
        // drop the cached bound-VB so the next bound draw re-emits its
        // `setVertexBuffer` instead of reading this constant-z payload.
        self.last_bound.invalidate_vertex_buffer();
        self.pass_state
            .emit_command(Command::set_fragment_bytes_at(rgba_ptr, RGBA_BYTE_LEN, 0));
        // All clear-quad state is bound; assert the dedup cache matches the
        // encoder before the draw consumes it.
        #[cfg(debug_assertions)]
        self.debug_assert_cache_in_sync();
        self.pass_state
            .emit_command(Command::draw_primitives(PrimitiveType::Triangle, 0, 3));
        self.pass_state.close_color_clear_quad_block(block_start);
    }

    /// Copy data into the scratch arena and return a pointer to it.
    ///
    /// The pointer is valid for the lifetime of this frame's encoding.
    pub fn alloc_scratch(&mut self, data: &[u8]) -> u64 {
        self.scratch.alloc(data)
    }

    /// Apply an `EncoderOpcode::SetVsConstRange` delta to the encoder-side VS mirror.
    ///
    /// Reads `rows × 16` bytes from `data` (a scratch-allocated slice from
    /// the previous-frame arena's API-thread tail), copies them into
    /// `vs_constants_mirror[start_row..]`, advances the populated-rows
    /// watermark, and invalidates the per-pass scratch cache so the next
    /// dirty draw re-bumps.
    fn apply_vs_const_range(&mut self, start_row: u16, rows: u16, data: ScratchSlice) {
        apply_const_range_into(
            self.vs_constants_mirror.as_mut(),
            start_row,
            rows,
            data,
            "vs_const_range",
        );
        let watermark = start_row.saturating_add(rows).min(self.vs_constant_rows());
        if watermark > self.vs_constants_populated_rows {
            self.vs_constants_populated_rows = watermark;
        }
        self.vs_const_scratch_cache = None;
    }

    fn apply_ps_const_range(&mut self, start_row: u16, rows: u16, data: ScratchSlice) {
        apply_const_range_into(
            self.ps_constants_mirror.as_mut(),
            start_row,
            rows,
            data,
            "ps_const_range",
        );
        let watermark = start_row.saturating_add(rows).min(CONSTANT_ROWS_U16);
        if watermark > self.ps_constants_populated_rows {
            self.ps_constants_populated_rows = watermark;
        }
        self.ps_const_scratch_cache = None;
    }

    /// Rows of the device's vertex float constant file, which the VS mirror holds.
    fn vs_constant_rows(&self) -> u16 {
        u16::try_from(self.vs_constants_mirror.len())
            .expect("creation bounds the file at 8192 rows")
    }

    /// Snapshot `rows` rows from the VS constant mirror into the per-frame scratch arena.
    ///
    /// Returns the previously-cached slice instead if the mirror hasn't
    /// changed and `rows` matches. Returned `ScratchSlice` is what gets
    /// passed to the constant bind in `emit_draw`. `rows` past the mirror
    /// stop at its end.
    pub fn vs_const_scratch(&mut self, rows: u16) -> ScratchSlice {
        if rows == 0 {
            return ScratchSlice::EMPTY;
        }
        if let Some((slice, cached_rows)) = self.vs_const_scratch_cache
            && cached_rows == rows
        {
            return slice;
        }
        let bound = usize::from(rows).min(self.vs_constants_mirror.len());
        let bytes = self.vs_constants_mirror[..bound].as_flattened();
        // SAFETY: `[f32; 4]` rows are plain floats with no padding, so their
        // storage reads as `size_of_val(bytes)` initialized bytes.
        let bytes = unsafe {
            core::slice::from_raw_parts(bytes.as_ptr().cast::<u8>(), core::mem::size_of_val(bytes))
        };
        // SAFETY: the submit payload retains scratch until command replay finishes.
        let slice = unsafe { draw::arena_alloc_bytes(&mut self.scratch, bytes) };
        self.vs_const_scratch_cache = Some((slice, rows));
        slice
    }

    pub fn ps_const_scratch(&mut self, rows: u16) -> ScratchSlice {
        if rows == 0 {
            return ScratchSlice::EMPTY;
        }
        if let Some((slice, cached_rows)) = self.ps_const_scratch_cache
            && cached_rows == rows
        {
            return slice;
        }
        let byte_len = usize::from(rows) * core::mem::size_of::<[f32; 4]>();
        // SAFETY: see [`Self::vs_const_scratch`].
        let bytes = unsafe {
            core::slice::from_raw_parts(self.ps_constants_mirror.as_ptr().cast::<u8>(), byte_len)
        };
        // SAFETY: the submit payload retains scratch until command replay finishes.
        let slice = unsafe { draw::arena_alloc_bytes(&mut self.scratch, bytes) };
        self.ps_const_scratch_cache = Some((slice, rows));
        slice
    }

    /// Apply an `EncoderOpcode::SetFfVsConstRange` delta to the FF VS mirror.
    ///
    /// Parallel to `apply_vs_const_range` but routes to the FF mirror.
    /// **Always** invalidates `ff_vs_const_scratch_cache` so the next
    /// draw bumps a fresh slice — preserves the per-draw isolation
    /// invariant Metal's submit-time setVertexBytes copy depends on.
    fn apply_ff_vs_const_range(&mut self, start_row: u16, rows: u16, data: ScratchSlice) {
        apply_const_range_into(
            self.ff_vs_constants_mirror.as_mut(),
            start_row,
            rows,
            data,
            "ff_vs_const_range",
        );
        self.ff_vs_const_scratch_cache = None;
    }

    /// Snapshot `rows` rows from the FF VS constant mirror into the per-frame scratch arena.
    ///
    /// Cached across consecutive draws within one "mirror epoch" — every
    /// `apply_ff_vs_const_range` invalidates the cache so the next draw
    /// gets fresh bytes. **Never** returns a pointer into the mirror
    /// itself; always bumps to scratch.
    ///
    /// `rows` past the mirror is a caller bug (`ff_vs_row_count` bounds the
    /// world-matrix palette by `MAX_VERTEX_BLEND_MATRIX_INDEX`), so it trips a
    /// debug assertion; the release build still clamps rather than reading off
    /// the end of the mirror.
    pub fn ff_vs_const_scratch(&mut self, rows: u16) -> ScratchSlice {
        debug_assert!(
            rows <= CONSTANT_ROWS_U16,
            "FF VS constant rows past the mirror"
        );
        let rows = rows.min(CONSTANT_ROWS_U16);
        if rows == 0 {
            return ScratchSlice::EMPTY;
        }
        if let Some((slice, cached_rows)) = self.ff_vs_const_scratch_cache
            && cached_rows == rows
        {
            return slice;
        }
        let byte_len = usize::from(rows) * core::mem::size_of::<[f32; 4]>();
        // SAFETY: see [`Self::vs_const_scratch`]. `[f32; 4]` is POD, and
        // `rows` was clamped to `CONSTANT_ROWS_U16` above, so `byte_len` lies
        // fully within `ff_vs_constants_mirror`.
        let bytes = unsafe {
            core::slice::from_raw_parts(self.ff_vs_constants_mirror.as_ptr().cast::<u8>(), byte_len)
        };
        // SAFETY: the submit payload retains scratch until command replay finishes.
        let slice = unsafe { draw::arena_alloc_bytes(&mut self.scratch, bytes) };
        self.ff_vs_const_scratch_cache = Some((slice, rows));
        slice
    }

    /// Populated-row high-watermark of the encoder-side VS mirror.
    ///
    /// The maximum `start_row + rows` seen across every
    /// `EncoderOpcode::SetVsConstRange` applied. `emit_draw` uses this for shaders
    /// that bind constants via relative addressing (`c[a0.x + N]`), where
    /// the static-analysis bound from `max_const_used` would truncate.
    pub const fn vs_constants_populated_rows(&self) -> u16 {
        self.vs_constants_populated_rows
    }

    /// Populated-row high-watermark of the encoder-side PS mirror.
    ///
    /// The pixel-side twin of [`Self::vs_constants_populated_rows`], for
    /// `ps_3_0` shaders that read `c[aL + N]` inside a `loop`.
    pub const fn ps_constants_populated_rows(&self) -> u16 {
        self.ps_constants_populated_rows
    }

    /// Change the native triangle fill state without adding a pipeline variant.
    pub fn emit_triangle_fill_mode(&mut self, mode: TriangleFillMode) {
        if self.last_bound.triangle_fill_mode_changed(mode) {
            self.pass_state
                .emit_command(Command::set_triangle_fill_mode(mode));
        }
    }

    /// Ensure a pass is live for the next draw.
    ///
    /// Retained as the draw-site entry point for `emit_draw`; delegates
    /// into `PassState`. When a new pass actually opens, flushes
    /// `last_bound` so the per-draw dedup in `emit_draw` re-emits the full
    /// state on the first draw of the new Metal render encoder.
    pub fn begin_render_pass_if_needed(&mut self) {
        // The slot comes first, since a full visibility buffer ends the
        // open pass while reserving it.
        let arm_slot = self.reserve_draw_visibility_slot();
        let passes_before = self.pass_state.passes().len();
        self.pass_state.ensure_pass_open();
        self.reset_last_bound_if_pass_opened(passes_before);
        // The draw-site entry, so this is where a draw is counted against
        // the open occlusion spans: a span holding no draw answers zero
        // exactly, even where its slots went missing.
        self.visibility.note_draw();
        if let Some(slot) = arm_slot {
            self.pass_state
                .emit_command(Command::set_visibility_result_mode(
                    VisibilityResultMode::Counting,
                    slot * SLOT_BYTES,
                ));
        }
    }

    /// Record that the draw being emitted read `[offset, offset + size)` from VB/IB `id`.
    ///
    /// Size 0 = to end of buffer. Feeds rename-at-overlap (and the
    /// `reorder` perf counter). Call in op order (after the bind) so a
    /// later overlapping staging upload sees it, and only for a `Staged`
    /// buffer: no other buffer takes a staging upload.
    pub fn note_buffer_draw_range(&mut self, id: u64, offset: u32, size: u32, logical_len: u32) {
        self.pass_state
            .note_draw_range(id, offset, size, logical_len);
    }

    /// Mutable access to the per-pass last-bound state cache.
    ///
    /// Used by `emit_draw` to skip redundant `set*` commands when the value
    /// hasn't changed since the previous draw in the current pass.
    pub const fn last_bound(&mut self) -> &mut LastBoundCache {
        &mut self.last_bound
    }

    /// Borrow the last crossing draw's fetch, `None` the first time.
    pub const fn take_crossing_fetch(
        &mut self,
    ) -> Option<Box<mtld3d_core::streams::CrossingFetch>> {
        self.crossing_fetch.take()
    }

    /// Hand a crossing draw's fetch back for the next such draw.
    pub fn keep_crossing_fetch(&mut self, fetch: Box<mtld3d_core::streams::CrossingFetch>) {
        self.crossing_fetch = Some(fetch);
    }

    /// Allocate the effective LOD table when this pass needs its binding.
    #[must_use]
    pub fn alloc_lod_bias_if_changed(
        &mut self,
        biases: &[f32; sampler_state::LOD_BIAS_SLOTS],
        explicit: &[[f32; 2]; sampler_state::LOD_BIAS_SLOTS],
    ) -> Option<u64> {
        let _ = self.lod_bias_table.update(biases, explicit);
        if self
            .last_bound
            .ps_lod_bias_changed(self.lod_bias_table.bytes())
        {
            Some(self.scratch.alloc(self.lod_bias_table.bytes()))
        } else {
            None
        }
    }

    /// Raw pointer to the `OpSub` slot of the encoder's per-frame perf accumulator.
    ///
    /// For the per-draw phase timers in `emit_draw`
    /// (`CycleAddTimer::start(enc.op_sub_cycles_ptr(sub))`). The timer holds
    /// only this pointer — no borrow of `self` — so the measured region
    /// reborrows `self` freely and `Drop` folds the cycles in at scope end
    /// (including on draw-drop `return` paths). Returns null when perf
    /// tracking is off, which makes the timer a no-op.
    pub const fn op_sub_cycles_ptr(&mut self, sub: OpSub) -> *mut u64 {
        self.perf.op_sub_cycles_ptr(sub)
    }

    /// Raw pointer to an [`OpSubDetail`] slot.
    ///
    /// The second-level child timers nested inside the `resolve`/`binds`
    /// parent timers in `emit_draw`. Same no-borrow / null-when-off
    /// contract as `op_sub_cycles_ptr`.
    pub const fn op_sub_detail_ptr(&mut self, detail: OpSubDetail) -> *mut u64 {
        self.perf.op_sub_detail_ptr(detail)
    }

    pub fn set_viewport(
        &mut self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        min_z: f32,
        max_z: f32,
    ) {
        self.pass_state
            .set_viewport(x, y, width, height, min_z, max_z);
    }

    pub fn emit_scissor(&mut self, test_enable: bool, rect: [u32; 4]) {
        let resolved = self.pass_state.resolved_scissor_rect(test_enable, rect);
        self.emit_scissor_rect_resolved(resolved);
    }

    fn emit_scissor_rect_resolved(&mut self, rect: (u32, u32, u32, u32)) {
        if self.last_bound.scissor_rect_changed(rect) {
            let (x, y, w, h) = rect;
            self.pass_state
                .emit_command(Command::set_scissor_rect(x, y, w, h));
        }
    }

    // ── D3D9→Metal translation + caching (runs on encoder thread) ──

    /// Look up or create an `MTLDepthStencilState` for the given D3D9 state.
    ///
    /// A snapshot equal to the previous one answers from
    /// [`Self::depth_stencil_memo`] without packing its key.
    #[inline]
    pub fn get_or_create_depth_stencil(
        &mut self,
        snapshot: &DepthStencilSnapshot,
        draw_phase: bool,
    ) -> u64 {
        if let Some((memo, handle)) = &self.depth_stencil_memo
            && memo == snapshot
        {
            debug_assert!(
                self.depth_stencil_cache
                    .get(&key_from_snapshot(snapshot))
                    .is_some_and(|cached| cached.raw() == handle.raw()),
                "the depth-stencil memo names the cache's state for its snapshot"
            );
            return handle.raw();
        }
        self.depth_stencil_lookup(snapshot, draw_phase)
    }

    /// The cache probe and build behind [`Self::get_or_create_depth_stencil`].
    fn depth_stencil_lookup(&mut self, snapshot: &DepthStencilSnapshot, draw_phase: bool) -> u64 {
        let key = key_from_snapshot(snapshot);
        if let Some(&handle) = self.depth_stencil_cache.get(&key) {
            self.depth_stencil_memo = Some((*snapshot, handle));
            return handle.raw();
        }

        let mut ns = 0;
        let timer = NanosSetTimer::start(if draw_phase {
            &raw mut ns
        } else {
            core::ptr::null_mut()
        });
        let description = description_from_snapshot(snapshot, key);
        let state = crate::metal::create_depth_stencil_state(&self.device, &description);
        drop(timer);
        if draw_phase {
            let device = self.device_handle.raw();
            self.perf.compilation_mut().record(
                CompileKind::Depth,
                ns,
                state.is_some(),
                self.current_submit_seq,
                || CompileIdentity::Depth {
                    device,
                    key: key.raw(),
                },
            );
        }
        let Some(state) = state else {
            error!(target: LOG_TARGET, "encoder: CreateDepthStencilState failed");
            return 0;
        };
        self.depth_stencil_cache.insert(key, state);
        self.depth_stencil_memo = Some((*snapshot, state));
        state.raw()
    }

    /// Install a parsed `DxsoProgram` under its content-hash id.
    ///
    /// Called from a closure pushed by `CreateVertexShader` /
    /// `CreatePixelShader`, so programs arrive on the encoder thread before
    /// the first draw that could reference them. Idempotent — a second
    /// register for the same id (identical bytecode re-create) is a no-op.
    pub fn register_program(&mut self, shader_id: ProgramId, program: DxsoProgram) {
        // Precompute what the program reads so the draw path never scans it.
        self.prog_reads
            .entry(shader_id)
            .or_insert_with(|| ProgramReads::of(&program));
        if program.reads_vpos() {
            self.prog_reads_vpos.insert(shader_id);
        }
        let inputs = LinkInputs::ps_inputs(&program);
        if !inputs.is_empty() {
            self.prog_link_inputs.insert(shader_id, inputs);
        }
        let outputs = SemanticSet::vs_outputs(&program);
        if !outputs.is_empty() {
            self.prog_link_outputs.insert(shader_id, outputs);
        }
        self.program_cache
            .entry(shader_id)
            .or_insert_with(|| Arc::new(program));
    }

    /// Which extra input semantics of the pixel shader `ps_id` the vertex shader `vs` outputs.
    ///
    /// The `VariantKey::linked_input_mask` of a draw pairing them: zero for a
    /// pixel shader with no extra input and for a vertex shader with no extra
    /// output. A fixed-function vertex shader outputs extras only for a
    /// pre-transformed layout, the declaration elements it passes through.
    pub fn linked_input_mask(&self, ps_id: ProgramId, vs: VsSourceView<'_>) -> u8 {
        let passthrough;
        let outputs = match vs {
            VsSourceView::Programmable(vs) => match self.prog_link_outputs.get(&vs.vs_id) {
                Some(outputs) => outputs,
                None => return 0,
            },
            VsSourceView::FixedFunction(fixed) if fixed.key.passthrough[0] != 0 => {
                passthrough = SemanticSet::passthrough_outputs(&fixed.key.passthrough);
                &passthrough
            }
            VsSourceView::FixedFunction(_) => return 0,
        };
        self.prog_link_inputs
            .get(&ps_id)
            .map_or(0, |inputs| inputs.mask_against(outputs))
    }

    /// True when the pixel shader `ps_id` declares `vPos`.
    ///
    /// False for an unregistered id.
    pub fn ps_reads_vpos(&self, ps_id: ProgramId) -> bool {
        self.prog_reads_vpos.contains(&ps_id)
    }

    /// What the programmable shader `program_id` reads of the draw state, pixel or vertex.
    ///
    /// Empty for an unregistered id: no declared sampler (the draw path then
    /// binds no fallback) and nothing a variant field depends on. A `vs_3_0`
    /// using vertex texture fetch reports its slots here too.
    pub fn program_reads(&self, program_id: ProgramId) -> ProgramReads {
        self.prog_reads
            .get(&program_id)
            .copied()
            .unwrap_or_default()
    }

    /// Update one mirrored vertex texture slot (`SetTexture` on 257..=260).
    pub const fn set_vertex_texture_binding(
        &mut self,
        slot: usize,
        id: Option<mtld3d_core::ids::TextureId>,
    ) {
        self.vertex_tex_bindings[slot].texture_id = id;
    }

    /// Update one mirrored vertex sampler state (`SetSamplerState` on 257..=260).
    ///
    /// The state carries the bound texture's LOD in
    /// `sampler_state::TEXTURE_LOD_SLOT`, and the slot's row of the vertex LOD
    /// table follows it here rather than per draw.
    pub fn set_vertex_sampler_binding(&mut self, slot: usize, state: [u32; SAMPLER_STATE_COUNT]) {
        self.vertex_lod_table.set_slot(slot, &state);
        self.vertex_tex_bindings[slot].sampler_state = state;
    }

    /// Bit `i` set when vertex slot `i`'s `texldl` needs its row of the vertex LOD table.
    #[must_use]
    pub const fn vertex_lod_mask(&self) -> u8 {
        self.vertex_lod_table.mask()
    }

    /// The vertex LOD table, when this pass does not already have it bound.
    #[must_use]
    pub fn alloc_vs_lod_if_changed(&mut self) -> Option<u64> {
        if self
            .last_bound
            .vs_lod_changed(self.vertex_lod_table.bytes())
        {
            Some(self.scratch.alloc(self.vertex_lod_table.bytes()))
        } else {
            None
        }
    }

    /// One mirrored vertex slot: `(texture id, sampler state)` by value.
    #[must_use]
    pub const fn vertex_binding(
        &self,
        slot: usize,
    ) -> (
        Option<mtld3d_core::ids::TextureId>,
        [u32; SAMPLER_STATE_COUNT],
    ) {
        (
            self.vertex_tex_bindings[slot].texture_id,
            self.vertex_tex_bindings[slot].sampler_state,
        )
    }

    /// Absorb all objects produced before the prewarm barrier.
    ///
    /// Each entry serves subsequent live miss lookups keyed by the same
    /// `disk_key`. The body table adopts the built bodies and their retains,
    /// so a live miss whose MSL matches one reuses it, and `lib_cache` takes
    /// the per-record routes, which own nothing. Called once from
    /// `encoder_thread_main` after the dedicated prewarm channel resolves,
    /// *before* any `EncoderMessage` is processed; the call also flips
    /// `cache_ready`, allowing subsequent miss-compiles to append records to
    /// `mtld3d_shaders.bin`, unless `writes_disabled` is set, in which case
    /// `cache_disabled` latches so the rest of the session skips the
    /// open/append entirely.
    pub fn ingest_warm_cache(&mut self, mut warm: WarmCache, writes_disabled: bool) {
        for body in warm.bodies.drain(..) {
            self.bodies.adopt_ready(body.id, body.len, body.handles);
        }
        for (reference, handles) in warm.libraries.drain(..) {
            self.lib_cache.insert(reference, handles);
        }
        for (key, handle) in warm.pipelines.drain(..) {
            self.pipeline_cache.record(key, Some(handle));
        }
        for (primary, sibling) in warm.no_color_siblings.drain(..) {
            self.no_color_pipeline_alt.insert(primary, sibling);
        }
        self.flags.insert(FrameEncoderFlags::CACHE_READY);
        if writes_disabled {
            self.flags.insert(FrameEncoderFlags::CACHE_DISABLED);
        }
    }

    /// Shader keys with a library and the libraries behind them, for the burst log.
    ///
    /// The `… N shaders total, B bodies)` fields of
    /// `maybe_emit_compile_summary`, read from the caches themselves.
    fn shader_cache_totals(&self) -> (u32, u32) {
        let narrow = |count: usize| u32::try_from(count).unwrap_or(u32::MAX);
        (
            narrow(self.lib_cache.len()),
            narrow(self.bodies.ready_count()),
        )
    }

    /// Emit the live `shaders: N compiled in Tms (...)` line once the counts hold still.
    ///
    /// Polled once per frame from `run_frame`. Debounce uses TSC cycles
    /// (calibrated via `tsc_hz()` in `core/src/tsc.rs`) so the per-frame
    /// poll cost stays in the few-cycle range — no `Instant::now()`
    /// syscall.
    pub fn maybe_emit_compile_summary(&mut self) {
        // Debounce is one second; a pending initial calibration cannot yet reach it.
        let Ok(Some(idle)) = self.clock.get() else {
            return;
        };
        let Some(snap) = self.compile_stats.poll_drain(rdtsc(), idle) else {
            return;
        };
        let (total, bodies) = self.shader_cache_totals();
        log::info!(
            target: LOG_TARGET,
            "{}",
            shader_compile_stats::format_summary(&snap, "compiled", total, bodies),
        );
    }

    /// Send the Metal HUD this device's figures, at most twice a second, once the HUD has loaded.
    ///
    /// Runs on the encoder thread after a frame's reply has gone out. Every
    /// figure is one that is kept anyway: the frame counters, map lengths and
    /// four Relaxed loads of PE counters, so a sample walks nothing.
    fn report_hud(&mut self) {
        if self.hud.is_inert() {
            return;
        }
        let Ok(Some(hz)) = self.clock.get() else {
            return;
        };
        if !self.hud.sample_due(rdtsc(), hz) {
            return;
        }
        // SAFETY: the device creation context supplied this pointer: a PE-heap
        // `Arc<AtomicU64>` kept alive until native destruction, or 0.
        let largest_free_word = unsafe { load_shared(self.largest_free_word_ptr) };
        // SAFETY: as above; see `add_retained_bytes`.
        let in_flight_bytes = unsafe { load_shared(self.retained_bytes_ptr) };
        // SAFETY: the creation context supplied the address of an `AtomicU64`
        // static of `d3d9.dll`, which lives as long as the process, or 0.
        let guest_page_bytes = unsafe { load_shared(self.guest_page_bytes_ptr) };
        // SAFETY: as above, the gauge inside `d3d9.dll`'s pool static.
        let reuse_pool_bytes = unsafe { load_shared(self.guest_pool_bytes_ptr) };
        let shown = self.hud_stats.shown();
        let sample = HudSample {
            draws_up: shown.draws_up(),
            draws_vb: shown.draws_vb(),
            passes: shown.passes(),
            textures: self.texture_cache.len(),
            largest_free_word,
            guest_page_bytes,
            in_flight_bytes,
            reuse_pool_bytes,
            fixed_function: self.libraries.ff_count(),
            programs: self.program_cache.len(),
        };
        self.hud.report(&hud_rows(&sample));
    }

    /// One-shot `debug!` per unique `(rt_handle, vs_key, ps_key)` seen by `emit_draw`.
    ///
    /// Dedup is keyed on the Metal texture handle, not on size, so distinct
    /// render targets that share dimensions stay distinguishable; size is
    /// included in the message for grep convenience. Logs under
    /// `mtld3d::d3d9` (this is a shader-debug aid, not perf telemetry). For
    /// programmable PS the trailing `ps_cs=` carries the raw bytecode
    /// content hash so the printed line greps directly against
    /// `debug.bytecodeDumpDir`'s `ps_<hash>.dxso` filename — distinct from
    /// `ps_tag`'s variant-folded library hash. VS variants share one
    /// `MTLLibrary`, so `vs_tag`'s hash already matches the bytecode
    /// filename and no `vs_cs=` is needed.
    pub fn maybe_log_pass_shader(
        &mut self,
        shaders: ShaderRef,
        stage_bindings: &crate::draw::StageBindingsPtr,
    ) {
        if !log_enabled!(target: LOG_TARGET, Level::Debug) {
            return;
        }
        // Build the keys here (after the gate) so the hot path pays nothing.
        let vs_key = shaders.vs.key(shaders.variant);
        let ps_key = shaders.ps.key(shaders.variant);
        let rt_handle = self.pass_state.current_color_texture();
        let vs_pid = vs_key.pair_id();
        let ps_pid = ps_key.pair_id();
        if self
            .pass_shader_log_fired
            .insert((rt_handle, vs_pid, ps_pid))
        {
            let (w, h) = self.pass_state.current_color_size();
            let vs_tag = vs_pid.tag();
            let ps_tag = ps_pid.tag();
            let ps_cs = match &ps_key {
                PsKey::Programmable { ps_id, .. } => format!("  ps_cs={:#x}", ps_id.raw()),
                PsKey::FixedFunction { .. } => String::new(),
            };
            // Bound tex_ids per stage: a PS hash read off a GPU capture greps
            // straight to the bound texture identities, which are the same ids
            // carried on the Metal object labels. No second capture is needed
            // to correlate the two.
            let bound: String = stage_bindings
                .iter()
                .map(|(stage, sb)| format!("s{stage}={:#x}", sb.texture_id.raw()))
                .collect::<Vec<_>>()
                .join(" ");
            debug!(
                target: LOG_TARGET,
                "pass RT {rt_handle:#x} {w}x{h} uses VS {vs_tag}  PS {ps_tag}{ps_cs}  bound=[{bound}]"
            );
        }
    }

    /// Per-draw breadcrumb used to pinpoint a misbehaving draw.
    ///
    /// Matched against captured `.dxso` shaders and Metal texture handles.
    /// Disabled unless `RUST_LOG=mtld3d::d3d9::draw=trace`. Floods on
    /// purpose — scope this target only when investigating a specific bug.
    pub fn maybe_emit_draw_trace(
        &self,
        shaders: ShaderRef,
        metal_prim: PrimitiveType,
        vertex_source: &VertexView<'_>,
        index_source: &IndexView<'_>,
        stride: u32,
    ) {
        if !log_enabled!(target: DRAW_TRACE_TARGET, Level::Trace) {
            return;
        }
        let vs_key = shaders.vs.key(shaders.variant);
        let ps_key = shaders.ps.key(shaders.variant);
        let rt = self.pass_state.current_color_texture();
        let (w, h) = self.pass_state.current_color_size();
        let (vp_x, vp_y, vp_w, vp_h) = self.pass_state.viewport();
        let vs_tag = vs_key.pair_id().tag();
        let ps_tag = ps_key.pair_id().tag();
        let ps_cs = match &ps_key {
            PsKey::Programmable { ps_id, .. } => format!(" ps_cs={:#x}", ps_id.raw()),
            PsKey::FixedFunction { .. } => String::new(),
        };
        let vb = match vertex_source {
            VertexView::Up { record, .. } => format!("vb=UP({})", record.size),
            VertexView::Bound { records, .. } => format!(
                "vb={:#x}+{} streams={}",
                records[0].buffer,
                records[0].offset,
                records.len()
            ),
        };
        let idx = match index_source {
            IndexView::None {
                start_vertex,
                vertex_count,
            } => format!("verts={vertex_count}@{start_vertex}"),
            IndexView::Bound {
                record,
                index_count,
                base_vertex,
            } => format!(
                "ib={:#x}+{} idx={index_count} basevtx={base_vertex}",
                record.buffer, record.offset
            ),
            IndexView::Up {
                record,
                index_count,
            } => format!(
                "ib=UP idx={index_count} {:?}",
                record.index_type().expect("validated index type")
            ),
            IndexView::Fan {
                start_vertex,
                primitive_count,
            } => format!("ib=fan-pattern tris={primitive_count} verts@{start_vertex}"),
            IndexView::Generated {
                record,
                index_count,
                min_vertex,
            } => format!(
                "ib=fan idx={index_count} {:?} verts={min_vertex}..={}",
                record.index_type().expect("validated index type"),
                record.maximum
            ),
        };
        trace!(
            target: DRAW_TRACE_TARGET,
            "draw rt={rt:#x} {w}x{h} prim={metal_prim:?} \
             vp={vp_x},{vp_y}+{vp_w}x{vp_h} \
             VS {vs_tag} PS {ps_tag}{ps_cs} \
             {vb} stride={stride} {idx}"
        );
    }

    /// Per-draw shader-pair telemetry.
    ///
    /// Gated on `pair_stats_enabled()` (`mtld3d::d3d9::passes=trace` off —
    /// the common case) so the cold path skips even the map insert. The
    /// `PairShaderId`s — including their `disk_key` content hash — are built
    /// *after* the gate from the sources, so the hot path pays nothing (this
    /// is no longer on the per-draw cache lookup path).
    /// Count a triangle-fan draw that took the generated-index slow path.
    pub const fn bump_fan_generated(&mut self) {
        self.perf.bump_fan_generated();
    }

    /// Count a `DrawIndexedPrimitiveUP` draw.
    pub const fn bump_up_indexed(&mut self) {
        self.perf.bump_up_indexed();
    }

    /// Count a UP draw whose inline vertices exceed `SET_BYTES_MAX`.
    pub const fn bump_up_vertex_oversized(&mut self) {
        self.perf.bump_up_vertex_oversized();
    }

    pub fn bump_pair_stats(
        &mut self,
        shaders: ShaderRef,
        verts: u32,
        alpha_func: u8,
        cull_mode: u32,
    ) {
        if !mtld3d_core::perf::pair_stats_enabled() {
            return;
        }
        let vs_pid = shaders.vs.key(shaders.variant).pair_id();
        let ps_pid = shaders.ps.key(shaders.variant).pair_id();
        let (w, h) = self.pass_state.current_color_size();
        self.perf.bump_pair_stats(PairStatsSample {
            rt_w: w,
            rt_h: h,
            vs: vs_pid,
            ps: ps_pid,
            verts,
            alpha_func,
            cull_mode,
        });
    }

    /// Look up the Metal texture handle for a previously-warmed-up `TextureId`.
    ///
    /// Returns 0 on cache miss (with a `log_once_warn`).
    ///
    /// Per-draw bind path. Relies on the invariant that every texture
    /// that can be set as a stage binding has had `push_texture_warmup`
    /// called on the API thread before the draw, so the cache entry
    /// exists by the time `run_frame` drains warmups (which it does
    /// before processing any ops). Maintained by `device_create_texture`,
    /// `device_create_shadow_texture`, and `texture::rehydrate_for_device`.
    pub fn get_texture_handle_by_id(&self, texture_id: mtld3d_core::ids::TextureId) -> u64 {
        if let Some(state) = self.texture_cache.get(&texture_id) {
            return state.views.linear.raw();
        }
        mtld3d_shared::log_once_warn_by!(
            target: LOG_TARGET,
            key: texture_id.raw(),
            "encoder: texture {:#x} bound but missing from cache — warmup ordering bug",
            texture_id.raw()
        );
        0
    }

    /// Pre-resolved linear sampling view for a warmed texture.
    pub fn get_texture_sample_handle_by_id(&self, texture_id: mtld3d_core::ids::TextureId) -> u64 {
        if let Some(state) = self.texture_cache.get(&texture_id) {
            return state.views.sample_linear.raw();
        }
        mtld3d_shared::log_once_warn_by!(
            target: LOG_TARGET,
            key: texture_id.raw(),
            "encoder: texture {:#x} bound but missing from cache: warmup ordering bug",
            texture_id.raw()
        );
        0
    }

    /// `get_texture_handle_by_id` for a stage sampling with `D3DSAMP_SRGBTEXTURE=1`.
    ///
    /// Returns the eager sRGB twin view so the hardware decodes
    /// sRGB→linear at sample time. A texture whose format has no sRGB
    /// encoding falls back to the base handle and is sampled linear —
    /// the same silent no-op real D3D9 hardware performs — with a
    /// once-per-texture info line so the fallback is observable.
    pub fn get_texture_handle_by_id_srgb(&self, texture_id: mtld3d_core::ids::TextureId) -> u64 {
        if let Some(state) = self.texture_cache.get(&texture_id) {
            return state.srgb_sample_view(texture_id);
        }
        mtld3d_shared::log_once_warn_by!(
            target: LOG_TARGET,
            key: texture_id.raw(),
            "encoder: texture {:#x} bound but missing from cache: warmup ordering bug",
            texture_id.raw()
        );
        0
    }

    /// A warmed texture's sampling view and its [`TextureGpuState::subtexel`], from one lookup.
    ///
    /// For a stage whose 2D samples the draw's shader moves onto D3D's
    /// sub-texel grid. The view is the one [`Self::get_texture_handle_by_id_srgb`]
    /// returns when `srgb` is set and [`Self::get_texture_sample_handle_by_id`]
    /// returns otherwise.
    ///
    /// Kept out of line like those two: its only caller is the draw's
    /// texture loop, and inlined there, its probe and warning take registers
    /// and loop set-up from every draw, point-filtered or not.
    #[inline(never)]
    pub fn get_texture_sample_handle_and_subtexel_by_id(
        &self,
        texture_id: mtld3d_core::ids::TextureId,
        srgb: bool,
    ) -> (u64, [f32; 2]) {
        if let Some(state) = self.texture_cache.get(&texture_id) {
            let handle = if srgb {
                state.srgb_sample_view(texture_id)
            } else {
                state.views.sample_linear.raw()
            };
            return (handle, state.subtexel);
        }
        mtld3d_shared::log_once_warn_by!(
            target: LOG_TARGET,
            key: texture_id.raw(),
            "encoder: texture {:#x} bound but missing from cache: warmup ordering bug",
            texture_id.raw()
        );
        (0, [0.0; 2])
    }

    /// Look up or create an `MTLTexture` for the given texture ID (deferred creation).
    ///
    /// Cache hits return immediately; cache misses use the same native batch
    /// helper as texture warmups recorded at `CreateTexture` time.
    ///
    /// # Errors
    /// Rejects unknown format, creation, usage or channel values.
    pub fn get_or_create_texture_record(&mut self, info: &TextureRecord) -> Result<u64, WireError> {
        let view = TextureView::Record(info);
        view.validate()?;
        Ok(self.get_or_create_texture_view(&view))
    }
    fn get_or_create_texture_view(&mut self, info: &TextureView<'_>) -> u64 {
        let texture_id = info.texture_id();
        let staging_slots = info.levels() as usize
            * if info.create_flags().contains(TextureCreateFlags::TYPE_CUBE) {
                6
            } else {
                1
            };
        if let Some(state) = self.texture_cache.get(&texture_id) {
            return state.views.linear.raw();
        }

        let desc = self.texture_desc_from_view(info);
        let mut views = TextureViews::EMPTY;
        let status = self.batch_create_textures(
            core::slice::from_ref(&desc),
            core::slice::from_mut(&mut views),
        );
        let handle = views.linear;
        if status != 0 || handle.is_null() {
            // Not cached, so a later use asks again; logged once per texture.
            // A shared texture's adoption names its own reason.
            if !desc.flags.contains(TextureCreateFlags::SHARED) {
                mtld3d_shared::log_once_warn_by!(
                    target: LOG_TARGET,
                    key: texture_id.raw(),
                    "encoder: CreateTexture failed for texture {:#x}",
                    texture_id.raw()
                );
            }
            return 0;
        }
        self.pass_state.register_texture_views(&views);
        self.texture_cache.insert(
            texture_id,
            TextureGpuState {
                views,
                mip_staging_buffers: vec![MipStagingBuffer::default(); staging_slots],
                subtexel: sampler_state::subtexel_offset(info.width(), info.height()),
            },
        );
        handle.raw()
    }

    /// Wrap the bound VB or IB `PageBox` in a Shared `MTLBuffer` lazily on first Draw post-rename.
    ///
    /// Subsequent Draws within the same-backing window hit the cache. The
    /// rename itself is handled via `intake_vbib_retention` at the start of
    /// the subsequent frame. A `Staged` entry left as a failed-warmup
    /// placeholder gets its device buffer recreated here before the draw
    /// binds it.
    ///
    /// Returns the handle to bind, 0 on failure, and whether the buffer is
    /// `Staged`: only a staged buffer takes the staging uploads whose
    /// rename-at-overlap reads the drawn ranges.
    pub fn ensure_vbib_mtl_buffer(
        &mut self,
        buffer_id: BufferId,
        backing_ptr: u64,
        backing_len: u64,
        backing_generation: u64,
    ) -> (u64, bool) {
        let current_seq = self.current_submit_seq;
        if let Some(state) = self.buffer_cache.get_mut(&buffer_id) {
            if state.is_staged {
                // Draws bind the persistent `Private` device buffer; the
                // `backing_ptr`/`backing_len` args describe the CPU staging
                // and are irrelevant here: the device buffer's contents
                // arrive via the staging-upload blit, not CPU writes. Track
                // the draw seq so release-retention gates the device
                // buffer's destroy past this frame's GPU read.
                if current_seq > state.last_submit_seq {
                    state.last_submit_seq = current_seq;
                }
                let device = state.device_buffer;
                let length = state.length;
                if !device.is_null() {
                    return (device.raw(), true);
                }
                // Failed-warmup placeholder: recreate the device buffer so
                // the entry heals and later uploads take the fast path. Its
                // contents are undefined until the next upload (any upload
                // dropped while Metal kept failing is gone), matching what
                // D3D9 promises for a buffer the game never wrote. On
                // repeat failure return 0; the draw sites drop the draw
                // and log it.
                let Some(fresh) = self.alloc_fresh_device_buffer(buffer_id, length) else {
                    return (0, true);
                };
                if let Some(s) = self.buffer_cache.get_mut(&buffer_id) {
                    s.device_buffer = fresh;
                }
                mtld3d_shared::log_once_warn_by!(
                    target: LOG_TARGET,
                    key: buffer_id.raw(),
                    "ensure_vbib_mtl_buffer: recreated device buffer for buffer_id {:#x} \
                     at draw time, contents undefined until the next upload",
                    buffer_id.raw()
                );
                return (fresh.raw(), true);
            }
            if state.backing_ptr == backing_ptr
                && state.length == backing_len
                && state.backing_generation == backing_generation
            {
                if current_seq > state.last_submit_seq {
                    state.last_submit_seq = current_seq;
                }
                return (state.mtl_buffer.raw(), false);
            }
            // Backing changed mid-frame for the same `BufferId` — the
            // expected pattern is `Draw; Lock(DISCARD|default); Draw`
            // inside a single frame, where Draw1's closure snapshotted
            // the old backing and Draw2's closure the new one. Defer
            // the stale wrapper's destroy via the retention queue
            // gated on the current submit seq — destroying
            // synchronously would free an MTLBuffer that earlier
            // closures in this frame still reference in their
            // `SetVertexBuffer` / `SetFragmentBuffer` commands, which
            // the unix-side `encode_pass` replays at submit time.
            let stale = self.buffer_cache.remove(&buffer_id).expect("just checked");
            if !stale.mtl_buffer.is_null() {
                self.pending_resource_retention
                    .push_back(PendingResourceRetention {
                        kind: DestroyKind::Buffer,
                        handle: stale.mtl_buffer.raw(),
                        page_box: Some(RetainedPages::Caller),
                        staging_arc: None,
                        seq: current_seq,
                        from_texture: false,
                    });
            }
        }
        let desc = BufferCreateDesc {
            backing_ptr,
            length: backing_len,
            id: buffer_id.raw(),
            storage_mode: StorageMode::Shared,
            kind: BufferKind::VbIb,
        };
        let mut handle = MetalHandle::<MTLBufferKind>::NULL;
        let status = self.batch_create_buffers(
            core::slice::from_ref(&desc),
            core::slice::from_mut(&mut handle),
        );
        if status != 0 || handle.is_null() {
            error!(
                target: LOG_TARGET,
                "ensure_vbib_mtl_buffer: CreateBuffer failed \
                 (id={buffer_id:#x}, backing={backing_ptr:#x}, len={backing_len}, status={status:#x})",
            );
            return (0, false);
        }
        self.buffer_cache.insert(
            buffer_id,
            BufferGpuState {
                mtl_buffer: handle,
                device_buffer: MetalHandle::NULL,
                is_staged: false,
                backing_ptr,
                length: backing_len,
                backing_generation,
                last_submit_seq: current_seq,
            },
        );
        (handle.raw(), false)
    }

    /// Queue a read back of a colour level into system memory, in frame order.
    ///
    /// A `GetRenderTargetData` or a `GetFrontBufferData`, whose source is the
    /// back buffer.
    ///
    /// The copy joins the ordered blit stream after the current pass, so it
    /// reads every draw recorded before it and none after, and runs when the
    /// frame is submitted: the API thread does not wait for it. The source is
    /// `color_handle`, or the texture `texture_id` names when that is zero; the
    /// destination is `read.pages`, wrapped here. The wrapper is kept until the
    /// submission that carries the copy retires, and the lease of the pages
    /// ends after it, so the PE side can neither free nor reuse them earlier.
    ///
    /// `false` when the source does not resolve or the destination cannot be
    /// wrapped: nothing is queued, and the lease ends here.
    pub fn queue_color_readback(&mut self, read: ColorReadback) -> bool {
        let source = if read.color_handle != 0 {
            read.color_handle
        } else {
            self.get_texture_handle_by_id(read.texture_id)
        };
        if source == 0 {
            mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                "queued read back: texture {:#x} has no Metal texture, nothing to read",
                read.texture_id.raw());
            return false;
        }
        let dst_len = read.pages.len() as u64;
        let desc = BufferCreateDesc {
            backing_ptr: read.pages.as_ptr() as u64,
            length: dst_len,
            id: 0,
            storage_mode: StorageMode::Shared,
            kind: BufferKind::VbIb,
        };
        let mut handle = MetalHandle::<MTLBufferKind>::NULL;
        let status = self.batch_create_buffers(
            core::slice::from_ref(&desc),
            core::slice::from_mut(&mut handle),
        );
        if status != 0 || handle.is_null() {
            error!(
                target: LOG_TARGET,
                "queued read back: wrapping the destination failed (len={dst_len}, \
                 status={status:#x})",
            );
            return false;
        }
        // SAFETY: `source` came from the encoder's texture cache or from a
        // surface's retained colour handle, both `MTLTexture` handles.
        let texture = unsafe { MetalHandle::<MTLTextureKind>::new(source) };
        // Read back, so the store-action rules keep its colour store.
        self.note_color_read_back(texture);
        // A `Clear` still waiting for a pass was ordered before this read.
        self.flush_pending_clears();
        self.pass_state.note_texture_read(texture);
        self.end_current_pass("readback");
        self.push_stretch_rect_blit(BlitCommand::read_color_to_buffer(
            &mtld3d_shared::ReadColorToBufferInfo {
                src_texture: source,
                dst_buffer: handle.raw(),
                dst_len,
                level: read.level,
                slice: read.slice,
                width: read.width,
                height: read.height,
                bytes_per_row: read.bytes_per_row,
                logical_size: read.logical_size,
                outcome: read.outcome,
            },
        ));
        // The wrapper is this frame's alone, destroyed once the submission
        // that carries the copy retires.
        self.pending_resource_retention
            .push_back(PendingResourceRetention {
                kind: DestroyKind::Buffer,
                handle: handle.raw(),
                page_box: None,
                staging_arc: Some(Arc::new(read.pages)),
                seq: self.current_submit_seq,
                from_texture: false,
            });
        true
    }

    /// Copy a `Staged` VB/IB's device buffer into caller-owned PE memory.
    ///
    /// The device buffer is `StorageModePrivate` at an address Metal chose,
    /// which the 32-bit PE cannot dereference, so the only route back to the
    /// CPU is a GPU copy into a `Shared` wrapper over PE pages.
    ///
    /// The caller owns `dst_ptr`, keeps it alive past this frame's submit,
    /// and must wait for GPU completion of that submit before reading it.
    /// `false`, with a log line, when the buffer has no device buffer to
    /// read: the caller then has no indices and drops the draw.
    pub fn readback_device_buffer(
        &mut self,
        buffer_id: BufferId,
        dst_ptr: u64,
        dst_len: u64,
    ) -> bool {
        let Some((src, length)) = self
            .buffer_cache
            .get(&buffer_id)
            .filter(|s| s.is_staged && !s.device_buffer.is_null())
            .map(|s| (s.device_buffer.raw(), s.length))
        else {
            mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                "readback_device_buffer: no Staged device buffer behind buffer_id {:#x}, nothing to read",
                buffer_id.raw());
            return false;
        };
        let desc = BufferCreateDesc {
            backing_ptr: dst_ptr,
            length: dst_len,
            id: buffer_id.raw(),
            storage_mode: StorageMode::Shared,
            kind: BufferKind::VbIb,
        };
        let mut handle = MetalHandle::<MTLBufferKind>::NULL;
        let status = self.batch_create_buffers(
            core::slice::from_ref(&desc),
            core::slice::from_mut(&mut handle),
        );
        if status != 0 || handle.is_null() {
            error!(
                target: LOG_TARGET,
                "readback_device_buffer: CreateBuffer failed \
                 (id={buffer_id:#x}, len={dst_len}, status={status:#x})",
            );
            return false;
        }
        self.frame_blit_commands
            .push(BlitCommand::copy_buffer_to_buffer(
                &CopyBufferToBufferInfo {
                    src_buffer: src,
                    dst_buffer: handle.raw(),
                    src_offset: 0,
                    dst_offset: 0,
                    byte_size: length.min(dst_len),
                },
            ));
        // The wrapper is this frame's alone. Retention gates its destroy on
        // the submit that carries the copy, the same gate every other
        // mid-frame wrapper rides.
        self.pending_resource_retention
            .push_back(PendingResourceRetention {
                kind: DestroyKind::Buffer,
                handle: handle.raw(),
                page_box: Some(RetainedPages::Caller),
                staging_arc: None,
                seq: self.current_submit_seq,
                from_texture: false,
            });
        true
    }

    /// Drain every API-thread VB/IB retention entry for this frame.
    ///
    /// Entries move into the encoder's `pending_resource_retention`. Called
    /// *after* the op loop in `run_frame`, not at `begin_frame` — by then,
    /// any same-frame draw closure that still referenced the old backing
    /// has run and populated the cache with its own wrapper (via
    /// `ensure_vb`'s hit path), and the subsequent switch to the new
    /// backing has already queued the stale wrapper via the mid-frame
    /// rename path. Running intake here means the cache entry we match on
    /// is the one that's genuinely retired, not one that's about to be
    /// re-created in the same frame.
    fn intake_vbib_retentions(&mut self, frame: &mut NativeFrame) {
        for entry in frame.take_vbib_retentions() {
            self.intake_vbib_retention(entry);
        }
    }

    /// Mirror a `bump_vbib_retained_add` into the device-shared atomic.
    ///
    /// The API thread's retention cap then sees live bytes. No-op before
    /// the first frame seeds `retained_bytes_ptr`.
    fn add_retained_bytes(&self, bytes: usize) {
        if self.retained_bytes_ptr != 0 {
            // SAFETY: `retained_bytes_ptr` is a PE-heap `Arc<AtomicU64>`
            // raw pointer from `FrameData`, valid for the device's
            // lifetime (mirrors `coherent_seq_ptr`).
            unsafe { SharedCounter::new(self.retained_bytes_ptr) }
                .fetch_add(bytes as u64, Ordering::AcqRel);
        }
    }

    /// Mirror a `bump_vbib_retained_sub` into the device-shared atomic.
    fn sub_retained_bytes(&self, bytes: usize) {
        if self.retained_bytes_ptr != 0 {
            // SAFETY: see `add_retained_bytes`.
            unsafe { SharedCounter::new(self.retained_bytes_ptr) }
                .fetch_sub(bytes as u64, Ordering::AcqRel);
        }
    }

    /// Intake one API-thread VB/IB retention entry.
    ///
    /// Pairs its `PageBox` with the cache's `MTLBuffer` (if any) and queues
    /// the pair for seq-gated destruction. The cache entry is removed when
    /// its `backing_ptr` matches the retained box — that's the path that
    /// destroys the `MTLBuffer` wrapper. When the cache already holds a
    /// newer backing (mid-frame rename happened inside `ensure_vb`), the
    /// wrapper was already queued there, so only the `PageBox` is attached
    /// here.
    fn intake_vbib_retention(&mut self, entry: NativeVbibRetention) {
        let NativeVbibRetention {
            buffer_id,
            page_box,
            last_submit_seq,
        } = entry;
        let backing_ptr = page_box.as_ptr() as u64;
        let (mtl_buffer, seq) = match self.buffer_cache.get(&buffer_id) {
            // `Staged`: the retained `page_box` is the CPU staging (no GPU
            // wrapper); the thing to destroy is the persistent `Private`
            // device buffer. A `Staged` buffer only ever queues retention
            // on release, so removing the entry here is correct.
            Some(state) if state.is_staged => {
                let removed = self.buffer_cache.remove(&buffer_id).expect("just checked");
                (
                    removed.device_buffer,
                    removed.last_submit_seq.max(last_submit_seq),
                )
            }
            Some(state)
                if state.backing_ptr == backing_ptr
                    && state.backing_generation == page_box.generation() =>
            {
                let removed = self.buffer_cache.remove(&buffer_id).expect("just checked");
                (
                    removed.mtl_buffer,
                    removed.last_submit_seq.max(last_submit_seq),
                )
            }
            // The address matches but the allocation does not: the entry
            // wraps a later backing at the retained one's address, and
            // taking it would destroy a wrapper draws still bind. The
            // ownership rules make this unreachable (a retained box is alive
            // and so cannot share an address with a live one); the check
            // keeps that a local fact rather than a lifetime argument.
            Some(state) if state.backing_ptr == backing_ptr => {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "intake_vbib_retention: buffer {:#x} retired backing {backing_ptr:#x} \
                     generation {} while the cache wraps generation {} at that address; \
                     the cache entry stays",
                    buffer_id.raw(),
                    page_box.generation(),
                    state.backing_generation
                );
                (MetalHandle::NULL, last_submit_seq)
            }
            _ => (MetalHandle::NULL, last_submit_seq),
        };
        self.perf.bump_vbib_retained_add(page_box.len());
        self.add_retained_bytes(page_box.len());
        self.pending_resource_retention
            .push_back(PendingResourceRetention {
                kind: DestroyKind::Buffer,
                handle: mtl_buffer.raw(),
                page_box: Some(RetainedPages::GuestLease(page_box)),
                staging_arc: None,
                seq,
                from_texture: false,
            });
    }

    /// Release or replay every upload the GPU has finished with.
    ///
    /// Reads the retirement counter and the aborted-submit counter as a
    /// pair. `coherent_seq` is loaded first: both unix-side stores are
    /// `Release` with the failure recorded before the retirement, so
    /// observing a retirement guarantees the matching failure is visible.
    /// An upload whose seq retired without a failure at or after it is
    /// released; one whose command buffer aborted is re-emitted into this
    /// frame's leading blits and re-queued under this frame's seq.
    ///
    /// Called at the end of `begin_frame`, after `PassState::reset_frame`:
    /// the replays are frame-leading blits, and the rename-at-overlap
    /// bookkeeping they would otherwise consult still holds the previous
    /// frame's draws until that reset runs.
    fn settle_pending_uploads(&mut self) {
        if self.pending_stage_uploads.is_empty() && self.pending_texture_uploads.is_empty() {
            return;
        }
        let Some((settled, failed)) = self.upload_gate() else {
            return;
        };
        self.settle_stage_uploads(settled, failed);
        self.settle_texture_uploads(settled, failed);
    }

    /// The `(settled_seq, failed_seq)` pair the upload-recovery queues gate on.
    ///
    /// `settled_seq` is the lower of the two retirement counters: `coherent_seq`
    /// for the draw command buffer and `upload_coherent_seq` for the upload
    /// command buffer that actually carries the copies. Both matter because
    /// each counter names only buffers of its own kind that ended, and an
    /// upload buffer's end, with the abort it may record, is not implied by
    /// the draw buffer's. Taking the minimum means an entry is never freed
    /// before the buffer that read it, or the record that would have
    /// condemned it, is in. `None` before the encoder is wired up; the upload
    /// counter is skipped on the defensive path where the leading blits rode
    /// the draw command buffer. The retention drain uses the same pair.
    ///
    /// `coherent_seq` is read first: the unix side records a failure before
    /// bumping either retirement counter and both stores are `Release`, so a
    /// retirement observed here implies the matching failure is visible.
    fn upload_gate(&self) -> Option<(u64, u64)> {
        if self.coherent_seq_ptr == 0 {
            return None;
        }
        // SAFETY: `coherent_seq_ptr` is a PE-heap `Arc<AtomicU64>` raw
        // pointer kept alive by the device-side `Arc`; nonzero here
        // (checked above) means the encoder has been wired up.
        let coherent = unsafe { SharedCounter::new(self.coherent_seq_ptr) }.load(Ordering::Acquire);
        let settled = if self.upload_coherent_seq_ptr == 0 {
            coherent
        } else {
            // SAFETY: same contract as `coherent_seq_ptr`: a device-owned
            // `Arc<AtomicU64>` outliving every frame.
            let upload =
                unsafe { SharedCounter::new(self.upload_coherent_seq_ptr) }.load(Ordering::Acquire);
            coherent.min(upload)
        };
        let failed = if self.failed_seq_ptr == 0 {
            0
        } else {
            // SAFETY: same contract as `coherent_seq_ptr`.
            unsafe { SharedCounter::new(self.failed_seq_ptr) }.load(Ordering::Acquire)
        };
        Some((settled, failed))
    }

    /// Settle the `Staged` VB/IB half of the upload recovery.
    ///
    /// Frees a released entry the way `drain_retired_resource_retention`
    /// does (wrapper destroyed in one bulk destroy call, then the backing offered
    /// to the page-box pool), and subtracts its bytes from the shared
    /// retention total exactly once, so a replayed entry (whose bytes stay
    /// live) is never double-counted in either direction.
    fn settle_stage_uploads(&mut self, settled: u64, failed: u64) {
        if self.pending_stage_uploads.is_empty() {
            return;
        }
        let reissue_seq = self.current_submit_seq;
        let mut freed: Vec<StagedUploadRetry> = Vec::new();
        for (fate, entry) in self.pending_stage_uploads.settle(settled, failed) {
            match fate {
                UploadFate::Reissue if self.reissue_stage_upload(entry.payload()) => {
                    mtld3d_shared::log_once_warn_by!(
                        target: LOG_TARGET,
                        key: failed,
                        "settle_stage_uploads: re-issuing VB/IB uploads discarded by the \
                         aborted submit at seq {failed}; without this the geometry they \
                         carried would stay stale for the rest of the run",
                    );
                    self.pending_stage_uploads.requeue(entry, reissue_seq);
                    continue;
                }
                UploadFate::Abandoned => {
                    mtld3d_shared::log_once_warn_by!(
                        target: LOG_TARGET,
                        key: entry.key(),
                        "settle_stage_uploads: dropping the upload for buffer {:#x} after \
                         {} aborted submits; its geometry stays stale until the game locks \
                         that range again",
                        entry.key(),
                        entry.attempts(),
                    );
                }
                // Acknowledged, or re-issue found no destination left
                // (the game released the buffer): free it either way.
                UploadFate::Released | UploadFate::Reissue => {}
            }
            freed.push(entry.into_payload());
        }
        self.free_stage_upload_transients(freed);
    }

    /// Free the transient wrapper + PE-heap backing of settled `Staged` VB/IB uploads.
    ///
    /// Destroy order mirrors `drain_retired_resource_retention`: every
    /// `MTLBuffer` wrapper goes in one bulk destroy call, and only then do the
    /// backings drop, because Metal holds a `bytesNoCopy` pointer into them
    /// until the wrapper is released. The bytes leave the shared retention
    /// total with them, exactly once per entry.
    fn free_stage_upload_transients(&mut self, retries: Vec<StagedUploadRetry>) {
        if retries.is_empty() {
            return;
        }
        let mut batch = RetiredBatch::default();
        for retry in retries {
            if !retry.transient.is_null() {
                batch.buffers.push(retry.transient.raw());
                self.perf.bump_buffer_destroy();
            }
            self.perf.bump_vbib_retained_sub(retry.page_box.len());
            batch.pages.push(RetainedPages::GuestLease(retry.page_box));
        }
        self.destroyer.destroy(batch);
    }

    /// Free every upload the GPU acknowledged, without replaying anything.
    ///
    /// The retention-cap relief drains (`DrainRetiredNow` and the mid-frame
    /// submit) run outside `begin_frame`, so `frame_blit_commands` belongs
    /// to no frame there and a replay pushed into it would be cleared
    /// unnoticed at the next `begin_frame`. They take only the
    /// acknowledged prefix; anything owing a replay waits for the next
    /// `begin_frame`, one frame later, which is the right trade on a path
    /// that only runs after a GPU abort.
    ///
    /// This is what keeps `memory.vbibRetentionCapMB` relief working: a
    /// `Staged` upload's snapshot is counted in the shared retained-bytes
    /// total, so it has to be freeable from the drain the API thread
    /// triggers when it hits the cap.
    fn release_acknowledged_uploads(&mut self) {
        if self.pending_stage_uploads.is_empty() && self.pending_texture_uploads.is_empty() {
            return;
        }
        let Some((settled, failed)) = self.upload_gate() else {
            return;
        };
        let freed: Vec<StagedUploadRetry> = self
            .pending_stage_uploads
            .release_acknowledged(settled, failed)
            .into_iter()
            .map(mtld3d_core::upload_recovery::PendingUpload::into_payload)
            .collect();
        self.free_stage_upload_transients(freed);
        // Dropping each acknowledged job releases its read guard.
        drop(
            self.pending_texture_uploads
                .release_acknowledged(settled, failed),
        );
    }

    /// Settle the texture half of the upload recovery.
    ///
    /// Cheaper than the VB/IB half: the job holds a read of the texture's
    /// own staging rather than a private snapshot, so a released entry
    /// drops the guard and a replay re-reads the same pages the
    /// original upload did, through a new wrapper unless the level's was
    /// kept for rewrites. When the PE side has since swapped that
    /// `Arc` for a fresh box, the newer upload's own entry orders after this
    /// one under the queue's per-key rule, same as the VB/IB half.
    fn settle_texture_uploads(&mut self, settled: u64, failed: u64) {
        if self.pending_texture_uploads.is_empty() {
            return;
        }
        let reissue_seq = self.current_submit_seq;
        for (fate, entry) in self.pending_texture_uploads.settle(settled, failed) {
            match fate {
                UploadFate::Reissue if self.reissue_texture_upload(entry.payload()) => {
                    mtld3d_shared::log_once_warn_by!(
                        target: LOG_TARGET,
                        key: failed,
                        "settle_texture_uploads: re-issuing texture uploads discarded by the \
                         aborted submit at seq {failed}; without this their mips would keep \
                         whatever was in the texture before",
                    );
                    self.pending_texture_uploads.requeue(entry, reissue_seq);
                }
                UploadFate::Abandoned => {
                    mtld3d_shared::log_once_warn_by!(
                        target: LOG_TARGET,
                        key: entry.key(),
                        "settle_texture_uploads: dropping the upload for texture {:#x} after \
                         {} aborted submits; that mip keeps its previous contents",
                        entry.key(),
                        entry.attempts(),
                    );
                }
                // The replay emitted nothing: the game released the
                // texture, or the blit path declined it. Report it so the
                // API thread restores the mip's dirty state and the next
                // bind schedules the upload again; an entry naming a
                // texture that is gone is dropped at the drain.
                UploadFate::Reissue => {
                    decline_texture_upload(
                        &UploadView::Owned(entry.payload()),
                        "the aborted-submit replay emitted nothing",
                    );
                }
                // Acknowledged: dropping the job releases its staging read.
                UploadFate::Released => {}
            }
        }
    }

    /// Re-emit one discarded texture mip upload into this frame's leading blits.
    ///
    /// Skips the sampled-this-frame rename `run_texture_upload` does: this
    /// runs from `begin_frame` after `PassState::reset_frame`, so no draw of
    /// this frame has sampled the destination yet. Returns `false` when the
    /// texture is gone from the cache (the game released it) or when the
    /// blit path declined to emit anything, both of which make the upload
    /// moot.
    ///
    /// The level's wrapper retires behind the submission that carries the
    /// replay, one kept for rewrites included: here the same pages come back
    /// because of the abort, which says nothing about how often the level is
    /// written.
    fn reissue_texture_upload(&mut self, job: &TextureUploadJob) -> bool {
        let job = UploadView::Owned(job);
        let Some(handle) = self
            .texture_cache
            .get(&job.info().texture_id())
            .map(|state| state.views.linear.raw())
            .filter(|handle| *handle != 0)
        else {
            return false;
        };
        let emitted = if job.depth() > 1 {
            self.run_volume_upload_blit(&job, handle)
        } else {
            self.run_texture_upload_blit::<false>(&job, handle)
        };
        if emitted {
            self.note_upload_write(&job);
            if let Some(wrapper) = take_staging_wrapper(
                &mut self.texture_cache,
                job.info().texture_id(),
                job.staging_index(),
            ) {
                self.park_staging_wrapper(wrapper);
            }
        }
        emitted
    }

    /// Stamp an emitted upload into its texture's write history, if it keeps one.
    ///
    /// The rectangle is the one the upload writes, which for a compressed
    /// rectangle off the block grid is the whole level
    /// (`run_texture_upload_blit` falls back to a full-level copy there).
    fn note_upload_write(&mut self, job: &UploadView<'_>) {
        let info = job.info();
        if job.depth() > 1 || !self.texture_versions.records_writes(info.texture_id()) {
            return;
        }
        let level = job.level();
        let extent = (
            (info.width().max(1) >> level).max(1),
            (info.height().max(1) >> level).max(1),
        );
        let requested = TexelRect::new(
            job.origin_x(),
            job.origin_y(),
            job.region_w(),
            job.region_h(),
        );
        // The same format and grid check the blit path decides its fallback by.
        let compressed = if job.bytes_per_pixel() == 0 {
            map_d3d_format(job.src_d3d_format())
        } else {
            None
        };
        let written = upload_written_rect(requested, extent, compressed.as_ref());
        self.texture_versions.note_write(
            info.texture_id(),
            job.destination_slice(),
            level,
            &written,
        );
    }

    /// Prune the handle-keyed records for a texture being destroyed.
    ///
    /// The retention drains are the one point where an `MTLTexture` handle
    /// stops naming this resource: the GPU has retired every submission that
    /// referenced it, so no pass under construction can name it either, and
    /// the address is about to become available to the next allocation. The
    /// depth snapshot and `StretchRect` scratch copied out of the texture go
    /// with it, on the retention queue.
    fn retire_texture_handle(&mut self, handle: u64) {
        // SAFETY: a `DestroyKind::Texture` retention entry carries the `.raw()`
        // of a `MetalHandle<MTLTextureKind>`, so the value is an `MTLTexture`
        // handle. `unregister_texture` and `forget` only hash it.
        let texture = unsafe { MetalHandle::<MTLTextureKind>::new(handle) };
        self.pass_state.unregister_texture(texture);
        // The address can name the next texture Metal creates, which must not
        // inherit this one's clears.
        self.cleared_targets.forget(texture);
        #[cfg(debug_assertions)]
        self.versioned_handles.remove(&handle);
        let copies =
            take_source_scratch(&mut self.depth_snapshots, &mut self.stretch_scratch, handle);
        for copy in copies.into_iter().flatten() {
            self.pending_resource_retention
                .push_back(PendingResourceRetention {
                    kind: DestroyKind::Texture,
                    handle: copy.raw(),
                    page_box: None,
                    staging_arc: None,
                    seq: self.current_submit_seq,
                    from_texture: false,
                });
        }
    }

    /// Stamp a `StretchRect` into a texture level in the texture's write history.
    ///
    /// An extended device copies a whole surface into a texture level that is
    /// no render target, which keeps a write history; on a plain device the
    /// destination is a render target and this finds no history to stamp.
    /// The copy is queued among the application's passes, after every rename
    /// copy at the head of this submission, and it marks the destination
    /// blit-written, so a later upload of this frame writes after it in the
    /// same stream rather than renaming: stamping here, as the copy is queued,
    /// orders the stamp the way the GPU orders the writes. `regenerates` is an
    /// `AUTOGENMIPMAP` texture's chain following the copy.
    pub fn note_texture_blit_write(
        &mut self,
        texture_id: TextureId,
        (slice, level): (u32, u32),
        rect: &TexelRect,
        regenerates: bool,
    ) {
        self.texture_versions
            .note_write(texture_id, slice, level, rect);
        if regenerates {
            self.texture_versions.note_mip_regeneration(texture_id);
        }
    }

    /// Stop a write the write history of `handle`'s texture would miss.
    ///
    /// `handle` is a destination about to be written outside the upload and
    /// mip-regeneration paths, and that does not record itself in the history
    /// the way `note_texture_blit_write` does for `StretchRect`. A version of
    /// a texture whose preserve copies follow its write history
    /// (`records_every_write`) is never one: D3D9 refuses such a texture as a
    /// render target and as a `ColorFill` destination, and the region-update
    /// and colour write-back paths serve render targets and the back buffer
    /// alone. If it ever were, a later reuse of a spare
    /// would copy only the stamped tiles and drop this write, so builds with
    /// debug assertions stop here instead; production builds compile none of
    /// it.
    #[cfg(debug_assertions)]
    fn assert_unversioned_write(&self, handle: u64, writer: &str) {
        assert!(
            !self.versioned_handles.contains(&handle),
            "{writer} writes texture {handle:#x}, a version whose write history records only \
             uploads and mip regeneration",
        );
    }

    /// Drain resource-retention entries whose seq has retired on the GPU.
    ///
    /// Partitions popped entries by `DestroyKind` and hands them to the
    /// destroyer, which takes a large batch off this thread. A caller that
    /// needs the memory back before it goes on calls [`Destroyer::finish`]
    /// after this. Two kinds of wrapper are destroyed here whatever the size
    /// of the drain: one over a page that goes back to the encoder's recycle
    /// pool, and one over pages only the PE side keeps, which it may free
    /// once a submission that waits for the GPU, and so for this drain, has
    /// returned ([`RetainedPages::Caller`]). Drop order matters either way: the
    /// wrapper destroy fires before the backing drops so Metal releases its
    /// `bytesNoCopy` pointer before the pages return to the allocator. The
    /// wrappers destroyed here go before the batch, since a small batch gives
    /// its pages back at once and can hold those under one of them. Safe to
    /// call with a 0 `coherent_seq_ptr` (no-op before first frame).
    fn drain_retired_resource_retention(&mut self) {
        // Both counters: an entry may be a staging wrapper or a repack plane
        // only the frame's upload command buffer reads, and the draw buffer
        // completing does not stand for the upload buffer's completion. The
        // unix side publishes a frame that uploads nothing on the upload
        // counter too, so the lower of the two keeps moving without uploads.
        let Some((coh, failed)) = self.upload_gate() else {
            return;
        };
        let mut batch = RetiredBatch::default();
        let mut buffers: Vec<u64> = Vec::new();
        let mut drained: Vec<PageBox> = Vec::new();
        while let Some(front) = self.pending_resource_retention.front() {
            if front.seq > coh {
                break;
            }
            let entry = self
                .pending_resource_retention
                .pop_front()
                .expect("checked front");
            let destroyed_here = match entry.page_box {
                Some(RetainedPages::Page(_)) => !entry.from_texture,
                Some(RetainedPages::Caller) => true,
                _ => false,
            };
            if entry.handle != 0 {
                match entry.kind {
                    DestroyKind::Buffer => {
                        if destroyed_here {
                            buffers.push(entry.handle);
                        } else {
                            batch.buffers.push(entry.handle);
                        }
                        // Attribute to the originating subsystem so
                        // each section's `destroys` row reflects only
                        // its own activity. Texture-staging wrapper
                        // destroys (rename + padded + cached_texture
                        // teardown) flow through the same retention
                        // queue as VB/IB, but the perf split mirrors
                        // where the work was scheduled.
                        if entry.from_texture {
                            self.perf.bump_texture_destroy();
                        } else {
                            self.perf.bump_buffer_destroy();
                        }
                    }
                    DestroyKind::Texture => {
                        batch.textures.push(entry.handle);
                        self.perf.bump_texture_destroy();
                        self.retire_texture_handle(entry.handle);
                    }
                    other => {
                        mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                            "drain_retired_resource_retention: unexpected kind {other:?} \
                             — bulk-destroying as single-element call",
                        );
                        destroy_resources_bulk(other, &[entry.handle]);
                    }
                }
            }
            if let Some(ref pb) = entry.page_box {
                self.perf.bump_vbib_retained_sub(pb.len());
            }
            match entry.page_box {
                Some(RetainedPages::Page(page)) if destroyed_here => {
                    self.sub_retained_bytes(page.len());
                    drained.push(page);
                }
                Some(RetainedPages::Caller) | None => {}
                Some(pages) => batch.pages.push(pages),
            }
            batch.staging.extend(entry.staging_arc);
        }
        self.reclaim_texture_versions(coh, failed, &mut batch.textures);
        destroy_resources_bulk(DestroyKind::Buffer, &buffers);
        self.destroyer.destroy(batch);
        // The boxes in `drained` are offered to the recycle pool, whose
        // rejects (disabled, oversize, cap reached) drop to the allocator.
        let pool = &self.pagebox_pool;
        for pb in drained {
            let len = pb.len();
            if pool.recycle(pb).is_none() {
                self.perf.bump_pagebox_pool_recycled(len);
            }
        }
    }

    /// Park every retired texture version the GPU has finished with, and trim aged spares.
    ///
    /// `settled` and `failed` are the drain's gate, the lower of the two
    /// retirement counters and the highest aborted submission read with it;
    /// a version that was live through an abort parks with unknown contents.
    /// Each popped version leaves the handle-keyed records first,
    /// as a destroyed texture does at this drain: it may serve the next
    /// rename under the same addresses, which must not inherit its clears,
    /// its sampled marks or its scratch copies. What the pool turns away and
    /// the spares past their age go to its destroy queue, and a bounded
    /// batch of that queue joins the drain's texture destroys; nothing names
    /// them, since a popped version is in no cache and no command.
    fn reclaim_texture_versions(&mut self, settled: u64, failed: u64, textures: &mut Vec<u64>) {
        // Once per drain: past the pressure line nothing parks and spares
        // go back first.
        self.texture_versions
            .note_allocated(u64::try_from(self.device.currentAllocatedSize()).unwrap_or(u64::MAX));
        while let Some(entry) = self.texture_versions.pop_retired(settled) {
            for handle in entry.views().owned_handles() {
                self.retire_texture_handle(handle.raw());
            }
            self.texture_versions
                .park(entry, failed, self.current_submit_seq);
        }
        self.texture_versions.trim(self.current_submit_seq);
        // A bounded batch: a burst of versions to destroy (a drain that
        // reclaims several frames of renames past the cap, a texture
        // released with many spares) spreads over the next drains instead
        // of stalling this one. Every queued version is already out of every
        // command, so a later destroy is as safe as this one.
        for views in self.texture_versions.take_doomed() {
            self.collect_version_destroy(&views, textures);
        }
    }

    /// Add a version the pool gave back to the drain's texture destroys.
    fn collect_version_destroy(&mut self, views: &TextureViews, textures: &mut Vec<u64>) {
        for handle in views.owned_handles() {
            textures.push(handle.raw());
            self.perf.bump_texture_destroy();
        }
    }

    /// Queue every pooled and retiring texture version for destruction behind this submission.
    ///
    /// For `Reset` and shutdown, which drain the retention queue after a
    /// GPU-idle wait, so the versions go with everything else it holds.
    fn retire_texture_versions(&mut self) {
        for views in self.texture_versions.drain_versions() {
            self.retire_texture_views(&views, MetalHandle::NULL);
        }
    }

    /// Wait for the uploads through `target_seq` to retire, then release what read them.
    ///
    /// The wait covers the draw and the upload command buffers, since the
    /// blit-source reads are gated on the first and the upload jobs on the
    /// lower of the two. A target the GPU already retired waits for nothing.
    /// An upload whose submit aborted keeps its job, and its read, for the
    /// replay the next frame emits.
    fn retire_uploads_through(&mut self, target_seq: u64) {
        if self
            .upload_gate()
            .is_some_and(|(settled, _)| settled < target_seq)
        {
            self.wait_for_gpu_retire(target_seq);
        }
        self.reclaim_retired_blit_retention();
        self.drain_retired_resource_retention();
        self.release_acknowledged_uploads();
    }

    /// Release what a submission that waits for the GPU leaves retired.
    ///
    /// A large batch may still be with the destroying thread on return. A
    /// wrapper over pages only the caller keeps, such as the destination of a
    /// `readback_device_buffer`, is not: the drain destroys it itself. A caller that needs
    /// the memory of the rest sends `DrainRetiredNow` after its submission.
    fn settle_waited_submission(&mut self) {
        self.wait_for_gpu_idle();
        self.drain_retired_resource_retention();
        self.release_acknowledged_uploads();
    }

    /// Release what has retired and return once its memory is back.
    ///
    /// Without a GPU wait: a resource retired behind a submission still in
    /// flight stays queued, since the counters move only when the GPU
    /// completes. The API thread allocates on the answer.
    fn relieve_retention(&mut self) {
        self.drain_retired_resource_retention();
        self.release_acknowledged_uploads();
        self.destroyer.finish();
    }

    /// Release the queued blit-source reads whose `submit_seq` the GPU has retired.
    ///
    /// A recovery job may still read these pages again after the emitted read
    /// retires, so its guard is independent of this queue.
    fn reclaim_retired_blit_retention(&mut self) {
        if self.coherent_seq_ptr == 0 {
            return;
        }
        // SAFETY: `coherent_seq_ptr` is the PE-heap `Arc<AtomicU64>`
        // pointer the device shares with the encoder. The Arc outlives
        // every frame referencing it, so the read is well-defined.
        let coh = unsafe { SharedCounter::new(self.coherent_seq_ptr) }.load(Ordering::Acquire);
        self.blit_retention.reclaim(&mut self.perf, coh);
    }

    /// Lazily wrap a PE-heap staging Box in a Shared `MTLBuffer`.
    ///
    /// Subsequent blits can then read from it. `backing_ptr` and `length`
    /// describe the Box; the cached wrapper is reused until the backing
    /// changes (e.g. the texture's DISCARD/default-contended paths replace
    /// the Arc with a fresh Box), at which point the old wrapper is
    /// destroyed and a fresh one created. An emitted upload retires the
    /// wrapper too (`emit_texture_upload`, `reissue_texture_upload` for a
    /// replay), so between uploads the cache holds only the wrappers of
    /// levels rewritten in place.
    fn get_or_create_staging_buffer(
        &mut self,
        texture_id: TextureId,
        level: usize,
        keepalive: &Arc<PageBox>,
    ) -> u64 {
        let backing_ptr = keepalive.as_ptr() as u64;
        let length = keepalive.len() as u64;
        let (slot_handle, slot_matches) = {
            let Some(state) = self.texture_cache.get(&texture_id) else {
                error!(
                    target: LOG_TARGET,
                    "get_or_create_staging_buffer: texture_id not in cache — MTLTexture must be \
                     created before its staging buffer",
                );
                return 0;
            };
            if level >= state.mip_staging_buffers.len() {
                error!(
                    target: LOG_TARGET,
                    "get_or_create_staging_buffer: level {level} out of range (levels={})",
                    state.mip_staging_buffers.len(),
                );
                return 0;
            }
            let slot = &state.mip_staging_buffers[level];
            (
                slot.handle,
                !slot.handle.is_null() && slot.backing_ptr == backing_ptr && slot.length == length,
            )
        };
        if slot_matches {
            return slot_handle.raw();
        }
        // Either no wrapper yet, or the PE-side staging Box was
        // re-allocated (different pointer or size). Defer the stale
        // wrapper's destroy via the retention queue gated on the
        // current submit seq — blits emitted earlier in this frame
        // reference `slot.handle` in `frame_blit_commands`, which the
        // unix-side `encode_leading_blits` replays at submit time. A
        // synchronous destroy would free it under them. The stale
        // slot's `keepalive` Arc travels with the retention entry so
        // the wrapper outlives the backing it was wrapping.
        if let Some(stale) = take_staging_wrapper(&mut self.texture_cache, texture_id, level) {
            self.park_staging_wrapper(stale);
        }
        let desc = BufferCreateDesc {
            backing_ptr,
            length,
            id: texture_id.raw(),
            storage_mode: StorageMode::Shared,
            kind: BufferKind::TexStaging,
        };
        let mut handle = MetalHandle::<MTLBufferKind>::NULL;
        let status = self.batch_create_buffers(
            core::slice::from_ref(&desc),
            core::slice::from_mut(&mut handle),
        );
        let Some(state) = self.texture_cache.get_mut(&texture_id) else {
            error!(
                target: LOG_TARGET,
                "get_or_create_staging_buffer: texture_id vanished from cache mid-call",
            );
            return 0;
        };
        if status != 0 || handle.is_null() {
            error!(
                target: LOG_TARGET,
                "get_or_create_staging_buffer: CreateBuffer failed \
                 (texture_id={texture_id:#x}, level={level}, length={length})",
            );
            state.mip_staging_buffers[level] = MipStagingBuffer::default();
            return 0;
        }
        let slot = &mut state.mip_staging_buffers[level];
        *slot = MipStagingBuffer::created(handle, backing_ptr, length, Arc::clone(keepalive), slot);
        self.perf.bump_staging_wrapper_create();
        handle.raw()
    }

    /// The wrapper an upload reads its source through: its level's, or its snapshot chunk's.
    fn upload_source_buffer(&mut self, job: &UploadView<'_>) -> u64 {
        if job.snapshot_offset().is_some() {
            return self.get_or_create_snapshot_buffer(job.staging().backing());
        }
        self.get_or_create_staging_buffer(
            job.info().texture_id(),
            job.staging_index(),
            job.staging().backing(),
        )
    }

    /// Lazily wrap an upload-snapshot chunk in a Shared `MTLBuffer`, one wrapper per chunk.
    ///
    /// Keyed by the chunk's page generation, which names the allocation
    /// rather than its address. A key whose wrapper no longer matches the
    /// pages it wraps is retired behind the current submission like a
    /// texture's stale staging wrapper.
    fn get_or_create_snapshot_buffer(&mut self, keepalive: &Arc<PageBox>) -> u64 {
        let backing_ptr = keepalive.as_ptr() as u64;
        let length = keepalive.len() as u64;
        let key = keepalive.generation();
        if let Some(slot) = self.snapshot_wrappers.get(&key)
            && !slot.handle.is_null()
            && slot.backing_ptr == backing_ptr
            && slot.length == length
        {
            return slot.handle.raw();
        }
        if let Some(stale) = self.snapshot_wrappers.remove(&key)
            && !stale.handle.is_null()
        {
            self.park_staging_wrapper(stale);
        }
        let desc = BufferCreateDesc {
            backing_ptr,
            length,
            id: 0,
            storage_mode: StorageMode::Shared,
            kind: BufferKind::TexStaging,
        };
        let mut handle = MetalHandle::<MTLBufferKind>::NULL;
        let status = self.batch_create_buffers(
            core::slice::from_ref(&desc),
            core::slice::from_mut(&mut handle),
        );
        if status != 0 || handle.is_null() {
            error!(
                target: LOG_TARGET,
                "get_or_create_snapshot_buffer: CreateBuffer failed (generation={key}, \
                 length={length})",
            );
            return 0;
        }
        self.snapshot_wrappers.insert(
            key,
            MipStagingBuffer::created(
                handle,
                backing_ptr,
                length,
                Arc::clone(keepalive),
                &MipStagingBuffer::default(),
            ),
        );
        self.perf.bump_staging_wrapper_create();
        handle.raw()
    }

    /// Queue a staging wrapper's destroy behind the current submission, keepalive included.
    ///
    /// Blits and upload passes emitted earlier in this frame name the
    /// wrapper, so it is destroyed only once both counters pass this
    /// submission, and its `keepalive` drops after the destroy, never under
    /// a wrapper Metal still holds.
    fn park_staging_wrapper(&mut self, wrapper: MipStagingBuffer) {
        self.perf.bump_staging_wrapper_retire();
        self.pending_resource_retention
            .push_back(PendingResourceRetention {
                kind: DestroyKind::Buffer,
                handle: wrapper.handle.raw(),
                page_box: None,
                staging_arc: wrapper.keepalive,
                seq: self.current_submit_seq,
                from_texture: true,
            });
    }

    /// Execute borrowed upload fields, retaining owned recovery state after emission.
    ///
    /// # Safety
    /// The record must come from the authentic admitted frame. Its page and feedback
    /// descriptors are adopted exactly once, and their PE owners remain retained until
    /// native completion. The record remains immutable throughout this call.
    ///
    /// # Errors
    /// Rejects invalid texture fields, upload flags or retained lease descriptors.
    pub unsafe fn run_texture_record_upload(
        &mut self,
        record: &TextureUploadRecord,
    ) -> Result<(), WireError> {
        use mtld3d_core::encoder_data::UploadTextureOpFlags;
        TextureView::Record(&record.texture).validate()?;
        let flags = u8::try_from(record.mip_flags)
            .ok()
            .and_then(UploadTextureOpFlags::from_bits)
            .ok_or(WireError::InvalidValue)?;
        if record.release_staging > 1 {
            return Err(WireError::InvalidValue);
        }
        // A snapshot source is a box in a shared chunk: its shape and span are
        // checked against the chunk the lease names before anything is adopted.
        if flags.contains(UploadTextureOpFlags::SNAPSHOT) {
            record.validate_snapshot(record.page.wire_fields()[2])?;
        } else if record.source_offset != 0 {
            return Err(WireError::InvalidValue);
        }
        // SAFETY: the admitted frame retains the unique page lease through final completion.
        let staging = unsafe { record.page.adopt_read()? };
        // SAFETY: this command uniquely adopts the retained feedback and completion cells.
        let redirty = unsafe { record.redirty.adopt()? };
        let view = UploadView::Record {
            record,
            staging: &staging,
            redirty: &redirty,
        };
        let ordered = flags.contains(UploadTextureOpFlags::ORDERED);
        let emitted = if ordered {
            self.emit_texture_upload::<true>(&view)
        } else {
            self.emit_texture_upload::<false>(&view)
        };
        if emitted {
            // Recovery outlives the borrowed command region, so retain only its required state.
            let info = view.info().to_owned();
            let job = UploadView::record_recovery(record, info, staging, redirty);
            self.pending_texture_uploads
                .push(record.texture.id, self.current_submit_seq, job);
        }
        if flags.contains(UploadTextureOpFlags::REGENERATE_MIPMAPS) {
            // An ordered upload lands between application passes, so the
            // chain it regenerates follows it there rather than leading the
            // frame from the level 0 it replaces.
            let mip_texture = TextureId::from_raw(record.mip_texture);
            if ordered {
                self.run_generate_mipmaps_ordered(mip_texture);
            } else {
                self.run_generate_mipmaps(mip_texture);
            }
        }
        Ok(())
    }

    fn emit_texture_upload<const ORDERED: bool>(&mut self, job: &UploadView<'_>) -> bool {
        let mut handle = self.get_or_create_texture_view(&job.info());
        if handle == 0 {
            mtld3d_shared::log_once_warn_by!(
                target: LOG_TARGET,
                key: job.info().texture_id().raw(),
                "run_texture_upload: texture {:#x} handle creation failed",
                job.info().texture_id().raw(),
            );
            decline_texture_upload(job, "no destination texture");
            return false;
        }
        // Per-draw texture versioning: this blit lands in the frame-head
        // leading phase, so if a draw earlier this frame already sampled
        // the texture, writing into the live MTLTexture would rewrite
        // what that draw reads (its per-draw D3D9 state would collapse
        // to frame-final). Rename instead — later draws resolve the
        // fresh handle, the earlier draw keeps the old one.
        //
        // SAFETY: `handle` is the non-null MTLTexture handle just
        // returned by the cache.
        let sampled = self
            .pass_state
            .texture_sampled_this_frame(unsafe { MetalHandle::new(handle) });
        // Only uploads already requiring a version check the ordered-write
        // set. Prefix upload passes do not belong to that set. Color writes
        // after an ordered conversion stay on the same handle: closing the
        // application pass orders earlier readers before this upload without
        // a new allocation or preservation copy. Packed depth keeps its
        // existing RESZ version policy. A shared texture always takes that
        // path once sampled: it keeps its one storage, which the runtime that
        // created it goes on using, so it is never renamed. Its CPU writes
        // arrive ordered; an unordered one is the bind-time retry of a
        // declined upload.
        let shared = job
            .info()
            .create_flags()
            .contains(TextureCreateFlags::SHARED);
        let ordered = ORDERED
            || (sampled
                && (shared
                    || self.pass_state.texture_written_by_blit_this_frame(
                        // SAFETY: handle is the live texture resolved above.
                        unsafe { MetalHandle::new(handle) },
                    )));
        let ordered_color = ordered
            && mtld3d_core::depth_texture::PackedDepth::from_d3d(job.src_d3d_format()).is_none();
        if !ORDERED && sampled && !ordered_color {
            if shared {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "run_texture_upload: a packed-depth upload into shared texture {:#x} after a \
                     draw sampled it; the texture is not renamed, so that draw may read the \
                     uploaded texels",
                    job.info().texture_id().raw(),
                );
            } else {
                handle = self.rename_sampled_texture(job, handle, ordered);
                if handle == 0 {
                    decline_texture_upload(job, "the sampled-texture rename found no destination");
                    return false;
                }
            }
        }
        // Volume (3D) textures take a dedicated full-box path; 2D textures
        // keep the original hot-path blit untouched.
        let emitted = if job.depth() > 1 {
            self.run_volume_upload_blit(job, handle)
        } else if ordered {
            self.run_texture_upload_blit::<true>(job, handle)
        } else {
            self.run_texture_upload_blit::<false>(job, handle)
        };
        if emitted {
            if ordered_color {
                // SAFETY: handle is the live destination resolved above.
                self.pass_state
                    .note_ordered_texture_write(unsafe { MetalHandle::new(handle) });
            }
            self.note_upload_write(job);
            // The subresource reached the command stream, so its decline
            // record (if it had one) has served its purpose and its retry
            // budget goes back, and a level that was holding its staging for
            // this answer may let it go.
            job.redirty().note_emitted(job.emitted_answer());
            // A cached wrapper would keep the pages of a level whose staging
            // the PE side drops on this answer, and would wait with every
            // other level's for the texture's release.
            if let Some(wrapper) = take_uploaded_staging_wrapper(
                &mut self.texture_cache,
                job.info().texture_id(),
                job.staging_index(),
            ) {
                self.park_staging_wrapper(wrapper);
            }
        } else {
            decline_texture_upload(job, "the blit path emitted nothing");
        }
        emitted
    }

    /// Redirect an upload that hit an already-sampled texture to another `MTLTexture`.
    ///
    /// Rename-at-overlap, the texture analogue of `apply_stage_upload`'s
    /// device-buffer rename. The new version is the texture's newest spare
    /// in `texture_versions` when it has one, a version an earlier rename
    /// retired and the GPU has finished with, and a fresh allocation
    /// otherwise. Mips the upload does not fully rewrite are carried over
    /// with `copyFromTexture` blits; they append to `frame_blit_commands`
    /// *before* the caller's upload blit, so the stream order is: earlier
    /// uploads → old, copies old → new, this upload → new. The dominant case
    /// — a single-mip texture with a full-mip upload — carries nothing over.
    /// A spare of a texture that keeps a write history receives only the
    /// box of tiles written since it retired (`TextureVersions::preserve_plan`),
    /// so a sprite rewritten at one corner copies that corner, not the level;
    /// a fresh texture or a spare of unknown contents receives every level.
    /// The old version retires behind this frame's submission, which holds
    /// the draws that sampled it, and becomes a spare once the GPU has
    /// finished that submission.
    ///
    /// Returns the new handle, the old handle on allocation failure
    /// (mirrors the buffer rename's fallback: one draw may glitch this
    /// frame, but dropping the upload would persist stale content), or
    /// 0 only if the caller should abort.
    fn rename_sampled_texture(
        &mut self,
        job: &UploadView<'_>,
        old_handle: u64,
        ordered: bool,
    ) -> u64 {
        let info = job.info();
        let texture_id = info.texture_id();
        let desc = self.texture_desc_from_view(&info);
        let records = records_every_write(&desc, info.usage_flags());
        let spare = self.texture_versions.take_spare(
            texture_id,
            VersionShape::of(&desc),
            records,
            self.current_submit_seq,
        );
        let (views, held_writes) = if let Some(spare) = spare {
            spare.into_parts()
        } else {
            let mut views = TextureViews::EMPTY;
            let status = self.batch_create_textures(
                core::slice::from_ref(&desc),
                core::slice::from_mut(&mut views),
            );
            if status != 0 || views.linear.is_null() {
                if mtld3d_core::depth_texture::PackedDepth::from_d3d(job.src_d3d_format()).is_some()
                {
                    error!(target: LOG_TARGET, "rename_sampled_texture: depth allocation failed, upload deferred");
                    return 0;
                }
                error!(
                    target: LOG_TARGET,
                    "rename_sampled_texture: fresh CreateTexture failed, uploading into the \
                     live texture (one already-emitted draw may sample too-new content this frame)"
                );
                return old_handle;
            }
            (views, None)
        };
        let fresh = views.linear;

        let Some(state) = self.texture_cache.get_mut(&texture_id) else {
            error!(target: LOG_TARGET, "rename_sampled_texture: missing cache entry");
            self.retire_texture_views(&views, MetalHandle::NULL);
            return old_handle;
        };
        let old_views = core::mem::replace(&mut state.views, views);
        self.pass_state.unregister_srgb_twin(old_views.srgb);
        self.pass_state.register_texture_views(&state.views);

        // A cube rename replaces every face and mip, so preserve each
        // subresource except the one this job fully rewrites. A partial
        // rectangle needs the old content underneath on its own face too.
        let mip_w = (info.width().max(1) >> job.level()).max(1);
        let mip_h = (info.height().max(1) >> job.level()).max(1);
        let is_volume = info.create_flags().contains(TextureCreateFlags::TYPE_3D);
        let mip_depth = (info.depth().max(1) >> job.level()).max(1);
        let full_cover = (!is_volume || job.depth() >= mip_depth)
            && job.origin_x() == 0
            && job.origin_y() == 0
            && job.region_w() >= mip_w
            && job.region_h() >= mip_h;
        // A write ordered among application passes must complete before its
        // untouched pixels are preserved. The caller places the following
        // upload in this same stream, including for a full overwrite.
        if ordered {
            self.end_current_pass("ordered_texture_preserve");
        }
        // A fresh texture, or a spare of unknown contents, takes every level
        // whole; a known spare takes what was written since it retired.
        let footprint = UploadFootprint::new(job.destination_slice(), job.level(), full_cover);
        let plan = self.texture_versions.preserve_plan(
            texture_id,
            &VersionShape::of(&desc),
            held_writes,
            &footprint,
        );
        for copy in &plan {
            let (slice, level) = (copy.slice(), copy.level());
            let lw = (info.width().max(1) >> level).max(1);
            let lh = (info.height().max(1) >> level).max(1);
            let mut preserve = if is_volume {
                BlitCommand::copy_texture_to_texture_full_volume_mip(
                    old_handle,
                    fresh.raw(),
                    level,
                    lw,
                    lh,
                    (info.depth().max(1) >> level).max(1),
                )
            } else if let Some(region) = copy.region() {
                BlitCommand::copy_texture_to_texture_sub_rect(&CopyTextureSubRectInfo {
                    src_texture: old_handle,
                    dst_texture: fresh.raw(),
                    mip_level: level,
                    dst_mip_level: level,
                    src_slice: slice,
                    dst_slice: slice,
                    src_origin_x: region.x(),
                    src_origin_y: region.y(),
                    dst_origin_x: region.x(),
                    dst_origin_y: region.y(),
                    region_w: region.width(),
                    region_h: region.height(),
                })
            } else {
                BlitCommand::copy_texture_to_texture_full_mip(
                    old_handle,
                    fresh.raw(),
                    level,
                    lw,
                    lh,
                )
            };
            preserve.src_slice = slice;
            preserve.dst_slice = slice;
            if ordered {
                self.pass_state.push_pending_leading_blit(preserve);
            } else {
                self.pass_state.note_stencil_blit(&preserve);
                self.frame_blit_commands.push(preserve);
            }
        }
        #[cfg(debug_assertions)]
        if records {
            self.versioned_handles.insert(old_handle);
            self.versioned_handles.insert(fresh.raw());
        }

        // Earlier commands retain their original aliases through GPU
        // retirement; the drain parks the version once that has passed.
        self.texture_versions
            .retire(texture_id, old_views, self.current_submit_seq);
        self.perf.bump_texture_gpu_rename();
        fresh.raw()
    }

    /// `D3DUSAGE_AUTOGENMIPMAP` path: regenerate mips 1..N from the just-uploaded mip 0.
    ///
    /// Called on the encoder thread from the closure pushed by
    /// `texture::schedule_upload` (after upload), and from
    /// `IDirect3DBaseTexture9::GenerateMipSubLevels` (explicit game
    /// trigger). The blit is appended to `frame_blit_commands` right after
    /// the mip-0 `CopyBufferToTexture`, so the unix side replays
    /// `generateMipmapsForTexture` inside the frame's own shared
    /// upload command buffer, after any render pass that uploaded level 0.
    /// Render-target writes use `run_generate_mipmaps_ordered` instead,
    /// because their regeneration belongs between application passes.
    pub fn run_generate_mipmaps(&mut self, texture_id: TextureId) {
        let Some(state) = self.texture_cache.get(&texture_id) else {
            // Texture has no MTL backing yet (no draw has bound it) —
            // mipgen will run on the upload that precedes the first
            // draw, so skipping here is fine.
            return;
        };
        if state.views.linear.is_null() {
            return;
        }
        self.frame_blit_commands
            .push(BlitCommand::generate_mipmaps(state.views.linear.raw()));
        self.texture_versions.note_mip_regeneration(texture_id);
    }

    /// Regenerate an autogen texture's mip chain in the *ordered* stretch-rect blit stream.
    ///
    /// After the current render pass, not the leading `frame_blit_commands`.
    /// Used when the level-0 modification was itself an ordered op — a
    /// `StretchRect` copy or a render/clear into the texture as a render
    /// target — so the regen must follow it rather than lead the frame.
    pub fn run_generate_mipmaps_ordered(&mut self, texture_id: TextureId) {
        let Some(state) = self.texture_cache.get(&texture_id) else {
            return;
        };
        if state.views.linear.is_null() {
            return;
        }
        let handle = state.views.linear.raw();
        // A render target cleared (or drawn) without a following draw leaves the
        // clear stashed as a pending load-action; materialize it onto the (still
        // current) attachment first so the regen reads the cleared level 0.
        self.pass_state.flush_pending_clears();
        self.pass_state.note_texture_read(state.views.linear);
        self.end_current_pass("autogen_rt_regen");
        self.push_stretch_rect_blit(BlitCommand::generate_mipmaps(handle));
        self.texture_versions.note_mip_regeneration(texture_id);
    }

    /// Blit-based 2D upload.
    ///
    /// A job the GPU upload pass takes diverts to it up front; the rest
    /// reuse the per-mip staging `MTLBuffer` (wrapping the game's staging
    /// `PageBox`) and emit a `BlitCopyBufferToTexture` against the frame's
    /// leading blit pass.
    fn run_texture_upload_blit<const ORDERED: bool>(
        &mut self,
        job: &UploadView<'_>,
        texture_handle: u64,
    ) -> bool {
        if let Some(format) =
            mtld3d_core::depth_texture::PackedDepth::from_d3d(job.src_d3d_format())
        {
            return self.run_depth_upload_blit(job, texture_handle, &format);
        }
        if let Some(outcome) = self.try_texture_upload_pass::<ORDERED>(job, texture_handle) {
            return outcome;
        }
        let _t = mtld3d_core::perf::CycleAddTimer::start(self.op_sub_cycles_ptr(OpSub::TexRaw));
        let backing_length = job.staging().backing().len() as u64;
        if backing_length == 0 {
            return false;
        }
        // A snapshot holds the box alone, its first row at the offset.
        let snapshot = job.snapshot_offset();

        // Compute the blit descriptor against the staging buffer's
        // src_pitch stride. The format's block height is carried through
        // alongside `info` because a Metal blit is measured in block rows,
        // not pixel rows: it turns `region_h` into the row count the GPU
        // actually reads, both for the alignment-pad repack below and for
        // the slice size the copy is given.
        let staging_buffer_handle = self.upload_source_buffer(job);
        if staging_buffer_handle == 0 {
            return false;
        }

        let (info, block_height) = if job.bytes_per_pixel() == 0 {
            // Compressed (BC1/2/3). Sub-rect must land on the block
            // grid; otherwise fall back to a full-mip blit from the
            // start of the staging buffer. Both variants are correct
            // because the staging preserves every byte the game wrote.
            let fmt = map_d3d_format(job.src_d3d_format())
                .expect("compressed format already mapped at CreateTexture");
            let bw = fmt.block_width();
            let bh = fmt.block_height();
            let bb = fmt.block_bytes();
            let mip_w = (job.info().width().max(1) >> job.level()).max(1);
            let mip_h = (job.info().height().max(1) >> job.level()).max(1);
            let aligned = fmt.rect_on_block_grid(
                (job.origin_x(), job.origin_y()),
                (job.region_w(), job.region_h()),
                (mip_w, mip_h),
            );
            if aligned {
                let block_x = job.origin_x() / bw;
                let block_y = job.origin_y() / bh;
                let buffer_offset = snapshot.map_or_else(
                    || {
                        u64::from(block_y) * u64::from(job.src_pitch())
                            + u64::from(block_x) * u64::from(bb)
                    },
                    u64::from,
                );
                let info = CopyBufferToTextureInfo {
                    buffer_handle: staging_buffer_handle,
                    buffer_offset,
                    bytes_per_row: job.src_pitch(),
                    texture_handle,
                    destination_slice: job.destination_slice(),
                    mip_level: job.level(),
                    origin_x: job.origin_x(),
                    origin_y: job.origin_y(),
                    region_w: job.region_w(),
                    region_h: job.region_h(),
                    depth: 1,
                    bytes_per_image: 0,
                };
                (info, bh)
            } else if snapshot.is_some() {
                // A snapshot holds the box alone, so there is no whole level to
                // fall back to; record validation rejects this shape first.
                mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                    "run_texture_upload_blit: a snapshot upload off the block grid has no \
                     whole-level source → upload declined",
                );
                return false;
            } else {
                mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                    "run_texture_upload_blit: compressed sub-rect ({}+{},{}+{}) unaligned to {}×{} block grid → full-mip fallback",
                    job.origin_x(),
                    job.region_w(),
                    job.origin_y(),
                    job.region_h(),
                    bw,
                    bh,
                );
                let info = CopyBufferToTextureInfo {
                    buffer_handle: staging_buffer_handle,
                    buffer_offset: 0,
                    bytes_per_row: job.src_pitch(),
                    texture_handle,
                    destination_slice: job.destination_slice(),
                    mip_level: job.level(),
                    origin_x: 0,
                    origin_y: 0,
                    region_w: mip_w,
                    region_h: mip_h,
                    depth: 1,
                    bytes_per_image: 0,
                };
                (info, bh)
            }
        } else {
            // Uncompressed path. Sub-rect offset is
            // origin_y * pitch + origin_x * bpp bytes into the Box, or the
            // snapshot's own offset.
            let buffer_offset = snapshot.map_or_else(
                || {
                    u64::from(job.origin_y()) * u64::from(job.src_pitch())
                        + u64::from(job.origin_x()) * u64::from(job.bytes_per_pixel())
                },
                u64::from,
            );
            let info = CopyBufferToTextureInfo {
                buffer_handle: staging_buffer_handle,
                buffer_offset,
                bytes_per_row: job.src_pitch(),
                texture_handle,
                destination_slice: job.destination_slice(),
                mip_level: job.level(),
                origin_x: job.origin_x(),
                origin_y: job.origin_y(),
                region_w: job.region_w(),
                region_h: job.region_h(),
                depth: 1,
                bytes_per_image: 0,
            };
            (info, 1)
        };
        let num_blit_rows = mtld3d_shared::blit_geometry::block_rows(info.region_h, block_height);

        // `copyFromBuffer:toTexture:` requires `sourceBytesPerRow` to
        // be ≥ `device.minimumLinearTextureAlignmentForPixelFormat`
        // (16 on Apple Silicon). Bottom-of-chain mips (BC1 1×1 = 8
        // bytes, BGRA8 1×1 = 4 bytes, …) trip it. Apple Silicon happens
        // to tolerate the violation today but the behaviour is
        // officially undefined. Repack the affected rows into a
        // transient padded MTLBuffer and aim the blit there.
        let info = if info.bytes_per_row < self.gpu_caps.min_linear_texture_align {
            match self.repack_blit_source_padded(job.staging().backing(), &info, num_blit_rows) {
                Some(padded_info) => padded_info,
                None => return false,
            }
        } else {
            info
        };

        // Single-slice (`depth == 1`) copy: `bytes_per_image` is the slice's
        // block-row count times the *final* (post-padding) row stride. For a
        // compressed level that is `block_height` times smaller than the
        // pixel-row product.
        let info = CopyBufferToTextureInfo {
            bytes_per_image: mtld3d_shared::blit_geometry::bytes_per_image(
                info.bytes_per_row,
                info.region_h,
                block_height,
            ),
            ..info
        };
        let command = BlitCommand::copy_buffer_to_texture(&info);
        // CPU conversions and writes into render targets obey API order
        // relative to earlier reads and writes, clears included: a clear still
        // waiting for a pass would otherwise land on top of the copy as the
        // next pass's load action. Ordinary uploads retain the frame-leading
        // path.
        if ORDERED {
            self.flush_pending_clears();
            self.end_current_pass("ordered_upload");
            self.pass_state.push_pending_leading_blit(command);
        } else {
            self.frame_blit_commands.push(command);
        }
        // Counts every successful blit-path upload (padded subset
        // included) — the total texture uploads per frame.
        self.perf.bump_texture_blit_upload();
        // Retain the staging Box for the GPU's view of this frame —
        // even on the padded path the source bytes were just copied
        // out, but keeping the read guard is conservative and uniform.
        // `blit_retention` releases this read once
        // `coherent_seq >= submit_seq`; the caller's own guard in
        // `pending_texture_uploads` outlives it by however long the
        // upload takes to be acknowledged.
        self.hold_upload_source(job);
        true
    }

    /// Hold a read of an upload's source for the GPU's view of this frame.
    ///
    /// The gauge counts the bytes the copy reads: the whole staging, or a
    /// snapshot's span of its shared chunk.
    fn hold_upload_source(&mut self, job: &UploadView<'_>) {
        let bytes = usize::try_from(job.source_len()).expect("an upload source fits usize");
        self.blit_retention
            .hold(PageBoxRead::new(Arc::clone(job.staging().backing())), bytes);
    }

    /// Volume (3D) full-box upload.
    ///
    /// Copies the level's whole staging box (`depth` contiguous slices,
    /// each `slice_pitch` bytes) into the 3D `MTLTexture`. Kept separate
    /// from `run_texture_upload_blit` so the 2D hot path is untouched;
    /// volumes always re-upload the whole box on Unlock (the staging
    /// retains every byte the game wrote, so a full-box copy subsumes any
    /// sub-box lock), which keeps the origin / sub-rect bookkeeping
    /// trivial.
    ///
    /// `lock_box` sizes a slice as `row_pitch * ceil(mip_h / block_h)` with
    /// no inter-slice gap, so the slices are contiguous in the box — a
    /// single `depth`-slice `copyFromBuffer` with `bytesPerImage =
    /// slice_pitch` reads them all. When `row_pitch` is below Metal's
    /// `minimumLinearTextureAlignmentForPixelFormat`, a format the upload
    /// pass cannot write (compressed, or carrying a sampler swizzle) has
    /// every row across every slice repacked to the padded stride (the rows
    /// being contiguous makes this a single `region_rows * depth` repack),
    /// and `bytes_per_image` widens to `padded_pitch * region_rows`.
    fn run_volume_upload_blit(&mut self, job: &UploadView<'_>, texture_handle: u64) -> bool {
        if let Some(outcome) = self.try_texture_upload_pass::<false>(job, texture_handle) {
            return outcome;
        }
        let _t = mtld3d_core::perf::CycleAddTimer::start(self.op_sub_cycles_ptr(OpSub::TexRaw));
        let backing_length = job.staging().backing().len() as u64;
        if backing_length == 0 {
            return false;
        }
        let src_pitch = job.src_pitch();
        let slice_pitch = job.slice_pitch();
        let depth = job.depth().max(1);
        // Rows per slice (block-rows for compressed): `slice_pitch` is
        // exactly `src_pitch * block_rows`, so recover it by division.
        let region_rows = slice_pitch.checked_div(src_pitch).unwrap_or(0);
        if region_rows == 0 {
            return false;
        }
        let mip_w = (job.info().width().max(1) >> job.level()).max(1);
        let mip_h = (job.info().height().max(1) >> job.level()).max(1);

        let staging_buffer_handle = self.get_or_create_staging_buffer(
            job.info().texture_id(),
            job.staging_index(),
            job.staging().backing(),
        );
        if staging_buffer_handle == 0 {
            return false;
        }

        let info = CopyBufferToTextureInfo {
            buffer_handle: staging_buffer_handle,
            buffer_offset: 0,
            bytes_per_row: src_pitch,
            texture_handle,
            destination_slice: 0,
            mip_level: job.level(),
            origin_x: 0,
            origin_y: 0,
            region_w: mip_w,
            region_h: mip_h,
            depth,
            bytes_per_image: slice_pitch,
        };

        // Same `minimumLinearTextureAlignmentForPixelFormat` requirement as
        // the 2D path. Repack every row across every slice — the slices are
        // contiguous, so `region_rows * depth` covers the whole box — and
        // widen the slice stride to the padded row stride.
        let info = if info.bytes_per_row < self.gpu_caps.min_linear_texture_align {
            let total_rows = region_rows.saturating_mul(depth);
            match self.repack_blit_source_padded(job.staging().backing(), &info, total_rows) {
                Some(mut padded_info) => {
                    padded_info.bytes_per_image =
                        padded_info.bytes_per_row.saturating_mul(region_rows);
                    padded_info
                }
                None => return false,
            }
        } else {
            info
        };

        self.frame_blit_commands
            .push(BlitCommand::copy_buffer_to_texture(&info));
        self.perf.bump_texture_blit_upload();
        self.hold_upload_source(job);
        true
    }

    /// Which upload-pass decode this job takes, or `None` for the blit path.
    ///
    /// An expansion has no blit form and always takes the pass. A verbatim
    /// copy takes it only when the staging row pitch is under Metal's linear
    /// texture alignment, which is what a blit copy cannot accept; above it
    /// the blit is the cheaper write.
    fn upload_pass_decode(&self, job: &UploadView<'_>) -> Option<UploadDecode> {
        mtld3d_core::upload_pass::upload_pass_decode(
            job.src_d3d_format(),
            job.info().pixel_format(),
            job.src_pitch(),
            self.gpu_caps.min_linear_texture_align,
        )
    }

    /// Run the upload as a GPU pass when it takes one, reporting whether the caller is done.
    ///
    /// `None` means the job belongs on the blit path: either it never took
    /// the pass, or the pass declined a verbatim copy (a pipeline-create
    /// failure) and the blit's CPU repack can still write it. `Some` is the
    /// result the caller returns; a declined expansion is `Some(false)`,
    /// because no blit can widen those texels.
    fn try_texture_upload_pass<const ORDERED: bool>(
        &mut self,
        job: &UploadView<'_>,
        texture_handle: u64,
    ) -> Option<bool> {
        let decode = self.upload_pass_decode(job)?;
        if self.run_texture_upload_pass::<ORDERED>(job, texture_handle, decode) {
            return Some(true);
        }
        if mtld3d_core::upload_pass::is_expansion(decode) {
            mtld3d_shared::log_once_warn_by!(
                target: LOG_TARGET,
                key: job.info().texture_id().raw(),
                "run_texture_upload: the upload pass declined a texel-widening expansion for \
                 texture {:#x}; no blit can widen those texels, so the mip keeps its previous \
                 contents until the upload is retried",
                job.info().texture_id().raw(),
            );
            return Some(false);
        }
        None
    }

    /// GPU upload pass: write one dirty region into the texture with a render quad.
    ///
    /// Serves the two upload shapes `copyFromBuffer:toTexture:` cannot take.
    /// A source narrower than the `Bgra8Unorm` texture behind it has no
    /// verbatim copy at all: 24-bit R8G8B8. The widening happens in the
    /// fragment function, which writes D3D channel order and forces alpha
    /// opaque for the formats that store none. A mip whose row pitch
    /// is below `min_linear_texture_align` has no legal blit source pitch:
    /// the fragment function addresses the staging by texel, so the pitch is
    /// just a multiplier.
    ///
    /// The staging keeps its D3D layout (Lock semantics and upload-abort
    /// replay both read it) and is wrapped in the same cached per-mip
    /// `MTLBuffer` the blit path uses. Handles the 2D dirty-rect shape and
    /// a cube face in one pass, and the volume whole-box shape
    /// (`job.depth() > 1`) in one pass per slice.
    fn run_texture_upload_pass<const ORDERED: bool>(
        &mut self,
        job: &UploadView<'_>,
        texture_handle: u64,
        decode: UploadDecode,
    ) -> bool {
        let _t = mtld3d_core::perf::CycleAddTimer::start(self.op_sub_cycles_ptr(OpSub::TexRaw));
        let backing_length = job.staging().backing().len() as u64;
        if backing_length == 0 || job.bytes_per_pixel() != decode.bytes_per_texel() {
            return false;
        }
        // One pass per depth plane, and `pass_flags` carries the plane: a
        // deeper volume would wrap onto the planes below it.
        if job.depth() > PassDescriptor::MAX_COLOR_SLICE + 1 {
            mtld3d_shared::log_once_warn_by!(
                target: LOG_TARGET,
                key: job.info().texture_id().raw(),
                "run_texture_upload_pass: volume {:#x} is {} planes deep, past the {} an upload \
                 pass can address; declining the upload",
                job.info().texture_id().raw(),
                job.depth(),
                PassDescriptor::MAX_COLOR_SLICE + 1,
            );
            return false;
        }
        let pipeline = self.get_or_create_upload_pipeline(job.info().pixel_format());
        if pipeline == 0 {
            return false;
        }
        let staging_buffer_handle = self.upload_source_buffer(job);
        if staging_buffer_handle == 0 {
            return false;
        }
        let mip_w = (job.info().width().max(1) >> job.level()).max(1);
        let mip_h = (job.info().height().max(1) >> job.level()).max(1);
        let depth = job.depth().max(1);
        let emit = UploadPassInputs {
            pipeline,
            depth_state: self.get_or_create_depth_stencil(&DepthStencilSnapshot::inert(), false),
            staging_buffer_handle,
            texture_handle,
            format: job.info().pixel_format(),
            level: job.level(),
            mip_size: (mip_w, mip_h),
            src_pitch: job.src_pitch(),
            decode,
        };
        if depth > 1 {
            // Volumes re-upload the whole box on Unlock and their slices are
            // contiguous in it, so slice `s` starts `s * slice_pitch` in.
            for slice in 0..depth {
                self.emit_upload_pass::<ORDERED>(
                    &emit,
                    slice,
                    (0, 0, mip_w, mip_h),
                    slice.saturating_mul(job.slice_pitch()),
                );
            }
        } else {
            // Clamp the dirty rect into the mip: the viewport is not clamped
            // on the unix side the way the scissor is.
            let w = job.region_w().min(mip_w.saturating_sub(job.origin_x()));
            let h = job.region_h().min(mip_h.saturating_sub(job.origin_y()));
            // The fragment function addresses the source by destination
            // texel, so a snapshot holding the box alone moves the base back
            // by the box's origin.
            let base = job.snapshot_offset().map_or(0, |offset| {
                mtld3d_core::upload_pass::snapshot_pass_base(
                    offset,
                    (job.origin_x(), job.origin_y()),
                    job.src_pitch(),
                    decode.bytes_per_texel(),
                )
            });
            self.emit_upload_pass::<ORDERED>(
                &emit,
                job.destination_slice(),
                (job.origin_x(), job.origin_y(), w, h),
                base,
            );
        }

        mtld3d_shared::log_once_info!(
            target: LOG_TARGET,
            "texture upload pass in use: uploads a blit cannot express (texel widening, \
             row pitch under the {}-byte linear texture alignment) render into the destination",
            self.gpu_caps.min_linear_texture_align,
        );
        self.perf.bump_texture_blit_upload();
        self.perf.bump_texture_expand_upload();
        // The pass reads the staging at command-buffer execution time, long
        // after this returns; hold the Box for the GPU's view of the frame.
        self.hold_upload_source(job);
        true
    }

    /// Splice one slice's upload pass into the frame.
    ///
    /// `rect` is the dirty region in destination texels, `base_offset` the
    /// byte offset of the slice inside the staging slab. A 2D upload writes
    /// the rect at the coordinates it already occupies in the staging, so
    /// the fragment function derives its source address from the destination
    /// position alone and `base_offset` is zero; a volume slice carries its
    /// own base.
    fn emit_upload_pass<const ORDERED: bool>(
        &mut self,
        emit: &UploadPassInputs,
        slice: u32,
        rect: (u32, u32, u32, u32),
        base_offset: u32,
    ) {
        let (x, y, w, h) = rect;
        if w == 0 || h == 0 {
            return;
        }
        let mut args = [0u8; RGBA_BYTE_LEN as usize];
        for (i, v) in [
            base_offset,
            emit.src_pitch,
            emit.decode.wire(),
            emit.decode.bytes_per_texel(),
        ]
        .iter()
        .enumerate()
        {
            args[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let args_ptr = self.scratch.alloc(&args);
        let mut cmds = core::mem::take(&mut self.upload_pass_commands);
        cmds.clear();
        cmds.push(Command::set_render_pipeline_state(emit.pipeline));
        cmds.push(Command::set_depth_stencil_state(emit.depth_state));
        cmds.push(Command::set_scissor_rect(x, y, w, h));
        cmds.push(Command::set_fragment_bytes_at(args_ptr, RGBA_BYTE_LEN, 0));
        cmds.push(Command::set_fragment_buffer(
            emit.staging_buffer_handle,
            0,
            1,
        ));
        cmds.push(Command::draw_primitives(PrimitiveType::Triangle, 0, 3));
        let target = UploadPassTarget {
            // SAFETY: `texture_handle` is the live MTLTexture address the
            // caller resolved out of the texture cache.
            texture: unsafe { MetalHandle::<MTLTextureKind>::new(emit.texture_handle) },
            subresource: (slice, emit.level),
            size: emit.mip_size,
            format: emit.format,
            rect,
        };
        if ORDERED {
            self.flush_pending_clears();
            self.end_current_pass("ordered_upload_pass");
        }
        let leading_blits = if ORDERED {
            self.pass_state.take_pending_leading_blits()
        } else {
            core::mem::take(&mut self.frame_blit_commands)
        };
        self.pass_state
            .push_upload_pass_with_order::<ORDERED>(&target, &cmds, leading_blits);
        self.upload_pass_commands = cmds;
    }

    /// Repack `num_blit_rows` source rows from `staging` into a transient `PageBox`.
    ///
    /// Source rows sit at `info.buffer_offset` / `info.bytes_per_row`
    /// stride; the transient box's row stride is
    /// `gpu_caps.min_linear_texture_align`. Wraps that `PageBox` in a fresh
    /// `MTLBuffer`, queues both for retire, and returns an updated `info`
    /// aimed at the new buffer. Returns `None` on `CreateBuffer` failure, and
    /// when the rows asked for do not end inside the staging's logical bytes:
    /// a compressed level counted in texel rows instead of block rows asks
    /// for `block_height` times what the level holds, and the span is checked
    /// before any source pointer is formed.
    ///
    /// Why this exists: the staging `PageBox` is sized to D3D's
    /// per-mip pitch, which for tiny mips (1×1 BGRA8 = 4 bytes,
    /// 1-block BC1 = 8 bytes) is below
    /// `minimumLinearTextureAlignmentForPixelFormat:`. The Metal blit
    /// spec says behaviour is undefined in that case, even where a device
    /// tolerates it.
    fn repack_blit_source_padded(
        &mut self,
        staging: &Arc<PageBox>,
        info: &CopyBufferToTextureInfo,
        num_blit_rows: u32,
    ) -> Option<CopyBufferToTextureInfo> {
        let src_pitch = info.bytes_per_row as usize;
        let padded_pitch = self.gpu_caps.min_linear_texture_align as usize;
        debug_assert!(padded_pitch > src_pitch);
        let source_end = mtld3d_shared::blit_geometry::source_rows_end(
            info.buffer_offset,
            info.bytes_per_row,
            num_blit_rows,
        );
        if source_end.is_none_or(|end| end > staging.logical_len() as u64) {
            error!(
                target: LOG_TARGET,
                "repack_blit_source_padded: {num_blit_rows} rows of {src_pitch} bytes from offset \
                 {} end at {source_end:?}, past the {} staging bytes; upload declined",
                info.buffer_offset,
                staging.logical_len(),
            );
            return None;
        }

        // Snap buffer_offset to the start of its row; the within-row
        // offset (origin_x * bpp / block_x * block_bytes) is preserved
        // verbatim into the padded layout since each padded row begins
        // with a verbatim copy of the source row.
        let abs_offset =
            usize::try_from(info.buffer_offset).expect("buffer offset fits host address space");
        let start_row = abs_offset / src_pitch;
        let intra_row_offset = abs_offset - start_row * src_pitch;

        let padded_size = padded_pitch
            .checked_mul(num_blit_rows as usize)
            .expect("padded blit-source size overflow");
        let mut padded = PageBox::new_uninit(padded_size);
        // SAFETY: `start_row * src_pitch` is at most `source_end`, checked
        // above against the staging's logical length.
        let src_base = unsafe { staging.as_ptr().add(start_row * src_pitch) };
        let dst_base = padded.as_mut_ptr();
        for row in 0..num_blit_rows as usize {
            // SAFETY: `src_base + row * src_pitch` covers `src_pitch` bytes
            // below `source_end`, inside the staging; `dst_base + row * padded_pitch`
            // covers `padded_pitch >= src_pitch` bytes within the just-
            // allocated `padded` slab. Source and dest are disjoint slabs.
            let src_row = unsafe { src_base.add(row * src_pitch) };
            // SAFETY: dst offset stays within `padded_size`.
            let dst_row = unsafe { dst_base.add(row * padded_pitch) };
            // SAFETY: both pointers and the byte count are valid as above.
            unsafe { core::ptr::copy_nonoverlapping(src_row, dst_row, src_pitch) };
        }

        let padded_ptr = padded.as_ptr() as u64;
        let padded_len = padded.len() as u64;
        let desc = BufferCreateDesc {
            backing_ptr: padded_ptr,
            length: padded_len,
            id: 0,
            storage_mode: StorageMode::Shared,
            kind: BufferKind::Repack,
        };
        let mut padded_handle = MetalHandle::<MTLBufferKind>::NULL;
        let status = self.batch_create_buffers(
            core::slice::from_ref(&desc),
            core::slice::from_mut(&mut padded_handle),
        );
        if status != 0 || padded_handle.is_null() {
            error!(
                target: LOG_TARGET,
                "repack_blit_source_padded: CreateBuffer failed (status={status:#x}, \
                 src_pitch={src_pitch}, padded_pitch={padded_pitch}, num_blit_rows={num_blit_rows}, \
                 padded_size={padded_size}, padded_len={}, padded_ptr={padded_ptr:#x})",
                padded.len(),
            );
            return None;
        }

        // Hand both the wrapper and the PageBox to the frame's
        // retention queue — destroy fires after the GPU retires the
        // submit_seq we'll stamp in `submit`. Order matters: the
        // wrapper must drop first so Metal releases its
        // `bytesNoCopy` pointer before the PageBox dealloc returns
        // pages to the allocator.
        // Account the PageBox into `vbib_retained_bytes` so the
        // drain's matching `_sub` doesn't silently underreport (the
        // counter is named for VB/IB but tracks every PageBox sitting
        // in the shared retention queue). Bump the operation count
        // separately so the perf summary makes the padding-path
        // frequency visible.
        self.perf.bump_vbib_retained_add(padded.len());
        self.add_retained_bytes(padded.len());
        self.perf.bump_texture_blit_padded_upload();
        self.pending_resource_retention
            .push_back(PendingResourceRetention {
                kind: DestroyKind::Buffer,
                handle: padded_handle.raw(),
                page_box: Some(RetainedPages::Page(padded)),
                staging_arc: None,
                seq: self.current_submit_seq,
                from_texture: true,
            });

        Some(CopyBufferToTextureInfo {
            buffer_handle: padded_handle.raw(),
            buffer_offset: intra_row_offset as u64,
            bytes_per_row: u32::try_from(padded_pitch)
                .expect("Metal min_linear_texture_align fits u32"),
            ..*info
        })
    }

    /// Upload `rows` into the standalone colour `MTLTexture` `color_handle`.
    ///
    /// `rows` is `src_stride * height` bytes of the source's own rows; this is
    /// the write-back of the back buffer's `GetDC` or `LockRect` page, whose
    /// rows carry the row pitch every host-visible surface store uses. Copies the rows into a fresh
    /// page-aligned `PageBox` (padding each row up to
    /// `min_linear_texture_align` if the source stride is below it), wraps
    /// that in a transient `MTLBuffer`, appends a `CopyBufferToTexture` to the
    /// frame's leading blit pass, and retires both after the GPU retires this
    /// frame. The bytes are *copied* here (the caller's staging is not aliased
    /// across the API/encoder boundary).
    pub fn upload_bytes_to_color_handle(
        &mut self,
        color_handle: u64,
        rows: &[u8],
        width: u32,
        height: u32,
        src_stride: u32,
    ) {
        if color_handle == 0 || width == 0 || height == 0 || src_stride == 0 {
            return;
        }
        #[cfg(debug_assertions)]
        self.assert_unversioned_write(color_handle, "a colour-surface write-back");
        let Some((buffer_handle, bytes_per_row)) =
            self.stage_color_rows("upload_bytes_to_color_handle", rows, height, src_stride)
        else {
            return;
        };
        let info = CopyBufferToTextureInfo {
            buffer_handle,
            buffer_offset: 0,
            bytes_per_row,
            texture_handle: color_handle,
            destination_slice: 0,
            mip_level: 0,
            origin_x: 0,
            origin_y: 0,
            region_w: width,
            region_h: height,
            // Single-slice 2D copy: `bytes_per_image == bytes_per_row *
            // region_h`, matching the blit's pre-existing implicit value.
            depth: 1,
            bytes_per_image: bytes_per_row.saturating_mul(height),
        };
        self.frame_blit_commands
            .push(BlitCommand::copy_buffer_to_texture(&info));
        // SAFETY: `color_handle` is a non-null `MTLTexture` handle (checked
        // above), the colour texture the write-back targets; it is only hashed.
        let texture = unsafe { MetalHandle::<MTLTextureKind>::new(color_handle) };
        self.pass_state.note_blit_written(texture);
        self.perf.bump_texture_blit_upload();
    }

    /// Write rows into a region of a colour surface or of one level of a texture.
    ///
    /// The destination is a render-target surface or the back buffer, written
    /// by `UpdateSurface`, or a level of a render-target texture `render.scale`
    /// shrinks, written by any CPU path into its staging; `color_handle` is
    /// its `MTLTexture`. D3D9 orders the write after every call before it, so
    /// a `Clear` still waiting for a pass lands first, the open pass ends, and
    /// the copy rides the next pass's leading blits like a `StretchRect` does.
    /// A destination `render.scale` shrinks takes the rows into a scratch at
    /// their own extent first and resamples them into the converted rect with
    /// the blit quad, which a scaling `StretchRect` uses too.
    pub fn update_color_region(
        &mut self,
        color_handle: u64,
        region: &ColorRegionUpdate,
        rows: &[u8],
    ) {
        let (width, height) = region.extent;
        if color_handle == 0 || width == 0 || height == 0 || region.bytes_per_row == 0 {
            return;
        }
        #[cfg(debug_assertions)]
        self.assert_unversioned_write(color_handle, "a colour region update");
        self.flush_pending_clears();
        self.end_current_pass("update_color_region");
        let Some((buffer_handle, bytes_per_row)) =
            self.stage_color_rows("update_color_region", rows, height, region.bytes_per_row)
        else {
            return;
        };
        let copy_into = |texture_handle: u64, mip_level: u32, (origin_x, origin_y): (u32, u32)| {
            BlitCommand::copy_buffer_to_texture(&CopyBufferToTextureInfo {
                buffer_handle,
                buffer_offset: 0,
                bytes_per_row,
                texture_handle,
                destination_slice: 0,
                mip_level,
                origin_x,
                origin_y,
                region_w: width,
                region_h: height,
                depth: 1,
                bytes_per_image: bytes_per_row.saturating_mul(height),
            })
        };
        if region.scale.is_identity() {
            self.push_stretch_rect_blit(copy_into(color_handle, region.level, region.origin));
            return;
        }
        let Some((scratch, scratch_w, scratch_h)) =
            self.stretch_scratch_texture(color_handle, region.extent, region.format)
        else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "a CPU write: no {width}x{height} {:?} scratch to resample a region into a \
                 scaled surface or texture level through; the region is dropped",
                region.format
            );
            return;
        };
        self.push_stretch_rect_blit(copy_into(scratch, 0, (0, 0)));
        let (x, y, w, h) = TargetExtent::new(region.scale, region.logical, region.texture).rect(
            region.origin.0,
            region.origin.1,
            width,
            height,
        );
        // The quad maps the converted rect onto the rows' own `width` x
        // `height`, and a linear tap past the rows would read whatever an
        // earlier, larger region left in the scratch. Per axis the outermost
        // destination texel centre maps to `n - n / (2 * m)` for `n` rows
        // drawn over `m` texels, at or inside the last row's centre exactly
        // when `m <= n`. A surface or level 0 always has that: the scale is
        // at most one, so `round(s * x2) - round(s * x1) <= x2 - x1`. A deeper
        // level can miss it by a texel: its far edge pins to Metal's halving
        // of the scaled base, which at a scale of 0.77 or more can be a
        // texel wider than the scale of the level's reported extent, so a
        // region a few texels from that edge can come out one texel wider than
        // its rows. Such a region is magnified and point-sampled, whose taps
        // stay on the rows' own texels.
        let filter = if w > width || h > height {
            mtld3d_types::D3DTEXF_POINT
        } else {
            mtld3d_types::D3DTEXF_LINEAR
        };
        self.stretch_blit_scaled(
            &BlitSide {
                handle: scratch,
                rect: StretchRegion {
                    x: 0,
                    y: 0,
                    w: width,
                    h: height,
                },
                dims: (scratch_w, scratch_h),
                mip: 0,
                slice: None,
                msaa: MetalHandle::NULL,
                msaa_srgb: MetalHandle::NULL,
                sample_count: 1,
            },
            &BlitSide {
                handle: color_handle,
                rect: StretchRegion { x, y, w, h },
                dims: region.texture,
                mip: region.level,
                slice: None,
                msaa: MetalHandle::NULL,
                msaa_srgb: MetalHandle::NULL,
                sample_count: 1,
            },
            region.format,
            mtld3d_core::stretch_rect::BlitDecode::None,
            filter,
        );
    }

    /// Copy `height` rows of `src_stride` bytes into a fresh staging `MTLBuffer` a blit can read.
    ///
    /// Returns the buffer's handle and its row stride. The rows land in a
    /// page-aligned `PageBox` (padding each row up to
    /// `min_linear_texture_align` if the source stride is below it), which a
    /// transient `MTLBuffer` wraps; both retire after the GPU retires this
    /// frame. The bytes are *copied* here (the caller's staging is not aliased
    /// across the API/encoder boundary). `caller` names the entry point in the
    /// failure lines.
    fn stage_color_rows(
        &mut self,
        caller: &str,
        rows: &[u8],
        height: u32,
        src_stride: u32,
    ) -> Option<(u64, u32)> {
        let src_stride = src_stride as usize;
        // `copyFromBuffer:toTexture:` requires `sourceBytesPerRow` ≥
        // `minimumLinearTextureAlignmentForPixelFormat:`; pad narrow rows up.
        let padded_stride = src_stride.max(self.gpu_caps.min_linear_texture_align as usize);
        let Some(padded_size) = padded_stride.checked_mul(height as usize) else {
            error!(target: LOG_TARGET, "{caller}: staging size overflow");
            return None;
        };
        if rows.len() < src_stride.saturating_mul(height as usize) {
            error!(
                target: LOG_TARGET,
                "{caller}: source slice {} shorter than {src_stride}*{height}",
                rows.len(),
            );
            return None;
        }
        // `bytesNoCopy` needs page-aligned backing, so the rows must land in a
        // `PageBox` (re-packing the source rows into the padded stride).
        let mut staging = PageBox::new_uninit(padded_size);
        let dst_base = staging.as_mut_ptr();
        let src_base = rows.as_ptr();
        for row in 0..height as usize {
            // SAFETY: the source row `[row*src_stride, +src_stride)` is in
            // bounds (`rows.len() >= src_stride * height`, checked above).
            let src_row = unsafe { src_base.add(row * src_stride) };
            // SAFETY: the dest row `[row*padded_stride, +src_stride)` is
            // within `staging` (`padded_stride >= src_stride`, alloc has
            // `padded_size = padded_stride * height` bytes).
            let dst_row = unsafe { dst_base.add(row * padded_stride) };
            // SAFETY: both pointers and the byte count are valid per above, and
            // `rows` / `staging` are distinct allocations (disjoint copy).
            unsafe { core::ptr::copy_nonoverlapping(src_row, dst_row, src_stride) };
        }

        let staging_len = staging.len() as u64;
        let desc = BufferCreateDesc {
            backing_ptr: staging.as_ptr() as u64,
            length: staging_len,
            id: 0,
            storage_mode: StorageMode::Shared,
            kind: BufferKind::Repack,
        };
        let mut staging_handle = MetalHandle::<MTLBufferKind>::NULL;
        let status = self.batch_create_buffers(
            core::slice::from_ref(&desc),
            core::slice::from_mut(&mut staging_handle),
        );
        if status != 0 || staging_handle.is_null() {
            error!(
                target: LOG_TARGET,
                "{caller}: CreateBuffer failed (status={status:#x}, len={staging_len})",
            );
            return None;
        }

        // Retire the wrapper + PageBox after the GPU retires this frame — the
        // blit reads them at command-buffer execution. Wrapper first so Metal
        // releases its `bytesNoCopy` pointer before the PageBox frees.
        self.perf.bump_vbib_retained_add(staging.len());
        self.add_retained_bytes(staging.len());
        self.pending_resource_retention
            .push_back(PendingResourceRetention {
                kind: DestroyKind::Buffer,
                handle: staging_handle.raw(),
                page_box: Some(RetainedPages::Page(staging)),
                staging_arc: None,
                seq: self.current_submit_seq,
                from_texture: true,
            });
        Some((
            staging_handle.raw(),
            u32::try_from(padded_stride).expect("padded stride fits u32"),
        ))
    }

    /// Upload `rows` at their own extent, then resample them into a smaller colour texture.
    ///
    /// The resizing counterpart of [`Self::upload_bytes_to_color_handle`], for
    /// the back buffer's `ReleaseDC` and `UnlockRect` write-back under a
    /// `render.scale` below 100%. The rows land in a
    /// scratch texture at the extent they describe,
    /// which the blit-quad pipeline then samples across the destination with a
    /// linear filter, the same resample a scaling `StretchRect` runs. The
    /// upload rides the frame's leading blit pass and the quad is a render pass
    /// after it, so the two are ordered without a barrier of their own.
    ///
    /// Declines, once, when the scratch cannot be created: the destination
    /// keeps the pixels the GPU already holds, which is what an unresampled
    /// direct copy could not have given it either.
    pub fn upload_bytes_resampled(&mut self, target: &ResampledUpload, rows: &[u8]) {
        let (src_w, src_h) = target.logical;
        let (dst_w, dst_h) = target.texture;
        if target.color_handle == 0 || src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return;
        }
        let scratch = self.ensure_dc_write_back_scratch(src_w, src_h, target.format);
        if scratch == 0 {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "ReleaseDC write-back: no {src_w}x{src_h} scratch texture to resample \
                 through, GDI's drawing is dropped"
            );
            return;
        }
        self.upload_bytes_to_color_handle(scratch, rows, src_w, src_h, target.bytes_per_row);
        let src = BlitSide {
            handle: scratch,
            rect: StretchRegion {
                x: 0,
                y: 0,
                w: src_w,
                h: src_h,
            },
            dims: (src_w, src_h),
            mip: 0,
            slice: None,
            msaa: MetalHandle::NULL,
            msaa_srgb: MetalHandle::NULL,
            sample_count: 1,
        };
        let dst = BlitSide {
            handle: target.color_handle,
            rect: StretchRegion {
                x: 0,
                y: 0,
                w: dst_w,
                h: dst_h,
            },
            dims: (dst_w, dst_h),
            mip: 0,
            slice: None,
            msaa: target.msaa,
            msaa_srgb: target.msaa_srgb,
            sample_count: target.sample_count,
        };
        self.stretch_blit_scaled(
            &src,
            &dst,
            target.format,
            mtld3d_core::stretch_rect::BlitDecode::None,
            mtld3d_types::D3DTEXF_LINEAR,
        );
    }

    /// Get, or build, the scratch texture [`Self::upload_bytes_resampled`] stages through.
    ///
    /// Returns 0 when Metal declines the texture. One slot rather than a map:
    /// only a surface at the reported back-buffer size takes the scale at all,
    /// so the extent asked for changes at `Reset` and never per frame, and a
    /// replacement retires the previous texture on the seq-gated queue instead
    /// of accumulating entries.
    fn ensure_dc_write_back_scratch(
        &mut self,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> u64 {
        if self.dc_write_back_scratch_key == (width, height, format)
            && !self.dc_write_back_scratch.is_null()
        {
            return self.dc_write_back_scratch.raw();
        }
        let desc = TextureCreateDesc {
            tex_id: 0,
            width,
            height,
            depth: 1,
            levels: 1,
            pixel_format: format,
            storage_mode: StorageMode::Private,
            flags: TextureCreateFlags::empty(),
            swizzle_r: Swizzle::Red,
            swizzle_g: Swizzle::Green,
            swizzle_b: Swizzle::Blue,
            swizzle_a: Swizzle::Alpha,
            // Sampled by the blit quad and written by a buffer copy; neither
            // needs the render-target usage bit, which the unix side adds only
            // on request.
            usage_flags: TextureUsage::empty(),
        };
        let mut views = TextureViews::EMPTY;
        let status = self.batch_create_textures(
            core::slice::from_ref(&desc),
            core::slice::from_mut(&mut views),
        );
        let handle = views.linear;
        if status != 0 || handle.is_null() {
            return 0;
        }
        self.retire_texture_views(&views, handle);
        if !self.dc_write_back_scratch.is_null() {
            self.pending_resource_retention
                .push_back(PendingResourceRetention {
                    kind: DestroyKind::Texture,
                    handle: self.dc_write_back_scratch.raw(),
                    page_box: None,
                    staging_arc: None,
                    seq: self.current_submit_seq,
                    from_texture: true,
                });
        }
        self.dc_write_back_scratch = handle;
        self.dc_write_back_scratch_key = (width, height, format);
        handle.raw()
    }

    /// Queue each owned view once, except a handle transferred to a scratch cache.
    fn retire_texture_views(&mut self, views: &TextureViews, keep: MetalHandle<MTLTextureKind>) {
        for handle in views.owned_handles().filter(|&handle| handle != keep) {
            self.pending_resource_retention
                .push_back(PendingResourceRetention {
                    kind: DestroyKind::Texture,
                    handle: handle.raw(),
                    page_box: None,
                    staging_arc: None,
                    seq: self.current_submit_seq,
                    from_texture: true,
                });
        }
    }

    /// Remove a texture from the cache and park its Metal handles on the retention queue.
    ///
    /// The `MTLTexture` + every per-mip staging `MTLBuffer` wrapper go on
    /// `pending_resource_retention` gated on the current submit seq. Called
    /// from `texture_release` when the D3D9 refcount hits 0. Synchronous
    /// destroy would race against `BlitCommand`s pushed earlier in this frame
    /// that still reference these handles in `dst_handle` / `src_handle`; the
    /// drain destroys them only after `coherent_seq >= seq`. The
    /// `texture_destroys` counter is bumped at drain time, not here, so
    /// it tracks "actually destroyed", not "scheduled".
    pub fn destroy_cached_texture(&mut self, texture_id: TextureId) {
        if let Some(state) = self.texture_cache.remove(&texture_id) {
            let seq = self.current_submit_seq;
            debug!(
                target: LOG_TARGET,
                "texture {:#x} left the encoder cache; its storage retires behind submission {seq}",
                texture_id.raw()
            );
            self.pass_state.unregister_srgb_twin(state.views.srgb);
            // `into_iter` so each slot's `keepalive` Arc moves into the
            // retention entry — the `MTLBuffer` wrapper must outlive
            // the page-backing it wraps via `bytesNoCopy`.
            for s in state.mip_staging_buffers {
                if !s.handle.is_null() {
                    self.park_staging_wrapper(s);
                }
            }
            self.retire_texture_views(&state.views, MetalHandle::NULL);
        }
        // A shared texture's table entry goes with it, whether or not a draw
        // ever created it here. The retirement above holds the cache's own
        // retain of the storage until the GPU is past this submission, so the
        // table's can go now.
        if let Some(record) = &self.record {
            record.shared_textures().release(texture_id.raw());
        }
        // Its spares join the pool's destroy queue, which the drain takes
        // in batches; its versions still retiring are destroyed when the
        // drain pops them.
        self.texture_versions.forget_texture(texture_id);
    }

    /// Retire the device buffer of a VB/IB released without a CPU backing.
    ///
    /// Ordered after every upload and draw of this frame that used the
    /// buffer, each of which recorded its submission in the entry, a draw
    /// that still waits for its pipeline included. The destroy waits for the
    /// last of them, and for `after`, the submission the release names.
    /// `counted` bytes count toward the retention cap until then. A buffer
    /// without an entry has nothing to retire.
    pub fn destroy_cached_buffer(&mut self, buffer_id: BufferId, after: u64, counted: u64) {
        if let Some(mut entry) = take_released_buffer(&mut self.buffer_cache, buffer_id, after) {
            let counted = usize::try_from(counted).expect("a buffer's length");
            if counted != 0 {
                self.perf.bump_vbib_retained_add(counted);
                self.add_retained_bytes(counted);
                entry.page_box = Some(RetainedPages::Freed(counted));
            }
            debug!(
                target: LOG_TARGET,
                "buffer {:#x} left the encoder cache; its device buffer retires behind submission {}",
                buffer_id.raw(),
                entry.seq
            );
            self.pending_resource_retention.push_back(entry);
        }
    }

    /// Look up or create an `MTLSamplerState` for the given D3D9 sampler state.
    ///
    /// Key + params both come from `mtld3d_core::sampler_state` so the static
    /// invariant "key ⊇ consumed fields" holds by construction.
    ///
    /// `is_compare` flips the sampler into the D3D9 hardware-shadow PCF
    /// variant: same min/mag/mip/address state but `compareFunction =
    /// LessEqual` on the descriptor, distinct cache entry, used when the
    /// matching texture slot is bound to a depth-format texture
    /// (sampleable shadow map). The MSL emitter pairs this with a
    /// `sample_compare` call site keyed on the same `depth_sampler_mask`.
    pub fn get_or_create_sampler(
        &mut self,
        stage: u32,
        sampler_state: &[u32; SAMPLER_STATE_COUNT],
        is_compare: bool,
        force_point: bool,
    ) -> u64 {
        if !force_point
            && let Some(Some(memo)) = self.sampler_resolve_memo.get(stage as usize)
            && memo.is_compare == is_compare
            && memo.state == *sampler_state
        {
            return memo.handle;
        }
        let mut snapshot = sampler_state::snapshot_from_state(sampler_state, is_compare);
        if force_point {
            snapshot.force_point_filter();
        }
        let key = sampler_state::key_from_snapshot(&snapshot);
        let lodbias_raw = sampler_state[D3DSAMP_MIPMAPLODBIAS as usize];
        let dedup = (u64::from(stage) << 56) ^ (u64::from(lodbias_raw) << 24) ^ key.raw();
        mtld3d_shared::log_once_trace_by!(
            target: SAMPLER_TRACE_TARGET, key: dedup,
            "sampler diag stage={stage} key={key:#x} cmp={cmp} srgb={srgb} min={min} mag={mag} mip={mip} addrU={au} addrV={av} addrW={aw} aniso={aniso} maxmip={mml} lodbias=0x{lb:08x}({lf:.3})",
            cmp = u8::from(is_compare),
            srgb = u8::from(snapshot.flags.contains(sampler_state::SamplerFlags::SRGB_TEXTURE)),
            min = snapshot.min_filter,
            mag = snapshot.mag_filter,
            mip = snapshot.mip_filter,
            au = snapshot.address_u, av = snapshot.address_v, aw = snapshot.address_w,
            aniso = snapshot.max_anisotropy,
            mml = snapshot.max_mip_level,
            lb = lodbias_raw, lf = f32::from_bits(lodbias_raw),
        );
        if let Some(&handle) = self.sampler_cache.get(&key) {
            if !force_point {
                self.memoize_sampler_resolve(stage, sampler_state, is_compare, handle.raw());
            }
            return handle.raw();
        }
        let description = sampler_state::description_from_snapshot(&snapshot, key);
        let Some(sampler) = crate::metal::create_sampler_state(&self.device, &description) else {
            error!(target: LOG_TARGET, "encoder: CreateSamplerState failed");
            return 0;
        };
        self.sampler_cache.insert(key, sampler);
        if !force_point {
            self.memoize_sampler_resolve(stage, sampler_state, is_compare, sampler.raw());
        }
        sampler.raw()
    }

    /// Stash a successful sampler resolve in the per-stage memo.
    ///
    /// Failed creates (handle 0) never land here, so they keep retrying.
    fn memoize_sampler_resolve(
        &mut self,
        stage: u32,
        sampler_state: &[u32; SAMPLER_STATE_COUNT],
        is_compare: bool,
        handle: u64,
    ) {
        if let Some(slot) = self.sampler_resolve_memo.get_mut(stage as usize) {
            *slot = Some(SamplerResolveMemo {
                state: *sampler_state,
                is_compare,
                handle,
            });
        }
    }

    /// Drain every cache and retention queue through direct native bulk destruction.
    ///
    /// Called from the encoder thread on `EncoderMessage::Shutdown` *before*
    /// the loop exits — the `Arc<AtomicU64>` backing `coherent_seq` lives
    /// inside `DeviceInner` and is freed by the API thread once
    /// `device_inner.shutdown()` joins our thread; we must finish reading it
    /// before returning.
    fn shutdown_cleanup(&mut self) {
        mtld3d_shared::crumb!("phase:SdEnter");
        // Every build a worker runs lands in the caches collected below, or
        // its handles would outlive the device; one no worker started is
        // dropped. The workers exit once the queue closes.
        self.finish_compiles(true);
        self.compile_queue.close();
        for handle in self.compile_threads.drain(..) {
            if handle.join().is_err() {
                error!(target: LOG_TARGET, "encoder: compile worker panicked during shutdown");
            }
        }
        self.pending_libs.clear();
        self.pending_pipelines.clear();
        // 1. Collect live-cache handles into local Vecs. Pure-Rust walks
        //    overlap the GPU's final command buffers finishing up.
        let mut buffers = cached_buffer_handles(&self.buffer_cache);
        let mut textures: Vec<u64> = Vec::new();

        for state in self.texture_cache.values() {
            for slot in &state.mip_staging_buffers {
                if !slot.handle.is_null() {
                    buffers.push(slot.handle.raw());
                }
            }
            textures.extend(state.views.owned_handles().map(MetalHandle::raw));
        }
        buffers.extend(
            self.snapshot_wrappers
                .values()
                .filter(|slot| !slot.handle.is_null())
                .map(|slot| slot.handle.raw()),
        );

        let pipelines: Vec<u64> = self.pipeline_cache.ready().map(MetalHandle::raw).collect();
        // The body table owns each library and function once, however many
        // keys route to it; the workers have joined, so no build can still
        // add to it.
        let owned = self.bodies.drain_ready();
        let libraries: Vec<u64> = owned
            .iter()
            .filter_map(|h| (!h.library.is_null()).then_some(h.library.raw()))
            .collect();
        let functions: Vec<u64> = owned
            .iter()
            .filter_map(|h| (!h.func.is_null()).then_some(h.func.raw()))
            .collect();
        let samplers: Vec<u64> = self.sampler_cache.values().map(|h| h.raw()).collect();
        let depth_states: Vec<u64> = self.depth_stencil_cache.values().map(|h| h.raw()).collect();

        // 2. Drain retention + GPU-idle wait. Shared with reset_cleanup.
        //    The visibility-pool drain hands us `(PageBox, handle, seq)`
        //    triples — `held` outlives the bulk destroys below so
        //    `MTLBuffer`s never outlive their `bytesNoCopy` backings
        //    (owned `PageBox` and `Arc<PageBox>` keepalive both). Drained
        //    Texture-kind retention entries merge into the `textures`
        //    Vec collected from the live cache above.
        mtld3d_shared::crumb!("phase:SdDrain");
        self.retire_texture_versions();
        let mut held = self.drain_retention_and_wait(&mut buffers, &mut textures);
        // The thread writes to counters the API thread frees once this one ends.
        self.destroyer.shut_down();
        // Shutdown has no future frame to replay uploads into. Reset keeps
        // these queues because its resource caches survive, and a failed
        // final flush still owes their copies at the next begin_frame.
        for entry in self.pending_stage_uploads.drain_all() {
            let retry = entry.into_payload();
            if !retry.transient.is_null() {
                buffers.push(retry.transient.raw());
            }
            self.perf.bump_vbib_retained_sub(retry.page_box.len());
            self.sub_retained_bytes(retry.page_box.len());
            held.pageboxes
                .push(RetainedPages::GuestLease(retry.page_box));
        }
        // Park the jobs' guards with the other staging keepalives until
        // the bulk destroy releases every wrapper around their pages.
        for entry in self.pending_texture_uploads.drain_all() {
            held.staging_reads.push(entry.into_payload().staging);
        }
        // The scratch copies of textures still alive here, and the write-back
        // slot, are not in any cache the walk above collected.
        textures.extend(
            drain_source_scratch(&mut self.depth_snapshots, &mut self.stretch_scratch)
                .into_iter()
                .map(MetalHandle::raw),
        );
        let write_back = core::mem::replace(&mut self.dc_write_back_scratch, MetalHandle::NULL);
        if !write_back.is_null() {
            textures.push(write_back.raw());
        }

        // 3. Bulk destroys for live caches. Pipelines reference functions,
        //    which reference libraries — destroy leaf-first.
        mtld3d_shared::crumb!("phase:SdBufs");
        destroy_resources_bulk(DestroyKind::Buffer, &buffers);
        mtld3d_shared::crumb!("phase:SdTexs");
        destroy_resources_bulk(DestroyKind::Texture, &textures);
        mtld3d_shared::crumb!("phase:SdPipes");
        destroy_resources_bulk(DestroyKind::RenderPipeline, &pipelines);
        self.depth_transfer.destroy();
        mtld3d_shared::crumb!("phase:SdFns");
        destroy_resources_bulk(DestroyKind::ShaderFunction, &functions);
        mtld3d_shared::crumb!("phase:SdLibs");
        destroy_resources_bulk(DestroyKind::ShaderLibrary, &libraries);
        mtld3d_shared::crumb!("phase:SdSamps");
        destroy_resources_bulk(DestroyKind::SamplerState, &samplers);
        mtld3d_shared::crumb!("phase:SdDStates");
        destroy_resources_bulk(DestroyKind::DepthStencilState, &depth_states);

        // 4. Drop held backings + clear blit retention NOW that all
        //    wrapping MTLBuffers are released. Order matters: the
        //    staging memory backs MTLBuffers via `bytesNoCopy`, so the
        //    wrapper must die first or the buffer holds a dangling
        //    pointer.
        mtld3d_shared::crumb!("phase:SdBack");
        drop(held);
        self.blit_retention.release_all(&mut self.perf);

        // 5. Clear the cache HashMaps so any stray frame message that
        //    races us (defensive; shouldn't happen) sees empty caches.
        //    Dropping the `texture_cache` HashMap also drops every
        //    surviving `MipStagingBuffer.keepalive` Arc, returning the
        //    pages to snmalloc (or to the OS if it was the last ref).
        self.buffer_cache.clear();
        self.texture_cache.clear();
        self.snapshot_wrappers.clear();
        self.pipeline_cache.clear();
        // Routes into the libraries destroyed above from the body table: only
        // the handle copies go.
        self.lib_cache.clear();
        self.libraries.clear();
        self.sampler_cache.clear();
        self.depth_stencil_memo = None;
        self.depth_stencil_cache.clear();
        self.program_cache.clear();
        mtld3d_shared::crumb!("phase:SdDone");
    }

    /// Drain retention queues, wait for GPU idle, leave live caches alone.
    ///
    /// Used by `EncoderMessage::Reset` (`device_reset` path) and shared with
    /// `shutdown_cleanup`.
    ///
    /// Reset replaces only the implicit backbuffer + depth/stencil — every
    /// game-created resource (textures, VBs, IBs, shaders) survives, so
    /// the encoder's caches that mirror them must survive too. Only the
    /// per-frame retention queues need draining: their `MTLBuffers` were
    /// already slated for release once the GPU finished, and Reset's GPU
    /// idle wait is exactly that signal.
    fn reset_cleanup(&mut self, retired_textures: &[u64]) {
        // A build in flight lands before the caches' failures are forgotten
        // below, so its outcome is the one the next draw sees.
        self.finish_compiles(false);
        // A Reset ends the application's frame without a `Present` and
        // recreates the implicit surfaces, so no clear before it vouches for
        // a frame after it.
        self.cleared_targets.clear();
        // The textures survive and their pooled versions go with the rest of
        // the retention queue; the renames after the `Reset` refill the pool.
        self.retire_texture_versions();
        let mut buffers: Vec<u64> = Vec::new();
        let mut textures: Vec<u64> = Vec::new();
        let held = self.drain_retention_and_wait(&mut buffers, &mut textures);
        destroy_resources_bulk(DestroyKind::Buffer, &buffers);
        destroy_resources_bulk(DestroyKind::Texture, &textures);
        drop(held);
        self.blit_retention.release_all(&mut self.perf);
        // A failed library or pipeline build gets one more attempt each time
        // this cleanup runs (not every Reset reaches it): a rejected source or
        // descriptor fails again at the cost of one build, a build the compiler
        // service dropped goes through.
        self.libraries.forget_failures();
        self.bodies.forget_failures();
        self.pipeline_cache.forget_failures();
        // The implicit surfaces the caller is about to destroy never pass
        // through the retention queue, so this is their only chance to leave
        // the handle-keyed records. The wait above has retired every
        // submission that named them, and Metal hands a freed address to the
        // next allocation, so a record left behind would answer for whatever
        // lands there.
        for &handle in retired_textures {
            // SAFETY: `device_reset` fills the list from the device's
            // `MetalHandle<MTLTextureKind>` slots, so each value is an
            // `MTLTexture` handle; both calls only hash it.
            let texture = unsafe { MetalHandle::<MTLTextureKind>::new(handle) };
            self.pass_state.unregister_srgb_twin(texture);
            self.retire_texture_handle(handle);
        }
    }

    /// Drain resource + visibility retention into the caller's `buffers` / `textures` Vecs.
    ///
    /// They merge with the live-cache handles the caller already collected.
    /// Returns the held backings (both `PageBox` and `Arc<PageBox>`
    /// variants). It first waits for the GPU (`wait_for_gpu_idle`) and runs
    /// the intake that finalizes the queries, which can queue free
    /// visibility buffers for retention; then it drains the retention queue,
    /// and the visibility pool last. A span the application left open is not
    /// finalized by either: the submit ahead of this cut it at its own
    /// boundary, and the next `begin_frame` reopens it against the fresh
    /// buffer, so the drain takes the buffers and leaves the open set. Does
    /// NOT touch the
    /// `blit_retention` guards (those must
    /// outlive the bulk destroy of the staging `MTLBuffers` that wrap them
    /// via `bytesNoCopy`). Caller drops the returned `HeldBackings` after
    /// `destroy_resources_bulk`.
    fn drain_retention_and_wait(
        &mut self,
        buffers: &mut Vec<u64>,
        textures: &mut Vec<u64>,
    ) -> HeldBackings {
        let mut held = HeldBackings::default();
        self.wait_for_gpu_idle();
        self.destroyer.finish();
        // Finalize before the pool goes: the wait has retired the frame that
        // carried the last `Issue(END)`, and the drain below takes the slot
        // arrays its counts are summed from. A query left `Pending` here is
        // one the application still holds and can only ever read as `S_FALSE`.
        // The intake queues the free visibility buffers past the pool's cap
        // for retention, so it runs before the retention queue is drained.
        self.intake_visibility();
        while let Some(entry) = self.pending_resource_retention.pop_front() {
            if entry.handle != 0 {
                match entry.kind {
                    DestroyKind::Buffer => buffers.push(entry.handle),
                    DestroyKind::Texture => {
                        textures.push(entry.handle);
                        self.retire_texture_handle(entry.handle);
                    }
                    other => {
                        mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                            "drain_retention_and_wait: unexpected kind {other:?} \
                             — bulk-destroying as single-element call",
                        );
                        destroy_resources_bulk(other, &[entry.handle]);
                    }
                }
            }
            if let Some(pb) = entry.page_box {
                // Counted when it entered retention, as in the seq-gated drain.
                self.perf.bump_vbib_retained_sub(pb.len());
                self.sub_retained_bytes(pb.len());
                held.pageboxes.push(pb);
            }
            if let Some(arc) = entry.staging_arc {
                held.staging_arcs.push(arc);
            }
        }
        let fan = core::mem::replace(&mut self.fan_index_buffer, FanIndexBuffer::EMPTY);
        if !fan.handle.is_null() {
            buffers.push(fan.handle.raw());
        }
        if let Some(page_box) = fan.backing {
            held.pageboxes.push(RetainedPages::Page(page_box));
        }
        debug_assert!(
            self.pending_resource_retention.is_empty(),
            "nothing queues retention between the drain and the pool's"
        );
        for vis_buf in self.visibility.drain_all_buffers() {
            let (page_box, handle, _seq) = vis_buf.into_parts();
            if !handle.is_null() {
                buffers.push(handle.raw());
            }
            held.pageboxes.push(RetainedPages::Page(page_box));
        }
        held
    }

    /// Wait for committed work through the current submission.
    ///
    /// Delegates to the unix-side retirement wait. If the current sequence
    /// has no registered buffer, the wait falls back to earlier committed
    /// work without publishing the missing sequence as retired. CPU submission
    /// failure separately drains committed work before retiring its sequence.
    /// Skips when the encoder has no retirement counter or current sequence.
    fn wait_for_gpu_idle(&self) {
        self.wait_for_gpu_retire(self.current_submit_seq);
    }

    /// Wait for a submitted sequence, falling back to earlier committed work.
    ///
    /// A target of 0 names no frame. The unix side also skips an already
    /// retired target; otherwise it waits for the smallest registered sequence
    /// at or beyond the target, or the latest earlier entry if none exists,
    /// and for every registered draw buffer before it. It then waits for every
    /// upload buffer up to the same sequence, each by itself, since the draw
    /// buffer's completion does not stand for the upload buffer's. Only
    /// buffers that ended are published, so a missing target may remain above
    /// the retirement counter when this call returns.
    fn wait_for_gpu_retire(&self, target_seq: u64) {
        if self.coherent_seq_ptr == 0 || target_seq == 0 {
            return;
        }
        self.wait_for_retirement(target_seq, self.upload_coherent_seq_ptr);
    }

    fn wait_for_retirement(&self, target_seq: u64, upload_coherent_seq_ptr: u64) {
        if let Some(record) = self.record.as_ref() {
            crate::metal::wait_for_gpu_retire(
                record.pending(),
                target_seq,
                self.coherent_seq_ptr,
                upload_coherent_seq_ptr,
                self.failed_seq_ptr,
            );
        } else {
            error!(target: LOG_TARGET, "encoder: WaitForGpuRetire(target_seq={target_seq}) failed, no device record; the work it waited for may not have retired");
        }
    }
}

// ── FrameData — bundle sent from API thread to encoder thread ──
//
// Carries per-frame handles + the op list. Clear state no longer lives here
// — `Clear()` pushes an op that calls `FrameEncoder::clear_color` /
// `clear_depth` directly, which means a mid-frame clear can break the
// current pass and seed the next pass's load action.

// ── EncoderThread ──

pub struct EncoderThread {
    sender: mpsc::SyncSender<EncoderMessage>,
    handle: Option<thread::JoinHandle<()>>,
}

/// Device-local objects created from the persistent cache before frame intake.
pub struct WarmCache {
    /// Each record's route to the library of its body; owns nothing.
    pub libraries: Vec<(ShaderRecordRef, StageLibHandles)>,
    /// The libraries built, one per body, and the owner of their retains.
    pub bodies: Vec<WarmBody>,
    pub pipelines: Vec<(PipelineKey, MetalHandle<MTLRenderPipelineStateKind>)>,
    pub no_color_siblings: Vec<(u64, MetalHandle<MTLRenderPipelineStateKind>)>,
}

/// One body the pre-warm built: its identity in the body table and its handles.
pub struct WarmBody {
    pub id: BodyId,
    /// Byte length of the body's MSL, which the body table compares on a claim.
    pub len: usize,
    pub handles: StageLibHandles,
}

impl WarmCache {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            libraries: Vec::new(),
            bodies: Vec::new(),
            pipelines: Vec::new(),
            no_color_siblings: Vec::new(),
        }
    }
}

/// Start the submit worker during encoder initialization.
///
/// Keeping launch separate lets startup failures exercise the actual encoder
/// readiness and cleanup path without changing frame execution.
pub trait SubmitSpawner: Send + 'static {
    fn spawn(self, work: impl FnOnce() + Send + 'static)
    -> std::io::Result<thread::JoinHandle<()>>;
}

struct NativeSubmitSpawner;

impl SubmitSpawner for NativeSubmitSpawner {
    fn spawn(
        self,
        work: impl FnOnce() + Send + 'static,
    ) -> std::io::Result<thread::JoinHandle<()>> {
        crate::scheduling::spawn("mtld3d-submit", ThreadClass::Frame, work)
    }
}

impl Drop for WarmCache {
    fn drop(&mut self) {
        self.release_with(destroy_resources_bulk);
    }
}

impl WarmCache {
    fn release_with(&mut self, mut destroy: impl FnMut(DestroyKind, &[u64])) {
        let pipelines: Vec<_> = self
            .pipelines
            .drain(..)
            .map(|(_, handle)| handle.raw())
            .collect();
        let functions: Vec<_> = self
            .bodies
            .iter()
            .map(|body| body.handles.func.raw())
            .collect();
        let libraries: Vec<_> = self
            .bodies
            .drain(..)
            .map(|body| body.handles.library.raw())
            .collect();
        // The routes and these mappings borrow entries of bodies and
        // pipelines; they own no additional retain.
        self.libraries.clear();
        self.no_color_siblings.clear();
        destroy(DestroyKind::RenderPipeline, &pipelines);
        destroy(DestroyKind::ShaderFunction, &functions);
        destroy(DestroyKind::ShaderLibrary, &libraries);
    }
}

impl EncoderThread {
    pub fn spawn(
        gpu_caps: GpuCaps,
        config: Arc<Mtld3dConfig>,
        prewarm_rx: mpsc::Receiver<Option<WarmCache>>,
        cache_path: Option<PathBuf>,
        startup: crate::encoder_service::EncoderStartup,
    ) -> std::io::Result<Self> {
        Self::spawn_with_submit(
            gpu_caps,
            config,
            prewarm_rx,
            cache_path,
            startup,
            NativeSubmitSpawner,
        )
    }

    /// Start the real encoder and wait for its submit-worker startup result.
    pub fn spawn_with_submit(
        gpu_caps: GpuCaps,
        config: Arc<Mtld3dConfig>,
        prewarm_rx: mpsc::Receiver<Option<WarmCache>>,
        cache_path: Option<PathBuf>,
        startup: crate::encoder_service::EncoderStartup,
        submit: impl SubmitSpawner,
    ) -> std::io::Result<Self> {
        let (sender, receiver) = mpsc::sync_channel::<EncoderMessage>(API_FRAME_CHANNEL_CAP);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let handle = crate::scheduling::spawn("mtld3d-encoder", ThreadClass::Frame, move || {
            encoder_thread_main(&receiver, &prewarm_rx, ready_tx, &startup, move |startup| {
                FrameEncoder::new(
                    gpu_caps,
                    config,
                    cache_path,
                    Arc::clone(&startup.clocks.native),
                    &startup.context,
                    submit,
                )
            });
        })?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                sender,
                handle: Some(handle),
            }),
            status => {
                if handle.join().is_err() {
                    error!(target: LOG_TARGET, "encoder: startup worker panicked");
                }
                Err(match status {
                    Ok(Err(error)) => error,
                    _ => std::io::Error::other("encoder startup channel closed"),
                })
            }
        }
    }

    /// Admit an immutable packet for decoding on this native worker.
    ///
    /// # Errors
    ///
    /// Returns the borrowed descriptor when the receiver has already stopped.
    pub fn send_encoded(
        &self,
        frame: crate::encoder_service::EncodedFrame,
        done: Option<mpsc::SyncSender<i32>>,
    ) -> Result<(), crate::encoder_service::EncodedFrame> {
        self.sender
            .send(EncoderMessage::Encoded { frame, done })
            .map_err(|error| {
                let EncoderMessage::Encoded { frame, .. } = error.0 else {
                    unreachable!("encoded admission only sends encoded messages")
                };
                frame
            })
    }

    /// Cheap retention-cap tier.
    ///
    /// Encoder runs only `drain_retired_resource_retention`; no submit,
    /// no GPU wait. Frees retention items whose seq has already retired
    /// but haven't been drained because the encoder hasn't hit
    /// `begin_frame` since their seq retired. Cost: one encoder
    /// round-trip (~tens of µs).
    ///
    /// # Errors
    ///
    /// Returns an error when admission or acknowledgment disconnects.
    pub fn drain_retired_now(&self) -> std::io::Result<()> {
        let (done_tx, done_rx) = mpsc::sync_channel(0);
        self.sender
            .send(EncoderMessage::DrainRetiredNow(done_tx))
            .map_err(|_| std::io::Error::other("encoder control admission failed"))?;
        done_rx
            .recv()
            .map_err(|_| std::io::Error::other("encoder control acknowledgment failed"))
    }

    /// Drive the encoder thread to finalize visibility queries up to `target_seq`.
    ///
    /// The encoder waits (via the native GPU retirement wait via Metal
    /// `waitUntilCompleted`) only when `coherent_seq < target_seq`;
    /// otherwise it just runs `intake_visibility` and returns. Used by
    /// `IDirect3DQuery9::GetData(D3DGETDATA_FLUSH)`. `target_seq == 0`
    /// skips the wait (END closure not yet processed). Routing through
    /// the encoder is required so channel order guarantees the cmdbuf
    /// containing END is already submitted on the unix side by the time
    /// the wait fires.
    ///
    /// # Errors
    ///
    /// Returns an error when admission or acknowledgment disconnects.
    pub fn intake_visibility_for(&self, target_seq: u64) -> std::io::Result<()> {
        let (done_tx, done_rx) = mpsc::sync_channel(0);
        self.sender
            .send(EncoderMessage::IntakeVisibilityFor {
                target_seq,
                done: done_tx,
            })
            .map_err(|_| std::io::Error::other("encoder control admission failed"))?;
        done_rx
            .recv()
            .map_err(|_| std::io::Error::other("encoder control acknowledgment failed"))
    }

    /// Commit every frame sent before this request, and acknowledge once they are committed.
    ///
    /// The API thread hurried presentation ahead of this request, and the
    /// request ends the hurry on every exit.
    ///
    /// # Errors
    ///
    /// Returns an error when admission or acknowledgment disconnects.
    pub fn commit_submitted(&self) -> std::io::Result<()> {
        let (done_tx, done_rx) = mpsc::sync_channel(0);
        self.sender
            .send(EncoderMessage::CommitSubmitted(done_tx))
            .map_err(|_| std::io::Error::other("encoder control admission failed"))?;
        done_rx
            .recv()
            .map_err(|_| std::io::Error::other("encoder control acknowledgment failed"))
    }

    /// Drive the encoder thread to retire the uploads through `target_seq` and drop their reads.
    ///
    /// For a full texture upload-snapshot arena whose oldest chunk the
    /// frames up to `target_seq` read. Routed through the encoder like
    /// [`Self::intake_visibility_for`], so channel order puts the frame
    /// `target_seq` names ahead of the wait.
    ///
    /// # Errors
    ///
    /// Returns an error when admission or acknowledgment disconnects.
    pub fn retire_uploads_through(&self, target_seq: u64) -> std::io::Result<()> {
        let (done_tx, done_rx) = mpsc::sync_channel(0);
        self.sender
            .send(EncoderMessage::RetireUploadsThrough {
                target_seq,
                done: done_tx,
            })
            .map_err(|_| std::io::Error::other("encoder control admission failed"))?;
        done_rx
            .recv()
            .map_err(|_| std::io::Error::other("encoder control acknowledgment failed"))
    }

    pub fn shutdown(&mut self) {
        if self.handle.is_none() {
            return;
        }
        if self.sender.send(EncoderMessage::Shutdown).is_err() {
            error!(target: LOG_TARGET, "encoder: shutdown channel already closed");
        }
        if let Some(handle) = self.handle.take()
            && handle.join().is_err()
        {
            error!(target: LOG_TARGET, "encoder: encoder worker panicked during shutdown");
        }
    }

    /// Drive `FrameEncoder::reset_cleanup` on the encoder thread and block until it acknowledges.
    ///
    /// Used by `device_reset` between destroying the old backbuffer/depth
    /// and creating their replacements: the cleanup waits for GPU idle so
    /// no in-flight command buffer references the textures we're about to
    /// destroy.
    ///
    /// # Errors
    ///
    /// Returns an error when admission or acknowledgment disconnects.
    pub fn reset(&self, retired_textures: Vec<u64>) -> std::io::Result<()> {
        let (ack_tx, ack_rx) = mpsc::sync_channel(0);
        self.sender
            .send(EncoderMessage::Reset {
                retired_textures,
                ack: ack_tx,
            })
            .map_err(|_| std::io::Error::other("encoder reset admission failed"))?;
        ack_rx
            .recv()
            .map_err(|_| std::io::Error::other("encoder reset acknowledgment failed"))
    }
}

enum EncoderMessage {
    Encoded {
        frame: crate::encoder_service::EncodedFrame,
        done: Option<mpsc::SyncSender<i32>>,
    },
    /// Cheap retention-cap tier.
    ///
    /// Just drain `pending_resource_retention` against the current
    /// `coherent_seq` — frees only items already retired. Useful when the
    /// encoder hasn't auto-drained between frames and parked retention is
    /// sitting freeable.
    DrainRetiredNow(mpsc::SyncSender<()>),
    /// Finalize visibility queries up to `target_seq`.
    ///
    /// Used by `Query9::GetData(D3DGETDATA_FLUSH)` to drain queries the
    /// app is polling as a GPU fence between frames. The encoder blocks
    /// (via native GPU retirement wait via Metal `waitUntilCompleted`) only
    /// when `coherent_seq < target_seq` — otherwise it just runs intake
    /// locally. `target_seq == 0` means the END closure has not been
    /// processed yet (game called `Issue(END)` but not Present); skip the
    /// wait, run intake, return. Channel order guarantees the cmdbuf
    /// carrying END is in the unix-side `PENDING_CMDBUFS` registry by the
    /// time this handler runs.
    IntakeVisibilityFor {
        target_seq: u64,
        done: mpsc::SyncSender<()>,
    },
    /// Commit every frame sent before this message (`EncoderControl::CommitSubmitted`).
    ///
    /// Drains the submit thread, then ends the hurry the API thread set ahead
    /// of the request, whichever way the request ends.
    CommitSubmitted(mpsc::SyncSender<()>),
    /// Retire the uploads through `target_seq` and release the reads they hold.
    ///
    /// Waits for the draw and upload command buffers up to `target_seq` when
    /// they have not retired, then releases the retired blit sources, the
    /// retention entries and the acknowledged upload jobs, so the pages they
    /// read stop counting readers on the PE side.
    RetireUploadsThrough {
        target_seq: u64,
        done: mpsc::SyncSender<()>,
    },
    /// Drain retention + GPU-idle wait without breaking the message loop.
    ///
    /// `device_reset` follows up with `DestroyResourcesBulk` for the old
    /// backbuffer/depth and `CreateBackbuffer` for their replacements; the
    /// encoder keeps running afterward with the new handles arriving via
    /// the next `FrameData`.
    Reset {
        /// `MTLTexture` handles the caller destroys the moment this is acknowledged.
        ///
        /// The implicit surfaces (back buffer, its sRGB view, the
        /// multisampled pair, the depth surface) leave through a direct
        /// bulk destroy rather than through the retention queue, so the
        /// pass state is told about them here instead of at a drain.
        retired_textures: Vec<u64>,
        ack: mpsc::SyncSender<()>,
    },
    Shutdown,
}

/// Compile one stage's MSL into a native library and entry function.
///
/// `entry` must match the function name in the MSL source; `label` goes on
/// the library and the function (`BodyId::label`). This build has a
/// bounded autorelease pool; returned handles own canonical retains.
/// Returns `None` on empty input, missing entry or Metal compile failure.
pub fn compile_stage_library(
    device_handle: MetalHandle<MTLDeviceKind>,
    msl: &str,
    entry: &str,
    label: &str,
    timings: &mut ShaderTimings,
) -> Option<StageLibHandles> {
    let result = autoreleasepool(|_| {
        *timings = ShaderTimings::new();
        if msl.is_empty() {
            log::warn!(target: LOG_TARGET, "CompileShaderLibrary: empty source");
            None
        } else if entry.is_empty() {
            log::warn!(target: LOG_TARGET, "CompileShaderLibrary: empty entry name");
            None
        } else {
            crate::metal::compile_shader_library(device_handle, msl, entry, label, timings)
        }
    });
    let Some((library, func)) = result else {
        error!(target: LOG_TARGET, "encoder: CompileShaderLibrary failed ({label})");
        return None;
    };
    Some(StageLibHandles { library, func })
}

/// Destroy the retained native handles of one resource kind.
fn destroy_resources_bulk(kind: DestroyKind, handles: &[u64]) {
    crate::handlers::destroy_resources_bulk(kind, handles);
}

// ── Encoder thread main loop ──

fn encoder_thread_main(
    receiver: &mpsc::Receiver<EncoderMessage>,
    prewarm_rx: &mpsc::Receiver<Option<WarmCache>>,
    ready: mpsc::SyncSender<std::io::Result<()>>,
    startup: &crate::encoder_service::EncoderStartup,
    initialize: impl FnOnce(&crate::encoder_service::EncoderStartup) -> std::io::Result<FrameEncoder>,
) {
    let mut enc = match autoreleasepool(|_| initialize(startup)) {
        Ok(enc) => enc,
        Err(error) => {
            let _ = ready.send(Err(error));
            return;
        }
    };
    #[cfg(perf_tracking)]
    // SAFETY: PE retains source calibration until native destruction completes.
    unsafe {
        enc.perf
            .set_clock_domains(startup.clocks.source, Arc::clone(&enc.clock));
    }
    let _ = ready.send(Ok(()));
    drop(ready);
    let mut queries = mtld3d_core::guest_queries::QueryLeaseCache::default();
    let mut frame_counter: u64 = 0;
    // Idempotent — also called from `lib.rs::init_logger` during
    // DllMain so the file is already mapped by the time we get here.
    mtld3d_shared::crumb::init();

    // Block on the pre-warm payload before draining any `EncoderMessage`.
    // While we're parked here the API thread can push one Frame into
    // the (cap = 1) channel and then stalls on its second `send_frame`,
    // so at most one Frame is buffered ahead of prewarm completion — and
    // we never process it until `lib_cache` is populated. Live
    // miss-compiles can therefore never duplicate a shader the prewarm
    // is about to deliver. Disconnection releases the barrier but cannot
    // authorize writes: prewarm may never have validated the cache file.
    let warm = mtld3d_core::shader_prewarm::receive(prewarm_rx);
    autoreleasepool(|_| {
        if let Some(warm) = warm {
            enc.ingest_warm_cache(warm, false);
        } else {
            enc.ingest_warm_cache(WarmCache::empty(), true);
        }
    });

    loop {
        let message = receiver.recv();
        let shutdown = autoreleasepool(|_| {
            match message {
                Ok(EncoderMessage::Encoded { frame, done }) => {
                    if enc.failed_replay.is_some() {
                        frame.report_failure();
                        if let Some(done) = done {
                            let _ = done.send(mtld3d_types::D3DERR_INVALIDCALL);
                        }
                        return false;
                    }
                    // SAFETY: admission retained the immutable PE packet until its decoder's
                    // final replay guard or rejection guard publishes completion.
                    let mut decode_cycles = 0;
                    let decoded = {
                        let _decode =
                            mtld3d_core::perf::CycleSetTimer::start(&raw mut decode_cycles);
                        // SAFETY: the admitted packet retains every borrowed range through replay.
                        unsafe { frame.decode() }
                    };
                    let status = match decoded {
                        Ok(decoded) => {
                            enc.runtime_failure_ptr = frame.failure_ptr;
                            frame_counter += 1;
                            if frame.mode != EncoderSubmitMode::Queue {
                                enc.drain_submit_thread();
                            }
                            let replay = run_frame_bracketed(
                                &mut enc,
                                decoded,
                                frame_counter,
                                decode_cycles,
                                &mut queries,
                                &frame,
                                if frame.mode == EncoderSubmitMode::Queue {
                                    SubmitMode::Async
                                } else {
                                    SubmitMode::Sync
                                },
                            );
                            if let Err(error) = replay {
                                error!(target: LOG_TARGET, "encoder: internal command replay failed: {error:?}");
                                mtld3d_types::D3DERR_INVALIDCALL
                            } else {
                                if frame.mode != EncoderSubmitMode::Queue {
                                    enc.set_present_wait_policy(PresentWaitPolicy::WaitForCommit);
                                }
                                if frame.mode == EncoderSubmitMode::WaitForGpu {
                                    enc.settle_waited_submission();
                                }
                                if frame.mode == EncoderSubmitMode::Queue {
                                    mtld3d_types::D3D_OK
                                } else {
                                    enc.last_submit_status
                                }
                            }
                        }
                        Err(error) => {
                            error!(target: LOG_TARGET, "encoder: rejecting invalid frame packet: {error:?}");
                            mtld3d_types::D3DERR_INVALIDCALL
                        }
                    };
                    if status != mtld3d_types::D3D_OK {
                        frame.report_failure();
                    }
                    if let Some(done) = done {
                        let _ = done.send(status);
                    }
                    // After the reply: an async frame is already on the submit
                    // thread and a synchronous caller has its answer.
                    enc.report_hud();
                }
                Ok(EncoderMessage::DrainRetiredNow(done)) => {
                    if enc.failed_replay.is_some() {
                        drop(done);
                        return false;
                    }
                    mtld3d_shared::crumb!("phase:RecvDrain");
                    enc.relieve_retention();
                    let _ = done.send(());
                }
                Ok(EncoderMessage::IntakeVisibilityFor { target_seq, done }) => {
                    // The API thread hurried presentation ahead of this request.
                    // The drain below puts the policy back only when a submit was
                    // in flight, so the request ends the hurry itself, on every
                    // exit, or every later present would copy instead of waiting.
                    if enc.failed_replay.is_some() {
                        enc.set_present_wait_policy(PresentWaitPolicy::WaitForCommit);
                        drop(done);
                        return false;
                    }
                    mtld3d_shared::crumb!("phase:RecvVisIn");
                    mtld3d_shared::crumb!("vis:drainbeg", target_seq);
                    // The cmdbuf carrying the END query must be committed (in the
                    // unix-side PENDING_CMDBUFS registry) before WaitForGpuRetire,
                    // so drain any in-flight async submits first.
                    enc.drain_submit_thread();
                    enc.set_present_wait_policy(PresentWaitPolicy::WaitForCommit);
                    mtld3d_shared::crumb!("vis:drainend", target_seq);
                    if target_seq != 0 && enc.coherent_seq_ptr != 0 {
                        // SAFETY: `coherent_seq_ptr` is a PE-heap
                        // `Arc<AtomicU64>` raw pointer kept alive by the
                        // device-side `Arc`; nonzero here means the
                        // encoder has been wired up.
                        let coh = unsafe { SharedCounter::new(enc.coherent_seq_ptr) }
                            .load(Ordering::Acquire);
                        if coh < target_seq {
                            mtld3d_shared::crumb!("vis:retirebeg", target_seq, coh);
                            // Queries are written by the draw buffer alone; this wait destroys nothing.
                            enc.wait_for_retirement(target_seq, 0);
                            mtld3d_shared::crumb!("vis:retireend", target_seq);
                        }
                    }
                    enc.intake_visibility();
                    let _ = done.send(());
                }
                Ok(EncoderMessage::CommitSubmitted(done)) => {
                    // The API thread hurried presentation ahead of this request,
                    // and the request ends the hurry itself on every exit, as
                    // the upload retirement does.
                    if enc.failed_replay.is_some() {
                        enc.set_present_wait_policy(PresentWaitPolicy::WaitForCommit);
                        drop(done);
                        return false;
                    }
                    mtld3d_shared::crumb!("phase:RecvCommit");
                    enc.drain_submit_thread();
                    enc.set_present_wait_policy(PresentWaitPolicy::WaitForCommit);
                    let _ = done.send(());
                }
                Ok(EncoderMessage::RetireUploadsThrough { target_seq, done }) => {
                    // The API thread hurried presentation ahead of this request,
                    // and the request ends the hurry itself on every exit, as
                    // the visibility intake does.
                    if enc.failed_replay.is_some() {
                        enc.set_present_wait_policy(PresentWaitPolicy::WaitForCommit);
                        drop(done);
                        return false;
                    }
                    mtld3d_shared::crumb!("phase:RecvRetUp", target_seq);
                    // The buffers up to `target_seq` must be committed and
                    // registered before the retirement wait can see them.
                    enc.drain_submit_thread();
                    enc.set_present_wait_policy(PresentWaitPolicy::WaitForCommit);
                    enc.retire_uploads_through(target_seq);
                    let _ = done.send(());
                }
                Ok(EncoderMessage::Reset {
                    retired_textures,
                    ack,
                }) => {
                    if enc.failed_replay.is_some() {
                        drop(ack);
                        return false;
                    }
                    mtld3d_shared::crumb!("phase:RecvReset");
                    // Commit every in-flight async frame, and present every
                    // frame already queued, before the reset tears down /
                    // recreates the backbuffer + depth they reference.
                    enc.drain_submit_thread();
                    enc.drain_presentation();
                    enc.reset_cleanup(&retired_textures);
                    // Presentation is drained, and the layer the paced presents
                    // were waiting on may be replaced: none of them holds the
                    // frame-latency bound across the reset.
                    if let Some(record) = enc.record.as_ref() {
                        record.present().frame_signal().release_paced();
                    }
                    let _ = ack.send(());
                }
                Ok(EncoderMessage::Shutdown) | Err(_) => {
                    mtld3d_shared::crumb!("phase:RecvSd");
                    // Commit every in-flight async frame, and present every
                    // frame already queued, before destroying resources the
                    // submit thread or the presenter may still be reading. The
                    // submit thread itself exits when `enc` (and its work-channel
                    // sender) drops on return from this function.
                    enc.drain_submit_thread();
                    enc.drain_presentation();
                    enc.shutdown_cleanup();
                    enc.perf.finish_deferred();
                    return true;
                }
            }
            false
        });
        if shutdown {
            autoreleasepool(|_| {
                // Closing the sender lets the drained submit worker exit. Keep the
                // device retained until that worker has joined as well.
                let device = Retained::clone(&enc.device);
                let submit_thread = enc.submit_thread.take();
                drop(enc);
                if let Some(handle) = submit_thread
                    && handle.join().is_err()
                {
                    error!(target: LOG_TARGET, "encoder: submit worker panicked during shutdown");
                }
                drop(device);
            });
            return;
        }
    }
}

/// Run one frame inside the Ctrl+Shift+P GPU-capture bracket when it carries the marks.
///
/// The capture must wrap the actual native submission, which `Async`
/// runs on the submit thread, and the present buffer the presenter commits
/// for the frame afterwards. On `GPU_CAPTURE_START` the submit thread is
/// drained and presentation waited idle so prior frames and their presents
/// are committed, the capture starts, and every frame until
/// `GPU_CAPTURE_STOP` runs `Sync` so its inline execute on this thread sits
/// between capture start and stop; the stop waits for presentation again so
/// the last frame's present is in the trace. A mid-frame flush of a marked
/// frame arrives through the `MidFrameSubmit*` arms, which is why all three
/// frame arms go through here.
fn run_frame_bracketed(
    enc: &mut FrameEncoder,
    packet: mtld3d_core::encoder_packet::ReplayPacket,
    fc: u64,
    decode_cycles: u64,
    queries: &mut mtld3d_core::guest_queries::QueryLeaseCache,
    admitted: &crate::encoder_service::EncodedFrame,
    mode: SubmitMode,
) -> Result<(), mtld3d_shared::encoder_wire::WireError> {
    let marks = packet.frame().view().flags();
    if marks.contains(FrameDataFlags::GPU_CAPTURE_START) {
        enc.drain_submit_thread();
        enc.drain_presentation();
        crate::metal::start_capture(enc.device_handle);
        enc.flags.insert(FrameEncoderFlags::GPU_CAPTURING);
    }
    let mode = if enc.flags.contains(FrameEncoderFlags::GPU_CAPTURING) {
        SubmitMode::Sync
    } else {
        mode
    };
    let result = run_frame(enc, packet, fc, decode_cycles, queries, admitted, mode);
    if marks.contains(FrameDataFlags::GPU_CAPTURE_STOP) {
        enc.drain_presentation();
        crate::metal::stop_capture();
        enc.flags.remove(FrameEncoderFlags::GPU_CAPTURING);
    }
    result
}

/// Drain one frame's ops, submit the resulting command buffer, and log.
///
/// Shared between `EncoderMessage::Frame` (normal Present, `Async`) and the
/// rare readback / capture / reset paths (`Sync`, after a submit-thread
/// barrier).
fn run_frame(
    enc: &mut FrameEncoder,
    mut packet: mtld3d_core::encoder_packet::ReplayPacket,
    fc: u64,
    decode_cycles: u64,
    queries: &mut mtld3d_core::guest_queries::QueryLeaseCache,
    admitted: &crate::encoder_service::EncodedFrame,
    mode: SubmitMode,
) -> Result<(), mtld3d_shared::encoder_wire::WireError> {
    mtld3d_shared::crumb!("phase:BfEnter");
    enc.begin_frame(packet.frame());
    enc.drain_returned_payloads();
    mtld3d_shared::crumb!("phase:OpLoop");
    {
        let _ops = mtld3d_core::perf::CycleSetTimer::start(enc.perf.op_cycles_ptr());
        let mut idx = 0usize;
        // Keyed by record address, which names one record only within this packet.
        let mut sources = CanonicalSources::default();
        loop {
            let consume =
                |command: mtld3d_core::encoder_packet::CommandView<'_>,
                 frame: &mut NativeFrame,
                 state: &mut mtld3d_core::encoder_packet::ReplayState| {
                    use mtld3d_shared::{encoder_protocol::EncoderOpcode, encoder_wire::WireError};
                    let idx_u32 = u32::try_from(idx).map_err(|_| WireError::TooLarge)?;
                    idx += 1;
                    mtld3d_shared::crumb!("enc_op", fc, u64::from(idx_u32));
                    // SAFETY: ReplayPacket supplies authentic immutable producer records and
                    // retains their allocations through submission or failed-replay quarantine.
                    // This callback executes each publication once; adopted native owners retain
                    // their PE leases until the final reader acknowledges completion.
                    if unsafe {
                        ops::execute_command(
                            enc,
                            command.opcode(),
                            command.operand(),
                            command.payload(),
                            queries,
                        )?
                    } {
                        return Ok(());
                    }
                    match command.opcode() {
                        EncoderOpcode::SetVsConstRange
                        | EncoderOpcode::SetPsConstRange
                        | EncoderOpcode::SetFfVsConstRange => {
                            let _timer = mtld3d_core::perf::CycleAddTimer::start(
                                enc.op_sub_cycles_ptr(OpSub::ConstRange),
                            );
                            let range = command.constants()?;
                            match command.opcode() {
                                EncoderOpcode::SetVsConstRange => {
                                    enc.apply_vs_const_range(
                                        range.start_row,
                                        range.rows,
                                        range.data,
                                    );
                                }
                                EncoderOpcode::SetPsConstRange => {
                                    enc.apply_ps_const_range(
                                        range.start_row,
                                        range.rows,
                                        range.data,
                                    );
                                }
                                EncoderOpcode::SetFfVsConstRange => {
                                    enc.apply_ff_vs_const_range(
                                        range.start_row,
                                        range.rows,
                                        range.data,
                                    );
                                }
                                _ => unreachable!(),
                            }
                        }
                        EncoderOpcode::SetSnapshot => {
                            // SAFETY: this frame retains every canonical snapshot leaf through
                            // submit, and never releases it after a failed replay.
                            unsafe { state.draw_reader().decode_snapshot(command.payload())? };
                        }
                        EncoderOpcode::Draw => {
                            let draw = mtld3d_core::encoder_draw::draw_record::DrawView::new(
                                command.payload(),
                            )?;
                            enc.hud_stats
                                .count_draw(matches!(draw.vertices(), VertexView::Up { .. }));
                            // SAFETY: this packet retains authentic capture and backing addresses
                            // through the final submit CPU reader, including failure quarantine.
                            unsafe {
                                draw::emit_draw(
                                    enc,
                                    state.draw_reader().snapshot(),
                                    &mut sources,
                                    &draw,
                                );
                            };
                        }
                        EncoderOpcode::AdoptProgram => {
                            let record = mtld3d_core::encoder_records::borrow::<
                                mtld3d_core::encoder_records::IdRecord,
                            >(command.payload())?;
                            let (id, program) = admitted.take_program(record.id)?;
                            enc.register_program(id, program);
                        }
                        EncoderOpcode::RetainVbib => {
                            let record = mtld3d_core::encoder_records::borrow::<
                                mtld3d_core::encoder_packet::metadata::VbibRetentionRecord,
                            >(command.payload())?;
                            // SAFETY: this is the sole ordered adoption of the retained page descriptor.
                            let page_box = unsafe { record.page.adopt()? };
                            frame.retain_vbib(NativeVbibRetention {
                                buffer_id: mtld3d_core::ids::BufferId::from_raw(record.buffer_id),
                                page_box,
                                last_submit_seq: record.last_submit_seq,
                            });
                        }
                        _ => return Err(WireError::InvalidValue),
                    }
                    Ok(())
                };
            // SAFETY: dispatch decodes each snapshot in place into the packet's own reader
            // and appends nothing for it; it only appends genuine owners.
            // The whole frame remains retained through submit or failure quarantine.
            let result = unsafe { packet.replay_one(consume) };
            match result {
                Ok(true) => {}
                Ok(false) => {
                    enc.commit_texture_clears();
                    break;
                }
                Err(error) => {
                    enc.commit_texture_clears();
                    enc.failed_replay = Some(Box::new(packet));
                    return Err(error);
                }
            }
        }
    }
    // Packet validation and decoding run on this same native worker before replay.
    // Add their native cycles after the op timer closes, so the reported encoder
    // stage includes them once without changing the PE timing payload or subtimers.
    enc.perf.add_op_cycles(decode_cycles);
    mtld3d_shared::crumb!("phase:OpLoopDn");
    let mut frame = match packet.into_frame() {
        Ok(frame) => frame,
        Err((error, packet)) => {
            enc.failed_replay = Some(packet);
            return Err(error);
        }
    };
    enc.intake_vbib_retentions(&mut frame);
    mtld3d_shared::crumb!("phase:IntakeVbib");
    submit(enc, frame, mode);
    mtld3d_shared::crumb!("phase:Submit");
    mtld3d_shared::crumb!("phase:FrameDone");
    Ok(())
}

/// The pass state's reset for the submission `frame` opens.
///
/// `continues_frame` says whether the submission before it was a mid-frame
/// flush. The frame's default depth attachment is created at the rasterized
/// back-buffer size so it matches the colour one exactly, and `Clear`
/// measures the viewport against that.
fn frame_reset(
    frame: &mtld3d_core::encoder_packet::metadata::FrameView<'_>,
    continues_frame: bool,
) -> mtld3d_core::passes::FrameReset {
    let backbuffer_size = (
        frame.header().backbuffer_width,
        frame.header().backbuffer_height,
    );
    let depth_size = if frame.depth_texture().is_null() {
        (0, 0)
    } else {
        frame.render_scale().size(backbuffer_size)
    };
    mtld3d_core::passes::FrameReset {
        backbuffer: frame.backbuffer_handle(),
        backbuffer_srgb: frame.backbuffer_srgb_handle(),
        backbuffer_msaa: frame.backbuffer_msaa_handle(),
        backbuffer_msaa_srgb: frame.backbuffer_msaa_srgb_handle(),
        backbuffer_sample_count: frame.sample_count(),
        backbuffer_size,
        backbuffer_format: frame.backbuffer_format(),
        backbuffer_contents: frame.backbuffer_contents(),
        depth_texture: frame.depth_texture(),
        depth_size,
        depth_has_stencil: frame.flags().contains(FrameDataFlags::DEPTH_HAS_STENCIL),
        render_scale: frame.render_scale(),
        continues_frame,
        discard_depth_stencil: frame
            .flags()
            .contains(FrameDataFlags::DISCARD_DEPTH_STENCIL),
    }
}

/// Finalize the frame, submit it through the native backend, and recycle the payload.
///
/// Split into three seams so the submit stage can run on its own thread:
///   * [`finalize_submit`] — encoder-thread work: close passes, apply the
///     load/store rules, build descriptors, and swap the per-frame buffers
///     out of the encoder into an owned [`FramePayload`] + `params`.
///   * [`execute_submit`] calls the native backend, reads the
///     payload's pointers, returns it for recycling.
///   * [`reclaim_payload`] — drain the passes' command vecs back into the
///     pool and return the cleared buffers to `payload_pool`.
///
/// In `Async` mode `execute_submit` runs on the dedicated submit thread and
/// the payload is recycled when it returns; in `Sync` mode all three run
/// inline on the encoder thread.
fn submit(enc: &mut FrameEncoder, frame: NativeFrame, mode: SubmitMode) {
    match mode {
        SubmitMode::Async => submit_async(enc, frame),
        SubmitMode::Sync => submit_sync(enc, frame),
    }
}

/// Build a frame summary context from the frame's backbuffer attachment.
const fn frame_summary_ctx(owner: &NativeFrame) -> FrameSummaryContext {
    let frame = owner.view();
    FrameSummaryContext {
        backbuffer_handle: frame.backbuffer_handle(),
        present_texture: frame.present_texture(),
        depth_texture: frame.depth_texture(),
        backbuffer_width: frame.header().backbuffer_width,
        backbuffer_height: frame.header().backbuffer_height,
    }
}

/// Async Present path.
///
/// Finalize the frame on the encoder thread, emit the per-frame summary
/// from the still-live payload (status / present-wait / drawable-wait are
/// the most recent submit's — lagged ≤1 frame), then hand the payload to
/// the submit thread and return so the next frame's build overlaps the
/// native submission. The `submit_cycles` timer captures only the
/// encoder-side finalize (plus any backpressure wait inside
/// `acquire_clean_payload`); the unix command-walk and commit are on the
/// submit thread, the present on the presenter.
fn submit_async(enc: &mut FrameEncoder, frame: NativeFrame) {
    let (params, payload) = {
        let _submit = mtld3d_core::perf::CycleSetTimer::start(enc.perf.submit_cycles_ptr());
        finalize_submit(enc, &frame)
    };
    let status = enc.last_submit_status;
    let ctx = frame_summary_ctx(&frame);
    enc.log_perf_summary(&payload, &ctx, status);
    enc.maybe_emit_compile_summary();
    // `frame` rides along so its PE lease outlives the deferred replay; the
    // submit thread drops it afterwards, which publishes the replay completion.
    enc.dispatch_submit(SubmitPacket {
        failure_ptr: enc.runtime_failure_ptr,
        params,
        payload,
        frame,
    });
}

/// Submit through the native backend inline and block until it commits.
///
/// Used after a `drain_submit_thread` barrier for the rare paths that need
/// the command buffer committed before they proceed. The `submit_cycles`
/// timer wraps finalize + execute so the per-frame summary (emitted after,
/// from the still-live payload) reads a settled value; the payload is
/// recycled only once the summary has read its passes / scratch.
fn submit_sync(enc: &mut FrameEncoder, frame: NativeFrame) {
    let (payload, status) = {
        let _submit = mtld3d_core::perf::CycleSetTimer::start(enc.perf.submit_cycles_ptr());
        let (params, payload) = finalize_submit(enc, &frame);
        // Timed on its own as well, so the submit-thread rows describe this
        // submission rather than the last async one.
        let mut submit_exec_tsc: u64 = 0;
        let (payload, outcome) = {
            let _exec = mtld3d_core::perf::CycleSetTimer::start(&raw mut submit_exec_tsc);
            let record = enc.record.as_ref();
            let failure_ptr = enc.runtime_failure_ptr;
            execute_submit(record, &params, payload, failure_ptr)
        };
        enc.fold_submit_outcome(&outcome, submit_exec_tsc);
        (payload, outcome.status)
    };
    if status != 0 {
        error!(
            target: LOG_TARGET,
            "encoder: SubmitFrame failed (status={status:#x}, passes={}, present_tex={:#x})",
            payload.descriptors.len(),
            frame.view().present_texture(),
        );
    }
    let ctx = frame_summary_ctx(&frame);
    enc.log_perf_summary(&payload, &ctx, status);
    enc.maybe_emit_compile_summary();
    reclaim_payload(enc, payload);
    // `execute_submit` ran inline, so the replay is done reading `frame`'s
    // lease; drop it (explicit for symmetry with the async path).
    drop(frame);
}

/// Encoder-thread half of submit.
///
/// Close passes, run the load/store rules, build the `PassDescriptor`s,
/// and detach the frame's read payload from the encoder. Returns the
/// native description plus the owned [`FramePayload`]. Borrowed submission
/// slices are constructed only when this payload is executed.
fn finalize_submit(
    enc: &mut FrameEncoder,
    owner: &NativeFrame,
) -> (SubmitDescription, FramePayload) {
    let frame = owner.view();
    // If the game called `Clear()` without any subsequent draw this frame
    // (or after the last draw), the pending clear still needs to
    // materialize so the RT actually gets cleared this frame. Then close
    // whatever is open.
    enc.pass_state.flush_pending_clears();
    enc.end_current_pass("submit");
    // Before anything reads the commands: the debug replay below and every
    // pass rule see real pipeline handles, and the draws of a failed build
    // are already gone.
    enc.resolve_deferred_draws();
    // The frame's slot array retires with this submit, so a span still open
    // (a readback flush between BEGIN and END, or a query held across
    // Present) contributes what it has counted so far and is reopened
    // against the continuation frame's allocator at the next `begin_frame`.
    enc.visibility.split_open_spans(frame.header().submit_seq);

    // A readback flush is not a frame end: the frame continues and its depth
    // surface may still be tested against, so Rule B (last-use depth/stencil
    // `DontCare`) is suppressed. Remember it so the next `begin_frame` keeps
    // the seen-rt sets for the continuation's Rule A.
    let no_present = frame.flags().contains(FrameDataFlags::NO_PRESENT);
    enc.prev_submit_no_present = no_present;
    let mut upload_pass_count = enc.pass_state.upload_pass_count();
    #[cfg(debug_assertions)]
    let upload_commands: Vec<_> = enc.pass_state.passes()[..upload_pass_count]
        .iter()
        .map(|pass| pass.commands().as_ptr())
        .collect();
    // The record-time cache check cannot see commands the rules drop or
    // rewrite; replay every pass around them and compare what each
    // surviving draw sees.
    #[cfg(debug_assertions)]
    let draw_states = enc.pass_state.debug_record_draw_states();
    // Before any pass rule removes or merges a pass: the recorded
    // bind-to-pass indices name the passes as they were built.
    enc.note_frame_reads();
    // The pass state adds whether the frame started the back buffer undefined.
    let presents_backbuffer = mtld3d_core::passes::presents_back_buffer(
        no_present,
        frame.present_texture(),
        frame.backbuffer_handle(),
    );
    apply_pass_rules(enc, no_present, presents_backbuffer);
    #[cfg(debug_assertions)]
    enc.pass_state
        .debug_assert_draw_states_preserved(&draw_states, &enc.no_color_pipeline_alt);
    // Upload passes contain draws and must survive every load/store rule
    // at their original prefix positions.
    #[cfg(debug_assertions)]
    for (pass, commands) in enc.pass_state.passes().iter().zip(&upload_commands) {
        debug_assert_eq!(pass.commands().as_ptr(), *commands);
    }
    debug_assert!(enc.pass_state.passes().len() >= upload_pass_count);
    log_cascade_frame_summary(enc);

    // StretchRect blits queued after the last draw of the frame have no
    // follow-up pass to attach to. Drain them into a stable backing
    // (the payload's `trailing_blits`) so a synthetic blit-only
    // `PassDescriptor` (color_texture=0, command_count=0) below can carry
    // the pointer.
    let trailing_blits = enc.pass_state.take_pending_leading_blits();
    // Take the finalized passes out of `PassState` so they (and the
    // `commands` the descriptors point into) can outlive this frame's
    // encoder state. `apply_pass_rules` above has already rewritten them
    // in place, so the descriptors built from the taken vec are final.
    let passes = enc.pass_state.take_finished_passes();
    enc.hud_stats.end_submit(passes.len(), !no_present);

    // Each pass counts into the frame's buffer it was opened under.
    let mut descriptors: Vec<PassDescriptor> = passes
        .iter()
        .map(|p| pass_to_descriptor(p, enc.visibility.buffer_handle(p.visibility_buffer())))
        .collect();
    // Blits after the final upload pass still precede all application
    // passes. Their backing moves into the payload below without moving
    // its allocation, just like the frame-leading fast path's backing.
    let has_upload_passes = upload_pass_count != 0;
    if has_upload_passes && !enc.frame_blit_commands.is_empty() {
        descriptors.insert(
            upload_pass_count,
            trailing_blit_descriptor(&enc.frame_blit_commands),
        );
        upload_pass_count += 1;
    }
    if !trailing_blits.is_empty() {
        descriptors.push(trailing_blit_descriptor(&trailing_blits));
    }

    // Swap the encoder's live per-frame buffers into a recycled payload and
    // install a clean set, so the next frame can start building while this
    // one is submitted. Every move here is an O(1) `Vec`/arena header swap;
    // the heap behind `scratch` / `frame_blit_commands` is untouched, so
    // the raw pointers built into pass descriptors below stay valid.
    // Binding tokens can alias either arena carried by this submission. Forget
    // them before either arena leaves the encoder's ownership.
    enc.reset_bound_constants();
    let mut payload = enc.acquire_clean_payload();
    payload.adopt_frame_buffers(&mut enc.scratch, &mut enc.frame_blit_commands);
    payload.passes = passes;
    payload.descriptors = descriptors;
    payload.trailing_blits = trailing_blits;

    let params = SubmitDescription {
        upload_pass_count,
        present_layer: if no_present {
            MetalHandle::NULL
        } else {
            frame.layer_handle()
        },
        present_texture: if no_present {
            MetalHandle::NULL
        } else {
            frame.present_texture()
        },
        present_view: if no_present {
            MetalHandle::NULL
        } else {
            frame.view_handle()
        },
        submit_seq: frame.header().submit_seq,
        // SAFETY: the device retains these atomics through encoder/submit joins,
        // committed GPU work, its completion callbacks and failed-submit cleanup.
        draw_retirement: unsafe { RetirementCounter::from_address(enc.coherent_seq_ptr) },
        // SAFETY: the same device lifecycle drains every upload callback first.
        upload_retirement: unsafe { RetirementCounter::from_address(enc.upload_coherent_seq_ptr) },
        // SAFETY: failure publication completes before the device frees its sink.
        failed_submission: unsafe { RetirementCounter::from_address(enc.failed_seq_ptr) },
    };

    // Retention bookkeeping is keyed by `submit_seq` and only needs the
    // staging Arcs to stay alive until `coherent_seq` catches up — moving
    // them from the current frame's `blit_retention` into its queue
    // keeps them alive regardless of which thread later runs the blits, so
    // this is safe to do here before handing the payload off.
    retire_visibility_buffer(enc, frame.header().submit_seq);
    retire_blit_reads(enc, frame.header().submit_seq);

    (params, payload)
}

/// Submit one finalized frame through the native backend.
///
/// The description and payload move together. Submission borrows their
/// slices only during this call, then returns the payload for recycling and
/// the separate native outcome.
/// This is the only part of submit that runs on the dedicated submit thread
/// in `Async` mode.
fn execute_submit(
    record: Option<&Arc<crate::metal::DeviceRecord>>,
    description: &SubmitDescription,
    payload: FramePayload,
    failure_ptr: u64,
) -> (FramePayload, SubmitOutcome) {
    let result = autoreleasepool(|_| {
        let Some(record) = record else {
            error!(target: LOG_TARGET, "SubmitFrame: missing device record");
            return SubmissionOutcome::new();
        };
        let frame = FrameSubmission {
            description,
            blits: if description.upload_pass_count == 0 {
                &payload.frame_blit_commands
            } else {
                &[]
            },
            passes: &payload.descriptors,
        };
        crate::metal::submit_frame(record, &frame)
    });
    let status = if result.success {
        0
    } else {
        0xC000_0001_u32.cast_signed()
    };
    if !result.success {
        // SAFETY: the device retains its mailbox until the submit worker joins.
        unsafe {
            crate::encoder_service::publish_failure(failure_ptr);
        }
        // A failed submission ends the encoder; a `Present` waiting for a frame
        // the failure leaves unfinished ends with the device's signal.
        if let Some(record) = record {
            record.present().frame_signal().end();
        }
    }
    let outcome = SubmitOutcome {
        status,
        #[cfg(perf_tracking)]
        drawable_wait_ns: result.drawable_wait_ns,
        #[cfg(perf_tracking)]
        present_wait_ns: result.present_wait_ns,
        #[cfg(perf_tracking)]
        snapshot: result.snapshot_flags,
        #[cfg(perf_tracking)]
        timings: result.timings,
    };
    (payload, outcome)
}

/// Recycle a finished payload.
///
/// Drain its passes' `commands` vecs back into the `PassState` pool, clear
/// the buffers (retaining their heap), and return the set to
/// `payload_pool` for the next frame's `finalize_submit`.
fn reclaim_payload(enc: &mut FrameEncoder, mut payload: FramePayload) {
    payload.clear(&mut enc.pass_state);
    enc.payload_pool.push(payload);
}

/// Convert one finalised `Pass` into a `PassDescriptor` payload for the unix-side replay.
///
/// The visibility buffer is attached only on passes that emit a `Counting`
/// command — binding it unconditionally makes Metal track the buffer in
/// the pass's resource residency set + CB dependency graph even when no
/// counter is written, and under `MTL_DEBUG_LAYER=1` the validator retains
/// per-pass tracking state proportional to pass count × frames (observed
/// as ~200 MiB/s growth in the Metal HUD). The flag is latched at
/// `emit_command` time in `passes.rs`, so this predicate is O(1) per pass.
fn pass_to_descriptor(
    p: &Pass,
    visibility_buffer_handle: MetalHandle<MTLBufferKind>,
) -> PassDescriptor {
    // The unix side resolves every pipeline bind to a retained object, so a
    // placeholder reaching it would be a dangling pointer.
    debug_assert!(
        !p.commands()
            .iter()
            .any(|c| c.cmd == CommandType::SetRenderPipelineState as u32
                && DeferredPipelineId::is_placeholder(c.param_b)),
        "a placeholder pipeline bind reached a pass descriptor"
    );
    let color_load_action = match p.color_load() {
        ColorLoad::Load => LoadAction::Load,
        ColorLoad::Clear { .. } => LoadAction::Clear,
        ColorLoad::DontCare => LoadAction::DontCare,
    };
    // Every clearing attachment reads this one colour on the unix side, so it
    // is taken from whichever attachment clears, not from attachment 0 alone.
    let (clear_r, clear_g, clear_b, clear_a) = p.color_clear_rgba().unwrap_or((0, 0, 0, 0));
    let (depth_load_action, depth_clear_value) = match p.depth_load() {
        DepthLoad::Load => (LoadAction::Load, f32::to_bits(1.0)),
        DepthLoad::Clear { value } => (LoadAction::Clear, value),
        DepthLoad::DontCare => (LoadAction::DontCare, f32::to_bits(1.0)),
    };
    let (stencil_load_action, stencil_clear_value) = match p.stencil_load() {
        StencilLoad::Load => (LoadAction::Load, 0),
        StencilLoad::Clear { value } => (LoadAction::Clear, value),
        StencilLoad::DontCare => (LoadAction::DontCare, 0),
    };
    let mut color_store_action = match p.color_store() {
        PassStoreAction::Store => StoreAction::Store,
        PassStoreAction::DontCare => StoreAction::DontCare,
    };
    if !p.color_resolve_texture().is_null() {
        color_store_action = color_store_action.with_resolve();
    }
    let depth_store_action = match p.depth_store() {
        PassStoreAction::Store => StoreAction::Store,
        PassStoreAction::DontCare => StoreAction::DontCare,
    };
    let stencil_store_action = match p.stencil_store() {
        PassStoreAction::Store => StoreAction::Store,
        PassStoreAction::DontCare => StoreAction::DontCare,
    };
    log_pass_depth_attach(p);
    let leading = p.leading_blits();
    let visibility_result_buffer =
        if !visibility_buffer_handle.is_null() && p.has_counting_visibility() {
            visibility_buffer_handle
        } else {
            MetalHandle::NULL
        };
    PassDescriptor {
        // The attachment is the multisampled companion where the target has
        // one, and the sRGB twin view of whichever texture that is whenever
        // the pass encodes on write; every load/store rule above still
        // reasons about the base handle, which is the same Metal texture.
        color_texture: p.color_attachment_texture(),
        color_resolve_texture: p.color_resolve_texture(),
        depth_texture: p.depth_texture(),
        commands_ptr: p.commands().as_ptr() as u64,
        visibility_result_buffer,
        leading_blits_ptr: if leading.is_empty() {
            0
        } else {
            leading.as_ptr() as u64
        },
        color_load_action,
        color_store_action,
        clear_r,
        clear_g,
        clear_b,
        clear_a,
        depth_load_action,
        depth_store_action,
        depth_clear_value,
        stencil_load_action,
        stencil_store_action,
        stencil_clear_value,
        command_count: u32::try_from(p.commands().len()).expect("per-pass command count fits u32"),
        leading_blits_count: u32::try_from(leading.len())
            .expect("per-pass leading blit count fits u32"),
        pass_flags: PassDescriptor::pack_flags(p.color_slice(), p.color_level(), p.depth_level()),
        reserved: 0,
        extra_color: core::array::from_fn(|i| {
            let a = &p.extra_color()[i];
            if !a.is_bound() {
                return ExtraColorDesc::NONE;
            }
            let store = match a.store() {
                PassStoreAction::Store => StoreAction::Store,
                PassStoreAction::DontCare => StoreAction::DontCare,
            };
            ExtraColorDesc {
                texture: a.attachment_texture(),
                resolve_texture: a.resolve_texture(),
                subresource: a.slice() | (a.level() << 8),
                load_action: match a.load() {
                    ColorLoad::Load => LoadAction::Load,
                    ColorLoad::Clear { .. } => LoadAction::Clear,
                    ColorLoad::DontCare => LoadAction::DontCare,
                },
                store_action: if a.resolve_texture().is_null() {
                    store
                } else {
                    store.with_resolve()
                },
                reserved: 0,
            }
        }),
    }
}

/// Diag probe: per-attachment load action + viewport.
///
/// A depth texture that only ever appears as `DepthLoad::Load` makes the
/// pass load undefined Private-storage memory — a shadow map that is never
/// cleared reads as garbage depth. The viewport is the smoking gun for
/// cascade caster passes whose D3D9 `SetViewport` doesn't cover the full
/// attachment: content lands only in the sub-rect, leaving the rest
/// cleared, and shadows appear/disappear as world positions project in/out
/// of that sub-rect. Once per `(depth_texture, viewport, color_size)`;
/// zero-cost when `mtld3d::d3d9::depth=trace` isn't enabled.
fn log_pass_depth_attach(p: &Pass) {
    if p.depth_texture().is_null() {
        return;
    }
    let (vpx, vpy, vpw, vph) = p.viewport();
    let (cw, ch) = p.color_size();
    let vp_key =
        (u64::from(vpx) << 48) ^ (u64::from(vpy) << 32) ^ (u64::from(vpw) << 16) ^ u64::from(vph);
    mtld3d_shared::log_once_trace_by!(
        target: DEPTH_TRACE_TARGET,
        key: p.depth_texture().raw().rotate_left(13) ^ vp_key,
        "depth: pass attach={:#x} load={:?} viewport=({vpx},{vpy},{vpw}x{vph}) color_size={cw}x{ch}",
        p.depth_texture(),
        p.depth_load()
    );
}

/// Synthetic blit-only `PassDescriptor`.
///
/// Carries an upload-prefix tail or trailing `StretchRect` blits, with no
/// color/depth attachments or render commands.
fn trailing_blit_descriptor(trailing_blits: &[BlitCommand]) -> PassDescriptor {
    PassDescriptor {
        color_texture: MetalHandle::NULL,
        color_resolve_texture: MetalHandle::NULL,
        depth_texture: MetalHandle::NULL,
        commands_ptr: 0,
        visibility_result_buffer: MetalHandle::NULL,
        leading_blits_ptr: trailing_blits.as_ptr() as u64,
        color_load_action: LoadAction::DontCare,
        color_store_action: StoreAction::DontCare,
        clear_r: 0,
        clear_g: 0,
        clear_b: 0,
        clear_a: 0,
        depth_load_action: LoadAction::DontCare,
        depth_store_action: StoreAction::DontCare,
        depth_clear_value: 0,
        stencil_load_action: LoadAction::DontCare,
        stencil_store_action: StoreAction::DontCare,
        stencil_clear_value: 0,
        command_count: 0,
        leading_blits_count: u32::try_from(trailing_blits.len())
            .expect("trailing blit count fits u32"),
        pass_flags: PassDescriptor::pack_flags(0, 0, 0),
        reserved: 0,
        extra_color: [ExtraColorDesc::NONE; 3],
    }
}

/// Apply the load/store optimiser rules in dependency order.
///
/// Rule I runs first: a clear-only pass whose every cleared target is fully
/// overwritten later in the submission before anything reads it is dropped
/// before Rule E could fold that dead clear into a later pass's load action,
/// and before Rule A's correction reasons over it. Rule E (coalesce) runs
/// next so the load/store finalisers see the merged pass list. Rule A
/// reverts eager `Load=DontCare` whose attachment is sampled later this
/// frame; Rules B/C set store actions on stable load actions. Rule G
/// strips dead color attachments from clear-only passes
/// (kills Apple's "Unused Texture" Insight on the cascade placeholder).
/// Rule H strips color from passes-with-draws where every draw had
/// `color_write_mask=0` (caster passes), rewriting `SetRenderPipelineState`
/// to the no-color variant so Metal's RP-format validation stays happy.
/// Rule F drops clear-only passes that nothing observes; must run after
/// Rule G so the cull picks up the strip. Rule J joins each remaining pass
/// into the one before it when both bind the same attachments; it runs after
/// Rule F so the passes Rule F dropped no longer separate two it can join.
/// Rule K runs last: a pass whose first draw covers render target 0 and that
/// still loads it discards instead, after every other rule has seen the
/// `Load` it opened with.
///
/// `presents_backbuffer` marks a submission that presents the back buffer
/// itself, not another swap chain's texture; only that one may drop the back
/// buffer's multisampled samples.
fn apply_pass_rules(enc: &mut FrameEncoder, frame_continues: bool, presents_backbuffer: bool) {
    enc.pass_state.drop_overwritten_clear_only_passes();
    enc.pass_state.coalesce_clear_only_passes();
    enc.pass_state.finalize_load_actions();
    enc.pass_state
        .finalize_store_actions(frame_continues, presents_backbuffer);
    enc.pass_state.strip_dead_color_in_clear_only_passes();
    enc.pass_state
        .strip_color_from_no_color_draw_passes(&enc.no_color_pipeline_alt);
    enc.pass_state.cull_dead_clear_only_passes();
    enc.pass_state.merge_adjacent_identical_passes();
    enc.pass_state.discard_covered_color_loads();
}

/// Per-frame cascade summary probe.
///
/// One row per frame listing every cascade depth handle that either (a)
/// received caster writes or (b) was bound as a fragment-sample target
/// this frame, with the counts for each. Built to localise tree
/// self-shadow flicker: a cascade with `samples>0 caster=0` is the smoking
/// gun — receiver sampled this cascade with no fresh caster content this
/// frame, falling back to whatever stale content survived from earlier (or
/// to the cleared 1.0 if the double-buffer sibling was also dry). Opt in
/// with `RUST_LOG=mtld3d::d3d9::cascade=trace`. Counter sites inside
/// `PassState` gate their own writes on the same `cascade=trace` target,
/// so the per-frame maps stay empty when the probe is off. No drain needed
/// in the off path — empty maps cost nothing to leave behind, and
/// `reset_frame` clears them on the next frame as a belt-and-braces
/// safety.
fn log_cascade_frame_summary(enc: &mut FrameEncoder) {
    if !log::log_enabled!(target: "mtld3d::d3d9::cascade", log::Level::Trace) {
        return;
    }
    let (frame_seq, rows) = enc.pass_state.take_cascade_frame_summary();
    if rows.is_empty() {
        return;
    }
    let mut buf = String::with_capacity(rows.len() * 48);
    for (tex, caster, samples) in &rows {
        let _ = std::fmt::Write::write_fmt(
            &mut buf,
            format_args!(" 0x{tex:x}[w={caster},r={samples}]"),
        );
    }
    log::trace!(
        target: "mtld3d::d3d9::cascade",
        "cascade-frame seq={frame_seq}{buf}",
    );
}

/// Move this frame's visibility buffers (if any were reserved) into the pool's retired list.
///
/// The list is keyed by `submit_seq` and each buffer's index in the frame.
/// A buffer becomes reusable once the GPU retires the frame (`coherent_seq`
/// catches up), which both releases it *and* unblocks `intake_completed` so
/// pending segments matched against this seq can be summed. Retiring evicts
/// nothing; the intake caps the free list once buffers come free.
fn retire_visibility_buffer(enc: &mut FrameEncoder, submit_seq: u64) {
    enc.visibility.retire_frame_buffers(submit_seq);
}

/// Move this frame's blit-source read guards into the pending queue.
///
/// Keyed by the frame's `submit_seq`. They're released when `coherent_seq`
/// reaches `submit_seq` — checked next `begin_frame`. Called from
/// `finalize_submit`, before submission: the move into
/// `blit_retention` keeps the reads alive across the blit
/// encode + commit path, whichever thread runs it.
fn retire_blit_reads(enc: &mut FrameEncoder, submit_seq: u64) {
    enc.blit_retention.queue(&mut enc.perf, submit_seq);
}

// ── Shader disk cache helpers ──

/// Open the cache file in append mode, creating it with its header if absent.
///
/// Caller invokes lazily on first miss-compile, after the pre-warm thread
/// has already validated the file's schema, so a non-empty file we
/// encounter here is guaranteed to already start with a valid header.
/// `CacheWriter` serialises appends and compaction through a stable sidecar.
fn open_or_create_cache_file(
    path: Option<&std::path::Path>,
) -> std::io::Result<shader_cache::CacheWriter> {
    let Some(path) = path else {
        return Err(std::io::Error::other("shader_cache_path unavailable"));
    };
    shader_cache::CacheWriter::open(path)
}

/// A `GetRenderTargetData` the encoder queues (see `FrameEncoder::queue_color_readback`).
pub struct ColorReadback {
    pub color_handle: u64,
    pub texture_id: TextureId,
    pub level: u32,
    pub slice: u32,
    pub width: u32,
    pub height: u32,
    pub bytes_per_row: u32,
    /// The source texture's logical extent, which `level` is measured against.
    pub logical_size: (u32, u32),
    /// The destination, leased from the PE side until this drops.
    pub pages: PageBox,
    /// Address of the API thread's `AtomicU32` the submission stores 0 into on a failed encode.
    pub outcome: u64,
}
