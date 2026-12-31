//! `mtld3d.conf` parser.
//!
//! Pure-string in, typed config out — no I/O, no env reads. The
//! PE-side wrapper in `windows/d3d9/src/config.rs` does the
//! EXE-relative file lookup, reads the environment and feeds both to [`parse`];
//! this module is host-testable through `cargo test -p mtld3d-core
//! --target aarch64-apple-darwin`.

use log::info;
use mtld3d_shared::{
    log_once_warn,
    micro_hertz::{self, MICRO_HZ_PER_HZ},
    mtl::{ColorSpacePolicy, SoftwareCursorPolicy},
};

use crate::{app_profile::AppProfile, shader_emit::ShaderLanguage};

/// Byte cap of the `PageBox` recycle pool when `memory.pageboxPoolCapMB` is not set.
///
/// The pool is constructed before any configuration is resolved and sized
/// from this, so the number lives here and nowhere else.
pub const DEFAULT_PAGEBOX_POOL_CAP_BYTES: u64 = 128 * 1024 * 1024;

/// Decimal places `present.clock` keeps: the rate is stored in micro-hertz.
const CLOCK_PLACES: u32 = 6;

/// The lowest non-zero `present.clock`, 1 Hz.
///
/// A clock below one frame a second is a typo rather than a frame rate, and
/// the frame-latency wait scales its timeout with the clock's period.
const CLOCK_MIN_MICRO_HZ: u32 = MICRO_HZ_PER_HZ;

/// The highest `present.clock`, 1000 Hz, which keeps the micro-hertz value inside a `u32`.
const CLOCK_MAX_MICRO_HZ: u32 = 1000 * MICRO_HZ_PER_HZ;

/// What the name of every per-option environment variable starts with.
///
/// The rest of the name is the option's key in upper case with its dots as
/// underscores: `MTLD3D_CONFIG_COLOR_HDR_ENABLE` sets `color.hdr.enable`.
pub const VARIABLE_PREFIX: &str = "MTLD3D_CONFIG_";

/// Every option key, in the order [`assign`] decodes them.
///
/// A variable name has lost the case of its key, so finding the key takes
/// this list. [`apply`] refuses a key that is missing here, whatever source
/// names it.
const KEYS: [&str; 33] = [
    "debug.capsAll",
    "debug.mainThreadChecker",
    "debug.failNextSubmit",
    "color.hdr.enable",
    "color.space",
    "cursor.scale",
    "cursor.software",
    "shaderCache.enable",
    "shaderCache.dir",
    "shader.asyncCompile",
    "shader.language",
    "log.dir",
    "debug.bytecodeDumpDir",
    "debug.skipShaders",
    "debug.presentGateFile",
    "debug.presentOccluded",
    "query.flushImmediate",
    "query.eventImmediate",
    "depth.aliasSameSize",
    "buffer.ignoreLockBounds",
    "buffer.drawTimeUpload",
    "memory.vbibRetentionCapMB",
    "memory.vramBudgetMB",
    "memory.pageboxPoolCapMB",
    "present.maxFps",
    "present.clock",
    "present.maxFrameLatency",
    "render.scale",
    "render.lodBias",
    "render.panelFit",
    "adapter.spoof",
    "caps.dfFormats",
    "display.maxResolutions",
];

/// Resolved runtime configuration.
///
/// One instance per `IDirect3D9`, built at `Direct3DCreate9` from the user's
/// `mtld3d.conf` (or all-defaults if the file is absent) and shared with every
/// device that interface creates.
///
/// Field shape stays flat — the dotted file keys (`debug.capsAll`,
/// `color.hdr.enable`, …) are a file-namespace choice for the user,
/// not a nesting choice for the struct. A flat layout keeps call sites
/// a single field access (`cfg.caps_all` vs. `cfg.debug.caps_all`)
/// and avoids a pointless sub-struct.
#[derive(Debug, PartialEq, Eq)]
// File-shape: each key maps to one independent toggle; nesting them
// into a state machine or two-variant enums obscures the conf-file
// mapping for no real benefit.
#[allow(clippy::struct_excessive_bools)]
pub struct Mtld3dConfig {
    /// Diagnostic mode: OR-in spec-max capability bits so the game requests every feature.
    ///
    /// Surfaces unimplemented paths via `log_once_warn!`. Default:
    /// `false`. File key: `debug.capsAll`.
    pub caps_all: bool,
    /// Load Apple's Main Thread Checker into the process at the first `Direct3DCreate9`.
    ///
    /// The checker swizzles `AppKit` so a UI call off the main thread is
    /// reported on stderr, or ends the process there when its own
    /// `MTC_CRASH_ON_REPORT` variable is set. The test suite turns it on;
    /// a game never needs it. Default: `false`. File key:
    /// `debug.mainThreadChecker`.
    pub main_thread_checker: bool,
    /// Refuse the device's first frame submission as if the native runtime had rejected it.
    ///
    /// A seam for the test suite: it latches the device failure a Metal
    /// error would, so the suite can drive what a device does once it can no
    /// longer submit frames. A game never needs it; it only breaks the
    /// device. Each submission pays one relaxed load of the armed flag.
    /// Default: `false`. File key: `debug.failNextSubmit`.
    pub fail_next_submit: bool,
    /// Enable HDR present pipeline on EDR-capable displays.
    ///
    /// The display gates this, not the value: the present pipeline only
    /// goes HDR when the attached screen reports EDR headroom, so a
    /// non-EDR display renders identically either way. On a panel that
    /// does have headroom the HDR route is the better-looking one (the
    /// SDR blit throws away every nit above paper white), which is why
    /// it is the default rather than an opt-in. Set `false` to force
    /// the SDR blit regardless of display capability. Default: `true`.
    /// File key: `color.hdr.enable`.
    pub hdr_enable: bool,
    /// Colorspace tagging policy for the `CAMetalLayer` (both SDR and HDR paths).
    ///
    /// Default: [`ColorSpacePolicy::Passthrough`] — tag with the
    /// display's native `CGColorSpace`, max-vibrance rendering. File
    /// key: `color.space` (`passthrough` | `accurate`).
    pub color_space: ColorSpacePolicy,
    /// Cursor bitmap enlargement factor, hardware HCURSOR and software sprite alike.
    ///
    /// Default: [`CursorScale::Auto`], which follows Wine's retina mode (2
    /// when the prefix runs in retina mode, else 1). `Fixed(n)` overrides with
    /// the user's chosen multiplier (still clamped to `[1, 8]` at use
    /// site). File key: `cursor.scale` (`auto` | positive integer).
    pub cursor_scale: CursorScale,
    /// Draw the cursor in the unix-side overlay window instead of the hardware HCURSOR.
    ///
    /// Default: [`SoftwareCursorPolicy::Off`], the hardware cursor, because the
    /// overlay window sends the game window through the compositor. `Auto` turns
    /// it on when the HDR present path is active, `On` forces it. Resolved on
    /// the unix side at device creation. File key: `cursor.software`
    /// (`auto` | `true` | `false`).
    pub cursor_software: SoftwareCursorPolicy,
    /// Use the persistent on-disk shader cache.
    ///
    /// Default: `true`. File key: `shaderCache.enable`.
    pub shader_cache_enable: bool,
    /// Directory the shader cache file goes into, with its lock and temporary files.
    ///
    /// Resolved against the executable's directory; an absolute path stands
    /// as is. Empty string = the executable's directory. Default: `""`. File
    /// key: `shaderCache.dir`.
    pub shader_cache_dir: String,
    /// Build first-seen shader libraries and render pipelines on worker threads.
    ///
    /// A draw whose build is still in flight is left out of the frame when
    /// every target it depends on is rebuilt every frame, and kept otherwise,
    /// its submission waiting for the build. `false` keeps every such draw.
    /// Default: `true`. File key: `shader.asyncCompile`.
    pub shader_async_compile: bool,
    /// Language every shader is handed to Metal in, at launch and live.
    ///
    /// `Msl` is source text. `Air` is the bitcode Metal's compiler would make
    /// of it, written without the compiler, and a shader whose AIR is refused
    /// is built from MSL. The shader cache holds neither, so changing the
    /// language keeps it. Default: [`ShaderLanguage::Msl`]. File key:
    /// `shader.language`.
    pub shader_language: ShaderLanguage,
    /// Directory the process's log file and GPU traces go into.
    ///
    /// Resolved against the executable's directory; an absolute path stands
    /// as is. Empty string = `mtld3d-logs` beside the executable. The log
    /// file is one per process, so the first `Direct3DCreate9` names its
    /// location and later ones leave it. Default: `""`. File key: `log.dir`.
    pub log_dir: String,
    /// Directory to dump raw DXSO bytecode into on first sight of each shader id.
    ///
    /// Empty string = disabled. Default: `""`. File key:
    /// `debug.bytecodeDumpDir`.
    pub bytecode_dump_dir: String,
    /// Shader-identity bisection probe.
    ///
    /// Drop any draw whose VS or PS `pair_id` hash appears in this
    /// list. Default: empty. File key: `debug.skipShaders` —
    /// comma-separated hex u64s, optional `0x` prefix.
    pub skip_shaders: Vec<u64>,
    /// Park the presenter before each drawable while this file exists.
    ///
    /// A seam for the test suite: with the file present a frame's render
    /// work commits and a read-back completes while nothing reaches the
    /// screen. Relative to the executable's directory, an absolute path
    /// stands; resolved to a unix path once per device at queue creation.
    /// Empty = no gate. Default: `""`. File key: `debug.presentGateFile`.
    pub present_gate_file: String,
    /// Acquire and present drawables for a window that reads as occluded.
    ///
    /// A seam for the test suite: its windows stay hidden, and a present
    /// into a hidden window otherwise skips the drawable, so without this
    /// nothing that `nextDrawable` reaches runs under the Main Thread
    /// Checker. A game never needs it: an occluded window shows nothing.
    /// Default: `false`. File key: `debug.presentOccluded`.
    pub present_occluded: bool,
    /// Answer a pending occlusion FLUSH poll immediately.
    ///
    /// Skips the kernel block on `MTLCommandBuffer::waitUntilCompleted` and
    /// answers with the permissive count instead. Default: `false`, the
    /// spec-correct wait, because an engine that polls with FLUSH reads the
    /// count it gets back (a pixel-visibility fraction, an occlusion cull).
    /// `true` is only for a title verified to use the poll as a submission
    /// throttle, without reading the count or gating reuse of CPU-writable
    /// dynamic storage. Metal cannot track a CPU write through
    /// `D3DLOCK_NOOVERWRITE` into pages a queued draw still reads. The `wow`
    /// profile currently sets it because skipping its loading-screen waits was
    /// measured to save seconds per load; that benefit does not establish the
    /// absence of this hazard. File key: `query.flushImmediate`.
    pub query_flush_immediate: bool,
    /// Answer every EVENT query poll as completed at once.
    ///
    /// Skips the GPU-retirement fence: no early submit of the recording
    /// frame, no wait for the issued seq to retire. Default: `false`, the
    /// spec-correct answer, because an application may recycle dynamic
    /// storage behind it. `true` is only for a title verified to use the
    /// query as a CPU run-ahead throttle, without gating reuse of
    /// CPU-writable dynamic storage on it. Metal cannot track a CPU write
    /// through `D3DLOCK_NOOVERWRITE` into pages a queued draw still reads.
    /// The `wow` profile sets it because `gxFixLag` polls such a throttle
    /// every frame and the real fence serialises its CPU and GPU work. File
    /// key: `query.eventImmediate`.
    pub query_event_immediate: bool,
    /// A newly bound same-size depth-stencil texture inherits the previous one's contents.
    ///
    /// D3D9-era drivers commonly backed all equal-size depth-stencil
    /// surfaces with one physical allocation, so engines of that era
    /// bind a *different* depth texture of the same dimensions and rely
    /// on the just-rendered scene depth being visible through it (the
    /// point of the trick: z-test one handle while sampling the other,
    /// which D3D9 forbids on a single surface). When enabled, binding a
    /// texture-backed depth-stencil whose dimensions match the
    /// previously bound one queues a GPU copy of the previous contents
    /// into it. Default: `false` — engines that clear every depth
    /// target before use (the common case) would pay one full-surface
    /// copy per switch for nothing. File key: `depth.aliasSameSize`.
    pub depth_alias_same_size: bool,
    /// Disbelieve the `[OffsetToLock, SizeToLock)` window a `Lock` on a static VB/IB announces.
    ///
    /// Every vertex or index buffer except a `DEFAULT` + `DYNAMIC` one
    /// keeps its CPU staging separate from the device buffer the GPU
    /// reads, so only the bytes recorded at `Lock` are uploaded. A
    /// handful of D3D9-era titles write past the window they named, and a
    /// real driver never noticed because the pointer it handed back was
    /// into the one allocation the GPU read. Default: `false`, the
    /// announcement is taken at its word: that is the dirty range the
    /// D3D9 contract describes, and the only affordable one here. Set
    /// `true` for a title whose geometry is stretched, folded or missing
    /// where it re-locks a static buffer: the announcement then binds
    /// only for a `MANAGED` or `DYNAMIC` buffer and every other one
    /// uploads whole. A whole-buffer range always overlaps a range a draw
    /// already read this frame, so it is not a wider copy but a rename: a
    /// fresh device buffer, a full device-to-device preserve copy, and
    /// retention against `memory.vbibRetentionCapMB`.
    /// File key: `buffer.ignoreLockBounds`.
    pub buffer_ignore_lock_bounds: bool,
    /// Upload a static VB/IB's written bytes at the draw that reads them, not at `Unlock`.
    ///
    /// A per-game quirk for a title that keeps writing through a `Lock`
    /// pointer after `Unlock`, which D3D9 leaves undefined. With it on, a
    /// `Staged` buffer keeps its CPU copy for its whole life, `Unlock`
    /// uploads nothing, and each draw uploads what was written since the
    /// last upload, so the writes made between `Unlock` and that draw reach
    /// the GPU and the late writes land in memory the buffer still owns.
    /// Writes after that draw wait for the next `Lock`. Default: `false`.
    /// File key: `buffer.drawTimeUpload`.
    pub buffer_draw_time_upload: bool,
    /// Proactive cap on live VB/IB retained-`PageBox` bytes.
    ///
    /// When live retention reaches this, the capped alloc path (a Lock
    /// rename, or a `Staged` buffer's `Unlock` snapshot) and the create of a
    /// vertex or index buffer drain retired backings and, if still over,
    /// force a mid-frame GPU-sync before allocating, bounding peak PE-heap
    /// retention so a camera-turn rename burst can't thrash the 32-bit game
    /// process.
    /// This is the only bound: allocation itself is infallible, so `0`
    /// means unbounded retention and an abort if the address space does
    /// run out (the A/B baseline arm). Default: 512 MiB. File key:
    /// `memory.vbibRetentionCapMB` (value in MiB).
    pub vbib_retention_cap_bytes: u64,
    /// Ceiling for the figure `GetAvailableTextureMem` advertises.
    ///
    /// `0` lifts the ceiling.
    ///
    /// An engine of this era sizes its texture and streaming pools off that
    /// figure and commits against it, so on a 32-bit guest an unrestricted
    /// report invites a title past the process address space. What fails then
    /// is a Metal command buffer, out of memory, whose rendering is discarded.
    /// Default: 1 GiB on a 32-bit guest, no ceiling on 64-bit. File key:
    /// `memory.vramBudgetMB` (value in MiB).
    pub vram_budget_cap_bytes: u64,
    /// Byte cap for the `PageBox` recycle pool. `0` = pool disabled.
    ///
    /// VB/IB `PageBox`es retired by the encoder's retention drain are
    /// parked in a per-size-class pool and handed back to the next
    /// same-size Lock-rename alloc, instead of cycling through the
    /// global allocator (whose page-return policy decommits them,
    /// making the game's first touch of every fresh box fault). The
    /// A/B measured ~900 MB/s of rename traffic collapsing to a few
    /// MB/s and a ~50x drop in process fault rate with the pool on;
    /// parked bytes peaked at 53 MiB in a quiet scene, so the default
    /// leaves ~2x headroom for busy scenes. The cap bounds the
    /// committed bytes the pool may park; over-cap boxes drop to the
    /// allocator as before. Texture staging shares the cap and may hold at
    /// most a quarter of it. The pool is one per process, so the value the
    /// most recent `Direct3DCreate9` resolved is the one in force. Default:
    /// 128 MiB. File key: `memory.pageboxPoolCapMB` (value in MiB).
    pub pagebox_pool_cap_bytes: u64,
    /// Frame-rate ceiling applied via the present-throttle duration.
    ///
    /// Independent of the guest's vsync request. When both this and
    /// vsync are active the lower rate wins (the throttle takes the
    /// longer of the two frame durations); with vsync off it caps the
    /// otherwise-unthrottled free-run. `0` = uncapped. Default: `0`.
    /// File key: `present.maxFps`.
    pub present_max_fps: u32,
    /// The rate presents are released at in micro-hertz, `0` = no clock.
    ///
    /// For games that count presents to time themselves. A swap chain at
    /// `DEFAULT` or `ONE` presents once per tick, one at `TWO` to `FOUR` once
    /// per second to fourth tick, also on a display that runs the rate itself;
    /// `IMMEDIATE` is not clocked. Under a clock, `present.maxFps` and a
    /// fullscreen mode's rate pace only `IMMEDIATE`. The file takes `0` or a
    /// rate from 1 to 1000 Hz, decimals allowed up to six places (`59.94` is
    /// `59_940_000`). Default: `0`. File key: `present.clock`.
    pub present_clock_micro_hz: u32,
    /// Frames the GPU may fall behind `Present`, overriding the game's own request.
    ///
    /// `0` is `auto`: an extended device enforces what its
    /// `SetMaximumFrameLatency` asked for, and every device 3 until then. A
    /// number from 1 to 30 replaces the game's value in either direction, a
    /// lower one for input latency, a higher one for smoothness in a game
    /// whose frame times vary. Default: `auto`. File key:
    /// `present.maxFrameLatency`.
    pub present_max_frame_latency: u32,
    /// Render resolution as a percentage of the reported back buffer, `MetalFX`-upscaled.
    ///
    /// `100` (the default) renders at the size the game sees, which is an
    /// exact identity: every derived rect is unscaled and present stays a 1:1
    /// copy. Below 100 the scene rasterizes on a smaller grid and `MetalFX`
    /// upscales it on present, trading pixels for frame rate. Stored as a
    /// percentage rather than a float so the arithmetic is integer-only and
    /// the struct keeps its `Eq`; the file key is written as a float. File
    /// key: `render.scale` (e.g. `0.75`), accepted range `(0, 1.0]`.
    pub render_scale_percent: u32,
    /// Bias texture LOD by `log2(render.scale)` so textures keep their presented-size detail.
    ///
    /// A sampler picks its mip level from the render grid, so under a reduced
    /// `render.scale` every texture is sampled coarser than the presented
    /// resolution warrants. On (the default), every draw into a scaled target
    /// adds `log2(scale)` to its sampled stages' bias, which is what the
    /// spatial-upscaler integration guides prescribe. Nothing changes at the
    /// identity. File key: `render.lodBias`.
    pub render_lod_bias: bool,
    /// Rasterize a back buffer larger than the panel at the panel's pixels.
    ///
    /// On a screen scaled down to its panel (a "More Space" mode) the display
    /// shows no more pixels than the panel's, so on (the default) a back
    /// buffer larger than the panel in either axis rasterizes at back buffer
    /// × panel / backing per axis, and present is a 1:1 copy into the
    /// drawable capped at the panel. What D3D9 reports stays the back
    /// buffer's size; read-backs resample from the smaller texture. Off
    /// renders at the back buffer's size. File key: `render.panelFit`.
    pub render_panel_fit: bool,
    /// Present the adapter as a well-known GPU vendor.
    ///
    /// D3D9-era engines pick vendor-specific render paths (a depth copy
    /// via `StretchRect` on one vendor, a resolve hack on another) and
    /// disable those paths for a vendor they do not recognize, leaving
    /// depth-dependent effects reading a buffer nothing updates. The
    /// spoof fills `GetAdapterIdentifier` with a consistent vendor id,
    /// device id, description, driver name and driver version. Default:
    /// [`AdapterSpoof::None`] — report the real identity. File key:
    /// `adapter.spoof` (`none` | `nvidia` | `amd`).
    pub adapter_spoof: AdapterSpoof,
    /// Advertise the `DF24` / `DF16` sampleable-depth formats.
    ///
    /// These fourccs existed on one vendor's hardware. A game that
    /// probes them next to `INTZ` and finds both can take a mixed path
    /// no real GPU ever ran; hiding them (`false`) keeps such engines on
    /// the plain `INTZ` route (`INTZ` stays advertised). Default:
    /// `true`. File key: `caps.dfFormats`.
    pub df_formats: bool,
    /// The most display sizes the adapter offers a game, `0` for every size.
    ///
    /// By default `EnumAdapterModes` and the main module's
    /// `EnumDisplaySettings` offer every size Wine lists and a fullscreen
    /// device can set, at every refresh rate, as a display driver does. Wine's
    /// list under `EmulateModeset` runs to forty-odd sizes, which overflows a
    /// resolution menu built with a fixed number of entries. A non-zero value
    /// offers at most that many sizes, the largest ones and always the desktop,
    /// each still at every refresh rate. Only what a game enumerates shrinks:
    /// a fullscreen request for any size Wine lists is still set. Default:
    /// `0`. File key: `display.maxResolutions`.
    pub max_resolutions: u32,
}

/// `adapter.spoof` policy: the vendor identity `GetAdapterIdentifier` reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterSpoof {
    None,
    Nvidia,
    Amd,
}

/// `cursor.scale` policy.
///
/// `Auto` takes the multiplier from Wine's retina mode, 2 when it is on
/// and 1 otherwise; `Fixed(n)` forces it to `n` (still clamped to `[1, 8]`
/// at the use site to match the HCURSOR bitmap downstream's expected
/// range).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CursorScale {
    Auto,
    Fixed(u32),
}

impl CursorScale {
    /// Resolve the cursor upscale factor for Wine's retina factor.
    ///
    /// Called again whenever the unix side republishes the factor, so
    /// `Fixed` has to keep answering with the user's number: a setting that
    /// pins the cursor size means pinned. The clamp is the range the HCURSOR
    /// builder accepts.
    #[must_use]
    pub const fn resolve(self, backing_scale: u32) -> u32 {
        let requested = match self {
            Self::Auto => backing_scale,
            Self::Fixed(n) => n,
        };
        // `u32::clamp` is not const.
        if requested < 1 {
            1
        } else if requested > 8 {
            8
        } else {
            requested
        }
    }
}

impl Default for Mtld3dConfig {
    fn default() -> Self {
        Self {
            caps_all: false,
            main_thread_checker: false,
            fail_next_submit: false,
            hdr_enable: true,
            color_space: ColorSpacePolicy::Passthrough,
            cursor_scale: CursorScale::Auto,
            cursor_software: SoftwareCursorPolicy::Off,
            shader_cache_enable: true,
            shader_cache_dir: String::new(),
            shader_async_compile: true,
            shader_language: ShaderLanguage::Msl,
            log_dir: String::new(),
            bytecode_dump_dir: String::new(),
            skip_shaders: Vec::new(),
            present_gate_file: String::new(),
            present_occluded: false,
            query_flush_immediate: false,
            query_event_immediate: false,
            depth_alias_same_size: false,
            buffer_ignore_lock_bounds: false,
            buffer_draw_time_upload: false,
            vbib_retention_cap_bytes: 512 * 1024 * 1024,
            // The 32-bit address space is the ceiling that matters, not the
            // GPU's memory: a unified-memory Mac has far more than a D3D9
            // title can use, while the guest process runs out first.
            vram_budget_cap_bytes: if cfg!(target_pointer_width = "32") {
                1024 * 1024 * 1024
            } else {
                0
            },
            pagebox_pool_cap_bytes: DEFAULT_PAGEBOX_POOL_CAP_BYTES,
            present_max_fps: 0,
            present_clock_micro_hz: 0,
            present_max_frame_latency: 0,
            render_scale_percent: 100,
            render_lod_bias: true,
            render_panel_fit: true,
            adapter_spoof: AdapterSpoof::None,
            df_formats: true,
            max_resolutions: 0,
        }
    }
}

/// Resolve the configuration layers into a [`Mtld3dConfig`].
///
/// Weakest first: the [`Default`] values, then the built-in
/// [`AppProfile`] for this application if it has one, then the
/// `mtld3d.conf` body, then the `MTLD3D_CONFIG_<KEY>` variables, then the
/// `MTLD3D_CONFIG` env override. A key set by a later layer wins, so a
/// user can always take one option back from a profile without losing the
/// rest of it.
///
/// `file_src` is the file body (newline-separated `key = value`),
/// `variables` holds the name and value of every variable whose name
/// starts with [`VARIABLE_PREFIX`], one option each, `env_override` is
/// the `MTLD3D_CONFIG` body (semicolon-separated `key=value`), and a
/// profile's settings use that form too. All of them flow through the
/// same per-value decode. Missing keys keep the value the layer below
/// left, and so does a variable whose value is blank.
///
/// Unrecognised keys, malformed entries, and unparseable values fire
/// `log_once_warn!` (tagged with `mtld3d.conf line N` for file input,
/// the variable's name for env input, and the profile's name for a profile)
/// so a typo doesn't silently no-op, then parsing continues. The
/// pure-string interface keeps the parser host-testable.
#[must_use]
pub fn parse(
    profile: Option<&AppProfile>,
    file_src: &str,
    variables: &[(String, String)],
    env_override: Option<&str>,
) -> Mtld3dConfig {
    let mut cfg = Mtld3dConfig::default();
    if let Some(profile) = profile {
        let source = format!("app profile '{}'", profile.name());
        for segment in profile.settings().split(';') {
            apply_line(&mut cfg, segment, &source, None);
        }
    }
    for (lineno, raw_line) in file_src.lines().enumerate() {
        apply_line(&mut cfg, raw_line, "mtld3d.conf", Some(lineno));
    }
    for (name, value) in variables {
        apply_variable(&mut cfg, name, value);
    }
    if let Some(env) = env_override {
        for segment in env.split(';') {
            apply_line(&mut cfg, segment, "MTLD3D_CONFIG", None);
        }
    }
    cfg
}

/// Set the option the environment variable `name` stands for.
fn apply_variable(cfg: &mut Mtld3dConfig, name: &str, value: &str) {
    let value = value.trim();
    if value.is_empty() {
        return;
    }
    if let Some(key) = KEYS.into_iter().find(|key| variable_name(key) == name) {
        apply(cfg, name, key, unquote(value));
    } else {
        log_once_warn!(
            target: crate::LOG_TARGET,
            "{name}: no option has this variable → ignored"
        );
    }
}

/// The environment variable that sets the option `key`.
fn variable_name(key: &str) -> String {
    format!(
        "{VARIABLE_PREFIX}{}",
        key.replace('.', "_").to_ascii_uppercase()
    )
}

fn apply_line(cfg: &mut Mtld3dConfig, raw: &str, source: &str, lineno: Option<usize>) {
    let line = raw.trim();
    if line.is_empty() || line.starts_with('#') {
        return;
    }
    let Some(eq) = line.find('=') else {
        if let Some(n) = lineno {
            log_once_warn!(
                target: crate::LOG_TARGET,
                "{source} line {}: missing '=' → ignored",
                n + 1
            );
        } else {
            log_once_warn!(
                target: crate::LOG_TARGET,
                "{source}: segment missing '=' → ignored"
            );
        }
        return;
    };
    let key = line[..eq].trim();
    let value = unquote(line[eq + 1..].trim());
    apply(cfg, source, key, value);
}

/// Emit one `info!` line per resolved option.
///
/// Called from the PE-side `load()` after parse; users see exactly what
/// the runtime is acting on, even when the file is absent (defaults
/// logged too).
pub fn log_options(cfg: &Mtld3dConfig) {
    info!(target: crate::LOG_TARGET, "config: debug.capsAll = {}", cfg.caps_all);
    info!(
        target: crate::LOG_TARGET,
        "config: debug.mainThreadChecker = {}", cfg.main_thread_checker
    );
    info!(
        target: crate::LOG_TARGET,
        "config: debug.failNextSubmit = {}", cfg.fail_next_submit
    );
    info!(target: crate::LOG_TARGET, "config: color.hdr.enable = {}", cfg.hdr_enable);
    info!(
        target: crate::LOG_TARGET,
        "config: color.space = {}",
        color_space_label(cfg.color_space)
    );
    info!(
        target: crate::LOG_TARGET,
        "config: cursor.scale = {}",
        cursor_scale_label(cfg.cursor_scale)
    );
    info!(
        target: crate::LOG_TARGET,
        "config: cursor.software = {}",
        cursor_software_label(cfg.cursor_software)
    );
    info!(
        target: crate::LOG_TARGET,
        "config: shaderCache.enable = {}", cfg.shader_cache_enable
    );
    info!(
        target: crate::LOG_TARGET,
        "config: shaderCache.dir = {:?}", cfg.shader_cache_dir
    );
    info!(
        target: crate::LOG_TARGET,
        "config: shader.asyncCompile = {}", cfg.shader_async_compile
    );
    info!(
        target: crate::LOG_TARGET,
        "config: shader.language = {}",
        shader_language_label(cfg.shader_language)
    );
    info!(target: crate::LOG_TARGET, "config: log.dir = {:?}", cfg.log_dir);
    info!(
        target: crate::LOG_TARGET,
        "config: debug.bytecodeDumpDir = {:?}", cfg.bytecode_dump_dir
    );
    info!(
        target: crate::LOG_TARGET,
        "config: debug.skipShaders = {} hash(es)", cfg.skip_shaders.len()
    );
    info!(
        target: crate::LOG_TARGET,
        "config: debug.presentGateFile = {:?}", cfg.present_gate_file
    );
    info!(
        target: crate::LOG_TARGET,
        "config: debug.presentOccluded = {}", cfg.present_occluded
    );
    info!(
        target: crate::LOG_TARGET,
        "config: query.flushImmediate = {}", cfg.query_flush_immediate
    );
    info!(
        target: crate::LOG_TARGET,
        "config: query.eventImmediate = {}", cfg.query_event_immediate
    );
    info!(
        target: crate::LOG_TARGET,
        "config: depth.aliasSameSize = {}", cfg.depth_alias_same_size
    );
    info!(
        target: crate::LOG_TARGET,
        "config: buffer.ignoreLockBounds = {}", cfg.buffer_ignore_lock_bounds
    );
    info!(
        target: crate::LOG_TARGET,
        "config: buffer.drawTimeUpload = {}", cfg.buffer_draw_time_upload
    );
    info!(
        target: crate::LOG_TARGET,
        "config: memory.vbibRetentionCapMB = {}",
        cfg.vbib_retention_cap_bytes / (1024 * 1024)
    );
    info!(
        target: crate::LOG_TARGET,
        "config: memory.vramBudgetMB = {}",
        cfg.vram_budget_cap_bytes / (1024 * 1024)
    );
    info!(
        target: crate::LOG_TARGET,
        "config: memory.pageboxPoolCapMB = {}",
        cfg.pagebox_pool_cap_bytes / (1024 * 1024)
    );
    info!(
        target: crate::LOG_TARGET,
        "config: present.maxFps = {}", cfg.present_max_fps
    );
    info!(
        target: crate::LOG_TARGET,
        "config: present.clock = {}",
        micro_hertz::hz(cfg.present_clock_micro_hz)
    );
    if cfg.present_clock_micro_hz != 0 && cfg.present_max_fps != 0 {
        log_once_warn!(
            target: crate::LOG_TARGET,
            "config: present.clock is set, so present.maxFps = {} caps IMMEDIATE presents only",
            cfg.present_max_fps
        );
    }
    info!(
        target: crate::LOG_TARGET,
        "config: present.maxFrameLatency = {}",
        frame_latency_label(cfg.present_max_frame_latency)
    );
    info!(
        target: crate::LOG_TARGET,
        "config: render.scale = {}",
        f64::from(cfg.render_scale_percent) / 100.0
    );
    info!(target: crate::LOG_TARGET, "config: render.lodBias = {}", cfg.render_lod_bias);
    info!(target: crate::LOG_TARGET, "config: render.panelFit = {}", cfg.render_panel_fit);
    info!(
        target: crate::LOG_TARGET,
        "config: adapter.spoof = {}",
        adapter_spoof_label(cfg.adapter_spoof)
    );
    info!(
        target: crate::LOG_TARGET,
        "config: caps.dfFormats = {}", cfg.df_formats
    );
    info!(
        target: crate::LOG_TARGET,
        "config: display.maxResolutions = {}", cfg.max_resolutions
    );
}

/// How `present.maxFrameLatency` reads in the log: `auto` for `0`, the frame count otherwise.
#[must_use]
pub fn frame_latency_label(frames: u32) -> String {
    if frames == 0 {
        "auto".to_owned()
    } else {
        frames.to_string()
    }
}

const fn color_space_label(p: ColorSpacePolicy) -> &'static str {
    match p {
        ColorSpacePolicy::Passthrough => "passthrough",
        ColorSpacePolicy::Accurate => "accurate",
    }
}

fn cursor_scale_label(s: CursorScale) -> String {
    match s {
        CursorScale::Auto => "auto".to_owned(),
        CursorScale::Fixed(n) => n.to_string(),
    }
}

const fn cursor_software_label(p: SoftwareCursorPolicy) -> &'static str {
    match p {
        SoftwareCursorPolicy::Auto => "auto",
        SoftwareCursorPolicy::On => "true",
        SoftwareCursorPolicy::Off => "false",
    }
}

/// Set the option `key` names, or warn that no option has that name.
fn apply(cfg: &mut Mtld3dConfig, source: &str, key: &str, value: &str) {
    if !KEYS.contains(&key) || !assign(cfg, source, key, value) {
        log_once_warn!(
            target: crate::LOG_TARGET,
            "{source}: unknown key '{key}' → ignored"
        );
    }
}

/// Decode `value` into the field of `key`; `false` when `key` has no field.
///
/// A value that does not decode is warned about here and keeps the field, and
/// the key still counts as known.
fn assign(cfg: &mut Mtld3dConfig, source: &str, key: &str, value: &str) -> bool {
    match key {
        "debug.capsAll" => assign_bool(source, key, value, &mut cfg.caps_all),
        "debug.mainThreadChecker" => {
            assign_bool(source, key, value, &mut cfg.main_thread_checker);
        }
        "debug.failNextSubmit" => assign_bool(source, key, value, &mut cfg.fail_next_submit),
        "color.hdr.enable" => assign_bool(source, key, value, &mut cfg.hdr_enable),
        "color.space" => assign_color_space(source, value, &mut cfg.color_space),
        "cursor.scale" => assign_cursor_scale(source, value, &mut cfg.cursor_scale),
        "cursor.software" => assign_cursor_software(source, value, &mut cfg.cursor_software),
        "shaderCache.enable" => assign_bool(source, key, value, &mut cfg.shader_cache_enable),
        "shaderCache.dir" => value.clone_into(&mut cfg.shader_cache_dir),
        "shader.asyncCompile" => assign_bool(source, key, value, &mut cfg.shader_async_compile),
        "shader.language" => assign_shader_language(source, value, &mut cfg.shader_language),
        "log.dir" => value.clone_into(&mut cfg.log_dir),
        "debug.bytecodeDumpDir" => value.clone_into(&mut cfg.bytecode_dump_dir),
        "debug.skipShaders" => cfg.skip_shaders = parse_hex_list(value),
        "debug.presentGateFile" => value.clone_into(&mut cfg.present_gate_file),
        "debug.presentOccluded" => assign_bool(source, key, value, &mut cfg.present_occluded),
        "query.flushImmediate" => assign_bool(source, key, value, &mut cfg.query_flush_immediate),
        "query.eventImmediate" => assign_bool(source, key, value, &mut cfg.query_event_immediate),
        "depth.aliasSameSize" => assign_bool(source, key, value, &mut cfg.depth_alias_same_size),
        "buffer.ignoreLockBounds" => {
            assign_bool(source, key, value, &mut cfg.buffer_ignore_lock_bounds);
        }
        "buffer.drawTimeUpload" => {
            assign_bool(source, key, value, &mut cfg.buffer_draw_time_upload);
        }
        "memory.vbibRetentionCapMB" => {
            assign_cap_mb(source, key, value, &mut cfg.vbib_retention_cap_bytes);
        }
        "memory.vramBudgetMB" => {
            assign_cap_mb(source, key, value, &mut cfg.vram_budget_cap_bytes);
        }
        "memory.pageboxPoolCapMB" => {
            assign_cap_mb(source, key, value, &mut cfg.pagebox_pool_cap_bytes);
        }
        "present.maxFps" => assign_max_fps(source, value, &mut cfg.present_max_fps),
        "present.clock" => assign_clock(source, value, &mut cfg.present_clock_micro_hz),
        "present.maxFrameLatency" => {
            assign_frame_latency(source, value, &mut cfg.present_max_frame_latency);
        }
        "render.scale" => assign_render_scale(source, value, &mut cfg.render_scale_percent),
        "render.lodBias" => assign_bool(source, key, value, &mut cfg.render_lod_bias),
        "render.panelFit" => assign_bool(source, key, value, &mut cfg.render_panel_fit),
        "adapter.spoof" => assign_adapter_spoof(source, value, &mut cfg.adapter_spoof),
        "caps.dfFormats" => assign_bool(source, key, value, &mut cfg.df_formats),
        "display.maxResolutions" => {
            assign_count(source, key, value, &mut cfg.max_resolutions);
        }
        _ => return false,
    }
    true
}

fn assign_cursor_scale(source: &str, value: &str, slot: &mut CursorScale) {
    if value.eq_ignore_ascii_case("auto") {
        *slot = CursorScale::Auto;
        return;
    }
    match value.parse::<u32>() {
        Ok(n) if n > 0 => *slot = CursorScale::Fixed(n),
        _ => log_once_warn!(
            target: crate::LOG_TARGET,
            "{source}: 'cursor.scale = {value}' is not 'auto' or a positive integer → kept {kept}",
            kept = cursor_scale_label(*slot)
        ),
    }
}

fn assign_cursor_software(source: &str, value: &str, slot: &mut SoftwareCursorPolicy) {
    match value.to_ascii_lowercase().as_str() {
        "auto" => *slot = SoftwareCursorPolicy::Auto,
        "true" => *slot = SoftwareCursorPolicy::On,
        "false" => *slot = SoftwareCursorPolicy::Off,
        other => log_once_warn!(
            target: crate::LOG_TARGET,
            "{source}: 'cursor.software = {other}' is not auto, true or false → kept {kept}",
            kept = cursor_software_label(*slot)
        ),
    }
}

fn assign_adapter_spoof(source: &str, value: &str, slot: &mut AdapterSpoof) {
    match value.to_ascii_lowercase().as_str() {
        "none" => *slot = AdapterSpoof::None,
        "nvidia" => *slot = AdapterSpoof::Nvidia,
        "amd" | "ati" => *slot = AdapterSpoof::Amd,
        other => log_once_warn!(
            target: crate::LOG_TARGET,
            "{source}: 'adapter.spoof = {other}' is not a known vendor (expected none/nvidia/amd) → kept {kept}",
            kept = adapter_spoof_label(*slot)
        ),
    }
}

const fn adapter_spoof_label(s: AdapterSpoof) -> &'static str {
    match s {
        AdapterSpoof::None => "none",
        AdapterSpoof::Nvidia => "nvidia",
        AdapterSpoof::Amd => "amd",
    }
}

fn assign_shader_language(source: &str, value: &str, slot: &mut ShaderLanguage) {
    match value.to_ascii_lowercase().as_str() {
        "msl" => *slot = ShaderLanguage::Msl,
        "air" => *slot = ShaderLanguage::Air,
        other => log_once_warn!(
            target: crate::LOG_TARGET,
            "{source}: 'shader.language = {other}' is not a known language (expected msl/air) → kept {kept}",
            kept = shader_language_label(*slot)
        ),
    }
}

const fn shader_language_label(language: ShaderLanguage) -> &'static str {
    match language {
        ShaderLanguage::Msl => "msl",
        ShaderLanguage::Air => "air",
    }
}

fn assign_color_space(source: &str, value: &str, slot: &mut ColorSpacePolicy) {
    match value.to_ascii_lowercase().as_str() {
        "passthrough" => *slot = ColorSpacePolicy::Passthrough,
        "accurate" => *slot = ColorSpacePolicy::Accurate,
        other => log_once_warn!(
            target: crate::LOG_TARGET,
            "{source}: 'color.space = {other}' is not a known policy (expected passthrough/accurate) → kept {kept}",
            kept = color_space_label(*slot)
        ),
    }
}

fn assign_cap_mb(source: &str, key: &str, value: &str, slot: &mut u64) {
    // `0` disables the capped feature; any other value is MiB → bytes.
    if let Ok(mb) = value.parse::<u32>() {
        *slot = u64::from(mb) * 1024 * 1024;
    } else {
        log_once_warn!(
            target: crate::LOG_TARGET,
            "{source}: '{key} = {value}' is not a non-negative integer (MiB) → kept {kept}",
            kept = *slot / (1024 * 1024)
        );
    }
}

fn assign_count(source: &str, key: &str, value: &str, slot: &mut u32) {
    // A count, `0` meaning no limit.
    if let Ok(count) = value.parse::<u32>() {
        *slot = count;
    } else {
        log_once_warn!(
            target: crate::LOG_TARGET,
            "{source}: '{key} = {value}' is not a non-negative integer → kept {kept}",
            kept = *slot
        );
    }
}

fn assign_max_fps(source: &str, value: &str, slot: &mut u32) {
    // `0` means uncapped; any other value is a frame-rate ceiling in Hz.
    if let Ok(fps) = value.parse::<u32>() {
        *slot = fps;
    } else {
        log_once_warn!(
            target: crate::LOG_TARGET,
            "{source}: 'present.maxFps = {value}' is not a non-negative integer (Hz) → kept {kept}",
            kept = *slot
        );
    }
}

fn assign_clock(source: &str, value: &str, slot: &mut u32) {
    // `0` means no clock; any other value is a rate in Hz, written as a
    // decimal and stored in micro-hertz.
    let micro_hz = parse_decimal(value, CLOCK_PLACES).filter(|&micro_hz| {
        micro_hz == 0 || (CLOCK_MIN_MICRO_HZ..=CLOCK_MAX_MICRO_HZ).contains(&micro_hz)
    });
    if let Some(micro_hz) = micro_hz {
        *slot = micro_hz;
    } else {
        log_once_warn!(
            target: crate::LOG_TARGET,
            "{source}: 'present.clock = {value}' is not 0 or a rate from {min} to {max} Hz → \
             kept {kept}",
            min = micro_hertz::hz(CLOCK_MIN_MICRO_HZ),
            max = micro_hertz::hz(CLOCK_MAX_MICRO_HZ),
            kept = micro_hertz::hz(*slot)
        );
    }
}

fn assign_frame_latency(source: &str, value: &str, slot: &mut u32) {
    // `auto` (stored as 0) follows the game; a number replaces it.
    if value.eq_ignore_ascii_case("auto") {
        *slot = 0;
        return;
    }
    match value.parse::<u32>() {
        Ok(frames) if (1..=crate::extended::MAX_FRAME_LATENCY).contains(&frames) => *slot = frames,
        _ => log_once_warn!(
            target: crate::LOG_TARGET,
            "{source}: 'present.maxFrameLatency = {value}' is not 'auto' or a frame count from 1 \
             to {max} → kept {kept}",
            max = crate::extended::MAX_FRAME_LATENCY,
            kept = frame_latency_label(*slot)
        ),
    }
}

/// Lowest render scale the knob accepts, as a percentage.
///
/// Just above zero: the only real constraint is that a scaled dimension must
/// not collapse, and `RenderScale::dimension` already floors it at one pixel.
/// Anything tighter would be an invented limit, and a user who asks for a
/// silly resolution can see the result for themselves.
const RENDER_SCALE_MIN_PERCENT: u32 = 1;

/// Highest render scale the knob accepts, as a percentage.
///
/// Rendering *above* the presented size would need a downscale on present,
/// and `MTLFXSpatialScaler` only ever enlarges. There is nothing else on the
/// unix side that can resize a frame, so supersampling is simply not offered.
const RENDER_SCALE_MAX_PERCENT: u32 = 100;

fn assign_render_scale(source: &str, value: &str, slot: &mut u32) {
    // Written as a decimal (`0.75`) because that is how a resolution scale
    // reads, stored as a percentage because everything downstream is integer
    // arithmetic.
    let percent = parse_decimal(value, 2)
        .filter(|p| (RENDER_SCALE_MIN_PERCENT..=RENDER_SCALE_MAX_PERCENT).contains(p));
    if let Some(p) = percent {
        *slot = p;
    } else {
        log_once_warn!(
            target: crate::LOG_TARGET,
            "{source}: 'render.scale = {value}' is not a number in [{min}, {max}] → kept {kept}",
            min = f64::from(RENDER_SCALE_MIN_PERCENT) / 100.0,
            max = f64::from(RENDER_SCALE_MAX_PERCENT) / 100.0,
            kept = f64::from(*slot) / 100.0
        );
    }
}

/// Parse a non-negative decimal into units of `10^-places`: `59.94` at six places is `59_940_000`.
///
/// Deliberately integer-only. Going through a float would need a
/// float-to-int cast that no bound check can make total, and it would put the
/// exactness of a user-visible setting at the mercy of binary rounding.
/// Digits past `places` are truncated, and fewer are padded (`0.5` at two
/// places is `50`, `60.` is `60` whole units). Anything that is not a plain
/// decimal (`-1`, `1e20`, `inf`, `NaN`, `half`, an empty string) fails the
/// digit parse and returns `None`, as does a value past `u32::MAX` units.
fn parse_decimal(value: &str, places: u32) -> Option<u32> {
    let trimmed = value.trim();
    let (int_part, frac_part) = trimmed.split_once('.').unwrap_or((trimmed, ""));
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    let units: u32 = if int_part.is_empty() {
        0
    } else {
        int_part.parse().ok()?
    };
    let mut fraction: u32 = 0;
    let mut taken = 0;
    for ch in frac_part.chars() {
        let digit = ch.to_digit(10)?;
        if taken < places {
            fraction = fraction * 10 + digit;
            taken += 1;
        }
    }
    let scale = 10_u32.checked_pow(places)?;
    let fraction = fraction.checked_mul(10_u32.checked_pow(places - taken)?)?;
    units.checked_mul(scale)?.checked_add(fraction)
}

fn assign_bool(source: &str, key: &str, value: &str, slot: &mut bool) {
    match value.to_ascii_lowercase().as_str() {
        "true" => *slot = true,
        "false" => *slot = false,
        other => log_once_warn!(
            target: crate::LOG_TARGET,
            "{source}: '{key} = {other}' is not a boolean (expected true/false) → kept {slot}",
            slot = *slot
        ),
    }
}

fn parse_hex_list(value: &str) -> Vec<u64> {
    value
        .split(',')
        .filter_map(|s| {
            let s = s.trim().trim_start_matches("0x");
            if s.is_empty() {
                return None;
            }
            u64::from_str_radix(s, 16).ok()
        })
        .collect()
}

fn unquote(value: &str) -> &str {
    if value.len() >= 2 && value.starts_with('"') && value.ends_with('"') {
        &value[1..value.len() - 1]
    } else {
        value
    }
}

#[cfg(test)]
mod tests;
