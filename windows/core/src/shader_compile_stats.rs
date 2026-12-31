//! Per-encoder counters for shader and pipeline builds and the draws they held back.
//!
//! One `CompileStats` lives on each `FrameEncoder`, so the numbers a device
//! reports are its own: a process with two devices compiles on two encoder
//! threads, and a shared counter would have each of them draining the
//! other's work into its summary line.
//!
//! The `record*` methods count shader keys per bucket and stage with the
//! busy-compile time of the ones built, pipelines with theirs, shared-body
//! hits, libraries built ahead of any draw, and draws skipped per cause, all
//! from the cold path of the encoder's own builds. `poll_drain()` runs once
//! per frame and answers with a `Snapshot` once nothing has been recorded for
//! one second, which is when the encoder emits its
//! `shaders: N compiled in Tms (…)` info line. A burst that only builds
//! pipelines or only skips draws prints too. The wall-clock source stays
//! with the caller (`rdtsc()` + `secs_to_cycles(1)`) so this module is plain
//! fields and pure functions: no thread, no mutex, no atomics, no `OnceLock`.

use std::{fmt::Write as _, time::Duration};

use mtld3d_shared::shader_create::ShaderStage;

const BUCKET_COUNT: usize = 4;
const STAGE_COUNT: usize = 2;
const ORDER: [CompileBucket; BUCKET_COUNT] = [
    CompileBucket::Ff,
    CompileBucket::Sm1,
    CompileBucket::Sm2,
    CompileBucket::Sm3,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompileBucket {
    Ff,
    Sm1,
    Sm2,
    Sm3,
}

impl CompileBucket {
    const fn index(self) -> usize {
        match self {
            Self::Ff => 0,
            Self::Sm1 => 1,
            Self::Sm2 => 2,
            Self::Sm3 => 3,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Ff => "FF",
            Self::Sm1 => "SM1",
            Self::Sm2 => "SM2",
            Self::Sm3 => "SM3",
        }
    }
}

/// Why a draw was left out of its frame under `shader.asyncCompile`.
#[derive(Clone, Copy)]
pub enum SkipCause {
    /// A shader library the draw needs was still building.
    Library,
    /// Its libraries were built, its pipeline was still building.
    Pipeline,
}

impl SkipCause {
    pub const COUNT: usize = 2;
    pub const ALL: [Self; Self::COUNT] = [Self::Library, Self::Pipeline];

    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Library => 0,
            Self::Pipeline => 1,
        }
    }

    /// The cause's name in the summary line and in the PERF rows and keys.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Library => "library",
            Self::Pipeline => "pipeline",
        }
    }
}

/// One encoder's build counters and the debounce that decides when to emit.
///
/// Owned by the `FrameEncoder` that does the compiling, so every value it
/// reports was produced by its own device. Single-threaded by construction:
/// the encoder thread both records and drains, which is why the counters are
/// plain integers.
pub struct CompileStats {
    pending: Snapshot,
    /// Every record since the last drain, the one number the debounce compares.
    ///
    /// Each `record*` method bumps it, so a frame with nothing recorded costs
    /// one compare however many counters there are.
    events: u32,
    burst: BurstTracker,
}

impl Default for CompileStats {
    fn default() -> Self {
        Self::new()
    }
}

impl CompileStats {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending: Snapshot::new(),
            events: 0,
            burst: BurstTracker::new(),
        }
    }

    /// Record one library built from its emitted source.
    ///
    /// Three adds and no allocation, on the cold path of a shader resolution
    /// that just compiled.
    pub fn record(&mut self, bucket: CompileBucket, stage: &ShaderStage, elapsed: Duration) {
        self.pending.add_library(bucket, stage, nanos(elapsed));
        self.note_event();
    }

    /// Count one render pipeline built in `elapsed`, primary or no-color sibling.
    pub fn record_pipeline(&mut self, elapsed: Duration) {
        self.pending.add_pipelines(1, nanos(elapsed));
        self.note_event();
    }

    /// Count one shader key served by a library already built from the same body.
    ///
    /// The key counts in its bucket and stage as a built one does, with no
    /// time, so the line's counts stay per key.
    pub const fn record_shared(&mut self, bucket: CompileBucket, stage: &ShaderStage) {
        self.pending.add_shared(bucket, stage);
        self.note_event();
    }

    /// Count one library a worker built while no draw waited for it.
    pub const fn record_async_compile(&mut self) {
        self.pending.compiled_async = self.pending.compiled_async.saturating_add(1);
        self.note_event();
    }

    /// Count one shader key whose AIR was refused and that got an MSL library.
    pub const fn record_shader_fallback(&mut self) {
        self.pending.add_shader_fallback();
        self.note_event();
    }

    /// Count one pipeline whose AIR functions were refused and that was built from MSL.
    pub const fn record_pipeline_fallback(&mut self) {
        self.pending.add_pipeline_fallback();
        self.note_event();
    }

    /// Count one draw left out of its frame for a build still in flight.
    pub const fn record_skipped_draw(&mut self, cause: SkipCause) {
        let slot = &mut self.pending.skipped[cause.index()];
        *slot = slot.saturating_add(1);
        self.note_event();
    }

    /// Drain the counters once nothing has been recorded for `idle_cycles`.
    ///
    /// Called once per frame with the current TSC reading. `None` means the
    /// burst is still growing, has not gone quiet yet, or there is nothing
    /// to report; `Some` leaves every counter back at zero.
    pub fn poll_drain(&mut self, now_tsc: u64, idle_cycles: u64) -> Option<Snapshot> {
        if !self.burst.poll(self.events, now_tsc, idle_cycles) {
            return None;
        }
        self.events = 0;
        Some(core::mem::take(&mut self.pending))
    }

    const fn note_event(&mut self) {
        self.events = self.events.saturating_add(1);
    }
}

/// What one summary line reports: the builds and skips of a burst, or of a pre-warm.
pub struct Snapshot {
    /// Shader keys that got a library, built or shared, per bucket and stage.
    libraries: [[u32; STAGE_COUNT]; BUCKET_COUNT],
    /// The build time of the libraries built, per bucket and stage.
    ///
    /// Emission through compile for a live build, the compile alone in a pre-warm.
    library_ns: [[u64; STAGE_COUNT]; BUCKET_COUNT],
    /// Render pipelines built, primaries and no-color siblings alike.
    pipelines: u32,
    /// The build time of the pipelines counted, summed over the threads that built them.
    ///
    /// Not wall time: builds that ran at once each count in full. With AIR
    /// nearly all of a shader's cost is here, since Metal compiles it to GPU
    /// code when it creates the pipeline. After a refusal of AIR the refused
    /// attempt, the MSL libraries and the second attempt are all included.
    pipeline_ns: u64,
    /// Shader keys served by a library already built from the same body.
    shared: u32,
    /// Shader keys and pipelines built from MSL because their AIR was refused.
    shader_fallbacks: u32,
    pipeline_fallbacks: u32,
    /// Libraries a worker built while no draw waited for them.
    compiled_async: u32,
    /// Draws left out of their frame, per [`SkipCause`].
    skipped: [u32; SkipCause::COUNT],
}

impl Default for Snapshot {
    fn default() -> Self {
        Self::new()
    }
}

impl Snapshot {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            libraries: [[0; STAGE_COUNT]; BUCKET_COUNT],
            library_ns: [[0; STAGE_COUNT]; BUCKET_COUNT],
            pipelines: 0,
            pipeline_ns: 0,
            shared: 0,
            shader_fallbacks: 0,
            pipeline_fallbacks: 0,
            compiled_async: 0,
            skipped: [0; SkipCause::COUNT],
        }
    }

    /// Count one library built in `ns` nanoseconds.
    pub const fn add_library(&mut self, bucket: CompileBucket, stage: &ShaderStage, ns: u64) {
        let (b, s) = (bucket.index(), stage_index(stage));
        self.libraries[b][s] = self.libraries[b][s].saturating_add(1);
        self.library_ns[b][s] = self.library_ns[b][s].saturating_add(ns);
    }

    /// Count one shader key served by a library already built from the same body.
    pub const fn add_shared(&mut self, bucket: CompileBucket, stage: &ShaderStage) {
        let (b, s) = (bucket.index(), stage_index(stage));
        self.libraries[b][s] = self.libraries[b][s].saturating_add(1);
        self.shared = self.shared.saturating_add(1);
    }

    /// Count one shader key whose AIR was refused and that got an MSL library.
    pub const fn add_shader_fallback(&mut self) {
        self.shader_fallbacks = self.shader_fallbacks.saturating_add(1);
    }

    /// Count one pipeline whose AIR functions were refused and that was built from MSL.
    pub const fn add_pipeline_fallback(&mut self) {
        self.pipeline_fallbacks = self.pipeline_fallbacks.saturating_add(1);
    }

    /// Count `count` render pipelines built in `ns` nanoseconds together.
    pub const fn add_pipelines(&mut self, count: u32, ns: u64) {
        self.pipelines = self.pipelines.saturating_add(count);
        self.pipeline_ns = self.pipeline_ns.saturating_add(ns);
    }

    /// Shader keys that got a library, over every bucket and stage: the `N` the line opens with.
    #[must_use]
    pub fn library_count(&self) -> u32 {
        self.libraries.iter().flatten().sum()
    }
}

/// Pure debounce state for "nothing recorded for ≥ `idle_cycles`".
///
/// Half of [`CompileStats`], which owns it. Tracking with `rdtsc` cycles
/// instead of `Instant::now()` so the per-frame poll cost stays in the
/// few-cycle range.
struct BurstTracker {
    last_seen: u32,
    last_change_tsc: u64,
    armed: bool,
}

impl BurstTracker {
    const fn new() -> Self {
        Self {
            last_seen: 0,
            last_change_tsc: 0,
            armed: false,
        }
    }

    /// Returns `true` once `events` has held still and nonzero for `idle_cycles`.
    ///
    /// Signalling the owner should drain and emit. Resets internal state on
    /// emit so subsequent records start a fresh burst.
    const fn poll(&mut self, events: u32, now_tsc: u64, idle_cycles: u64) -> bool {
        if events == 0 {
            // No work to emit. Clear armed state so a future burst
            // starts clean even if the previous one was reset by an
            // external drain.
            self.armed = false;
            self.last_seen = 0;
            return false;
        }
        if !self.armed || events != self.last_seen {
            self.last_seen = events;
            self.last_change_tsc = now_tsc;
            self.armed = true;
            return false;
        }
        if now_tsc.saturating_sub(self.last_change_tsc) < idle_cycles {
            return false;
        }
        // Idle long enough: caller will drain. Disarm so we don't
        // re-emit the (post-drain) zero state immediately.
        self.last_seen = 0;
        self.last_change_tsc = 0;
        self.armed = false;
        true
    }
}

/// The summary line of one snapshot.
///
/// `verb` is what happened to the libraries (`compiled`, `pre-warmed`),
/// `total` how many shader keys the device holds a library for and `bodies`
/// how many libraries those keys use, collision builds included. A library
/// only the fallback of a pipeline uses is in neither. The asynchronous
/// tail, `, N compiled async, M draws skipped (L library, P pipeline)`,
/// follows only when either count is nonzero.
#[must_use]
pub fn format_summary(snap: &Snapshot, verb: &str, total: u32, bodies: u32) -> String {
    let total_count = snap.library_count();
    let total_ms: u64 = snap.library_ns.iter().flatten().sum::<u64>() / 1_000_000;
    // Every bucket prints, zeros included, and every number has a fixed
    // width, so consecutive lines stack in columns. A number wider than its
    // field still prints in full and shifts the rest of that line.
    let mut out = format!("shaders: {total_count:>4} {verb} in {total_ms:>4}ms (");
    for bucket in ORDER {
        let row = &snap.libraries[bucket.index()];
        let vs = row[stage_index(&ShaderStage::Vertex)];
        let ps = row[stage_index(&ShaderStage::Pixel)];
        let _ = write!(out, "{}: {vs:>3} VS {ps:>3} PS, ", bucket.label());
    }
    let pipeline_ms = snap.pipeline_ns / 1_000_000;
    let _ = write!(
        out,
        "{:>4} pipelines in {pipeline_ms:>4}ms, ",
        snap.pipelines
    );
    if snap.shared != 0 {
        let _ = write!(out, "{} shaders shared a library, ", snap.shared);
    }
    if snap.shader_fallbacks != 0 || snap.pipeline_fallbacks != 0 {
        let _ = write!(
            out,
            "{} shaders and {} pipelines from MSL after a refusal of AIR, ",
            snap.shader_fallbacks, snap.pipeline_fallbacks
        );
    }
    let _ = write!(out, "{total:>5} shaders total, {bodies:>5} bodies)");
    let skipped: u32 = snap.skipped.iter().sum();
    if snap.compiled_async != 0 || skipped != 0 {
        let _ = write!(
            out,
            ", {} compiled async, {skipped} draws skipped (",
            snap.compiled_async
        );
        for (i, cause) in SkipCause::ALL.into_iter().enumerate() {
            if i != 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{} {}", snap.skipped[cause.index()], cause.label());
        }
        out.push(')');
    }
    out
}

/// `elapsed` in nanoseconds, saturating after some 584 years.
fn nanos(elapsed: Duration) -> u64 {
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

/// The per-stage column of a library counter.
const fn stage_index(stage: &ShaderStage) -> usize {
    match stage {
        ShaderStage::Vertex => 0,
        ShaderStage::Pixel => 1,
    }
}

#[cfg(test)]
mod tests;
