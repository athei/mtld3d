//! Address-space watch for 32-bit games.
//!
//! A large-address-aware i386 process has 4 GiB of virtual address space
//! and every texture streamed, every shader compiled and every one of our
//! staging copies lives inside it. When it runs out, allocations fail and
//! the game usually follows a garbage pointer a few frames later, far from
//! the cause. This watch walks the address space every few presents, sums its
//! usable free regions (`platform::free_space`), and logs one warning per
//! threshold crossed on the way down, of the free total or of the largest free
//! block, with the region map and the page boxes mtld3d holds, so the log says
//! how close the process was and who owned the space.
//!
//! The page boxes are reported by holder (texture staging, surfaces,
//! vertex/index backing, encoder leases, upload leases, texture snapshots, the
//! recycle pool)
//! with the rest as `other`, and the texture staging and vertex/index backing
//! are split again by the class that decides whether the copy can be released
//! at all, so the line names which holder keeps the space rather than leaving
//! it to a guess. Beside them goes what `d3d9.dll`'s heap has committed, page
//! boxes included, which bounds everything else the image allocates, with the
//! frame arenas split out of the part outside the page boxes and the peaks of
//! both the heap and the page boxes, which tell blocks still held from memory
//! the allocator kept after a peak.
//!
//! The walk runs on a thread of the device's own (`mtld3d-mem-watch`), never
//! on the presenting thread, which pays a counter bump and a load per present
//! and hands the thread a sample index every `SAMPLE_EVERY` presents
//! (`mtld3d_core::watch_handoff` holds the protocol). The thread walks,
//! advances the threshold latches, reads the process-wide holder figures,
//! formats and logs. Some figures only the API thread can read safely: the
//! live textures' footprint (staging the API thread changes without a lock),
//! the upload leases (behind the encoder's retirement lock), the
//! upload-snapshot arena and the open frame's arena (the API thread's alone),
//! and the frame arenas in flight (behind the retirement lock). The thread
//! asks for them only when a line is due, and the next present answers, so a
//! line is logged a present or two after its walk. When no present answers
//! within `FIGURES_WAIT`, the threshold lines are logged without those figures
//! and the breakdown is dropped. After each walk the thread also stores the
//! largest free block in an atomic the native encoder reads for the Metal HUD
//! rows (`mtld3d_core::hud_stats`).
//!
//! The periodic breakdown logs at debug on its own target, so
//! `RUST_LOG=mtld3d::d3d9::mem_watch=debug` turns it on without the rest of
//! the layer's debug output; the threshold warnings log at warn on the same
//! target and show by default. A 64-bit process has no address space to run
//! out of and a slow walk, so it starts no thread, skips the walk and the
//! thresholds, and keeps the breakdown, logged from the present, which still
//! says what the layer holds in memory.

use core::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::{
    sync::Arc,
    thread::{self, JoinHandle},
    time::Duration,
};

use log::{debug, info, warn};
use mtld3d_core::{
    address_space::{
        FREE_THRESHOLDS_MIB, FreeSpace, HeapFigures, LARGEST_THRESHOLDS_MIB, PageBoxHolders,
        ThresholdReport, UNSAMPLED, cycles_to_micros, threshold_step,
    },
    hud_stats::largest_free_word,
    thread_wait::wait_until_finished,
    watch_handoff::{self, ApiLink, Offer, Watch},
};
use mtld3d_shared::tsc::{rdtsc, tsc_hz};

use super::DeviceInner;
use crate::platform::{ADDRESS_SPACE_WALKS, address_space_map, free_space};

const LOG_TARGET: &str = "mtld3d::d3d9::mem_watch";

/// Presents between two samples, about five seconds at 120 presents a second.
///
/// The walk costs a `VirtualQuery` per region, about 0.75 microseconds each
/// in a test process under Wine, so a game with a few thousand regions takes
/// a few milliseconds a sample; the debug line reports the real cost. The
/// watch thread pays it, so the cadence sets how fresh the figures are, not
/// what a present costs.
const SAMPLE_EVERY: u32 = 600;

/// Samples between two unconditional log lines: a time series of the space at ~10 s.
const REPORT_EVERY_SAMPLES: u32 = 2;

/// Whether this build's process can run out of address space, as the platform answers.
const WALKS: bool = ADDRESS_SPACE_WALKS;

/// How long the watch thread waits for a present to answer its request for the device figures.
///
/// A game that stops presenting (a loading stall, the run-up to running out
/// of space) must not keep a crossed threshold's warning out of the log, so
/// after this the thread logs the warning without the device's figures. Two
/// seconds is many frames of a game that presents, and short beside the
/// five seconds between samples.
const FIGURES_WAIT: Duration = Duration::from_secs(2);

/// The watch thread's stack reservation.
///
/// std's default of 2 MiB would be reserved in the 32-bit address space the
/// thread watches. The thread keeps one region record and a few scalars on
/// its stack: the region map, every formatted line and the logger's buffer
/// live on the heap, and logging only queues the line for the log thread.
/// 256 KiB leaves a wide margin over that.
const WATCH_STACK_BYTES: usize = 256 * 1024;

/// Index of the next free-total threshold to report, or `UNSAMPLED` before the first sample.
///
/// Process-wide: free address space is a property of the process, so a
/// threshold is crossed once however many devices are live.
static NEXT_FREE_THRESHOLD: AtomicU8 = AtomicU8::new(UNSAMPLED);

/// Index of the next largest-free-block threshold to report, or `UNSAMPLED` before the first.
///
/// Process-wide on the same argument as [`NEXT_FREE_THRESHOLD`]: the
/// largest free block is a property of the one address space.
static NEXT_LARGEST_THRESHOLD: AtomicU8 = AtomicU8::new(UNSAMPLED);

/// The watch's per-device state, embedded in `DeviceInner`.
///
/// The sampling counter is per device because the cadence is: on one counter,
/// two presenting devices reach `SAMPLE_EVERY` twice as fast as one does, and
/// each samples on whichever of its presents happened to land on the multiple.
/// The watch thread is per device for the same reason, and because the
/// figures it asks for are the device's.
pub struct MemWatchState {
    presents: AtomicU32,
    /// The device's watch thread.
    ///
    /// `None` in a 64-bit build, when the thread did not start, and once the
    /// device has ended.
    ///
    /// Without a thread the present logs the breakdown itself, saying the
    /// space was not walked, and no threshold is watched for this device.
    worker: Option<MemWatchWorker>,
}

impl MemWatchState {
    /// Start the watch, with its thread in a 32-bit build.
    ///
    /// The thread stores each walk's largest free block into
    /// `largest_free_word`, as `mtld3d_core::hud_stats::largest_free_word`
    /// encodes it, which the encoder reads for the Metal HUD rows.
    pub fn new(largest_free_word: Arc<AtomicU64>) -> Self {
        Self {
            presents: AtomicU32::new(0),
            worker: if WALKS {
                MemWatchWorker::spawn(largest_free_word)
            } else {
                None
            },
        }
    }

    /// End the watch and wait for its thread, for a device that ended and is kept.
    pub fn stop(&mut self) {
        self.worker = None;
    }

    /// The hand-off to the watch thread; `None` when the device has no thread.
    ///
    /// The worker lets its link go only in its own drop, which no present
    /// can overlap, so a device with a thread always finds its link here.
    fn link(&self) -> Option<&ApiLink<DeviceFigures>> {
        self.worker.as_ref().and_then(|worker| worker.link.as_ref())
    }
}

/// What the live textures hold in the 32-bit address space.
///
/// Staging is in padded bytes, split by class; `staging_requested` is the
/// same staging at the lengths the levels asked for, before page rounding.
struct TextureFootprint {
    count: usize,
    mip_bytes: u64,
    staging_requested: u64,
    staging_default_static: u64,
    staging_render_target: u64,
    staging_default_dynamic: u64,
    staging_other: u64,
}

impl TextureFootprint {
    const fn staging(&self) -> u64 {
        self.staging_default_static
            + self.staging_render_target
            + self.staging_default_dynamic
            + self.staging_other
    }
}

/// The device's share of a line, computed on the API thread when the watch thread asks.
///
/// `live_texture_footprint` reads texture staging the API thread changes
/// without a lock, and `upload_lease_bytes` takes the encoder's retirement
/// lock, which the API thread's own maintenance contends for, so the watch
/// thread gets both as plain figures rather than reading them itself.
struct DeviceFigures {
    footprint: TextureFootprint,
    upload_leases: u64,
    /// Chunks of the upload-snapshot arena, which only the API thread changes.
    texture_snapshots: u64,
    /// Chunks of the device's frame arenas.
    ///
    /// The open frame's, which only the API thread changes, and the ones the
    /// packets in flight and the kept recording storage hold.
    frame_arenas: u64,
}

/// One sample's walk, with what it cost.
struct Walk {
    space: FreeSpace,
    cycles: u64,
}

impl Walk {
    /// Walk the address space now, timing the walk.
    fn now() -> Self {
        let start = rdtsc();
        let space = free_space();
        Self {
            space,
            cycles: rdtsc().wrapping_sub(start),
        }
    }

    /// The breakdown's free-space clause: what the walk found and what it cost.
    fn describe(&self) -> String {
        format!(
            "{} MiB free, largest free block {} MiB, walked {} regions in {} us",
            self.space.total_mib(),
            self.space.largest_mib(),
            self.space.regions(),
            cycles_to_micros(self.cycles, tsc_hz())
        )
    }
}

/// One sample as the watch thread took it: the walk, the latch reports, and the lines due.
struct Sample {
    index: u32,
    walk: Walk,
    free: Option<ThresholdReport>,
    largest: Option<ThresholdReport>,
    /// Whether this sample logs the debug breakdown.
    breakdown: bool,
}

/// The watch thread's half of the hand-off: the Win32 walk, the latches and the lines.
struct AddressSpaceWatch {
    /// Where each walk's largest free block goes for the encoder's Metal HUD rows.
    ///
    /// Stored as [`largest_free_word`] encodes it, so a walk that found less
    /// than 1 MiB free still reads as walked.
    largest_free_word: Arc<AtomicU64>,
}

impl Watch for AddressSpaceWatch {
    type Sample = Sample;
    type Figures = DeviceFigures;

    /// Walk for sample `index` and advance both threshold latches on what the walk found.
    fn take(&mut self, index: u32) -> Sample {
        let walk = Walk::now();
        self.largest_free_word.store(
            largest_free_word(walk.space.largest_mib()),
            Ordering::Relaxed,
        );
        let free = advance(
            &NEXT_FREE_THRESHOLD,
            &FREE_THRESHOLDS_MIB,
            walk.space.total_mib(),
        );
        let largest = advance(
            &NEXT_LARGEST_THRESHOLD,
            &LARGEST_THRESHOLDS_MIB,
            walk.space.largest_mib(),
        );
        Sample {
            index,
            walk,
            free,
            largest,
            breakdown: breakdown_due(index),
        }
    }

    /// Whether the sample logs anything: the breakdown, the first-sample line or a crossing.
    ///
    /// The first-sample info line needs no device figures, but every line of
    /// a sample is logged on the one path, which waits for them; the line
    /// comes once per process.
    fn lines_due(&self, sample: &Sample) -> bool {
        sample.breakdown
            || [&sample.free, &sample.largest].into_iter().any(|report| {
                matches!(
                    report,
                    Some(ThresholdReport::StartsBelow(_) | ThresholdReport::Crossed(_))
                )
            })
    }

    /// Log the breakdown, then the threshold lines, with the device's figures if they came.
    ///
    /// Without them a crossing still warns, with a clause naming the device
    /// figures that went unanswered in place of them and the page boxes the
    /// thread reads itself, and the breakdown, which is mostly the device's
    /// figures, is dropped with a debug note. One region map
    /// follows the warnings of a sample, however many thresholds it crossed.
    fn log(&mut self, sample: &Sample, figures: Option<&DeviceFigures>) {
        match (sample.breakdown, figures) {
            (false, _) => {}
            (true, Some(figures)) => log_breakdown(&sample.walk.describe(), figures),
            (true, None) => debug!(
                target: LOG_TARGET,
                "address space breakdown of sample {} dropped: no present answered within {} s \
                 of the walk",
                sample.index,
                FIGURES_WAIT.as_secs()
            ),
        }
        let free = sample.walk.space.total_mib();
        let largest = sample.walk.space.largest_mib();
        let mut crossed = false;
        for (what, value, report) in [
            ("free", free, &sample.free),
            ("largest free block", largest, &sample.largest),
        ] {
            match report {
                None | Some(ThresholdReport::StartsAbove) => {}
                Some(ThresholdReport::StartsBelow(threshold)) => info!(
                    target: LOG_TARGET,
                    "address space: {what} {value} MiB at the first sample, already below \
                     {threshold} MiB; reporting only lower thresholds"
                ),
                Some(ThresholdReport::Crossed(threshold)) => {
                    crossed = true;
                    let device = figures.map_or_else(
                        || {
                            format!(
                                "no present answered within {} s of the walk, so the device's \
                                 textures, mip data, texture staging, upload leases, texture \
                                 snapshots and frame arenas are not counted; {}; {}",
                                FIGURES_WAIT.as_secs(),
                                process_page_boxes(),
                                heap_figures(None)
                            )
                        },
                        |figures| {
                            let holders = page_box_holders(figures);
                            format!(
                                "mtld3d holds {} textures with {} MiB of mip data; {holders}; {}",
                                figures.footprint.count,
                                figures.footprint.mip_bytes >> 20,
                                heap_figures(Some(figures.frame_arenas))
                            )
                        },
                    );
                    warn!(
                        target: LOG_TARGET,
                        "address space: {what} {value} MiB (below {threshold} MiB); {free} MiB \
                         free, largest free block {largest} MiB; {device}"
                    );
                }
            }
        }
        if crossed {
            warn!(target: LOG_TARGET, "address space map: {}", address_space_map());
        }
    }
}

/// The device's watch thread and the API thread's end of the hand-off to it.
///
/// Its drop lets the link go before it waits for the thread: a watch thread
/// waiting for a sample or for the device figures wakes to the disconnect and
/// ends. One still working finishes the sample in progress first, its walk
/// and, on a crossing, the region map's second walk and sort, and then takes
/// a sample still queued from before the drop, a walk more, so the wait is
/// bounded by those. A release whose caller holds the loader lock does not
/// wait: in a process exit, Wine has terminated the thread before the
/// detaches run, so its result is never released and `is_finished` would
/// never turn true. Letting it go is safe because the thread borrows nothing
/// from the device and the image is pinned from the first `CreateDevice`.
struct MemWatchWorker {
    /// The API thread's end; `None` only inside `drop`, which lets it go first.
    link: Option<ApiLink<DeviceFigures>>,
    /// The thread, waited for in `drop` and never joined; `None` only there.
    thread: Option<JoinHandle<()>>,
}

impl MemWatchWorker {
    /// Start the device's watch thread; `None`, logged once, when it cannot start.
    fn spawn(largest_free_word: Arc<AtomicU64>) -> Option<Self> {
        let (link, worker_link) = watch_handoff::link(FIGURES_WAIT);
        match thread::Builder::new()
            .name("mtld3d-mem-watch".into())
            .stack_size(WATCH_STACK_BYTES)
            .spawn(move || worker_link.run(&mut AddressSpaceWatch { largest_free_word }))
        {
            Ok(handle) => Some(Self {
                link: Some(link),
                thread: Some(handle),
            }),
            Err(error) => {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "address space: the watch thread did not start ({error}); the device's \
                     watch logs its breakdown without walking and reports no threshold"
                );
                None
            }
        }
    }
}

impl Drop for MemWatchWorker {
    fn drop(&mut self) {
        drop(self.link.take());
        let Some(thread) = self.thread.take() else {
            return;
        };
        if crate::platform::caller_holds_loader_lock() {
            debug!(
                target: LOG_TARGET,
                "address space: the device's release holds the loader lock; letting the watch \
                 thread go without waiting for it"
            );
            drop(thread);
            return;
        }
        wait_until_finished(thread);
    }
}

impl DeviceInner {
    /// Count, total mip bytes, and resident staging bytes of every live texture.
    ///
    /// The staging split names who still holds a system copy: default-pool
    /// static (droppable after upload), default-pool render targets (a 2D
    /// level holds staging only once a CPU path has used it, a cube face
    /// always), default-pool dynamic, and the lockable pools.
    fn live_texture_footprint(&self) -> TextureFootprint {
        let live = self
            .live_textures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut fp = TextureFootprint {
            count: live.len(),
            mip_bytes: 0,
            staging_requested: 0,
            staging_default_static: 0,
            staging_render_target: 0,
            staging_default_dynamic: 0,
            staging_other: 0,
        };
        for &t in live.values() {
            // SAFETY: the registry holds every live texture until its
            // release deregisters it under the same lock.
            let ti = unsafe { &*t };
            fp.mip_bytes += ti.allocated_bytes();
            let resident = ti.resident_staging();
            fp.staging_requested += resident.requested;
            let usage = ti.d3d_usage();
            if ti.d3d_pool() != mtld3d_types::D3DPOOL_DEFAULT {
                fp.staging_other += resident.padded;
            } else if usage & mtld3d_types::D3DUSAGE_DYNAMIC != 0 {
                fp.staging_default_dynamic += resident.padded;
            } else if usage & mtld3d_types::D3DUSAGE_RENDERTARGET != 0 {
                fp.staging_render_target += resident.padded;
            } else {
                fp.staging_default_static += resident.padded;
            }
        }
        drop(live);
        fp
    }

    /// The figures of this device that only the API thread reads.
    fn device_figures(&self) -> DeviceFigures {
        DeviceFigures {
            footprint: self.live_texture_footprint(),
            upload_leases: self.encoder.upload_lease_bytes(),
            texture_snapshots: self.texture_snapshot_bytes(),
            frame_arenas: self.current_frame.scratch.capacity_bytes()
                + self.encoder.frame_arena_bytes(),
        }
    }

    /// Count the present, answer the watch thread's request, and hand it a sample when one is due.
    ///
    /// Called from `present` after its stall timer has stopped. Nothing here
    /// waits for the watch thread. A device without one logs the breakdown
    /// here instead, on the same cadence.
    pub fn mem_watch_present(&self) {
        let present = self.mem_watch.presents.fetch_add(1, Ordering::Relaxed);
        let sample = present
            .is_multiple_of(SAMPLE_EVERY)
            .then_some(present / SAMPLE_EVERY);
        let Some(link) = self.mem_watch.link() else {
            if let Some(index) = sample
                && breakdown_due(index)
            {
                let space = if WALKS {
                    "not walked, the watch thread did not start"
                } else {
                    "not walked in a 64-bit process"
                };
                log_breakdown(space, &self.device_figures());
            }
            return;
        };
        if let Some(index) = link.take_request()
            && !link.answer(index, self.device_figures())
        {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "address space: the watch thread has ended; the device figures for sample \
                 {index} and later ones go unread"
            );
        }
        let Some(index) = sample else {
            return;
        };
        match link.offer(index) {
            Offer::Queued => {}
            Offer::Skipped => mtld3d_shared::log_once_info!(
                target: LOG_TARGET,
                "address space: sample {index} skipped, the watch thread has a sample queued \
                 already"
            ),
            Offer::Ended => mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "address space: the watch thread has ended; sample {index} and the device's \
                 later samples are dropped"
            ),
        }
    }
}

/// Whether sample `index` logs the debug breakdown: every second one, with debug on.
fn breakdown_due(index: u32) -> bool {
    index.is_multiple_of(REPORT_EVERY_SAMPLES)
        && log::log_enabled!(target: LOG_TARGET, log::Level::Debug)
}

/// The live page boxes split by holder, with the device's textures and leases as holders.
///
/// The process-wide figures are read here, right after the device's
/// arrived, so the two sets are as close in time as the hand-off allows.
fn page_box_holders(figures: &DeviceFigures) -> PageBoxHolders {
    PageBoxHolders {
        total: mtld3d_core::page_box::live_bytes(),
        texture_staging: figures.footprint.staging(),
        surfaces: mtld3d_core::held_pages::live_surface_bytes(),
        vertex_index_backing: mtld3d_core::buffer_backing::live_backing_bytes().total(),
        encoder_leases: mtld3d_core::held_pages::live_encoder_lease_bytes(),
        open_locks: mtld3d_core::held_pages::live_open_lock_bytes(),
        upload_leases: figures.upload_leases,
        texture_snapshots: figures.texture_snapshots,
        pool_parked: crate::page_box_pool::PAGEBOX_POOL.pooled_bytes() as u64,
        deferred_frees: mtld3d_core::page_box::deferred_frees().bytes() as u64,
    }
}

/// The page-box clause the watch thread can give without the device's figures.
///
/// The process-wide holders only: with the device's texture staging, upload
/// leases and texture snapshots unknown, an `other` figure would count them, so the clause
/// names no `other` and says the rest is not split.
fn process_page_boxes() -> String {
    format!(
        "page boxes {} MiB: surfaces {}, vertex/index backing {}, encoder leases {}, open \
         locks {}, pool parked {}, deferred frees {}, the rest not split",
        mtld3d_core::page_box::live_bytes() >> 20,
        mtld3d_core::held_pages::live_surface_bytes() >> 20,
        mtld3d_core::buffer_backing::live_backing_bytes().total() >> 20,
        mtld3d_core::held_pages::live_encoder_lease_bytes() >> 20,
        mtld3d_core::held_pages::live_open_lock_bytes() >> 20,
        crate::page_box_pool::PAGEBOX_POOL.pooled_bytes() >> 20,
        mtld3d_core::page_box::deferred_frees().bytes() >> 20
    )
}

/// The periodic debug line: the free space as `space` gives it, and every holder.
fn log_breakdown(space: &str, figures: &DeviceFigures) {
    let fp = &figures.footprint;
    let vbib = mtld3d_core::buffer_backing::live_backing_bytes();
    let holders = page_box_holders(figures);
    debug!(
        target: LOG_TARGET,
        "address space: {space}; mtld3d holds {} textures with {} MiB of mip data; {holders}; \
         {}; texture staging split default static {} / \
         render target {} / default dynamic {} / other {}, {} MiB before page rounding; \
         vertex/index backing split writeonly static {} / dynamic {} / other {}; \
         locks on static default textures {}",
        fp.count,
        fp.mip_bytes >> 20,
        heap_figures(Some(figures.frame_arenas)),
        fp.staging_default_static >> 20,
        fp.staging_render_target >> 20,
        fp.staging_default_dynamic >> 20,
        fp.staging_other >> 20,
        fp.staging_requested >> 20,
        vbib.write_only_static >> 20,
        vbib.dynamic >> 20,
        vbib.other >> 20,
        crate::texture::default_static_lock_count()
    );
}

/// What `d3d9.dll`'s snmalloc holds committed, set against its page boxes and `frame_arenas`.
///
/// snmalloc's backend counts the chunks it has committed and handed to its
/// allocators, and the most it has had at once, two atomic loads: every heap
/// block of this image, the page boxes, and what the per-thread caches keep
/// for reuse. It is not the image's share of the address space, which
/// reserves ahead of commit.
fn heap_figures(frame_arenas: Option<u64>) -> HeapFigures {
    let stats = snmalloc_rs::SnMalloc::memory_stats();
    HeapFigures {
        committed: stats.current_memory_usage as u64,
        committed_peak: stats.peak_memory_usage as u64,
        page_boxes: mtld3d_core::page_box::global_live_bytes(),
        page_boxes_peak: mtld3d_core::page_box::peak_bytes(),
        frame_arenas,
    }
}

/// Step `latch` over `thresholds` with this sample's `value_mib`, once per process.
///
/// `None` when nothing new is reported, including when another device's
/// sample advanced the latch first.
fn advance(latch: &AtomicU8, thresholds: &[u64], value_mib: u64) -> Option<ThresholdReport> {
    let next = latch.load(Ordering::Relaxed);
    let step = threshold_step(thresholds, next, value_mib)?;
    latch
        .compare_exchange(next, step.next, Ordering::Relaxed, Ordering::Relaxed)
        .ok()?;
    Some(step.report)
}
