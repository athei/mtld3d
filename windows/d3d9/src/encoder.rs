//! PE device proxy for native encoding and retained immutable frame packets.
//!
//! The API lock serializes calls. Packet storage remains guest-owned until native
//! replay and every borrowed resource lease acknowledge completion.

use std::sync::{
    Arc, Mutex, MutexGuard,
    atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering},
};

pub use mtld3d_core::encoder_data::{
    ColorFillTarget, DepthTransfer, FrameData, FrameDataFlags, FrameInit, ResampledUpload,
    RetiredColorTarget, SubmitFence, TextureInfo, TextureUploadJob, VbibWarmupEntry,
};
use mtld3d_core::{
    config::Mtld3dConfig,
    encoder_packet::{FramePacket, FrameRecorder, PacketRetirement, RetirementHooks},
    encoder_value::WireValue,
    gpu_caps::GpuCaps,
    guest_completions::CompletionPool,
};
use mtld3d_shared::{
    MetalHandle,
    encoder_protocol::{EncoderControl, EncoderSubmitMode},
    encoder_runtime::{
        CONFIG_RECORD, CreateEncoderParams, DestroyEncoderParams, EncoderControlParams,
        SubmitEncoderFrameParams,
    },
    encoder_wire::FrameSlab,
    mtl_handle::MTLDeviceKind,
    record_handle::DeviceRecordHandle,
    shader_create::CancelShaderProgramParams,
};
use mtld3d_types::{D3D_OK, D3DERR_DEVICELOST, E_OUTOFMEMORY};

use crate::{LOG_TARGET, unix_call::unix_call};

#[cfg(perf_tracking)]
mod calibration;

/// PE owners of counters borrowed by native workers for the runtime's lifetime.
pub struct EncoderCounters {
    coherent_seq: Arc<AtomicU64>,
    upload_coherent_seq: Arc<AtomicU64>,
    failed_submit_seq: Arc<AtomicU64>,
    retained_bytes: Arc<AtomicU64>,
    /// The frame-latency floor: no display-paced present at or below it is outstanding.
    paced_present_seq: Arc<AtomicU64>,
    /// The watch's last walk, as `mtld3d_core::hud_stats::largest_free_word` stores it.
    ///
    /// Stored by the device's watch thread, read by the encoder for the Metal
    /// HUD rows; zero means no walk yet, and it stays zero in a 64-bit build,
    /// which walks nothing.
    largest_free_word: Arc<AtomicU64>,
}

impl EncoderCounters {
    pub fn coherent_seq(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.coherent_seq)
    }

    pub fn upload_coherent_seq(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.upload_coherent_seq)
    }

    pub fn failed_submit_seq(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.failed_submit_seq)
    }

    pub fn retained_bytes(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.retained_bytes)
    }

    pub fn largest_free_word(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.largest_free_word)
    }

    fn new() -> Self {
        Self {
            coherent_seq: Arc::new(AtomicU64::new(0)),
            upload_coherent_seq: Arc::new(AtomicU64::new(0)),
            failed_submit_seq: Arc::new(AtomicU64::new(0)),
            retained_bytes: Arc::new(AtomicU64::new(0)),
            paced_present_seq: Arc::new(AtomicU64::new(0)),
            largest_free_word: Arc::new(AtomicU64::new(0)),
        }
    }

    fn retain_after_failed_destroy(&self) {
        // An unacknowledged destruction cannot prove native counter access stopped.
        let _coherent = Arc::into_raw(Arc::clone(&self.coherent_seq));
        let _upload = Arc::into_raw(Arc::clone(&self.upload_coherent_seq));
        let _failed = Arc::into_raw(Arc::clone(&self.failed_submit_seq));
        let _retained = Arc::into_raw(Arc::clone(&self.retained_bytes));
        let _paced = Arc::into_raw(Arc::clone(&self.paced_present_seq));
        let _largest = Arc::into_raw(Arc::clone(&self.largest_free_word));
    }
}

pub struct EncoderThread {
    runtime: u64,
    counters: EncoderCounters,
    #[cfg(perf_tracking)]
    source_clock: calibration::SourceClock,
    gpu_caps: GpuCaps,
    failure: AtomicI32,
    native_failure: Box<AtomicU32>,
    completions: CompletionPool,
    /// Submitted packets, their handed-over leases and recovered recording storage.
    retirement: Mutex<PacketRetirement>,
    /// `debug.failNextSubmit`, armed until the first submission it refuses.
    fail_next_submit: AtomicBool,
}

impl EncoderThread {
    /// This device's calibrated TSC frequency, `None` until its background worker published it.
    ///
    /// For API-thread perf code that needs a time in cycles without paying
    /// the calibration sleep itself.
    #[cfg(perf_tracking)]
    pub fn source_clock_hz(&self) -> Option<u64> {
        self.source_clock.hz()
    }

    /// Start the device's native encoder.
    ///
    /// `vertex_float_rows` is the device's vertex float constant file, which
    /// the native side sizes its mirror and its shader create check by.
    pub fn spawn(
        device: MetalHandle<MTLDeviceKind>,
        record_handle: DeviceRecordHandle,
        gpu_caps: GpuCaps,
        config: &Mtld3dConfig,
        vertex_float_rows: u32,
    ) -> Result<Self, i32> {
        let cache_path = if config.shader_cache_enable {
            shader_cache_path(config)
                .inspect_err(|why| {
                    mtld3d_shared::log_once_warn!(
                        target: LOG_TARGET,
                        "encoder: shader cache: {why}, running without it"
                    );
                })
                .ok()
        } else {
            None
        };
        let mut settings = FrameSlab::new();
        settings
            .push_record(CONFIG_RECORD, |writer| {
                config.write_wire(writer)?;
                gpu_caps.write_wire(writer)?;
                cache_path.write_wire(writer)
            })
            .map_err(|_| E_OUTOFMEMORY)?;
        let counters = EncoderCounters::new();
        let native_failure = Box::new(AtomicU32::new(0));
        #[cfg(perf_tracking)]
        let source_clock = calibration::SourceClock::new();
        let mut params = CreateEncoderParams {
            failure_ptr: core::ptr::from_ref(native_failure.as_ref()) as u64,
            device,
            record_handle,
            coherent_seq_ptr: Arc::as_ptr(&counters.coherent_seq) as u64,
            upload_coherent_seq_ptr: Arc::as_ptr(&counters.upload_coherent_seq) as u64,
            failed_submit_seq_ptr: Arc::as_ptr(&counters.failed_submit_seq) as u64,
            retained_bytes_ptr: Arc::as_ptr(&counters.retained_bytes) as u64,
            paced_present_seq_ptr: Arc::as_ptr(&counters.paced_present_seq) as u64,
            largest_free_word_ptr: Arc::as_ptr(&counters.largest_free_word) as u64,
            // Process-lifetime statics of this image: native code may read
            // them for as long as it runs.
            guest_page_bytes_ptr: core::ptr::from_ref(mtld3d_core::page_box::live_bytes_counter())
                as u64,
            guest_pool_bytes_ptr: core::ptr::from_ref(
                crate::page_box_pool::PAGEBOX_POOL.pooled_bytes_counter(),
            ) as u64,
            config_ptr: settings.as_bytes().as_ptr() as u64,
            config_len: u32::try_from(settings.as_bytes().len()).map_err(|_| E_OUTOFMEMORY)?,
            result: E_OUTOFMEMORY,
            runtime: 0,
            #[cfg(perf_tracking)]
            source_clock_ptr: source_clock.address(),
            #[cfg(not(perf_tracking))]
            source_clock_ptr: 0,
            vertex_float_rows,
            pad0: 0,
        };
        let status = unix_call(&mut params);
        if status != D3D_OK || params.result != D3D_OK || params.runtime == 0 {
            return Err(if status != D3D_OK {
                status
            } else if params.result != D3D_OK {
                params.result
            } else {
                E_OUTOFMEMORY
            });
        }
        Ok(Self {
            runtime: params.runtime,
            counters,
            #[cfg(perf_tracking)]
            source_clock,
            gpu_caps,
            failure: AtomicI32::new(D3D_OK),
            native_failure,
            completions: CompletionPool::new(),
            retirement: Mutex::default(),
            fail_next_submit: AtomicBool::new(config.fail_next_submit),
        })
    }

    pub const fn counters(&self) -> &EncoderCounters {
        &self.counters
    }

    #[must_use]
    pub const fn runtime(&self) -> u64 {
        self.runtime
    }

    #[must_use]
    pub const fn gpu_caps(&self) -> GpuCaps {
        self.gpu_caps
    }

    /// Report the first failed encode, admission or synchronous native control.
    ///
    /// # Errors
    ///
    /// Returns the latched HRESULT until the device is destroyed.
    pub fn status(&self) -> Result<(), i32> {
        mtld3d_core::encoder_failure::status(&self.failure, &self.native_failure)
    }

    /// Report a failure already observed by PE without polling native work.
    ///
    /// # Errors
    /// Returns the first latched HRESULT, if any.
    pub fn known_status(&self) -> Result<(), i32> {
        mtld3d_core::encoder_failure::known_status(&self.failure)
    }

    /// Latch `status` as the device failure unless one is latched; `cause` names the step.
    pub fn record_failure(&self, status: i32, cause: &str) -> i32 {
        mtld3d_core::encoder_failure::record_failure(&self.failure, status, cause)
    }

    /// Refuse all further work: the device was released, its encoder is shut down.
    pub fn record_end(&self) {
        mtld3d_core::encoder_failure::record_end(&self.failure);
    }

    /// Padded bytes of the texture staging only this device's upload leases still keep.
    ///
    /// Walks every retained page lease under the retirement lock, so it is
    /// for the address-space watch's samples, not for a frame.
    pub fn upload_lease_bytes(&self) -> u64 {
        let mut tally = mtld3d_core::guest_pages::LeaseOnlyPages::default();
        self.lock_retirement().tally_page_leases(&mut tally);
        tally.bytes()
    }

    /// Bytes of frame arena the packets in flight and the kept recording storage hold.
    ///
    /// Takes the retirement lock, so it is for the address-space watch's
    /// samples, not for a frame.
    pub fn frame_arena_bytes(&self) -> u64 {
        self.lock_retirement().arena_bytes()
    }

    fn lock_retirement(&self) -> MutexGuard<'_, PacketRetirement> {
        self.retirement
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Retire what native replay and the GPU have finished with.
    ///
    /// Every lease notification and every packet's replay completion lands on the
    /// device's completion queue, so an empty queue means the last pass left nothing
    /// to do, and this returns without taking a lock.
    pub fn maintain_pending(&self) {
        if !self.completions.has_ready() {
            return;
        }
        self.maintain_retirement(&mut self.lock_retirement());
    }

    fn maintain_retirement(&self, retirement: &mut PacketRetirement) {
        retirement.maintain(&self.completions, &mut RetirementCalls { encoder: self });
    }

    /// Retain a packet whose submission failed and settle its registrations now.
    ///
    /// A packet native code never admitted publishes no notification, so it is
    /// maintained here rather than behind the queue check.
    fn retain_failed(&self, packet: FramePacket) {
        self.retain_submitted(packet, true);
    }

    fn retain_submitted(&self, packet: FramePacket, synchronous: bool) {
        self.lock_retirement().push_submitted(
            packet,
            synchronous,
            &self.completions,
            &mut RetirementCalls { encoder: self },
        );
    }

    /// Hand the next frame the storage a finished packet gave up, or fresh storage.
    ///
    /// This is the one maintenance pass per `Present`: it runs just before the next
    /// frame records, when the most packets can have finished. A waiting submission
    /// maintains once more on its own return.
    pub fn reuse_recording_storage(&self, frame: &mut FrameData) {
        let storage = {
            let mut retirement = self.lock_retirement();
            if self.completions.has_ready() {
                self.maintain_retirement(&mut retirement);
            }
            retirement.take_storage()
        };
        if let Some((scratch, recorder)) = storage {
            frame.scratch = scratch;
            frame.recorder = Some(recorder);
        } else {
            let mut recorder = FrameRecorder::with_completion_pool(self.completions.clone());
            recorder.set_pagebox_pool(&crate::page_box_pool::PAGEBOX_POOL);
            frame.recorder = Some(recorder);
        }
    }

    fn submit(&self, frame: FrameData, mode: EncoderSubmitMode) -> Result<(), i32> {
        let prior_status = self.status();
        let mut packet = match FramePacket::new(frame) {
            Ok(packet) => packet,
            Err((error, packet)) => {
                log::error!(target: LOG_TARGET, "encoder: frame encoding failed: {error:?}");
                let failure = self.record_failure(
                    match error {
                        mtld3d_shared::encoder_wire::WireError::AllocationFailed => E_OUTOFMEMORY,
                        _ => D3DERR_DEVICELOST,
                    },
                    "frame encoding failed",
                );
                self.retain_failed(*packet);
                return Err(failure);
            }
        };
        if let Err(failure) = prior_status {
            self.retain_failed(packet);
            return Err(failure);
        }
        if self.fail_next_submit.load(Ordering::Relaxed) {
            return Err(self.refuse_for_test(packet));
        }
        let mut params = SubmitEncoderFrameParams {
            runtime: self.runtime,
            metadata_ptr: packet.metadata_bytes().as_ptr() as u64,
            operations_ptr: packet.operation_bytes().as_ptr() as u64,
            metadata_len: u32::try_from(packet.metadata_bytes().len())
                .expect("metadata wire length bounded"),
            operations_len: u32::try_from(packet.operation_bytes().len())
                .expect("operation wire length bounded"),
            completion: packet.completion_address(),
            mode: u32::from(mode),
            admitted: 0,
        };
        let status = unix_call(&mut params);
        // Even rejected metadata can retire allocations used by earlier GPU work.
        // Keep every failed packet until native destruction proves quiescence.
        if status != D3D_OK || params.admitted == 0 {
            if params.admitted != 0 {
                // SAFETY: the native queue now owns its borrowing contract until completion.
                unsafe {
                    packet.mark_admitted();
                }
            }
            self.retain_failed(packet);
            log::error!(target: LOG_TARGET, "encoder: native frame submission failed {status:#x}, admitted={}", params.admitted);
            return Err(self.record_failure(status, "native frame submission failed"));
        }
        // SAFETY: the native queue now owns its borrowing contract until completion.
        unsafe {
            packet.mark_admitted();
        }
        // A waiting submission (a mid-frame flush, the retention tier) frees what native
        // code released before returning, as its callers promise; `Present` leaves that to
        // the next frame's pass.
        self.retain_submitted(packet, mode != EncoderSubmitMode::Queue);
        self.status()
    }

    /// Refuse `packet` the way a native rejection would, for `debug.failNextSubmit`.
    ///
    /// Out of line and cold: the key is a test seam, armed only in the
    /// suite, and the submission path pays one relaxed load for it.
    #[cold]
    #[inline(never)]
    fn refuse_for_test(&self, packet: FramePacket) -> i32 {
        self.fail_next_submit.store(false, Ordering::Relaxed);
        log::error!(target: LOG_TARGET, "encoder: debug.failNextSubmit refused the frame submission");
        self.retain_failed(packet);
        self.record_failure(
            D3DERR_DEVICELOST,
            "debug.failNextSubmit refused the submission",
        )
    }

    pub fn send_frame(&self, frame: FrameData) -> Result<(), i32> {
        self.submit(frame, EncoderSubmitMode::Queue)
    }
    pub fn mid_frame_submit(&self, frame: FrameData) -> Result<(), i32> {
        self.submit(frame, EncoderSubmitMode::WaitForSubmit)
    }
    pub fn mid_frame_submit_for_retention(&self, frame: FrameData) -> Result<(), i32> {
        self.submit(frame, EncoderSubmitMode::WaitForGpu)
    }

    fn control(&self, command: EncoderControl, argument: u64, textures: &[u64]) -> Result<(), i32> {
        self.status()?;
        let command = u32::from(command);
        let mut params = EncoderControlParams {
            runtime: self.runtime,
            command,
            argument,
            textures_ptr: textures.as_ptr() as u64,
            textures_len: u32::try_from(textures.len()).expect("texture handle count fits u32"),
        };
        let status = unix_call(&mut params);
        if status != D3D_OK {
            log::error!(target: LOG_TARGET, "encoder: native control {command} failed {status:#x}");
            return Err(self.record_failure(status, "native encoder control failed"));
        }
        self.maintain_pending();
        self.status()
    }

    /// Whether the frame submitted at `target` finished for the frame-latency bound.
    ///
    /// Its draw buffer has ended and, when its present waits for the display,
    /// that present reached the screen: both counters stand at or past it.
    /// Two atomic loads, so a `Present` whose target finished long ago, the
    /// usual case for a CPU-bound game, never crosses into native code.
    pub fn frame_finished(&self, target: u64) -> bool {
        mtld3d_core::frame_latency::frame_finished(
            target,
            self.counters.coherent_seq.load(Ordering::Acquire),
            self.counters.paced_present_seq.load(Ordering::Acquire),
        )
    }

    /// Wait until the frame submitted at `target` finished, or the encoder failed.
    ///
    /// # Errors
    ///
    /// Returns the latched HRESULT when the device has failed, before or
    /// during the wait.
    pub fn await_frame(&self, target: u64) -> Result<(), i32> {
        self.control(EncoderControl::AwaitFrame, target, &[])
    }

    /// Wait until the draw work submitted at `target` retired, or the encoder failed.
    ///
    /// Returns at once on a device with no frame signal; the caller checks
    /// the draw counter after.
    ///
    /// # Errors
    ///
    /// Returns the latched HRESULT when the device has failed, before or
    /// during the wait.
    pub fn await_draw(&self, target: u64) -> Result<(), i32> {
        self.control(EncoderControl::AwaitDraw, target, &[])
    }

    /// Commit every frame sent before this request, hurrying a present held for the display.
    ///
    /// # Errors
    ///
    /// Returns the latched HRESULT when the device has failed.
    pub fn commit_submitted(&self) -> Result<(), i32> {
        self.control(EncoderControl::CommitSubmitted, 0, &[])
    }

    pub fn drain_retired_now(&self) -> Result<(), i32> {
        self.control(EncoderControl::DrainRetention, 0, &[])
    }
    pub fn intake_visibility_for(&self, seq: u64) -> Result<(), i32> {
        self.control(EncoderControl::IntakeVisibility, seq, &[])
    }
    pub fn retire_uploads_through(&self, seq: u64) -> Result<(), i32> {
        self.control(EncoderControl::RetireUploads, seq, &[])
    }
    pub fn reset(&self, textures: &[u64]) -> Result<(), i32> {
        self.control(EncoderControl::Reset, 0, textures)
    }

    pub fn shutdown(&mut self) -> Result<(), i32> {
        if self.runtime == 0 {
            return Ok(());
        }
        #[cfg(perf_tracking)]
        self.source_clock.wait();
        let mut params = DestroyEncoderParams {
            runtime: self.runtime,
        };
        let status = unix_call(&mut params);
        if status != D3D_OK {
            log::error!(target: LOG_TARGET, "encoder: native destruction failed {status:#x}");
            return Err(self.record_failure(status, "native encoder destruction failed"));
        }
        self.runtime = 0;
        let retirement = self
            .retirement
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: native destruction joined every worker and retired GPU references, so
        // no native user or publisher remains.
        unsafe { retirement.cancel_after_quiescence(&self.completions) };
        // Every staging lease this device handed over has retired above, so no native
        // reference to a parked staging box remains; free them rather than keep committed
        // pages for a texture set that has gone with its device. The lane is process-wide,
        // so boxes other live devices parked go too; they only lose warm pages.
        crate::page_box_pool::PAGEBOX_POOL.drain_staging();
        Ok(())
    }
}

impl Drop for EncoderThread {
    fn drop(&mut self) {
        let _shutdown = self.shutdown();
        if self.runtime != 0 {
            self.counters.retain_after_failed_destroy();
            #[cfg(perf_tracking)]
            self.source_clock.retain_after_failed_destroy();
            std::mem::forget(std::mem::replace(
                &mut self.native_failure,
                Box::new(AtomicU32::new(0)),
            ));
            // A failed destruction cannot prove native readers have stopped.
            // Keep guest backing alive rather than free memory still borrowed by them.
            self.retirement
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .forget_native_owners();
        }
    }
}

/// The unix path of the shader cache file, or why there is none.
///
/// The file is in `shaderCache.dir` resolved against the executable's
/// directory (an absolute value stands as is), or in that directory itself
/// when the key is empty. A directory the key names is created here, since a
/// file in one that does not exist may have no unix path; when it cannot be,
/// the device runs without the cache rather than with one somewhere else.
fn shader_cache_path(config: &Mtld3dConfig) -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe() unavailable ({e})"))?;
    let exe_dir = exe
        .parent()
        .ok_or_else(|| format!("{} has no parent directory", exe.display()))?;
    let dir = exe_dir.join(&config.shader_cache_dir);
    if !config.shader_cache_dir.is_empty() {
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("cannot create {} ({e})", dir.display()))?;
    }
    let path = dir.join("mtld3d_shaders.bin");
    crate::platform::unix_path(&path).ok_or_else(|| format!("no unix path for {}", path.display()))
}

/// The device calls one maintenance pass makes: failure latching and shader cancellation.
struct RetirementCalls<'a> {
    encoder: &'a EncoderThread,
}

impl RetirementHooks for RetirementCalls<'_> {
    fn packet_rejected(&mut self) {
        self.encoder.record_failure(
            D3DERR_DEVICELOST,
            "the native runtime rejected a frame packet",
        );
    }

    fn cancel_registration(&mut self, registration: u64) {
        let mut params = CancelShaderProgramParams {
            runtime: self.encoder.runtime,
            registration,
        };
        let status = unix_call(&mut params);
        if status != D3D_OK {
            log::error!(target: LOG_TARGET, "encoder: shader cancellation failed {status:#x}");
            self.encoder
                .record_failure(status, "native shader cancellation failed");
        }
    }
}
