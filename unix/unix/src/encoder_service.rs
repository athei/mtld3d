//! Device-local native encoder ownership and lifecycle handlers.
//!
//! The API lock serializes access to the opaque allocation. Native workers own their
//! messages and complete before destruction returns to the PE allocation owner.

use std::{path::PathBuf, sync::Arc};

use mtld3d_core::{
    config::Mtld3dConfig, encoder_value::WireValue, gpu_caps::GpuCaps,
    shader_prewarm::PrewarmHandle,
};
use mtld3d_shared::{
    InPtrMut, MetalHandle,
    encoder_protocol::{EncoderControl, EncoderSubmitMode},
    encoder_runtime::{CONFIG_RECORD, CreateEncoderParams, DestroyEncoderParams},
    encoder_wire::{WireError, WireReader},
    mtl_handle::MTLDeviceKind,
    record_handle::DeviceRecordHandle,
};
use mtld3d_types::{
    D3D_OK, D3DERR_INVALIDCALL, E_OUTOFMEMORY, MAX_SOFTWARE_VERTEX_SHADER_CONST,
    MAX_VERTEX_SHADER_CONST,
};

use crate::{
    LOG_TARGET,
    encoder::EncoderThread,
    metal::{
        DeviceRecord, FrameSignal, FrameWait, PACED_PRESENT_CAP, submission::RetirementCounter,
    },
    shader_prewarm,
    shader_programs::ProgramRegistry,
};

#[cfg(test)]
mod tests;

/// Native allocation belonging to exactly one PE device.
pub struct EncoderService {
    pub encoder: EncoderThread,
    pub programs: Arc<ProgramRegistry>,
    prewarm: PrewarmHandle,
    failure_ptr: u64,
    calibration: CalibrationWorker,
    /// What the frame-latency wait reads; `None` for a device created without a record.
    latency: Option<FrameLatencyGate>,
}

/// The device's frame-latency signal and the draw counter its wait reads.
struct FrameLatencyGate {
    signal: Arc<FrameSignal>,
    draw: RetirementCounter,
}

impl EncoderService {
    /// Start native workers without publishing a partially initialized handle.
    ///
    /// # Errors
    ///
    /// Returns the OS error when an encoder or submit worker cannot start.
    pub fn new(
        context: EncoderContext,
        config: Mtld3dConfig,
        caps: GpuCaps,
        cache_path: Option<PathBuf>,
        source_clock_ptr: u64,
    ) -> std::io::Result<Self> {
        let calibration = CalibrationWorker::start();
        let clocks = EncoderClocks {
            native: Arc::clone(&calibration.clock),
            #[cfg(perf_tracking)]
            source: source_clock_ptr,
        };
        #[cfg(not(perf_tracking))]
        let _ = source_clock_ptr;
        let latency = Self::attach_frame_latency(&context);
        let config = Arc::new(config);
        let (prewarm, receiver) = shader_prewarm::spawn(
            context.device_handle,
            config.shader_cache_enable,
            config.shader_language,
            cache_path.clone(),
        );
        let programs = Arc::new(ProgramRegistry::new(context.vertex_float_rows));
        let startup = EncoderStartup { context, clocks };
        let service = Self::finish_startup(calibration, prewarm, receiver, programs, |receiver| {
            EncoderThread::spawn(caps, config, receiver, cache_path, startup)
        });
        match service {
            Ok(mut service) => {
                service.latency = latency;
                Ok(service)
            }
            Err(error) => {
                if let Some(latency) = latency {
                    latency.signal.end();
                }
                Err(error)
            }
        }
    }

    /// Point the device's frame-latency signal at this encoder's PE counters.
    fn attach_frame_latency(context: &EncoderContext) -> Option<FrameLatencyGate> {
        // SAFETY: creation retains the record its handle names for this call.
        let record = unsafe { DeviceRecord::borrow(context.record_handle) }?;
        let signal = Arc::clone(record.present().frame_signal());
        // SAFETY: the PE device keeps the counter alive until native destruction
        // returns, and destruction ends the signal first, so no publication
        // outlives it.
        let floor = unsafe { RetirementCounter::from_address(context.paced_present_seq_ptr) };
        // SAFETY: as above; the wait that reads it runs inside `Present`, under
        // the API lock that excludes destruction.
        let draw = unsafe { RetirementCounter::from_address(context.coherent_seq_ptr) };
        signal.attach(floor);
        Some(FrameLatencyGate { signal, draw })
    }

    /// Wait until the draw work submitted at `target` retired, or the encoder ended.
    ///
    /// A `GetRenderTargetData` copy's settle, run on the API thread: the GPU
    /// half of [`Self::await_frame`], without waiting for the frame's present
    /// to be shown. A device with no frame signal answers at once, and the
    /// caller, finding the draw counter short, waits another way.
    pub fn await_draw(&self, target: u64) -> FrameWait {
        self.latency.as_ref().map_or(FrameWait::Ended, |latency| {
            latency.signal.wait_draw(latency.draw, target)
        })
    }

    /// Wait until the frame submitted at `target` finished, or the encoder ended.
    ///
    /// The `Present` half of the frame-latency bound, run on the API thread.
    /// An ended encoder answers at once: its failure already reached the
    /// device's mailbox, which the PE side reports next.
    pub fn await_frame(&self, target: u64) -> FrameWait {
        self.latency.as_ref().map_or(FrameWait::Ended, |latency| {
            latency.signal.wait(latency.draw, target, PACED_PRESENT_CAP)
        })
    }

    /// The device's frame-latency signal, for the frames this service admits.
    fn frame_signal(&self) -> Option<Arc<FrameSignal>> {
        self.latency
            .as_ref()
            .map(|latency| Arc::clone(&latency.signal))
    }

    fn finish_startup(
        calibration: CalibrationWorker,
        mut prewarm: PrewarmHandle,
        receiver: std::sync::mpsc::Receiver<Option<crate::encoder::WarmCache>>,
        programs: Arc<ProgramRegistry>,
        start: impl FnOnce(
            std::sync::mpsc::Receiver<Option<crate::encoder::WarmCache>>,
        ) -> std::io::Result<EncoderThread>,
    ) -> std::io::Result<Self> {
        match start(receiver) {
            Ok(encoder) => Ok(Self {
                encoder,
                programs,
                prewarm,
                failure_ptr: 0,
                calibration,
                latency: None,
            }),
            Err(error) => {
                prewarm.cancel_and_join();
                Err(error)
            }
        }
    }

    /// Borrow the sole device-owned runtime during a serialized API call.
    ///
    /// # Safety
    ///
    /// `runtime` must be a nonzero handle returned by creation, still owned by the
    /// caller's device. Its API lock must exclude destruction for the borrow's lifetime.
    pub const unsafe fn from_handle<'a>(runtime: u64) -> &'a Self {
        // SAFETY: the caller guarantees the live service and exclusive teardown ownership.
        unsafe { &*(runtime as *const Self) }
    }
}

impl Drop for EncoderService {
    fn drop(&mut self) {
        self.prewarm.cancel_and_join();
        self.calibration.join();
        self.encoder.shutdown();
        // The PE side frees the counters the signal publishes into once this
        // returns; ending it first stops every later write.
        if let Some(latency) = &self.latency {
            latency.signal.end();
        }
    }
}

/// Stable device identity and PE counters retained until native destruction joins workers.
pub struct EncoderContext {
    pub device_handle: MetalHandle<MTLDeviceKind>,
    pub record_handle: DeviceRecordHandle,
    pub coherent_seq_ptr: u64,
    pub upload_coherent_seq_ptr: u64,
    pub failed_submit_seq_ptr: u64,
    pub retained_bytes_ptr: u64,
    pub paced_present_seq_ptr: u64,
    /// The address-space watch's largest free block in MiB plus one (0 before a walk), for the HUD.
    pub largest_free_word_ptr: u64,
    /// `d3d9.dll`'s live page-box bytes, a static that lives as long as the image.
    pub guest_page_bytes_ptr: u64,
    /// `d3d9.dll`'s recycle pool's parked bytes, a static that lives as long as the image.
    pub guest_pool_bytes_ptr: u64,
    /// Rows of the device's vertex float constant file: 256, or 8192 on a software or mixed one.
    pub vertex_float_rows: u16,
}

/// The vertex float constant file of a hardware device, for the contexts unit tests build.
#[cfg(test)]
pub fn hardware_vertex_float_rows() -> u16 {
    u16::try_from(MAX_VERTEX_SHADER_CONST).expect("256 fits u16")
}

/// Inputs consumed once by the native encoder worker before admitting frames.
pub struct EncoderStartup {
    pub context: EncoderContext,
    pub clocks: EncoderClocks,
}

/// Device-owned calibration uses this native linkage unit's clock domain.
///
/// Startup never waits for the calibration sleep; shutdown joins the worker so
/// neither device teardown nor library unloading leaves native code running.
pub struct EncoderClocks {
    pub native: Arc<mtld3d_shared::clock_calibration::ClockCalibration>,
    #[cfg(perf_tracking)]
    pub source: u64,
}

struct CalibrationWorker {
    clock: Arc<mtld3d_shared::clock_calibration::ClockCalibration>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl CalibrationWorker {
    fn start() -> Self {
        Self::spawn(mtld3d_shared::tsc::tsc_hz)
    }

    fn spawn(work: impl FnOnce() -> u64 + Send + 'static) -> Self {
        let clock = Arc::new(mtld3d_shared::clock_calibration::ClockCalibration::new());
        let published = Arc::clone(&clock);
        let result = crate::scheduling::spawn(
            "mtld3d-native-tsc-warmup",
            crate::scheduling::ThreadClass::Work,
            move || {
                struct PublishFailure(Arc<mtld3d_shared::clock_calibration::ClockCalibration>);
                impl Drop for PublishFailure {
                    fn drop(&mut self) {
                        if matches!(self.0.get(), Ok(None)) {
                            // SAFETY: this worker is the mailbox's only publisher.
                            unsafe {
                                self.0.publish_failed();
                            }
                        }
                    }
                }
                let publication = PublishFailure(published);
                let hz = work();
                // SAFETY: this worker is the mailbox's only publisher.
                unsafe {
                    publication.0.publish_ready(hz);
                }
            },
        );
        let handle = match result {
            Ok(handle) => Some(handle),
            Err(error) => {
                // SAFETY: a failed spawn never created a competing publisher.
                unsafe {
                    clock.publish_failed();
                }
                log::error!(target: LOG_TARGET, "perf-invalid: native calibration worker could not start: {error}; rendering continues");
                None
            }
        };
        Self { clock, handle }
    }

    fn join(&mut self) {
        if let Some(handle) = self.handle.take()
            && handle.join().is_err()
        {
            log::error!(target: LOG_TARGET, "perf-invalid: native clock calibration worker panicked; rendering continues");
        }
    }
}

impl Drop for CalibrationWorker {
    fn drop(&mut self) {
        self.join();
    }
}

/// The vertex float constant file a creation request names, if it is one a device can have.
fn vertex_float_rows(rows: u32) -> Option<u16> {
    if rows == MAX_VERTEX_SHADER_CONST || rows == MAX_SOFTWARE_VERTEX_SHADER_CONST {
        u16::try_from(rows).ok()
    } else {
        None
    }
}

fn decode_settings(bytes: &[u8]) -> Result<(Mtld3dConfig, GpuCaps, Option<PathBuf>), WireError> {
    let mut outer = WireReader::new(bytes);
    let mut record = outer.next_record()?.ok_or(WireError::Truncated)?;
    if record.tag != CONFIG_RECORD || !outer.is_empty() {
        return Err(WireError::InvalidValue);
    }
    let config = Mtld3dConfig::read_wire(&mut record.payload)?;
    let caps = GpuCaps::read_wire(&mut record.payload)?;
    let path = Option::<String>::read_wire(&mut record.payload)?.map(PathBuf::from);
    if !record.payload.is_empty() {
        return Err(WireError::InvalidValue);
    }
    Ok((config, caps, path))
}

pub extern "C" fn create_handler(args: *mut core::ffi::c_void) -> i32 {
    // SAFETY: the dispatcher supplies the matching exclusive parameter record.
    let Some(mut params) = (unsafe { InPtrMut::<CreateEncoderParams>::opt(args) }) else {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET, "encoder: null creation parameters");
        return D3DERR_INVALIDCALL;
    };
    params.runtime = 0;
    params.result = D3DERR_INVALIDCALL;
    if params.device.is_null()
        || params.record_handle.is_null()
        || [
            params.coherent_seq_ptr,
            params.upload_coherent_seq_ptr,
            params.failed_submit_seq_ptr,
            params.retained_bytes_ptr,
            params.paced_present_seq_ptr,
            params.largest_free_word_ptr,
            params.guest_page_bytes_ptr,
            params.guest_pool_bytes_ptr,
        ]
        .into_iter()
        .any(|pointer| pointer == 0 || pointer % 8 != 0)
        || params.failure_ptr == 0
        || params.failure_ptr % 4 != 0
        || (cfg!(perf_tracking)
            && (params.source_clock_ptr == 0 || params.source_clock_ptr % 8 != 0))
        || params.config_ptr == 0
        || params.config_len == 0
        || params
            .config_ptr
            .checked_add(u64::from(params.config_len))
            .is_none()
    {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET, "encoder: invalid creation input");
        return params.result;
    }
    let Some(vertex_float_rows) = vertex_float_rows(params.vertex_float_rows) else {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET, "encoder: invalid vertex constant file size");
        return params.result;
    };
    // SAFETY: creation retains the immutable config bytes for this synchronous call;
    // the nonempty range was checked above and contains only byte-aligned values.
    let bytes = unsafe {
        std::slice::from_raw_parts(params.config_ptr as *const u8, params.config_len as usize)
    };
    let (config, caps, path) = match decode_settings(bytes) {
        Ok(settings) => settings,
        Err(error) => {
            log::error!(target: LOG_TARGET, "encoder: invalid resolved configuration: {error:?}");
            return params.result;
        }
    };
    let context = EncoderContext {
        device_handle: params.device,
        record_handle: params.record_handle,
        coherent_seq_ptr: params.coherent_seq_ptr,
        upload_coherent_seq_ptr: params.upload_coherent_seq_ptr,
        failed_submit_seq_ptr: params.failed_submit_seq_ptr,
        retained_bytes_ptr: params.retained_bytes_ptr,
        paced_present_seq_ptr: params.paced_present_seq_ptr,
        largest_free_word_ptr: params.largest_free_word_ptr,
        guest_page_bytes_ptr: params.guest_page_bytes_ptr,
        guest_pool_bytes_ptr: params.guest_pool_bytes_ptr,
        vertex_float_rows,
    };
    match EncoderService::new(context, config, caps, path, params.source_clock_ptr) {
        Ok(mut service) => {
            service.failure_ptr = params.failure_ptr;
            params.runtime = Box::into_raw(Box::new(service)) as u64;
            params.result = D3D_OK;
        }
        Err(error) => {
            log::error!(target: LOG_TARGET, "encoder: native worker startup failed: {error}");
            params.result = E_OUTOFMEMORY;
        }
    }
    params.result
}

pub extern "C" fn destroy_handler(args: *mut core::ffi::c_void) -> i32 {
    // SAFETY: the dispatcher supplies the matching exclusive parameter record.
    let Some(mut params) = (unsafe { InPtrMut::<DestroyEncoderParams>::opt(args) }) else {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET, "encoder: null destruction parameters");
        return D3DERR_INVALIDCALL;
    };
    if params.runtime == 0 {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET, "encoder: null runtime destruction");
        return D3DERR_INVALIDCALL;
    }
    let runtime = std::mem::take(&mut params.runtime);
    // SAFETY: this is the sole device owner's creation allocation; its API lock
    // excludes concurrent calls and the zeroed parameter prevents reuse by this call.
    drop(unsafe { Box::from_raw(runtime as *mut EncoderService) });
    D3D_OK
}

/// Borrowed packet addresses held by the native queue until replay completes.
pub struct EncodedFrame {
    metadata_ptr: u64,
    operations_ptr: u64,
    metadata_len: u32,
    operations_len: u32,
    completion: u64,
    pub mode: EncoderSubmitMode,
    pub failure_ptr: u64,
    programs: Arc<ProgramRegistry>,
    /// The device's frame-latency signal, which a failed frame ends.
    signal: Option<Arc<FrameSignal>>,
}

impl EncodedFrame {
    /// Publish native admission/replay failure before acknowledging the frame.
    ///
    /// A failed frame never commits, so a `Present` waiting for it would wait
    /// forever; the failure ends the device's frame-latency signal, which
    /// wakes that wait.
    pub fn report_failure(&self) {
        // SAFETY: admission retains the device mailbox until encoder shutdown.
        unsafe {
            publish_failure(self.failure_ptr);
        }
        if let Some(signal) = &self.signal {
            signal.end();
        }
    }

    pub fn take_program(
        &self,
        registration: u64,
    ) -> Result<(mtld3d_core::ids::ProgramId, mtld3d_core::dxso::DxsoProgram), WireError> {
        self.programs
            .take(registration)
            .ok_or(WireError::InvalidValue)
    }

    /// Decode only on the native encoder thread while the PE packet lease remains live.
    ///
    /// # Safety
    ///
    /// Creation must come from the matched PE recorder: complete, semantically valid typed
    /// records and unique ownership descriptors. Its admitted packet owner retains immutable
    /// buffers and completion mailbox until rejection or final submit replay completion.
    pub unsafe fn decode(&self) -> Result<mtld3d_core::encoder_packet::ReplayPacket, WireError> {
        // SAFETY: the admitted packet contract retains this immutable byte range.
        let metadata = unsafe {
            std::slice::from_raw_parts(self.metadata_ptr as *const u8, self.metadata_len as usize)
        };
        // SAFETY: the admitted packet contract retains this immutable byte range.
        let operations = unsafe {
            std::slice::from_raw_parts(
                self.operations_ptr as *const u8,
                self.operations_len as usize,
            )
        };
        // SAFETY: both ranges and every lease descriptor remain retained by the PE packet.
        unsafe {
            mtld3d_core::encoder_packet::prepare_packet(metadata, operations, self.completion)
        }
    }
}

pub extern "C" fn submit_handler(args: *mut core::ffi::c_void) -> i32 {
    use mtld3d_shared::encoder_runtime::SubmitEncoderFrameParams;
    // SAFETY: the dispatcher supplies this request's exclusive typed record.
    let Some(mut params) = (unsafe { InPtrMut::<SubmitEncoderFrameParams>::opt(args) }) else {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET, "encoder: null submission parameters");
        return D3DERR_INVALIDCALL;
    };
    params.admitted = 0;
    let Ok(mode) = EncoderSubmitMode::try_from(params.mode) else {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET, "encoder: invalid submit mode");
        return D3DERR_INVALIDCALL;
    };
    if params.runtime == 0
        || params.metadata_ptr == 0
        || params.metadata_len == 0
        || params.operations_ptr == 0
        || params.completion == 0
        || params.completion % 8 != 0
        || params
            .metadata_ptr
            .checked_add(u64::from(params.metadata_len))
            .is_none()
        || params
            .operations_ptr
            .checked_add(u64::from(params.operations_len))
            .is_none()
    {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET, "encoder: invalid packet addresses or mode");
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: the device API lock retains and serializes this live service handle.
    let service = unsafe { EncoderService::from_handle(params.runtime) };
    let frame = EncodedFrame {
        metadata_ptr: params.metadata_ptr,
        operations_ptr: params.operations_ptr,
        metadata_len: params.metadata_len,
        operations_len: params.operations_len,
        completion: params.completion,
        mode,
        failure_ptr: service.failure_ptr,
        programs: Arc::clone(&service.programs),
        signal: service.frame_signal(),
    };
    let (done, done_rx) = if mode == EncoderSubmitMode::Queue {
        (None, None)
    } else {
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        (Some(sender), Some(receiver))
    };
    if service.encoder.send_encoded(frame, done).is_err() {
        log::error!(target: LOG_TARGET, "encoder: packet admission failed");
        return D3DERR_INVALIDCALL;
    }
    params.admitted = 1;
    let Some(done_rx) = done_rx else {
        return D3D_OK;
    };
    done_rx.recv().unwrap_or_else(|_| {
        log::error!(target: LOG_TARGET, "encoder: packet acknowledgment disconnected after admission");
        D3DERR_INVALIDCALL
    })
}

pub extern "C" fn control_handler(args: *mut core::ffi::c_void) -> i32 {
    use mtld3d_shared::encoder_runtime::EncoderControlParams;
    // SAFETY: the dispatcher supplies this request's exclusive typed record.
    let Some(params) = (unsafe { InPtrMut::<EncoderControlParams>::opt(args) }) else {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET, "encoder: null control parameters");
        return D3DERR_INVALIDCALL;
    };
    let Ok(command) = EncoderControl::try_from(params.command) else {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET, "encoder: invalid control command");
        return D3DERR_INVALIDCALL;
    };
    if params.runtime == 0 {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET, "encoder: invalid control request");
        return D3DERR_INVALIDCALL;
    }
    // SAFETY: the device API lock retains and serializes this live service handle.
    let service = unsafe { EncoderService::from_handle(params.runtime) };
    let result = match command {
        EncoderControl::DrainRetention => service.encoder.drain_retired_now(),
        EncoderControl::IntakeVisibility => service.encoder.intake_visibility_for(params.argument),
        EncoderControl::RetireUploads => service.encoder.retire_uploads_through(params.argument),
        EncoderControl::CommitSubmitted => service.encoder.commit_submitted(),
        EncoderControl::Reset => {
            if params.textures_len != 0
                && (params.textures_ptr == 0
                    || params.textures_ptr % 8 != 0
                    || params
                        .textures_ptr
                        .checked_add(u64::from(params.textures_len) * 8)
                        .is_none())
            {
                mtld3d_shared::log_once_warn!(target: LOG_TARGET, "encoder: invalid reset texture list");
                return D3DERR_INVALIDCALL;
            }
            let textures = if params.textures_len == 0 {
                Vec::new()
            } else {
                // SAFETY: the API call retains the validated texture handle list until return.
                unsafe {
                    std::slice::from_raw_parts(
                        params.textures_ptr as *const u64,
                        params.textures_len as usize,
                    )
                }
                .to_vec()
            };
            service.encoder.reset(textures)
        }
        EncoderControl::AwaitFrame => {
            if service.await_frame(params.argument) == FrameWait::Ended {
                // The encoder failed: its mailbox holds the failure, which the
                // PE side reports as the device's state after this call.
                log::debug!(target: LOG_TARGET, "encoder: frame-latency wait ended by an encoder failure");
            }
            Ok(())
        }
        EncoderControl::AwaitDraw => {
            if service.await_draw(params.argument) == FrameWait::Ended {
                log::debug!(target: LOG_TARGET, "encoder: draw wait ended by an encoder failure or no frame signal");
            }
            Ok(())
        }
    };
    match result {
        Ok(()) => D3D_OK,
        Err(error) => {
            log::error!(target: LOG_TARGET, "encoder: control failed: {error}");
            D3DERR_INVALIDCALL
        }
    }
}

/// Record a failed native replay or submit in the device-owned mailbox.
///
/// The first one is logged here, whatever the failing step logged itself: a
/// mailbox that reads failed without this line was not written by native code.
///
/// # Safety
///
/// A nonzero address is an aligned `AtomicU32` retained through this store.
pub unsafe fn publish_failure(address: u64) {
    if address != 0 {
        // SAFETY: device creation retains this aligned mailbox through native shutdown.
        let before = unsafe { &*(address as *const std::sync::atomic::AtomicU32) }.swap(
            mtld3d_shared::encoder_runtime::NATIVE_FAILURE,
            std::sync::atomic::Ordering::AcqRel,
        );
        if before == 0 {
            log::error!(target: LOG_TARGET, "encoder: a frame failed; the device is told it is lost");
        }
    }
}
