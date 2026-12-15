use mtld3d_shared::{MetalHandle, mtl::PixelFormat, record_handle::DeviceRecordHandle};

use super::*;
use crate::{encoder_data::FrameInit, passes::BackbufferContents, render_scale::RenderScale};

fn frame() -> FrameData {
    FrameData::new(&FrameInit {
        device_handle: MetalHandle::NULL,
        record_handle: DeviceRecordHandle::NULL,
        backbuffer_handle: MetalHandle::NULL,
        backbuffer_srgb_handle: MetalHandle::NULL,
        backbuffer_msaa_handle: MetalHandle::NULL,
        backbuffer_msaa_srgb_handle: MetalHandle::NULL,
        backbuffer_sample_count: 1,
        layer_handle: MetalHandle::NULL,
        view_handle: MetalHandle::NULL,
        backbuffer_width: 320,
        backbuffer_height: 200,
        backbuffer_format: PixelFormat::Bgra8Unorm,
        render_scale: RenderScale::IDENTITY,
        backbuffer_contents: BackbufferContents::Undefined,
        depth_texture: MetalHandle::NULL,
        depth_has_stencil: false,
    })
}

#[test]
fn header_borrows_the_original_arena_payload() {
    let mut frame = frame();
    frame.perf_mut().set_present_block_cycles(77);
    let payload = core::ptr::from_ref(frame.perf());
    let recorder = FrameRecorder::new();
    let mut metadata = MetadataStorage::new();
    metadata.seal(&mut frame, &recorder).unwrap();
    // SAFETY: frame and recorder retain the initialized header and its only optional payload.
    let bytes = unsafe { metadata.as_bytes() };
    // SAFETY: the retained frame contains the initialized canonical header.
    let view = unsafe { FrameView::from_bytes(bytes) }.unwrap();
    assert_eq!(view.header().backbuffer_width, 320);
    assert_eq!(view.header().backbuffer_height, 200);
    assert_eq!(size_of_val(view.header()), size_of::<FrameMetadata>());
    #[cfg(perf_tracking)]
    assert!(core::ptr::eq(view.perf().unwrap().unwrap(), payload));
    #[cfg(not(perf_tracking))]
    {
        let _ = payload;
        assert!(view.perf().unwrap().is_none());
    }
}

/// Seal `frame` and read back the texture its present shows.
fn sealed_present_texture(mut frame: FrameData) -> u64 {
    let recorder = FrameRecorder::new();
    let mut metadata = MetadataStorage::new();
    metadata.seal(&mut frame, &recorder).unwrap();
    // SAFETY: frame and recorder retain the initialized header and its only optional payload.
    let bytes = unsafe { metadata.as_bytes() };
    // SAFETY: the retained frame contains the initialized canonical header.
    let view = unsafe { FrameView::from_bytes(bytes) }.unwrap();
    view.present_texture().raw()
}

#[test]
fn a_frame_presents_its_back_buffer_unless_it_names_another_texture() {
    let mut frame = frame();
    // SAFETY: opaque test values; no Metal object is dereferenced.
    frame.backbuffer_handle = unsafe { MetalHandle::new(0x1000) };
    assert_eq!(sealed_present_texture(frame), 0x1000, "the back buffer");
    let mut frame = self::frame();
    // SAFETY: opaque test values; no Metal object is dereferenced.
    frame.backbuffer_handle = unsafe { MetalHandle::new(0x1000) };
    // SAFETY: opaque test values; no Metal object is dereferenced.
    frame.present_texture = unsafe { MetalHandle::new(0x2000) };
    assert_eq!(sealed_present_texture(frame), 0x2000, "the named texture");
}

#[test]
fn the_depth_stencil_discard_flag_crosses_with_the_frame() {
    use crate::encoder_data::FrameDataFlags;

    for discard in [false, true] {
        let mut frame = frame();
        frame.set_discard_depth_stencil(discard);
        let recorder = FrameRecorder::new();
        let mut metadata = MetadataStorage::new();
        metadata.seal(&mut frame, &recorder).unwrap();
        // SAFETY: frame and recorder retain the initialized header and its only optional payload.
        let bytes = unsafe { metadata.as_bytes() };
        // SAFETY: the retained frame contains the initialized canonical header.
        let view = unsafe { FrameView::from_bytes(bytes) }.unwrap();
        assert_eq!(
            view.flags().contains(FrameDataFlags::DISCARD_DEPTH_STENCIL),
            discard
        );
    }
}

#[test]
fn warmup_capture_is_already_a_command_before_frame_sealing() {
    let mut frame = frame();
    frame.push_buffer_warmup(VbibWarmupEntry {
        buffer_id: crate::ids::BufferId::new_unique(),
        backing_ptr: 0x1000,
        backing_len: 4096,
        backing_generation: 7,
        map_mode: crate::buffer_rename::BufferMapMode::Direct,
    });
    let recorder = frame.recorder.as_ref().unwrap();
    assert_eq!(recorder.len(), 1);
    assert_eq!(recorder.metadata.header, 0);
}

#[test]
fn multiple_gamma_changes_retain_each_original_lut_until_replay() {
    let mut frame = frame();
    let first = Box::new([17; crate::gamma::LUT_LANES]);
    let second = Box::new([29; crate::gamma::LUT_LANES]);
    let first_pointer = first.as_ptr();
    let second_pointer = second.as_ptr();
    frame.set_apply_gamma(Some(crate::gamma::Change::Apply(first)));
    frame.set_apply_gamma(Some(crate::gamma::Change::Apply(second)));
    frame.set_apply_gamma(Some(crate::gamma::Change::Remove));
    let recorder = frame.recorder.as_ref().unwrap();
    assert_eq!(recorder.len(), 3);
    assert_eq!(recorder.gamma_tables.len(), 2);
    assert_eq!(recorder.gamma_tables[0].table.as_ptr(), first_pointer);
    assert_eq!(recorder.gamma_tables[1].table.as_ptr(), second_pointer);
    assert_eq!(recorder.gamma_tables[0].table[0], 17);
    assert_eq!(recorder.gamma_tables[1].table[0], 29);
}

/// The record a `SetLayerPacing` command carries for `mode_hz` on layer 7.
fn pacing_record(mode_hz: u32) -> LayerPacingRecord {
    LayerPacingRecord::new(
        7,
        crate::present::LayerPacing {
            display_sync: true,
            max_fps: 45,
            mode_hz,
            clock_micro_hz: 0,
        },
    )
}

#[test]
fn a_pacing_record_carries_the_mode_rate_beside_the_request_and_the_ceiling() {
    let record = pacing_record(60);
    assert_eq!(
        (
            record.layer,
            record.display_sync,
            record.mode_hz,
            record.max_fps
        ),
        (7, 1, 60, 45)
    );
}

/// The clock's rate crosses whole in the record, its padding zero.
#[test]
fn a_pacing_record_carries_the_clock_rate() {
    let record = LayerPacingRecord::new(
        7,
        crate::present::LayerPacing {
            display_sync: true,
            max_fps: 0,
            mode_hz: 0,
            clock_micro_hz: 119_982_180,
        },
    );
    assert_eq!(
        (record.display_sync, record.clock_micro_hz, record.pad0),
        (1, 119_982_180, 0)
    );
    assert_eq!(pacing_record(60).clock_micro_hz, 0, "no clock");
}

#[test]
fn a_mode_rate_past_16_bits_saturates_in_the_pacing_record() {
    assert_eq!(pacing_record(u32::from(u16::MAX)).mode_hz, u16::MAX);
    assert_eq!(pacing_record(u32::from(u16::MAX) + 1).mode_hz, u16::MAX);
    assert_eq!(pacing_record(u32::MAX).mode_hz, u16::MAX);
}

#[test]
fn retired_scratch_forgets_its_perf_pointer_before_reuse() {
    let mut frame = frame();
    frame.perf_mut().set_present_block_cycles(19);
    let previous = core::ptr::from_ref(frame.perf());
    let scratch = frame.take_recording_scratch();
    #[cfg(perf_tracking)]
    assert!(!core::ptr::eq(previous, frame.perf()));
    #[cfg(not(perf_tracking))]
    let _ = previous;
    frame.scratch = scratch;
    frame.perf_mut().set_present_block_cycles(31);
    assert!(frame.scratch.bytes_used() > 0 || !cfg!(perf_tracking));
}

#[cfg(perf_tracking)]
#[test]
fn telemetry_follows_safe_arena_swaps_and_direct_clear() {
    let mut frame = frame();
    frame.perf_mut().set_present_block_cycles(3);
    let original = core::ptr::from_ref(frame.perf());
    let mut other = crate::scratch::ScratchArena::new();
    other.perf_mut().set_present_block_cycles(5);
    let replacement = core::ptr::from_ref(other.perf());
    core::mem::swap(&mut frame.scratch, &mut other);
    assert!(core::ptr::eq(frame.perf(), replacement));
    assert!(core::ptr::eq(other.perf(), original));
    frame.scratch.clear();
    assert!(!core::ptr::eq(frame.perf(), replacement));
    drop(other);
    frame.perf_mut().set_present_block_cycles(7);
}
