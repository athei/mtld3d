//! Fixed frame metadata borrowed from the publishing runtime until replay completion.

use crate::render_size::RenderScaleWire;

/// An immutable, initialized array retained by the frame owner.
#[repr(C, align(8))]
#[derive(Default)]
pub struct ArrayRef {
    pub address: u64,
    pub count: u32,
    pub reserved: u32,
}

/// Matched-build frame state with explicit padding and architecture-independent offsets.
#[repr(C, align(8))]
pub struct FrameMetadata {
    pub backbuffer_handle: u64,
    pub backbuffer_srgb_handle: u64,
    pub backbuffer_msaa_handle: u64,
    pub backbuffer_msaa_srgb_handle: u64,
    pub layer_handle: u64,
    pub view_handle: u64,
    pub depth_texture: u64,
    pub submit_seq: u64,
    pub perf: ArrayRef,
    pub flags: u32,
    pub backbuffer_width: u32,
    pub backbuffer_height: u32,
    pub backbuffer_format: u32,
    /// Render pixels per logical pixel of the back buffer, per axis.
    pub render_scale: RenderScaleWire,
    pub backbuffer_sample_count: u32,
    pub backbuffer_contents: u32,
    /// The texture a presenting frame shows, 0 for `backbuffer_handle`.
    pub present_texture: u64,
    /// The present-clock tick a presenting frame returned on; zero when no clock paces it.
    pub present_schedule: PresentSchedule,
}

/// A frame a present clock paces: the tick its `Present` returned on, and what decides its time.
///
/// Times are on the host clock in nanoseconds (`mach_absolute_time`'s base,
/// which `CACurrentMediaTime` counts in seconds). The presenter shows the
/// frame a headroom after `tick_ns`, the time `presentDrawable atTime:` is
/// handed, or that headroom after `presented_ns` when the game's `Present`
/// came later than the tick plus the headroom. `period_ns` is the clock's
/// period, which the presenter compares with the display's refresh to tell
/// which frames a slower display has no refresh for, and `queue_frames` the
/// frames the clock queues. All 0 for a frame no present clock paces.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PresentSchedule {
    pub tick_ns: u64,
    pub presented_ns: u64,
    pub period_ns: u64,
    pub queue_frames: u32,
    pub reserved: u32,
}

impl PresentSchedule {
    /// No present clock: the frame is presented as soon as it is finished.
    pub const NONE: Self = Self {
        tick_ns: 0,
        presented_ns: 0,
        period_ns: 0,
        queue_frames: 0,
        reserved: 0,
    };

    /// Whether a present clock paces the frame.
    #[must_use]
    pub const fn clocked(self) -> bool {
        self.tick_ns != 0
    }
}

const _: () = {
    assert!(size_of::<ArrayRef>() == 16);
    assert!(align_of::<ArrayRef>() == 8);
    assert!(core::mem::offset_of!(ArrayRef, address) == 0);
    assert!(core::mem::offset_of!(ArrayRef, count) == 8);
    assert!(core::mem::offset_of!(ArrayRef, reserved) == 12);
    assert!(size_of::<PresentSchedule>() == 32);
    assert!(align_of::<PresentSchedule>() == 8);
    assert!(core::mem::offset_of!(PresentSchedule, tick_ns) == 0);
    assert!(core::mem::offset_of!(PresentSchedule, presented_ns) == 8);
    assert!(core::mem::offset_of!(PresentSchedule, period_ns) == 16);
    assert!(core::mem::offset_of!(PresentSchedule, queue_frames) == 24);
    assert!(core::mem::offset_of!(PresentSchedule, reserved) == 28);
    assert!(size_of::<FrameMetadata>() == 160);
    assert!(align_of::<FrameMetadata>() == 8);
    assert!(core::mem::offset_of!(FrameMetadata, backbuffer_handle) == 0);
    assert!(core::mem::offset_of!(FrameMetadata, backbuffer_srgb_handle) == 8);
    assert!(core::mem::offset_of!(FrameMetadata, backbuffer_msaa_handle) == 16);
    assert!(core::mem::offset_of!(FrameMetadata, backbuffer_msaa_srgb_handle) == 24);
    assert!(core::mem::offset_of!(FrameMetadata, layer_handle) == 32);
    assert!(core::mem::offset_of!(FrameMetadata, view_handle) == 40);
    assert!(core::mem::offset_of!(FrameMetadata, depth_texture) == 48);
    assert!(core::mem::offset_of!(FrameMetadata, submit_seq) == 56);
    assert!(core::mem::offset_of!(FrameMetadata, perf) == 64);
    assert!(core::mem::offset_of!(FrameMetadata, flags) == 80);
    assert!(core::mem::offset_of!(FrameMetadata, backbuffer_width) == 84);
    assert!(core::mem::offset_of!(FrameMetadata, backbuffer_height) == 88);
    assert!(core::mem::offset_of!(FrameMetadata, backbuffer_format) == 92);
    assert!(core::mem::offset_of!(FrameMetadata, render_scale) == 96);
    assert!(core::mem::offset_of!(FrameMetadata, backbuffer_sample_count) == 112);
    assert!(core::mem::offset_of!(FrameMetadata, backbuffer_contents) == 116);
    assert!(core::mem::offset_of!(FrameMetadata, present_texture) == 120);
    assert!(core::mem::offset_of!(FrameMetadata, present_schedule) == 128);
};
