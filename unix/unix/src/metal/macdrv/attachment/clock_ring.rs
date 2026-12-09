//! A window's ring of clocked frames: the textures its present passes are written into.
//!
//! The record owns the ring so its textures go with the window; the
//! presenter's clock (`metal::presenter::clock`) decides what each slot
//! holds, under its own lock.

use std::time::Instant;

use mtld3d_shared::mtl_handle::{MTLTextureKind, MetalHandle};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLDevice, MTLPixelFormat, MTLTexture};

use crate::{
    LOG_TARGET,
    metal::{handle::IntoRetained, texture},
};

/// Ring slots per clocked window.
///
/// A slot is held from the presenter's claim until the show thread commits
/// the copy out of it, for a pass committed on the queue the copy was: that
/// pass is committed after the copy on the same queue, and the texture is
/// tracked, so the GPU runs the write after the read. A copy completes
/// behind the next frame's draws, a GPU frame and more after its commit.
/// For a pass on another queue, a second device presenting into the window,
/// nothing orders the two, so the slot stays held until every copy out of it
/// has completed ([`ClockRing::free_slot`]). The three holds are the frame
/// the presenter writes, the frame the show thread holds while it waits for
/// a drawable, and a frame queued behind that wait. A ring that is full
/// costs a frame, never the pace: the oldest frame not yet taken gives way,
/// or the new frame is dropped, and either is still held to its tick. The
/// ring's depth bounds how far the shown frames can fall behind their
/// ticks: a deeper ring would let a backlog grow by a refresh per slot.
pub const CLOCK_SLOTS: usize = 3;

/// A window's ring of clocked frames, kept on its attachment record.
pub struct ClockRing {
    uses: [SlotUse; CLOCK_SLOTS],
    textures: [Option<SlotTexture>; CLOCK_SLOTS],
    /// When the last frame the show thread presented from the ring asked to be shown.
    shown_until: Option<Instant>,
    /// Per slot, the queue its last copy was committed on and how many of its copies run.
    copies: [(usize, u32); CLOCK_SLOTS],
}

/// What a ring slot is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotUse {
    Free,
    /// Claimed by the presenter, or in the queue: the show thread has not taken it.
    Queued,
    /// Taken by the show thread, until its copy is committed.
    Showing,
}

/// A ring slot's texture, destroyed with the slot.
pub struct SlotTexture {
    handle: MetalHandle<MTLTextureKind>,
    size: (u32, u32),
    format: MTLPixelFormat,
}

impl ClockRing {
    pub const fn new() -> Self {
        Self {
            uses: [SlotUse::Free; CLOCK_SLOTS],
            textures: [const { None }; CLOCK_SLOTS],
            shown_until: None,
            copies: [(0, 0); CLOCK_SLOTS],
        }
    }

    /// The lowest slot free for a pass committed on `queue`, if any.
    ///
    /// A slot whose copies were committed on another queue and have not all
    /// completed is not free for it: nothing orders that queue's read before
    /// this one's write. See [`CLOCK_SLOTS`].
    #[must_use]
    pub fn free_slot(&self, queue: usize) -> Option<usize> {
        (0..CLOCK_SLOTS).find(|&slot| {
            let (copied_on, copies) = self.copies[slot];
            self.uses[slot] == SlotUse::Free && (copies == 0 || copied_on == queue)
        })
    }

    /// Count a copy out of `slot` committed on `queue`, until [`Self::copy_completed`].
    pub const fn copy_committed(&mut self, slot: usize, queue: usize) {
        self.copies[slot] = (queue, self.copies[slot].1.saturating_add(1));
    }

    /// Count a copy out of `slot` completed.
    pub const fn copy_completed(&mut self, slot: usize) {
        self.copies[slot].1 = self.copies[slot].1.saturating_sub(1);
    }

    /// Set what `slot` is doing; answers what it did before.
    pub const fn set_use(&mut self, slot: usize, slot_use: SlotUse) -> SlotUse {
        core::mem::replace(&mut self.uses[slot], slot_use)
    }

    /// Whether any slot is showing.
    #[must_use]
    pub fn any_showing(&self) -> bool {
        self.uses.contains(&SlotUse::Showing)
    }

    /// `slot`'s texture, retained, if it has one of `size` and `format`.
    #[must_use]
    pub fn fitting_texture(
        &self,
        slot: usize,
        size: (u32, u32),
        format: MTLPixelFormat,
    ) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
        self.textures[slot]
            .as_ref()
            .filter(|texture| texture.size == size && texture.format == format)
            .and_then(SlotTexture::retained)
    }

    /// `slot`'s texture, retained, whatever its size.
    #[must_use]
    pub fn texture(&self, slot: usize) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
        self.textures[slot].as_ref().and_then(SlotTexture::retained)
    }

    /// Give `slot` the texture `texture`; answers the one it replaces, for the caller to drop.
    pub const fn install(&mut self, slot: usize, texture: SlotTexture) -> Option<SlotTexture> {
        self.textures[slot].replace(texture)
    }

    /// Take every texture out of the ring, for the caller to drop.
    pub const fn take_textures(&mut self) -> [Option<SlotTexture>; CLOCK_SLOTS] {
        core::mem::replace(&mut self.textures, [const { None }; CLOCK_SLOTS])
    }

    /// Note the time the last frame presented from the ring asked to be shown at.
    pub const fn set_shown_until(&mut self, at: Instant) {
        self.shown_until = Some(at);
    }

    /// Take the time the last frame presented from the ring asked to be shown at.
    pub const fn take_shown_until(&mut self) -> Option<Instant> {
        self.shown_until.take()
    }

    /// Whether nothing of the clock is left in the ring: no texture, no slot in use, nothing shown.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.shown_until.is_none()
            && self.uses.iter().all(|slot| *slot == SlotUse::Free)
            && self.textures.iter().all(Option::is_none)
    }
}

impl Default for ClockRing {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotTexture {
    /// A ring texture for the drawables of one layer; `None`, logged once, when none can be made.
    #[must_use]
    pub fn create(
        device: &ProtocolObject<dyn MTLDevice>,
        size: (u32, u32),
        format: MTLPixelFormat,
    ) -> Option<Self> {
        let Some(wire_format) = texture::wire_pixel_format(format) else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "presenter: {format:?} is not a format a clock slot can take",
            );
            return None;
        };
        let handle = texture::create_upscale_target(device, size.0, size.1, wire_format)?;
        Some(Self {
            handle,
            size,
            format,
        })
    }

    /// The texture, retained for a command buffer to encode.
    #[must_use]
    pub fn retained(&self) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
        self.handle.into_retained()
    }
}

impl Drop for SlotTexture {
    fn drop(&mut self) {
        texture::destroy_texture(self.handle.raw());
    }
}
