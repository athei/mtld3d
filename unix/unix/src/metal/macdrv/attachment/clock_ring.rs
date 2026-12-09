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
/// A slot is held from the presenter's claim until the show thread's copy
/// out of it completes. The copy completes behind whatever the queue holds
/// when it is committed, which under GPU load is the next frame's draws, so
/// a slot can stay held for a GPU frame after its own pass. The three holds
/// are the frame the presenter writes, the frame the show thread holds
/// while it waits for a drawable, and one more: a frame queued behind that
/// wait, or a copy committed and not yet completed. A ring that is full
/// costs a frame, never the pace: the oldest frame not yet taken gives way,
/// or the new frame is dropped, and either is still held to its tick. That
/// is the only place a frame is dropped for being late, so the ring's depth
/// is the bound on how far the shown frames can fall behind their ticks: a
/// deeper ring would let a backlog grow by a refresh per slot.
pub const CLOCK_SLOTS: usize = 3;

/// A window's ring of clocked frames, kept on its attachment record.
pub struct ClockRing {
    uses: [SlotUse; CLOCK_SLOTS],
    textures: [Option<SlotTexture>; CLOCK_SLOTS],
    /// When the last frame the show thread presented from the ring asked to be shown.
    shown_until: Option<Instant>,
}

/// What a ring slot is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotUse {
    Free,
    /// Claimed by the presenter, or in the queue: the show thread has not taken it.
    Queued,
    /// Taken by the show thread, until its copy completes.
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
        }
    }

    /// The lowest free slot, if any.
    #[must_use]
    pub fn free_slot(&self) -> Option<usize> {
        self.uses.iter().position(|slot| *slot == SlotUse::Free)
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
