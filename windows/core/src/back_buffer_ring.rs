//! The buffers of the implicit swap chain, in the order `Present` rotates them.
//!
//! A swap chain that flips ([`crate::present::swap_chain_rotates`]) keeps its
//! back buffers and a front buffer. Index `i` is the image
//! `GetBackBuffer(i)` names, index 0 the one `Present` shows, and the last
//! entry the front buffer: the image presented last, which
//! `GetFrontBufferData` reads. `Present` moves index 0 to the front, every
//! other back buffer down one index, and the previous front buffer to the
//! last back-buffer index. A chain that copies has one entry, which is both.

use std::collections::VecDeque;

use mtld3d_shared::{MetalHandle, mtl_handle::MTLTextureKind};

/// The textures behind one buffer of the implicit swap chain.
///
/// `Copy` at 32 bytes: a back-buffer surface copies its buffer's textures out
/// of the device on every call (`SurfaceInner::device_back_buffer`), so it
/// holds no borrow of the device across the call.
#[derive(Clone, Copy)]
pub struct BackBufferTextures {
    /// The single-sample texture `Present`, `StretchRect` and `LockRect` read.
    pub color: MetalHandle<MTLTextureKind>,
    /// sRGB twin view of `color`, attached under `D3DRS_SRGBWRITEENABLE`.
    pub srgb: MetalHandle<MTLTextureKind>,
    /// Multisampled companion, NULL when the chain is single-sampled.
    ///
    /// A pass on this buffer draws into it and resolves into `color`.
    pub msaa: MetalHandle<MTLTextureKind>,
    /// sRGB twin view of `msaa`, NULL whenever that is.
    pub msaa_srgb: MetalHandle<MTLTextureKind>,
}

impl BackBufferTextures {
    /// A buffer with no textures, for a device whose back buffer is not made yet or was detached.
    pub const NULL: Self = Self {
        color: MetalHandle::NULL,
        srgb: MetalHandle::NULL,
        msaa: MetalHandle::NULL,
        msaa_srgb: MetalHandle::NULL,
    };
}

impl BackBufferRing<BackBufferTextures> {
    /// Every texture handle of the ring that is not NULL, for a destroy list.
    ///
    /// The sRGB twin views come first: each holds a retain on a texture
    /// listed after it.
    #[must_use]
    pub fn handles(&self) -> Vec<u64> {
        let twins = self
            .buffers
            .iter()
            .flat_map(|textures| [textures.srgb, textures.msaa_srgb]);
        let bases = self
            .buffers
            .iter()
            .flat_map(|textures| [textures.msaa, textures.color]);
        twins
            .chain(bases)
            .filter(|handle| !handle.is_null())
            .map(MetalHandle::raw)
            .collect()
    }
}

/// The swap chain's buffers, back buffer 0 first and the front buffer last.
pub struct BackBufferRing<T> {
    buffers: VecDeque<T>,
}

impl<T> BackBufferRing<T> {
    /// A ring of `buffers`, back buffer 0 first.
    ///
    /// The last is the front buffer when there are two or more.
    #[must_use]
    pub const fn new(buffers: VecDeque<T>) -> Self {
        Self { buffers }
    }

    /// How many buffers the chain keeps.
    #[must_use]
    pub fn len(&self) -> usize {
        self.buffers.len()
    }

    /// Whether the ring holds no buffer, as before `CreateDevice` made one.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }

    /// Back buffer `index`; the front buffer is past the last back-buffer index.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&T> {
        self.buffers.get(index)
    }

    /// Back buffer `index`, to update in place.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.buffers.get_mut(index)
    }

    /// The front buffer, or `None` for a chain that copies and keeps one buffer.
    #[must_use]
    pub fn front(&self) -> Option<&T> {
        if self.buffers.len() > 1 {
            self.buffers.back()
        } else {
            None
        }
    }

    /// Move every buffer down one place at `Present`: back buffer 0 becomes the front buffer.
    ///
    /// Does nothing on a chain of one buffer. Allocates nothing.
    pub fn rotate(&mut self) {
        if self.buffers.len() > 1 {
            self.buffers.rotate_left(1);
        }
    }

    /// Every buffer, back buffer 0 first.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.buffers.iter()
    }
}

#[cfg(test)]
mod tests;
