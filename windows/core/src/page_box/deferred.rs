//! Page boxes of released texture staging, left to later `Present`s to free.
//!
//! A free costs about a microsecond, so a program that drops a level's textures in
//! one frame would spend tens of milliseconds in its `Release` calls on the boxes
//! the recycle pool has no room for. [`DeferredFrees`] keeps those, oldest first,
//! and every `Present` frees [`FREES_PER_PRESENT`] of them.
//!
//! The allocator keeps the ranges it freed and serves only this library from them,
//! so the one user a waiting box could keep out is the next fresh page box.
//! [`DeferredFrees::allocate`] therefore frees waiting boxes of at least the new
//! box's length ahead of it: while boxes wait, the padded bytes of live and waiting
//! boxes together never exceed what was live before the release. This bounds bytes,
//! not address space: several small boxes that made way leave no one range for a
//! larger box, which then takes a fresh one. An allocation that fails frees
//! everything that waits and tries once more.

use std::{
    collections::VecDeque,
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

use super::PageBox;

#[cfg(test)]
mod tests;

/// The most waiting boxes one `Present` frees.
///
/// Boxes of one page take 0.5 to 1.6 ms for this many on an M5 Max.
pub const FREES_PER_PRESENT: usize = 1024;

/// The boxes that wait to be freed in this image.
///
/// Process-wide, because the resource is: the page boxes of every device share one
/// 32-bit address space, and the allocation that has to take the waiting boxes'
/// place is made in [`PageBox`]'s constructors, which know no device.
static DEFERRED: DeferredFrees = DeferredFrees::new();

/// The process-wide queue of boxes that wait to be freed.
#[must_use]
pub const fn deferred_frees() -> &'static DeferredFrees {
    &DEFERRED
}

/// Boxes nothing uses any more, freed in the order they came.
pub struct DeferredFrees {
    boxes: Mutex<VecDeque<PageBox>>,
    /// Padded bytes of `boxes`, readable without the lock.
    bytes: AtomicUsize,
}

impl DeferredFrees {
    const fn new() -> Self {
        Self {
            boxes: Mutex::new(VecDeque::new()),
            bytes: AtomicUsize::new(0),
        }
    }

    /// Leave `page`, which nothing uses any more, to a later free.
    pub fn push(&self, page: PageBox) {
        let mut boxes = self.lock();
        self.bytes.fetch_add(page.len(), Ordering::Relaxed);
        boxes.push_back(page);
    }

    /// Padded bytes that wait to be freed.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes.load(Ordering::Relaxed)
    }

    /// Free the share of one `Present`, the oldest boxes first.
    pub fn free_for_present(&self) {
        for _ in 0..FREES_PER_PRESENT {
            if self.bytes() == 0 || self.free_oldest().is_none() {
                return;
            }
        }
    }

    /// Free every waiting box and answer their padded bytes.
    pub fn free_all(&self) -> usize {
        let mut boxes = self.lock();
        let waiting = core::mem::take(&mut *boxes);
        let bytes = self.bytes.swap(0, Ordering::Relaxed);
        drop(boxes);
        drop(waiting);
        bytes
    }

    /// Run `attempt`, which allocates `len` bytes, with the waiting boxes making way for it.
    ///
    /// Boxes of at least `len` bytes are freed first, or all there are. When
    /// `attempt` fails while others still wait, those are freed and it runs again.
    pub fn allocate<T>(&self, len: usize, attempt: impl Fn() -> Option<T>) -> Option<T> {
        let mut freed = 0;
        while freed < len && self.bytes() != 0 {
            let Some(bytes) = self.free_oldest() else {
                break;
            };
            freed += bytes;
        }
        attempt().or_else(|| {
            if self.free_all() == 0 {
                return None;
            }
            attempt()
        })
    }

    /// Free the box that has waited longest, outside the lock, and answer its padded length.
    fn free_oldest(&self) -> Option<usize> {
        let mut boxes = self.lock();
        let page = boxes.pop_front()?;
        self.bytes.fetch_sub(page.len(), Ordering::Relaxed);
        if boxes.is_empty() {
            *boxes = VecDeque::new();
        }
        drop(boxes);
        Some(page.len())
    }

    fn lock(&self) -> MutexGuard<'_, VecDeque<PageBox>> {
        self.boxes.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
