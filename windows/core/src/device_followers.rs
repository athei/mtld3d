//! How many objects the application holds that read a device's memory, and who frees it.
//!
//! An application can release a device to zero over the references its objects
//! hold. The device's memory then stays until the last of those objects goes,
//! and either side can be the one that frees it. The count and the end of the
//! device live in one atomic word, so exactly one of them does, also on a
//! device created without `D3DCREATE_MULTITHREADED`, which has no lock.

use std::sync::atomic::{AtomicU32, Ordering};

/// The device has ended, and its memory is left to its followers.
const ENDED: u32 = 1 << 31;

/// The device's memory is the caller's to free, or freed.
const GONE: u32 = 1 << 30;

/// The followers of one device.
pub struct DeviceFollowers(AtomicU32);

/// What giving up one follower left.
#[derive(Debug, PartialEq, Eq)]
pub enum Unfollowed {
    /// The device lives, or others still follow it.
    Kept,
    /// The last follower of an ended device: the caller frees the device's memory.
    Last,
    /// Nothing was counted, so an object gave up what it never took.
    Unmatched,
}

impl DeviceFollowers {
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    /// Count one more follower.
    pub fn follow(&self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }

    /// Give up one follower.
    pub fn unfollow(&self) -> Unfollowed {
        self.0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                match word & !(ENDED | GONE) {
                    0 => None,
                    1 if word & ENDED != 0 => Some(GONE),
                    _ => Some(word - 1),
                }
            })
            .map_or(Unfollowed::Unmatched, |before| {
                if before == ENDED | 1 {
                    Unfollowed::Last
                } else {
                    Unfollowed::Kept
                }
            })
    }

    /// End the device, once, and return how many follow it.
    ///
    /// 0 leaves the device's memory to the caller; otherwise the
    /// [`Self::unfollow`] that answers [`Unfollowed::Last`] frees it.
    pub fn end(&self) -> u32 {
        let before = self
            .0
            .update(Ordering::AcqRel, Ordering::Acquire, |word| match word {
                0 => GONE,
                held => held | ENDED,
            });
        before & !(ENDED | GONE)
    }
}

impl Default for DeviceFollowers {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
