//! A device's reference count, with the references its managed textures hold counted apart.
//!
//! Every D3D9 resource holds one reference on its device. A `D3DPOOL_MANAGED`
//! texture can move to another device while the application goes on, and the
//! move runs under the adopting device's API lock alone: waiting there for
//! the lock of the device it leaves would let two devices that trade textures
//! in opposite directions deadlock. So both counts live in one atomic word,
//! and a move gives the reference back without the other lock whenever nothing
//! on the device it leaves has to follow from it.

use std::sync::atomic::{AtomicU64, Ordering};

/// Whose reference is taken or given back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefHolder {
    /// The application, the D3D8 frontend, or a child other than a managed texture.
    Other,
    /// A `D3DPOOL_MANAGED` texture.
    ManagedTexture,
}

/// Both counts as one read of the word saw them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefCounts {
    /// Every reference, the managed textures' included.
    pub total: u32,
    /// The references managed textures hold.
    pub managed: u32,
}

impl RefCounts {
    /// Whether managed textures hold the device and no application does.
    ///
    /// `hidden` is how many references the D3D8 frontend holds for itself; 0
    /// for a D3D9 device.
    #[must_use]
    pub const fn held_by_textures_only(self, hidden: u32) -> bool {
        self.managed != 0 && self.total == self.managed + hidden
    }

    /// The counts in `word`: the total in its low half, the managed textures' in its high half.
    fn from_word(word: u64) -> Self {
        let half = |bits: u64| u32::try_from(bits).expect("half of a 64-bit word");
        Self {
            total: half(word & u64::from(u32::MAX)),
            managed: half(word >> 32),
        }
    }

    fn word(self) -> u64 {
        u64::from(self.managed) << 32 | u64::from(self.total)
    }

    /// The counts after `holder` took one more reference.
    const fn plus(self, holder: RefHolder) -> Self {
        Self {
            total: self.total + 1,
            managed: match holder {
                RefHolder::Other => self.managed,
                RefHolder::ManagedTexture => self.managed + 1,
            },
        }
    }

    /// The counts after `holder` gave one back; `None` once none is left.
    const fn minus(self, holder: RefHolder) -> Option<Self> {
        let Some(total) = self.total.checked_sub(1) else {
            return None;
        };
        Some(Self {
            total,
            managed: match holder {
                RefHolder::Other => self.managed,
                RefHolder::ManagedTexture => self.managed.saturating_sub(1),
            },
        })
    }
}

/// The reference count of one device.
pub struct DeviceRefs(AtomicU64);

impl DeviceRefs {
    /// The count of a new device, whose one reference is the application's.
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicU64::new(1))
    }

    #[must_use]
    pub fn counts(&self) -> RefCounts {
        RefCounts::from_word(self.0.load(Ordering::Acquire))
    }

    /// Take a reference, and return the count with it.
    ///
    /// 0, with nothing changed, on a device that has ended: a count that rose
    /// from zero would end it a second time.
    pub fn take(&self, holder: RefHolder) -> u32 {
        self.0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                let counts = RefCounts::from_word(word);
                (counts.total != 0).then(|| counts.plus(holder).word())
            })
            .map_or(0, |before| RefCounts::from_word(before).total + 1)
    }

    /// Give a reference back, and return what is left.
    ///
    /// `None`, with nothing changed, when none was left to give back: D3D9
    /// tolerates a `Release` past zero.
    pub fn give_back(&self, holder: RefHolder) -> Option<RefCounts> {
        self.0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                RefCounts::from_word(word)
                    .minus(holder)
                    .map(RefCounts::word)
            })
            .ok()
            .and_then(|before| RefCounts::from_word(before).minus(holder))
    }

    /// Give back a managed texture's reference if someone besides the D3D8 frontend holds more.
    ///
    /// For a texture that moved to another device, without this device's
    /// lock. False, with nothing changed, when it is the last reference but
    /// for the `hidden` ones of the frontend: the device ends with it, which
    /// takes its lock.
    pub fn give_back_unless_last(&self, hidden: u32) -> bool {
        self.0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                RefCounts::from_word(word)
                    .minus(RefHolder::ManagedTexture)
                    .filter(|left| left.total > hidden)
                    .map(RefCounts::word)
            })
            .is_ok()
    }
}

impl Default for DeviceRefs {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
