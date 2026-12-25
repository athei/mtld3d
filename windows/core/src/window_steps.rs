//! The window changes a device is in the middle of, and an end that waits for them.
//!
//! Changing the display mode or moving the window sends the application window
//! messages, and a handler may release the device to zero in one of them. The
//! code that made the change still uses the device then, so the last of these
//! steps to finish ends the device in place of that `Release`. The steps
//! nest, when a handler calls `Reset` again, and overlap, when the window's
//! thread repairs a fullscreen window without the device's lock. Their count
//! and the owed end share one atomic word, so exactly one side ends the
//! device.

use std::sync::atomic::{AtomicU32, Ordering};

/// The device was released to zero during a step, and the last step ends it.
const END_OWED: u32 = 1 << 31;

/// The steps one device is in.
pub struct WindowSteps(AtomicU32);

impl WindowSteps {
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    /// Begin a step. [`Self::leave`] ends it.
    pub fn enter(&self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }

    /// Finish a step; true when the caller has to end the device now.
    #[must_use]
    pub fn leave(&self) -> bool {
        let before = self
            .0
            .update(Ordering::AcqRel, Ordering::Acquire, |word| match word {
                word if word == END_OWED | 1 => 0,
                word => word - 1,
            });
        before == END_OWED | 1
    }

    /// Leave the end of the device to the step it is in; false when it is in none.
    #[must_use]
    pub fn defer_end(&self) -> bool {
        self.0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                (word != 0).then_some(word | END_OWED)
            })
            .is_ok()
    }
}

impl Default for WindowSteps {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
