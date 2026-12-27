//! The window changes a device is in the middle of, and an end that waits for them.
//!
//! Changing the display mode or moving the window sends the application window
//! messages, and a handler may release the device to zero in one of them. The
//! code that made the change still uses the device then, so the last of these
//! steps to finish ends the device in place of that `Release`. The steps
//! nest, when a handler calls `Reset` again, and overlap, when the window's
//! thread repairs a fullscreen window without the device's lock. Their count
//! and the release share one atomic word, which every side changes rather
//! than only reads. So a step and a release on two threads cannot miss each
//! other, and exactly one side ends the device.
//!
//! A handler may also release the device while managed textures still hold it.
//! Such a device gives its window and the display mode back, and that waits
//! for the last step too, which would otherwise go on to change the window it
//! has just given back.

use std::sync::atomic::{AtomicU32, Ordering};

/// The device was released to zero: no step begins any more, and the last one running ends it.
const RELEASED: u32 = 1 << 31;

/// The last step running gives the window back.
const GIVE_BACK: u32 = 1 << 30;

/// The bits that count the running steps.
const RUNNING: u32 = GIVE_BACK - 1;

/// What is left to do for the caller that finished a step.
#[derive(Debug, PartialEq, Eq)]
pub enum StepEnd {
    /// Nothing, and the device was not released.
    Live,
    /// Nothing: the device was released, and a step still running ends it.
    EndsLater,
    /// End the device.
    End,
    /// Give the window back, then finish again: the step goes on meanwhile.
    GiveBack,
}

/// The steps one device is in.
pub struct WindowSteps(AtomicU32);

impl WindowSteps {
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    /// Begin a step, which [`Self::leave`] finishes; false, and no step, on a released device.
    #[must_use]
    pub fn enter(&self) -> bool {
        self.0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                (word & RELEASED == 0).then_some(word + 1)
            })
            .is_ok()
    }

    /// Finish a step, and say what the caller has to do now.
    #[must_use]
    pub fn leave(&self) -> StepEnd {
        let finish = |word: u32| {
            let last = word & RUNNING == 1;
            match (word & RELEASED != 0, last) {
                (true, true) => (word - 1, StepEnd::End),
                (true, false) => (word - 1, StepEnd::EndsLater),
                (false, true) if word & GIVE_BACK != 0 => (word - GIVE_BACK, StepEnd::GiveBack),
                (false, _) => (word - 1, StepEnd::Live),
            }
        };
        let mut word = self.0.load(Ordering::Acquire);
        loop {
            let (next, end) = finish(word);
            match self
                .0
                .compare_exchange_weak(word, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return end,
                Err(seen) => word = seen,
            }
        }
    }

    /// Have the last step running give the window back; for a caller in a step.
    pub fn ask_give_back(&self) {
        self.0.fetch_or(GIVE_BACK, Ordering::AcqRel);
    }

    /// Note the release to zero; false when no step is running and the caller ends the device.
    #[must_use]
    pub fn defer_end(&self) -> bool {
        self.0.fetch_or(RELEASED, Ordering::AcqRel) & RUNNING != 0
    }

    /// Whether [`Self::defer_end`] ran.
    ///
    /// One 32-bit load, for the check every timed entry point makes.
    #[must_use]
    pub fn is_released(&self) -> bool {
        self.0.load(Ordering::Acquire) & RELEASED != 0
    }
}

impl Default for WindowSteps {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
