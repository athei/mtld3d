//! A VB/IB's open `Lock`s, and the backings a rename replaced under them.
//!
//! D3D9 counts the `Lock`s of a buffer, and every pointer one hands out stays
//! valid until the `Unlock` that ends the last of them. A `Direct` buffer's
//! `Lock` may rename its backing (`crate::buffer_rename::plan_lock`) while an
//! earlier `Lock` of the same buffer is still open, and the earlier pointer
//! keeps addressing the backing the rename replaced. Retention frees a
//! replaced backing once the GPU has retired the last draw that read it,
//! which can come before that `Unlock`, so a backing an open pointer still
//! addresses stays out of retention until no lock is left.
//!
//! [`OpenLocks`] holds the count and those backings. A rename with no lock
//! open hands its old backing to retention at once; one with a lock open
//! keeps it with the submit seq it had at the rename. The `Unlock` that brings
//! the count to zero, or the buffer's release while locked, hands every kept
//! backing to retention with its own seq. A kept backing is not in the
//! retention queue, so it does not count toward `memory.vbibRetentionCapMB`
//! until it is handed on; the address-space watch counts it under
//! [`PageHolder::OpenLock`] meanwhile. Nothing bounds how many are kept and
//! nothing waits for the GPU: a title that never balances its `Lock`s keeps
//! one backing per rename.
//!
//! Retention itself stays in `d3d9`. Every method that may hand a backing on
//! takes the hand-off as a closure, `retain(page_box, last_submit_seq)`.

use crate::{
    held_pages::{HeldPages, PageHolder},
    page_box::PageBox,
};

/// What an `Unlock` ended.
#[derive(Debug, PartialEq, Eq)]
pub enum LockEnd {
    /// No lock was open; the `Unlock` has nothing to end.
    Unbalanced,
    /// Another lock is still open, so the writes are not published yet.
    StillOpen,
    /// The last lock ended; every kept backing has been handed to retention.
    Closed,
}

/// The open-lock count of one VB/IB and the backings renamed out from under it.
#[derive(Default)]
pub struct OpenLocks {
    /// Number of `Lock`s not yet ended by an `Unlock`.
    count: u32,
    /// Backings a rename replaced while a lock was open, with their submit seqs.
    kept: Vec<(HeldPages, u64)>,
}

impl OpenLocks {
    /// Whether a `Lock` of the buffer has not yet been ended by its `Unlock`.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        self.count != 0
    }

    /// Count a `Lock` that handed out a pointer.
    pub const fn begin(&mut self) {
        self.count = self.count.saturating_add(1);
    }

    /// Count an `Unlock`, handing every kept backing to `retain` when it ends the last lock.
    pub fn end(&mut self, retain: impl FnMut(PageBox, u64)) -> LockEnd {
        if self.count == 0 {
            return LockEnd::Unbalanced;
        }
        self.count -= 1;
        if self.count != 0 {
            return LockEnd::StillOpen;
        }
        self.release(retain);
        LockEnd::Closed
    }

    /// Settle the backing a rename just replaced.
    ///
    /// `last_submit_seq` is the seq of the last draw that read `page_box`.
    /// With no lock open it goes to `retain` now; otherwise it is kept, charged
    /// to [`PageHolder::OpenLock`], until the last lock ends.
    pub fn retire_replaced(
        &mut self,
        page_box: PageBox,
        last_submit_seq: u64,
        retain: impl FnOnce(PageBox, u64),
    ) {
        if self.is_open() {
            self.kept.push((
                HeldPages::new(page_box, PageHolder::OpenLock),
                last_submit_seq,
            ));
        } else {
            retain(page_box, last_submit_seq);
        }
    }

    /// Hand every kept backing to `retain`, as the buffer's release does whatever the count.
    ///
    /// Every `Unlock` comes here, and almost none finds a backing kept.
    #[inline]
    pub fn release(&mut self, retain: impl FnMut(PageBox, u64)) {
        if !self.kept.is_empty() {
            self.drain_kept(retain);
        }
    }

    #[cold]
    #[inline(never)]
    fn drain_kept(&mut self, mut retain: impl FnMut(PageBox, u64)) {
        for (held, last_submit_seq) in self.kept.drain(..) {
            retain(held.into_page(), last_submit_seq);
        }
    }
}

#[cfg(test)]
mod tests;
