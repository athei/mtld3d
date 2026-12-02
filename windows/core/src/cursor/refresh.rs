//! Coalescing the cursor a device asks its view for into refreshes the main thread runs.
//!
//! The native build shows the cursor from the main thread, which the API
//! thread does not wait for. Each request is recorded here, and the caller
//! queues a main-thread refresh only when this says so: at most one is
//! pending, and the pending one reads whatever was asked last. A request that
//! arrives after a refresh took its copy queues the next one, so no change is
//! lost.

/// The cursor a device asks its view to show; `T` is the bitmap.
#[derive(Clone)]
pub enum CursorRequest<T> {
    /// Nothing asked yet: the host's cursor stays.
    Unset,
    /// The cursor is hidden: a blank cursor over the view.
    Blank,
    /// The bitmap cached under `hash`, the content hash with the scale folded in.
    Image { hash: u64, bitmap: T },
}

impl<T> CursorRequest<T> {
    /// Whether `other` asks for the cursor this one does; bitmaps compare by hash.
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Unset, Self::Unset) | (Self::Blank, Self::Blank) => true,
            (Self::Image { hash: a, .. }, Self::Image { hash: b, .. }) => a == b,
            _ => false,
        }
    }
}

/// The last request, whether a view takes it, and whether a refresh is pending.
pub struct CursorRefresh<T> {
    request: CursorRequest<T>,
    /// The main thread has a view to show the request on.
    attached: bool,
    /// A refresh is queued and has not yet taken the request.
    queued: bool,
}

impl<T: Clone> CursorRefresh<T> {
    /// Nothing asked, no view, nothing queued.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            request: CursorRequest::Unset,
            attached: false,
            queued: false,
        }
    }

    /// Record `request`; `true` when the caller has to queue a refresh for it.
    ///
    /// An unchanged request asks nothing. While no view takes it, or a
    /// refresh is pending that has not taken it yet, nothing more is queued:
    /// the attach, or that refresh, reads it.
    pub fn want(&mut self, request: CursorRequest<T>) -> bool {
        if self.request.same(&request) {
            return false;
        }
        self.request = request;
        self.queue()
    }

    /// Ask for a refresh of an unchanged request; `true` when the caller has to queue it.
    ///
    /// For a change the request does not show, such as the window's backing
    /// scale, which sizes the cursor in points.
    pub const fn nudge(&mut self) -> bool {
        self.queue()
    }

    /// The request for a refresh about to show it.
    ///
    /// Clears the pending mark, so the next change queues the next refresh.
    pub fn take(&mut self) -> CursorRequest<T> {
        self.queued = false;
        self.request.clone()
    }

    /// Whether the main thread has a view to show the request on.
    #[must_use]
    pub const fn attached(&self) -> bool {
        self.attached
    }

    /// Record whether the main thread has a view to show the request on.
    pub const fn set_attached(&mut self, attached: bool) {
        self.attached = attached;
    }

    /// Mark a refresh pending; `true` when one has to be queued for it.
    const fn queue(&mut self) -> bool {
        if !self.attached || self.queued {
            return false;
        }
        self.queued = true;
        true
    }
}

impl<T: Clone> Default for CursorRefresh<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
