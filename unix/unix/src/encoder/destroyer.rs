//! Destruction of large batches of retired resources on a thread of their own.
//!
//! Releasing the last reference to a Metal buffer or texture costs a call into
//! the kernel. A frame retires a few of them, which the encoder destroys where
//! it finds them retired. A game that lets go of a level's resources at once
//! retires tens of thousands, and the frame that destroyed them all would hold
//! up `Present` for as long as that takes. Such a batch goes to a thread no
//! frame waits for.
//!
//! The encoder decides what has retired and forgets every record keyed by a
//! handle before the handle comes here, so the thread only releases objects,
//! gives their pages back and takes their bytes off the retention total, in
//! that order. A handle that waits here is still a live object, so Metal cannot
//! hand its address out again.
//!
//! Whoever needs the memory back rather than soon ([`Destroyer::finish`])
//! destroys what still waits itself and waits for the batch under way.

use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, atomic::Ordering},
    thread,
};

use mtld3d_core::page_box::PageBox;
use mtld3d_shared::mtl::DestroyKind;
use objc2::rc::autoreleasepool;

use super::{LOG_TARGET, RetainedPages, SharedCounter, destroy_resources_bulk};
use crate::scheduling::ThreadClass;

#[cfg(test)]
mod tests;

/// The most handles of one batch the encoder destroys itself.
///
/// An ordinary frame's drain stays below it and costs that frame what its
/// destroys take, at most about 0.9 ms per batch: on an M5 Max, 128 staging
/// wrappers, the dearest kind, take 0.54 to 0.92 ms. A drain has two batches,
/// the retired objects and the acknowledged vertex and index uploads.
const INLINE_HANDLES: usize = 128;

/// The most handles that wait for the thread or are being destroyed by it.
///
/// Room for two levels of 56000 handles each, 45000 buffers and 5500 textures
/// with a view each. The thread destroys one of them in about 0.1 s. A game that
/// keeps ahead of the thread for longer pays for the rest in its own frames, so
/// what it released cannot pile up.
const WAITING_HANDLES: usize = 128 * 1024;

/// Retired resources to destroy together, and what may go only after them.
#[derive(Default)]
pub struct RetiredBatch {
    pub buffers: Vec<u64>,
    pub textures: Vec<u64>,
    /// Backings under the buffers; their lengths count toward the retention cap until they go.
    pub pages: Vec<RetainedPages>,
    /// Owners of the staging pages under texture upload wrappers.
    pub staging: Vec<Arc<PageBox>>,
}

impl RetiredBatch {
    const fn handles(&self) -> usize {
        self.buffers.len() + self.textures.len()
    }

    /// Destroy the resources, then give their pages back and take the bytes off the total.
    fn destroy(self, retained_bytes_ptr: u64) {
        destroy_resources_bulk(DestroyKind::Buffer, &self.buffers);
        destroy_resources_bulk(DestroyKind::Texture, &self.textures);
        let bytes: usize = self.pages.iter().map(RetainedPages::len).sum();
        drop(self.pages);
        drop(self.staging);
        if bytes != 0 && retained_bytes_ptr != 0 {
            // SAFETY: the address of the device's `Arc<AtomicU64>`, which outlives the encoder
            // thread, and the encoder joins the destroying thread before it ends.
            unsafe { SharedCounter::new(retained_bytes_ptr) }
                .fetch_sub(bytes as u64, Ordering::AcqRel);
        }
    }
}

/// The batches handed over, and how many handles are not destroyed yet.
struct QueueState {
    batches: VecDeque<RetiredBatch>,
    /// Handles in `batches` and in every batch taken out and still being destroyed.
    waiting: usize,
    closed: bool,
}

/// The queue between the encoder and the destroying thread.
struct BatchQueue {
    state: Mutex<QueueState>,
    ready: Condvar,
    idle: Condvar,
}

impl BatchQueue {
    const fn new() -> Self {
        Self {
            state: Mutex::new(QueueState {
                batches: VecDeque::new(),
                waiting: 0,
                closed: false,
            }),
            ready: Condvar::new(),
            idle: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, QueueState> {
        // Nothing panics while holding the lock, and a panic aborts the process anyway.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Queue `batch`, or hand it back when it does not fit under [`WAITING_HANDLES`].
    ///
    /// An empty queue takes a batch of any size, since the bound is there to
    /// stop batches from piling up, not to send a large one back to the frame.
    fn offer(&self, batch: RetiredBatch) -> Result<(), RetiredBatch> {
        let mut state = self.lock();
        let handles = batch.handles();
        if state.waiting != 0 && state.waiting + handles > WAITING_HANDLES {
            return Err(batch);
        }
        state.waiting += handles;
        state.batches.push_back(batch);
        drop(state);
        self.ready.notify_one();
        Ok(())
    }

    /// The oldest batch nothing destroys yet.
    fn take(&self) -> Option<RetiredBatch> {
        self.lock().batches.pop_front()
    }

    /// The next batch for the thread, blocking while there is none; `None` once closed.
    fn next(&self) -> Option<RetiredBatch> {
        let mut state = self.lock();
        loop {
            if let Some(batch) = state.batches.pop_front() {
                return Some(batch);
            }
            if state.closed {
                return None;
            }
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Destroy a batch taken out of the queue, and count its handles off.
    fn destroy(&self, batch: RetiredBatch, retained_bytes_ptr: u64) {
        let handles = batch.handles();
        autoreleasepool(|_| batch.destroy(retained_bytes_ptr));
        let mut state = self.lock();
        state.waiting -= handles;
        let idle = state.waiting == 0;
        drop(state);
        if idle {
            self.idle.notify_all();
        }
    }

    fn wait_until_idle(&self) {
        drop(
            self.idle
                .wait_while(self.lock(), |state| state.waiting != 0)
                .unwrap_or_else(PoisonError::into_inner),
        );
    }

    fn close(&self) {
        self.lock().closed = true;
        self.ready.notify_all();
    }
}

/// Destroys the encoder's retired resources, a large batch on a thread started for the first one.
pub struct Destroyer {
    queue: Arc<BatchQueue>,
    thread: Option<thread::JoinHandle<()>>,
    /// The thread could not be started once; every batch is destroyed inline.
    unavailable: bool,
    /// Address of the device's retained-bytes total, 0 when there is none.
    retained_bytes_ptr: u64,
}

impl Destroyer {
    pub fn new(retained_bytes_ptr: u64) -> Self {
        Self {
            queue: Arc::new(BatchQueue::new()),
            thread: None,
            unavailable: false,
            retained_bytes_ptr,
        }
    }

    /// Destroy `batch`: here when it is small or the thread is too far behind, else on the thread.
    pub fn destroy(&mut self, batch: RetiredBatch) {
        if batch.handles() <= INLINE_HANDLES || !self.start() {
            batch.destroy(self.retained_bytes_ptr);
            return;
        }
        if let Err(batch) = self.queue.offer(batch) {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "encoder: more than {WAITING_HANDLES} retired resources wait for their destroy; \
                 the frame destroys the next {} itself",
                batch.handles()
            );
            batch.destroy(self.retained_bytes_ptr);
        }
    }

    /// Return once everything handed over is destroyed, its pages and bytes included.
    pub fn finish(&self) {
        while let Some(batch) = self.queue.take() {
            self.queue.destroy(batch, self.retained_bytes_ptr);
        }
        self.queue.wait_until_idle();
    }

    /// Finish, then end the thread.
    pub fn shut_down(&mut self) {
        self.finish();
        self.queue.close();
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            log::error!(target: LOG_TARGET, "encoder: the destroying thread panicked");
        }
        self.unavailable = true;
    }

    /// Handles handed over and not destroyed yet.
    pub fn waiting(&self) -> usize {
        self.queue.lock().waiting
    }

    /// Whether the thread runs, starting it at the first call.
    fn start(&mut self) -> bool {
        if self.thread.is_some() || self.unavailable {
            return self.thread.is_some();
        }
        let queue = Arc::clone(&self.queue);
        let retained_bytes_ptr = self.retained_bytes_ptr;
        match crate::scheduling::spawn("mtld3d-destroy", ThreadClass::Work, move || {
            while let Some(batch) = queue.next() {
                queue.destroy(batch, retained_bytes_ptr);
            }
        }) {
            Ok(thread) => self.thread = Some(thread),
            Err(error) => {
                self.unavailable = true;
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "encoder: starting the destroying thread failed, frames destroy every \
                     retired resource themselves: {error}"
                );
            }
        }
        self.thread.is_some()
    }
}

impl Drop for Destroyer {
    fn drop(&mut self) {
        self.shut_down();
    }
}
