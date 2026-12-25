//! Pages that small dynamic index buffers share while the GPU reads them in place.
//!
//! The GPU reads a `Direct` buffer's `Lock` memory through a no-copy `MTLBuffer`, which takes whole
//! 16 KiB pages. A program with thousands of index buffers below 1 KB pays that for each. Here one
//! page serves many: it is cut into equal slots, a buffer's backing is one slot
//! (a [`PageBox`] of its own kind), and one `MTLBuffer` covers the page. A draw binds that with the
//! slot's offset added to its own.
//!
//! Only index buffers share. A draw's index bytes are known exactly when it is recorded, so one
//! that reads past its buffer can be told apart and gets whole pages first. What a draw reads of a
//! vertex buffer depends on its indices.
//!
//! - Pages come from the heap packed backings lie in, never from the global allocator, whose blocks
//!   are this library's objects: a program that writes past its buffer must not reach them. Without
//!   that heap nothing is shared.
//! - A slot the program gave up, by `Release` or by a rename, waits until the GPU has retired the
//!   last submission that read it. Only then does it serve another buffer.
//! - A page leaves when all its slots are free. One empty page of each slot size stays, so a
//!   program that creates and releases a buffer per frame does not make an `MTLBuffer` for each.
//! - A slot owns its page. A buffer the application holds past its device's end keeps its memory.
//!
//! A slot has [`PACKED_SLACK`] bytes or more behind the buffer's end, zeroed when it is handed out.
//! [`PageBox::slack_is_clean`] tells whether the program wrote there. Once it did, nothing more is
//! shared: such a program does it again, and the next buffer's neighbour would pay for it.

use core::{
    alloc::GlobalAlloc,
    ptr::NonNull,
    sync::atomic::{AtomicU64, Ordering},
};
use std::{
    collections::{BTreeSet, VecDeque},
    sync::Arc,
};

use crate::{
    ids::BufferId,
    page_box::{PACKED_ALIGN, PACKED_SLACK, PAGE_SIZE, PageBox, PageSource},
};

/// The smallest slot, 64 to a page: one bit each in [`SharedPage::used`].
const SMALLEST_SLOT: usize = 256;

/// The largest slot. A buffer that does not fit in one with its slack has pages of its own.
const LARGEST_SLOT: usize = 4096;

/// The slot sizes: the powers of two from the smallest to the largest.
const SIZES: usize = (LARGEST_SLOT / SMALLEST_SLOT).trailing_zeros() as usize + 1;

const _: () = assert!(SMALLEST_SLOT.is_multiple_of(PACKED_ALIGN));
const _: () = assert!(PAGE_SIZE / SMALLEST_SLOT <= u64::BITS as usize);

/// One page and which of its slots hold a buffer or wait for the GPU.
pub struct SharedPage {
    pages: PageBox,
    /// The identity of the page's `MTLBuffer` in the encoder's cache.
    id: BufferId,
    /// Its slot size, as a place in [`SharedPages::sizes`].
    size: usize,
    /// Its place in [`SlotSize::pages`].
    place: usize,
    /// One bit for each slot in use.
    used: AtomicU64,
}

/// A backing's hold on its slot; the slot is free once this drops.
pub struct PageSlot {
    page: Arc<SharedPage>,
    /// The number of the slot's bit in [`SharedPage::used`].
    ///
    /// Not the bit itself, whose alignment would grow every [`PageBox`].
    slot: u8,
}

impl PageSlot {
    /// The identity of the `MTLBuffer` over the slot's page.
    #[must_use]
    pub fn page_id(&self) -> BufferId {
        self.page.id
    }

    /// Whether the slot's page came from `source`.
    #[must_use]
    pub fn is_from(&self, source: PageSource) -> bool {
        self.page.pages.is_from(source)
    }
}

impl Drop for PageSlot {
    fn drop(&mut self) {
        let bit = 1 << self.slot;
        self.page.used.fetch_and(!bit, Ordering::Release);
    }
}

/// The pages of one slot size.
#[derive(Default)]
struct SlotSize {
    /// Every page, at the place it names; `None` where one left.
    pages: Vec<Option<Arc<SharedPage>>>,
    /// The places `pages` has free.
    vacant: Vec<usize>,
    /// The places of the pages with a free slot. The lowest serves next, so that others run empty.
    open: BTreeSet<usize>,
    /// The page kept although no slot of it is in use.
    empty: Option<usize>,
}

/// A page the encoder has to know: what its `MTLBuffer` wraps, and under which identity.
pub struct NewPage {
    pub id: BufferId,
    pub address: usize,
    pub generation: u64,
}

/// A device's shared pages and the slots that wait for the GPU.
pub struct SharedPages {
    /// Where the pages come from; `None` shares nothing.
    heap: Option<&'static (dyn GlobalAlloc + Sync)>,
    sizes: [SlotSize; SIZES],
    /// Slots given up, each with the last submission that read it.
    ///
    /// In the order they were given up. One behind another with a later submission waits for that
    /// one too, which costs it a few frames at most.
    waiting: VecDeque<(PageBox, u64)>,
    waiting_bytes: u64,
    /// Whether the program wrote past a buffer's end, which ends the sharing.
    overrun_seen: bool,
}

impl SharedPages {
    /// No pages yet; they will come from `heap`.
    #[must_use]
    pub fn new(heap: Option<&'static (dyn GlobalAlloc + Sync)>) -> Self {
        Self {
            heap,
            sizes: core::array::from_fn(|_| SlotSize::default()),
            waiting: VecDeque::new(),
            waiting_bytes: 0,
            overrun_seen: false,
        }
    }

    /// Whether a buffer of `logical_len` bytes gets a slot; none does after [`Self::note_overrun`].
    #[must_use]
    pub const fn serves(&self, logical_len: usize) -> bool {
        self.heap.is_some() && !self.overrun_seen && slot_size(logical_len).is_some()
    }

    /// A free slot for a buffer of `logical_len` bytes, `None` when every page is full.
    ///
    /// Its contents are the last owner's, its slack is zeroed.
    pub fn take(&mut self, logical_len: usize) -> Option<PageBox> {
        let size = slot_size(logical_len)?;
        let slot_len = SMALLEST_SLOT << size;
        let pages = &mut self.sizes[size];
        let place = *pages.open.first()?;
        let page = Arc::clone(pages.pages[place].as_ref()?);
        let slot = u8::try_from(page.used.load(Ordering::Acquire).trailing_ones()).ok()?;
        let bit = 1 << slot;
        if page.used.fetch_or(bit, Ordering::Relaxed) | bit == all_slots(slot_len) {
            pages.open.remove(&place);
        }
        if pages.empty == Some(place) {
            pages.empty = None;
        }
        // SAFETY: a bit below the page's slot count, so the slot lies inside the page.
        let ptr = unsafe { page.pages.as_ptr().add(usize::from(slot) * slot_len) };
        let ptr = NonNull::new(ptr.cast_mut())?;
        let len = (logical_len + PACKED_SLACK).next_multiple_of(PACKED_ALIGN);
        let generation = page.pages.generation();
        let slot = PageSlot { page, slot };
        // SAFETY: `len` fits the slot by `slot_size`, the bit taken above makes this its only
        // user, and `PageSlot` keeps the page.
        Some(unsafe { PageBox::from_slot(ptr, len, logical_len, generation, slot) })
    }

    /// Add an empty page for buffers of `logical_len` bytes; `None` when they do not share one.
    ///
    /// `None` as well when the heap has no memory. `parked` is a page the caller has at hand; one
    /// of another allocator is dropped, and the heap gives a page instead.
    pub fn add_page(&mut self, logical_len: usize, parked: Option<PageBox>) -> Option<NewPage> {
        let size = slot_size(logical_len)?;
        let source = PageSource::Heap(self.heap?);
        let page = parked
            .filter(|page| page.len() == PAGE_SIZE && page.is_from(source))
            .or_else(|| PageBox::try_new_uninit_in(source, PAGE_SIZE))?;
        let sizes = &mut self.sizes[size];
        let place = sizes.vacant.pop().unwrap_or_else(|| {
            sizes.pages.push(None);
            sizes.pages.len() - 1
        });
        let new = NewPage {
            id: BufferId::new_unique(),
            address: page.as_ptr() as usize,
            generation: page.generation(),
        };
        sizes.pages[place] = Some(Arc::new(SharedPage {
            pages: page,
            id: new.id,
            size,
            place,
            used: AtomicU64::new(0),
        }));
        sizes.open.insert(place);
        Some(new)
    }

    /// Give up `slot`, which submission `last_submit_seq` read last, with `retired` the last done.
    ///
    /// `retain` receives each page this empties, for its `MTLBuffer` to be destroyed first.
    pub fn release(
        &mut self,
        slot: PageBox,
        last_submit_seq: u64,
        retired: u64,
        retain: impl FnOnce(BufferId, PageBox),
    ) {
        if last_submit_seq > retired {
            self.waiting_bytes += slot.len() as u64;
            self.waiting.push_back((slot, last_submit_seq));
        } else if let Some((id, page)) = self.free(slot) {
            retain(id, page);
        }
    }

    /// Free the waiting slots the GPU has finished with, `retired` being its last submission done.
    ///
    /// `retain` as for [`Self::release`].
    pub fn reclaim(&mut self, retired: u64, mut retain: impl FnMut(BufferId, PageBox)) {
        while self.waiting.front().is_some_and(|(_, seq)| *seq <= retired) {
            let Some((slot, _)) = self.waiting.pop_front() else {
                return;
            };
            self.waiting_bytes -= slot.len() as u64;
            if let Some((id, page)) = self.free(slot) {
                retain(id, page);
            }
        }
    }

    /// Bytes of the slots that wait for the GPU.
    #[must_use]
    pub const fn waiting_bytes(&self) -> u64 {
        self.waiting_bytes
    }

    /// Hand out no more slots, since the program wrote past a buffer's end; `true` the first time.
    ///
    /// The slots in use stay until their buffers give them up.
    pub const fn note_overrun(&mut self) -> bool {
        !core::mem::replace(&mut self.overrun_seen, true)
    }

    /// Free `slot`, and hand out its page when that was the last one and another page is empty.
    fn free(&mut self, slot: PageBox) -> Option<(BufferId, PageBox)> {
        let page = Arc::clone(&slot.slot()?.page);
        drop(slot);
        let sizes = &mut self.sizes[page.size];
        sizes.open.insert(page.place);
        if page.used.load(Ordering::Acquire) != 0 {
            return None;
        }
        if sizes.empty.is_none() {
            sizes.empty = Some(page.place);
            return None;
        }
        sizes.open.remove(&page.place);
        sizes.vacant.push(page.place);
        sizes.pages[page.place] = None;
        let Some(page) = Arc::into_inner(page) else {
            mtld3d_shared::log_once_warn!(target: crate::LOG_TARGET,
                "shared pages: a page without a used slot still has an owner");
            return None;
        };
        Some((page.id, page.pages))
    }
}

/// The place of the slot size for a buffer of `logical_len` bytes and its slack, if one fits.
const fn slot_size(logical_len: usize) -> Option<usize> {
    if logical_len > LARGEST_SLOT - PACKED_SLACK {
        return None;
    }
    let slots = (logical_len + PACKED_SLACK).div_ceil(SMALLEST_SLOT);
    Some(slots.next_power_of_two().trailing_zeros() as usize)
}

/// [`SharedPage::used`] of a full page with slots of `slot_len` bytes.
const fn all_slots(slot_len: usize) -> u64 {
    u64::MAX >> (u64::BITS as usize - PAGE_SIZE / slot_len)
}

#[cfg(test)]
mod tests;
