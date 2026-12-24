//! When a slot of a shared page serves again, when its page leaves, and what a slot promises.

use std::{
    alloc::{Layout, System},
    sync::atomic::AtomicUsize,
};

use super::*;

/// The system's heap, counting what is allocated from it now.
#[derive(Default)]
struct CountedHeap {
    live: AtomicUsize,
}

// SAFETY: every block is the system allocator's, passed through unchanged.
unsafe impl GlobalAlloc for CountedHeap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.live.fetch_add(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller's contract is the system allocator's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.live.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: the block came from `alloc` above with this layout.
        unsafe { System.dealloc(ptr, layout) };
    }
}

/// Shared pages from a heap of their own, and that heap.
fn shared() -> (SharedPages, &'static CountedHeap) {
    let heap: &'static CountedHeap = Box::leak(Box::default());
    (SharedPages::new(Some(heap)), heap)
}

/// A slot for `len` bytes, on a new page when the others are full.
fn slot(pages: &mut SharedPages, len: usize) -> PageBox {
    if let Some(slot) = pages.take(len) {
        return slot;
    }
    assert!(pages.add_page(len, None).is_some(), "the heap has memory");
    pages.take(len).expect("a new page has a free slot")
}

/// As many slots for `len` bytes as fill `count` pages with `per_page` each.
fn filled(pages: &mut SharedPages, len: usize, per_page: usize, count: usize) -> Vec<PageBox> {
    (0..per_page * count).map(|_| slot(pages, len)).collect()
}

/// The identity of the page `slot` lies in.
fn page_of(slot: &PageBox) -> BufferId {
    slot.slot().expect("a slot of a shared page").page_id()
}

/// Give up `slot` with the GPU at `retired`, expecting its page to stay.
fn release(pages: &mut SharedPages, slot: PageBox, last_submit_seq: u64, retired: u64) {
    pages.release(slot, last_submit_seq, retired, |id, _| {
        panic!("page {id:x} left");
    });
}

#[test]
fn the_slots_of_a_page_are_aligned_and_apart() {
    let (mut pages, heap) = shared();
    let mut slots = filled(&mut pages, 180, 64, 1);
    assert_eq!(heap.live.load(Ordering::Relaxed), PAGE_SIZE);
    for (value, slot) in (0u8..).zip(&mut slots) {
        assert!((slot.as_ptr() as usize).is_multiple_of(SMALLEST_SLOT));
        assert!(!slot.is_paged(), "a slot is no page for Metal or a lease");
        slot.as_mut_slice().fill(value);
    }
    let page = page_of(&slots[0]);
    let base = slots[0].as_ptr() as usize & !(PAGE_SIZE - 1);
    for (value, slot) in (0u8..).zip(&slots) {
        assert_eq!(page_of(slot), page);
        assert_eq!(slot.as_ptr() as usize & !(PAGE_SIZE - 1), base);
        assert_eq!(slot.generation(), slots[0].generation());
        assert!(slot.as_slice().iter().all(|&byte| byte == value));
    }
    assert!(pages.take(180).is_none(), "the page is full");
}

#[test]
fn a_buffer_shares_while_it_fits_the_largest_slot_with_its_slack() {
    let (pages, _) = shared();
    for len in [1, 180, SMALLEST_SLOT, LARGEST_SLOT - PACKED_SLACK] {
        assert!(pages.serves(len), "{len}");
    }
    for len in [LARGEST_SLOT - PACKED_SLACK + 1, PAGE_SIZE, usize::MAX] {
        assert!(!pages.serves(len), "{len}");
    }
}

#[test]
fn a_slot_holds_the_buffer_and_its_slack() {
    let (mut pages, _) = shared();
    for len in 1..=LARGEST_SLOT - PACKED_SLACK {
        let slot_len = SMALLEST_SLOT << slot_size(len).expect("it shares");
        let slot = slot(&mut pages, len);
        assert_eq!(slot.logical_len(), len);
        assert!(slot.len() >= len + PACKED_SLACK, "{len}");
        assert!(slot.len() <= slot_len, "{len}");
        release(&mut pages, slot, 0, 0);
    }
}

#[test]
fn nothing_shares_without_a_heap_of_its_own() {
    let mut pages = SharedPages::new(None);
    assert!(!pages.serves(180));
    assert!(pages.add_page(180, None).is_none());
    assert!(pages.take(180).is_none());
}

#[test]
fn a_slot_serves_again_only_after_the_last_submission_that_read_it() {
    let (mut pages, _) = shared();
    let mut slots = filled(&mut pages, 180, 64, 1);
    let given_up = slots.swap_remove(9);
    let address = given_up.as_ptr();
    let bytes = given_up.len() as u64;
    release(&mut pages, given_up, 7, 6);
    assert_eq!(pages.waiting_bytes(), bytes);

    pages.reclaim(6, |_, _| panic!("its page is in use"));
    assert!(pages.take(180).is_none(), "submission 7 still reads it");

    pages.reclaim(7, |_, _| panic!("its page is in use"));
    assert_eq!(pages.waiting_bytes(), 0);
    let again = pages.take(180).expect("free now");
    assert_eq!(again.as_ptr(), address);
}

#[test]
fn a_slot_no_queued_draw_reads_serves_again_at_once() {
    let (mut pages, _) = shared();
    let mut slots = filled(&mut pages, 180, 64, 1);
    let given_up = slots.swap_remove(9);
    let address = given_up.as_ptr();
    release(&mut pages, given_up, 7, 7);
    assert_eq!(pages.waiting_bytes(), 0);
    assert_eq!(pages.take(180).expect("free").as_ptr(), address);
}

#[test]
fn a_page_leaves_when_the_gpu_is_done_with_every_slot_and_another_is_empty() {
    let (mut pages, heap) = shared();
    let slots = filled(&mut pages, 3_000, 4, 2);
    let (first, second) = (page_of(&slots[0]), page_of(&slots[4]));
    assert_ne!(first, second);
    for (seq, slot) in (1..).zip(slots) {
        release(&mut pages, slot, seq, 0);
    }
    let mut left = Vec::new();
    pages.reclaim(7, |id, page| left.push((id, page)));
    assert!(
        left.is_empty(),
        "the first page stays as the empty one, the second has a slot submission 8 reads"
    );
    pages.reclaim(8, |id, page| left.push((id, page)));
    let [(id, page)] = &left[..] else {
        panic!("{} pages left", left.len());
    };
    assert_eq!(*id, second);
    assert!(page.is_paged());
    drop(left);
    assert_eq!(heap.live.load(Ordering::Relaxed), PAGE_SIZE);

    let next = pages.take(3_000).expect("the empty page serves");
    assert_eq!(page_of(&next), first);
}

#[test]
fn a_page_in_place_of_one_that_left_has_an_identity_of_its_own() {
    let (mut pages, _) = shared();
    let slots = filled(&mut pages, 3_000, 4, 2);
    let known = [page_of(&slots[0]), page_of(&slots[4])];
    let mut left = 0;
    for slot in slots {
        pages.release(slot, 0, 0, |_, _| left += 1);
    }
    assert_eq!(left, 1);
    let slots = filled(&mut pages, 3_000, 4, 2);
    assert_eq!(page_of(&slots[0]), known[0]);
    assert!(!known.contains(&page_of(&slots[4])));
}

#[test]
fn new_buffers_fill_the_first_page_with_room() {
    let (mut pages, _) = shared();
    let mut slots = filled(&mut pages, 3_000, 4, 3);
    let first = page_of(&slots[0]);
    let third = slots.swap_remove(9);
    release(&mut pages, third, 0, 0);
    let from_first = slots.swap_remove(2);
    release(&mut pages, from_first, 0, 0);
    assert_eq!(page_of(&slot(&mut pages, 3_000)), first);
}

#[test]
fn a_held_slot_keeps_its_page_past_the_end_of_the_device() {
    let (mut pages, heap) = shared();
    let mut held = slot(&mut pages, 180);
    let waiting = slot(&mut pages, 3_000);
    release(&mut pages, waiting, 7, 0);
    drop(pages);
    assert_eq!(
        heap.live.load(Ordering::Relaxed),
        PAGE_SIZE,
        "the held slot's page alone"
    );
    held.as_mut_slice().fill(3);
    assert!(held.as_slice().iter().all(|&byte| byte == 3));
    drop(held);
    assert_eq!(heap.live.load(Ordering::Relaxed), 0);
}

#[test]
fn a_slot_comes_with_clean_slack_and_shows_a_write_to_it() {
    let (mut pages, _) = shared();
    for len in [180, 183, 600] {
        let mut first = slot(&mut pages, len);
        first.as_mut_slice().fill(0xFF);
        assert!(!first.slack_is_clean());
        let address = first.as_ptr();
        release(&mut pages, first, 0, 0);

        let mut second = slot(&mut pages, len);
        assert_eq!(second.as_ptr(), address, "the same slot");
        assert!(second.slack_is_clean(), "{len}");
        second.as_mut_slice()[..len].fill(0xFF);
        assert!(
            second.slack_is_clean(),
            "the buffer's own bytes are no slack"
        );
        second.as_mut_slice()[len] = 1;
        assert!(!second.slack_is_clean(), "{len}");
        release(&mut pages, second, 0, 0);
    }
}

#[test]
fn an_overrun_is_reported_once_and_ends_the_sharing() {
    let (mut pages, _) = shared();
    assert!(pages.serves(180));
    assert!(pages.note_overrun());
    assert!(!pages.note_overrun());
    assert!(!pages.serves(180));
}

/// By generation, since a page given back may come out of the next allocation at its old address.
#[test]
fn a_page_at_hand_serves_when_it_is_the_heaps_own() {
    let (mut pages, heap) = shared();
    let own = PageBox::try_new_uninit_in(PageSource::Heap(heap), PAGE_SIZE).expect("memory");
    let generation = own.generation();
    let page = pages.add_page(180, Some(own)).expect("a page");
    assert_eq!(page.generation, generation);

    let other = PageBox::new_uninit(PAGE_SIZE);
    let generation = other.generation();
    let page = pages.add_page(420, Some(other)).expect("a page");
    assert_ne!(page.generation, generation, "another allocator's page");
}
