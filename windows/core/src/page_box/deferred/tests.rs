//! Unit tests for the queue of page boxes that wait to be freed.
//!
//! One rule each: a `Present` frees its share and no more, the oldest box goes first, a
//! fresh allocation frees at least its own length and nothing beyond that, a failed one
//! frees the rest and runs again, and one that fails with nothing waiting is not repeated.
//! Boxes come from any thread. The process-wide queue is covered through the constructors
//! that draw on it.

use std::{cell::Cell, thread};

use super::{DeferredFrees, FREES_PER_PRESENT, deferred_frees};
use crate::page_box::{PAGE_SIZE, PageBox, live_bytes};

/// A queue of boxes of these many pages, in this order.
fn queue_of(pages: &[usize]) -> DeferredFrees {
    let queue = DeferredFrees::new();
    for pages in pages {
        queue.push(PageBox::new_uninit(pages * PAGE_SIZE));
    }
    queue
}

/// Leave `count` boxes of one page to the process-wide queue.
///
/// They are all made first, since making one frees what already waits.
fn defer_pages(count: usize) {
    let pages: Vec<PageBox> = (0..count).map(|_| PageBox::new_uninit(PAGE_SIZE)).collect();
    for page in pages {
        deferred_frees().push(page);
    }
    assert_eq!(deferred_frees().bytes(), count * PAGE_SIZE);
}

#[test]
fn a_present_frees_its_share_and_leaves_the_rest() {
    let queue = DeferredFrees::new();
    for _ in 0..=2 * FREES_PER_PRESENT {
        queue.push(PageBox::new_uninit(PAGE_SIZE));
    }
    let live = live_bytes();
    queue.free_for_present();
    assert_eq!(queue.bytes(), (FREES_PER_PRESENT + 1) * PAGE_SIZE);
    assert_eq!(
        live - live_bytes(),
        (FREES_PER_PRESENT * PAGE_SIZE) as u64,
        "the share went back to the allocator"
    );
    queue.free_for_present();
    assert_eq!(queue.bytes(), PAGE_SIZE);
    queue.free_for_present();
    assert_eq!(queue.bytes(), 0);
    queue.free_for_present();
    assert_eq!(queue.bytes(), 0, "an empty queue has nothing to free");
}

#[test]
fn the_box_that_waited_longest_goes_first() {
    let queue = queue_of(&[1, 2, 4]);
    assert_eq!(queue.free_oldest(), Some(PAGE_SIZE));
    queue.push(PageBox::new_uninit(8 * PAGE_SIZE));
    assert_eq!(queue.free_oldest(), Some(2 * PAGE_SIZE));
    assert_eq!(queue.free_oldest(), Some(4 * PAGE_SIZE));
    assert_eq!(queue.free_oldest(), Some(8 * PAGE_SIZE));
    assert_eq!(queue.free_oldest(), None);
}

#[test]
fn an_allocation_frees_at_least_its_own_length_first() {
    let queue = queue_of(&[1, 1, 1, 1]);
    let waiting = queue.allocate(PAGE_SIZE + 1, || Some(queue.bytes()));
    assert_eq!(
        waiting,
        Some(2 * PAGE_SIZE),
        "two pages made way for more than one, before the allocation ran"
    );
    assert_eq!(queue.bytes(), 2 * PAGE_SIZE, "a success frees no more");
    let waiting = queue.allocate(16 * PAGE_SIZE, || Some(queue.bytes()));
    assert_eq!(waiting, Some(0), "a longer one takes all there is");
}

#[test]
fn a_failed_allocation_frees_every_box_and_runs_again() {
    let queue = queue_of(&[1; 8]);
    let runs = Cell::new(0);
    let waiting = queue.allocate(PAGE_SIZE, || {
        runs.set(runs.get() + 1);
        (queue.bytes() == 0).then_some(())
    });
    assert_eq!(waiting, Some(()), "it succeeds once nothing waits");
    assert_eq!(runs.get(), 2);
}

#[test]
fn an_allocation_that_fails_with_nothing_waiting_runs_once() {
    let queue = queue_of(&[1]);
    let runs = Cell::new(0);
    let failed: Option<()> = queue.allocate(PAGE_SIZE, || {
        runs.set(runs.get() + 1);
        None
    });
    assert!(failed.is_none());
    assert_eq!(runs.get(), 1, "the one box had already made way");
}

#[test]
fn freeing_everything_answers_its_length() {
    let queue = queue_of(&[1, 2, 4]);
    let live = live_bytes();
    assert_eq!(queue.free_all(), 7 * PAGE_SIZE);
    assert_eq!(live - live_bytes(), (7 * PAGE_SIZE) as u64);
    assert_eq!(queue.free_all(), 0);
}

#[test]
fn releases_of_several_threads_are_all_freed() {
    const THREADS: usize = 4;
    const EACH: usize = 200;
    let queue = DeferredFrees::new();
    let live = live_bytes();
    thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                for _ in 0..EACH {
                    queue.push(PageBox::new_uninit(PAGE_SIZE));
                }
            });
        }
        for _ in 0..EACH {
            queue.free_oldest();
        }
    });
    queue.free_for_present();
    assert_eq!(queue.bytes(), 0);
    assert_eq!(live_bytes(), live);
}

#[test]
fn a_fresh_page_box_takes_the_place_of_a_waiting_one() {
    defer_pages(4);
    let live = live_bytes();
    let paged = PageBox::new_uninit(PAGE_SIZE);
    let zeroed = PageBox::new_zeroed(2 * PAGE_SIZE);
    assert_eq!(live_bytes(), live, "three pages went for three pages");
    assert_eq!(deferred_frees().bytes(), PAGE_SIZE);
    drop((paged, zeroed));
}

#[test]
fn a_page_box_the_allocator_refuses_empties_the_queue() {
    // More than any address space holds, so the allocator refuses it.
    const TOO_LONG: usize = isize::MAX as usize - PAGE_SIZE;
    defer_pages(4);
    assert!(PageBox::try_new_uninit(TOO_LONG).is_none());
    assert_eq!(deferred_frees().bytes(), 0);
}
