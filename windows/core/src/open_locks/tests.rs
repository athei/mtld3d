//! When a backing a rename replaced reaches retention, and with which seq.

use super::*;

/// What a retention queue that was handed nothing holds.
const NOTHING_QUEUED: [(usize, u64); 0] = [];

/// A one-page backing, told apart from the others by its address.
fn backing() -> PageBox {
    PageBox::new_zeroed(64)
}

/// Retention as a list: the address and seq of every backing handed on.
#[derive(Default)]
struct Queue(Vec<(usize, u64)>);

impl Queue {
    fn retain(&mut self) -> impl FnMut(PageBox, u64) + '_ {
        |page_box: PageBox, seq: u64| self.0.push((page_box.as_ptr() as usize, seq))
    }
}

/// A rename with no lock open hands the old backing on at once.
#[test]
fn a_rename_with_no_lock_open_retains_at_once() {
    let mut locks = OpenLocks::default();
    let mut queue = Queue::default();
    let old = backing();
    let addr = old.as_ptr() as usize;
    locks.retire_replaced(old, 7, queue.retain());
    assert_eq!(queue.0, [(addr, 7)]);
}

/// A rename under an open lock keeps the old backing until the last `Unlock`.
#[test]
fn a_rename_under_an_open_lock_retains_at_the_last_unlock() {
    let mut locks = OpenLocks::default();
    let mut queue = Queue::default();
    locks.begin();
    locks.begin();
    let first = backing();
    let first_addr = first.as_ptr() as usize;
    locks.retire_replaced(first, 3, queue.retain());
    let second = backing();
    let second_addr = second.as_ptr() as usize;
    locks.retire_replaced(second, 5, queue.retain());
    assert_eq!(
        queue.0, NOTHING_QUEUED,
        "a backing an open pointer addresses is not queued"
    );
    assert_eq!(locks.end(queue.retain()), LockEnd::StillOpen);
    assert_eq!(queue.0, NOTHING_QUEUED, "one lock is still open");
    assert_eq!(locks.end(queue.retain()), LockEnd::Closed);
    assert_eq!(
        queue.0,
        [(first_addr, 3), (second_addr, 5)],
        "each kept backing is queued with the seq it had at its rename"
    );
    assert!(!locks.is_open());
    assert_eq!(locks.end(queue.retain()), LockEnd::Unbalanced);
    assert_eq!(queue.0.len(), 2, "nothing is queued twice");
}

/// A buffer released while locked queues what it kept.
#[test]
fn a_release_while_locked_retains_the_kept_backings() {
    let mut locks = OpenLocks::default();
    let mut queue = Queue::default();
    locks.begin();
    let old = backing();
    let addr = old.as_ptr() as usize;
    locks.retire_replaced(old, 9, queue.retain());
    assert_eq!(queue.0, NOTHING_QUEUED, "the lock is still open");
    locks.release(queue.retain());
    assert_eq!(queue.0, [(addr, 9)]);
}
