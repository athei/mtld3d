//! When a cursor request queues a main-thread refresh, and what that refresh reads.

use super::{CursorRefresh, CursorRequest};

/// An image request of `hash`, its bitmap named by `bitmap`.
const fn image(hash: u64, bitmap: u32) -> CursorRequest<u32> {
    CursorRequest::Image { hash, bitmap }
}

/// The hash and bitmap of an image request, `None` for any other.
const fn image_of(request: &CursorRequest<u32>) -> Option<(u64, u32)> {
    match request {
        CursorRequest::Image { hash, bitmap } => Some((*hash, *bitmap)),
        CursorRequest::Unset | CursorRequest::Blank => None,
    }
}

/// A refresh state with a view attached and nothing pending.
fn attached() -> CursorRefresh<u32> {
    let mut refresh = CursorRefresh::new();
    refresh.set_attached(true);
    refresh
}

#[test]
fn the_first_change_on_an_attached_view_queues_one_refresh() {
    let mut refresh = attached();
    assert!(refresh.want(image(1, 10)));
    assert_eq!(image_of(&refresh.take()), Some((1, 10)));
}

#[test]
fn a_change_while_a_refresh_is_pending_rides_on_it() {
    let mut refresh = attached();
    assert!(refresh.want(image(1, 10)));
    assert!(!refresh.want(CursorRequest::Blank));
    assert!(!refresh.want(image(2, 20)));
    assert_eq!(image_of(&refresh.take()), Some((2, 20)));
}

#[test]
fn a_change_after_the_refresh_took_its_copy_queues_the_next_one() {
    let mut refresh = attached();
    assert!(refresh.want(image(1, 10)));
    assert_eq!(image_of(&refresh.take()), Some((1, 10)));
    assert!(refresh.want(CursorRequest::Blank));
    assert!(matches!(refresh.take(), CursorRequest::Blank));
}

#[test]
fn an_unchanged_request_queues_nothing() {
    let mut refresh = attached();
    assert!(refresh.want(CursorRequest::Blank));
    refresh.take();
    assert!(!refresh.want(CursorRequest::Blank));
    assert!(refresh.want(image(1, 10)));
    refresh.take();
    assert!(!refresh.want(image(1, 11)), "one hash is one image");
    assert_eq!(image_of(&refresh.take()), Some((1, 10)));
}

#[test]
fn a_request_while_detached_queues_nothing_and_the_attach_reads_it() {
    let mut refresh = CursorRefresh::new();
    assert!(!refresh.want(image(1, 10)));
    assert!(!refresh.nudge());
    refresh.set_attached(true);
    assert!(refresh.attached());
    assert_eq!(image_of(&refresh.take()), Some((1, 10)));
}

#[test]
fn a_refresh_pending_across_a_detach_and_attach_reads_the_latest_request() {
    let mut refresh = attached();
    assert!(refresh.want(image(1, 10)));
    refresh.set_attached(false);
    assert!(!refresh.want(CursorRequest::Blank));
    refresh.set_attached(true);
    assert!(
        !refresh.want(image(2, 20)),
        "the refresh queued before still runs"
    );
    assert_eq!(image_of(&refresh.take()), Some((2, 20)));
    assert!(refresh.want(CursorRequest::Blank));
}

#[test]
fn a_nudge_queues_a_refresh_of_the_unchanged_request() {
    let mut refresh = attached();
    assert!(refresh.want(image(1, 10)));
    refresh.take();
    assert!(refresh.nudge());
    assert!(!refresh.nudge(), "one refresh pending at a time");
    assert!(
        !refresh.want(image(2, 20)),
        "the pending refresh reads the change"
    );
    assert_eq!(image_of(&refresh.take()), Some((2, 20)));
    assert!(refresh.nudge());
}

#[test]
fn nothing_asked_reads_as_unset() {
    let mut refresh = attached();
    assert!(matches!(refresh.take(), CursorRequest::Unset));
    assert!(!refresh.want(CursorRequest::Unset));
}
