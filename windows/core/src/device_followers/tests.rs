use std::{sync::Barrier, thread};

use super::*;

#[test]
fn a_device_without_followers_is_freed_by_its_end() {
    let followers = DeviceFollowers::new();
    followers.follow();
    assert_eq!(followers.unfollow(), Unfollowed::Kept);
    assert_eq!(followers.end(), 0);
}

#[test]
fn the_last_follower_of_an_ended_device_frees_it_once() {
    let followers = DeviceFollowers::new();
    followers.follow();
    followers.follow();
    assert_eq!(followers.end(), 2);
    assert_eq!(followers.unfollow(), Unfollowed::Kept);
    followers.follow();
    assert_eq!(followers.unfollow(), Unfollowed::Kept);
    assert_eq!(followers.unfollow(), Unfollowed::Last);
    assert_eq!(followers.unfollow(), Unfollowed::Unmatched);
}

#[test]
fn an_unmatched_unfollow_takes_no_later_follower_with_it() {
    let followers = DeviceFollowers::new();
    assert_eq!(followers.unfollow(), Unfollowed::Unmatched);
    followers.follow();
    assert_eq!(followers.end(), 1, "the follower is still counted");
    assert_eq!(followers.unfollow(), Unfollowed::Last);
}

#[test]
fn a_follower_that_comes_and_goes_while_the_device_is_freed_frees_nothing() {
    let followers = DeviceFollowers::new();
    assert_eq!(followers.end(), 0);
    followers.follow();
    assert_eq!(followers.unfollow(), Unfollowed::Kept);
}

/// The end of a device and the last release of its objects can come from two threads.
#[test]
fn one_of_the_end_and_the_last_followers_frees_the_device() {
    const ROUNDS: u32 = 2000;
    for _ in 0..ROUNDS {
        let followers = DeviceFollowers::new();
        followers.follow();
        followers.follow();
        let start = Barrier::new(3);
        let unfollow = || {
            start.wait();
            u32::from(followers.unfollow() == Unfollowed::Last)
        };
        let freed: u32 = thread::scope(|scope| {
            let releases = [scope.spawn(unfollow), scope.spawn(unfollow)];
            start.wait();
            let by_the_end = u32::from(followers.end() == 0);
            let by_a_release: u32 = releases
                .into_iter()
                .map(|handle| handle.join().expect("the release returns"))
                .sum();
            by_the_end + by_a_release
        });
        assert_eq!(freed, 1);
    }
}
