use std::thread;

use super::*;

const fn counts(total: u32, managed: u32) -> RefCounts {
    RefCounts { total, managed }
}

#[test]
fn managed_textures_are_counted_in_the_total_and_apart() {
    let refs = DeviceRefs::new();
    assert_eq!(refs.counts(), counts(1, 0));
    assert_eq!(refs.take(RefHolder::ManagedTexture), 2);
    assert_eq!(refs.take(RefHolder::Other), 3);
    assert_eq!(refs.counts(), counts(3, 1));
    assert_eq!(refs.give_back(RefHolder::Other), Some(counts(2, 1)));
    assert!(!refs.counts().held_by_textures_only(0));
    assert!(
        refs.counts().held_by_textures_only(1),
        "the frontend's reference is no application's"
    );
    assert_eq!(refs.give_back(RefHolder::Other), Some(counts(1, 1)));
    assert!(refs.counts().held_by_textures_only(0));
    assert_eq!(
        refs.give_back(RefHolder::ManagedTexture),
        Some(counts(0, 0))
    );
    assert!(!refs.counts().held_by_textures_only(0));
}

#[test]
fn a_release_past_zero_changes_nothing() {
    let refs = DeviceRefs::new();
    refs.take(RefHolder::ManagedTexture);
    assert_eq!(refs.give_back(RefHolder::Other), Some(counts(1, 1)));
    assert_eq!(
        refs.give_back(RefHolder::Other),
        Some(counts(0, 1)),
        "an application can release the texture's reference too"
    );
    assert_eq!(refs.give_back(RefHolder::Other), None);
    assert_eq!(refs.give_back(RefHolder::ManagedTexture), None);
    assert_eq!(refs.counts().total, 0);
}

#[test]
fn an_ended_device_takes_no_reference() {
    let refs = DeviceRefs::new();
    assert_eq!(refs.give_back(RefHolder::Other), Some(counts(0, 0)));
    assert_eq!(refs.take(RefHolder::Other), 0);
    assert_eq!(refs.take(RefHolder::ManagedTexture), 0);
    assert_eq!(refs.counts(), counts(0, 0));
    assert_eq!(refs.give_back(RefHolder::Other), None);
}

#[test]
fn the_last_reference_is_left_to_a_release_under_the_lock() {
    let refs = DeviceRefs::new();
    refs.take(RefHolder::ManagedTexture);
    refs.take(RefHolder::ManagedTexture);
    assert!(refs.give_back_unless_last(0));
    assert_eq!(refs.counts(), counts(2, 1));
    refs.give_back(RefHolder::Other);
    assert!(!refs.give_back_unless_last(0));
    assert_eq!(refs.counts(), counts(1, 1), "a refused one stays counted");
}

#[test]
fn the_frontends_references_do_not_make_a_texture_the_last_but_one() {
    let refs = DeviceRefs::new();
    refs.take(RefHolder::ManagedTexture);
    assert!(
        !refs.give_back_unless_last(1),
        "only the frontend's reference would be left"
    );
    refs.take(RefHolder::ManagedTexture);
    assert!(refs.give_back_unless_last(1));
    assert_eq!(refs.counts(), counts(2, 1));
}

#[test]
fn threads_that_move_textures_at_once_lose_no_reference() {
    const THREADS: u32 = 4;
    const MOVES: u32 = 5000;
    let refs = DeviceRefs::new();
    thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                for _ in 0..MOVES {
                    refs.take(RefHolder::ManagedTexture);
                    refs.take(RefHolder::Other);
                    assert!(refs.give_back_unless_last(0));
                    assert!(refs.give_back(RefHolder::Other).is_some());
                }
            });
        }
    });
    assert_eq!(refs.counts(), counts(1, 0));
}
