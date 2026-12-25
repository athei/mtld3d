use std::{sync::Barrier, thread};

use super::*;

#[test]
fn a_release_outside_every_step_ends_the_device_itself() {
    let steps = WindowSteps::new();
    assert!(!steps.defer_end());
    steps.enter();
    assert!(!steps.leave(), "no end is owed");
    assert!(!steps.defer_end(), "the step is over");
}

#[test]
fn the_step_a_release_came_in_ends_the_device_once() {
    let steps = WindowSteps::new();
    steps.enter();
    assert!(steps.defer_end());
    assert!(steps.leave());
    steps.enter();
    assert!(!steps.leave(), "the end is owed once");
}

#[test]
fn the_outermost_of_nested_steps_ends_the_device() {
    let steps = WindowSteps::new();
    steps.enter();
    steps.enter();
    assert!(steps.defer_end());
    assert!(!steps.leave(), "the outer step still uses the device");
    assert!(steps.leave());
}

#[test]
fn a_step_that_begins_with_the_end_owed_leaves_it_to_the_last() {
    let steps = WindowSteps::new();
    steps.enter();
    assert!(steps.defer_end());
    steps.enter();
    assert!(!steps.leave());
    assert!(steps.leave());
}

/// The window's thread can repair the window while another thread releases the device.
#[test]
fn one_of_the_release_and_two_overlapping_steps_ends_the_device() {
    const ROUNDS: u32 = 2000;
    for _ in 0..ROUNDS {
        let steps = WindowSteps::new();
        let start = Barrier::new(3);
        let step = || {
            start.wait();
            steps.enter();
            u32::from(steps.leave())
        };
        let ends: u32 = thread::scope(|scope| {
            let running = [scope.spawn(step), scope.spawn(step)];
            start.wait();
            let by_the_release = u32::from(!steps.defer_end());
            let by_a_step: u32 = running
                .into_iter()
                .map(|handle| handle.join().expect("the step returns"))
                .sum();
            by_the_release + by_a_step
        });
        assert_eq!(ends, 1);
    }
}
