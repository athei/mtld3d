use std::{
    sync::{Barrier, atomic::AtomicBool},
    thread,
};

use super::*;

#[test]
fn a_release_outside_every_step_ends_the_device_itself() {
    let steps = WindowSteps::new();
    assert!(steps.enter());
    assert!(!steps.leave(), "the device was not released");
    assert!(!steps.defer_end(), "the step is over");
    assert!(!steps.enter(), "no step begins on a released device");
}

#[test]
fn the_step_a_release_came_in_ends_the_device_once() {
    let steps = WindowSteps::new();
    assert!(steps.enter());
    assert!(steps.defer_end());
    assert!(steps.leave());
    assert!(!steps.enter(), "no step begins on a released device");
}

#[test]
fn the_outermost_of_nested_steps_ends_the_device() {
    let steps = WindowSteps::new();
    assert!(steps.enter());
    assert!(steps.enter());
    assert!(steps.defer_end());
    assert!(!steps.leave(), "the outer step still uses the device");
    assert!(steps.leave());
}

#[test]
fn no_step_begins_between_the_release_and_the_end() {
    let steps = WindowSteps::new();
    assert!(steps.enter());
    assert!(steps.defer_end());
    assert!(!steps.enter());
    assert!(steps.leave(), "the refused step does not count");
}

/// The window's thread can repair the window while another thread releases the device.
///
/// One side ends the device, and no step runs on an ended one.
#[test]
fn one_of_the_release_and_two_overlapping_steps_ends_the_device() {
    const ROUNDS: u32 = 2000;
    for _ in 0..ROUNDS {
        let steps = WindowSteps::new();
        let ended = AtomicBool::new(false);
        let start = Barrier::new(3);
        let end_if = |ends: bool| {
            if ends {
                ended.store(true, Ordering::Release);
            }
            u32::from(ends)
        };
        let step = || {
            start.wait();
            if !steps.enter() {
                return 0;
            }
            assert!(!ended.load(Ordering::Acquire), "a step on an ended device");
            end_if(steps.leave())
        };
        let ends: u32 = thread::scope(|scope| {
            let running = [scope.spawn(step), scope.spawn(step)];
            start.wait();
            let by_the_release = end_if(!steps.defer_end());
            let by_a_step: u32 = running
                .into_iter()
                .map(|handle| handle.join().expect("the step returns"))
                .sum();
            by_the_release + by_a_step
        });
        assert_eq!(ends, 1);
    }
}
