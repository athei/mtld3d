use std::{
    sync::{Barrier, atomic::AtomicBool},
    thread,
};

use super::*;

#[test]
fn a_release_outside_every_step_ends_the_device_itself() {
    let steps = WindowSteps::new();
    assert!(steps.enter());
    assert_eq!(steps.leave(), StepEnd::Live, "the device was not released");
    assert!(!steps.is_released());
    assert!(!steps.defer_end(), "the step is over");
    assert!(steps.is_released());
    assert!(!steps.enter(), "no step begins on a released device");
}

#[test]
fn the_step_a_release_came_in_ends_the_device_once() {
    let steps = WindowSteps::new();
    assert!(steps.enter());
    assert!(steps.defer_end());
    assert_eq!(steps.leave(), StepEnd::End);
    assert!(!steps.enter(), "no step begins on a released device");
}

#[test]
fn the_outermost_of_nested_steps_ends_the_device() {
    let steps = WindowSteps::new();
    assert!(steps.enter());
    assert!(steps.enter());
    assert!(steps.defer_end());
    assert_eq!(
        steps.leave(),
        StepEnd::EndsLater,
        "the outer step still uses the device"
    );
    assert_eq!(steps.leave(), StepEnd::End);
}

#[test]
fn no_step_begins_between_the_release_and_the_end() {
    let steps = WindowSteps::new();
    assert!(steps.enter());
    assert!(steps.defer_end());
    assert!(!steps.enter());
    assert_eq!(
        steps.leave(),
        StepEnd::End,
        "the refused step does not count"
    );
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
            end_if(steps.leave() == StepEnd::End)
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

#[test]
fn the_outermost_of_nested_steps_gives_the_window_back_once() {
    let steps = WindowSteps::new();
    assert!(steps.enter());
    assert!(steps.enter());
    steps.ask_give_back();
    assert_eq!(steps.leave(), StepEnd::Live, "the outer step still runs");
    assert_eq!(steps.leave(), StepEnd::GiveBack);
    assert!(
        steps.defer_end(),
        "the step runs until it is finished again"
    );
    assert_eq!(steps.leave(), StepEnd::End);
}

#[test]
fn a_window_given_back_is_not_given_back_again() {
    let steps = WindowSteps::new();
    assert!(steps.enter());
    steps.ask_give_back();
    assert!(!steps.is_released());
    assert_eq!(steps.leave(), StepEnd::GiveBack);
    assert_eq!(steps.leave(), StepEnd::Live);
    assert!(steps.enter());
    assert_eq!(steps.leave(), StepEnd::Live);
}

/// The end of the device gives the window back itself.
#[test]
fn a_device_released_before_its_window_is_given_back_only_ends() {
    let steps = WindowSteps::new();
    assert!(steps.enter());
    steps.ask_give_back();
    assert!(steps.defer_end());
    assert_eq!(steps.leave(), StepEnd::End);
    assert!(!steps.enter());
}
