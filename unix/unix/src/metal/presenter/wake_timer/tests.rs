//! The kqueue timer: a deadline ends the wait, and a wake-up ends it early.

use std::sync::Arc;

use super::*;

/// A wait with nothing to wake it ends at its deadline and not before.
#[test]
fn a_wait_ends_at_its_deadline() {
    let timer = WakeTimer::new().expect("a kqueue");
    let deadline = Instant::now() + Duration::from_millis(5);
    while !timer.wait_until(deadline) {}
    assert!(
        Instant::now() >= deadline,
        "the timer fired before the deadline"
    );
}

/// A deadline already past answers at once, without arming the timer.
#[test]
fn a_past_deadline_answers_at_once() {
    let timer = WakeTimer::new().expect("a kqueue");
    assert!(timer.wait_until(Instant::now()));
}

/// A wake-up from another thread ends a long wait early.
#[test]
fn a_wake_ends_a_long_wait_early() {
    let timer = Arc::new(WakeTimer::new().expect("a kqueue"));
    let waker = Arc::clone(&timer);
    let started = Instant::now();
    let wake = thread::spawn(move || {
        thread::sleep(Duration::from_millis(5));
        waker.wake();
    });
    let reached = timer.wait_until(started + Duration::from_secs(60));
    wake.join().expect("the waking thread");
    assert!(!reached, "the wait ended on the wake-up, not the deadline");
    assert!(started.elapsed() < Duration::from_secs(30));
}

/// A wake-up that came before the wait ends the next wait at once.
#[test]
fn a_wake_before_the_wait_ends_it_at_once() {
    let timer = WakeTimer::new().expect("a kqueue");
    timer.wake();
    let started = Instant::now();
    assert!(!timer.wait_until(started + Duration::from_secs(60)));
    assert!(started.elapsed() < Duration::from_secs(30));
}

/// Mach ticks round up, so the timer cannot fire a tick before the deadline.
#[test]
fn ticks_round_up() {
    let timer = WakeTimer {
        kq: WakeTimer::new().expect("a kqueue").kq,
        numer: 125,
        denom: 3,
    };
    assert_eq!(timer.ticks(Duration::from_nanos(125)), 3);
    assert_eq!(timer.ticks(Duration::from_nanos(126)), 4);
    assert_eq!(timer.ticks(Duration::ZERO), 0);
}
