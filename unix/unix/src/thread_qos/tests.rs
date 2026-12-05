use super::*;

/// The calling thread's scheduling class, as its number (`qos_class_t` has no `PartialEq`).
fn own_class() -> u32 {
    let mut class = libc::qos_class_t::QOS_CLASS_UNSPECIFIED;
    // SAFETY: no arguments; the calling thread's own handle.
    let me = unsafe { libc::pthread_self() };
    // SAFETY: that thread's class, written to a local; the priority out-pointer may be null.
    unsafe { libc::pthread_get_qos_class_np(me, &raw mut class, core::ptr::null_mut()) };
    class as u32
}

/// The class a fresh thread ends up in after `frame_thread_start(high_priority)`.
fn class_after_start(high_priority: bool) -> u32 {
    std::thread::spawn(move || {
        frame_thread_start(high_priority);
        own_class()
    })
    .join()
    .expect("the probe thread runs")
}

#[test]
fn a_frame_thread_takes_user_interactive_only_when_asked() {
    let user_interactive = libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE as u32;
    assert_eq!(class_after_start(true), user_interactive);
    assert_ne!(class_after_start(false), user_interactive);
}
