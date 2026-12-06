use super::*;

/// The calling thread's name and scheduling class (`qos_class_t` has no `PartialEq`).
fn own_name_and_class() -> (Option<String>, u32) {
    let mut class = libc::qos_class_t::QOS_CLASS_UNSPECIFIED;
    // SAFETY: no arguments; the calling thread's own handle.
    let me = unsafe { libc::pthread_self() };
    // SAFETY: that thread's class, written to a local; the priority out-pointer may be null.
    let rc = unsafe { libc::pthread_get_qos_class_np(me, &raw mut class, core::ptr::null_mut()) };
    assert_eq!(rc, 0, "pthread_get_qos_class_np reads the thread's class");
    (thread::current().name().map(str::to_owned), class as u32)
}

/// The class a thread started by `spawn` in `class` reports for itself.
fn class_of_a_thread_in(class: ThreadClass) -> u32 {
    let (name, class) = spawn("mtld3d-scheduling-probe", class, own_name_and_class)
        .expect("the probe thread starts")
        .join()
        .expect("the probe thread runs");
    assert_eq!(name.as_deref(), Some("mtld3d-scheduling-probe"));
    class
}

/// A `Frame` thread requests user-interactive and a `Work` thread does not (requested class).
#[test]
fn a_frame_thread_takes_user_interactive_and_a_work_thread_does_not() {
    let user_interactive = libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE as u32;
    assert_eq!(class_of_a_thread_in(ThreadClass::Frame), user_interactive);
    assert_ne!(class_of_a_thread_in(ThreadClass::Work), user_interactive);
}
