//! How macOS schedules the process and the threads the library starts.
//!
//! Two mechanisms, since neither covers the other. The process activity
//! ([`declare_latency_critical_activity`]) keeps the process out of App Nap,
//! timer throttling and display sleep, and changes no thread's priority. A
//! new pthread starts at `QOS_CLASS_DEFAULT` (priority 31) whatever its
//! creator's class, and macOS does not raise the default-class threads of the
//! foreground app, so each thread on a frame's path sets its own class as it
//! starts ([`ThreadClass::Frame`]). Those threads block on channels and
//! condition variables, which pass no priority on to the thread that wakes
//! them, so a thread a frame thread waits on every frame is a frame thread
//! too: the compile workers the encoder waits for are. The frame threads are
//! the encoder, the submit thread, the compile workers, the presenter, and
//! the presenter's show thread, which puts every frame of a window under a
//! present clock on the display at its time.
//!
//! A thread the crate spawns itself starts through [`spawn`], which names its
//! class where it is created; `make audit` holds that. The shader prewarm and
//! its workers start in `mtld3d-core` at the default class: the encoder waits
//! for them once, before its first frames, not every frame.

use std::{
    io,
    thread::{self, JoinHandle},
};

use log::info;
use objc2::{
    rc::Retained,
    runtime::{NSObjectProtocol, ProtocolObject},
};
use objc2_foundation::{NSActivityOptions, NSProcessInfo, NSString};

use crate::LOG_TARGET;

/// How a thread the crate spawns is scheduled.
pub enum ThreadClass {
    /// A frame waits on the thread every frame: it runs at the user-interactive class.
    Frame,
    /// Any other thread: it keeps the class a new thread starts in.
    Work,
}

/// Start a thread named `name` that runs `work` in `class`.
///
/// A `Frame` thread sets its class as its first action. When macOS refuses
/// it, the thread logs that once and runs on at the default class.
///
/// # Errors
///
/// The error `thread::Builder::spawn` returns when the thread cannot start.
pub fn spawn<T: Send + 'static>(
    name: &str,
    class: ThreadClass,
    work: impl FnOnce() -> T + Send + 'static,
) -> io::Result<JoinHandle<T>> {
    thread::Builder::new().name(name.to_owned()).spawn(move || {
        match class {
            ThreadClass::Frame => raise_to_user_interactive(),
            ThreadClass::Work => {}
        }
        work()
    })
}

/// Tell macOS this process does continuous, latency-critical, user-interactive work.
///
/// It keeps the process out of App Nap and out of the timer and
/// display-update throttling that can let the compositor stop cycling a
/// visible `CAMetalLayer`. `UserInteractive` is `UserInitiated |
/// LatencyCritical`, and `IdleDisplaySleepDisabled` keeps the panel awake
/// during play. The activity must outlive every present, so its token is
/// leaked: dropping it would end the activity, and the system reclaims it at
/// process exit. The init handler calls this under its `Once`, so a process
/// begins one activity.
pub fn declare_latency_critical_activity() {
    let options = NSActivityOptions::UserInteractive | NSActivityOptions::IdleDisplaySleepDisabled;
    let reason = NSString::from_str("mtld3d: continuous latency-critical game rendering");
    let token: Retained<ProtocolObject<dyn NSObjectProtocol>> =
        NSProcessInfo::processInfo().beginActivityWithOptions_reason(options, &reason);
    core::mem::forget(token);
    info!(
        target: LOG_TARGET,
        "scheduling: declared NSActivityUserInteractive (latency-critical; no App Nap / idle \
         throttling / display sleep) for continuous rendering",
    );
}

/// Move the calling thread to the user-interactive class.
fn raise_to_user_interactive() {
    // SAFETY: sets the calling thread's own class; the call takes no pointer.
    let rc = unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0)
    };
    if rc != 0 {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "scheduling: pthread_set_qos_class_self_np returned {rc} on {} → the thread stays \
             at the default class",
            thread::current().name().unwrap_or("an unnamed thread"),
        );
    }
}

#[cfg(test)]
mod tests;
