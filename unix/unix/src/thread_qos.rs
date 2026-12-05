//! The scheduling class of the native threads that produce a device's frames.
//!
//! The encoder, submit and presenter threads are on every frame's critical
//! path: a frame the API thread reads back (`GetRenderTargetData` then
//! `LockRect`) or polls (`GetData`) waits for them, and the display waits for
//! the presenter. At the default class macOS can keep a ready one off a core
//! for milliseconds when other work competes. `present.highPriorityThreads`
//! starts them at user-interactive, the class the system keeps on a core
//! longest (macOS still picks the cores). Each thread takes its device's
//! choice as it starts; nothing here is process-wide.

use crate::LOG_TARGET;

/// At the start of a frame thread: raise it when its device asked for `high_priority`.
pub fn frame_thread_start(high_priority: bool) {
    if !high_priority {
        return;
    }
    // SAFETY: a plain libc call on the calling thread; no pointers.
    let rc = unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0)
    };
    let name = std::thread::current()
        .name()
        .unwrap_or("frame thread")
        .to_owned();
    if rc == 0 {
        log::info!(target: LOG_TARGET, "{name}: user-interactive scheduling class");
    } else {
        log::warn!(
            target: LOG_TARGET,
            "{name}: could not take the user-interactive scheduling class ({rc}), stays at default"
        );
    }
}

#[cfg(test)]
mod tests;
