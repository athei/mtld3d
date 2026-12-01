//! Mach ports: this task's own port, its bootstrap port and the send rights it holds.
//!
//! The one place this crate declares the Mach port interfaces that `libc`
//! lacks or deprecates; the crash report keeps its virtual-memory calls.
//! A send right's user references count the owners of its name in this task:
//! every reference a call hands over is given back once, which [`SendRight`]
//! does when it drops.

use core::ffi::{CStr, c_char, c_int};

use crate::LOG_TARGET;

/// `TASK_BOOTSTRAP_PORT` of `<mach/task_special_ports.h>`, the bootstrap server's port.
const TASK_BOOTSTRAP_PORT: c_int = 4;

/// `MACH_PORT_NULL` as a port name; `libc` types it as `i32`.
const MACH_PORT_NULL: libc::mach_port_t = libc::MACH_PORT_NULL.cast_unsigned();

// macOS interfaces absent or deprecated in libc, provided by libSystem.
unsafe extern "C" {
    /// This task's own port name, the value `mach_task_self()` expands to.
    ///
    /// libSystem writes it once while the process starts, before this crate
    /// is loaded, and never again.
    static mach_task_self_: libc::mach_port_t;
    fn task_get_special_port(
        task: libc::mach_port_t,
        which: c_int,
        port: *mut libc::mach_port_t,
    ) -> libc::kern_return_t;
    fn mach_port_deallocate(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
    ) -> libc::kern_return_t;
    fn bootstrap_look_up(
        bootstrap: libc::mach_port_t,
        name: *const c_char,
        port: *mut libc::mach_port_t,
    ) -> libc::kern_return_t;
}

/// One user reference of a send right this task holds, given back when it drops.
pub struct SendRight {
    name: libc::mach_port_t,
}

impl SendRight {
    /// Take over one user reference of the send right `name`; `None` for `MACH_PORT_NULL`.
    ///
    /// # Safety
    ///
    /// `name` is `MACH_PORT_NULL` or a send right of this task of which the
    /// caller owns one user reference, which it hands over: nothing else
    /// deallocates that reference.
    pub unsafe fn adopt(name: libc::mach_port_t) -> Option<Self> {
        (name != MACH_PORT_NULL).then_some(Self { name })
    }

    /// The right's port name in this task.
    pub const fn name(&self) -> libc::mach_port_t {
        self.name
    }
}

impl Drop for SendRight {
    fn drop(&mut self) {
        // SAFETY: the right owns one user reference of `name` (`adopt`'s
        // contract), and this is that reference's one deallocation.
        let status = unsafe { mach_port_deallocate(task_self(), self.name) };
        if status != libc::KERN_SUCCESS {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "mach: mach_port_deallocate({:#x}) failed ({status:#x}); one user reference \
                 stays held",
                self.name
            );
        }
    }
}

/// This task's port name.
///
/// A plain read of a word libSystem writes once at process start: no call, no
/// lock and no allocation, so a signal handler may ask.
pub fn task_self() -> libc::mach_port_t {
    // SAFETY: libSystem wrote the word before this crate was loaded and never
    // writes it again, so the read races no write.
    unsafe { mach_task_self_ }
}

/// The send right of this task's bootstrap port.
///
/// # Errors
///
/// The status `task_get_special_port` answered, or `KERN_INVALID_NAME` when
/// it succeeded without naming a port.
pub fn bootstrap_port() -> Result<SendRight, libc::kern_return_t> {
    let mut port = MACH_PORT_NULL;
    // SAFETY: a Mach call on this task, `port` a live out slot.
    let status = unsafe { task_get_special_port(task_self(), TASK_BOOTSTRAP_PORT, &raw mut port) };
    if status != libc::KERN_SUCCESS {
        return Err(status);
    }
    // SAFETY: a successful call hands the caller one user reference of the
    // send right it wrote.
    unsafe { SendRight::adopt(port) }.ok_or(libc::KERN_INVALID_NAME)
}

/// The send right the bootstrap server holds under the service name `name`.
///
/// # Errors
///
/// The status the bootstrap port's lookup or `bootstrap_look_up` answered,
/// or `KERN_INVALID_NAME` when a call succeeded without naming a port.
pub fn look_up(name: &CStr) -> Result<SendRight, libc::kern_return_t> {
    let bootstrap = bootstrap_port()?;
    let mut port = MACH_PORT_NULL;
    // SAFETY: `name` is NUL-terminated, `bootstrap` a live send right of this
    // task and `port` a live out slot.
    let status = unsafe { bootstrap_look_up(bootstrap.name(), name.as_ptr(), &raw mut port) };
    if status != libc::KERN_SUCCESS {
        return Err(status);
    }
    // SAFETY: a successful look-up hands the caller one user reference of the
    // send right it wrote.
    unsafe { SendRight::adopt(port) }.ok_or(libc::KERN_INVALID_NAME)
}
