//! Mach ports: this task's own port, its bootstrap port and the send rights it holds.
//!
//! The one place this crate declares the Mach port interfaces that `libc`
//! lacks or deprecates; the crash report keeps its virtual-memory calls.
//! A send right's user references count the owners of its name in this task:
//! every reference a call hands over is given back once, which [`SendRight`]
//! does when it drops.
//!
//! A send right is found two ways: under a name registered with the bootstrap
//! server ([`look_up`]), or on request from a broker, a port registered there
//! whose receiver hands out the send rights it publishes, each under a 64-bit
//! id ([`request_shared_port`]). [`broker`] is this process's own broker.

use core::{
    ffi::{CStr, c_char, c_int},
    fmt,
    mem::ManuallyDrop,
};

use crate::LOG_TARGET;

/// `TASK_BOOTSTRAP_PORT` of `<mach/task_special_ports.h>`, the bootstrap server's port.
const TASK_BOOTSTRAP_PORT: c_int = 4;

/// `MACH_PORT_NULL` as a port name; `libc` types it as `i32`.
const MACH_PORT_NULL: libc::mach_port_t = libc::MACH_PORT_NULL.cast_unsigned();
/// `MACH_PORT_DEAD` of `<mach/port.h>`, the name a right to a destroyed port arrives as.
const MACH_PORT_DEAD: libc::mach_port_t = !0;
/// `MACH_PORT_RIGHT_RECEIVE` of `<mach/port.h>`.
const MACH_PORT_RIGHT_RECEIVE: u32 = 1;

/// `MACH_MSG_TYPE_PORT_SEND` of `<mach/message.h>`: a send right as a receiver gets it.
const MACH_MSG_TYPE_PORT_SEND: u8 = 17;
/// `MACH_MSG_TYPE_PORT_SEND_ONCE` of `<mach/message.h>`: a send-once right as a receiver gets it.
const MACH_MSG_TYPE_PORT_SEND_ONCE: u32 = 18;
/// `MACH_MSG_TYPE_MOVE_SEND_ONCE` of `<mach/message.h>`, which a send-once right is sent as.
const MACH_MSG_TYPE_MOVE_SEND_ONCE: u32 = 18;
/// `MACH_MSG_TYPE_COPY_SEND` of `<mach/message.h>`.
const MACH_MSG_TYPE_COPY_SEND: u32 = 19;
/// `MACH_MSG_TYPE_MAKE_SEND` of `<mach/message.h>`.
const MACH_MSG_TYPE_MAKE_SEND: u32 = 20;
/// `MACH_MSG_TYPE_MAKE_SEND_ONCE` of `<mach/message.h>`.
const MACH_MSG_TYPE_MAKE_SEND_ONCE: u32 = 21;
/// `MACH_MSGH_BITS_COMPLEX` of `<mach/message.h>`: the body carries descriptors.
const MACH_MSGH_BITS_COMPLEX: u32 = 0x8000_0000;
/// `MACH_MSG_PORT_DESCRIPTOR` of `<mach/message.h>`.
const MACH_MSG_PORT_DESCRIPTOR: u8 = 0;

/// `MACH_SEND_MSG` of `<mach/message.h>`.
const MACH_SEND_MSG: c_int = 0x1;
/// `MACH_RCV_MSG` of `<mach/message.h>`.
const MACH_RCV_MSG: c_int = 0x2;
/// `MACH_SEND_TIMEOUT` of `<mach/message.h>`.
const MACH_SEND_TIMEOUT: c_int = 0x10;
/// `MACH_RCV_TIMEOUT` of `<mach/message.h>`.
const MACH_RCV_TIMEOUT: c_int = 0x100;
/// `MACH_MSG_MASK` of `<mach/message.h>`: the bits a return code carries beside its value.
const MACH_MSG_MASK: c_int = 0x3e00;
/// What every `MACH_SEND_*` return code of `<mach/message.h>` is, its low byte aside.
const MACH_SEND_ERROR_BASE: c_int = 0x1000_0000;

/// `msgh_id` of a request to a broker.
const BROKER_REQUEST_ID: c_int = 0x4458_4d01;
/// `msgh_id` of a broker's reply.
const BROKER_REPLY_ID: c_int = 0x4458_4d02;
/// `msgh_size` of a broker's reply: the header, the descriptor count and one port descriptor.
const BROKER_REPLY_SIZE: u32 = 40;
/// How long a request waits to be sent, and then for the reply, in milliseconds.
const BROKER_TIMEOUT_MS: u32 = 2000;

const _: () = assert!(size_of::<BrokerRequest>() == 32);
const _: () = assert!(size_of::<BrokerReply>() == 48);

// macOS interfaces absent or deprecated in libc, provided by libSystem.
unsafe extern "C" {
    /// This task's own port name, the value `mach_task_self()` expands to.
    ///
    /// libSystem writes it while the process starts, before this crate is
    /// loaded, and again in the child of a `fork`, before `fork` returns
    /// there. A write after Rust code has run makes it mutable in Rust's
    /// terms, so it is declared `mut` and only ever read.
    static mut mach_task_self_: libc::mach_port_t;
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
    /// Register the send right `port` with the bootstrap server under `name`.
    fn bootstrap_register2(
        bootstrap: libc::mach_port_t,
        name: *const c_char,
        port: libc::mach_port_t,
        flags: u64,
    ) -> libc::kern_return_t;
    /// Give this task the right `right_type` makes from `right` under the name `name`.
    fn mach_port_insert_right(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
        right: libc::mach_port_t,
        right_type: u32,
    ) -> libc::kern_return_t;
    fn mach_port_allocate(
        task: libc::mach_port_t,
        right: u32,
        name: *mut libc::mach_port_t,
    ) -> libc::kern_return_t;
    fn mach_port_mod_refs(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
        right: u32,
        delta: c_int,
    ) -> libc::kern_return_t;
    fn mach_msg(
        msg: *mut MessageHeader,
        option: c_int,
        send_size: u32,
        rcv_size: u32,
        rcv_name: libc::mach_port_t,
        timeout: u32,
        notify: libc::mach_port_t,
    ) -> libc::kern_return_t;
    /// Give back every right a received message carries, its destination aside.
    fn mach_msg_destroy(msg: *mut MessageHeader);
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
/// A plain load of the word libSystem keeps it in: no call, no lock and no
/// allocation, so a signal handler may ask.
pub fn task_self() -> libc::mach_port_t {
    // SAFETY: libSystem writes the word only at process start, before this
    // crate is loaded, and in a `fork` child before `fork` returns, while the
    // child runs no thread but the forking one. No read races a write.
    unsafe { (&raw const mach_task_self_).read() }
}

/// The send right the bootstrap server holds under the service name `name`.
///
/// # Errors
///
/// The call that failed and the status it answered; see [`LookUpError`].
pub fn look_up(name: &CStr) -> Result<SendRight, LookUpError> {
    let bootstrap = bootstrap_port().map_err(LookUpError::BootstrapPort)?;
    let mut port = MACH_PORT_NULL;
    // SAFETY: `name` is NUL-terminated, `bootstrap` a live send right of this
    // task and `port` a live out slot.
    let status = unsafe { bootstrap_look_up(bootstrap.name(), name.as_ptr(), &raw mut port) };
    if status != libc::KERN_SUCCESS {
        return Err(LookUpError::LookUp(status));
    }
    // SAFETY: a successful look-up hands the caller one user reference of the
    // send right it wrote.
    unsafe { SendRight::adopt(port) }.ok_or(LookUpError::LookUp(libc::KERN_INVALID_NAME))
}

/// Why [`look_up`] found no send right: the call that failed, with the status it answered.
///
/// A call that succeeded without naming a port answers `KERN_INVALID_NAME`.
#[derive(Debug, PartialEq, Eq)]
pub enum LookUpError {
    /// `task_get_special_port` gave no bootstrap port.
    BootstrapPort(libc::kern_return_t),
    /// `bootstrap_look_up` gave no port for the name.
    ///
    /// It answers `BOOTSTRAP_UNKNOWN_SERVICE` when nothing is registered
    /// under the name.
    LookUp(libc::kern_return_t),
}

impl fmt::Display for LookUpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BootstrapPort(status) => {
                write!(
                    f,
                    "task_get_special_port(TASK_BOOTSTRAP_PORT) failed ({status:#x})"
                )
            }
            Self::LookUp(status) => write!(f, "bootstrap_look_up failed ({status:#x})"),
        }
    }
}

/// The send right the broker registered under `service` publishes under `id`.
///
/// One `mach_msg` sends the request and waits for the reply, each half for
/// at most `BROKER_TIMEOUT_MS`, on a receive right made for this request
/// alone. The broker answers on a thread of its own, so the caller may be any
/// thread, the broker's own process included. The broker's send right and the
/// reply's receive right are given back before the call returns, whatever it
/// returns; destroying the receive right also drops a reply that arrives
/// after the wait, and the rights of a request the kernel hands back after a
/// failed send are given back too.
///
/// # Errors
///
/// The step that failed and the status it answered; see [`RequestError`].
pub fn request_shared_port(service: &CStr, id: u64) -> Result<SendRight, RequestError> {
    let broker = look_up(service).map_err(RequestError::LookUp)?;
    request(broker, id, BROKER_TIMEOUT_MS)
}

/// Why [`request_shared_port`] got no send right: the step that failed, with its status.
#[derive(Debug, PartialEq, Eq)]
pub enum RequestError {
    /// The broker's service name gave no send right.
    LookUp(LookUpError),
    /// `mach_port_allocate` gave no receive right for the reply.
    Allocate(libc::kern_return_t),
    /// `mach_msg` failed to send the request or to receive the reply.
    ///
    /// `MACH_SEND_INVALID_DEST` when the broker's receiver is gone, and
    /// `MACH_SEND_TIMED_OUT` or `MACH_RCV_TIMED_OUT` when the broker did not
    /// answer in time.
    Message(libc::kern_return_t),
    /// The reply is not a broker's answer: the first field that says so, and its value.
    InvalidReply { field: &'static str, value: u32 },
    /// The broker answered `MACH_PORT_NULL`: it publishes nothing under the id.
    NotPublished,
}

impl fmt::Display for RequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LookUp(error) => write!(f, "looking up the broker: {error}"),
            Self::Allocate(status) => write!(
                f,
                "mach_port_allocate(MACH_PORT_RIGHT_RECEIVE) failed ({status:#x})"
            ),
            Self::Message(status) => write!(f, "mach_msg failed ({status:#x})"),
            Self::InvalidReply { field, value } => {
                write!(f, "the broker's reply has {field} {value:#x}")
            }
            Self::NotPublished => write!(f, "the broker publishes nothing under the id"),
        }
    }
}

/// The send right of this task's bootstrap port.
///
/// # Errors
///
/// The status `task_get_special_port` answered, or `KERN_INVALID_NAME` when
/// it succeeded without naming a port.
fn bootstrap_port() -> Result<SendRight, libc::kern_return_t> {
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

/// The send right `broker`'s receiver publishes under `id`, each half waiting `timeout_ms`.
///
/// Everything [`request_shared_port`] does after the look-up; `broker` is
/// given back once `mach_msg` returns.
fn request(broker: SendRight, id: u64, timeout_ms: u32) -> Result<SendRight, RequestError> {
    let reply = ReceiveRight::allocate().map_err(RequestError::Allocate)?;
    let mut message = BrokerMessage {
        request: ManuallyDrop::new(BrokerRequest {
            header: MessageHeader {
                bits: MACH_MSG_TYPE_COPY_SEND | (MACH_MSG_TYPE_MAKE_SEND_ONCE << 8),
                size: u32::try_from(size_of::<BrokerRequest>()).expect("32 fits u32"),
                remote_port: broker.name(),
                local_port: reply.name(),
                voucher_port: MACH_PORT_NULL,
                id: BROKER_REQUEST_ID,
            },
            id,
        }),
    };
    // SAFETY: `message` is a live buffer of `BrokerMessage`'s size that starts
    // with the request's header, which names a live send right and a live
    // receive right of this task; the receive writes at most its size.
    let status = unsafe {
        mach_msg(
            (&raw mut message).cast::<MessageHeader>(),
            MACH_SEND_MSG | MACH_RCV_MSG | MACH_SEND_TIMEOUT | MACH_RCV_TIMEOUT,
            u32::try_from(size_of::<BrokerRequest>()).expect("32 fits u32"),
            u32::try_from(size_of::<BrokerMessage>()).expect("48 fits u32"),
            reply.name(),
            timeout_ms,
            MACH_PORT_NULL,
        )
    };
    // SAFETY: the buffer holds the header of the request `mach_msg` answered
    // `status` for, as sent or as the kernel wrote it back.
    unsafe { release_if_returned(status, (&raw mut message).cast::<MessageHeader>()) };
    drop(broker);
    if status != libc::KERN_SUCCESS {
        return Err(RequestError::Message(status));
    }
    // SAFETY: a successful receive wrote a message into the buffer, and every
    // field of `BrokerReply` is an integer, valid for any bytes.
    let checked = check_reply(unsafe { &message.reply });
    if matches!(checked, Err(RequestError::InvalidReply { .. })) {
        // SAFETY: the buffer holds the message the receive wrote, whose rights
        // this task now owns and nothing else gives back.
        unsafe { mach_msg_destroy((&raw mut message).cast::<MessageHeader>()) };
    }
    let name = checked?;
    // SAFETY: a valid reply carries one user reference of the send right it
    // names, which the receive handed this task.
    unsafe { SendRight::adopt(name) }.ok_or(RequestError::NotPublished)
}

/// Give back the rights of the request at `header` if the kernel handed it back.
///
/// # Safety
///
/// `header` points to the header of the request whose `mach_msg` answered
/// `status`, as this task sent it or as the kernel wrote it back.
unsafe fn release_if_returned(status: libc::kern_return_t, header: *mut MessageHeader) {
    // SAFETY: `header` points to a live header (the caller's contract).
    let bits = unsafe { header.read() }.bits;
    if returned_to_sender(status, bits) {
        // SAFETY: the kernel wrote this header back, and its rights are this
        // task's to give back.
        unsafe { release_returned_header(header) };
    }
}

/// Whether a `mach_msg` that answered `status` handed back the request whose header has `bits`.
///
/// A send that fails after the kernel took the message in returns it to the
/// sender, rewriting the header: its rights come back to this task under the
/// header's names, destination and reply not swapped, and the destination's
/// disposition reads `MACH_MSG_TYPE_PORT_SEND` where the request sent
/// `MACH_MSG_TYPE_COPY_SEND`. A send that fails before that leaves the header
/// as it was sent. So a send-side status with a rewritten destination
/// disposition is a returned request, whichever send error it is; a
/// receive-side status never is, since its send succeeded.
fn returned_to_sender(status: libc::kern_return_t, bits: u32) -> bool {
    let send_side = (status & !MACH_MSG_MASK & !0xff) == MACH_SEND_ERROR_BASE;
    send_side && bits & 0x1f == u32::from(MACH_MSG_TYPE_PORT_SEND)
}

/// Give back the rights in the header of a message the kernel returned to its sender.
///
/// `mach_msg_destroy` gives back the destination and the voucher. It reads the
/// reply port as the receiving port of a received message, which holds no
/// right, so the reply right the returned header carries is deallocated here.
///
/// # Safety
///
/// `header` points to the header of a message a send returned to this task
/// (`returned_to_sender`), whose rights nothing else gives back.
unsafe fn release_returned_header(header: *mut MessageHeader) {
    // SAFETY: `header` points to a live header the kernel wrote (the caller's
    // contract), and every field is an integer.
    let returned = unsafe { header.read() };
    let reply = returned.local_port;
    // SAFETY: the header's destination and voucher rights are this task's,
    // and nothing else gives them back (the caller's contract).
    unsafe { mach_msg_destroy(header) };
    let reply_type = (returned.bits >> 8) & 0x1f;
    let carries_right = reply_type == u32::from(MACH_MSG_TYPE_PORT_SEND)
        || reply_type == MACH_MSG_TYPE_PORT_SEND_ONCE;
    if !carries_right || reply == MACH_PORT_NULL || reply == MACH_PORT_DEAD {
        return;
    }
    // SAFETY: the returned header carries one user reference of the reply
    // right `reply`, and this is its one deallocation.
    let status = unsafe { mach_port_deallocate(task_self(), reply) };
    if status != libc::KERN_SUCCESS {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "mach: mach_port_deallocate({reply:#x}) of a returned reply right failed \
             ({status:#x}); one reference stays held"
        );
    }
}

/// A receive right this task allocated, destroyed when it drops.
///
/// Destroying it drops every message still queued on it, and a send-once
/// right to it that is used later reaches no one.
struct ReceiveRight {
    name: libc::mach_port_t,
}

impl ReceiveRight {
    /// A new port whose receive right this task holds.
    fn allocate() -> Result<Self, libc::kern_return_t> {
        let mut name = MACH_PORT_NULL;
        // SAFETY: a Mach call on this task, `name` a live out slot.
        let status =
            unsafe { mach_port_allocate(task_self(), MACH_PORT_RIGHT_RECEIVE, &raw mut name) };
        if status != libc::KERN_SUCCESS {
            return Err(status);
        }
        Ok(Self { name })
    }

    const fn name(&self) -> libc::mach_port_t {
        self.name
    }

    /// A send right to this port, made from the receive right.
    fn make_send(&self) -> Result<SendRight, libc::kern_return_t> {
        // SAFETY: a Mach call on this task, which holds the receive right `name`.
        let status = unsafe {
            mach_port_insert_right(task_self(), self.name, self.name, MACH_MSG_TYPE_MAKE_SEND)
        };
        if status != libc::KERN_SUCCESS {
            return Err(status);
        }
        // SAFETY: the call above made the send right whose user reference the
        // right takes over.
        unsafe { SendRight::adopt(self.name) }.ok_or(libc::KERN_INVALID_NAME)
    }
}

impl Drop for ReceiveRight {
    fn drop(&mut self) {
        // SAFETY: this task holds the receive right `name` since `allocate`,
        // and this is its one destruction.
        let status =
            unsafe { mach_port_mod_refs(task_self(), self.name, MACH_PORT_RIGHT_RECEIVE, -1) };
        if status != libc::KERN_SUCCESS {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "mach: destroying the receive right {:#x} failed ({status:#x}); the port stays",
                self.name
            );
        }
    }
}

/// `mach_msg_header_t` of `<mach/message.h>`.
#[repr(C)]
struct MessageHeader {
    bits: u32,
    size: u32,
    remote_port: libc::mach_port_t,
    local_port: libc::mach_port_t,
    voucher_port: libc::mach_port_t,
    id: c_int,
}

/// A request for the send right a broker publishes under `id`.
#[repr(C)]
struct BrokerRequest {
    header: MessageHeader,
    id: u64,
}

/// `mach_msg_port_descriptor_t` of `<mach/message.h>`; `kind` is its `type`.
#[repr(C)]
struct PortDescriptor {
    name: libc::mach_port_t,
    pad1: u32,
    pad2: u16,
    disposition: u8,
    kind: u8,
}

/// A broker's reply as this task receives it, with room for the trailer the kernel appends.
#[repr(C)]
struct BrokerReply {
    header: MessageHeader,
    descriptor_count: u32,
    port: PortDescriptor,
    trailer: [u32; 2],
}

/// The buffer of one request: the request goes out of it and the reply comes back into it.
#[repr(C)]
union BrokerMessage {
    request: ManuallyDrop<BrokerRequest>,
    reply: ManuallyDrop<BrokerReply>,
}

/// The send right `reply` carries, or why it is no broker's answer.
///
/// `MACH_PORT_NULL` is the broker's answer that it publishes nothing under
/// the id; every other check failed is an [`RequestError::InvalidReply`]
/// naming the first field that failed it.
fn check_reply(reply: &BrokerReply) -> Result<libc::mach_port_t, RequestError> {
    let header = &reply.header;
    let port = &reply.port;
    let fault = if header.id != BROKER_REPLY_ID {
        Some(("msgh_id", header.id.cast_unsigned()))
    } else if header.bits & MACH_MSGH_BITS_COMPLEX == 0 {
        Some(("msgh_bits", header.bits))
    } else if header.size != BROKER_REPLY_SIZE {
        Some(("msgh_size", header.size))
    } else if reply.descriptor_count != 1 {
        Some(("msgh_descriptor_count", reply.descriptor_count))
    } else if port.kind != MACH_MSG_PORT_DESCRIPTOR {
        Some(("descriptor type", u32::from(port.kind)))
    } else if port.disposition != MACH_MSG_TYPE_PORT_SEND {
        Some(("descriptor disposition", u32::from(port.disposition)))
    } else if port.name == MACH_PORT_DEAD {
        Some(("port name", port.name))
    } else {
        None
    };
    match fault {
        Some((field, value)) => Err(RequestError::InvalidReply { field, value }),
        None if port.name == MACH_PORT_NULL => Err(RequestError::NotPublished),
        None => Ok(port.name),
    }
}

pub mod broker;

#[cfg(test)]
mod tests;
