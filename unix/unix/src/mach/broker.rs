//! The broker through which this process hands out the ports of the textures it shares.
//!
//! A texture a D3D9 device shares is named by the Mach port of its
//! `MTLSharedTextureHandle`. Its D3DKMT record carries a name for that port
//! in the broker form, `DXMT_shared_v2_<broker>_<id>`, which every runtime
//! that opens shared textures resolves: the first 31 bytes are the service
//! name of a port this process registers with the bootstrap server once, and
//! `<id>` the 64-bit id it publishes the texture's port under. A runtime that
//! opens the texture sends the broker a request for the id ([`super::request_shared_port`]
//! is that request) and receives a copy of the published send right in the
//! reply. One registration serves every texture, so the process leaves one
//! bootstrap name behind it, which goes with its receive right when the
//! process exits.
//!
//! [`Broker::serve`] answers the requests on a thread of its own that blocks
//! in `mach_msg` for the life of the process.

use std::{
    ffi::CString,
    sync::{
        LazyLock, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use mtld3d_shared::SHARED_TEXTURE_NAME_LEN;
use rustc_hash::FxHashMap;

use super::{
    BROKER_REPLY_ID, BROKER_REPLY_SIZE, BROKER_REQUEST_ID, BrokerReply, BrokerRequest,
    MACH_MSG_PORT_DESCRIPTOR, MACH_MSG_TYPE_COPY_SEND, MACH_MSG_TYPE_MOVE_SEND_ONCE,
    MACH_MSG_TYPE_PORT_SEND_ONCE, MACH_MSGH_BITS_COMPLEX, MACH_PORT_NULL, MACH_RCV_MSG,
    MACH_SEND_MSG, MACH_SEND_TIMEOUT, MessageHeader, PortDescriptor, ReceiveRight, SendRight,
    bootstrap_port, bootstrap_register2, mach_msg, mach_msg_destroy,
};
use crate::{
    LOG_TARGET,
    scheduling::{self, ThreadClass},
};

/// What a broker's service name starts with.
pub const SERVICE_PREFIX: &str = "DXMT_shared_v2_";
/// Bytes of a broker's service name: the prefix and the broker's 16 hex digits.
pub const SERVICE_LEN: usize = SERVICE_PREFIX.len() + 16;
/// Bytes of a broker-form name: the service name, `_` and the id's 16 hex digits.
pub const NAME_LEN: usize = SERVICE_LEN + 1 + 16;
/// How long a reply waits to be sent, in milliseconds.
const REPLY_TIMEOUT_MS: u32 = 2000;
/// `MACH_RCV_TOO_LARGE` of `<mach/message.h>`: a message past the buffer, which the kernel drops.
const MACH_RCV_TOO_LARGE: libc::kern_return_t = 0x1000_4004;
/// `MACH_RCV_INTERRUPTED` of `<mach/message.h>`.
const MACH_RCV_INTERRUPTED: libc::kern_return_t = 0x1000_4005;

const _: () = assert!(SERVICE_LEN == 31 && NAME_LEN == 48);
const _: () = assert!(NAME_LEN < SHARED_TEXTURE_NAME_LEN);
const _: () = assert!(size_of::<ReceivedRequest>() == 40);

/// The process's broker, started on the first call; `None` when it could not start.
pub fn broker() -> Option<&'static Broker> {
    /// This process's broker, started at the first publish; `None` when it did not start.
    ///
    /// A static because the resource is process-wide: one bootstrap
    /// registration and one serving thread answer for every texture any device
    /// of the process shares, and the names the textures' records carry stay
    /// valid for as long as the process runs. A broker that failed to register
    /// is kept as `None`, logged once, and no texture is shared.
    static BROKER: LazyLock<Option<&'static Broker>> = LazyLock::new(Broker::start);
    *BROKER
}

/// A registered port whose receiver hands out the send rights published to it.
pub struct Broker {
    /// The service name, `DXMT_shared_v2_<16 lowercase hex digits>`.
    service: CString,
    /// The broker's port; requests arrive here.
    port: ReceiveRight,
    /// The send right the registration copied, kept so the registration names a live right.
    _registered: SendRight,
    /// The published send rights, by id.
    published: Mutex<FxHashMap<u64, SendRight>>,
    /// The id the next publish takes; ids start at 1 and are never reused.
    next_id: AtomicU64,
}

impl Broker {
    /// Register a broker and start the thread that serves it, leaking it for the process.
    fn start() -> Option<&'static Self> {
        let broker = match Self::register(random_suffix()) {
            Ok(broker) => &*Box::leak(Box::new(broker)),
            Err(error) => {
                log::error!(target: LOG_TARGET,
                    "shared texture broker: {error}; no texture this process creates is shared");
                return None;
            }
        };
        let started = scheduling::spawn("mtld3d-share-broker", ThreadClass::Work, move || {
            broker.serve();
        });
        if let Err(error) = started {
            log::error!(target: LOG_TARGET,
                "shared texture broker: the serving thread did not start ({error}); no texture \
                 this process creates is shared");
            return None;
        }
        log::info!(target: LOG_TARGET,
            "shared texture broker: registered {:?}", broker.service);
        Some(broker)
    }

    /// A new port registered under `DXMT_shared_v2_<suffix>`, `suffix` as 16 lowercase hex digits.
    ///
    /// # Errors
    ///
    /// The call that failed and the status it answered.
    fn register(suffix: u64) -> Result<Self, String> {
        let service =
            CString::new(format!("{SERVICE_PREFIX}{suffix:016x}")).expect("hex digits hold no NUL");
        let port = ReceiveRight::allocate()
            .map_err(|status| format!("mach_port_allocate failed ({status:#x})"))?;
        let send = port
            .make_send()
            .map_err(|status| format!("mach_port_insert_right failed ({status:#x})"))?;
        let bootstrap = bootstrap_port()
            .map_err(|status| format!("task_get_special_port failed ({status:#x})"))?;
        // SAFETY: `service` is NUL-terminated, and `bootstrap` and `send` are
        // live send rights of this task; the registration copies `send`.
        let status =
            unsafe { bootstrap_register2(bootstrap.name(), service.as_ptr(), send.name(), 0) };
        if status != libc::KERN_SUCCESS {
            return Err(format!(
                "bootstrap_register2({service:?}) failed ({status:#x})"
            ));
        }
        Ok(Self {
            service,
            port,
            _registered: send,
            published: Mutex::new(FxHashMap::default()),
            next_id: AtomicU64::new(1),
        })
    }

    /// Publish `right` and return the id a request names it by.
    pub fn publish(&self, right: SendRight) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.lock().insert(id, right);
        id
    }

    /// Stop publishing the right under `id` and give it back; an unknown id is ignored.
    pub fn revoke(&self, id: u64) {
        let right = self.lock().remove(&id);
        drop(right);
    }

    /// The NUL-terminated broker-form name of `id`, as a shared texture's record carries it.
    pub fn name(&self, id: u64) -> [u8; SHARED_TEXTURE_NAME_LEN] {
        let text = format!(
            "{}_{id:016x}",
            self.service.to_str().expect("an ASCII name")
        );
        let mut name = [0; SHARED_TEXTURE_NAME_LEN];
        name[..text.len()].copy_from_slice(text.as_bytes());
        name
    }

    /// Answer requests until the port fails.
    ///
    /// A message that is no request is dropped with the rights it carries. A
    /// receive that fails for any reason but an oversized or interrupted
    /// message ends the thread, logged once; the names already published stay
    /// unanswered from then on.
    fn serve(&self) {
        loop {
            let mut message = ReceivedRequest::empty();
            // SAFETY: `message` is a live buffer of the size given, and the
            // broker's receive right is this task's.
            let status = unsafe {
                mach_msg(
                    (&raw mut message).cast::<MessageHeader>(),
                    MACH_RCV_MSG,
                    0,
                    u32::try_from(size_of::<ReceivedRequest>()).expect("40 fits u32"),
                    self.port.name(),
                    0,
                    MACH_PORT_NULL,
                )
            };
            match status {
                libc::KERN_SUCCESS => self.answer(&mut message),
                MACH_RCV_TOO_LARGE | MACH_RCV_INTERRUPTED => {}
                _ => {
                    log::error!(target: LOG_TARGET,
                        "shared texture broker: receiving failed ({status:#x}); the broker stops \
                         answering");
                    return;
                }
            }
        }
    }

    /// Answer the request `message` holds, or drop it when it is none.
    fn answer(&self, message: &mut ReceivedRequest) {
        let header = &message.request.header;
        if !is_request(header) {
            mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                "shared texture broker: dropped a message with id {:#x}, size {} and bits {:#x}, \
                 which is no request", header.id, header.size, header.bits);
            // SAFETY: the buffer holds the message the receive wrote, whose
            // rights this task now owns and nothing else gives back.
            unsafe { mach_msg_destroy((&raw mut *message).cast::<MessageHeader>()) };
            return;
        }
        let published = self.lock();
        let name = published
            .get(&message.request.id)
            .map_or(MACH_PORT_NULL, SendRight::name);
        let mut reply = reply_to(header.remote_port, name);
        // SAFETY: `reply` is a live message of the size given, whose header
        // names the send-once right the request carried and whose descriptor
        // names a send right of this task, kept live by the held lock, or
        // `MACH_PORT_NULL`.
        let status = unsafe {
            mach_msg(
                (&raw mut reply).cast::<MessageHeader>(),
                MACH_SEND_MSG | MACH_SEND_TIMEOUT,
                BROKER_REPLY_SIZE,
                0,
                MACH_PORT_NULL,
                REPLY_TIMEOUT_MS,
                MACH_PORT_NULL,
            )
        };
        drop(published);
        if status != libc::KERN_SUCCESS {
            mtld3d_shared::log_once_warn!(target: LOG_TARGET,
                "shared texture broker: sending a reply failed ({status:#x}); the requester gets \
                 none");
            // SAFETY: an unsent reply, or one the kernel handed back, holds the
            // send-once right this task still owns; `mach_msg_destroy` gives
            // it back and leaves the copied descriptor's right alone, or gives
            // back the copy a returned reply carries.
            unsafe { mach_msg_destroy((&raw mut reply).cast::<MessageHeader>()) };
        }
    }

    fn lock(&self) -> MutexGuard<'_, FxHashMap<u64, SendRight>> {
        self.published
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// A request as a broker receives it, with room for the trailer the kernel appends.
#[repr(C)]
pub(super) struct ReceivedRequest {
    pub(super) request: BrokerRequest,
    pub(super) trailer: [u32; 2],
}

impl ReceivedRequest {
    /// A zeroed buffer for one receive.
    pub(super) const fn empty() -> Self {
        Self {
            request: BrokerRequest {
                header: MessageHeader {
                    bits: 0,
                    size: 0,
                    remote_port: MACH_PORT_NULL,
                    local_port: MACH_PORT_NULL,
                    voucher_port: MACH_PORT_NULL,
                    id: 0,
                },
                id: 0,
            },
            trailer: [0; 2],
        }
    }
}

/// Whether the received `header` is a request: its id, its size and a send-once reply right.
fn is_request(header: &MessageHeader) -> bool {
    header.id == BROKER_REQUEST_ID
        && header.bits & MACH_MSGH_BITS_COMPLEX == 0
        && header.size == u32::try_from(size_of::<BrokerRequest>()).expect("32 fits u32")
        && header.bits & 0x1f == MACH_MSG_TYPE_PORT_SEND_ONCE
        && header.remote_port != MACH_PORT_NULL
}

/// The reply to the send-once right `reply_port` that carries a copy of the send right `name`.
fn reply_to(reply_port: libc::mach_port_t, name: libc::mach_port_t) -> BrokerReply {
    BrokerReply {
        header: MessageHeader {
            bits: MACH_MSGH_BITS_COMPLEX | MACH_MSG_TYPE_MOVE_SEND_ONCE,
            size: BROKER_REPLY_SIZE,
            remote_port: reply_port,
            local_port: MACH_PORT_NULL,
            voucher_port: MACH_PORT_NULL,
            id: BROKER_REPLY_ID,
        },
        descriptor_count: 1,
        port: PortDescriptor {
            name,
            pad1: 0,
            pad2: 0,
            disposition: u8::try_from(MACH_MSG_TYPE_COPY_SEND).expect("19 fits u8"),
            kind: MACH_MSG_PORT_DESCRIPTOR,
        },
        trailer: [0; 2],
    }
}

/// 64 random bits for the broker's service name, so no two processes register one name.
fn random_suffix() -> u64 {
    // SAFETY: `arc4random` takes no argument and cannot fail.
    let high = unsafe { libc::arc4random() };
    // SAFETY: as above.
    let low = unsafe { libc::arc4random() };
    (u64::from(high) << 32) | u64::from(low)
}

#[cfg(test)]
mod tests;
