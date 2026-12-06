//! A broker of the test's own, registered under a random name and served on a thread.
//!
//! Each test leaks its broker and the thread serving it, as the process's
//! broker is leaked; the registration goes when the test process exits.

use std::thread;

use super::{
    super::{RequestError, request_shared_port},
    *,
};

/// A registered broker served on a thread of its own.
fn served() -> &'static Broker {
    let broker = &*Box::leak(Box::new(
        Broker::register(random_suffix()).expect("a broker registers"),
    ));
    thread::spawn(move || broker.serve());
    broker
}

/// A new port and a send right to it, the right a texture's port stands in for.
fn port() -> (ReceiveRight, SendRight) {
    let port = ReceiveRight::allocate().expect("a receive right");
    let send = port.make_send().expect("a send right");
    (port, send)
}

#[test]
fn a_published_right_is_answered_with_a_copy_of_itself() {
    let broker = served();
    let (_port, send) = port();
    let name = send.name();
    let id = broker.publish(send);
    let answered = request_shared_port(&broker.service, id).expect("the broker answers");
    assert_eq!(
        answered.name(),
        name,
        "a copy of a right of this task has its name"
    );
}

#[test]
fn an_unpublished_or_revoked_id_answers_nothing() {
    let broker = served();
    let (_port, send) = port();
    let id = broker.publish(send);
    assert_eq!(
        request_shared_port(&broker.service, id + 1).err(),
        Some(RequestError::NotPublished)
    );
    broker.revoke(id);
    assert_eq!(
        request_shared_port(&broker.service, id).err(),
        Some(RequestError::NotPublished)
    );
}

#[test]
fn each_publish_takes_a_new_id() {
    let broker = served();
    let (_first_port, first) = port();
    let (_second_port, second) = port();
    let first = broker.publish(first);
    broker.revoke(first);
    let second = broker.publish(second);
    assert_ne!(first, second);
}

#[test]
fn a_name_is_the_service_an_underscore_and_the_id_in_hex() {
    let broker = served();
    let name = broker.name(0x0123_4567_89ab_cdef);
    let service = broker.service.as_bytes();
    assert_eq!(service.len(), SERVICE_LEN);
    assert!(service.starts_with(SERVICE_PREFIX.as_bytes()));
    assert_eq!(&name[..SERVICE_LEN], service);
    assert_eq!(&name[SERVICE_LEN..NAME_LEN], b"_0123456789abcdef");
    assert!(name[NAME_LEN..].iter().all(|&byte| byte == 0));
}

/// A message that is no request is dropped with its rights, and the next request is answered.
#[test]
fn a_message_that_is_no_request_is_dropped_and_serving_goes_on() {
    let broker = served();
    let to_broker = broker.port.make_send().expect("a send right to the broker");
    let size = u32::try_from(size_of::<MessageHeader>()).expect("24 fits u32");
    let mut stray = MessageHeader {
        bits: MACH_MSG_TYPE_COPY_SEND,
        size,
        remote_port: to_broker.name(),
        local_port: MACH_PORT_NULL,
        voucher_port: MACH_PORT_NULL,
        id: BROKER_REQUEST_ID + 7,
    };
    // SAFETY: `stray` is a live header-only message naming a live send right
    // of this task.
    let status = unsafe {
        mach_msg(
            &raw mut stray,
            MACH_SEND_MSG | MACH_SEND_TIMEOUT,
            size,
            0,
            MACH_PORT_NULL,
            REPLY_TIMEOUT_MS,
            MACH_PORT_NULL,
        )
    };
    assert_eq!(status, libc::KERN_SUCCESS, "the stray message is sent");
    let (_port, send) = port();
    let name = send.name();
    let id = broker.publish(send);
    let answered = request_shared_port(&broker.service, id).expect("the broker answers");
    assert_eq!(answered.name(), name);
}

#[test]
fn only_a_message_of_a_request_shape_is_a_request() {
    let request = MessageHeader {
        bits: MACH_MSG_TYPE_PORT_SEND_ONCE,
        size: 32,
        remote_port: 0x103,
        local_port: MACH_PORT_NULL,
        voucher_port: MACH_PORT_NULL,
        id: BROKER_REQUEST_ID,
    };
    assert!(is_request(&request));
    for (field, header) in [
        (
            "id",
            MessageHeader {
                id: BROKER_REPLY_ID,
                ..request
            },
        ),
        (
            "complex bit",
            MessageHeader {
                bits: request.bits | MACH_MSGH_BITS_COMPLEX,
                ..request
            },
        ),
        (
            "size",
            MessageHeader {
                size: 24,
                ..request
            },
        ),
        (
            "reply disposition",
            MessageHeader {
                bits: u32::from(super::super::MACH_MSG_TYPE_PORT_SEND),
                ..request
            },
        ),
        (
            "reply port",
            MessageHeader {
                remote_port: MACH_PORT_NULL,
                ..request
            },
        ),
    ] {
        assert!(!is_request(&header), "{field}");
    }
}
