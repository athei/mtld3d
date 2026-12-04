//! Bootstrap look-ups, and requests to a broker the test registers and answers.
//!
//! Each broker is registered under a name of its own, made of the process id
//! and the test's label. The test process holds the broker port's receive
//! right, so the registration goes when the right is destroyed or the process
//! exits, and the broker answers in the requester's own process, as a
//! producer of the same process does.

use std::{
    ffi::CString,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use super::*;

/// `BOOTSTRAP_UNKNOWN_SERVICE` of `<bootstrap.h>`.
const BOOTSTRAP_UNKNOWN_SERVICE: libc::kern_return_t = 1102;
/// `MACH_PORT_RIGHT_SEND` of `<mach/port.h>`.
const MACH_PORT_RIGHT_SEND: u32 = 0;
/// `MACH_MSG_TYPE_MOVE_SEND_ONCE` of `<mach/message.h>`, which a send-once right arrives as.
const MACH_MSG_TYPE_MOVE_SEND_ONCE: u32 = 18;
/// `MACH_MSG_TYPE_MAKE_SEND` of `<mach/message.h>`.
const MACH_MSG_TYPE_MAKE_SEND: u32 = 20;
/// `MACH_RCV_TIMED_OUT` of `<mach/message.h>`.
const MACH_RCV_TIMED_OUT: libc::kern_return_t = 0x1000_4003;
/// `MACH_SEND_TIMED_OUT` of `<mach/message.h>`.
const MACH_SEND_TIMED_OUT: libc::kern_return_t = 0x1000_0004;
/// `MACH_SEND_INTERRUPTED` of `<mach/message.h>`.
const MACH_SEND_INTERRUPTED: libc::kern_return_t = 0x1000_0007;
/// `MACH_SEND_INVALID_DEST` of `<mach/message.h>`, a failure before the kernel takes the message.
const MACH_SEND_INVALID_DEST: libc::kern_return_t = 0x1000_0003;
/// `MACH_SEND_NO_BUFFER` of `<mach/message.h>`.
const MACH_SEND_NO_BUFFER: libc::kern_return_t = 0x1000_000d;
/// How long a test broker waits for a request, and to send its reply, in milliseconds.
const TEST_BROKER_WAIT_MS: u32 = 10_000;
/// `MACH_PORT_LIMITS_INFO` of `<mach/port.h>`, the flavor that sets a port's queue limit.
const MACH_PORT_LIMITS_INFO: c_int = 1;

unsafe extern "C" {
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
    /// The user references this task holds of one right of the port `name`.
    fn mach_port_get_refs(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
        right: u32,
        refs: *mut u32,
    ) -> libc::kern_return_t;
    /// A right of the type `right_type` makes from the port `name`, under a name it writes.
    fn mach_port_extract_right(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
        right_type: u32,
        right: *mut libc::mach_port_t,
        acquired_type: *mut u32,
    ) -> libc::kern_return_t;
    /// The rights this task holds under `name`; fails for a name it does not hold.
    fn mach_port_type(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
        rights: *mut u32,
    ) -> libc::kern_return_t;
    /// Set one attribute of the port `name`, as the flavor says.
    fn mach_port_set_attributes(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
        flavor: c_int,
        info: *mut u32,
        count: u32,
    ) -> libc::kern_return_t;
}

/// What a test broker answers a request with.
enum Answer {
    /// A reply carrying a copy of the send right of this name.
    Port(libc::mach_port_t),
    /// The reply that publishes nothing, carrying `MACH_PORT_NULL`.
    Null,
    /// A reply carrying a copy of the send right of this name, under another `msgh_id`.
    WrongId(libc::mach_port_t),
    /// No reply: the request is held until the requester has returned.
    Silent,
}

/// The fields of the request a test broker received.
#[derive(Debug, PartialEq, Eq)]
struct Received {
    /// The disposition the reply right arrived with.
    reply_right: u32,
    size: u32,
    msgh_id: c_int,
    id: u64,
}

/// A request as a broker receives it, with room for the trailer the kernel appends.
#[repr(C)]
struct ReceivedRequest {
    request: BrokerRequest,
    trailer: [u32; 2],
}

/// A broker registered under a name of its own, whose receive right the test holds.
///
/// `_registered` is the send right the registration copied. It drops before
/// the receive right, so it is given back as a send right and not as a dead
/// name.
struct TestBroker {
    service: CString,
    _registered: SendRight,
    port: ReceiveRight,
}

impl TestBroker {
    /// A new port registered under `mtld3d-test-broker-<pid>-<label>`.
    fn register(label: &str) -> Self {
        let service = CString::new(format!("mtld3d-test-broker-{}-{label}", std::process::id()))
            .expect("the name holds no NUL");
        let port = ReceiveRight::allocate().expect("a receive right");
        let send = make_send(&port);
        let bootstrap = bootstrap_port().expect("the bootstrap port");
        // SAFETY: `service` is NUL-terminated, and `bootstrap` and `send` are
        // live send rights of this task.
        let status =
            unsafe { bootstrap_register2(bootstrap.name(), service.as_ptr(), send.name(), 0) };
        assert_eq!(status, libc::KERN_SUCCESS, "bootstrap_register2");
        Self {
            service,
            _registered: send,
            port,
        }
    }

    /// Receive one request and answer it as `answer` says.
    ///
    /// A silent broker holds the request, and with it the reply right, until
    /// `release` disconnects, and then destroys it.
    fn answer_one(&self, answer: &Answer, release: &mpsc::Receiver<()>) -> Received {
        let mut message = ReceivedRequest {
            request: BrokerRequest {
                header: empty_header(),
                id: 0,
            },
            trailer: [0; 2],
        };
        // SAFETY: `message` is a live buffer of the size given, and the
        // broker's receive right is this task's.
        let status = unsafe {
            mach_msg(
                (&raw mut message).cast::<MessageHeader>(),
                MACH_RCV_MSG | MACH_RCV_TIMEOUT,
                0,
                u32::try_from(size_of::<ReceivedRequest>()).expect("40 fits u32"),
                self.port.name(),
                TEST_BROKER_WAIT_MS,
                MACH_PORT_NULL,
            )
        };
        assert_eq!(status, libc::KERN_SUCCESS, "the broker receives a request");
        let header = &message.request.header;
        let received = Received {
            reply_right: header.bits & 0x1f,
            size: header.size,
            msgh_id: header.id,
            id: message.request.id,
        };
        let (msgh_id, name) = match *answer {
            Answer::Port(name) => (BROKER_REPLY_ID, name),
            Answer::Null => (BROKER_REPLY_ID, MACH_PORT_NULL),
            Answer::WrongId(name) => (BROKER_REPLY_ID + 1, name),
            Answer::Silent => {
                // Err once the sender is gone, which is what the broker waits for.
                release.recv().ok();
                // SAFETY: the buffer holds the request the receive wrote, whose
                // reply right nothing else gives back.
                unsafe { mach_msg_destroy((&raw mut message).cast::<MessageHeader>()) };
                return received;
            }
        };
        let mut reply = BrokerReply {
            header: MessageHeader {
                bits: MACH_MSGH_BITS_COMPLEX | MACH_MSG_TYPE_MOVE_SEND_ONCE,
                size: BROKER_REPLY_SIZE,
                remote_port: header.remote_port,
                local_port: MACH_PORT_NULL,
                voucher_port: MACH_PORT_NULL,
                id: msgh_id,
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
        };
        // SAFETY: `reply` is a live message of the size given, whose header
        // names the send-once right the request carried and whose descriptor
        // names a send right of this task or `MACH_PORT_NULL`.
        let status = unsafe {
            mach_msg(
                (&raw mut reply).cast::<MessageHeader>(),
                MACH_SEND_MSG | MACH_SEND_TIMEOUT,
                BROKER_REPLY_SIZE,
                0,
                MACH_PORT_NULL,
                TEST_BROKER_WAIT_MS,
                MACH_PORT_NULL,
            )
        };
        assert_eq!(status, libc::KERN_SUCCESS, "the broker sends its reply");
        received
    }
}

/// What one request of `id` to a broker registered as `label`, answering as `answer`, came to.
///
/// The request's result, what the broker received, and how long the request
/// took.
fn exchange(
    label: &str,
    answer: &Answer,
    id: u64,
) -> (Result<SendRight, RequestError>, Received, Duration) {
    let broker = TestBroker::register(label);
    let (release, held) = mpsc::channel::<()>();
    thread::scope(|scope| {
        let broker = &broker;
        let server = scope.spawn(move || broker.answer_one(answer, &held));
        let start = Instant::now();
        let result = request_shared_port(&broker.service, id);
        let elapsed = start.elapsed();
        drop(release);
        let received = server.join().expect("the broker answers");
        (result, received, elapsed)
    })
}

/// A send right to `port`, made from its receive right.
fn make_send(port: &ReceiveRight) -> SendRight {
    // SAFETY: a Mach call on this task, which holds the receive right `port`.
    let status = unsafe {
        mach_port_insert_right(
            task_self(),
            port.name(),
            port.name(),
            MACH_MSG_TYPE_MAKE_SEND,
        )
    };
    assert_eq!(status, libc::KERN_SUCCESS, "mach_port_insert_right");
    // SAFETY: the call above made the send right whose user reference the
    // right takes over.
    unsafe { SendRight::adopt(port.name()) }.expect("a live port is not MACH_PORT_NULL")
}

/// The user references this task holds of the send right `name`.
fn send_refs(name: libc::mach_port_t) -> u32 {
    let mut refs = 0;
    // SAFETY: a Mach call on this task, `refs` a live out slot.
    let status =
        unsafe { mach_port_get_refs(task_self(), name, MACH_PORT_RIGHT_SEND, &raw mut refs) };
    assert_eq!(status, libc::KERN_SUCCESS, "mach_port_get_refs");
    refs
}

/// Fill the queue of `port`: a queue limit of one, and one message on it that nothing receives.
fn fill_queue(port: &ReceiveRight, send: &SendRight) {
    let mut limit = 1u32;
    // SAFETY: a Mach call on this task, which holds the receive right `port`;
    // `limit` is the one word of `mach_port_limits_t`.
    let status = unsafe {
        mach_port_set_attributes(
            task_self(),
            port.name(),
            MACH_PORT_LIMITS_INFO,
            &raw mut limit,
            1,
        )
    };
    assert_eq!(status, libc::KERN_SUCCESS, "mach_port_set_attributes");
    let size = u32::try_from(size_of::<MessageHeader>()).expect("24 fits u32");
    let mut message = MessageHeader {
        bits: MACH_MSG_TYPE_COPY_SEND,
        size,
        remote_port: send.name(),
        ..empty_header()
    };
    // SAFETY: `message` is a live header-only message naming a live send
    // right of this task.
    let status = unsafe {
        mach_msg(
            &raw mut message,
            MACH_SEND_MSG | MACH_SEND_TIMEOUT,
            size,
            0,
            MACH_PORT_NULL,
            0,
            MACH_PORT_NULL,
        )
    };
    assert_eq!(
        status,
        libc::KERN_SUCCESS,
        "the message that fills the queue"
    );
}

/// One more user reference of the send right `name`.
fn add_send_ref(name: libc::mach_port_t) {
    // SAFETY: a Mach call on this task, which holds a send right `name`.
    let status = unsafe { mach_port_mod_refs(task_self(), name, MACH_PORT_RIGHT_SEND, 1) };
    assert_eq!(status, libc::KERN_SUCCESS, "mach_port_mod_refs");
}

/// A send-once right to `port`, under a name of its own.
fn make_send_once(port: &ReceiveRight) -> libc::mach_port_t {
    let mut name = MACH_PORT_NULL;
    let mut acquired = 0;
    // SAFETY: a Mach call on this task, which holds the receive right `port`;
    // both out slots are live.
    let status = unsafe {
        mach_port_extract_right(
            task_self(),
            port.name(),
            MACH_MSG_TYPE_MAKE_SEND_ONCE,
            &raw mut name,
            &raw mut acquired,
        )
    };
    assert_eq!(status, libc::KERN_SUCCESS, "mach_port_extract_right");
    name
}

/// Whether this task holds any right under `name`.
fn holds(name: libc::mach_port_t) -> bool {
    let mut rights = 0;
    // SAFETY: a Mach call on this task, `rights` a live out slot.
    unsafe { mach_port_type(task_self(), name, &raw mut rights) == libc::KERN_SUCCESS }
}

const fn empty_header() -> MessageHeader {
    MessageHeader {
        bits: 0,
        size: 0,
        remote_port: MACH_PORT_NULL,
        local_port: MACH_PORT_NULL,
        voucher_port: MACH_PORT_NULL,
        id: 0,
    }
}

/// A reply as a broker's answer of the send right `name` arrives.
const fn valid_reply(name: libc::mach_port_t) -> BrokerReply {
    BrokerReply {
        header: MessageHeader {
            bits: MACH_MSGH_BITS_COMPLEX,
            size: BROKER_REPLY_SIZE,
            id: BROKER_REPLY_ID,
            ..empty_header()
        },
        descriptor_count: 1,
        port: PortDescriptor {
            name,
            pad1: 0,
            pad2: 0,
            disposition: MACH_MSG_TYPE_PORT_SEND,
            kind: MACH_MSG_PORT_DESCRIPTOR,
        },
        trailer: [0; 2],
    }
}

#[test]
fn an_unknown_name_fails_in_the_look_up_with_unknown_service() {
    let error = look_up(c"mtld3d-test-no-such-service")
        .err()
        .expect("nothing is registered under the name");
    assert_eq!(error, LookUpError::LookUp(BOOTSTRAP_UNKNOWN_SERVICE));
    assert_eq!(error.to_string(), "bootstrap_look_up failed (0x44e)");
}

#[test]
fn each_failed_call_names_itself() {
    assert_eq!(
        LookUpError::BootstrapPort(libc::KERN_INVALID_ARGUMENT).to_string(),
        "task_get_special_port(TASK_BOOTSTRAP_PORT) failed (0x4)"
    );
}

/// The broker gets the request the contract describes and its answer is the right it published.
///
/// The right arrives under the name the port already has in this task, with
/// one more user reference, which dropping the answer gives back.
#[test]
fn a_published_id_answers_with_its_send_right() {
    let texture = ReceiveRight::allocate().expect("a receive right");
    let published = make_send(&texture);
    let before = send_refs(published.name());
    let id = 0x0123_4567_89ab_cdef;

    let (result, received, _) = exchange("published", &Answer::Port(published.name()), id);
    assert_eq!(
        received,
        Received {
            reply_right: MACH_MSG_TYPE_MOVE_SEND_ONCE,
            size: 32,
            msgh_id: BROKER_REQUEST_ID,
            id,
        }
    );
    let answer = result.expect("the broker publishes the id");
    assert_eq!(answer.name(), published.name());
    assert_eq!(send_refs(published.name()), before + 1);
    drop(answer);
    assert_eq!(send_refs(published.name()), before);
}

#[test]
fn an_unpublished_id_answers_null_and_is_refused() {
    let (result, received, _) = exchange("null", &Answer::Null, 7);
    assert_eq!(received.id, 7);
    assert_eq!(result.err(), Some(RequestError::NotPublished));
}

/// A reply under another `msgh_id` is refused, and the right it carries is given back.
#[test]
fn a_reply_with_another_id_is_refused_and_destroyed() {
    let texture = ReceiveRight::allocate().expect("a receive right");
    let published = make_send(&texture);
    let before = send_refs(published.name());

    let (result, _, _) = exchange("wrong-id", &Answer::WrongId(published.name()), 1);
    assert_eq!(
        result.err(),
        Some(RequestError::InvalidReply {
            field: "msgh_id",
            value: 0x4458_4d03,
        })
    );
    assert_eq!(
        send_refs(published.name()),
        before,
        "the refused reply's right is given back"
    );
}

/// A broker that never answers is given up on after the timeout.
#[test]
fn a_broker_that_does_not_answer_times_out() {
    let (result, received, elapsed) = exchange("silent", &Answer::Silent, 3);
    assert_eq!(received.id, 3);
    assert_eq!(
        result.err(),
        Some(RequestError::Message(MACH_RCV_TIMED_OUT))
    );
    assert!(
        elapsed >= Duration::from_millis(u64::from(BROKER_TIMEOUT_MS) - 100),
        "the request waited {elapsed:?}"
    );
}

/// A send the kernel times out comes back to this task, and the request gives its rights back.
///
/// The broker's queue is full, so the send waits out its timeout and the
/// kernel returns the message with the broker's send right and a send-once
/// right to the reply port. The broker name's user references are where they
/// were once the request returns.
#[test]
fn a_send_that_times_out_gives_back_the_rights_it_returns() {
    let broker = ReceiveRight::allocate().expect("a receive right");
    let held = make_send(&broker);
    fill_queue(&broker, &held);
    let before = send_refs(held.name());

    let result = request(make_send(&broker), 9, 50);
    assert_eq!(
        result.err(),
        Some(RequestError::Message(MACH_SEND_TIMED_OUT))
    );
    assert_eq!(
        send_refs(held.name()),
        before,
        "the returned send right is given back"
    );
}

/// A returned header gives back its destination's send right and its reply's send-once right.
///
/// The header is shaped as the kernel writes one back: the destination a
/// received send right, the reply a received send-once right under a name of
/// its own, neither swapped. The reply port's receive right stays.
#[test]
fn a_returned_header_gives_back_both_of_its_rights() {
    let destination = ReceiveRight::allocate().expect("a receive right");
    let held = make_send(&destination);
    let reply = ReceiveRight::allocate().expect("a receive right");
    let before = send_refs(held.name());
    add_send_ref(held.name());
    let once = make_send_once(&reply);
    assert!(holds(once));
    let mut header = MessageHeader {
        bits: u32::from(MACH_MSG_TYPE_PORT_SEND) | (MACH_MSG_TYPE_PORT_SEND_ONCE << 8),
        size: 32,
        remote_port: held.name(),
        local_port: once,
        voucher_port: MACH_PORT_NULL,
        id: BROKER_REQUEST_ID,
    };

    // SAFETY: the header carries one user reference of each right it names,
    // which nothing else gives back.
    unsafe { release_returned_header(&raw mut header) };
    assert_eq!(
        send_refs(held.name()),
        before,
        "the destination's reference"
    );
    assert!(!holds(once), "the reply's send-once right");
    assert!(holds(reply.name()), "the reply port's receive right stays");
}

/// Any send failure whose header the kernel rewrote is a returned request, not only a timeout.
///
/// The header is shaped as in `a_returned_header_gives_back_both_of_its_rights`
/// and comes with `MACH_SEND_NO_BUFFER`; both of its rights are given back.
#[test]
fn a_header_another_send_failure_returned_is_given_back() {
    let destination = ReceiveRight::allocate().expect("a receive right");
    let held = make_send(&destination);
    let reply = ReceiveRight::allocate().expect("a receive right");
    let before = send_refs(held.name());
    add_send_ref(held.name());
    let once = make_send_once(&reply);
    let mut header = MessageHeader {
        bits: u32::from(MACH_MSG_TYPE_PORT_SEND) | (MACH_MSG_TYPE_PORT_SEND_ONCE << 8),
        size: 32,
        remote_port: held.name(),
        local_port: once,
        voucher_port: MACH_PORT_NULL,
        id: BROKER_REQUEST_ID,
    };

    // SAFETY: a live header, shaped as the kernel writes one back, carrying
    // one user reference of each right it names.
    unsafe { release_if_returned(MACH_SEND_NO_BUFFER, &raw mut header) };
    assert_eq!(
        send_refs(held.name()),
        before,
        "the destination's reference"
    );
    assert!(!holds(once), "the reply's send-once right");
    assert!(holds(reply.name()), "the reply port's receive right stays");
}

/// A request header left as it was sent names rights the request still owns, and is not touched.
#[test]
fn a_header_left_as_sent_is_not_given_back() {
    let destination = ReceiveRight::allocate().expect("a receive right");
    let held = make_send(&destination);
    let reply = ReceiveRight::allocate().expect("a receive right");
    let before = send_refs(held.name());
    let mut header = MessageHeader {
        bits: MACH_MSG_TYPE_COPY_SEND | (MACH_MSG_TYPE_MAKE_SEND_ONCE << 8),
        size: 32,
        remote_port: held.name(),
        local_port: reply.name(),
        voucher_port: MACH_PORT_NULL,
        id: BROKER_REQUEST_ID,
    };

    for status in [
        MACH_SEND_INVALID_DEST,
        MACH_SEND_TIMED_OUT,
        MACH_RCV_TIMED_OUT,
    ] {
        // SAFETY: a live header as the request sends it.
        unsafe { release_if_returned(status, &raw mut header) };
        assert_eq!(send_refs(held.name()), before, "status {status:#x}");
        assert!(holds(reply.name()), "status {status:#x}");
    }
}

/// A send-side failure with a rewritten destination disposition is a returned request.
///
/// The bits the kernel may add to a status are masked off. A header still
/// carrying the request's `MACH_MSG_TYPE_COPY_SEND`, a success, and a
/// receive-side failure are not.
#[test]
fn a_returned_request_is_a_send_failure_with_a_rewritten_header() {
    let returned = u32::from(MACH_MSG_TYPE_PORT_SEND) | (MACH_MSG_TYPE_PORT_SEND_ONCE << 8);
    let as_sent = MACH_MSG_TYPE_COPY_SEND | (MACH_MSG_TYPE_MAKE_SEND_ONCE << 8);
    for status in [
        MACH_SEND_TIMED_OUT,
        MACH_SEND_INTERRUPTED,
        MACH_SEND_NO_BUFFER,
        MACH_SEND_TIMED_OUT | 0x2000,
    ] {
        assert!(returned_to_sender(status, returned), "{status:#x}");
        assert!(!returned_to_sender(status, as_sent), "{status:#x}");
    }
    assert!(!returned_to_sender(MACH_SEND_INVALID_DEST, as_sent));
    assert!(!returned_to_sender(libc::KERN_SUCCESS, returned));
    assert!(!returned_to_sender(MACH_RCV_TIMED_OUT, returned));
}

#[test]
fn a_broker_name_nothing_is_registered_under_fails_in_the_look_up() {
    assert_eq!(
        request_shared_port(c"mtld3d-test-no-such-broker", 1).err(),
        Some(RequestError::LookUp(LookUpError::LookUp(
            BOOTSTRAP_UNKNOWN_SERVICE
        )))
    );
}

/// Each check of a reply names the field that failed it; `MACH_PORT_NULL` alone is "not published".
#[test]
fn a_reply_is_checked_field_by_field() {
    let name = 0x1303;
    assert_eq!(check_reply(&valid_reply(name)), Ok(name));
    assert_eq!(
        check_reply(&valid_reply(MACH_PORT_NULL)),
        Err(RequestError::NotPublished)
    );

    let invalid = |field, value| Err(RequestError::InvalidReply { field, value });
    let mut reply = valid_reply(name);
    reply.header.id = BROKER_REQUEST_ID;
    assert_eq!(check_reply(&reply), invalid("msgh_id", 0x4458_4d01));
    let mut reply = valid_reply(name);
    reply.header.bits = 0;
    assert_eq!(check_reply(&reply), invalid("msgh_bits", 0));
    let mut reply = valid_reply(name);
    reply.header.size = 32;
    assert_eq!(check_reply(&reply), invalid("msgh_size", 32));
    let mut reply = valid_reply(name);
    reply.descriptor_count = 2;
    assert_eq!(check_reply(&reply), invalid("msgh_descriptor_count", 2));
    let mut reply = valid_reply(name);
    reply.port.kind = 1;
    assert_eq!(check_reply(&reply), invalid("descriptor type", 1));
    let mut reply = valid_reply(name);
    reply.port.disposition = 18;
    assert_eq!(check_reply(&reply), invalid("descriptor disposition", 18));
    assert_eq!(
        check_reply(&valid_reply(MACH_PORT_DEAD)),
        invalid("port name", MACH_PORT_DEAD)
    );
}

#[test]
fn each_failed_request_step_names_itself() {
    assert_eq!(
        RequestError::LookUp(LookUpError::LookUp(BOOTSTRAP_UNKNOWN_SERVICE)).to_string(),
        "looking up the broker: bootstrap_look_up failed (0x44e)"
    );
    assert_eq!(
        RequestError::Allocate(libc::KERN_RESOURCE_SHORTAGE).to_string(),
        "mach_port_allocate(MACH_PORT_RIGHT_RECEIVE) failed (0x6)"
    );
    assert_eq!(
        RequestError::Message(MACH_RCV_TIMED_OUT).to_string(),
        "mach_msg failed (0x10004003)"
    );
    assert_eq!(
        RequestError::InvalidReply {
            field: "msgh_id",
            value: 0x4458_4d03,
        }
        .to_string(),
        "the broker's reply has msgh_id 0x44584d03"
    );
    assert_eq!(
        RequestError::NotPublished.to_string(),
        "the broker publishes nothing under the id"
    );
}
