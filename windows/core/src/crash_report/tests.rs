//! Crash-report routing and the reading of image segments.
//!
//! The routing table pins that only a terminal report arriving before
//! `OpenLog` opens the early location (or goes to stderr with the backlog
//! when there is none), that a first-chance report goes where any line goes
//! and leaves the sink as it is, and that no report waits for a busy sink.
//! The segment tests build Mach-O headers by hand: the layout Wine's loader
//! links with, whose zero-fill segments `dladdr` attributes guest addresses
//! to, a slid image, so the slide is applied, and a shared-cache image, whose
//! `__TEXT` maps no file offset 0. The panic-line tests pin std's wording,
//! the stand-in for a payload that is not a string, the cut of a message
//! too long for the buffer, and that a finished line takes no more text.
//! The last tests pin an image's extent, that a stack word is read only from
//! committed, readable memory it lies wholly inside, and that only a fault on
//! the pc itself counts as an execute fault.

use super::*;

/// `LC_UUID`, a load command that is not a segment.
const LC_UUID: u32 = 0x1b;

/// `PAGE_READWRITE`, the protection of a thread's stack.
const PAGE_READWRITE: u32 = 0x04;

/// One `LC_SEGMENT_64` as the linker writes it: name, addresses, file extent.
struct Segment {
    name: &'static str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
}

/// A 64-bit Mach-O header with `segments`, an `LC_UUID` after the first.
fn image(segments: &[Segment]) -> Vec<u8> {
    let mut commands = Vec::new();
    let mut count = 0u32;
    for (index, segment) in segments.iter().enumerate() {
        commands.extend_from_slice(&LC_SEGMENT_64.to_ne_bytes());
        commands.extend_from_slice(&72u32.to_ne_bytes());
        let mut name = [0u8; 16];
        name[..segment.name.len()].copy_from_slice(segment.name.as_bytes());
        commands.extend_from_slice(&name);
        for value in [
            segment.vmaddr,
            segment.vmsize,
            segment.fileoff,
            segment.filesize,
        ] {
            commands.extend_from_slice(&value.to_ne_bytes());
        }
        // maxprot, initprot, nsects, flags.
        commands.extend_from_slice(&[0u8; 16]);
        count += 1;
        if index == 0 {
            commands.extend_from_slice(&LC_UUID.to_ne_bytes());
            commands.extend_from_slice(&24u32.to_ne_bytes());
            commands.extend_from_slice(&[0xab; 16]);
            count += 1;
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(&MH_MAGIC_64.to_ne_bytes());
    // cputype, cpusubtype, filetype.
    out.extend_from_slice(&[0u8; 12]);
    out.extend_from_slice(&count.to_ne_bytes());
    out.extend_from_slice(
        &u32::try_from(commands.len())
            .expect("a test header fits u32")
            .to_ne_bytes(),
    );
    // flags, reserved.
    out.extend_from_slice(&[0u8; 8]);
    out.extend_from_slice(&commands);
    out
}

/// Wine's loader as its link flags lay it out: not slid, based at 8 GiB.
fn wine_loader() -> Vec<u8> {
    image(&[
        Segment {
            name: "__PAGEZERO",
            vmaddr: 0,
            vmsize: 0x1000,
            fileoff: 0,
            filesize: 0,
        },
        Segment {
            name: "WINE_RESERVE",
            vmaddr: 0x1000,
            vmsize: 0x1_ffff_f000,
            fileoff: 0,
            filesize: 0,
        },
        Segment {
            name: "WINE_TOP_DOWN",
            vmaddr: 0x7ff0_0000_0000,
            vmsize: 0x01ff_0000,
            fileoff: 0,
            filesize: 0,
        },
        Segment {
            name: "__TEXT",
            vmaddr: 0x2_0000_0000,
            vmsize: 0x4000,
            fileoff: 0,
            filesize: 0x4000,
        },
        Segment {
            name: "__DATA",
            vmaddr: 0x2_0000_4000,
            vmsize: 0x8000,
            fileoff: 0x4000,
            filesize: 0x1000,
        },
    ])
}

#[test]
fn a_guest_address_in_wines_reserve_is_not_the_loaders_content() {
    let header = wine_loader();
    let site = |addr| fault_site(addr, macho_segments(&header, 0x2_0000_0000));
    // The fault that read as `wine+0xfffffffe88681a46`.
    assert_eq!(site(0x8868_1a46), FaultSite::Reserved);
    assert_eq!(site(0x1000), FaultSite::Reserved);
    assert_eq!(site(0x1_ffff_ffff), FaultSite::Reserved);
    // Wine's top-down heap is reserved the same way.
    assert_eq!(site(0x7ff0_0000_1234), FaultSite::Reserved);
    // The loader's own code and data, its zero-filled tail included, are its content.
    assert_eq!(site(0x2_0000_0f00), FaultSite::Image);
    assert_eq!(site(0x2_0000_4100), FaultSite::Image);
    assert_eq!(site(0x2_0000_b000), FaultSite::Image);
}

#[test]
fn segments_move_with_the_slide() {
    let header = image(&[
        Segment {
            name: "__TEXT",
            vmaddr: 0x1_0000_0000,
            vmsize: 0x4000,
            fileoff: 0,
            filesize: 0x4000,
        },
        Segment {
            name: "RESERVE",
            vmaddr: 0x1_0000_4000,
            vmsize: 0x10000,
            fileoff: 0,
            filesize: 0,
        },
    ]);
    let load = 0x1_0400_0000;
    let segments: Vec<_> = macho_segments(&header, load)
        .map(|s| (s.start, s.size))
        .collect();
    assert_eq!(segments, [(load, 0x4000), (load + 0x4000, 0x10000)]);
    let site = |addr| fault_site(addr, macho_segments(&header, load));
    assert_eq!(site(load + 0x10), FaultSite::Image);
    assert_eq!(site(load + 0x5000), FaultSite::Reserved);
    // The unslid address is nothing of this image's any more.
    assert_eq!(site(0x1_0000_5000), FaultSite::Image);
}

#[test]
fn a_shared_cache_image_slides_by_its_text_segment() {
    // In the dyld shared cache the offsets are the cache file's, so no
    // segment maps offset 0 and `__TEXT` is found by name.
    let header = image(&[
        Segment {
            name: "__TEXT",
            vmaddr: 0x1_8000_0000,
            vmsize: 0x4000,
            fileoff: 0x0123_4000,
            filesize: 0x4000,
        },
        Segment {
            name: "__DATA_CONST",
            vmaddr: 0x1_9000_0000,
            vmsize: 0x4000,
            fileoff: 0x0223_4000,
            filesize: 0x4000,
        },
    ]);
    let load = 0x1_8800_0000;
    let starts: Vec<_> = macho_segments(&header, load).map(|s| s.start).collect();
    assert_eq!(starts, [load, 0x1_9800_0000]);
    assert_eq!(
        fault_site(0x1_9800_0010, macho_segments(&header, load)),
        FaultSite::Image
    );
}

#[test]
fn a_header_that_cannot_be_read_leaves_the_address_to_the_image() {
    let mut header = wine_loader();
    assert_eq!(
        macho_commands_len(&header),
        Some(header.len()),
        "the length covers the header and every command"
    );

    // Not a Mach-O header.
    header[0] ^= 0xff;
    assert_eq!(macho_commands_len(&header), None);
    assert_eq!(macho_segments(&header, 0).count(), 0);
    assert_eq!(
        fault_site(0x8868_1a46, macho_segments(&header, 0)),
        FaultSite::Image
    );
    header[0] ^= 0xff;

    // Commands cut short of what the header promises.
    let short = &header[..header.len() - 8];
    assert_eq!(macho_segments(short, 0).count(), 0);

    // A command whose size would never advance stops the walk.
    let mut stuck = wine_loader();
    stuck[MACHO_HEADER_LEN + 4..MACHO_HEADER_LEN + 8].copy_from_slice(&0u32.to_ne_bytes());
    assert_eq!(macho_segments(&stuck, 0x2_0000_0000).count(), 0);

    assert_eq!(macho_commands_len(&[0u8; 4]), None);
}

/// Every sink state a report can meet, the busy one aside.
fn held_states() -> [SinkState; 5] {
    [
        SinkState::Pending {
            early_location: true,
        },
        SinkState::Pending {
            early_location: false,
        },
        SinkState::Named,
        SinkState::Open,
        SinkState::Stderr,
    ]
}

#[test]
fn a_terminal_report_before_the_location_is_named_opens_the_early_one() {
    for context in [CrashContext::Signal, CrashContext::Thread] {
        assert_eq!(
            crash_route(
                &SinkState::Pending {
                    early_location: true
                },
                &Severity::Terminal,
                &context
            ),
            CrashRoute::EarlyFile
        );
        // Without one, the backlog and the report go to stderr together.
        assert_eq!(
            crash_route(
                &SinkState::Pending {
                    early_location: false
                },
                &Severity::Terminal,
                &context
            ),
            CrashRoute::Stderr
        );
    }
}

#[test]
fn a_first_chance_report_never_opens_a_file_nor_moves_the_sink() {
    for state in held_states() {
        // Into the backlog, or the file once there is one.
        assert_eq!(
            crash_route(&state, &Severity::FirstChance, &CrashContext::Thread),
            CrashRoute::Sink
        );
        // Stderr, or the open file's descriptor.
        assert_eq!(
            crash_route(&state, &Severity::FirstChance, &CrashContext::Signal),
            CrashRoute::Descriptor
        );
    }
}

#[test]
fn once_the_location_is_named_a_signal_handler_writes_to_the_sinks_descriptor() {
    for state in [SinkState::Named, SinkState::Open, SinkState::Stderr] {
        assert_eq!(
            crash_route(&state, &Severity::Terminal, &CrashContext::Signal),
            CrashRoute::Descriptor
        );
        assert_eq!(
            crash_route(&state, &Severity::Terminal, &CrashContext::Thread),
            CrashRoute::Sink
        );
    }
}

#[test]
fn no_report_waits_for_a_busy_sink() {
    for severity in [Severity::FirstChance, Severity::Terminal] {
        for context in [CrashContext::Signal, CrashContext::Thread] {
            assert_eq!(
                crash_route(&SinkState::Busy, &severity, &context),
                CrashRoute::Descriptor
            );
        }
    }
}

#[test]
fn a_panic_line_words_the_report_as_the_default_hook_does() {
    let location = Location::caller();
    let line = PanicLine::new("[t] PANIC: ", "worker", 2180, Some(location), Some("boom"));
    assert_eq!(
        core::str::from_utf8(line.bytes()).expect("the line is UTF-8"),
        format!("[t] PANIC: thread 'worker' (2180) panicked at {location}:\nboom\n")
    );
}

#[test]
fn a_panic_line_names_a_payload_that_is_not_a_string_and_a_missing_location() {
    let line = PanicLine::new("", "<unnamed>", 7, None, None);
    assert_eq!(
        core::str::from_utf8(line.bytes()).expect("the line is UTF-8"),
        "thread '<unnamed>' (7) panicked at an unknown location:\nBox<dyn Any>\n"
    );
}

#[test]
fn a_panic_line_cuts_a_long_message_at_a_character_boundary_and_marks_it() {
    // Two-byte characters, so the room left over is odd for one of the
    // two prefixes and the cut has to step back off half a character.
    let message = "\u{e9}".repeat(PANIC_LINE_CAPACITY);
    for prefix in ["p", "pp"] {
        let line = PanicLine::new(prefix, "t", 1, None, Some(&message));
        let text = core::str::from_utf8(line.bytes()).expect("the cut keeps the line UTF-8");
        assert!(line.bytes().len() <= PANIC_LINE_CAPACITY);
        assert!(
            line.bytes().len() > PANIC_LINE_CAPACITY - PANIC_LINE_TRUNCATED.len() - 2,
            "the line fills the buffer up to the marker"
        );
        assert!(text.ends_with("\u{e9} [truncated]\n"), "{text}");
        assert!(text.starts_with(&format!("{prefix}thread 't' (1) panicked at ")));
    }
}

#[test]
fn a_full_cursor_refuses_more_text_and_still_ends_the_line() {
    let mut buf = [0; PANIC_LINE_CAPACITY];
    let mut cursor = LineCursor::new(&mut buf);
    let fill = "x".repeat(PANIC_LINE_CAPACITY);
    assert!(cursor.write_str(&fill).is_err(), "the fill does not fit");
    assert!(
        cursor.write_str("more").is_err(),
        "a full cursor takes nothing"
    );
    assert!(cursor.write_str("").is_ok(), "an empty write fits anywhere");
    let len = cursor.finish();
    assert_eq!(len, PANIC_LINE_CAPACITY);
    assert!(buf.ends_with(PANIC_LINE_TRUNCATED.as_bytes()));
}

/// Asks whether `T` implements [`Write`]: a method call on `&WriteProbe<T>` picks [`ViaWrite`].
///
/// [`ViaWrite`] is implemented for the probe itself and so applies to the
/// call's receiver as written when `T` is [`Write`]; [`NotWrite`], on the
/// probe's reference, is reached only by the extra borrow the compiler tries
/// next, so it answers for every other `T`.
struct WriteProbe<T>(core::marker::PhantomData<T>);

/// The answer for a probed type that implements [`Write`].
trait ViaWrite {
    fn implements_write(&self) -> bool {
        true
    }
}

impl<T: Write> ViaWrite for WriteProbe<T> {}

/// The answer for a probed type that does not.
trait NotWrite {
    fn implements_write(&self) -> bool {
        false
    }
}

impl<T> NotWrite for &WriteProbe<T> {}

#[test]
fn a_finished_panic_line_takes_no_more_text() {
    // Only the private cursor writes; the finished line has no writer of its own.
    let line = &WriteProbe::<PanicLine>(core::marker::PhantomData);
    assert!(!line.implements_write());
    let cursor = &WriteProbe::<LineCursor<'_>>(core::marker::PhantomData);
    assert!(cursor.implements_write());
}

#[test]
fn an_image_holds_only_the_addresses_inside_its_extent() {
    let (exe_base, exe_size) = (0x40_0000, 0x1_0000);
    assert!(!image_contains(exe_base, exe_size, 0));
    assert!(image_contains(exe_base, exe_size, exe_base));
    assert!(image_contains(exe_base, exe_size, exe_base + exe_size - 1));
    assert!(!image_contains(exe_base, exe_size, exe_base + exe_size));
    assert!(!image_contains(exe_base, exe_size, exe_base - 1));
    assert!(!image_contains(0, usize::MAX, 0));
}

/// A committed stack region of two pages at `0x10_0000` with protection `protect`.
const fn stack_region(protect: u32) -> QueriedRegion {
    QueriedRegion::new(0x10_0000, 0x2000, MEM_COMMIT, protect)
}

#[test]
fn a_stack_word_reads_only_from_committed_readable_memory() {
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_EXECUTE: u32 = 0x10;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const MEM_RESERVE: u32 = 0x2000;
    let word = size_of::<usize>();
    assert!(readable_span(
        &stack_region(PAGE_READWRITE),
        0x10_0ff0,
        word
    ));
    assert!(readable_span(
        &stack_region(PAGE_EXECUTE_READ),
        0x10_0ff0,
        word
    ));
    assert!(!readable_span(
        &stack_region(PAGE_NOACCESS),
        0x10_0ff0,
        word
    ));
    assert!(!readable_span(&stack_region(PAGE_EXECUTE), 0x10_0ff0, word));
    assert!(!readable_span(
        &stack_region(PAGE_READWRITE | PAGE_GUARD),
        0x10_0ff0,
        word
    ));
    let reserved = QueriedRegion::new(0x10_0000, 0x2000, MEM_RESERVE, PAGE_READWRITE);
    assert!(!readable_span(&reserved, 0x10_0ff0, word));
}

#[test]
fn a_stack_word_has_to_lie_wholly_inside_the_region() {
    let region = stack_region(PAGE_READWRITE);
    assert!(readable_span(&region, 0x10_0000, 4));
    assert!(readable_span(&region, 0x10_1ffc, 4));
    assert!(!readable_span(&region, 0x10_1ffd, 4));
    assert!(!readable_span(&region, 0x0f_fffc, 4));
    assert!(!readable_span(&region, usize::MAX - 1, 4));
    // A span past the top of the address space, from a region at zero.
    let whole = QueriedRegion::new(0, usize::MAX, MEM_COMMIT, PAGE_READWRITE);
    assert!(!readable_span(&whole, usize::MAX - 1, 4));
}

#[test]
fn only_a_fault_on_the_pc_itself_is_an_execute_fault() {
    // A jump to null: the fetch at 0 faulted.
    assert!(is_execute_fault(2, 0, 0));
    // A data read of null from code at a private address.
    assert!(!is_execute_fault(2, 0, 0x1234_5000));
    // A record without the address parameter says nothing.
    assert!(!is_execute_fault(0, 0, 0));
}

#[test]
fn a_repeated_fault_is_claimed_once_and_leaves_room_for_another() {
    let reported = ReportedFaults::<2>::new();
    assert_eq!(reported.claim(0x60_3747), Some(0));
    for _ in 0..10 {
        assert_eq!(reported.claim(0x60_3747), None);
    }
    assert_eq!(
        reported.claim(0x50_9fa6),
        Some(1),
        "another address has a slot left"
    );
    assert_eq!(reported.claim(0x50_9fa6), None);
    assert_eq!(reported.claim(0x40_1000), None, "every slot is taken");
}

#[test]
fn a_fault_at_null_takes_a_slot_as_any_other() {
    let reported = ReportedFaults::<2>::new();
    assert_eq!(reported.claim(0), Some(0));
    assert_eq!(reported.claim(0), None);
    assert_eq!(reported.claim(1), Some(1));
    assert_eq!(reported.claim(2), None);
}

#[test]
fn only_reserved_or_committed_memory_belongs_to_an_allocation() {
    const PAGE_NOACCESS: u32 = 0x01;
    const MEM_RESERVE: u32 = 0x2000;
    let region = |state, protect| QueriedRegion::new(0x10_0000, 0x2000, state, protect);
    assert!(in_allocation(Some(&region(MEM_COMMIT, PAGE_NOACCESS))));
    assert!(in_allocation(Some(&region(MEM_RESERVE, 0))));
    assert!(!in_allocation(Some(&region(MEM_FREE, PAGE_NOACCESS))));
    assert!(!in_allocation(None), "a failed query");
}

#[test]
fn only_committed_executable_image_memory_is_a_modules_code() {
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const MEM_PRIVATE: u32 = 0x2_0000;
    const MEM_RESERVE: u32 = 0x2000;
    assert!(is_image_code(MEM_COMMIT, PAGE_EXECUTE_READ, MEM_IMAGE));
    assert!(!is_image_code(MEM_COMMIT, PAGE_READWRITE, MEM_IMAGE));
    assert!(!is_image_code(MEM_COMMIT, PAGE_EXECUTE_READ, MEM_PRIVATE));
    assert!(!is_image_code(MEM_RESERVE, PAGE_EXECUTE_READ, MEM_IMAGE));
}

#[test]
fn code_bytes_come_from_executable_memory_only() {
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_EXECUTE: u32 = 0x10;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    let withheld = |protect| code_bytes_withheld(Some(&stack_region(protect)), 0x10_0010);
    assert_eq!(withheld(PAGE_EXECUTE_READ), None);
    assert_eq!(withheld(PAGE_EXECUTE_READWRITE), None);
    assert_eq!(withheld(PAGE_READWRITE), Some("not-executable"));
    assert_eq!(withheld(PAGE_READONLY), Some("not-executable"));
    assert_eq!(withheld(PAGE_EXECUTE), Some("unreadable"));
    assert_eq!(code_bytes_withheld(None, 8), Some("unreadable"));
}

/// Where the made-up PE image of the module name tests is loaded.
const IMAGE_BASE: usize = 0x1000_0000;

/// A PE image with optional header `magic` whose export directory names it `name`.
fn pe_image(magic: u16, name: &[u8]) -> Vec<u8> {
    let directories = if magic == 0x10b { 0x60 } else { 0x70 };
    let mut image = vec![0u8; 0x400];
    let mut put = |at: usize, bytes: &[u8]| image[at..at + bytes.len()].copy_from_slice(bytes);
    put(0x3c, &0x80u32.to_le_bytes());
    put(0x80, b"PE\0\0");
    put(0x98, &magic.to_le_bytes());
    put(0x98 + directories, &0x200u32.to_le_bytes());
    put(0x20c, &0x300u32.to_le_bytes());
    put(0x300, name);
    image
}

/// The name [`ModuleName`] reads from `image`, which ends where its bytes do.
fn name_of(image: &[u8]) -> Option<String> {
    let read = |addr: usize, out: &mut [u8]| {
        let bytes = addr
            .checked_sub(IMAGE_BASE)
            .and_then(|at| image.get(at..at.checked_add(out.len())?));
        bytes.is_some_and(|bytes| {
            out.copy_from_slice(bytes);
            true
        })
    };
    ModuleName::of_image(IMAGE_BASE, read)
        .map(|name| String::from_utf8(name.bytes().to_vec()).expect("a name is ASCII"))
}

#[test]
fn a_module_is_named_by_its_export_directory() {
    assert_eq!(
        name_of(&pe_image(0x10b, b"d3d9.dll\0")).as_deref(),
        Some("d3d9.dll")
    );
    assert_eq!(
        name_of(&pe_image(0x20b, b"user32.dll\0")).as_deref(),
        Some("user32.dll")
    );
    let long = [b'a'; 100];
    assert_eq!(
        name_of(&pe_image(0x10b, &long)).map(|name| name.len()),
        Some(MODULE_NAME_CAPACITY)
    );
}

#[test]
fn a_module_without_a_readable_file_name_has_none() {
    let mut no_exports = pe_image(0x10b, b"d3d9.dll\0");
    no_exports[0xf8..0xfc].fill(0);
    assert_eq!(name_of(&no_exports), None);
    assert_eq!(
        name_of(&pe_image(0x10b, b"C:\\games\\a.dll\0")),
        None,
        "a path"
    );
    assert_eq!(name_of(&pe_image(0x10b, b"\0")), None, "an empty name");
    assert_eq!(
        name_of(&pe_image(0x107, b"d3d9.dll\0")),
        None,
        "no PE optional header"
    );
    assert_eq!(name_of(&[0; 0x400]), None, "wiped headers");
    assert_eq!(
        name_of(&pe_image(0x10b, b"d3d9.dll\0")[..0x304]),
        None,
        "cut off"
    );
}
