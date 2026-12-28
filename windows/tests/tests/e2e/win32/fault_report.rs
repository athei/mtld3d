//! What the process log says about a fault in the application's own code.
//!
//! A remote report has the layer's log and nothing else, so the log has to
//! show which instruction of the game faulted, on which pointer, and who
//! called it. Some games also probe with an access violation they handle, over
//! and over at one address, or load their files through such faults from many
//! addresses, which must not keep the fault that ends the process out of the
//! log.
//!
//! The faults are reads of a field through a null pointer or of a no-access
//! page in the test executable, which a vectored handler the test appends
//! behind the layer's resumes past the instruction. They run in a child
//! process of its own, since the layer reports a limited number of addresses
//! per process.

use core::{
    ffi::c_void,
    sync::atomic::{AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

use mtld3d_tests::{GuardedSlice, Harness};
use mtld3d_types::{IDirect3D9Vtbl, IID_IDIRECT3D9};

use super::{
    exception_handler::{
        AddVectoredExceptionHandler, CONTEXT_PC_OFFSET, EXCEPTION_CONTINUE_EXECUTION,
        EXCEPTION_CONTINUE_SEARCH, ExceptionPointers, GetCurrentProcess, GetLastError,
        RemoveVectoredExceptionHandler, SetLastError, TerminateProcess,
    },
    panic_report::private_log,
};
use crate::device::{running_as, spawn_private_log_child};

const STATUS_ACCESS_VIOLATION: u32 = 0xC000_0005;

/// The copy of the test executable that faults.
const CHILD_NAME: &str = "fault-in-application.exe";
/// The field the repeated fault reads.
const PROBED_FIELD: usize = 4;
/// The field the last fault reads.
const LAST_FIELD: usize = 8;
/// How often the first fault repeats, more than the layer reports addresses.
const PROBES: usize = 12;

/// The copy of the test executable that faults inside the layer.
const LAYER_CHILD_NAME: &str = "fault-in-layer.exe";
/// An address no memory is mapped at, which the layer is handed to write to.
const BAD_POINTER: usize = 0x1000;

/// The copy of the test executable that faults over and over.
const FLOOD_CHILD_NAME: &str = "fault-flood.exe";
/// Fault addresses the layer reports per process, for each kind of fault.
const REPORTED_ADDRESSES: usize = 64;
/// Reports of each kind of fault that carry the free address space.
const FREE_SPACE_REPORTS: usize = 4;
/// Loads in [`read_from_many_addresses`], more than the layer reports.
const LOAD_RUN: usize = 70;

/// The copy of the test executable that loads through faults before its last one.
const PAGING_CHILD_NAME: &str = "fault-after-paging.exe";
/// The base besides null [`resume_past_load`] resumes reads of, 0 while there is none.
///
/// A static, as the handler is handed no object of the test's.
static RESUMED_BASE: AtomicUsize = AtomicUsize::new(0);

/// The copy of the test executable that faults with a last error set.
const LAST_ERROR_CHILD_NAME: &str = "fault-last-error.exe";
/// A last error no call of the layer's sets.
const LAST_ERROR: u32 = 0x2000_1468;
/// An address above the ones a process can use, which `VirtualQuery` fails on.
#[cfg(target_pointer_width = "32")]
const UNUSABLE_ADDRESS: usize = 0xFFFF_FFFF;
/// An address above the ones a process can use, which `VirtualQuery` fails on.
#[cfg(target_pointer_width = "64")]
const UNUSABLE_ADDRESS: usize = 0x7FFF_FFFF_FFFF;
/// Pairs of blocks the flood is measured in, the shortest of each kind compared.
const FLOOD_BLOCKS: u32 = 20;
/// Faults in one block, thirty runs of [`LOAD_RUN`] loads.
///
/// The child runs eighty blocks and has to end well within `CHILD_BOUND`,
/// also where one fault takes 0.1 ms.
const FLOOD_BLOCK: u32 = 2_100;

/// `First` for a handler the layer's comes ahead of, so the layer sees every fault.
const BEHIND_THE_LAYER: u32 = 0;
/// `First` for a handler that resumes the faults before the layer's sees them.
const AHEAD_OF_THE_LAYER: u32 = 1;

/// Length of the load in [`read_null_field`], and how the log shows it for [`LAST_FIELD`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const LAST_LOAD: (usize, &str) = (3, " bytes=8b4008");
/// Length of the load in [`read_null_field`], and how the log shows it for [`LAST_FIELD`].
#[cfg(target_arch = "aarch64")]
const LAST_LOAD: (usize, &str) = (4, " bytes=000840b9");
/// The load's base register as the log names it, holding null.
#[cfg(target_arch = "x86")]
const NULL_BASE: &str = " eax=0x0000000000000000";
/// The load's base register as the log names it, holding null.
#[cfg(target_arch = "x86_64")]
const NULL_BASE: &str = " rax=0x0000000000000000";
/// The load's base register as the log names it, holding null.
#[cfg(target_arch = "aarch64")]
const NULL_BASE: &str = " x0=0x0000000000000000";

/// A fault that repeats leaves room for the next one, whose line names instruction and callers.
///
/// Twelve handled faults at one address and one at another give two fault
/// lines, both in the test executable. The line behind the second one names
/// the read of address 8, the load's bytes, its null base register and a code
/// address of the executable on the stack.
#[test]
fn a_repeated_fault_does_not_hide_the_next_one_and_its_context() {
    if running_as(CHILD_NAME) {
        fault_workload();
        return;
    }
    let child = spawn_private_log_child(CHILD_NAME, "warn", "");
    let output = child.output();
    assert!(
        output.status.success(),
        "the child failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let log = private_log(child.dir());
    let lines: Vec<&str> = log.lines().collect();
    let faults: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| line.contains("fault outside d3d9.dll"))
        .map(|(at, _)| at)
        .collect();
    let [_, last] = faults[..] else {
        panic!("one fault line for each of the two addresses:\n{log}");
    };
    let context = lines
        .get(last + 1)
        .filter(|line| line.contains("fault context:"))
        .unwrap_or_else(|| panic!("no context line behind the fault line:\n{log}"));
    for part in [
        " access=read target=0x0000000000000008",
        LAST_LOAD.1,
        NULL_BASE,
        "exe+0x",
    ] {
        assert!(
            context.contains(part),
            "the context line lacks {part:?}:\n{log}"
        );
    }
    child.remove();
}

/// Fault [`PROBES`] times at one address and once at another, each time resumed.
fn fault_workload() {
    let h = Harness::factory_only();
    resumed_by(BEHIND_THE_LAYER, || {
        for _ in 0..PROBES {
            read_null_field::<PROBED_FIELD>();
        }
        read_null_field::<LAST_FIELD>();
    });
    drop(h);
}

/// Handled faults on allocated memory leave room for a null read, however many addresses they use.
///
/// Seventy reads of a no-access page, each at an address of its own, come
/// ahead of one read of a null field. The log's last context line names that
/// read.
#[test]
fn faults_on_allocated_memory_do_not_hide_a_null_read() {
    if running_as(PAGING_CHILD_NAME) {
        paging_workload();
        return;
    }
    let child = spawn_private_log_child(PAGING_CHILD_NAME, "warn", "");
    let output = child.output();
    assert!(
        output.status.success(),
        "the child failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let log = private_log(child.dir());
    let context = log
        .lines()
        .rfind(|line| line.contains("fault context:"))
        .unwrap_or_else(|| panic!("no context line:\n{log}"));
    for part in [" access=read target=0x0000000000000008", LAST_LOAD.1] {
        assert!(
            context.contains(part),
            "the last context line lacks {part:?}:\n{log}"
        );
    }
    child.remove();
}

/// Read a no-access page from more addresses than get a report, then a null field.
fn paging_workload() {
    let h = Harness::factory_only();
    let guarded = GuardedSlice::new(&[0_u8]);
    let page = no_access_page(&guarded);
    resumed_by(BEHIND_THE_LAYER, || {
        read_from_many_addresses(page);
        read_null_field::<LAST_FIELD>();
    });
    drop(h);
}

/// The address of the no-access page behind `guarded`, whose reads are resumed from here on.
fn no_access_page(guarded: &GuardedSlice<u8>) -> usize {
    let page = guarded.as_slice().as_ptr_range().end as usize;
    RESUMED_BASE.store(page, Ordering::Release);
    page
}

/// A fault the program handles leaves the thread's last error as it was.
///
/// The reads are of an address the layer's memory query fails on, which sets
/// a last error of its own. The first run of them is reported, the second
/// one is not.
#[test]
fn a_handled_fault_keeps_the_last_error() {
    if running_as(LAST_ERROR_CHILD_NAME) {
        last_error_workload();
        return;
    }
    let child = spawn_private_log_child(LAST_ERROR_CHILD_NAME, "warn", "");
    let output = child.output();
    assert!(
        output.status.success(),
        "the child failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let log = private_log(child.dir());
    let target = format!(" access=read target={UNUSABLE_ADDRESS:#018x}");
    assert_eq!(
        log.matches(&target).count(),
        REPORTED_ADDRESSES,
        "context lines with {target:?}:\n{log}"
    );
    child.remove();
}

/// Set the last error, fault at an unusable address, and read the last error back.
fn last_error_workload() {
    let h = Harness::factory_only();
    let base = UNUSABLE_ADDRESS - PROBED_FIELD;
    RESUMED_BASE.store(base, Ordering::Release);
    for run in ["reported", "unreported"] {
        let kept = resumed_by(BEHIND_THE_LAYER, || {
            // SAFETY: kernel32 export writing the calling thread's own slot.
            unsafe { SetLastError(LAST_ERROR) };
            read_from_many_addresses(base);
            // SAFETY: kernel32 export reading the calling thread's own slot.
            unsafe { GetLastError() }
        });
        assert_eq!(kept, LAST_ERROR, "the last error after {run} faults");
    }
    drop(h);
}

/// A program that faults over and over neither floods the log nor pays for the report.
///
/// Reads of null and of a no-access page, each from seventy addresses, leave
/// a report for the first sixty-four of either kind, the first four of them
/// with the free address space. The faults after that are resumed behind the
/// layer's handler and, as many, ahead of it, where the layer never sees
/// them: the shortest block of each kind says what the layer adds to a fault
/// it does not report.
#[test]
fn a_flood_of_handled_faults_leaves_a_limited_log_and_costs_nothing_more() {
    if running_as(FLOOD_CHILD_NAME) {
        flood_workload();
        return;
    }
    let child = spawn_private_log_child(FLOOD_CHILD_NAME, "warn", "");
    let output = child.output();
    assert!(
        output.status.success(),
        "the child failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let log = private_log(child.dir());
    for (part, per_kind) in [
        ("fault outside d3d9.dll", REPORTED_ADDRESSES),
        ("fault context:", REPORTED_ADDRESSES),
        (" free_mib=", FREE_SPACE_REPORTS),
    ] {
        assert_eq!(
            log.matches(part).count(),
            2 * per_kind,
            "lines with {part:?}:\n{log}"
        );
    }
    child.remove();
}

/// Use up the reports, then time the faults with and without the layer in front.
fn flood_workload() {
    let h = Harness::factory_only();
    let guarded = GuardedSlice::new(&[0_u8]);
    let page = no_access_page(&guarded);
    for (target, base) in [("null", 0), ("a no-access page", page)] {
        resumed_by(BEHIND_THE_LAYER, || read_from_many_addresses(base));
        let (mut seen, mut unseen) = (Duration::MAX, Duration::MAX);
        for _ in 0..FLOOD_BLOCKS {
            seen = seen.min(resumed_by(BEHIND_THE_LAYER, || flood_block(base)));
            unseen = unseen.min(resumed_by(AHEAD_OF_THE_LAYER, || flood_block(base)));
        }
        println!(
            "{FLOOD_BLOCK} faults on {target}: {seen:?} with the layer's handler, {unseen:?} \
             without"
        );
        assert!(
            seen < unseen * 3 / 2,
            "{FLOOD_BLOCK} faults on {target} took {seen:?} with the layer's handler and \
             {unseen:?} without"
        );
    }
    drop(h);
}

/// One block of faults on `base`, timed.
fn flood_block(base: usize) -> Duration {
    let start = Instant::now();
    for _ in 0..FLOOD_BLOCK / u32::try_from(LOAD_RUN).expect("a small count") {
        read_from_many_addresses(base);
    }
    start.elapsed()
}

/// A fault inside `d3d9.dll` names what it did and the application's call that led there.
///
/// `QueryInterface` writes the interface through the pointer it is given,
/// here one to unmapped memory, and calls nothing before that sets a last
/// error. A handler behind the layer's ends the process, with success when
/// the last error is still the one from before the call.
#[test]
fn a_fault_in_the_layer_names_the_access_and_the_caller() {
    if running_as(LAYER_CHILD_NAME) {
        fault_in_layer_workload();
        return;
    }
    let child = spawn_private_log_child(LAYER_CHILD_NAME, "warn", "");
    assert!(
        child.output().status.success(),
        "the handler ends the child, and the last error is kept"
    );
    let log = private_log(child.dir());
    let context = log
        .lines()
        .skip_while(|line| !line.contains("FATAL: code="))
        .nth(1)
        .unwrap_or_else(|| panic!("no line behind the fault's:\n{log}"));
    for part in ["fault context: access=write target=0x", "exe+0x"] {
        assert!(
            context.contains(part),
            "the context line lacks {part:?}:\n{log}"
        );
    }
    child.remove();
}

/// Hand the layer a bad pointer to write to, which ends the process.
fn fault_in_layer_workload() {
    let h = Harness::factory_only();
    // SAFETY: the handler is a function of this image, which stays loaded.
    let handler = unsafe { AddVectoredExceptionHandler(BEHIND_THE_LAYER, end_on_bad_pointer) };
    assert!(!handler.is_null(), "AddVectoredExceptionHandler");
    // SAFETY: the live `IDirect3D9` the harness created, whose first word is
    // the pointer to its vtable.
    let vtbl = unsafe { *h.factory().cast::<*const IDirect3D9Vtbl>() };
    // SAFETY: the vtable is a static of `d3d9.dll`, which stays loaded.
    let vtbl = unsafe { &*vtbl };
    // SAFETY: kernel32 export writing the calling thread's own slot.
    unsafe { SetLastError(LAST_ERROR) };
    // SAFETY: the write through the bad pointer faults, and
    // `end_on_bad_pointer` ends the process there.
    unsafe { (vtbl.query_interface)(h.factory(), &IID_IDIRECT3D9, BAD_POINTER as _) };
    panic!("the write to an unmapped address came back");
}

/// End the process at a fault on [`BAD_POINTER`]; pass the rest on.
///
/// The exit code is success when the last error is [`LAST_ERROR`].
extern "system" fn end_on_bad_pointer(ep: *mut ExceptionPointers) -> i32 {
    // SAFETY: the dispatcher hands a valid EXCEPTION_POINTERS for the call.
    let record = unsafe { (*ep).record };
    // SAFETY: the record is as valid as the pointers to it.
    let record = unsafe { &*record };
    if record.code == STATUS_ACCESS_VIOLATION
        && record.information[1].wrapping_sub(BAD_POINTER) < size_of::<*mut c_void>()
    {
        // SAFETY: kernel32 export reading the calling thread's own slot.
        let kept = unsafe { GetLastError() } == LAST_ERROR;
        // SAFETY: returns a pseudo-handle, which is not closed.
        let process = unsafe { GetCurrentProcess() };
        // SAFETY: ends this process through its own pseudo-handle.
        unsafe { TerminateProcess(process, u32::from(!kept)) };
    }
    EXCEPTION_CONTINUE_SEARCH
}

/// Run `body` with [`resume_past_load`] registered at `position`.
fn resumed_by<T>(position: u32, body: impl FnOnce() -> T) -> T {
    // SAFETY: the handler is a function of this image, which stays loaded.
    let handler = unsafe { AddVectoredExceptionHandler(position, resume_past_load) };
    assert!(!handler.is_null(), "AddVectoredExceptionHandler");
    let result = body();
    // SAFETY: `handler` came from AddVectoredExceptionHandler above.
    assert_ne!(unsafe { RemoveVectoredExceptionHandler(handler) }, 0);
    result
}

/// Resume a read this file makes at the instruction after it; pass the rest on.
extern "system" fn resume_past_load(ep: *mut ExceptionPointers) -> i32 {
    // SAFETY: the dispatcher hands a valid EXCEPTION_POINTERS for the call.
    let record = unsafe { (*ep).record };
    // SAFETY: the record is as valid as the pointers to it.
    let record = unsafe { &*record };
    // SAFETY: as above.
    let context = unsafe { (*ep).context };
    let target = record.information[1];
    let ours = [PROBED_FIELD, LAST_FIELD].contains(&target)
        || target == RESUMED_BASE.load(Ordering::Acquire) + PROBED_FIELD;
    if record.code != STATUS_ACCESS_VIOLATION || !ours {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: the context is this architecture's `CONTEXT`, which holds the
    // instruction pointer at `CONTEXT_PC_OFFSET`.
    let pc_slot =
        unsafe { context.cast::<u8>().add(CONTEXT_PC_OFFSET) }.cast::<[u8; size_of::<usize>()]>();
    // SAFETY: inside the context, as above; a byte array has no alignment.
    let pc = usize::from_ne_bytes(unsafe { pc_slot.read() });
    // SAFETY: the same slot; the thread resumes past the load.
    unsafe { pc_slot.write((pc + LAST_LOAD.0).to_ne_bytes()) };
    EXCEPTION_CONTINUE_EXECUTION
}

/// Load the field at `OFFSET` through a null pointer, which `resume_past_load` skips.
#[cfg(target_arch = "x86")]
#[inline(never)]
fn read_null_field<const OFFSET: usize>() {
    // SAFETY: the load faults and `resume_past_load` resumes behind it.
    unsafe {
        core::arch::asm!(
            "mov eax, dword ptr [eax + {offset}]",
            offset = const OFFSET,
            inout("eax") 0usize => _,
        );
    }
}

/// Load the field at `OFFSET` through a null pointer, which `resume_past_load` skips.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn read_null_field<const OFFSET: usize>() {
    // SAFETY: the load faults and `resume_past_load` resumes behind it.
    unsafe {
        core::arch::asm!(
            "mov eax, dword ptr [rax + {offset}]",
            offset = const OFFSET,
            inout("rax") 0usize => _,
        );
    }
}

/// Load the field at `OFFSET` through a null pointer, which `resume_past_load` skips.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn read_null_field<const OFFSET: usize>() {
    // SAFETY: the load faults and `resume_past_load` resumes behind it.
    unsafe {
        core::arch::asm!(
            "ldr w0, [x0, #{offset}]",
            offset = const OFFSET,
            inout("x0") 0usize => _,
        );
    }
}

/// Load the byte at [`PROBED_FIELD`] of `base` at [`LOAD_RUN`] addresses, one after another.
///
/// Every load is as long as the one in [`read_null_field`], and
/// `resume_past_load` skips it.
#[cfg(target_arch = "x86")]
#[inline(never)]
fn read_from_many_addresses(base: usize) {
    // SAFETY: each load faults and `resume_past_load` resumes behind it.
    unsafe {
        core::arch::asm!(
            ".rept {loads}",
            "mov cl, byte ptr [eax + {offset}]",
            ".endr",
            loads = const LOAD_RUN,
            offset = const PROBED_FIELD,
            in("eax") base,
            out("ecx") _,
        );
    }
}

/// Load the byte at [`PROBED_FIELD`] of `base` at [`LOAD_RUN`] addresses, one after another.
///
/// Every load is as long as the one in [`read_null_field`], and
/// `resume_past_load` skips it.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn read_from_many_addresses(base: usize) {
    // SAFETY: each load faults and `resume_past_load` resumes behind it.
    unsafe {
        core::arch::asm!(
            ".rept {loads}",
            "mov cl, byte ptr [rax + {offset}]",
            ".endr",
            loads = const LOAD_RUN,
            offset = const PROBED_FIELD,
            in("rax") base,
            out("ecx") _,
        );
    }
}

/// Load the byte at [`PROBED_FIELD`] of `base` at [`LOAD_RUN`] addresses, one after another.
///
/// Every load is as long as the one in [`read_null_field`], and
/// `resume_past_load` skips it.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn read_from_many_addresses(base: usize) {
    // SAFETY: each load faults and `resume_past_load` resumes behind it.
    unsafe {
        core::arch::asm!(
            ".rept {loads}",
            "ldrb w1, [x0, #{offset}]",
            ".endr",
            loads = const LOAD_RUN,
            offset = const PROBED_FIELD,
            in("x0") base,
            out("w1") _,
        );
    }
}
