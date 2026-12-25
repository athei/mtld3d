//! What the process log says about a fault in the application's own code.
//!
//! A remote report has the layer's log and nothing else, so the log has to
//! show which instruction of the game faulted, on which pointer, and who
//! called it. Some games also probe with an access violation they handle, over
//! and over at one address, which must not keep the fault that ends the
//! process out of the log.
//!
//! The faults are reads of a field through a null pointer in the test
//! executable, which a vectored handler the test appends behind the layer's
//! resumes past the instruction. They run in a child process of its own,
//! since the layer reports only a few addresses per process.

use core::ffi::c_void;
use std::time::{Duration, Instant};

use mtld3d_tests::Harness;
use mtld3d_types::IDirect3D9Vtbl;

use super::{
    exception_handler::{
        AddVectoredExceptionHandler, CONTEXT_PC_OFFSET, EXCEPTION_CONTINUE_EXECUTION,
        EXCEPTION_CONTINUE_SEARCH, ExceptionPointers, GetCurrentProcess,
        RemoveVectoredExceptionHandler, TerminateProcess,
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
/// Fault addresses the layer reports per process.
const REPORTED_ADDRESSES: usize = 8;
/// The highest field a load of this file reads.
const HIGHEST_FIELD: usize = 40;
/// Pairs of blocks the flood is measured in, the shortest of each kind compared.
const FLOOD_BLOCKS: u32 = 20;
/// Faults in one block.
const FLOOD_BLOCK: u32 = 10_000;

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

/// A program that faults over and over neither floods the log nor pays for the report.
///
/// Faults at ten addresses leave a report for each of the first eight. The
/// faults after that are resumed behind the layer's handler and, as many,
/// ahead of it, where the layer never sees them: the shortest block of each
/// kind says what the layer adds to a fault it does not report.
#[test]
fn a_flood_of_handled_faults_leaves_eight_reports_and_costs_nothing_more() {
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
    for line in ["fault outside d3d9.dll", "fault context:"] {
        assert_eq!(
            log.matches(line).count(),
            REPORTED_ADDRESSES,
            "lines with {line:?}:\n{log}"
        );
    }
    child.remove();
}

/// Use up the reports, then time the faults with and without the layer in front.
fn flood_workload() {
    let h = Harness::factory_only();
    resumed_by(BEHIND_THE_LAYER, || {
        read_null_field::<4>();
        read_null_field::<8>();
        read_null_field::<12>();
        read_null_field::<16>();
        read_null_field::<20>();
        read_null_field::<24>();
        read_null_field::<28>();
        read_null_field::<32>();
        read_null_field::<36>();
    });
    let (mut seen, mut unseen) = (Duration::MAX, Duration::MAX);
    for _ in 0..FLOOD_BLOCKS {
        seen = seen.min(resumed_by(BEHIND_THE_LAYER, flood_block));
        unseen = unseen.min(resumed_by(AHEAD_OF_THE_LAYER, flood_block));
    }
    println!("{FLOOD_BLOCK} faults: {seen:?} with the layer's handler, {unseen:?} without");
    assert!(
        seen < unseen * 3 / 2,
        "{FLOOD_BLOCK} faults took {seen:?} with the layer's handler and {unseen:?} without"
    );
    drop(h);
}

/// One block of faults at the tenth address, timed.
fn flood_block() -> Duration {
    let start = Instant::now();
    for _ in 0..FLOOD_BLOCK {
        read_null_field::<HIGHEST_FIELD>();
    }
    start.elapsed()
}

/// A fault inside `d3d9.dll` names what it did and the application's call that led there.
///
/// `GetAdapterDisplayMode` writes the mode through the pointer it is given,
/// here one to unmapped memory. A handler behind the layer's ends the
/// process.
#[test]
fn a_fault_in_the_layer_names_the_access_and_the_caller() {
    if running_as(LAYER_CHILD_NAME) {
        fault_in_layer_workload();
        return;
    }
    let child = spawn_private_log_child(LAYER_CHILD_NAME, "warn", "");
    assert!(
        child.output().status.success(),
        "the handler ends the child"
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
    // SAFETY: the write through the bad pointer faults, and
    // `end_on_bad_pointer` ends the process there.
    unsafe { (vtbl.get_adapter_display_mode)(h.factory(), 0, BAD_POINTER as *mut c_void) };
    panic!("the write to an unmapped address came back");
}

/// End the process with success at a fault on [`BAD_POINTER`]; pass the rest on.
extern "system" fn end_on_bad_pointer(ep: *mut ExceptionPointers) -> i32 {
    // SAFETY: the dispatcher hands a valid EXCEPTION_POINTERS for the call.
    let record = unsafe { (*ep).record };
    // SAFETY: the record is as valid as the pointers to it.
    let record = unsafe { &*record };
    if record.code == STATUS_ACCESS_VIOLATION
        && record.information[1].wrapping_sub(BAD_POINTER) < size_of::<[u32; 4]>()
    {
        // SAFETY: returns a pseudo-handle, which is not closed.
        let process = unsafe { GetCurrentProcess() };
        // SAFETY: ends this process through its own pseudo-handle.
        unsafe { TerminateProcess(process, 0) };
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

/// Resume a read of one of this file's fields at the instruction after it; pass the rest on.
extern "system" fn resume_past_load(ep: *mut ExceptionPointers) -> i32 {
    // SAFETY: the dispatcher hands a valid EXCEPTION_POINTERS for the call.
    let record = unsafe { (*ep).record };
    // SAFETY: the record is as valid as the pointers to it.
    let record = unsafe { &*record };
    // SAFETY: as above.
    let context = unsafe { (*ep).context };
    let target = record.information[1];
    if record.code != STATUS_ACCESS_VIOLATION || !(PROBED_FIELD..=HIGHEST_FIELD).contains(&target) {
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
