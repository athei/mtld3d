//! Always-on PE-side crash diagnostics.
//!
//! Installed once from `init_logger()` during `DllMain` `PROCESS_ATTACH`, and
//! the vectored handler is removed again on a `PROCESS_DETACH` the process
//! survives: a VEH registration is a process-wide pointer into this image, and
//! launchers and benchmarks routinely `LoadLibrary` d3d9, probe the caps and
//! `FreeLibrary` it before carrying on. Left behind, the registration turns
//! the process's next exception (C++ throws included) into an instruction
//! fetch from unmapped memory, which raises the next exception, which reaches
//! the same stale entry, until the main thread's stack is gone. The panic hook
//! needs no such care: it lives in this cdylib's own `std` and nothing else in
//! the process can reach it once the image is gone.
//!
//! Two pieces, both diagnostic-only — they print the crumb trail and
//! delegate termination to the normal SEH / `panic_abort` paths:
//!
//! 1. A Vectored Exception Handler that filters to truly-fatal `NTSTATUS`
//!    codes AND faults that originate inside our `d3d9.dll` image. On a
//!    match it writes a one-line FATAL banner + dumps the shared crumb
//!    trail, then returns `EXCEPTION_CONTINUE_SEARCH` — `WoW`'s
//!    unhandled-exception filter still gets a chance to write
//!    `Crash.txt` before the process dies.
//!
//! 2. A panic hook. `panic = "abort"` ends the process inside the hook's
//!    caller, so the hook writes the report into the log synchronously:
//!    the panic's thread name, thread id, location and message, worded as
//!    the default hook words them, then the crumb trail. It then chains
//!    to the previous (default) hook, which prints the same
//!    `thread '…' panicked at …` report and (with `RUST_BACKTRACE`) a
//!    backtrace to stderr, where a game a launcher spawned shows nothing.
//!    Empty backtraces under Wine are accepted as-is.
//!
//! Faults in other modules (game code, `ClientExtensions.dll` `VMProtect`
//! probes, system DLLs) pass through to SEH normally, so `VMProtect`'s
//! first-chance recovery still works and `WoW` continues. Their report is a
//! first-chance one: it waits in the backlog and opens no log, since the
//! fault may be handled. When nothing handles it, Wine ends the process with
//! `TerminateProcess` on itself, which runs nothing of ours, so before
//! `Direct3DCreate9` that report dies with the process and only the unix
//! side's first-chance line on stderr remains. A top-level filter for
//! unhandled exceptions does not cover that case: the startup code of a game
//! built with Visual Studio 2015 or later replaces such a filter without
//! chaining, and one left behind by a `FreeLibrary` before any device would
//! point into unmapped code.
//!
//! The vectored handler runs on whatever thread raised the exception, and
//! nothing it reaches touches a Rust thread-local or the allocator: fixed
//! buffers, atomics, `kernel32` lookups that allocate nothing, and the
//! synchronous log thunk. Wine leaves `TEB.ThreadLocalStoragePointer` null
//! on a thread created without thread-attach notifications and after a
//! thread's detach, and copy protectors raise exceptions on such threads, so
//! a thread-local read in the handler faults inside this image; that fault
//! reaches the handler again, and a protector's frame that resumes the first
//! exception at its own PC loops the thread. A faulting thread may also hold
//! an allocator's lock.
//!
//! `RUST_BACKTRACE=1` is set here (if unset) so the default panic hook
//! attempts a backtrace.

use core::{
    ffi::c_void,
    sync::atomic::{AtomicBool, AtomicPtr, Ordering},
};

use mtld3d_core::{
    address_space::FreeSpace,
    crash_report::{
        MEM_COMMIT, MEM_FREE, MEM_IMAGE, ModuleName, PanicLine, QueriedRegion, ReportedFaults,
        code_bytes_withheld, image_contains, in_allocation, is_execute_fault, is_image_code,
        readable_span,
    },
};
use mtld3d_shared::crumb;

// NTSTATUS codes the handler filters on.
const STATUS_ACCESS_VIOLATION: u32 = 0xC000_0005;
const STATUS_DATATYPE_MISALIGNMENT: u32 = 0x8000_0002;
const STATUS_HEAP_CORRUPTION: u32 = 0xC000_0374;
const STATUS_PRIVILEGED_INSTRUCTION: u32 = 0xC000_0096;
const STATUS_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
const STATUS_STACK_BUFFER_OVERRUN: u32 = 0xC000_0409;
const STATUS_ASSERTION_FAILURE: u32 = 0xC000_0420;

const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
pub const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 4;
/// `GetModuleHandleEx` flag that leaves the module's reference count as it is.
const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 2;
/// `GetModuleHandleEx` flag that keeps the module loaded until the process ends.
pub const GET_MODULE_HANDLE_EX_FLAG_PIN: u32 = 1;
/// What opens the panic line in the log, ahead of std's own wording.
const PANIC_PREFIX: &str = "[mtld3d::d3d9] PANIC: ";
/// The name a panic line gives a thread that has none, as std's default hook does.
const UNNAMED_THREAD: &str = "<unnamed>";
/// Bytes of a thread's name a panic line carries.
const THREAD_NAME_CAPACITY: usize = 128;
/// UTF-16 units of a thread's description read at most, in search of its terminator.
const THREAD_DESCRIPTION_SCAN: usize = 512;

static INSTALLED: AtomicBool = AtomicBool::new(false);
static D3D9_HMODULE: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());
/// The main executable's base, which has no export directory to name it.
static EXE_HMODULE: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());
/// The registration `RtlAddVectoredExceptionHandler` handed back, for [`uninstall`].
static VEH_HANDLE: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());
/// Fault addresses outside our image that get a report, of either kind.
const FOREIGN_REPORT_LIMIT: usize = 64;
/// Reports of either kind that carry the free address space, whose walk can take milliseconds.
const FREE_SPACE_REPORT_LIMIT: usize = 4;
/// The lowest address an allocation can have, the end of the range null pointers reach.
const LOWEST_ALLOCATION: usize = 0x1_0000;
/// The addresses of the reported faults outside our image that hit allocated memory.
///
/// Some programs load their files page by page through access violations they
/// handle, from ever more places in their code. Those faults hit memory the
/// program reserved, so they are counted apart from [`STRAY_REPORTS`]. An
/// address gets one report, since each costs a module lookup and a crumb
/// dump. A static, as the exception handler is handed no object.
static ALLOCATED_REPORTS: ReportedFaults<FOREIGN_REPORT_LIMIT> = ReportedFaults::new();
/// The addresses of the other reported faults outside our image.
///
/// A null pointer, or one to freed address space, is among them, so handled
/// faults on allocated memory leave room for the crash it ends in. A static
/// for the reason [`ALLOCATED_REPORTS`] is.
static STRAY_REPORTS: ReportedFaults<FOREIGN_REPORT_LIMIT> = ReportedFaults::new();

/// The addresses of the faults in our image whose context line is in the log.
static OWN_CONTEXTS: ReportedFaults<8> = ReportedFaults::new();

/// Bytes of code a fault's context line shows, enough for any x86 instruction.
const CODE_BYTES: usize = 16;
/// Words a fault's context line searches for code addresses, from the stack pointer up.
const STACK_SCAN_WORDS: usize = 1024;
/// Code addresses a fault's context line lists at most.
const STACK_CODE_LIMIT: usize = 24;

/// Byte offset of `Esp` in the i386 `CONTEXT`.
#[cfg(target_arch = "x86")]
const CONTEXT_STACK_POINTER: usize = 0xc4;
/// Byte offset of `Rsp` in the x64 `CONTEXT`, the layout ARM64EC code is handed.
#[cfg(target_arch = "arm64ec")]
const CONTEXT_STACK_POINTER: usize = 0x98;
/// Byte offset of `Sp` in the ARM64 `CONTEXT`.
#[cfg(target_arch = "aarch64")]
const CONTEXT_STACK_POINTER: usize = 0x100;
/// Byte offset of `Lr` in the ARM64 `CONTEXT`.
#[cfg(target_arch = "aarch64")]
const CONTEXT_LINK_REGISTER: usize = 0xf8;

/// The registers a fault's context line names, with their byte offsets in the i386 `CONTEXT`.
#[cfg(target_arch = "x86")]
const REGISTERS: &[(&[u8], usize)] = &[
    (b" eax=", 0xb0),
    (b" ebx=", 0xa4),
    (b" ecx=", 0xac),
    (b" edx=", 0xa8),
    (b" esi=", 0xa0),
    (b" edi=", 0x9c),
    (b" ebp=", 0xb4),
    (b" esp=", CONTEXT_STACK_POINTER),
];
/// The registers a fault's context line names, with their byte offsets in the x64 `CONTEXT`.
#[cfg(target_arch = "arm64ec")]
const REGISTERS: &[(&[u8], usize)] = &[
    (b" rax=", 0x78),
    (b" rbx=", 0x90),
    (b" rcx=", 0x80),
    (b" rdx=", 0x88),
    (b" rsi=", 0xa8),
    (b" rdi=", 0xb0),
    (b" rbp=", 0xa0),
    (b" rsp=", CONTEXT_STACK_POINTER),
    (b" r8=", 0xb8),
    (b" r9=", 0xc0),
    (b" r10=", 0xc8),
    (b" r11=", 0xd0),
    (b" r12=", 0xd8),
    (b" r13=", 0xe0),
    (b" r14=", 0xe8),
    (b" r15=", 0xf0),
];
/// The registers a fault's context line names, with their byte offsets in the ARM64 `CONTEXT`.
#[cfg(target_arch = "aarch64")]
const REGISTERS: &[(&[u8], usize)] = &[
    (b" x0=", 0x08),
    (b" x1=", 0x10),
    (b" x2=", 0x18),
    (b" x3=", 0x20),
    (b" x8=", 0x48),
    (b" fp=", 0xf0),
    (b" lr=", CONTEXT_LINK_REGISTER),
    (b" sp=", CONTEXT_STACK_POINTER),
];

/// `MEMORY_BASIC_INFORMATION`, one region of the address space.
#[repr(C)]
struct MemoryBasicInformation {
    base_address: *mut c_void,
    allocation_base: *mut c_void,
    allocation_protect: u32,
    region_size: usize,
    state: u32,
    protect: u32,
    kind: u32,
}

impl MemoryBasicInformation {
    /// The region's extent and access, as the readability check takes them.
    fn region(&self) -> QueriedRegion {
        QueriedRegion::new(
            self.base_address as usize,
            self.region_size,
            self.state,
            self.protect,
        )
    }
}

/// Free address space of this process: the sum of the usable free regions and the largest.
///
/// The free figure the address-space watch and the crash lines report. It is
/// not `GlobalMemoryStatusEx`'s `ullAvailVirtual`, which Wine computes as the
/// total minus the process working set (see `mtld3d_core::address_space`).
/// Free space that no single allocation can use is what fails a DLL load or a
/// game's streaming block long before the total runs out, so both come from
/// the same walk. Allocation-free, so the exception handler can call it.
pub fn free_space() -> FreeSpace {
    let mut space = FreeSpace::new();
    walk_regions(|addr, info| {
        space.add_region(info.state == MEM_FREE, addr as u64, info.region_size as u64);
    });
    space
}

/// Visit every region of the address space in address order, with its base address.
///
/// One `VirtualQuery` per region (a few thousand calls), stopping where the
/// query fails or the address would wrap.
fn walk_regions(mut visit: impl FnMut(usize, &MemoryBasicInformation)) {
    let mut addr = 0usize;
    while let Some(info) = query_region(addr) {
        visit(addr, &info);
        let Some(next) = addr.checked_add(info.region_size) else {
            break;
        };
        addr = next;
    }
}

/// The region that holds `addr`, or `None` when the query fails.
fn query_region(addr: usize) -> Option<MemoryBasicInformation> {
    let mut info = MemoryBasicInformation {
        base_address: core::ptr::null_mut(),
        allocation_base: core::ptr::null_mut(),
        allocation_protect: 0,
        region_size: 0,
        state: 0,
        protect: 0,
        kind: 0,
    };
    // SAFETY: kernel32 export filling a struct of the size passed; `addr` is
    // only used as a query key.
    let got = unsafe {
        VirtualQuery(
            addr as *const c_void,
            &raw mut info,
            size_of::<MemoryBasicInformation>(),
        )
    };
    (got != 0 && info.region_size != 0).then_some(info)
}

const MEM_RESERVE: u32 = 0x2000;
const MEM_MAPPED: u32 = 0x4_0000;

/// A summary of the address space: region counts by state and the largest regions.
///
/// One line of text for the log, built when the free space crosses one of
/// the watch's thresholds, so the log names who owns the space (image,
/// mapped file, private commit, private reserve) and where the biggest holes
/// are.
pub fn address_space_map() -> String {
    let mut regions: Vec<(usize, usize, u32, u32)> = Vec::new();
    walk_regions(|addr, info| regions.push((addr, info.region_size, info.state, info.kind)));
    let mut free = 0usize;
    let mut committed = 0usize;
    let mut reserved = 0usize;
    let mut image = 0usize;
    let mut mapped = 0usize;
    let mut free_holes = 0usize;
    let mut used_regions = 0usize;
    for &(_, size, state, kind) in &regions {
        if state == MEM_FREE {
            free += size;
            free_holes += 1;
            continue;
        }
        used_regions += 1;
        if kind == MEM_IMAGE {
            image += size;
        } else if kind == MEM_MAPPED {
            mapped += size;
        } else if state == MEM_COMMIT {
            committed += size;
        } else if state == MEM_RESERVE {
            reserved += size;
        }
    }
    let mut out = format!(
        "regions used={used_regions} free_holes={free_holes}; MiB: free={} image={} mapped={} \
         private_commit={} private_reserve={}; largest used:",
        free >> 20,
        image >> 20,
        mapped >> 20,
        committed >> 20,
        reserved >> 20
    );
    let mut used: Vec<_> = regions
        .iter()
        .filter(|r| r.2 != MEM_FREE)
        .copied()
        .collect();
    used.sort_by_key(|r| core::cmp::Reverse(r.1));
    for (base, size, state, kind) in used.into_iter().take(12) {
        let what = if kind == MEM_IMAGE {
            "image"
        } else if kind == MEM_MAPPED {
            "mapped"
        } else if state == MEM_COMMIT {
            "commit"
        } else {
            "reserve"
        };
        let _ = core::fmt::Write::write_fmt(
            &mut out,
            format_args!(" {base:#010x}+{}M({what})", size >> 20),
        );
    }
    let mut holes: Vec<_> = regions
        .iter()
        .filter(|r| r.2 == MEM_FREE)
        .copied()
        .collect();
    holes.sort_by_key(|r| core::cmp::Reverse(r.1));
    out.push_str("; largest holes:");
    for (base, size, _, _) in holes.into_iter().take(6) {
        let _ =
            core::fmt::Write::write_fmt(&mut out, format_args!(" {base:#010x}+{}M", size >> 20));
    }
    out
}

#[repr(C)]
struct ExceptionRecord {
    code: u32,
    flags: u32,
    nested: *mut Self,
    address: *mut c_void,
    n_params: u32,
    information: [usize; 15],
}

#[repr(C)]
struct ExceptionPointers {
    record: *mut ExceptionRecord,
    context: *mut c_void,
}

type VectoredHandler = extern "system" fn(*mut ExceptionPointers) -> i32;

unsafe extern "system" {
    fn RtlAddVectoredExceptionHandler(first: u32, handler: VectoredHandler) -> *mut c_void;
    fn RtlRemoveVectoredExceptionHandler(handle: *mut c_void) -> u32;
    pub fn GetModuleHandleExA(flags: u32, module_name: *const u8, out: *mut *mut c_void) -> i32;
    fn GetModuleFileNameW(module: *mut c_void, filename: *mut u16, size: u32) -> u32;
    fn GetLastError() -> u32;
    fn SetLastError(error: u32);
    fn VirtualQuery(
        address: *const c_void,
        buffer: *mut MemoryBasicInformation,
        length: usize,
    ) -> usize;
    fn GetCurrentThread() -> *mut c_void;
    fn GetCurrentThreadId() -> u32;
    fn GetThreadDescription(thread: *mut c_void, description: *mut *mut u16) -> i32;
    fn LocalFree(memory: *mut c_void) -> *mut c_void;
}

/// Install the VEH and the panic hook. Idempotent.
///
/// `d3d9_module` is the `HMODULE` passed to `DllMain` — saved so we can
/// later check whether a faulting PC lives in our DLL image.
pub fn install(d3d9_module: *mut c_void) {
    if INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }

    if std::env::var_os("RUST_BACKTRACE").is_none() {
        // `full` over `1` because Wine's unwinder returns very few
        // frames; the `1`-mode elision of std-internal frames usually
        // strips the result to empty. `full` keeps everything captured.
        // SAFETY: DllMain runs single-threaded on the main thread
        // before any of our spawned threads exist.
        unsafe { std::env::set_var("RUST_BACKTRACE", "full") };
    }

    D3D9_HMODULE.store(d3d9_module, Ordering::Release);
    let mut exe: *mut c_void = core::ptr::null_mut();
    // SAFETY: kernel32 export; a null name asks for the main executable, and
    // the handle is borrowed.
    let found = unsafe {
        GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            core::ptr::null(),
            &raw mut exe,
        )
    };
    if found != 0 {
        EXE_HMODULE.store(exe, Ordering::Release);
    }
    // SAFETY: ntdll export; safe to call from DllMain.
    let veh = unsafe { RtlAddVectoredExceptionHandler(1, handler) };
    VEH_HANDLE.store(veh, Ordering::Release);
    install_panic_hook();
}

/// Remove the VEH before the image goes away. Idempotent.
///
/// Called from `DllMain` `PROCESS_DETACH` when no device was created: a
/// `FreeLibrary` the process survives, or the exit of a process that never
/// created one. Once a device exists the image is pinned, so the only
/// detach left is process exit, which terminates the process instead and
/// never gets here.
pub fn uninstall() {
    if !INSTALLED.swap(false, Ordering::AcqRel) {
        return;
    }
    let veh = VEH_HANDLE.swap(core::ptr::null_mut(), Ordering::AcqRel);
    if veh.is_null() {
        return;
    }
    // SAFETY: `veh` is the live registration `install` stored; ntdll export.
    unsafe { RtlRemoveVectoredExceptionHandler(veh) };
}

fn install_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // A panic ends the process: its report may open the early log, with
        // the lines queued since load ahead of it.
        super::log_sink::forward_parked();
        write_panic_line(info);
        super::log_sink::write_crash(b"[mtld3d::d3d9] PANIC - dumping crumb trail:\n");
        crumb::dump_recent(32);
        emit_image_bases();
        // Chain to the default hook, which prints the same report to stderr
        // and a backtrace (possibly empty on Wine). The log has the report
        // already; backtrace quality is best-effort.
        prev(info);
    }));
}

/// Write the panic's thread, location and message into the log, as std's default hook words them.
///
/// The default hook prints them to stderr only, which a game a launcher
/// spawned does not have, and under `panic = "abort"` nothing runs after the
/// hooks. So the line goes out here, synchronously, before the crumb trail.
/// It reads no Rust thread-local and allocates nothing from the Rust
/// allocator: `std::thread::current` may allocate on a thread std has not
/// seen and panics on one past its thread-local teardown, and a panic inside
/// the hook would abort before the line is written. The thread's name comes
/// from its Win32 description instead, which std sets for every thread it
/// names, and the id is the one the default hook prints.
fn write_panic_line(info: &std::panic::PanicHookInfo<'_>) {
    let mut name = [0u8; THREAD_NAME_CAPACITY];
    let name = thread_name(&mut name);
    // SAFETY: kernel32 export with no arguments.
    let thread_id = unsafe { GetCurrentThreadId() };
    let line = PanicLine::new(
        PANIC_PREFIX,
        name,
        thread_id,
        info.location(),
        info.payload_as_str(),
    );
    super::log_sink::write_crash(line.bytes());
}

/// The calling thread's Win32 description as UTF-8 in `buf`, or `<unnamed>` when it has none.
///
/// `GetThreadDescription` hands back a buffer from the process heap, not
/// from the Rust allocator, freed here with `LocalFree`. A name longer than
/// `buf` is cut, at a character boundary.
fn thread_name(buf: &mut [u8; THREAD_NAME_CAPACITY]) -> &str {
    // SAFETY: kernel32 export; the pseudo-handle names the calling thread.
    let thread = unsafe { GetCurrentThread() };
    let mut description: *mut u16 = core::ptr::null_mut();
    // SAFETY: kernel32 export writing one pointer to the out slot given.
    let hr = unsafe { GetThreadDescription(thread, &raw mut description) };
    if hr < 0 || description.is_null() {
        return UNNAMED_THREAD;
    }
    let mut units = 0;
    while units < THREAD_DESCRIPTION_SCAN {
        let unit = description.wrapping_add(units);
        // SAFETY: the description is NUL-terminated and the scan stops at
        // the terminator, so every unit read lies inside it.
        if unsafe { unit.read() } == 0 {
            break;
        }
        units += 1;
    }
    // SAFETY: the `units` units ahead of the terminator, read above.
    let units = unsafe { core::slice::from_raw_parts(description, units) };
    let mut pos = 0;
    push_utf16(buf, &mut pos, units);
    // SAFETY: the buffer `GetThreadDescription` allocated, freed once.
    unsafe { LocalFree(description.cast()) };
    let text = match core::str::from_utf8(&buf[..pos]) {
        Ok(text) => text,
        Err(cut) => core::str::from_utf8(&buf[..cut.valid_up_to()]).unwrap_or_default(),
    };
    if text.is_empty() {
        UNNAMED_THREAD
    } else {
        text
    }
}

/// Print the runtime load bases for our own DLL(s).
///
/// Wine's `dbghelp` rarely loads PDBs end-to-end, so symbolicated frames
/// inside d3d9.dll come out as `<unknown>` in std's backtrace. Knowing the
/// load base lets you compute RVAs (`pc - base`) and resolve them
/// externally:
///
/// ```sh
/// llvm-symbolizer --obj=windows/target/i686-pc-windows-msvc/release/d3d9.dll \
///                 --pdb=windows/target/i686-pc-windows-msvc/release/d3d9.pdb \
///                 <RVA>
/// ```
fn emit_image_bases() {
    let our = D3D9_HMODULE.load(Ordering::Acquire);
    if our.is_null() {
        return;
    }
    let mut buf = [0u8; 64];
    let mut pos = 0;
    push(&mut buf, &mut pos, b"[mtld3d::d3d9] d3d9.dll base=");
    push_hex(&mut buf, &mut pos, our as usize as u64);
    push(&mut buf, &mut pos, b"\n");
    super::log_sink::write_crash(&buf[..pos]);
}

extern "system" fn handler(ep: *mut ExceptionPointers) -> i32 {
    if ep.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: ep non-null per check; kernel-supplied for handler lifetime.
    let rec = unsafe { (*ep).record };
    if rec.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: rec non-null per check.
    let code = unsafe { (*rec).code };
    // SAFETY: rec non-null per check.
    let addr = unsafe { (*rec).address };

    let always_fatal = matches!(
        code,
        STATUS_HEAP_CORRUPTION | STATUS_STACK_BUFFER_OVERRUN | STATUS_ASSERTION_FAILURE
    );
    let possibly_fatal = matches!(
        code,
        STATUS_ACCESS_VIOLATION
            | STATUS_DATATYPE_MISALIGNMENT
            | STATUS_PRIVILEGED_INSTRUCTION
            | STATUS_ILLEGAL_INSTRUCTION
    );
    if !always_fatal && !possibly_fatal {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // The program may handle the fault and then read the last error it had
    // before, which the report's own calls replace when they fail.
    // SAFETY: kernel32 export reading the calling thread's own slot.
    let last_error = unsafe { GetLastError() };

    // Diagnostic-only. Do NOT terminate — let SEH unwind so the game's own
    // unhandled-exception filter still gets to write its crash report.
    // Only an always-fatal code is known to end the process here; a fault in
    // our image is still a first chance a frame up the stack may handle.
    if always_fatal || fault_in_our_dll(addr) {
        let line = fatal_line(code, addr);
        if always_fatal {
            super::log_sink::write_crash(line.bytes());
        } else {
            super::log_sink::write_fault(line.bytes());
        }
        if OWN_CONTEXTS.claim(addr as usize).is_some() {
            // SAFETY: rec and ep non-null per check, alive for the handler's duration.
            report_fault_context(unsafe { &*rec }, unsafe { (*ep).context });
        }
        crumb::dump_recent(32);
    } else {
        // SAFETY: rec and ep non-null per check, alive for the handler's duration.
        report_foreign_fault(unsafe { &*rec }, unsafe { (*ep).context });
    }
    // SAFETY: kernel32 export writing the calling thread's own slot.
    unsafe { SetLastError(last_error) };
    EXCEPTION_CONTINUE_SEARCH
}

/// Note a fault in someone else's code, with the module it landed in.
///
/// Wine names the address of an unhandled fault but not the module, and a
/// launcher-spawned game leaves no way to run the debugger afterwards. The
/// first fault at each of [`FOREIGN_REPORT_LIMIT`] addresses, counted apart
/// for faults on allocated memory and for all others, gets the owning
/// module's path, its context ([`report_fault_context`]) and our most recent
/// API crumbs, which is usually enough to tell "the game dereferenced what we
/// returned" from "unrelated". The first [`FREE_SPACE_REPORT_LIMIT`] of
/// either kind also carry the free address space.
///
/// An execute fault at an address no module holds, a call or
/// jump through a null or stale pointer, names no module, and the line then
/// also names the caller: `caller=` with the address it would return to and
/// `caller_module=` and `caller_base=` with the module holding that. A data
/// fault in code no module holds (a hook trampoline, unpacked protector
/// code) gets no caller fields, since the top of its stack is no return
/// address.
fn report_foreign_fault(record: &ExceptionRecord, context: *mut c_void) {
    let addr = record.address as usize;
    let reports = if hits_allocation(record) {
        &ALLOCATED_REPORTS
    } else {
        &STRAY_REPORTS
    };
    let Some(number) = reports.claim(addr) else {
        return;
    };
    let execute = record.code == STATUS_ACCESS_VIOLATION
        && is_execute_fault(record.n_params, record.information[1], addr);
    let module = module_holding(addr);
    let mut path = [0u16; 260];
    // Room for two module paths of `path`'s length.
    let mut buf = [0u8; 2048];
    let mut pos = 0;
    push(
        &mut buf,
        &mut pos,
        b"[mtld3d::d3d9] fault outside d3d9.dll: code=",
    );
    push_hex(&mut buf, &mut pos, u64::from(record.code));
    push(&mut buf, &mut pos, b" addr=");
    push_hex(&mut buf, &mut pos, addr as u64);
    push_module(
        &mut buf,
        &mut pos,
        &mut path,
        module,
        b" module=",
        b" base=",
    );
    if execute && module.is_none() {
        push(&mut buf, &mut pos, b" caller=");
        match caller_address(context) {
            Some(caller) => {
                push_hex(&mut buf, &mut pos, caller as u64);
                push_module(
                    &mut buf,
                    &mut pos,
                    &mut path,
                    module_holding(caller),
                    b" caller_module=",
                    b" caller_base=",
                );
            }
            None => push(&mut buf, &mut pos, b"?"),
        }
    }
    if number < FREE_SPACE_REPORT_LIMIT {
        push_free_space(&mut buf, &mut pos);
    }
    push(&mut buf, &mut pos, b"\n");
    // A first chance: the fault may be handled, so the line opens no log.
    super::log_sink::write_fault(&buf[..pos]);
    report_fault_context(record, context);
    crumb::dump_recent(16);
}

/// Whether a fault is an access violation on memory that belongs to an allocation.
///
/// A target below [`LOWEST_ALLOCATION`] is in none, so a probe through a null
/// pointer costs no query.
fn hits_allocation(record: &ExceptionRecord) -> bool {
    record.code == STATUS_ACCESS_VIOLATION
        && record.n_params >= 2
        && record.information[1] >= LOWEST_ALLOCATION
        && in_allocation(
            query_region(record.information[1])
                .map(|info| info.region())
                .as_ref(),
        )
}

/// Write what the faulting instruction and its thread held, on a line after the fault's own.
///
/// `access=` and `target=` say what an access violation did at which
/// address, `bytes=` is the code at the pc, so the instruction can be read
/// without the program's file, the registers follow by name, and `stack=`
/// lists the code addresses on top of the stack, the callers among them. A
/// pc outside executable memory gets a word in place of the bytes, and any
/// other part that cannot be read is left out.
fn report_fault_context(record: &ExceptionRecord, context: *mut c_void) {
    // Room for every field at its longest.
    let mut buf = [0u8; 2048];
    let mut pos = 0;
    push(&mut buf, &mut pos, b"[mtld3d::d3d9] fault context:");
    if record.code == STATUS_ACCESS_VIOLATION && record.n_params >= 2 {
        let access: &[u8] = match record.information[0] {
            0 => b" access=read target=",
            1 => b" access=write target=",
            _ => b" access=execute target=",
        };
        push(&mut buf, &mut pos, access);
        push_hex(&mut buf, &mut pos, record.information[1] as u64);
    }
    push_code_bytes(&mut buf, &mut pos, record.address as usize);
    for &(label, offset) in REGISTERS {
        if let Some(value) = context_register(context, offset) {
            push(&mut buf, &mut pos, label);
            push_hex(&mut buf, &mut pos, value as u64);
        }
    }
    push_stack_code(&mut buf, &mut pos, context);
    push(&mut buf, &mut pos, b"\n");
    super::log_sink::write_fault(&buf[..pos]);
}

/// Append ` bytes=` and the code at `pc`, as far as it can be read, or why there is none.
fn push_code_bytes(buf: &mut [u8], pos: &mut usize, pc: usize) {
    push(buf, pos, b" bytes=");
    let region = query_region(pc).map(|info| info.region());
    if let Some(reason) = code_bytes_withheld(region.as_ref(), pc) {
        push(buf, pos, reason.as_bytes());
        return;
    }
    let Some(region) = region else {
        return;
    };
    for index in 0..CODE_BYTES {
        let addr = pc.wrapping_add(index);
        if !readable_span(&region, addr, 1) {
            break;
        }
        // SAFETY: the byte lies in committed, readable memory, per the check above.
        push_byte(buf, pos, unsafe { (addr as *const u8).read() });
    }
}

/// Append ` stack=` and the words on top of the stack that point into a module's code.
///
/// Each is the module and the offset in it, the form a disassembler takes.
/// Return addresses are among them; so is any stale one a frame left behind.
/// The query and the module's own headers name it, not the loader, so this
/// takes no loader lock, and no other content of the stack is written.
fn push_stack_code(buf: &mut [u8], pos: &mut usize, context: *mut c_void) {
    push(buf, pos, b" stack=");
    let Some(top) = context_register(context, CONTEXT_STACK_POINTER) else {
        return;
    };
    let Some(region) = query_region(top).map(|info| info.region()) else {
        return;
    };
    let mut listed = 0;
    for index in 0..STACK_SCAN_WORDS {
        let addr = top.wrapping_add(index * size_of::<usize>());
        if listed == STACK_CODE_LIMIT || !readable_span(&region, addr, size_of::<usize>()) {
            break;
        }
        // SAFETY: the word lies in committed, readable memory, per the check above.
        let word = unsafe { (addr as *const usize).read_unaligned() };
        let Some(base) = image_code_base(word) else {
            continue;
        };
        if listed > 0 {
            push(buf, pos, b",");
        }
        push_module_label(buf, pos, base);
        push(buf, pos, b"+");
        push_hex(buf, pos, word.wrapping_sub(base) as u64);
        listed += 1;
    }
}

/// Append the file name of the module at `base`, `exe` for the program, or the base itself.
fn push_module_label(buf: &mut [u8], pos: &mut usize, base: usize) {
    if base == EXE_HMODULE.load(Ordering::Acquire) as usize {
        push(buf, pos, b"exe");
    } else if let Some(name) = ModuleName::of_image(base, read_checked) {
        push(buf, pos, name.bytes());
    } else {
        push_hex(buf, pos, base as u64);
    }
}

/// Fill `out` from `addr`, or answer `false` when those bytes cannot be read.
fn read_checked(addr: usize, out: &mut [u8]) -> bool {
    let readable =
        query_region(addr).is_some_and(|info| readable_span(&info.region(), addr, out.len()));
    if readable {
        // SAFETY: the bytes lie in committed, readable memory, per the check
        // above, and `out` is a buffer of the caller's stack.
        unsafe {
            core::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), out.len());
        }
    }
    readable
}

/// The base of the module whose code holds `addr`, or `None` when no module's does.
fn image_code_base(addr: usize) -> Option<usize> {
    let info = query_region(addr)?;
    is_image_code(info.state, info.protect, info.kind).then_some(info.allocation_base as usize)
}

/// The module whose image holds `addr`, or `None` when no image does.
///
/// `GetModuleHandleEx` answers a null address with the main executable, so a
/// null address is ruled out first. For any other address the loader bounds
/// it against each module's extent itself (`LdrFindEntryForAddress`), so the
/// module's own headers, which a protector may have wiped, are not read.
///
/// The lookup takes Wine's loader lock for the walk of the module list
/// (`RtlPcToFileHeader` enters `loader_section` in `dlls/ntdll/loader.c`).
/// The lock is a critical section, so a fault on the thread that holds it
/// re-enters it, and only a reported fault costs this, at most
/// [`FOREIGN_REPORT_LIMIT`] of either kind. The handle is borrowed: without
/// `UNCHANGED_REFCOUNT` every report would add a reference the faulting
/// module never loses.
fn module_holding(addr: usize) -> Option<*mut c_void> {
    if addr == 0 {
        return None;
    }
    let mut module: *mut c_void = core::ptr::null_mut();
    // SAFETY: kernel32 export; `addr` is only used as a lookup key.
    let found = unsafe {
        GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            addr as *const u8,
            &raw mut module,
        )
    };
    (found != 0 && !module.is_null()).then_some(module)
}

/// Append `label` and the path of `module`, then `base_label` and its base, or `label` and `?`.
///
/// `path` is the scratch the file name is read into. The wide form, since
/// the ANSI one converts through a buffer it allocates on the process heap;
/// it takes the loader lock as [`module_holding`] does.
fn push_module(
    buf: &mut [u8],
    pos: &mut usize,
    path: &mut [u16; 260],
    module: Option<*mut c_void>,
    label: &[u8],
    base_label: &[u8],
) {
    let path_len = module.map_or(0, |module| {
        // SAFETY: kernel32 export writing at most `path.len()` UTF-16 units.
        unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), 260) }
    });
    push(buf, pos, label);
    let Some(module) = module.filter(|_| path_len != 0) else {
        push(buf, pos, b"?");
        return;
    };
    let n = (path_len as usize).min(path.len());
    push_utf16(buf, pos, &path[..n]);
    push(buf, pos, base_label);
    push_hex(buf, pos, module as usize as u64);
}

/// Where the code that reached the faulting pc returns to, from the faulting thread's context.
///
/// On x86 the word at the top of the stack: a call leaves its return address
/// there, and so does the call into a stub that jumps on through a table (a
/// proxy DLL's `jmp [slot]` with a null slot). `None` when the stack pointer
/// does not point at readable memory.
///
/// On ARM64EC this is right for an emulated x64 caller. A `blr` through a
/// null pointer from native ARM64EC code leaves its return address in `Lr`
/// (offset 0x120 of the x64-layout context), not at `[Sp]`, so that case
/// reports whatever word the stack holds.
#[cfg(not(target_arch = "aarch64"))]
fn caller_address(context: *mut c_void) -> Option<usize> {
    read_stack_word(context_register(context, CONTEXT_STACK_POINTER)?)
}

/// Where the code that reached the faulting pc returns to, from the faulting thread's context.
///
/// On ARM64 the link register, which a branch with link sets.
#[cfg(target_arch = "aarch64")]
const fn caller_address(context: *mut c_void) -> Option<usize> {
    context_register(context, CONTEXT_LINK_REGISTER)
}

/// The pointer-sized register at byte `offset` of the `CONTEXT` the handler was given.
const fn context_register(context: *mut c_void, offset: usize) -> Option<usize> {
    if context.is_null() {
        return None;
    }
    let register = context
        .cast::<u8>()
        .wrapping_add(offset)
        .cast::<[u8; size_of::<usize>()]>();
    // SAFETY: the system hands the handler a whole `CONTEXT` of this
    // architecture, which holds a pointer-sized register at `offset`.
    Some(usize::from_ne_bytes(unsafe { register.read() }))
}

/// The word at `addr` on the faulting thread's stack, or `None` when it cannot be read.
///
/// The stack pointer of a faulting thread may be anything, so the region
/// that holds it has to be committed and readable before the read.
#[cfg(not(target_arch = "aarch64"))]
fn read_stack_word(addr: usize) -> Option<usize> {
    let region = query_region(addr)?.region();
    if !readable_span(&region, addr, size_of::<usize>()) {
        return None;
    }
    // SAFETY: the word lies in committed, readable memory, per the query above.
    Some(unsafe { (addr as *const usize).read_unaligned() })
}

/// Append the free address space so a crash line carries it.
fn push_free_space(buf: &mut [u8], pos: &mut usize) {
    let space = free_space();
    push(buf, pos, b" free_mib=");
    push_hex(buf, pos, space.total_mib());
    push(buf, pos, b" largest_free_mib=");
    push_hex(buf, pos, space.largest_mib());
}

/// Whether `addr` lies in this image, from its own headers.
///
/// Every access violation and illegal instruction in the process asks this,
/// so it makes no call: no loader lock, and no reference taken on the module
/// that faulted.
fn fault_in_our_dll(addr: *mut c_void) -> bool {
    let base = D3D9_HMODULE.load(Ordering::Acquire) as usize;
    if base == 0 {
        return false;
    }
    // SAFETY: `base` is this image's `HMODULE` from `DllMain`, and the
    // handler is registered only while the image is mapped.
    let Some(size) = (unsafe { mtld3d_shared::identity::image_size(base) }) else {
        return false;
    };
    image_contains(base, size, addr as usize)
}

/// The `FATAL` line for an exception in our image or with a fatal code, in a fixed buffer.
struct FatalLine {
    buf: [u8; 160],
    len: usize,
}

impl FatalLine {
    /// The line's bytes.
    fn bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

fn fatal_line(code: u32, addr: *mut c_void) -> FatalLine {
    let mut buf = [0u8; 160];
    let mut pos = 0;
    push(&mut buf, &mut pos, b"[mtld3d::d3d9] FATAL: code=");
    push_hex(&mut buf, &mut pos, u64::from(code));
    push(&mut buf, &mut pos, b" addr=");
    push_hex(&mut buf, &mut pos, addr as usize as u64);
    push_free_space(&mut buf, &mut pos);
    push(&mut buf, &mut pos, b"\n");
    FatalLine { buf, len: pos }
}

fn push(buf: &mut [u8], pos: &mut usize, bytes: &[u8]) {
    let avail = buf.len() - *pos;
    let take = bytes.len().min(avail);
    buf[*pos..*pos + take].copy_from_slice(&bytes[..take]);
    *pos += take;
}

/// Append UTF-16 text as UTF-8, an unpaired surrogate as U+FFFD.
fn push_utf16(buf: &mut [u8], pos: &mut usize, units: &[u16]) {
    for c in char::decode_utf16(units.iter().copied()) {
        let mut utf8 = [0u8; 4];
        let c = c.unwrap_or(char::REPLACEMENT_CHARACTER);
        push(buf, pos, c.encode_utf8(&mut utf8).as_bytes());
    }
}

/// Append `v` as two hexadecimal digits.
fn push_byte(buf: &mut [u8], pos: &mut usize, v: u8) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    push(
        buf,
        pos,
        &[HEX[usize::from(v >> 4)], HEX[usize::from(v & 0xf)]],
    );
}

fn push_hex(buf: &mut [u8], pos: &mut usize, v: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    if *pos + 18 > buf.len() {
        return;
    }
    buf[*pos] = b'0';
    buf[*pos + 1] = b'x';
    *pos += 2;
    for i in (0..16).rev() {
        let nib = usize::try_from((v >> (i * 4)) & 0xf).expect("4-bit nibble fits usize");
        buf[*pos] = HEX[nib];
        *pos += 1;
    }
}
