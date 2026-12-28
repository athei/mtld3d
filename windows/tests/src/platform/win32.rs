//! The Win32 implementation of the platform interface, for the suite Wine runs.
//!
//! Minimal hand-rolled Win32 bindings and the window plumbing every harness
//! needs, kept to bare `extern "system"` blocks (house style: no `windows`
//! crate dependency); only the calls the tests exercise are declared.
//! [`os`] holds what the Win32-only tests reach directly.

use core::ffi::{c_char, c_void};
use std::{
    path::{Path, PathBuf},
    sync::{Mutex, Once, PoisonError},
    time::{Duration, Instant},
};

use mtld3d_types::{ICONINFO, IDirect3DDevice9Vtbl};

use crate::platform::WindowStyle;

#[path = "win32/d3d11.rs"]
mod d3d11;
#[path = "win32/harness_ext.rs"]
mod harness_ext;

// `d3d9.dll` is resolved at load time through `raw-dylib`; on i386 its exports
// are undecorated `stdcall`, on x64 and ARM64 they are plain. Wine resolves the
// DLL from the prefix `make install` populates.
#[cfg_attr(
    target_arch = "x86",
    link(name = "d3d9", kind = "raw-dylib", import_name_type = "undecorated")
)]
#[cfg_attr(
    any(target_arch = "x86_64", target_arch = "aarch64"),
    link(name = "d3d9", kind = "raw-dylib")
)]
unsafe extern "system" {
    fn Direct3DCreate9(sdk_version: u32) -> *mut c_void;
}

#[link(name = "user32")]
unsafe extern "system" {
    fn RegisterClassExA(wc: *const WndClassExA) -> u16;
    fn CreateWindowExA(
        ex_style: u32,
        class_name: *const c_char,
        window_name: *const c_char,
        style: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        parent: usize,
        menu: usize,
        instance: usize,
        param: *const c_void,
    ) -> usize;
    fn DestroyWindow(hwnd: usize) -> i32;
    fn DefWindowProcA(hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> isize;
    fn DefWindowProcW(hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> isize;
    fn CallWindowProcA(prev: usize, hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> isize;
    fn CallWindowProcW(prev: usize, hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> isize;
    fn IsWindowUnicode(hwnd: usize) -> i32;
    fn PeekMessageA(
        msg: *mut Msg,
        hwnd: usize,
        filter_min: u32,
        filter_max: u32,
        remove: u32,
    ) -> i32;
    fn MsgWaitForMultipleObjectsEx(
        count: u32,
        handles: *const usize,
        millis: u32,
        wake_mask: u32,
        flags: u32,
    ) -> u32;
    fn TranslateMessage(msg: *const Msg) -> i32;
    fn DispatchMessageA(msg: *const Msg) -> isize;
    fn PostQuitMessage(exit_code: i32);
    fn LoadCursorA(instance: usize, cursor_name: *const c_char) -> usize;
    fn SendMessageA(hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> isize;
    fn GetCursor() -> usize;
    fn GetCursorPos(point: *mut Point) -> i32;
    fn GetCursorInfo(info: *mut c_void) -> i32;
    fn ClipCursor(rect: *const Rect) -> i32;
    fn GetClipCursor(rect: *mut Rect) -> i32;
    fn SetCursorPos(x: i32, y: i32) -> i32;
    fn ShowCursor(show: i32) -> i32;
    fn SetCapture(hwnd: usize) -> usize;
    fn ReleaseCapture() -> i32;
    fn GetCapture() -> usize;
    fn SetForegroundWindow(hwnd: usize) -> i32;
    fn GetForegroundWindow() -> usize;
    fn GetActiveWindow() -> usize;
    fn GetFocus() -> usize;
    fn SetCursor(cursor: usize) -> usize;
    fn GetIconInfo(icon: usize, info: *mut ICONINFO) -> i32;
    fn GetWindowRect(hwnd: usize, rect: *mut Rect) -> i32;
    fn GetClientRect(hwnd: usize, rect: *mut Rect) -> i32;
    fn GetWindowLongA(hwnd: usize, index: i32) -> i32;
    fn SetWindowLongA(hwnd: usize, index: i32, new_long: i32) -> i32;
    fn GetSystemMetrics(index: i32) -> i32;
    fn EnumDisplaySettingsW(device_name: *const u16, mode_num: u32, dev_mode: *mut DevModeW)
    -> i32;
    fn SetWindowPos(
        hwnd: usize,
        insert_after: usize,
        x: i32,
        y: i32,
        cx: i32,
        cy: i32,
        flags: u32,
    ) -> i32;
    fn GetDC(hwnd: usize) -> usize;
    fn ReleaseDC(hwnd: usize, hdc: usize) -> i32;
    fn SetPropA(hwnd: usize, name: *const c_char, data: usize) -> i32;
    fn GetPropA(hwnd: usize, name: *const c_char) -> usize;
    fn RemovePropA(hwnd: usize, name: *const c_char) -> usize;
    fn InSendMessage() -> i32;
    fn GetKeyboardState(state: *mut u8) -> i32;
    fn SetKeyboardState(state: *const u8) -> i32;
    fn SetParent(hwnd: usize, parent: usize) -> usize;
    fn ShowWindow(hwnd: usize, cmd: i32) -> i32;
}

// The `*WindowLongPtr*` calls are 64-bit exports only; 32-bit user32 answers
// the same calls through `GetWindowLongA`, `GetWindowLongW`, `SetWindowLongA`
// and `SetWindowLongW`, which the header aliases them to.
#[cfg(target_pointer_width = "64")]
#[link(name = "user32")]
unsafe extern "system" {
    fn GetWindowLongPtrA(hwnd: usize, index: i32) -> isize;
    fn GetWindowLongPtrW(hwnd: usize, index: i32) -> isize;
    fn SetWindowLongPtrA(hwnd: usize, index: i32, new_long: isize) -> isize;
    fn SetWindowLongPtrW(hwnd: usize, index: i32, new_long: isize) -> isize;
}

#[cfg(target_pointer_width = "32")]
#[link(name = "user32")]
unsafe extern "system" {
    fn GetWindowLongW(hwnd: usize, index: i32) -> i32;
    fn SetWindowLongW(hwnd: usize, index: i32, new_long: i32) -> i32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleA(name: *const c_char) -> usize;
    fn LoadLibraryA(name: *const c_char) -> usize;
    fn GetProcAddress(module: usize, name: *const c_char) -> *mut c_void;
    fn GetCurrentProcess() -> *mut c_void;
    fn TerminateProcess(process: *mut c_void, exit_code: u32) -> i32;
    fn GetLastError() -> u32;
    fn VirtualQuery(
        address: *const c_void,
        buffer: *mut MemoryBasicInformation,
        length: usize,
    ) -> usize;
    fn K32GetProcessMemoryInfo(
        process: *mut c_void,
        counters: *mut ProcessMemoryCounters,
        size: u32,
    ) -> i32;
    fn GetProcessTimes(
        process: *mut c_void,
        creation: *mut [u32; 2],
        exit: *mut [u32; 2],
        kernel: *mut [u32; 2],
        user: *mut [u32; 2],
    ) -> i32;
    fn VirtualAlloc(address: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
    fn VirtualProtect(address: *mut c_void, size: usize, protect: u32, old: *mut u32) -> i32;
    fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
    fn CreateJobObjectA(attributes: *const c_void, name: *const c_char) -> *mut c_void;
    fn SetInformationJobObject(job: *mut c_void, class: i32, info: *const c_void, len: u32) -> i32;
    fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn GetPixel(hdc: usize, x: i32, y: i32) -> u32;
    fn SetPixel(hdc: usize, x: i32, y: i32, color: u32) -> u32;
    fn GetBitmapBits(bitmap: *mut c_void, count: i32, bits: *mut c_void) -> i32;
    fn DeleteObject(object: *mut c_void) -> i32;
    fn ChoosePixelFormat(hdc: usize, pfd: *const PixelFormatDescriptor) -> i32;
    fn SetPixelFormat(hdc: usize, format: i32, pfd: *const PixelFormatDescriptor) -> i32;
}

/// `PIXELFORMATDESCRIPTOR`, its byte fields as one array.
///
/// The array is the run between `dwFlags` and `dwLayerMask`: byte 0 is
/// `iPixelType`, 1 `cColorBits`, 15 `cDepthBits`; the rest stay zero.
#[repr(C)]
struct PixelFormatDescriptor {
    size: u16,
    version: u16,
    flags: u32,
    bytes: [u8; 20],
    layer_mask: u32,
    visible_mask: u32,
    damage_mask: u32,
}

const _: () = assert!(size_of::<PixelFormatDescriptor>() == 40);

/// `MEM_COMMIT`: the region's pages are committed.
const MEM_COMMIT: u32 = 0x1000;
/// `MEM_RESERVE`: the region is reserved and not committed.
const MEM_RESERVE: u32 = 0x2000;
/// `MEM_FREE`: the region belongs to no allocation.
const MEM_FREE: u32 = 0x1_0000;
/// `MEM_RELEASE`: `VirtualFree` gives back the whole reservation.
const MEM_RELEASE: u32 = 0x8000;
/// `PAGE_NOACCESS`: any access to the page faults.
const PAGE_NOACCESS: u32 = 0x01;
/// `PAGE_READWRITE`.
const PAGE_READWRITE: u32 = 0x04;
/// Span of the readable part and of the guard of a [`GuardedSlice`].
///
/// 16 KiB, so the guard starts on a page boundary whether the host maps 4 KiB
/// or 16 KiB pages.
const GUARD_SPAN: usize = 16 * 1024;

/// The directory of the machine-wide display-mode lock, relative to the user's home.
const MODESET_LOCK_DIR: &str = r"Library\Caches\mtld3d";

/// Win32 `CREATE_SUSPENDED`: the new process's first thread starts suspended.
const CREATE_SUSPENDED: u32 = 0x0000_0004;
/// `JobObjectExtendedLimitInformation`, the class of [`JobLimits`].
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
/// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`: closing a job's last handle ends its processes.
const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

pub mod os {
    //! What only the Win32 tests reach: windows, messages, display modes, Direct3D 11, processes.
    //!
    //! The [`HarnessWin32`] and [`SurfaceDcGdi`] traits carry the harness's
    //! Win32-only methods; a test that calls them brings the trait into scope.

    pub use super::{
        Activation, GWL_EXSTYLE, GWL_STYLE, HARNESS_PROBE_REPLY, OsWindowStyle, Rect, SC_RESTORE,
        SUBCLASS_PROBE_REPLY, SuspendedChild, WA_ACTIVE, WA_INACTIVE, WM_ACTIVATE, WM_ACTIVATEAPP,
        WM_DISPLAYCHANGE, WM_HARNESS_POINTER_READ, WM_HARNESS_PROBE, WM_HARNESS_RESTORE, WM_SIZE,
        WM_SUBCLASS_PROBE, WM_SYSCOMMAND, WS_CAPTION, WS_CHILD, WS_EX_TOPMOST, WS_MINIMIZE,
        WS_POPUP, WS_VISIBLE, activation, call_procedure_directly, client_size,
        current_display_bits_per_pel, current_display_mode, current_display_refresh_hz,
        cursor_clip_made_of, cursor_info_after_message, cursor_is_live, cursor_mask_bits,
        d3d11::{D3d11Device, D3d11Texture},
        enumerate_display_sizes, enumerate_user32_display_modes, foreground_window,
        harness_ext::{HarnessWin32, SurfaceDcGdi, fullscreen_harness},
        harness_window_proc, harness_window_proc_w, hold_thread_keys, is_window_unicode,
        keep_commands, kept_commands, make_topmost, make_window_unicode, minimize_window,
        module_base, move_pointer, move_window_on_next_display_change, pointer_position,
        post_quit_message, pump_until_quiet, record_window_at_next_display_change,
        registry_display_mode, registry_display_refresh_hz, replace_import, run_at_next_message,
        screen_size, send_message, set_opengl_pixel_format, set_parent, set_window_long,
        set_window_pos, show_win32_cursor, show_window, spawn_suspended_child, subclass_window,
        subclass_window_proc, unsubclass_window, window_at_display_change, window_long,
        window_proc, window_proc_w, window_rect,
    };
}

/// End this process at once with exit status `code`, running no exit handler.
///
/// mtld3d's `d3d9.dll` terminates the process from its `DLL_PROCESS_DETACH`
/// at process exit once a device has been created (it cannot survive
/// snmalloc's thread-local teardown on Wine's 1 MB main-thread stack), so a
/// test binary's exit status is the one that `TerminateProcess` carries, and
/// a test process that has to fail ends through `TerminateProcess` itself.
/// `TerminateProcess` on the current process does not return.
pub fn terminate(code: u32) -> ! {
    // SAFETY: Win32 GetCurrentProcess returns a pseudo-handle for the current
    // process.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: the current process's pseudo-handle; the documented
    // self-terminate form.
    unsafe { TerminateProcess(process, code) };
    unreachable!("TerminateProcess of the current process returned")
}

/// A suspended copy of this test executable, created with handle inheritance.
///
/// `std::process::Command` creates every child with `bInheritHandles` set, as
/// the workload children of other tests are, so the child holds a reference on
/// every inheritable handle this process has open while it lives, without
/// running any code.
///
/// The child is ended by the drop of the guard, or by this process's exit: it
/// runs in a job that kills its processes when its last handle closes, and the
/// guard holds that handle, so a failed assertion, which ends the test process
/// from the panic hook before any drop runs, leaves no child behind either.
///
/// # Panics
///
/// Panics when the executable's path is unknown, or the job or the process is
/// not created.
#[must_use]
pub fn spawn_suspended_child() -> SuspendedChild {
    use std::os::windows::{io::AsRawHandle, process::CommandExt};
    let exe = std::env::current_exe().expect("the test executable's path");
    // SAFETY: Win32 CreateJobObjectA with no attributes (a handle no child
    // inherits) and no name; a null return is checked below.
    let job = unsafe { CreateJobObjectA(core::ptr::null(), core::ptr::null()) };
    assert!(!job.is_null(), "create a job for the child");
    let limits = JobLimits {
        limit_flags: JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        ..JobLimits::default()
    };
    // SAFETY: `job` is the live job handle created above; `limits` is a
    // `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` of the size passed, read only
    // during the call.
    let limited = unsafe {
        SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            (&raw const limits).cast(),
            u32::try_from(size_of::<JobLimits>()).expect("the limits' size fits a DWORD"),
        )
    };
    assert!(
        limited != 0,
        "make the child's job end its processes when it closes"
    );
    let process = std::process::Command::new(exe)
        .creation_flags(CREATE_SUSPENDED)
        .spawn()
        .expect("create a suspended copy of the test executable");
    let child = SuspendedChild { process, job };
    // SAFETY: both handles are live and owned by `child`; the call keeps neither.
    let assigned = unsafe { AssignProcessToJobObject(child.job, child.process.as_raw_handle()) };
    if assigned == 0 {
        drop(child);
        panic!("put the child in the job that ends it with this process");
    }
    child
}

/// A child process [`spawn_suspended_child`] created, killed when the guard drops.
pub struct SuspendedChild {
    /// The child, suspended from its creation until it is killed.
    process: std::process::Child,
    /// The job the child runs in; the guard holds its only handle.
    job: *mut c_void,
}

impl Drop for SuspendedChild {
    fn drop(&mut self) {
        // A child that already ended fails the kill, and the wait then returns
        // at once; neither leaves anything to do.
        let _ = self.process.kill();
        let _ = self.process.wait();
        // SAFETY: the job handle the guard created and holds alone; closed once.
        unsafe { CloseHandle(self.job) };
    }
}

/// `Direct3DCreate9(sdk_version)` of the `d3d9.dll` the process loaded.
#[must_use]
pub fn direct3d_create9(sdk_version: u32) -> *mut c_void {
    // SAFETY: the factory export takes any version, answering one it does
    // not support with null.
    unsafe { Direct3DCreate9(sdk_version) }
}

/// `Direct3DCreate8(sdk_version)` of the layer's `d3d8.dll`, which sits in the layer's directory.
///
/// # Panics
///
/// Panics when `d3d8.dll` does not load or exports no `Direct3DCreate8`, and
/// when it answers without loading `mtld3d.dll`: then it is not the layer's.
#[must_use]
pub fn direct3d_create8(sdk_version: u32) -> *mut c_void {
    let module = load_library(c"d3d8.dll").expect("LoadLibrary(d3d8.dll)");
    let create = library_export(module, c"Direct3DCreate8");
    assert!(!create.is_null(), "d3d8.dll exports Direct3DCreate8");
    // SAFETY: the export has `Direct3DCreate8`'s signature.
    let create = unsafe {
        core::mem::transmute::<*mut c_void, unsafe extern "system" fn(u32) -> *mut c_void>(create)
    };
    // SAFETY: the export takes any version.
    let d3d = unsafe { create(sdk_version) };
    assert!(
        module_loaded(c"mtld3d.dll"),
        "Direct3DCreate8 answered, but no mtld3d.dll is loaded: this is not the layer's d3d8.dll"
    );
    d3d
}

/// `Direct3DCreate9Ex`, resolved by name from the loaded `d3d9.dll`; `None` without the export.
#[must_use]
pub fn direct3d_create9_ex() -> Option<unsafe extern "system" fn(u32, *mut *mut c_void) -> i32> {
    let address = d3d9_export(c"Direct3DCreate9Ex");
    if address.is_null() {
        return None;
    }
    // SAFETY: the export has the documented `Direct3DCreate9Ex` signature.
    Some(unsafe {
        core::mem::transmute::<*mut c_void, unsafe extern "system" fn(u32, *mut *mut c_void) -> i32>(
            address,
        )
    })
}

/// Fail unless the process loaded `mtld3d.dll`, the layer's bridge to its unix half.
///
/// Only the layer's `d3d9.dll` imports it, so after `Direct3DCreate9` it says
/// the `d3d9.dll` the process loaded is the layer's and not Wine's own, which
/// a Wine's compat database or a stale placeholder in the prefix can pick.
///
/// # Panics
///
/// Panics when `mtld3d.dll` is not loaded, since a test here would not test
/// the layer.
pub fn check_layer_loaded() {
    assert!(
        module_loaded(c"mtld3d.dll"),
        "Direct3DCreate9 answered, but no mtld3d.dll is loaded: this process got another \
         d3d9.dll than the layer's (the Wine's own, through its compat database or a stale \
         placeholder in the prefix), so a test here would not test the layer"
    );
}

/// The directory of the machine-wide display-mode lock, in the user's cache directory.
///
/// Every test process of the user reaches it at the same path whatever its
/// prefix, so test processes of all checkouts and both architectures meet on
/// it.
///
/// # Panics
///
/// Panics when Wine names no home directory, or names it other than as an NT
/// path.
#[must_use]
pub fn display_mode_lock_dir() -> PathBuf {
    let home = std::env::var("WINEHOMEDIR").expect("Wine names the home directory in WINEHOMEDIR");
    // Wine gives the directory as an NT path, `\??\` and then a drive or its
    // `unix` namespace, and its own shell32 opens files under it the same
    // way, through the Win32 spelling of that prefix, `\\?\`.
    let home = home
        .strip_prefix(r"\??\")
        .unwrap_or_else(|| panic!("WINEHOMEDIR is not an NT path: {home}"));
    PathBuf::from(format!(r"\\?\{home}")).join(MODESET_LOCK_DIR)
}

/// Copy this test executable into `dir` as `name`, and hand back the copy's path.
///
/// A test that needs a process of its own runs its workload in the copy.
///
/// # Errors
///
/// Returns the error of resolving this executable or of the copy.
pub fn copy_test_executable(dir: &Path, name: &str) -> std::io::Result<PathBuf> {
    let exe = std::env::current_exe()?;
    let copy = dir.join(name);
    std::fs::copy(&exe, &copy)?;
    Ok(copy)
}

/// A copy of a slice that ends where a no-access page begins.
///
/// Reading one byte past the copy faults, so a test can pin that a call reads
/// no more of an application's array than the API promises it may.
pub struct GuardedSlice<T: Copy> {
    base: *mut c_void,
    data: *const T,
    len: usize,
}

impl<T: Copy> GuardedSlice<T> {
    /// Copy `items` so that their last byte is the last readable one.
    ///
    /// # Panics
    ///
    /// Panics if `items` exceed 16 KiB, are not a multiple of `T`'s alignment
    /// long, or the allocation or protection change fails.
    #[must_use]
    pub fn new(items: &[T]) -> Self {
        let bytes = size_of_val(items);
        assert!(bytes <= GUARD_SPAN, "a guarded slice holds at most 16 KiB");
        assert!(
            bytes.is_multiple_of(align_of::<T>()),
            "the copy ends on the guard, so its start keeps T's alignment"
        );
        // SAFETY: kernel32 export; a fresh reservation of two spans, committed
        // read-write, at an address the system picks.
        let base = unsafe {
            VirtualAlloc(
                core::ptr::null_mut(),
                2 * GUARD_SPAN,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        assert!(!base.is_null(), "VirtualAlloc of a guarded slice failed");
        // SAFETY: the guard span lies inside the reservation just made.
        let guard = unsafe { base.cast::<u8>().add(GUARD_SPAN) };
        let mut old = 0;
        // SAFETY: kernel32 export; the second span of the reservation above.
        let ok = unsafe {
            VirtualProtect(
                guard.cast::<c_void>(),
                GUARD_SPAN,
                PAGE_NOACCESS,
                &raw mut old,
            )
        };
        assert!(ok != 0, "VirtualProtect of the guard span failed");
        // SAFETY: `bytes <= GUARD_SPAN`, so the copy starts inside the first span.
        let data = unsafe { guard.sub(bytes) }.cast::<T>();
        // SAFETY: `data` addresses `bytes` writable bytes, aligned for `T`
        // (the reservation is page-aligned and `bytes` a multiple of the
        // alignment), disjoint from `items`.
        unsafe { core::ptr::copy_nonoverlapping(items.as_ptr(), data, items.len()) };
        Self {
            base,
            data,
            len: items.len(),
        }
    }

    /// The copy, ending at the guard.
    #[must_use]
    pub const fn as_slice(&self) -> &[T] {
        // SAFETY: `new` wrote `len` initialized items at `data`, which stay
        // mapped read-write until `drop` releases the reservation.
        unsafe { core::slice::from_raw_parts(self.data, self.len) }
    }
}

impl<T: Copy> Drop for GuardedSlice<T> {
    fn drop(&mut self) {
        // SAFETY: kernel32 export; `base` is the reservation `new` made, released once.
        let ok = unsafe { VirtualFree(self.base, 0, MEM_RELEASE) };
        assert!(ok != 0, "VirtualFree of a guarded slice failed");
    }
}

/// This process's address space by region state, and its peak working set, in bytes.
///
/// The address space is one `VirtualQuery` walk from address zero to the end
/// of the user range, so committed, reserved and free add up to all of it.
/// On i686 the largest free region is what a 32-bit process runs out of
/// first: an allocation or a DLL load fails when no single hole fits it,
/// however much free space the holes add up to.
///
/// The address space is the PE view of the process. The peak working set
/// is not: under Wine the counters are read from the host process, so it is
/// most likely the peak resident size of the whole macOS process, the unix
/// side, the translator and Metal's allocations included.
pub struct MemorySample {
    committed: u64,
    reserved: u64,
    largest_free: u64,
    peak_working_set: u64,
}

impl MemorySample {
    /// Walk the address space and read the working-set counters now.
    ///
    /// # Panics
    ///
    /// Panics if `K32GetProcessMemoryInfo` fails, which for the current
    /// process means the harness declared the counters with the wrong size.
    #[must_use]
    pub fn now() -> Self {
        let mut committed = 0_u64;
        let mut reserved = 0_u64;
        let mut largest_free = 0_u64;
        let mut addr = 0_usize;
        loop {
            let mut info = MemoryBasicInformation::default();
            let size = size_of::<MemoryBasicInformation>();
            // SAFETY: kernel32 export; any address is accepted (one past the
            // user range fails), and `info` is an owned local of the size passed.
            let written =
                unsafe { VirtualQuery(core::ptr::without_provenance(addr), &raw mut info, size) };
            if written == 0 || info.region_size == 0 {
                break;
            }
            let region = u64::try_from(info.region_size).expect("a region size fits u64");
            match info.state {
                MEM_COMMIT => committed += region,
                MEM_RESERVE => reserved += region,
                MEM_FREE => largest_free = largest_free.max(region),
                other => panic!("VirtualQuery reported region state {other:#x}"),
            }
            // The region starts at `base_address`, the query address rounded
            // down to a page, so the next one starts where this one ends.
            match info.base_address.checked_add(info.region_size) {
                Some(next) if next > addr => addr = next,
                _ => break,
            }
        }
        let mut counters = ProcessMemoryCounters::default();
        let size = u32::try_from(size_of::<ProcessMemoryCounters>())
            .expect("PROCESS_MEMORY_COUNTERS size fits u32");
        counters.cb = size;
        // SAFETY: Win32 GetCurrentProcess returns a pseudo-handle for the
        // current process.
        let process = unsafe { GetCurrentProcess() };
        // SAFETY: kernel32 export; the current process's pseudo-handle and an
        // owned `PROCESS_MEMORY_COUNTERS` whose `cb` is the size passed.
        let ok = unsafe { K32GetProcessMemoryInfo(process, &raw mut counters, size) };
        assert!(ok != 0, "K32GetProcessMemoryInfo failed");
        Self {
            committed,
            reserved,
            largest_free,
            peak_working_set: u64::try_from(counters.peak_working_set_size)
                .expect("a working set fits u64"),
        }
    }

    /// Bytes in committed regions.
    #[must_use]
    pub const fn committed(&self) -> u64 {
        self.committed
    }

    /// Bytes in regions reserved and not committed.
    #[must_use]
    pub const fn reserved(&self) -> u64 {
        self.reserved
    }

    /// Bytes in the largest free region.
    #[must_use]
    pub const fn largest_free(&self) -> u64 {
        self.largest_free
    }

    /// The peak working set so far, `PeakWorkingSetSize`; under Wine, the host process's peak RSS.
    #[must_use]
    pub const fn peak_working_set(&self) -> u64 {
        self.peak_working_set
    }
}

/// CPU time every thread of this process has used so far, in user and kernel mode.
///
/// Under Wine the figure is the host process's (`times`), the native threads
/// included, in steps of 10 ms.
///
/// # Panics
///
/// Panics if `GetProcessTimes` fails, which for the current process it does not.
#[must_use]
pub fn cpu_time() -> Duration {
    let [mut creation, mut exit, mut kernel, mut user] = [[0_u32; 2]; 4];
    // SAFETY: Win32 GetCurrentProcess returns a pseudo-handle for the
    // current process.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: kernel32 export; the current process's pseudo-handle and four
    // owned values with the two `u32`s of a `FILETIME` each.
    let ok = unsafe {
        GetProcessTimes(
            process,
            &raw mut creation,
            &raw mut exit,
            &raw mut kernel,
            &raw mut user,
        )
    };
    assert!(ok != 0, "GetProcessTimes failed");
    let hundreds_of_nanos: u64 = [kernel, user]
        .iter()
        .map(|[low, high]| u64::from(*high) << 32 | u64::from(*low))
        .sum();
    Duration::from_nanos(hundreds_of_nanos * 100)
}

/// `MEMORY_BASIC_INFORMATION`, correct on both PE targets.
///
/// Pointer and `SIZE_T` fields are `usize`, so `repr(C)` lays out the
/// 28-byte i686 form and the 48-byte x64 form (with its two alignment
/// holes) without a per-target definition.
#[repr(C)]
#[derive(Default)]
struct MemoryBasicInformation {
    base_address: usize,
    allocation_base: usize,
    allocation_protect: u32,
    region_size: usize,
    state: u32,
    protect: u32,
    mem_type: u32,
}

/// `PROCESS_MEMORY_COUNTERS`, the `SIZE_T` fields as `usize` for both PE targets.
#[repr(C)]
#[derive(Default)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

/// `JOBOBJECT_EXTENDED_LIMIT_INFORMATION`, its basic limits and I/O counters inlined.
///
/// The `SIZE_T` and `ULONG_PTR` fields are `usize`, which fits both PE targets.
#[repr(C)]
#[derive(Default)]
struct JobLimits {
    per_process_user_time_limit: i64,
    per_job_user_time_limit: i64,
    limit_flags: u32,
    minimum_working_set_size: usize,
    maximum_working_set_size: usize,
    active_process_limit: u32,
    affinity: usize,
    priority_class: u32,
    scheduling_class: u32,
    io_counters: [u64; 6],
    process_memory_limit: usize,
    job_memory_limit: usize,
    peak_process_memory_used: usize,
    peak_job_memory_used: usize,
}

#[repr(C)]
struct WndClassExA {
    size: u32,
    style: u32,
    wnd_proc: unsafe extern "system" fn(usize, u32, usize, isize) -> isize,
    cls_extra: i32,
    wnd_extra: i32,
    instance: usize,
    icon: usize,
    cursor: usize,
    background: usize,
    menu_name: *const c_char,
    class_name: *const c_char,
    icon_sm: usize,
}

/// Win32 `POINT`.
#[repr(C)]
struct Point {
    x: i32,
    y: i32,
}

/// Win32 `MSG`, for the pump loops.
#[repr(C)]
struct Msg {
    hwnd: usize,
    message: u32,
    wparam: usize,
    lparam: isize,
    time: u32,
    pt_x: i32,
    pt_y: i32,
}

const WM_DESTROY: u32 = 0x0002;
/// `WM_DISPLAYCHANGE`: the display mode changed, sent to every top-level window.
pub const WM_DISPLAYCHANGE: u32 = 0x007E;
/// `GWL_USERDATA`: the long a window keeps for its application.
///
/// Here the top edge [`move_window_on_next_display_change`] arms.
const GWL_USERDATA: i32 = -21;
const WM_QUIT: u32 = 0x0012;
/// `PM_NOREMOVE`: `PeekMessageA` leaves the message it finds in the queue.
const PM_NOREMOVE: u32 = 0;
/// `PM_REMOVE`: `PeekMessageA` takes the message it finds out of the queue.
const PM_REMOVE: u32 = 1;
/// `QS_SENDMESSAGE`: a message another thread sent is waiting in the queue.
const QS_SENDMESSAGE: u32 = 0x0040;
/// `PM_QS_SENDMESSAGE`: `PeekMessageA` handles sent messages and returns no other.
const PM_QS_SENDMESSAGE: u32 = QS_SENDMESSAGE << 16;
/// `MWMO_INPUTAVAILABLE`: the wait also returns for a message that was already waiting.
const MWMO_INPUTAVAILABLE: u32 = 0x0004;
const CW_USEDEFAULT: i32 = 0x8000_0000_u32.cast_signed();
/// `WS_OVERLAPPEDWINDOW`: a normal framed window, initially hidden.
const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
/// `WS_VISIBLE`: the window is shown.
pub const WS_VISIBLE: u32 = 0x1000_0000;
/// `WS_MINIMIZE`: the window is minimised.
pub const WS_MINIMIZE: u32 = 0x2000_0000;
/// `WS_POPUP`: no frame; what a fullscreen device window becomes.
pub const WS_POPUP: u32 = 0x8000_0000;
/// `WS_CHILD`: a window inside its parent's client area.
pub const WS_CHILD: u32 = 0x4000_0000;
/// `WS_CAPTION`: title bar; dropped for a fullscreen device window.
pub const WS_CAPTION: u32 = 0x00C0_0000;
/// `WS_EX_TOPMOST`: above every non-topmost window.
pub const WS_EX_TOPMOST: u32 = 0x0000_0008;
/// `IDC_ARROW` standard cursor id (`MAKEINTRESOURCE(32512)`).
const IDC_ARROW: usize = 32512;

static REGISTER_CLASS: Once = Once::new();
const CLASS_NAME: &core::ffi::CStr = c"mtld3d_test_window";

/// The window styles only Win32 has, for [`WindowStyle::Os`].
pub enum OsWindowStyle {
    /// A child of an existing test window, with no Cocoa window of its own.
    Child { parent: usize },
}

extern "system" fn wnd_proc(hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> isize {
    if msg == WM_HARNESS_PROBE {
        return HARNESS_PROBE_REPLY;
    }
    if msg == WM_HARNESS_RESTORE {
        replay_restore(hwnd, lparam);
        return 0;
    }
    if run_cursor_script(hwnd, msg) {
        return 0;
    }
    if msg == WM_SYSCOMMAND && keep_command(hwnd) {
        return 0;
    }
    run_armed_call(hwnd, msg);
    if msg == WM_DISPLAYCHANGE {
        record_armed_display_change(hwnd);
        move_to_armed_top(hwnd);
    }
    if msg == WM_DESTROY {
        // A window that `destroy_window` destroys takes this quit back out, so
        // only a window destroyed from outside the harness ends the pump.
        // SAFETY: Win32 message-loop thunk with no preconditions.
        unsafe { PostQuitMessage(0) };
        return 0;
    }
    // SAFETY: Win32 message-loop thunk; the loader-supplied args are forwarded
    // verbatim to the default handler.
    unsafe { DefWindowProcA(hwnd, msg, wparam, lparam) }
}

fn register_class() {
    REGISTER_CLASS.call_once(|| {
        // SAFETY: Win32 thunk; null module name returns the current process
        // instance handle.
        let instance = unsafe { GetModuleHandleA(core::ptr::null()) };
        // SAFETY: Win32 thunk; `IDC_ARROW` is a standard predefined cursor id.
        // Without a class cursor Wine's macOS driver hides the pointer over the
        // client area.
        let cursor = unsafe { LoadCursorA(0, IDC_ARROW as *const c_char) };
        let size =
            u32::try_from(core::mem::size_of::<WndClassExA>()).expect("WNDCLASSEX size fits u32");
        let wc = WndClassExA {
            size,
            style: 0,
            wnd_proc,
            cls_extra: 0,
            wnd_extra: 0,
            instance,
            icon: 0,
            cursor,
            background: 0,
            menu_name: core::ptr::null(),
            class_name: CLASS_NAME.as_ptr(),
            icon_sm: 0,
        };
        // SAFETY: Win32 thunk; `&wc` is a fully-populated WNDCLASSEX valid for
        // the duration of the call.
        let atom = unsafe { RegisterClassExA(&raw const wc) };
        assert!(atom != 0, "RegisterClassExA failed");
    });
}

/// Create a test window of `width`×`height` with the requested non-client frame.
///
/// Registers the shared window class once per process. `visible` controls
/// `WS_VISIBLE`: hidden is preferred for parallel headless runs; the macdrv
/// Metal layer still attaches because Wine creates the cocoa view when the
/// HWND is created, not when it is shown. A borderless window is a
/// `WS_POPUP` at the origin, a framed one a `WS_OVERLAPPEDWINDOW` where the
/// system places it.
///
/// # Panics
///
/// Panics if a size does not fit `i32`, the window class cannot be
/// registered, or `CreateWindowExA` fails, with the thread's last error in
/// the message.
#[must_use]
pub fn create_window(width: u32, height: u32, visible: bool, window_style: &WindowStyle) -> usize {
    let width = i32::try_from(width).expect("width fits i32");
    let height = i32::try_from(height).expect("height fits i32");
    register_class();
    // SAFETY: Win32 thunk; null module name returns the current process handle.
    let instance = unsafe { GetModuleHandleA(core::ptr::null()) };
    let (style, position, parent) = match window_style {
        WindowStyle::Borderless => (WS_POPUP, 0, 0),
        WindowStyle::Framed => (WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, 0),
        WindowStyle::Os(OsWindowStyle::Child { parent }) => (WS_CHILD, 0, *parent),
    };
    let style = style | if visible { WS_VISIBLE } else { 0 };
    // SAFETY: Win32 thunk; the class atom is registered above, the c-strings are
    // valid for the call, and `instance` is this process's module handle.
    let hwnd = unsafe {
        CreateWindowExA(
            0,
            CLASS_NAME.as_ptr(),
            c"mtld3d test".as_ptr(),
            style,
            position,
            position,
            width,
            height,
            parent,
            0,
            instance,
            core::ptr::null(),
        )
    };
    if hwnd == 0 {
        // SAFETY: Win32 thunk with no preconditions; reads the calling
        // thread's own last-error slot, which the failed call just set.
        let err = unsafe { GetLastError() };
        panic!("CreateWindowExA failed: GetLastError() = {err}");
    }
    hwnd
}

/// `SendMessageA`: synchronous dispatch, bypassing the queue.
///
/// The call runs straight through the window's (possibly subclassed) wndproc.
/// Lets tests synthesize the macdrv-posted messages (e.g. `WM_SIZE`)
/// deterministically.
#[must_use]
pub fn send_message(hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> isize {
    // SAFETY: Win32 thunk; `hwnd` is a window this process created.
    unsafe { SendMessageA(hwnd, msg, wparam, lparam) }
}

/// `GetCursor`: the calling thread's current cursor handle.
///
/// Reports what the last `SetCursor` on this thread pushed; 0 = none.
pub fn get_cursor() -> usize {
    // SAFETY: Win32 thunk with no preconditions.
    unsafe { GetCursor() }
}

/// `SetCursor`: overwrite the thread cursor.
///
/// Lets tests simulate an external clobber (native cursor taking over while
/// the pointer was outside).
pub fn set_cursor(cursor: usize) -> usize {
    // SAFETY: Win32 thunk; 0 (no cursor) is a valid argument.
    unsafe { SetCursor(cursor) }
}

/// `GetCursorPos`: where the pointer is on the desktop.
///
/// # Panics
///
/// Panics when user32 cannot read the position.
#[must_use]
pub fn pointer_position() -> (i32, i32) {
    let mut point = Point { x: 0, y: 0 };
    // SAFETY: Win32 thunk; `point` is an owned, writable POINT for the call.
    assert_ne!(unsafe { GetCursorPos(&raw mut point) }, 0, "GetCursorPos");
    (point.x, point.y)
}

/// `SetCursorPos`: move the pointer, as a game that puts it back in the middle does.
///
/// # Panics
///
/// Panics when user32 refuses the move.
pub fn move_pointer(x: i32, y: i32) {
    // SAFETY: Win32 thunk; any coordinates are valid arguments.
    assert_ne!(unsafe { SetCursorPos(x, y) }, 0, "SetCursorPos({x}, {y})");
}

/// user32 `ShowCursor`, not the device's: move this thread's display count; the new count.
///
/// The cursor shows while the count is zero or more, and it starts at zero.
#[must_use]
pub fn show_win32_cursor(show: bool) -> i32 {
    // SAFETY: Win32 thunk; it takes a BOOL and has no preconditions.
    unsafe { ShowCursor(i32::from(show)) }
}

/// `GetIconInfo`: whether `cursor` still names a live cursor or icon.
///
/// A destroyed handle fails the lookup. A live one answers with copies of
/// its two bitmaps, which are deleted again here, so the probe leaves no
/// GDI object behind.
#[must_use]
pub fn cursor_is_live(cursor: usize) -> bool {
    let mut info = ICONINFO {
        f_icon: 0,
        x_hotspot: 0,
        y_hotspot: 0,
        hbm_mask: core::ptr::null_mut(),
        hbm_color: core::ptr::null_mut(),
    };
    // SAFETY: Win32 thunk; `info` is an owned, writable ICONINFO for the
    // call, and any handle value is accepted (an invalid one fails).
    let live = unsafe { GetIconInfo(cursor, &raw mut info) } != 0;
    if live {
        for bitmap in [info.hbm_mask, info.hbm_color] {
            if !bitmap.is_null() {
                // SAFETY: Win32 thunk; the bitmap is the copy `GetIconInfo`
                // handed this caller, deleted exactly once.
                unsafe { DeleteObject(bitmap) };
            }
        }
    }
    live
}

/// Copy the AND-mask DDB from a live cursor.
///
/// `byte_len` is the WORD-aligned 1 bpp extent that `CreateBitmap` stores.
/// The cursor must carry a colour bitmap, so `GetIconInfo` returns the AND mask
/// at the cursor's own height rather than a stacked monochrome AND/XOR pair.
///
/// # Panics
///
/// Panics if the cursor is invalid or GDI does not return exactly `byte_len` bytes.
#[must_use]
pub fn cursor_mask_bits(cursor: usize, byte_len: usize) -> Vec<u8> {
    let mut info = ICONINFO {
        f_icon: 0,
        x_hotspot: 0,
        y_hotspot: 0,
        hbm_mask: core::ptr::null_mut(),
        hbm_color: core::ptr::null_mut(),
    };
    // SAFETY: Win32 thunk; `info` is an owned, writable ICONINFO for the
    // call, and any handle value is accepted (an invalid one fails).
    let live = unsafe { GetIconInfo(cursor, &raw mut info) } != 0;
    assert!(live, "GetIconInfo rejected cursor {cursor:#x}");
    assert!(!info.hbm_mask.is_null(), "cursor has no AND-mask bitmap");
    assert!(
        !info.hbm_color.is_null(),
        "cursor must have a colour bitmap for an unstacked AND mask",
    );

    let mut bits = vec![0u8; byte_len];
    let count = i32::try_from(byte_len).expect("cursor mask byte count fits i32");
    // SAFETY: `hbm_mask` is the live bitmap copy `GetIconInfo` returned, and
    // `bits` has `count` writable bytes.
    let copied = unsafe { GetBitmapBits(info.hbm_mask, count, bits.as_mut_ptr().cast()) };
    for bitmap in [info.hbm_mask, info.hbm_color] {
        // SAFETY: each bitmap is a non-null copy `GetIconInfo` handed this
        // caller, deleted exactly once after `GetBitmapBits` is finished.
        unsafe { DeleteObject(bitmap) };
    }
    assert_eq!(copied, count, "GetBitmapBits copied the complete AND mask");
    bits
}

/// Win32 `RECT`, as reported by `Harness::window_rect`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// `WM_ACTIVATEAPP`: the app-level activation message a fullscreen device answers.
pub const WM_ACTIVATEAPP: u32 = 0x001C;

/// A private message the harness window's own procedure answers with [`HARNESS_PROBE_REPLY`].
///
/// Sent to a test window, it tells whether the window's own procedure still
/// receives what reaches the window, through whatever subclass the layer put
/// in front of it: the default procedure answers it with 0. `WM_APP` range.
pub const WM_HARNESS_PROBE: u32 = 0x8000 + 0x0E2E;

/// What the harness window's procedure answers [`WM_HARNESS_PROBE`] with.
pub const HARNESS_PROBE_REPLY: isize = 0x6D74_6C64;

/// The private message [`cursor_info_after_message`] sends, for [`run_at_next_message`].
///
/// `WM_APP` range.
pub const WM_HARNESS_POINTER_READ: u32 = 0x8000 + 0x0E31;

/// A private message the [`subclass_window`] subclass answers with [`SUBCLASS_PROBE_REPLY`].
///
/// It tells whether that subclass still runs in front of the window: it
/// answers the message itself and forwards nothing. `WM_APP` range.
pub const WM_SUBCLASS_PROBE: u32 = 0x8000 + 0x0E30;

/// What the [`subclass_window`] subclass answers [`WM_SUBCLASS_PROBE`] with.
pub const SUBCLASS_PROBE_REPLY: isize = 0x7375_6263;

/// The window property holding the procedure a [`subclass_window`] subclass forwards to.
const SUBCLASS_PREVIOUS: &core::ffi::CStr = c"mtld3d_test_subclass_previous";

/// `WM_NCDESTROY`: the last message a window's procedure receives.
const WM_NCDESTROY: u32 = 0x0082;

/// A private message the harness window's procedure answers the way Wine restores a window.
///
/// Wine delivers a restore as one `WM_SYSCOMMAND` (`SC_RESTORE`): inside it
/// the window is resized, which sends `WM_WINDOWPOSCHANGED` and from that
/// the `WM_SIZE` of the restored size, and then activated (`WM_ACTIVATEAPP`,
/// then `WM_ACTIVATE`), all before it returns. The procedure does the same
/// from inside its handling of this one: it resizes a borderless window to
/// the client size `lParam` carries (height in the high word, width in the
/// low) and sends the two activation messages. `WM_APP` range: a real
/// `WM_SYSCOMMAND` would have the default procedure restore and show the
/// hidden test window.
pub const WM_HARNESS_RESTORE: u32 = 0x8000 + 0x0E2F;

/// `WM_SIZE`: the window's client area changed size; `wParam` is the `SIZE_*` kind.
pub const WM_SIZE: u32 = 0x0005;
/// `WM_ACTIVATE`: the window was activated or deactivated; `wParam` is a `WA_*` state.
pub const WM_ACTIVATE: u32 = 0x0006;
/// `WA_INACTIVE`: the `WM_ACTIVATE` state of a window being deactivated.
pub const WA_INACTIVE: usize = 0;
/// `WA_ACTIVE`: the `WM_ACTIVATE` state of a window activated other than by a click.
pub const WA_ACTIVE: usize = 1;

/// The window property holding the device a cursor script hides through ([`script_cursor_hide`]).
const SCRIPT_DEVICE: &core::ffi::CStr = c"mtld3d_test_script_device";
/// The window property holding the message a cursor script hides on.
const SCRIPT_HIDE_ON: &core::ffi::CStr = c"mtld3d_test_script_hide_on";
/// The window property counting the hides a cursor script made.
const SCRIPT_HIDES: &core::ffi::CStr = c"mtld3d_test_script_hides";
/// The window property holding what the last scripted `ShowCursor(FALSE)` returned.
const SCRIPT_LAST_HIDE: &core::ffi::CStr = c"mtld3d_test_script_last_hide";

/// `WM_SYSCOMMAND`: a window command; `wParam` is an `SC_*` value.
pub const WM_SYSCOMMAND: u32 = 0x0112;
/// `SC_RESTORE`: the command that brings a window back from minimised.
pub const SC_RESTORE: usize = 0xF120;

/// The window property counting, from 1, the commands a [`keep_commands`] window kept.
const KEPT_COMMANDS: &core::ffi::CStr = c"mtld3d_test_kept_commands";

/// The window property saying whether the next `WM_DISPLAYCHANGE` is recorded, or was.
const DISPLAY_CHANGE_STATE: &core::ffi::CStr = c"mtld3d_test_display_change_state";
/// [`DISPLAY_CHANGE_STATE`] of a window whose next `WM_DISPLAYCHANGE` is recorded.
const DISPLAY_CHANGE_ARMED: usize = 1;
/// [`DISPLAY_CHANGE_STATE`] of a window that recorded a `WM_DISPLAYCHANGE`.
const DISPLAY_CHANGE_RECORDED: usize = 2;
/// The window properties of a record: the style, then the rect's left, top, right and bottom.
const DISPLAY_CHANGE_VALUES: [&core::ffi::CStr; 5] = [
    c"mtld3d_test_display_change_style",
    c"mtld3d_test_display_change_left",
    c"mtld3d_test_display_change_top",
    c"mtld3d_test_display_change_right",
    c"mtld3d_test_display_change_bottom",
];

/// Have the window's own procedure hide `device`'s cursor whenever it receives `hide_on`.
///
/// The procedure calls `IDirect3DDevice9::ShowCursor(FALSE)` from inside its
/// handling of the message, the way a game's window procedure does, and
/// counts the calls ([`scripted_hides`]); `0` hides on nothing. While a script
/// is set, the procedure also answers `WM_ACTIVATE` itself rather than
/// passing it to the default procedure, whose focus change would activate the
/// hidden test window for the whole process when a test synthesizes the
/// message. [`forget_window_device`] ends it. The script lives in window
/// properties, the one per-window store a window procedure reaches by its
/// `HWND`.
///
/// # Safety
///
/// `device` must stay a live `IDirect3DDevice9` until [`forget_window_device`]
/// runs for the window.
pub unsafe fn script_cursor_hide(hwnd: usize, device: *mut c_void, hide_on: u32) {
    let hide_on = usize::try_from(hide_on).expect("a message id fits usize");
    for (name, value) in [
        (SCRIPT_DEVICE, device as usize),
        (SCRIPT_HIDE_ON, hide_on),
        (SCRIPT_HIDES, 0),
        (SCRIPT_LAST_HIDE, 0),
    ] {
        // SAFETY: Win32 thunk; `hwnd` is a window this process created and
        // `name` a NUL-terminated string valid for the call.
        let set = unsafe { SetPropA(hwnd, name.as_ptr(), value) };
        assert!(set != 0, "SetPropA failed");
    }
}

/// How many hides the window's cursor script made, and what the last one returned.
#[must_use]
pub fn scripted_hides(hwnd: usize) -> (usize, i32) {
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and the
    // name is a NUL-terminated string valid for the call.
    let hides = unsafe { GetPropA(hwnd, SCRIPT_HIDES.as_ptr()) };
    // SAFETY: as above.
    let last = unsafe { GetPropA(hwnd, SCRIPT_LAST_HIDE.as_ptr()) };
    let last = u32::try_from(last)
        .expect("the stored result is a 32-bit value")
        .cast_signed();
    (hides, last)
}

/// Have the window forget the device it holds, before that device is released.
///
/// The window's cursor script ([`script_cursor_hide`]) ends; a window
/// without one is left alone.
pub fn forget_window_device(hwnd: usize) {
    for name in [
        SCRIPT_DEVICE,
        SCRIPT_HIDE_ON,
        SCRIPT_HIDES,
        SCRIPT_LAST_HIDE,
    ] {
        // SAFETY: Win32 thunk; any window handle is accepted, and a missing
        // property is answered with 0.
        unsafe { RemovePropA(hwnd, name.as_ptr()) };
    }
}

/// Run the window's cursor script for `msg`; `true` when the procedure answered the message.
fn run_cursor_script(hwnd: usize, msg: u32) -> bool {
    // SAFETY: Win32 thunk; `hwnd` is the window this procedure runs for.
    let device = unsafe { GetPropA(hwnd, SCRIPT_DEVICE.as_ptr()) };
    if device == 0 {
        return false;
    }
    // SAFETY: as above.
    let hide_on = unsafe { GetPropA(hwnd, SCRIPT_HIDE_ON.as_ptr()) };
    // `WM_NULL` is no message to hide on: Wine sends it to probe a window.
    if hide_on != 0 && usize::try_from(msg).is_ok_and(|msg| msg == hide_on) {
        let device = device as *mut c_void;
        // SAFETY: `script_cursor_hide`'s contract keeps `device` a live
        // `IDirect3DDevice9` while the script is set.
        let vtbl = unsafe { crate::vtbl::deref_vtbl::<IDirect3DDevice9Vtbl>(device) };
        // SAFETY: vtable thunk on that live device.
        let result = unsafe { (vtbl.show_cursor)(device, 0) };
        // SAFETY: Win32 thunk; `hwnd` is the window this procedure runs for.
        let hides = unsafe { GetPropA(hwnd, SCRIPT_HIDES.as_ptr()) };
        let result = usize::try_from(result.cast_unsigned()).expect("a u32 fits usize");
        // SAFETY: as above, with NUL-terminated names valid for the call.
        unsafe { SetPropA(hwnd, SCRIPT_HIDES.as_ptr(), hides + 1) };
        // SAFETY: as above.
        unsafe { SetPropA(hwnd, SCRIPT_LAST_HIDE.as_ptr(), result) };
    }
    msg == WM_ACTIVATE
}

/// Send the window what Wine sends from inside a restore ([`WM_HARNESS_RESTORE`]).
///
/// The size change is a real `SetWindowPos`, so the `WM_SIZE` is the one
/// the default procedure sends from inside the `WM_WINDOWPOSCHANGED` it
/// answers, as it does in Wine's restore.
fn replay_restore(hwnd: usize, size_lparam: isize) {
    let size = size_lparam.cast_unsigned();
    let width = i32::try_from(size & 0xFFFF).expect("a 16-bit width fits i32");
    let height = i32::try_from((size >> 16) & 0xFFFF).expect("a 16-bit height fits i32");
    let rect = window_rect(hwnd);
    set_window_pos(hwnd, rect.left, rect.top, width, height);
    let _ = send_message(hwnd, WM_ACTIVATEAPP, 1, 0);
    let _ = send_message(hwnd, WM_ACTIVATE, WA_ACTIVE, 0);
}

/// `GWLP_WNDPROC`: a window's procedure.
const GWLP_WNDPROC: i32 = -4;

/// `GWL_STYLE`: a window's style bits.
pub const GWL_STYLE: i32 = -16;
/// `GWL_EXSTYLE`: a window's extended style bits.
pub const GWL_EXSTYLE: i32 = -20;

/// `GetWindowRect`: a window's outer rect in screen coordinates.
///
/// # Panics
///
/// Panics if the call fails, which for a window this process owns means the
/// handle is already destroyed.
#[must_use]
pub fn window_rect(hwnd: usize) -> Rect {
    let mut rect = Rect {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and `rect`
    // is an owned local.
    let ok = unsafe { GetWindowRect(hwnd, &raw mut rect) };
    assert!(ok != 0, "GetWindowRect failed");
    rect
}

/// The procedure `hwnd` currently runs, as an address.
///
/// # Panics
///
/// Panics if a 32-bit target's procedure address does not fit `usize`, which
/// a 32-bit address always fits.
#[must_use]
pub fn window_proc(hwnd: usize) -> usize {
    #[cfg(target_pointer_width = "64")]
    {
        // SAFETY: Win32 thunk; `hwnd` is a window this process created and
        // the index is the documented `GWLP_WNDPROC`.
        unsafe { GetWindowLongPtrA(hwnd, GWLP_WNDPROC) }.cast_unsigned()
    }
    #[cfg(target_pointer_width = "32")]
    {
        usize::try_from(
            // SAFETY: Win32 thunk; `hwnd` is a window this process created and
            // the index is the documented `GWLP_WNDPROC`, a 32-bit long here.
            unsafe { GetWindowLongA(hwnd, GWLP_WNDPROC) }.cast_unsigned(),
        )
        .expect("a 32-bit procedure address fits usize")
    }
}

/// The procedure `hwnd` currently runs, as the Unicode `GetWindowLong(Ptr)W` reads it.
///
/// A Unicode procedure reads back as its address, an ANSI one as a handle.
///
/// # Panics
///
/// Panics if a 32-bit target's procedure address does not fit `usize`, which
/// a 32-bit address always fits.
#[must_use]
pub fn window_proc_w(hwnd: usize) -> usize {
    #[cfg(target_pointer_width = "64")]
    {
        // SAFETY: Win32 thunk; `hwnd` is a window this process created and
        // the index is the documented `GWLP_WNDPROC`.
        unsafe { GetWindowLongPtrW(hwnd, GWLP_WNDPROC) }.cast_unsigned()
    }
    #[cfg(target_pointer_width = "32")]
    {
        usize::try_from(
            // SAFETY: Win32 thunk; `hwnd` is a window this process created and
            // the index is the documented `GWLP_WNDPROC`, a 32-bit long here.
            unsafe { GetWindowLongW(hwnd, GWLP_WNDPROC) }.cast_unsigned(),
        )
        .expect("a 32-bit procedure address fits usize")
    }
}

/// Whether `hwnd` is a Unicode window, the kind of the procedure it runs.
#[must_use]
pub fn is_window_unicode(hwnd: usize) -> bool {
    // SAFETY: Win32 thunk; any window handle is accepted.
    unsafe { IsWindowUnicode(hwnd) != 0 }
}

/// Make the harness window `hwnd` a Unicode window that runs [`harness_window_proc_w`].
///
/// Installing a Unicode procedure through `SetWindowLong(Ptr)W` makes the
/// window Unicode. The procedure answers [`WM_HARNESS_PROBE`] as the harness
/// window's own does and hands every other message to the default procedure.
pub fn make_window_unicode(hwnd: usize) {
    // SAFETY: `wnd_proc_w` is a `WNDPROC` of this executable, installed as the
    // Unicode procedure it is.
    unsafe { set_window_proc(hwnd, false, wnd_proc_w as *const () as usize) };
}

/// The procedure [`make_window_unicode`] installs, as an address.
#[must_use]
pub fn harness_window_proc_w() -> usize {
    wnd_proc_w as *const () as usize
}

/// Put an application subclass of the kind `ansi` names on top of whatever `hwnd` runs.
///
/// The subclass answers [`WM_SUBCLASS_PROBE`] itself and forwards every
/// other message, with the `CallWindowProc` of its own kind, to the
/// procedure its `SetWindowLong(Ptr)` call returned, as a game's subclass
/// does. A Unicode subclass makes the window Unicode.
///
/// # Panics
///
/// Panics if `SetPropA` fails, which for a live window means it is out of memory.
pub fn subclass_window(hwnd: usize, ansi: bool) {
    let procedure = if ansi {
        subclass_proc_a as *const () as usize
    } else {
        subclass_proc_w as *const () as usize
    };
    // SAFETY: `procedure` is a `WNDPROC` of this executable, installed as the
    // kind it is.
    let previous = unsafe { set_window_proc(hwnd, ansi, procedure) };
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and the
    // name is a NUL-terminated string valid for the call.
    let set = unsafe { SetPropA(hwnd, SUBCLASS_PREVIOUS.as_ptr(), previous) };
    assert!(set != 0, "SetPropA failed");
}

/// Take the subclass [`subclass_window`] put on `hwnd` off again, as a game does.
///
/// Puts back the procedure the subclass replaced through the
/// `SetWindowLong(Ptr)` of the kind `ansi` names, which must be the kind the
/// subclass was installed with, and must still be `hwnd`'s procedure.
///
/// # Panics
///
/// Panics if `hwnd` carries no subclass.
pub fn unsubclass_window(hwnd: usize, ansi: bool) {
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and the
    // name is a NUL-terminated string valid for the call.
    let previous = unsafe { RemovePropA(hwnd, SUBCLASS_PREVIOUS.as_ptr()) };
    assert!(previous != 0, "the window carries a subclass");
    // SAFETY: `previous` is what the `SetWindowLong(Ptr)` of this kind
    // returned when the subclass went on, the procedure it replaced.
    unsafe { set_window_proc(hwnd, ansi, previous) };
}

/// The procedure [`subclass_window`] installs for the kind `ansi` names, as an address.
#[must_use]
pub fn subclass_window_proc(ansi: bool) -> usize {
    if ansi {
        subclass_proc_a as *const () as usize
    } else {
        subclass_proc_w as *const () as usize
    }
}

/// Replace `hwnd`'s procedure through the `SetWindowLong(Ptr)` of the kind `ansi` names.
///
/// Returns the previous procedure as that call hands it out.
///
/// # Safety
///
/// `procedure` must be the address of a `WNDPROC` that stays callable while
/// it is the window's procedure.
unsafe fn set_window_proc(hwnd: usize, ansi: bool, procedure: usize) -> usize {
    #[cfg(target_pointer_width = "64")]
    {
        let procedure = procedure.cast_signed();
        let previous = if ansi {
            // SAFETY: Win32 thunk; the caller vouches for `procedure`.
            unsafe { SetWindowLongPtrA(hwnd, GWLP_WNDPROC, procedure) }
        } else {
            // SAFETY: as above.
            unsafe { SetWindowLongPtrW(hwnd, GWLP_WNDPROC, procedure) }
        };
        previous.cast_unsigned()
    }
    #[cfg(target_pointer_width = "32")]
    {
        let procedure = i32::try_from(procedure.cast_signed()).expect("a 32-bit address fits i32");
        let previous = if ansi {
            // SAFETY: Win32 thunk; the caller vouches for `procedure`.
            unsafe { SetWindowLongA(hwnd, GWLP_WNDPROC, procedure) }
        } else {
            // SAFETY: as above.
            unsafe { SetWindowLongW(hwnd, GWLP_WNDPROC, procedure) }
        };
        usize::try_from(previous.cast_unsigned()).expect("a 32-bit procedure fits usize")
    }
}

/// The Unicode procedure [`make_window_unicode`] installs.
extern "system" fn wnd_proc_w(hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> isize {
    if msg == WM_HARNESS_PROBE {
        return HARNESS_PROBE_REPLY;
    }
    // SAFETY: Win32 message-loop thunk; the arguments are forwarded verbatim.
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

/// The ANSI subclass [`subclass_window`] installs.
extern "system" fn subclass_proc_a(hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> isize {
    subclass_proc(true, hwnd, msg, wparam, lparam)
}

/// The Unicode subclass [`subclass_window`] installs.
extern "system" fn subclass_proc_w(hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> isize {
    subclass_proc(false, hwnd, msg, wparam, lparam)
}

/// The body of both subclasses; `ansi` is the kind of the one that was called.
fn subclass_proc(ansi: bool, hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> isize {
    if msg == WM_SUBCLASS_PROBE {
        return SUBCLASS_PROBE_REPLY;
    }
    // SAFETY: Win32 thunk; `hwnd` is the window this procedure runs for and
    // the name is a NUL-terminated string valid for the call.
    let previous = unsafe { GetPropA(hwnd, SUBCLASS_PREVIOUS.as_ptr()) };
    if msg == WM_NCDESTROY {
        // SAFETY: as above.
        unsafe { RemovePropA(hwnd, SUBCLASS_PREVIOUS.as_ptr()) };
    }
    if ansi {
        // SAFETY: Win32 thunk; `previous` is what the ANSI `SetWindowLong(Ptr)`
        // call that installed this subclass returned, which CallWindowProcA
        // calls whether it is an address or a handle.
        unsafe { CallWindowProcA(previous, hwnd, msg, wparam, lparam) }
    } else {
        // SAFETY: as above, from the Unicode call.
        unsafe { CallWindowProcW(previous, hwnd, msg, wparam, lparam) }
    }
}

/// A window procedure, as `call_procedure_directly` calls one.
type WndProc = extern "system" fn(usize, u32, usize, isize) -> isize;

/// Call the window procedure at `address` as a game does that never heard of `CallWindowProc`.
///
/// # Safety
///
/// `address` must be the address of a window procedure, which a handle
/// user32 hands out in place of one is not.
///
/// # Panics
///
/// Panics if `address` is 0.
#[must_use]
pub unsafe fn call_procedure_directly(
    address: usize,
    hwnd: usize,
    msg: u32,
    wparam: usize,
    lparam: isize,
) -> isize {
    // SAFETY: the caller passes the address of a window procedure or 0, and
    // `Option` of a function pointer has the size of the `usize` it is made
    // from, with 0 as `None`.
    let procedure = unsafe { core::mem::transmute::<usize, Option<WndProc>>(address) };
    procedure.expect("a window procedure address is not null")(hwnd, msg, wparam, lparam)
}

/// Have the window's own procedure move its top edge to `top` on the next `WM_DISPLAYCHANGE`.
///
/// The move a game makes answering a mode change, from inside the procedure
/// the mode change calls: to a place of its own, keeping the window's left
/// edge and size, whatever moved the window before the message arrived. One
/// move per call; `top` lives in the window's `GWL_USERDATA`, which the
/// harness uses for nothing else.
///
/// # Panics
///
/// Panics if `top` is not positive: zero is the disarmed value.
pub fn move_window_on_next_display_change(hwnd: usize, top: i32) {
    assert!(top > 0, "an armed top edge is positive, zero disarms");
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and the
    // index is the documented `GWL_USERDATA`.
    unsafe { SetWindowLongA(hwnd, GWL_USERDATA, top) };
}

/// Make the move [`move_window_on_next_display_change`] armed, once.
fn move_to_armed_top(hwnd: usize) {
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;
    // SAFETY: Win32 thunk; `hwnd` is the window this procedure runs for and
    // the index is the documented `GWL_USERDATA`.
    let top = unsafe { SetWindowLongA(hwnd, GWL_USERDATA, 0) };
    if top == 0 {
        return;
    }
    let mut rect = Rect {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    // SAFETY: Win32 thunk; `hwnd` is live for the call and `rect` is an owned out-param.
    if unsafe { GetWindowRect(hwnd, &raw mut rect) } == 0 {
        return;
    }
    // SAFETY: Win32 thunk; `hwnd` is live for the call and the geometry is plain scalars.
    unsafe {
        SetWindowPos(
            hwnd,
            0,
            rect.left,
            top,
            rect.right - rect.left,
            rect.bottom - rect.top,
            SWP_NOZORDER | SWP_NOACTIVATE,
        );
    }
}

/// Have the window's procedure record its style and rect at its thread's next mode change.
///
/// A mode change sends the message from inside the mode-set, to the windows
/// of the thread that makes it by a direct call before the mode-set returns,
/// so what the procedure reads there is the window as the mode-set found it.
/// The message another thread's or process's mode change sends is not
/// recorded: a thread waiting for its turn at the display mode answers those.
/// [`window_at_display_change`] answers the record; one record per call.
///
/// # Panics
///
/// Panics if `SetPropA` fails, which for a live window means it is out of memory.
pub fn record_window_at_next_display_change(hwnd: usize) {
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and the
    // name is a NUL-terminated string valid for the call.
    let set = unsafe { SetPropA(hwnd, DISPLAY_CHANGE_STATE.as_ptr(), DISPLAY_CHANGE_ARMED) };
    assert!(set != 0, "SetPropA failed");
}

/// The style and rect the window had at the `WM_DISPLAYCHANGE` it was armed for.
///
/// `None` while no mode change reached the window since
/// [`record_window_at_next_display_change`]. Reading the record ends it.
///
/// # Panics
///
/// Panics if a recorded value does not fit 32 bits, which the recorder never stores.
#[must_use]
pub fn window_at_display_change(hwnd: usize) -> Option<(u32, Rect)> {
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and every
    // name is a NUL-terminated string valid for the call.
    let state = unsafe { RemovePropA(hwnd, DISPLAY_CHANGE_STATE.as_ptr()) };
    let [style, left, top, right, bottom] = DISPLAY_CHANGE_VALUES.map(|name| {
        // SAFETY: as above.
        let value = unsafe { RemovePropA(hwnd, name.as_ptr()) };
        u32::try_from(value).expect("a recorded value is a 32-bit one")
    });
    (state == DISPLAY_CHANGE_RECORDED).then(|| {
        let rect = Rect {
            left: left.cast_signed(),
            top: top.cast_signed(),
            right: right.cast_signed(),
            bottom: bottom.cast_signed(),
        };
        (style, rect)
    })
}

/// Record the window as [`record_window_at_next_display_change`] armed it to, once.
fn record_armed_display_change(hwnd: usize) {
    // SAFETY: Win32 thunk; `hwnd` is the window this procedure runs for and
    // the name is a NUL-terminated string valid for the call.
    if unsafe { GetPropA(hwnd, DISPLAY_CHANGE_STATE.as_ptr()) } != DISPLAY_CHANGE_ARMED {
        return;
    }
    // SAFETY: Win32 thunk with no arguments.
    if unsafe { InSendMessage() } != 0 {
        return;
    }
    let mut rect = Rect {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    // SAFETY: Win32 thunk; `hwnd` is live for the call and `rect` is an owned out-param.
    if unsafe { GetWindowRect(hwnd, &raw mut rect) } == 0 {
        return;
    }
    let style = window_long(hwnd, GWL_STYLE);
    let values = [
        style,
        rect.left.cast_unsigned(),
        rect.top.cast_unsigned(),
        rect.right.cast_unsigned(),
        rect.bottom.cast_unsigned(),
    ];
    for (name, value) in DISPLAY_CHANGE_VALUES.iter().zip(values) {
        let value = usize::try_from(value).expect("a u32 fits usize");
        // SAFETY: Win32 thunk; `hwnd` is live for the call and `name` a
        // NUL-terminated string valid for the call.
        unsafe { SetPropA(hwnd, name.as_ptr(), value) };
    }
    // SAFETY: as above.
    unsafe { SetPropA(hwnd, DISPLAY_CHANGE_STATE.as_ptr(), DISPLAY_CHANGE_RECORDED) };
}

/// The window property holding the message a [`run_at_next_message`] call waits for.
const CALL_ON: &core::ffi::CStr = c"mtld3d_test_call_on";
/// The window property holding the boxed [`ArmedCall`] of a [`run_at_next_message`].
const CALL: &core::ffi::CStr = c"mtld3d_test_call";

/// What [`run_at_next_message`] runs.
type ArmedCall = Box<dyn FnOnce()>;

/// Have the window's own procedure run `call` once, at the next `msg` it receives.
///
/// The call runs inside the procedure, before the default handling, whoever
/// dispatches the message. A `WM_DISPLAYCHANGE` counts only when the
/// window's own thread sent it: another thread's mode change broadcasts one
/// too, which can arrive late. A window destroyed before the message
/// arrives leaks the call.
///
/// # Panics
///
/// Panics if a call is armed already, or if `SetPropA` fails, which for a
/// live window means it is out of memory.
pub fn run_at_next_message(hwnd: usize, msg: u32, call: impl FnOnce() + 'static) {
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and the
    // name is a NUL-terminated string valid for the call.
    let armed = unsafe { GetPropA(hwnd, CALL.as_ptr()) };
    assert_eq!(armed, 0, "one call is armed at a time");
    let call: ArmedCall = Box::new(call);
    let call = Box::into_raw(Box::new(call)) as usize;
    let msg = usize::try_from(msg).expect("a message id fits usize");
    for (name, value) in [(CALL_ON, msg), (CALL, call)] {
        // SAFETY: as above.
        let set = unsafe { SetPropA(hwnd, name.as_ptr(), value) };
        assert!(set != 0, "SetPropA failed");
    }
}

/// Run the call [`run_at_next_message`] armed for `msg`, once.
fn run_armed_call(hwnd: usize, msg: u32) {
    // SAFETY: Win32 thunk; `hwnd` is the window this procedure runs for and
    // the name is a NUL-terminated string valid for the call.
    let call_on = unsafe { GetPropA(hwnd, CALL_ON.as_ptr()) };
    if call_on == 0 || !usize::try_from(msg).is_ok_and(|msg| msg == call_on) {
        return;
    }
    // SAFETY: Win32 thunk with no arguments.
    if msg == WM_DISPLAYCHANGE && unsafe { InSendMessage() } != 0 {
        return;
    }
    // SAFETY: as above.
    unsafe { RemovePropA(hwnd, CALL_ON.as_ptr()) };
    // SAFETY: as above.
    let call = unsafe { RemovePropA(hwnd, CALL.as_ptr()) } as *mut ArmedCall;
    if call.is_null() {
        return;
    }
    // SAFETY: `run_at_next_message` made the pointer with `Box::into_raw`, and
    // taking the property off the window above leaves this the only owner.
    let call = unsafe { Box::from_raw(call) };
    call();
}

/// Mark `keys` as held, or as up, in the calling thread's own key state.
///
/// `GetKeyState` on this thread answers from it. No other thread and no
/// other process sees the change, and no key message is sent.
///
/// # Panics
///
/// Panics if user32 refuses to read or write the state.
pub fn hold_thread_keys(keys: &[u8], held: bool) {
    let mut state = [0_u8; 256];
    // SAFETY: user32 export; `state` is the 256 bytes the call writes.
    let read = unsafe { GetKeyboardState(state.as_mut_ptr()) };
    assert!(read != 0, "GetKeyboardState failed");
    for &key in keys {
        state[usize::from(key)] = if held { 0x80 } else { 0 };
    }
    // SAFETY: user32 export; `state` is the 256 bytes the call reads.
    let written = unsafe { SetKeyboardState(state.as_ptr()) };
    assert!(written != 0, "SetKeyboardState failed");
}

/// The procedure the harness window class registers, as an address.
#[must_use]
pub fn harness_window_proc() -> usize {
    wnd_proc as *const () as usize
}

/// `GetWindowLongA`: one of a window's `GWL_*` longs, as a bit mask.
#[must_use]
pub fn window_long(hwnd: usize, index: i32) -> u32 {
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and the
    // index is one of the documented constants.
    unsafe { GetWindowLongA(hwnd, index) }.cast_unsigned()
}

/// `SetWindowLongA`: replace one of a window's `GWL_*` longs with the bit mask `value`.
pub fn set_window_long(hwnd: usize, index: i32, value: u32) {
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and the
    // index is one of the documented constants. The previous value it
    // returns is not needed.
    unsafe { SetWindowLongA(hwnd, index, value.cast_signed()) };
}

/// `SetParent`: make `hwnd` a child of `parent`.
///
/// # Panics
///
/// Panics if the call fails, which for two windows this process created means
/// one of them is already destroyed or `parent` is a descendant of `hwnd`.
pub fn set_parent(hwnd: usize, parent: usize) {
    // SAFETY: Win32 thunk; both handles are windows this process created.
    let previous = unsafe { SetParent(hwnd, parent) };
    assert_ne!(previous, 0, "SetParent({hwnd:#x}, {parent:#x}) failed");
}

/// Have the window's own procedure keep every `WM_SYSCOMMAND` from the default procedure.
///
/// A game that blocks the screen saver may do so. [`kept_commands`] counts the commands.
///
/// # Panics
///
/// Panics if `SetPropA` fails, which for a live window means it is out of memory.
pub fn keep_commands(hwnd: usize) {
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and the
    // name is a NUL-terminated string valid for the call.
    let set = unsafe { SetPropA(hwnd, KEPT_COMMANDS.as_ptr(), 1) };
    assert!(set != 0, "SetPropA failed");
}

/// How many commands the window's procedure kept since [`keep_commands`].
#[must_use]
pub fn kept_commands(hwnd: usize) -> usize {
    // SAFETY: as in `keep_commands`.
    unsafe { GetPropA(hwnd, KEPT_COMMANDS.as_ptr()) }.saturating_sub(1)
}

/// Count a command of a window under [`keep_commands`]; `false` for any other window.
fn keep_command(hwnd: usize) -> bool {
    // SAFETY: Win32 thunk; the window is the one receiving the message and
    // the name is a NUL-terminated string valid for the call.
    let count = unsafe { GetPropA(hwnd, KEPT_COMMANDS.as_ptr()) };
    // SAFETY: as above.
    count != 0 && unsafe { SetPropA(hwnd, KEPT_COMMANDS.as_ptr(), count + 1) } != 0
}

/// `ShowWindow(SW_MINIMIZE)`: minimise `hwnd` and activate the next window.
pub fn minimize_window(hwnd: usize) {
    const SW_MINIMIZE: i32 = 6;
    // SAFETY: Win32 thunk; `hwnd` is a window this process created. The
    // return value is the previous visibility, not a failure.
    unsafe { ShowWindow(hwnd, SW_MINIMIZE) };
}

/// `ShowWindow`: show `hwnd` without activating it, or hide it.
pub fn show_window(hwnd: usize, visible: bool) {
    const SW_HIDE: i32 = 0;
    const SW_SHOWNA: i32 = 8;
    // SAFETY: Win32 thunk; `hwnd` is a window this process created. The
    // return value is the previous visibility, not a failure.
    unsafe { ShowWindow(hwnd, if visible { SW_SHOWNA } else { SW_HIDE }) };
}

/// `GetClientRect`: the width and height of a window's client area.
///
/// # Panics
///
/// Panics if the call fails, which for a window this process owns means the
/// handle is already destroyed, or on an inverted client rect, which Win32
/// never reports.
#[must_use]
pub fn client_size(hwnd: usize) -> (u32, u32) {
    let mut rect = Rect {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and `rect`
    // is an owned local.
    let ok = unsafe { GetClientRect(hwnd, &raw mut rect) };
    assert!(ok != 0, "GetClientRect failed");
    (
        u32::try_from(rect.right - rect.left).expect("client width is positive"),
        u32::try_from(rect.bottom - rect.top).expect("client height is positive"),
    )
}

/// Win32 `DEVMODEW`, display-device shape, as `EnumDisplaySettingsW` fills it.
///
/// Only the two resolution fields are read; everything before them has to be
/// laid out exactly so they land where the API writes them.
#[repr(C)]
struct DevModeW {
    device_name: [u16; 32],
    spec_version: u16,
    driver_version: u16,
    size: u16,
    driver_extra: u16,
    fields: u32,
    position_x: i32,
    position_y: i32,
    display_orientation: u32,
    display_fixed_output: u32,
    color: i16,
    duplex: i16,
    y_resolution: i16,
    tt_option: i16,
    collate: i16,
    form_name: [u16; 32],
    log_pixels: u16,
    bits_per_pel: u32,
    pels_width: u32,
    pels_height: u32,
    display_flags: u32,
    display_frequency: u32,
    icm_method: u32,
    icm_intent: u32,
    media_type: u32,
    dither_type: u32,
    reserved1: u32,
    reserved2: u32,
    panning_width: u32,
    panning_height: u32,
}

/// `DEVMODEW`'s ABI size, which the API reads back out of `size`.
const DEV_MODE_SIZE: u16 = 220;
const _: () = assert!(size_of::<DevModeW>() == DEV_MODE_SIZE as usize);

/// The primary display's current mode (`EnumDisplaySettingsW(ENUM_CURRENT_SETTINGS)`).
///
/// This is the mode a fullscreen device sets and puts back, read through the
/// same user32 entry point Wine's own display tests use.
///
/// # Panics
///
/// Panics if the query fails, which means the prefix has no display at all.
#[must_use]
pub fn current_display_mode() -> (u32, u32) {
    const ENUM_CURRENT_SETTINGS: u32 = 0xFFFF_FFFF;
    display_settings(ENUM_CURRENT_SETTINGS, "ENUM_CURRENT_SETTINGS")
}

/// The primary display's registry mode (`EnumDisplaySettingsW(ENUM_REGISTRY_SETTINGS)`).
///
/// The mode a fullscreen device puts back on the way out. A mode-set that
/// lasts only while a device is fullscreen leaves it alone.
///
/// # Panics
///
/// Panics if the query fails, which means the prefix has no display at all.
#[must_use]
pub fn registry_display_mode() -> (u32, u32) {
    const ENUM_REGISTRY_SETTINGS: u32 = 0xFFFF_FFFE;
    display_settings(ENUM_REGISTRY_SETTINGS, "ENUM_REGISTRY_SETTINGS")
}

/// The refresh rate of the primary display's current mode in Hz, as user32 reports it.
///
/// What a fullscreen device's mode-set compares a requested rate against,
/// and what it leaves behind after setting one.
///
/// # Panics
///
/// Panics if the query fails, which means the prefix has no display at all.
#[must_use]
pub fn current_display_refresh_hz() -> u32 {
    const ENUM_CURRENT_SETTINGS: u32 = 0xFFFF_FFFF;
    display_settings_mode(ENUM_CURRENT_SETTINGS, "ENUM_CURRENT_SETTINGS").display_frequency
}

/// The refresh rate of the primary display's registry mode in Hz, as user32 reports it.
///
/// The rate a fullscreen device that set a rate puts back on the way out.
///
/// # Panics
///
/// Panics if the query fails, which means the prefix has no display at all.
#[must_use]
pub fn registry_display_refresh_hz() -> u32 {
    const ENUM_REGISTRY_SETTINGS: u32 = 0xFFFF_FFFE;
    display_settings_mode(ENUM_REGISTRY_SETTINGS, "ENUM_REGISTRY_SETTINGS").display_frequency
}

/// The colour depth of the primary display's current mode, in bits per pixel.
///
/// The depth whose modes d3d9 builds its adapter mode table from.
///
/// # Panics
///
/// Panics if the query fails, which means the prefix has no display at all.
#[must_use]
pub fn current_display_bits_per_pel() -> u32 {
    const ENUM_CURRENT_SETTINGS: u32 = 0xFFFF_FFFF;
    display_settings_mode(ENUM_CURRENT_SETTINGS, "ENUM_CURRENT_SETTINGS").bits_per_pel
}

/// The size `EnumDisplaySettingsW` answers for one of its two pseudo-indices.
fn display_settings(mode_num: u32, name: &str) -> (u32, u32) {
    let dm = display_settings_mode(mode_num, name);
    (dm.pels_width, dm.pels_height)
}

/// The mode `EnumDisplaySettingsW` answers for one of its two pseudo-indices.
fn display_settings_mode(mode_num: u32, name: &str) -> DevModeW {
    // SAFETY: `DevModeW` is all-integer POD, so the all-zero bit pattern is a
    // valid value.
    let mut dm: DevModeW = unsafe { core::mem::zeroed() };
    dm.size = DEV_MODE_SIZE;
    // SAFETY: Win32 thunk; a null device name selects the primary display
    // and `dm` is an owned local with `size` set per the API contract.
    let ok = unsafe { EnumDisplaySettingsW(core::ptr::null(), mode_num, &raw mut dm) };
    assert!(ok != 0, "EnumDisplaySettingsW({name}) failed");
    dm
}

/// Every size the primary display enumerates through this binary's own user32 import.
///
/// Walks indices from 0 until user32 says the list ends, once per mode, so
/// a size appears as many times as user32 lists it (once per depth and
/// rate). Read through the test binary's import, which is the one d3d9
/// redirects for the process's main module.
#[must_use]
pub fn enumerate_display_sizes() -> Vec<(u32, u32)> {
    // The walk can be the redirect's first enumeration, which latches the
    // process's `display.maxResolutions`, so it reads under the suite-wide
    // configuration only.
    crate::harness::with_suite_environment(|| walk_display_modes(EnumDisplaySettingsW, None))
        .into_iter()
        .map(|(size, _)| size)
        .collect()
}

/// Every mode the primary display enumerates at `bits_per_pel` through user32's own entry point.
///
/// As `((width, height), refresh_hz)`, in user32's order. The same walk as
/// [`enumerate_display_sizes`], kept to the modes of one colour depth,
/// through the address `GetProcAddress` resolves in `user32.dll` rather than
/// this binary's import, so the list is user32's whole one, which d3d9's
/// redirect of the main module's import leaves untouched.
///
/// # Panics
///
/// Panics if `user32.dll` is not loaded or exports no `EnumDisplaySettingsW`.
#[must_use]
pub fn enumerate_user32_display_modes(bits_per_pel: u32) -> Vec<((u32, u32), u32)> {
    // SAFETY: kernel32 export with a NUL-terminated module name.
    let user32 = unsafe { GetModuleHandleA(c"user32.dll".as_ptr()) };
    assert_ne!(user32, 0, "user32.dll is not loaded");
    // SAFETY: kernel32 export; `user32` is a loaded module and the name is NUL-terminated.
    let entry = unsafe { GetProcAddress(user32, c"EnumDisplaySettingsW".as_ptr()) };
    assert!(
        !entry.is_null(),
        "user32.dll exports no EnumDisplaySettingsW"
    );
    // SAFETY: `entry` is user32's `EnumDisplaySettingsW`, whose signature is
    // the function-pointer type it is turned into.
    let enumerate = unsafe {
        core::mem::transmute::<
            *mut c_void,
            unsafe extern "system" fn(*const u16, u32, *mut DevModeW) -> i32,
        >(entry)
    };
    walk_display_modes(enumerate, Some(bits_per_pel))
}

/// The size and rate of every mode `enumerate` lists for the primary display, from index 0 on.
///
/// With `bits_per_pel`, only the modes of that colour depth.
fn walk_display_modes(
    enumerate: unsafe extern "system" fn(*const u16, u32, *mut DevModeW) -> i32,
    bits_per_pel: Option<u32>,
) -> Vec<((u32, u32), u32)> {
    let mut modes = Vec::new();
    for mode_num in 0..u32::MAX {
        // SAFETY: `DevModeW` is all-integer POD, so the all-zero bit pattern is a
        // valid value.
        let mut dm: DevModeW = unsafe { core::mem::zeroed() };
        dm.size = DEV_MODE_SIZE;
        // SAFETY: `enumerate` is an `EnumDisplaySettingsW`; a null device name
        // selects the primary display and `dm` is an owned local with `size`
        // set per the API contract.
        let ok = unsafe { enumerate(core::ptr::null(), mode_num, &raw mut dm) };
        if ok == 0 {
            break;
        }
        if bits_per_pel.is_none_or(|bpp| dm.bits_per_pel == bpp) {
            modes.push(((dm.pels_width, dm.pels_height), dm.display_frequency));
        }
    }
    modes
}

/// The primary display's current resolution (`SM_CXSCREEN` / `SM_CYSCREEN`).
///
/// Win32's own answer, independent of anything d3d9 reports, which is what
/// makes it usable as the expectation in a display-mode test.
///
/// # Panics
///
/// Panics on a size that is not positive, which no display reports.
#[must_use]
pub fn screen_size() -> (u32, u32) {
    const SM_CXSCREEN: i32 = 0;
    const SM_CYSCREEN: i32 = 1;
    // SAFETY: Win32 thunk; both indices are documented constants.
    let width = unsafe { GetSystemMetrics(SM_CXSCREEN) };
    // SAFETY: as above.
    let height = unsafe { GetSystemMetrics(SM_CYSCREEN) };
    (
        u32::try_from(width).expect("screen width is positive"),
        u32::try_from(height).expect("screen height is positive"),
    )
}

/// Resize `hwnd` so its client area is `width`×`height`, leaving it where it is.
///
/// The window's frame keeps its size: the outer size asked of `SetWindowPos`
/// is the new client size plus what the frame adds now, which for the
/// harness's borderless windows is nothing. No z-order, activation or
/// position change.
///
/// # Panics
///
/// Panics if a size does not fit `i32` or the call fails, which for a window
/// this process owns means the handle is already destroyed.
pub fn resize_window(hwnd: usize, width: u32, height: u32) {
    const SWP_NOMOVE: u32 = 0x0002;
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;
    let rect = window_rect(hwnd);
    let (client_width, client_height) = client_size(hwnd);
    let frame_width = rect.right - rect.left - i32::try_from(client_width).expect("width fits i32");
    let frame_height =
        rect.bottom - rect.top - i32::try_from(client_height).expect("height fits i32");
    let outer_width = i32::try_from(width).expect("width fits i32") + frame_width;
    let outer_height = i32::try_from(height).expect("height fits i32") + frame_height;
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and the
    // geometry is plain scalars.
    let ok = unsafe {
        SetWindowPos(
            hwnd,
            0,
            0,
            0,
            outer_width,
            outer_height,
            SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
        )
    };
    assert!(ok != 0, "SetWindowPos failed");
}

/// `SetWindowPos` without z-order or activation changes.
///
/// This is the app-side move a game makes when it manages its own window;
/// tests use it to simulate an external resize of a device window.
///
/// # Panics
///
/// Panics if the call fails, which for a window this process owns means the
/// handle is already destroyed.
pub fn set_window_pos(hwnd: usize, x: i32, y: i32, width: i32, height: i32) {
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;
    // SAFETY: Win32 thunk; `hwnd` is a window this process created and the
    // geometry is plain scalars.
    let ok = unsafe { SetWindowPos(hwnd, 0, x, y, width, height, SWP_NOZORDER | SWP_NOACTIVATE) };
    assert!(ok != 0, "SetWindowPos failed");
}

/// Give `hwnd` an OpenGL pixel format, as a game that opens a GL context on its window does.
///
/// Wine's Mac driver answers it with a client surface of the window's own
/// for OpenGL, which it shows at once, hiding the window's other client
/// view: the one a device's metal view sits in. A test uses it to have Wine
/// hide that view the way a Wine does that hides it on a window surface
/// flush.
///
/// `false` when the machine offers no OpenGL pixel format for the window at
/// all, which a CI runner whose virtual GPU has no OpenGL does: the caller
/// cannot have Wine hide the view this way there.
///
/// # Panics
///
/// Panics when the window has no device context, or when `SetPixelFormat`
/// refuses the format `ChoosePixelFormat` offered.
#[must_use]
pub fn set_opengl_pixel_format(hwnd: usize) -> bool {
    const PFD_DOUBLEBUFFER: u32 = 0x0000_0001;
    const PFD_DRAW_TO_WINDOW: u32 = 0x0000_0004;
    const PFD_SUPPORT_OPENGL: u32 = 0x0000_0020;
    let mut bytes = [0_u8; 20];
    bytes[1] = 32;
    bytes[15] = 24;
    let pfd = PixelFormatDescriptor {
        size: 40,
        version: 1,
        flags: PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER,
        bytes,
        layer_mask: 0,
        visible_mask: 0,
        damage_mask: 0,
    };
    // SAFETY: Win32 thunk; `hwnd` is a window this process created.
    let hdc = unsafe { GetDC(hwnd) };
    assert_ne!(hdc, 0, "GetDC({hwnd:#x}) failed");
    // SAFETY: GDI thunk; `hdc` is the live device context above and `pfd`
    // a filled-in descriptor of the documented size.
    let format = unsafe { ChoosePixelFormat(hdc, &raw const pfd) };
    // SAFETY: as above, with the format `ChoosePixelFormat` answered.
    let set = format != 0 && unsafe { SetPixelFormat(hdc, format, &raw const pfd) } != 0;
    // SAFETY: Win32 thunk; gives back the device context `GetDC` handed out.
    unsafe { ReleaseDC(hwnd, hdc) };
    if format == 0 {
        return false;
    }
    assert!(set, "SetPixelFormat({format}) refused for window {hwnd:#x}");
    true
}

/// Read one pixel of a device context as a `COLORREF` (`0x00BBGGRR`).
///
/// For an `IDirect3DSurface9::GetDC` memory DC, this is how a test observes
/// the pixels GDI sees through the DIB the DC wraps.
fn dc_get_pixel(hdc: usize, x: i32, y: i32) -> u32 {
    // SAFETY: GDI thunk; `hdc` is a live device context and the coordinates
    // are plain scalars (an out-of-range one returns CLR_INVALID).
    unsafe { GetPixel(hdc, x, y) }
}

/// Paint one pixel of a device context, `color` a `COLORREF` (`0x00BBGGRR`).
///
/// Returns the colour GDI actually stored, which for a DIB of a
/// lower-precision format is the nearest representable one.
fn dc_set_pixel(hdc: usize, x: i32, y: i32, color: u32) -> u32 {
    // SAFETY: GDI thunk; `hdc` is a live device context and the coordinates
    // and colour are plain scalars.
    unsafe { SetPixel(hdc, x, y, color) }
}

/// `DestroyWindow`, one call at a time across the process.
///
/// Wine's Mac driver tears a window's client surfaces down under two locks
/// taken in opposite orders on two of its paths: `detach_client_surfaces`
/// holds the surface list and asks for the window data, `macdrv_DestroyWindow`
/// holds the window data and releases a surface. Two threads destroying
/// their windows at once can therefore deadlock inside the driver; one at a
/// time, they cannot.
static DESTROY_WINDOW: Mutex<()> = Mutex::new(());

/// Destroy a window created by [`create_window`], leaving no `WM_QUIT` of its own behind.
///
/// The window procedure answers `WM_DESTROY` with `PostQuitMessage`, so a
/// window destroyed from outside the harness ends the next
/// [`Harness::pump`](crate::Harness::pump) on its thread. A window destroyed
/// here takes that quit back out of the calling thread's queue, or the next
/// window the thread creates would read it as the end of the run. A quit that
/// was pending before the call stays pending: this destruction did not post
/// it, and the pump still has to see it.
///
/// # Panics
///
/// Panics if the call fails, which for a window this process created means
/// the handle is already destroyed.
pub fn destroy_window(hwnd: usize) {
    let quit_was_pending = peek_quit(PM_NOREMOVE);
    {
        let _one_at_a_time = DESTROY_WINDOW
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        // SAFETY: Win32 thunk; `hwnd` is a window this process created.
        let ret = unsafe { DestroyWindow(hwnd) };
        assert!(ret != 0, "DestroyWindow failed");
    }
    if !quit_was_pending {
        peek_quit(PM_REMOVE);
    }
}

/// Post `WM_QUIT` to the calling thread's queue, as a window procedure does.
pub fn post_quit_message() {
    // SAFETY: Win32 thunk with no preconditions.
    unsafe { PostQuitMessage(0) };
}

/// Handle the window events waiting for this thread; `false` once the thread was told to quit.
///
/// On Win32 this drains the thread's message queue, dispatching each message,
/// and the quit is a `WM_QUIT`.
#[must_use]
pub fn pump() -> bool {
    let mut msg = zeroed_msg();
    // SAFETY: Win32 thunk; `msg` is a valid &mut MSG, hwnd 0 pumps the thread queue.
    while unsafe { PeekMessageA(&raw mut msg, 0, 0, 0, PM_REMOVE) } != 0 {
        if msg.message == WM_QUIT {
            return false;
        }
        // SAFETY: Win32 thunk; both calls only read the populated `msg`.
        unsafe { TranslateMessage(&raw const msg) };
        // SAFETY: Win32 thunk; both calls only read the populated `msg`.
        unsafe { DispatchMessageA(&raw const msg) };
    }
    msg.message != WM_QUIT
}

/// Pump the calling thread's queue until it stays quiet for `quiet`, for at most `cap`.
///
/// Quiet means no message was dispatched and [`activation`] did not change:
/// the driver's own events (a Cocoa focus change reported back, say) are read
/// inside `PeekMessageA` and land as messages sent to the thread's windows,
/// which leave no posted message behind but do move the activation. Returns
/// `false` once `WM_QUIT` is seen.
#[must_use]
pub fn pump_until_quiet(quiet: Duration, cap: Duration) -> bool {
    let start = Instant::now();
    let mut quiet_since = Instant::now();
    let mut last = activation();
    let mut msg = zeroed_msg();
    while start.elapsed() < cap {
        let mut dispatched = false;
        // SAFETY: Win32 thunk; `msg` is a valid &mut MSG, hwnd 0 pumps the thread queue.
        while unsafe { PeekMessageA(&raw mut msg, 0, 0, 0, PM_REMOVE) } != 0 {
            if msg.message == WM_QUIT {
                return false;
            }
            dispatched = true;
            // SAFETY: Win32 thunk; only reads the populated `msg`.
            unsafe { TranslateMessage(&raw const msg) };
            // SAFETY: Win32 thunk; only reads the populated `msg`.
            unsafe { DispatchMessageA(&raw const msg) };
        }
        let now = activation();
        if dispatched || now != last {
            last = now;
            quiet_since = Instant::now();
        } else if quiet_since.elapsed() >= quiet {
            return true;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    true
}

/// A zeroed `MSG` for the pump loop.
///
/// The fields are overwritten by `PeekMessageA` before any are read.
const fn zeroed_msg() -> Msg {
    Msg {
        hwnd: 0,
        message: 0,
        wparam: 0,
        lparam: 0,
        time: 0,
        pt_x: 0,
        pt_y: 0,
    }
}

/// Capture mouse input without clipping it, or release this thread's capture.
///
/// Returns the window owning capture after the call, so a probe can verify setup.
#[must_use]
pub fn capture_mouse(hwnd: usize, captured: bool) -> usize {
    if captured {
        // SAFETY: the harness owns this live window on the calling thread.
        unsafe { SetCapture(hwnd) };
    } else {
        // SAFETY: releases only the calling thread's mouse capture.
        unsafe { ReleaseCapture() };
    }
    // SAFETY: reads the calling thread's capture owner, without dereferencing it.
    unsafe { GetCapture() }
}

/// Clip the cursor to `rect`, read back the clip user32 made of it, and end the clip.
///
/// # Panics
///
/// Panics if a call fails.
#[must_use]
pub fn cursor_clip_made_of(rect: Rect) -> Rect {
    let mut clip = Rect {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    // SAFETY: Win32 thunk; `rect` is an owned `RECT` the call only reads.
    let clipped = unsafe { ClipCursor(&raw const rect) };
    // SAFETY: Win32 thunk; `clip` is an owned `RECT` the call fills.
    let read = unsafe { GetClipCursor(&raw mut clip) };
    // SAFETY: Win32 thunk; null ends the clip.
    let ended = unsafe { ClipCursor(core::ptr::null()) };
    assert!(
        clipped != 0 && read != 0 && ended != 0,
        "ClipCursor({rect:?}): {clipped}, GetClipCursor: {read}, ClipCursor(NULL): {ended}",
    );
    clip
}

/// Bring a visible probe window to the foreground.
#[must_use]
pub fn foreground_window(hwnd: usize) -> bool {
    // SAFETY: the harness owns the live window handle.
    unsafe { SetForegroundWindow(hwnd) != 0 }
}

/// Which windows hold the activation.
///
/// As `GetForegroundWindow`, `GetActiveWindow` and `GetFocus` answer; the
/// active and focus windows are the calling thread's.
#[derive(Debug, PartialEq, Eq)]
pub struct Activation {
    /// The desktop's foreground window, 0 for none.
    pub foreground: usize,
    /// The calling thread's active window, 0 for none.
    pub active: usize,
    /// The calling thread's focus window, 0 for none.
    pub focus: usize,
}

impl Activation {
    /// The activation of a thread whose window `hwnd` is foreground, active and focused.
    #[must_use]
    pub const fn all(hwnd: usize) -> Self {
        Self {
            foreground: hwnd,
            active: hwnd,
            focus: hwnd,
        }
    }
}

/// The foreground window and the calling thread's active and focus windows.
#[must_use]
pub fn activation() -> Activation {
    // SAFETY: Win32 thunk with no arguments; reads the desktop's foreground window.
    let foreground = unsafe { GetForegroundWindow() };
    // SAFETY: Win32 thunk with no arguments; reads the calling thread's active window.
    let active = unsafe { GetActiveWindow() };
    // SAFETY: Win32 thunk with no arguments; reads the calling thread's focus window.
    let focus = unsafe { GetFocus() };
    Activation {
        foreground,
        active,
        focus,
    }
}

/// Put a window above every window that is not topmost, without moving or activating it.
///
/// A window a background process shows opens behind the active application's
/// windows, which can leave it fully covered; a topmost one stays above them
/// while its process is inactive.
///
/// # Panics
///
/// Panics if the call fails, which for a window this process owns means the
/// handle is already destroyed.
pub fn make_topmost(hwnd: usize) {
    const HWND_TOPMOST: usize = usize::MAX;
    const SWP_NOSIZE: u32 = 0x0001;
    const SWP_NOMOVE: u32 = 0x0002;
    const SWP_NOACTIVATE: u32 = 0x0010;
    // SAFETY: Win32 thunk; `hwnd` is a window this process created.
    let ok = unsafe {
        SetWindowPos(
            hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE,
        )
    };
    assert!(ok != 0, "SetWindowPos(HWND_TOPMOST) failed");
}

/// Wait up to `timeout`, keeping this thread's windows responsive, and return early on a message.
///
/// For a thread that owns a window and waits for something it cannot wait
/// on together with its queue: it waits in steps of this and looks at what
/// it waits for after each. On Win32 the wait answers the messages another
/// thread sends to this thread's windows, and a message that was already
/// waiting ends it at once. A display mode change sends `WM_DISPLAYCHANGE` to
/// every top-level window and waits up to two seconds for each to answer, so
/// a window whose thread blocks without answering holds up every mode change
/// of the session for that long.
///
/// # Panics
///
/// Panics when `timeout` does not fit the wait's milliseconds.
pub fn wait_responsive(timeout: Duration) {
    let millis = u32::try_from(timeout.as_micros().div_ceil(1000))
        .expect("a wait between answers fits u32 milliseconds");
    // SAFETY: Win32 thunk; no handles, so the wait is on the thread's own
    // queue alone, for at most `millis`.
    unsafe {
        MsgWaitForMultipleObjectsEx(
            0,
            core::ptr::null(),
            millis,
            QS_SENDMESSAGE,
            MWMO_INPUTAVAILABLE,
        )
    };
    answer_sent_messages();
}

/// Let `duration` pass, keeping this thread's windows responsive.
///
/// The wait of [`wait_responsive`] for a pause of a known length.
pub fn pause_responsive(duration: Duration) {
    let deadline = Instant::now() + duration;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return;
        }
        wait_responsive(left);
    }
}

/// Answer the messages other threads have sent to this thread's windows, leaving its queue alone.
///
/// A peek limited to sent messages calls the window procedure for each one
/// that is waiting and returns no posted message, so what a test posted to
/// itself, and a `WM_QUIT`, stay queued for its own pump.
fn answer_sent_messages() {
    let mut msg = zeroed_msg();
    // SAFETY: Win32 thunk; `msg` is a valid &mut MSG, and hwnd 0 with
    // `PM_QS_SENDMESSAGE` handles the thread's sent messages alone.
    unsafe { PeekMessageA(&raw mut msg, 0, 0, 0, PM_NOREMOVE | PM_QS_SENDMESSAGE) };
}

/// Whether the calling thread's queue holds a `WM_QUIT`, taken out when `remove` is `PM_REMOVE`.
fn peek_quit(remove: u32) -> bool {
    let mut msg = zeroed_msg();
    // SAFETY: Win32 thunk; `msg` is a valid &mut MSG, and hwnd 0 with a
    // `WM_QUIT`-only filter peeks the thread queue's quit message alone.
    unsafe { PeekMessageA(&raw mut msg, 0, WM_QUIT, WM_QUIT, remove) != 0 }
}

/// The address the loaded `d3d9.dll` exports under `name`, or null when it exports none.
///
/// Resolving by name keeps an export the image lacks a test failure: a
/// `raw-dylib` import of it would stop the whole binary from loading.
#[must_use]
pub fn d3d9_export(name: &core::ffi::CStr) -> *mut c_void {
    // SAFETY: kernel32 export with a NUL-terminated module name.
    let module = unsafe { GetModuleHandleA(c"d3d9.dll".as_ptr()) };
    if module == 0 {
        return core::ptr::null_mut();
    }
    library_export(module, name)
}

/// `LoadLibraryA`: the module `name` names, loaded if it is not yet, or `None` when it fails.
///
/// Each successful call takes a reference on the module that nothing here
/// gives back, so the module stays loaded for the rest of the process.
#[must_use]
pub fn load_library(name: &core::ffi::CStr) -> Option<usize> {
    // SAFETY: kernel32 export with a NUL-terminated module name.
    let module = unsafe { LoadLibraryA(name.as_ptr()) };
    (module != 0).then_some(module)
}

/// The address `module` exports under `name`, or null when it exports none.
#[must_use]
pub fn library_export(module: usize, name: &core::ffi::CStr) -> *mut c_void {
    // SAFETY: kernel32 export; any module handle is accepted (one that names no
    // loaded module fails) and `name` is NUL-terminated.
    unsafe { GetProcAddress(module, name.as_ptr()) }
}

/// Where the loader mapped the module `name` names, or `None` when it is not loaded.
#[must_use]
pub fn module_base(name: &core::ffi::CStr) -> Option<*const u8> {
    // SAFETY: kernel32 export with a NUL-terminated module name.
    let module = unsafe { GetModuleHandleA(name.as_ptr()) };
    (module != 0).then(|| core::ptr::with_exposed_provenance(module))
}

/// Write `entry` into the import slot `slot` of a loaded module.
///
/// # Safety
/// `slot` is an entry of a loaded module's import address table, no thread
/// calls through it meanwhile, and `entry` is a function of the ABI and the
/// signature the module imports there.
///
/// # Panics
///
/// Panics if the page of the slot cannot be made writable.
pub unsafe fn replace_import(slot: *mut *const (), entry: *const ()) {
    let mut old = 0;
    // SAFETY: the slot is mapped, per the contract, and `old` is an owned out-param.
    let ok = unsafe {
        VirtualProtect(
            slot.cast(),
            size_of::<*const ()>(),
            PAGE_READWRITE,
            &raw mut old,
        )
    };
    assert!(ok != 0, "VirtualProtect of the import slot failed");
    // SAFETY: the page is writable as of the call above, and an import slot is
    // aligned for the pointer it holds.
    unsafe { slot.write_volatile(entry) };
    // SAFETY: puts back the protection the page had.
    unsafe { VirtualProtect(slot.cast(), size_of::<*const ()>(), old, &raw mut old) };
}

/// `GetCursorInfo` that sends [`WM_HARNESS_POINTER_READ`] to the foreground window first.
///
/// Wine's own can run the window's procedure while it waits for the main
/// thread, and nothing a test does makes that happen at a chosen call. Put
/// in the import slot of the module under test, this runs it every time.
///
/// # Safety
/// `info` is what `GetCursorInfo` takes.
pub unsafe extern "system" fn cursor_info_after_message(info: *mut c_void) -> i32 {
    // SAFETY: Win32 thunk with no arguments.
    let window = unsafe { GetForegroundWindow() };
    if window != 0 {
        let _answer = send_message(window, WM_HARNESS_POINTER_READ, 0, 0);
    }
    // SAFETY: passed on, per this function's own contract.
    unsafe { GetCursorInfo(info) }
}

/// Whether the process has loaded the module `name` names, without loading it.
#[must_use]
pub fn module_loaded(name: &core::ffi::CStr) -> bool {
    // SAFETY: kernel32 export with a NUL-terminated module name.
    unsafe { GetModuleHandleA(name.as_ptr()) != 0 }
}
