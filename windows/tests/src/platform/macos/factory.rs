//! The exports of the `libd3d9.dylib` beside the test executable.
//!
//! The library is opened by path on the first factory call and never closed:
//! a device's threads and the main-queue work it queued run the library's
//! code until the process ends.

use core::ffi::{CStr, c_void};
use std::{
    ffi::OsStr,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    sync::LazyLock,
};

use libloading::Library;

/// The file name of the native layer, beside the test executable.
pub const LIBRARY: &str = "libd3d9.dylib";

/// The library beside the running executable and its factory exports.
///
/// A static because the resource is process-wide: the process loads the
/// library once, every harness of every test thread creates its interfaces
/// through it, and it stays loaded until the process ends, since a static is
/// never dropped.
static FACTORY: LazyLock<Factory> = LazyLock::new(Factory::open);

/// `Direct3DCreate9(sdk_version)` of the library beside the test executable.
#[must_use]
pub fn direct3d_create9(sdk_version: u32) -> *mut c_void {
    // SAFETY: the export takes any version, answering one it does not
    // support with null.
    unsafe { (FACTORY.create9)(sdk_version) }
}

/// `Direct3DCreate8(sdk_version)` of the library beside the test executable.
///
/// # Panics
///
/// Panics when the library exports no `Direct3DCreate8`.
#[must_use]
pub fn direct3d_create8(sdk_version: u32) -> *mut c_void {
    let create8 = FACTORY
        .create8
        .unwrap_or_else(|| panic!("{} exports no Direct3DCreate8", FACTORY.path.display()));
    // SAFETY: the export takes any version.
    unsafe { create8(sdk_version) }
}

/// `Direct3DCreate9Ex` of the library beside the test executable; `None` without the export.
#[must_use]
pub fn direct3d_create9_ex() -> Option<unsafe extern "system" fn(u32, *mut *mut c_void) -> i32> {
    FACTORY.create9_ex
}

/// `mtld3d_set_lock_memory_source` of the library beside the test executable, if exported.
#[must_use]
pub fn set_lock_memory_source() -> Option<SetLockMemorySource> {
    FACTORY.set_lock_memory_source
}

/// `mtld3d_set_max_fps(device, hz)` of the library beside the test executable.
///
/// # Safety
///
/// The export's contract: `device` is null or points at a live COM object,
/// and the call keeps the device's threading rule.
///
/// # Panics
///
/// Panics when the library has no such export.
#[must_use]
pub unsafe fn set_max_fps(device: *mut c_void, hz: u32) -> i32 {
    let set = FACTORY
        .set_max_fps
        .unwrap_or_else(|| panic!("{} exports no mtld3d_set_max_fps", FACTORY.path.display()));
    // SAFETY: the caller's contract is the export's.
    unsafe { set(device, hz) }
}

/// A Lock memory source: `reserve(user, len, align)`.
pub type Reserve = unsafe extern "C" fn(*mut c_void, usize, usize) -> *mut c_void;

/// The signature of `mtld3d_set_lock_memory_source`.
pub type SetLockMemorySource = unsafe extern "system" fn(Option<Reserve>, *mut c_void) -> i32;

/// The signature of `mtld3d_set_max_fps`.
type SetMaxFps = unsafe extern "system" fn(*mut c_void, u32) -> i32;

/// Fail unless the factory the harness called is the library beside the executable.
///
/// The address of `Direct3DCreate9` has to lie in the image of that path, so
/// a test here tests the layer the run built and not another library of the
/// same name the dynamic loader found first.
///
/// # Panics
///
/// Panics when the address belongs to no image, or to another one.
pub fn check_layer_loaded() {
    let mut info = libc::Dl_info {
        dli_fname: core::ptr::null(),
        dli_fbase: core::ptr::null_mut(),
        dli_sname: core::ptr::null(),
        dli_saddr: core::ptr::null_mut(),
    };
    let address = FACTORY.create9 as *const c_void;
    // SAFETY: `info` is an owned, writable `Dl_info`; any address is accepted.
    let found = unsafe { libc::dladdr(address, &raw mut info) } != 0;
    assert!(
        found && !info.dli_fname.is_null(),
        "Direct3DCreate9 at {address:p} belongs to no loaded image"
    );
    // SAFETY: `dladdr` filled `dli_fname` with the image's NUL-terminated path,
    // which lives as long as the image, loaded for the rest of the process.
    let image = unsafe { CStr::from_ptr(info.dli_fname) };
    let image = Path::new(OsStr::from_bytes(image.to_bytes()));
    let same = |p: &Path| std::fs::canonicalize(p).ok();
    assert!(
        same(image).is_some() && same(image) == same(&FACTORY.path),
        "Direct3DCreate9 comes from {}, not from the layer at {}: a test here would not test \
         the layer",
        image.display(),
        FACTORY.path.display()
    );
}

/// `libd3d9.dylib` in the directory of the executable at `exe`.
///
/// # Errors
///
/// Returns `NotFound` when `exe` names no directory.
pub fn library_beside(exe: &Path) -> std::io::Result<PathBuf> {
    exe.parent()
        .map(|dir| dir.join(LIBRARY))
        .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))
}

/// The opened library: its path, the library itself and the addresses of its exports.
struct Factory {
    path: PathBuf,
    /// Held so the library stays loaded; the static holding this is never dropped.
    _library: Library,
    create9: unsafe extern "system" fn(u32) -> *mut c_void,
    create9_ex: Option<unsafe extern "system" fn(u32, *mut *mut c_void) -> i32>,
    create8: Option<unsafe extern "system" fn(u32) -> *mut c_void>,
    set_lock_memory_source: Option<SetLockMemorySource>,
    set_max_fps: Option<SetMaxFps>,
}

impl Factory {
    /// Open the library beside the running executable and resolve its exports.
    ///
    /// # Panics
    ///
    /// Panics naming the path and the loader's message when the library does
    /// not open, and when it exports no `Direct3DCreate9`.
    fn open() -> Self {
        let exe = std::env::current_exe().expect("the test executable resolves");
        let path = library_beside(&exe).expect("the test executable has a directory");
        // SAFETY: the library is the layer's own build, whose initializers
        // have no precondition.
        let library = unsafe { Library::new(&path) }
            .unwrap_or_else(|e| panic!("load {}: {e}", path.display()));
        // SAFETY: the native build's `Direct3DCreate9` has this signature.
        let create9 = *unsafe {
            library.get::<unsafe extern "system" fn(u32) -> *mut c_void>(b"Direct3DCreate9\0")
        }
        .unwrap_or_else(|e| panic!("{} exports no Direct3DCreate9: {e}", path.display()));
        // SAFETY: the native build's `Direct3DCreate9Ex` has this signature.
        let create9_ex = unsafe {
            library.get::<unsafe extern "system" fn(u32, *mut *mut c_void) -> i32>(
                b"Direct3DCreate9Ex\0",
            )
        }
        .map(|symbol| *symbol)
        .ok();
        // SAFETY: the native build's `Direct3DCreate8` has this signature.
        let create8 = unsafe {
            library.get::<unsafe extern "system" fn(u32) -> *mut c_void>(b"Direct3DCreate8\0")
        }
        .map(|symbol| *symbol)
        .ok();
        // SAFETY: the native build's `mtld3d_set_lock_memory_source` has this signature.
        let set_lock_memory_source =
            unsafe { library.get::<SetLockMemorySource>(b"mtld3d_set_lock_memory_source\0") }
                .map(|symbol| *symbol)
                .ok();
        // SAFETY: the native build's `mtld3d_set_max_fps` has this signature.
        let set_max_fps = unsafe { library.get::<SetMaxFps>(b"mtld3d_set_max_fps\0") }
            .map(|symbol| *symbol)
            .ok();
        Self {
            path,
            _library: library,
            create9,
            create9_ex,
            create8,
            set_lock_memory_source,
            set_max_fps,
        }
    }
}
