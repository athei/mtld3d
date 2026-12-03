//! The factory exports of the `libd3d9.dylib` beside the test executable.
//!
//! The library is opened by path on the first factory call and never closed:
//! a device's threads and the main-queue work it queued run the library's
//! code until the process ends.

use core::ffi::{CStr, c_void};
use std::{
    ffi::CString,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    sync::LazyLock,
};

/// The file name of the native layer, beside the test executable.
pub const LIBRARY: &str = "libd3d9.dylib";

/// `Direct3DCreate9Ex`'s signature.
type Create9Ex = unsafe extern "system" fn(u32, *mut *mut c_void) -> i32;

/// The library beside the running executable and its two factory exports.
///
/// A static because the resource is process-wide: the process loads the
/// library once, every harness of every test thread creates its interfaces
/// through it, and it stays loaded until the process ends.
static FACTORY: LazyLock<Factory> = LazyLock::new(Factory::open);

/// The opened library: its path and the addresses of its factory exports.
struct Factory {
    path: PathBuf,
    create9: unsafe extern "system" fn(u32) -> *mut c_void,
    create9_ex: Option<Create9Ex>,
}

impl Factory {
    /// Open the library beside the running executable and resolve both exports.
    ///
    /// # Panics
    ///
    /// Panics naming the path and `dlerror` when the library does not open,
    /// and when it exports no `Direct3DCreate9`.
    fn open() -> Self {
        let exe = std::env::current_exe().expect("the test executable resolves");
        let path = library_beside(&exe).expect("the test executable has a directory");
        let c_path = CString::new(path.as_os_str().as_bytes()).expect("a path holds no NUL");
        // SAFETY: `c_path` is a NUL-terminated path; the library is the
        // layer's own build, whose initializers have no precondition.
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        assert!(
            !handle.is_null(),
            "dlopen {}: {}",
            path.display(),
            last_dl_error()
        );
        let create9 = symbol(handle, c"Direct3DCreate9")
            .unwrap_or_else(|| panic!("{} exports no Direct3DCreate9", path.display()));
        // SAFETY: the native build's `Direct3DCreate9` has this signature.
        let create9 = unsafe {
            core::mem::transmute::<*mut c_void, unsafe extern "system" fn(u32) -> *mut c_void>(
                create9,
            )
        };
        let create9_ex = symbol(handle, c"Direct3DCreate9Ex").map(|address| {
            // SAFETY: the native build's `Direct3DCreate9Ex` has this signature.
            unsafe { core::mem::transmute::<*mut c_void, Create9Ex>(address) }
        });
        Self {
            path,
            create9,
            create9_ex,
        }
    }
}

/// `Direct3DCreate9(sdk_version)` of the library beside the test executable.
#[must_use]
pub fn direct3d_create9(sdk_version: u32) -> *mut c_void {
    // SAFETY: the export takes any version, answering one it does not
    // support with null.
    unsafe { (FACTORY.create9)(sdk_version) }
}

/// `Direct3DCreate9Ex` of the library beside the test executable; `None` without the export.
#[must_use]
pub fn direct3d_create9_ex() -> Option<Create9Ex> {
    FACTORY.create9_ex
}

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
    let image = Path::new(std::ffi::OsStr::from_bytes(image.to_bytes()));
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

/// The address `handle` exports under `name`, or `None` when it exports none.
fn symbol(handle: *mut c_void, name: &CStr) -> Option<*mut c_void> {
    // SAFETY: `handle` is a library `dlopen` returned and never closed;
    // `name` is NUL-terminated.
    let address = unsafe { libc::dlsym(handle, name.as_ptr()) };
    (!address.is_null()).then_some(address)
}

/// The calling thread's last `dlerror` message, empty when there is none.
fn last_dl_error() -> String {
    // SAFETY: `dlerror` returns the calling thread's last error or null.
    let message = unsafe { libc::dlerror() };
    if message.is_null() {
        return String::new();
    }
    // SAFETY: a non-null `dlerror` result is a NUL-terminated string that
    // stays valid until the thread's next `dl*` call.
    unsafe { CStr::from_ptr(message) }
        .to_string_lossy()
        .into_owned()
}
