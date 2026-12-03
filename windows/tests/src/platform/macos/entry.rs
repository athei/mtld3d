//! The process entry point of the macOS test executables.
//!
//! `build.rs` links every test executable with `-e _mtld3d_tests_entry`, so
//! the process starts in [`mtld3d_tests_entry`] rather than in the C `main`
//! rustc generates. `AppKit` and the main dispatch queue belong to the main
//! thread, and the library hops there synchronously from the threads that
//! call it, so the main thread has to keep running its run loop while the
//! tests block. The entry therefore makes `NSApplication` on the main thread,
//! starts rustc's `main` (std's runtime, then libtest, unchanged) on a thread
//! of its own, and runs the main thread's run loop for the rest of the
//! process. That thread ends the process with the status `main` returned.

use core::ffi::{c_char, c_int};

use objc2::MainThreadMarker;
use objc2_app_kit::{NSApplication, NSApplicationActivationPolicy};
use objc2_core_foundation::CFRunLoop;

/// The stack of the thread that runs libtest's `main`, as large as the main thread's would be.
const MAIN_STACK_BYTES: usize = 8 << 20;

unsafe extern "C" {
    /// The C `main` rustc generates for a test executable: std's runtime start, then libtest.
    fn main(argc: c_int, argv: *const *const c_char) -> c_int;
}

/// The process entry point the test executables link with: `AppKit` here, libtest on a thread.
///
/// The application takes the accessory policy, so a test process puts no
/// icon in the Dock and takes no menu bar. Never returns: the libtest thread
/// ends the process.
///
/// # Panics
///
/// Panics when the entry does not run on the main thread, or the libtest
/// thread cannot be started.
#[unsafe(no_mangle)]
pub extern "C" fn mtld3d_tests_entry(count: c_int, arguments: *const *const c_char) -> c_int {
    let mtm = MainThreadMarker::new().expect("the process entry runs on the main thread");
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    // The argument vector lives for the whole process; it crosses to the
    // libtest thread as an address, since a raw pointer is not `Send`.
    let address = arguments.expose_provenance();
    std::thread::Builder::new()
        .stack_size(MAIN_STACK_BYTES)
        .spawn(move || {
            let arguments = core::ptr::with_exposed_provenance::<*const c_char>(address);
            // SAFETY: rustc's `main` for this executable, called once with
            // the argument count and vector the process started with.
            let code = unsafe { main(count, arguments) };
            std::process::exit(code)
        })
        .expect("the libtest thread can be started");
    loop {
        // Returns only when the run loop has nothing left to wait on, which
        // the main queue's port never lets happen; looping keeps the main
        // thread serving whatever is added later.
        CFRunLoop::run();
    }
}
