//! The process entry point of the macOS test executables.
//!
//! `build.rs` links every test executable with `-e _mtld3d_tests_entry`, so
//! the process starts in [`mtld3d_tests_entry`] rather than in the C `main`
//! rustc generates. `AppKit` and the main dispatch queue belong to the main
//! thread, and the library hops there synchronously from the threads that
//! call it, so the main thread has to keep serving while the tests block.
//! The entry therefore makes `NSApplication` on the main thread, starts
//! rustc's `main` (std's runtime, then libtest, unchanged) on a thread of its
//! own, and runs the application's event loop, `NSApplication::run`, for the
//! rest of the process, as a host of the library does. That loop dequeues
//! the window server's events, which reach the tracking areas and cursor
//! rects the layer sets, and drains the main queue. When libtest's `main`
//! returns, its thread queues the exit with that status on the main thread
//! and waits; the failure hook of a failed assertion still ends the process
//! at once from the failing thread (`failure_exit.rs`).

use core::ffi::{c_char, c_int};

use objc2::MainThreadMarker;
use objc2_app_kit::{NSApplication, NSApplicationActivationPolicy};

use super::main_thread::exit_on_main;

/// The stack of the thread that runs libtest's `main`, as large as the main thread's would be.
const MAIN_STACK_BYTES: usize = 8 << 20;

unsafe extern "C" {
    /// The C `main` rustc generates for a test executable: std's runtime start, then libtest.
    fn main(argc: c_int, argv: *const *const c_char) -> c_int;
}

/// The process entry point the test executables link with: `AppKit` here, libtest on a thread.
///
/// The application takes the accessory policy, so a test process puts no
/// icon in the Dock and takes no menu bar. Never returns: the process ends
/// on the main thread, from the exit the libtest thread queues there.
///
/// # Safety
///
/// Called once, by the loader, on the main thread, with the argument count
/// and vector the process started with, which live for the whole process.
///
/// # Panics
///
/// Panics when the entry does not run on the main thread, or the libtest
/// thread cannot be started.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mtld3d_tests_entry(count: c_int, arguments: *const *const c_char) -> ! {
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
            exit_on_main(code)
        })
        .expect("the libtest thread can be started");
    app.finishLaunching();
    loop {
        // Returns only when something sends the application `stop:`, which
        // nothing here does; looping keeps the main thread serving anyway.
        app.run();
    }
}
