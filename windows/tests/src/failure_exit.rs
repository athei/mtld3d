//! The panic hook that ends a test process at its first failed assertion.

use std::sync::Once;

/// Exit code a test process ends with once an assertion has failed.
///
/// The value libtest itself exits with after a failed run.
const TEST_FAILURE_EXIT_CODE: u32 = 101;

/// Make a failed assertion end the test process with a failing exit code.
///
/// mtld3d's `d3d9.dll` terminates the process from its `DLL_PROCESS_DETACH`
/// at process exit once a device has been created (it cannot survive
/// snmalloc's thread-local teardown on Wine's 1 MB main-thread stack), so a
/// test binary's exit status is the one that `TerminateProcess` carries.
/// The hook keeps the default hook's report, which names the failing test
/// (libtest runs each test on a thread named after it), and then terminates
/// with libtest's failure code at the first failed assertion, without
/// waiting for libtest to reach the exit of its own. The tests of the suite
/// share the process, so the ones in flight go down with it: the e2e runner
/// marks the named test failed and runs the rest again in a fresh process.
pub fn install_failure_exit_hook() {
    static FAILURE_EXIT_HOOK: Once = Once::new();
    FAILURE_EXIT_HOOK.call_once(|| {
        let default_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            default_hook(info);
            crate::platform::terminate(TEST_FAILURE_EXIT_CODE);
        }));
    });
}
