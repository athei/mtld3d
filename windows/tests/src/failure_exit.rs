//! The panic hook that ends a test process at its first failed assertion.

use std::sync::Once;

/// Exit code a test process ends with once an assertion has failed.
///
/// The value libtest itself exits with after a failed run.
const TEST_FAILURE_EXIT_CODE: u32 = 101;

/// Make a failed assertion end the test process with a failing exit code.
///
/// The hook keeps the default hook's report, which names the failing test
/// (libtest runs each test on a thread named after it), and then ends the
/// process with libtest's failure code through `platform::terminate`, at the
/// first failed assertion and without waiting for libtest to reach the exit of
/// its own. That exit is not one a test process can count on carrying the
/// failure: `platform::terminate` says why for each platform. The tests of
/// the suite share the process, so the ones in flight go down with it: the e2e
/// runner marks the named test failed and runs the rest again in a fresh
/// process.
pub fn install_failure_exit_hook() {
    /// Whether the hook is installed.
    ///
    /// A static because the resource is process-wide: a process has one panic
    /// hook, which every harness of every test thread installs through here.
    static FAILURE_EXIT_HOOK: Once = Once::new();
    FAILURE_EXIT_HOOK.call_once(|| {
        let default_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            default_hook(info);
            crate::platform::terminate(TEST_FAILURE_EXIT_CODE);
        }));
    });
}
