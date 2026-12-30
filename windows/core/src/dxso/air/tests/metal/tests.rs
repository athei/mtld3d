use objc2_foundation::{NSError, NSString};
use objc2_metal::{MTLCommandBufferError, MTLCommandBufferErrorDomain};

use super::is_out_of_memory;

/// A draw is repeated for one error of Metal only.
#[test]
fn only_the_error_about_memory_is_about_memory() {
    // SAFETY: the framework sets the constant before anything can use it.
    let metal = unsafe { MTLCommandBufferErrorDomain };
    let other = NSString::from_str("another domain");
    let is_about_memory = |domain: &NSString, error: MTLCommandBufferError| {
        let code = error.0.try_into().expect("a small number");
        is_out_of_memory(&NSError::new(code, domain))
    };
    assert!(is_about_memory(metal, MTLCommandBufferError::OutOfMemory));
    assert!(!is_about_memory(metal, MTLCommandBufferError::Timeout));
    assert!(!is_about_memory(&other, MTLCommandBufferError::OutOfMemory));
}
