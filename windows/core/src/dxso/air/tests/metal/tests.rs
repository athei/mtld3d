use objc2_foundation::{NSError, NSString};
use objc2_metal::{MTLCommandBufferError, MTLCommandBufferErrorDomain, MTLDevice};

use super::{super::scene::limits_depth, is_out_of_memory};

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

/// On a Mac's own GPU no point may go unjudged because of its depth.
#[test]
fn only_a_virtual_device_clips_a_depth_it_is_to_limit() {
    let name = test_device!().expect("a Metal device").name().to_string();
    assert!(limits_depth() || name.contains("Paravirtual"), "{name}");
}
