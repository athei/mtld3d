//! The Metal device of the tests.

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLCopyAllDevices, MTLDevice};

/// The system's default Metal device, for a test.
///
/// Every process that calls `MTLCreateSystemDefaultDevice` leaves a Mach port
/// in `WindowServer` that outlives it, and each test is a process. macOS ends
/// `WindowServer`, and with it the login session, at some 300,000 ports. The
/// list of all devices costs no port. The default one of several is neither
/// the low-power nor a removable one.
pub fn test_device() -> Option<Retained<ProtocolObject<dyn MTLDevice>>> {
    let devices = MTLCopyAllDevices();
    let main = devices
        .iter()
        .find(|device| !device.isLowPower() && !device.isRemovable());
    main.or_else(|| devices.firstObject())
}
