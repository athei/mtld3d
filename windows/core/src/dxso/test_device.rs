//! The Metal device of the tests and of the `air_parity` example.

/// The system's default Metal device, `None` without one.
///
/// Every process that calls `MTLCreateSystemDefaultDevice` leaves a Mach port
/// in `WindowServer` that outlives it, and each test is a process. macOS ends
/// `WindowServer`, and with it the login session, at some 300,000 ports. The
/// list of all devices costs no port. The default one of several is neither
/// the low-power nor a removable one.
///
/// This is a macro as the type of a device cannot be named here: `objc2` is no
/// dependency of this crate.
macro_rules! test_device {
    () => {{
        let devices = objc2_metal::MTLCopyAllDevices();
        let main = devices.iter().find(|device| {
            !objc2_metal::MTLDevice::isLowPower(&**device)
                && !objc2_metal::MTLDevice::isRemovable(&**device)
        });
        main.or_else(|| devices.firstObject())
    }};
}
