//! The 32-bit `d3d9.dll` holds the instructions programs read the device's vtable out of.
//!
//! A game's online client hooks device methods by scanning the loaded
//! `d3d9.dll` for `mov dword ptr [esi], imm32` followed by two
//! `mov [esi + disp32], eax`, and takes the immediate for the address of the
//! device's vtable. The scan here is that one: the first match in the image
//! has to name the vtable a created device carries.

use core::ffi::c_void;

use mtld3d_shared::identity;
use mtld3d_tests::{Harness, os::module_base};

/// The bytes of the three instructions, displacements and immediate included.
const SEQUENCE_LEN: usize = 18;

#[test]
fn the_image_names_the_devices_vtable_in_the_scanned_sequence() {
    let h = Harness::new();
    // SAFETY: a COM object starts with its vtable pointer, and the harness
    // keeps the device alive.
    let device_vtable = unsafe { *h.device().cast::<*const c_void>() };
    let base = module_base(c"d3d9.dll").expect("d3d9.dll is loaded");
    // SAFETY: `base` is the module handle of a loaded image, which the device pins.
    let size = unsafe { identity::image_size(base.addr()) }.expect("the image has headers");
    // SAFETY: the loader maps the whole image readable at `base`.
    let image = unsafe { core::slice::from_raw_parts(base, size) };
    let found = image
        .windows(SEQUENCE_LEN)
        .find(|bytes| {
            bytes[..2] == [0xC7, 0x06]
                && bytes[6..8] == [0x89, 0x86]
                && bytes[12..14] == [0x89, 0x86]
        })
        .expect("the image holds the sequence");
    let named = u32::from_le_bytes([found[2], found[3], found[4], found[5]]);
    assert_eq!(
        named as usize,
        device_vtable.addr(),
        "the address in the sequence is the device's vtable"
    );
}
