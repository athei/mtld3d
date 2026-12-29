//! The byte sequence programs find the device's vtable by in the 32-bit `d3d9.dll`.
//!
//! Some game clients and overlays hook device methods without a device of
//! their own: they scan the loaded `d3d9.dll` for the instructions that store
//! the vtable's address into a new device and take the address out of them.
//! Those are `mov dword ptr [esi], imm32` and two `mov [esi + disp32], eax`,
//! which no compiler emits for this crate on its own. The scan reads bytes and
//! runs nothing, so the sequence is constant data here.

use mtld3d_types::IDirect3DDevice9ExVtbl;

use crate::device::DIRECT3D_DEVICE9_VTBL;

/// The three instructions, laid out byte for byte.
#[repr(C, packed)]
struct VtableStore {
    /// `mov dword ptr [esi], imm32`.
    store_vtable: [u8; 2],
    vtable: &'static IDirect3DDevice9ExVtbl,
    /// `mov [esi + disp32], eax`.
    store_first: [u8; 2],
    first_offset: u32,
    /// `mov [esi + disp32], eax`.
    store_second: [u8; 2],
    second_offset: u32,
}

const _: () = assert!(size_of::<VtableStore>() == 18);

static VTABLE_STORE: VtableStore = VtableStore {
    store_vtable: [0xc7, 0x06],
    vtable: &DIRECT3D_DEVICE9_VTBL,
    store_first: [0x89, 0x86],
    first_offset: 0,
    store_second: [0x89, 0x86],
    second_offset: 0,
};

/// Keeps [`VTABLE_STORE`] in the link; `DllMain` calls it on attach.
///
/// Nothing reads the static, so it takes a use the optimiser cannot see
/// through to leave a relocation against it, without which `/opt:ref` drops it.
pub fn keep() {
    core::hint::black_box(&VTABLE_STORE);
}
