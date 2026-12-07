//! `d3d9.dll` and `d3d8.dll` answer a file-version read with the version Wine's own carry.
//!
//! A program that checks the DirectX version reads it from the file rather
//! than from a loaded module: `GetFileVersionInfoW` and `VerQueryValueW` on
//! `\`, as the DirectX SDK's `GetDXVersion` does, and compares the fixed
//! part's numbers. Under Wine that read maps the builtin of the file's name,
//! so this reads the path the loader reports for the layer's DLL and expects
//! 5.3.1.904 as file and product version, the one `windows/version.rc` gives
//! both DLLs. The Makefile's `D3D_VERSION_GATE` checks the built files; this
//! checks what a program reads through the loader.
//!
//! No shared harness: nothing here needs a device, as in `export_prologues.rs`.

use core::ffi::{CStr, c_char, c_void};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
    fn GetModuleHandleA(name: *const c_char) -> *mut c_void;
    fn GetModuleFileNameW(module: *mut c_void, name: *mut u16, size: u32) -> u32;
}

#[link(name = "version")]
unsafe extern "system" {
    fn GetFileVersionInfoSizeW(name: *const u16, handle: *mut u32) -> u32;
    fn GetFileVersionInfoW(name: *const u16, handle: u32, len: u32, data: *mut c_void) -> i32;
    fn VerQueryValueW(
        block: *const c_void,
        sub_block: *const u16,
        buffer: *mut *mut c_void,
        len: *mut u32,
    ) -> i32;
}

/// `VS_FIXEDFILEINFO::dwSignature`.
const FIXED_FILE_INFO_SIGNATURE: u32 = 0xFEEF_04BD;

/// 5.3.1.904 as `VS_FIXEDFILEINFO` holds it: the high 32 bits (5 and 3) and the low (1 and 904).
const EXPECTED_VERSION: (u32, u32) = (0x0005_0003, 0x0001_0388);

#[test]
fn d3d9_reports_the_file_version_of_wines_d3d9() {
    check_file_version(c"d3d9.dll");
}

/// The layer's `d3d8.dll`, built for i686 alone, reports the same version.
#[cfg(target_arch = "x86")]
#[test]
fn d3d8_reports_the_file_version_of_wines_d3d8() {
    check_file_version(c"d3d8.dll");
}

/// Load `name`, check that it is the layer's, and read its file's version.
fn check_file_version(name: &CStr) {
    // SAFETY: plain kernel32 call with a NUL-terminated name.
    let lib = unsafe { LoadLibraryA(name.as_ptr()) };
    assert!(!lib.is_null(), "LoadLibrary({name:?})");
    // The layer's `d3d9.dll` loads `mtld3d.dll`, and its `d3d8.dll` loads
    // that `d3d9.dll`; Wine's own load neither.
    // SAFETY: plain kernel32 call with a NUL-terminated name.
    let shim = unsafe { GetModuleHandleA(c"mtld3d.dll".as_ptr()) };
    assert!(
        !shim.is_null(),
        "{name:?} loaded, but no mtld3d.dll is: this is not the layer's {name:?}"
    );

    let mut path = vec![0u16; 1024];
    let capacity = u32::try_from(path.len()).expect("the path buffer's length fits a u32");
    // SAFETY: `lib` is a live module handle and `path` holds `capacity` units.
    let len = unsafe { GetModuleFileNameW(lib, path.as_mut_ptr(), capacity) };
    let len = usize::try_from(len).expect("a u32 fits a usize");
    assert!(
        len > 0 && len < path.len(),
        "GetModuleFileNameW({name:?}) returned {len}"
    );
    // The buffer was zeroed and the name is shorter than it, so it ends in a NUL.
    let shown = String::from_utf16_lossy(&path[..len]);

    let (file, product) = file_and_product_version(&path, &shown);
    let dotted =
        |(ms, ls): (u32, u32)| format!("{}.{}.{}.{}", ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF);
    assert_eq!(
        (file, product),
        (EXPECTED_VERSION, EXPECTED_VERSION),
        "{shown} carries file version {} and product version {}",
        dotted(file),
        dotted(product)
    );

    // SAFETY: balancing the LoadLibrary above.
    assert_ne!(unsafe { FreeLibrary(lib) }, 0, "FreeLibrary({name:?})");
}

/// The file and product version of the file at the NUL-terminated `path`, `shown` in messages.
fn file_and_product_version(path: &[u16], shown: &str) -> ((u32, u32), (u32, u32)) {
    let mut ignored = 0u32;
    // SAFETY: `path` is NUL-terminated and `ignored` is a live u32.
    let size = unsafe { GetFileVersionInfoSizeW(path.as_ptr(), &raw mut ignored) };
    assert_ne!(size, 0, "{shown} carries no version resource");
    let mut data = vec![0u8; usize::try_from(size).expect("a u32 fits a usize")];
    // SAFETY: `data` holds the `size` bytes the call may write.
    let ok = unsafe { GetFileVersionInfoW(path.as_ptr(), 0, size, data.as_mut_ptr().cast()) };
    assert_ne!(ok, 0, "GetFileVersionInfoW({shown})");

    let root = [u16::from(b'\\'), 0];
    let mut fixed: *mut c_void = core::ptr::null_mut();
    let mut fixed_len = 0u32;
    // SAFETY: `data` is the block GetFileVersionInfoW filled, `root` is
    // NUL-terminated, and both outputs are live.
    let ok = unsafe {
        VerQueryValueW(
            data.as_ptr().cast(),
            root.as_ptr(),
            &raw mut fixed,
            &raw mut fixed_len,
        )
    };
    assert!(ok != 0 && !fixed.is_null(), "VerQueryValueW({shown}, \\)");
    let words = core::mem::size_of::<[u32; 6]>();
    assert!(
        usize::try_from(fixed_len).is_ok_and(|len| len >= words),
        "{shown}: the fixed part holds {fixed_len} bytes"
    );
    // SAFETY: VerQueryValueW points `fixed` into `data`, which is still alive,
    // at a VS_FIXEDFILEINFO of at least the six words read here.
    let fixed = unsafe { core::ptr::read_unaligned(fixed.cast::<[u32; 6]>()) };
    assert_eq!(
        fixed[0], FIXED_FILE_INFO_SIGNATURE,
        "{shown}: the fixed part's signature"
    );
    ((fixed[2], fixed[3]), (fixed[4], fixed[5]))
}
