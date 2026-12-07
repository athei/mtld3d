//! `d3d9.dll` and `d3d8.dll` answer a file-version read with the version Wine's own carry.
//!
//! A program that checks the DirectX version reads it from the file rather
//! than from a loaded module: `GetFileVersionInfoW` and `VerQueryValueW` on
//! `\`, as the DirectX SDK's `GetDXVersion` does, and compares the fixed
//! part's numbers. Under Wine that read maps the builtin of the file's name,
//! so this reads the path the loader reports for the DLL and expects
//! 5.3.1.904 as file and product version, the one `windows/version.rc` gives
//! both DLLs. Wine's own d3d9 and d3d8 carry the same fixed part, so the
//! test also reads the `ProductName` string, which only the layer's resource
//! sets to `mtld3d`: a read that reached Wine's DLL fails there. The
//! Makefile's `D3D_VERSION_GATE` checks the built files; this checks what a
//! program reads through the loader.
//!
//! No shared harness: nothing here needs a device, as in `export_prologues.rs`.

use core::ffi::{CStr, c_char, c_void};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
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

/// The `ProductName` of the layer's resource; Wine's own d3d9 and d3d8 name Wine there.
const PRODUCT_NAME: &str = "mtld3d";

#[test]
fn d3d9_file_version_is_wines_from_the_layers_resource() {
    check_file_version(c"d3d9.dll");
}

/// The layer's `d3d8.dll`, built for i686 alone, reports the same version.
#[cfg(target_arch = "x86")]
#[test]
fn d3d8_file_version_is_wines_from_the_layers_resource() {
    check_file_version(c"d3d8.dll");
}

/// Load `name` and read the version resource of the file the loader reports for it.
fn check_file_version(name: &CStr) {
    // SAFETY: plain kernel32 call with a NUL-terminated name.
    let lib = unsafe { LoadLibraryA(name.as_ptr()) };
    assert!(!lib.is_null(), "LoadLibrary({name:?})");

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
    let block = version_block(&path, &shown);

    let (file, product) = file_and_product_version(&block, &shown);
    let dotted =
        |(ms, ls): (u32, u32)| format!("{}.{}.{}.{}", ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF);
    assert_eq!(
        (file, product),
        (EXPECTED_VERSION, EXPECTED_VERSION),
        "{shown} carries file version {} and product version {}",
        dotted(file),
        dotted(product)
    );
    assert_eq!(
        product_name(&block, &shown),
        PRODUCT_NAME,
        "{shown}: the version read did not reach the layer's resource"
    );

    // SAFETY: balancing the LoadLibrary above.
    assert_ne!(unsafe { FreeLibrary(lib) }, 0, "FreeLibrary({name:?})");
}

/// The version block `GetFileVersionInfoW` reads from the file at the NUL-terminated `path`.
fn version_block(path: &[u16], shown: &str) -> Vec<u8> {
    let mut ignored = 0u32;
    // SAFETY: `path` is NUL-terminated and `ignored` is a live u32.
    let size = unsafe { GetFileVersionInfoSizeW(path.as_ptr(), &raw mut ignored) };
    assert_ne!(size, 0, "{shown} carries no version resource");
    let mut block = vec![0u8; usize::try_from(size).expect("a u32 fits a usize")];
    // SAFETY: `block` holds the `size` bytes the call may write.
    let ok = unsafe { GetFileVersionInfoW(path.as_ptr(), 0, size, block.as_mut_ptr().cast()) };
    assert_ne!(ok, 0, "GetFileVersionInfoW({shown})");
    block
}

/// The bytes `VerQueryValueW` finds under `sub_block` of `block`.
///
/// The call reports a length that counts bytes for a binary value and
/// UTF-16 units for a string, so the caller passes `unit`, the bytes one unit
/// takes. The value is returned as the part of `block` it covers, the length
/// checked against the end of `block`.
fn query<'a>(block: &'a [u8], sub_block: &str, unit: usize, shown: &str) -> &'a [u8] {
    let key: Vec<u16> = sub_block.encode_utf16().chain([0]).collect();
    let mut value: *mut c_void = core::ptr::null_mut();
    let mut len = 0u32;
    // SAFETY: `block` is the block GetFileVersionInfoW filled, `key` is
    // NUL-terminated, and both outputs are live.
    let ok = unsafe {
        VerQueryValueW(
            block.as_ptr().cast(),
            key.as_ptr(),
            &raw mut value,
            &raw mut len,
        )
    };
    assert!(
        ok != 0 && !value.is_null(),
        "VerQueryValueW({shown}, {sub_block})"
    );
    let offset = value.addr().wrapping_sub(block.as_ptr().addr());
    let bytes = usize::try_from(len).map_or(usize::MAX, |units| units.saturating_mul(unit));
    assert!(
        offset <= block.len() && bytes <= block.len() - offset,
        "{shown}: {sub_block} reported a length of {len} at offset {offset}, past the {} bytes of the block",
        block.len()
    );
    &block[offset..offset + bytes]
}

/// The `n`th little-endian 16-bit word of `bytes`.
fn word(bytes: &[u8], n: usize) -> u16 {
    u16::from_le_bytes([bytes[2 * n], bytes[2 * n + 1]])
}

/// The `n`th little-endian 32-bit word of `bytes`.
fn dword(bytes: &[u8], n: usize) -> u32 {
    u32::from(word(bytes, 2 * n)) | (u32::from(word(bytes, 2 * n + 1)) << 16)
}

/// The file and product version of the fixed part of `block`, `shown` in messages.
fn file_and_product_version(block: &[u8], shown: &str) -> ((u32, u32), (u32, u32)) {
    let fixed = query(block, "\\", 1, shown);
    let fixed_bytes = core::mem::size_of::<[u32; 6]>();
    assert!(
        fixed.len() >= fixed_bytes,
        "{shown}: the fixed part holds {} bytes",
        fixed.len()
    );
    assert_eq!(
        dword(fixed, 0),
        FIXED_FILE_INFO_SIGNATURE,
        "{shown}: the fixed part's signature"
    );
    (
        (dword(fixed, 2), dword(fixed, 3)),
        (dword(fixed, 4), dword(fixed, 5)),
    )
}

/// The `ProductName` string of `block`, from the string table its first translation names.
fn product_name(block: &[u8], shown: &str) -> String {
    let translation = query(block, "\\VarFileInfo\\Translation", 1, shown);
    assert!(
        translation.len() >= 4,
        "{shown}: the translation list holds {} bytes",
        translation.len()
    );
    let table = format!(
        "\\StringFileInfo\\{:04x}{:04x}\\ProductName",
        word(translation, 0),
        word(translation, 1)
    );
    let name = query(block, &table, 2, shown);
    let text: Vec<u16> = (0..name.len() / 2)
        .map(|n| word(name, n))
        .take_while(|&unit| unit != 0)
        .collect();
    String::from_utf16_lossy(&text)
}
