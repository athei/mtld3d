//! Finding the import-address-table slot of one import in a mapped PE image.

use core::ptr;

use crate::LOG_TARGET;

/// `IMAGE_DOS_HEADER.e_lfanew`: file offset of the NT headers.
const E_LFANEW_OFFSET: usize = 0x3c;
/// Size of `IMAGE_FILE_HEADER`, which sits between the PE signature and the optional header.
const FILE_HEADER_SIZE: usize = 20;
/// `IMAGE_OPTIONAL_HEADER.Magic` for PE32 and PE32+.
const PE32_MAGIC: u16 = 0x10b;
const PE32PLUS_MAGIC: u16 = 0x20b;
/// Offset of `DataDirectory` inside the optional header, per format.
const PE32_DATA_DIRECTORY_OFFSET: usize = 96;
const PE32PLUS_DATA_DIRECTORY_OFFSET: usize = 112;
/// `IMAGE_DIRECTORY_ENTRY_IMPORT`.
const IMPORT_DIRECTORY: usize = 1;
/// Size of `IMAGE_IMPORT_DESCRIPTOR`.
const IMPORT_DESCRIPTOR_SIZE: usize = 20;
/// Thunk entries with this bit import by ordinal and carry no name.
const ORDINAL_FLAG: usize = 1 << (usize::BITS - 1);

/// A PE image mapped by the loader, addressed by its base.
///
/// The invariant the constructor asserts is that `base` is the base of an
/// image laid out as the loader maps it, so every RVA in its headers
/// resolves inside the mapping; the methods read headers on that basis.
pub struct MappedImage {
    base: *const u8,
}

impl MappedImage {
    /// Wrap the image mapped at `base`.
    ///
    /// # Safety
    ///
    /// `base` must be the base address of a PE image the loader mapped in
    /// this process (an `HMODULE`), or of memory laid out the same way, and
    /// the image must stay mapped for as long as the value is used. The
    /// headers, every RVA of the import directory and every name table entry
    /// have to resolve inside readable memory, and the descriptor list, the
    /// name tables and the strings have to be terminated.
    #[must_use]
    pub const unsafe fn new(base: *const u8) -> Self {
        Self { base }
    }

    /// The import-address-table slot for `func`, if the image imports it.
    ///
    /// `dll` names the exporting module the import must come from; `None`
    /// takes the first import descriptor that carries the name, whichever
    /// module it is.
    #[must_use]
    pub fn import_slot(&self, dll: Option<&[u8]>, func: &[u8]) -> Option<*mut *const ()> {
        if self.read::<[u8; 2]>(0) != *b"MZ" {
            return None;
        }
        let nt = usize::try_from(self.read::<u32>(E_LFANEW_OFFSET)).ok()?;
        if self.read::<[u8; 4]>(nt) != *b"PE\0\0" {
            return None;
        }
        let optional = nt + 4 + FILE_HEADER_SIZE;
        let directory = match self.read::<u16>(optional) {
            PE32_MAGIC => PE32_DATA_DIRECTORY_OFFSET,
            PE32PLUS_MAGIC => PE32PLUS_DATA_DIRECTORY_OFFSET,
            _ => return None,
        };
        let imports =
            usize::try_from(self.read::<u32>(optional + directory + IMPORT_DIRECTORY * 8)).ok()?;
        if imports == 0 {
            return None;
        }
        for i in 0.. {
            let descriptor = imports + i * IMPORT_DESCRIPTOR_SIZE;
            let name_rva = usize::try_from(self.read::<u32>(descriptor + 12)).ok()?;
            if name_rva == 0 {
                return None;
            }
            if dll.is_some_and(|dll| !self.c_string(name_rva).eq_ignore_ascii_case(dll)) {
                continue;
            }
            let names = usize::try_from(self.read::<u32>(descriptor)).ok()?;
            let addresses = usize::try_from(self.read::<u32>(descriptor + 16)).ok()?;
            if addresses == 0 {
                continue;
            }
            // Without a separate name table the address table holds the names
            // only until the loader writes the resolved addresses over them,
            // which it has. A name table at the address table's RVA is that
            // same array, so neither shape can be searched by name.
            if names == 0 || names == addresses {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "import patch: the import descriptor of {} has no name table of its own → \
                     its imports are not redirected",
                    String::from_utf8_lossy(self.c_string(name_rva))
                );
                continue;
            }
            if let Some(slot) = self.named_slot(names, addresses, func) {
                return Some(slot);
            }
        }
        None
    }

    /// The address-table slot of `func` in one descriptor's name table.
    fn named_slot(&self, names: usize, addresses: usize, func: &[u8]) -> Option<*mut *const ()> {
        for j in 0.. {
            let entry = self.read::<usize>(names + j * size_of::<usize>());
            if entry == 0 {
                return None;
            }
            if entry & ORDINAL_FLAG != 0 {
                continue;
            }
            // `IMAGE_IMPORT_BY_NAME`: a u16 hint, then the name.
            if self.c_string(entry + 2) == func {
                // An import-address-table entry is pointer-aligned by the PE
                // layout; the address stays inside the mapping (see `read`)
                // and keeps the image's provenance.
                let slot = addresses + j * size_of::<usize>();
                return Some(ptr::with_exposed_provenance_mut(
                    self.base.expose_provenance() + slot,
                ));
            }
        }
        None
    }

    const fn read<T: Copy>(&self, offset: usize) -> T {
        // SAFETY: every offset read here is a header offset or follows from an
        // import directory RVA or a name table entry, up to the terminator of
        // its list or string, all of which `new`'s caller vouched resolve
        // inside readable memory.
        let at = unsafe { self.base.add(offset) };
        // SAFETY: `at` is inside the mapping (above); `read_unaligned`
        // tolerates the packed header layouts.
        unsafe { at.cast::<T>().read_unaligned() }
    }

    /// The bytes of a NUL-terminated string at `offset`, without the terminator.
    const fn c_string(&self, offset: usize) -> &[u8] {
        let mut len = 0;
        while self.read::<u8>(offset + len) != 0 {
            len += 1;
        }
        // SAFETY: `offset` was just read from inside the mapping (see `read`).
        let start = unsafe { self.base.add(offset) };
        // SAFETY: the bytes `offset..offset + len` were just read one by one
        // inside the mapping, so the slice lies within it and stays mapped
        // for the image's lifetime, which outlives `self`.
        unsafe { core::slice::from_raw_parts(start, len) }
    }
}

#[cfg(test)]
mod tests;
