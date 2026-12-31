//! The machine code of a stage, read from the file of a Metal binary archive.
//!
//! The archive is a fat Mach-O with an image per GPU. The image of this GPU
//! holds one more Mach-O per stage in a section, and that one's `__text` is
//! the code.

use std::ops::Range;

/// The first bytes of a 64-bit Mach-O image.
const IMAGE: [u8; 4] = [0xCF, 0xFA, 0xED, 0xFE];
/// The first bytes of a fat file with 64-bit offsets.
const FAT_64: [u8; 4] = [0xCA, 0xFE, 0xBA, 0xBF];
/// The first bytes of a fat file; Metal writes the second for GPU images.
const FAT_32: [[u8; 4]; 2] = [[0xCA, 0xFE, 0xBA, 0xBE], [0xCB, 0xFE, 0xBA, 0xBE]];
/// `LC_SEGMENT_64`.
const SEGMENT: u32 = 0x19;

/// The code of the vertex or the pixel stage of the only pipeline in `file`.
pub fn code(file: &[u8], is_vertex: bool) -> Result<Vec<u8>, String> {
    let stage = if is_vertex { "__vertex" } else { "__fragment" };
    let mut found = None;
    for image in images(file).ok_or("the archive is no fat Mach-O")? {
        if !image.starts_with(&IMAGE) {
            continue;
        }
        let nested = sections(image).ok_or("a damaged GPU image")?;
        for (_, inner) in nested.iter().filter(|(name, _)| name == stage) {
            if !inner.starts_with(&IMAGE) {
                continue;
            }
            let parts = sections(inner).ok_or("a damaged stage")?;
            for (_, text) in parts.iter().filter(|(name, _)| name == "__text") {
                if found.replace(text.to_vec()).is_some() {
                    return Err("the archive has the stage twice".to_owned());
                }
            }
        }
    }
    found.ok_or_else(|| format!("the archive has no {stage} code"))
}

fn images(file: &[u8]) -> Option<Vec<&[u8]>> {
    let magic: [u8; 4] = file.get(..4)?.try_into().ok()?;
    let big = |at: usize| Some(u32::from_be_bytes(file.get(at..at + 4)?.try_into().ok()?));
    let wide = |at: usize| Some(u64::from_be_bytes(file.get(at..at + 8)?.try_into().ok()?));
    let count = usize::try_from(big(4)?).ok()?;
    (0..count)
        .map(|index| {
            let (start, len) = if magic == FAT_64 {
                let at = 8 + index * 32;
                (wide(at + 8)?, wide(at + 16)?)
            } else if FAT_32.contains(&magic) {
                let at = 8 + index * 20;
                (big(at + 8)?.into(), big(at + 12)?.into())
            } else {
                return None;
            };
            file.get(span(start, len)?)
        })
        .collect()
}

/// Every section of an image with its name.
fn sections(image: &[u8]) -> Option<Vec<(String, &[u8])>> {
    let int = |at: usize| Some(u32::from_le_bytes(image.get(at..at + 4)?.try_into().ok()?));
    let wide = |at: usize| Some(u64::from_le_bytes(image.get(at..at + 8)?.try_into().ok()?));
    let mut found = Vec::new();
    let mut command = 32;
    for _ in 0..int(16)? {
        if int(command)? == SEGMENT {
            for index in 0..usize::try_from(int(command + 64)?).ok()? {
                let at = command + 72 + index * 80;
                let name = image.get(at..at + 16)?;
                let name = String::from_utf8_lossy(name);
                let bytes = image.get(span(int(at + 48)?.into(), wide(at + 40)?)?)?;
                found.push((name.trim_end_matches('\0').to_owned(), bytes));
            }
        }
        command += usize::try_from(int(command + 4)?).ok()?;
    }
    Some(found)
}

fn span(start: u64, len: u64) -> Option<Range<usize>> {
    let start = usize::try_from(start).ok()?;
    Some(start..start.checked_add(usize::try_from(len).ok()?)?)
}
