//! AIR that Metal loads and then refuses in a pipeline, for the tests of the fallback.

use mtld3d_core::shader_emit::{Emitted, ShaderCode};

/// The number the wrapper of the bitcode starts with.
const WRAPPER_MAGIC: [u8; 4] = 0x0B17_C0DE_u32.to_le_bytes();

/// The tag of a function's hash, which two bytes of length and [`HASH_BYTES`] follow.
const HASH_TAG: [u8; 4] = *b"HASH";
const HASH_BYTES: usize = 32;

/// `emitted` as AIR that is a library with its function, and no part of any pipeline.
///
/// Metal reads the function list for a library, and that stays whole. For a
/// pipeline it needs the bitcode, which has no valid wrapper any more. Metal
/// itself finds that, before it asks the compiler of a GPU, with the API
/// validation and without it. A mismatch between two stages, or between a
/// stage and the attachments, does not serve: the drivers check those, and
/// that of a virtual Mac does not.
///
/// The hashes change too. Metal finds compiled code by the one in the file,
/// and the body table a library by the other.
pub fn unbuildable(emitted: Emitted) -> Emitted {
    let Emitted {
        code: ShaderCode::Air { mut bytes, hash },
        refusal,
    } = emitted
    else {
        panic!("no AIR");
    };
    let find = |bytes: &[u8], word: [u8; 4]| {
        let place = bytes.windows(word.len()).position(|bytes| bytes == word);
        place.expect("a part of every metallib")
    };
    let wrapper = find(&bytes, WRAPPER_MAGIC);
    bytes[wrapper] = 0;
    let start = find(&bytes, HASH_TAG) + HASH_TAG.len() + 2;
    for byte in &mut bytes[start..start + HASH_BYTES] {
        *byte = !*byte;
    }
    Emitted {
        code: ShaderCode::Air { bytes, hash: !hash },
        refusal,
    }
}
