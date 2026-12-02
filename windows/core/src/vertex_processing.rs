//! The vertex processing mode a `CreateDevice` behaviour-flag word requests.
//!
//! The layer runs every device the same way whatever the mode. It is logged
//! because native D3D9 sizes a vertex shader's constant register files by it,
//! so a shader the layer rejects can only be judged with the mode beside it.

use mtld3d_types::{
    D3DCREATE_HARDWARE_VERTEXPROCESSING, D3DCREATE_MIXED_VERTEXPROCESSING,
    D3DCREATE_SOFTWARE_VERTEXPROCESSING,
};

/// Name of the vertex processing mode `behavior_flags` requests, for the creation log.
///
/// `none` when no mode flag is set, `conflicting` when more than one is.
#[must_use]
pub const fn vertex_processing_name(behavior_flags: u32) -> &'static str {
    const MODE_FLAGS: u32 = D3DCREATE_SOFTWARE_VERTEXPROCESSING
        | D3DCREATE_HARDWARE_VERTEXPROCESSING
        | D3DCREATE_MIXED_VERTEXPROCESSING;
    match behavior_flags & MODE_FLAGS {
        0 => "none",
        D3DCREATE_SOFTWARE_VERTEXPROCESSING => "software",
        D3DCREATE_HARDWARE_VERTEXPROCESSING => "hardware",
        D3DCREATE_MIXED_VERTEXPROCESSING => "mixed",
        _ => "conflicting",
    }
}

#[cfg(test)]
mod tests;
