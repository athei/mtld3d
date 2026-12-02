//! The vertex processing mode a `CreateDevice` behaviour-flag word requests.
//!
//! The GPU processes the vertices of every device. The mode sizes a vertex
//! shader's float constant register file instead: 256 rows on a hardware
//! device, 8192 on a software or mixed one, which `CreateVertexShader`, the
//! float constant calls and `MaxVertexShaderConst` follow.

use mtld3d_types::{
    D3DCREATE_HARDWARE_VERTEXPROCESSING, D3DCREATE_MIXED_VERTEXPROCESSING,
    D3DCREATE_SOFTWARE_VERTEXPROCESSING, MAX_SOFTWARE_VERTEX_SHADER_CONST, MAX_VERTEX_SHADER_CONST,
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

/// Whether a device created with `behavior_flags` can process vertices in software.
///
/// A software and a mixed device both can. Either keeps the software-sized
/// float constant file and accepts every vertex shader that file holds,
/// whichever mode `SetSoftwareVertexProcessing` selects on the mixed one.
#[must_use]
pub const fn can_process_in_software(behavior_flags: u32) -> bool {
    behavior_flags & (D3DCREATE_SOFTWARE_VERTEXPROCESSING | D3DCREATE_MIXED_VERTEXPROCESSING) != 0
}

/// Whether a device created with `behavior_flags` starts out processing vertices in software.
///
/// Only a software device does: a mixed one starts in hardware mode.
#[must_use]
pub const fn starts_in_software(behavior_flags: u32) -> bool {
    behavior_flags & D3DCREATE_SOFTWARE_VERTEXPROCESSING != 0
}

/// Float constant registers a vertex shader addresses on a device made with `behavior_flags`.
#[must_use]
pub const fn vertex_float_rows(behavior_flags: u32) -> u32 {
    if can_process_in_software(behavior_flags) {
        MAX_SOFTWARE_VERTEX_SHADER_CONST
    } else {
        MAX_VERTEX_SHADER_CONST
    }
}

/// Whether a device created with `behavior_flags` accepts `SetSoftwareVertexProcessing(software)`.
///
/// A hardware device cannot switch to software and a software device cannot
/// switch to hardware; a mixed device takes either.
#[must_use]
pub const fn accepts_software_mode(behavior_flags: u32, software: bool) -> bool {
    if software {
        can_process_in_software(behavior_flags)
    } else {
        !starts_in_software(behavior_flags)
    }
}

/// The `D3DCAPS9::MaxVertexShaderConst` a device reports while `software` processing is selected.
#[must_use]
pub const fn max_vertex_shader_const(software: bool) -> u32 {
    if software {
        MAX_SOFTWARE_VERTEX_SHADER_CONST
    } else {
        MAX_VERTEX_SHADER_CONST
    }
}

#[cfg(test)]
mod tests;
