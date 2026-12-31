//! DXSO (D3D9 shader bytecode) parsing and → MSL translation.
//!
//! Platform-independent pure Rust. The `parser` submodule turns a `&[u32]` of
//! DXSO bytecode into a structured `DxsoProgram`; the MSL emitters
//! (`emit_vs_programmable_with` / `emit_ps_programmable` for DXSO and
//! `emit_vs_ff` / `emit_ps_ff` for fixed-function) each produce a
//! standalone translation unit containing a single entry point, `VS_ENTRY`
//! or `PS_ENTRY`. A render pipeline can mix any VS source with any PS source.

#[cfg(test)]
#[cfg(target_os = "macos")]
#[macro_use]
mod test_device;

pub mod air;
mod emit;
mod ff;
mod ir;
mod link;
mod opcode;
mod parser;
mod reads;

/// `log` target used by every call inside this module.
///
/// Consumed via the `log` crate macros (`warn!(target: LOG_TARGET, …)`) and
/// by `log_once_warn!`. No logger is registered here — mtld3d-core is an rlib
/// statically linked into `d3d9.dll`, which owns the `env_logger` init; tests
/// without a registered logger simply no-op.
pub const LOG_TARGET: &str = "mtld3d::dxso";

pub use emit::{
    EmitError, PS_ENTRY, VS_ENTRY, VariantFlags, VariantKey, VsSamplerKinds, bound_sampler_type,
    declared_ps_samplers, emit_ps_programmable, emit_vs_programmable, emit_vs_programmable_with,
    explicit_lod_samplers,
};
pub use ff::{
    DISABLED_STAGE, FF_PASSTHROUGH_ATTR_BASE, FF_VS_PALETTE_BASE_ROW, FfPsKey, FfStage,
    FfStageFlags, FfStageResult, FfVsFlags, FfVsKey, MAX_BLENDED_MATRICES,
    MAX_VERTEX_BLEND_MATRIX_INDEX, SUPPLIED_FOG, emit_ps_ff, emit_vs_ff,
    ff_attr_index_for_semantic, is_bump_env_op, op_reads_arg0, tci_entry,
};
pub use ir::{
    CmpFunc, ConstFile, ConstRegisterViolation, DeclUsage, Declaration, DxsoError, DxsoProgram,
    RegKind, ShaderType, TextureType,
};
pub use link::{LinkInputs, MAX_LINKED_INPUTS, SemanticSet, decl_passthrough_code};
pub use parser::{operand_token_count, parse};
pub use reads::{ProgramReads, SAMPLER_SLOTS};
