//! DXSO (D3D9 shader bytecode) parsing and → MSL translation.
//!
//! Platform-independent pure Rust. The `parser` submodule turns a `&[u32]` of
//! DXSO bytecode into a structured `DxsoProgram`; the MSL emitters
//! (`emit_vs_programmable_named` / `emit_ps_programmable_named` for DXSO and
//! `emit_vs_ff_named` / `emit_ps_ff_named` for fixed-function) each produce a
//! standalone translation unit containing a single entry point of the given
//! name. A render pipeline can mix any VS source with any PS source.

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
    DEFAULT_PS_ENTRY, DEFAULT_VS_ENTRY, EmitError, VariantFlags, VariantKey, VsSamplerKinds,
    bound_sampler_type, declared_ps_samplers, emit_ps_programmable, emit_ps_programmable_named,
    emit_vs_programmable, emit_vs_programmable_named, explicit_lod_samplers,
};
pub use ff::{
    FF_PASSTHROUGH_ATTR_BASE, FF_VS_PALETTE_BASE_ROW, FfPsKey, FfStage, FfStageFlags,
    FfStageResult, FfVsFlags, FfVsKey, MAX_VERTEX_BLEND_MATRIX_INDEX, emit_ps_ff_named,
    emit_vs_ff_named, ff_attr_index_for_semantic, is_bump_env_op, op_reads_arg0, tci_entry,
};
pub use ir::{
    CmpFunc, ConstFile, ConstRegisterViolation, DeclUsage, Declaration, DxsoError, DxsoProgram,
    RegKind, ShaderType, TextureType,
};
pub use link::{LinkInputs, MAX_LINKED_INPUTS, SemanticSet, decl_passthrough_code};
pub use parser::{operand_token_count, parse};
pub use reads::{ProgramReads, SAMPLER_SLOTS};

#[cfg(test)]
mod tests;
