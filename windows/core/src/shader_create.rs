//! Synchronous shader validation and metadata extraction.
//!
//! The caller owns failure reporting and HRESULT translation. Successful programs are parsed
//! once and remain owned by the runtime that performed creation.

use mtld3d_shared::shader_create::{ShaderInputSemantic, ShaderStage, ShaderUsage};

use crate::{
    dxso::{
        ConstRegisterViolation, Declaration, DxsoError, DxsoProgram, LinkInputs, RegKind,
        ShaderType, parse,
    },
    ids::ProgramId,
};

/// Validated program and the metadata needed by the API wrapper.
pub struct ParsedShader {
    pub program: DxsoProgram,
    pub id: ProgramId,
    pub max_const_used: u32,
    pub usage: ShaderUsage,
    pub color_out_mask: u8,
    pub input_semantics: Vec<ShaderInputSemantic>,
}

/// Creation failures translated to INVALIDCALL by the API boundary.
#[derive(Debug)]
pub enum ShaderCreateError {
    Parse(DxsoError),
    WrongStage,
    InvalidPixelInput,
    /// A constant register past the shader model's file, in the program `id` names.
    ConstantRegisterLimit {
        id: ProgramId,
        violation: ConstRegisterViolation,
    },
}

/// File name `debug.bytecodeDumpDir` gives a program: `vs_<id>.dxso` or `ps_<id>.dxso`.
///
/// The id is the program's `ProgramId` in lower-case hex, so a log line that
/// names the file names the dump of the same token stream.
#[must_use]
pub fn dump_file_name(stage: &ShaderStage, id: ProgramId) -> String {
    format!("{}_{id:x}.dxso", shader_type(stage).prefix())
}

/// Parse once, validate the requested stage, and extract synchronous API metadata.
///
/// `vertex_float_rows` is the creating device's vertex float constant file:
/// 256 rows on a hardware device, 8192 on a software or mixed one.
///
/// # Panics
///
/// Panics if the parser emits a semantic usage index wider than its four-bit DXSO field.
///
/// # Errors
///
/// Returns the parser error or the first stage-specific validation failure. Pixel input
/// validation precedes constant-register validation, matching the API creation contract.
pub fn parse_shader(
    stage: &ShaderStage,
    tokens: &[u32],
    vertex_float_rows: u16,
) -> Result<ParsedShader, ShaderCreateError> {
    let program = parse(tokens).map_err(ShaderCreateError::Parse)?;
    let expected = shader_type(stage);
    if program.shader_type != expected {
        return Err(ShaderCreateError::WrongStage);
    }
    if expected == ShaderType::Pixel && program.has_invalid_pixel_input_decl() {
        return Err(ShaderCreateError::InvalidPixelInput);
    }
    if let Some(violation) = program.constant_register_violation(vertex_float_rows) {
        return Err(ShaderCreateError::ConstantRegisterLimit {
            id: ProgramId::from_tokens(tokens),
            violation,
        });
    }
    let max_const_used = program.max_const_reg().map_or(0, |m| u32::from(m) + 1);
    let mut usage = ShaderUsage::empty();
    usage.set(ShaderUsage::INT_CONST, program.uses_dynamic_int_constants());
    usage.set(
        ShaderUsage::BOOL_CONST,
        program.uses_dynamic_bool_constants(),
    );
    usage.set(
        ShaderUsage::RELATIVE_CONST,
        program.uses_relative_const_addressing(),
    );
    let mut input_semantics = Vec::new();
    let color_out_mask = match stage {
        ShaderStage::Vertex => {
            for decl in &program.declarations {
                if let Declaration::Semantic {
                    usage,
                    usage_index,
                    reg,
                    ..
                } = decl
                    && reg.kind == RegKind::Input
                {
                    input_semantics.push(ShaderInputSemantic {
                        usage: *usage,
                        usage_index: u8::try_from(*usage_index)
                            .expect("DXSO usage index is a four-bit field"),
                        register_index: reg.index,
                    });
                }
            }
            0
        }
        ShaderStage::Pixel => {
            usage.set(ShaderUsage::AUTOMATIC_FOG, program.major < 3);
            usage.set(ShaderUsage::BUMP_ENV, program.uses_bump_env());
            usage.set(
                ShaderUsage::LINKED_INPUTS,
                !LinkInputs::ps_inputs(&program).is_empty(),
            );
            program.color_out_mask()
        }
    };
    Ok(ParsedShader {
        id: ProgramId::from_tokens(tokens),
        program,
        max_const_used,
        usage,
        color_out_mask,
        input_semantics,
    })
}

/// The DXSO shader type a creation stage accepts.
const fn shader_type(stage: &ShaderStage) -> ShaderType {
    match stage {
        ShaderStage::Vertex => ShaderType::Vertex,
        ShaderStage::Pixel => ShaderType::Pixel,
    }
}

#[cfg(test)]
mod tests;
