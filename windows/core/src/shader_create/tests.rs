use mtld3d_shared::shader_create::{DeclUsage, ShaderStage, ShaderUsage};

use super::{ShaderCreateError, dump_file_name, parse_shader};
use crate::{
    dxso::{ConstFile, ConstRegisterViolation, ShaderType},
    ids::ProgramId,
};

/// The vertex float constant file of a hardware device.
fn hardware_rows() -> u16 {
    u16::try_from(mtld3d_types::MAX_VERTEX_SHADER_CONST).expect("256 fits u16")
}

/// The vertex float constant file of a software or mixed device.
fn software_rows() -> u16 {
    u16::try_from(mtld3d_types::MAX_SOFTWARE_VERTEX_SHADER_CONST).expect("8192 fits u16")
}

#[test]
fn malformed_and_wrong_stage_are_rejected() {
    assert!(matches!(
        parse_shader(&ShaderStage::Vertex, &[], hardware_rows()),
        Err(ShaderCreateError::Parse(_))
    ));
    assert!(matches!(
        parse_shader(
            &ShaderStage::Vertex,
            &[0xffff_0300, 0x0000_ffff],
            hardware_rows()
        ),
        Err(ShaderCreateError::WrongStage)
    ));
    assert!(matches!(
        parse_shader(
            &ShaderStage::Pixel,
            &[0xfffe_0300, 0x0000_ffff],
            hardware_rows()
        ),
        Err(ShaderCreateError::WrongStage)
    ));
}

#[test]
fn constant_register_boundaries_are_preserved() {
    for (stage, shader_type, header, major, last) in [
        (ShaderStage::Vertex, ShaderType::Vertex, 0xfffe_0200, 2, 255),
        (ShaderStage::Pixel, ShaderType::Pixel, 0xffff_0200, 2, 31),
        (ShaderStage::Pixel, ShaderType::Pixel, 0xffff_0300, 3, 223),
    ] {
        let mut tokens = [
            header,
            0x0200_0001,
            0x800f_0000,
            0xa0e4_0000 | last,
            0x0000_ffff,
        ];
        let shader =
            parse_shader(&stage, &tokens, hardware_rows()).expect("last constant is valid");
        assert_eq!(shader.max_const_used, last + 1);
        tokens[3] += 1;
        let limit = u16::try_from(last + 1).expect("float limits fit u16");
        assert_constant_register_limit(
            &stage,
            &tokens,
            &ConstRegisterViolation {
                file: ConstFile::Float,
                max_index: limit,
                limit,
                shader_type,
                major,
                minor: 0,
            },
        );
    }
}

#[test]
fn a_software_device_takes_vertex_reads_past_c255_and_keeps_the_pixel_limits() {
    // vs_3_0 { mov r0, c290 }: the highest plain read of the issue's bone-palette shaders.
    let vertex = [
        0xfffe_0300,
        0x0200_0001,
        0x800f_0000,
        0xa0e4_0122,
        0x0000_ffff,
    ];
    let shader = parse_shader(&ShaderStage::Vertex, &vertex, software_rows())
        .expect("a software device's file holds c290");
    assert_eq!(shader.max_const_used, 291);
    assert_constant_register_limit(
        &ShaderStage::Vertex,
        &vertex,
        &ConstRegisterViolation {
            file: ConstFile::Float,
            max_index: 290,
            limit: hardware_rows(),
            shader_type: ShaderType::Vertex,
            major: 3,
            minor: 0,
        },
    );
    // ps_3_0 { mov r0, c224 } stays out of range whatever the vertex file is.
    let pixel = [
        0xffff_0300,
        0x0200_0001,
        0x800f_0000,
        0xa0e4_00e0,
        0x0000_ffff,
    ];
    assert!(matches!(
        parse_shader(&ShaderStage::Pixel, &pixel, software_rows()),
        Err(ShaderCreateError::ConstantRegisterLimit { .. })
    ));
}

/// The base of a relative read is no register the shader names, and no row a draw has to bind.
#[test]
fn a_hardware_device_takes_a_relative_base_past_c255() {
    const RELATIVE: u32 = 1 << 13;
    // mov r0, c[a0.x + 1648]; model 1 has no token for the index.
    let read = [
        0x0300_0001,
        0x800f_0000,
        0xa0e4_0670 | RELATIVE,
        0xb000_0000,
    ];
    let m4x4 = [
        0x0400_0014,
        0x800f_0000,
        0x90e4_0000,
        0xa0e4_0670 | RELATIVE,
        0xb000_0000,
    ];
    let named = |index: u32| [0x0200_0001, 0x800f_0001, 0xa0e4_0000 | index];
    let parsed = |header: u32, code: &[&[u32]]| {
        let tokens = [&[header], &code.concat()[..], &[0x0000_ffff]].concat();
        parse_shader(&ShaderStage::Vertex, &tokens, hardware_rows())
    };
    for (header, code) in [
        (0xfffe_0101, &[0x0000_0001, read[1], read[2]][..]),
        (0xfffe_0200, &read[..]),
        (0xfffe_0201, &read[..]),
        (0xfffe_0300, &read[..]),
        (0xfffe_0300, &m4x4[..]),
    ] {
        let shader = parsed(header, &[code]).expect("a base past the file");
        assert!(shader.usage.contains(ShaderUsage::RELATIVE_CONST));
        assert_eq!(shader.max_const_used, 0, "{header:#x}");
        let shader = parsed(header, &[code, &named(255)]).expect("c255 beside it");
        assert_eq!(shader.max_const_used, 256, "{header:#x}");
        let Err(ShaderCreateError::ConstantRegisterLimit { violation, .. }) =
            parsed(header, &[code, &named(256)])
        else {
            panic!("{header:#x}: c256 is past the file");
        };
        assert_eq!(violation.max_index, 256, "{header:#x}");
    }
}

/// D3D9 has no relative constant in a pixel shader, so the limit of its base stays.
#[test]
fn a_pixel_shader_keeps_the_limit_of_a_relative_base() {
    for (base, is_valid) in [(223, true), (224, false)] {
        // ps_3_0: defi i0, 1, 0, 0, 0; loop aL, i0; mov r0, c[aL + base]; endloop
        let tokens = [
            0xffff_0300,
            0x0500_0030,
            0xf00f_0000,
            1,
            0,
            0,
            0,
            0x0200_001b,
            0xf0e4_0800,
            0xf0e4_0000,
            0x0300_0001,
            0x800f_0000,
            0xa0e4_2000 | base,
            0xf000_0800,
            0x0000_001d,
            0x0000_ffff,
        ];
        let shader = parse_shader(&ShaderStage::Pixel, &tokens, hardware_rows());
        assert_eq!(shader.is_ok(), is_valid, "c[aL + {base}]");
    }
}

#[test]
fn a_version_2_1_reject_names_the_2_x_profile() {
    // ps_2_x { mov r0, c32 }: c32 is one past the 32-entry ps_2_x float file.
    let tokens = [
        0xffff_0201,
        0x0200_0001,
        0x800f_0000,
        0xa0e4_0020,
        0x0000_ffff,
    ];
    let Err(ShaderCreateError::ConstantRegisterLimit { violation, .. }) =
        parse_shader(&ShaderStage::Pixel, &tokens, hardware_rows())
    else {
        panic!("c32 overflows the ps_2_x float file");
    };
    assert_eq!(violation.to_string(), "ps_2_x uses c32, limit 32");
}

#[test]
fn the_dump_file_name_carries_the_stage_prefix_and_the_hex_id() {
    let tokens = [0xfffe_0300, 0x0000_ffff];
    let id = ProgramId::from_tokens(&tokens);
    assert_eq!(
        dump_file_name(&ShaderStage::Vertex, id),
        format!("vs_{id:x}.dxso")
    );
    assert_eq!(
        dump_file_name(&ShaderStage::Pixel, id),
        format!("ps_{id:x}.dxso")
    );
}

#[test]
fn pixel_position_zero_is_rejected_but_other_indices_are_valid() {
    let mut tokens = [0xffff_0300, 0x0200_001f, 0, 0x900f_0000, 0x0000_ffff];
    assert!(matches!(
        parse_shader(&ShaderStage::Pixel, &tokens, hardware_rows()),
        Err(ShaderCreateError::InvalidPixelInput)
    ));
    tokens[2] = 1 << 16;
    assert!(parse_shader(&ShaderStage::Pixel, &tokens, hardware_rows()).is_ok());
}

#[test]
fn vertex_metadata_keeps_semantics_in_declaration_order() {
    let tokens = [
        0xfffe_0300,
        0x0200_001f,
        0x0002_0005,
        0x900f_0003,
        0x0200_001f,
        0x0000_0000,
        0x900f_0001,
        0x0000_ffff,
    ];
    let shader =
        parse_shader(&ShaderStage::Vertex, &tokens, hardware_rows()).expect("valid vertex shader");
    assert_eq!(shader.id, ProgramId::from_tokens(&tokens));
    assert_eq!(shader.program.bytecode().as_ref(), tokens);
    assert_eq!(shader.input_semantics.len(), 2);
    assert_eq!(shader.input_semantics[0].usage, DeclUsage::Texcoord);
    assert_eq!(shader.input_semantics[0].usage_index, 2);
    assert_eq!(shader.input_semantics[0].register_index, 3);
    assert_eq!(shader.input_semantics[1].usage, DeclUsage::Position);
    assert!(!shader.usage.contains(ShaderUsage::AUTOMATIC_FOG));
}

#[test]
fn pixel_metadata_preserves_fog_and_output_mask() {
    let mut tokens = [
        0xffff_0200,
        0x0200_0001,
        0x800f_0802,
        0xa0e4_0000,
        0x0000_ffff,
    ];
    let shader =
        parse_shader(&ShaderStage::Pixel, &tokens, hardware_rows()).expect("valid pixel shader");
    assert!(shader.usage.contains(ShaderUsage::AUTOMATIC_FOG));
    assert_eq!(shader.color_out_mask, 4);
    assert!(shader.input_semantics.is_empty());
    tokens[0] = 0xffff_0300;
    assert!(
        !parse_shader(&ShaderStage::Pixel, &tokens, hardware_rows())
            .expect("valid SM3 shader")
            .usage
            .contains(ShaderUsage::AUTOMATIC_FOG)
    );
}

#[test]
fn vertex_constant_usage_flags_are_independent() {
    let tokens = [
        0xfffe_0300,
        0x0300_0001,
        0x800f_0000,
        0xa0e4_2005,
        0xb000_0000,
        0x0200_0001,
        0x800f_0000,
        0xf0e4_0000,
        0x0200_0001,
        0x800f_0000,
        0xe0e4_0803,
        0x0000_ffff,
    ];
    let shader = parse_shader(&ShaderStage::Vertex, &tokens, hardware_rows())
        .expect("valid constant references");
    assert!(shader.usage.contains(ShaderUsage::RELATIVE_CONST));
    assert!(shader.usage.contains(ShaderUsage::INT_CONST));
    assert!(shader.usage.contains(ShaderUsage::BOOL_CONST));
    assert!(!shader.usage.contains(ShaderUsage::BUMP_ENV));
}

#[test]
fn pixel_relative_constant_read_is_reported() {
    // ps_3_0: defi i0, 4, 0, 1, 0; mov r0, c1; loop aL, i0;
    // add r0, r0, c[aL + 2]; endloop; mov oC0, r0
    let tokens = [
        0xffff_0300,
        0x0500_0030,
        0xf00f_0000,
        4,
        0,
        1,
        0,
        0x0200_0001,
        0x800f_0000,
        0xa0e4_0001,
        0x0200_001b,
        0xf0e4_0800,
        0xf0e4_0000,
        0x0400_0002,
        0x800f_0000,
        0x80e4_0000,
        0xa0e4_2002,
        0xf000_0800,
        0x0000_001d,
        0x0200_0001,
        0x800f_0800,
        0x80e4_0000,
        0x0000_ffff,
    ];
    let shader =
        parse_shader(&ShaderStage::Pixel, &tokens, hardware_rows()).expect("valid relative read");
    assert!(shader.usage.contains(ShaderUsage::RELATIVE_CONST));
    assert_eq!(shader.max_const_used, 3);
}

#[test]
fn pixel_integer_and_boolean_files_start_at_ps_2_x() {
    // ps_2_x { defb b0, true; if b0; mov oC0, c0; endif }
    let bool_branch = [
        0xffff_0201,
        0x0200_002f,
        0xe00f_0800,
        1,
        0x0100_0028,
        0xe0e4_0800,
        0x0200_0001,
        0x800f_0800,
        0xa0e4_0000,
        0x0000_002b,
        0x0000_ffff,
    ];
    // ps_2_x { defi i0, 2, 0, 0, 0; mov r0, c0; rep i0; add r0, r0, c1; endrep;
    // mov oC0, r0 }
    let int_loop = [
        0xffff_0201,
        0x0500_0030,
        0xf00f_0000,
        2,
        0,
        0,
        0,
        0x0200_0001,
        0x800f_0000,
        0xa0e4_0000,
        0x0100_0026,
        0xf0e4_0000,
        0x0300_0002,
        0x800f_0000,
        0x80e4_0000,
        0xa0e4_0001,
        0x0000_0027,
        0x0200_0001,
        0x800f_0800,
        0x80e4_0000,
        0x0000_ffff,
    ];
    for (mut tokens, file) in [
        (bool_branch.to_vec(), ConstFile::Bool),
        (int_loop.to_vec(), ConstFile::Int),
    ] {
        assert!(parse_shader(&ShaderStage::Pixel, &tokens, hardware_rows()).is_ok());
        tokens[0] = 0xffff_0200;
        assert_constant_register_limit(
            &ShaderStage::Pixel,
            &tokens,
            &ConstRegisterViolation {
                file,
                max_index: 0,
                limit: 0,
                shader_type: ShaderType::Pixel,
                major: 2,
                minor: 0,
            },
        );
    }
}

/// Asserts `tokens` fail creation with `expected`, naming the program by its token hash.
fn assert_constant_register_limit(
    stage: &ShaderStage,
    tokens: &[u32],
    expected: &ConstRegisterViolation,
) {
    match parse_shader(stage, tokens, hardware_rows()) {
        Err(ShaderCreateError::ConstantRegisterLimit { id, violation }) => {
            assert_eq!(id, ProgramId::from_tokens(tokens));
            assert_eq!(&violation, expected);
        }
        Err(other) => panic!("expected a constant register limit, got {other:?}"),
        Ok(_) => panic!("expected a constant register limit, got a valid shader"),
    }
}
