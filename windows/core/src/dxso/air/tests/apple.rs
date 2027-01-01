//! What Apple's compiler writes for MSL with the same arguments, outputs and calls.
//!
//! Taken from `xcrun metal -std=macos-metal2.4 -mmacosx-version-min=26.0
//! -fpreserve-invariance -ffast-math -O2 -S -emit-llvm`, without the argument
//! names, and with a node another one names written in its place. Attribute
//! sets are in alphabetical order.

use crate::dxso::air::Intrinsic;

/// Intrinsics that are declared and called with the same attributes.
pub struct Class {
    /// Attributes of the declaration.
    pub declared: &'static str,
    /// Attributes of a call.
    pub called: &'static str,
    /// Float operation flags of a call.
    pub flags: &'static str,
    pub members: &'static [(Intrinsic, &'static str)],
}

/// The settings of every module.
pub const SETTINGS: &[&str] = &[
    r#"llvm.module.flags = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 3]}"#,
    r#"llvm.module.flags = !{i32 1, !"wchar_size", i32 4}"#,
    r#"llvm.module.flags = !{i32 7, !"frame-pointer", i32 2}"#,
    r#"llvm.module.flags = !{i32 7, !"air.max_device_buffers", i32 31}"#,
    r#"llvm.module.flags = !{i32 7, !"air.max_constant_buffers", i32 31}"#,
    r#"llvm.module.flags = !{i32 7, !"air.max_threadgroup_buffers", i32 31}"#,
    r#"llvm.module.flags = !{i32 7, !"air.max_textures", i32 128}"#,
    r#"llvm.module.flags = !{i32 7, !"air.max_read_write_textures", i32 8}"#,
    r#"llvm.module.flags = !{i32 7, !"air.max_samplers", i32 16}"#,
    r#"air.compile_options = !{!"air.compile.denorms_disable"}"#,
    r#"air.compile_options = !{!"air.compile.fast_math_disable"}"#,
    r#"air.compile_options = !{!"air.compile.framebuffer_fetch_enable"}"#,
    "air.version = !{i32 2, i32 8, i32 0}",
    r#"air.language_version = !{!"Metal", i32 2, i32 4, i32 0}"#,
];

/// The outputs, then the arguments of a vertex function with all of them.
pub const VERTEX: &[&str] = &[
    r#"!{!"air.position", !"air.invariant", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(9position1Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(9texcoord0Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(9texcoord1Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(9texcoord2Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(9texcoord3Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(9texcoord4Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(9texcoord5Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(9texcoord6Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(9texcoord7Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(9texcoord8Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(9texcoord9Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(10texcoord10Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(10texcoord11Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(10texcoord12Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(10texcoord13Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(10texcoord14Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(10texcoord15Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(6color0Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(6color1Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(3fogDv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(5fog_zf)", !"air.arg_type_name", !"float"}"#,
    r#"!{!"air.point_size", !"air.arg_type_name", !"float"}"#,
    r#"!{!"air.vertex_output", !"generated(7normal0Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.vertex_output", !"generated(13blendweight15Dv4_f)", !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.clip_distance", !"air.clip_distance_array_size", i32 6, !"air.arg_type_name", !"float"}"#,
    r#"!{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float4"}"#,
    r#"!{i32 1, !"air.vertex_input", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 2, !"air.vertex_input", !"air.location_index", i32 2, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 3, !"air.vertex_input", !"air.location_index", i32 3, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 4, !"air.vertex_input", !"air.location_index", i32 4, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 5, !"air.vertex_input", !"air.location_index", i32 5, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 6, !"air.vertex_input", !"air.location_index", i32 6, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 7, !"air.vertex_input", !"air.location_index", i32 7, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 8, !"air.vertex_input", !"air.location_index", i32 8, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 9, !"air.vertex_input", !"air.location_index", i32 9, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 10, !"air.vertex_input", !"air.location_index", i32 10, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 11, !"air.vertex_input", !"air.location_index", i32 11, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 12, !"air.vertex_input", !"air.location_index", i32 12, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 13, !"air.vertex_input", !"air.location_index", i32 13, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 14, !"air.vertex_input", !"air.location_index", i32 14, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 15, !"air.vertex_input", !"air.location_index", i32 15, i32 1, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 16, !"air.buffer", !"air.location_index", i32 30, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 17, !"air.buffer", !"air.buffer_size", i32 20, !"air.location_index", i32 28, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !{i32 0, i32 4, i32 0, !"float", !"x", i32 4, i32 4, i32 0, !"float", !"y", i32 8, i32 4, i32 0, !"float", !"z", i32 12, i32 4, i32 0, !"float", !"w", i32 16, i32 4, i32 0, !"float", !"depth_bias"}, !"air.arg_type_size", i32 20, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"PosFixup", !"air.arg_unused"}"#,
    r#"!{i32 18, !"air.buffer", !"air.buffer_size", i32 192, !"air.location_index", i32 27, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !{i32 0, i32 16, i32 0, !"float4", !"point", i32 16, i32 16, i32 0, !"float4", !"point_scale", i32 32, i32 16, i32 4, !"float4", !"inv_view", i32 96, i32 16, i32 6, !"float4", !"clip"}, !"air.arg_type_size", i32 192, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"VsDraw", !"air.arg_unused"}"#,
    r#"!{i32 19, !"air.buffer", !"air.location_index", i32 29, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"int4", !"air.arg_unused"}"#,
    r#"!{i32 20, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 26, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_unused"}"#,
    r#"!{i32 21, !"air.buffer", !"air.location_index", i32 25, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_unused"}"#,
    r#"!{i32 22, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_unused"}"#,
    r#"!{i32 23, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_unused"}"#,
    r#"!{i32 24, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.sample", !"air.arg_type_name", !"texturecube<float, sample>", !"air.arg_unused"}"#,
    r#"!{i32 25, !"air.sampler", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_unused"}"#,
    r#"!{i32 26, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.sample", !"air.arg_type_name", !"texture3d<float, sample>", !"air.arg_unused"}"#,
    r#"!{i32 27, !"air.sampler", !"air.location_index", i32 2, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_unused"}"#,
    r#"!{i32 28, !"air.texture", !"air.location_index", i32 3, i32 1, !"air.sample", !"air.arg_type_name", !"depth2d<float, sample>", !"air.arg_unused"}"#,
    r#"!{i32 29, !"air.sampler", !"air.location_index", i32 3, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_unused"}"#,
    r#"!{i32 30, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_unused"}"#,
    r#"!{i32 31, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 24, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_unused"}"#,
];

/// The outputs, then the arguments of a pixel function with all of them.
pub const PIXEL: &[&str] = &[
    r#"!{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.render_target", i32 2, i32 0, !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.render_target", i32 3, i32 0, !"air.arg_type_name", !"float4"}"#,
    r#"!{!"air.depth", !"air.depth_qualifier", !"air.any", !"air.arg_type_name", !"float"}"#,
    r#"!{!"air.sample_mask", !"air.arg_type_name", !"uint"}"#,
    r#"!{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 1, !"air.fragment_input", !"generated(9position1Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 2, !"air.fragment_input", !"generated(9texcoord0Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 3, !"air.fragment_input", !"generated(9texcoord1Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 4, !"air.fragment_input", !"generated(9texcoord2Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 5, !"air.fragment_input", !"generated(9texcoord3Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 6, !"air.fragment_input", !"generated(9texcoord4Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 7, !"air.fragment_input", !"generated(9texcoord5Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 8, !"air.fragment_input", !"generated(9texcoord6Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 9, !"air.fragment_input", !"generated(9texcoord7Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 10, !"air.fragment_input", !"generated(9texcoord8Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 11, !"air.fragment_input", !"generated(9texcoord9Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 12, !"air.fragment_input", !"generated(10texcoord10Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 13, !"air.fragment_input", !"generated(10texcoord11Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 14, !"air.fragment_input", !"generated(10texcoord12Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 15, !"air.fragment_input", !"generated(10texcoord13Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 16, !"air.fragment_input", !"generated(10texcoord14Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 17, !"air.fragment_input", !"generated(10texcoord15Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 18, !"air.fragment_input", !"generated(6color0Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4"}"#,
    r#"!{i32 19, !"air.fragment_input", !"generated(6color1Dv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 20, !"air.fragment_input", !"generated(3fogDv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 21, !"air.fragment_input", !"generated(5fog_zf)", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float", !"air.arg_unused"}"#,
    r#"!{i32 22, !"air.fragment_input", !"generated(7normal0Dv4_f)", !"air.interpolation_function", !"air.perspective", !"air.arg_type_name", !"float4"}"#,
    r#"!{i32 23, !"air.fragment_input", !"generated(13blendweight15Dv4_f)", !"air.flat", !"air.arg_type_name", !"float4"}"#,
    r#"!{i32 24, !"air.point_coord", !"air.arg_type_name", !"float2", !"air.arg_unused"}"#,
    r#"!{i32 25, !"air.buffer", !"air.location_index", i32 15, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 26, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 14, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_unused"}"#,
    r#"!{i32 27, !"air.buffer", !"air.location_index", i32 13, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 28, !"air.buffer", !"air.location_index", i32 12, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 29, !"air.buffer", !"air.location_index", i32 9, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_unused"}"#,
    r#"!{i32 30, !"air.buffer", !"air.location_index", i32 7, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_unused"}"#,
    r#"!{i32 31, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 8, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !{i32 0, i32 16, i32 0, !"float4", !"vpos_scale"}, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"PsDraw", !"air.arg_unused"}"#,
    r#"!{i32 32, !"air.buffer", !"air.location_index", i32 11, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"int4", !"air.arg_unused"}"#,
    r#"!{i32 33, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 10, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_unused"}"#,
    r#"!{i32 34, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_unused"}"#,
    r#"!{i32 35, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_unused"}"#,
    r#"!{i32 36, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.sample", !"air.arg_type_name", !"texturecube<float, sample>", !"air.arg_unused"}"#,
    r#"!{i32 37, !"air.sampler", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_unused"}"#,
    r#"!{i32 38, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.sample", !"air.arg_type_name", !"texture3d<float, sample>", !"air.arg_unused"}"#,
    r#"!{i32 39, !"air.sampler", !"air.location_index", i32 2, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_unused"}"#,
    r#"!{i32 40, !"air.texture", !"air.location_index", i32 3, i32 1, !"air.sample", !"air.arg_type_name", !"depth2d<float, sample>", !"air.arg_unused"}"#,
    r#"!{i32 41, !"air.sampler", !"air.location_index", i32 3, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_unused"}"#,
    r#"!{i32 42, !"air.texture", !"air.location_index", i32 15, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_unused"}"#,
    r#"!{i32 43, !"air.sampler", !"air.location_index", i32 15, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_unused"}"#,
    r#"!{i32 44, !"air.front_facing", !"air.arg_type_name", !"bool", !"air.arg_unused"}"#,
    r#"!{i32 45, !"air.sample_mask_in", !"air.arg_type_name", !"uint", !"air.arg_unused"}"#,
];

/// Attributes of a function that computes.
pub const PURE: &str = r#""approx-func-fp-math"="true" "frame-pointer"="all" "invariance-late-contract" "invariance-late-reassoc" "invariance-late-unsafe-fp-math" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" mustprogress nofree nosync nounwind readnone willreturn"#;

/// Attributes of a function that samples a texture.
///
/// The form of most game shaders. Apple adds `argmemonly` to some, a promise
/// a function may leave out.
pub const SAMPLING: &str = r#""approx-func-fp-math"="true" "frame-pointer"="all" "invariance-late-contract" "invariance-late-reassoc" "invariance-late-unsafe-fp-math" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" convergent mustprogress nofree nounwind readonly willreturn"#;

/// Attributes of a function that takes a derivative.
pub const CONVERGENT: &str = r#""approx-func-fp-math"="true" "frame-pointer"="all" "invariance-late-contract" "invariance-late-reassoc" "invariance-late-unsafe-fp-math" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" convergent mustprogress nounwind willreturn"#;

/// Attributes of a function that computes and calls `select`.
pub const PURE_NON_FINITE: &str = r#""approx-func-fp-math"="true" "frame-pointer"="all" "invariance-late-contract" "invariance-late-reassoc" "invariance-late-unsafe-fp-math" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="false" "no-nans-fp-math"="false" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" mustprogress nofree nosync nounwind readnone willreturn"#;

/// Every intrinsic.
pub const CLASSES: &[Class] = &[
    Class {
        declared: "mustprogress nofree nosync nounwind readnone willreturn",
        called: "nounwind readnone willreturn",
        flags: "nnan ninf nsz arcp afn",
        members: &[
            (Intrinsic::Saturate, "float @air.fast_saturate.f32(float)"),
            (Intrinsic::Abs, "float @air.fast_fabs.f32(float)"),
            (Intrinsic::Sqrt, "float @air.fast_sqrt.f32(float)"),
            (
                Intrinsic::ReciprocalSqrt,
                "float @air.fast_rsqrt.f32(float)",
            ),
            (Intrinsic::Exp2, "float @air.fast_exp2.f32(float)"),
            (Intrinsic::PreciseExp, "float @air.exp.f32(float)"),
            (Intrinsic::Fract, "float @air.fast_fract.f32(float)"),
            (Intrinsic::Log2, "float @air.fast_log2.f32(float)"),
            (Intrinsic::Round, "float @air.fast_round.f32(float)"),
            (Intrinsic::RoundEven, "float @air.fast_rint.f32(float)"),
            (Intrinsic::Floor, "float @air.fast_floor.f32(float)"),
            (Intrinsic::Sin, "float @air.fast_sin.f32(float)"),
            (Intrinsic::Cos, "float @air.fast_cos.f32(float)"),
            (Intrinsic::Sign, "float @air.sign.f32(float)"),
            (Intrinsic::Max, "float @air.fast_fmax.f32(float, float)"),
            (Intrinsic::Min, "float @air.fast_fmin.f32(float, float)"),
            (Intrinsic::Pow, "float @air.fast_pow.f32(float, float)"),
            (Intrinsic::Fma, "float @air.fma.f32(float, float, float)"),
            (Intrinsic::Mix, "float @air.mix.f32(float, float, float)"),
            (
                Intrinsic::Clamp,
                "float @air.fast_clamp.f32(float, float, float)",
            ),
            (
                Intrinsic::Dot2,
                "float @air.dot.v2f32(<2 x float>, <2 x float>)",
            ),
            (
                Intrinsic::Dot3,
                "float @air.dot.v3f32(<3 x float>, <3 x float>)",
            ),
            (
                Intrinsic::Dot4,
                "float @air.dot.v4f32(<4 x float>, <4 x float>)",
            ),
            (
                Intrinsic::FloatFromUint,
                "float @air.convert.f.f32.u.i32(i32)",
            ),
            (
                Intrinsic::FloatFromInt,
                "float @air.convert.f.f32.s.i32(i32)",
            ),
        ],
    },
    Class {
        declared: "mustprogress nocallback nofree nosync nounwind readnone speculatable willreturn",
        called: "",
        flags: "nnan ninf nsz arcp afn",
        members: &[(
            Intrinsic::MulAdd,
            "float @llvm.fmuladd.f32(float, float, float)",
        )],
    },
    Class {
        declared: "mustprogress nofree nosync nounwind readnone willreturn",
        called: "nounwind readnone willreturn",
        flags: "",
        members: &[
            (
                Intrinsic::IntFromFloat,
                "i32 @air.convert.s.i32.f.f32(float)",
            ),
            (Intrinsic::ClampInt, "i32 @air.clamp.s.i32(i32, i32, i32)"),
            (Intrinsic::SampleCount, "i32 @air.get_num_samples.i32(i32)"),
            (Intrinsic::Any3, "i1 @air.any.v3i1(<3 x i1>)"),
            (Intrinsic::Any4, "i1 @air.any.v4i1(<4 x i1>)"),
        ],
    },
    Class {
        declared: "convergent mustprogress nounwind willreturn",
        called: "convergent nounwind willreturn",
        flags: "nnan ninf nsz arcp afn",
        members: &[
            (Intrinsic::Dfdx, "float @air.dfdx.f32(float)"),
            (Intrinsic::Dfdy, "float @air.dfdy.f32(float)"),
        ],
    },
    Class {
        declared: "mustprogress nounwind willreturn",
        called: "nounwind willreturn",
        flags: "",
        members: &[(Intrinsic::Discard, "void @air.discard_fragment()")],
    },
    Class {
        declared: "argmemonly convergent mustprogress nofree nounwind readonly willreturn",
        called: "argmemonly convergent nounwind readonly willreturn",
        flags: "",
        members: &[
            (
                Intrinsic::Sample2d,
                "{ <4 x float>, i8 } @air.sample_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, <2 x float>, i1, <2 x i32>, i1, float, float, i32)",
            ),
            (
                Intrinsic::SampleCube,
                "{ <4 x float>, i8 } @air.sample_texture_cube.v4f32(%struct._texture_cube_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, <3 x float>, i1, float, float, i32)",
            ),
            (
                Intrinsic::Sample3d,
                "{ <4 x float>, i8 } @air.sample_texture_3d.v4f32(%struct._texture_3d_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, <3 x float>, i1, <3 x i32>, i1, float, float, i32)",
            ),
            (
                Intrinsic::SampleDepth,
                "{ float, i8 } @air.sample_depth_2d.f32(%struct._depth_2d_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, i32, <2 x float>, i1, <2 x i32>, i1, float, float, i32)",
            ),
            (
                Intrinsic::CompareDepth,
                "{ float, i8 } @air.sample_compare_depth_2d.f32(%struct._depth_2d_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, i32, <2 x float>, float, i1, <2 x i32>, i1, float, float, i32)",
            ),
        ],
    },
    Class {
        declared: "argmemonly mustprogress nofree nounwind readonly willreturn",
        called: "argmemonly nounwind readonly willreturn",
        flags: "",
        members: &[
            (
                Intrinsic::Gradient2d,
                "{ <4 x float>, i8 } @air.sample_texture_2d_grad.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, <2 x float>, <2 x float>, <2 x float>, float, i1, <2 x i32>, i32)",
            ),
            (
                Intrinsic::GradientCube,
                "{ <4 x float>, i8 } @air.sample_texture_cube_grad.v4f32(%struct._texture_cube_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, <3 x float>, <3 x float>, <3 x float>, float, i32)",
            ),
            (
                Intrinsic::Gradient3d,
                "{ <4 x float>, i8 } @air.sample_texture_3d_grad.v4f32(%struct._texture_3d_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, <3 x float>, <3 x float>, <3 x float>, float, i1, <3 x i32>, i32)",
            ),
            (
                Intrinsic::GradientDepth,
                "{ float, i8 } @air.sample_depth_2d_grad.f32(%struct._depth_2d_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, i32, <2 x float>, <2 x float>, <2 x float>, float, i1, <2 x i32>, i32)",
            ),
            (
                Intrinsic::CompareGradientDepth,
                "{ float, i8 } @air.sample_compare_depth_2d_grad.f32(%struct._depth_2d_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, i32, <2 x float>, float, <2 x float>, <2 x float>, float, i1, <2 x i32>, i32)",
            ),
            (
                Intrinsic::Gather2d,
                "{ <4 x float>, i8 } @air.gather_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, <2 x float>, i1, <2 x i32>, i32, i32)",
            ),
            (
                Intrinsic::GatherDepth,
                "{ <4 x float>, i8 } @air.gather_depth_2d.v4f32(%struct._depth_2d_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, i32, <2 x float>, i1, <2 x i32>, i32)",
            ),
            (
                Intrinsic::Width2d,
                "i32 @air.get_width_texture_2d(%struct._texture_2d_t addrspace(1)* nocapture readonly, i32)",
            ),
            (
                Intrinsic::WidthDepth,
                "i32 @air.get_width_depth_2d(%struct._depth_2d_t addrspace(1)* nocapture readonly, i32)",
            ),
            (
                Intrinsic::Height2d,
                "i32 @air.get_height_texture_2d(%struct._texture_2d_t addrspace(1)* nocapture readonly, i32)",
            ),
            (
                Intrinsic::HeightDepth,
                "i32 @air.get_height_depth_2d(%struct._depth_2d_t addrspace(1)* nocapture readonly, i32)",
            ),
        ],
    },
    Class {
        declared: "argmemonly mustprogress nofree nounwind readonly willreturn",
        called: "argmemonly nounwind readonly willreturn",
        flags: "nnan ninf nsz arcp afn",
        members: &[
            (
                Intrinsic::InterpolateCenter,
                "<4 x float> @air.interpolate_center_perspective.v4f32(%struct._interpolant_t addrspace(1)* nocapture readonly)",
            ),
            (
                Intrinsic::InterpolateCentroid,
                "<4 x float> @air.interpolate_centroid_perspective.v4f32(%struct._interpolant_t addrspace(1)* nocapture readonly)",
            ),
        ],
    },
];
