//! The parts of a module that are the same for every shader, built at compile time.
//!
//! The tables of this file name each type, metadata string, attribute list
//! and intrinsic once; the position in its table is the id the bitcode uses.
//! `const fn`s encode the tables into [`Segment`]s, which `module` copies and
//! continues with the few entries that depend on the shader. The constants
//! and metadata a shader adds come after the fixed ones, so every id here is
//! known at compile time.

use super::bits::{BitWriter, Block, DRAFT_BYTES, Draft, Operand, Packed, Segment, count};

/// How a type is spelled in the type table.
enum Shape {
    Void,
    Float,
    Integer(u64),
    Opaque(&'static str),
    Pointer(Ty, u64),
    Vector(u64, Ty),
    Array(u64, Ty),
    /// A literal struct with the padding its members ask for.
    Struct(&'static [Ty]),
    Named(&'static str, &'static [Ty]),
    /// A result and its parameters.
    Function(Ty, &'static [Ty]),
}

/// Declares [`Ty`] and the shape of each of its members.
macro_rules! types {
    ($($name:ident = $shape:expr;)+) => {
        /// A type of the module: its id in the type table.
        ///
        /// The members past the last function type have no fixed shape. They
        /// are the clip distance array, the entry function's result struct,
        /// its type and a pointer to it, which each module spells itself.
        // Copy: a one-byte id read out of instruction records and tables.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u8)]
        pub enum Ty {
            $($name,)+
            ClipDistances,
            Outputs,
            Entry,
            EntryPtr,
        }

        const SHAPES: &[Shape] = &[$($shape,)+];
    };
}

types! {
    F32 = Shape::Float;
    V2F32 = Shape::Vector(2, Ty::F32);
    V3F32 = Shape::Vector(3, Ty::F32);
    V4F32 = Shape::Vector(4, Ty::F32);
    I1 = Shape::Integer(1);
    I8 = Shape::Integer(8);
    I32 = Shape::Integer(32);
    I64 = Shape::Integer(64);
    V2I32 = Shape::Vector(2, Ty::I32);
    V3I32 = Shape::Vector(3, Ty::I32);
    V4I32 = Shape::Vector(4, Ty::I32);
    V3I1 = Shape::Vector(3, Ty::I1);
    V4I1 = Shape::Vector(4, Ty::I1);
    Void = Shape::Void;
    F32Ptr = Shape::Pointer(Ty::F32, 2);
    V2F32Ptr = Shape::Pointer(Ty::V2F32, 2);
    V4F32Ptr = Shape::Pointer(Ty::V4F32, 2);
    I32Ptr = Shape::Pointer(Ty::I32, 2);
    V4I32Ptr = Shape::Pointer(Ty::V4I32, 2);
    Texture2dObject = Shape::Opaque("struct._texture_2d_t");
    TextureCubeObject = Shape::Opaque("struct._texture_cube_t");
    Texture3dObject = Shape::Opaque("struct._texture_3d_t");
    Depth2dObject = Shape::Opaque("struct._depth_2d_t");
    SamplerObject = Shape::Opaque("struct._sampler_t");
    InterpolantObject = Shape::Opaque("struct._interpolant_t");
    Texture2d = Shape::Pointer(Ty::Texture2dObject, 1);
    TextureCube = Shape::Pointer(Ty::TextureCubeObject, 1);
    Texture3d = Shape::Pointer(Ty::Texture3dObject, 1);
    Depth2d = Shape::Pointer(Ty::Depth2dObject, 1);
    Sampler = Shape::Pointer(Ty::SamplerObject, 2);
    Interpolant = Shape::Pointer(Ty::InterpolantObject, 1);
    PosFixup = Shape::Named("struct.PosFixup", &[Ty::F32, Ty::F32, Ty::F32, Ty::F32, Ty::F32]);
    PosFixupPtr = Shape::Pointer(Ty::PosFixup, 2);
    ViewRows = Shape::Array(4, Ty::V4F32);
    ClipRows = Shape::Array(6, Ty::V4F32);
    VsDraw = Shape::Named("struct.VsDraw", &[Ty::V4F32, Ty::V4F32, Ty::ViewRows, Ty::ClipRows]);
    VsDrawPtr = Shape::Pointer(Ty::VsDraw, 2);
    PsDraw = Shape::Named("struct.PsDraw", &[Ty::V4F32]);
    PsDrawPtr = Shape::Pointer(Ty::PsDraw, 2);
    SdkVersion = Shape::Array(2, Ty::I32);
    SampledColor = Shape::Struct(&[Ty::V4F32, Ty::I8]);
    SampledDepth = Shape::Struct(&[Ty::F32, Ty::I8]);
    UnaryFn = Shape::Function(Ty::F32, &[Ty::F32]);
    BinaryFn = Shape::Function(Ty::F32, &[Ty::F32, Ty::F32]);
    TernaryFn = Shape::Function(Ty::F32, &[Ty::F32, Ty::F32, Ty::F32]);
    Dot2Fn = Shape::Function(Ty::F32, &[Ty::V2F32, Ty::V2F32]);
    Dot3Fn = Shape::Function(Ty::F32, &[Ty::V3F32, Ty::V3F32]);
    Dot4Fn = Shape::Function(Ty::F32, &[Ty::V4F32, Ty::V4F32]);
    FromIntFn = Shape::Function(Ty::F32, &[Ty::I32]);
    ToIntFn = Shape::Function(Ty::I32, &[Ty::F32]);
    ClampIntFn = Shape::Function(Ty::I32, &[Ty::I32, Ty::I32, Ty::I32]);
    Any3Fn = Shape::Function(Ty::I1, &[Ty::V3I1]);
    Any4Fn = Shape::Function(Ty::I1, &[Ty::V4I1]);
    DiscardFn = Shape::Function(Ty::Void, &[]);
    Sample2dFn = Shape::Function(Ty::SampledColor, &[Ty::Texture2d, Ty::Sampler, Ty::V2F32, Ty::I1, Ty::V2I32, Ty::I1, Ty::F32, Ty::F32, Ty::I32]);
    Gradient2dFn = Shape::Function(Ty::SampledColor, &[Ty::Texture2d, Ty::Sampler, Ty::V2F32, Ty::V2F32, Ty::V2F32, Ty::F32, Ty::I1, Ty::V2I32, Ty::I32]);
    Gather2dFn = Shape::Function(Ty::SampledColor, &[Ty::Texture2d, Ty::Sampler, Ty::V2F32, Ty::I1, Ty::V2I32, Ty::I32, Ty::I32]);
    SampleCubeFn = Shape::Function(Ty::SampledColor, &[Ty::TextureCube, Ty::Sampler, Ty::V3F32, Ty::I1, Ty::F32, Ty::F32, Ty::I32]);
    GradientCubeFn = Shape::Function(Ty::SampledColor, &[Ty::TextureCube, Ty::Sampler, Ty::V3F32, Ty::V3F32, Ty::V3F32, Ty::F32, Ty::I32]);
    Sample3dFn = Shape::Function(Ty::SampledColor, &[Ty::Texture3d, Ty::Sampler, Ty::V3F32, Ty::I1, Ty::V3I32, Ty::I1, Ty::F32, Ty::F32, Ty::I32]);
    Gradient3dFn = Shape::Function(Ty::SampledColor, &[Ty::Texture3d, Ty::Sampler, Ty::V3F32, Ty::V3F32, Ty::V3F32, Ty::F32, Ty::I1, Ty::V3I32, Ty::I32]);
    SampleDepthFn = Shape::Function(Ty::SampledDepth, &[Ty::Depth2d, Ty::Sampler, Ty::I32, Ty::V2F32, Ty::I1, Ty::V2I32, Ty::I1, Ty::F32, Ty::F32, Ty::I32]);
    GradientDepthFn = Shape::Function(Ty::SampledDepth, &[Ty::Depth2d, Ty::Sampler, Ty::I32, Ty::V2F32, Ty::V2F32, Ty::V2F32, Ty::F32, Ty::I1, Ty::V2I32, Ty::I32]);
    CompareDepthFn = Shape::Function(Ty::SampledDepth, &[Ty::Depth2d, Ty::Sampler, Ty::I32, Ty::V2F32, Ty::F32, Ty::I1, Ty::V2I32, Ty::I1, Ty::F32, Ty::F32, Ty::I32]);
    CompareGradientDepthFn = Shape::Function(Ty::SampledDepth, &[Ty::Depth2d, Ty::Sampler, Ty::I32, Ty::V2F32, Ty::F32, Ty::V2F32, Ty::V2F32, Ty::F32, Ty::I1, Ty::V2I32, Ty::I32]);
    GatherDepthFn = Shape::Function(Ty::SampledColor, &[Ty::Depth2d, Ty::Sampler, Ty::I32, Ty::V2F32, Ty::I1, Ty::V2I32, Ty::I32]);
    Size2dFn = Shape::Function(Ty::I32, &[Ty::Texture2d, Ty::I32]);
    SizeDepthFn = Shape::Function(Ty::I32, &[Ty::Depth2d, Ty::I32]);
    InterpolateFn = Shape::Function(Ty::V4F32, &[Ty::Interpolant]);
    SampleCountFn = Shape::Function(Ty::I32, &[Ty::I32]);
}

/// Declares [`Text`] and the string of each of its members.
macro_rules! texts {
    ($($name:ident = $text:literal;)+) => {
        /// A string of the module's metadata: its metadata id.
        // Copy: a one-byte id named in constant tables and tag lists.
        #[derive(Clone, Copy)]
        #[repr(u8)]
        pub enum Text {
            $($name,)+
        }

        const TEXTS: &[&str] = &[$($text,)+];
    };
}

texts! {
    ArgTypeName = "air.arg_type_name";
    Float4 = "float4";
    Float2 = "float2";
    Float = "float";
    Int4 = "int4";
    Uint = "uint";
    Bool = "bool";
    ArgUnused = "air.arg_unused";
    Position = "air.position";
    Invariant = "air.invariant";
    VertexInput = "air.vertex_input";
    VertexOutput = "air.vertex_output";
    FragmentInput = "air.fragment_input";
    Center = "air.center";
    InterpolationFunction = "air.interpolation_function";
    Perspective = "air.perspective";
    NoPerspective = "air.no_perspective";
    Flat = "air.flat";
    PointSize = "air.point_size";
    PointCoord = "air.point_coord";
    FrontFacing = "air.front_facing";
    VertexId = "air.vertex_id";
    ClipDistance = "air.clip_distance";
    ClipDistanceArraySize = "air.clip_distance_array_size";
    RenderTarget = "air.render_target";
    Depth = "air.depth";
    DepthQualifier = "air.depth_qualifier";
    Any = "air.any";
    SampleMask = "air.sample_mask";
    SampleMaskIn = "air.sample_mask_in";
    Buffer = "air.buffer";
    BufferSize = "air.buffer_size";
    LocationIndex = "air.location_index";
    Read = "air.read";
    AddressSpace = "air.address_space";
    StructTypeInfo = "air.struct_type_info";
    ArgTypeSize = "air.arg_type_size";
    ArgTypeAlignSize = "air.arg_type_align_size";
    Texture = "air.texture";
    Sample = "air.sample";
    Sampler = "air.sampler";
    SamplerType = "sampler";
    Texture2dType = "texture2d<float, sample>";
    TextureCubeType = "texturecube<float, sample>";
    Texture3dType = "texture3d<float, sample>";
    Depth2dType = "depth2d<float, sample>";
    Position1 = "generated(9position1Dv4_f)";
    Texcoord0 = "generated(9texcoord0Dv4_f)";
    Texcoord1 = "generated(9texcoord1Dv4_f)";
    Texcoord2 = "generated(9texcoord2Dv4_f)";
    Texcoord3 = "generated(9texcoord3Dv4_f)";
    Texcoord4 = "generated(9texcoord4Dv4_f)";
    Texcoord5 = "generated(9texcoord5Dv4_f)";
    Texcoord6 = "generated(9texcoord6Dv4_f)";
    Texcoord7 = "generated(9texcoord7Dv4_f)";
    Texcoord8 = "generated(9texcoord8Dv4_f)";
    Texcoord9 = "generated(9texcoord9Dv4_f)";
    Texcoord10 = "generated(10texcoord10Dv4_f)";
    Texcoord11 = "generated(10texcoord11Dv4_f)";
    Texcoord12 = "generated(10texcoord12Dv4_f)";
    Texcoord13 = "generated(10texcoord13Dv4_f)";
    Texcoord14 = "generated(10texcoord14Dv4_f)";
    Texcoord15 = "generated(10texcoord15Dv4_f)";
    Color0 = "generated(6color0Dv4_f)";
    Color1 = "generated(6color1Dv4_f)";
    Fog = "generated(3fogDv4_f)";
    FogZ = "generated(5fog_zf)";
    MemberX = "x";
    MemberY = "y";
    MemberZ = "z";
    MemberW = "w";
    MemberDepthBias = "depth_bias";
    MemberPoint = "point";
    MemberPointScale = "point_scale";
    MemberInvView = "inv_view";
    MemberClip = "clip";
    MemberVposScale = "vpos_scale";
    PosFixupType = "PosFixup";
    VsDrawType = "VsDraw";
    PsDrawType = "PsDraw";
    SdkVersion = "SDK Version";
    WcharSize = "wchar_size";
    FramePointer = "frame-pointer";
    MaxDeviceBuffers = "air.max_device_buffers";
    MaxConstantBuffers = "air.max_constant_buffers";
    MaxThreadgroupBuffers = "air.max_threadgroup_buffers";
    MaxTextures = "air.max_textures";
    MaxReadWriteTextures = "air.max_read_write_textures";
    MaxSamplers = "air.max_samplers";
    DenormsDisable = "air.compile.denorms_disable";
    FastMathDisable = "air.compile.fast_math_disable";
    FramebufferFetchEnable = "air.compile.framebuffer_fetch_enable";
    Metal = "Metal";
}

/// What an intrinsic does, which decides the attributes of its declaration and calls.
enum Class {
    /// Reads nothing but its operands.
    Pure,
    /// `a * b + c`, fused or not as the target prefers.
    MulAdd,
    /// Reads neighbouring fragments.
    Derivative,
    /// Ends the fragment.
    Discard,
    /// Samples with derivatives the hardware takes.
    Sample,
    /// Samples with everything given.
    Query,
    /// Reads the size of a texture, or an input at a place of the pixel.
    Read,
}

/// Declares [`Intrinsic`] with the name, function type and class of each member.
macro_rules! intrinsics {
    ($($name:ident = $text:literal, $ty:ident, $class:ident;)+) => {
        /// A function of the AIR library that code can call.
        ///
        /// The members from `Sample2d` on read a texture or an input.
        // Copy: a one-byte id stored in instruction records.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u8)]
        pub enum Intrinsic {
            $($name,)+
        }

        impl Intrinsic {
            /// Every intrinsic, in id order.
            pub const ALL: &[Self] = &[$(Self::$name,)+];
        }

        const INTRINSIC_NAMES: &[(&str, Ty, Class)] = &[$(($text, Ty::$ty, Class::$class),)+];
    };
}

intrinsics! {
    Saturate = "air.fast_saturate.f32", UnaryFn, Pure;
    Abs = "air.fast_fabs.f32", UnaryFn, Pure;
    Sqrt = "air.fast_sqrt.f32", UnaryFn, Pure;
    ReciprocalSqrt = "air.fast_rsqrt.f32", UnaryFn, Pure;
    Exp2 = "air.fast_exp2.f32", UnaryFn, Pure;
    PreciseExp = "air.exp.f32", UnaryFn, Pure;
    Fract = "air.fast_fract.f32", UnaryFn, Pure;
    Log2 = "air.fast_log2.f32", UnaryFn, Pure;
    Round = "air.fast_round.f32", UnaryFn, Pure;
    RoundEven = "air.fast_rint.f32", UnaryFn, Pure;
    Floor = "air.fast_floor.f32", UnaryFn, Pure;
    Sin = "air.fast_sin.f32", UnaryFn, Pure;
    Cos = "air.fast_cos.f32", UnaryFn, Pure;
    Sign = "air.sign.f32", UnaryFn, Pure;
    Max = "air.fast_fmax.f32", BinaryFn, Pure;
    Min = "air.fast_fmin.f32", BinaryFn, Pure;
    Pow = "air.fast_pow.f32", BinaryFn, Pure;
    Fma = "air.fma.f32", TernaryFn, Pure;
    Mix = "air.mix.f32", TernaryFn, Pure;
    Clamp = "air.fast_clamp.f32", TernaryFn, Pure;
    MulAdd = "llvm.fmuladd.f32", TernaryFn, MulAdd;
    Dot2 = "air.dot.v2f32", Dot2Fn, Pure;
    Dot3 = "air.dot.v3f32", Dot3Fn, Pure;
    Dot4 = "air.dot.v4f32", Dot4Fn, Pure;
    FloatFromUint = "air.convert.f.f32.u.i32", FromIntFn, Pure;
    FloatFromInt = "air.convert.f.f32.s.i32", FromIntFn, Pure;
    IntFromFloat = "air.convert.s.i32.f.f32", ToIntFn, Pure;
    ClampInt = "air.clamp.s.i32", ClampIntFn, Pure;
    SampleCount = "air.get_num_samples.i32", SampleCountFn, Pure;
    Any3 = "air.any.v3i1", Any3Fn, Pure;
    Any4 = "air.any.v4i1", Any4Fn, Pure;
    Dfdx = "air.dfdx.f32", UnaryFn, Derivative;
    Dfdy = "air.dfdy.f32", UnaryFn, Derivative;
    Discard = "air.discard_fragment", DiscardFn, Discard;
    Sample2d = "air.sample_texture_2d.v4f32", Sample2dFn, Sample;
    Gradient2d = "air.sample_texture_2d_grad.v4f32", Gradient2dFn, Query;
    SampleCube = "air.sample_texture_cube.v4f32", SampleCubeFn, Sample;
    GradientCube = "air.sample_texture_cube_grad.v4f32", GradientCubeFn, Query;
    Sample3d = "air.sample_texture_3d.v4f32", Sample3dFn, Sample;
    Gradient3d = "air.sample_texture_3d_grad.v4f32", Gradient3dFn, Query;
    SampleDepth = "air.sample_depth_2d.f32", SampleDepthFn, Sample;
    GradientDepth = "air.sample_depth_2d_grad.f32", GradientDepthFn, Query;
    CompareDepth = "air.sample_compare_depth_2d.f32", CompareDepthFn, Sample;
    CompareGradientDepth = "air.sample_compare_depth_2d_grad.f32", CompareGradientDepthFn, Query;
    Gather2d = "air.gather_texture_2d.v4f32", Gather2dFn, Query;
    GatherDepth = "air.gather_depth_2d.v4f32", GatherDepthFn, Query;
    Width2d = "air.get_width_texture_2d", Size2dFn, Read;
    WidthDepth = "air.get_width_depth_2d", SizeDepthFn, Read;
    Height2d = "air.get_height_texture_2d", Size2dFn, Read;
    HeightDepth = "air.get_height_depth_2d", SizeDepthFn, Read;
    InterpolateCenter = "air.interpolate_center_perspective.v4f32", InterpolateFn, Read;
    InterpolateCentroid = "air.interpolate_centroid_perspective.v4f32", InterpolateFn, Read;
}

/// What the encoder needs to declare and call an intrinsic.
pub struct IntrinsicInfo {
    /// The function record.
    pub declaration: Packed,
    /// The start of a call, up to the callee.
    pub call: Packed,
    /// The type of the result.
    pub result: Ty,
}

/// One operand of a metadata node in a constant table.
pub enum Tag {
    /// A string.
    Text(Text),
    /// An `i32` the fixed constants hold.
    Int(u32),
    /// One of the nodes of [`NODES`], by position.
    Node(u32),
    /// The `[2 x i32]` naming the SDK version.
    SdkVersion,
}

/// Position of the `PosFixup` layout in [`NODES`].
pub const POS_FIXUP_LAYOUT: u32 = 0;
/// Position of the `VsDraw` layout in [`NODES`].
pub const VS_DRAW_LAYOUT: u32 = 1;
/// Position of the `PsDraw` layout in [`NODES`].
pub const PS_DRAW_LAYOUT: u32 = 2;

/// The nodes every module holds: buffer struct layouts, then the module's settings.
const NODES: &[&[Tag]] = &[
    &[
        Tag::Int(0),
        Tag::Int(4),
        Tag::Int(0),
        Tag::Text(Text::Float),
        Tag::Text(Text::MemberX),
        Tag::Int(4),
        Tag::Int(4),
        Tag::Int(0),
        Tag::Text(Text::Float),
        Tag::Text(Text::MemberY),
        Tag::Int(8),
        Tag::Int(4),
        Tag::Int(0),
        Tag::Text(Text::Float),
        Tag::Text(Text::MemberZ),
        Tag::Int(12),
        Tag::Int(4),
        Tag::Int(0),
        Tag::Text(Text::Float),
        Tag::Text(Text::MemberW),
        Tag::Int(16),
        Tag::Int(4),
        Tag::Int(0),
        Tag::Text(Text::Float),
        Tag::Text(Text::MemberDepthBias),
    ],
    &[
        Tag::Int(0),
        Tag::Int(16),
        Tag::Int(0),
        Tag::Text(Text::Float4),
        Tag::Text(Text::MemberPoint),
        Tag::Int(16),
        Tag::Int(16),
        Tag::Int(0),
        Tag::Text(Text::Float4),
        Tag::Text(Text::MemberPointScale),
        Tag::Int(32),
        Tag::Int(16),
        Tag::Int(4),
        Tag::Text(Text::Float4),
        Tag::Text(Text::MemberInvView),
        Tag::Int(96),
        Tag::Int(16),
        Tag::Int(6),
        Tag::Text(Text::Float4),
        Tag::Text(Text::MemberClip),
    ],
    &[
        Tag::Int(0),
        Tag::Int(16),
        Tag::Int(0),
        Tag::Text(Text::Float4),
        Tag::Text(Text::MemberVposScale),
    ],
    &[Tag::Int(2), Tag::Text(Text::SdkVersion), Tag::SdkVersion],
    &[Tag::Int(1), Tag::Text(Text::WcharSize), Tag::Int(4)],
    &[Tag::Int(7), Tag::Text(Text::FramePointer), Tag::Int(2)],
    &[Tag::Int(7), Tag::Text(Text::MaxDeviceBuffers), Tag::Int(31)],
    &[
        Tag::Int(7),
        Tag::Text(Text::MaxConstantBuffers),
        Tag::Int(31),
    ],
    &[
        Tag::Int(7),
        Tag::Text(Text::MaxThreadgroupBuffers),
        Tag::Int(31),
    ],
    &[Tag::Int(7), Tag::Text(Text::MaxTextures), Tag::Int(128)],
    &[
        Tag::Int(7),
        Tag::Text(Text::MaxReadWriteTextures),
        Tag::Int(8),
    ],
    &[Tag::Int(7), Tag::Text(Text::MaxSamplers), Tag::Int(16)],
    &[Tag::Text(Text::DenormsDisable)],
    &[Tag::Text(Text::FastMathDisable)],
    &[Tag::Text(Text::FramebufferFetchEnable)],
    &[Tag::Int(2), Tag::Int(8), Tag::Int(0)],
    &[
        Tag::Text(Text::Metal),
        Tag::Int(2),
        Tag::Int(4),
        Tag::Int(0),
    ],
];

/// The named lists over [`NODES`]: a name, the first node and the count.
const NAMED_NODES: &[(&str, u32, usize)] = &[
    ("llvm.module.flags", 3, 9),
    ("air.compile_options", 12, 3),
    ("air.version", 15, 1),
    ("air.language_version", 16, 1),
];

/// The `i32` constants above the dense run from zero, in id order from 1.
const LARGE_INTS: [u32; 3] = [96, 128, 192];
/// The largest value of the dense run of `i32` constants every module holds.
pub const MAX_FIXED_INT: u32 = 32;
/// Module-level constant values: the SDK version, [`LARGE_INTS`] and the dense run.
pub const FIXED_CONSTANTS: u32 = 1 + 3 + MAX_FIXED_INT + 1;
/// Metadata ids the fixed part takes: strings, constants, then [`NODES`].
pub const FIXED_METADATA: u32 = count(TEXTS.len()) + FIXED_CONSTANTS + count(NODES.len());

/// Module block: id, abbreviation width, and the record codes used from it.
const MODULE_BLOCK_ID: u64 = 8;
const MODULE_VERSION: u64 = 1;
const MODULE_TRIPLE: u64 = 2;
const MODULE_DATALAYOUT: u64 = 3;
const MODULE_FUNCTION: u64 = 8;
/// Id of the attribute group block.
const PARAMATTR_GROUP_BLOCK: u64 = 10;
/// Id of the attribute list block.
pub const PARAMATTR_BLOCK: u64 = 9;
/// Id of the constants block, at module and at function level.
pub const CONSTANTS_BLOCK: u64 = 11;
/// Id of a function body.
pub const FUNCTION_BLOCK: u64 = 12;
/// Id of the metadata block.
pub const METADATA_BLOCK: u64 = 15;
/// Id of the type table.
pub const TYPE_BLOCK: u64 = 17;
/// Id of the string table block.
const STRTAB_BLOCK: u64 = 23;
/// Width of an abbreviation id in the blocks of records this module abbreviates.
pub const WIDE: u32 = 4;
/// Width of an abbreviation id in the module and attribute blocks.
pub const NARROW: u32 = 3;

/// Record code of an attribute group and of an attribute list.
const ATTRIBUTE_ENTRY: u64 = 3;
/// Record code of an attribute list in the attribute list block.
pub const ATTRIBUTE_LIST_ENTRY: u64 = 2;
/// The parameter index that stands for the function itself.
const FUNCTION_INDEX: u64 = 0xFFFF_FFFF;

/// Type record codes a module's own types use.
pub const TYPE_POINTER: u64 = 8;
pub const TYPE_ARRAY: u64 = 11;
pub const TYPE_STRUCT: u64 = 18;
pub const TYPE_FUNCTION: u64 = 21;

/// Constant record codes.
pub const CONSTANT_SETTYPE: u64 = 1;
pub const CONSTANT_NULL: u64 = 2;
pub const CONSTANT_UNDEF: u64 = 3;
pub const CONSTANT_POISON: u64 = 26;
const CONSTANT_INTEGER: u64 = 4;
const CONSTANT_FLOAT: u64 = 6;
pub const CONSTANT_DATA: u64 = 22;

/// Instruction record codes.
pub const INST_BINARY: u64 = 2;
pub const INST_CAST: u64 = 3;
pub const INST_BLOCKS: u64 = 1;
const INST_EXTRACT_ELEMENT: u64 = 6;
const INST_INSERT_ELEMENT: u64 = 7;
pub const INST_RETURN: u64 = 10;
pub const INST_BRANCH: u64 = 11;
pub const INST_PHI: u64 = 16;
const INST_LOAD: u64 = 20;
const INST_EXTRACT_VALUE: u64 = 26;
const INST_INSERT_VALUE: u64 = 27;
pub const INST_COMPARE: u64 = 28;
pub const INST_SELECT: u64 = 29;
const INST_CALL: u64 = 34;
const INST_ELEMENT: u64 = 43;
const INST_UNARY: u64 = 56;

/// The float operation flags: no NaN, no infinity, no signed zero, reciprocal, approximate.
const FAST: u64 = 94;
/// The flags of a select, which may pass on an infinity or a NaN.
///
/// With the first two flags such an arm would be poison, chosen or not.
const FAST_NON_FINITE: u64 = 88;
/// Call flags: a tail call whose record names the function type.
const TAIL_CALL: u64 = 0x8001;
/// The same, with float operation flags in the record.
const FAST_TAIL_CALL: u64 = 0x2_8001;

/// Metadata record codes.
pub const METADATA_VALUE: u64 = 2;
const METADATA_NODE: u64 = 3;
pub const METADATA_NAME: u64 = 4;
pub const METADATA_NAMED_NODE: u64 = 10;
const METADATA_STRINGS: u64 = 35;
/// A single string, for the few names only some shaders have.
pub const METADATA_STRING: u64 = 1;

/// Abbreviations of the attribute group block, for the entry function's arguments.
pub const GROUP_POINTER: u64 = 4;
pub const GROUP_REFERENCE: u64 = 5;
pub const GROUP_SAMPLER: u64 = 6;

/// Abbreviations of the constants block.
pub const ABBREV_SETTYPE: u64 = 4;
pub const ABBREV_INTEGER: u64 = 5;
pub const ABBREV_FLOAT: u64 = 6;

/// Abbreviations of a function body. The first four carry the float operation flags.
pub const ABBREV_BINARY: u64 = 4;
pub const ABBREV_NEGATE: u64 = 5;
pub const ABBREV_COMPARE: u64 = 6;
pub const ABBREV_SELECT: u64 = 7;
pub const ABBREV_EXTRACT_ELEMENT: u64 = 8;
pub const ABBREV_INSERT_ELEMENT: u64 = 9;
pub const ABBREV_EXTRACT_VALUE: u64 = 10;
pub const ABBREV_INSERT_VALUE: u64 = 11;
pub const ABBREV_LOAD: u64 = 12;
pub const ABBREV_ELEMENT: u64 = 13;
const ABBREV_FAST_CALL: u64 = 14;
const ABBREV_CALL: u64 = 15;

/// Abbreviations of the metadata block.
pub const ABBREV_NODE: u64 = 4;
pub const ABBREV_INT_VALUE: u64 = 5;
const ABBREV_STRINGS: u64 = 6;

/// Abbreviation of a function record in the module block.
const ABBREV_FUNCTION: u64 = 4;

/// The attributes of the entry function every body shares.
const ENTRY_TEXT_ATTRIBUTES: &[(&str, &str)] = &[
    ("approx-func-fp-math", "true"),
    ("frame-pointer", "all"),
    ("invariance-late-contract", ""),
    ("invariance-late-reassoc", ""),
    ("invariance-late-unsafe-fp-math", ""),
    ("min-legal-vector-width", "128"),
    ("no-builtins", ""),
    ("no-signed-zeros-fp-math", "true"),
    ("no-trapping-math", "true"),
    ("stack-protector-buffer-size", "8"),
];

/// The attributes of a body that assumes finite values.
const FINITE_ATTRIBUTES: &[(&str, &str)] =
    &[("no-infs-fp-math", "true"), ("no-nans-fp-math", "true")];
/// The attributes of a body that inlined a library function without that assumption.
const NON_FINITE_ATTRIBUTES: &[(&str, &str)] =
    &[("no-infs-fp-math", "false"), ("no-nans-fp-math", "false")];

/// Attribute kinds, by the number bitcode gives them.
const ALIGN: u64 = 1;
const NOCAPTURE: u64 = 11;
const NOUNWIND: u64 = 18;
const READNONE: u64 = 20;
const READONLY: u64 = 21;
const DEREFERENCEABLE: u64 = 41;
const CONVERGENT: u64 = 43;
const ARGMEMONLY: u64 = 45;
const SPECULATABLE: u64 = 53;
const WILLRETURN: u64 = 61;
const NOFREE: u64 = 62;
const NOSYNC: u64 = 63;
const MUSTPROGRESS: u64 = 70;
const NOCALLBACK: u64 = 71;

/// String attribute of every constant buffer argument.
const NO_ALIAS: &str = "air-buffer-no-alias";

/// Group id of the entry function's string attributes.
const GROUP_ENTRY_TEXT: u32 = 1;
/// Group ids of the texture and sampler parameters of an intrinsic.
const GROUP_FIRST_PARAMETER: u64 = 2;
const GROUP_SECOND_PARAMETER: u64 = 3;
/// Group id of the first entry of [`FUNCTION_GROUPS`].
const FIRST_FUNCTION_GROUP: u32 = 4;
/// Group ids of the two finite math pairs, past the function sets.
const GROUP_FINITE_MATH: u32 = FIRST_FUNCTION_GROUP + count(FUNCTION_GROUPS.len());
const GROUP_NON_FINITE_MATH: u32 = GROUP_FINITE_MATH + 1;
/// The function attribute sets, one group each.
const FUNCTION_GROUPS: &[&[u64]] = &[
    &[MUSTPROGRESS, NOFREE, NOSYNC, NOUNWIND, READNONE, WILLRETURN],
    &[NOUNWIND, READNONE, WILLRETURN],
    &[
        MUSTPROGRESS,
        NOCALLBACK,
        NOFREE,
        NOSYNC,
        NOUNWIND,
        READNONE,
        SPECULATABLE,
        WILLRETURN,
    ],
    &[CONVERGENT, MUSTPROGRESS, NOUNWIND, WILLRETURN],
    &[CONVERGENT, NOUNWIND, WILLRETURN],
    &[MUSTPROGRESS, NOUNWIND, WILLRETURN],
    &[NOUNWIND, WILLRETURN],
    &[
        ARGMEMONLY,
        CONVERGENT,
        MUSTPROGRESS,
        NOFREE,
        NOUNWIND,
        READONLY,
        WILLRETURN,
    ],
    &[ARGMEMONLY, CONVERGENT, NOUNWIND, READONLY, WILLRETURN],
    &[
        ARGMEMONLY,
        MUSTPROGRESS,
        NOFREE,
        NOUNWIND,
        READONLY,
        WILLRETURN,
    ],
    &[ARGMEMONLY, NOUNWIND, READONLY, WILLRETURN],
    &[
        CONVERGENT,
        MUSTPROGRESS,
        NOFREE,
        NOUNWIND,
        READONLY,
        WILLRETURN,
    ],
];
/// Group id of the first attribute group a module adds.
pub const FIRST_ARGUMENT_GROUP: u32 = GROUP_NON_FINITE_MATH + 1;

/// What the entry function's body does, as far as its attributes tell.
#[derive(Debug, PartialEq, Eq)]
pub enum Effects {
    /// Arithmetic and constant reads.
    Pure,
    /// Samples textures.
    Samples,
    /// Takes derivatives or discards the fragment.
    Convergent,
}

impl Effects {
    /// The effects of a body that calls the intrinsics in `calls`, one bit each.
    #[must_use]
    pub const fn of(calls: u64) -> Self {
        let convergent =
            1 << Intrinsic::Dfdx as u8 | 1 << Intrinsic::Dfdy as u8 | 1 << Intrinsic::Discard as u8;
        if calls & convergent != 0 {
            Self::Convergent
        } else if calls >> Intrinsic::Sample2d as u8 != 0 {
            Self::Samples
        } else {
            Self::Pure
        }
    }

    /// The groups of the entry function: the shared strings, the finite math pair and the set.
    #[must_use]
    pub const fn groups(&self, is_finite: bool) -> [u32; 3] {
        let set = match self {
            Self::Pure => 0,
            Self::Samples => 11,
            Self::Convergent => 3,
        };
        let finite = if is_finite {
            GROUP_FINITE_MATH
        } else {
            GROUP_NON_FINITE_MATH
        };
        [GROUP_ENTRY_TEXT, finite, FIRST_FUNCTION_GROUP + set]
    }
}

/// The fixed attribute lists as group ids, in the order [`Class::attributes`] numbers them.
const ATTRIBUTE_LISTS: &[&[u64]] = &[
    &[4],
    &[5],
    &[6],
    &[7],
    &[8],
    &[9],
    &[10],
    &[11, GROUP_FIRST_PARAMETER, GROUP_SECOND_PARAMETER],
    &[12, GROUP_FIRST_PARAMETER, GROUP_SECOND_PARAMETER],
    &[13, GROUP_FIRST_PARAMETER, GROUP_SECOND_PARAMETER],
    &[14, GROUP_FIRST_PARAMETER, GROUP_SECOND_PARAMETER],
    &[13, GROUP_FIRST_PARAMETER],
    &[14, GROUP_FIRST_PARAMETER],
];

impl Class {
    /// The attribute lists of the declaration and of a call; zero stands for none.
    const fn attributes(&self) -> (u32, u32) {
        match self {
            Self::Pure => (1, 2),
            Self::MulAdd => (3, 0),
            Self::Derivative => (4, 5),
            Self::Discard => (6, 7),
            Self::Sample => (8, 9),
            Self::Query => (10, 11),
            Self::Read => (12, 13),
        }
    }
}

/// The attribute list of the entry function, which each module writes.
const ENTRY_ATTRIBUTES: u32 = count(ATTRIBUTE_LISTS.len()) + 1;

/// Name of the vertex entry function.
const VERTEX_NAME: &str = super::super::VS_ENTRY;
/// Name of the pixel entry function.
const PIXEL_NAME: &str = super::super::PS_ENTRY;

const _: () = assert!(Intrinsic::ALL.len() <= 64, "a set of calls is one u64");

const HEAD_PARTS: Head = build_head();
const ATTRIBUTE_LISTS_DRAFT: Draft = build_attribute_lists();
const TYPES_DRAFT: Draft = build_types();
const CONSTANTS_DRAFT: Draft = build_constants();
const METADATA_DRAFT: Draft = build_metadata();
const STRTAB_DRAFT: Draft = build_strtab();

/// Bytes of the constant parts together.
pub const FIXED_BYTES: usize = HEAD_PARTS.draft.len()
    + ATTRIBUTE_LISTS_DRAFT.len()
    + TYPES_DRAFT.len()
    + CONSTANTS_DRAFT.len()
    + METADATA_DRAFT.len()
    + STRTAB_DRAFT.len();

/// The start of the bitcode up to the open attribute group block.
pub static HEAD: Segment<{ HEAD_PARTS.draft.len() }> = HEAD_PARTS.draft.trim();
/// The module block [`HEAD`] opens.
pub static MODULE: Block = HEAD_PARTS.module;
/// The attribute group block [`HEAD`] opens.
pub static GROUPS: Block = HEAD_PARTS.groups;
/// The content of the attribute list block, without the entry function's list.
pub static ATTRIBUTE_LISTS_BODY: Segment<{ ATTRIBUTE_LISTS_DRAFT.len() }> =
    ATTRIBUTE_LISTS_DRAFT.trim();
/// The content of the type table, without the last four types.
pub static TYPES_BODY: Segment<{ TYPES_DRAFT.len() }> = TYPES_DRAFT.trim();
/// The content of the module-level constants block, which stops in the `i32` run.
pub static CONSTANTS_BODY: Segment<{ CONSTANTS_DRAFT.len() }> = CONSTANTS_DRAFT.trim();
/// The content of the metadata block.
pub static METADATA_BODY: Segment<{ METADATA_DRAFT.len() }> = METADATA_DRAFT.trim();
/// The string table block, which ends the bitcode.
pub static STRTAB: Segment<{ STRTAB_DRAFT.len() }> = STRTAB_DRAFT.trim();
/// The intrinsics, indexed by [`Intrinsic`].
pub static INTRINSICS: [IntrinsicInfo; Intrinsic::ALL.len()] = build_intrinsics();
/// The function record of the vertex entry function.
pub static VERTEX_FUNCTION: Packed = entry_record(0, VERTEX_NAME);
/// The function record of the pixel entry function.
pub static PIXEL_FUNCTION: Packed = entry_record(VERTEX_NAME.len(), PIXEL_NAME);

/// The metadata id of `tag`.
#[must_use]
pub const fn metadata_id(tag: &Tag) -> u32 {
    let ints = count(TEXTS.len());
    match *tag {
        Tag::Text(text) => text as u32,
        Tag::Int(value) => ints + int_constant(value),
        Tag::Node(at) => ints + FIXED_CONSTANTS + at,
        Tag::SdkVersion => ints,
    }
}

/// `id` as an operand of a metadata node, where zero stands for no operand.
#[must_use]
pub const fn node_operand(id: u32) -> Packed {
    Packed::vbr6(id + 1)
}

/// The id of an `i32` constant of the fixed part.
const fn int_constant(value: u32) -> u32 {
    let mut at = 0;
    while at < LARGE_INTS.len() {
        if LARGE_INTS[at] == value {
            return count(at) + 1;
        }
        at += 1;
    }
    assert!(value <= MAX_FIXED_INT);
    count(LARGE_INTS.len()) + 1 + value
}

/// Write `text` as a record of one operand per character.
pub const fn write_text(writer: &mut BitWriter<'_>, code: u64, text: &str) {
    writer.begin_record(code, text.len());
    write_chars(writer, text);
}

/// The parts of [`HEAD`]: its bits and the blocks it leaves open.
struct Head {
    draft: Draft,
    module: Block,
    groups: Block,
}

const fn build_head() -> Head {
    let mut bytes = [0; DRAFT_BYTES];
    let mut writer = BitWriter::new(&mut bytes);
    writer.push(0xDEC0_4342, 32);
    let identification = writer.enter_block(13, 5);
    writer.record(1, &[]);
    writer.record(2, &[0]);
    writer.end_block(&identification);
    let module = writer.enter_block(MODULE_BLOCK_ID, NARROW);
    writer.record(MODULE_VERSION, &[2]);
    write_blockinfo(&mut writer);
    write_text(&mut writer, MODULE_TRIPLE, "air64_v28-apple-macosx26.0.0");
    write_text(
        &mut writer,
        MODULE_DATALAYOUT,
        concat!(
            "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64",
            "-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128",
            "-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
        ),
    );
    writer.define_abbreviation(&[
        Operand::Literal(MODULE_FUNCTION),
        Operand::Vbr(6),
        Operand::Vbr(6),
        Operand::Vbr(6),
        Operand::Literal(0),
        Operand::Fixed(1),
        Operand::Literal(0),
        Operand::Vbr(6),
        Operand::Literal(0),
        Operand::Literal(0),
        Operand::Literal(0),
        Operand::Literal(0),
        Operand::Literal(2),
    ]);
    let groups = writer.enter_block(PARAMATTR_GROUP_BLOCK, NARROW);
    write_text_attributes(&mut writer, GROUP_ENTRY_TEXT, ENTRY_TEXT_ATTRIBUTES);
    write_text_attributes(&mut writer, GROUP_FINITE_MATH, FINITE_ATTRIBUTES);
    write_text_attributes(&mut writer, GROUP_NON_FINITE_MATH, NON_FINITE_ATTRIBUTES);
    writer.record(
        ATTRIBUTE_ENTRY,
        &[GROUP_FIRST_PARAMETER, 1, 0, NOCAPTURE, 0, READONLY],
    );
    writer.record(
        ATTRIBUTE_ENTRY,
        &[GROUP_SECOND_PARAMETER, 2, 0, NOCAPTURE, 0, READONLY],
    );
    let mut at = 0;
    while at < FUNCTION_GROUPS.len() {
        let kinds = FUNCTION_GROUPS[at];
        writer.begin_record(ATTRIBUTE_ENTRY, 2 + 2 * kinds.len());
        writer.vbr(FIRST_FUNCTION_GROUP as u64 + at as u64, 6);
        writer.vbr(FUNCTION_INDEX, 6);
        let mut kind = 0;
        while kind < kinds.len() {
            writer.vbr(0, 6);
            writer.vbr(kinds[kind], 6);
            kind += 1;
        }
        at += 1;
    }
    let end = writer.finish();
    Head {
        draft: Draft::new(&bytes, end),
        module,
        groups,
    }
}

/// Write the abbreviations of every block with frequent records.
const fn write_blockinfo(writer: &mut BitWriter<'_>) {
    let block = writer.enter_block(0, 2);
    writer.record(1, &[PARAMATTR_GROUP_BLOCK]);
    write_argument_abbreviations(writer);
    writer.record(1, &[CONSTANTS_BLOCK]);
    writer.define_abbreviation(&[Operand::Literal(CONSTANT_SETTYPE), Operand::Vbr(6)]);
    writer.define_abbreviation(&[Operand::Literal(CONSTANT_INTEGER), Operand::Vbr(6)]);
    writer.define_abbreviation(&[Operand::Literal(CONSTANT_FLOAT), Operand::Fixed(32)]);
    writer.record(1, &[METADATA_BLOCK]);
    writer.define_abbreviation(&[
        Operand::Literal(METADATA_NODE),
        Operand::Array,
        Operand::Vbr(6),
    ]);
    writer.define_abbreviation(&[
        Operand::Literal(METADATA_VALUE),
        Operand::Literal(Ty::I32 as u64),
        Operand::Vbr(6),
    ]);
    writer.record(1, &[FUNCTION_BLOCK]);
    write_function_abbreviations(writer);
    writer.end_block(&block);
}

/// The instructions a function body abbreviates, in the order of their ids.
const fn write_function_abbreviations(writer: &mut BitWriter<'_>) {
    writer.define_abbreviation(&[
        Operand::Literal(INST_BINARY),
        Operand::Vbr(6),
        Operand::Vbr(6),
        Operand::Fixed(3),
        Operand::Literal(FAST),
    ]);
    writer.define_abbreviation(&[
        Operand::Literal(INST_UNARY),
        Operand::Vbr(6),
        Operand::Literal(0),
        Operand::Literal(FAST),
    ]);
    writer.define_abbreviation(&[
        Operand::Literal(INST_COMPARE),
        Operand::Vbr(6),
        Operand::Vbr(6),
        Operand::Fixed(4),
        Operand::Literal(FAST),
    ]);
    writer.define_abbreviation(&[
        Operand::Literal(INST_SELECT),
        Operand::Vbr(6),
        Operand::Vbr(6),
        Operand::Vbr(6),
        Operand::Literal(FAST_NON_FINITE),
    ]);
    writer.define_abbreviation(&[
        Operand::Literal(INST_EXTRACT_ELEMENT),
        Operand::Vbr(6),
        Operand::Vbr(6),
    ]);
    writer.define_abbreviation(&[
        Operand::Literal(INST_INSERT_ELEMENT),
        Operand::Vbr(6),
        Operand::Vbr(6),
        Operand::Vbr(6),
    ]);
    writer.define_abbreviation(&[
        Operand::Literal(INST_EXTRACT_VALUE),
        Operand::Vbr(6),
        Operand::Literal(0),
    ]);
    writer.define_abbreviation(&[
        Operand::Literal(INST_INSERT_VALUE),
        Operand::Vbr(6),
        Operand::Vbr(6),
        Operand::Vbr(6),
    ]);
    writer.define_abbreviation(&[
        Operand::Literal(INST_LOAD),
        Operand::Vbr(6),
        Operand::Vbr(6),
        Operand::Fixed(4),
        Operand::Literal(0),
    ]);
    writer.define_abbreviation(&[
        Operand::Literal(INST_ELEMENT),
        Operand::Literal(1),
        Operand::Vbr(6),
        Operand::Array,
        Operand::Vbr(6),
    ]);
    writer.define_abbreviation(&[
        Operand::Literal(INST_CALL),
        Operand::Vbr(6),
        Operand::Literal(FAST_TAIL_CALL),
        Operand::Literal(FAST),
        Operand::Vbr(6),
        Operand::Vbr(6),
        Operand::Array,
        Operand::Vbr(6),
    ]);
    writer.define_abbreviation(&[
        Operand::Literal(INST_CALL),
        Operand::Vbr(6),
        Operand::Literal(TAIL_CALL),
        Operand::Vbr(6),
        Operand::Vbr(6),
        Operand::Array,
        Operand::Vbr(6),
    ]);
}

/// The attributes of a buffer or sampler argument, all but its group and index as literals.
const fn write_argument_abbreviations(writer: &mut BitWriter<'_>) {
    let name = NO_ALIAS.as_bytes();
    writer.begin_abbreviation(3 + 4 + name.len() + 2);
    write_argument_head(writer);
    write_no_alias(writer);
    writer.begin_abbreviation(3 + 4 + 6 + name.len() + 2);
    write_argument_head(writer);
    writer.operands(&[
        Operand::Literal(1),
        Operand::Literal(ALIGN),
        Operand::Vbr(6),
        Operand::Literal(1),
        Operand::Literal(DEREFERENCEABLE),
        Operand::Vbr(6),
    ]);
    write_no_alias(writer);
    writer.begin_abbreviation(3 + 4);
    write_argument_head(writer);
}

/// The operands every argument abbreviation starts with.
const fn write_argument_head(writer: &mut BitWriter<'_>) {
    writer.operands(&[
        Operand::Literal(ATTRIBUTE_ENTRY),
        Operand::Vbr(6),
        Operand::Vbr(6),
        Operand::Literal(0),
        Operand::Literal(NOCAPTURE),
        Operand::Literal(0),
        Operand::Literal(READONLY),
    ]);
}

/// The buffer string attribute as abbreviation literals.
const fn write_no_alias(writer: &mut BitWriter<'_>) {
    let name = NO_ALIAS.as_bytes();
    writer.operands(&[Operand::Literal(3)]);
    let mut at = 0;
    while at < name.len() {
        writer.operands(&[Operand::Literal(name[at] as u64)]);
        at += 1;
    }
    writer.operands(&[Operand::Literal(0)]);
}

/// Write a function attribute group of strings, with or without a value.
const fn write_text_attributes(
    writer: &mut BitWriter<'_>,
    group: u32,
    attributes: &[(&str, &str)],
) {
    let mut count = 2;
    let mut at = 0;
    while at < attributes.len() {
        let (key, value) = attributes[at];
        count += 2 + key.len();
        if !value.is_empty() {
            count += 1 + value.len();
        }
        at += 1;
    }
    writer.begin_record(ATTRIBUTE_ENTRY, count);
    writer.vbr(group as u64, 6);
    writer.vbr(FUNCTION_INDEX, 6);
    at = 0;
    while at < attributes.len() {
        let (key, value) = attributes[at];
        writer.vbr(if value.is_empty() { 3 } else { 4 }, 6);
        write_chars(writer, key);
        writer.vbr(0, 6);
        if !value.is_empty() {
            write_chars(writer, value);
            writer.vbr(0, 6);
        }
        at += 1;
    }
}

const fn build_attribute_lists() -> Draft {
    let mut bytes = [0; DRAFT_BYTES];
    let mut writer = BitWriter::inside(&mut bytes, NARROW);
    let mut at = 0;
    while at < ATTRIBUTE_LISTS.len() {
        writer.record(ATTRIBUTE_LIST_ENTRY, ATTRIBUTE_LISTS[at]);
        at += 1;
    }
    let end = writer.finish();
    Draft::new(&bytes, end)
}

const fn build_types() -> Draft {
    let mut bytes = [0; DRAFT_BYTES];
    let mut writer = BitWriter::inside(&mut bytes, WIDE);
    writer.record(1, &[Ty::EntryPtr as u64 + 1]);
    let mut at = 0;
    while at < SHAPES.len() {
        match &SHAPES[at] {
            Shape::Void => writer.record(2, &[]),
            Shape::Float => writer.record(3, &[]),
            Shape::Integer(bits) => writer.record(7, &[*bits]),
            Shape::Opaque(name) => {
                write_text(&mut writer, 19, name);
                writer.record(6, &[0]);
            }
            Shape::Pointer(to, space) => writer.record(TYPE_POINTER, &[*to as u64, *space]),
            Shape::Vector(count, of) => writer.record(12, &[*count, *of as u64]),
            Shape::Array(count, of) => writer.record(TYPE_ARRAY, &[*count, *of as u64]),
            Shape::Struct(members) => write_type_list(&mut writer, TYPE_STRUCT, &[0], members),
            Shape::Named(name, members) => {
                write_text(&mut writer, 19, name);
                write_type_list(&mut writer, 20, &[0], members);
            }
            Shape::Function(result, parameters) => {
                write_type_list(&mut writer, TYPE_FUNCTION, &[0, *result as u64], parameters);
            }
        }
        at += 1;
    }
    let end = writer.finish();
    Draft::new(&bytes, end)
}

const fn build_constants() -> Draft {
    let mut bytes = [0; DRAFT_BYTES];
    let mut writer = BitWriter::inside(&mut bytes, WIDE);
    writer.record(CONSTANT_SETTYPE, &[Ty::SdkVersion as u64]);
    writer.record(CONSTANT_DATA, &[27, 3]);
    writer.record(CONSTANT_SETTYPE, &[Ty::I32 as u64]);
    let mut at = 0;
    while at < LARGE_INTS.len() {
        writer.push_packed(&int_record(LARGE_INTS[at]));
        at += 1;
    }
    let mut value = 0;
    while value <= MAX_FIXED_INT {
        writer.push_packed(&int_record(value));
        value += 1;
    }
    let end = writer.finish();
    Draft::new(&bytes, end)
}

/// The record of a non-negative integer constant.
#[must_use]
pub const fn int_record(value: u32) -> Packed {
    debug_assert!(value < 1 << 31);
    Packed::new(ABBREV_INTEGER, WIDE).then(&Packed::vbr6(value << 1))
}

const fn build_metadata() -> Draft {
    let mut bytes = [0; DRAFT_BYTES];
    let mut writer = BitWriter::inside(&mut bytes, WIDE);
    write_strings(&mut writer);
    writer.record(METADATA_VALUE, &[Ty::SdkVersion as u64, 0]);
    let mut constant = 1;
    while constant < FIXED_CONSTANTS {
        writer.push_packed(&int_value(constant));
        constant += 1;
    }
    let mut at = 0;
    while at < NODES.len() {
        write_node(&mut writer, NODES[at]);
        at += 1;
    }
    at = 0;
    while at < NAMED_NODES.len() {
        let (name, first, len) = NAMED_NODES[at];
        write_text(&mut writer, METADATA_NAME, name);
        writer.begin_record(METADATA_NAMED_NODE, len);
        let mut node = 0;
        while node < len {
            writer.push_packed(&Packed::vbr6(metadata_id(&Tag::Node(first)) + count(node)));
            node += 1;
        }
        at += 1;
    }
    let end = writer.finish();
    Draft::new(&bytes, end)
}

/// The metadata value record of an `i32` constant.
#[must_use]
pub const fn int_value(constant: u32) -> Packed {
    Packed::new(ABBREV_INT_VALUE, WIDE).then(&Packed::vbr6(constant))
}

const fn write_node(writer: &mut BitWriter<'_>, tags: &[Tag]) {
    writer.abbreviation(ABBREV_NODE);
    writer.vbr(tags.len() as u64, 6);
    let mut at = 0;
    while at < tags.len() {
        writer.push_packed(&node_operand(metadata_id(&tags[at])));
        at += 1;
    }
}

/// Write every string of [`TEXTS`] as one record: the lengths, then the characters.
const fn write_strings(writer: &mut BitWriter<'_>) {
    let mut content = [0; DRAFT_BYTES];
    let mut lengths = BitWriter::new(&mut content);
    let mut at = 0;
    while at < TEXTS.len() {
        lengths.vbr(TEXTS[at].len() as u64, 6);
        at += 1;
    }
    lengths.align32();
    let characters = lengths.position();
    let mut end = characters;
    at = 0;
    while at < TEXTS.len() {
        end = append(&mut content, end, TEXTS[at].as_bytes());
        at += 1;
    }
    writer.define_abbreviation(&[
        Operand::Literal(METADATA_STRINGS),
        Operand::Vbr(6),
        Operand::Vbr(6),
        Operand::Blob,
    ]);
    writer.abbreviation(ABBREV_STRINGS);
    writer.vbr(TEXTS.len() as u64, 6);
    writer.vbr(characters as u64, 6);
    writer.vbr(end as u64, 6);
    let (content, _) = content.split_at(end);
    writer.bytes(content);
}

const fn build_strtab() -> Draft {
    let mut names = [0; DRAFT_BYTES];
    let mut end = append(&mut names, 0, VERTEX_NAME.as_bytes());
    end = append(&mut names, end, PIXEL_NAME.as_bytes());
    let mut at = 0;
    while at < INTRINSIC_NAMES.len() {
        end = append(&mut names, end, INTRINSIC_NAMES[at].0.as_bytes());
        at += 1;
    }
    let mut bytes = [0; DRAFT_BYTES];
    let mut writer = BitWriter::new(&mut bytes);
    let block = writer.enter_block(STRTAB_BLOCK, NARROW);
    writer.define_abbreviation(&[Operand::Literal(1), Operand::Blob]);
    writer.abbreviation(4);
    writer.vbr(end as u64, 6);
    let (names, _) = names.split_at(end);
    writer.bytes(names);
    writer.end_block(&block);
    let end = writer.finish();
    Draft::new(&bytes, end)
}

const fn build_intrinsics() -> [IntrinsicInfo; Intrinsic::ALL.len()] {
    let mut infos = [const {
        IntrinsicInfo {
            declaration: Packed::new(0, 0),
            call: Packed::new(0, 0),
            result: Ty::Void,
        }
    }; Intrinsic::ALL.len()];
    let mut offset = VERTEX_NAME.len() + PIXEL_NAME.len();
    let mut at = 0;
    while at < infos.len() {
        let (name, ty, ref class) = INTRINSIC_NAMES[at];
        let Shape::Function(result, _) = SHAPES[ty as usize] else {
            panic!("an intrinsic has a function type");
        };
        let (declaration, call) = class.attributes();
        let abbreviation = if matches!(result, Ty::F32 | Ty::V4F32) {
            ABBREV_FAST_CALL
        } else {
            ABBREV_CALL
        };
        infos[at] = IntrinsicInfo {
            declaration: function_record(offset, name, ty, 1, declaration),
            call: Packed::new(abbreviation, WIDE)
                .then(&Packed::vbr6(call))
                .then(&Packed::vbr6(ty as u32)),
            result,
        };
        offset += name.len();
        at += 1;
    }
    infos
}

/// The function record of an entry function named at `offset` in the string table.
const fn entry_record(offset: usize, name: &str) -> Packed {
    function_record(offset, name, Ty::Entry, 0, ENTRY_ATTRIBUTES)
}

const fn function_record(
    offset: usize,
    name: &str,
    ty: Ty,
    is_declaration: u64,
    attributes: u32,
) -> Packed {
    Packed::new(ABBREV_FUNCTION, NARROW)
        .then(&Packed::vbr6(count(offset)))
        .then(&Packed::vbr6(count(name.len())))
        .then(&Packed::vbr6(ty as u32))
        .then(&Packed::new(is_declaration, 1))
        .then(&Packed::vbr6(attributes))
}

const fn write_chars(writer: &mut BitWriter<'_>, text: &str) {
    let text = text.as_bytes();
    let mut at = 0;
    while at < text.len() {
        writer.vbr(text[at] as u64, 6);
        at += 1;
    }
}

const fn write_type_list(writer: &mut BitWriter<'_>, code: u64, head: &[u64], types: &[Ty]) {
    writer.begin_record(code, head.len() + types.len());
    let mut at = 0;
    while at < head.len() {
        writer.vbr(head[at], 6);
        at += 1;
    }
    at = 0;
    while at < types.len() {
        writer.vbr(types[at] as u64, 6);
        at += 1;
    }
}

/// Copy `from` into `to` at `at` and return the end of the copy.
const fn append(to: &mut [u8], at: usize, from: &[u8]) -> usize {
    let (_, rest) = to.split_at_mut(at);
    let (rest, _) = rest.split_at_mut(from.len());
    rest.copy_from_slice(from);
    at + from.len()
}
